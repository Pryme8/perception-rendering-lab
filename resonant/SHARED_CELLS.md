# One set of cells for light, smoke and water

`resonant/shared-room.html`: a water tank and a dark room with a wall of loose blocks between them. Knock a hole in
the wall and sunlight, fog and water all come through it, because all three read the surface from the same buffer,
which is rebuilt from the triangles on the GPU every frame. Measured 2026-12-29 on one machine (RTX 5080, WebGPU).

## How it works

Space is a grid of 96 by 40 by 48 voxels of 10 cm. A voxel holds up to four flat pieces of surface of 64 bits each:
normal, offset, which eighths of the voxel the piece covers, colour (18 bits), and which neighbouring pieces cut it off.
A voxel that needs more takes a second block of four, so eight at most.

1. **Rebuild** (`shared-cells.js`). Triangles mark the voxels they touch; occupied voxels are counted and packed. The fixed
   scene takes its places before anything that moves, and large triangles before small ones. Triangles in nearly the same
   plane share a piece, but never across two objects, and pieces of different objects do not cut each other. A piece that
   lies at least 92% on one side of a neighbour is cut there.
2. **Light.** Eight rays a piece start at random points on it, walk the voxels and stop at the pieces. Each piece also
   stores how its light changes as the surface tilts. Light from the frame before is found again by place and plane, so it
   survives the rebuild.
3. **Fog.** Sixteen short segments between neighbouring voxel centres, all at different heights and widths, give the open
   share of every voxel face; short rays tell whether a segment lies inside a solid. Air pressure uses these
   shares, and fog moves only by what crosses each face.
4. **Water.** 166,608 particles with a pressure solve on the same grid and the same open faces; each drop is stopped by the
   pieces it would cross. Each piece says whether it belongs to the fixed
   scene. A drop that sees the back of a surface above it is inside something and is lifted out, fixed surfaces first; one that
   sees backs on both sides is inside a wall and leaves by the nearer side, or inward at the edge of the grid.

## Results

GPU time while the wall comes down (574 triangles, 37,176 occupied voxels, 41,677 pieces), median of three runs, runs
within 1%:

| ms a frame | rebuild | light | fog | water | picture | all |
|---|---|---|---|---|---|---|
| 1280 by 800 | 0.67 | 0.79 | 1.19 | 0.40 | 0.46 | 3.51 |
| 1920 by 1080 | 0.67 | 0.79 | 1.18 | 0.40 | 0.70 | 3.75 |

Bounced light at 2,048 surface points against paths traced among the exact boxes (96 seeds of 16 paths; noise 0.010 to 0.011).
"Solid voxels" is the same renderer with every occupied voxel as a full cube:

| RMS error | cut pieces | triangles | solid voxels |
|---|---|---|---|
| Wall closed | 0.014 | 0.014 | 0.034 |
| Wall closed, dark room only (almost no light belongs there) | 0.0008 | 0.0008 | 0.022 |
| Sluice up | 0.014 | 0.014 | 0.033 |
| Wall broken, mean of three sets of points | 0.022 | 0.022 | 0.042 |
| Wall broken, dark room only, mean of three sets | 0.018 | 0.015 | 0.041 |

Open area of the sluice gate, m2, and drops through it in 10 s:

| gate open by | 0 | 1 cm | 2 cm | 5 cm | 10 cm | 20 cm | 30 cm | fully |
|---|---|---|---|---|---|---|---|---|
| true | 0 | 0.004 | 0.008 | 0.021 | 0.042 | 0.084 | 0.126 | 0.164 |
| cut pieces | 0 | 0.003 | 0.008 | 0.021 | 0.041 | 0.079 | 0.120 | 0.151 |
| triangles | 0 | 0.003 | 0.008 | 0.022 | 0.042 | 0.085 | 0.127 | 0.165 |
| solid voxels | 0 | 0 | 0 | 0 | 0 | 0.03 | 0.06 | 0.09 |
| drops, pieces | 0 | | 3,506 | | 12,256 | | | |
| drops, triangles | 0 | | 2,852 | | 12,037 | | | |

With the gate shut no drop and no fog passed in 30 s. An opening of half a centimetre is still seen as shut.

After the wall opens, light in the dark room is at 74% of its final brightness after 16 frames, 92% after 32 and 98%
after 64.

**Trying to break it** (`test.stress`): the wall is hit at random places every 1.8 to 2.5 s until 55 to 70 blocks are
loose, while the gate is slammed to a random height every 0.7 s.

| | runs | drops lost of 166,608 |
|---|---|---|
| Plain room, 30 s, final code | 1 | 0; 1 and 2 drops inside a loose block at two of six checks |
| Plain room, 30 s each, lift upwards only | 6 | 0 in every run |
| Plain room, 30 s each, before the lift in step 4 was added | 10 | 0 in every run |
| Plain room, 3 minutes, before the lift | 1 | 0 |
| Wall whole, gate slammed for 2 minutes; gate shut for 2 minutes, before the lift | 1 each | 0 in both; no fog through the shut gate |
| Rough room (19,000 triangles), 30 s each, lift upwards only | 3 | 1, 7 and 5 at the end, 11 at worst |
| Rough room, 30 s each, fixed surfaces first and sideways, blocks stopped by furniture | 8 | 0 to 2 at any check |
| Rough room, 30 s each, final code (inward at the edge) | 2 | 0; 3 drops inside a moving block at one of twelve checks |

The last two rough rows and the first plain one are scored against the exact triangles (`test.buried`: more than 5 mm behind the floor
or an outer wall, or deep inside a block, looked at every 5 s); the older rows used the flat floor's height. Few runs, so this says
none was seen, not that none can be lost.

No run gave a broken number (NaN or out of range), a graphics error or a full buffer. The page now warns when a buffer is full,
because an overfull one drops walls without any other sign.

The same builder on all 262,267 triangles of Sponza (`plane-cells.html`, `pc.gpuPlanes()`): 3.5 ms, light error 0.034,
between the plain discs (0.044) and the three-second fit on the CPU (0.025).

## The race: real triangles and finer solid voxels

Same room, same light, fog and water, but the question "what is in the way" is asked of something else.

**Triangles.** A bounding volume tree over the room's own triangles, rebuilt from scratch on the CPU for each state (5 ms
to 4 s, not counted) and refitted on the GPU (counted). The rougher rooms cut every box into a bumpy surface. GPU ms for one run of
each pass that touches the geometry:

| triangles | method | keep up to date | light | fog openings | sun in fog | water stops | sum |
|---|---|---|---|---|---|---|---|
| 574 | pieces | 0.59 | 0.74 | 0.71 | 0.10 | 0.11 | 2.3 |
| | triangles | 0.02 | 0.66 | 1.75 | 0.09 | 0.16 | 2.7 |
| 19,108 | pieces | 0.79 | 0.70 | 0.77 | 0.10 | 0.11 | 2.5 |
| | triangles | 0.03 | 0.88 | 2.75 | 0.17 | 0.16 | 4.0 |
| 76,446 | pieces | 0.85 | 0.69 | 0.79 | 0.10 | 0.11 | 2.5 |
| | triangles | 0.04 | 0.97 | 3.27 | 0.21 | 0.20 | 4.7 |
| 306,380 | pieces | 1.57 | 0.71 | 0.76 | 0.10 | 0.11 | 3.3 |
| | triangles | 0.06 | 1.08 | 4.33 | 0.26 | 0.25 | 6.0 |

So the pieces are 1.2 times cheaper in the plain room and 1.6 to 1.8 times cheaper in the rough ones. That lead comes from
the fog openings, which ask about 16 short segments a voxel face. **For light alone the triangles are cheaper in every
room**, because the pieces must first be rebuilt (light and upkeep, table below).
The triangle version still looks its stored light up in the cells, so it could not drop them entirely as built; that cost is not added to its rows.

Bounced light with the wall broken, one figure per set of 2,048 points (noise 0.011), times in GPU ms:

| triangles | sum, pieces / triangles | light and upkeep only | light RMS, pieces | light RMS, triangles | solid voxels, 10 cm | solid voxels, 5 cm |
|---|---|---|---|---|---|---|
| 574 | 2.3 / 2.7 | 1.3 / 0.7 | 0.018, 0.027, 0.021 | 0.019, 0.026, 0.021 | 0.040, 0.048, 0.039 | 0.030, 0.039, 0.033 |
| 19,108 | 2.5 / 4.0 | 1.5 / 0.9 | 0.039, 0.030, 0.029 | 0.037, 0.029, 0.028 | 0.061, 0.045, 0.048 | not run |
| 76,446 | 2.5 / 4.7 | 1.5 / 1.0 | 0.033, 0.026, 0.024 | 0.031, 0.025, 0.024 | 0.048, 0.042, 0.044 | 0.046, 0.036, 0.050 |
| 306,380 | 3.3 / 6.0 | 2.3 / 1.1 | 0.046, 0.038, 0.037 | 0.047, 0.037, 0.036 | 0.057, 0.052, 0.052 | not run |

Averaged over the three sets, pieces are level with real triangles at 574 and 306,380 triangles and 3% worse at the two
sizes between; single sets differ by -3% to +6%. In the dark room alone, which is lit only through the hole, they are
19% worse in the plain room (nearly all of it from one of 2,048 points in the set looked at, 2 cm behind a fallen block; the
typical error there is 7.9% against 7.8%) and between level and 6% worse in the rough ones. Triangles see the gate's opening within 5% from 2 cm up, pieces within 8%.

**Finer solid voxels.** 5 cm voxels hold about four times as many voxels at a quarter of the bytes each, so about equal
memory if packed (an estimate; our version is not packed). At an equal number of rays their error is about 1.6 times that of
the 10 cm pieces in both rooms; their light pass is faster, 0.25 to 0.32 against 0.7 ms. Of the gate's 0.042 / 0.084 / 0.126 m2 they
see 0.018 / 0.053 / 0.088, and nothing at 2 or 5 cm.

**Verdict.** Worth it when several things need the surface at once, fog openings above all: cheaper than our triangle tree at
almost the same light. Not worth it for light alone, where triangles are cheaper and at least as accurate.

Limits of the race: one room; our own tree in a WebGPU shader, no ray-tracing hardware; 16 segments a face is our choice and
sets most of the lead; both sides reuse a neighbouring segment's answer; the refit is timed on a freshly built tree, and a
tree refitted for long through a collapse would trace slower; the tree is built for one state, so the triangle version was
not followed through a break; the time to rebuild solid voxels alone was not measured. Rough-room times were taken before the
drop lift was added and before the blocks collided with the furniture; one plain set repeated afterwards gave the same errors (0.027 and 0.026).

## Where it breaks

- **Eight pieces are not always enough.** While blocks tumble over each other, 14 to 82 triangles in a frame found no place at
  worst, almost all of them on loose blocks because the fixed scene goes first. At rest none is lost in the plain room and 0 to 4 in the rough ones.
- **Pieces fitted to a rough surface are not watertight.** They meet with small steps, so drops still get pressed into a
  rough floor or wall under falling blocks. The way out in step 4 brings them back within a few frames; it is a repair, not a seal.
- Wide openings read 5% to 8% too small, and gaps under 1 cm close.
- Falling blocks do not push the air, and water neither blocks nor bounces light. The blocks fall on the CPU and the
  water does not move them.
- Light in the dark room is blotchy for the first seconds after a break.
- Memory: 1.8 MB for the cells and about 8 MB of working space for the rebuild.
- One small room. No comparison with ray-tracing hardware, or with a separate best structure for each of light, fog and water.

## What is not new

Turning triangles into voxels on the GPU for smoke around moving characters (Llamas 2007), several planes in a cell
for fluids (Han, Chiodi and Desjardins 2024), open face shares, particle-and-grid water and voxel-traced bounced light
are all established. Three searches (titles and abstracts) did not find one rebuilt set of cut planes serving light,
smoke and water together. Not found is not the same as new.

Repeat the race with `?test=1` and `await test.rivals('broken')` or `await test.speeds()`; add `&edge=0.2`, `0.1` or `0.05` for the
rough rooms and `&fine=2&rays=2` for 5 cm voxels.

Repeat the figures with `shared-room.html?w=1280&h=800&test=1`, then `await test.rivals('broken')`, `test.race()`, `test.stress({seed:1})`, `test.gateArea()`,
`test.leaks({frames:1800})`, `test.settle()` or `test.times(1280, 800)` in the console. `gateArea` counts 0 for a shut gate.
