# One set of cells for light, smoke and water

`resonant/shared-room.html`: a water tank and a dark room with a wall of loose blocks between them. Knock a hole in
the wall and sunlight, fog and water all come through it, because all three read the surface from the same buffer,
which is rebuilt from the triangles on the GPU every frame. Measured 2026-12-29 on one machine (RTX 5080, WebGPU).

## How it works

Space is a grid of 96 by 40 by 48 voxels of 10 cm. A voxel holds up to four flat pieces of surface of 64 bits each:
normal, offset, which eighths of the voxel the piece covers, colour, and which neighbouring pieces cut it off.

1. **Rebuild** (`shared-cells.js`). Triangles mark the voxels they touch; occupied voxels are counted and packed; large
   triangles take a slot first, small ones join a piece in nearly the same plane; each piece is averaged over the
   triangles nearest to it; a piece that lies at least 92% on one side of a neighbour is cut there.
2. **Light.** Eight rays a piece walk the voxels and stop at the pieces. Light from the frame before is found again by
   place and plane, so it survives the rebuild.
3. **Fog.** Sixteen short segments between neighbouring voxel centres give the open share of every voxel face. Air
   pressure uses these shares, and fog moves only by what crosses each face.
4. **Water.** 166,608 particles with a pressure solve on the same grid and the same open faces; each drop is stopped
   by the pieces it would cross.

## Results

GPU time while the wall comes down (574 triangles, 37,176 occupied voxels, 41,591 pieces), median of three runs, runs
within 3%:

| ms a frame | rebuild | light | fog | water | picture | all |
|---|---|---|---|---|---|---|
| 1280 by 800 | 0.99 | 0.63 | 1.09 | 0.38 | 0.52 | 3.61 |
| 1920 by 1080 | 1.00 | 0.62 | 1.10 | 0.38 | 0.80 | 3.91 |

Bounced light at 2,048 surface points against paths traced among the exact boxes (128 seeds of 16 paths; noise 0.009 to 0.010, mean
light 0.32 to 0.33). "Solid voxels" is the same renderer with every occupied voxel as a full cube:

| | RMS, cut pieces | RMS, solid voxels | sun or shade wrong, pieces / voxels |
|---|---|---|---|
| Wall closed | 0.027 | 0.037 | 0% / 0.8% |
| Sluice up | 0.023 | 0.034 | 0% / 0.9% |
| Wall broken | 0.029 | 0.042 | 0.15% / 1.2% |
| Wall broken, other points | 0.030 | 0.047 | 0.10% / 1.2% |

With the wall broken, the typical (median) error in the dark room is 7% with pieces and 20% with solid voxels, and the
dark room is 6% too dark. In the closed dark room, where the right answer is none, 0.0002 gets in (solid voxels 0.004).

| | cut pieces | solid voxels |
|---|---|---|
| Drops through the closed wall with its 2 cm steel gate | 0 of 166,608 in 30 s | 0 in 10 s |
| Fog through it | about a millionth of what the tank holds, 30 s | 0 in 10 s |
| Gate 10 cm open: drops through in 10 s | 12,734 | 0 |
| Open area seen, true 0.042 / 0.084 / 0.126 / 0.164 m2 | 0.044 / 0.084 / 0.125 / 0.148 | 0 / 0.03 / 0.06 / 0.09 |

After the wall opens, light in the dark room is at 72% of the right brightness after 16 frames, 88% after 32 and 95%
after 64.

The same builder on all 262,267 triangles of Sponza (`plane-cells.html`, `pc.gpuPlanes()`): 2.9 ms, light error 0.035,
between the plain discs (0.044) and the three-second fit on the CPU (0.025).

## Where it breaks

- **Four pieces are not always enough.** Where more surfaces meet in a voxel, one is lost and water finds the gap. The
  room leaves out faces that lie flat against another solid; without that its corners leaked. About 25 triangles a
  frame found no slot while the wall fell.
- 279 drops (0.17%) were lost in 20 s after the break, pressed into the floor by falling blocks.
- Small gaps close: with the gate 2 cm open the cells see it as shut.
- Falling blocks do not push the air, and water neither blocks nor bounces light. The blocks fall on the CPU and the
  water does not move them.
- Light in the dark room is blotchy for the first seconds after a break.
- Memory: 1.6 MB for the cells and 7 MB of working space for the rebuild. Solid voxels need far less, so a finer grid
  of solid voxels at equal memory would be a fairer rival; it was not tried.
- One small scene made of boxes. No comparison with a triangle tree, with ray-tracing hardware or with separate
  structures for light, smoke and water, so nothing here says it is faster than those.

## What is not new

Turning triangles into voxels on the GPU for smoke around moving characters (Llamas 2007), several planes in a cell
for fluids (Han, Chiodi and Desjardins 2024), open face shares, particle-and-grid water and voxel-traced bounced light
are all established. Three searches (titles and abstracts) did not find one rebuilt set of cut planes serving light,
smoke and water together. Not found is not the same as new.

Repeat the figures with `shared-room.html?w=1280&h=800&test=1`, then `await test.light('broken')`, `test.gateArea()`,
`test.leaks({frames:1800})`, `test.settle()` or `test.times(1280, 800)` in the console. `gateArea` counts 0 for a shut gate.
