# Flow through shapes, without a grid

Folder `flow/`. Page: `flow/index.html` (a Tesla valve, both directions at once). Measuring page: `flow/check.html`.

## What it is

A Tesla valve is a channel with no moving parts that lets a fluid through easily one way and holds it back the other
way: loops beside the channel catch the stream and turn it against itself. The page shows the same valve twice with
the same flow in opposite directions, as dyed water or as smoke in air, and prints the pressure each one needs.

- **The fluid is particles only.** Each particle finds its neighbours through a hash of its position. There are no
  stored cells and no box around the fluid. Along x the channel repeats, so what leaves at one end comes in at the other.
- **The walls are shapes.** Every wall piece is the hull of two circles, known by its support function
  (`valve-shape.js`), and the channel is all outer pieces minus all islands. The same description drives the flow and
  the picture of the glass.
- **Water and air are one simulation.** In a closed channel at these speeds they obey the same equations; what counts
  is the Reynolds number. The page converts it to speeds and pressures for an 8 mm channel. Only the tracer differs:
  thin streaks of dye that hardly spread, or a band of smoke.

## Method

Smoothed particle hydrodynamics in the transport-velocity form of Adami, Hu and Adams (J. Comput. Phys. 241, 2013,
[doi](https://doi.org/10.1016/j.jcp.2013.01.043)), written for WebGPU compute, in two or three dimensions from one
source. A uniform push along the channel is adjusted each step so that the flow rate stays constant; its mean is the
pressure drop per length. The method is established and nothing in it is claimed as new.

The picture adds up soft dots for the particles and divides by their weight, so a line of sight gets the mean dye
along it; the channel walls come from the shapes, not from the particles, and are sharp. Dyed water only absorbs
light. Smoke gets light from one direction with a simple shadow; that part is a look, not a measured scattering.

## Measured

RTX 5080, Chrome's WebGPU, one run each, `flow/check.html`. Lengths in channel widths, speeds in mean channel speed,
Re by channel width. "Ratio" is the pressure needed the hard way over the easy way at the same flow.

Known answers:

| | Particles across the channel | Pressure drop against the exact value | Speed profile, relative RMS |
|---|---:|---:|---:|
| Flat channel, Re 10 | 16 / 32 | 0.989 / 0.997 | 0.5% / 0.13% |
| Square pipe, Re 10 | 14 / 20 | 0.970 / 0.985 | not measured |

At Re 25 the flat valve gives a ratio of 1.01, where a slow flow must give 1.

The valve with full depth, 2.1 times as deep as wide like the laboratory device of Nguyen, Abouezzi and Ristroph
(Nature Communications 12, 2884, 2021, [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC8128925/)), 14 particles across:

| Re | Easy way | Hard way | Ratio | The experiment |
|---:|---:|---:|---:|---|
| 50 | 0.256 | 0.282 | 1.10 | close to 1 up to about 100 |
| 150 | 0.132 | 0.210 | 1.59 | switches on between 100 and 300 |
| 300 | 0.106 | 0.225 | 2.12 | about 2 |
| 600 | 0.097 | 0.221 | 2.29 | about 2 up to 1,500 |

With 18 particles across (276,000 in all) the ratio at Re 300 is 2.23 instead of 2.12.

The flat valve (no front and back walls), 32 particles across:

| Re | 25 | 50 | 100 | 200 | 300 | 500 | 800 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ratio | 1.01 | 1.08 | 1.75 | 3.41 | 3.91 | 4.54 | 5.09 |

So the flat flow shows the effect but overstates it about twice. Doubling the sound speed at Re 300 changes the ratio by
1% (3.94). At Re 200 it is 3.47, 3.41 and 3.72 with 24, 32 and 48 particles across; at Re 500 it is 4.73, 4.54 and
5.58, so the higher flat values are not settled numbers.

Cost: a step takes about 0.1 ms for 23,000 particles in the flat valve and 0.7 ms for 61,000 (plus 58,000 in the walls)
in the deep one. The page runs both flat valves, 70,096 particles, at 4.5 ms a frame with 12 steps, and 9 MB or less.

## Limits

- The comparison with the experiment is of the trend and the size, not a reproduction: the channel plan is our own, theirs
  is Tesla's; ours repeats for ever, theirs is a finite device with ends; their Reynolds number uses the hydraulic diameter
  (0.89 of the width).
- Full depth on the page is coarser (14 across) and slower than real time. The numbers printed there are for its own depth
  of one width, and settle over some seconds.
- At Re 500 and up in the flat valve single particles reach speeds that are not physical, near the sharp island tips, and
  with 48 across up to 3 of 50,000 sat inside a wall at the end of the run.
- The channel here is always full; pouring water with a free surface is a separate page ([POUR.md](POUR.md)). No heat, no buoyancy, no smoke settling.
- The neighbour search has no box, but the channel does repeat along x.
- Particle methods of this kind are common in engineering; no search was made on driving their walls by support functions.
