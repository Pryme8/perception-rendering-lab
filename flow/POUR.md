# Pouring water through a Tesla valve

Page: `flow/pour.html`. Checks: `flow/pour-check.html`. Solver: `flow/pour-flow.js`. Scene: `flow/pour-scene.js`.

Two of the same valve stand under equal tanks and start empty. The gates open; on the left the easy way is down, on the
right the hard way. The page counts the water that has left each valve. "Keep it running" drains the basins and brings
the water back in above the tanks.

## Method

- The water is particles only, with no grid and no box. The walls are shapes: hulls of two circles and boxes, given by
  their support functions, the same plan as in the full pipe but with open ends.
- Weakly compressible smoothed particle hydrodynamics. Density follows the motion and is evened out by diffusion
  (Molteni and Colagrossi 2009; the form that leaves still water alone is from Fourtakas and others 2019). Tension control
  and particle spreading are after Sun and others (2017), walls after Adami, Hu and Adams (2012). Citations are from memory.
- Surface tension follows the bend of the surface, averaged over neighbours. Its strength is one number, set so that a
  swinging drop keeps the exact period.
- The picture: each particle leaves its weighted place in a plane; the surface is where the mean place of its surroundings
  lies a set distance away (Zhu and Bridson 2005). A ray through the glass then walks the block's depth.
- All of this is established. Nothing here is claimed as new.

## Measured

RTX 5080, Chrome's WebGPU, one run each. Lengths in channel widths, gravity 1, Re = sqrt(g w) w / viscosity.

| Check | 24 particles a width | 36 | Should be |
|---|---:|---:|---|
| Still water, pressure error over depth | 3.7% | 0.8% | 0 |
| Standing wave, period, no tension | 0.985 | 0.988 | 1 |
| Standing wave, period, with tension | 1.000 | 0.938 | 1 |
| Swinging drop, radius 0.6, period (sets the strength) | 1.015 | 1.021 | 1 |
| Swinging drop, radius 0.4, period | 1.037 | 1.020 | 1 |
| Pressure inside the drop, radius 0.6, over the exact value | 0.95 | 0.91 | 1 |
| Dropped water at rest, level | 0.255 | 0.258 | 0.25, a little more where it beads |

Free fall is within 0.3%. A jet through a slot in a tank floor passes 0.674, 0.648, 0.634 and 0.626 of the frictionless
flow at depths of 3, 5, 8 and 12 slot widths. Theory without gravity in the jet is 0.611, which the deeper tanks approach.

The two valves, time until half of the water is through (in the page's 8 mm channel one unit is 0.029 s):

| Particles a width | Easy way | Hard way | Ratio |
|---:|---:|---:|---:|
| 16 | 11.65 | 18.26 | 1.57 |
| 24 | 11.91 | 18.70 | 1.57 |
| 28 (the page) | 12.03 | 20.90 | 1.74 |
| 32 | 12.02 | 20.00 | 1.66 |

The hard valve also keeps some water for good, in pools at the bottom of its loops. Kept running, the easy valve passed
1.3 times as much over 60 units. No particle was lost, left the walls or turned into a non-number in any final run; at 32 a
width the speed limit was used 18 times. The page's counters agree with a direct count of the particles.

Cost on the page (22,100 particles of water): 0.064 ms a step and 0.2 ms for the picture. At 60 frames a second and the
default speed that is 57 steps, so about 3.9 ms a frame (worked out, not measured at that rate).

## Limits

- The flow is flat: the same at every depth. In a full pipe the flat flow overstated the valve about twice, so the ratios
  above are probably too large for a real block. They have not been compared with any experiment.
- The liquid is about 7 times as thick as water in an 8 mm channel, its surface tension about that of water. Thinner
  liquid moves in finer detail than the particles can follow.
- There is no air. Real loops would trap bubbles and glug.
- Surface tension still feeds a little energy into the surface: free drops swing on for longer than they should, waves in
  much thinner liquid can grow, and water at rest keeps a ripple of about a quarter of the particle spacing.
- There is no tension within reach of a wall, so water neither wets nor beads on glass as it really would.
- The picture makes thin streams and drops round; the simulation does not know about that.
