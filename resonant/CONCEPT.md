# Resonant surfaces

Demo: `http://localhost:8123/resonant/` (Babylon.js on WebGPU). First raw-WebGPU demo: `resonant/v1.html`.

## The method in plain words

A model is a list of wave packets. Each packet sits on the surface, faces outward and carries a short wave
along its normal. Summed, the packets form a complex field. The surface is where that field's phase is zero
and its strength is above a threshold: where the waves agree. Nothing is stored as triangles.

- A ripple is a phase shift. Striking the surface changes packet phases; the packets never move.
- Scrambling phases (low coherence) makes the surface tear and dissolve, with every packet still in place.
- A ping from the viewer returns as echoes that are added as waves, so depth shows as interference bands.

## Core maths

Packet i has position `x_i`, unit normal `n_i`, lateral size `s_t`, thickness `s_n`, phase `phi_i`, sharpness `p_i`.
With `d_i(x) = (x - x_i) . n_i` and Gaussian envelope `a_i(x)`:

```
psi(x) = [ sum_i a_i e^{p_i d_i} e^{i(K d_i + phi_i)} ] * [ sum_i a_i ] / [ sum_i a_i e^{p_i d_i} ],   K = 2 pi / wavelength
surface: Im psi = 0 and Re psi > threshold
```

- `p_i = 0` is a plain symmetric wave: neighbouring faces blend and edges round off.
- `p_i > 0` lets the outermost face set the phase (a soft maximum), giving a crease on outward folds; `p_i < 0` does the same for inward folds.
- `p_i` is set per packet from its neighbours: full on flat faces and folds, zero where the surface curves.
- Phase lock: each `phi_i` is adjusted so the summed phase, not just the packet's own, is zero at its centre.

The field is summed on the GPU into a 160^3 grid by a compute shader and ray marched, stepping by `phase / K`.

## Second render path: packets draw themselves

Switch: "Packets draw themselves" in the demo. No rays through a volume, no 3D grid, no re-sum when packets change.

1. **First depth.** Every packet draws a small disc on its own zero-phase plane (`d_i = -phi_i / K`). The nearest
   disc gives a first depth `t0` per pixel.
2. **Wave sum.** Every packet draws its footprint and adds its wave, evaluated at the point `o + t0 r`, into the
   pixel with additive blending: `sum g_i e^{i theta_i}`, `sum g_i`, `sum a_i`, `sum g_i n_i`, `sum g_i colour_i`.
3. **Step.** With `psi` the normalised sum and `theta = arg psi`, the depth moves to
   `t1 = t0 - theta / (K s)`, where `s = r . (sum g_i n_i) / |sum g_i e^{i theta_i}|` is the rate at which the summed
   phase changes along the ray.
4. **Confirm.** Steps 2 and 3 run once more at `t1`. The pixel is drawn only if the waves there agree in strength
   (`|psi| > 0.3`), their phase is within 0.5 rad of zero, and the ray is not grazing.

Measured against a CPU march of the exact field along the same pixel rays (7,000 random rays, 1280x800;
distances as % of model size):

| Model | Median | 95th percentile | RMS | Worst | Missing pixels | Extra pixels |
|---|---|---|---|---|---|---|
| Figure, 11,047 packets | 0.006% | 0.19% | 0.26% | 4.3% | 0.5% | 0.5% |
| Torus knot, 15,928 | 0.006% | 0.011% | 0.014% | 0.37% | 0.6% | 0% |
| Cube, 5,964 | 0.001% | 0.019% | 0.03% | 0.59% | 2.8% (+1.3% landing on another face) | 0.2% |
| Figure at 3,000 packets | 0.013% | 0.13% | 0.12% | 1.3% | 1.0% | 1.3% |

Without the confirm round: RMS 0.30% / 0.05% / 0.09% and ragged cube edges, because a disc overhanging an edge
still passes a test made at the first guess.

GPU time per frame, sum of all passes (timestamp queries averaged over 90 frames; timer step about 0.07 ms):

| | Rays through the grid | Packets draw themselves | Re-sum grid after any change |
|---|---|---|---|
| Figure, 1080p | 0.10 ms | 0.38 ms | 0.4 to 0.6 ms |
| Figure, 4K | 0.25 ms | 1.33 ms | same |
| Knot, 1080p | 0.14 ms | 0.82 ms (0.41 without the confirm round) | 0.9 to 1.2 ms |
| Knot, 4K | 0.44 ms | 2.89 ms | same |

Reading: for a still model the grid path is 4 to 7 times faster. While the surface is changing every frame
(ripples, dissolving) the grid path pays the re-sum as well, and at 1080p the new path is then the cheaper one
(0.38 against 0.5 to 0.7 ms on the figure, 0.82 against 1.0 to 1.3 ms on the knot); at 4K it is not.
Almost all the cost is the two wave-sum passes: about 26 overlapping footprints per pixel, each written to three targets.

What it gains: no 160^3 grid, so no fixed scene bounds and no grid-limited detail; changes cost nothing extra.
What it costs: eight screen-sized half-float targets (141 MB at 1080p, more than the grid's 47 MB, and not yet
trimmed); only one surface per pixel, so where the nearest disc fails the test the surface behind it is lost
(notches at cube edges seen edge-on) and a dissolving model shows background, not its far side; no echo view yet.

Closest prior work (from memory, not re-checked this round): the three-pass structure is that of surface splatting
(Zwicker et al. 2001; Botsch et al. 2005: visibility pass, attribute accumulation, normalisation). What differs is
what is accumulated: complex waves whose summed phase sets the depth and whose agreement decides whether the pixel
exists, in place of averaged attributes. Complex-valued splats that add as waves exist for holographic display
(Complex-Valued Holographic Radiance Fields) and coherent sensors (Dirichlet Splatting); neither uses the sum to
define an opaque surface. Not searched specifically yet.

## What is and is not new

Not new: phase of summed Gabor kernels (procedural phasor noise); blending oriented points into an implicit
surface (implicit moving least squares, RIMLS for sharp features); log-sum-exp smooth maximum; Gabor-kernel
scene representations (Gabor Fields, 3DGabSplat); finite-speed pulses (transient rendering); complex-valued
splats (holographic radiance fields, Dirichlet splatting).

Not found in the searches so far: ripples as phase shifts of the geometry-defining packets; coherence as
solidity; an echo interference picture from a wave-defined scene; the combination in one renderer.

## Measured

See PAPER_NOTES.md at the repository root for the full list. Headlines:

- Figure, 11,047 packets: 0.47% RMS surface error, no holes. Torus knot, 15,928 packets: 0.04%.
- Cube edge cut back 4.8% without sharpness, 0.4% at sharpness 50.
- GPU time 0.13 to 0.20 ms a frame at 1080p regardless of packet count; triangles are under 0.07 ms up to
  200,000 triangles and 1.1 ms at 2 million.
- Packet file 16 bytes a packet; round trip changes nothing measurable.

## Where it breaks

- Surfaces closer than about half a wavelength fuse.
- Coarse detail levels tear unless the wavelength grows with packet size.
- The fixed grid bounds scene size and uses 47 MB of GPU memory.
- A small pit where an inward corner meets an outward one. glTF import is untested.

## Verdict

Slower than triangles for ordinary static scenes. Its case is behaviour that triangles need extra systems
for: seamless fusion, ripples anywhere, dissolving, detail from one slider, and one field that could also
drive sound and touch (not built).
