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
