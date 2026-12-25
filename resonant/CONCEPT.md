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

## Two wavelengths

Switch: "Second, longer wave" in the demo; it acts in the packets-draw-themselves path only.

Every packet emits a second wave 2.5 times longer, with the same envelope, the same weights and the same
displacement (`theta2_i = theta_i / 2.5`). It rides in two spare channels of the wave sum, so it adds no pass and
no target. With `e` the distance by which a depth sits outside the surface:

- Short wave alone: `e = theta1 / K1`, known only up to a whole number of short wavelengths.
- Both present: the long wave picks the whole number, `e = theta1/K1 + lambda1 round((theta2/K2 - theta1/K1) / lambda1)`.
- Short wave broken up (packets too sparse for it): the long wave answers alone, `e = theta2 / K2`.

Measured against the source triangles, ray by ray (5,000 random rays at 1280x800, of which about 660 hit the knot
and 290 the figure, so percentages carry roughly 1 to 3 points of noise). "Stretched" is one wave at 2.5 times the
length, which also thickens each packet's shell because thickness is tied to wavelength.

| Missing pixels | One wave | Two waves | One wave, stretched |
|---|---|---|---|
| Knot, 15,928 to 1,500 packets | 0.3 to 1.7% | same | 50% at 1,500 |
| Knot, 700 | 15.9% | 6.8% | 53% |
| Knot, 300 | 62.7% | 29.5% | 93% |
| Figure, 11,047 to 1,500 | 1.0 to 2.4% | same | 10% at 1,500 |
| Figure, 700 | 12.2% | 1.0% | 8.7% |
| Figure, 300 | 59.9% | 8.7% | 10.1% |

- Where one wave already works, the second changes nothing: median distance to the mesh is the same to three figures.
- At coarse levels it removes a half to nine tenths of the holes, and it beats simply stretching the wave,
  because the long wave keeps the short wave's thin shell and so does not fuse neighbouring surfaces.
- It costs extra pixels around outlines: 4.9% to 8.0% on the figure at 700 packets, 3.5% to 17.4% at 300.
- GPU time is unchanged within noise (knot, 1080p: 0.81 ms with it, 0.82 ms without).

Not tested: ratios other than 2.5;
the second wave in the grid path, where it would need a second 3D texture.

### Can the two waves agreeing replace the confirm round? No (measured)

Test added (`rs.match`, off by default): with one round only, where both waves are strong, reject the pixel unless
the long wave's depth and the short wave's depth match to within a limit (radians of the short wave). Checked
against the exact field, 7,000 rays at 1280×800, two waves on, full detail.

| Model (rays on surface) | Confirm round | One round | One round + agreement, limit 0.3 to 1.0 |
|---|---|---|---|
| Figure (400): RMS / worst / extra | 0.14% / 1.4% / 0.75% | 0.30% / 2.5% / 1.75% | 0.30% / 2.5% / 1.5 to 1.75% |
| Knot (932): RMS / worst | 0.014% / 0.37% | 0.048% / 1.29% | 0.048% / 1.29% |
| Cube (2,391): RMS / worst / extra | 0.033% / 0.63% / 0.25% | 0.092% / 3.5% / 1.84% | 0.092% / 3.5% / 1.84% |

At limits of 0.03 rad and above the test rejects nothing. Tightened further it removes good pixels first: on the
cube, limit 0.003 gives 16% holes while the worst error stays 3.5% and extra pixels stay at 1.6%.

Why (inferred from the construction, consistent with the numbers): both waves are summed from the same packets
with the same weights and the same displacements, so at a wrong first guess they are wrong together. Their
disagreement measures how incoherent the sum is, not how far the guess is from the surface. An independent check
needs a second sample position, which is what the confirm round is. Adding the test on top of the confirm round
changed nothing either.


Prior work (from memory, not searched): choosing the fringe of a short wavelength with a longer one is standard
in two-wavelength interferometry and in multi-frequency phase unwrapping for depth cameras. Its use to keep a
packet-defined surface whole at coarse detail was not found in the earlier searches, which did not target it.

## Production gaps: first trims and soft outlines (2026-12-24)

Self-drawn path, two waves on, confirm round on. Small samples (400 to 2,400 surface rays); GPU times vary by
about a fifth between runs.

**Skipping packets that face away from the eye in the wave sum** (`rs.cull`, cosine limit; off by default).
GPU time for all passes at 1280×800, and error against the exact field:

| Model | Off | Limit 0.3 | Effect on accuracy |
|---|---|---|---|
| Figure | 0.34 ms | 0.21 ms | RMS 0.14% to 0.20%, worst 1.4% to 2.9% |
| Knot | 0.50 ms | 0.40 ms | none measurable |
| Cube | 1.16 ms | 0.87 ms | extra pixels 0.25% to 2.5%, RMS 0.03% to 0.08% |

Left off by default because of the cube: the skipped packets were helping reject overhang at edges.

**Depth buffers** were briefly single channel (56 bytes a pixel); they are four channels again (68 bytes a pixel, 141 MB at 1080p, computed) because they now also carry the object number and the split light depth.

**Soft outlines: tried and removed.** Coverage from the surface-test margin softened about half the cube's
outline and 7 to 15% of curved outlines at no GPU cost, but the owner judged the edges worse; smoothing is left
to a post-process.

## Edge discs cut at the fold (2026-12-24)

Cause of the bites along box edges in the self-drawn path: a disc from one face hangs past the edge and covers the
face behind it. Of the cube's missing pixels, two thirds had a corrected depth in front of the true surface.
Fix: at build time each packet beside an outward fold stores the plane of the face round the corner (two at a
corner); its disc is discarded past that plane (slack 0.1 disc radii). Packet record on the GPU grows from 16 to
24 floats; the file is unchanged.

Cube, 12,000 rays against the exact field (8,125 on the surface), 777×949:

| | Before | After |
|---|---|---|
| Missing pixels | 2.09% | 1.56% |
| of which in front of the true surface | 101 rays | 1 ray |
| Drawn on the wrong layer | 0.55% | 0.20% |
| RMS error | 0.139% | 0.044% |

The remaining missing pixels fail the first-stage test (not yet diagnosed; likely grazing outline pixels).
Inward folds and curved creases are not handled.

## Shadows (2026-12-24)

The packets draw themselves once more from a point light: discs, wave sum, phase step, and a confirm round, at
1024×1024. The result is the distance from the light to the first surface; the final pass compares against it
with four blended taps and a margin of 0.02. Self-drawn path only.

Share of surface pixels whose shadow state differs from the source mesh (ray from the true point to the light):

| Model (surface rays) | Wrongly lit | Wrongly shadowed |
|---|---|---|
| Cube (2,373), no confirm round | 0.00% | 6.95% (teeth cast by discs hanging past edges) |
| Cube, confirm round | 0.00% | 0.30% |
| Knot (894), confirm round | 1.69% | 0.45% |
| Knot, discs only (no wave sum), earlier light setup | 1.94% | 0.97% |

Measured before the edge-disc cut above, which should also help; not re-measured. Figure numbers were spoiled by
the camera being moved during the run. Light passes cost 0.33 to 1.2 ms at 1024×1024 with the confirm round
(knot 0.44 ms, cube 1.2 ms), about the cost of the camera passes again. A slope-scaled margin was tried instead
of the confirm round: it cut the cube's teeth to 1.8% but raised wrongly lit pixels on the knot from 1.7% to 6%.

## Collision from the wave sum (2026-12-24)

`contact(x, y, z)` runs the same sum on the CPU and returns the distance outside the surface (phase / K), the
outward direction (weighted normals) and the strength, or nothing when the strength is under the threshold.
Checked at 500 fresh surface points per model, offset along the true normal by a fraction of the wavelength:

| Model | Distance error (RMS), on surface to ±0.25 λ | Direction error | No answer beyond |
|---|---|---|---|
| Knot (λ 0.2) | 0.04 to 0.06% of model size | 0.5 to 0.9° | +0.4 λ outside |
| Cube (λ 0.2) | 0.03 to 0.05% outside; 0.16 to 0.66% inside (worst 4.4% near edges) | 0 to 7° | +0.4 λ outside, -0.4 λ inside |
| Figure (λ 0.13) | 0.22 to 0.70% (worst 6.9%, where limbs meet) | 4 to 10° | +0.4 λ outside |

4 to 13 microseconds a query in JavaScript. The limit is the thin shell: farther than about 0.4 wavelengths from
the surface there is no answer, so fast or deep objects need swept queries or a remembered contact.

**Dropping ball scene.** A ball and a slab as one packet set. The slab's field is the collider: the ball asks
`contact` at points below its centre, leaving out its own packets. The ball is a single soft body with one squash
amount (height scaled by s, width by 1/√s); hardness is its spring stiffness, density sets its mass. Ground
height found through the field matched the mesh to within the 7 printed digits (difference under 1e-7 after
settling). Smallest s on first impact, drop of about 1.26 units, ball radius 0.345:

| Stiffness | Density | Smallest s | Resting s |
|---|---|---|---|
| 40 | 8 | 0.30 (the limit) | not settled in 3 s |
| 316 | 2 | 0.69 | 0.98 |
| 6,310 | 2 | 0.93 | 1.00 |

This is a one-number squash, not per-packet soft-body physics: no bulge at the contact patch, no volume
solver, no rotation or sideways motion. Moving packets work only in the self-drawn path, which needs no re-sum.

## Separate objects and finer light depth (2026-12-24)

- **Objects are summed apart.** Each packet carries an object number; the disc pass writes it beside the depth and
  the wave sum skips packets of any other object. Where the ball rests on the slab the two no longer blend into
  one surface (checked by eye on the dropping-ball scene only). Fusion is now a choice: give two things the same
  number and they merge as before.
- **Light depth split in two.** Half floats hold about three digits, so at a light distance of 6 the stored depth
  stepped by 0.004 to 0.008. The final light pass now stores the depth as a multiple of 1/32 plus the remainder.
  After both changes and the edge-disc cut, against the source mesh: cube (5,436 surface rays) 0.00% wrongly lit,
  0.00% wrongly shadowed, 1.40% missing, 0.31% wrong layer; knot (1,027) 1.57% wrongly lit, 0.29% wrongly shadowed.
  Whether the visible banding is gone was not checked against a reference picture.

## Each face settled by its own packets (2026-12-24)

Cause of the remaining wobble at box edges: near a fold the two faces' waves were summed together, which bent the
crease line and smeared colour across it. Three changes, self-drawn path only, models with creases only:

- The disc pass writes the winning disc's facing direction beside the depth. In the wave sum, a packet facing
  more than about 40 degrees away (cosine under 0.77) still adds to the strength but not to the phase, normal
  or colour.
- A second phase lock is computed for that own-face sum (`phaseOwn`) and used when packets draw themselves.
  Without it the error got slightly worse (RMS 0.14% to 0.15%), because the old lock compensated for the blend.
- The strip of disc kept past a fold (0.06 disc radii) is pushed back in depth, so it only fills cracks.

Cube against the source mesh, camera looking down at three faces, 15,000 rays (11,959 on the surface):

| | Blended sum | Own-face sum |
|---|---|---|
| Missing pixels | 0.58% | 0.01% |
| Extra pixels | 0.00% | 0.10% |
| RMS error | 0.140% | 0.002% |
| 95th percentile error | 0.269% | 0.003% |
| Worst error | 1.52% | under 0.01% |

From the default camera, where the top face is seen almost edge-on, the cube still loses 1.28% of its pixels and
has a worst error of 2.5% (6,000 rays): the grazing-angle test drops that face. Knot unchanged (RMS 0.084% both
ways). Figure not affected (creases off). GPU time not measurably changed (cube 1.32 ms for all passes at
777×949, one run). The on-screen "surface error" readout and `contact()` use the blended sum with the own-face
phases while this path is showing, so they are slightly off near folds; not measured.
Smooth fusion of touching parts of one object is lost at folds sharper than about 40 degrees.

## Shared edges under ripples, cracks, and faces seen edge-on (2026-12-24)

- **Faces keep their shared edge when struck.** With each face settled by its own packets, a ripple moved the two
  faces apart at a fold. The edge cut now moves with the neighbouring packet's displacement, so the faces meet at
  the intersection of the two displaced planes. Checked by eye on a dented cube corner (gap before, joined after);
  no number.
- **Cracks along creases.** Discs beside a fold are 1.6 times wider (they are cut at the fold anyway).
- **Faces seen almost edge-on.** Discs are drawn down to a facing cosine of 0.004 (was 0.02) and flat-faced
  built-in models use a grazing limit of 0.008 (was 0.08; curved models keep 0.08, since on the knot the lower
  limit raised RMS error from 0.082% to 0.098%).

Cube against the source mesh, 20,000 rays per view, ripples cleared:

| View | Missing | Extra | Wrong layer | RMS error | Worst |
|---|---|---|---|---|---|
| Looking down at three faces | 0.000% | 0.13% | 0.000% | 0.0015% | under 0.01% |
| Default camera, top face almost edge-on | 0.000% (was 1.19%) | 0.24% | 0.26% | 0.086% | 4.99% |
| From above and behind | 0.000% | 0.26% | 0.000% | 0.039% | 3.15% |

The large worst-case errors are along rays that skim a face. Lowering the smallest slope the depth step trusts
(0.04 to 0.004) changed nothing, so the cause is not that floor; not diagnosed further. Presumed, not shown: a
small error across the surface is stretched along a skimming ray. Knot (0.82% missing, RMS 0.082%) and figure
(2.59% missing, RMS 0.197%) are unchanged by this round. Ripples in this path move the surface but do not change
its shading, because normals come from the packets.

## Materials, light and mist, first round (2026-12-24)

Self-drawn path only; the grid path is unchanged. All of this is standard shading applied to the surface the waves
resolve; none of it is claimed as new. The part specific to this renderer is that shadows and light shafts come
from the packets' own light-view passes.

- **Materials per object.** Roughness, metal and glow for objects 0 and 1, chosen by the object number carried
  with the depth. Highlights use a microfacet (GGX) term; metals tint their reflection with their colour.
- **Reflection.** A plain procedural sky, sharper on smooth surfaces. Objects do not reflect each other.
- **Glow.** Adds the surface's own colour; it does not light anything else.
- **Mist with light shafts.** The final pass walks 24 steps from where the ray enters the volume to the surface,
  asking the light's depth picture at each step whether that point of air is lit. A shadowed object leaves a dark
  shaft through the mist. Density fades to zero towards the volume's edge.

Checked by eye on the dropping-ball scene (metal ball with highlight and sky tint; shaft from ball to ground).
GPU time at 777×949, ball scene, shadows on, one run: final pass 0.013 ms without mist, 0.103 ms with mist at
0.6; camera passes 0.61 ms; light passes 0.81 ms.

Not built: see-through surfaces, reflections of the scene itself, more than one light, materials per packet
or in the packet file, volumes made of packets, shading of ripples in this path.

## See-through surfaces and smoke (2026-12-24)

Self-drawn path only. Both are checked by eye on the dropping-ball scene; neither has an accuracy number.

- **See-through, with no extra passes.** The first-depth pass gives up every other pixel of the see-through object
  (a checkerboard), so those pixels settle on whatever lies behind it. The wave sum already keeps objects apart,
  so each pixel resolves one layer cleanly. The final pass reads a pixel and its four neighbours: the ones that
  belong to the object give the front layer, the others the back layer. The back layer is looked up a few pixels
  to the side, by how far the surface is turned from the eye, which gives a lens-like shift. Shine and sky
  reflection stay on top; the shadow of the see-through object is lighter. Checkerboard (screen-door)
  transparency is a known technique; using it here is not claimed as new.
  Limits: each layer has half the pixels, so the back layer is slightly blurred; one see-through object; a
  single object shows nothing behind itself, because discs facing away are not drawn; the shift is not real
  refraction.
- **Smoke: packets leaving the surface.** A dissolve value frees packets from the top of the object down. A freed
  packet is dropped from the first-depth and wave-sum passes and drawn in one extra pass as a soft puff that only
  adds up; it drifts up and outward, grows and thins. Puffs behind the resolved surface are faded out. The final
  pass turns the summed amount into how much is hidden, and lights or shadows the smoke at its mean depth.
  Honest reading: this reuses the packet records, but the smoke itself does not use their phase. It is ordinary
  additive particle smoke. The surface and the smoke are not yet one sum in which agreement of phase decides
  which you see; that remains the untried idea.
  Limits: smoke casts no shadow and is not lit through itself; a packet changes from surface to puff in one
  step; the dissolve front shows single discs.

GPU time at 777×949, ball scene, shadows on, one run: final pass 0.022 ms plain, 0.163 ms with see-through at
0.8; smoke pass 0.004 ms idle, 0.035 ms at dissolve 0.45, 0.124 ms at 0.8. The cube's accuracy with both off is
unchanged by this work (three-face view, 20,000 rays: 0.000% missing, 0.13% extra, RMS 0.0015%).

## Smoke from the same wave sum (2026-12-24)

The single-sum version of the dissolve, now the default ("Smoke from the same wave sum"; untick for the separate
puffs above). Checked by eye on the dropping-ball scene; no accuracy number.

- A freed packet stays in the first-depth and wave-sum passes with its phase and normal unchanged. It drifts,
  widens, weakens, and its disc turns to the eye.
- The surface test is unchanged. The quantity it tests is strength that agrees in phase, |sum of a e^(i phase)|
  scaled to 1 on a full surface. Total strength without phase, the sum of a, is carried alongside it.
- A pixel that passes the test is a surface, as before. A pixel that fails it but has strength is haze: it hides
  1 - exp(-5 x total strength) of what is behind. So packets still close and in step show as solid; packets
  that have moved apart, or a packet on its own (strength 0.13, below the 0.3 limit), show as haze.
- Freed packets are numbered as a separate object and hold every other pixel, so what lies behind is resolved in
  the neighbouring pixels (the see-through mechanism).
- For a freed packet the weight depends on how close the ray passes to it, not on the depth being tested, so
  everything loose along the ray adds up. With the surface weight instead, each puff showed as a hard-edged disc
  (tried first, rejected).

What this does and does not show: one sum and one threshold decide between surface and haze, and a freed packet
passes continuously from one to the other. Two special cases remain for freed packets (the ray-distance weight and
the separate object number), so it is not yet the identical formula for both states. Small dark chips appear in
the smoke where a few freed packets still agree; that is the rule working, but it looks like debris.

Limits: see-through is switched off while this is active (both use the spare pixels); haze casts no shadow;
loose packets hidden behind another object still add haze along the ray; depth for lighting the haze is the
nearest loose disc.

GPU time at 777×949, ball scene, shadows on, all passes plus final, one run: no dissolve 1.47 ms; single sum at
30% 1.64 ms, at 60% 2.60 ms; separate puffs at 60% 1.50 ms. The single sum costs more because widened freed
packets cover many pixels in both wave-sum rounds. Cube accuracy with dissolve off is unchanged (three-face
view, 20,000 rays: 0.000% missing, 0.13% extra, RMS 0.0015%).

Untested ideas noted from the owner: plasma and lightning as glowing packets whose phases wander (hard core where
they agree, halo where they do not); one bounce of light by treating each lit packet as a small light.

## Plasma ball (2026-12-24)

A new built-in scene ("Plasma ball"): a see-through shell, a glowing electrode, and eight arcs between them.
Checked by eye only.

- The shell and electrode are ordinary packets; the shell uses the see-through mechanism and the electrode is a
  second object.
- An arc is a chain of 420 small packets made afresh each frame in the vertex shader. They are not stored in the
  packet buffer or file. Each packet jumps about its place on the arc 24 times a second, little at the electrode
  and far towards the shell, and its phase is 1.3 radians per packet width of jump: the same rule as a surface
  packet, whose phase is how far it sits off the surface.
- One extra pass adds the arc packets into a picture holding the wave sum and the plain strength. Arcs give off
  light, so adding is the right way to combine them and no layer bookkeeping is needed.
- The final pass adds a violet halo from the plain strength and a white core from the part that agrees in phase
  (length of the sum times the square of its share of the strength). Near the electrode the packets agree and
  the arc is a tight white line; towards the shell they scatter and it breaks into violet haze.

What this shows: the split into core and halo comes from phase agreement, not from two hand-drawn layers. What
it does not show: that this looks better than ordinary glow sprites, which were not built for comparison. The
arc paths themselves are sums of sines, not a physical discharge.

Limits: arcs are not hidden by the electrode when they pass behind it; they do not light the shell, the
electrode or anything else; no branching.

GPU time at 777×949, one run: arc pass 0.028 ms; final pass with the see-through shell 0.146 ms; all passes
0.83 ms.

## Plasma ball, second round: hollow glass, stem, strands (2026-12-24)

After the owner's review ("a sphere with tendrils going to it", "bulbous masses"). Checked by eye only.

- **Hollow glass.** The glass has an inside wall: a second sphere at 0.92 of the outside radius whose packets
  face the middle. Seen from outside, its far half shows through the see-through outer wall as the back layer,
  with its own highlight. Its near half faces away from the eye and is not drawn, so the glass thickness shows
  only at the rim. The two walls are separate objects and each is phase-locked from its own packets (crease
  setting 1); locked together they broke each other up and the inside wall resolved only in patches.
- **Stem.** A cylinder from the electrode down to just above the inside wall; same object as the electrode.
- **Tendrils.** Each of the eight is now five smooth strands of 300 packets (12,000 in all) instead of one chain
  of packets jumping at random. The strands run together at the electrode and fan out towards the glass; a
  packet's phase is how far its strand lies off the middle of the bundle. Together they give a white line that
  frays into fine violet feet. A wide soft glow is carried in a fourth channel. Tendrils end at 0.965 of the
  inside radius.
- **Back layer.** Averaged only over neighbours that resolved, which removes speckle at the rim.
- Fixed in passing: object numbers 2 and 3 were treated as freed packets everywhere; freed packets now use +8.

Limits: the near half of the inside wall is missing; the electrode, stem and far wall are rebuilt from every
other pixel, so their outlines are slightly ragged; a dark band remains at the lower rim where the far wall is
seen edge-on; tendrils are not bent by the glass, do not light anything, and are not hidden by the electrode.

GPU time at 777×949, one run, before the stem was added: arc pass 0.161 ms (was 0.028; the wide glow makes each
packet cover nine times the area), final pass 0.162 ms, all passes 1.74 ms with 22,000 packets.

## One bounce of light (2026-12-24)

Self-drawn path, shadows on ("Bounced light" slider). Checked by eye only.

The light's own passes already hold, for every point the light reaches, its distance (so its position), the summed
normal and the summed colour. That is the content of a reflective shadow map (Dachsbacher and Stamminger 2005),
and here it costs no extra pass. The final pass treats each such point as a small lamp: 20 samples on a spiral
around the shaded point's place in the light's picture, turned by a per-pixel random angle, each weighted by how
squarely the lamp is lit, how squarely it faces the point, how squarely the point faces it, over distance
squared. The result is added to the surface's diffuse light.

Seen on the dropping-ball scene: the underside of the ball, which had only the flat ambient term, is lit from the
slab below it. Not confirmed by eye: the ball's colour bleeding onto the slab.

What is specific to this method is only that the data was already there. The technique is standard. Limits: one
bounce; bounced light is not blocked by anything in the way; brightness is a hand-set gain, not calibrated;
20 samples give visible grain; one light. No reference image to compare against.

GPU time at 777×949, ball scene, one run: final pass 0.015 ms without, 0.272 ms with.

Owner's request (2026-12-24): try bounced light in the other two methods as well. Not started: support maps
(its files are in use by two side agents) and one thread (no renderer of its own).

## Light gathered by the packets: sky, occlusion, many bounces (2026-12-24)

Replaces the per-pixel bounce above, after the owner asked for more bounces, blocking, better accuracy and lower
cost. Self-drawn path, "Sky and bounced light" slider (0 keeps the old flat stand-in).

- **Where it is worked out.** Per packet, not per pixel. A small picture holds one texel for each packet. Each
  frame every packet sends 4 rays over its own side (more near straight out) and tests them against the first
  384 packets of the file drawn as discs. Those are spread evenly because of the file's progressive order, so the
  file's level of detail doubles as the scene the rays see.
- **What a ray returns.** Nothing hit: the sky. A disc hit from the front: that packet's colour times the light it
  gets from the lamp (one look at the lamp's picture for shadow) plus the light it has itself gathered so far. A
  disc hit from behind: nothing. So bounced light is blocked by whatever is in the way, and each frame adds one
  more bounce to what is already there.
- **Running average.** Each frame's result replaces 3% of the stored value. Two pictures feed each other and take
  turns, one round a frame.
- **To the pixels.** The wave sum carries each packet's gathered light in a fourth output, blended exactly as it
  blends colour, so pixels get a smooth value with no per-pixel sampling.
- **Own surface.** Flat discs on a rounded surface poke out past their neighbours; discs close by and facing much
  the same way as the sending packet are left out. Without this the knot got about half the sky light it should.

Checked against rays traced on the source mesh (sky only, bounces off; 70 packets, 160 rays each, which itself
has noise of about 0.01):

| Model | Mean, reference | Mean, gathered | RMS difference | Correlation | Gather pass |
|---|---|---|---|---|---|
| Torus knot, 15,928 packets | 0.0664 | 0.0626 | 0.0087 | 0.98 | 0.25 ms |
| Figure, 11,047 packets | 0.0819 | 0.0794 | 0.0101 | 0.965 | 0.30 ms |

With 1,024 coarse packets instead of 384 the knot's RMS was 0.0072 for three times the cost (two rounds a frame:
1.88 ms against 0.59), so 384 is kept. The earlier per-pixel bounce cost 0.27 ms with one unblocked bounce.
Seen on the ball scene: the ball's underside is lit warm from the slab, its shadow is filled with blue sky
light, and there is a faint warm patch on the slab under the ball. With 8% blending the result was blotchy;
with 3% it is smooth.

Not checked: the bounced part against a reference (only the sky part was), so "many bounces" is by eye. The
cube's missing pixels are still 0.000% with the fourth output added; the view differed from earlier runs, so the
other numbers are not comparable.

Limits: thin parts are coarse at 384 discs; contact shadows closer than about 2.5 disc radii between surfaces
facing the same way are lost; a change in the scene takes about a second to settle; shine does not use the
gathered light; one lamp. This is surfel-based light gathering, a known family (Bunnell 2005; surfel GI in
games); nothing is claimed as new beyond the packets, their file order and the wave sum already supplying the
parts. No prior-art search was made.

## Gathered light, whole every frame (2026-12-24, later)

The owner saw the running average build up and asked for it to be immediate. Two attempts:

1. **Blend faster where the light changed** (per-packet quick average, jump when it is more than four times its
   own noise from the stored value). After a doubling of the sky: half-way in 4 frames instead of 16, 90% in 20
   instead of 48. Still visibly builds up. Dropped.
2. **No averaging over time at all** (kept). The first 1,024 packets of the file are the places that gather.
   Each sends 64 rays, the same ones every frame, against the first 384 packets as discs. A second pass gives
   every packet a weighted mix of the gathering places near it that face much the same way (reach 0.7 of their
   spacing). The wave sum carries that to the pixels as before. A hit also returns the light gathered there last
   frame, so each frame adds a bounce; a hit on a glowing object returns its glow, so glowing objects light
   their surroundings.

Measured (same reference and settings as the table above; 777 by 949 window):

| | Correlation with mesh ray tracing | RMS difference | Cost |
|---|---|---|---|
| Torus knot | 0.982 | 0.0080 | rays 0.26 ms + spread 0.22 ms |
| Figure | 0.961 | 0.0106 | rays 0.26 ms + spread 0.22 ms |

After a doubling of the sky on the ball scene, the packets whose light changed were 94% of the way after one
frame, 97% after three, 99.7% after four (the remainder is later bounces arriving one a frame).

How the pass is laid out matters: 1,024 pixels each looping over 64 rays cost about 3.4 ms; the same rays as
16 copies of the picture with 4 rays each, added up by a tiny pass, cost 0.26 ms.

Seen: with glow 1.5 on the ball, the slab around it and its shadow are lit warm.

Not measured: flicker in a still scene (the rays are fixed, so none is expected; a reading on the ball scene
differed between two frames, probably because the ball was still moving). The bounced and glow parts have no
reference. Limits: light detail finer than the spacing of 1,024 places is smoothed away (close contact
shadows, thin parts); glow reaches other surfaces only through the 384 coarse discs, so a small glowing object
can be missed; one lamp. This layout is close to irradiance caching and surfel light gathering; nothing new is
claimed beyond the file's first packets serving as both the cache and the scene. No prior-art search was made.

Later the same day: a disc seen from behind and nearly edge-on from the gathering place is no longer counted
as a blocker (rays leaving low over an outward-curving surface pass through the backs of neighbouring discs).
Re-measured: knot correlation 0.982, RMS 0.0078, mean 0.0630 against 0.0664; figure 0.962, 0.0105, 0.0807
against 0.0819. Still knot: the largest change in any packet's gathered light between two frames was 0.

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

## Showcase, uses and a whole scene (2026-12-24)

Scenes `show`, `artery`, `c60`, `scan`, `liquid` and `city` (open with `?scene=<name>`; `&max=400000` raises the
packet limit from 40,000). Results and figures are in paper/PAPER.md section 2.8. In short: one scene shows every
by-product at once at 4.1 ms; vessel width is read from the collision query to 0.02 mm at the median; points from
a noisy scan become a surface with a third of the noise when the phase lock is off; a particle fluid can drive
the packets; Hill Valley (352,223 triangles) converts to 168,831 packets and draws at 6.3 ms against 0.11 ms for
its triangles with 5.8% of the surface missing; its packet file packs to 7.2 bytes a packet in thread order
(`.rsz`). The converter now reads sub-materials, reads each texture once at about 256 across, looks colour up at
every packet's own point, drops cut-out texels and can crop.

## Where it breaks

- A packet in the city is 0.4 m across: thin parts are lost. Texture is now looked up per pixel through each
  packet's own UV and UV gradient (switch "Pictures looked up per pixel"), at about 170 MB of texture memory for
  the town; saved packet files do not carry it yet.
- Soft shadows ("Lamp size"): edge width from the blocker's distance, 32 taps, +0.02 ms; not checked against a
  ray-traced area light, and haze still uses the hard test.
- The one-time build is on the CPU: about 32 s for the city at 168,831 packets.
- The liquid's flow is not validated, and its solver runs on the CPU.

- Surfaces closer than about half a wavelength fuse.
- Coarse detail levels tear unless the wavelength grows with packet size.
- The fixed grid bounds scene size and uses 47 MB of GPU memory.
- A small pit where an inward corner meets an outward one. glTF import is untested.

## Verdict

Slower than triangles for ordinary static scenes. Its case is behaviour that triangles need extra systems
for: seamless fusion, ripples anywhere, dissolving, detail from one slider, and one field that could also
drive sound and touch (not built).

## Streaming a packet file (2026-12-24)

"Stream this model" packs the current model into a streamed file (.rss) and plays it back through a simulated link at
the chosen speed, drawing each level of detail as soon as its bytes are in. The file is the packed file cut into one
piece per level: packets in thread order inside the level, differences starting from zero, each piece deflated on its
own, so the header plus the first j pieces is a complete coarser model. "Save stream file" writes it; opening a .rss
plays it; `?stream=<url>` reads one from the network as it arrives (that path was not run).

Hill Valley, 168,909 packets, 1 Mbit/s (125,000 bytes a second), one run:

| Level | Packets | File so far | On screen after |
|---|---|---|---|
| 1 | 798 | 8 KB (0.7%) | 0.8 s |
| 4 | 6,677 | 60 KB | 0.9 s |
| 5 | 13,271 | 113 KB | 1.1 s |
| 6 | 26,113 | 210 KB | 2.2 s |
| 7 | 50,337 | 383 KB | 3.4 s |
| 8 | 94,367 | 692 KB | 5.8 s |
| 9 | 168,909 | 1,191 KB | 9.9 s |

- The whole file is 1,219,330 bytes, 7.22 bytes a packet. The one-block packed file measured earlier was 7.17 on a
  nearly identical set (168,831 packets), so cutting it into levels costs about 1%. Not measured on the same set.
- Levels 2 and 3 arrived while level 1 was still being set up and were skipped. Each later level took 0.1 to 0.4 s to
  build and show after its last byte.
- Limits: the link is simulated by a timer, not a network. The streamed town has one flat colour per packet, because packet
  files carry no texture coordinates, so it is softer than the town built from the model file. Every level rebuilds
  all packets so far; nothing is reused between levels. The first level is a blur, not a usable town.


## Post-audit static vs dynamic timings, lighting cache, and shader ablation (2026-12-24)

Measured alone on the RTX 5080 (isolated Chrome via CDP, GPU timestamp queries, 1920×1080 for speed, 1280×800 for accuracy) against base commit `24f4c13` (`paper/video/footage/base/resonant/index.html`).

### Static versus dynamic frame time (1920×1080)

Shadow and gathered-light passes are now cached on static scenes (12 GI rounds after any change, resetting stale `prevTex` on scene/lighting changes), while moving scenes (`show`, `drop`, `liquid`, `plasma`, `diss > 0`, active ripples) redraw every active pass every frame. Earlier numbers redrew every pass every frame, so comparisons against earlier numbers must use the **dynamic** figure. (`compare()` now records the exact targets active on steady-state frames so moving scenes report their real all-pass cost in both `out.splat` and `out.splatDyn`.)

| Scene (1920×1080) | Base (all passes) | Updated static (cached sh/GI) | Updated dynamic (all passes) | Triangles |
|---|---:|---:|---:|---:|
| Figure, no shadows/GI (11,047 pkts) | 0.551 ms | 0.609 ms (4p) | 0.612 ms (4p) | 0.010 ms |
| Figure, shadows + GI=1 | 1.498 ms | 0.597 ms (4p) | 1.413 ms (12p) | 0.010 ms (plain) |
| Knot, no shadows/GI (15,928 pkts) | 1.026 ms | 1.261 ms (4p) | 1.257 ms (4p) | 0.021 ms |
| Knot, shadows + GI=1 | 2.465 ms | 1.251 ms (4p) | 2.351 ms (12p) | 0.021 ms (plain) |
| C60, shadows + GI=1.2 (35,715 pkts) | 4.486 ms | 2.061 ms (4p) | 3.608 ms (12p, −20%) | 0.042 ms (plain) |
| Show (moving ball, sh + GI + glass + mist, 37,707 pkts) | 3.792 ms | moving: 3.638 ms (12p) | 3.576 ms (12p, −6%) | 0.017 ms (plain) |

Screen buffers remain `10 × rgba16float` + 32-bit depth (166 MB at 1080p).

### Lighting cache validity and GI convergence

- **Convergence and stale-`prevTex` reset (12 rounds vs 72 rounds):** With 6 rounds and no `prevTex` reset, dropping `glow` from `3.0` to `0.0` on cavity-rich `c60` left `max 0.277 / RMS 0.056` residual glow permanently frozen in `giS`. Resetting `prevTex` on frame 1 after scene/lighting changes (`gather2.w = giReset`) and running 12 settle rounds drops that residual to `max 0.00031`, `RMS 0.00006` (while animation frames on moving scenes pass `touchLighting(false)` so multi-bounce temporal accumulation is preserved).
- **Raising `gi` from 0 and programmatic `rs.P.*` toggles:** `giClean` plus automatic `lastLightKey` dirty-tracking (`shadow`, `two`, `glow`, `diss`, `single`) guarantees both UI controls and programmatic `rs.P.*` changes invalidate shadows and GI; both raising `gi` from `0 → 1` on settled `figure` and toggling `rs.P.shadow = true` programmatically matched forced-all-pass GI to `max 0.00000`, `RMS 0.00000`.
- **`clear` and `soft` sliders:** Verified in shader code and live tests (`clear = 0.7` on `figure`: `inShade` 20.00% cached vs 20.00% forced, `falseLit` 20.00% vs 20.00%). Neither `visMatL`/`fieldMatL`/`stepMatL` nor `GATHER_FRAG` reads `glass`/`clear` or `soft`; `drawMat` reads both dynamically per frame.

### Shader accuracy ablation and re-measurement (1280×800, 20,000 rays vs source mesh)

Separating the three accuracy-relevant changes against base `24f4c13`:
1. **`FIELD_FRAG` sharpness clamp `±8 → ±40` (cap `4000`):** Zero measurable effect to 4 decimal places on `cube`, `cube3face`, `figure`, and `knot`.
2. **`RESOLVE` step cap `lim = π / K / max(-slope, 0.25)`:** Zero effect on `cube`, `cube3face`, `knot`; on `figure`, moves 1 grazing ray across the `0.06` wrong-layer threshold (`wrongLayer 0% → 0.084%`, `rms 0.193% → 0.138%`, `worst 4.41% → 1.54%`).
3. **`f32` camera depth targets (`vis`, `step`) — tested and reverted to `f16`:** Did not reduce `cube` skimming-ray error (`worst 4.916%` unchanged), slightly raised holes on `figure` (`1.759% → 1.843%`) and `knot` (`0.776% → 0.882%`), and added `+1.05 ms` (`+29%`) on `show` at 1080p (`3.637 → 4.688 ms`) plus `+33 MB` VRAM; only improved `scan` splat-vs-field median (`0.034% → 0.022%`).

Final updated `f16`-depth accuracy (1280×800):
- **Cube (default view):** 0.000% holes, 0.457% extra, 0.657% wrong layer, median 0.0006%, p95 0.0009%, RMS 0.125%, worst 4.916% (perpendicular `surfRms` 0.004%, `surfWorst` 0.184%).
- **Cube (3-face view):** 0.000% holes, 0.311% extra, 0.000% wrong layer, median 0.0010%, p95 0.0027%, RMS 0.057%.
- **Figure (11,047 pkts):** 1.759% holes, 0.335% extra, 0.084% wrong layer, median 0.0464%, p95 0.258%, RMS 0.138%, worst 1.543%.
- **Knot (15,928 pkts):** 0.776% holes, 0.000% extra, 0.035% wrong layer, median 0.0403%, p95 0.152%, RMS 0.084%, worst 1.030%.
- **Artery (38,000 pkts):** `calibre` median error 0.0214 mm, p95 0.370 mm (n=257, unchanged); `measureSplat` (10k rays, including screen-door tissue) 44.0% holes, 6.24% wrong layer, median 0.007%, p95 0.032%, RMS 0.018%.
- **Scan (30,000 pkts):** CPU `measure()` unchanged (0% holes, 0.294% RMS lock off; 1.2% holes, 0.523% RMS lock on); `measureSplat` vs field (10k rays) 0.73% holes, 0.58% wrong layer, median 0.034%, p95 0.342%, RMS 0.238%.
- **Hill Valley (`city`):** Not re-measured in this pass (60 MB external download avoided).

### Exact boundary/crease clip planes and silhouette edge coverage (2026-12-24)

Open plane boundaries (such as the checkerboard floor perimeter in `show`), sharp cube ridges, and inward concave seams (cube-on-floor) previously showed scalloped edges and black seam bites because `BUILD_CLIP` estimated clip planes from scattered neighbour packets (with no clip planes on open boundaries and uneven trimming at concave seams), while `RESOLVE('draw')` used a hard binary discard at silhouettes and glass rims.

Updated in `resonant/index.html`:
- **Exact geometric boundary & outward-crease clip planes:** Extracted directly from the source triangle soup's boundary edges (1 incident triangle) and outward convex crease edges (2 triangles with `dot(n1, n2) < 0.7`), stored per packet in `clipA`/`clipB` (with neighbour-estimated clip fallback preserved for `.rsp`/`.rsz` files that carry no mesh). Concave inward seams are not destructively clipped, and `show`'s glass-sphere `objOf` radius was tightened (`y > -0.798`, `r < 0.26`) so floor packets under the sphere are not misclassified as glass.
- **Smooth silhouette coverage & glass-rim fallback:** Narrow smoothstep coverage around `THR`/`GRAZE` blends silhouettes against neighboring background taps instead of dropping to 1-pixel black specks, and checkerboard glass-rim misses recover the underlying opaque surface.
- **Measured impact (1280×800 accuracy, 20,000 rays vs mesh; 1920×1080 GPU timestamps; 0 console errors):**
  - `cube` (default view): `holes 0.000%`, `extra 0.457% → 0.071%` (**6.4× less**), `wrongLayer 0.657% → 0.014%` (**47× less**), `rms 0.125% → 0.118%`, `surfRms 0.0037%`, `surfWorst 0.167%`.
  - `cube` (3-face view): `holes 0.000%`, `extra 0.311% → 0.052%` (**6× less**), `wrongLayer 0%`, `rms 0.057% → 0.011%` (**5.2× lower**), `worst 3.105% → 0.907%` (**3.4× lower**), `surfRms 0.0018%`, `surfWorst 0.142%`.
  - `figure`: `holes 1.843%`, `rms 0.138%`, `surfRms 0.0746%`, `surfP95 0.147%`. `knot`: `holes 0.776%`, `rms 0.084%`, `surfRms 0.0381%`. `scan`: CPU `rms 0.294%`, splat `holes 0.73%`, `rms 0.238%`.
  - 1080p GPU times: `figure` plain `0.554` static / `0.574` dyn (`sh+GI`: `0.559` / `1.340 ms`); `knot` plain `1.109` / `1.180 ms` (`sh+GI`: `1.148` / `2.255 ms`); `c60` `2.160` / `3.702 ms`; `show` (moving, 12p + edge AA) `3.87–3.92 ms` dynamic.
  - Visually verified on `show` at both close-up angles: razor-straight floor slab edges and 90° corners, clean blue–red cube ridge and cube–floor contact with zero black bites, and clean anti-aliased yellow/glass sphere rims with zero dropout speckles.

### Spatial-grid GI spread and `RESOLVE('draw')` glass fast-path (2026-12-24)

Two exact (zero-approximation) GPU optimizations added to `resonant/index.html`:
- **`8×8×8` spatial grid for `SPREAD_FRAG`:** Packs the `K ≤ 1,024` gatherers into a tight bounding-box grid in `uploadPackets()` (`4 KB` cells + `8 KB` index buffer) so each packet visits only cells within `rMax = sqrt(9.5 / spread.w)` instead of scanning all 1,024 gatherers. Verified on `c60` (35,715 packets) against the brute-force loop: `maxAbs = 0.000244`, `meanAbs = 0.000007` (FP16 render-target rounding). Cuts `giS` on `show` from `0.212 ms` to **`0.098 ms` (`2.16×` faster)**.
- **`anyGlass` 5-tap `tTex` pre-check and `uBack` guard in `RESOLVE('draw')`:** When `alpha <= 0.999` (`show`, `plasma`), checks the 5-pixel cross in `tTex` first so the ~90% of pixels not adjacent to glass skip the 5× `resolve()` loop completely, reuses the already-computed center `h` for `taps[0]`, and skips the 5× `uBack` `shade()` loop on refracted interior glass pixels (`moved && gCov >= 0.999`). Bit-identical output; cuts `draw` on `show` from `~0.87 ms` to `0.56–0.58 ms`.
- **Updated 1920×1080 GPU times (RTX 5080, alone on GPU):** `figure` plain `0.553` / `0.586 ms`, sh+GI `0.586` static / **`1.250 ms` dyn** (vs `1.339` brute); `knot` sh+GI `1.096` static / **`2.111 ms` dyn** (vs `2.243` brute); `c60` `2.193` static / **`3.593 ms` dyn** (vs `3.698` brute); `show` (moving, 12p + edge-AA) **`3.485 ms` dyn** (vs `3.633` brute / `3.87–3.92 ms` prior).

### Purpose-built compute-first tile engine + `.rsi` (`RSI4`) codec + Hill Valley UV atlas (`resonant/engine.html`, 2026-12-24)

Replacing Babylon.js's multi-pass MRT rasterizer (`174 MB` of `rgba16float` targets at 1080p) with a pure-WebGPU compute tile engine (`resonant/compute-engine.js` + `resonant/engine.html`):
- **Zero radix sort:** Because Resonant's Round 0 (`min(t)`) and Rounds 1–2 (complex wave addition) are commutative, packets are binned into `16×16` screen tiles with linear $O(M)$ atomic counting-binning (`csProject` + single-workgroup `csScan` + `csBin`, `0.03–0.09 ms` total up to 90.8k packets; `0.13 ms` on 167k Hill Valley).
- **Single-pass workgroup-shared resolve + Round-2 early-exit + full-resolution dual-layer glass + mist + per-pixel UV atlas:** Round 0 (exact phase-shifted clipped discs), Round 1 (wave sum + phase step + workgroup-uniform convergence early-exit `shNeedR2`/`shR2U`), Round 2 (confirmed sum + own-face gating), simultaneous opaque+glass tracking in FP32 registers (eliminating Babylon's half-resolution checkerboard glass), per-pixel UV affine texture lookup (`texture_2d_array` with full mipmaps), shadowed volumetric mist, and GGX shading + 1024² FP32 compute shadow lookup execute in one compute pass (`6 KB` f32 / `3 KB` f16 workgroup shared memory). Multi-bounce GI runs purely in compute (`csGiGather` `0.122 ms` at 1 workgroup/gatherer, `2.8×` faster than Babylon's `giR`+`giA`, plus `8×8×8` spatial-grid `csGiSpread` `0.058–0.098 ms`). Screen + shadow targets drop from `174 MB` to **`12.0 MB` (`14.5×` less)**.
- **Native GPU rigid instancing + progressive binary `.rsi` (`RSI4`) codec:** Repeating objects store one canonical packet slice in VRAM plus 96-byte `(R, t, s, bound)` instance records (`arch64`: 90,823 logical packets across 65 instances from 9,112 canonical packets = `854 KB` VRAM vs `8.5 MB` flat; moving the ball in `show` updates 480 bytes instead of 5.4 MB). Binary `.rsi` (`RSI4`, backward-compatible with `RSI1`–`RSI3`) uses `thread/packet_carc.mjs`'s progressive hierarchical parent-subdivision + 360° parabolic & MLS + 30-bit CARC (`codec = 2`) plus 40-byte rigid instance tables and sparse exact crease clip planes, **preserving true Poisson-disc progressive order so GPU screen-space `progLod` works natively after `.rsi` reload** (verified on reloaded `arch64.rsi`: `activeBudget 90,823 → 49,462` at `dist = 15`). Live `RSI4` sizes: `show.rsi` **`189.3 KB` (`5.19 B/pkt`, `3.08×` vs `.rsp`; non-progressive `RSI3`: `174.3 KB` / `4.78`)**; `c60.rsi` `185.5 KB` (`6.56 B/pkt`); `figure.rsi` `60.2 KB` (`6.92 B/pkt`); `arch64.rsi` **`52.3 KB` (`0.575 B/logical pkt`, `27.81×` vs flat `.rsp`, `66.9 ms` decode; non-progressive `RSI3`: `48.1 KB` / `0.529`, `30.23×`)**.
- **Measured 1920×1080 GPU ms (RTX 5080, Pass 5 with Round-2 early-exit, static / dynamic):**
  - `cube`: `0.326 / 0.538 ms` (5k-ray accuracy: `0.000%` holes, `0.000%` extra, `0.0000%` RMS)
  - `figure` (sh+GI): `0.398 / 1.094 ms` (`0.365 / 1.017` FastPoly, `0.045%` median error)
  - `knot` (sh+GI): `0.580 / 1.281 ms` (`0.536 / 1.214` FastPoly, `0.0314%` median error)
  - `c60` (32.8k, sh+GI): `0.923 / 1.843 ms` (`0.871 / 1.756` FastPoly)
  - `show` (36.5k, 5 inst, sh+GI+full-res glass+mist): **`1.182` static / `2.228` dyn** (`1.123 / 1.953` FastPoly; `0.081%` holes, `0.000%` median, `0.0889%` surfRms)
  - `arch64` (90.8k logical): **`1.330` static / `2.490` dyn**
  - **Hill Valley (`city`, 167,197 pkts, 343,229 tris, 101 textures in 512² mipmapped atlas, zero Babylon.js):** **`2.018` static / `4.125` dyn** Gaussian (`1.860 / 3.903` FastPoly; **`2.020 / 3.638`** Gaussian with `progLod`; `1.597 / 3.563` without UV lookup) vs **`2.599` static / `5.631` dyn** on `resonant/index.html` (`168,909` pkts, `174 MB` targets) and **`0.062 ms`** for pure-WebGPU textured source triangles (`0.111 ms` Babylon triangles).
- **Negative ablation (`fastKernel` toggle):** Replacing Gaussian `exp` + `cos`/`sin` with a compact cubic polynomial envelope $(1-r^2)^3$ + degree-3 minimax `sincos` saves `~3–12%` depending on scene while roughly doubling surface RMS error on curved shapes (`figure` `0.137% → 0.215%`, `knot` `0.086% → 0.137%`); kept OFF by default.
- **GPU instance frustum culling, progressive prefix LoD, and `shader-f16` split-SoA workgroup tiles (2026-12-24, verified on RTX 5080 at 1080p):**
  - **Instance frustum culling (`csCullInst`):** Exact 4-plane + near/far bounding-sphere culling per instance before `csProject`. On zoomed/panned `arch64` (`dist = 3.8`, `target = [2.2, 0, 1.8]`): culls `25/65` offscreen buildings (`65 → 40`), cuts tile refs **`4.99M → 2.59M` (`1.93×` less)** by eliminating near-plane `az <= 1e-5` ellipsoid full-screen tile explosions, and speeds up resolve **`4.215 → 3.244 ms` (`1.30×`)** and static frame **`6.384 → 5.369 ms` (`1.19×`)**.
  - **Screen-space progressive prefix LoD (`progLod`, `lodMinPx = 5.5`):** Exploits the progressive Poisson-disc packet ordering per canonical part (`st *= sqrt(N / keepCnt)`, capped at `1.45×` on creased parts). On `show` (`d=3.1`), hero camera keeps 100% packets (`holes 0.081% → 0.000%`, `surfRms 0.0900% → 0.0910%`) while dynamic time drops **`2.547 → 1.932 ms` (`1.32×`)** via automatic prefix LoD in the 1024² shadow map. On `arch64`, dynamic drops `2.737 → 2.512 ms` (`d=9.5`, `surfRms 0.050% → 0.064%`), and zoomed out (`d=15`) static drops **`0.855 → 0.660 ms` (`1.30×`)** and dynamic **`1.914 → 1.565 ms` (`1.22×`, `surfRms 0.045% → 0.079%`)** with unchanged `0.0001%` median error.
  - **`shader-f16` split-SoA workgroup tiles (`ProjEval16` 48 B + Round-0-only `ProjClip16` 24 B, `f32` `pos`/`phase`):** Cuts `evalSumAt` workgroup shared memory **`2.33×` (`7 KB → 3 KB`)** and removes per-packet divisions with identical 5k-ray surface accuracy (`show` `0.1608%` RMS exact match; `cube` `0.0000%`; `c60` `0.4640%` vs `0.4651%`), matching `f32` within `±1–2%` on Blackwell (`c60` static `0.879 → 0.869 ms`, `show` dyn `2.496 → 2.492 ms`, `arch64` dyn `2.773 → 2.733 ms`), showing `evalSumAt` on RTX 5080 is SFU/ALU-bound (`exp`/`cos`/`sin`) rather than shared-memory-bandwidth-bound.

### Pass 6: Front-slab tile compaction, adaptive backface cone culling, post-convergence UV lookup, Hill Valley GPU crease clips, and `RSI5` (`resonant/compute-engine.js`, `resonant/engine.html`, 2026-12-25)

Four structural upgrades to the compute tile engine:
- **Exact front-slab tile compaction (`[tileMinT, tileMaxT]`):** After Round 0, workgroup atomics compute `[tileMinT, tileMaxT]` over positive IEEE-754 `bitcast<u32>(t0)` (and `tGl` on glass tiles). Whenever `tCount > 64`, all 256 threads cooperatively filter packets overlapping `[tileMinT - rCut - maxShift, tileMaxT + rCut + maxShift]` (`maxShift = 12.6 / K`, exact bound on `|t1 - t0|`) into `shSlabVid[256]`; tiles compacting to `≤ 64` packets cache directly in `shPkts` so Rounds 1–2 stream zero global VRAM.
- **Adaptive backface cone culling (`csProject`):** Rejects packets with `dot(wn, rel) > rMax + bfCone * length(rel)` before binning (`bfCone = 0.35` on creased scenes where `gateCos = 0.77` already rejects >40° normals; `0.55` on smooth curved scenes to preserve curved silhouettes).
- **Post-convergence dominant-packet UV texture lookup with triangle-UV clamping + cutout alpha guard:** Removed per-packet `rPktUv` / `textureSampleLevel` / `pow(2.2)` from inside `evalSumAt`; tracks only dominant `(bestP, bestSrc)` and samples `atlasTex` once per converged visible pixel, clamping extrapolated UVs to each packet's source triangle `[uMin, vMin, uMax, vMax]` (`uvLim`, inset by 0.5 texels) and falling back to packet color when `texel.a < 0.4`. This eliminates the black trim-sheet/cutout outlines around Hill Valley roofs, walls, and trees while cutting per-pixel UV overhead from `+0.421 ms` to **`+0.010 ms`**!
- **Hill Valley GPU crease-clip fix (`gpuBuildPart`):** Enabled `csSharp`'s convex-neighbor clip fallback when `def.skipClips && def.crease > 0` (previously zeroed out because `soup` was truthy), sharpening Hill Valley roof edges at zero CPU cost.
- **Measured 1920×1080 GPU ms (RTX 5080, isolated Chrome CDP, 0 errors; both `shader-f16` and `f32` `SHADER_RESOLVE` verified; 5,000-ray static-pose accuracy at 1280×800, 2,000-ray on `city`):**
  - `cube`: `0.336 / 0.538` → **`0.259` static / `0.440` dyn** (`0.0000%` holes/RMS)
  - `figure` (sh+GI): `0.406 / 1.092` → **`0.361 / 1.021 ms`** (`0.329 / 0.965` FastPoly; `holes 1.604%`, `surfRms 0.0691%`)
  - `knot` (sh+GI): `0.580 / 1.273` → **`0.534 / 1.167 ms`** (`0.486 / 1.113` FastPoly; `surfRms 0.0456%` vs `0.0450%` baseline)
  - `c60` (sh+GI): `0.926 / 1.797` → **`0.823 / 1.626 ms`** (`0.756 / 1.551` FastPoly; `holes 2.744%`, `surfRms 0.1517%`)
  - `show` (sh+GI+glass+mist): `1.189 / 2.216` → **`1.008 / 1.739 ms`** (`−15.2% / −21.5%`; FastPoly **`0.951 / 1.686 ms`**; F32 `1.086 / 1.825 ms`; `holes 0.081%`, `surfRms 0.0889%`, F16/F32 identical)
  - `arch64` (90.8k logical): `1.331 / 2.485` → **`0.982 / 1.770 ms`** (`−26.2% / −28.8%`; `holes 2.401%`, `surfRms 0.0494%`)
  - **Hill Valley (`city`, 167,197 pkts, 101 textures at 512²):** `2.018 / 4.125` → **`1.358–1.397` static / `3.170` dyn** Gaussian (`−32.7% / −23.2%`; **`1.331 / 3.150`** FastPoly; **`1.355 / 2.632`** with `progLod`; `1.348 / 3.202` without UV lookup; F32 `1.507 / 3.331 ms`; **`22×`** slower than `0.062 ms` pure-WebGPU textured triangles; 2k-ray accuracy: `holes 2.036%`, `wrongLayer 4.072%`, `surfRms 0.1586%`, zero black outlines).
- **`RSI5` live engine round-trip across all 6 scenes (`codec = 3`, canonical tangent-frame subdivision snapped onto triangle soup with scaled `lv0Len` for high-curvature multi-component parts, disjoint sagitta context banks `19*S..25*S`, fixed `encodeRSI` quaternion hemisphere sign `qw < 0`; 5k-ray static-pose accuracy + `progLod` verified):** `arch64.rsi` `52.3 →` **`23.6 KB` (`0.266 B/logical pkt`, `60.2×` vs `.rsp`, `holes 1.630%`, `surfRms 0.0592%`)**; `show.rsi` `189.3 →` **`72.7 KB` (`2.043 B/pkt`, `7.83×`, `holes 0.000%`, `surfRms 0.0886%`)**; `c60.rsi` `185.5 →` **`98.9 KB` (`3.089 B/pkt`, `5.18×`, `holes 3.354%`, `surfRms 0.1625%`)**; `figure.rsi` `60.2 →` **`37.0 KB` (`3.569 B/pkt`, `4.48×`, `holes 1.604%`, `surfRms 0.0628%`)**; `cube.rsi` `28.9 →` **`7.9 KB` (`1.402 B/pkt`, `0.0000%` RMS)**; `knot.rsi` `127.3 →` **`73.8 KB` (`4.881 B/pkt`, `surfRms 0.0472%`)**. Note: open-backed Hill Valley facade edges still show minor disc scalloping because `skipClips: true` skips CPU open-boundary edge extraction (only convex corners get GPU `csSharp` clips).
