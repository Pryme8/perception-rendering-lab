# Article notes

Running log of results for the eventual write-up. Add to it as each system matures.
Every number here was measured in this project unless marked otherwise.

## Thesis

A rendering article (owner, 2026-12-29): tests of rendering methods based on ideas from perception. It is not a test of
perceived reality and was never meant as one; this replaces the wording of 2026-12-23 that said so. Each system is judged
as a renderer: error against a reference, time, memory, and what it makes possible.

Where the ideas come from. All from memory; verify each against sources before it goes in the article.
- Gabor functions, our wave packets, are the standard model of simple-cell receptive fields in primary visual cortex.
- Phase congruency / local energy models: features are perceived where frequency components agree in phase. Closest match to "a surface is where the waves agree".
- Spatial-frequency channels and coarse-to-fine processing: matches coarse plus fine wavelengths and detail by dropping short waves.
- Foveation and active sensing: only what is attended is resolved. Matches "compute only what is sensed".
- Echolocation in bats and dolphins: range from echo delay. Matches the ping view.
- Vision does not shoot rays outward; perception is inference from incoming signals. Our ray marching is an implementation detail, not part of the claim.

Standard to hold: say where an idea came from, and claim nothing about how perception works. No study with viewers is
owed, because no result rests on one.

## Authorship and disclosure

- Human author and architect: the user. They set the direction, chose which ideas to pursue and are accountable for the work.
- AI contribution (Claude, Anthropic): proposed most of the concepts, wrote the code, ran the measurements and the literature searches. State this plainly in a contributions or methods section.
- Most venues do not accept an AI as a listed author; they ask for disclosure instead. Check the target venue's policy before submitting.

## System 1: Resonant surfaces (wave packets, phase agreement defines the surface)

Files: `resonant/index.html` (Babylon.js + WebGPU), `resonant/v1.html` (first raw WebGPU demo).

Core definition: field `psi(x) = sum_i a_i(x) e^{p_i d_i(x)} e^{i(K d_i(x) + phi_i)}`, renormalised by envelope over growth,
where `d_i` is signed distance to packet i's plane, `a_i` a Gaussian envelope, `p_i` per-packet sharpness.
Surface: `Im psi = 0` with `Re psi > threshold`.

Measured (NVIDIA GPU, Chrome WebGPU):
- Sphere, 1,400 packets, wavelength 0.6: 0% holes, about 0.001% RMS radius error. 300 packets: 0.01%. 100 packets: 0.11%.
- Coherence sweep (sphere): 40% coherence gives 1.7% holes and 3.8% error; 0% coherence gives 90% holes.
- Cube edges, 1,400 packets, wavelength 0.6: edge cut back 4.8% at sharpness 0, 1.1% at 30, 0.4% at 50, 0.1% at 80 (% of half-width).
- Global sharpness harms curved shapes: blob worst error 0.2% at 30, 9% at 80; 16% at 300 packets and sharpness 30. Hence per-packet sharpness.
- Babylon version, 160^3 field: figure 11,047 packets 0.47% RMS error, 0 holes at wavelength 0.13 (2.6% holes at 0.20: armpits fuse).
  Torus knot 15,928 packets 0.04%. Cube 5,964 packets 0.08%. L-block from OBJ: 0.24% at sharpness 0, 0.09% at 40.
- Detail levels (knot, wavelength 0.2): 6,000 packets 0.05%; 3,000 0.18% (1% holes); 1,500 0.25%; 700 26% holes; 300 70% holes.
- Packet file: 16 bytes per packet; round trip changed no measured figure (max position error 4e-5, normal 0.02 degrees).
- GPU time per frame (timer resolution about 0.07 ms): packets 0.13 to 0.20 ms at 1080p, 0.46 to 0.85 ms at 4K, independent of packet count.
  Triangles: under 0.07 ms for 12k to 200k; 1.1 ms for 2M. Field re-sum after a change: 0.3 to 0.9 ms. Field memory 47 MB.

Second render path, packets drawing themselves (built 2026-12-23; details and tables in `resonant/CONCEPT.md`):
- Disc pass for a first depth, additive complex wave sum at that depth, one phase step, then a confirm round.
- Against a CPU march of the exact field on the same rays: median depth difference 0.001 to 0.006% of model size;
  RMS 0.26% figure, 0.014% knot, 0.03% cube; missing pixels 0.5 to 2.8%, extra 0 to 0.5%.
- GPU time, all passes: 0.38 ms (figure) and 0.82 ms (knot) at 1080p; 1.33 and 2.89 ms at 4K. 4 to 7 times slower than
  marching the baked grid for a still model; cheaper than grid march plus re-sum at 1080p while the surface changes.
- No grid, but 141 MB of screen buffers at 1080p; one surface per pixel.
- Derivation to write: the phase-step formula and its error term; why a test at the first guess admits edge overhang.

Two wavelengths (built 2026-12-23, self-drawn path only; table in `resonant/CONCEPT.md`):
- Each packet adds a wave 2.5 times longer with the same shell; the long wave picks the short wave's fringe, and answers alone where the short wave has broken up.
- Against the source mesh: no change at 1,500 packets and above. Missing pixels at 700 packets: knot 15.9% to 6.8%, figure 12.2% to 1.0%.
  At 300: knot 62.7% to 29.5%, figure 59.9% to 8.7%. One stretched wave is worse (knot 53% at 700) because its thicker shell fuses surfaces.
- Cost: more extra pixels at outlines (figure 4.9% to 8.0% at 700); no measurable GPU time.
- Samples are small (290 to 660 surface rays); repeat with more rays before publishing.
- First end-to-end accuracy against the mesh, self-drawn path at full detail: median 0.04 to 0.05% of model size, RMS 0.09% (knot), 0.16 to 0.31% (figure).

Known limits: surfaces closer than about half a wavelength fuse; coarse detail levels need a longer wavelength; fixed grid bounds scene size;
a pit where an inward corner meets an outward one; glTF import untested.

Closest prior work: procedural phasor noise (phase of summed Gabor kernels); implicit moving least squares and RIMLS;
log-sum-exp smooth max; Gabor Fields, 3DGabSplat, 3D Gabor Splatting; transient rendering; complex-valued holographic radiance fields;
Dirichlet splatting; PhaseSurf metric-phase fields. Links are in the conversation; re-verify each against the full paper before citing.

Not found in searches so far: ripples as phase shifts of the geometry-defining packets; coherence as solidity; echo interference image from a wave-defined scene.

Derivations still to write: small-angle limit reducing the zero-phase surface to implicit MLS; bound on edge rounding versus sharpness p;
fusion distance versus wavelength.

## System 2: One thread (`thread/`, side agent, not independently checked)

One framed curve wound over the shape in doubling passes; any prefix is the whole shape at lower detail.
Agent's figures: bunny error 9.2% at 81 samples, 0.15% at 9,163, 0.06% at 30,167; about 4.1 bytes per sample (entropy estimate, not a written file).
Agent's verdict: point-based rendering with a clever ordering; best used as a storage and streaming order. See `thread/CONCEPT.md`.

## System 3: Support maps (`wild/`, side agent, not independently checked)

A convex shape stored as an image of its farthest point in each direction, drawn directly; sums give Minkowski sums, blends give valid morphs.
Agent's figures: surface error 0.002% to 0.055% RMS; car of 19 parts about 0.8 ms; 100 shapes 2.0 ms against 1.57 ms for exact ray tracing.
Convex parts only. No renderer built this way found in 13 searches (summaries only). See `wild/CONCEPT.md`.

## Before submission

- Re-run every number on a clean machine with nothing else using the GPU.
- Compare against real baselines, not only triangles: implicit MLS, surfel splatting, SDF sphere tracing.
- Full-paper read of each prior-art item; novelty claims limited to what survives that.
- Negative result (2026-12-24): two-wave agreement cannot replace the confirm round. One round + agreement gives the same error as one round alone (cube RMS 0.092% vs 0.033% with confirm; worst 3.5% vs 0.63%); tightened, it removes good pixels first. Both waves share packets, weights and displacements, so they err together (inferred). Table in resonant/CONCEPT.md.
- Ideas still to test: echo view and a second surface layer in the self-drawn path.

## Production gaps (owner asked 2026-12-24 to start closing them)

Added 2026-12-24 (tables in resonant/CONCEPT.md): edge discs cut at outward folds (cube wrong-layer pixels 0.55 to 0.20%, RMS 0.139 to 0.044%); shadows from light-view passes with a confirm round (cube 0.3% wrongly shadowed, knot 1.7% wrongly lit); collision query from the wave sum (knot 0.04 to 0.06% distance error, valid only within about 0.4 wavelengths); dropping-ball scene with hardness and density (one-number squash). Soft outlines were tried and removed at the owner's request. Objects now carry a number and are summed apart, so touching objects no longer fuse unless given the same number; light depth stored in two parts (cube shadows 0.00% wrong, knot 1.57% wrongly lit). Edge wobble fixed by settling each face with its own packets (cube RMS 0.140% to 0.002%, missing 0.58% to 0.01%, looking down at three faces). Edge-on faces now drawn (cube missing pixels 0.000% in three views; extra 0.13 to 0.26%); edge cuts follow ripples so struck faces keep a shared edge (by eye). Open: worst-case error of 3 to 5% on rays skimming a face (undiagnosed); figure still 2.6% missing; ripples do not shade in the self-drawn path. Idea from the owner's question, untried: render convex parts by a Legendre transform of the support map instead of a per-pixel search.

Earlier, resonant self-drawn path: optional back-facing skip (0.34 to 0.21 ms figure, costs accuracy on the cube), single-channel depth buffers (since reverted; 141 MB at 1080p), soft outlines from the surface-test margin (since removed). Tables in resonant/CONCEPT.md.

Open, in rough order of value:
- Resonant: real model import (glTF untested); many objects with their own transforms; outline coverage from the disc pass; memory still 116 MB at 1080p; cost 2 to 6 times the grid path.
- Materials and light: shadows, per-object roughness/metal/glow, sky reflection and mist with shadowed light shafts done in the self-drawn path (standard shading, checked by eye; mist adds 0.09 ms to the final pass at 777×949). See-through by checkerboard layers (no extra passes; final pass 0.02 to 0.16 ms) and dissolve-into-smoke (freed packets as additive puffs; 0.04 to 0.12 ms) done, by eye only; single-sum smoke then built: freed packets stay in the sum, pixels failing the agreement test but holding strength draw as haze (by eye; 1.64 to 2.60 ms against 1.47 ms without, and 1.50 ms for separate puffs). Plasma ball scene built: arcs as per-frame packets whose phase is their jump; white core from the phase-agreeing part of the sum, violet halo from plain strength (by eye; arc pass 0.028 ms). Not compared with ordinary glow sprites. Untested: one-bounce light from lit packets; arcs lighting the scene. Not built: scene reflections, several lights, per-packet materials in the file, smoke shadows. Untested ideas: reflections from a sum along the mirrored ray; translucency from partial strength; per-packet roughness and emission in the file.
- One thread: use as the packet file order (expected about 4 bytes a sample against 16).
- Support maps: automatic split into convex parts; a spatial index; comparison with triangles; orchestrator check of the agent's numbers.

## Packet file order (2026-12-24, side agent, script re-run by the orchestrator)

Node experiment, thread/PACKET_ORDER.md: sphere, cube, torus knot, about 12,000 packets, 3 seeds, .rsp quantisation.
With delta coding and deflate the thread order (progressive levels, a walk inside each) takes 8.5 bytes a packet
against 11.1 for the current progressive order and 16 for today's fixed record; prefix gaps are 1.60 against 1.55
of ideal. In the fixed 16-byte record the order changes nothing. Farthest-point order gives clearly more even
prefixes (1.1 to 1.2 of ideal) than the current progressive order. Untested: how prefixes render, a browser
decoder, real meshes, other packet counts.

## Support maps against triangles (2026-12-24, side agent; timings not re-run by the orchestrator)

wild/CONCEPT.md. At 1280×800, timestamp queries, no shadows or anti-aliasing in either path: car 0.33 ms against
0.013 ms for 87,040 triangles; morph 0.14 against 0.01; 100 shapes 1.19 against 0.023 to 0.056; torus in 16 convex
parts 0.31 against 0.01. Times near 0.01 ms are at the timer's resolution. Earlier accuracy and timing numbers
were confirmed. Meshes sampled from the same support functions blend vertex by vertex into the same Minkowski
blend, so "morphs and sums are unique to this method" does not hold. Splitter: axis-aligned cuts, torus in 16
parts adds 5.8% volume. One GPU only.

## Bounced light (2026-12-24)

Resonant surfaces: one bounce from the light passes' existing position, normal and colour (a reflective shadow map
with no extra pass); 20 samples in the final pass, 0.015 to 0.272 ms at 777×949, by eye only, uncalibrated, no
occlusion of the bounce. Owner wants bounced light tried in all methods: support maps and one thread not started.

Update, same day: the per-pixel bounce is replaced by light gathered per packet (4 rays a frame against the first
384 packets as discs, running average, carried to pixels by the wave sum). Sky visibility against mesh ray
tracing: correlation 0.98 (knot) and 0.965 (figure); 0.25 to 0.30 ms. Gives occlusion and many bounces; the
bounced part is not yet checked against a reference.

Update, later the same day: the running average is gone. 1,024 gathering places (the file's first packets), 64
fixed rays each, spread to all packets; 0.48 ms; 94% settled after one frame, 99.7% after four; glowing
objects now light their surroundings. Sky part: correlation 0.98 (knot), 0.96 (figure).

Support maps speed, 2026-12-24: drawing each part through a 42-plane proxy with a hidden-part pass and normals
from the portal loop brings the gap to triangles (5,120 a shape) from 6.6 to 57 times down to about 3 to 9 times
(car 0.085 against 0.013 ms; 100 shapes 0.161 against 0.023; 1280 by 800, no shadows; side agent's measurement,
not re-run). The earlier "14 to 25 times" understated the 100-shape case (about 50 times). Open: a thin arc of
wrong pixels close to the camera among 100 shapes.

Support maps collision, 2026-12-24 (side agent's measurements, not re-run): the drawn surface and the collider
agree to 0.00012 units at the median over 2,990 pairs (worst 0.063). Stand-ins at "just touching": box wrong in
96% of contacts, 42-vertex hull 36%, 162-vertex 1.8%, 642-vertex 0%. So the gain over a fine hull is one data
for both jobs, not accuracy. GPU narrow phase (same GJK and EPA in a compute shader): 4,096 pairs in 2.3 ms
against 66 ms on the CPU, but 3.8 ms with readback, and slower than the CPU at 64 pairs.

Technical report written 2026-12-24: paper/PAPER.md (11 propositions with proofs, tables from these notes, five figures). Gathered light: still-scene change between frames measured as 0 on the knot; back-facing edge-on discs no longer block (knot 0.982, figure 0.962).

## Showcase, uses, whole scene (2026-12-24, night)

New scenes in resonant/ (`?scene=show|artery|c60|scan|liquid|city`), numbers in paper/PAPER.md section 2.8.
Headlines: showcase 4.1 ms all passes at 1280 by 800; vessel width from the wave sum, median error 0.020 mm on
3.0 to 4.4 mm vessels (4.3% of clicks off by more than a tenth); noisy scan 0.87% in, 0.29% out with the phase
lock off (0.52% on); Hill Valley 352,223 triangles to 168,831 packets, 6.3 ms against 0.11 ms for triangles,
5.8% holes; packed in thread order 7.2 bytes a packet against 16 (11.0 for progressive order with the same codec).
Bug found: NaN sharpness on exactly flat faces (dot product rounding above 1). Cube and figure numbers taken
before the fix should be re-measured. Phase lock hurts the city and noisy data; it is now off for both.
Liquid: particle solver drives packets; first test only, about 20 frames a second, flow not validated.
Not built yet (owner asked): texture lookup through per-packet UVs instead of one colour a packet; soft shadows
with a penumbra; moving the packet build to the GPU; support maps loading scene files (side agent working).

Support maps on real scenes, 2026-12-24 (side agent's measurements, not re-run; page checked to load):
wild/scene.html loads .glb/.gltf/.obj/.babylon and Hill Valley. The town's 351,341 triangles become 41,074 convex
surface patches (337 MB of 32 by 32 maps), drawn at 1.8 to 1.9 ms of GPU time against 0.05 to 0.10 ms for the
triangles (1280 by 800, no shadows; timings moved up to 2 times between runs) plus 7 to 12 ms of CPU a frame.
Against the triangles: 1.3 to 5.9% of pixels missing, 4.8 to 13.6% off in depth by more than 0.25% of the view
range. About 9 triangles a part, so this is a loader that works, not a speed case. One flat colour a part; glass
and wires skipped; no textures or shadows.

Per-pixel pictures and soft shadows, 2026-12-25 (resonant, packets draw themselves): packets carry UV, UV gradient,
texture layer and tint (stride 24 to 36 floats); the wave sum samples a 512-square texture array at each pixel's
own place. Town: 160,703 of 168,909 packets textured; 5.20 ms without, 5.24 with (inside noise); about 170 MB of
texture memory; mean neighbour brightness step 28.1 to 33.0. No textured-triangle reference yet. Packet files
(.rsp, .rsz) do not carry UVs. Soft shadows: blocker search (12 taps) then a filter sized by similar triangles (20
taps), +0.02 ms; by eye only. Haze and smoke still use the hard test.
Proposed for support maps (owner asked how to get past the 41,074 patches): seal each building into a closed solid
(voxels, flood fill from outside), then the existing splitter; detail as texture. Not built.

Build on the GPU, 2026-12-25 (resonant): sharpness, clip faces and phase lock as compute passes over a hashed grid
sorted on the CPU; `?cpu` in the address turns it off. Agreement with the CPU build: sharpness 2e-6, clip faces
identical, phases 0.0005 rad at the 99th centile (worst 0.05, showcase). Times (wall clock, one run): figure 417 to
24 ms, knot 1,005 to 47, showcase 3,165 to 77, Hill Valley at 345,451 packets 22.3 s to 0.24 s. Packet choosing
with typed arrays: 12.7 s to 3.5 s, same packets. Ripple links are now made on the first strike. Left on the CPU:
reading the scene (6 s for the town), choosing packets, coarse cell lists.

Support maps, 2026-12-24: soft shadows from the outline (index.html, collide.html, "Lamp size"): clearance of the
sun ray from each part's outline by seven support lookups, hidden fraction = clearance / (lamp size x blocker
distance), outside the hard shadow only. 777x949, lamp 0.1 against 0: car 0.39-0.46 to 0.46-0.52 ms, 100 shapes
0.79 to 1.25 ms. By eye only. A two-sided ramp failed (inside search climbs to the far side; rings and arcs).
Sealed solids (scene.html, seal.js; agent's numbers, part count and map size re-checked by the orchestrator: 10,096
parts, 83 MB, split 24.3 s): town 41,074 to 10,096 parts, 337 to 83 MB, GPU .82/1.13/.88 to .29/.33/.34 ms, missing
3.40/1.26/5.86 to 2.03/.88/.87 %, depth off > .05 units 5.7/4.8/13.6 to 11.4/11.6/13.2 %. Flood fill does not seal
open shells. Not checked: grouping object by object, colour error, cube and torus through the new path.
Framing agreed with the owner: all three methods are very early; present further gains as likely, not shown.

One thread against existing codecs, 2026-12-24 (thread/codec_compare.mjs, table in thread/PACKET_ORDER.md): same
quantised points to every codec, exact return. Thread order + delta + deflate: 8 to 16% smaller than Morton order;
ties Draco kd-tree on positions of random surface points, 37 to 40% smaller with RGB, 18 to 20% smaller on a
SIMULATED laser scan. As a pre-pass, thread order makes meshoptimizer's vertex codec 8 to 18% smaller and Draco's
sequential mode the smallest on the knot. Not tested: real scans, LAZ, G-PCC, splat formats, meshes. Thread
building is slow on sparse scans (17 s for 244k points). Owner allowed the npm download of draco3d and meshoptimizer.

One thread, real scan and meshes, 2026-12-24 (tables in thread/PACKET_ORDER.md). Real airborne tile (110,000
points): scanner order 2.97 bytes a point for positions, thread 3.09, Morton 3.56; whole records LAZ 5.47, ours 6.36
in file order, 7.94 on the thread. So the simulated scan overstated the gain; thread order helps data with no good
order already. Triangle meshes (made spheres and a knot tube): thread cuts meshoptimizer's vertex data 13 to 52% but
inflates its triangle list; net 17 to 21% worse on spheres, 9 to 24% better on the knot tube; Draco mesh mode is 2.5
to 3.2 times smaller than all. Owner allowed downloading laz-perf (npm) and autzen_trim.laz (not committed).

One thread on real Gaussian splats, 2026-12-24 (thread/splat_compare.mjs, table in thread/PACKET_ORDER.md): two
files (162,598 and 345,217 splats), same 20-byte quantised record in every order. Morton 15.0 to 15.4 bytes a splat,
thread 14.6 to 14.9, thread that also weighs colour 14.2 to 14.5, Draco kd-tree 14.5 to 14.8. A 3 to 5% gain: only
position responds to order; scale, colour and rotation are near noise between neighbours. Not compared with SPZ,
SOG or compressed PLY. Summary of the compression work: thread order clearly helps unordered points with SMOOTH
attributes (our packets, made surfaces), a little on real splats, not on scanner-ordered LiDAR, and not on meshes
through today's index coders.

Streaming, 2026-12-24 (resonant, "Stream this model"; table in resonant/CONCEPT.md): packed file cut into one
deflate piece per level, thread order inside each. Hill Valley 168,909 packets, 1,219,330 bytes (7.22 a packet,
about 1% over the one-block file). Simulated 1 Mbit/s link: first picture after 0.8 s and 8 KB (0.7% of the file),
half the packets after 5.8 s, all after 9.9 s. Simulated link only; ?stream=<url> path not run; flat colour per
packet (no UVs in the file); each level rebuilds everything.

Thread order on LLM weights, 2026-12-24 (side test by an agent; thread/llm/RESULTS.md; numbers are the agent's,
not re-run): distilgpt2 (352,824,413 bytes, Apache-2.0), 3 of 6 MLP blocks, hidden neurons reordered (free, the
function is unchanged). float32 byte planes + deflate 3.413 to 3.412 bytes a weight (under 0.1%); int8 0.2 to 1%;
differencing to the previous neuron made every MLP case larger. Token embedding int8 with the permutation stored:
2.0% smaller, deflate only. Nearest-neighbour to random-pair distance 0.82 to 0.85, too close to 1 for differences
to pay. A free order can carry at most log2(H!) bits, 0.00083 bytes a weight. Sorting hidden units to remove order
redundancy is published (Basu and Varshney, arXiv 1804.02800). Verdict: not worth pursuing. One model only.

Literature survey, 2026-12-24 (Consensus, run by the owner; 16 papers checked against OpenAlex and added to
paper/PAPER.md section 6 and references, marked as read in abstract only). No close match reported for the
resonant-surface definition, two-wavelength unwrapping on point samples, drawing from sampled support functions,
or support-function soft shadows. Thread order does have close relatives: prediction trees (Gumhold 2005, Merry
2006), Hilbert scan for attributes (Chen 2022, 6.1 to 6.5% over Morton), attribute-aware scan orders (Yin 2025).
Owed baselines for thread/: a Hilbert order and a branching prediction tree.

Audit of the second agent's uncommitted changes, 2026-12-24 (read only, nothing of theirs edited). Same machine,
777x949, base = commit 24f4c13 served from an ignored copy. UNRELIABLE: the other agent was running GPU tests at
the same time. wild/index.html GPU ms, base then changed: car no shadow 0.138, 0.157; car hard 0.354, 0.400; car
soft 0.465, 0.452; 100 shapes no shadow 0.111, 0.131; hard 0.754, 1.239; soft 1.337, 1.363. Accuracy unchanged
to slightly better (ellipsoid worst surface error 0.043 to 0.033). Town, base only: patches 1.03 ms, sealed 0.31,
triangles 0.10. thread/fast_thread.mjs matches brute-force nearest-unvisited on 6 cases (0 wrong steps).
Re-run all of it once one agent has the GPU alone.

Post-audit optimisations, fixes and new baselines (2026-12-24, verified alone on RTX 5080 via isolated Chrome CDP at localhost:8124):
- Resonant surfaces (`resonant/index.html`, 1920x1080 GPU timestamps, base vs updated): fixed `model.lock === false` ignored on CPU/GPU builds; 3-target lite shadow sum (`rsFieldLite`); early fragment reject & single-exp discard in `FIELD_FRAG`; perspective-exact oriented ellipsoid footprints in `FIELD_VERT` (FlashGS-inspired); shared quad geometry (~200 MB saved at max=400k); static shadow + GI caching (with `giClean` guard, `giReset` ignoring stale `prevTex` on scene/lighting changes, 12 GI settle rounds, and automatic `lastLightKey` dirty-tracking for `shadow`/`two`/`glow`/`diss`/`single` so programmatic `rs.P.*` toggles cannot leave stale GI; `c60` glow `3 -> 0` settles to `max 0.00031 / rms 0.00006` vs 72 rounds, down from `max 0.277 / rms 0.056` with 6 rounds and no reset; programmatic `rs.P.shadow = true` matches forced GI to `max 0.00000`; `clear` and `soft` verified not to invalidate `lightTex`/`giS`) + compact 48-byte `giBuf`; skipped idle smoke/arc passes; lazy `probe` target; ripple shading normals in self-drawn mode; arc depth occlusion behind electrode/stem; bilinear texture atlas resampling; inverse-transpose normal transform; perpendicular surface error (`surfRms`/`surfP95`/`surfWorst`) added to `measureSplat()`. Fixed `compare()` bug where moving scenes (`show`, `ball: true`) omitted the 5 shadow passes from `out.splat` because `shadowDirty` was cleared before `splatTargets(false)` ran, and marked `plasma` and `diss > 0` as dynamic in `out.isDynamic`. Reverted `f32` camera depth targets (`vis`, `step`) back to `f16`: ablation at 1280x800 proved `f32` did not fix cube skimming-ray error (4.916% unchanged), slightly raised holes on `figure` (1.759% -> 1.843%) and `knot` (0.776% -> 0.882%), and added +1.05 ms (+29%) on `show` at 1080p (3.64 -> 4.69 ms) + 33 MB VRAM, helping only `scan` splat median (0.034% -> 0.022%). Sharpness clamp (`±8 -> ±40`, cap `4000`) ablation: zero measurable change on `cube`, `figure`, `knot` to 4 decimals; `lim / max(-slope, 0.25)` moved 1 grazing ray on `figure` across the 0.06 wrongLayer cutoff (wrongLayer 0 -> 0.084%, rms 0.193% -> 0.138%, worst 4.41% -> 1.54%). Measured 1080p GPU ms (base all-passes -> updated static / dynamic): `figure` no sh/GI 0.551 -> 0.609 / 0.612 ms; `figure` sh+GI 1.498 -> 0.597-0.606 static / 1.393-1.413 dynamic; `knot` no sh/GI 1.026 -> 1.261 / 1.257; `knot` sh+GI 2.465 -> 1.251 static / 2.351 dynamic; `c60` sh+GI 4.486 -> 2.061-2.066 static / 3.601-3.608 dynamic (-20%); `show` (moving ball, sh+GI+glass+mist) 3.792 -> 3.52-3.64 steady / 3.53-3.58 dynamic (all 12 passes every frame); `plasma` (animated arcs) 3.22-3.25 dynamic (5 passes). Accuracy (20k rays vs mesh, 1280x800, f16 depth): `cube` 0.000% holes / 0.657% wrongLayer / med 0.0006% / p95 0.0009% / rms 0.125% / surfRms 0.004%; `cube3face` 0% holes / 0% wrongLayer / med 0.0010% / p95 0.0027% / rms 0.057%; `figure` 1.759% holes / 0.084% wrongLayer / med 0.0464% / p95 0.258% / rms 0.138% / surfRms 0.075%; `knot` 0.776% holes / 0.035% wrongLayer / med 0.0403% / p95 0.152% / rms 0.084% / surfRms 0.038%; `artery` calibre med 0.0214 mm / p95 0.370 mm (n=257, unchanged); `scan` CPU rms 0.294% lock off / 0.523% lock on (unchanged), splat-vs-field med 0.034% / p95 0.342% / holes 0.73%. (Hill Valley `city` not re-measured here: 60 MB external download avoided.)
- Support maps (`wild/support-shaders.js`, `wild/index.html`, `wild/scene.html`, `wild/collide.html`): unified shared WGSL; restored fast `partHit` loop in `sunlight()` when `amp <= 0` (hard shadows) to avoid 16-vertex EPA stack pressure, keeping Step-1-only 2D outline + 16-vertex 2D EPA with umbra early-out + 10-step 2D GJK distance for `amp > 0` (soft shadows). Fixed `shadowPart()` ahead test to check `bq < -rb - 2e-3 * len` or exact entry `enter(pi, ol, d, false).t > 2e-3 * len` instead of exit `t_out > 2e-3 * len`, eliminating false soft self-shadowing on CSG cutouts and overlapping parts (`car` `soft=0.0005` vs `soft=0` pixels with `|dRGB|>20` dropped 1,299 -> 7 silhouette-edge pixels; `torus` maxD 98 -> 50). Measured alone on GPU at 1280x800 (128^2 maps, base -> updated): `car` off 0.170 -> 0.176 ms, hard 0.465 -> 0.378 ms (-19%), soft (0.06) 0.632 -> 0.587 ms (-7%); `bench` (100 shapes) off 0.161 -> 0.167 ms, hard 1.137 -> 1.111 ms (was 1.599 ms before splitting hard out of `shadowPart`), soft (0.06) 1.881 -> 1.480 ms (-21%). Widened `insideProxy()` margin to `0.24 / min(s)`. Guarded degenerate silhouette portals (`tp >= 1e8`) in `refine()`.
- Support maps scenes (`wild/scene.html`, 1280x800, 32^2 maps): GPU compute shader `BAKE_ATLAS` (with 256-byte aligned row stride verified at `S = 32` and non-power-of-two `S = 48`), single-draw collapsed `hide` + `shade` (`partId` per vertex), identity-matrix fast path, frustum culling, zero-alloc near-camera scan. Verified against base on a local 400-box synthetic city (`sealed`, 1,691 parts: GPU 0.443 -> 0.140 ms, 3.2x faster, missing 1.28% -> 1.29%, depthOff 0.24% -> 0.26%; `patch`, 400 parts: 0.101 -> 0.102 ms). Earlier Hill Valley run (not re-run here): patches (41,074 parts) 0.48 ms GPU / 0.3 ms CPU; sealed solids (10,096 parts) 0.25 ms GPU / 0.2 ms CPU.
- Support maps collision (`wild/collide.html`, 1280x800, base -> updated): ported proxy renderer + `refine()` + hardware-filtered `rgba32float` texture array + separate hard-shadow path + centered soft shadows (with `t_in > 2e-3` ahead fix) -> GPU 0.472 -> 0.085-0.094 ms off (5.0-5.5x), 0.714 -> 0.322-0.328 ms hard (2.2x), 0.859 -> 0.433-0.439 ms soft (2.0x). Fixed contact cache key `i*65536+j`. Split GPU narrow phase (`NARROW_GJK` + indirect `NARROW_EPA` with bit-packed faces): 4,096 pairs in 2.03-2.05 ms (2,001-2,016 pairs/ms, base 2.228 ms), 16,384 pairs in 2.25-2.29 ms (7,142-7,269 pairs/ms, base 2.818 ms), 0 touching disagreements, 0 EPA failures. Drawn vs collider agreement (2,990 pairs): median 0.00017 (base 0.00012), p95 0.00209, p99 0.00586, max 0.0629.
- One thread (`thread/fast_thread.mjs`, `codec_compare.mjs`, `splat_compare.mjs`, `packet_order.mjs`, `index.html`): replaced uniform-grid walk with balanced median-split KD-tree (3-way partition + in-leaf swap-removal; fixed stale "2-level grid" comments): 243,775-pt simulated laser scan dropped 28.96 s -> 259 ms (112x faster); `autzen_trim.laz` 846 -> 87 ms; `Halo_Believe.splat` 1,075 -> 319 ms. Added exact 3D Hilbert curve baseline (Skilling 2004, verified 512/512 unit steps): thread beats 3D Hilbert across packets (`levels+Hilbert` 8.84 -> `thread` 8.52 -> `farthest levels+walk` 8.51 B/packet, prefix gap 1.60 -> 1.43-1.52), 200k knot pos+RGB (Hilbert 4.89 -> thread 4.41, Draco seq+thread 4.18), and real splats (`gs_Skull` Hilbert 15.21 -> thread 14.91 / colour-weighted 14.51; `Halo_Believe` Hilbert 14.90 -> thread 14.56 / colour-weighted 14.22). Second-order linear position prediction tested in `packet_order.mjs`: negative result (8.52 at alpha=0.5, 8.60 at alpha=1.0 vs 8.52 first-order).
- Resonant surfaces edge-artifact fix (`resonant/index.html`, 2026-12-24, verified visually + 20k-ray mesh accuracy + 1080p GPU timestamps, 0 errors): extracted exact geometric open-boundary and outward-crease clip planes from source triangles into `clipA`/`clipB` (preserving neighbour-estimated clips for `.rsp` round-trip files; avoiding destructive clipping at inward concave seams), tightened `show` glass `objOf` (`y > -0.798, r < 0.26`) so floor packets under the glass ball aren't tagged as glass, and added smooth silhouette edge coverage + checkerboard glass-rim background fallback. Visual result on `show`: razor-straight floor slab perimeter and corners, clean cube ridge and cube-floor seam (zero black bites), clean yellow/glass sphere rims (zero black rim speckles). Quantitative result (1280x800, 20k rays): `cube` default extra 0.457% -> 0.071% (6.4x), wrongLayer 0.657% -> 0.014% (47x), rms 0.125% -> 0.118%, surfRms 0.0037%; `cube` 3-face extra 0.311% -> 0.052%, rms 0.057% -> 0.011% (5.2x), worst 3.105% -> 0.907% (3.4x), surfRms 0.0018%; `figure` holes 1.843%, rms 0.138%, surfRms 0.0746%; `knot` holes 0.776%, rms 0.084%, surfRms 0.0381%. 1080p GPU ms: `figure` 0.554 / 0.574 plain (0.559 static / 1.340 dyn sh+GI); `knot` 1.109 / 1.180 plain (1.148 static / 2.255 dyn sh+GI); `c60` 2.160 static / 3.702 dyn; `show` 3.87-3.92 dyn (12p + edge AA).

Orchestrator check of the hand-off (2026-12-24, GPU otherwise idle): all four demo pages load and draw; `node thread/packet_order.mjs` reproduces thread 8.52 and farthest levels + walk 8.51 B/packet territory (prefix gaps 1.60 and 1.43 to 1.52, seed spread 0.042); `rs.compare(1920,1080)` on `show` gave 3.60 and 3.62 ms (12 passes, target memory reported 174 MB, not 166). The hand-off quoted 3.87 to 3.92 ms for the same scene, so the report gives 3.6 to 3.9. The ten references added in this pass resolve in OpenAlex (Basu and Varshney also appears as DCC 2017, doi 10.1109/dcc.2017.60). Not re-checked: every other timing and accuracy figure in the pass, Hill Valley on either renderer.

Artery scene rebuilt (2026-12-24, orchestrator): the vessel is now one surface, six bent tapering branches and a 7.2 mm bulge blended into a single distance function (blend reach 1.1 mm at forks, 2.2 mm at the bulge) and cut into triangles by marching tetrahedra on a 0.3 mm grid; no tissue ball. 37,966 packets, holes 0.0%, surface error 0.01% of model size (page readout). Width from `rs.calibre` against the built width, every 40th packet away from forks, ends and the bulge: n = 420 (4 more gave no answer), median error 0.006 mm, 95th centile 0.43 mm, worst 1.57 mm, on widths 2.2 to 4.8 mm. The built width is that of the nearest branch before blending, so some of the tail is the reference and not the method; not separated. The earlier scene (straight tubes in see-through tissue; median 0.021 mm, 95th centile 0.37 mm, n = 257) is still at `?scene=artery&tissue=1`, and the report's artery numbers refer to it. Still a made-up shape: no real scan has been tried.

### 2026-12-24, orchestrator: Hill Valley on support maps re-measured, streaming readout

- `wild/scene.html`, sealed solids (32 voxels, up to 24 parts, flood fill, 32 by 32 maps), after the optimisation pass: 10,096 parts, 83 MB, split 25.4 s; GPU 0.26 ms support maps against 0.08 ms source triangles at 1280 by 800 (page's Measure button, one run, so about 3 times slower); extra 0.12%, missing 0.68%, depth differing by more than 0.05 of 20 units on 9.56% of covered pixels. Patches: 41,074 parts, 337 MB, split 1.9 s, not re-timed.
- Streaming, `resonant/?scene=city&max=200000` at 125,000 bytes a second: 1,191 KB stream, first picture after 0.15 s and 8 KB (0.7%), complete after 9.9 s; levels 5 to 9 show 13,271, 26,113, 50,337, 94,367, 168,909 packets.

### 2026-12-24, second GPU optimisation pass + 64-ray soft-shadow reference + hardware architecture section (verified alone on RTX 5080 via isolated Chrome CDP at localhost:8124, 0 console errors)

- **Support maps (`wild/support-shaders.js`, `wild/index.html`, `wild/collide.html`):**
  - Added `32×32` light-space 2D tile shadow binning (`buildShadowTiles`, conservative inflated radius `rw + amp * maxT * 1.08 + 0.02`, zero-alloc reusable typed arrays) and specialized shadowless proxy pipelines (`allowShadows = false`, stripping 16-vertex EPA arrays).
  - Verified **0 pixel difference** (`maxD = 0`, `diffPx = 0 / 1,024,000`) between tiled and untiled shadows on `car` (hard & soft), `bench` (hard & soft), and `collide.html` (soft).
  - `wild/index.html` GPU ms (`1280×800`, 128² maps, untiled → tiled): `bench` (100 shapes) off `0.160`, hard `1.178 → 0.270` (**4.36×**), soft (`0.06`) `1.581 → 0.394` (**4.01×**); `car` off `0.168`, hard `0.419 → 0.337` (**1.24×**), soft `0.639 → 0.468` (**1.37×**); `torus` off `0.089`, hard `0.380 → 0.237` (**1.60×**), soft `0.592 → 0.376` (**1.57×**); `morph` off `0.027`, hard `0.100 → 0.117`, soft `0.168 → 0.167`.
  - `wild/collide.html` GPU ms (`1280×800`, 36 bodies): off `0.081`, hard `0.422 → 0.288` (**1.47×**), soft (`0.06`) `0.635 → 0.446` (**1.42×**); agreement median `0.00018`.
  - **64-ray Vogel-disc area-light shadow ground truth (`wild.shadowAccuracy`, 256×256, 64 rays/px):** `car` (`0.06`) `r = 0.9998`, all MAE `0.0002` / RMSE `0.0029`, penumbra MAE `0.0314` / RMSE `0.0374` / bias `+0.0020` / P95 `0.0668`; `car` (`0.12`) `r = 0.9995`, penumbra MAE `0.0312` / P95 `0.0722`; `test` (`0.06`) `r = 0.9997`, penumbra MAE `0.0292`; `bench` (`0.06`) `r = 0.9995`, penumbra MAE `0.0305` / bias `-0.0092`; `morph` (`0.06`) `r = 0.9997`, penumbra MAE `0.0297`.
- **Resonant surfaces (`resonant/index.html`):**
  - Added exact `8×8×8` spatial grid over the `K ≤ 1,024` GI gatherers in `SPREAD_FRAG` (`giS` pass on `show` dropped `0.212 → 0.098 ms`, **2.16×** faster; `c60` texel diff vs brute force `maxAbs = 0.000244`, `meanAbs = 0.000007` in `f16`).
  - Added 5-tap `tTex` `anyGlass` pre-check and `if (!moved || (gCov < .999 && selfIsGlass))` guard on `uBack` in `RESOLVE('draw')` (`draw` pass on `show` dropped `~0.87 → 0.56–0.58 ms`, bit-identical output).
  - Updated 1080p GPU ms (`brute → grid + glass fast-path`): `figure` plain `0.553 / 0.586`, sh+GI `0.586` static / `1.250` dyn (vs `1.339`); `knot` sh+GI `1.096` static / `2.111` dyn (vs `2.243`); `c60` `2.193` static / `3.593` dyn (vs `3.698`); `show` (moving, 12p + edge-AA) **`3.485 ms` dyn** (vs `3.633` brute / `3.87–3.92` before glass fast-path).
- **Paper Section 8 (`paper/PAPER.md`):** Added "Future directions: modern GPU algorithms and proposed hardware architecture" covering measured vs unbuilt modern-GPU adaptations and five proposed silicon features (clearly separated as proposed, not simulated or built).
- **Relational compression & branching MST baseline (`thread/relational_compare.mjs`, lossless-verified on `sphere`, `cube`, `knot`, `arch`, `gs_Skull.splat` 32,768):** Closes the owed branching spanning-tree baseline (Merry et al. 2006). On `sphere`/`cube`/`knot` (12k pkts), MST averages **7.54 B/pt** vs **7.58 B/pt** whole-file `One Thread` (residual −0.14 to −0.43 B/pt offset by ~0.27 B/pt tree topology); on `gs_Skull` (32k) MST 15.66 vs Thread 15.58; on multi-component `arch` (8 rotated copies) MST 2.97 vs Thread 3.54 (−16%). Negative results: 1 global reference (+10–81% worse), local hub-and-spoke chunks C=32 (+0.45–1.79 B/pt worse), anchor PCA + 9-shear integer lifting Haar/chain (+0.54–1.08 B/pt worse), and world-axis KD-tree rigid-patch dictionary (breaks rotational symmetry, 4.73 B/pt on `arch`). Positive result: **component-segmented rigid-transform instancing** (`(anchor_id, R, t)` + exact residuals) matched 7/8 rotated copies on `arch` and compressed losslessly to **0.85 B/pt** (`4.16×` smaller than `One Thread`, `5.5×` smaller than 3D Hilbert).
- **Purpose-built compute-first tile-based Resonant engine — full parity + `.rsi` (`RSI2`) + `fastKernel` ablation (`resonant/engine.html` + `resonant/compute-engine.js`, pure WebGPU, zero Babylon.js, verified alone on RTX 5080, 0 errors):** Exploits commutativity of Resonant wave summation (`min(t)` + complex addition) to replace 3DGS-style radix sorting with linear $O(M)$ atomic counting-binning into `16×16` tiles (`proj + scan + bin` = `0.03–0.09 ms` for up to 90.8k packets), running Round 0 + Round 1 + Round 2 + full-res dual-layer glass in FP32 registers (no checkerboard) + shadowed volumetric mist + GGX shading + 1024² FP32 shadow lookup in one compute pass using `6 KB` shared memory (`BATCH = 64`), plus pure-compute multi-bounce GI (`csGiGather` `0.122 ms`, `2.8×` faster than Babylon's `giR`+`giA`, and `8×8×8` `csGiSpread` `0.058–0.098 ms`). Drops 1080p screen + shadow VRAM from `174 MB` (Babylon) to **`12.0 MB` (`14.5×` less)**. Measured 1080p GPU ms (full features, static / dynamic): `cube` `0.393 / 0.663` (`0.000%` holes, `0.0000%` RMS on 5k-ray probe); `figure` (sh+GI) `0.359` (`1.63×` vs Babylon `0.586`) / `1.026` (`1.22×` vs `1.250`); `knot` (sh+GI) `0.689` (`1.59×` vs `1.096`) / `1.507` (`1.40×` vs `2.111`); `c60` (28.3k, sh+GI) `0.889` (`2.47×` vs `2.193`) / `1.780` (`2.02×` vs `3.593`); `show` (36.5k, 5 inst, sh+GI+full-res glass+mist) **`1.279` static / `2.516` dyn** (`1.39×` vs Babylon `3.485`); `arch8` `0.889 / 1.516`; `arch64` (90.8k logical / 9.1k canon = `854 KB` VRAM) **`1.403` static / `2.775` dyn**. End-to-end binary `.rsi` (`RSI2`, thread-ordered delta+deflate canonical packets + 40-byte rigid instance table + sparse exact crease clip planes): `show.rsi` `207 KB` (`5.69 B/pkt`, `2.81×` vs `.rsp`); `arch8.rsi` `25.7 KB` (`1.79 B/logical pkt`, `8.92×`); `arch64.rsi` **`52.5 KB` (`0.579 B/logical pkt`, `27.65×` vs `.rsp`, 30.7 ms encode / 4.9 ms decode / 22.8 ms GPU rebuild, razor-sharp reloaded building edges verified visually)**. Negative ablation: `fastKernel` (compact cubic poly envelope + degree-3 minimax `sincos`) saved only `~3–4%` on curved scenes, was `+3%` slower on sharp scenes, and ~2× worse RMS (`figure` `0.137% → 0.215%`, `knot` `0.086% → 0.137%`); left OFF by default.
- **Full GPU-resident rigid-body support-map physics (`wild/gpu-physics.js` + `wild/collide.html`, verified alone on RTX 5080 at `1280×800`, 0 errors, 0 CPU readback per frame):** Runs `csPrep` → `csBroad` (5 arena walls + body–body pairs) → `csPrepInd` → `csPhysGjk` → indirect `csPhysEpa` → 6× fixed-point `i32` atomic relaxed-Jacobi `csSolveContacts`/`csSolveApply` → `csIntegrate` directly on the shared `parts` (`pbo`) buffer. Measured after 90 warm-up frames (2 substeps/frame, `0` NaN, `0` OOB): `36` bodies = `0.820 ms` phys + `0.088` off / `0.355` hard / `0.525` soft = `1.552 ms` combined (`68` pairs, `187` contacts); `128` bodies = `1.875 ms` phys + `0.233` off / `1.741` hard / `2.475` soft = `4.621 ms` combined (`787` pairs, `917` contacts); `256` bodies = **`2.360 ms` phys** + `0.433` off / `5.411` hard / `7.543` soft = **`10.144 ms` combined** (`2,958` pairs, `1,553` EPA jobs, `2,571` contacts; visually verified stacked cleanly inside arena).
- **Non-triangle analytic SDF sphere-tracing baseline (`wild/sdf-baseline.html`, Hart 1996, 96 steps, 48-step hard / IQ `k=16` soft shadows, unaccelerated linear primitive loop, verified alone on RTX 5080, 0 errors):** `test` (3 shapes, `1280×800`): `0.520` off / `0.945` hard / `0.939` soft; `car` (19 parts + 4 CSG wheel-well cuts, `1280×800`): `3.561` off / `6.292` hard / `6.236` soft (`13–21×` slower than Support Maps `0.168 / 0.337 / 0.468`); `bench` (100 shapes, `1280×800`): `14.896` off / `26.280` hard / `26.400` soft (`67–97×` slower than tiled Support Maps `0.160 / 0.270 / 0.394`); `c60` (60 spheres, `1920×1080`): `11.943` off / `18.564` hard / `19.048` soft (`10–21×` slower than Resonant Compute `0.889` static / `1.780` dyn with sh+GI).
- **Publication figures (`paper/figures/`, 1280×800, UI hidden, visually verified):** Recaptured clean `res-show.png` (edge fixes) and `sm-car.png` (2-sided soft penumbra); added `res-engine-show.png`, `res-engine-arch64.png`, `sm-collide-gpu256.png`, and `sm-sdf-car.png`.

### 2026-12-24, third GPU optimisation & apples-to-apples baseline pass (verified alone on RTX 5080 via isolated Chrome CDP at localhost:8124, 0 console/WebGPU errors)

- **GPU-resident physics 3D spatial grid broad phase + GPU `32×32` shadow tile binner (`wild/gpu-physics.js`, `wild/collide.html`, `1280×800`, zero CPU readback):**
  - Added exact `16×16×16` clamped 3D uniform spatial grid broad phase (`csGridCount`/`csGridScan`/`csGridFill`/`csGridBroad`, `cellSize >= 2*maxR + MARGIN`, verified **exact pair/EPA/contact count parity** against $O(N^2)$ brute force across 256, 512, and 1,024 bodies) and 100% GPU-resident `32×32` light-space shadow tile binner (`csShBounds`/`csShCount`/`csShScan`/`csShFill` + `copyBufferToBuffer` into `ubo`, `0.028–0.046 ms`, verified **`0 / 1,024,000` pixel difference**, `maxD = 0`, vs untiled hard and soft shadows).
  - Measured after 90 warm-up frames (2 substeps/frame, `0` NaN, `0` OOB): `36` bodies = `0.846` phys + `0.046` bin + `0.087` off / `0.256` hard / `0.426` soft = **`1.512 ms`** combined; `128` bodies = `1.903` phys + `0.044` bin + `0.233` off / `0.961` hard / `1.714` soft = **`4.064 ms`** combined; `256` bodies = `2.463` phys + `0.041` bin + `0.430` off / **`2.441` hard (`2.21×` vs `5.406`) / `4.906` soft (`1.54×` vs `7.539`)** = **`7.443 ms`** combined (vs `10.242` untiled); `512` bodies = `2.759` phys + `0.033` bin + `0.520` off / `3.124` hard / `6.356` soft = **`9.330 ms`** combined (`6,031` pairs, `3,109` EPA, `4,877` contacts); `1,024` bodies = **`2.968` phys** (vs `3.102` brute) + `0.028` bin + `0.672` off / `4.350` hard / `9.288` soft = **`12.250 ms`** combined (`81 FPS`, `13,861` pairs, `7,215` EPA, `10,182` contacts, visually verified stacked cleanly inside arena).
- **Resonant compute tile engine: frustum culling + progressive prefix LoD + `shader-f16` split-SoA workgroup tiles (`resonant/compute-engine.js`, `resonant/engine.html`, `1920×1080`):**
  - **Instance frustum culling (`csCullInst`):** Exact 4-plane + near/far sphere test per instance. On zoomed/panned `arch64` (`dist = 3.8`, `target = [2.2, 0, 1.8]`): culls `25/65` offscreen instances (`65 → 40`), cuts tile refs **`4.99M → 2.59M` (`1.93×` less)**, speeds up resolve **`4.215 → 3.244 ms` (`1.30×`)** and static frame **`6.384 → 5.369 ms` (`1.19×`)**.
  - **Progressive prefix LoD (`progLod`, `lodMinPx = 5.5`):** Keeps `show` hero camera at 100% packets (`holes 0.081% → 0.000%`, `surfRms 0.0900% → 0.0910%`) while cutting dynamic frame time **`2.547 → 1.932 ms` (`1.32×`)** via automatic prefix LoD in the 1024² shadow map; on `arch64` (`d=9.5`) dynamic `2.737 → 2.512 ms` (`surfRms 0.050% → 0.064%`), and zoomed out (`d=15`) static **`0.855 → 0.660 ms` (`1.30×`)** and dynamic **`1.914 → 1.565 ms` (`1.22×`, `surfRms 0.045% → 0.079%`)**.
  - **`shader-f16` split-SoA workgroup tiles (`ProjEval16` 48 B + Round-0-only `ProjClip16` 24 B, `f32` `pos`/`phase`):** Cuts `evalSumAt` shared memory **`2.33×` (`7 KB → 3 KB`)** with identical 5k-ray surface accuracy (`show` `0.1608%` RMS exact match; `cube` `0.0000%`; `c60` `0.4640%` vs `0.4651%`), matching `f32` within `±1–2%` on RTX 5080 Blackwell (`show` dyn `2.496 → 2.492 ms`, `c60` static `0.879 → 0.869 ms`, `arch64` dyn `2.773 → 2.733 ms`), confirming Blackwell's `evalSumAt` is SFU/ALU-bound (`exp`/`cos`/`sin`) rather than shared-memory-bandwidth-bound.
- **Negative ablation — WebGPU `subgroups` quad-portal sharing in Support Maps (`wild/support-shaders.js`, tested and reverted):** Tested parallel 4-lane silhouette diamond (`q1`) and leader-quad flat-face zero-lookup broadcast (`q2`) via `quadBroadcast` in `fsProxy` (`1280×800`). Both were slower on all four scenes (`car` off `0.174 → 0.188 / 0.222 ms`, `bench` off `0.161 → 0.208 / 0.266 ms`, `torus` `0.090 → 0.102 / 0.139 ms`, `test` `0.053 → 0.059 / 0.080 ms`) and `q2` degraded cylinder rim accuracy (`tCyl` `surfRms 0.062% → 7.10%`) because Tint's subgroup uniformity rules forbid `quadBroadcast` after hidden-depth `discard` and L1 texture cache already handles coherent 2×2 quad reads cheaply. Reverted cleanly.
- **Apples-to-apples proxy-bounded analytic SDF baseline (`wild/sdf-baseline.html`):** Added instanced OBB proxy rasterization + slab-bounded per-primitive sphere tracing + `32×32` light-space tiled shadows alongside linear-scan SDF (fixing `rbox` `halfExt = max(dims, 0.09)` and visually verifying the car):
  - `test` (`1280×800`): linear `0.555 / 1.222 / 1.221` → **proxy SDF `0.038 / 0.151 / 0.168 ms`** vs Support Maps **`0.053 / 0.109 / 0.147 ms`** (SM `1.39×`/`1.14×` faster hard/soft).
  - `car` (`1280×800`): linear `3.742 / 8.423 / 8.435` → **proxy SDF `0.142 / 0.868 / 1.075 ms`** vs Support Maps **`0.174 / 0.334 / 0.453 ms`** (SM `2.60×`/`2.37×` faster hard/soft).
  - `bench` (`1280×800`): linear `15.728 / 39.515 / 39.458` → **proxy SDF `0.090 / 0.454 / 0.576 ms`** vs Support Maps **`0.161 / 0.269 / 0.389 ms`** (SM `1.69×`/`1.48×` faster hard/soft).
  - `c60` (`1920×1080`): linear `11.824 / 23.915 / 23.897` → **proxy SDF `0.305 / 2.266 / 4.058 ms`** vs Resonant Compute (sh+GI) **`0.869–0.879` static / `1.752–1.794 ms` dyn** (`2.3–4.7×` faster than proxy SDF soft shadows while adding multi-bounce GI).

### 2026-12-24, next-gen lossless compression research & live `RSI3` codec (`thread/advanced_compress.mjs`, `thread/packet_carc.mjs`, `resonant/engine.html`)

- **Bit-exact lossless compression breakthrough on oriented surfaces (`node thread/advanced_compress.mjs`, every row round-trip verified):** Combining (1) 2nd-order parabolic osculating-surface geometry prediction from already-decoded causal neighbor normals (0 overhead bits), (2) zero-topology causal spatial k-NN linear MLS attribute prediction once `p_k` is decoded (eliminating dead-end jump spikes with 0 topology bits), and (3) a step-distance-conditioned 30-bit adaptive binary range coder (`CARC`):
  - `sphere` (12k pkts, 13 B raw): Hilbert+Def `10.01` → Thread+Def `9.48` → Thread+Brotli `8.49` → Pred+Deflate `6.10` → **Parabolic+Causal+CARC `5.27 B/pt` (`−44.5%` vs Thread+Def)**; position alone **`3.07` vs `4.08` 16-level Context Octree (`−24.8%`)**.
  - `knot` (12k): Thread+Def `9.63` → Pred+Deflate `6.94` → **Parabolic+Causal+CARC `6.10 B/pt` (`−36.7%`)**; position **`3.31` vs `4.01` Context Octree (`−17.5%`)**.
  - `cube` (12k): Thread+Def `3.64` → **`3.15 B/pt` (`−13.4%`)**; position **`2.94` vs `3.22` Context Octree (`−8.7%`)**.
  - `arch` (8 copies, 12k): Thread+Def `3.54`, Thread+Brotli `2.95`, Parabolic+Causal+CARC `3.42` (position **`2.94` vs `3.72` Context Octree**; drops to `0.53 B/logical pkt` with `RSI3` instancing).
  - Real Gaussian splats (`50k` each): `gs_Skull` `15.38 → 14.79` (`−3.8%`), `Halo_Believe` `15.75 → 15.06` (`−4.4%`); Context Octree edges positions by `0.08–0.11 B/pt` (`3.58`/`3.78` vs `3.69`/`3.86`), and $SO(3)$ quaternion sign canonicalization (`q ≡ -q`) gives **0.00 B/pt** (honest negative result confirming real splat attributes are locally near-white-noise).
  - Real airborne LiDAR (`autzen_trim.laz`, 110k positions): Thread+Def `2.85` → Thread+CARC **`2.66`** (`−6.7%`, beating Context Octree `2.88` by `−7.6%`), Thread+Brotli `2.47` (`−13.3%`).
- **Live browser `RSI3` & progressive `RSI4` codec (`thread/packet_carc.mjs` + `thread/progressive_compress.mjs` + `resonant/engine.html`, verified via headless Chrome CDP across all 7 scenes, 0 errors + visual parity):**
  - **Progressive hierarchical parent-subdivision (`node thread/progressive_compress.mjs`, 100% lossless verified):** Anchoring each level-$L$ point to its nearest coarse parent in $0..L-1$ turns 180° causal extrapolation into 360° coarse-to-fine interpolation, slashing progressive `.rss` (`8.51 B/pt` mean) to **`4.93 B/pt` (`−42.1%`)**: `sphere` **`5.00`** (`−52.6%` vs `10.55`, beating even non-progressive whole-file `5.27` via normals `1.61 → 1.06 B/pt`!), `cube` `3.56` (`−18.3%`), `knot` `6.23` (`−41.5%`, only `+0.13` over whole-file `6.10`).
  - **Live `RSI4` (default progressive, preserves native GPU `progLod` after reload; verified on reloaded `arch64.rsi` at `dist=15`: `activeBudget 90,823 → 49,462`, `tileRefs 433k → 325k`):** `show.rsi` **`189.3 KB` (`5.19 B/pkt`, `3.08×` vs `.rsp`)**, `arch64.rsi` **`52.3 KB` (`0.575 B/logical pkt`, `27.81×` vs `.rsp`, `66.9 ms` decode)**, `c60.rsi` `185.5 KB` (`6.56`), `figure.rsi` `60.2 KB` (`6.92`), `knot.rsi` `127.3 KB` (`8.22`), `cube.rsi` `28.9 KB` (`5.04`). Non-progressive `RSI3` achieves `174.3 KB` (`4.78`) on `show` and `48.1 KB` (`0.529`, `30.23×`) on `arch64`. Fixed golden-ratio GI gather stride for legacy thread-ordered `fromRsi` files.

### 2026-12-24, Pass 5: Hill Valley + UV textures in tile engine, Round-2 early-exit, always-tiled 64×64 GPU shadows, `wild/index.html` lean compile, Draco + Brotli 7-dataset proof (verified alone on RTX 5080, 0 console/WebGPU errors)

- **Tile engine Hill Valley + per-pixel UV textures + Round-2 early-exit (`resonant/compute-engine.js`, `resonant/engine.html`, `1920×1080`):**
  - Added zero-Babylon `.babylon` JSON + parallel texture loader for Hill Valley (`167,197` packets, `343,229` triangles, `101` textures in a `512²` mipmapped `texture_2d_array` atlas, `lock = false`, `lambda = 0.03`), per-pixel UV affine lookup in `SHADER_RESOLVE` and `SHADER_RESOLVE_F16` (zero overhead when `uvTex = 0`), a textured pure-WebGPU source-triangle reference (`SHADER_TRI`), and workgroup-uniform + per-thread Round-2 convergence early-exit (`shNeedR2`/`shR2U`).
  - **Hill Valley at 1920×1080 (same Chrome session, shadows + GI + UV textures ON):**
    - Tile engine (`engine.html`, `167,197` pkts, `12 MB` screen+shadow targets): **`2.018 ms` static / `4.125 ms` dynamic** Gaussian (`1.860 / 3.903 ms` FastPoly; **`2.020 / 3.638 ms`** Gaussian with `progLod`, **`1.861 / 3.436 ms`** FastPoly with `progLod`); without UV lookup `1.597 / 3.563 ms` (`+0.42 ms` static / `+0.56 ms` dyn for per-pixel UV lookup). Pure-WebGPU textured source triangles (`343,229` tris): **`0.062 ms`**.
    - Babylon page (`resonant/index.html?scene=city&max=200000`, `168,909` pkts, `352,223` tris, `174 MB` screen targets): **`2.599 ms` static / `5.631 ms` dynamic** (`0.111 ms` Babylon triangles). Tile engine is **`1.29×` faster static / `1.36×` faster dynamic (`1.55×` with `progLod`)** at `14.5×` less screen-target VRAM; visually verified side-by-side against the textured triangle reference.
  - **Round-2 early-exit on existing scenes at 1920×1080 (Gaussian static / dyn, 5k-ray accuracy):** `show` **`1.182 / 2.228 ms`** (FastPoly `1.123 / 1.953`, `0.081%` holes, `0.000%` median, `0.0889%` surfRms); `cube` `0.326 / 0.538` (`0.000%` holes/RMS); `figure` `0.398 / 1.094` (`0.045%` median); `knot` `0.580 / 1.281` (`0.0314%` median); `c60` `0.923 / 1.843`; `arch64` `1.330 / 2.490`.
- **GPU physics always-tiled `64×64` circle-culled shadow binning + `penBound` early-exit + O(1) linked-list 2D EPA (`wild/gpu-physics.js`, `wild/collide.html`, `wild/support-shaders.js`, `1280×800`):**
  - Removed the `opts.gpuShTiles` fallback toggle so GPU-physics mode always bins light-space shadow tiles (`SH_G = 64`, `MAX_SH_REFS = 2,097,152`, exact 2D circle-vs-tile-AABB intersection test), added exact separating-plane `penBound` early-exit in Step-1 and 2D GJK, and replaced the `array<vec2f, 16>` shift loop in 2D EPA with an O(1) circular linked list (`array<vec4f, 12>`). Verified `shTilesActive: true`, `0` NaN, `0` OOB across all body counts:
    - `256` bodies: `2.382` phys + `0.149` bin + `0.432` off / `2.467` hard / **`4.091` soft** (was `4.906`) = **`6.699 ms` combined** (was `7.443`).
    - `512` bodies: `2.718` phys + `0.110` bin + `0.519` off / `3.064` hard / **`5.346` soft** (was `6.356`) = **`8.319 ms` combined** (was `9.330`).
    - `1,024` bodies: `2.892` phys + `0.077` bin + `0.676` off / `4.339` hard / **`7.675` soft** (was `9.288`, `−17.4%`) = **`11.080 ms` combined** (was `12.250`, `−9.6%`).
- **`wild/index.html` cold shader startup cut (`wild/support-shaders.js`, `wild/index.html`, fresh empty Chrome profile / cold shader cache):**
  - Root cause of remaining `~6.9 s` compile stall after `d5cd33f`: `PROXY` compiled dead `exact()` and legacy `9× fev()` Newton-polish branches inside `enter()`, `shadowPart()` called full `enter()` (dragging it into `fsBack` too), and `outside`/`inside` compiled identical `fsProxy` twice in parallel while `draw`/`shadowRef` contended for compiler threads.
  - Added `lean = true` mode to `WGSL` (omits dead `exact()` + legacy polish in `PROXY`), decoupled `shadowPart()` via 10-line `portalAhead()` reusing Step-1 `(A,B,C)`, merged `fsProxy`/`fsProxyInside` via `@builtin(front_facing)`, and deferred `inside`, `NoSh`, `draw`, `measure`, `shadowRef` until after `outside`+`back` resolve.
  - **Cold-cache startup (fresh `--user-data-dir`, navigation → first frame):** `8,002 ms` (post-`d5cd33f` baseline; `25.7 s` pre-`d5cd33f`) → **`3,467 ms` (`2.31×` faster)**; `outside` compile `6,882 → 2,082 ms` (`3.31×`), `back` `2,588 → 1,138 ms` (`2.27×`), deferred `inside` `6,714 → 317 ms` (`21.2×`, hits compiled cache). Also cut `wild/index.html` runtime soft shadows: `car` `0.288 → 0.194 ms` (`64`-ray `allMae = 0.0002`, `corr = 0.9987`, `penumbraMae = 0.0331`), `bench` `0.216 ms`.
- **Google Draco (`draco3d`, `SetSpeedOptions(0,0)`) + Brotli-11 head-to-head on all 7 lossless datasets (`node thread/advanced_compress.mjs`, 100% bit-exact multiset verified):**
  - `sphere (12k)`: `Pred+CARC` **`5.27`** vs Thread+Def `9.48` (`−44.5%`), Thread+Brotli `8.49` (**`−38.0%`**), Draco KD-tree `9.86` (**`−46.6%`**), Draco Seq (thread) `8.69`; pos **`3.07`** vs Draco KD `4.16`.
  - `cube (12k)`: `Pred+CARC` `3.15` vs Thread+Def `3.64` (`−13.4%`), Thread+Brotli `3.21` (`−1.8%`), Draco KD **`3.13`** (`+0.8%`), Draco Seq `3.96`; pos **`2.94`** vs Draco KD `3.00`.
  - `knot (12k)`: `Pred+CARC` **`6.10`** vs Thread+Def `9.63` (`−36.7%`), Thread+Brotli `8.81` (**`−30.8%`**), Draco KD `10.07` (**`−39.4%`**), Draco Seq `8.95`; pos **`3.31`** vs Draco KD `4.08`.
  - `arch (8 copies)`: Thread+Brotli **`2.95`** (`+16.1%`), `Pred+CARC` `3.42` vs Draco KD `3.72` (`−8.0%`), Draco Seq `4.24`; pos **`2.94`** vs Draco KD `3.54`.
  - `gs_Skull` / `Halo_Believe` (50k real splats): Octree+Causal **`14.69 / 14.98`**, `Pred+CARC` `14.79 / 15.06` vs Thread+Brotli `14.80 / 15.12` (`0.0% / −0.4%`), Draco KD `15.18 / 15.34` (`−2.6% / −1.8%`), Draco Seq `15.01 / 15.21`.
  - `autzen_trim.laz` (110k LiDAR): Thread+Brotli **`2.47`** (`+7.5%`), `Pred+CARC` `2.66` vs Draco KD `2.83` (`−6.1%`), Thread+Def `2.85` (`−6.7%`), Context Octree `2.88`. Note: Draco WASM encodes/decodes ~4–10× faster (`6–78 ms` / `3–23 ms`) than pure-JS `packet_carc` (`39–337 ms` / `36–270 ms`).

### 2026-12-25, Pass 6: Deferred support-map renderer + Z-skipped shadow tiles, Resonant front-slab compaction + post-convergence UV + Hill Valley crease clips, and `RSI5` canonical tangent-frame subdivision codec (verified alone on RTX 5080, isolated headless Chrome CDP via port 8124, 0 console/WebGPU errors)

- **Support-map 2-pass deferred renderer + `portalAhead()` + light-depth Z-skip + 12-kind instancing + texture-cached GPU physics (`wild/collide.html`, `wild/gpu-physics.js`, `1280×800`):**
  - Eliminated 3–6× `@builtin(frag_depth)` overdraw multiplication of `sunlight()` via a 2-pass deferred renderer (Pass 1: `gbPos` `rgba32float` + `gbNorm` `rgba16float` + `depth32float` with zero shadows; Pass 2: single fullscreen lighting + shadow pass), replaced 24-iter `enter()` in `shadowPart()` with 8-iter `portalAhead()` + fast Step-1 hard shadows + world-space `bq`/`off2` pre-cull, packed conservative `(zHiQ << 16) | bodyIdx` light-depth Z-rejection into `shList` (`shMeta[3]`), collapsed 1,024 draws into 12 instanced kind draws, and switched GPU physics lookups to hardware `textureSampleLevel` + coalesced `gridPosR`.
  - **Bit-exact pixel & fallback verification:** GPU soft/hard shadow PNGs (`shTiles = true` + Z-skip) matched brute-force untiled (`shTiles = false`) **byte-for-byte** on 256 GPU bodies (`412,150` bytes), 1,024 GPU bodies (`452,150` soft / `447,344` hard), and 36 CPU-simulated bodies (`310,119` bytes; `0.190` vs `0.296 ms`); forced non-`float32-filterable` storage fallback verified on 256 GPU bodies (`phys 2.371 ms`, `soft 1.009 ms`, `combined 3.460 ms`, `0` NaN/OOB/errors); 500-pair drawn-vs-collider `agreement()` median `0.00018`, p95 `0.00211`, `0` EPA failures.
  - **1280×800 GPU timestamps (`col.gpuWorldBench`, 2 substeps, `0` NaN/OOB, `shTilesActive: true`):**
    - `256` bodies: `2.146` phys + `0.146` bin + `0.444` off / **`0.608` hard** (was `2.497`) / **`0.728` soft** (was `4.103`, **`5.64×`**) = **`3.214 ms` combined** (was `6.677`, **`2.08×`**).
    - `512` bodies: `2.320` phys + `0.111` bin + `0.524` off / **`0.666` hard** (was `3.061`) / **`0.808` soft** (was `5.302`, **`6.56×`**) = **`3.539 ms` combined** (was `8.294`, **`2.34×`**).
    - `1,024` bodies: **`2.663` phys** (was `2.972`) + `0.079` bin + `0.668` off / **`0.799` hard** (was `4.242`, **`5.31×`**) / **`0.942` soft** (was `7.593`, **`8.06×`**) = **`3.807 ms` combined** (was `10.878`, **`2.86×`**, `262 FPS`). Trade-off: `+24 MB` G-buffer VRAM at 1280×800.
- **Resonant compute tile engine front-slab compaction + adaptive backface cone + post-convergence UV lookup + Hill Valley GPU crease clips (`resonant/compute-engine.js`, `resonant/engine.html`, `1920×1080`):**
  - Added exact workgroup-atomic `[tileMinT, tileMaxT]` front-slab compaction (`shSlabVid[256]`, caching directly into `shPkts` whenever `slabCnt ≤ 64` so Rounds 1–2 stream zero global VRAM; guarded glass `tGl < 50.`), adaptive backface cone culling in `csProject` (`0.35` on creased scenes with `gateCos = 0.77`, `0.55` on smooth curved scenes), post-convergence dominant-packet UV lookup with per-triangle `uvLim` clamping + alpha-cutout guard (`texel.a >= 0.4`, eliminating Hill Valley's black trim-sheet/cutout outlines at zero render cost; cuts UV overhead `+0.421 → +0.010 ms`), and enabled `csSharp` neighbor crease clips on Hill Valley (`(!soup || def.skipClips) && def.crease > 0`). Both `shader-f16` and `f32` `SHADER_RESOLVE` paths verified (`show` F32 `1.086 / 1.825 ms`, `city` F32 `1.507 / 3.331 ms`, identical 5k-ray accuracy).
  - **1920×1080 GPU timestamps (Gaussian static / dyn, FastPoly static / dyn; 5k-ray static-pose accuracy at 1280×800, 2k-ray on `city`):**
    - `show`: `1.189 / 2.216` → **`1.008 / 1.739 ms`** (`−15.2% / −21.5%`; FastPoly **`0.951 / 1.686`**; `holes 0.081%`, `surfRms 0.0889%`).
    - `arch64`: `1.331 / 2.485` → **`0.982 / 1.770 ms`** (`−26.2% / −28.8%`; `holes 2.401%`, `surfRms 0.0494%`).
    - `c60`: `0.926 / 1.797` → **`0.823 / 1.626 ms`** (FastPoly `0.756 / 1.551`; `holes 2.744%`, `surfRms 0.1517%`).
    - `knot`: `0.580 / 1.273` → **`0.534 / 1.167 ms`** (FastPoly `0.486 / 1.113`; `holes 3.715%`, `surfRms 0.0456%`).
    - `figure`: `0.406 / 1.092` → **`0.361 / 1.021 ms`** (FastPoly `0.329 / 0.965`; `holes 1.604%`, `surfRms 0.0691%`).
    - `cube`: `0.336 / 0.538` → **`0.259 / 0.440 ms`** (`0.0000%` holes/RMS).
    - **Hill Valley (`city`, 167,197 pkts, 101 textures at 512²):** `2.018 / 4.125` → **`1.358–1.397 / 3.170 ms`** Gaussian (`−32.7% / −23.2%`; **`1.331 / 3.150`** FastPoly; **`1.355 / 2.632`** with `progLod`; `1.348 / 3.202` without UV; `0.062 ms` pure-WebGPU textured triangles = `22×` static; 2k-ray accuracy: `holes 2.036%`, `wrongLayer 4.072%`, `surfRms 0.1586%`, zero black outlines).
- **`RSI5` Canonical Tangent-Frame Surface Subdivision Codec + `#![no_std]` Rust WASM (`thread/packet_carc.mjs`, `thread/rsi5_wasm.rs`, `thread/rsi5_wasm.wasm`, `thread/subdiv_compress.mjs`, `resonant/engine.html`, 100% bit-exact JS↔WASM lossless verified):**
  - Deterministic alternating-45° quincunx tangent-frame child slots snapped along the dominant normal axis onto exact analytic or raw triangle-mesh surfaces + zero-bit dead-slot skipping (`dNear < 0.65 * minSep`) + deferred Tangent-Frame Cubic Hermite height prediction (10-term local tangent patch + 3-step Newton ray intersection on occupied slots) + Parent-Anchored 11-term 3D-Cubic MLS (`[1, u, v, u², uv, v², u³, u²v, uv², v³, h]`, $O(1)$ planar fast-path) + level-warm-started 14-bit CARC, accelerated by a standalone `169.7 KB` `#![no_std]` Rust SIMD128 WASM binary (`4.2×` smaller toolchain than Draco's `617.9 KB` WASM + `102.6 KB` JS glue; `2.4×–3.2×` faster than V8 JS, 100% bit-exact cross-decoded with JS):
    - `sphere (12k / 48k)`: **`0.75 B/pt` (`8.8 KB`, WASM dec `91 ms`) / `0.63 B/pt` (`29.5 KB`, `263 ms`)** vs Draco KD `9.87 / 8.96` (`9–10 ms`, **`13.11× / 14.22×`** smaller) and Draco Mesh Edgebreaker `4.59 (45.9 KB, 23 ms) / 3.12 (124.8 KB, 25 ms)` (**`5.20× / 4.23×` smaller file**); surface RMS `0.00097%`.
    - `cube (12k)`: **`0.12 B/pt` (`1.4 KB`, WASM dec `29 ms`)** vs Draco KD `3.20` (**`27.75×`**; `3.02` on RSI5), `sag/nor/col = 0.00/0.00/0.00`; surface RMS `0.00000%`.
    - `knot (12k / 48k)`: **`1.69 B/pt` (`19.8 KB`, WASM dec `62 ms`) / `0.89 B/pt` (`41.8 KB`, `257 ms`)** vs Draco KD `10.08 / 9.16` (**`5.95× / 10.26×`**) and Draco Mesh Edgebreaker `5.22 (61.1 KB, 10 ms) / 3.69 (173.0 KB, 32 ms)` (**`3.08× / 4.13×` smaller file**); surface RMS `0.00095%`.
    - `organic-mesh (12k / 48k)` *(non-analytic multi-octave bumpy/ridged sculpted triangle mesh, raw triangle raycast snapping)*: **`3.45 B/pt` (`40.5 KB`, WASM dec `68 ms`) / `2.56 B/pt` (`119.9 KB`, `269 ms`)** vs Draco KD `9.98 / 9.09` (**`2.89× / 3.56×`**) and Draco Mesh Edgebreaker `6.27 (62.7 KB, 10 ms) / 4.68 (187.1 KB, 25 ms)` (**`1.55× / 1.56×` smaller file**, `1.82–1.83×`/pt); surface RMS `0.00097%`.
    - `arch-tower (12k)` *(non-analytic creased multi-part building triangle mesh)*: **`0.72 B/pt` (`8.4 KB`, WASM dec `40 ms`)** vs Draco KD `3.80` (**`5.28×`**); surface RMS `0.00086%`.
  - **Live WASM-accelerated `RSI5` engine round-trip across all 6 scenes (`codec = 3`, `thread/rsi5_wasm.wasm`, 5k-ray static-pose accuracy, `0` JS/WebGPU errors):** `arch64.rsi` **`23.6 KB`** (`0.266 B/logical pkt`, `60.26×` vs `.rsp`, WASM dec **`61 ms`**), `show.rsi` **`67.9 KB`** (`1.908 B/pkt`, `8.39×`, `holes 0.000%`, `surfRms 0.0270%`, WASM dec **`140 ms`** vs `411 ms` JS), `c60.rsi` **`92.6 KB`** (`2.892 B/pkt`, `5.53×`, `surfRms 0.1558%`, WASM dec **`197 ms`**), `figure.rsi` **`37.5 KB`** (`3.617 B/pkt`, `4.42×`, `surfRms 0.0677%`, WASM dec **`63 ms`**), `cube.rsi` **`6.3 KB`** (`1.122 B/pkt`, `14.26×`, `0.0000%` holes/RMS, WASM dec **`18 ms`**), `knot.rsi` **`72.0 KB`** (`4.757 B/pkt`, `3.36×`, `surfRms 0.0491%`, WASM dec **`90 ms`**). Honest trade-offs: Draco Mesh Edgebreaker WASM still decodes `4×–10×` faster (`10–32 ms` vs `29–269 ms`) because it walks explicit triangle connectivity without spatial k-NN or `10×10`/`11×11` MLS solves; `RSI5` applies to generated surface clouds, not pre-existing LiDAR/external splat scans; flat low-poly boxes (`cube`, `arch-tower`) store fewer total bytes as 8–176-vertex triangle meshes.

### 2026-12-24, RSI5 against Draco at equal surface error (orchestrator)

Rate against error, `node thread/rd_compare.mjs` (orchestrator, 2026-12-24, one deterministic run, about 12,000 points or vertices a shape; every method is given the surface, and its decoded points are measured against it). Draco is run as intended here: float positions and normals with quantisation, so its mesh mode can predict normals. At RSI5's own precision (16-bit positions, surface error about 0.001% of the radius): sphere RSI5 8.8 KB against Draco mesh 35.2 to 36.2 KB (about 4 times smaller); knot 19.8 against 42.4 to 49.8 KB (2.1 to 2.5 times); sculpted mesh 40.5 against 40.7 to 41.9 KB (level; the mesh has 10,242 vertices to RSI5's 12,000 points). The earlier table's Draco mesh sizes (45.9, 61.1, 62.7 KB) were inflated by feeding it pre-quantised integers with normals as a generic attribute. Draco's kd-tree point mode stays far larger (115 to 133 KB at 16 bits). If a coarser surface is acceptable, Draco mesh at 12-bit positions (surface error about 0.013%) is 20 to 26 KB, smaller than RSI5 on the sculpted mesh; RSI5 has no coarser setting to compare. Limits: three shapes, colours a smooth function of position, normal error on the sculpted mesh is floored at about 0.54 degrees by how the reference is matched, and a mesh also stores connectivity.

### 2026-12-24, Pass 8: Variable-bit-depth `RSI5` (`posBits = 10..16`, `norBits = 8..16`) Rate–Distortion curve vs properly-configured Draco Mesh (`thread/rd_compare.mjs`) + `resonant/engine.html` animated-pose & `.rsi` reload accuracy fixes

- **Variable-bit-depth `RSI5` (`thread/packet_carc.mjs`, `thread/rsi5_wasm.rs`, `thread/rsi5_wasm.wasm`, backward-compatible header):**
  - Packed `posShift = 16 - posBits` (`0..6`) and `norShift = 16 - norBits` (`0..8`) into unused upper bits of header `u16[0]` (`(usedLevels & 31) | (posShift << 5) | (norShift << 9)`; `0` = identical to legacy 16/16 `RSI5`), keeping deterministic lateral coordinates `(bVal, cVal)` at full 16-bit precision (`0` bits) while quantizing the 1D sagitta and octahedral normals in closed-loop DPCM. Every `(posBits, norBits)` setting is 100% bit-exact cross-decoded between Rust WASM and pure JS (`node thread/rd_compare.mjs`, 27/27 settings verified).
  - **Matched-error comparison against properly-configured Draco Mesh (Edgebreaker with float positions + `NORMAL` attribute quantization) and Draco KD (`node thread/rd_compare.mjs`, `12k` pts vs `10.2k–12k` mesh verts):**
    - **`sphere (12k)`:**
      - `pos 10, nor 8` (`0.062%` surf, `0.370°` vs Draco `0.383°`): **`8.4 KB`** (`0.72 B/pt`) vs Draco Mesh `17.4 KB` (**`2.07×`** smaller file, `2.40×`/pt) / Draco KD `76.9 KB`.
      - `pos 12, nor 10` (`0.016%` surf, `0.092°` vs `0.109°`): **`8.2 KB`** (`0.70 B/pt`) vs Draco Mesh `20.8 KB` (**`2.54×`** smaller file, `2.97×`/pt) / Draco KD `95.2 KB`.
      - `pos 14, nor 10` (`0.004%` surf, `0.092°` vs `0.109°`): **`8.5 KB`** (`0.73 B/pt`) vs Draco Mesh `26.7 KB` (**`3.14×`** smaller file) / Draco KD `106.4 KB`.
      - `pos 16, nor 10 / 14 / 16` (`0.001%` surf): **`9.2 / 8.9 / 8.8 KB`** vs Draco Mesh `35.2 / 36.2 KB` (**`3.83×–4.11×`** smaller file) / Draco KD `115.4–130.4 KB`.
    - **`knot (12k)`:**
      - `pos 10, nor 8` (`0.061%` surf, `0.387°` vs `0.428°`): **`10.2 KB`** (`0.87 B/pt`) vs Draco Mesh `20.5 KB` (**`2.01×`** smaller) / Draco KD `79.6 KB`.
      - `pos 12, nor 8 / 10` (`0.015%` surf, `0.372° / 0.097°` vs `0.376° / 0.106°`): **`10.4 / 11.1 KB`** vs Draco Mesh `24.4 / 26.0 KB` (**`2.35× / 2.34×`** smaller) / Draco KD `91.5 / 97.9 KB`.
      - `pos 14, nor 10` (`0.004%` surf, `0.093°` vs `0.093°`): **`12.1 KB`** vs Draco Mesh `32.9 KB` (**`2.72×`** smaller) / Draco KD `109.2 KB`.
      - `pos 16, nor 10 / 14` (`0.001%` surf, `0.093° / 0.006°` vs `0.092° / 0.007°`): **`14.0 / 16.7 KB`** vs Draco Mesh `42.4 / 49.8 KB` (**`3.03× / 2.98×`** smaller) / Draco KD `118.7 / 133.1 KB`.
    - **`organic-mesh (12k)`** *(non-analytic bumpy/ridged sculpted triangle mesh; previously tied at `40.5 vs 40.7 KB` when `RSI5` was locked to 16-bit normals)*:
      - `pos 10, nor 8` (`0.062%` surf, `0.656°` vs `0.668°`): **`12.9 KB`** (`1.10 B/pt`) vs Draco Mesh `20.1 KB` (**`1.56×`** smaller file, `1.83×`/pt) / Draco KD `79.6 KB`.
      - `pos 12, nor 8 / 10` (`0.016%` surf, `0.649° / 0.545°` vs `0.657° / 0.555°`): **`13.9 / 17.9 KB`** vs Draco Mesh `25.3 / 26.2 KB` (**`1.82× / 1.46×`** smaller file, `2.13× / 1.71×`/pt) / Draco KD `91.2 / 98.3 KB`.
      - `pos 14, nor 10` (`0.004%` surf, `0.544°` vs `0.556°`): **`20.3 KB`** vs Draco Mesh `32.9 KB` (**`1.62×`** smaller file, `1.90×`/pt) / Draco KD `108.8 KB`.
      - `pos 16, nor 10 / 14` (`0.001%` surf, `0.546° / 0.539°` vs `0.556° / 0.549°`): **`23.3 / 34.5 KB`** vs Draco Mesh `40.7 / 41.9 KB` (**`1.75× / 1.21×`** smaller file, `2.05× / 1.42×`/pt) / Draco KD `117.8 / 133.6 KB`.
  - Remaining limits: test colors are still a smooth function of position (real scanned meshes with real textures/vertex colors are still owed), a triangle mesh also carries connectivity, and Draco Mesh WASM still decodes `4×–10×` faster.
- **`resonant/engine.html` accuracy bug fixes (verified in Chrome WebGPU via port 8124, `0` JS exceptions):**
  - **Animated-pose `measureAccuracy()` fix:** `triWorldPos` was previously frozen at `mountDef()` pose `t = 0` while `animateInstances()` moved the bouncing ball and spinning buildings on the GPU — causing false `4.9%` holes whenever the bouncing ball moved away from `y = 0.35`. Rebuilding `triWorldPos` from the current `curScene.insts` transforms inside `measureAccuracy()` confirms live animated `show` holds **`0.081%–0.162%` holes, `0%` extra, `0.0888%–0.0904%` surfRms** across 4 bouncing poses (`ballY = 0.173, 0.303, -0.287, 0.100`).
  - **Post-`testRSI()` accuracy fix:** `testRSI()` now preserves `refSoups` and `triWorldPos` across the `.rsi` reload so `eng.measureAccuracy(5000)` returns real verified errors instead of `null / 0`.

### 2026-12-24, Pass 9: Real scanned meshes with real aerial RGB (`autzen_trim.laz`), causal cross-channel color coding, SIMD128 Cholesky WASM speedup, `.rsi` clip/precision compression & reload-camera anomaly resolved

- **Causal adaptive cross-channel RGB coding + SIMD128 Cholesky `solve_spd` + exact AABB cell-distance pruning (`thread/packet_carc.mjs`, `thread/rsi5_wasm.rs`, `thread/rsi5_wasm.wasm` = `186,413 B` / `182.0 KB`, 100% bit-exact JS↔WASM verified across 54 `rd_compare.mjs` settings + 8 `subdiv_compress.mjs` datasets):**
  - **Causal cross-channel RGB coding (`hdr0` bit 13 = `0x2000`, backward compatible with bit 13 = `0`):** decodes `dG` first, adjusts `predR` and `predB` by integer EMA slopes `a_rg, a_bg ∈ [-16..16]` (`(a * dG + 8) >> 4`), and updates `s_gg, s_rg, s_bg` causally with arithmetic right shift (`while s_gg > 4096`). Cuts real photographic/aerial RGB entropy by **`~24%` (`−0.33 to −0.35 B/pt`)** with zero regression on uncorrelated synthetic colors (`sphere`/`knot`/`organic-mesh` byte-identical, `arch-tower 12k` `8.4 → 7.1 KB`, `0.61 B/pt`, `6.24×` vs Draco KD).
  - **WASM decode speedup (`solve_spd` Cholesky `L L^T` with `f64x2` RHS vectorization + sparse Hermite slope basis + 3-RHS fast path for flat normal/color + exact AABB cell-distance pruning + `i64` inner distance loop):** warm 12k medians drop `59.1–62.6 → 51.6–52.2 ms` (`−12% to −18%`); 48k decode drops `234–269 → 208–227 ms` (`2.5×` faster than V8 JS, still `~5–7×` slower than Draco Mesh WASM's `6.4–13.0 ms` on 10k–12k vertices).
- **Real scanned meshes + real aerial RGB in `thread/rd_compare.mjs` (from local `thread/external/autzen_trim.laz`, exact 3D Euclidean point-to-triangle surface distance):**
  - **`organic-mesh + real aerial RGB (10.2k)`** *(sculpted 3D closed mesh painted with real aerial photography from `autzen_trim.laz`)*:
    - `10/8`: **`21.2 KB`** (`2.12 B/pt`, `0.063%` surf, `0.655°` nor, `45 ms`) vs Draco Mesh `30.0 KB` (`3.00 B/v`, `0.050%`, `0.668°`, `7.0 ms`) → **`1.42×`** smaller.
    - `12/8`: **`22.5 KB`** vs `35.1 KB` → **`1.56×`** smaller (`12/10`: `26.1 vs 36.0 KB`, `1.38×`).
    - `14/10`: **`28.4 KB`** vs `42.7 KB` → **`1.50×`** smaller (`0.0043%` vs `0.0031%`, `0.540°` vs `0.556°`).
    - `16/10`: **`31.2 KB`** (`3.12 B/pt`) vs Draco Mesh `50.6 KB` (`5.06 B/v`) → **`1.62×`** smaller (`0.0010%` vs `0.0008%`, `0.543°` vs `0.556°`; Draco KD `97.7 KB`).
  - **`autzen-lidar` real airborne LiDAR scan, irregular vertices + real aerial RGB (`11.9k`):**
    - `10/8`: **`30.4 KB`** (`2.62 B/pt`, `0.073%` surf, `1.725°` nor) vs Draco Mesh `41.7 KB` (`3.60 B/v`, `0.049%`, `1.860°`) → **`1.37×`** smaller.
    - `12/8`: **`32.4 KB`** vs `47.6 KB` → **`1.47×`** smaller (`12/10`: `37.9 vs 51.9 KB`, `1.37×`).
    - `14/10`: **`40.4 KB`** vs `56.3 KB` → **`1.39×`** smaller (`0.0048%` vs `0.0035%`, `1.570°` vs `1.593°`).
    - `16/10`: **`43.4 KB`** (`3.75 B/pt`) vs Draco Mesh `65.1 KB` (`5.62 B/v`) → **`1.50×`** smaller (`0.0011%` vs `0.0009%`, `1.564°` vs `1.601°`; Draco KD `91.2 KB`).
  - **`autzen-lidar` real airborne LiDAR scan, regular `(x,y)` grid + real aerial RGB (`11.9k`, best case for Draco's parallelogram predictor):**
    - `10/8` / `12/8` / `12/10`: **`29.7 / 31.7 / 37.2 KB`** vs Draco Mesh `34.1 / 33.5 / 37.7 KB` (**`1.15× / 1.06× / 1.01×`** smaller).
    - `14/10` / `16/10`: `39.6 / 42.5 KB` vs Draco Mesh **`37.2 / 40.2 KB`** (`0.94× / 0.95×` — Draco Mesh wins by `5–6%` on a regular heightfield grid because parallelogram prediction gets `(x, z)` for free and face-averaged normals match its geometric normal predictor).
- **`resonant/engine.html` reload-camera anomaly explained & fixed + compact `.rsi` scene files (5k-ray exact matched-camera Chrome WebGPU verification, `0` JS exceptions):**
  - **Root cause of the Pass 8 `show.rsi` anomaly (`0.027%` surfRms after reload vs `0.089%` before):** `decodeRSI()` previously hardcoded `cam: { yaw: -.55, pitch: .5, dist: 4.5 }` instead of restoring the scene's camera (`dist = 3.1` on `show`, `9.5` on `arch64`), so `mountDef()` backed the camera away on `show.rsi` before `measureAccuracy()` ran. Fixed by packing `(yaw, pitch, dist)` into unused header bytes `60..63` (zero extra bytes, backward compatible) and restoring exact float `prevCam` in `testRSI()`. At the **exact same camera**, `show.rsi` measures **`0.0889%` surfRms** (`14/10`) / `0.0907%` (`16/16`) — matching original `show` (`0.0889%`), with `0%` holes (vs `0.081%` original) because canonical alternating-45° spacing fills small Poisson gaps more evenly.
  - **Compact `.rsi` (`posBits = 14, norBits = 10` default + quantized transposed `C2` crease/boundary clip planes in unused `off+31 = 1` flag preserving `sc = 2` boundary length):**
    - `show.rsi` (36.5k): `69.5 →` **`41.7 KB`** (`1.171 B/pkt`, `13.66×` vs `.rsp`, WASM dec `150 ms`; matched-cam `holes 0%`, `extra 0.082%`, `surfRms 0.0889%` vs original `0.0889%`; `16/16` = `58.1 KB`).
    - `arch64.rsi` (90.8k / 9.1k): `24.1 →` **`17.5 KB`** (`0.197 B/logical pkt`, `81.13×` vs `.rsp`, `45 ms`; matched-cam `holes 1.543%`, `extra 0.086%` matching original `0.086%`, `surfRms 0.0592%` vs `0.0494%`).
    - `knot.rsi` (15.5k): `64.9 →` **`41.5 KB`** (`2.742 B/pkt`, `5.83×`, `74 ms`; `surfRms 0.0456%` exact match).
    - `figure.rsi` (10.6k): `37.5 →` **`22.2 KB`** (`2.145 B/pkt`, `7.46×`, `65 ms`; `surfRms 0.0637%` vs `0.0691%`).
    - `cube.rsi` (5.7k): `6.4 →` **`5.1 KB`** (`4.7 KB` at `16/16`, `19.08×`, `15.5–17.8 ms`; `extra 0%`, `surfRms 0.0047%` at `14/10`, `0%` at `16/16`).

### 2026-12-25, Pass 10: `RSI5-Fast` mode, `2.3×` faster 1,024-body GPU physics (`wild/gpu-physics.js`), and 2-pass deferred Z-sorted tiled shadows in `wild/scene.html` (verified alone on RTX 5080, isolated headless Chrome CDP via ephemeral port 8124, `0` console/WebGPU errors)

- **`RSI5-Fast` fast-decode mode (`thread/rsi5_wasm.rs`, `thread/packet_carc.mjs`, `thread/rsi5_wasm.wasm` = `189,798 B` / `185.3 KB`, `thread/rd_compare.mjs`, 100% bit-exact JS↔WASM cross-decoded across all 72 `rd_compare.mjs` rows + 8 `subdiv_compress.mjs` datasets):**
  - Backward-compatible `fast: true` flag packed into `hdr0` bit 14 (`0x4000`): tighter causal hash cell (`1.55× step` vs `2.1×`), skips curvature refit on `li >= 3`, shrinks k-NN `18 → 10`, and uses 6-term quadratic Hermite height patches (`solve_spd::<6, 1>` over `≤9` neighbors) + 6-term quadratic MLS (`dim = 6`). Zero change to `RSI5` full mode (every full row byte-identical to Pass 9).
  - At `16/10` (`0.001%` surface RMS, `node thread/rd_compare.mjs`):
    - `sphere (12k)`: Full `9.2 KB` (`65.0 ms`) → Fast **`10.1 KB` (`25.9 ms`, `2.51×` faster, `+9.8%` size; still `3.49×` smaller than Draco Mesh `35.2 KB`, `6.8 ms`)**.
    - `knot (12k)`: Full `14.0 KB` (`50.8 ms`) → Fast **`15.2 KB` (`27.4 ms`, `1.85×` faster, `+8.6%` size; still `2.79×` smaller than Draco Mesh `42.4 KB`, `8.1 ms`)**.
    - `organic-mesh (12k)`: Full `23.3 KB` (`56.6 ms`) → Fast **`25.0 KB` (`28.3 ms`, `2.00×` faster, `+7.3%` size; still `1.63×` smaller than Draco Mesh `40.7 KB`, `9.0 ms`)**.
    - `organic-mesh + real aerial RGB (10.2k)`: Full `31.2 KB` (`46.9 ms`) → Fast **`32.1 KB` (`25.8 ms`, `1.82×` faster, `+2.9%` size; still `1.58×` smaller than Draco Mesh `50.6 KB`, `6.6 ms`)**.
    - `autzen-lidar` irregular + real RGB (`11.9k`): Full `43.4 KB` (`54.8 ms`) → Fast **`43.5 KB` (`34.0 ms`, `1.61×` faster, `+0.2%` size; still `1.50×` smaller than Draco Mesh `65.1 KB`, `8.9 ms`)**.
    - `autzen-lidar` regular + real RGB (`11.9k`): Full `42.5 KB` (`54.7 ms`) → Fast **`42.7 KB` (`32.9 ms`, `1.66×` faster, `+0.5%` size; Draco Mesh `40.2 KB`, `8.4 ms`)**.
  - On `48k` datasets (`bench_fast_rsi5.mjs`, 5-run median): `sphere` `31.7 → 34.4 KB` (`213.2 → 108.6 ms`, `1.96×`), `knot` `36.0 → 39.5 KB` (`225.9 → 108.5 ms`, `2.08×`), `organic-mesh` `61.8 → 65.9 KB` (`219.0 → 115.5 ms`, `1.90×`). Draco Mesh Edgebreaker WASM remains `3.1×–3.8×` faster (`6.6–9.0 ms` at `10k–12k`).
- **Support Maps GPU Physics optimization (`wild/gpu-physics.js`, `wild/collide.html`, `1280×800`, fresh Chrome profile, no HTTP cache, `0` NaN/OOB/errors):**
  - Added 1-call convex separating-axis early-out in `csPhysGjk` (`dot(gs[0].p, dir0) >= MARGIN`, `it < 20`), trimmed `csPhysEpa` private stack arrays (`ev[36]/ef[72]/ee[56] → ev[24]/ef[44]/ee[36]`, max `20` steps, `5e-4` stop tolerance vs `SLOP = 0.004`), skipped zero-impulse atomics in `csSolveContacts`, added center-down wall probe early-out in `csGridBroad`, and added conservative body sleeping via `Body.col_pad.w` / negative `gridPosR.w` sign bit (zero extra buffers; note `>97%` of pairs remained active at `120–240` frames, so the speedup comes from active GJK/EPA/solver reduction).
  - `col.gpuWorldBench` (`1280×800`, 120 frames, 2 substeps):
    - `256` bodies (`2,888` pairs, `1,495` EPA, `2,485` contacts): `phys2SubMs = 1.076` (was `2.146`), `renderSoftMs = 0.756`, **`combinedSoftMs = 1.813 ms`** (was `3.214`, `552 FPS`).
    - `512` bodies (`5,921` pairs, `3,115` EPA, `4,829` contacts): `phys2SubMs = 1.140` (was `2.320`), `renderSoftMs = 0.818`, **`combinedSoftMs = 1.940 ms`** (was `3.539`, `515 FPS`).
    - `1,024` bodies (`13,669` pairs, `7,052` EPA, `9,968` contacts): **`phys2SubMs = 1.235 ms`** (was `2.663–2.854`, **`2.16×–2.31×` faster**), `renderSoftMs = 0.939`, **`combinedSoftMs = 2.229 ms`** (was `3.754–3.807`, **`449 FPS`**). Active falling (30 frames): `0.882` phys / `2.174 ms` combined; settled (240 frames, `14,453` pairs): `1.216` phys / `2.349 ms` combined.
  - Regression checks: `col.agreement()` median `0.00017` (`p95 0.00209`, `epaFailed = 0`); `col.gpuNarrow(4096)` `touchingDisagreements = 0`, `epaGaveUp = 0`, median depth diff `0.00000`, normal median `0.0099°`.
- **Support Maps 2-pass deferred `64×64` Z-sorted tiled shadows in `wild/scene.html` (verified offline at `1280×800` on a 60-building procedural `.obj` town, `2,776` triangles, side-lit camera `yaw=-0.9, pitch=0.55`, `0` errors; Hill Valley external 60 MB fetch not run offline):**
  - Added Shadows toggle & Soft shadow slider (`0..0.08`), 2-pass deferred G-buffer (`rgba32float` pos/id, `rgba16float` norm, `rgba8unorm` alb), static `64×64` light-space tiles sorted descending by quantized `zHi` (`(zHiQ << 16) | idx`, early-breaking when `zHi <= zP`), identity-rotation `shadowPart()`, and a `2048²` `depth32float` triangle shadow-map reference (`1`-tap hard / `5`-tap PCF soft, rendered each frame).
  - `sealed` (`373` convex parts, `38,605` tile refs = `9.4/tile`): support maps **`0.126 ms` off / `0.256 ms` hard / `0.360 ms` analytical soft (`amp = 0.03`)** vs triangles **`0.014 / 0.046 / 0.049 ms`** (`8.8×` off → **`5.6×` hard / `7.3×` soft**); depth agreement identical with shadows off/on (`0.00%` extra, `0.53%` missing, `0.07%` depthOff); side-lit luminance matches triangle hard shadows to **`0.0084` RMS** (`meanDelta -0.0006`; `proxyOffVsHard` `6.24%` darkened pixels vs `triOffVsHard` `5.82%`), visually verified side-by-side.
  - `patch` (`452` parts, `50,692` tile refs): support maps **`0.102 ms` off / `0.253 ms` hard / `0.395 ms` soft** vs triangles `0.014 / 0.046 / 0.049 ms` (`7.1×` off → `5.6×` hard / `8.0×` soft); `0.00%` extra, `0.74%` missing, `0.10%` depthOff.

### 2026-12-25, Prior-art search on RSI5 (orchestrator, 15 web searches, abstracts and summaries only, no full papers read)

RSI5 in one sentence: re-sample the surface, place each new sample at a position the decoder can work out for itself (alternating 45-degree slots in a tangent frame, snapped along one world axis), and send only whether the slot is used plus one predicted height residual, level by level.

Verdict: the principle is not new. Its three parts each have direct precedents from 2000 to 2005; what is not found is this exact combination. "Not found" is not "does not exist".

- **One scalar per sample after re-sampling.** Normal meshes (Guskov, Vidimce, Sweldens, Schroder, SIGGRAPH 2000, https://www.doi.org/10.1145/344779.344831): each level is a normal offset from a coarser one, one scalar per vertex, stated as ideal for compression. Compression of normal meshes (Khodakovsky and Guskov, https://www.cin.ufpe.br/~sbm/CGartigos/kompress.pdf; venue and year not confirmed). Progressive geometry compression (Khodakovsky, Schroder, Sweldens, SIGGRAPH 2000, https://cm-bell-labs.github.io/who/wim/papers/compression): the argument that sample positions within the surface carry no geometry and can be dropped by re-meshing; reports about 12 dB over progressive coders of its time.
- **The same for points, without a mesh.** Progressive point set surfaces (Fleishman, Cohen-Or, Alexa, Silva, ACM TOG 2003, https://www.sci.utah.edu/~csilva/papers/ppss.pdf): levels built by point insertion, a single scalar per point encodes the shape, presented as a geometry compression scheme. This is the closest single paper to RSI5.
- **Re-sampling points onto a fixed lattice to save position bits.** DuoDecim (Kruger, Schneider, Westermann, Point-Based Graphics 2005, https://diglib.eg.org/handle/10.2312/SPBG.SPBG05.099-107): closest sphere packing grid, slightly more than 3 bits a position, 5 bits a normal, GPU decode.
- **Height over a plane on a regular grid.** Ochotta and Saupe (Point-Based Graphics 2004, https://diglib.eg.org/items/ef766ddd-95ec-4f7a-bf78-d879dd093e19; "Image-based surface compression", CGF 2008): patches as height fields, wavelet coded, under 3 bits a point. Digne, Chaine, Valette (CGF 2014, https://perso.liris.cnrs.fr/jdigne/articles/pc_compression.html): local height maps plus a self-similarity dictionary. MPEG V-PCC projects patches to depth images along an axis (overview: Schwarz et al. 2019; projection details not confirmed in this search).
- **Alternating 45-degree refinement.** 4-8 subdivision (Velho and Zorin, 2001, https://mrl.cs.nyu.edu/publications/four-eight/) and root-2 subdivision: the quincunx refinement pattern RSI5 uses for its slots.
- **Scalar displacement over a subdivided base, in production and in standards.** NVIDIA displaced micro-meshes (https://github.com/nvpro-samples/vk_displacement_micromaps; Maggiordomo, Moreton, Tarini, https://micromesh.di.unimi.it/micromesh_construction_LOWRES.pdf) with predict-and-correct along the subdivision hierarchy. MPEG V-DMC, ISO/IEC 23090-29 (https://mpeg.expert/v-dmc): base mesh, subdivision, displacement with a lifting transform.
- **Predictive progressive point coding without re-sampling.** Waschbusch et al. (Point-Based Graphics 2004, https://diglib.eg.org/items/aad9798d-e665-405a-8845-dfba0dd7ce53): local frames, multiresolution prediction of position, normal and colour.
- **Gaussian splat compression** (surveys: https://arxiv.org/abs/2502.19457, https://arxiv.org/abs/2407.09510): anchor grids with predicted attributes and learned entropy models (Scaffold-GS, HAC). Different setting (trained, view-dependent), same idea of a regular scaffold plus predicted residuals.

What may still be ours, to claim narrowly if at all: no base mesh, no parameterisation and no connectivity; slots fixed in world-axis tangent frames with unusable slots costing no bits; a cubic Hermite height predictor with parent-anchored attribute prediction; an integer-exact decoder (JS and WASM agree bit for bit); the output being renderable packets with normals, colour and patch size. These are engineering choices inside a known family, not a new principle.

Consequences for the article:
- RSI5 should be described as a member of the normal-mesh and progressive-point-set family, citing the above.
- Draco is the wrong main opponent: it preserves the given vertices and connectivity. The fair opponents re-sample too: normal-mesh compression, progressive geometry compression, progressive point set surfaces, DuoDecim, Ochotta and Saupe, and the V-DMC and G-PCC test models. None of these has been run on our data.
- Their reported rates (about 3 bits a point for positions in 2004 to 2005) are in the same range as RSI5's (0.7 to 3.7 bytes a point including normals and colour), so a win is not assured.
- Not searched: patents beyond those that surfaced (normal meshes US7129947, progressive geometry US6995761, micro-mesh compression), the cubic Hermite predictor by itself, learned point cloud codecs.

### 2026-12-25, RSI5 against coders that also re-sample (orchestrator, `thread/resample_baseline.mjs`, run inside `node thread/rd_compare.mjs`)

Why: Draco keeps the given vertices and connectivity, RSI5 does not, so the Draco ratios are not like for like. No published re-sampling codec is installed, so these are our own minimal coders in that style (about 200 lines, one adaptive binary range coder), not the published ones:
- **icosahedron radius**: one radius per vertex of a five-times subdivided icosahedron (10,242 vertices), predicted level by level with the butterfly stencil; colours predicted the same way; normals predicted from the decoded geometry or from decoded neighbours, whichever is smaller. Progressive. Style of normal meshes.
- **grid height**: one height per cell of the 156 by 76 lidar grid, median-edge predictor in raster order; green coded first and its residual added to the red and blue predictions. Not progressive. Style of height-field coders.
Both send no lateral coordinates and no connectivity. Decoder verified against the encoder on every row (positions, normals, colours identical). Same error measure as the other rows.

File size in KB (surface error RMS % of radius in brackets), position bits / normal bits:

| Case | Setting | RSI5 | Re-sampling baseline | Draco mesh |
|---|---|---:|---:|---:|
| sphere | 16/10 | 9.2 (0.0010), 12,000 pts | 4.6 (0.0005), 10,242 pts | 35.2 (0.0009) |
| sculpted mesh, smooth colours | 10/8 | 12.9 (0.062), 12,000 pts | 12.5 (0.067), 10,242 pts | 20.1 (0.050) |
| sculpted mesh, smooth colours | 12/8 | 13.9 (0.016) | 10.7 (0.017) | 25.3 (0.013) |
| sculpted mesh, smooth colours | 16/10 | 23.3 (0.0010) | 13.7 (0.0010) | 40.7 (0.0008) |
| sculpted mesh, real colours | 10/8 | 21.2 (0.062), 10,242 pts | 25.7 (0.066), 10,242 pts | 30.0 (0.050) |
| sculpted mesh, real colours | 12/8 | 22.5 (0.016) | 23.9 (0.017) | 35.1 (0.013) |
| sculpted mesh, real colours | 16/10 | 31.2 (0.0010) | 26.9 (0.0010) | 50.6 (0.0008) |
| lidar regular grid, real colours | 10/8 | 29.7 (0.074), 11,856 pts | 25.4 (0.072), 11,856 pts | 34.1 (0.049) |
| lidar regular grid, real colours | 12/8 | 31.7 (0.019) | 25.0 (0.020) | 33.5 (0.015) |
| lidar regular grid, real colours | 16/10 | 42.5 (0.0011) | 25.6 (0.0011) | 40.2 (0.0009) |

Reading:
- At fine precision the baselines are 1.2 to 1.7 times smaller than RSI5 at the same error; with real colours at 10 to 12 bits RSI5 is 6% to 18% smaller on the sculpted mesh. Per point on the smooth-colour sculpted mesh at 10/8 RSI5 is lower (1.10 against 1.25 bytes).
- So RSI5's margin over Draco is mostly what any coder gains by not sending lateral coordinates and connectivity. It is not evidence that RSI5's predictor is better than the existing family.
- The baselines are favoured: the sphere and sculpted mesh were generated on a subdivided icosahedron and the lidar mesh on a grid, so the baseline re-samples with no error and knows the layout. A real normal-mesh pipeline must first re-mesh an arbitrary surface. The baselines cannot code the knot or the irregular lidar mesh at all; RSI5 can. RSI5's distinguishing property is that it needs no parameterisation, not its rate.
- Baseline size is not monotonic in position bits (coarse positions make geometry-predicted normals noisy). Decode 10 to 29 ms in plain JS against about 50 ms for RSI5 in WASM.
- Still owed: a published codec (G-PCC or V-DMC test model, or a normal-mesh implementation) and a standard scanned mesh at realistic size. Both need downloads.

### 2026-12-25, RSI5 on standard scans against Draco and MPEG G-PCC (orchestrator, `thread/scan_cases.mjs`, `RD_SCANS=bunny,armadillo node thread/rd_compare.mjs`)

Downloaded with the owner's say-so, kept in the git-ignored `thread/external/`: Stanford bunny (`bun_zipper.ply`, 35,947 vertices, 69,451 triangles) and Armadillo (172,974 vertices, 345,944 triangles) from the Stanford 3D Scanning Repository; MPEG G-PCC reference software TMC13 (github.com/MPEGGroup/mpeg-pcc-tmc13, built with Visual Studio 2022). Meshes centred and scaled to radius 1.15 in the 3-unit box; area-weighted vertex normals; one grey colour (the scans have none). RSI5 makes as many points as the mesh has vertices. Draco KD and G-PCC octree get a Poisson sampling with that many points; G-PCC codes positions only, on a grid of the stated bits, lossless on that grid. One run each. Error is RMS distance of decoded points to the mesh, % of radius.

| Scan | Method | Setting | KB | bytes/pt | surface err % | decode ms |
|---|---|---|---:|---:|---:|---:|
| Bunny | RSI5 | 12/10 | 61.6 | 1.76 | 0.0158 | 164 |
| Bunny | RSI5 | 14/10 | 69.3 | 1.97 | 0.0043 | 151 |
| Bunny | RSI5 | 16/10 | 78.4 | 2.23 | 0.0010 | 151 |
| Bunny | RSI5-Fast | 14/10 | 70.0 | 2.00 | 0.0043 | 81 |
| Bunny | Draco mesh | 12/10 | 77.1 | 2.27 | 0.0105 | 38 |
| Bunny | Draco mesh | 14/10 | 91.4 | 2.69 | 0.0026 | 25 |
| Bunny | Draco mesh | 16/10 | 117.0 | 3.44 | 0.0007 | 26 |
| Bunny | Draco KD | 12/10 to 16/10 | 193.6 to 252.4 | 5.5 to 7.2 | 0.0105 to 0.0007 | 5 to 10 |
| Bunny | G-PCC octree, positions only | 10 / 11 / 12 / 14 bits | 43.3 / 56.6 / 70.0 / 96.6 | 1.23 to 2.75 | 0.074 / 0.037 / 0.0185 / 0.0046 | 160 to 280 (whole process) |
| Bunny | G-PCC trisoup, positions only, dense input | node 4 at 9 bits / node 8 at 9 / node 8 at 10 | 11.9 / 3.9 / 15.9 | | 0.25 / 0.26 / 0.16 | |
| Armadillo | RSI5 | 12/10 | 290.7 | 1.72 | 0.0154 | 1205 |
| Armadillo | RSI5 | 14/10 | 317.0 | 1.88 | 0.0042 | 1148 |
| Armadillo | RSI5 | 16/10 | 357.2 | 2.11 | 0.0010 | 1158 |
| Armadillo | RSI5-Fast | 14/10 | 320.2 | 1.90 | 0.0042 | 630 |
| Armadillo | Draco mesh | 12/10 | 425.2 | 2.52 | 0.0115 | 195 |
| Armadillo | Draco mesh | 14/10 | 448.7 | 2.66 | 0.0029 | 138 |
| Armadillo | Draco mesh | 16/10 | 500.7 | 2.96 | 0.0007 | 157 |
| Armadillo | Draco KD | 12/10 to 16/10 | 852.5 to 1126.8 | 5.1 to 6.7 | 0.0115 to 0.0007 | 25 to 63 |
| Armadillo | G-PCC octree, positions only | 10 / 11 / 12 / 14 bits | 128.4 / 192.2 / 256.4 / 384.8 | 0.76 to 2.28 | 0.074 / 0.037 / 0.0184 / 0.0046 | 750 to 890 (whole process) |
| Armadillo | G-PCC trisoup, positions only, dense input | node 4 at 9 bits / node 8 at 9 / node 8 at 10 | 11.2 / 3.6 / 14.9 | | 0.27 / 0.32 / 0.18 | |

Reading:
- **Against Draco mesh** RSI5 is 1.25 to 1.49 times smaller on the bunny and 1.40 to 1.46 times on the Armadillo at the same bit setting. Its error at equal bits is about 1.5 times Draco's; RSI5 at 14 bits is still smaller than Draco at 12 bits with less than half the error (69.3 against 77.1 KB; 317 against 425 KB). This is the supportable figure: about 1.3 to 1.5 times smaller than Draco mesh on standard scans, not the 2 to 4 times of the synthetic shapes.
- **Against G-PCC octree** (positions only, while RSI5 also carries 10-bit normals and a constant colour): RSI5 is smaller at 14 bits (bunny 69.3 against 96.6 KB, Armadillo 317 against 385 KB) and at 12 bits is smaller on the bunny (61.6 against 70.0) and larger on the Armadillo (291 against 256). The octree is built for dense voxel clouds; these are sparse points on a fine grid, which is not its best case.
- **G-PCC trisoup**, its surface mode and the nearest thing to re-sampling in the standard, works at far coarser error (0.16% to 0.32% against 0.001% to 0.016%) and far smaller files (4 to 16 KB). The two do not overlap, so no ratio is given. RSI5 has no setting that coarse, and the error measure does not penalise sparse sampling, so a like-for-like test there needs a different measure (for example rendered image error).
- **Decode speed**: RSI5 is 4 to 8 times slower than Draco mesh (151 against 26 ms; 1.15 s against 0.16 s). The G-PCC times include starting the program and writing a text file, so they are not comparable.
- Normal error is about 1.3 degrees (bunny) and 3.2 degrees (Armadillo) for every method: the floor of matching against sampled reference normals.
- Limits: two scans, no colours, one run, 10-bit normals only, RSI5 not run below 12 bits. Still no published codec that re-samples in RSI5's regime (normal meshes, progressive point set surfaces); V-DMC not built.

### 2026-12-25, equal-error tables (orchestrator; `equalErrorTable` in `thread/rd_compare.mjs`)

Size compared at equal surface error, not equal bit setting: each codec's (error, size) points with 10-bit normals are joined by straight lines in log size against log error and read off at fixed errors; nothing is extrapolated. Scans computed from the figures recorded above (three points a curve); generated shapes from one run of `node thread/rd_compare.mjs`.

Size of the other codec divided by size of RSI5 (above 1 means RSI5 is smaller):

| Case | Error range read | Draco mesh | G-PCC octree, positions only | Re-sampling baseline |
|---|---|---|---|---|
| Stanford bunny | 0.001% to 0.01% | 1.21 to 1.40 | 1.19 to 1.39 (0.005% to 0.015%) | |
| Stanford Armadillo | 0.001% to 0.01% | 1.36 to 1.43 | 0.93 to 1.20 (0.005% to 0.015%) | |
| sphere, generated | 0.0012% to 0.008% | 2.76 to 3.61 | | 0.51 to 0.56 |
| knot, generated | 0.0012% to 0.008% | 2.46 to 2.90 | | |
| sculpted mesh, smooth colours | 0.0012% to 0.008% | 1.48 to 1.67 | | 0.59 to 0.76 |
| sculpted mesh, real colours | 0.0012% to 0.008% | 1.39 to 1.56 | | 0.87 to 1.03 |
| lidar mesh, irregular vertices | 0.0012% to 0.008% | 1.36 to 1.46 | | |
| lidar mesh, regular grid | 0.0012% to 0.008% | 0.93 to 0.95 | | 0.61 to 0.79 |

The figure to quote for scans is therefore 1.2 to 1.4 times smaller than Draco mesh at equal surface error (was "1.25 to 1.5 at the same bit setting"). The fast mode costs 0% to 11% more bytes at equal error. Interpolation between three points is coarse; more settings per curve are owed.

### 2026-12-25, Draco without stored normals (orchestrator; rows "Draco mesh, no normals stored" in `thread/rd_compare.mjs`)

A mesh codec can rebuild vertex normals from its decoded triangles, and on our test meshes the input normals are exactly those. Draco encoded without a normal attribute, normals recomputed as area-weighted vertex normals after decoding. One run each.

Stanford bunny (KB, surface error %, normal error deg): 12 bits 51.6, 0.0105, 1.61; 14 bits 74.2, 0.0026, 1.56; 16 bits 100.6, 0.0007, 1.55. RSI5 (10-bit normals, after the constant-colour fix): size at equal error 60.2 / 63.8 / 68.1 / 72.2 / 75.4 KB at 0.015 / 0.008 / 0.004 / 0.002 / 0.0012%.

Size of Draco divided by size of RSI5 at equal surface error:

| Case | Draco, normals stored | Draco, no normals stored |
|---|---|---|
| Stanford bunny (0.0012% to 0.008%) | 1.25 to 1.39 | 0.87 to 1.17 |
| sphere | 2.76 to 3.61 | 1.84 to 3.08 |
| knot | 2.46 to 2.90 | 1.63 to 2.47 |
| sculpted mesh | 1.48 to 1.67 | 1.09 to 1.46 |
| sculpted mesh, real colours | 1.39 to 1.56 | 1.12 to 1.40 |
| lidar, irregular | 1.36 to 1.46 | 1.05 to 1.32 |
| lidar, regular grid | 0.93 to 0.95 | 0.70 to 0.79 |

Reading: on the bunny RSI5 is level with Draco once Draco is not charged for normals; the earlier "1.2 to 1.4 times" holds only against stored normals. Armadillo not yet run with this row. RSI5 still quantises over a 3-unit box where Draco uses the model's bounds (a handicap to RSI5, fix pending), and RSI5's geometry-only normals (second agent, in progress) are not yet measured.

### 2026-12-25, scans with the tight quantisation cube and Draco without stored normals (orchestrator; `RD_SCANS=bunny,armadillo node --max-old-space-size=8192 thread/rd_compare.mjs`, one run, one-sided error)

RSI5 now quantises over the model's bounding cube (bunny 1.7123, Armadillo 1.8750 units; was a fixed 3). At the same bit setting its error falls (bunny 12 bits 0.0158% to 0.0090%) and its file grows (61.6 to 62.7 KB); size at equal error is unchanged, so this is not a gain, only a fairer equal-bit row.

| Scan | Setting | RSI5 KB (err %) | Draco mesh KB (err %) | Draco, no normals stored KB (normal err deg) |
|---|---|---|---|---|
| Bunny | 12 / 10 | 62.7 (0.0090) | 77.1 (0.0105) | 51.6 (1.61) |
| Bunny | 14 / 10 | 71.2 (0.0024) | 91.4 (0.0026) | 74.2 (1.56) |
| Bunny | 16 / 10 | 80.4 (0.0006) | 117.0 (0.0007) | 100.6 (1.55) |
| Armadillo | 12 / 10 | 289.0 (0.0097) | 425.2 (0.0115) | 247.6 (3.91) |
| Armadillo | 14 / 10 | 322.1 (0.0026) | 448.7 (0.0029) | 340.7 (3.75) |
| Armadillo | 16 / 10 | 363.9 (0.0006) | 500.7 (0.0007) | 418.4 (3.73) |

Size divided by RSI5's at equal surface error (0.008%, 0.004%, 0.002%, 0.0012%): bunny, Draco with normals 1.26, 1.28, 1.32, 1.39; Draco without 0.87, 0.98, 1.09, 1.17; G-PCC octree 1.35, 1.45 (first two). Armadillo, Draco with normals 1.47, 1.42, 1.40, 1.40; Draco without 0.92, 1.01, 1.09, 1.13; G-PCC octree 1.12, 1.26. RSI5 normal error 1.32 to 1.34 deg (bunny) and 3.21 deg (Armadillo), at or near the reference floor. Decode times not quoted: other runs shared the machine.

Reading: against Draco rebuilding its normals, RSI5 is level on both scans (smaller only at fine precision, by 9% to 17%). A two-sided error (surface between the stored points) is being added; first runs put every point output on a floor that bits do not lower, so these one-sided ratios describe the stored points only.

### 2026-12-25, two-sided error and point density on the bunny (orchestrator; `RD_DENSITY=1 RD_SCANS=bunny node --max-old-space-size=8192 thread/rd_compare.mjs`, one run)

Two-sided error (`twoSided` in `rd_compare.mjs`, after `thread/METRO_MEASURE.md`): the larger of (reconstruction to original mesh) and (original mesh to reconstruction), RMS, in 1e-4 of the bounding-box diagonal (2.7465). A decoded mesh is its own reconstruction, sampled on its faces. A decoded point set is reconstructed by a weighted quadric through the 16 nearest decoded positions over their PCA plane (no normals used; holes charged); its forward term is still stored points to mesh, which is slightly kind to points. Search misses are counted (none reported). The reference is the flat-faceted input mesh, which no smooth reconstruction of other sample positions can match exactly: that is the floor.

RSI5 here is the second agent's version in progress with no normals stored ("V2"; WebAssembly round trip only, no JS decoder, no hand-off, uncommitted codec files), asked for 1, 2 and 4 times as many points as the bunny has vertices.

| File | points | KB | two-sided error | normal error deg |
|---|---:|---:|---:|---:|
| V2 x1, 10 / 12 / 14 bits | 35,947 | 12.2 / 19.0 / 27.9 | 1.56 / 1.34 / 1.32 | 3.0 / 2.5 / 2.4 |
| V2 x2, 10 / 12 / 14 bits | 71,894 | 17.7 / 28.6 / 45.3 | 1.51 / 0.89 / 0.86 | 3.3 / 3.6 / 3.6 |
| V2 x4, 10 / 12 / 14 bits | 143,788 | 27.3 / 43.8 / 73.8 | 1.51 / 0.61 / 0.57 | 3.9 / 3.6 / 3.4 |
| Draco mesh, no normals stored, 9 / 10 / 11 / 12 / 14 bits | 34,834 | 29.0 / 34.6 / 42.0 / 51.6 / 74.2 | 2.54 / 1.24 / 0.62 / 0.31 / 0.08 | 3.8 / 2.3 / 1.8 / 1.6 / 1.6 |

Size at equal two-sided error (interpolated): at 1.4, V2 x1 16.7 KB against Draco 33.6 KB (Draco 2.0 times larger); at 0.95, V2 x2 27.0 against 37.3 (1.38 times); at 0.6, V2 x4 49.1 against 42.4 (Draco smaller, 0.86); below about 0.57 only Draco reaches. So the floor of a point file falls with density (1.32, 0.86, 0.57 for 1, 2, 4 times the points, about 0.65 per doubling), bits beyond 12 buy nothing for points, and the curves cross near 0.7: the point file is smaller for coarse two-sided error, the mesh for fine.

Beside the 2000 paper (Khodakovsky et al., Table 2, their bunny of 34,835 vertices, Metro): 1.40 at 4 bits per vertex (17.4 KB) and 0.95 at 8 (34.8 KB). V2: 1.4 at 16.7 KB, 0.95 at 27.0 KB. Not like for like: a different bunny file, their measure is Metro on a subdivision surface, ours is the reconstruction described above. Read as "in the same range", no more.

Costs not in the size: normals from geometry get worse with density at these bit depths (2.5 deg at x1 to 3.6 at x2, against Draco's 1.6), and decode time grows with the point count.

### 2026-12-25, RSI5 second version checked and merged (second agent's hand-off; checked by the orchestrator)

V2 is a flag in the stream header (old streams decode as before). It derives normals from decoded positions, so normals can be stored at 10 bits as a small correction or not at all (`norBits: 0`), accepts 8 to 16 position bits, and has a faster mode. Checks, one run each: WebAssembly rebuilt from `rsi5_wasm.rs` byte-identical (416,842 bytes, sha256 3f0d72e4...); `subdiv_compress.mjs` output for the first version unchanged; `RD_V2=1 node thread/rd_compare.mjs` and `RD_DENSITY=1 RD_SCANS=bunny ...` completed with the JavaScript and WebAssembly decoders compared record by record on every V2 row (no mismatch); first-version rows identical to the run before the hand-off; the density table above reproduced to the digit with the cross-check on.

What V2 buys, one-sided error at equal size, generated shapes: with no normals stored it is 0.54 to 0.77 of the first version's size on four shapes and level on the knot; with 10-bit normals it is level (bunny 0.94) and on the knot about 1.5 times larger. Normal error with none stored: bunny 2.4 to 2.5 deg (stored 1.32; Draco rebuilt 1.55 to 1.61), sculpted mesh 0.81 (stored 0.54), lidar 7.5 to 7.9 (stored 1.5). On the lidar meshes the two-sided error of every point output is 8 to 10 (1e-4 of diagonal) against Draco mesh's 0.03 to 0.5: rough terrain with one sample per vertex is the wrong case for a re-sampling coder. Not checked: the agent's decode timings (about 80 ms bunny, 450 ms Armadillo; other runs shared the machine), its 8 and 9 bit low-point rows, Armadillo V2 sizes, the engine with V2.

### 2026-12-25, two-sided error and density on the Armadillo (orchestrator; `RD_DENSITY=1 RD_DENSITY_MULS=1,2 RD_SCANS=armadillo ...`, one run, merged V2)

Much less favourable than the bunny, and it exposes a weakness in the measure. Two-sided error, 1e-4 of the diagonal (2.8293), V2 with no normals: x1 (172,974 points) 4.13 / 3.65 / 11.61 at 10 / 12 / 14 bits (41.2 / 65.1 / 103.1 KB); x2 2.70 / 2.20 / 2.04 (66.3 / 98.0 / 164.2 KB); holes 0.3% on every row. Draco mesh without normals: 2.67, 1.41, 0.69, 0.34, 0.08 at 9, 10, 11, 12, 14 bits (144.7, 154.2, 197.2, 247.6, 340.7 KB). Normal error 5.4 to 6.3 deg for V2 against 3.7 to 4.4 for Draco at 11 bits and up.

At 2.5, V2 x2 is 76.8 KB against Draco's 145.7 KB; below about 2.0 only Draco reaches, and it goes 25 times finer. The 11.61 at 14 bits (worse than at 12 bits with the same points) cannot be a property of the file: it is the unclamped quadric fit failing at a few samples, most likely where the 16 nearest points span two sheets (fingers, ears). So the Armadillo floor (3.65 at x1, against 1.32 on the bunny at a coarser spacing) is partly the measuring reconstruction, not only the codec. Until the reconstruction is made robust to thin parts, or replaced by a published tool, quote the bunny table as "one model" and this one as unresolved.

### 2026-12-25, RSI5 V2 pass 2 checked and merged: better geometry normals, curvature-adaptive refinement (second agent; checked by the orchestrator)

Checks, one run: WebAssembly rebuilt byte-identical (427,712 bytes, sha256 aee0b0c3...); first-version output of `subdiv_compress.mjs` unchanged; `RD_DENSITY=1 RD_SCANS=bunny` completed with JS and WASM decoders compared on every row; every figure in the hand-off reproduced to the digit. New encoder options `adapt` (refine only the parents with the largest fit residual) and `adaptBase`; streams without them are unchanged.

Bunny, V2 with no normals stored, two-sided error in 1e-4 of the diagonal (KB; normal error deg):

| File | 10 bits | 11 bits | 12 bits | 14 bits |
|---|---|---|---|---|
| x1 points | 1.57 (12.2; 3.0) | 1.41 (15.2; 2.5) | 1.35 (19.0; 2.4) | 1.33 (27.9; 2.4) |
| x2 points | 1.51 (17.8; 2.4) | 0.98 (22.3; 2.1) | 0.89 (28.7; 2.1) | 0.87 (45.3; 2.1) |
| x4 points | | | 0.61 (43.9; 2.3) | 0.58 (73.8; 2.4) |
| adaptive | | x1.5: 0.98 (20.3; 2.5), x2: 0.91 (23.1; 2.2) | x3: 0.61 (39.2; 2.9), x4: 0.56 (45.4; 2.6) | |
| Draco mesh, no normals | 1.24 (34.6; 2.3) | 0.62 (42.0; 1.8) | 0.31 (51.6; 1.6) | 0.08 (74.2; 1.6) |

Size at equal two-sided error, best RSI5 curve against Draco without normals: 1.4: 15.7 against 33.6 KB (Draco 2.1 times larger); 0.95: 21.5 against 37.3 (1.7 times); 0.6: 40.5 against 42.4 (level, 1.05); below 0.56 only Draco. Against the previous pass: normals at x2 from 3.6 to 2.1 deg; the size at 0.95 from 27.0 to 21.5 KB and at 0.6 from 49.1 to 40.5 KB. Draco's rebuilt normals remain better at 11 bits and up (1.6 to 1.8 deg); the adaptive rows have the worst RSI5 normals (2.5 to 2.9). Bunny only; the Armadillo has not been re-run with the larger starting set (`lv0` 2400) the agent recommends, and its two-sided figures are still unresolved (measure fragile on thin parts).

### 2026-12-25, Armadillo re-run on the two-sided measure with the larger starting set (orchestrator; same command, `lv0` 2400, V2 pass 2, one run)

The holes are gone (none reported) and the picture reverses from the earlier Armadillo run. V2 with no normals stored, two-sided error in 1e-4 of the diagonal (KB; normal error deg):

| File | 10 bits | 11 bits | 12 bits | 14 bits |
|---|---|---|---|---|
| x1 points (172,974) | 1.93 (46.8; 4.6) | 1.30 (56.6; 4.3) | 1.25 (70.7; 3.9) | 1.47 (109.4; 3.6) |
| x2 points | 1.56 (71.3; 3.9) | 0.82 (82.6; 3.6) | 0.88 (103.1; 3.5) | 0.64 (169.6; 3.4) |
| adaptive, 11 bits | | x1.5: 0.78 (72.4; 3.9), x2: 0.78 (87.1; 3.8) | | |
| Draco mesh, no normals | 1.41 (154.2; 5.8) | 0.69 (197.2; 4.4) | 0.34 (247.6; 3.9) | 0.08 (340.7; 3.7) |

Read from the rows (the interpolated table is unreliable here because the RSI5 curves are not monotonic): near 1.3 to 1.4, RSI5 56.6 KB against Draco 154.2 KB (2.7 times); near 0.78, RSI5 72.4 KB against about 190 KB for Draco (interpolated between its 10 and 11 bit rows; 2.6 times); near 0.64, 169.6 KB against about 203 KB (1.2 times); below that only Draco. Normals are comparable on this model (3.4 to 3.9 deg against 3.9 to 4.4 at 11 and 12 bits; reference floor about 3.2).

Caution: the measure still misbehaves. With the same points, 14 bits scores worse than 12 at x1 (1.47 against 1.25) and 12 worse than 11 at x2 (0.88 against 0.82), which cannot be real: the backward term (quadric fit through decoded positions) is noisy on thin parts. Differences smaller than about 0.2 in these tables mean nothing. The earlier Armadillo entry (floor 3.65) is superseded: it was mostly uncovered thin parts from too small a starting set.

### 2026-12-25, final scan tables on the corrected two-sided score (orchestrator; `RD_DENSITY=1 RD_SCANS=bunny` and `RD_DENSITY=1 RD_DENSITY_MULS=1,2 RD_SCANS=armadillo`, V2 pass 2, one run each)

The backward term for point files is now piecewise linear: neighbours of a reference sample on its own sheet (slab around the reference tangent plane) are projected on that plane, the Delaunay triangle containing the sample is found, and its height over the sample is the distance. It cannot overshoot; the scores are now monotonic in bit depth, which the quadric fit was not. It is about 1.3 to 2 times stricter than the quadric ("smooth", still printed). This supersedes the two-sided figures in the four entries above; sizes and one-sided errors there stand. Not compared with Metro or any published tool; the reference is the input mesh's own facets, which favours a mesh codec.

Two-sided error in 1e-4 of the bounding-box diagonal, V2 with no normals stored, (KB):

| Model | RSI5 rows | Draco mesh, no normals stored |
|---|---|---|
| Bunny | x1: 2.53 (12.2), 2.28 (15.2), 2.27 (19.0) at 10, 11, 12 bits; x2: 1.33 (22.3), 1.28 (28.7); adaptive x2 11 bits: 1.23 (23.1); x4 12 bits: 0.78 (43.9); adaptive x4: 0.72 (45.4) | 2.54 (29.0), 1.24 (34.6), 0.62 (42.0), 0.31 (51.6), 0.08 (74.2) at 9, 10, 11, 12, 14 bits |
| Armadillo | x1: 1.67 (46.8), 1.16 (56.6), 1.06 (70.7), 1.03 (109.4) at 10, 11, 12, 14 bits; x2: 0.94 (82.6), 0.78 (103.1), 0.68 (169.6) at 11, 12, 14; adaptive 11 bits: x1.5 0.89 (72.4), x2 0.78 (87.1) | 2.67 (144.7), 1.41 (154.2), 0.69 (197.2), 0.34 (247.6), 0.08 (340.7) |

Reading, Draco's size over RSI5's at about equal two-sided error (Draco interpolated between its rows where needed): bunny 1.9 at 2.3, 1.5 at 1.24, about 0.9 at 0.75 (Draco smaller), and only Draco below 0.72; Armadillo about 2.5 to 3 at 1.1, about 2 at 0.78, 1.2 at 0.68, and only Draco below. Normal error: bunny RSI5 2.1 to 2.9 deg against Draco 1.6 to 2.3; Armadillo 3.4 to 4.3 against 3.9 to 5.8.

Status of the RSI5 work at the owner's decision to stop here: a re-sampling point codec of the normal-mesh family (2000 to 2003) that, with no normals stored, makes files 1.5 to 3 times smaller than Draco mesh (also without normals) at coarse to medium two-sided accuracy on two standard scans, is level or larger at finer accuracy, cannot reach a mesh's finest accuracy at any size, decodes about 3 times slower (second agent's timing, unchecked), and has not been run against a published codec of its own family.

### 2026-12-25, gaze-following detail in the tile engine (orchestrator; first perception experiment; `eng.fovCompare(1920, 1080, [1.8, 3, 5])` on `resonant/engine.html?scene=show`, one run)

What was built: in the projection pass a packet is kept only if its index lies in the prefix its own distance from a gaze point allows (spacing ratio 1 + 0.88 per degree beyond 0.2 deg, up to a cap; keep 1 / ratio^2 of each part, widen the kept packets by the ratio). Parts are stored in progressive order, so one stream thins smoothly with no stitching. The pointer stands in for gaze ("Detail follows the pointer"). Assumed viewer: 40 pixels per degree, gaze at the picture centre. No eye tracker, no viewers.

| Cap on spacing ratio | Packets drawn | GPU ms, still scene | GPU ms, everything redone | Luminance RMS difference from full detail by eccentricity band (2 to 5, 5 to 10, 10 to 20 deg), raw | Same after averaging over the acuity model's block (4, 7, 14 px) |
|---|---|---|---|---|---|
| off | 28,886 | 0.98 | 1.70 | 0 | 0 |
| 1.8 | 8,960 | 0.66 | 1.38 | 0.020, 0.017, 0.007 | 0.009, 0.007, 0.003 |
| 3 | 3,368 | 0.59 | 1.31 | 0.038, 0.037, 0.023 | 0.026, 0.023, 0.013 |
| 5 | 1,742 | 0.59 | 1.31 | 0.049, 0.060, 0.046 | 0.038, 0.047, 0.036 |

Luminance is 0 to 1. Two full-detail captures differ by 0. Nothing is drawn beyond 20 deg in this scene. Timestamps look quantised (identical sums for caps 3 and 5), so read times to about 0.1 ms.

Reading. (1) It works as a mechanism: 3.2 times fewer packets at cap 1.8 and 8.6 times at cap 3 from one stream. (2) The saving in time is small: 1.5 times on a still scene and 1.2 to 1.3 times with everything redone, with a floor near 0.59 ms, because the cost that remains is per pixel (the resolve pass), which thinning packets does not touch. Conventional foveation cuts pixels, which is where this engine's time is. (3) The error is not the kind a periphery forgives: at caps 3 and 5 averaging over the acuity block removes only a third or less of the difference, so it is coarse (ragged silhouettes and edges, visible in the picture at cap 3), not lost fine detail. At cap 1.8 the block average halves it, to under 0.01. The acuity model is only a resolution limit: no contrast masking, no sensitivity to flicker or motion in the periphery (thinning that follows the gaze will make edges crawl), no published perceptual metric.

Prior work (3 searches, snippets only): rendering fewer points with growing eccentricity, with the peripheral points a subset of the foveal ones, is the design of RTGS / MetaSapiens for Gaussian splats (https://arxiv.org/abs/2407.00435), which also reports viewer studies; continuous per-splat level of detail by gaze is in LapisGS (https://arxiv.org/pdf/2408.14823); the acuity model is Guenter et al. 2012 (https://www.microsoft.com/en-us/research/publication/foveated-3d-graphics). So the idea is not new and this is not a result to claim; it is a negative-leaning measurement on our own renderer.

### 2026-12-25, periphery as pooled statistics, scored by a model (orchestrator; second perception experiment; `eng.statCompare()` on `resonant/engine.html`, scenes `show` and `city` (Hill Valley, UV textures), 1080p, gaze at the centre, 40 pixels per degree, one run each)

What was built: a measuring function only, no new renderer. The full-detail picture is turned into three peripheral variants on the CPU, all from one shaded pixel per block (block 1, 2, 4, 8 pixels at under 2, 5, 10 and over 10 degrees; 4.6% of the pixels shaded): "blocky" copies the sample to its block, "smooth" box-filters the samples (what conventional foveation shows), "filled" adds noise to "smooth" until the local variance matches the full picture (it reads the full picture's variance, so it is an upper bound, not a renderer). The two gaze-thinned packet renders of the first experiment are scored too. Score: difference from the full picture in statistics pooled over discs half as wide as their eccentricity (after Freeman and Simoncelli 2011), 872 discs beyond 2 degrees: contrast (standard deviation of luminance) and gradient energy in four orientations at 4 and 12 pixels, each as a percentage of the full picture's.

| Variant | show: contrast, 4 px energy, 12 px energy | town: contrast, 4 px energy, 12 px energy |
|---|---|---|
| Packets thinned, cap 1.8 (all pixels shaded) | 0.5, 3.3, 2.5 | 2.4, 9.6, 7.8 |
| Packets thinned, cap 3 (all pixels shaded) | 1.8, 11.1, 7.1 | 5.3, 18.6, 15.9 |
| Blocky (4.6% shaded) | 0.4, 30.2, 3.4 | 0.7, 10.3, 4.1 |
| Smooth (4.6% shaded) | 2.1, 36.9, 15.2 | 6.2, 40.6, 22.0 |
| Filled (4.6% shaded, upper bound) | 0.8, 28.1, 8.4 | 1.0, 12.6, 6.8 |

Mean luminance differs by under 0.005 everywhere.

Reading. (1) Under this model smoothing is the worst choice: it loses 2% to 6% of contrast and 15% to 41% of edge energy. That agrees with the published finding that a blurred periphery is detectable because contrast is lost (Patney et al. 2016; Walton et al. 2021; Tariq et al. 2022). (2) Restoring variance with noise recovers the contrast and, on the textured town, most of the energy (41% to 13% at 4 px). (3) But plain unfiltered samples score as well as the noise fill or better, because aliasing keeps the statistics; the model has no time axis, and unfiltered samples flicker when anything moves, which the periphery is sensitive to. So the model cannot separate "blocky" from "filled", and only viewers or a temporal metric could. (4) Thinned packets at cap 1.8 keep the statistics well on the smooth scene (under 4%) and less well on the textured town (8% to 10%), and save no pixels.

What this does not show: that packets supply the needed statistics cheaply. That would need the resolve pass to shade one pixel per block in peripheral tiles (the second agent's suggestion) and take the fill strength from the tile's packet list instead of the full picture. Noise whose parameters come from the content before full shading is the contribution of Tariq, Tursun and Didyk 2022 (https://arxiv.org/abs/2204.04455); statistics-matched peripheries are Walton et al. 2021 (https://eprints.whiterose.ac.uk/180009/1/SIGGRAPH2021.pdf). Not searched: whether anyone derives them from splat or point lists. Luminance only; fixed gaze; one picture per scene; the scales and pooling law are choices, not fitted.

### 2026-12-25, one shaded pixel per block in the periphery, built in the tile engine (second agent; checked by the orchestrator; brief `resonant/PERIPHERY_BRIEF.md`; `eng.vrsCompare`, `eng.statCompare`, `eng.flickerCompare` at 1080p, gaze at the centre, 40 pixels per degree, f16 path)

Built: in the resolve pass each 16 by 16 tile shades one pixel per b by b block (b = 1, 2, 4, 8 at under 2, 5, 10 and over 10 degrees; 4.6% of the pixels) and fills the rest by copying, by filtering between shaded pixels, or by filtering plus noise fixed in world space whose strength is the colour variance of the tile's own packets less the variance already in the filtered samples. A separate switch skips the second evaluation round past an eccentricity.

Check. With the options off, all five rows of `statCompare` on `show` (reloaded with animation off, so the pose is the same) agree with the previous commit to every printed digit; a byte comparison of the two pictures was not completed. The orchestrator's run reproduces the second agent's town rows exactly and the showcase rows with one difference noted below.

| | show: GPU ms still (resolve) | town: GPU ms still (resolve) | town pooled statistics: contrast, 4 px, 12 px (% difference) | show frame-to-frame change, 2 to 5 / 5 to 10 / over 10 deg |
|---|---|---|---|---|
| off | 1.04 (0.96) | 1.45 (1.30) | 0 | 0.00104 / 0.00121 / 0.00062 |
| copy | 0.74 (0.64) | 1.05 (0.91) | 0.8, 10.2, 4.1 | 0.00104 / 0.00121 / 0.00062 |
| filter | 0.74 (0.65) | 1.05 (0.91) | 4.9, 32.2, 17.5 | 0.00103 / 0.00117 / 0.00060 |
| filter + packet noise | 0.76 (0.66) | 1.08 (0.93) | 2.2, 17.2, 9.5 | 0.00810 / 0.00423 / 0.00125 |
| filter + packet noise, no second round past 2 deg | 0.74 (0.64) | 0.90 (0.75) | not run | not run |

Times are means of 40 frames with timestamps quantised to 0.1 ms. With everything redone each frame the town goes from 2.82 to 2.42 to 2.44 ms (2.28 with the second round skipped). On `show` the orchestrator's run has no regression for filter or for skipping the second round (1.00 ms); the second agent's run had 1.17 and 1.41 ms at a different animation pose, so those are pose- or noise-dependent.

Reading. (1) Shading 22 times fewer pixels buys about 1.4 times on the resolve pass (1.6 to 1.7 with the second round skipped on the town), not 22: the per-tile packet work and the foveal tiles remain. (2) The packet-derived noise does what it was meant to on textured content: on the town it brings the filtered periphery from 4.9% / 32% / 17.5% to 2.2% / 17% / 9.5%, most of the way to the bound that reads the full picture (1.0 / 12.6 / 6.8), using only what the tile already holds. On `show`, whose surfaces are nearly one colour, it changes little (31.9 to 31.2 at 4 px). (3) It costs stability: frame-to-frame change under a 0.2 degree a frame orbit is 2 to 8 times that of full detail on `show` (the second agent reports 2.0 times on the town over the whole periphery; not re-run), worst at 2 to 5 degrees. (4) Copy still scores best on the static model and equal to full detail on the temporal one; the temporal number is a mean absolute change per pixel, which a block of copied pixels reproduces by construction, so it does not capture block-sized flicker. Neither measure can rank copy against noise. Known defects: stepped silhouettes and shadow edges in the periphery, a visible step where the block size doubles.

Standing: a working variable-rate periphery with a content-statistics fill taken from the primitives. Variable-rate shading and content-driven peripheral noise are published (Patney 2016; Tariq, Tursun and Didyk 2022); taking the noise strength from the splat list before shading was not searched for. No viewers.

### 2026-12-25, periphery update: contrast stored on packets, and thinning combined with fewer shaded pixels (second agent, hand-off 11; re-run by the orchestrator at the base pose, same settings as the previous entry)

Changed: the noise strength is now a local albedo contrast computed per packet at build time and carried to the shaded pixels, replacing the per-tile variance loop; noise is applied only where blocks are 4 pixels or more (5 degrees outward). New rows combine packet thinning with the fewer-pixels periphery.

Orchestrator's run (GPU ms, still scene total, resolve in brackets; everything redone):

| | show | town |
|---|---|---|
| off | 1.02 (0.93); 1.73 | 1.39 (1.27); 2.75 |
| filter | 0.84 (0.75); 1.55 | 1.16 (1.03); 2.52 |
| filter + noise | 0.85 (0.75); 1.57 | 1.16 (1.03); 2.52 |
| thinning 1.8 + noise | 0.60 (0.53); 1.32 | 0.62 (0.53); 2.08 |
| the same, second round skipped past 2 deg | 0.59 (0.52); 1.31 | 0.53 (0.44); 1.86 |
| thinning 3 + noise | 0.52 (0.47); 1.25 | 0.45 (0.39); 1.81 |

Pooled statistics on the town (contrast, 4 px, 12 px, % difference): filter 4.9, 32.2, 17.5; noise 3.2, 21.0, 11.8; thinning 1.8 + noise 3.2, 19.5, 11.6 (mean luminance off by 0.002); thinning 3 + noise 5.7, 21.8, 16.9. On `show`: noise 1.6, 29.7, 12.1 against filter 1.8, 31.9, 13.3. Frame-to-frame change over the periphery: town full 0.00484, filter 0.00402, noise 0.00656, thinning + noise 0.00651 (2 to 5 deg 0.0216 to 0.0235 against 0.0269 for full; 5 to 10 deg 0.0187 against 0.0115); `show` full 0.00075, noise 0.00154. The second agent's figures agree with these within 0.1 ms and to the digit on statistics and flicker. Off-state rows unchanged from the two previous commits.

Reading. The combination gives 1.7 times on `show` and 2.25 times on the town for a still scene (2.6 with the second round skipped, 3.1 at ratio 3), where either part alone gave 1.2 to 1.5. Against the previous entry the noise is steadier (town 1.35 times full instead of 2.0) and recovers less (3.2 / 21 / 11.8 instead of 2.2 / 17.2 / 9.5): a trade, not a free gain. The fewer-pixels modes alone are slower than in the previous entry (town copy 1.15 against 1.05 ms, `show` 0.83 against 0.74); not explained. Thinning alone keeps the town's statistics better (2.4 / 9.6 / 7.8) than thinning plus the periphery does. Still about 7 to 9 times the town's textured triangles (0.066 ms). Not checked: f32 path, `measureAccuracy`, a moving gaze, byte identity of the off state.

### 2026-12-25, a flicker measure that can rank the periphery fills (orchestrator; `eng.flickerPooled()`, 1080p, gaze centre, orbit 0.2 deg a frame, 30 frames, base pose, one run)

Each mode's picture minus the full-detail picture of the same frame is averaged over blocks of 4, 8 and 16 pixels (2 to 5, 5 to 10, over 10 degrees); the number is the mean absolute change of that block error between consecutive frames, times 1000 (luminance 0 to 1). Scene motion cancels. A repeat of full detail gives 0.

| Mode | show: 2 to 5, 5 to 10, over 10 deg | town: 2 to 5, 5 to 10, over 10 deg |
|---|---|---|
| copy | 0.93, 1.16, 0.64 | 17.2, 7.9, 1.38 |
| filter | 0.83, 1.00, 0.55 | 14.5, 6.5, 1.14 |
| filter + packet noise | 0.84, 1.07, 0.60 | 14.6, 6.9, 1.19 |
| thinning 1.8 alone | 0.58, 0.35, 0.06 | 14.0, 2.7, 0.26 |
| thinning 1.8 + noise | 1.01, 1.20, 0.61 | 18.5, 7.3, 1.21 |

Reading. Copy flickers 12% to 21% more than filter in every band; the packet noise adds 0% to 7% to filter. Taken with the pooled statistics (noise keeps more contrast and edge energy than filter), filter plus noise is the better fill on both models, and copy's good static score is paid for in flicker; the margins are small. Thinning alone is the steadiest beyond 5 degrees but carries the largest standing error at 2 to 5 degrees on the town (44 against 14 to 20). Prior-art search (1 more, snippets): foveated splat papers found (RTGS / MetaSapiens, VR-Splatting https://arxiv.org/pdf/2410.17932, a 2026 hybrid path tracing paper https://arxiv.org/pdf/2601.22026) do not describe noise strength stored per splat or variable-rate shading of splats; "not found" in four searches is not "does not exist".

### 2026-12-25, a thousand lit, colliding bodies (second agent, brief `wild/BALLS_BRIEF.md`; re-run by the orchestrator; `wild/balls.html`, `balls.bench()`, `balls.accuracy()`, `balls.stability()`)

A showcase, not a novelty claim: every lighting technique in it is published. 256 to 4,096 rigid bodies (about 78% balls, the rest boxes, pills, cylinders, gems and cones; 32 to 64 glowing, about 16% mirror-like) are stirred continuously in the GPU physics world. Each frame, with nothing baked: collisions, soft lamp shadows, light from the glowing bodies with neighbours blocking it, one bounce of colour between neighbours, and one to two bounce mirror reflections. All of the lighting reads the 16 by 16 by 16 grid the physics broad phase already builds.

Orchestrator's run, GPU ms, median of 40 frames (means are 5% to 20% higher on this run; the second agent's means are 15% to 20% lower than these, so read to about 1 ms):

| Bodies (glowing) | Size | Physics | Lamp + soft shadows | Glowing bodies | Bounce | Reflections | Total | Plain triangles with a shadow map |
|---|---|---|---|---|---|---|---|---|
| 256 (32) | 1280 by 800 | 1.05 | 0.20 | 1.57 | 0.13 | 0.59 | 3.9 | 0.07 |
| 1,024 (48) | 1280 by 800 | 1.05 | 0.26 | 1.70 | 0.20 | 0.92 | 4.5 | 0.07 |
| 1,024 (48) | 1920 by 1080 | 1.05 | 0.39 | 2.75 | 0.26 | 1.51 | 7.1 | 0.13 |
| 4,096 (64) | 1280 by 800 | 1.38 | 0.46 | 2.10 | 0.46 | 1.70 | 7.1 | 0.20 |
| 4,096 (64) | 1920 by 1080 | 1.38 | 0.72 | 3.08 | 0.66 | 3.15 | 11.7 | 0.20 |

The triangle column is for scale only: the same bodies as instanced meshes with one shadow map and none of the other lighting. To match the rest for moving bodies a triangle renderer would need its own per-frame acceleration structure and ray or probe passes; that was not built, so no speed comparison is made.

Accuracy on a frozen frame of 1,024 bodies at 1280 by 800 against the second agent's own slow reference (64 hemisphere rays over all bodies for emitted and bounced light, exact ray casting for reflections); the orchestrator's run gives the same figures: RGB RMS 0.052 overall (13 of 255); matte 0.054, mirrors 0.146, floor 0.018, glowing bodies 0.002; 95th percentile 0.095, largest 0.68. Mirrors are worst because reflected surfaces are lit with a per-body average and no shadowing; crevices between matte bodies use a packing heuristic in place of occlusion rays. The reference's own noise was not measured, so part of the matte figure may be the reference.

Stability, 1,024 bodies, 600 frames: no NaN, none out of bounds, pile stays active (about 5,000 contacts), a still frame repeats exactly, frame-to-frame luminance change under stirring steady at 0.038.

Approximate or faked: bounce uses sphere form factors (bounding spheres for the non-ball shapes) and one colour per body; emitted light has a distance cut-off and a reduced neighbour search that can miss an occluder; reflections stop at two bounces; the stirring is a synthetic force. Not checked: accuracy and stability at 4,096, the fallback without filterable float textures.

Also merged, parked and unmeasured: morphing support maps (`wild/collide.html`, `wild/gpu-physics.js`, switches off by default; `col.morphBench` and three other hooks exist). The orchestrator did not run them or re-check `col.gpuWorldBench` after this change.

### 2026-12-25, morphing bodies in the ball scene (orchestrator; `wild/balls.html`, checkbox "Morphing shapes", `?morph=0` turns it off; `balls.bench()`, `balls.accuracy()`, `balls.stability()`, one run)

About 15% of the non-glowing bodies (chosen by a hash of the index, so the rest of the scene is unchanged) blend two of the six support maps with a sine in time, S = (1 - t) S_A + t S_B. The physics already supported this (mode 4 in `csPrep`); the scene needed only the body fields and one extra bounding proxy for drawing, which bounds every shape and therefore every blend. Drawing, collision, shadows, bounce and reflections all read the blended map; no mesh is rebuilt. The identity is textbook (support function of a Minkowski combination).

GPU ms, medians of 40 frames, morphing on (off, from the previous entry, in brackets):

| Bodies | Size | Physics | Glowing bodies | Reflections | Total |
|---|---|---|---|---|---|
| 256 | 1280 by 800 | 1.05 (1.05) | 2.36 (1.57) | 0.79 (0.59) | 4.8 (3.9) |
| 1,024 | 1280 by 800 | 1.05 (1.05) | 2.69 (1.70) | 1.11 (0.92) | 5.5 (4.5) |
| 1,024 | 1920 by 1080 | 1.05 (1.05) | 4.13 (2.75) | 1.77 (1.51) | 8.0 (7.1) |
| 4,096 | 1920 by 1080 | 1.38 (1.38) | 4.46 (3.08) | 3.21 (3.15) | 11.2 (11.7) |

Physics cost does not change. Light from the glowing bodies costs about half as much again, because a morphing body is never on the exact-sphere path when it blocks light. The 4,096 total is within run-to-run noise of the unmorphed one. Accuracy against the slow reference, 1,024 bodies: RGB RMS 0.051 overall, 0.139 on mirrors, 0.056 matte (0.052, 0.146, 0.054 without morphing). 600 frames: no NaN, none out of bounds, about 5,300 contacts, still frame repeats exactly. Looked at live: in-between shapes (rounded boxes, pill-cylinders) collide and are lit; no artefacts seen in two screenshots. Not checked: the plain-triangle view with morphing bodies (it draws fixed meshes), agreement of drawn shape and collider on morphing bodies, the parked `col.morphBench` comparison against re-meshed triangles.

Ball scene at scale and packet matter (2026-12-25, second agent, hand-offs 16 to 18; re-run by the orchestrator, one run, Browser pane visible). `wild/balls.html` now takes `?n=`, `?lights=`, `?grid=`: buffers sized at start, grid 16 to 64 cells a side, glowing bodies in two tiers (per-cell lists of near lights traced for shadow, far lights merged into at most 512 coarse cells with a fixed 0.22 transmittance, so far lights cast no sharp shadows), and light from glowing bodies now appears inside mirror reflections. Orchestrator's medians of 40 frames, GPU ms, total at 1280 by 800 / 1080p, ~15% of bodies morphing: 1,024 bodies x 48 lights 4.98 / 7.41; 16,384 x 1,024 (the page's default) 13.57 / 20.05; 16,384 x 16,384 (every body glowing) 15.73 / 23.13; 65,536 x 1,024 20.84 / 28.97; 131,072 x 1,024 31.52 / 44.11; 262,144 x 1,024 48.37 / 66.13. All within 2% of the second agent's table. So about 16,000 bodies with every one a light at 60 frames a second at 1280 by 800, about 130,000 bodies at 30, and 262,144 runs at about 20. Reflections are the largest cost from 16,384 up; past 65,536 the grid is capped at 64 a side, cells fill (49 bodies a cell on average at 262,144) and physics grows faster than the count; buffers reach 504 MB at 262,144, against a 512 MB cap. Accuracy at 16,384 x 1,024 against the slow reference (64 rays, every fourth pixel): RGB RMS 0.032 overall, 0.047 matte, 0.032 mirror on the orchestrator's run; the second agent reports 0.023, 0.033, 0.029. The difference is not explained (the owner clicked in the page during the orchestrator's run); the reference's own noise is 0.012. Stability at 16,384 x 1,024, 600 frames: no NaN, none out of bounds, 97,734 contacts at frame 600, still frame repeats exactly (identical to the second agent's figures). Not re-run: the all-morphing mode of hand-off 16 (second agent: 1,024 bodies 10.6 ms at 1280 by 800, mirror RMS 0.043), the other rows of the table, stability at 65,536, anything at 131,072 or more beyond timing. No triangle comparison with the same lighting exists; the plain-triangle column (0.13 to 7.4 ms) is unlit scale only.

`resonant/matter.html` (new page, second agent): 4,096 to 32,768 wave packets moved by a particle fluid simulation on the GPU (double-density relaxation, cohesion, viscosity; all published), with normals, tangent frames and skin / core / mist classes rebuilt from the density field each frame and drawn by the tile resolve; no mesh is built. Orchestrator's run, GPU ms, means of 40 frames: 16,384 packets at 1280 by 800 total 1.30 (simulation 0.72, binning 0.18, shading 0.40), 1.22 with the fewer-pixels periphery; 32,768 at 1080p 2.04. Matches the second agent within 0.1 ms; no GPU errors. Looked at once, settled state: a smooth, soft-looking pool with a slightly ragged rim. The second agent reports disc-shaped petals at creases where blobs meet. Not checked: the 600-frame stability figure, the other scenarios and buttons, how it looks while blobs are falling and merging. No marching-cubes comparison was built, so nothing is claimed about speed against a meshed fluid.

Correction, same day (orchestrator): `balls.accuracy(16384, 1280, 800, 64, null, {mix:'balls', morph:'some', lights:1024})` run twice on a freshly loaded page with nothing else touched gives RGB RMS 0.0234 overall, 0.0334 matte, 0.0287 mirror, noise floor 0.0084, both times, equal to the second agent's figures. The 0.032 above came from a run made straight after six timing rows with the owner clicking in the page; treat it as disturbed. The matter page was also watched while blobs fall (1280 by 800): three blobs fuse into one smooth body in about a third of a second, then splash into a pool with torn, ragged edges and loose fragments for about a second before settling. Figures captured at 1280 by 800: `paper/figures/sm-balls-1k.png`, `sm-balls-16k.png`, `sm-balls-16k-allglow.png`, `sm-balls-262k.png`, `res-matter-fuse.png`, `res-matter-splash.png`. With every body glowing the picture washes out to pastel; at 262,144 bodies the default camera shows the pile as fine grain.

Ball scene, comparison view and glow scale (2026-12-25, second agent, hand-off 19; re-run by the orchestrator). `balls.showCompare(mode)` shows the fast picture, the slow reference and their difference times 8 on the canvas; `?glow=` scales emitter brightness and is skipped at 1. After the change, on the orchestrator's run: `balls.benchOne(16384, 1024)` at 1280 by 800 total 13.63 and 13.57 ms on two runs (13.57 before); `balls.accuracy(16384)` 0.0234 / 0.0334 / 0.0287, unchanged. The second agent's own post-edit timing was 15.27 ms, which the orchestrator did not see. At 1,024 bodies and 48 lights with every pixel evaluated: RGB RMS 0.0408 overall, 0.054 matte, 0.045 mirror, reference noise 0.013; the difference picture shows the error concentrated where glowing bodies light their neighbours. With all 16,384 bodies glowing, `?glow=0.12` removes the pastel wash-out; timing at that setting not measured. Figures: `paper/figures/sm-balls-compare-*.png`, `sm-balls-16k-allglow-dim.png`.

Viewer test, built (2026-12-25, orchestrator). `resonant/viewer-test.html`: a two-interval forced-choice test on pre-rendered stills, the first step toward testing a perception claim on people instead of models. `eng.stimuli(w, h, gaze)` (new, in `resonant/engine.html`; measuring code only) renders one still frame at full detail and with four reductions, gaze at the centre: filter (one shaded pixel per block, filtered), noise (plus packet-contrast noise), combo (noise plus packets thinned to a spacing ratio of 1.8), coarse (copied blocks plus thinning to 5, meant to be visible as an attention check). Twenty pictures at 1280 by 720 are in `paper/figures/vt-*.png`: `show` and the town, two camera angles each. Trial: fixation dot, picture 0.5 s, blank 0.3 s, picture 0.5 s, one full and one reduced in random order, "which was at full detail?". Viewing distance comes from matching an on-screen box to a bank card (40 pixels a degree). Default 48 trials (4 pictures x 4 conditions x 3); result per condition is correct out of n with the exact chance of that score or better by guessing; results stay in the browser. Checked: one run answering at random (`?auto=1&reps=2`) completed 32 trials with no errors and gave 5/8, 5/8, 6/8, 1/8. No person has taken it; there are no results. Limits: no eye tracker, so fixation is not verified; stills only, so flicker is untested; the viewer calibrates the screen; 12 trials a condition can only detect a strong effect (10 of 12 needed for p < 0.05); the town fills a small part of the frame. In the app's browser pane, timers ran at about one frame a second while the pane was idle, so the recorded picture durations there were about 1 s instead of 0.5 s; each trial records how long its pictures were actually shown, and a run should be discarded if those are off. Design sent to the second agent for criticism.

Self-similarity measurement for the owner's patch-and-transform idea (2026-12-25, orchestrator; `node thread/self_similarity.mjs`, 24 minutes, one run, step = diagonal / 4096). Question: can a surface patch be rebuilt from another, non-overlapping patch of the same model by rotation, mirror, scale and shift, and is what is left cheaper to store than with neighbour prediction? Patches are discs of radius 2.5 / 5 / 10 / 20% of the bounding-box diagonal, as height fields on a 16 by 16 grid over the tangent plane (208 samples), 16 rotations and a mirror, least-squares height scale, position of the three best candidates refined by pattern search. Bits per sample are the empirical entropy of the quantised symbols pooled per size, with index, scale and shift bits charged. Baseline A is Lorenzo neighbour prediction alone.

| Model | Patch size | Height RMS left by own reference | by a reference from another model | A neighbour only | B reference then neighbour | Bd reference only | C own quadratic then neighbour |
|---|---|---|---|---|---|---|---|
| Bunny | 2.5% | 24% | 27% | 2.58 | 2.69 | 3.12 | 2.49 |
| Bunny | 5% | 29% | 33% | 3.91 | 3.99 | 4.88 | 3.90 |
| Bunny | 10% | 34% | 35% | 5.70 | 5.93 | 6.81 | 5.77 |
| Armadillo | 2.5% | 35% | 34% | 3.38 | 3.53 | 4.25 | 3.38 |
| Armadillo | 5% | 30% | 29% | 4.95 | 5.07 | 5.74 | 4.93 |
| Facade (generated, 36 repeated windows) | 2.5% | 5% | 36% | 3.05 | 2.86 | 2.37 | 3.26 |
| Facade | 5% | 9% | 56% | 3.77 | 3.58 | 3.68 | 4.20 |
| Facade | 10% | 23% | 74% | 4.88 | 5.06 | 5.34 | 5.17 |

Reading. On the two scans a placed reference removes two thirds to three quarters of a patch's height RMS, but a patch from the other animal does as well, so this is a general stock of smooth shapes, not self-similarity; and it costs 2% to 4% more bits than neighbour prediction alone at every size. Adding a quadratic to the reference does not change that (2.72 against 2.58 on the bunny's smallest size). On the facade, built to repeat, the measure finds the repeats (5% left, against 36% from the bunny) and the bits fall: 3.05 to 2.37 (22%) at the smallest size with the reference alone, 3.77 to 3.58 (5%) at the next; no gain at 10% and above. After a good reference, neighbour prediction makes things worse (2.86 against 2.37): the residual is noise-like. So: no gain on organic scans, a gain on repeated geometry at small patch sizes. Limits: height fields only (folded patches dropped; no valid 20% patches on the Armadillo); references start from about 1,000 centres and 16 angles; Lorenzo is a weaker predictor than RSI5's; the facade is generated and favourable; large-size rows have 11 to 49 targets; no prior-art search. Not tried: the town or other real repeated geometry, packet attributes, a shared deformation family.

Self-similarity on the town (2026-12-26, orchestrator; `SS_MODELS=town,bunny SS_LEVELS=0.01,0.025,0.05 SS_MS=8e6 node thread/self_similarity.mjs`, 44 minutes, one run, step = diagonal / 4096). Hill Valley fetched into memory from babylonjs.com, cropped as in the engine, 343,229 triangles, 8 million samples; patch radius 1 / 2.5 / 5% of the diagonal (1.9, 4.7, 9.3 units). Patches flat to within one step are left out of the scores: 301 of 601 looked at at 1%, 80 of 380 at 2.5%, 5 of 127 at 5%.

| Patch size | Height RMS left by own reference | by a bunny reference | A neighbour only | B reference then neighbour | Bd reference only | C own quadratic then neighbour | Rebuilt within one step by own reference |
|---|---|---|---|---|---|---|---|
| 1% | 46% | 59% | 2.81 | 3.15 | 3.42 | 2.99 | 31% |
| 2.5% | 52% | 60% | 3.91 | 4.32 | 4.95 | 4.12 | 12% |
| 5% | 61% | 63% | 5.15 | 5.57 | 6.16 | 5.40 | 3% |

Reading. No gain on the town: a placed reference costs 8% to 12% more bits than neighbour prediction alone at every size, and references from the town are only a little better than references from the bunny (46% against 59% of the RMS left at the smallest size). The same run repeats the bunny at these sizes with the town as the outside source: 1.53 / 1.85 / 1.44 bits at 1% (reference alone 6% under neighbour prediction, at a size below the bunny's mesh resolution where 95% of patches are rebuilt within one step), 2.54 / 2.70 / 3.16 at 2.5%. Likely reasons on the town, not tested: the non-flat patches are creases and corners, where a misalignment of a fraction of a cell or of an angle between the 16 tried leaves a large residual; windows are mostly texture, not geometry; and whole repeated objects are already shared by instancing in `.rsi`. With the scan result this says: patch-from-patch prediction of surface heights, as measured, pays only on fine repeated relief (the generated facade).

Patches across time (2026-12-26, orchestrator; `node thread/temporal_patches.mjs`, one run). The owner's idea applied between frames: cut the previous frame into chunks, move each chunk by one fitted transform, store what is left. Data: 15,729 fluid particles from `resonant/matter.html`, 240 frames at 60 Hz, scenarios `drop` and `split`, recorded with the new `matter.record(preset, n, frames)` (measuring code only) into git-ignored `thread/external/matter-*.f32`. Positions rounded to a grid of diagonal / 4096 first, so every scheme codes the same integers without loss; raw cost 36 bits a particle. Bits per particle per frame, coefficient bits included; chunks are a nested kd-tree of the previous frame; best chunk count shown.

| Scenario, frames (mean move per axis) | A previous position | B constant-velocity extrapolation | C chunk + shift | C chunk + affine | C affine, coefficients coded coarse to fine | C chunk + quadratic bend | E affine chunks on top of B |
|---|---|---|---|---|---|---|---|
| drop 2-61 (9.6 steps) | 16.81 | 9.93 | 12.57 | 11.43 | 11.18 | 11.16 | 9.27 |
| drop 62-121 (2.2) | 10.69 | 5.36 | 8.44 | 7.35 | 7.14 | 7.04 | 5.28 |
| drop 122-181 (0.4) | 4.50 | 4.05 | 3.95 | 3.76 | 3.70 | 3.71 | 4.05 |
| drop 182-239 (0.1) | 1.69 | 2.72 | 1.69 | 1.70 | 1.70 | 1.70 | 2.72 |
| split 2-61 (10.8) | 17.35 | 8.09 | 11.29 | 9.67 | 9.33 | 9.22 | 7.17 |
| split 62-121 (2.6) | 11.33 | 5.11 | 8.16 | 6.95 | 6.69 | 6.42 | 5.06 |
| split 122-181 (0.6) | 5.88 | 4.25 | 4.59 | 4.19 | 4.08 | 4.07 | 4.25 |
| split 182-239 (0.1) | 2.13 | 3.18 | 2.13 | 2.13 | 2.13 | 2.17 | 3.18 |

Reading. Against storing each particle's change from its previous position, chunks with a transform save 31% to 47% while the fluid moves, and each layer of the idea contributes: shift, then affine (9% to 17% better than shift), then a quadratic bend at 64 chunks of about 250 particles (2% to 8% better than affine at its best chunk count), and coding the affine coefficients as differences from the parent chunk cuts the coefficient bits by 20% to 30%. But a free per-particle predictor, constant-velocity extrapolation from the two previous frames, beats all of them while the fluid moves fast (9.93 against 11.16; 5.11 against 6.42), because each particle's own momentum says more than its neighbours' common motion. Chunks fitted on top of the extrapolation add 1% to 11%. In slow motion (under one grid step a frame) chunks win by 4% to 9% over extrapolation; at rest nothing beats the plain difference. So on this fluid the idea works as described but is not the best predictor on its own. Limits: one simulation and two scenarios; a fluid is close to the hardest case for chunk motion; particles keep their index (all schemes rely on it); plain histogram entropy per 60-frame segment; coefficient steps not tuned; no rigid or articulated animation tried, no published dynamic point cloud codec run, no prior-art search (motion-compensated and affine prediction are standard in video and dynamic point cloud coding).

## Patches across time on the ball scene, 2026-12-26 (orchestrator, `TP_SETS=balls-4096 node thread/temporal_patches.mjs`, one run)

Data: 4,096 bodies of `wild/balls.html` (613 morphing, default mix), 240 frames at 60 Hz from a reset, positions and
rotations read from the physics buffer (captured from outside the page; the page was not edited), saved to the
git-ignored `thread/external/balls-4096.f32`. 32 surface points a body (131,072 points), 12-bit grid (36 bits raw).
Static bodies are spheres of their bound radius; morphing bodies blend a sphere and a rounded cube by the recorded
radius (stand-ins for the real shape pairs). Bits per point per frame:

| Frames | A previous | B extrapolated | body chunk, shift | body chunk, rigid | body chunk, affine | body chunk, quadratic | best kd chunks (not aligned with bodies) | rigid on extrapolation |
|---|---|---|---|---|---|---|---|---|
| 2-61 | 9.20 | 4.92 | 5.59 | 3.96 | 4.33 | 6.99 | 6.20 | 5.00 |
| 62-121 | 8.04 | 4.65 | 5.11 | 3.89 | 4.28 | 7.00 | 5.31 | 4.85 |
| 122-181 | 7.45 | 4.56 | 4.86 | 3.81 | 4.17 | 6.92 | 4.74 | 4.78 |
| 182-239 | 7.80 | 4.55 | 5.07 | 3.80 | 4.17 | 6.91 | 4.83 | 4.77 |

Reading: with one chunk per body and a rigid transform (shift plus rotation, 6 numbers, 0.6 to 0.7 bits a point), the
chunk form is 16% to 20% below per-point extrapolation and 49% to 57% below per-point differences, in every segment.
Affine (12 numbers) is 8% to 10% worse than rigid, the quadratic bend much worse (30 numbers for 32 points). Chunks
cut by a kd-tree that ignores body boundaries never reach extrapolation, so the gain comes from the right
segmentation, not from chunking as such. Fitting the transform on the extrapolated points is worse than on the
previous frame.
Limits: about 3.2 of the 3.8 to 4.0 bits are residual from rounding each point to the grid in both frames, a floor
this point-wise test cannot go under; a store that keeps each body's local points once and codes only poses (which is
what the scene already is) would pay almost nothing per point, so this shows the direction, not the size of the gain.
Morphing bodies are not scored separately and use stand-in shapes; body membership is assumed known; transforms are
not predicted from the previous frame's transform; one run; no published codec; no prior-art search. Fluid figures
re-run after the script change: unchanged.

## Three new showcases, 2026-12-26 (second agent, hand-offs 26 and 27; benchmarks re-run once by the orchestrator)

All figures are GPU timestamp medians over 40 frames from each page's `?bench=1`, orchestrator's run (second agent's
in brackets). The timer on this machine reports in steps of about 0.066 ms, so entries of 0.07 to 0.2 ms are one to
three steps and carry up to half a step of error each. No console errors on any page.

- `resonant/sponza.html` (Khronos Sponza, 262,267 triangles converted on load to 210,000 packets; the first 8,192
  packets also carry bounced light in a 32x16x24 grid): 1.70 ms at 1280 by 800 (1.64), 2.43 ms at 1080p (2.36); of
  that 0.46 ms is the bounced light. Packets without bounced light 1.25 / 1.97 ms. The same scene as plain triangles
  with direct light only: 0.13 ms at 1280 by 800. The one-bounce and multi-bounce rows cost the same.
- `wild/atrium.html` (59 static support-map solids plus moving ones, three-bounce mirrors, soft shadows): 1,024
  bodies 5.11 / 7.27 ms (5.31 / 7.47); 2,048 bodies 7.08 / 9.63 ms (7.41 / 9.70).
- `resonant/sponza-hybrid.html` (triangles for what is seen first, packets for bounced light, support maps for moving
  bodies): triangles with direct light 0.39 / 0.66 ms; triangles plus packet bounced light 0.52 / 0.85 ms; all three
  with 512 bodies 3.47 / 5.31 ms (3.54 / 5.31); with 1,024 bodies 4.06 / 5.96 ms (4.06 / 6.10).

Reading: the hybrid is the first page where packets add something to triangles at a small measured cost (about
0.13 to 0.2 ms for bounced light, two or three timer steps) instead of replacing them at a large one. No accuracy
figure exists for the bounced light on any of the three (no path-traced or many-ray reference), and no comparison
with a conventional way of getting bounced light on triangles (light probes, screen-space, ray tracing).
Not checked: pictures beyond one look at each page, the other views and presets, the seams and gaps the second agent
lists, 600-frame stability, the 4,096 and 256 body rows. Sponza is read from the git-ignored `thread/external/sponza/`
(downloaded with the owner's approval), so the two Sponza pages do not run on the public site.

## Curved packets, 2026-12-26 (orchestrator, `node resonant/curved_packets.mjs`, one run, about 95 s)

The owner's idea: a packet's wave fronts are flat; give each packet its surface curvature. A CPU model of the tile
engine's rules (same field, same two phase-lock passes, same seed disc and two refinement steps), NOT the engine:
double precision, exact normals, uniform packet size, no creases or clips. Shapes with exact answers: sphere, torus,
and a sphere with +-10% bumps. 3,000 rays. Error = distance of the found point from the exact surface, as a
percentage of the shape's diameter (RMS). "Fitted" estimates curvature from how neighbouring packets' normals turn,
with no knowledge of the shape. Sizing rule sn = 0.18 st (the fixed-wavelength rule gives the same picture).

| Packets | sphere flat | sphere curved | torus flat | torus curved | torus fitted | bumpy flat | bumpy curved | bumpy fitted |
|---|---|---|---|---|---|---|---|---|
| ~500 | 0.0546 | 0.0026 | 0.2356 | 0.0292 | 0.0307 | 0.1005 | 0.0796 | 0.0847 |
| ~1,000 | 0.0247 | 0.0007 | 0.0751 | 0.0057 | 0.0061 | 0.0356 | 0.0174 | 0.0207 |
| ~2,000 | 0.0128 | 0.0002 | 0.0282 | 0.0018 | 0.0018 | 0.0142 | 0.0036 | 0.0045 |
| ~4,000 | 0.0061 | <0.0001 | 0.0108 | 0.0006 | 0.0007 | 0.0064 | 0.0011 | 0.0013 |
| ~8,000 | 0.0030 | <0.0001 | 0.0047 | 0.0002 | 0.0002 | 0.0034 | 0.0004 | 0.0004 |
| ~16,000 | 0.0016 | <0.0001 | 0.0022 | 0.0001 | 0.0001 | 0.0017 | 0.0001 | 0.0001 |

Reading:
- Flat packets halve their error when the count doubles; curved ones cut it by about four. At equal error curved
  needs about 7 to 8 times fewer packets on the torus (curved at ~1,000 or ~2,000 against flat at ~8,000 or ~16,000)
  and about 4 times fewer on the bumpy sphere once the bumps are resolved (curved at ~2,000 against flat at ~8,000).
  At ~500 packets on the bumpy sphere there is almost no gain: neither form resolves the bumps.
- Fitted curvature is within 10% to 25% of exact curvature from ~1,000 packets up, so the shape's formula is not needed.
- Holes go from 0.05% to 0.4% of rays to none on the sphere and bumpy sphere. False hits at the silhouette are
  unchanged or slightly worse at ~500 packets and zero for both from ~2,000.
- Normals improve about 2 times on the sphere and torus and hardly at all on the bumpy sphere.
- Zero phase against implicit moving least squares (same weights, plain mean of distances): the two agree within a
  few percent from ~2,000 packets, and at ~500 the plain mean is equal or better (torus 0.117 against 0.236).
  So on smooth shapes the phase rule gives no accuracy advantage. Creases were not tested.
- Scale: at 1280 by 800 a shape filling the screen has pixels of about 0.1% of its diameter, so flat packets are
  already below a pixel from ~1,000 packets on these shapes. The gain to expect is fewer packets (memory, file size,
  projection and binning), not a better-looking picture, and not the per-pixel pass: that depends on how many
  packets overlap a pixel, which stays the same when packets get fewer and larger.
Not done: the engine itself (16-bit floats, clips, the curved seed disc for grazing rays), creased or scanned
models, a GPU time figure, fitted curvature from mesh normals, prior-art check (differential points 2001 and
algebraic point set surfaces 2007 are cited from memory).

## Audit of the second agent's hand-offs 29, 30 and 32, 2026-12-26 (orchestrator; 1280 by 800 unless said; one run each except the default-path timing, two alternating runs)

Method: each harness re-run in the app's browser pane; default paths timed against the committed version of the same
page loaded side by side (a temporary copy from `git show HEAD:`). The timer steps by about 0.066 ms.

Disc faults on `resonant/sponza.html` (score = per-pixel comparison of the packet view with the triangle view; overhang =
packet where triangles show something nearer or nothing, hole = packet missing; four camera presets):

| Setting | Packets | Overhang % of frame | Holes % | Match % | Depth RMS | Resolve ms |
|---|---|---|---|---|---|---|
| Committed default | 210,000 | 25.1 to 41.5 | 3.8 to 6.3 | 52.6 to 70.1 | 1.4 to 2.2 cm | 0.98 to 1.11 |
| Clips only (step 3) | 210,000 | 9.1 to 19.1 | 6.7 to 12.8 | 72.2 to 81.1 | 1.2 to 1.7 cm | 1.18 to 1.51 |
| Size and density only (step 2) | 347,305 | 15.2 to 23.6 | 0.3 to 3.1 | 75.0 to 81.7 | 1.2 to 1.6 cm | 0.92 to 1.25 |
| Both, seed disc 1.24 | 347,305 | 4.0 to 7.1 | 1.4 to 4.6 | 88.4 to 94.6 | 1.0 to 1.1 cm | 1.05 to 1.44 |
| Both, seed disc 1.05 | 347,305 | 2.7 to 4.8 | 2.4 to 5.8 | 89.4 to 94.6 | 1.0 to 1.1 cm | 1.11 to 1.51 |
| + cut-out distance cap (5a) | 406,484 | 3.0 to 6.2 | 1.8 to 4.6 | 89.2 to 94.7 | | 1.31 to 1.77 |
| + three-layer fall-through (5b) | 406,484 | 2.5 to 6.1 | 1.8 to 4.6 | 89.3 to 94.9 | | 1.77 to 2.88 |

All rows equal the second agent's tables (the packet count for steps 2 and 3 is 347,305; the hand-off says 339,475).
The picture agrees: the committed default is covered in overhanging blobs, the fixed one shows the building.
Cut-out materials only (courtyard / banners, % of frame): overhang 1.03 / 1.78 with steps 2 to 4, 0.38 / 0.70 with 5a,
0.09 / 0.16 with 5b; holes in those materials rise 0.13 / 0.19 to 0.43 / 0.91. So 5b trades overhang for holes and
doubles the resolve time; 5a gets about two thirds of the gain for about 0.3 ms.

Not as reported:
- Default path of `sponza.html` is slower than the committed version: resolve 0.918 to 1.114 ms at 1280 by 800 and
  1.573 to 1.835 ms at 1080p; frame 1.70 to 1.84 ms and 2.43-2.62 to 2.69-2.88 ms. Same on both alternating runs.
  The hand-offs say default timings are unchanged. `sponza-hybrid.html`, `atrium.html` and `balls.html` are unchanged
  (3.47 / 5.24-5.31, 5.05-5.11 / 7.27, 13.70 ms and accuracy 0.0234).
- Double-sided flag (step 4): no measurable effect. Back view of the banners: overhang 15.17% without, 15.16% with.
  That view stays at 13% to 15% overhang with every fix on; not explained.
- The fixes are switches (`?adaptive=1&clips=1&discMul=1.24&ds=1&alphaCap=1&fallthrough=1`); the page still opens
  with the faulty picture.

Transparency (step 6; four flat glass panes, 1,710 packets; RMSE over glass pixels against back-to-front sorted triangles):

| Glass set, view | Weighted blended (McGuire and Bavoil 2013) | Packet layers, glass over the triangle picture | Packet layers, whole scene as packets |
|---|---|---|---|
| Sheer, 1.3 m apart, forward | 0.0062 | 0.0031 | 0.0264 |
| Sheer, reversed | 0.0061 | 0.0011 | 0.0214 |
| Dense, 0.45 m apart, forward | 0.0648 | 0.0053 | 0.0171 |
| Dense, reversed | 0.0497 | 0.0022 | 0.0101 |

Reproduced. Reading: the "12 to 22 times more accurate" in the hand-off is the middle column on the dense set, which
was chosen to stress weighted blending (its known weak case), with flat panes and a triangle background. On the sheer
set the gain is 2 to 5.5 times. With the whole scene drawn as packets the glass region is worse than weighted
blending on the sheer set and 4 to 5 times better on the dense set; that column mixes in the opaque packets' own
error. Largest single-pixel error 0.50 to 0.88, at pane edges. Cost 0.59 to 1.11 ms for the glass alone and 1.44 to
2.82 ms for the whole frame, against about 0.02 ms for either triangle glass pass. Say "peeled layers keep order
where weighted blending cannot, at 30 to 50 times the cost", not a multiple of accuracy without the conditions.

Work counters (step 1b): per pixel 189 to 259 packets tested, 11.4 to 18.1 contributing more than 1%; 69% to 80% of
binned references lie behind the tile's nearest surface. Ball scene, per ray: sun shadow 1.65 bodies tested at
16,384 bodies and 7.19 at 262,144; reflections 58.8 and 1,121.5. Equal to the hand-off.

Bounced light: `sponza-hybrid` 0.0922 ms a frame over 32 repeats; 512-ray reference on 256 surfels: luma correlation
0.9951, luma RMSE 0.0097 against a noise floor of 0.0079 (equal to the hand-off; same surfels, so this is solver
convergence, not error against a path tracer). `sponza.html`: 0.358 ms one bounce, 0.436 ms two (hand-off 0.328 / 0.391).

Buffer views (`?view=depth|shadowmap|normals|ids|shadowtiles|grid|surfels|split|discs`): all draw, no console errors.
The surfel view is very dark at 1280 by 800.

Left out of the commit: `wild/balls.html` and `wild/balls-shaders.js`, where the ray counters share the files with the
parked gaze switches (which add a visible control group). Not re-run: gaze modes, the `step3Only` hole doubling
cause, long-run stability, 1080p for the disc score, other camera views.

## Curved packets in the tile engine, 2026-12-26 (orchestrator; `resonant/engine.html?curved=1`, half-float path; 1280 by 800; one run)

Port: curvature is fitted on the CPU at build time from how the normals of a packet's neighbours turn (no knowledge of
the shape; packets on creases or with too few neighbours stay flat), stored as a symmetric tensor per packet (32 bytes
canonical, 16 bytes projected), used by the phase lock, rotated by the instance in the projection pass, and applied in
the resolve pass (offset from the paraboloid q.Bq/2 instead of the plane; normal tilted to n - Bq). Shader variants
are compiled only with `?curved=1`; without it the build, projection and resolve shader texts equal the committed
ones apart from blank lines. The seed disc stays flat. The f32 path is not ported.

Accuracy on shapes with exact answers (`?scene=ctSphere|ctTorus|ctBumpy&target=N`; packets placed on the exact surface
with exact normals; 8,000 pixels sampled, 1,700 to 2,100 on the shape; error = distance of the found point from the
exact surface, RMS, as a percentage of the engine's fit size 1.15):

| Packets | sphere flat | sphere curved | torus flat | torus curved | bumpy flat | bumpy curved |
|---|---|---|---|---|---|---|
| ~480 | 0.0877 | 0.0232 | 0.186 | 0.186 (none fitted) | 0.117 | 0.123 |
| ~960 | 0.0604 | 0.0073 | 0.0776 | 0.0986 (352 of 959 fitted) | 0.0574 | 0.0227 |
| ~1,930 | 0.0270 | 0.0026 | 0.0493 | 0.0205 | 0.0284 | 0.0102 |
| ~3,870 | 0.0090 | 0.00057 | 0.0198 | 0.0048 | 0.0116 | 0.0025 |
| ~7,740 | 0.0049 | 0.00016 | 0.0086 | 0.0012 | 0.0059 | 0.00067 |
| ~15,470 | 0.0025 | 0.00006 | 0.0048 | 0.0003 | 0.0028 | 0.00021 |

Holes on these shapes: 0.6% to 2.8% of rays flat, 0.3% to 1.0% curved (the rest are grazing rays at the silhouette).
Equal accuracy: curved at ~3,870 packets matches flat at ~15,470 on the torus and the bumpy sphere (4 times fewer);
on the sphere curved at ~1,930 matches flat at ~15,470 (8 times fewer). Below about 1,000 packets on the torus and
500 on the bumpy sphere there is no gain, and the torus at ~960 is worse: neighbours' normals differ by more than the
crease threshold, so only some packets get a curvature.

GPU time (timer step 0.066 ms; still scene total / with everything redone / resolve pass alone):

| Scene | Packets | Flat | Curved |
|---|---|---|---|
| bumpy | 3,867 | 0.33 / 0.46 / 0.26 ms, error 0.0113 | 0.39 / 0.52 / 0.33 ms, error 0.0024 |
| bumpy | 15,498 | 0.66 / 1.05 / 0.59 ms, error 0.0027 | 0.79 / 1.25 / 0.72 ms, error 0.00019 |
| torus | 3,851 | 0.33 / 0.46 / 0.26 ms, error 0.0192 | 0.39 / 0.52 / 0.33 ms, error 0.0045 |
| torus | 15,460 | 0.72 / 0.98 / 0.59 ms, error 0.0048 | 0.85 / 1.18 / 0.72 ms, error 0.00027 |

So curvature costs one to two timer steps (about 10% to 25% of the resolve pass) at equal packet count, and at equal
accuracy (curved at ~3,870 against flat at ~15,470) the frame costs 0.39 against 0.66 to 0.72 ms still and 0.52
against 0.98 to 1.05 ms with everything redone: about 1.7 to 2 times less. Correction to the CPU-model entry above:
the resolve pass does get cheaper with fewer packets (0.26 ms at ~3,870, 0.59 ms at ~15,470), because a pixel walks
its whole 16-pixel tile's list, not only the packets that overlap it.

Existing scenes, scored against their own source triangles (4,000 pixels; flat -> curved):

| Scene | Packets (fitted) | Holes % | Extra % | Surface RMS % | Still / redone ms |
|---|---|---|---|---|---|
| show | 36,452 (12,346) | 0.10 -> 0.40 | 0 -> 0.30 | 0.0938 -> 0.0989 | 0.66 / 1.38 -> 0.79 / 1.57 |
| knot | 15,488 (all) | 3.97 -> 2.78 | 0 -> 0 | 0.0382 -> 0.0362 | 0.46 / 1.05 -> 0.52 / 1.18 |
| c60 | 32,799 (19,421) | 2.32 -> 1.16 | 1.16 -> 1.93 | 0.160 -> 0.170 | 0.66 / 1.44 -> 0.79 / 1.64 |
| figure | 10,605 (8,370) | 1.36 -> 0.68 | 0 -> 0 | 0.0707 -> 0.0708 | 0.33 / 0.98 -> 0.33 / 1.05 |

No accuracy gain there, and 10% to 20% more time. These packets sit on the facets of a coarse mesh and the reference
is that mesh, so a curved packet is being scored against the flat facets it was sampled from; holes halve on three
scenes and rise on `show`. Curvature pays where the source is a smooth surface (analytic shapes, scans, dense meshes)
and the packet count can then be cut; it does nothing for a low-polygon model drawn at its own resolution.
Not done: a picture comparison, the f32 path, a curved seed disc, creased shapes, a dense scan (bunny / Armadillo),
`.rsi` files (curvature is refitted at load, so none needed), 1080p, more than one run. Prior work to cite when
written up, from memory and unchecked: differential points (Kalaiah and Varshney 2001), algebraic point set
surfaces (Guennebaud and Gross 2007).

## Slice-shaped cuts at inside corners in the tile engine, 2026-12-26 (orchestrator; owner's idea; `resonant/engine.html?wedge=1`; 1280 by 800; one run)

Idea (owner): a disc is drawn whole or not at all at some edges; let a disc store a slice (an arc from/to) so that
half discs and other slices can be drawn. What the engine had already: up to two straight cut planes per packet, and a
disc is kept only where it is inside both. That covers a straight edge and an outside corner. It cannot describe an
inside corner (the part to keep is wider than a half disc). Built: an "either cut" pair (keep what is inside one cut
or the other), chosen at build time for packets within reach of a corner where two edges share an end point and each
runs off on the outer side of the other, and only when no third edge crosses the disc. Stored in the existing eight
floats (length of the second plane vector 4 or 8 marks the pair), tested in the half-float resolve shader behind the
switch; with the switch off the shader text equals the committed one.

Test shapes with exact answers (`?scene=ctCross|ctFrame|ctBlock&target=N`): a cross and a window frame as open flat
plates (4 inside corners each, 8 and 4 outside corners) and a cross-shaped block 0.4 thick (creases). Score: 150,000
random pixels; reference by exact ray test (plates) or sphere tracing of the exact distance (block); a pixel the
engine draws where the shape is not is overhang, given as a percentage of the shape's own pixels (19,896 / 30,833 /
27,098). `eng.measureAccuracy` now also splits the counts by region (within two packet sizes of an inside corner, an
outside corner, an edge, or none).

| Shape | Packets | No cuts (`&clips=0`) | Today's cuts (both) | Either-cut pair |
|---|---|---|---|---|
| cross plate | 120 | 37.6% overhang | 0.035%, no holes | same pixels (36 packets carry a pair) |
| cross plate | 488 | 18.1% | 0.015%, no holes | same pixels (39) |
| cross plate | 1,959 | 9.4% | 0, no holes | same pixels (43) |
| cross plate | 7,739 | 5.0% | 0, no holes | same pixels (40) |
| window frame | 120 | 38.8% | 0.013%, no holes | same pixels (35) |
| window frame | 500 | 20.0% | 0.010%, no holes | same pixels (40) |
| window frame | 1,988 | 10.2% | 0.003%, no holes | same pixels (37) |
| window frame | 7,837 | 5.3% | 0, no holes | same pixels (42) |
| cross block | 230 | not run | 0.98% overhang, no holes, RMS 0.069% | same pixels (45) |
| cross block | 941 | not run | 0.44%, no holes, RMS 0.0041% | same pixels (74) |
| cross block | 1,857 | not run | 0.31%, no holes, RMS 0.0022% | same pixels (81) |
| cross block | 7,683 | not run | 0.11%, no holes, RMS 0.0008% | same pixels (64) |

Counts in every region were identical with and without the pair at all seven packet counts tried (60 to 8,000) on all
three shapes. Under-resolved rows (frame at 60 packets 2.4% overhang; block at 50 and 107 packets 30% and 8.5%) are
equally bad in both modes.

Reading: cutting discs is what removes the overhang (5% to 38% of the shape down to 0.03% or less on the plates), and
the engine's existing two cuts already do it, inside corners included. The pair changes nothing because a cut only
decides which disc may start the search at a pixel; about eight discs overlap every point, some of them lie on the
pixel's own side of the corner and pass both cuts, and the final position comes from the summed field, which is not
cut. So no hole is caused by today's rule at inside corners, on these shapes. What is left on the block (0.1% to 1%
of its pixels) sits at outside corners and straight crease edges, not at inside corners.
Existing scenes: `cube`, `show` and `arch64` contain no such corner (0 pairs), same times as before.
Consequence for Sponza: its remaining holes (1.4% to 4.6%) and overhang (4% to 7%) are not explained by the form of
the cut. Candidates, none measured: the Sponza page's own clip code, discs larger than the feature (three or more
edges across a disc), curved silhouettes (no edge to cut at), cut-out textures. The same shapes run through the
Sponza page's builder would tell.
Not done: thin features narrower than a disc, corners that are not right angles, the f32 path, an `.rsi` round trip
with the new flag codes (the writer and reader were changed for them), more than one run.

## Audit of the second agent's hand-offs 34, 35 and 37, 2026-12-26 (orchestrator; every harness re-run once; 1280 by 800 / 1080p)

Sponza as packets (`resonant/sponza.html`; default is now adaptive size and density + edge clips + depth-ordered tile
lists, 347,305 packets):

| | Mine | Second agent |
|---|---|---|
| Default, multi-bounce light | 2.10 / 2.69 to 2.75 ms | 2.03 / 2.62 |
| Default, direct light only | 1.57 / 2.23 ms | 1.64 / 2.16 |
| Same packets, tile lists not depth-ordered | 2.23 / 3.02 ms | 2.16 / 2.75 |
| Old default (210,000 packets, no fixes), `?baseline=1` | 1.77 / 2.56 ms | 1.64 / 2.43 |
| Triangles, direct light | 0.13 / 0.20 ms | 0.20 / 0.26 |
| Start-up build | 4.4 s | 3.4 s warm (was about 20 s) |

- Depth-ordered lists with early exit: every score identical to the unordered path on five views; packets tested per
  pixel 156 to 220 -> 48 to 118; resolve 10% to 27% less. Confirmed.
- Three-round interleaved A/B (`?ab=1`): temporal occlusion culling 2.10 / 2.69 against 2.10 / 2.69 (no measurable
  gain on my run; the second agent reports one timer step); compact seed record 2.16 / 2.95 and two-pass solve then
  shade 2.23 / 3.02 (both slower); plain weighted average 2.10 / 2.75 (no faster). 8 by 8 tiles and a rasterised
  occlusion pre-pass are also net losses (previous run).
- Overhang split by surface (`compare().overhangDiag`; packet and triangle on the same surface or not):
  courtyard 5.16% = 1.44 same + 3.63 other; colonnade 7.05 = 4.86 + 2.20; banners 3.96 = 1.13 + 2.84; gallery 4.11 =
  1.87 + 2.25; banners from behind 14.88 = 9.51 + 5.36. So 31% to 72% of the remaining overhang is a disc running past
  an edge onto another surface, and the rest is offset on the same surface. The earlier "under 20 cm" split
  over-counted the second kind.
- Wave phase against a plain weighted average on Sponza (`?mls=1`, same packets, same time): the phase gives fewer
  holes on all five views (1.70 against 2.90%, 4.56 / 5.93, 1.41 / 2.00, 1.70 / 5.45, 3.79 / 5.76) and lower depth
  error (9.3 to 10.8 mm against 10.1 to 12.2 mm); the plain average gives less overhang on all five (4.83 against
  5.17%, 4.74 / 7.06, 3.82 / 3.98, 3.67 / 4.11, 12.14 / 14.89); agreement with the triangle view is higher for the
  phase on three views and lower on two. First measurement of the two rules on a scene with creases; one scene, one
  run, the second agent's own implementation of the plain average. Not "wave packets beat it on all five".
- Curvature on Sponza (`?curved=1`, the second agent's port; it reports 18,734 packets, 5.4%, get a curvature):
  agreement up on all five views (92.15 -> 92.19, 88.38 -> 89.16, 94.61 -> 94.73, 94.18 -> 94.68, 81.32 -> 82.57),
  overhang down on all five (for example gallery 4.11 -> 3.38%), depth error down; holes up on four of five
  (1.70 -> 1.77, 1.41 -> 1.54, 1.70 -> 1.94, 3.79 -> 3.87; colonnade 4.56 -> 4.20). Cost on my run 2.43 / 3.15 ms
  against 2.10 / 2.75, because it runs on the slower two-pass path.
- Anisotropic packets (`?aniso=1`): 237,007 packets (32% fewer); 2.62 against 2.75 ms at 1080p and 1.51 against 1.57
  direct at 1280 by 800; agreement lower on four of five views by 0.7 to 2.1 points, higher on one by 1.0.

Hill Valley as support maps (`wild/scene.html`, new 128 by 128 light-space tiles with oriented boxes; A/B against the
committed page in the same session):

| | Before | After |
|---|---|---|
| Convex patches (41,074 parts): no shadows / hard / soft | 0.82 / 4.73 / 5.55 ms | 0.80 / 0.84 / 1.13 ms |
| Sealed solids (10,096 parts): no shadows / hard / soft | 0.16 / 1.05 / 1.28 ms | 0.23 / 0.33 / 0.56 ms |
| Triangles: without / with shadow map | 0.05 to 0.08 / 0.10 ms | 0.10 / 0.10 to 0.18 ms |

The picture is unchanged: luminance at 320 by 200 is identical at every sample for no shadows, hard and soft, and the
depth comparison with the triangles is identical. Shadow references per tile fell from 1,469,007 to 246,356. The
"after" sealed row and its triangle figures were taken while another job was running and read high; the patch rows
are clean. So shadows on the town now cost support maps 0.03 to 0.33 ms where they cost 0.9 to 4.7 ms.

Ball scene (`wild/balls.html`, fitted grid height and coarse occupancy mask; A/B against the committed page):
262,144 bodies 49.3 -> 36.9 ms (reflections 16.6 -> 6.4 ms); 16,384 bodies, the size the page opens at,
13.6 -> 17.8 ms (glowing-body light 5.05 -> 8.26 ms, reflections 5.44 -> 6.69 ms); accuracy 0.0235, unchanged.
Because the default got 31% slower, these two files are NOT committed; returned to the second agent.

RSI5 decoder (`thread/rsi5_wasm.rs`, rebuilt by the orchestrator byte-identical, 191,641 bytes, now with WebAssembly
SIMD): file sizes unchanged; 12,000 points decode in 22 to 49 ms (was 49 to 70), 48,000 in 196 to 209 ms; second
version 71 to 76 ms, its fast mode 38 to 40 ms. Timings taken while the browser was busy. The decoder now needs a
runtime with WebAssembly SIMD. The owner reopened decode speed for this pass.

## Ball scene fix and equal-work comparison, 2026-12-26 (second agent's hand-off 38; A/B against the committed page by the orchestrator, one session, 1280 by 800, medians of 40 frames)

| 1,024 lights | Committed before | Hand-off 38 |
|---|---|---|
| 16,384 bodies, total | 13.57 to 13.70 ms | 11.60 to 11.67 ms (17.0 at 1080p) |
|   emitted light / reflections | 4.98 to 5.05 / 5.31 to 5.44 ms | 4.13 / 4.26 to 4.33 ms |
| 262,144 bodies, total | 48.3 ms | 35.6 ms |
|   reflections | 16.58 ms | 6.10 ms |
| Accuracy at 16,384 (RGB RMS against 64 rays) | 0.0235 | 0.0237 |

600 frames at 16,384 bodies: no NaN, nothing out of bounds, no GPU errors. The regression reported in the
hand-off 37 audit (17.8 ms at 16,384) is gone. Committed.

Equal work. `benchOne` also times `plainTriMs`: the same bodies as instanced 320-triangle spheres (per-vertex
blend for morphing bodies), one 1,024 by 1,024 shadow map with 9 taps, direct light; no level of detail, no
culling, no other lighting. Against the support-map direct pass (soft sun shadow):

| Bodies | Support maps, direct | Triangles, direct | Total (everything + physics) | Physics |
|---:|---:|---:|---:|---:|
| 4,096 | 0.72 ms | 0.20 ms | 10.2 ms | 1.3 ms |
| 16,384 | 1.25 | 0.46 | 11.6 | 1.9 |
| 65,536 | 2.29 | 1.84 | 19.5 | 5.0 |
| 131,072 | 3.21 | 3.67 | 24.4 | 11.5 |
| 262,144 | 4.39 | 7.41 | 35.6 | 18.0 |

So at equal work triangles are 2.7 to 3.7 times faster at small counts, the two cross near 100,000 bodies,
and support maps are 1.7 times faster at 262,144. The triangle side is unoptimised at scale (84 million
triangles at 262,144, no level of detail). The other 7 to 13 ms of lighting has no triangle counterpart yet.

Sponza at equal work: packets with direct light only 1.57 / 2.23 ms against triangles 0.13 / 0.20 ms, about
12 times. The "14 to 16 times" quoted on 2026-12-26 divided packets with multi-bounce light by triangles
without it; the README now gives both. With bounced light on both sides the nearest figure is the hybrid
(triangles + packet light) at 0.52 ms against packets alone at 2.10 ms.

Owner's point, accepted: totals for the full lighting must be compared with a triangle renderer doing the
same jobs. The second agent is building those baselines. Conditions set for them (in `.comms/to-neon.md`): the
conventional method for each job, not only the slowest correct one; the same accuracy score against the same
reference; physics counted on both sides; no hardware ray tracing exists in WebGPU, and that must be said.

## Sponza at equal features, 2026-12-26 (second agent's hand-off 39; `resonant/sponza.html?triParity=1` re-run once by the orchestrator, medians of three interleaved rounds of 30 frames; timer step 0.066 ms)

Every stack but row 0: 2,048^2 sun shadow, three moving shadowed lanterns, multi-bounce diffuse light redone each frame.

| Stack | Courtyard 800p / 1080p | Colonnade 800p / 1080p | Bounce step | Second agent's figure (courtyard) |
|---|---:|---:|---:|---:|
| 0 Triangles, direct only | 0.131 / 0.197 | 0.131 / 0.131 | 0 | 0.197 / 0.197 |
| 1a Triangles + BVH GI, 235k rays + 6 x 512^2 dual-paraboloid lantern maps | 1.311 / 1.507 | 1.180 / 1.311 | 0.786 | 1.245 / 1.442 |
| 1b same, 470k rays | 1.966 / 2.163 | 1.901 / 1.966 | 1.442 | 1.901 / 2.097 |
| 2 Triangles + BVH GI 235k + BVH any-hit lantern shadows per pixel | 4.850 / 7.340 | 2.949 / 4.129 | 0.786 | 4.719 / 7.209 |
| 3 Triangles + packet surfel GI and lantern shadows | 0.786 / 1.180 | 0.590 / 0.721 | 0.197 | 0.721 / 1.114 |
| 4 Packets alone | 2.097 / 2.687 | 1.704 / 2.097 | 0.524 | 2.032 / 2.621 |

Reproduced within one timer step. BVH: 158,253 nodes, 21.85 MB, built in 489 ms on this run. No console or GPU errors.

Ratios: packets / 1a = 1.44 to 1.78; packets / 1b = 0.90 to 1.24; 1a / hybrid = 1.28 to 2.0; 1b / hybrid = 1.83 to 3.2;
bounce step 0.197 against 0.786 (4.0 times) and 1.442 (7.3 times), each within about one timer step of error on the small figure.

Read from the code: the triangle GI uses the same 7,340 surfels and the same 32 x 16 x 24 ambient-cube grid as ours, with rays
through a binned-SAH BVH2 (stack traversal, near child first, Moller-Trumbore) over all 262,267 triangles; hit shading uses
a per-triangle albedo, the sun shadow map, unshadowed lanterns and the previous frame's probe grid for further bounces.
1a and 1b have the same features; 1b runs the bounce pass twice. Ours runs a direct pass and two bounce passes of 32 rays a surfel.

Picture check (orchestrator; lanterns frozen, canvas 777 x 949 down-sampled to 320 x 200, display RGB 0..1):

| Pair | Courtyard RMS (pixels off by > 0.1) | Colonnade |
|---|---:|---:|
| Same view twice (noise): 1a / hybrid / packets | 0.004 / 0.005 / 0.006 | 0.002 / 0.008 / 0.005 |
| 1a against 2 (lantern shadow method only) | 0.037 (2.8%) | 0.015 (1.1%) |
| 1a against hybrid (bounce and lantern method only) | 0.095 (15.4%), mean 0.305 against 0.280 | 0.066 (9.2%), mean 0.295 against 0.337 |
| 1a against packets alone | 0.163 (43%), mean 0.305 against 0.237 | 0.109 (22%), mean 0.295 against 0.301 |

So the stacks do not draw the same picture; no path-traced reference exists to say which lighting is closer.

Limits: one machine, one run each by two parties; software BVH only (WebGPU has no hardware ray tracing); the triangle GI
traces the full mesh, not a simplified proxy; it is our surfel design with triangle rays, not DDGI or a production method;
row 2 is not a method an engine would choose. Claim allowed: "with the same dynamic lighting on both sides, in WebGPU,
packets alone cost 0.9 to 1.8 times a triangle renderer with software-traced bounce light; triangle visibility with
packet-carried bounce light is the fastest stack measured". Not allowed: equal picture quality, or anything about native engines.

## Path-traced reference, fairer triangle baselines, ball scene parity, destructible Sponza, 2026-12-26 (second agent's hand-offs 40 and 41; every harness re-run once by the orchestrator, who also ran three temporary variants; 1280 by 800 unless stated; timer step 0.066 ms)

All of the second agent's figures reproduce (accuracy to four decimals, times within one or two timer steps). Default paths unchanged:
`wild/balls.html` 16,384 bodies 11.67 ms twice, parity module not loaded; `sponza.html` packets alone 2.10 / 2.75 ms. No GPU or console errors.

### Sponza bounce light against a path-traced reference
Reference: 512 rays, 4 bounces from each of 7,340 surfels through the 262k-triangle BVH, exact sun and lantern shadows at every hit,
plain albedo (no boost), split-half noise 0.005. Reference picture: that irradiance through the same probe grid onto the triangles
with ray-traced lantern shadows, 320 x 200.

| Bounce light | Bounce step ms | Surfel RMS | Pearson r | Mean ratio | p95 | Picture RMS courtyard / colonnade |
|---|---:|---:|---:|---:|---:|---:|
| 1a triangle BVH, as handed off | 0.85 | 0.1133 | 0.945 | 1.369 | 0.253 | 0.104 / 0.061 |
| 1c 16,174-triangle proxy, as handed off | 0.52 to 0.59 | 0.1218 | 0.937 | 1.393 | 0.254 | 0.110 / 0.067 |
| 1a with the 1.42 boost removed only (variant) | 0.85 | 0.1026 | 0.953 | 1.324 | 0.253 | 0.095 / 0.053 |
| 1a with lanterns shadowed at bounce hits and no boost (variant) | 1.57 to 1.64 | 0.0509 | 0.984 | 1.046 | 0.046 | 0.030 / 0.015 |
| 1c the same on the proxy (variant) | 1.25 | 0.0566 | 0.981 | 1.063 | 0.060 | 0.032 / 0.016 |
| row 2 with that GI and ray-traced lantern shadows (variant) | 1.57 | 0.0509 | 0.984 | 1.046 | 0.046 | 0.005 / 0.004 |
| packet surfel GI (hybrid picture) | 0.20 | 0.1370 | 0.886 | 1.182 | 0.191 | 0.082 / 0.039 |
| packet surfel GI with the boost removed (variant) | 0.20 | 0.1375 | 0.883 | 1.158 | 0.198 | 0.084 / 0.040 |
| packets alone (same GI, packet geometry) | 0.52 | 0.1370 | 0.886 | 1.182 | 0.191 | 0.145 / 0.100 |

Totals of the corrected variant (courtyard 800p / 1080p; colonnade): 1a 2.10 / 2.29; 2.03 / 2.16. 1c 1.77 / 1.97; 1.64 / 1.77.
1b 3.47 / 3.80; 3.54 / 3.54. Hybrid 0.79 / 1.18; 0.59 / 0.72. Packets 2.10 / 2.75; 1.70 / 2.10.
Ratios: packets / 1a 0.84 to 1.20; packets / 1c 1.04 to 1.40; 1a / hybrid 1.9 to 3.4; 1c / hybrid 1.7 to 2.8.

Findings: (1) the hand-off's statement that packet light beats the BVH light on picture error holds only against a BVH light that
leaves lanterns unshadowed at bounce hits; with that corrected the triangle light is 2.7 times closer to the reference at the
surfels and 2.6 to 2.7 times closer in the picture, for about twice the bounce cost. (2) The 1.42 boost is not the cause on either
side. (3) The double-gamma fix did not close the gap between 1a and the hybrid: their picture difference is 0.145 / 0.073 after the
fix (0.095 / 0.066 before, measured differently), and 0.083 / 0.040 against the corrected variant. (4) The reference shares one
colour per triangle, the surfels and the probe grid with the triangle rows, so it favours them by an unknown amount; it is not a
per-pixel path-traced picture. Not tried: shadowing lanterns at bounce hits from the existing dual-paraboloid maps, which should
cost far less than rays.

### Ball scene against a full triangle baseline (`wild/balls.html?triParity=1`, 1,024 lights, 3 rounds x 20 frames)
Triangle side: frustum culling, three levels of detail (320 / 80 / 20 triangles at 14 and 5.5 pixels), per-frame vertex blend for
morphing bodies, two-level BVH (static BLAS per shape, Morton LBVH TLAS rebuilt each frame, validity checked), analytic spheres
in TLAS leaves, 2,048^2 soft shadow map, same emitter grid, bounce and reflections.

| Bodies | Direct SM / tri LOD / tri raw | TLAS + morph | All lighting no physics SM / tri | With physics SM / tri | Tri / SM | VRAM SM / tri MB |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0.72 / 0.20 / 0.20 | 0.20 | 9.44 / 9.50 | 10.36 / 10.16 | 1.01 | 127 / 145 |
| 16,384 | 1.25 / 0.33 / 0.46 | 0.20 | 10.55 / 11.01 | 12.45 / 12.78 | 1.04 | 134 / 157 |
| 65,536 | 2.29 / 0.72 / 1.84 | 0.26 | 13.11 / 11.47 | 17.04 / 15.60 | 0.88 | 191 / 237 |
| 131,072 | 3.08 / 1.18 / 3.67 | 0.39 | 14.35 / 11.67 | 21.96 / 19.14 | 0.81 | 315 / 391 |
| 262,144 | 4.59 / 1.90 / 7.54 | 0.66 | 17.70 / 13.89 | 32.51 / 28.77 | 0.79 | 563 / 699 |

Accuracy at 16,384 against the 64-ray reference (noise 0.0084): support maps 0.0237 (matte 0.034, mirror 0.029), triangles 0.0475
(matte 0.060, mirror 0.086, emitter 0.049; 0.0408 on pixels where both show the same body), silhouette mismatch 1.1%.
All-convex mix, no spheres (orchestrator's variant, 2 rounds): no physics SM / tri 14.55 / 14.03 at 16,384, 17.24 / 13.17 at 65,536,
21.10 / 14.42 at 262,144; accuracy 0.0266 against 0.0505.
This replaces the 2026-12-26 "equal work" table: the crossover near 100,000 bodies came from triangles without level of detail.
Not read line by line: `wild/balls-tri-parity.js` is 2,951 lines; checked by its outputs, the TLAS validity flags and the picture
score only. Not tried: a finer top level of detail, hardware instancing limits, a native engine.

### Destructible Sponza (`resonant/sponza-destruct.html?bench=1`; 4 breach spheres, 6 moving parts of 288 triangles in all, 353,145 packets, 4,206 surfels)
| Stack | Courtyard 800p / 1080p | Colonnade |
|---|---:|---:|
| Packets alone | 1.84 / 2.43 | 1.57 / 1.97 |
| Triangles + packet surfel light | 1.18 / 1.77 | 0.92 / 1.38 |
| Triangles + LBVH over 262,555 triangles rebuilt each frame | 3.80 / 4.19 | 3.67 / 3.93 |
| Triangles + LBVH over the 16,462-triangle proxy rebuilt each frame | 2.75 / 3.21 | 2.62 / 2.95 |

Reproduces. Not a fair comparison: breaches are cut per ray hit (`isPointBreached` in the trace), which a fixed SAH tree handles
unchanged, and only 288 triangles move, which a two-level tree handles with a tiny rebuild. The full rebuild with a lower-quality
tree is what raises the triangle bounce step to 1.6 to 2.4 ms. No accuracy score on this page. Showcase only.

## Cones in place of rays on support maps, 2026-12-26 (second agent's hand-off 42, `wild/cone-gloss.html?bench=1`; re-run once by the orchestrator; 1280 by 800, 3 rounds x 30 frames, reference 256 rays on a stride-4 grid, noise 0.009 to 0.011)

| 4,096 bodies | Reflection ms | AO ms | Reflection RMSE (r) | AO RMSE |
|---|---:|---:|---:|---:|
| 1 cone + 6 AO cones | 29.56 | 3.80 | 0.0466 (0.968) | 0.0496 |
| 1 ray | 1.84 | 1.31 | 0.1492 (0.714) | 0.302 (second agent) |
| 1 ray + a-trous denoise (0.52 ms) | 1.84 | 1.31 | 0.0557 (0.949) | 0.0454 (second agent) |
| 4 rays | 6.95 | 4.92 | 0.0831 | |
| 16 rays | 27.20 | 19.40 | 0.0441 (0.974) | |
| 64 rays | 176.9 | 147.6 | 0.0213 | |

16,384 bodies: cones 53.15 / 5.24 ms, RMSE 0.0538 / 0.0476; 1 ray + denoise 2.43 / 1.31 (+0.52) ms, 0.0637 / 0.0660 (second agent);
16 rays 36.64 / 19.92 ms, 0.0536.
Equal error: reflection cone = 14.2 rays (4,096) and 15.9 rays (16,384), speed-up 0.81 and 0.68 (slower); AO cones = 12.9 and 12.7 rays,
speed-up 4.1 and 3.0 against raw rays. Against the denoised single ray the AO cones are 2 to 2.8 times slower with error 9% higher at
4,096 and 28% lower at 16,384. All error figures identical to the hand-off; times within one timer step except the 64-ray rows (177 and
213 ms here against 110 and 148 handed off), which do not enter any conclusion. Verdict: negative for reflections; for ambient occlusion a
gain only against undenoised rays. Committed as a recorded experiment.

## Packet matter through four states, against marching cubes, 2026-12-26 (second agent's hand-off 43, `resonant/matter-gi.html?bench=1`; re-run once by the orchestrator, who also ran one temporary variant; 3 interleaved rounds, medians, timer step 0.066 ms)

65,536 simulated particles go through solid, 24 rigid shards, liquid and mist inside a lit box, with bounced light from 6,144 surfels (32 rays each) and a 32 by 16 by 32 probe grid. Packets are drawn straight from the particles. The baseline rebuilds a marching-cubes mesh from the same particles every frame (64x48x64 or 96x64x96 cells), rebuilds a ray tree over it and traces the bounce rays through the tree.

### As handed off (total GPU ms, 1280 by 800 / 1080p)

| State | Packets, surfel light | Marching cubes 64 + ray tree | Marching cubes 96 + ray tree |
|---|---|---|---|
| Solid | 0.655 / 0.721 | 1.835 / 1.966 (bounce step 1.51) | 1.835 / 1.901 (1.38) |
| Liquid | 1.573 / 2.032 (simulation 0.39, bounce step 0.26, drawing 0.85 / 1.38) | 2.949 / 2.949 (2.29) | 2.687 / 2.818 (1.90) |

Packets and solid rows equal the second agent's; the liquid marching-cubes rows came out 5% to 12% higher here (2.62 / 2.69 and 2.49 / 2.62 reported). Memory 41.3 / 49.5 / 84.6 MB.

### Orchestrator's variant: the same bounced light on both sides

The two columns above use different bounce-light methods: packets trace the surfel grid, marching cubes traces a triangle tree. The surfels come from the particles, not from the mesh, so a mesh can use the same surfel light and needs no ray tree. With that change (two lines, temporary copy, deleted):

| State | Packets | Marching cubes 64, surfel light | Marching cubes 96, surfel light |
|---|---|---|---|
| Solid | 0.655 / 0.721 | 0.524 / 0.590 | 0.590 / 0.655 |
| Liquid | 1.573 / 2.032 | 0.786 / 0.852 | 0.852 / 0.983 |

So with equal lighting marching cubes costs 0.8 to 0.9 times the packets on the solid (one or two timer steps, call it level) and 0.42 to 0.54 times on the liquid, that is 1.8 to 2.4 times faster. The speed-up in the hand-off (2.6 to 2.8 times on the solid, 1.3 to 1.7 on the liquid) comes from the choice of lighting method, not from the representation: drawing the packets costs 0.85 to 1.38 ms where rasterising the mesh costs 0.07 to 0.2. The picture of the variant was looked at once and is plausible; lighting accuracy is not scored for either method on this page.

### Surface accuracy at 320 by 200 (solid: exact distance function, 9,535 pixels; liquid: the exact blob field of the particles, about 26,700 pixels; liquid figures vary a little from run to run, second run in brackets)

| | Outline overlap | Overhang | Holes | Depth RMS (m) | Normal error |
|---|---|---|---|---|---|
| Solid, packets | 0.868 | 14.7% | 0.43% | 0.042 | 6.8 deg |
| Solid, marching cubes 64 | 0.820 | 20.4% | 1.26% | 0.105 | 17.7 deg |
| Solid, marching cubes 96 | 0.845 | 17.5% | 0.74% | 0.093 | 15.9 deg |
| Liquid, packets | 0.798 (0.805) | 25.1% (23.9%) | 0.21% | 0.596 (0.566) | 41.7 deg |
| Liquid, marching cubes 64 | 0.864 (0.877) | 0.39% | 13.3% (11.9%) | 0.277 (0.265) | 26.3 deg |
| Liquid, marching cubes 96 | 0.935 (0.938) | 0.27% | 6.3% (5.9%) | 0.184 (0.185) | 16.6 deg |

Reading: on the liquid, the case marching cubes is made for, the mesh is the more accurate on every measure but holes, and faster once the lighting is equal. On the solid the packets are more accurate, but they are placed on the exact surface with exact normals while the mesh is rebuilt from a particle cloud; a triangle renderer would draw a solid from its mesh, so this row says little. What stands: one buffer of packets passes through four states with one renderer, mist included, with no remeshing step. A demonstration, not a speed or accuracy result. Not checked: the shard and mist states beyond one picture each, stability over time, the 1080p accuracy.

### Curved anisotropic packets (`resonant/curved-aniso.html?bench=1`), provisional

No hand-off was written for this page and its two files changed at 17:45 while the audit ran (the first load failed on a shader that compiled a minute later), so it is not committed and the figures below are one run of whatever version was on disk. Exact analytic scene (rotunda and torus knot), exact reference, 1280 by 800, GPU ms at 1280 by 800 / 1080p.

| Overview | Count | Memory | Outline mismatch | Depth RMS | Normal mean | RGB RMSE | ms |
|---|---|---|---|---|---|---|---|
| Curved anisotropic packets | 34,068 | 8.2 MB | 0.31% | 1.46 mm | 0.44 deg | 0.017 | 1.64 / 2.75 |
| Curved anisotropic packets | 15,244 | 3.7 MB | 1.10% | 3.70 mm | 0.84 deg | 0.031 | 1.64 / 3.02 |
| Flat round packets | 31,959 | 7.7 MB | 4.58% | 8.03 mm | 1.97 deg | 0.055 | 1.18 / 2.10 |
| Flat round packets | 152,464 | 36.6 MB | 0.95% | 3.01 mm | 0.39 deg | 0.024 | 1.44 / 2.10 |
| Triangles | 49,971 | 1.8 MB | 0.19% | 5.02 mm | 0.44 deg | 0.015 | 0.07 / 0.07 |
| Triangles | 250,554 | 9.1 MB | 0.04% | 1.26 mm | 0.10 deg | 0.009 | 0.07 / 0.13 |
| Triangles | 1,007,417 | 36.4 MB | 0.02% | 0.43 mm | 0.03 deg | 0.008 | 0.13 / 0.20 |

Close-up of the knot, same order: outline mismatch 1.95 / 5.75 / 16.4 / 4.81 / 0.64 / 0.11 / 0.06 %; depth RMS 0.49 / 1.35 / 9.79 / 0.87 / 4.44 / 0.97 / 0.25 mm; RGB RMSE 0.029 / 0.049 / 0.103 / 0.047 / 0.020 / 0.008 / 0.006; ms at 1280 by 800 3.47 / 3.54 / 2.23 / 2.23 / 0.07 / 0.13 / 0.13.

Reading, provisional: curved anisotropic packets match or pass 4.5 times as many flat ones on outline, depth and colour (not on normals), in line with the earlier engine result, but cost 1.1 to 1.6 times the GPU time of the larger flat set, unlike the engine result. Against triangles at about equal memory (250,554 triangles, 9.1 MB against 8.2 MB) the triangles are better on every measure and 12 to 27 times faster; 50,000 triangles at a quarter of the memory are level on outline, normals and colour and three to nine times worse on depth.

## Audit of hand-offs 44 to 48, 2026-12-26 (second agent's pages; every harness re-run once by the orchestrator, plus three temporary variants, all deleted)

All figures: one run, GPU timestamp queries, timer step 0.066 ms, times at 1280 by 800 / 1920 by 1080 unless said. Every handed-off table reproduces within one or two timer steps; accuracy figures are identical. The corrections below are to what the tables are taken to show.

### 44, curved anisotropic packets (`resonant/curved-aniso.html`)

The provisional table above stands: the files have not changed since that run and it equals the hand-off table. Reading unchanged: about 4.5 times fewer packets than flat ones for similar error, at more GPU time than the dense flat set; triangles at equal memory are better on every measure and 12 to 53 times faster. A result inside the packet method, not against triangles.

### 46, bounced light on Sponza, second version (`resonant/sponza-gi-v2.html?bench=1&hideui=1`)

The light is now traced through a 128 by 64 by 96 grid of 232,945 small oriented surface elements with a coarse skip mask, relit every frame, lanterns shadowed from the shadow maps. The grid is built on the CPU from the triangle mesh in 0.24 s; it is not made of packets, and it is static. Surfel RMS is against a path-traced reference with textures (512 rays, 4 bounces, noise 0.005) at 7,340 points; "GI picture" is the 320 by 200 picture error with direct shadows held equal, courtyard / colonnade. Temporal blending 0.14 on every row, scored after 32 steps with the lights still.

| Stack | Rays a point | Bounce step, ms | Courtyard, ms | Colonnade, ms | Surfel RMS (r) | GI picture RMS | Memory |
|---|---|---|---|---|---|---|---|
| Triangle rays, full tree, ray-traced lantern shadows | 32 | 1.70 | 2.23 / 2.49 | 2.16 / 2.23 | 0.019 (0.998) | 0.008 / 0.012 | 70.9 MB |
| Triangle rays, full tree, lantern shadow maps | 32 | 0.85 to 0.92 | 1.44 / 1.64 | 1.31 / 1.44 | 0.025 (0.996) | 0.010 / 0.013 | 70.9 MB |
| Triangle rays, 16,174-triangle proxy, shadow maps | 32 | 0.59 | 1.11 / 1.38 | 1.05 / 1.18 | 0.040 (0.991) | 0.018 / 0.017 | 51.4 MB |
| First version (packet surfels, coarse grid) | 32 | 0.20 | 0.79 / 1.18 | 0.59 / 0.72 | 0.137 (0.887) | 0.104 / 0.046 | 48.2 MB |
| Second version as handed off | 16 | 0.20 | 0.72 / 0.98 | 0.59 / 0.72 | 0.044 (0.988) | 0.020 / 0.015 | 62.1 MB |
| Second version, 32 rays (orchestrator's variant) | 32 | 0.20 to 0.26 | 0.79 / 0.98 | 0.66 / 0.79 | 0.043 (0.989) | 0.019 / 0.016 | 62.1 MB |
| Second version, 32 rays twice | 64 | 0.46 | 0.98 / 1.25 | 0.92 / 0.98 | 0.043 (0.989) | 0.019 / 0.015 | 62.1 MB |

Correction: the handed-off row traces 16 rays a point where the triangle rows trace 32. At 32 rays the frame costs 1.4 to 1.6 times less than the proxy-tree stack and 1.7 to 2.0 times less than the full-tree stack with shadow maps (hand-off: 1.4 to 1.7 and 1.7 to 2.1), and the bounce step alone 2.3 to 3 and 3.2 to 4.7 times less (hand-off: 2.7 to 4 and 4 to 6; three or four timer steps, so coarse). Accuracy does not depend on the ray count here because of the temporal blending. So: lighting error falls from 0.137 to 0.044, level with the proxy-tree triangle light (0.040) and about 1.8 to 2.3 times the full-tree triangle light (0.019 to 0.025), at the lowest frame time of the seven stacks. This closes most of the gap recorded after hand-off 41. Not shown: moving or changing geometry (the grid is built once), any scene but Sponza, a hardware ray-tracing baseline. Grids of surface elements for bounced light exist in shipping engines (said from memory; no search made).

### 45, sub-pixel geometry (`resonant/subpixel-wall.html?bench=1`)

A four-level tree of packets with widened roughness and partial coverage at the coarse levels, against the same alpine scene as 1, 4 and 12 million triangles. Error at 640 by 400 against 16 times supersampling; "frame change" is the RMS change between frames over ten camera steps of 0.15 pixel, to be read against the reference's own change.

| 12 million triangles | Drawn | ms | RGB RMSE | Frame change (reference 0.0202) |
|---|---|---|---|---|
| Packet tree | 185,952 | 0.98 / 1.51 | 0.041 | 0.0168 |
| All triangles | 11,961,600 | 1.57 / 1.64 | 0.033 | 0.0713 |
| All triangles, 4x MSAA | 11,961,600 | 2.82 / 3.02 | 0.019 | 0.0410 |
| Triangle LOD | 593,570 | 0.20 / 0.26 | 0.048 | 0.0544 |
| Triangle LOD, 4x MSAA | 593,570 | 0.26 / 0.33 | 0.038 | 0.0291 |

At 1 and 4 million the order is the same (packet tree 0.39 / 0.59 and 0.52 / 0.92 ms; triangle LOD with MSAA 0.07 / 0.13 and 0.13 / 0.20 ms; RGB RMSE 0.014 and 0.025 against 0.013 and 0.023).

Corrections. (1) "Zero excess shimmer" is a clamp: the page reports max(0, frame change minus the reference's). The packet picture changes 15% to 20% less than the reference does, that is, it is smoother than the truth; a picture that never changed would also score zero. What the numbers support: the packet tree's frame change is the closest to the reference (0.80 to 0.85 times it; triangle LOD with MSAA 1.4 to 1.5 times, all triangles with MSAA 2 times). A per-pixel comparison of the change is not made. (2) Triangles with levels of detail and MSAA are 3.8 to 5.6 times faster and slightly more accurate on the still picture. The packet tree is 1.6 to 2.9 times faster than drawing all 12 million triangles. (3) Checked and not confirmed: the orchestrator suspected the triangle shimmer came from glossy coarse cards, and re-ran with the coarse triangle levels fully rough (temporary variant). Excess change went from 0.0080 / 0.0074 / 0.0090 to 0.0080 / 0.0068 / 0.0081, so it is coverage aliasing, not highlights. Not tested: temporal antialiasing on the triangle side, which is the usual cure; alpha-to-coverage cards.

### 47, translucent and fuzzy matter (`resonant/fuzzy-matter.html?bench=1&hideui=1`)

72,138 packets (10,138 opaque, 35,000 moss fibres, 15,000 spray, 12,000 mist), up to 113 layers a pixel; reference is 32-layer depth peeling at 4 times supersampling, 640 by 400. The triangle side draws each packet as a two-triangle card with the same falloff.

| Method | Overview: RGB RMSE, 10+ layers, ms | Dense canopy: RGB RMSE, 10+ layers, ms | Memory at 1080p |
|---|---|---|---|
| Packets, tile lists | 0.0101, 0.0088, 1.11 / 1.51 | 0.0081, 0.0065, 1.51 / 2.26 | 66.8 MB |
| Cards, alpha test + unsorted blend | 0.0431, 0.0549, 0.26 / 0.39 | 0.0647, 0.0735, 0.39 / 0.66 | 46.5 MB |
| Cards, weighted blended | 0.0245, 0.0459, 0.33 / 0.46 | 0.0388, 0.0495, 0.46 / 0.79 | 82.0 MB |
| Cards, 8-layer peeling | 0.0232, 0.0485, 1.25 / 1.83 | 0.0447, 0.0639, 1.83 / 3.02 | 109.7 MB |
| Cards, 16-layer peeling | 0.0099, 0.0116, 2.23 / 3.28 | 0.0099, 0.0118, 3.34 / 5.64 | 109.7 MB |
| Cards sorted back to front, plain blending (orchestrator's variant) | 0.0093, 0.0088, 0.33 / 0.46 | 0.0069, 0.0053, 0.46 / 0.79 | 46.5 MB |

Correction, and it changes the headline. The page has no sorted alpha blending, which is what a triangle renderer normally uses for cards like these. With the 62,000 translucent cards sorted back to front for the camera and drawn in one blended pass (temporary variant; all else unchanged), the triangle side is more accurate than the packets on every measure (also frame change: 0.0030 / 0.0013 against 0.0032 / 0.0016) and 2.9 to 3.4 times cheaper to draw. The sort is not in that time: it took 20 to 36 ms on the CPU in JavaScript with a comparison sort; a GPU sort of 62,000 keys was not built or timed, so the full cost of that row is unknown, though the packets' own depth ordering is inside their 1.1 to 2.3 ms. So the hand-off's "beats exact triangle transparency on speed, memory and accuracy" holds only against depth peeling. Allowed: packets resolve up to 113 layers in order inside one pass at 1.1 to 2.3 ms, more accurately than weighted blended transparency and 8-layer peeling. Not allowed: more accurate or faster than triangle transparency.

### 48, unique morphing bodies (`wild/unique-morph.html?bench=1&hideui=1`)

Every body has its own eight-parameter convex shape that changes each frame; no spheres, no shared mesh. Physics (support-map GJK and EPA on the GPU) is the same on every row. Reference: the support function itself, ray traced. 65,536 bodies, overview camera:

| Row | Physics, ms | Tessellate + draw, ms | Total, ms | Depth RMS | Normal mean | RGB RMSE |
|---|---|---|---|---|---|---|
| Support maps | 3.34 | 2.95 | 6.29 / 6.95 | 0.57 mm | 0.25 deg | 0.020 |
| Triangles, 80 to 1,280 by size (99.9% at 80) | 3.34 | 1.57 | 4.78 / 4.78 | 30.1 mm | 7.7 deg | 0.042 |
| Triangles, 320 each | 3.34 | 2.29 | 5.37 / 5.37 | 10.8 mm | 3.1 deg | 0.028 |
| Triangles, 1,280 each | 3.34 | 9.44 | 11.73 / 11.73 | 4.3 mm | 0.94 deg | 0.023 |

Close-up at 65,536: support maps 5.70 / 6.29 ms; triangles by size 4.78 / 5.24; 320 each 4.59 / 4.72; 1,280 each 7.21 / 7.54. At 4,096 and 16,384 bodies every triangle row is faster than support maps except 1,280 each at 16,384 (3.21 against 3.02 ms).

Reading. In the overview a body is a few pixels across, so 1,280 triangles a body (83.6 million) is not a tier a renderer would choose; the hand-off's "1.7 to 1.9 times faster on every metric" is against that row. Fairer: at 65,536 bodies support maps cost 1.2 to 1.3 times the 320-triangle row and 1.2 to 1.45 times the by-size row, with 19 to 53 times lower depth error and 1.4 to 2 times lower picture error; and the triangle side needs somewhere between 320 and 1,280 triangles a body to match the picture, where it costs 0.85 to 1.9 times support maps. Memory: 4.2 MB of shape data against an 86.4 MB vertex arena as built; the 671 MB and 1 GB figures are for a design the baseline does not use. A triangle baseline that evaluates the support function in the vertex shader from a shared direction table (the normal of a support point is its direction) would need no arena and no tessellation pass; not built. The reference is the support maps' own definition, so their accuracy lead is by construction; shapes authored as meshes would reverse it.

### What changes in the claims

- Hybrid Sponza: with the second-version light, triangles for visibility plus a surfel grid for bounced light is the fastest of seven stacks at a lighting error (0.044) level with a proxy-tree triangle light and about twice that of the full-tree triangle light. The old sentence "fastest at lower lighting accuracy" becomes "fastest, at accuracy between the two triangle lights".
- Translucent matter: no win over triangles; sorted blending is better.
- Sub-pixel geometry: smoother than the reference in motion, slower and slightly less accurate than triangles with levels of detail and MSAA on the still picture.
- Unique morphing bodies: cost level with a mid-detail triangle tier, far lower geometric error, 20 times less shape memory as built.

## Audit of hand-offs 49 to 56, 2026-12-27

Eight new pages by the second agent, each re-run once by the orchestrator at 1280 by 800 and 1080p (GPU timestamp queries, timer step 0.066 ms, one run each, three interleaved rounds inside each harness), plus four temporary variants. The dev server on port 8123 was found stopped and was restarted from `.claude/launch.json`; the second agent's own figures came from a headless browser on another port. Every handed-off table reproduces (times within about 0.1 ms or one to two timer steps, accuracy to the printed digits where the scene is not a live simulation). What the tables are taken to show is corrected below. No GPU errors on any page.

Common faults, by page: fewer rays on the home row than on the baseline (49); a reference that is the home representation itself (50 solids, 52, 53, 55, 56); figures that are zero by construction or written as literals (collider error in 50, 53, 55; twist in 55; "jitter" in 51 and 53, which changes only the random seed on frozen geometry, so a method with no random numbers scores 0); a baseline given a costly job a triangle renderer would not do that way (56 primary rays, 55 skin weights); the cheapest standard technique missing (50 sorted blending, 55 rigid parts, 56 rasterised caustic maps).

### 49, bounced light with moving geometry (`resonant/bit-radiance.html?bench=1&hideui=1`)

Sponza triangles for visibility; bounced light from the surface-element grid of hand-off 46 packed to 12 bytes an element (4.31 MB), with four holes cut by a function and twelve moving slabs (480 triangles) updated on the GPU each frame. Reference: 512-ray, 4-bounce path tracing through the triangle tree with the same holes and slabs (noise 0.006). The home row traces 8 rays a point a frame; the tree rows trace 32, with the same blend over frames (0.14).

| Row | Rays a point | GI step, ms | Frame, courtyard | Frame, colonnade | Surfel RMS (r) | GI-only picture RMS |
|---|---|---|---|---|---|---|
| Surfel grid, blended over frames | 8 | 0.197 | 0.79 / 0.98 | 0.66 / 0.79 | 0.0423 (0.990) | 0.0154 / 0.0085 |
| Surfel grid, one frame | 16 | 0.262 | 0.85 / 1.05 | 0.72 / 0.85 | 0.0618 (0.978) | 0.0221 / 0.0134 |
| Surfel grid + glossy floor | 8 | 0.197 + 0.26 to 0.39 | 0.92 / 1.11 | 0.79 / 0.98 | not scored | |
| Proxy tree (16,174 triangles), as handed off | 32 | 0.721 | 1.31 / 1.51 | 1.25 / 1.31 | 0.0423 (0.990) | 0.0202 / 0.0108 |
| Full tree, shadow maps, as handed off | 32 | 0.983 | 1.57 / 1.77 | 1.44 / 1.57 | 0.0295 (0.995) | 0.0133 / 0.0106 |
| Full tree, shadow rays | 32 | 2.097 | 2.69 / 2.95 | 2.62 / 2.75 | 0.0218 (0.997) | 0.0095 / 0.0092 |
| Proxy tree at 8 rays (orchestrator's variant) | 8 | 0.393 | 0.98 / 1.25 | 0.92 / 1.05 | 0.0456 (0.988) | 0.0212 / 0.0120 |
| Full tree, shadow maps, at 8 rays (variant) | 8 | 0.52 to 0.59 | 1.11 / 1.38 | 1.05 / 1.11 | 0.0348 (0.993) | 0.0152 / 0.0105 |

At equal rays the grid's GI step is 2.0 times cheaper than the proxy tree and 2.7 to 3.0 times cheaper than the full tree (handed off: 3.3 and 4.7), and the frame 1.25 to 1.4 and 1.4 to 1.6 times cheaper (handed off: 1.5 to 1.8 and 1.7 to 2.1). Accuracy at equal rays: grid 0.042, proxy tree 0.046, full tree 0.035. So the result of hand-off 46 survives moving geometry, with smaller factors. Limits: the "dynamic topology" is four analytic holes and twelve slabs; the 232,945 static elements are still built once on the CPU from the mesh (0.27 s), so arbitrary geometry change is not shown. The lag test (holes closed to open) was run only on the grid rows: error 0.045 before, 0.071 one frame after, 0.050 after four frames, 0.043 after sixteen. Total memory is 54.6 MB against 51.5 MB for the proxy-tree stack and 71.0 MB for the full tree. The glossy floor is not scored.

### 50, one scene with support maps, translucent packets and a light field (`resonant/unified-bitfield.html?bench=1&hideui=1`)

16,384 morphing colliding bodies (2,450 glowing), 48,000 translucent cards, 13.5 to 22.5 layers a pixel on average. Physics is the same code on every row (3.08 ms on this run). Render time without physics, ms:

| Stack | Overview | Close-up | GI step | PSNR at 640 by 400, overview / close-up |
|---|---|---|---|---|
| Support maps + packet transparency + voxel light (home) | 2.10 / 3.15 | 2.16 / 3.21 | 0.13 to 0.26 | 29.4 / 30.5 |
| Triangles by size + weighted blended + LBVH light | 3.21 / 4.06 | 3.67 / 4.85 | 1.97 to 2.03 | 25.7 / 23.4 |
| Triangles by size + per-pixel lists + LBVH light | 4.06 / 5.18 | 4.65 / 6.42 | 2.03 | 29.5 / 31.3 |
| Triangles 1,280 + 16-layer peel + LBVH light | 7.54 / 9.96 | 7.28 / 10.16 | 2.03 | 25.6 / 26.8 |
| Triangles by size + weighted blended + voxel light | 1.57 / 2.23 | 1.90 / 3.02 | 0.20 | 25.5 / 22.8 |

Corrections.
- The fastest row is triangles with the home light (last row), not the home stack. The home stack's lead over the first three triangle rows is the GI step alone: with that step taken out the home stack costs 1.97 / 2.88 ms in the overview against 1.18 / 2.10 for triangles with weighted blending.
- The "conventional" light is 12 rays a probe through a tree over the bodies, re-sorted and rebuilt every frame, with no blending over frames and a random seed that never changes. Its reference is the same tracer at 768 rays. Its error (0.0798, r 0.655) is therefore sampling noise; the home field's error (0.0512, r 0.723) is a systematic difference from the reference. Orchestrator's variant with 128 rays a probe: 0.0239, r 0.941 (19.4 ms, not a usable setting; it shows what blending 12 rays over about eleven frames would converge to on a still scene). With that light the per-pixel-list row scores 30.3 / 33.1 dB against the home stack's 29.5 / 30.6. "1.56 times lower GI error" does not stand; the home light is about ten times cheaper and correlates poorly (0.72) with the reference.
- Collider error: the code returns 0.0 for the home stack and copies each triangle row's depth error into its collider column. Physics is identical on every row, so there is no collider difference to measure.
- Solids: the reference is the support function. Depth RMS 1.29 / 0.71 mm (home), 8.84 / 5.55 (triangles by size), 1.70 / 1.78 (1,280 each). Mean normal error, left out of the hand-off table: home 3.07 / 1.17 deg, triangles by size 8.34 / 5.03, 1,280 each 1.34 / 1.34, so the home normals are worse than the 1,280 tier in the overview.
- Transparency: still no sorted alpha blending row (see hand-off 47, where it won). The per-pixel-list row has an 8-million-node pool that overflows 42% to 82% of fragments at the timed sizes and is scored at 640 by 400 where it does not; there it equals or betters the home stack.

Reading: a working demonstration that the three pieces run in one frame at about 5 to 6 ms with physics. Not a win over triangle stacks: the same triangles with the same light are faster.

### 51, cone reflections second version (`wild/cone-gloss-v2.html?bench=1&hideui=1`)

Near field traced against support maps, far field looked up in a four-level, six-direction radiance pyramid (64 by 16 by 64, 3.6 MB) rebuilt each frame from the bodies. Reference 256 rays (noise 0.009 to 0.011).

| | 4,096 bodies: total ms, reflection RMSE, occlusion RMSE | 16,384 bodies |
|---|---|---|
| Cones, second version | 1.84, 0.0596, 0.0439 | 2.29, 0.0668, 0.0498 |
| Cones, first version (hand-off 42) | 33.0, 0.0466, 0.0496 | 58.2, 0.0538, 0.0476 |
| One ray + spatial denoiser | 3.60, 0.0557, 0.0454 | 4.26, 0.0637, 0.0660 |
| 16 rays | 46.3, 0.0441, 0.0434 | 56.1, 0.0536, 0.0414 |

This turns the negative result of hand-off 42 around: 18 to 25 times faster than the first version for 24% to 28% more reflection error, and 1.9 times faster than one ray with a denoiser at 5% to 7% more reflection error and 3% to 25% less occlusion error. Corrections: "0.000 jitter on dynamic motion" is a test on frozen geometry in which only the random seed changes, so a method without random numbers scores zero; flicker from bodies crossing voxel boundaries while moving is not measured. The mirror band (rough below 0.08) is 91 to 105 sample pixels. The equal-error factors of 12 to 29 are against rays with no denoiser. Missing baselines: rays blended over frames, rays at half resolution.

### 52, per-ray level set of packets and of fluid particles (`resonant/levelset-packets.html?bench=1&hideui=1`)

Scene 1 (analytic sculpture, 20,327 curved packets): root-finding along each ray on the packets' implicit surface instead of blending discs.

| | ms | Silhouette mismatch | Depth RMS | Normal mean | PSNR |
|---|---|---|---|---|---|
| Level set of packets, overview | 4.46 / 5.24 | 0.020% | 0.53 mm | 0.06 deg | 39.2 dB |
| Blended packets | 1.44 / 2.62 | 0.77% | 2.96 mm | 0.67 deg | 33.2 dB |
| Triangles, 250,554 | 0.07 / 0.13 | 0.041% | 1.27 mm | 0.10 deg | 40.7 dB |
| Level set of packets, close-up | 5.18 / 8.91 | 0.12% | 0.74 mm | 0.17 deg | 40.1 dB |
| Triangles, 250,554, close-up | 0.07 / 0.13 | 0.11% | 0.87 mm | 0.14 deg | 42.3 dB |

A real gain over blended packets on outline and depth (silhouette mismatch 5.7% to 0.12% in the close-up) at 1.6 to 3 times the time. Against 250,000 triangles it is level on outline, lower on depth error, lower on PSNR and 40 to 130 times slower.

Scene 2 (65,536 fluid particles): level set 3.80 / 4.78 ms, holes 0.0005%, depth 3.4 mm, normals 0.018 deg, 63.7 dB; marching cubes 96 by 64 by 96: 0.92 / 1.05 ms, holes 2.4%, depth 195 mm, normals 11.0 deg, 27.4 dB. Correction: the reference is the same kernel sum, ray-marched with a small step; the home method finds the root of that same function on each ray. Its near-zero error says its solver converges, not that it is more accurate than an independent truth. The marching-cubes grid spans the whole room (5.6 by 4.2 by 5.6 m), so its voxels are 58 to 88 mm for a kernel radius of 125 mm.

### 54, fast fluid level set (`resonant/levelset-fast.html?bench=1&hideui=1`)

Particles splatted to a 128 by 64 by 128 cubic B-spline density grid in a box fitted to the fluid each frame (34 mm voxels), ray-marched with a depth prepass. Same fluid, room, light and reference as 52.

| | Overview: ms, holes, depth RMS, normals, PSNR | Close-up |
|---|---|---|
| Level set, grid | 1.51 / 1.57, 0.06%, 32 mm, 1.1 deg, 41.0 dB | 1.64 / 1.97, 0.15%, 50 mm, 1.2 deg, 35.3 dB |
| Marching cubes 96 by 64 by 96 (58 by 66 by 58 mm) | 0.98 / 1.11, 2.1%, 149 mm, 10.6 deg, 28.5 dB | 1.05 / 1.18, 4.8%, 229 mm, 12.8 deg, 23.4 dB |
| Marching cubes 128 by 64 by 128 (44 by 66 by 44 mm; orchestrator's variant, separate run) | 1.11 / 1.25, 1.6%, 191 mm, 8.6 deg, 28.4 dB | 1.18 / 1.38, 3.1%, 236 mm, 10.9 deg, 24.9 dB |

The orchestrator expected the finer marching-cubes grid to close the gap; it narrows it slowly (holes and normals 20% to 35% better) and does not close it. So this stands: about 1.3 to 1.5 times the cost of marching cubes for far lower error against the exact field. Limits: the fluid is a live simulation, so depth RMS moves by tens of millimetres between runs (the 64-grid row went from 216 to 297 mm); marching cubes at the home method's 34 mm voxels in a fitted box could not be tested (the page's prefix scan holds 1,048,576 cells); marching cubes uses gradient normals, so it is a proper baseline. There are no packets in this page: it is a density grid ray-marched as a level set, a known family (not searched; from memory, screen-space and ray-marched fluid surfaces), and should not be described as a packet result.

### 53, 65,536 morphing bodies with cone lighting (`wild/megacrowd-vct.html?bench=1&hideui=1`)

Render and lighting time, ms, at 1280 by 800 (physics 0.85 ms at 16,384 bodies, 2.1 ms at 65,536, same on every row):

| Row | 16,384 overview | 16,384 close-up | 65,536 overview | 65,536 close-up |
|---|---|---|---|---|
| Support maps + cones (home) | 4.19 | 4.52 | 4.92 | 5.18 |
| Vertex-shader triangles by size + cones | 3.34 | 3.87 | 4.26 | 4.92 |
| Vertex-shader triangles by size + one ray and denoiser | 6.42 | 7.93 | 6.69 | 8.91 |
| Triangles 640 + one ray and denoiser | 6.69 | 7.93 | 8.91 | 9.57 |
| Triangles 1,280 + one ray and denoiser | 7.54 | 8.39 | 12.85 | 11.60 |

The vertex-shader triangle baseline and the 640 tier asked for after hand-off 48 are here. With the same lighting, triangles are 1.05 to 1.25 times faster than support maps at every size and camera, with 10 times the depth error against the support function (29.6 against 2.75 mm at 65,536). "Beats every complete triangle stack" compares cone lighting with ray lighting, which is hand-off 51's result again, not a geometry result. In the close-up the cone lighting's reflection error is about twice the denoised ray's (0.108 to 0.118 against 0.056 to 0.065); in the overview it is lower (0.069 to 0.073 against 0.082 to 0.107). Flicker is the frozen-pose seed test again; collider error for support maps is a literal 0.

### 55, jointed figures from support maps (`wild/support-skin-rig.html?bench=1&bend=145&twist=140`)

2,048 figures of 14 limbs; each limb is one smooth convex shape (two end spheres and an ellipsoid joined by a smooth maximum), posed rigidly. Times at 2,048 figures, ms, two runs: support maps 1.18 to 1.25 / 1.51 to 1.57 (crowd) and 1.31 / 1.90 (joint close-up); skinned triangles, 1,280 a figure, 0.66 to 0.72 / 0.72 and 0.46 / 0.52; 5,120 a figure, 1.31 / 1.38 and 0.52 / 0.59. So support maps are level with the 5,120 tier in the crowd view only (10.5 million triangles for figures a few pixels high) and 1.7 to 3.6 times slower everywhere else; at 256 and 1,024 figures triangles are 1.2 to 3.4 times faster at every tier. Animation and physics are the same 0.39 ms on every row.

The headline figures are true by construction and do not compare like with like.
- The home figure has no skin across joints: limbs are rigid parts that overlap. "0.00% volume error" is computed by rotating the forearm rigidly; the twist figure is the literal 100.0; "collider error 0.00 mm" measures the support surface against itself.
- The triangle rig is the same limb shapes with blend weights that spread the 140 degree wrist twist along the whole forearm and blend each joint, which is the classic failure case of linear blend skinning; the home forearm is instead turned rigidly by half the twist. The triangle "collider error" is the distance from the blended skin to the home limbs, not to a collider a triangle engine would use.
- Missing baseline: triangle limbs posed rigidly, one bone a vertex (what a renderer does for a figure of rigid parts), with capsule or convex colliders. It would have no volume loss or twist collapse either and costs no more than the 1,280 row. Not built; read from the code.
What stands: 28,672 limbs draw and collide from 1.8 MB with no mesh, at about twice the cost of 1,280-triangle figures.

### 56, caustics (`resonant/bit-caustics.html?bench=1&hideui=1`)

Six support-map lenses over a height-field water surface; 262,144 photons a frame into a 512 by 512 map, bounced light through the surfel grid. Reference: the same analytic photon tracer with 4 million photons.

| Row | Update | Photons | GI | Primary | Total, 1280 by 800 / 1080p | Picture PSNR |
|---|---|---|---|---|---|---|
| Analytic lenses + grid (home) | 0 | 0.20 | 0.20 | 0.79 / 1.38 | 1.18 / 1.84 ms | 28.2 dB |
| 40,448 triangles in a tree rebuilt each frame | 1.31 | 3.2 to 3.7 | 0.59 | 6.88 / 11.34 | 12.45 / 16.58 ms | 26.6 dB |
| Path tracer, 16 / 64 samples | | | | | 230 / 898 ms (427 / 1,890 at 1080p) | 11.0 / 11.1 dB |

Corrections. (1) More than half of the triangle row's time is its primary pass, which traces every pixel through the tree; a triangle renderer rasterises primary visibility. Without the primary pass on either side: 5.6 against 0.4 ms. (2) What that shows is that six analytic convex lenses and a height field are cheaper to trace than their tessellation in a tree, which is expected of analytic shapes; with six lenses the home side needs no acceleration structure at all. (3) The path-tracer rows cannot connect to the light through glass or water, so they find caustics only by chance: the known failure case of path tracing, which photon methods were invented for. "808 to 1,070 times faster" is photon mapping against path tracing, not our method against a baseline. (4) The standard real-time technique, caustic maps rasterised from the light, is not among the rows. (5) The 1.5 dB picture gain is against the home tracer with more photons.

### What changes in the claims

- Stands, with smaller factors: surfel-grid bounced light on Sponza with moving slabs and holes, 1.25 to 1.6 times cheaper per frame than triangle-tree light at equal rays, at accuracy between the proxy tree and the full tree (49).
- Stands: cone lighting second version, about 1.9 times cheaper than one ray with a spatial denoiser at similar error on still frames (51); fluid level set at about 1.4 times the cost of marching cubes with far lower error against the exact field (54, no packets); level set of packets fixes most of the outline error of blended packets at 1.6 to 3 times the time (52).
- Does not stand: "beats every conventional stack" (50; the same triangles with the same light are faster, the GI accuracy win is noise against bias), "beats every triangle stack" (53; triangles with the same lighting are 5% to 25% faster), zero volume error and zero collider error for jointed figures (55; by construction), 9 to 10 times faster caustics than triangles and about 1,000 times faster than path tracing (56; primary rays and a known-bad method), zero flicker under motion (51, 53; frozen geometry).
- None of 49, 50 (light), 51, 53, 54, 55, 56 is a wave-packet result; they are surfel or voxel light caches, support maps and a density grid.

## Audit of hand-offs 57 to 60, 2026-12-27

Four more pieces by the second agent. The three browser pages were re-run once by the orchestrator at 1280 by 800 and 1080p (timer step 0.066 ms); the native benchmark was copied to a temporary folder, rebuilt from source with its own script (30 shaders and `main.cpp`, no warnings) and run there. Every handed-off figure reproduces. Three temporary variants were run and deleted. These hand-offs carry their own caveats and no hard-coded metrics were found.

### 59, native DirectX 12 with hardware ray tracing (`native/dxr_bench/`, run by `build_and_run.ps1`)

RTX 5080, DXR 1.1 inline ray queries, Sponza (262,267 triangles, alpha-tested foliage), timestamps at 1 ns. This is the comparison owed since the equal-lighting work: the surfel-grid bounced light against hardware ray tracing.

Bounced light at 7,293 points, reference 512 rays and 4 bounces through the hardware:

| Row | Rays a point | Trace, ms (orchestrator / second agent) | RMSE, all points | RMSE, shadowed points |
|---|---|---|---|---|
| Hardware rays | 8 | 0.036 / 0.025 | 0.0056 (2.0%) | 0.0049 (2.7%) |
| Surfel grid | 8 | 0.086 / 0.086 | 0.0189 (6.7%) | 0.0067 (3.7%) |
| Hardware rays | 32 | 0.058 / 0.049 | 0.0035 (1.2%) | 0.0030 (1.7%) |
| Surfel grid | 32 | 0.187 / 0.188 | 0.0187 (6.7%) | 0.0058 (3.2%) |

Updates when geometry changes: grid 0.0035 ms; hardware 0.117 ms (refit) or 0.516 ms (full rebuild, fast-build setting), plus 0.020 ms for the top level. Probe bake 0.030 ms on both, grid relight 0.012 ms.

So on a still scene hardware rays are 2.4 to 3.8 times faster with 3.4 to 5.4 times lower error over all points, and the grid's error does not fall with more rays (it is a bias of the representation). With geometry changing every frame, at this page's budget of 58,000 to 233,000 rays a frame, the grid's whole step is 0.13 / 0.23 ms against 0.19 to 0.20 / 0.22 to 0.23 ms (refit) and 0.59 to 0.60 / 0.62 ms (rebuild).

Orchestrator's variant, the same shaders at 1.87 million rays a dispatch (the points repeated with different ray directions, timing only; rows above the 65,535-group dispatch limit were discarded):

| Row | Trace, ms (two runs) | Rays a second | Whole step with refit / rebuild |
|---|---|---|---|
| Hardware rays, 8-ray layout | 0.33 to 0.34 | 5.5 to 5.7 billion | 0.50 to 0.51 / 0.90 to 0.91 ms |
| Surfel grid, 8-ray layout | 1.52 | 1.23 billion | 1.56 ms |
| Hardware rays, 32-ray layout | 0.28 to 0.29 | 6.5 to 6.7 billion | 0.45 / 0.85 ms |
| Surfel grid, 32-ray layout | 1.20 | 1.56 billion | 1.25 ms |

At that budget hardware rays are 4.2 to 4.6 times faster to trace and win even when the whole acceleration structure is rebuilt every frame (1.4 to 1.8 times). The grid's cheap update pays only below roughly 0.2 million rays a frame against a refit and roughly 1 million against a full rebuild (break-even inferred from the two measured budgets, not measured). Not tested by anyone: a separate small acceleration structure for the part that changes, which would cut the hardware update to a small fraction.

Memory: 36.5 MB against 4.26 MB as built (8.6 times). Reading: 21 MB of that is vertex positions and per-triangle shading data that a triangle renderer holds anyway; the acceleration structure itself is 15.5 MB, plus 11 MB of scratch while updating.

Native packets against native triangle rasterisation, same shadow map, probes and textures:

| View | Triangles | Tile-binned packets | 64-bit atomic splat | Depth error median / 95th percentile / RMS | PSNR against the triangle picture |
|---|---|---|---|---|---|
| Courtyard, 1280 by 800 | 0.210 ms | 0.319 (1.5 times) | 0.302 | 1.6 mm / 0.107 m / 0.47 m | 27.6 dB |
| Colonnade, 1280 by 800 | 0.133 | 0.268 (2.0) | 0.323 | 1.6 mm / 0.107 m / 0.54 m | 33.6 dB |
| Courtyard, 1080p | 0.355 | 0.433 (1.2) | 0.515 | 1.9 mm / 0.103 m / 0.48 m | 28.1 dB |
| Colonnade, 1080p | 0.212 | 0.377 (1.8) | 0.567 | 1.0 mm / 0.100 m / 0.54 m | 33.3 dB |

Corrections to the reading. (1) The native resolve keeps the nearest clipped disc on each pixel's ray and shades it; it does not blend overlapping packets or apply the phase rule. It is hard-disc surfel splatting of the packet data (308,386 discs for 262,267 triangles), so "packets within 1.2 to 2 times of triangles" is true of that simpler renderer, and the drop from the WebGPU figure (1.25 to 1.77 ms resolve) mixes a change of API with a change of algorithm. (2) One pixel in twenty is more than 10 cm from the triangle depth; holes and overhang are near zero only because both count sky pixels. Plants and thin edges are visibly rougher in the saved render. (3) The 64-bit atomic path is slower than tile binning in three cases of four, and 64-bit masks are 4% to 5% slower than paired 32-bit ones, as handed off.

### 58, clouds, smoke and fire (`resonant/bit-clouds.html?bench=1&hideui=1`)

A 128 by 64 by 128 density field with eight passes of 14-cone scattering through a four-level, six-direction radiance pyramid. Reference: volumetric path tracing, 2,048 and 4,096 samples (noise 0.009), scored at 320 by 200.

| Row | 1280 by 800 / 1080p, ms | RGB RMSE, overview / close-up | Change of error between moving frames |
|---|---|---|---|
| Cone pyramid (home) | 1.70 / 2.62 | 0.042 / 0.053 | 0.0196 / 0.0242 |
| Single scattering | 1.18 / 2.10 | 0.199 / 0.205 | 0.0203 / 0.0248 |
| Single scattering with octave multi-scatter approximation (orchestrator's variant) | 1.25 / 2.16 | 0.099 / 0.114 | 0.0203 / 0.0249 |
| Path tracing, 8 samples + denoiser | 83 / 154 | 0.056 / 0.067 | 0.036 / 0.042 |
| Path tracing, 32 samples | 399 / 739 | 0.059 / 0.073 | 0.078 / 0.093 |

The hand-off's multiples (56 to 227 times) are against path tracing, which nobody runs for real-time clouds. The row it lacked is the cheap approximation games use: several octaves of the single-scatter term with extinction, contribution and phase eccentricity scaled per octave (from memory: Wrenninge and others 2013; Hillaire 2016; not searched). With the textbook setting (0.5, 0.5, 0.5, six octaves) it halves the single-scatter error and still has 2.2 to 2.4 times the home method's error at 73% to 82% of its time. A second setting (0.35, 0.7, 0.5, eight octaves) overshoots (0.31 / 0.40); no fit of the parameters was made. So this stands: about 1.25 to 1.45 times the cost of single scattering for 4 to 5 times lower error, and ahead of the octave approximation as tried. The moving-frame measure has a noise floor of 0.0187 / 0.0232, so it cannot separate the three cheap rows; it does show the denoised path tracer flickers more. Limits: one procedural plume, low-resolution scoring, static accuracy of the path-traced rows from one frame, a warm spot at the fire boundary the hand-off itself reports. Cone tracing through a voxel radiance pyramid is an established method.

### 60, tearing cloth and soft bodies (`wild/soft-tear.html?bench=1&hideui=1`)

7,936 simulated nodes, bonds cut by clearing neighbour bits; drawn as per-node quads against a triangle cloth with real vertex splitting, both with the brick light field.

| Row | Total, 1280 by 800 / 1080p | Collider to drawn surface, RMS (max) | Torn-edge gap RMSE | Frame-to-frame change | Split vertices |
|---|---|---|---|---|---|
| Per-node quads, bit tearing (home) | 0.82 / 1.44 ms | 12.1 mm (101 mm) | 54.9 mm | 0.046 | 0 |
| Triangles, split topology, same light | 0.82 / 1.44 | 0.04 mm (0.16 mm) | 62.0 mm | 0.033 | 15,238 |
| Triangles, direct light only | 0.20 / 0.33 | 0.04 mm | 64.8 mm | 0.035 | 0 |

A tie on time; the full-screen light resolve dominates both. Triangles agree with the collider 300 times better and flicker less; the home method has a slightly tighter torn edge and needs no vertex pool. The handed-off "3.3 times faster tear step" (0.003 against 0.010 ms) is below one timer step in this browser and reads 0 on every row; it is 1% of the frame either way. Reported honestly by the second agent; recorded as a tie.

### 57, all systems in one scene (`resonant/living-world.html?bench=1&hideui=1`)

Sixteen jointed support-map figures, 32,768 fluid particles, four refracting prisms with caustics, bounced light, wet-floor reflections and 13,863 translucent packets in one courtyard: 1.97 / 2.75 ms (handed off 1.84 / 2.69). Largest parts: translucent packets 0.46 / 0.79, water 0.39 / 0.59, courtyard and figures 0.33 / 0.59, bounced light 0.26. Figure animation and the occupancy update read 0 (below one timer step). 82 / 126 MB. No reference picture and no triangle baseline; the "pixelDeltaRms" column is how much the picture changes when a system is switched off, not an error. A showcase that the parts run together.

### What changes in the claims

- New, and the most important figure of the day: against hardware ray tracing on a still scene the surfel-grid light is 2.4 to 4.6 times slower and 3 to 5 times less accurate. Its advantages are memory and update cost, and the update advantage decides the frame only at small ray budgets (below about 0.2 to 1 million rays a frame). The earlier claim "cheaper than triangle-tree light" was against software ray tracing in WebGPU and must now say so every time.
- Native packets at 1.2 to 2 times triangle rasterisation is hard-disc splatting, not the phase-blended surface, with 5% of pixels more than 10 cm off.
- Clouds: holds against single scattering and the octave approximation as tried.
- Tearing: a tie. Living world: a showcase.

## Audit of hand-offs 61 and 62, 2026-12-27

Second agent's work; the browser harness re-run once and the native suite rebuilt from source in a temporary copy and run three times by the orchestrator (RTX 5080, DirectX 12), with two temporary variants. Every handed-off figure reproduces. One headline is corrected.

### 61, clouds against game-style baselines (`resonant/bit-clouds-game.html?bench=1&hideui=1`)

Three scenes (sunlit cloud, fire and ash plume, cloud in a canyon); reference is a path tracer at 2,048 to 4,096 samples and 12 bounces, scored at 320 by 200. Accuracy identical to the hand-off to four places; times within one timer step (0.066 ms).

| Row | RGB RMSE, three scenes | Total, 1280 by 800 | Total, 1080p | Error change under a moving camera |
|---|---|---|---|---|
| Cone scattering through a radiance pyramid (home) | 0.033 / 0.052 / 0.049 | 1.57 / 1.70 / 1.77 ms | 2.36 / 2.56 / 2.75 ms | 0.016 / 0.025 / 0.026 |
| Multi-octave Beer-powder, two-lobe phase | 0.055 / 0.094 / 0.096 | 1.18 / 1.57 / 1.51 | 2.03 / 2.69 / 2.62 | 0.018 / 0.027 / 0.030 |
| Froxel grid 160 by 90 by 64 | 0.052 / 0.085 / 0.088 | 0.92 / 0.98 / 1.05 | 1.57 / 1.70 / 1.84 | 0.018 / 0.027 / 0.029 |
| Path tracing, 8 samples, denoised | 0.050 / 0.065 / 0.058 | 92 to 108 | not re-read | 0.028 / 0.043 / 0.042 |
| Single scattering | 0.220 / 0.197 / 0.204 | 1.11 / 1.18 / 1.25 | not re-read | 0.038 / 0.033 / 0.042 |
| Reference noise | 0.006 / 0.008 / 0.011 | | | 0.013 / 0.022 / 0.021 |

Reading: 1.6 to 2.0 times lower error than the two game-style rows; 1.1 to 1.3 times the cost of the Beer-powder row at 1280 by 800 and level with it at 1080p (ahead on one scene, behind on another, within two timer steps on this run); the froxel grid is 1.5 to 1.7 times faster. Lowest change of error under a moving camera, by a small margin over the two game-style rows once the reference's own noise is taken off. Limits: both baselines are the second agent's own implementations with its own settings (the powder weighting is not from the cited papers), not an engine; one 128 by 64 by 128 volume; scored at a quarter of the timed resolution, which the hand-off says favours the froxel grid slightly. Not checked: other settings of the baselines, the pictures by eye.

### 62, native crossover suite (`native/dxr_crossover/`, `build_and_run.ps1`)

Rebuilt clean (40 shaders, 0 warnings). Static trace on this run 0.036 / 0.056 ms at 8 / 32 rays a point against 0.025 / 0.049 handed off (the same gap as on hand-off 59); all other figures within 2%.

Test 1, the building split into 60 chunks, k chunks changed a frame, whole lighting step at 7,293 points (58,000 or 233,000 rays):

| Chunks changed | Hardware, rebuild (8 / 32 rays) | Hardware, refit | Surfel grid |
|---|---|---|---|
| 0 | 0.066 / 0.095 ms | 0.066 / 0.095 | 0.133 / 0.237 |
| 1 (4,371 triangles) | 0.354 / 0.388 | 0.189 / 0.223 | 0.142 / 0.246 |
| 8 | 0.413 / 0.447 | 0.211 / 0.245 | 0.156 / 0.262 |
| 60 (all) | 0.541 / 0.575 | 0.244 / 0.278 | 0.180 / 0.292 |

The hardware's cost has a floor that does not shrink with the size of the change: 0.287 ms to rebuild and 0.126 ms to refit one chunk. So the grid is cheaper from the first changed chunk against a rebuild (1.6 to 2.5 times) and, at 8 rays a point, against a refit (1.3 times); at 32 rays a point the refit is cheaper at every k. Error against the 512-sample reference: hardware 0.0035, grid 0.0187 (5.4 times higher). This replaces the estimated break-even of the last audit with measured rows and agrees with it.

Test 2, 24 moving boxes and 8 wall openings; hardware rays for the first bounce with the grid's stored light at the hit ("hybrid"):

| Row | 8 rays: total, error | 32 rays: total, error |
|---|---|---|
| Hardware, every bounce, as handed off (30 carved chunks rebuilt each frame) | 0.533 ms, 2.9% | 0.609 ms, 2.1% |
| Hardware, every bounce, building left fixed, openings tested per hit, box structure and top level rebuilt (orchestrator's variant) | 0.202 ms, 2.7% | 0.265 ms, 1.8% |
| The same with the boxes as instances, top level only (estimate: trace + 0.021 ms measured top-level rebuild + probes) | about 0.10 ms | about 0.16 ms |
| Hybrid | 0.109 ms, 3.3% | 0.137 ms, 2.8% |
| Surfel grid alone | 0.176 ms, 7.1% | 0.282 ms, 7.0% |

The handed-off 4.4 to 4.9 times is against a hardware row that rebuilds 30 chunks of the building for openings the hybrid row handles with a per-hit sphere test on a fixed building. The suite's own reference already uses that cheaper set-up; run as a row it costs 0.20 / 0.27 ms with lower error than either the carved row or the hybrid. So the hybrid is 1.9 times cheaper than a fair full-hardware row as measured, at 1.2 to 1.6 times its error, and about level (0.9 to 1.2 times) with the estimated instanced set-up. Rebuilding a 288-triangle structure costs 0.105 ms on its own, the same floor as in Test 1.

Test 3, 250,000 to 4 million primitives on a generated hall, one disc per triangle, discs written with a 64-bit atomic minimum:

| Primitives | Hardware triangles, 800p / 1080p | Atomic disc splat | Tile-binned discs |
|---|---|---|---|
| 250,000 | 0.036 / 0.059 ms | 0.104 / 0.182 | 0.175 / 0.219 |
| 1 million | 0.072 / 0.100 | 0.114 / 0.215 | 0.435 / 0.446 |
| 2 million | 0.113 / 0.145 | 0.117 / 0.229 | 0.747 / 0.719 |
| 4 million | 0.199 / 0.232 | 0.159 / 0.256 | 1.321 / 1.242 |

Crossover at 2.2 million primitives at 1280 by 800; none at 1080p. With no shading in the triangles' pixel shader (orchestrator's variant, a lower bound for a visibility-buffer path) the triangles cost 0.173 / 0.183 ms at 4 million and the crossover moves to 3.4 million, so shading of hidden triangles is not the main cause. Discs against the triangle picture at 4 million: RGB RMSE 0.0095, depth median 0.3 mm, depth RMS 0.107 m. Limits: the discs are nearest hard discs with no blending and no phase rule (the hand-off calls them wave packets); neither side has level of detail, and 4 million primitives at 1280 by 800 is four to a pixel; no mesh-shader or cluster-culled triangle row. Software rasterisation overtaking hardware for sub-pixel primitives is established (Nanite; compute-shader point rendering by Schuetz and others, 2021; from memory, not searched).

### What changes in the claims

- Clouds: 1.6 to 2.0 times lower error than two game-style methods as built here, at up to 1.3 times the cost of one and 1.5 to 1.7 times the cost of the other. Say "our implementations of", never the engines' names as if they had been run.
- The grid against hardware with changing geometry is now measured: cheaper at 58,000 rays from the first changed chunk, cheaper than a rebuild but not a refit at 233,000, at about 5 times the error.
- Hybrid: about 1.9 times cheaper than a fair full-hardware row, at 1.2 to 1.6 times its error; not 4.4 to 4.9 times. An instanced hardware row is estimated to be level and is owed as a measurement.
- Dense discs: real at four primitives a pixel at 1280 by 800 only; a known effect; not the packet method.

## Audit of hand-off 63, 2026-12-27

`resonant/clipmap-world.html` (second agent): bounced light over a 1,024 m by 1,024 m world from four nested
grids centred on the camera (128 by 48 by 128 cells each; cell sizes 0.125, 0.5, 2 and 8 m; 384 KB of occupancy
bits, 12.4 MB with the radiance and surface caches), scrolled as the camera moves. The scene is an analytic
distance field (terrain, a courtyard, an aqueduct, towers), drawn by sphere tracing: no triangles and no packets.
`?bench=1&hideui=1` re-run once by the orchestrator on a quiet GPU, then once more as a temporary copy with
control rows added to the accuracy test (copy deleted). The hand-off says 128 by 64 by 96; the code and the
bench output say 128 by 48 by 128.

Accuracy is identical to the hand-off to four places. Times, one run each:

| | 1280 by 800 | 1080p | handed off |
|---|---:|---:|---|
| Whole frame, ms | 3.80 (3.74 on the second run) | 6.95 (7.01) | 3.92 at 1280 by 800 |
| of which primary rays / bounced light / filter | 1.57 / 1.97 / 0.13 | 2.69 / 4.00 / 0.26 | 1.44 / 2.25 / 0.13 |
| 64 frames of flight at 60 m/s: median / 95th / peak, ms | 3.41 / 3.80 / 3.87 | 6.52 / 6.95 / 7.60 | 1080p median 33, peak 82 (another job on the GPU) |
| Scroll update against rebuilding all four grids, ms | 0.13 against 0.59 | 0.066 against 0.33 | 0.10 against 0.31 |

The 50 to 80 ms spikes in the hand-off do not appear on a quiet GPU. The scroll figures are one or two steps of
the browser timer (0.066 ms), so the ratio is coarse; bricks updated per frame, 1,489 against 49,152, is exact.
Nobody rebuilds every grid every frame, so that row is a strawman.

RGB RMSE against the page's own reference (256 paths a pixel, two bounces, traced against the analytic scene,
512 by 320; direct light and primary rays are the same code on both sides, so the difference is the bounced
light). Rows marked * are the orchestrator's:

| Grids traced | Courtyard | Valley |
|---|---:|---:|
| All four (the method) | 0.076 | 0.074 |
| Finest three * | 0.057 | 0.047 |
| Finest two * | 0.071 | 0.074 |
| Second grid alone (64 m, 0.5 m cells) * | 0.073 | 0.074 |
| Third grid alone (256 m, 2 m cells) * | 0.216 | 0.062 |
| Finest alone (handed-off baseline) | 0.123 | 0.080 |
| Coarsest alone (handed-off baseline) | 0.179 | 0.227 |
| All four at half strength * | 0.073 | 0.090 |
| No bounced light * | 0.197 | 0.275 |

Reading:
- The bounced light is worth having: 0.075 against 0.20 to 0.27 without it.
- The coarsest grid makes the result worse as built: three grids beat four on both views (0.057 and 0.047
  against 0.076 and 0.074). Half strength scoring better in the courtyard suggests it over-brightens there.
- The handed-off baselines are the two extremes. A single middle grid matches four on each view (the second
  grid in the courtyard, the third in the valley), though not the same grid on both, which is the case for
  nesting. The starred single-grid rows read radiance that was lit with all four grids present, so they are
  favoured; the handed-off finest-alone row was relit on its own.
- There is no baseline from outside the method: no triangle scene, no probe grid, no screen-space method, no
  hardware rays. The comparisons are the method against parts of itself.
- Opening a 4 m hole in a wall raises interior bounced light by 5.3% where the reference rises 9.5%.
- Motion: four frames of flight score 24.85 to 24.51 dB; frame-to-frame change 0.034, with no figure for the
  reference's own change to compare it with.
- Nested grids scrolled around the camera with wrap-around addressing are established practice (clipmaps for
  textures and terrain; cascaded voxel lighting and distance-field cascades in games). From memory, not searched.

Claim allowed: a demonstration that the light grid scales to a kilometre of world at 3.8 ms a frame at 1280 by
800 (7.0 ms at 1080p) with 12 MB of grids, at an error of about 0.075 against a path-traced reference where no
bounced light scores 0.20 to 0.27. Not allowed: that four cascades are the best configuration, any speed claim
against a conventional method, "3.1 to 5 times faster" for the scroll.

## Godot 4 as an outside baseline for bounced light on Sponza (orchestrator, 2026-12-27)

The first figures from an engine we did not write. Owner chose Godot 4 and approved the download (official
`Godot_v4.8-stable_win64.exe.zip`, 70 MB, checksum verified, in git-ignored `thread/external/godot/`). Project, command and
full table: `native/godot_baseline/` (README.md, RESULTS.json). Same Sponza file, camera, sun (one 2048 shadow map), three
moving shadowed lanterns, twelve moving slabs, plain diffuse materials, RTX 5080. Godot's own GPU timer
(`viewport_get_measured_render_time_gpu`), Vulkan, Forward+, median of 120 frames after 90 to settle, two runs within 3.2%.

GPU ms a frame, courtyard, lights and slabs moving, 1280 by 800 / 1080p:

| | Frame | Added by the bounced light |
|---|---:|---:|
| Godot, no bounced light | 0.53 / 0.75 | |
| Godot, SDFGI (default settings) | 0.92 / 1.14 | 0.39 / 0.39 |
| Godot, VoxelGI 128 cells | 0.73 / 1.02 | 0.20 / 0.27 |
| Godot, VoxelGI 128 cells, lighting at half size | 0.61 / 0.87 | 0.08 / 0.12 |
| Ours in the browser: triangles with the grid light, 8 rays (`resonant/bit-radiance.html`) | 0.79 / 0.98 | 0.20 (bounce step) |
| Ours in the browser: triangles, direct light and shadow map only (`resonant/sponza-hybrid.html`) | 0.39 / 0.66 | |
| Ours in native code: grid, whole bounce step (`native/dxr_bench/`) | | 0.13 (8 rays), 0.23 (32 rays) |

Across both views and sizes Godot's methods add 0.31 to 0.46 ms (SDFGI), 0.14 to 0.38 ms (VoxelGI) and 0.06 to 0.20 ms
(VoxelGI at half size). With lights and slabs still, every Godot row is 0.20 to 0.24 ms lower (cached shadow maps).

Reading. Our grid light costs about what Godot's voxel method costs and about half what its cascaded method costs; whole
frames are level (0.79 / 0.98 ms against 0.61 to 0.92 / 0.87 to 1.14 ms). No speed advantage is shown. The difference is in
what changes for free: re-baking Godot's VoxelGI, which any change to fixed geometry needs, took 1.41 to 1.54 s at 128
cells and 2.85 to 3.09 s at 256 (wall time), where our grid updates in 0.003 to 0.016 ms natively; and by Godot's
documentation moving objects receive bounced light in both methods but do not block or bounce it (VoxelGI takes their
emission only), where our slabs do both. That last point is from the documentation, not measured.

Limits. Accuracy is not compared: Godot has no path tracer and its shading and exposure differ from ours, so there is no
error figure for its light; at default settings the SDFGI picture is much darker in the nave than VoxelGI or our pages
(`paper/figures/godot-sponza-*.jpg`). Godot is native and our frame figures are from the browser. Godot's frame includes
work ours does not (depth pre-pass, three cube shadow maps, its tone mapping); light intensities are not matched; no wall
openings; the slabs follow different paths. Default quality settings only; what SDFGI pays when fixed geometry changes is
not measured. One scene, one GPU. Godot's lighting methods are named from its 4.8 documentation.

Claim allowed: on Sponza on one GPU, our grid's bounced light costs about the same per frame as Godot 4.8's VoxelGI and
about half its SDFGI, and unlike VoxelGI it needs no re-bake when geometry changes. Not allowed: faster than Godot, more
accurate than Godot, anything about engines in general.

## The Legendre transform of a support map, built (orchestrator, 2026-12-27)

The loose end of `wild/CONCEPT.md`: can a whole depth image come from a fast transform of the map in place of a per-pixel
search? Yes, and it is a mesh. Depth is the convex conjugate of the support function (Proposition 10). The maximum is reached
where the gradient of the support function meets the ray, and that gradient is the support point, which is what each texel
stores. So the transform is computed by putting every texel's point on the screen: draw the map's own grid as triangles. No
search, no prebuilt mesh; two maps still blend per texel in the vertex shader; one index buffer and one draw serve all parts.

`wild/index.html`, "Draw with: Support maps, as a mesh" (off by default); scores from `wild.dualAccuracy(shape)`, times from
`wild.bench(7, 20)`. RTX 5080, app's browser pane, one session.

Surface error, RMS, % of a unit-radius shape (in brackets: outline pixels missing, %), exact intersection as reference, eight
views of 256 by 256 rays. The search column reproduces `wild.accuracy()`:

| Shape, map size | Search (what the pages do) | Texel grid drawn as a mesh | Literal transform over all texels |
|---|---:|---:|---:|
| Ellipsoid, 64 | 0.057 (0.14) | 0.046 (0.09) | 0.028 (0.11 extra) |
| Ellipsoid, 128 | 0.015 (0.035) | 0.011 (0.028) | 0.007 (0.025 extra) |
| Ellipsoid, 256 | 0.005 (0.013) | 0.003 (0.008) | 0.002 (0.008 extra) |
| Box, 128 | 0.001 (0.023) | 0.0005 (0) | 0.35 (0.66 extra) |
| Cylinder, 64 | 0.131 (0.31) | 0.013 (0.012) | 0.57 (0.43 extra) |
| Cylinder, 128 | 0.062 (0.090) | 0.003 (0.005) | 0.28 (0.22 extra) |
| Cylinder, 256 | 0.030 (0.030) | 0.001 (0.001) | 0.14 (0.11 extra) |

"Literal transform" takes the largest plane distance over all texels, one by one. It bounds the shape from outside and is poor
on flat faces, because no texel points exactly along a face's normal; the grid bounds it from inside and gets faces right.

GPU ms, 1280 by 800, no shadows, no wheel-well cuts, median of 5 interleaved rounds, 20 passes a sample (step 0.0033 ms; an
empty scene costs about 0.010):

| Scene (parts) | Search, 128 | Grid, 128 | Grid, 64 | Meshes, 5,120 / 20,480 |
|---|---:|---:|---:|---:|
| Car (17 drawn) | 0.072 | 0.026 | 0.013 | 0.013 / 0.023 |
| Blend of two shapes (1) | 0.072 | 0.010 | 0.010 | 0.010 / 0.010 |
| 3 large shapes | 0.046 | 0.013 | 0.010 | 0.010 / 0.010 |
| Torus (16) | 0.072 | 0.026 | 0.013 | 0.010 / 0.010 |
| 100 shapes | 0.128 | 0.128 | 0.036 | 0.023 / 0.056 |
| 100 shapes, camera twice as near | 0.164 | 0.128 | 0.033 | 0.020 / 0.052 |
| 100 shapes, camera 2.5 times as far | 0.056 | 0.131 | 0.036 | 0.020 / 0.062 |

Pictures at 128 agree: grid against search at most 0.044% of pixels differ by more than 25 of 255 on five scenes, and the grid is
nearer to the 20,480-triangle meshes than the search is on four of the five (all but the L-block).

Reading. At the same map size the grid is as accurate or more (20 times on the cylinder, whose rim the search blurs) and 2.8 to
7 times faster on scenes of up to 17 parts. On 100 shapes at 128 it is level, and 2.3 times slower when they are small on screen,
because it draws 32,258 triangles a part whatever its size; at 64 it is 1.6 to 5 times faster there, with 3 times the
search's 128 error on the ellipsoid and less on the box and cylinder. So for first visibility the per-pixel search has little left to
recommend it on these scenes: a smaller map drawn as a mesh does the job. It is not a new kind of renderer: it is a triangle mesh whose vertices are the map.
Ordinary meshes of similar accuracy are level to 2.7 times faster, since many of the grid's triangles are empty on flat or
sharp shapes. What the grid adds over them is that nothing is built when shapes blend.

What the search still does alone: soft shadows from the outline, reflections and any other single-ray question, cutters, and
the bracket on its own error.

Limits. Three exact shapes; one GPU; no shadows; shading normals on flat faces are off by up to a texel (box: median 0.44 degrees at
128 against 0.02). Not tried: choosing the map size by size on screen, dropping empty triangles, the ball scene or crowd
pages. The duality is classical (from memory, not searched); computing extreme points by drawing them is what the crowd page's
vertex-shader triangles already do with a closed-form function.

## Audit of hand-offs 69 and 70: flicker under motion, and wave-blended packets in native code (orchestrator, 2026-12-27)

Second agent's work, RTX 5080, every harness re-run once by the orchestrator, plus temporary variants (deleted). All handed-off
figures reproduce; two readings change.

**70, native wave-blended packets** (`native/dxr_bench/`, rebuilt from source; the browser side re-measured with its exporter, which
wrote a byte-identical packet file). The native resolve agrees with the browser page's packet depth to 1 cm on at least 99.999% of
pixels on five views, and scores the same against triangles (match 81.4% to 94.7%, holes 1.4% to 4.6%, overhang 3.9% to 14.9%), so it is the
real method and not the nearest-disc rows. Direct sun with a 2048 shadow map on both sides, no bounced light, no lanterns. GPU ms:

| View | Native triangles | Native nearest disc | Native wave-blended | Ratio | Browser triangles / packets | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Courtyard, 1280 by 800 | 0.162 | 0.554 | 1.299 | 8.0 | 0.147 / 1.461 | 9.9 |
| Colonnade, 1280 by 800 | 0.141 | 0.500 | 1.033 | 7.3 | 0.126 / 1.132 | 9.0 |
| Courtyard, 1080p | 0.204 | 0.597 | 1.654 | 8.1 | 0.188 / 1.984 | 10.6 |
| Colonnade, 1080p | 0.172 | 0.534 | 1.190 | 6.9 | 0.152 / 1.416 | 9.3 |

Without the shadow pass the native ratio is 10.4 to 12.7. Native code takes 9% to 17% less time for packets than the browser; the gap to
triangles is the method's, not the browser's. The per-pixel resolve is 65% to 78% of the packet time. Blending costs 2.0 to 2.8
times the nearest-disc picture and buys 0.1 to 4.8 points more agreement. The browser ratio is 9 to 10.6 (8.9 to 10.5 with the
three lanterns), so "about 12 times" in our documents, from 0.13 ms on a 0.066 ms timer step, is corrected. The picture has visible bright
pinholes at edges (the 1.7% holes). Memory 155 MB allocated. The exporter failed at start-up on one run (it queries the page before
it has loaded) and worked on a retry.

**69, flicker while things move** (`?flicker=1` on three pages; error picture against 512 paths, 384 on Sponza; mean absolute change of
that error between frames, per pixel / averaged over 8 by 8 blocks; 24 frames, a 320 by 200 crop). Reflections, bodies moving:

| Page, row | Error | Flicker | ms at 1280 by 800 |
|---|---:|---:|---:|
| Cone page, 4,096 bodies: cones | 0.032 | 0.0262 / 0.0070 | 1.84 |
| one ray blended over frames, denoised, as handed off | 0.072 | 0.0378 / 0.0144 | 3.67 |
| the same with a history clamp (variant) | 0.050 | 0.0343 / 0.0111 | |
| the same, clamp, no denoiser (variant) | 0.036 | 0.0362 / 0.0088 | |
| Cone page, 16,384 bodies: cones | 0.036 | 0.0371 / 0.0082 | 2.29 |
| one ray blended, denoised, as handed off | 0.081 | 0.0604 / 0.0164 | 4.33 |
| with a history clamp (variant) | 0.061 | 0.0557 / 0.0133 | |
| Crowd page, 65,536, wide view: support maps with cones | 0.062 | 0.0339 / 0.0077 | 4.92 |
| triangles with cones | 0.095 | 0.0665 / 0.0150 | 4.23 |
| triangles, one ray blended, denoised, as handed off | 0.110 | 0.0577 / 0.0138 | 6.82 |
| support maps, one ray blended, denoised, clamp (variant) | 0.084 | 0.0467 / 0.0114 | |
| Crowd page, close view: support maps with cones | 0.064 | 0.0076 / 0.0054 | 5.11 |
| triangles, one ray blended, denoised, as handed off | 0.032 | 0.0072 / 0.0054 | 8.98 |

- The ray baseline kept stale history (no clamp, which filters in use have; from memory, not searched). With a 3 by 3 variance clamp its
  error falls by about a quarter to a third and the cones' lead shrinks from 1.4 to 1.6 (blocks 2.0) to 1.3 to 1.5 (blocks 1.6). It stands.
- On the wide crowd view the triangle rows are scored against a reference made of the support maps themselves, so part of their
  error and flicker is shape. With support-map shapes on both sides the cones' lead is 1.4 (blocks 1.5), not 1.7 (1.8).
- On the close crowd view cones are level on flicker with twice the reflection error.
- With only the camera turning, the blended ray without a denoiser has lower error than cones (0.021 against 0.030 at 4,096
  bodies) and level or lower block flicker (0.0028 against 0.0033).
- Ambient occlusion, bodies moving: cones flicker 1.5 to 4 times less than the blended ray as handed off.
- All rays here are software rays.

**The light grid flickers when geometry moves, and the cause is a rule we can drop.** On Sponza with twelve moving slabs:

| Row | Error | Flicker | ms at 1280 by 800 |
|---|---:|---:|---:|
| Light grid, as shipped | 0.0323 | 0.0190 / 0.0165 | 0.79 |
| without the reset for rays crossing a changed brick (variant) | 0.0313 | 0.0163 / 0.0141 | |
| without that and the reset for points near a changed brick (variant) | 0.0273 | 0.0029 / 0.0020 | |
| Triangle tree, proxy / full | 0.0287 / 0.0275 | 0.0021 / 0.0013, 0.0020 / 0.0012 | 1.31 / 1.57 |

As shipped it flickers 9.4 times more than the full triangle tree (13.5 on blocks). The hand-off blames rays crossing changed bricks;
that is a small part. Most comes from points near a changed brick throwing away their history and showing one frame of 8 rays.
Blending always, as the triangle rows do, brings it to 1.4 times (1.7 on blocks) and lowers the error to the level of the
full tree. Not tested without the resets: a wall opening suddenly, moving lanterns (what the rule was for), time.
With only the camera moving the grid is within 4% of the triangle tree per pixel (15% on blocks).

Limits: one crop, one scene a page, one motion speed, 24 frames, models of flicker and no viewers. The variants shared the GPU
with other jobs, so their times are not given.

## Support maps inside the ray-tracing hardware, 2026-12-27 (orchestrator)

`native/dxr_support/`, one full run plus partial repeats within 1%; three rows re-run after the GPU lowered its clocks.

Setting: RTX 5080, DirectX 12 with inline ray queries, 1280 by 800, three rays a pixel at most (camera, sun shadow, one random
bounce), all from the same ray lists; median of 24 moving frames; the timed frame holds the geometry update, the tree update and the
trace. Every body has its own eight-parameter shape that changes every frame. "Wide" sees the whole crowd, "close" stands in front of it.

| | 4,096 wide / close | 16,384 wide / close | 65,536 wide / close | Depth error at 16,384 | Normal error | Memory at 16,384 |
|---|---:|---:|---:|---:|---:|---:|
| Support maps, medium search | 1.08 / 0.94 | 1.21 / 1.03 | 1.45 / 1.19 | 2.8 / 2.9 mm | 1.6 / 1.6 deg | 5 / 5 MB |
| Support maps, fine search | 1.32 / 1.15 | 1.49 / 1.26 | 1.76 / 1.43 | 0.5 / 0.6 mm | 0.2 / 0.2 deg | 5 / 5 MB |
| Triangles by size, one pixel | 0.70 / 1.07 | 0.87 / 1.89 | 1.48 / 2.91 | 24.1 / 9.0 mm | 4.8 / 1.3 deg | 152 / 437 MB |
| Triangles by size, half a pixel | 1.64 / 1.44 | 1.94 / 3.92 | 2.93 / 7.33 | 12.7 / 6.6 mm | 2.6 / 1.0 deg | 437 / 1015 MB |
| Triangles, 80 a body, refitted | 0.39 / 0.37 | 0.60 / 0.56 | 1.42 / 1.34 | 34.4 / 35.8 mm | 7.8 / 7.5 deg | 104 / 104 MB |
| Triangles, 320 a body, refitted | 0.63 / 0.59 | 1.49 / 1.40 | 4.78 / 4.58 | 13.8 / 14.6 mm | 3.0 / 2.9 deg | 411 / 411 MB |
| Triangles, 1,280 a body, refitted | 1.49 / 1.43 | 4.98 / 4.69 | not run (over 6 GB) | 5.8 / 6.0 mm | 0.9 / 0.9 deg | 1641 / 1641 MB |

Total ms unless stated. "By size" picks 20, 80, 320 or 1,280 triangles a body by the size of its error on screen.

What it says
- Updating is where support maps save: 0.12 to 0.22 ms against 0.39 to 2.56 ms for triangles by size at one pixel. Only a 64-byte
  record a body changes; the triangle side rewrites every vertex and refits its tree.
- Tracing is where they lose: 2.7 to 3.6 times slower for the same rays, since each hit runs a search in a shader.
- Against triangles by size at one pixel the totals are 1.4 to 1.5 times worse than triangles on the wide view at 4,096 and 16,384
  bodies and level at 65,536; on the close view 1.1, 1.8 and 2.5 times better. Doubling the rays removes the lead except on the close
  view at 16,384 bodies (tie at 2.5 times these rays) and 65,536 (3.8 times).
- Depth error is 3 to 15 times lower than one-pixel triangles and memory 30 to 80 times lower at 16,384 bodies (5 against 152 to 437 MB).

What it does not say
- Nothing about shapes that do not change, or that share a mesh: rigid instances of one mesh need no refit and triangles win those.
- The reference is the support function itself at a tighter tolerance, so the error lead is by construction. The triangles' corners lie
  on the surface; meshes pushed outward slightly would roughly halve their depth error.
- Meshes by size were chosen once for a still camera and are not charged for changing level. Refitting starts from a fresh tree and runs
  24 frames; a real scene also has to rebuild now and then (7 to 30 ms at 65,536 bodies). Both favour the triangles.
- The "tree a body" rows are not in the table: 27 to 34 ms at 65,536 bodies, most of it recording and building one tree at a time, and
  the GPU lowers its clocks while it waits, so those rows and the one after them need a second run.
- One GPU, one kind of shape, motion without physics. Newer cluster structures for triangles were not tried. No prior-art search yet:
  custom shapes in boxes are a standard feature of the hardware interface.

## A 32-byte wave packet, 2026-12-27 (orchestrator)

`native/packet_format/`, Sponza, 347,305 packets.

| Format | Bytes in memory | Whole scene | On disk | Pixels off by more than 10/255 | Difference from the original | Same pixels as the triangles, five views |
|---|---:|---:|---:|---:|---:|---|
| Original | 176 | 61.1 MB | not coded | | | 92.21 / 88.39 / 94.66 / 94.18 / 81.35% |
| 30-byte fields, stored as 32 (read by the GPU) | 32 | 11.4 MB | 6.62 MB | 0.18 / 0.05% | 0.014 / 0.010 | 92.21 / 88.37 / 94.66 / 94.18 / 81.32% |
| 26-byte fields | 25.9 | 9.3 MB | 5.51 MB | 0.40 / 0.14% | 0.019 / 0.014 | 92.19 / 88.39 / 94.63 / 94.15 / 81.39% |
| 22-byte fields | 22.5 | 8.1 MB | 4.64 MB | 1.12 / 0.33% | 0.028 / 0.019 | 92.18 / 88.46 / 94.62 / 94.17 / 81.36% |
| 19-byte fields | 19.0 | 6.9 MB | 3.76 MB | 2.06 / 0.66% | 0.042 / 0.031 | 91.72 / 88.46 / 94.27 / 93.57 / 80.81% |
| Sponza as triangles, 16-byte vertices | | 4.65 MB | 1.16 MB | | | |

- Nothing useful was lost at 32 bytes: the packet picture differs from the triangle picture by 0.057 / 0.040 RMSE either way.
- The renderer reads the 32-byte buffer directly (`decode.hlsli`): 1.29 / 1.02 ms at 1280 by 800 and 1.65 / 1.19 ms at 1080p, the same
  as with 176 bytes to within 0.01 ms, over two alternating runs of each. Smaller packets did not make drawing faster, because the time is in the per-pixel
  search, which works on its own short-lived copy.
- Most of the saving is waste in the old layout: phase, tint and the second size carry nothing on this scene, the tangent can be rebuilt
  from the normal because both sizes are equal, and 17,517 uv rectangles serve all 347,305 packets.
- Packets remain larger than the triangles they stand for: 2.4 times in memory and 4 to 6 times on disk, coded the same way (sorted,
  differenced, deflated). The case for them is not storage of a mesh.
- Limits: one scene, whose packets are round and carry no curvature or wave phase; elongated packets need about 2 more bytes and curved ones more. The
  sizes other than 32 bytes were scored by decoding back to floats, not on the GPU. Colour compared on two views, direct light only.

## Support maps in ray-tracing hardware with physics and a moving camera, 2026-12-27 (orchestrator)

`native/dxr_support/moving.cpp`. Replaces the leads quoted from the still-camera test above.

Setting: RTX 5080, DirectX 12, 1280 by 800, about 2.4 million rays a frame (camera, sun shadow, one random bounce; a floor found without tracing).
Bodies collide and are stirred by the physics of `wild/unique-morph.html`, ported to `physics.hlsl` (two steps of 1/120 s a frame; pair and
contact counts within 1% of the page at 16,384 bodies). The camera flies from outside the arena down to the pile in 240 frames. Motion is
bit-identical for every row. Far, near: mean over the first and last third of the flight. Update and trace only; physics is separate.

| 1280 by 800 | 4,096: far / near / mean | 16,384: far / near / mean | 65,536: far / near / mean | Worst frame at 65,536 | Depth error at 65,536 | Peak memory at 65,536 |
|---|---:|---:|---:|---:|---:|---:|
| Support maps, medium search | 1.04 / 0.91 / 1.01 | 1.09 / 1.02 / 1.08 | 1.32 / 1.29 / 1.35 | 1.7 | 2.6 mm | 21 MB |
| Support maps, fine search | 1.27 / 1.07 / 1.21 | 1.32 / 1.22 / 1.32 | 1.61 / 1.56 / 1.63 | 2.0 | 0.5 mm | 21 MB |
| Triangles, one pixel, coarse off screen, 32 trees | 0.91 / 1.01 / 1.03 | 0.92 / 1.40 / 1.20 | 1.15 / 2.36 / 1.85 | 3.0 | 40.8 mm | 494 MB |
| Triangles, one pixel, coarse off screen, 8 trees | 0.66 / 0.79 / 0.77 | 0.78 / 1.37 / 1.12 | 1.02 / 2.30 / 1.77 | 3.8 | 40.4 mm | 507 MB |
| Triangles, one pixel, coarse off screen, one tree | 0.76 / 0.75 / 0.80 | 0.85 / 1.30 / 1.15 | 1.14 / 2.55 / 1.97 | 11.0 | 40.4 mm | 555 MB |
| Triangles, one pixel, 32 trees | 0.81 / 1.59 / 1.24 | 0.94 / 2.75 / 1.91 | 1.16 / 4.22 / 2.74 | 6.0 | 40.8 mm | 940 MB |
| Triangles, half a pixel, coarse off screen, 32 trees | 1.33 / 1.05 / 1.28 | 1.83 / 2.30 / 2.24 | 2.27 / 4.10 / 3.37 | 6.4 | 20.6 mm | 979 MB |
| Triangles, two pixels, coarse off screen, 32 trees | 0.58 / 0.68 / 0.65 | 0.64 / 0.96 / 0.87 | 0.84 / 1.51 / 1.20 | 1.9 | 62.9 mm | 269 MB |
| Triangles, 80 a body, 32 trees | 0.57 / 0.56 / 0.57 | 0.84 / 0.85 / 0.85 | 2.06 / 1.84 / 1.94 | 2.7 | 32.9 mm | 356 MB |
| Triangles, 320 a body, 32 trees | 0.84 / 0.84 / 0.85 | 1.90 / 1.84 / 1.87 | 5.67 / 5.55 / 5.60 | 6.4 | 13.2 mm | 1403 MB |

"Coarse off screen": bodies outside the view, with a margin, get at most 80 triangles. "32 trees": the bodies are split into 32 groups in space, all
refitted each frame and one rebuilt each frame with fresh detail levels. "One tree": rebuilt every 30 frames.

What it says
- Against the best triangle layout at one pixel of error, support maps cost 1.3 times more on average at 4,096 bodies, are level at 16,384
  (1.08 against 1.12 ms) and cost 1.3 times less at 65,536 (1.35 against 1.77 ms). Near the pile they are 1.3 times ahead at 16,384 and 1.8
  times at 65,536; from far off triangles are ahead at every count.
- At 1920 by 1080 the mean is 1.88 against 1.76 ms at 16,384 bodies and 2.33 against 2.81 ms at 65,536: more pixels favour triangles.
- Coarse detail off screen, which the first test left out, cuts the triangles' time by 17% to 40%. **The 1.8 and 2.5 times leads of the first test were partly
  a weak baseline; quote this test in its place.**
- Physics, the same on both sides, costs 0.9, 2.1 and 6.9 ms. With it the whole frame differs by 5% at 65,536 bodies.
- What stays in support maps' favour at every count: depth error of 2.6 mm against 11 to 41 mm, 1 to 21 MB against 134 to 555 MB, and no
  frame spikes (worst 1.7 ms at 65,536, against 3.0 to 11.0 ms for the triangle layouts).

What it does not say
- Choosing detail levels, sorting body lists and allocating trees for the triangles runs on the processor and is not charged.
- The reference is the support function at a tighter tolerance, so the error lead is by construction.
- The pile is squeezed hard: touching bodies overlap by 20 to 24 mm on average (radius about 400 mm), as on the page, which uses the same four solver passes.
- One flight, one GPU, one kind of shape, one run of the full table; the main rows were run two or three times and agree within 5%.

## Audit of hand-offs 71 and 72, 2026-12-27 (orchestrator)

**71, `native/wave_fast/`** (rebuilt from source, one run; full-frame times within 1.5% of the hand-off). Morton order, 64-byte records and a depth
pass that brackets each tile bring wave-blended packets on Sponza, direct sun and shadow on both sides, from 1.31 to 0.99 ms in the courtyard and 1.03 to
0.80 in the colonnade (1280 by 800), 1.66 to 1.26 and 1.20 to 0.98 (1080p). Against native triangles: 5.7 to 6.2 times, was 7.0 to 8.1; without the
shadow pass 8.2 to 9.2. Scores against the triangle picture on five views move by 0.01 points at most; 99.88% to 99.93% of pixels within 1 cm of the unchanged
renderer. The flat-pixel shortcut gains nothing overall. Assumes zero phase; Sponza only.

**72, `resonant/living-world.html?triParity=1`** (re-run once in the app's browser; plus one temporary variant). The all-systems scene drawn by a triangle
renderer: rasterised first visibility, marching cubes, sorted blending, a probe grid, screen-space reflections and refraction, a rasterised caustic map.

| | 1280 by 800 | 1920 by 1080 | RGB RMSE, five views | Flicker, scene moving, 8 by 8 | Memory, 800p |
|---|---:|---:|---:|---:|---:|
| Ours | 1.90 ms | 2.75 ms | 0.1012 | 0.0067 | 82 MB |
| Triangles, fine meshes | 0.92 ms | 1.38 ms | 0.1042 | 0.0086 | 95 MB |
| Triangles, coarse meshes | 0.98 ms | 1.38 ms | 0.1086 | 0.0088 | 94 MB |
| Triangles with our light grid | 1.25 ms | 1.70 ms | 0.1142 | 0.0090 | 96 MB |
| Reference against itself (two halves) | | | 0.0373 | 0.0047 | |

The timer steps by 0.066 ms. The reference uses our shape definitions. Ours is closer on three views, triangles on two, the off-screen one included. Orchestrator's variant,
each effect switched off: the page's isolated reflection score is not valid (both renderers read light caches filled with bounced light on, the reference does
not; ours scores better without reflections on four of five views). Inside the full scene, reflections lower the whole-picture error on both sides on all
five views; on wet-floor pixels ours is worse with them than without in two views. The triangles' caustic map changes the error by 0.0006 or less; ours
lowers it by 0.001 to 0.007.

## Faster contact physics, and noise between frames on the all-systems page, 2026-12-27 (orchestrator)

**Physics in `native/dxr_support/`** (`dxr_phys.exe`; RTX 5080, 60 or more frames after settling, timed alone).

| Physics, one frame (two steps), ms | 4,096 | 16,384 | 65,536 bodies |
|---|---:|---:|---:|
| First version (GJK, then EPA for overlapping pairs) | 0.85 | 1.93 | 6.28 |
| Now | 0.16 | 0.31 | 0.93 |
| of which pair search / overlap step / contact solve / rest | 0.06 / 0.03 / 0.04 / 0.03 | 0.08 / 0.06 / 0.10 / 0.07 | 0.22 / 0.15 / 0.38 / 0.18 |

The overlap of two convex bodies is the smallest value of the support function of their difference over all directions. The old route built a
polytope to find it, three quarters of the time at 65,536 bodies. The new one starts each pair from its own direction of the step before, kept in a
hash table, and refines it with Newton steps on the sphere; pairs that do not settle in 16 steps fall back to the old route (15 fallbacks in 180 frames at
65,536 bodies). The contact sums are packed two to a 64-bit atomic. This kind of solver is established; no prior-art search was made.

Checks: against an independent double-precision search on the processor (about 6,000 pairs at each count) the new step misses no pair and
reports 1 to 3 extra ones (the old one 180 to 202); its overlap is above the true one by 0.02 to 0.03 mm at the 99th percentile and 0.4 mm at worst (old
0.45 to 0.77 mm, and up to 321 mm at worst). After 920 frames the piles agree with the old solver's: contacts within 0.8%, mean overlap within 4%, no bad values.
Two runs give identical bits. No DirectX debug messages.

The moving-camera test re-run with it (1280 by 800; far / near / mean; replaces the table above; physics separate):

| 1280 by 800 | 4,096: far / near / mean | 16,384: far / near / mean | 65,536: far / near / mean | Worst frame at 65,536 | Depth error at 65,536 | Peak memory at 65,536 |
|---|---:|---:|---:|---:|---:|---:|
| Support maps, medium search | 0.95 / 0.81 / 0.91 | 1.10 / 1.01 / 1.08 | 1.33 / 1.29 / 1.35 | 1.7 | 2.6 mm | 21 MB |
| Support maps, fine search | 1.15 / 0.97 / 1.10 | 1.32 / 1.22 / 1.32 | 1.61 / 1.59 / 1.65 | 2.1 | 0.5 mm | 21 MB |
| Triangles, one pixel, coarse off screen, 32 trees | 0.79 / 0.89 / 0.89 | 0.93 / 1.38 / 1.21 | 1.17 / 2.39 / 1.87 | 2.9 | 40.9 mm | 494 MB |
| Triangles, one pixel, coarse off screen, 8 trees | 0.66 / 0.76 / 0.76 | 0.77 / 1.29 / 1.09 | 1.03 / 2.34 / 1.79 | 3.8 | 40.5 mm | 507 MB |
| Triangles, one pixel, coarse off screen, one tree | 0.68 / 0.74 / 0.76 | 0.83 / 1.31 / 1.13 | 1.15 / 2.57 / 1.99 | 11.2 | 40.4 mm | 555 MB |
| Triangles, one pixel, 32 trees | 0.81 / 1.52 / 1.21 | 0.94 / 2.75 / 1.91 | 1.16 / 4.29 / 2.78 | 6.0 | 40.9 mm | 938 MB |
| Triangles, half a pixel, coarse off screen, 32 trees | 1.33 / 1.05 / 1.28 | 1.80 / 2.13 / 2.12 | 2.27 / 4.10 / 3.38 | 6.4 | 20.6 mm | 978 MB |
| Triangles, two pixels, coarse off screen, 32 trees | 0.57 / 0.66 / 0.64 | 0.63 / 0.94 / 0.82 | 0.84 / 1.51 / 1.20 | 2.0 | 62.9 mm | 270 MB |
| Triangles, 80 a body, 32 trees | 0.56 / 0.54 / 0.55 | 0.84 / 0.83 / 0.84 | 1.93 / 1.83 / 1.88 | 2.6 | 33.0 mm | 356 MB |
| Triangles, 320 a body, 32 trees | 0.86 / 0.82 / 0.85 | 1.92 / 1.87 / 1.89 | 5.54 / 5.39 / 5.46 | 6.2 | 13.2 mm | 1403 MB |

Physics 0.17 / 0.34 / 1.03 ms on both sides. Whole frame, support maps against the best triangle layout: 1.08 against 0.93, 1.42 against 1.43, 2.38 against
2.83 ms. At 1920 by 1080, without physics: 1.56 against 1.24, 1.87 against 1.76, 2.33 against 2.63 ms. The 65,536-body medium-search row was re-timed alone; its first run held one frame of
51 ms from another program. Compiling the tracing shader for shader model 6.6 instead of 6.5 made support-map tracing about 1.3 times slower; only the physics uses 6.6.

**Noise on `resonant/living-world.html`** (`?noise=1`, `resonant/living-noise.js`; 768 by 480, 16 frames, sRGB 0 to 1; clean picture = 32 averaged frames of the
same moment; every version sees the same motion). Jitter = mean second difference of a pixel over time; it holds real motion too.

| | Clean picture's own jitter | Jitter, before -> after | Error against the clean picture, before -> after | Error change per frame, 8 by 8 blocks, before -> after |
|---|---:|---:|---:|---:|
| Overview, moving | 0.051 -> 0.041 | 0.062 -> 0.025 | 0.017 -> 0.022 | 0.0076 -> 0.0071 |
| Among the figures, moving | 0.079 -> 0.059 | 0.087 -> 0.042 | 0.014 -> 0.022 | 0.0058 -> 0.0105 |
| Overview, frozen | 0.0004 | 0.0066 -> 0.0050 | 0.018 -> 0.012 | 0.0040 -> 0.0010 |

Causes: the largest was real motion, not sampling. The water never settled: particle speed 1.20 -> 0.68 m/s and velocity change per step 0.34 -> 0.055 m/s with
figures wading, median particle height 0.22 (squashed on the floor) -> 0.61 m. Its pressure forces were not equal and opposite, it had almost no viscosity, and crowded cells dropped neighbours in
random order. Then bounced light with little memory (most of the frozen noise), caustic photons landing in single texels, and no anti-aliasing. Fixes: a weakly compressible SPH step in two half
steps, light blend 0.07, caustic blend 0.5 with a 7 by 7 filter, temporal anti-aliasing with exact motion for the jointed figures only. All established methods.

Reading. Jitter falls 2.0 to 2.4 times. Smoothing the picture also removes some real fast sparkle and lags behind the water, which has no motion vectors, so in motion the error against a clean
picture rises, most among the figures. After a wall opens the light reaches the same error sooner than before (0.034 against 0.043 after seven frames) after a worse first three. Cost: 1.97 -> 2.23 ms at 1280 by 800,
3.08 -> 3.34 at 1080p, in steps of 0.066. Off for `?smooth=0`, `?triParity=1` and `?bench=1`, so hand-off 72's figures stand. (Water and glass were given motion later; see the next section.) Not done: the triangle renderer with the calm water, viewers.

### Water and crystals followed by the smoothing, and a walking bug (2026-12-27, orchestrator)

`resonant/living-world.html`, `?noise=1`; 960 by 600, 24 frames, clean picture = 64 averaged frames of the same moment, one run each, sRGB 0 to 1. Measured on the committed version, without the second
agent's uncommitted reflection changes. The noise test now splits its scores by what a pixel shows (stone, water, crystal, figure) and can start at a later time.

**The figures' stride rate grew with time.** The walking phase was time multiplied by a rate that depends on the current speed, so its slope grew with the clock: intended about 2 to 5 rad/s, up to
16 to 30 after one minute and 49 to 118 after five. The legs flailed, stirred the water, and undid the smoothing. The phase now follows the distance walked (closed form for the ellipse, 2.3 to 3.3 rad/s at any time).

| Jitter of the shown picture | At the start | After 1 minute | After 5 minutes | Among the figures, after 5 minutes |
|---|---:|---:|---:|---:|
| As committed before (old walk, old smoothing) | 0.030 | 0.038 | 0.064 | 0.092 |
| Now | 0.031 | 0.031 | 0.035 | 0.063 |
| Clean picture's own, now | 0.042 | 0.044 | 0.047 | 0.076 |

**Lag.** Error against the clean picture, all rows with the fixed walk. "None" has everything on except smoothing of the picture; what the smoothing adds to it is the lag.

| | None | Before | Now | Added by smoothing, before -> now |
|---|---:|---:|---:|---:|
| Overview | 0.0152 | 0.0198 | 0.0167 | 0.0046 -> 0.0015 |
| Overview, water pixels only | 0.0205 | 0.0289 | 0.0231 | 0.0084 -> 0.0027 |
| Among the figures | 0.0170 | 0.0219 | 0.0181 | 0.0049 -> 0.0011 |
| Crystal and wet floor | 0.0179 | 0.0207 | 0.0185 | 0.0027 -> 0.0006 |
| Overview, camera turning | 0.0182 | 0.0224 | 0.0195 | 0.0042 -> 0.0013 |

Error change per frame on the overview 0.0191 -> 0.0154 (none: 0.0146). Jitter with the scene frozen 0.0043 -> 0.0033. When a wall opens the error is lower than before in every frame. Time, both versions in
one session: 2.23 -> 2.16 ms at 1280 by 800 and 3.28 -> 3.15 at 1080p, the same within one timer step (0.066). Memory: 72 KB more.

What did it, on the overview's water pixels (before 0.0304): following the water's particles 0.0290, which is little, because what is seen on water is waves and refraction and these do not travel with the particles;
weighing new samples by distance to the pixel centre, trusting the new frame more where the old picture falls outside its neighbourhood, a narrower clip and a larger share of new picture on water do the rest.
Crystals follow their exact motion (crystal pixels 0.0168 -> 0.0140 from that alone). Tried and removed: finding where the same floor point was seen through last frame's surface (0.0303, no better than the particles; the caustics on
the floor change shape too), and blending the water volume over time along its own motion (4% to 7% less jitter in the clean picture). All of this is established temporal anti-aliasing practice.

Reading. About 70% to 80% of the added lag is gone at no measurable cost, and the page stays as calm after five minutes as at the start. Jitter at the start is no lower than before (0.030 -> 0.031), because less real motion is
blurred away; most of the water error that remains is there without any smoothing. Not done: viewers, the triangle renderer with the fixed walk. The walk fix is not behind a switch, so it changes the pictures of `?triParity=1`,
`?swapStudy=1` and `?bench=1` slightly for both sides; hand-offs 72 and 74 were measured with the old walk near the start of the clock.

## Audit of hand-offs 73 to 76, 2026-12-27 (second agent; every harness re-run once by the orchestrator, plus temporary variants)

RTX 5080, app browser pane, one run each. The timer steps by about 0.066 ms. The first flicker table below shared the GPU with another page while its pictures were traced; its timings were taken before that.

**73, light grid history (`resonant/bit-radiance.html?flicker=1`, `?settle=1`). Reproduces to every printed digit, times within one step.** The grid no longer throws history away near changed bricks.
Twelve moving slabs, still lights, 320 by 200, 384-path reference:

| Row | Rays | Error | Flicker per pixel | Flicker 8x8 | 800p / 1080p ms |
|---|---:|---:|---:|---:|---:|
| Grid, new default | 8 | 0.0274 | 0.0028 | 0.0020 | 0.79 / 0.98 |
| Grid, as before | 8 | 0.0324 | 0.0185 | 0.0161 | 0.79 / 0.98 |
| Triangle tree, proxy | 8 | 0.0290 | 0.0031 | 0.0022 | 1.05 / 1.25 |
| Triangle tree, full | 8 | 0.0280 | 0.0029 | 0.0021 | 1.18 / 1.38 |
| Triangle tree, full | 32 | 0.0273 | 0.0020 | 0.0012 | 1.57 / 1.84 |

So 9.4 times more flicker than the 32-ray tree becomes 1.4 times, and level with it at equal rays. The price is slower settling. When a wall opens the grid needs 13 frames to settle by 90%, triangle rays 5; after a lantern jump 16 against 16.
The hand-off's moving-lantern test looks bad for the new default (error 0.058 against 0.027 for the softer rule), but it moves the lantern 0.25 m a frame, about five times the page's fastest. At 0.048 m a frame (orchestrator's variant)
the two are 0.0186 and 0.0179, triangles 0.0174 to 0.0177. The new default is sound.

**74, which of our parts help a triangle renderer (`resonant/living-world.html?swapStudy=1`, `?triParity=1`). Figures reproduce; the reading changes.** Error is RGB RMSE over five views against 72 paths a pixel (noise floor 0.037).

| | 800p / 1080p ms | Error, as handed off | Unseen views | Water read as the mesh reads it | Same, and caustics from the real water surface |
|---|---:|---:|---:|---:|---:|
| Triangles, all jobs | 1.05 / 1.51 | 0.0995 | 0.0941 | 0.0966 | 0.0941 |
| + our caustics | 1.05 / 1.51 | 0.0968 | 0.0921 | 0.0928 | 0.0949 |
| + our water | 1.12 / 1.64 | 0.0939 | 0.0918 | 0.0982 | 0.0955 |
| + split reflections | 1.12 / 1.64 | 0.0962 | 0.0877 | 0.0934 | 0.0910 |
| + our bounced light | 1.25 / 1.77 | 0.1070 | 0.1056 | 0.1050 | 0.1035 |
| + our translucent packets | 1.31 / 1.90 | 0.0988 | 0.0963 | 0.0961 | 0.0936 |
| Best mix (caustics, water, split reflections) | 1.12 / 1.64 | 0.0876 | 0.0828 | not picked | not picked |
| Ours, all five | 1.90 / 2.82 | 0.0942 | 0.0951 | 0.0991 | 0.1019 |

The last three columns are the orchestrator's temporary variants (accuracy only). Choosing and scoring on the same views is not the problem: the mix keeps its lead on five views it was not chosen on. The reference is.
It reads the water through our own cubic interpolation, and its caustics are our own photon equations with 16 times the photons, including two invented brightness factors (1.45, 1.55), a flat water plane and waves flattened by a quarter.
Read the water linearly between grid points, as the mesh does, and our water is worse than marching cubes; find the real water surface and drop the factors, and our caustics are no better either. Those variants lean towards the mesh, so the truth lies between:
**the gains from our water and caustics are not shown.** The split reflections (screen space where it works, our cones elsewhere) help under every reference, by 3% to 7%, for 0.07 to 0.13 ms. Our bounced light and translucent packets do not earn their time here.
The mix flickers less (0.0071 against 0.0085 on 8 by 8 blocks), scored against the same reference.
In the `?triParity=1` run, at another moment of the simulation, triangles score 0.1034 and ours 0.1061 at 0.98 / 1.38 against 1.90 / 2.75 ms, so which side has the lower error depends on the moment; the earlier "3% to 5% more error" for triangles does not hold.
The isolated reflection test is repaired (ours 0.065, triangles 0.078, 0.39 against 0.13 ms) and the summary prints.

**75, flicker rows and exporter. Reproduces to every printed digit.** Cones flicker 1.31 (4,096 bodies) and 1.50 times (16,384) less per pixel than one ray blended over frames, clamped and denoised, while bodies move, at about half the cost; 1.35 to 1.38 times
on the wide crowd view with the same shapes on both sides at 0.65 of the cost. Close up the unclamped blended ray is level on flicker with half the reflection error, at 1.8 times the cost. When only the camera turns, the undenoised blended ray has the lower error at 4,096 bodies.
`export_browser_ref.mjs` ran once: 31 s, exit 0, 347,305 packets.

**76, the new overlap solver in the browser (`wild/unique-morph.html?narrowBench=1`). Reproduces.** The direction cache packs a 12-bit pair tag and a 20-bit direction into one word, so no 64-bit atomics are needed. Physics 0.52 -> 0.13, 1.18 -> 0.20 and 3.54 -> 0.66 ms at 4,096, 16,384 and
65,536 bodies. All 9,010, 38,376 and 157,090 penetrating contacts of the old route are found, no fallbacks, no NaN. About 5% fewer near-contacts are reported, all pairs that do not overlap. An established kind of solver.
Whole frames with it at 65,536 bodies, 1280 by 800 / 1080p, overview (`?bench=1`): support maps 3.60 / 4.19 ms; triangles by size 2.10 / 2.03, 320 a body 2.69 / 2.69, 1,280 a body 9.04 / 9.04. Physics is 0.66 ms on every row, so both sides gain the same and the
ratio to the two cheaper triangle rows grows from 1.2 to 1.45 times to 1.3 to 2.1 times; against 1,280 a body support maps are 2.2 to 2.5 times faster (was 1.7 to 1.9). At 4,096 and 16,384 bodies triangles with 320 a body are 2.6 to 5.2 times faster.

Not checked: the pictures of the swap rows by eye, the unseen views under the changed references, the f32 path, other graphics cards, how piles settle with the browser solver beyond the second agent's 1,000-step run.

## Audit of hand-offs 64 to 68, 2026-12-27 (orchestrator)

RTX 5080, app browser pane, one run each on an otherwise idle card. Every handed-off figure reproduces. Temporary variant pages were deleted afterwards.

**64, drop-in kit (`resonant/bit-kit/`).** `?bench=1`: triangles 0.131 / 0.131 ms, with the light grid 0.459 / 0.524, with volumetrics 0.983 / 1.114, with both 1.343 / 1.507 ms at 1280 by 800 / 1080p; 27.07 MB; no errors.
The handed-off page has no accuracy test, so the light module was run alone against scenes with known answers (sky only, no sun, 160 steps, values in the kit's own units):

| Scene | Kit | Exact |
|---|---:|---:|
| Open floor, four points | 1.106 to 1.107 | 1.108 |
| Sealed room under a bright sky, four points | 0 | 0 |
| Black wall 0.5, 1.2, 2.7, 5.7, 8.7 m away | 0.485, 0.590, 0.688, 0.823, 0.913 | 0.581, 0.619, 0.696, 0.828, 0.922 |
| Black pit open at the top, three points | 0.235, 0.206, 0.200 | 0.246, 0.212, 0.208 |
| Same pit, albedo 0.8, bounce feedback 1 | 0.576, 0.549, 0.566 | 0.601, 0.568, 0.592 |
| Same pit, default feedback 0.82 | 0.444, 0.411, 0.427 | 0.601, 0.568, 0.592 |

So the module is sound: no leak through 0.4 m walls, 1% to 5% low, and 17% low half a metre from a wall. Its default bounce feedback of 0.82 makes bright rooms 26% to 28% too dark; pass `multiBounceFeedback: 1` for correct light.
Sun, sky and emissive colours are irradiance (pi times radiance), which the guide did not say; the playground draws its sky about 2.3 times brighter than it lights the scene. The volumetric module was not tested against an exact answer here. Not tested: the Babylon.js material step, other browsers, large meshes.

**65, clouds (`resonant/bit-clouds-game.html?ablate=1`).** Reproduces (29.55 / 25.62 / 26.28 dB). Two variants: six unseen views (camera turned, other times, other sun directions), and a baseline whose octave, ambient and fire gains are fitted to the reference by least squares.
RGB RMSE:

| View | Cones (ours) | Beer-powder, tuned | Froxel grid | Beer-powder fitted to this same view |
|---|---:|---:|---:|---:|
| Sunlit cloud | 0.033 | 0.056 | 0.052 | 0.050 |
| Fire and ash | 0.053 | 0.094 | 0.086 | 0.079 |
| Canyon | 0.049 | 0.096 | 0.088 | 0.086 |
| Six unseen views | 0.031 to 0.046 | 0.045 to 0.092 | 0.049 to 0.081 | not fitted there |

The lead over the better baseline is 1.6 to 1.8 times on the three scenes and 1.2 to 2.6 times on the unseen ones, and it survives a baseline fitted to the very picture it is scored on (1.5 to 1.8 times). Gains fitted to one view do worse than the tuned ones on unseen views. This is the best supported of the five hand-offs.
Two cautions. The row called "strictly published" shares our own sky, ground and fire terms, so call it "our implementation of". On the two fire scenes error rises again from 8 bounces to 12, although the reference traces 12, and on the sunlit one it keeps falling; so 8 is partly a lucky match.

**66, native crossover (`native/dxr_crossover/`).** Rebuilt from source, 26 s, exit 0.

- Break-even ray counts with one of 60 chunks changed: 0.15 million rays a frame against a refit, 0.52 million against rebuilding that chunk, 0.97 million against rebuilding everything (0.99 handed off). The grid is cheaper below them, at about 5 times the error (0.0187 against 0.0035).
- The row owed since the last audit, hardware rays with the building fixed and the boxes as instances, is now measured: 0.114 / 0.177 ms at 2.71% / 1.76% error (8 / 32 rays) against the hybrid's 0.109 / 0.137 ms at 3.28% / 2.78%.
**So hardware at 8 rays costs less than the hybrid at 32 and is more accurate.** The hybrid's 1.9 times holds only when the moving parts cannot be instanced (0.202 / 0.264 ms).
- Hard discs overtake shaded triangles at 2.1 million primitives at 1280 by 800 (3.4 million against unshaded ones), never at 1080p. No level of detail or culling on either side.

**66, kilometre grid (`resonant/clipmap-world.html`).** Reproduces: RGB RMSE 0.044 (courtyard) and 0.025 (valley), from 0.076 and 0.074 before the fix to the coarse grids; 3.61 / 6.70 ms, flight peak 4.59 / 8.19 ms.
There is now a baseline: four nested probe grids traced against the same data with the same number of rays, 0.060 and 0.029 at 1.91 / 3.20 ms. The fix was tuned on the two views it is scored on, so ten unseen views were scored:

| Ten unseen views | Mean RGB RMSE | Four grids lower on |
|---|---:|---:|
| Four grids, after the fix | 0.027 | |
| Four grids, before the fix | 0.040 | 9 of 10 |
| Four nested probe grids, equal rays | 0.036 | 9 of 10 |
| Finest three grids | 0.033 | 7 of 10 |

The fix is real, the fourth grid now helps on average, and the lead over the probe grid holds. The price: bounced light alone costs 2.03 ms against 0.33 ms, and the whole frame about twice the probe grid's. "Equal rays" is for the accuracy table only.
Three grids are still better on two courtyard views and one flight view, so four are not better everywhere. Opening a wall lifts interior light by 11.9% against the reference's 9.5% (5.3% before).

**67 and 68, two paper drafts (`papers/`, not committed).** The figures match the runs. Not ready to submit:

- Both print the owner's name and email address; neither says how much of the work was done by AI agents.
- Draft 68 (light grid against hardware): the abstract and conclusion say the hybrid is 1.30 times faster than instanced hardware at 32 rays, and leave out that 8-ray hardware has both lower time and lower error than the 32-ray hybrid (it is only in a figure caption). The break-evens appear without the 5 times error.
"Improving strictly over three grids" does not hold on unseen views. "The literature lacks" has no search behind it. "Zero external downloads" is wrong: Sponza is not in the repository.
- Draft 67 (clouds): "published" baseline as above; the unseen views and the fitted baseline belong in it.
- References: 18 of 22 checked were found in OpenAlex. Not found there, which is not proof of error: Majercik 2019, Sannikov 2023, Halen 2021, Woodcock 1965. The GI-1.0 report has more authors than listed (arXiv 2310.19855). Halen 2021 is a real talk but its authors are Halen, Brinck, Hayward and Bei (EA SEED page); the draft lists Stachowiak and leaves out Brinck and Bei.
- Neither has been compiled with TeX.

### Bands, tears and flicker in the drop-in kit, 2026-12-27 (orchestrator, after the owner saw them)

`resonant/bit-kit/`, RTX 5080, one session. Three faults, all fixed.

- **Bands in smoke.** The final march was bound to the mask without its one-cell border, so smoke was cut at cell faces; the mask also left out thin smoke the lookup still returned. Now the bordered mask is used and the thinnest smoke fades to zero.
- **Tears.** The march advanced by a small distance past each cell face. Rays running along a grid plane could stall or step back. It now walks whole-number cells.
- **Flicker in the bounced light.** Any sample touching a changed brick dropped its history, so moving boxes left raw 8-ray noise around them (the fault of hand-off 73). It was not the fire: the light module had no fire input. The brazier's embers also pulsed under effects without a fire.

| | Before | After |
|---|---:|---:|
| Hard steps against an exact march, 16 camera heights: torch / clouds / volcanic / mist | 1,706 / 110 / 981 / 1,624 to 2,324 | 7 / 0 / 47 / 0 |
| Largest step, of 255 levels | 28 / 12 / 8 / 73 | 1.8 / 0.5 / 2.4 / 0.9 |
| Pixels off by more than 24 levels, 160 views on grid planes at 1280 by 800 | 72,488 | 0 |
| Views with thin lines, 22 a preset: torch / clouds / volcanic / mist | 6 / 0 / 5 / 16 | 2 / 0 / 0 / 7, the same lines as in the exact march (scenery) |
| Flicker of the bounced light, boxes moving / still (mean second difference between frames on 8 by 8 blocks, of 255) | 3.30 / 0.42 | 0.057 / 0.049 |
| Error of the light around moving boxes against a converged still | 3.65 | 0.73 (0.66 at a blend of 0.03, the least tried) |
| Frames to 90% / 97% after four wall openings | 2 / 11 | 2 / 4 |
| Frames to 90% after a jump of the sun | 6 | 24 |
| Smoke, ms at 777 by 949: torch / clouds / volcanic / mist | 0.92 / 0.85 / 1.05 / 1.44 | 0.92 / 0.85 / 1.05 / 1.57 |

The flicker measure is not the one of hand-off 73 and the figures cannot be compared. Repeating the ray directions every 4 to 16 frames cut slow wobble but biased the light two to four times more, and was dropped. Tried with one scene and one camera for flicker. The older cloud pages use the bordered mask but still have the old stepping, so thin tears are possible there; not checked.

### Smoke, fire and scene light each other in the drop-in kit, 2026-12-27 (orchestrator, at the owner's request)

`resonant/bit-kit/`, RTX 5080, 1280 by 800, one session, one run a row. Before, the fire lit only its own smoke, smoke ignored walls and boxes, and surfaces ignored smoke. Now: the scene's shadow map cuts shafts in the smoke; smoke dims the sun on surfaces; the light grid's rays are dimmed by smoke and pick up its scattered light; surfaces and sky seen from open air light the smoke; the fire is reduced on the GPU to four soft lights that light surfaces with shadows from the wall grid. Button "Smoke and Scene Linked", `?link=0`; slider "Sun and Sky".

Fire light on 48 surface points per row, against 4,096 rays a point marched through the volume and the wall grid (light arriving directly from the flames only, not the glow of smoke lit by them):

| Preset, two moments | Facing the fire: exact / ours | Floor: exact / ours | 4 m up, facing down: exact / ours | Correlation |
|---|---|---|---|---|
| Torch | 0.159 / 0.143, 0.139 / 0.125 | 0.036 / 0.027, 0.033 / 0.020 | 0.077 / 0.078, 0.065 / 0.064 | 0.93 to 0.995 |
| Volcanic | 0.134 / 0.146, 0.076 / 0.086 | 0.041 / 0.036, 0.027 / 0.027 | 0.052 / 0.044, 0.027 / 0.023 | 0.81 to 0.97 |

A first version dimmed each light as if it came from the middle of the flames and gave 0.6 of the torch and 0.1 of the volcanic light. The smoke's shadow on surfaces is within 0.004 to 0.009 of an exact march on average, 0.23 at worst.

| Preset | Frame before the change, ms | Now, linked, ms |
|---|---:|---:|
| Torch / clouds / volcanic / mist | 1.38 / 1.31 / 1.51 / 2.23 | 1.84 / 1.57 / 2.03 / 2.62 |

Memory 27.1 to 29.1 MB.

- **Sky.** Smoke took about three times (pi) more skylight than surfaces did, which washed out the shafts. Both now read the same sky. The darkest 5% of the fog falls to 0.53 of its unshadowed brightness (0.64 before), 0.40 with a sun at 25 degrees and denser mist (0.56 before).
- **Flicker with everything frozen, not linked / linked, of 255 levels:** volcanic 0.024 / 0.125, mist 0.017 / 0.021. The volcanic noise comes from few rays meeting the bright core. Capping a ray removes it but takes 24% to 52% of the bounced light there, so it is not used.
- Not measured: the bounced light under smoke, and the shafts themselves, against a path tracer; other scenes; a second fire. The established parts (shadow-mapped shafts, point lights standing in for a flame) were not searched for prior art; no novelty is claimed.

### Dim firelight on the floor fixed in the drop-in kit, 2026-12-27 (orchestrator, at the owner's request)

`resonant/bit-kit/`, RTX 5080. **This replaces the firelight table of the entry above.** That reference stopped rays at the 19 cm blocks of the light grid, which are fatter than the bowl, and overstated light in dense flames. The new one marches 4,096 rays a point through the volume and stops them at the scene's 7,126 nearest real triangles. Scored on the floor at 2.6 to 8.4 m from the fire, light arriving straight from the flames only.

| Share of the reference, two moments each | Before | After |
|---|---:|---:|
| Torch, floor, mean | 0.68, 0.51 | 0.86, 0.84 |
| Torch, floor 2.6 m from the middle | 0.00, 0.00 | 0.83, 0.78 |
| Volcanic, floor, mean | 0.54, 0.54 | 0.97, 0.99 |
| Volcanic, floor 2.6 m from the middle | 0.05, 0.03 | 0.84, 0.86 |
| Correlation on the floor, torch / volcanic | 0.64, 0.46 / 0.19, 0.22 | 0.89, 0.86 / 0.96, 0.93 |
| Points 1.8 m up facing the fire, torch / volcanic | 0.87, 0.85 / 0.95, 1.07 | 1.00, 0.99 / 1.08, 1.13 |
| Colour, red / green / blue, worst case | 0.73 / 1.25 / 2.22 | 1.06 / 1.15 / 1.21 |

Causes, in order of size: four lamps standing for the flames were each fully seen or fully hidden by the bowl; the blocks make the rim about 14 cm too tall; the light had the colour of the hidden hot core. Now each cell of the 48 x 24 x 48 grid looks at the flames along 4 by 7 lines and keeps direction, strength and colour; a line may cut 0.85 of a block before it counts as blocked.

| Frame at 1280 by 800, ms, old and new alternated | Before | After |
|---|---:|---:|
| Torch / clouds / volcanic / mist | 1.84 / 1.57 / 2.03 / 2.62 | 2.16 / 1.51 / 2.36 / 2.62 |

Memory 29.1 to 29.9 MB. Flicker with everything frozen, of 255 levels: torch 0.091 to 0.084, volcanic 0.136 to 0.140.

- What did not help: more lines per lamp (1, 3, 5), eight lamps instead of four.
- Still low: the torch floor, by about 15%. The volcanic light is up to 13% too strong facing the fire, and its blue 21% too strong.
- The second agent's critique, written against the lamp version, named the lamps' overlap, lines spread only sideways and softening near the fire. The first two fit what was found; its third part of the fault (dark cells bleeding out of the stone base) was not seen: near the bowl the drawn floor is brighter than the value at the point itself.
- One scene, one bowl. The 0.85 was chosen on these same points.

### The two paper drafts checked, 2026-12-27 (orchestrator)

`papers/volumetric-bit-mip/` (clouds) and `papers/bit-surfel-dxr/` (light grid against hardware), both read in full. Not committed: they carry the owner's name and the owner has not read them.

- **Figures.** Every decimal figure was searched for in the drafts' raw result files by script; those not found there were read as settings, derived ratios or audit figures, and the main ratios were recomputed. No wrong measurement was found. The second agent's corrections from hand-off 77 are in the LaTeX, the web copy and the PDF.
- **Wrong mathematics, fixed.** The cloud draft said that squaring an interpolated square root of the sun's transmittance avoids darkening because the root has "half the curvature". It does not. Halfway between two cells the result is exactly the mean of interpolated transmittance and interpolated optical depth.
- **Weights.** The 14 "exact Voronoi" phase weights are 2% to 4% off:

| | Forward axis | Forward diagonal | Side axis | Back diagonal | Back axis |
|---|---:|---:|---:|---:|---:|
| In the shader and the draft | 0.44536 | 0.09664 | 0.02497 | 0.01484 | 0.00885 |
| Integrated over 32 million directions | 0.45355 | 0.09388 | 0.02596 | 0.01448 | 0.00918 |

  The draft now prints both. The effect on the error has not been measured.
- **Overstated, fixed.** "Independent audit" is now a re-run by a second AI agent in the project; cache residence and the causes of the 64-bit slowdown, of the 12-bounce rise and of the disc crossover are no longer stated as facts; the flicker lead is given as 14% to 17% below froxels; multiples against path tracing are gone.
- **Gap now disclosed.** The crossover test charges the hardware for rebuilding every touched chunk, although the draft's own second test handles openings with a per-hit test on a fixed building and a 0.040 ms top-level update. That set-up was not swept and would move the break-evens towards hardware. The re-run's smaller static lead for hardware (2.4 to 3.2 times, against 3.5 to 3.8) is now stated too.
- **References.** All were found in OpenAlex, on the course pages or in other catalogues, except that Radiance Cascades is a work-in-progress manuscript, not an ExileCon talk (fixed), and the Horizon clouds talk was not separately confirmed.

Not checked: compiling with TeX (none installed), the figure scripts, prior art on either combination. No email address or local path is in the text or metadata of either PDF.

## Kilometre grid at half the frame time, 2026-12-27 (orchestrator)

`resonant/clipmap-world.html`: bounced light is traced once per block of 4 by 4 pixels, blended over frames and spread back to full size along edges (`resonant/clipmap-gi-lowres.js`). RTX 5080; error is RGB RMSE against 256 paths a pixel, 12 views at 1280 by 800.

| | Full resolution | Nested probe grids | One trace per 4x4 block (now the default) |
|---|---:|---:|---:|
| Mean error, 12 views (no bounced light: about 0.24) | 0.0347 | 0.0406 | 0.0343 |
| Courtyard, 1280 by 800, ms | 4.58 | 2.10 | 2.22 |
| Valley, 1280 by 800 | 5.08 | 2.23 | 2.41 |
| Courtyard, 1080p | 8.86 | 3.82 | 4.14 |
| Valley, 1080p | 10.02 | 4.05 | 4.46 |
| Error in flight at 60 m/s | 0.0332 | 0.0345 | 0.0305 |
| Change of error between frames in flight | 0.0252 | 0.0209 | 0.0210 |

- The tracing step falls from 2.63 to 0.28 ms in the courtyard. The whole frame costs 6% to 10% more than the probe grids, where it used to cost about twice as much; the probe grids are still slightly more accurate on two of the twelve views.
- With a still camera the picture changes by 0.0021 a frame, was 0.0105. At most 0.11% of pixels find no neighbour to borrow from and trace for themselves.
- Also fixed: banded sun shadows, caused by bounding boxes counted as occluders.
- Read with care: neither the probe grids nor the full-resolution path blends over frames; the probe grids are scored with 160 settled rays, which favours them; frame times leave out the scrolling of the grids and differ from earlier sessions. Not measured: how fast light settles after a wall opens. Tracing fewer pixels and spreading them along edges is established practice, not new.

## The drop-in kit against an exact simulation, 2026-12-27 (orchestrator)

`resonant/bit-kit/reference.js` follows light paths through the scene's real triangles and the same smoke, with no grid and no cones. Closed test with a known answer of 1: 0.9997. All scores at 320 by 200, one scene, one instant, plain diffuse colours. "Brightness" is the ratio of totals, "error" the relative RMS.

Bounced light on surfaces without smoke, after each fix in turn:

| | From above: brightness / error | Inside the cloister |
|---|---:|---:|
| Before | 0.697 / 0.405 | 0.52 / 0.56 |
| Samples buried inside walls dropped (2,194 of 8,192) | 0.831 / 0.271 | 0.748 / 0.372 |
| Surface pieces know how much of their cell they cover | 0.933 / 0.18 | 0.903 / 0.289 |
| Sun shadows from the exact pieces | 0.959 / 0.154 | 0.92 / 0.286 |
| Moving boxes read the light of the open air | 0.974 / 0.118 | 0.969 / 0.137 |

With smoke, final code, 1,536 paths:

| | Surfaces, from above | Surfaces, cloister | Smoke, from above | Smoke, cloister |
|---|---:|---:|---:|---:|
| Torch | 0.886 / 1.08 | 0.876 / 0.33 | 0.893 / 1.13 | 1.03 / 0.22 |
| Volcanic | 0.973 / 2.93 | 1.251 / 0.64 | 0.970 / 0.98 | 1.367 / 0.75 |
| Mist | 0.958 / 0.18 | 0.998 / 0.15 | 1.003 / 0.24 | 1.316 / 0.50 |
| Clouds | 0.998 / 0.11 | 0.951 / 0.17 | 0.949 / 0.14 | none in view |

- Clouds were 0.71 / 0.35 before scattering was carried from one frame to the next, which also cut the smoke step (torch, 1280 by 800) from 1.23 to 0.78 ms and the frame from 2.33 to 1.88 ms.
- After a wall opens, the flash at a far hole in the first frame falls from 0.152 to 0.061; near the hole the light settles at about the same speed as before (0.029 against 0.033 away from its final picture after 32 frames).
- Still wrong: smoke seen from inside the cloister is up to 37% too bright; dark smoke just above flames up to twice too bright; thin red lines where walls meet the floor. The fire rows carry reference noise of 0.14 to 0.20 and more on single pixels, so read them as rough.

### Shapes that push the smoke

`resonant/bit-kit/smoke-flow.js`, at the owner's suggestion. A ball, a cube or a shape that changes into cone, cube and octahedron moves through the smoke, by itself or after the pointer. One support function describes each shape and is used both to draw it and to push the air. The smoke stays a formula; a 64 by 32 by 64 grid stores how far each part has been carried and how much was cleared away.

- 0.063 ms a frame for the air (batch of 400 steps), 0.07 to 0.16 ms by timestamps in the live page, 5.8 MB. With no shape and nothing left to settle the step is skipped.
- Stable over 30 s of simulated time in all four effects.
- Limits: the scene's walls do not stop the air; cells are 37.5 cm; the carried distance is capped at 4 m; the air does not push back on the shapes; nothing here is checked against a real fluid simulation. Grid fluids pushed by moving objects are established; no search was made on doing it through support functions.

## Audit of hand-offs 78 to 81, 2026-12-27 (second agent; each re-run once by the orchestrator, plus two temporary variants)

- **80, openings tested per ray in a fixed building** (native): rebuilt from source, every error figure identical, times within a few percent. The ray-tracing hardware is cheaper than the light grid at every number of openings (0 to 60) and every ray budget (58,000 to 1.87 million), at about a fifth of its error: one opening, 58,000 rays, 0.057 ms (0.096 with the top level rebuilt) against 0.142. The shader was read: same rays, same openings, shadow rays included. So the grid's lead when geometry changes holds only for changes that force the hardware to rebuild or refit; an opening that can be written as a formula is not one. The code is not committed yet, because the second agent is extending the same files for shattered geometry (82).
- **78, all-systems scene against a finer water reference**: moment 0 (10 views) reproduces to every digit; the other two moments were not re-run. The reference uses twice the grid but the same smoothing kernel as the simulation, so two variants with another kernel of equal mass were run (temporary copies). Change of error against the triangle renderer:

| Our part in the triangle renderer | Kernel as handed off | Wider kernel | Narrower kernel |
|---|---:|---:|---:|
| Water | -0.0029 | +0.0008 | -0.0032 |
| Caustics | -0.0009 | -0.0009 | -0.0008 |
| Reflections split by roughness | -0.0038 | -0.0038 | -0.0038 |
| Best mix found | -0.0067 | -0.0048 | -0.0068 |
| Bounced light | +0.0108 | +0.0108 | +0.0106 |

  The gain from the reflections holds under every reference, the gain from the caustics too but is under 1%, and the gain from the water depends on how the reference turns particles into a surface: no claim for the water. Best mix 1.18 / 1.64 ms against 1.05 / 1.44 ms for triangles, error 5% to 7% lower. Water and triangle surface are both made from the same simulated particles.
- **81, corrected cone weights** in the cloud method: all twelve rows reproduce. Errors move by -0.0001 to +0.0008, time not at all. The clouds paper's figures stand with the old weights.
- **79, grid walk without tears** on the cloud pages: the `?ablate=1` table reproduces; the 192-view tear test was not re-run.

## Tesla valve without a grid, 2026-12-27 (orchestrator, at the owner's request)

`flow/`: page, shape description, particle solver, measuring page; method, tables and limits in `flow/CONCEPT.md`. RTX 5080, one run each.

| Pressure, hard way over easy way | Re 50 | 150 | 300 | 600 |
|---|---:|---:|---:|---:|
| Full depth (2.1 widths), 14 particles across | 1.10 | 1.59 | 2.12 | 2.29 |
| Experiment (Nguyen et al. 2021, read through a fetched copy) | close to 1 | switching on | about 2 | about 2 |

- Exact checks: plain channel, pressure 0.997 of exact and profile error 0.13% at 32 across; square pipe 0.985 at 20 across; ratio 1.01 at Re 25, where it must be 1.
- Flat flow gives 3.9 at Re 300, about twice the deep value. That is not the sound speed (3.94 with it doubled); at Re 500 the flat value is not settled (4.73, 4.54, 5.58 with 24, 32, 48 across).
- First plan of the channel, with loops open on both sides, gave 1.07 at Re 500: the loops must open downstream. The shape matters more than anything else here.
- Finer check at full depth: 2.23 at Re 300 with 18 across, against 2.12 with 14.

## Pouring water through a Tesla valve, 2026-12-28 (orchestrator, at the owner's request)

`flow/pour.html`, `flow/pour-check.html`, `flow/pour-flow.js`, `flow/pour-scene.js`; tables and limits in `flow/POUR.md`. RTX 5080, one run each.

| Half of the water through, time units | 16 a width | 24 | 28 | 32 |
|---|---:|---:|---:|---:|
| Easy way / hard way | 11.65 / 18.26 | 11.91 / 18.70 | 12.03 / 20.90 | 12.02 / 20.00 |
| Ratio | 1.57 | 1.57 | 1.74 | 1.66 |

At 24 a width: thick liquid (Re 100) did not get half through the hard way in 22 units; without surface tension the ratio is 1.51.

What failed on the way, all caught by the checks:

- Resetting the density of loose water made a splash settle at three times its volume. Density now follows the motion and leans slowly on the counted value.
- Spreading particles evenly everywhere gave 12% pressure error in still water; it now acts only where water moves.
- Surface tension by pulls between neighbours froze drops into crystals; as a pressure step it cancelled itself; as a stress along the surface it shed specks. By curvature, averaged over neighbours, drops keep their period.
- Density diffusion across the surface made drops swing wider and wider; it now stops short of the surface. A little energy is still fed in (see the limits).

## Audit of hand-off 82, bent and shattered geometry, 2026-12-28 (second agent; rebuilt from source, run twice by the orchestrator, plus three temporary variants)

`native/dxr_crossover/`, test `test1_bent_shattered`, RTX 5080. Building in 60 parts; both sides pay for moving the triangles, the hardware then rebuilds or refits its trees, the grid refills its cells from the moved triangles and relights. All error figures are identical to the hand-off; the handed-off times reproduce, median difference 0.5%. The shaders were read: the hardware traces its own shadow rays on the moved geometry inside its timing, and both sides share the probe step.

Whole step in ms at 58,000 / 233,000 rays a frame; error is RMSE at 233,000 rays.

| Case | Hardware, rebuild | Hardware, refit | Grid | Error, hardware / grid |
|---|---:|---:|---:|---:|
| Bent, 1 part (4,371 triangles) | 0.357 / 0.393 | 0.194 / 0.228 | 0.272 / 0.417 | 0.0035 / 0.0172 |
| Bent, 1 part (26,051), variant | 0.404 / 0.437 | 0.211 / 0.244 | 0.238 / 0.383 | 0.0035 / 0.0206 |
| Bent, 1 part (346), variant | 0.270 / 0.304 | 0.160 / 0.193 | 0.204 / 0.349 | 0.0035 / 0.0188 |
| Bent, 8 parts | 0.422 / 0.457 | 0.223 / 0.257 | 0.324 / 0.467 | 0.0075 / 0.0189 |
| Bent, all | 0.582 / 0.618 | 0.299 / 0.335 | 0.427 / 0.529 | 0.0102 / 0.0566 |
| Shattered, 1 part (4,371) | 0.347 / 0.385 | 0.245 / 0.283 | 0.343 / 0.489 | 0.0034 / 0.0163 |
| Shattered, 1 part (26,051), variant | 0.388 / 0.424 | 0.413 / 0.479 | **0.282** / 0.428 | 0.0051 / 0.0530 |
| Shattered, 1 part (346), variant | 0.278 / 0.317 | 0.181 / 0.219 | 0.230 / 0.376 | 0.0035 / 0.0189 |
| Shattered, 8 parts (61,460) | 0.420 / 0.466 | 0.527 / 0.666 | 0.442 / 0.584 | 0.0040 / 0.0266 |
| Shattered, 8 parts (38,585), variant | 0.404 / 0.449 | 0.429 / 0.502 | 0.401 / 0.541 | 0.0059 / 0.0525 |
| Shattered, 8 parts, pieces 3 times farther, variant | 0.418 / 0.470 | 1.306 / 2.162 | 0.457 / 0.605 | 0.0046 / 0.0235 |
| Shattered, all | 0.622 / 0.730 | 0.738 / 1.095 | 0.620 / 0.712 | 0.0103 / 0.1053 |
| Shattered, all, pieces 3 times farther, variant | 0.624 / 0.749 | 3.187 / 8.464 | 0.658 / 0.753 | 0.0100 / 0.0853 |

Reading: "hardware wins or ties everywhere" holds for bending; for shattering there is one exception, a single dense part at few rays (break-even against a rebuild at 228,000 rays, at 6 to 10 times the error). On small changes (bent, 1 part) refilling the grid does not lower its error at all: 0.0172 against 0.0170 left alone. Limits: one frame of damage per case, no motion; light arriving near the changed parts is not scored except in the "all" rows, where the scored points no longer lie on surfaces; the grid relights everything each frame, and spreading that over frames was not tried (it would favour the grid by at most 0.02 to 0.29 ms); the variants are one run each.

## Kilometre grid measured again for the paper, 2026-12-28 (orchestrator)

`resonant/clipmap-world.html` with new measuring code (`oncePer4x4Block` rows in `?bench=1`, a three-grid row in `lowStudy`, `settleStudy`). RTX 5080, medians of three runs, value by value; run 1 had disturbed flight times (9.6 ms against 6.5 at 1080p per pixel), runs 2 and 3 agree. Needed because the sun-shadow fix changed the picture and the reference, so the earlier 0.027 / 0.036 / 0.033 no longer apply.

| RGB RMSE against 256 paths, 1280 by 800 | 10 unseen views | All 12 | Per block lower on |
|---|---:|---:|---:|
| Four grids, light per 4 by 4 block | 0.0339 | 0.0343 | |
| Four grids, light per pixel | 0.0342 | 0.0347 | 4 of 10 |
| Nested probe grids (160 rays a probe) | 0.0394 | 0.0406 | 8 of 10 |
| Finest three grids, light per pixel | 0.0401 | 0.0396 | 6 of 10 |
| No bounced light | 0.2298 | 0.2306 | 10 of 10 |

| Whole frame, ms, 1280 by 800 / 1080p | Per block | Per pixel | Probe grids |
|---|---:|---:|---:|
| In flight at 60 m/s, scrolling included | 1.70 / 3.03 | 3.29 / 6.42 | 1.65 / 2.86 |
| Courtyard, still, without scrolling | 2.23 / 4.12 | 4.55 / 9.03 | 2.10 / 3.81 |
| Valley, still, without scrolling | 2.40 / 4.45 | 5.00 / 9.77 | 2.22 / 4.06 |

- So 3% to 10% more frame time than the probe grids, was quoted as 6% to 10% from the still views only.
- **Changed conclusion:** on the two views the coarsest grid was tuned on, three grids now score level with four (27.04 / 30.81 against 26.98 / 30.70 dB). Four are ahead on 6 of 10 unseen views, was 7 of 10.
- Wall opening, courtyard: error 0.0455 in the first frame, 0.0447 after 8 and after 32. The history is discarded when a wall opens. Light that changes without that signal (drifting clouds) was not tested.
- Seen beside the reference picture: dark patches at the feet of piers are stronger than they should be. The reference itself is a little noisy at 256 paths.
- Only the per-block light blends over frames; a probe grid with blending would be a stronger baseline.

## Kilometre grid: black pier feet repaired, 2026-12-28 (orchestrator)

Cause, measured with a diagnostic shader on three courtyard views: of the rays at floor and wall points within 0.35 m of a pier foot, 17% to 45% started inside a voxel already marked solid (none on open floor) and stopped at once; 9% to 38% of the rays there read a cell stored as black. Changes in `clipmap-world-shaders.js` and `clipmap-gi-lowres.js`: (1) a ray that starts in solid may walk up to 3 voxels to get out, finest grid and per-pixel gathers only; (2) the blend into the next grid is 8 voxels wide (2 in height), was 14 (6.4).

| Light relative to the reference, per block, 1280 by 800 | Courtyard | Back view | Close-up of a pier |
|---|---:|---:|---:|
| Lowest 0.35 m of piers and walls | 0.51 -> 0.63 | 0.78 -> 0.92 | 0.61 -> 0.80 |
| Floor within 0.35 m of them | 0.82 -> 0.84 | 0.84 -> 0.88 | 0.86 -> 0.95 |
| RGB RMSE, whole view | 0.0441 -> 0.0361 | 0.0632 -> 0.0585 | 0.0378 -> 0.0344 |

Medians of three runs on the final code (these replace the table of the previous entry):

| RGB RMSE | 10 views | All 12 | Per block lower on |
|---|---:|---:|---:|
| Per block | 0.0333 | 0.0331 | |
| Per pixel | 0.0335 | 0.0334 | 3 of 10 |
| Nested probe grids | 0.0394 | 0.0393 | 8 of 10 |
| Finest three grids | 0.0396 | 0.0385 | 6 of 10 |

- Whole frame, per block / per pixel / probe grids: in flight 1.70 / 3.40 / 1.64 ms at 1280 by 800 and 3.05 / 6.67 / 2.85 at 1080p; courtyard still 2.28 / 4.98 / 2.09 and 4.29 / 9.88 / 3.85. So 4% to 12% more than the probe grids. In a side-by-side run the repair costs 0.01 to 0.07 ms per block and 5% to 17% more trace time per pixel.
- The narrower blend helps the probe grids too: courtyard 0.0608 to 0.0437, so our lead there falls from 2.6 to 1.5 dB.
- Looking up in the courtyard gets worse (0.0688 to 0.0701; probe grids 0.0624 to 0.0663). Seams are unchanged (0.0099 against 0.0120 inside a grid).
- The back view is one of the ten "unseen" views and was used while choosing the repair. Without it: 0.0305 against 0.0355, lower on 7 of 9.
- Tried and dropped: the same walk for the coarser grids and for the cells' own light (leaks through walls: back view 0.063 to 0.094), leaving black cell faces out of the mean (too bright), thinner voxelisation (floors too bright).
- Still wrong: indoor light is too warm because some cells count as sunlit in shadow. Exact sun visibility for the cells removes the tint but darkens walls to about 0.8 of the reference, so two errors partly cancel.

## Kilometre grid: warm indoor light repaired, reference corrected, 2026-12-28 (orchestrator)

**Every earlier score of this page was taken against a faulty reference** (two bounces only; first-hit march of 64 steps, whose failures counted as sky; sun shadow edge about 7 degrees wide and one-sided, shared with the picture). Now: unlimited bounces with Russian roulette, 256 steps, an edge of about half a degree. Earlier and later figures cannot be compared.

Same corrected reference for both versions of the grid, one run at 640 by 400, light per block (probe grids in brackets):

| RGB RMSE | Before | After |
|---|---:|---:|
| Ten views of the study | 0.0404 (0.0478) | 0.0211 (0.0294) |
| Eight views chosen after the work | 0.0643 (0.0740) | 0.0259 (0.0429) |

Grid faults: cells with two surfaces gave the sunlit side's light to the shaded side; faces seen at an angle were dimmed; the same five gather directions in every cell, none lower than 36 degrees above the surface; one bounce pass after a rebuild. Now each direction open to air is lit on its own, directions are hashed per cell, six bounce passes. After a wall opens, relighting started from direct light alone and the room flashed dark (error 0.065 in the first frame); stored light is now kept and one more pass runs in each of the next five frames.

| RGB RMSE | Ten views | All twelve | Eight views chosen afterwards |
|---|---:|---:|---:|
| Four grids, light per 4 by 4 pixels | 0.0214 | 0.0220 | 0.0262 |
| Four grids, light per pixel | 0.0219 | 0.0224 | 0.0270 |
| Four nested probe grids | 0.0294 | 0.0299 | 0.0428 |
| Finest three grids, light per pixel | 0.0339 | 0.0332 | not run |
| No bounced light | 0.2414 | 0.2449 | not run |

The per-block light is closer than the probe grids on all ten views and all eight later ones, by under 5% on some; the probe
grids read the same cells and gained as well. A frame in flight takes 1.73 / 3.08 ms at 1280 by 800 / 1080p against 1.67 / 2.86
for the probe grids; still views included, that is 4% to 12% more. When a wall opens the cells keep their stored light while
they are relit: error 0.039 in the first frame, 0.037 after 32. Interior bounced light rises 14.5% where the reference
rises 18.6%. Still wrong: ceilings, inner corners and places far from an opening are up to about 20% too dark.

- Cost of the change: scrolling 0.116 ms a frame (was 0.083), a frame in flight 1.73 ms (was 1.70).
- Seams: 0.0084 across borders, 0.0107 inside a grid. Flicker in flight: 0.0195 per block, 0.0180 probe grids.
- Two of the ten views (back view, looking up) were looked at during the work. The eight later ones were not.
- Tried and dropped: longer rays, 8 to 64 gather directions (no better than 5), rays starting in the air voxels beside the surface (slightly worse).
- Diagnosis took a wrong turn worth remembering: the grid's "extra" sunlight indoors was partly the reference's missing sunlight.

## Audit of hand-off 84: smoke in moving grids, 2026-12-28 (orchestrator)

`resonant/moving-smoke-grids.html` (second agent): 32,768 smoke particles from three moving emitters, lit in three 64 by 64 by 64 boxes with 16 cm cells that follow the plumes, their corners rounded to steps of 32 cm. Baseline: one fixed 128 by 64 by 128 grid over the whole 64 by 64 m scene, 50 cm cells. `?bench=1` re-run once: every error figure identical; at 1280 by 800 1.70 ms against 1.48 for the fixed grid.

| | Moving, rounded | Fixed grid |
|---|---:|---:|
| RGB RMSE, overview / close-up / crossing plumes | 0.0159 / 0.0438 / 0.0324 | 0.0216 / 0.0717 / 0.0540 |
| Memory kept between frames | 17.1 MB | 22.7 MB |

**What rounding the box adds.** The handed-off "unrounded" row also resizes its box every frame, so it does not isolate rounding. Control added in a temporary copy: the same 16 cm box, corner not rounded. Its still-picture error is the same (within 1%). Flicker is the second difference of the error picture over 8 by 8 pixel blocks, 48 frames at 20 a second, 512-path reference per frame:

| | Rounded, as handed off | Not rounded | Rounded, with edge fade that follows the smoke | Fixed grid |
|---|---:|---:|---:|---:|
| Close-up, from 3 s | 0.00367 | 0.00416 | 0.00363 | 0.00921 |
| Crossing plumes, from 7.2 s | 0.00645 | 0.00451 | 0.00461 | 0.01157 |
| Close-up, from 10 s | 0.00161 | 0.00128 | 0.00119 | 0.00202 |

- As handed off, rounding lowers flicker by 12% in the close-up the hand-off tested and raises it by 43% and 26% in the two other cases. Per pixel all differences are 3% or less.
- Cause: the box cuts off part of a long plume (up to 18% of one plume's particles in the crossing case), and at each 32 cm jump a slab of smoke appears or disappears. With 24 cm cells, where the box is half as large again, the reversal is gone.
- Fix tested in the copy, not yet in the page: the fade at the box's edge follows the unrounded position. Rounding is then 13% better, 2% worse and 7% better. Cost about 0.05 ms and up to 3% more error (crossing plumes 0.0333).
- The gain over the fixed grid comes from cells three times finer placed only where there is smoke. Boxes that follow a plume are an established idea (from memory, not searched). Not compared: nested grids around the camera, sparse grids.

## Audit of hand-off 83: kit smoke in the all-systems scene, 2026-12-28 (orchestrator)

`resonant/living-world.html?view=15` (second agent): the best mix of triangles and our parts from hand-offs 74 and 78, with the drop-in kit's smoke and its shape pushing on top. `?hybridSmokeBench=1` re-run twice, the second time with the fix below; medians agree with the hand-off within 5%. Total ms, 1280 by 800 / 1080p (second run):

| | Total | Smoke's share |
|---|---:|---:|
| Mix, no smoke | 1.19 / 1.64 | |
| With fire and smoke plume | 1.92 / 2.51 | 0.7 / 0.9 |
| With mist through the room | 3.13 / 4.93 | 1.9 / 3.3 |
| Our own all-parts version, no smoke | 1.91 / 2.71 | |

Loading the page without the smoke costs nothing extra (default benchmark level with the version before it, within its wide spread). The scene's shadow map is read with the right projection.

**What the hand-off does not say: the smoke and the room do not light each other.** Checked in a temporary copy on the overview, one moment.

- The fire lights no surface and is missing from the wet floor's reflections.
- The smoke casts no shadow. The plume would block 72% of the direct sunlight that reaches the visible surfaces, the mist 12%.
- The smoke's sun is set by hand, 2.5 (plume) to 4.6 (mist) times as bright as the sun on the walls, and it takes sky light as if there were no roof. In the mist about 70% of its light is that sun and a quarter that sky.
- Opening the walls changes the mist's own picture by 0.0001 to 0.0015 RMS: not visible. "Live breach shafts" should not be claimed; the shafts seen come from the roof opening.
- There is no reference picture with smoke for this scene, so nothing is known about its accuracy.
- At more than 120 frames a second the pushing runs too fast (its step is never below 1/120 s). Read from the code, not measured.

**A fault in our own kit, found here and fixed (`resonant/bit-kit/bit-mip-volumetrics.js`).** Shapes push the smoke by bending the space its formula is read in. Where the bend stretches, the same fire filled more room at the same density, so pushing made fire. Density is now scaled by the volume it came from (the determinant of the bend's gradient, held between 0 and 2). Total over the whole volume, pushed divided by not pushed, mean of ten moments over 8 s (largest in brackets):

| | Fire before | Fire now | Smoke before | Smoke now |
|---|---:|---:|---:|---:|
| Small room, 16 shapes, plume | 2.28 (3.74) | 0.83 (0.99) | 1.15 | 0.96 |
| Small room, 16 shapes, volcanic | 1.89 (2.44) | 0.75 (0.94) | 1.01 | 0.96 |
| Kit courtyard, 4 shapes, plume | 1.01 (1.37) | 0.94 (1.01) | 1.02 | 0.99 |
| Kit courtyard, 4 shapes, volcanic | 0.94 (1.25) | 0.91 (1.00) | 1.01 | 0.99 |

The rest below 1 is what shapes clear away, what leaves the box and what is lost where the bend folds; not separated. No measurable cost (lighting 0.48 ms before and after).


## Audit of hand-offs 85 to 88, 2026-12-28 (orchestrator)

Four new pages by the second agent. Every `?bench=1` re-run once on a quiet GPU (RTX 5080): all handed-off error figures identical, times within 11% except two baselines (16% and 19%). Control runs in temporary copies; the pages are committed as handed off. Pictures scored at 320 by 200.

**85, `resonant/rc3d-bitfield.html`: radiance cascades through the light grid's occupancy bits.** Four levels of probes, 245,760 rays a frame, no random numbers and no blending over frames. Radiance cascades are an established method (from memory, not searched). Two controls:

- The reference stopped after 4 bounces. With up to 20, and the page's bounce strength at 1.0 in place of 0.9 for every method, the order of methods does not change.
- The probe grid it was compared with had 65,536 rays a frame, about a quarter. With 24 by 12 by 24 probes (221,184 rays):

| PSNR in dB, 20-bounce reference, bounce strength 1.0 | Cascades | Light grid with blending | Probe grid as handed off | Probe grid, similar rays |
|---|---:|---:|---:|---:|
| Courtyard | 28.9 | 26.7 | 22.7 | 30.0 |
| Colonnade | 27.6 | 25.5 | 24.8 | 29.6 |
| Breach | 29.1 | 27.8 | 22.8 | 31.4 |
| Alcove | 28.0 | 19.9 | 31.3 | 32.3 |
| Frames to 90% after a wall opens / the lantern jumps | 2 / 4 | 16 / over 24 | over 24 / over 24 | over 24 / over 24 |
| ms, 1280 by 800 / 1080p | 1.39 / 2.23 | 1.98 / 2.72 | 1.01 / 1.75 | 1.35 / 2.10 |

- So at similar rays and time the probe grid is the more accurate on all four views. What stands is speed of response: 2 to 4 frames, and almost no noise on a still scene (0.00003 against 0.0015 to 0.0035).
- Faster blending closes part of that gap: at 0.5 (light grid) and 0.4 (probes) the counts are 4 / 8 and 11 / 14 frames, with 2.5 to 3.6 times the still-scene noise.
- The larger probe grid needs about 14 MB (computed from its layout) against 2.7 MB for the cascades.
- Seen in the live page: dark specks along the cornice. Not explained.

**86, `resonant/sparse-brick-smoke.html`: smoke in one pool of small bricks found by a hash table.** 32,768 particles, 6 sources, 16 cm cells only where there is smoke. Controls: reference paths up to 64 bounces in place of 12 (no change), and moving boxes 1.5 and 2 times as wide with the same number of cells.

| RGB RMSE, 64-bounce reference | Bricks | Moving boxes | Boxes, best of three sizes | Nested grids round the camera |
|---|---:|---:|---:|---:|
| 25 m trail | 0.0187 | 0.0349 | 0.0310 | 0.0494 |
| Crossing plumes | 0.0235 | 0.0407 | 0.0407 | 0.0419 |
| Valley | 0.0176 | 0.0400 | 0.0302 | 0.0454 |
| ms, 1280 by 800 / 1080p | 2.6 to 3.0 / 3.9 to 4.2 | 2.0 / 2.7 | 1.9 to 2.1 / 2.7 to 3.2 | 1.5 / 2.2 |

- Stands: 1.7 times lower error than the best box size on each view, 1.8 to 2.6 times lower than nested grids, for 1.2 to 1.4 times the time of the boxes. No smoke lost, no pool overflow.
- On the smoke alone, in the crossing view near the camera, nested grids are nearly level (0.037 against 0.033).
- Kept memory is 22.5 MB against 34.1 (boxes) and 11.4 (nested); with working memory the bricks and the boxes are level (54 MB each, screen buffers included).
- Flicker is 5% lower than the boxes per pixel, close to the reference's own noise. Read it as level.
- Sparse brick grids for smoke are established (from memory, not searched).

**87, `resonant/unified-sss-media.html`: wax, jade, leaves, cloudy water and mist lit in one volume.** The files on disk had not been measured by the second agent. They combine the accuracy of its slow run with the speed of its fast one:

| | Our volume | Screen-space blur, as handed off | The same with light through thin parts | One scattering only |
|---|---:|---:|---:|---:|
| Overview, dB | 25.6 | 14.5 | 15.9 | 14.9 |
| Statue against the light | 25.8 | 11.3 | 16.8 | 13.2 |
| Leaves and water | 26.0 | 17.7 | 18.8 | 17.3 |
| Torch out of view | 27.4 | 9.7 | 17.3 | 14.3 |
| ms, 1280 by 800 / 1080p | 3.64 / 5.51 | 0.89 / 1.77 | not timed | 2.49 / 3.94 |

- Scored against 512 paths a pixel and up to 96 bounces. Against the page's own 1,024 paths and 12 bounces our volume scores 25.9, 26.2, 26.3 and 28.0 dB.
- The handed-off baseline let no light through a thin part from behind, which games do routinely. The third column adds that (a simple thickness falloff, written by the orchestrator, no tuning). Our volume keeps 2.3 to 3.2 times lower error for 2.6 to 2.9 times the baseline's time (its 0.4 ms of shared shadow work counted).
- The strongest of the four results. Limits: one scene, one lighting setup, baselines are our own versions, no motion score. Visible faults: streaks on the pool rim and soft edges on leaves (12 cm cells).

**88, `resonant/foveated-cone-transport.html`: rays where the viewer looks, cones elsewhere.** 2.80 / 4.30 ms against 3.01 / 5.65 for one ray a pixel blended over frames and denoised.

- At the centre of gaze the error is 1.3 to 1.5 times lower than that baseline on still pictures. There it spends 16 rays a pixel.
- Outside it, 91% to 93% of the picture, the light is the plain cone method and scores exactly the same: 1.4 times more error than the baseline (0.097 to 0.102 against 0.068 to 0.073). The whole picture is worse on every view.
- 'Recovers in one frame after an eye jump, 0.057 against 0.141' is not a recovery: the baseline scores 0.143 without any jump.
- No viewers and no eye tracker. Gaze-driven work stays parked by the owner's decision.

**Light as a game mechanic, a first test** (orchestrator; `resonant/bit-kit/`, temporary copy). Can a stone that opens when enough light of the right colour reaches it be driven by the live light? Bounced light, red / green / blue, at a point on the cloister ceiling above the sunlit patch, after 365 frames; in brackets the path-traced value (32,768 paths):

| | Red | Green | Blue |
|---|---:|---:|---:|
| Wall closed | 0.078 (0.083) | 0.050 (0.051) | 0.041 (0.042) |
| Wall opened | 0.171 (0.191) | 0.129 (0.135) | 0.090 (0.097) |
| Red box in the sunbeam | 0.166 (0.190) | 0.074 (0.078) | 0.056 (0.060) |
| Blue box in the sunbeam | 0.098 (0.112) | 0.077 (0.083) | 0.092 (0.103) |
| Red box moved out of the beam | 0.170 (0.190) | 0.127 (0.133) | 0.089 (0.096) |
| Opening blocked by a slab | 0.075 (0.076) | 0.055 (0.054) | 0.047 (0.047) |

- Yes. Opening the wall more than doubles the light and a coloured box changes the balance clearly, at a point 5.5 m further along the ceiling as well. Jitter is 0.6% or less.
- Mostly within 13% of the reference. Exception: beside the slab, on the wall, 23% to 29% too dark.
- An opened wall shows 91% to 99% of its change within 30 frames. Moving a box is slow: about a third after 30 frames, because box moves keep the light's history. A puzzle needs a faster response there.

## Audit of hand-off 96, sparse unified world, 2026-12-28

`resonant/sparse-unified-world.html?bench=1` (second agent), re-run once by the orchestrator, RTX 5080, one browser tab of the jungle scene open beside it. GPU timestamps, medians of three rounds; the timer steps by about 0.066 ms.

| Row | 1280 x 800, handed off | here | 1920 x 1080, handed off | here |
|---|---|---|---|---|
| Half-resolution march | 2.257 ms (cleanest round) | 2.163 ms | 3.870 ms (cleanest round) | 3.342 ms |
| Full-resolution march | 7.37 to 7.46 ms | 4.981 ms | 13.7 to 14.2 ms | 9.437 ms |

Half against full resolution: 43.11 dB (RMS 0.0070) at 640 x 400, as handed off. All six on/off differences between the coupled media are identical to the handed-off ones, 554 active bricks, 39.53 MB, no GPU errors.

Corrections: the half-resolution march is 2.3 (1280 x 800) and 2.8 times (1080p) faster than the full one, not 3.2 to 3.8; the handed-off full-resolution rows were taken while something else used the GPU. The on/off differences show that the media light each other, not that the light is right: the page has no path-traced reference and no baseline.

## Papers, report and landing page updated, 2026-12-28 (orchestrator)

No new measurements. Report Sections 3.8 to 3.11 and both held drafts now carry the results of hand-offs 84 to 87 and of the kit check. Figures were copied from the audits above.

Jungle scene (`game/`), timed on the RTX 5080 at 1376 by 768, high quality, one session, median GPU ms with and without each part in the opening view:

| Part | With | Without |
|---|---:|---:|
| Falling water | 10.68 | 7.73 |
| Soft foliage | 11.14 | 8.72 |
| Mist and flames | 10.49 | 9.24 |
| River mirror | 10.75 | 9.76 |
| Pausing falls that are out of view | 10.75 | 11.93 |
| Skipping things out of view (processor ms) | 8.7 | 12.6 |

Nine places take 4.3 to 11.6 ms. No accuracy reference exists for the scene. Not tested on another graphics card.

## Audit of hand-offs 89 to 95, 2026-12-28 (orchestrator)

One new page and five changed ones by the second agent. Every benchmark re-run once on a quiet GPU (RTX 5080), no GPU errors. Control runs were made in temporary copies, since deleted. Times are 1280 by 800 / 1080p.

**89, `resonant/coupled-fire-fog.html`: a fireball flies through fog, both simulated in small bricks, each lighting the other. The headline does not hold.**

| | Handed off | Re-run |
|---|---:|---:|
| Coupled, dB | 16.83 | 17.16 |
| Fire without fog, dB | 15.15 | **17.97** |
| Half-size draw, ms | 1.39 / 1.55 | 1.16 / 1.86 |

- The score depends on how long the timing runs before it: the fireball is held still meanwhile and soot piles up. From a clean start, against a corrected reference (density not capped at 2.6, flame light at every bounce, 1,024 paths), RGB RMSE coupled / uncoupled is 0.232 / 0.160 at 0.75 s, 0.126 / 0.145 at 1.25 s and 0.128 / 0.129 at 1.83 s. The coupled picture is about 20% too dark later on.
- "Uncoupled" has no fog at all, so it is not a baseline. Light on surfaces is partly set by hand.
- Coupling costs 0.79 / 1.31 ms, not 0.26. Skipping empty blocks in the light pass saves 0.09 ms.
- Stands: the half-size draw is 2.9 to 3.3 times faster than the full one (1.16 / 1.86 against 3.36 / 6.18 ms). In the live page the ball is a black cloud with specks of flame.

**90, `resonant/moving-smoke-grids.html`: the edge fade from the audit of 84 is in, and the boxes are wider (20 cm cells).** All error figures identical.

| | Boxes, rounded | Boxes, not rounded | Nested grids | Fixed grid |
|---|---:|---:|---:|---:|
| RGB RMSE, overview / crossing | 0.0163 / 0.0329 | not listed | 0.0213 / 0.0374 | 0.0216 / 0.0540 |
| Close-up | 0.0480 | 0.0469 | 0.0488 | 0.0716 |
| Flicker at 3.0 / 7.2 / 10 s | 0.00636 / 0.00463 / 0.00122 | 0.00762 / 0.00463 / 0.00137 | 0.00673 / 0.00510 / 0.00173 | 0.01370 / 0.01154 / 0.00173 |
| ms | 1.70 / 2.43 | 1.64 / 2.23 | 2.43 / 3.08 | 1.51 / 2.10 |

- Rounding the box no longer makes flicker worse in any tested case: 16% and 11% lower, once level. The fault found in 84 is repaired.
- The nested baseline is weak: two grids, the inner one fixed 11.5 m ahead of the camera. In the 10 s case it misses the smoke and equals the fixed grid.

**91 and 94, `resonant/sparse-brick-smoke.html`: bricks with a border, and a half-size draw.** Error figures identical. The handed-off comparison draws bricks at half size and boxes at full size, and the boxes there still hold only 80% of the smoke. Control: the same half-size draw for the boxes, three widths.

| | Bricks, half size | Bricks, full | Boxes as handed off | Boxes, half size, 16 / 20 / 24 cm | Nested grids |
|---|---:|---:|---:|---:|---:|
| 25 m trail, dB | 33.5 | 34.6 | 29.2 | 29.0 / 29.2 / 29.2 | 26.1 |
| Crossing | 31.9 | 32.6 | 28.2 | 28.0 / 27.9 / 27.5 | 27.4 |
| Valley | 34.0 | 35.1 | 28.0 | 27.8 / 28.5 / 29.3 | 26.8 |
| ms, 1280 by 800 | 1.97 | 2.36 | 2.03 | 1.90 / 1.70 / 1.70 | 1.51 |
| ms, 1080p | 2.49 to 2.69 | 3.47 | 2.75 | 2.62 / 2.29 / 2.23 | 2.16 |

- Stands: 1.5 to 1.7 times lower error than the best box size on each view, 1.7 to 2.4 times lower than nested grids. The bricks are not faster than boxes: 1.04 to 1.2 times their time at equal treatment. The gain from the border is real (2.75 to 2.36 ms).

**92, `resonant/living-world.html?view=15`: smoke and room now light each other.** Times within 4%: mist 3.18 / 4.95 ms, fire plume 2.16 / 2.85, without smoke 1.18 / 1.64. The faults listed in the audit of 83 are repaired: smoke shades surfaces, the fire lights them with walls in the way, one sun serves both, and the mist takes the room's light in place of open sky. Units checked by reading the code. Turning the coupling off changes surfaces by 0.035 RMS (plume) and 0.004 (mist). Those are differences, not accuracy: there is still no reference with smoke. That other views are unchanged was read from the code, not measured.

**93 and 95, `resonant/unified-sss-media.html`: half-size draw, a baseline with light through thin parts, drawn caustics.** Error figures identical.

| | Our volume, half size | Our volume, full | Page's blur with thin parts | Orchestrator's version of it, page 87 |
|---|---:|---:|---:|---:|
| Overview, dB | 26.2 | 26.3 | 15.5 | 15.9 |
| Statue against the light | 26.5 | 26.7 | 14.9 | 16.8 |
| Leaves and water | 27.1 | 27.0 | 18.5 | 18.8 |
| Torch out of view | 27.4 | 27.6 | 13.7 | 17.3 |
| ms | 2.82 / 3.47 | 3.80 / 5.90 | 0.98 / 1.90 | not timed |

- Last column: scored against 512 paths and up to 96 bounces, the others against 1,024 paths and 12 bounces, so 2.6 to 3.3 times lower error than it is approximate. Against the page's own weaker baseline it is 2.7 to 4.8 times.
- The caustics are a moving drawn pattern (0.07 ms, 0.012 RMS on water), not refracted light, and are not scored.
- Seen in the live page, not explained: rings on the thin discs and a dark line down the front of the jade figure.

**93, `resonant/rc3d-bitfield.html`: cascades improved.** Error figures identical. Control: 24 by 12 by 24 probes (221,184 rays a frame against 245,760).

| PSNR in dB, 4-bounce reference | Cascades | Light grid | Probes as handed off | Probes, similar rays |
|---|---:|---:|---:|---:|
| Courtyard | **29.4** | 26.8 | 23.0 | 28.3 |
| Colonnade | 27.0 | 24.5 | 25.7 | **28.5** |
| Breach | 29.2 | 26.3 | 24.3 | **30.3** |
| Alcove | 29.1 | 19.5 | 30.6 | 30.4 |
| ms | 1.31 / 2.04 | 1.92 / 2.51 | 0.92 / 1.53 | 1.27 / 1.88 |

- The denser probes lead on three views of four (all four before). The cascades still settle in 2 frames (wall) and 4 (lantern), against 16 or more for the others.
- The dark specks along the cornice are not gone: a thin dashed line remains, and the reference does not show it.

### Audit of hand-off 97: 18 prototypes in `explore/` (2026-12-29)

Second agent's overnight work. Every CPU check (18 of 18 pass) and every `?bench=1` page run by the orchestrator at 1280 by 800, RTX 5080, app's browser pane, one run each unless stated. Control runs in temporary copies, now deleted. Handed-off error figures reproduce; so do most times above one timer step (0.066 ms). Several headlines change once both sides do the same work.

| Prototype | Handed off | Orchestrator |
|---|---|---|
| `jungle-sggx-stack`, foliage near / mid / far | 3.05 / 1.26 / 1.94 ms against 5.89 / 2.34 / 3.88: about 2 times faster | Baseline draws both sides of each box; `game/soft.js` draws back faces only (`cullBackFaces = false`, culling on; checked in the running scene). With that: 3.14 / 1.26 / 1.90 against **2.80 / 1.13 / 1.89 ms**, no gain. RMS against supersampling 0.014 / 0.016 against 0.006 / 0.008 for the existing shader (not in the hand-off's summary) |
| The same with the earlier switch to SGGX (0.35 to 1.15) | 4.0 to 4.5 times | Mid / far 0.80 / 1.11 against 1.15 / 1.85 ms, 1.4 to 1.7 times. Shimmer 0.0027 / 0.0038 against 0.0064 / 0.0086 (far: supersampled 0.0033). RMS 0.015 / 0.017 |
| `hiz-hybrid-rays` | 0.786 against 7.22 ms: 9.2 times faster; error 0.227 blamed on the grid fallback | The BVH row traces 4 bounce rays at every pixel, the hybrid at every fourth, and a reflection ray on every surface. BVH with the hybrid's own ray layout and filter: 2.16 ms, so **2.8 times** (light pass alone). The error is mostly a displaced sun shadow map: the same BVH scores 0.218 with that map and 0.057 with a traced sun |
| The same, bounced light and reflections only (direct light removed from all rows) | not measured | Hybrid **0.081**, BVH with equal rays 0.059, BVH 4 rays a pixel without a filter 0.110, no bounce 0.155, screen space only 0.194 |
| `octahedral-impostors`, 65,536 objects | 0.131 against 0.459 ms, 3.5 times | 16 frames per time stamp: 0.160 against 0.541 ms, **3.4 times** stands. At 16,384: 0.148 against 0.221, 1.5 times. With real meshes near by: 0.217, 2.5 times. RMS 0.070 against 0.058. 33.6 against 0.3 MB |
| `hw-stencil-portals`, light shafts | 0.013 against 0.079 ms, 6 times; 37 times more accurate | 64 passes per time stamp: prisms 0.006 ms, 32-step march 0.078 plus shadow map 0.009: **14 times**. The reference is the prism formula itself, without the pillars. Against a 1,024-step march through the shadow map: 0.0038 against 0.0053, **1.4 times** |
| `hw-plic-voxelizer` | 0.0041 ms, 2,197 times faster than the CPU | Both GPU paths read 0 in the page's own timing. 64 per time stamp: 0.0082 ms by rasterising, 0.0348 in compute: **4.2 times**. The CPU figure is JavaScript. Penetrations 4 to 6 against 43 to 65; the smoke-leak test reads 0 on both sides |
| `plic-volumetric-upgrade` | 27.9 times smaller, 17 against 122 penetrations | 19 / 122 / 408. The carve row had one step and a 0.12 push limit against four and 0.45; with equal treatment (CPU test) it still leaks 69 of 400 particles through the 0.34-cell dam, two-plane cells 0. **Stands** |
| Missing baseline: 8-bit signed distance grid | - | Same cells (136 KB) leaks 389; twice the resolution (1,056 KB) leaks 0 with better normals (6.9 against 10.5 deg). Two-plane cells: 190 KB, **5.6 times smaller** than the dense grid that seals the dam. No sparse distance grid tried |
| `empty-space-stress`, shadows and one bounce | 7.60 against 16.71 ms, 2.2 times | 7.14 against 16.58, stands against this software BVH. A plain grid walk over the page's own 128 by 64 by 128 cells takes **4.78 ms**, at RMS 0.077 with 5% of pixels off by more than 0.1 |
| `unified-hw-stack` | 0.579 against 0.644 (compute) and 0.415 ms (triangles) | 0.62 to 0.64 against 0.63 to 0.67 and 0.37 to 0.39 over three runs (first load of all 4.4 ms). **Level** with plain compute, 1.6 times slower than triangles; 16% to 19% of pixels re-traced, dark cracks at edges |
| `card-space-lighting` | 1.97 against 2.29 ms | 2.03 against 2.29. '3.7 times' leaves out the 1.34 ms pass that fills the gaps. No baseline shades one pixel in 16 with a filter, which is the same number of light evaluations |
| `hw-plane-cards`, `plic-predictive-engine`, `predictive-reproj` | 2.5 to 6.5 times faster than a full trace | Reproduce to within a few timer steps, but triangles read 0 on all three scenes. On `predictive-reproj` plain pixel reprojection has the lower RGB error (0.038 against 0.042) |
| `contour-fill`, `microflake-mip`, `hw-plic-boxes`, `plic-height-columns` | negatives | Reproduce |

Foliage in the real jungle (GPU time of the frame, high setting, 1280 by 800, median of 14): 10.9 / 7.5 / 7.4 / 12.0 ms at four places, of which foliage 1.9 / 2.0 / 1.1 / 1.7. Drawing both sides, as the baseline did, would add 0.6 to 1.5 ms.

Relation to the wave packets: a cell stores n and d of a plane, which is a packet without its oscillation. No page here uses phase or frequency to place a surface. What carries over is the oriented local plane, now used for collision, not for pictures.

Prior art (4 searches, abstracts only): two planes per cell for thin sheets is published in flow simulation (Han, Chiodi and Desjardins 2024, doi 10.1016/j.jcp.2024.113453); planes inside voxels for ray casting (Laine and Karras 2010, contours); fluids around thin obstacles by cutting cells (Azevedo, Batty and Oliveira 2016); walking rays through empty convex cells (Lagae and Dutre 2008, constrained tetrahedralizations). Impostors (Brucks 2018) and screen tracing with a world fallback (Lumen 2022) are named as prior work by the second agent. Possibly open: two planes in 64 bits, rebuilt from moving triangles by the rasteriser every frame, shared by water and smoke. Not established.

Effect on the drafts in `papers/`: no claim in either is overturned. Not checked: any page in motion for faults, 1080p, a second scene for any prototype, the smoke seal on the GPU outside `plic-bricks`.

### Cut flat pieces in the light grid (2026-12-29, orchestrator)

`resonant/plane-cells.html`, full tables and limits in `resonant/PLANE_CELLS.md`. Bounced light on Sponza at 7,340 points against 2,048 rays with 12 bounces; same rays, light and probes on every row; two runs, errors identical.

| | All points | Lit points | MB | Trace, ms |
|---|---:|---:|---:|---:|
| Exact triangle hits, stored light (best a better cell could reach) | 0.0216 | 0.0181 | - | - |
| Discs as published | 0.0437 | 0.0551 | 4.18 | 0.18 |
| Discs, best tuning found | 0.0379 | 0.0397 | 4.18 | 0.19 to 0.21 |
| At most 2 flat pieces a voxel | 0.1170 | 0.0397 | 3.40 | 0.18 |
| At most 4 flat pieces, cut by their neighbours | **0.0247** | **0.0242** | 4.13 | 0.21 |
| The same without cuts | 0.0413 | 0.0521 | 4.13 | 0.18 |
| Software triangle tree | 0.0199 | 0.0138 | - | 0.74 to 0.77 |

- On new points and under a new light: 1.6 to 1.8 times lower error than the published discs (all points), 2.0 to 2.4 times on lit points; 1.3 to 1.7 and 1.3 to 1.9 times lower than tuned discs.
- Correction to how earlier Sponza scores read: 3,678 of the 7,340 points are buried in walls and floors and get almost no light. The surfel RMS figures of hand-offs 41, 46 and 49 in this file average over them. The native scores in the light grid paper use a similar set of points; not checked.
- The leaf cards are solid in the triangle tree and the reference but had holes in the disc grid. Matching them changes the disc score little (0.0433 to 0.0443 on the original page's scoring).

## One set of cells for light, smoke and water (2026-12-29)

`resonant/shared-room.html`; full tables, method and limits in `resonant/SHARED_CELLS.md`. RTX 5080, WebGPU, orchestrator's runs.
Final figures of the day; earlier ones (frame 3.6, then 4.1 ms; gate shut at 2 cm; 185 to 304 drops lost) belong to earlier versions.

| | cut pieces | triangles | solid voxels, same size |
|---|---|---|---|
| Bounced light RMS, wall closed / gate up / broken (three sets) | 0.014 / 0.014 / 0.022 | 0.014 / 0.014 / 0.022 | 0.034 / 0.033 / 0.042 |
| Same, broken, dark room only | 0.018 | 0.015 | 0.041 |
| Gate, true 0.008 / 0.042 / 0.126 / 0.164 m2 | 0.008 / 0.041 / 0.120 / 0.151 | 0.008 / 0.042 / 0.127 / 0.165 | 0 / 0 / 0.06 / 0.09 |
| Drops through the shut gate | 0 of 166,608 in 30 s | 0 in 15 s | 0 in 10 s |

Frame 3.51 ms at 1280 by 800 and 3.75 at 1080p (rebuild 0.67, light 0.79, fog 1.19, water 0.40), three runs within 1%. Rebuild of all
of Sponza 3.5 ms, light error 0.034.

Stress (wall wrecked at random, gate slammed, 30 s a run), final code, against the exact triangles: no drop behind a floor or wall at any
check in 1 plain and 2 rough runs; at most 3 drops were inside a loose block at any check. Before the fixed surfaces were marked: 1 to 7
of 166,608 at the end in 3 rough runs. No bad numbers, no full buffers. The dark-room light gap in the plain room (0.018 against 0.015) is
nearly all one of 2,048 points, 2 cm behind a fallen block (one set looked at).

Race in the same room, wall broken. Sum of upkeep and every pass that touches the geometry, GPU ms; light RMS over three sets of
points, noise 0.011. Triangles: our binned surface-area tree, fresh CPU build not counted, GPU refit counted.

| triangles | sum, pieces / triangles | light and upkeep only | light RMS, pieces | light RMS, triangles | solid voxels, 10 cm | solid voxels, 5 cm |
|---|---|---|---|---|---|---|
| 574 | 2.3 / 2.7 | 1.3 / 0.7 | 0.018, 0.027, 0.021 | 0.019, 0.026, 0.021 | 0.040, 0.048, 0.039 | 0.030, 0.039, 0.033 |
| 19,108 | 2.5 / 4.0 | 1.5 / 0.9 | 0.039, 0.030, 0.029 | 0.037, 0.029, 0.028 | 0.061, 0.045, 0.048 | not run |
| 76,446 | 2.5 / 4.7 | 1.5 / 1.0 | 0.033, 0.026, 0.024 | 0.031, 0.025, 0.024 | 0.048, 0.042, 0.044 | 0.046, 0.036, 0.050 |
| 306,380 | 3.3 / 6.0 | 2.3 / 1.1 | 0.046, 0.038, 0.037 | 0.047, 0.037, 0.036 | 0.057, 0.052, 0.052 | not run |

Reading: the shared cells pay when fog, water and light all need the surface (the fog openings carry most of the lead) and do not pay
for light alone. Not compared with ray-tracing hardware or with a separate best structure for each use.

## The temple machine in plain blocks, 2026-12-29 (orchestrator)

`resonant/temple-machine.html`, full tables and limits in `resonant/TEMPLE_MACHINE.md`. RTX 5080, one run each. Frame 5.71 / 5.96 ms (1280 by 800 / 1080p).
Upkeep and all geometry passes: cells 4.47 ms, triangles 8.56 (perfect tree, building not counted; 7.67 in an earlier run) and 11.6 (fitted tree) at 4,852 triangles;
5.44, 9.22 and 21.6 at 136,530. Light RMS settled 0.0201 against 0.0194 (five moments, plain), 0.0173 against 0.0128 (two moments, rough). Use the perfect-tree
column only: a tree a rigid part, not built, should come close to it.
