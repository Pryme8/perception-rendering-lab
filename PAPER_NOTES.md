# Article notes

Running log of results for the eventual write-up. Add to it as each system matures.
Every number here was measured in this project unless marked otherwise.

## Thesis

The unifying aim (user, 2026-12-23): rendering that comes closer to how humans or other animals actually perceive reality
than existing methods do. Each system should be judged and presented against that aim.

Candidate links to perception science. All from memory; verify each against sources before it goes in the article.
- Gabor functions, our wave packets, are the standard model of simple-cell receptive fields in primary visual cortex.
- Phase congruency / local energy models: features are perceived where frequency components agree in phase. Closest match to "a surface is where the waves agree".
- Spatial-frequency channels and coarse-to-fine processing: matches coarse plus fine wavelengths and detail by dropping short waves.
- Foveation and active sensing: only what is attended is resolved. Matches "compute only what is sensed".
- Echolocation in bats and dolphins: range from echo delay. Matches the ping view.
- Vision does not shoot rays outward; perception is inference from incoming signals. Our ray marching is an implementation detail, not part of the claim.

Standard to hold: these are analogies until tested. "Perception-inspired" is defensible now; "how perception works" is not.
A real test would be a perceptual study or an established perceptual metric, ideally with a vision scientist's review.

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
