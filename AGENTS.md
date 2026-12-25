# Working agreement

For every contributor to this repository, human or AI agent. The orchestrator (the main Claude session working
with the owner) assigns work, merges branches and keeps this file and PAPER_NOTES.md current.

## Aim

Find rendering methods that come closer to how people and animals actually perceive reality than existing
methods do, and document them well enough for a scientific article. Perception links are analogies until
tested: write "perception-inspired", not "how perception works".

## Branches and folders

- One method, one folder, one branch: `method/<name>`. Work only in your method's folder on your method's branch.
- Never edit another method's folder, `PAPER_NOTES.md`, `AGENTS.md`, `README.md`, `package.json` or `.claude/`.
  Propose changes to those in your final report; the orchestrator applies them.
- New method: the orchestrator creates the branch and folder and adds a row to the README table.
- `main` is merged state only. Agents do not commit to `main` or push; the orchestrator merges and pushes.
- Commit small and often on your branch, with messages that say what changed and why.

## Every method folder contains

- `index.html`: a working demo, served at `http://localhost:8123/<folder>/`. WebGPU needs that localhost URL.
- `CONCEPT.md`: the method in plain words, the core maths, what is and is not novel with links to the closest
  prior work, measured results, where it breaks, and an honest verdict.

## Evidence

- Measure, do not assert. Every number states what was measured, on what, and at what settings.
- Mark anything inferred or untested as such. Say when a measurement is unreliable (background tab, timer resolution).
- Compare against a reference: an exact shape for accuracy, conventional triangles or the closest prior method for speed.
- GPU time comes from timestamp queries, not frame rate; other tabs using the GPU distort frame rate.
- Prior-art search before claiming novelty, capped at about 15 searches. "Not found" is not "does not exist".

## Shared machine

- One dev server serves the repository root on port 8123. Do not start or stop servers.
- Browser: open your own tab and pass its id to every call. Never navigate, resize or close another tab.
- No downloads from the internet without the owner's say-so. Packages already in `node_modules` are fine.
- Do not spawn further agents. Stay inside the token budget in your brief.

## Reporting

One page at most. Lead with the idea in two sentences and your verdict, then what the demo shows, the numbers,
the closest prior work with links, what failed, and what is unverified.

## Status

Technical report: `paper/PAPER.md`, figures in `paper/figures/` (captured from the demos at 1280 by 800). Keep its numbers in step with PAPER_NOTES.md.

| Method | State | Next |
|---|---|---|
| Resonant surfaces | Babylon.js port, model converter, packet file, triangle comparison, second render path (packets draw themselves), two wavelengths, first trims, edge-disc cut, shadows, collision query, dropping-ball scene, first materials, mist, see-through, smoke (puffs and single-sum), plasma ball scene (hollow glass, stem, strand tendrils), light gathered per packet (sky, occlusion, bounces), showcase scene, artery/molecule/scan/liquid scenes, whole-scene import (Hill Valley), packed file in thread order (.rsz), per-pixel texture lookup through packet UVs, soft shadows, packet build on the GPU, streamed packet file (.rss) drawn level by level done | UVs in the packet files; textured-triangle reference for the town; packet choosing on the GPU; re-measure cube and figure after the NaN-sharpness fix; many objects with transforms; error on rays skimming a face; figure's missing pixels; per-packet soft body; reflections; prior-art search on complex surface splatting and two-wavelength unwrapping; showcase scene |
| One thread | Demo and write-up done; verdict: a storage order, not a renderer. Measured as packet file order (thread/PACKET_ORDER.md): 8.5 bytes a packet with delta + deflate against 11.1 for the progressive order, 16 today | Compared with Draco, meshoptimizer, LAZ and on real splats (thread/PACKET_ORDER.md): clear gain only for unordered points with smooth attributes. Decide whether to add a compressed .rsp version; farthest-point order gave more even prefixes than the current progressive order |
| Support maps | Proxy drawing and polish-free solver done: triangles now about 3 to 9 times faster (was 6.6 to 57), no shadows. Draw-and-collide demo (wild/collide.html) done: drawn shape and collider agree to about 0.0001 units at the median; friction bug fixed; GPU narrow phase built and agrees with the CPU but is not used live. Scene-file loader (wild/scene.html) done: Hill Valley as 41,074 convex patches, 20 to 40 times slower than its triangles | Soft shadows from the outline done (index, collide). Sealed solids done: town 10,096 parts, 0.3 ms, about 3 to 6 times slower than its triangles, small depth errors doubled. Owner to re-watch for stuck shapes. Then: a sealing rule that closes open backs without filling under eaves; shadows in scene.html; many-ray reference for the soft edge; pair search and solver on the GPU; explain the near-camera arc; search only at the rim; bounced light |

Optimisation pass, 2026-12-24 (second agent, audited by the orchestrator): resonant surfaces now cache shadows and gathered light on still scenes (quote static and dynamic times separately), exact edge clips from the source triangles; support maps share one shader file, hard shadows keep the direct test, soft shadows are two-sided, scene bake on the GPU, collide page uses the proxy renderer and a two-pass GPU narrow phase; one thread walks a kd-tree (thread/fast_thread.mjs) and is compared with a 3D Hilbert order. Hill Valley re-measured on both renderers (support maps sealed: 0.26 ms against 0.08 ms triangles, one run). Owed: many-ray reference for soft shadows; branching spanning-tree baseline for the thread; decide whether the `?bench=1` hooks stay.

Third pass, 2026-12-24 (second agent, spot-checked by the orchestrator): GPU physics gets a 16x16x16 grid broad phase and a GPU shadow tile binner (1,024 bodies: about 3.0 ms physics, 11.9 ms with soft shadows at 1280 by 800); the tile engine gets instance frustum culling, a progressive-prefix level of detail (show dynamic 2.23 to 1.90 ms at 1080p on the orchestrator's run, 2.55 to 1.93 on the agent's) and half-float tile storage (no speed gain on this GPU); the sphere-tracing baseline gets a proxy-bounded, shadow-tiled mode (faster than support maps with shadows off, 1.1 to 2.6 times slower with shadows on). Subgroup portal sharing was tried and reverted. Not re-checked by the orchestrator: grid against brute-force pair counts, culling pixel diffs, the 256 and 512 body figures, c60, `.rsi` round trip.

Second pass, 2026-12-24 (second agent, spot-checked by the orchestrator): a pure-WebGPU tile engine for resonant surfaces (`resonant/engine.html`, no Babylon.js; show 1.3 ms static, 2.1 to 2.5 ms dynamic at 1080p, 12 MB of screen targets against 174), the `.rsi` instanced file, light-space shadow tiles and a 64-ray shadow reference for support maps, physics wholly on the GPU (`wild/gpu-physics.js`, 256 bodies in about 2.4 ms), an SDF sphere-tracing baseline (`wild/sdf-baseline.html`, linear scan, no BVH), and the branching-MST baseline for the thread (it ties the thread on single shapes). Owed: UV textures and the town in the tile engine; shadow tiles in GPU-physics mode; the film, README headline and forum posts still quote the earlier figures; `wild/index.html` takes 20 to 40 s to start in the app's browser pane; decide whether the `?bench=1` hooks stay.

Third pass, 2026-12-24 (second agent, spot-checked by the orchestrator): GPU physics gets a 16x16x16 grid broad phase and a GPU shadow tile binner (1,024 bodies: about 3.0 ms physics, 11.9 ms with soft shadows at 1280 by 800); the tile engine gets instance frustum culling, a progressive-prefix level of detail (show dynamic 2.23 to 1.90 ms at 1080p on the orchestrator's run, 2.55 to 1.93 on the agent's) and half-float tile storage (no speed gain on this GPU); the sphere-tracing baseline gets a proxy-bounded, shadow-tiled mode (faster than support maps with shadows off, 1.1 to 2.6 times slower with shadows on). Subgroup portal sharing was tried and reverted. Not re-checked by the orchestrator: grid against brute-force pair counts, culling pixel diffs, the 256 and 512 body figures, c60, `.rsi` round trip.

Fourth pass, 2026-12-24 (second agent; both scripts and the engine's file round trip re-run by the orchestrator, same figures): a predictive lossless packet codec (`thread/packet_carc.mjs`; `advanced_compress.mjs`, `progressive_compress.mjs`): sphere 9.48 to 5.27, knot 9.63 to 6.10, cube 3.64 to 3.15 bytes a point against thread + deflate; the progressive form averages 4.93 against 8.51 for the `.rss` order. Little gain on real splats (about 4%), and thread + Brotli is still smaller on `arch` (2.95 against 3.42) and on the lidar tile (2.47 against 2.66). The octree it is compared with is the agent's own, not Draco or G-PCC. `.rsi` is now RSI4 (arch64 52.3 KB, show 189.3 KB). Owed: comparison against a published codec on the same data; prior-art search on the predictor.

Start-up, 2026-12-24 (orchestrator): `wild/index.html` compiled its 15 pipelines one after another; they now compile together and the first picture waits only for the proxy and triangle ones. Time from navigation to first frame in the app's browser pane, one run each, shader cache state not controlled: 25.7 s before, 5.8 s after (7.8 s until the every-pixel and measuring pipelines are also ready). What remains is the shadowed proxy shader, about 4.4 s to compile; `wild.pipeT` lists the time per pipeline.

Fifth pass, 2026-12-24 (second agent, spot-checked by the orchestrator): the tile engine loads Hill Valley with per-pixel UV textures (orchestrator's run at 1080p: 1.90 ms static, 3.34 ms dynamic for 167,197 packets, against 0.066 ms for its textured triangles, so about 30 to 50 times slower than triangles); GPU physics always uses 64x64 shadow tiles (1,024 bodies 10.9 ms with soft shadows); `wild/index.html` starts in 3.3 s (warm cache) after a leaner proxy shader, at a small cost in soft-shadow accuracy on the car (correlation with the 64-ray reference 0.9998 to 0.9987, penumbra RMSE 0.037 to 0.055); the codec is compared with Draco (smaller than Draco's kd-tree on six of seven sets, level on cube; still larger than thread + Brotli on arch and the lidar tile). Owed: the town in the engine shows dark outlines and ragged roof edges; accuracy of the town not measured; items the agent listed as not re-measured.

Sixth pass, 2026-12-24 (second agent, spot-checked by the orchestrator): support-map GPU physics draws through a two-pass deferred renderer (1,024 bodies: soft-shadow render 7.67 to 0.92 ms, 3.60 ms with physics, 1280 by 800, orchestrator's run); the tile engine gets front-slab tile compaction, cone culling and clamped UV lookups (show 0.98 ms static, 1.70 ms dynamic at 1080p); `.rsi` is now RSI5 (show 69.6 KB, was 189 KB). `thread/subdiv_compress.mjs` reproduces its table, but RSI5 chooses its own sample positions, so its ratios against Draco are not like for like (see the note in the README); a rate-against-error comparison is owed. Found while checking, and present before this pass too: `eng.measureAccuracy()` on `show` depends on the animated pose. Six poses gave holes from 0.08% to 4.9% and surface RMS from 0.09% to 0.30% on both the old and new engine; the quoted 0.081% / 0.0889% is the best pose. Either moving poses really have holes or the reference does not follow the animation; not yet determined. Not checked: town timings and picture after the outline fix, byte-exact shadow parity, the 256 and 512 body rows, other scenes.

Seventh pass, 2026-12-24 (second agent, checked by the orchestrator): RSI5 compiled to WebAssembly from `thread/rsi5_wasm.rs` (no crates). The orchestrator rebuilt it with the command in the file's header (rustc 1.100.1) and got a byte-identical `rsi5_wasm.wasm` (171,395 bytes), re-ran `subdiv_compress.mjs` (same sizes; decode about 2.2 to 2.9 times faster than the JS decoder, still 3 to 30 times slower than Draco's) and confirmed the engine loads it (`show.rsi` decode 160 ms, was 435 ms in JS). Not checked: the JS fallback when the WASM is missing. Suspect: `eng.measureAccuracy()` after an `.rsi` reload returns null holes and zero RMS on the orchestrator's run, so the quoted accuracy of reloaded files (for example show.rsi 0.000% holes) is not confirmed. The note on reading RSI5 figures in the README still applies.

RSI5 fair comparison, 2026-12-24 (orchestrator, `thread/rd_compare.mjs`): at equal surface error against Draco mesh with its normal settings, RSI5 is about 4 times smaller on a sphere, 2.1 to 2.5 times on a knot and level on a sculpted mesh; details in PAPER_NOTES.md. Quote these, not the 5.2 / 3.1 / 1.55 times of `subdiv_compress.mjs`, whose Draco mesh baseline was handicapped. Owed: a coarser RSI5 setting so the curves can be compared below 16 bits; real scanned meshes with real colours; `paper/PAPER.md` and `thread/PACKET_ORDER.md` still carry the old ratios.

Eighth pass, 2026-12-24 (second agent, checked by the orchestrator): RSI5 takes a precision setting (positions 10 to 16 bits, normals 8 to 16), so `thread/rd_compare.mjs` now gives a full curve. The orchestrator re-ran it (same figures, JS and WASM decodes agree at every setting), rebuilt `rsi5_wasm.wasm` byte-identical (178,525 bytes) and re-ran `subdiv_compress.mjs` (16/16 output unchanged). Against Draco mesh at the same bit settings RSI5 is 2.0 to 4.0 times smaller on the sphere and knot and 1.2 to 1.8 times smaller on the sculpted mesh (23.3 against 40.7 KB at 16-bit positions, 10-bit normals). At the same bit setting RSI5's surface error is 6% to 25% higher than Draco's, so read the tables by the error column; one bit more on RSI5 still leaves it smaller. `eng.measureAccuracy()` now follows the animated pose (five poses of `show`: holes 0.08% to 0.17%, surface RMS 0.089% to 0.091%) and works after an `.rsi` reload (`show.rsi`: 0% holes, 0.027% RMS). Not explained: why the reloaded file measures better than the scene it was made from. Not checked: `arch64.rsi` and `cube.rsi` after reload. Still owed: real scanned meshes with real colours. The agent tested on its own server on port 8124, which was still listening afterwards.
