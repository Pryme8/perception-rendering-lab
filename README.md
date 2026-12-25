# Perception rendering lab

Three ways to represent and draw 3D shapes without triangles, each a working WebGPU demo with measurements
against a reference. The aim is rendering that borrows from how people and animals perceive the world; the
perception links are analogies, not tested claims.

**[Watch the 13-minute film](https://youtu.be/aAc3wzRM9cA)** · **[Try the live demos](https://pryme8.github.io/perception-rendering-lab/)** (needs WebGPU) · **[Read the technical report](paper/PAPER.md)**

![Six pictures from the three methods](paper/figures/fig-teaser.png)

## Where things stand

- **None of the three methods beats triangles at drawing a static scene.** On a real town (Hill Valley) they are
  about 11 to 56 times slower. Each makes something else cheap that triangles need a separate system for:
  shadows, collision, level of detail, small files.
- **The most checkable result so far is a file format, `RSI5`.** On two standard scans it makes files about
  1.2 to 1.4 times smaller than Draco's mesh mode at equal surface error, and decodes 4 to 8 times slower.
  That is against Draco storing normals. When Draco stores none and rebuilds them from its triangles (fair on
  these scans, at about 0.3 degrees more normal error), it is level with RSI5 on both scans: 0.87 to 1.17 times
  RSI5's size, smaller at coarse precision and larger at fine. So RSI5 is not yet shown to be ahead on scans. It solves an easier problem than Draco and its idea is not new; see [the section below](#rsi5-what-was-measured).
- Everything here is early: weeks of work, one machine, demos rather than engines, nothing peer reviewed.
  Film, forum posts and some figures in the report predate the latest measurements.

## The three methods

| Method | Folder | Idea | What it gives | Cost today |
|---|---|---|---|---|
| Resonant surfaces | `resonant/` | A shape is a list of small oriented wave packets; the surface is where their phases agree. | Depth, normals, shadows, gathered light, glass, mist, a distance query and level of detail from one sum. | Moving showcase scene: 1.0 ms static, 1.7 ms dynamic at 1080p. Hill Valley with textures: 1.9 to 3.3 ms against 0.07 ms for triangles. |
| Support maps | `wild/` | A convex part is stored as an image of its farthest point in every direction. | The same image is drawn, casts soft shadows and is the collider. | 1,024 bodies simulated and drawn with soft shadows in about 2.2 ms at 1280 by 800. Hill Valley as sealed solids with shadows: 1.0 to 1.3 ms against 0.1 ms for triangles. |
| One thread | `thread/` | One curve wound over the surface so any prefix is the whole shape at lower detail. | Not a renderer. A storage order and a family of packet codecs, ending in `RSI5`. | See below. |

Demos: `resonant/index.html` (Babylon.js), `resonant/engine.html` (pure WebGPU tile engine), `wild/index.html`,
`wild/collide.html`, `wild/scene.html`, `wild/sdf-baseline.html` (sphere-tracing baseline), `thread/`.
Each method folder has a `CONCEPT.md` with the maths, the closest prior work, results and limits.

## RSI5: what was measured

`RSI5` is the file format for resonant-surface packets. It does not store the points it is given. It places
its own points on the surface, at positions the decoder can work out for itself, and sends one predicted
height residual for each, level by level, plus normals and colour.

**On standard scans** (Stanford bunny, 35,947 vertices; Armadillo, 172,974 vertices; 10-bit normals; no colour;
one run each; `RD_SCANS=bunny,armadillo node thread/rd_compare.mjs`):

| Scan | Position bits | RSI5 | Draco mesh | G-PCC octree, positions only |
|---|---|---:|---:|---:|
| Bunny | 12 | 61.6 KB | 77.1 KB | 70.0 KB |
| Bunny | 14 | 69.3 KB | 91.4 KB | 96.6 KB |
| Bunny | 16 | 78.4 KB | 117.0 KB | not run |
| Armadillo | 12 | 290.7 KB | 425.2 KB | 256.4 KB |
| Armadillo | 14 | 317.0 KB | 448.7 KB | 384.8 KB |
| Armadillo | 16 | 357.2 KB | 500.7 KB | not run |

- At the same bit setting RSI5 is 1.25 to 1.5 times smaller but its surface error is about 1.5 times Draco's.
  Interpolated to equal surface error (0.001% to 0.01% of model radius), Draco mesh is 1.21 to 1.40 times the
  size of RSI5 on the bunny and 1.36 to 1.43 times on the Armadillo. That holds only against Draco with stored
  normals and on a one-sided error; see the top of this page, and `PAPER_NOTES.md` (2026-12-25) for the later
  two-sided tables and the second version of the format, which this section does not cover.
- Decode: 151 ms against 26 ms on the bunny, 1.15 s against 0.16 s on the Armadillo. A fast mode halves
  RSI5's time for up to 10% more bytes.
- G-PCC is the MPEG point-cloud reference software. It codes positions only here, while RSI5 also carries
  normals; the result is mixed.

**What this does not show**

- **It is not the same job as Draco.** Draco returns the vertices and triangles it was given. RSI5 returns a
  different set of points on the same surface. Where the original mesh must be kept, RSI5 is no replacement.
- **The idea is old.** Sending one number per re-sampled point goes back to normal meshes (Guskov et al., 2000)
  and, for points without a mesh, progressive point set surfaces (Fleishman et al., 2003). The search and links
  are in [PAPER_NOTES.md](PAPER_NOTES.md).
- **A simple coder in that older style beat RSI5** on shapes laid out on its grid (`thread/resample_baseline.mjs`):
  13.7 against 23.3 KB on a sculpted mesh, 25.6 against 42.5 KB on a lidar height grid. Those coders need the
  surface to be a radial function or a height field; RSI5 needs no base mesh and no layout, which is what it adds.
- **Synthetic shapes flatter it.** On smooth shapes we generated, RSI5 is 2 to 4 times smaller than Draco mesh.
  Quote the scan figures, not these.
- **Not yet done:** scans with colour, settings coarser than 12 bits, a published re-sampling codec run on the
  same data, more than one run.

The scans and the G-PCC build are not in the repository (`thread/external/` is git-ignored); the header of
`thread/scan_cases.mjs` says where they come from.

## Other measured results

One run each on one machine unless the notes say otherwise; details and settings in [PAPER_NOTES.md](PAPER_NOTES.md).

- **Resonant surfaces, accuracy:** on the moving showcase scene, 0.08% to 0.17% of rays miss the surface and
  surface RMS error is 0.09% of model size, across five animation poses.
- **Resonant surfaces, files:** the showcase scene is 41.7 KB as a compact `.rsi` file (14-bit positions,
  10-bit normals) and decodes in about 135 ms.
- **Support maps, accuracy:** the drawn shape and the collider agree to about 0.0002 units at the median.
- **Support maps, soft shadows:** correlation with a 64-ray reference of 0.9987 on the car scene.
- **Start-up:** `wild/index.html` reaches its first frame in about 3.3 s with a warm shader cache.

## Run

```
npm install
npm start
```

Then open http://localhost:8123 in a browser with WebGPU (current Chrome or Edge). The demos must be served
from localhost; opening the files directly disables WebGPU.

Codec scripts (Node): `node thread/rd_compare.mjs` (RSI5 against Draco and the re-sampling baselines on
generated shapes), `node thread/subdiv_compress.mjs`, `node thread/advanced_compress.mjs`.

## Repository

`main` holds the merged state of every method; each method also has a branch `method/<name>`. Measurements,
limits and prior work for the eventual article are logged in [PAPER_NOTES.md](PAPER_NOTES.md). Rules for
anyone, human or AI agent, working here are in [AGENTS.md](AGENTS.md).

## Credit and AI disclosure

Directed and architected by the repository owner, who set the aim, asked the questions that started each
method, chose what to keep and judged the results. The concepts, mathematics, code, measurements, literature
searches and text were produced by Claude (Anthropic) under that direction. Nothing here has been peer
reviewed; the report's "Threats to validity" section lists what to distrust first.
