# Perception rendering lab

Three ways to represent and draw 3D shapes without triangles, each a working WebGPU demo with measurements
against a reference. The aim is rendering that borrows from how people and animals perceive the world.

**[Watch the 13-minute film](https://youtu.be/aAc3wzRM9cA)** · **[Try the live demos](https://pryme8.github.io/perception-rendering-lab/)** (needs WebGPU)

**[Read the technical report](paper/PAPER.md)** (definitions, propositions with proofs, measurements, limits,
prior work, and a plain statement of how AI was used).

![Six pictures from the three methods](paper/figures/fig-teaser.png)

None of the three beats triangles at drawing a static scene. Each makes something else cheap that triangles
need a separate system for.

All three are at an early stage of research and development: weeks of work, one machine, demos rather than
engines. The numbers here are working measurements, not a ceiling. Where effort went into speed it paid
quickly: support maps went from 6.6–57× slower than triangles to 2.5–9× (with Hill Valley, not re-measured after the last changes, dropping to
0.48 ms GPU / 0.3 ms CPU for 41,074 patches and 0.25 ms GPU / 0.2 ms CPU for 10,096 sealed solids, and
light-space tiled two-sided soft shadows running in 0.47 ms on the car vs 0.34 ms hard and 0.39 ms soft /
0.27 ms hard on 100 shapes at 1280×800, matching a 64-ray area-light reference to `r ≥ 0.9995`); the resonant
packet build for a 345,451-packet town went from 22.3 s to 0.24 s on the GPU and the moving multi-effect
showcase (`show`, shadows + GI + glass + mist + edge-AA) runs in 3.49 ms dynamic at 1080p (static scenes with
cached shadows + GI run in 0.55–2.19 ms); and One Thread's KD-tree walk sped up sparse point clouds by up
to 112× while beating both Morton and 3D Hilbert curves on unordered point clouds and real Gaussian splats.

| Method | Folder | Branch | Idea |
|---|---|---|---|
| Resonant surfaces | `resonant/` | `method/resonant-surfaces` | Wave packets; a surface is where their phases agree. Babylon.js + WebGPU (`index.html`) and a pure-WebGPU tile-compute + rigid-instancing engine (`engine.html`, 12 MB screen+shadow targets, compute GI, full-res glass, mist, Round-2 early-exit, per-pixel UV textures on Hill Valley at `2.02 ms` static / `4.13 ms` dynamic at 1080p vs `2.60 / 5.63 ms` Babylon and `0.062 ms` textured triangles, GPU frustum culling + progressive LoD + `shader-f16` 3 KB tile storage, progressive `RSI4` hierarchical CARC codec at `0.58 B/logical pkt` on 64 instanced buildings). |
| One thread | `thread/` | `method/one-thread` | One framed curve / lossless compression order; KD-tree walk + 2nd-order parabolic osculating-surface geometry + 360° hierarchical parent-subdivision MLS + 30-bit CARC (`advanced_compress.mjs`, `progressive_compress.mjs`, `packet_carc.mjs`) cuts oriented-surface packets by `31–38%` vs Thread+Brotli and `39–47%` vs Google Draco KD-tree (`5.27 B/pt` whole / `5.00 B/pt` progressive on `sphere`), while trailing Thread+Brotli on `arch` and LiDAR and Context Octree on real Gaussian splats. |
| Support maps | `wild/` | `method/support-maps` | Convex shapes stored as farthest-point images, drawn directly with tiled two-sided soft shadows (`index.html`, `0.194 ms` soft on car, cold startup cut to `3.47 s`), collided and simulated in GPU compute up to 1,024 bodies with 3D spatial grid broad phase + always-tiled GPU `64×64` circle-culled shadow binning (`collide.html`, `7.68 ms` soft render, `11.08 ms` combined at 1280×800), loaded from meshes (`scene.html`), and compared against both linear and proxy-bounded analytic SDF sphere tracing (`sdf-baseline.html`). |

`main` holds the merged state of every method plus the shared notes. Results, limits and prior work for the
eventual article are logged in [PAPER_NOTES.md](PAPER_NOTES.md). Rules for anyone (human or AI agent) working
here are in [AGENTS.md](AGENTS.md).

## Run

```
npm install
npm start
```

Then open http://localhost:8123 in a browser with WebGPU (current Chrome or Edge). The demos must be served
from localhost; opening the files directly disables WebGPU.

## Credit and AI disclosure

Directed and architected by the repository owner, who set the aim, asked the questions that started each
method, chose what to keep and judged the results. The concepts, mathematics, code, measurements, literature
searches and text were produced by Claude (Anthropic) under that direction. Nothing here has been peer
reviewed; the report's "Threats to validity" section lists what to distrust first.
