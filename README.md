# Perception rendering lab

Three ways to represent and draw 3D shapes without triangles, each a working WebGPU demo with measurements
against a reference. The aim is rendering that borrows from how people and animals perceive the world.

**[Read the technical report](paper/PAPER.md)** (definitions, propositions with proofs, measurements, limits,
prior work, and a plain statement of how AI was used).

![Six pictures from the three methods](paper/figures/fig-teaser.png)

None of the three beats triangles at drawing a static scene. Each makes something else cheap that triangles
need a separate system for.

| Method | Folder | Branch | Idea |
|---|---|---|---|
| Resonant surfaces | `resonant/` | `method/resonant-surfaces` | Wave packets; a surface is where their phases agree. Babylon.js + WebGPU. |
| One thread | `thread/` | `method/one-thread` | The whole shape as one framed curve; any prefix is a coarser model. |
| Support maps | `wild/` | `method/support-maps` | Convex shapes stored as farthest-point images and drawn directly; `wild/collide.html` collides them from the same images. |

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
