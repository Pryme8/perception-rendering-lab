# Perception rendering lab

Three ways to represent and draw 3D shapes without triangles, each a working WebGPU demo with measurements
against a reference. The aim is rendering that borrows from how people and animals perceive the world.

**[Read the technical report](paper/PAPER.md)** (definitions, propositions with proofs, measurements, limits,
prior work, and a plain statement of how AI was used).

![Six pictures from the three methods](paper/figures/fig-teaser.png)

None of the three beats triangles at drawing a static scene. Each makes something else cheap that triangles
need a separate system for.

All three are at a very early stage of research and development: weeks of work, one machine, demos rather than
engines. The numbers here are a first measurement, not a ceiling. Where effort went into speed it paid quickly
(support maps went from 6.6 to 57 times slower than triangles to about 3 to 9; the resonant packet build for a
345,451-packet town went from 22.3 s to 0.24 s by moving to the GPU), and much is still untried, so further gains
in speed and capability look likely. They are not yet shown.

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
