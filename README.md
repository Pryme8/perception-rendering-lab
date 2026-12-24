# Perception rendering lab

Experiments in 3D rendering methods that try to come closer to how people and animals perceive the world
than conventional renderers do. Each method is a self-contained WebGPU demo with its own write-up.

| Method | Folder | Branch | Idea |
|---|---|---|---|
| Resonant surfaces | `resonant/` | `method/resonant-surfaces` | Wave packets; a surface is where their phases agree. Babylon.js + WebGPU. |
| One thread | `thread/` | `method/one-thread` | The whole shape as one framed curve; any prefix is a coarser model. |
| Support maps | `wild/` | `method/support-maps` | Convex shapes stored as farthest-point images and drawn directly. |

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

## Credit

Directed and architected by the repository owner. Most concepts, the code and the measurements were produced
by Claude (Anthropic) under that direction.
