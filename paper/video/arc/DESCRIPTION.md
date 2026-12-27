# YouTube text for "We tried to replace the triangle" (second cut, 10 min 1 s)

Chapter times come from `m2/cut.txt`. Figures are those in PAPER_NOTES.md, 2026-12-27. The film is not
published; the title is the owner's to choose.

## Title

```
We tried to replace the triangle. Here is what survived.
```

Alternatives:

```
We tried to kill the triangle. The triangle won. (What we kept anyway)
```

```
Two AIs and a graphics programmer tried to replace triangles. We measured everything.
```

```
Replacing triangles in real-time rendering: what failed, what survived, and the test against RTX hardware
```

## Description

```
We set out to draw 3D scenes without triangles. This film is the whole arc: where it started, what failed, which of our own headlines did not survive a second run, what survived, and what happened when we left the browser and tested against ray-tracing hardware.

Short version: we did not replace the triangle. On ordinary static scenes every method here is slower than triangles. What is left is three parts that work beside triangles, and a set of measurements of where each one is worth its cost.

What survived
• A light grid: bounced light from a small grid of surface samples (4.3 MB). In the browser it costs 1.25 to 1.6 times less per frame than tracing triangles in software at equal rays, at similar error, and it follows walls that open and parts that move.
• Support maps: one function per body draws it, collides it and reflects it. 65,536 bodies, every one different and changing shape. Triangles built on the fly with the same lighting are 5% to 25% faster, with about ten times the error in shape.
• Lighting by cones: 1.84 ms against 3.60 ms for one ray a pixel with a denoiser, at similar error (still frames only).
• Grids for fluids and clouds: a fluid surface at about 1.4 times the cost of marching cubes for far lower error; clouds, smoke and fire with about half the error of two game-style methods as we built them.
• The same light grid nested four deep over a kilometre of world, 3.8 ms a frame. In our own check three grids were more accurate than four.

The test against ray-tracing hardware (native DirectX 12, RTX 5080, the Sponza building)
• Still scene: hardware rays are 2.4 to 4.6 times faster than the grid and 3 to 5 times more accurate.
• The grid is smaller (4.3 MB against 15.5 MB) and changes almost for free; the hardware pays at least 0.13 ms for any change.
• One part changed, 58,000 rays a frame: grid 0.14 ms, hardware 0.19 ms (refit) or 0.35 ms (rebuild). At 1.9 million rays the hardware wins even when it rebuilds everything.
• Hardware rays for the first bounce with the grid for the rest: about 1.9 times cheaper than hardware rays throughout, at 1.2 to 1.6 times the error. A better organised hardware scene would probably close most of that gap; that is an estimate, not a measurement.

What did not survive
• Wave packets as a replacement for triangles: about 12 times slower with direct light on a real building, 30 to 50 times on a town.
• "Beats every triangle stack", "zero flicker", "a thousand times faster than path tracing", "zero volume error": each fell to a second run or a fairer baseline, and the film says how.
• A compression idea, detail that follows the eye, sorted translucent layers, slice-shaped cuts, occlusion culling: no gain, or a known method does it better.

What this is not: no single technique here is new. The baselines are our own versions of the methods games use, not a game engine. Everything is one machine and one or a few runs. Flicker while things move is not measured, and no person has taken a perception test. Nothing has been peer reviewed.

Chapters
0:00 We tried to replace the triangle
0:10 How this was made
0:27 Where it started: three ideas
1:04 The first wall: real scenes
1:35 What else did not work
2:09 How the numbers are checked
2:25 Claims that did not survive a second run
2:59 The same job on both sides
3:38 A grid that carries light
4:09 Bodies that change shape, and lighting by cones
4:57 Water
5:12 Clouds, smoke and fire
5:33 Cloth, and a light grid for a kilometre of world
6:34 Everything at once
6:49 The test outside the browser: ray-tracing hardware
7:51 Both together
8:12 Packets in native code
8:46 Where it started, and where it is
9:17 Still owed
9:49 Credits

Code, lab notes and how to reproduce every number: https://github.com/Pryme8/perception-rendering-lab
Live demos (a WebGPU browser and a strong GPU; the Sponza pages and the native test run from a local copy only): https://pryme8.github.io/perception-rendering-lab/
Earlier film on the same project: https://youtu.be/aAc3wzRM9cA

Credits
Architect and director: Andrew V. Butt Sr., aka Pryme8 (pronounced "Primate").
Orchestration, checking, script and narration text: Claude, an AI model made by Anthropic, working as Claude Code.
Most of the pages shown, the triangle baselines, the references and the native benchmark: a second AI agent. Earlier claims reviewed by a third (Grok).
Figures reported by one agent were re-run by another before they were recorded.
Models: Sponza (Khronos glTF sample assets), Hill Valley (Babylon.js sample scene), Stanford bunny. Voice: the Kokoro speech model (Apache-2.0), synthetic. Edit and music bed: MusicMachine.

This video was made with AI assistance: the narration voice is synthetic and the script was written by an AI model under the author's direction.
```

## Tags

```
WebGPU, real-time rendering, global illumination, ray tracing, DXR, RTX, surfels, voxel cone tracing, clipmap, support functions, GJK, point-based rendering, volumetric clouds, fluid rendering, Sponza, graphics research, AI assisted research
```

## When uploading

YouTube asks whether the video contains altered or synthetic content. The voice is synthetic, so answer yes.
The opening card reads "We tried to replace the triangle"; a title that starts with those words matches it.
