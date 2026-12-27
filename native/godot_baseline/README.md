# Godot 4 as an outside baseline for bounced light on Sponza

A small Godot project that loads the same Sponza file our pages use, sets the same camera, sun, three moving shadowed
lanterns and twelve moving slabs, and times the frame with the engine's own GPU timer
(`RenderingServer.viewport_get_measured_render_time_gpu`) with each of Godot's real-time bounced-light methods.
Written and run by the orchestrator on 2026-12-27.

## Run

Godot is not in the repository. The official `Godot_v4.8-stable_win64.exe.zip` (70 MB, github.com/godotengine/godot
releases, SHA-512 checked against the release's `SHA512-SUMS.txt`) is unpacked in the git-ignored `thread/external/godot/`.
Sponza is in the git-ignored `thread/external/sponza/`.

```
thread/external/godot/Godot_v4.8-stable_win64_console.exe --path native/godot_baseline -- --sponza=<absolute path>/Sponza.gltf --out=<absolute path>/native/godot_baseline
```

Options after `--`: `--configs=none,sdfgi,...` and `--frames=120`. A window opens for about a minute. `RESULTS.json`
holds every row; a still of each setting is written beside it (git-ignored; three are kept in `paper/figures/godot-sponza-*.jpg`).

## What is the same as on our pages, and what is not

Same: the model (262,267 triangles, base-colour textures only; every material made plain diffuse, because the normal and
metal-roughness maps are not on disk and our pages shade base colour only), the two camera positions and field of view, the
sun direction with one 2048 shadow map, the lantern paths, the two frame sizes, the GPU (RTX 5080).

Not the same: Godot runs natively on Vulkan and our pages run in the browser; Godot's frame includes its own depth pre-pass,
three cube shadow maps and tone mapping; light intensities are not matched; the slabs follow our own paths, not the page's;
there are no openings in the walls. Whole-frame times are therefore loose; the cost a lighting method adds over "none" is
the cleaner figure.

## Figures (GPU ms a frame, median of 120 frames after 90 to settle; lights and slabs moving, still in brackets)

Two runs agreed within 3.2% on every row; the first is shown.

| Setting | 1280 by 800, courtyard | 1280 by 800, colonnade | 1080p, courtyard | 1080p, colonnade |
|---|---:|---:|---:|---:|
| No bounced light (sky ambient) | 0.53 (0.32) | 0.49 (0.27) | 0.75 (0.51) | 0.60 (0.38) |
| SDFGI, default settings | 0.92 (0.68) | 0.84 (0.61) | 1.14 (0.90) | 1.06 (0.86) |
| SDFGI, lighting at half size | 0.90 (0.67) | 0.80 (0.56) | 1.06 (0.86) | 1.01 (0.81) |
| VoxelGI, 128 cells | 0.73 (0.49) | 0.63 (0.40) | 1.02 (0.79) | 0.94 (0.74) |
| VoxelGI, 128 cells, half size | 0.61 (0.38) | 0.55 (0.32) | 0.87 (0.65) | 0.75 (0.49) |
| VoxelGI, 256 cells | 0.74 (0.53) | 0.66 (0.44) | 1.11 (0.86) | 0.98 (0.76) |
| VoxelGI, 256 cells, half size | 0.62 (0.41) | 0.55 (0.32) | 0.87 (0.65) | 0.80 (0.56) |

Added over "no bounced light" with everything moving: SDFGI 0.31 to 0.46 ms; VoxelGI 0.14 to 0.38 ms at full size and
0.06 to 0.20 ms at half size. Baking the VoxelGI, which any change to fixed geometry needs, took 1.41 to 1.54 s at 128 cells
and 2.85 to 3.09 s at 256 (wall time, three bakes in each of two runs).

Settings as shipped: SDFGI 4 cascades, 0.2 m smallest cell, 1 ray a probe a frame, 5 frames to converge; VoxelGI quality low.

## Not measured

How accurate Godot's lighting is. Godot has no path tracer to score against and its pictures cannot be compared with ours
pixel for pixel (different shading and exposure). The SDFGI picture at default settings is much darker in the nave than
either VoxelGI or our pages. Also not measured: what SDFGI pays when fixed geometry changes, other quality settings, a
second scene, a second GPU.
