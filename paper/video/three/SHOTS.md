# Shot list: "Three methods, one frame" (second version, 2026-12-26)

All clips are 1280 by 800, 60 frames a second, VP9, recorded from the pages with `?hideui=1` through
`paper/video/recv.mjs`. They are in the git-ignored `paper/video/footage/three/`. Every clip was checked by
one middle frame (contact sheet), not watched end to end.

The cut: `prep.py`, `voice.py` and `film.py` in this folder build the film in MusicMachine from
`narration.txt`, which carries the shots and on-screen text next to the words. The order of shots in the film
is the order in `narration.txt`, recorded with times in `m2/cut.txt`; it differs a little from the table below.
Ten clips of a still scene with a moving camera or a turning shape play forward and then backward (listed as
`BACK` in `prep.py`), at real speed both ways, so that long sentences do not sit on a frozen frame; clips with
moving bodies are never reversed. Three shots are stills from `paper/figures/` with the measured figures on them.

| # | Section | Shot | Source | Clip | Length |
|---|---|---|---|---|---|
| 1 | 1 | Slow move through the hybrid Sponza | `resonant/sponza-hybrid.html?view=0&preset=courtyard` | `t01-hybrid-full` | 8 s |
| 2 | 2 | Triangle depth buffer | hybrid, view 5 | `t02-hybrid-depth` | 5 s |
| 3 | 2 | Sun shadow map | hybrid, view 6 | `t03-hybrid-shadowmap` | 5 s |
| 4 | 2 | Triangles, direct light | hybrid, view 2 | `t04-hybrid-tri-direct` | 6 s |
| 5 | 3 | Packets only, first version | `resonant/sponza.html?baseline=1` | `t05-sponza-packets-before` | 7 s |
| 6 | 3 | Its packets as outlined discs | same, view `discs` | `t05b-sponza-discs-before` | 6 s |
| 7 | 4 | Packets only, repaired | `resonant/sponza.html` | `t06-sponza-packets-fixed` | 7 s |
| 8 | 4 | Tile map (packets per tile) | same, view 4 | `t07-sponza-tile-heatmap` | 7 s |
| 9 | 4 | Repaired packets as discs | same, view `discs` | `t08-sponza-discs` | 7 s |
| 10 | 4 | Split: triangles left, packets right | same, view `split` | `t09-sponza-split` | 7 s |
| 11 | 5 | Notched plate, no edge cuts | `resonant/engine.html?scene=ctCross&target=500&clips=0` | `t22-cross-no-cuts` | 6 s |
| 12 | 5 | Notched plate, edge cuts | same without `clips=0` | `t23-cross-cuts` | 6 s |
| 13 | 5 | Bumpy sphere, 15,498 flat packets | `resonant/engine.html?scene=ctBumpy&target=16000` | `t20-bumpy-flat-16k` | 6 s |
| 14 | 5 | Bumpy sphere, 3,867 curved packets | `...&target=4000&curved=1` | `t21-bumpy-curved-4k` | 6 s |
| 15 | 6 | Bounced light only, packets | `resonant/sponza.html`, view 3 | `t09b-sponza-bounce-only` | 7 s |
| 16 | 6 | Bounced light only, hybrid | hybrid, view 3 | `t10-hybrid-bounce-only` | 6 s |
| 17 | 6 | The light-carrying packets as dots, with grid cells | hybrid, view 11 | `t11-hybrid-surfels` | 6 s |
| 18 | 7 | Triangles with bounced light | hybrid, view 1 | `t12-hybrid-tri-plus-bounce` | 6 s |
| 19 | 7 | Split: direct only against the hybrid | hybrid, view 12 | `t17b-hybrid-split` | 6 s |
| 20 | 8 | Body id buffer | hybrid, view 8 | `t13-hybrid-ids` | 5 s |
| 21 | 8 | Normals buffer | hybrid, view 7 | `t14-hybrid-normals` | 5 s |
| 22 | 8 | Shadow tiles | hybrid, view 9 | `t15-hybrid-shadowtiles` | 5 s |
| 23 | 8 | Neighbour grid | hybrid, view 10 | `t16-hybrid-grid` | 5 s |
| 24 | 9 | Layer ownership | hybrid, view 4 | `t17-hybrid-layers` | 6 s |
| 25 | 10 | Hall of mirrors, two presets | `wild/atrium.html?preset=hall`, `mirror` | `t18-atrium-hall`, `t18b-atrium-mirror` | 8 s each |
| 26 | 10 | Hall of mirrors buffers: ids, normals, shadow tiles, grid | atrium, views 3, 2, 4, 5 | `t19-`, `t19b-`, `t19c-`, `t19d-atrium-*` | 4 s each |
| 27 | 11 | Table card: what failed, what was repaired, what is owed | to make in MusicMachine | | |
| 28 | 11 | Credit card | to make in MusicMachine | | |
| 29 | 7b | Triangles with their own bounced light (BVH rays, lantern shadow maps), slow walk forward | `resonant/sponza.html?view=tridp&hideui=1` | `t24-sponza-tri-bvh` | 9 s, plays forward then back |
| 30 | 10b | Ball scene from triangles: culling, level of detail, two-level BVH | `wild/balls.html?view=triParity&hideui=1` | `t25-balls-tri-parity` | 8 s |
| 31 | 10b | Ball scene from support maps, same camera | `wild/balls.html?hideui=1` | `t26-balls-support-maps` | 8 s |

Not recorded: the town's shadows before and after (the picture is identical, only the time changed; a table
card is enough). The ball scene was added on 2026-12-26 after the second agent's fix (clips 30 and 31), with
the cards of sections 7b and 10b (comparisons at equal lighting).

Notes for the edit: in clips 5 and 7 the camera walks forward from the courtyard position; 13 and 14 look the
same on purpose (both errors are far below a pixel) and need their packet counts and times as captions; clip
3 (shadow map) shows the light's view of the building from above, not a screen-space picture.
