# Shot list: "We tried to replace the triangle" (working title), second version, 2026-12-27

The order of shots is the order in `narration.txt`, which carries each shot's on-screen text beside the words.
Second cut built 2026-12-27 (adds the open-world light grid, hand-off 63): 10 min 1 s, 122 spoken lines, 41 shots, 1920 by 1080 at 30 frames a second, in the
git-ignored `paper/video/footage/arc/arc-film.mp4`. Shot times are in `m2/cut.txt`. Build:

    python paper/video/arc/prep.py
    Z:/Work/models/kokoro/venv/Scripts/python.exe paper/video/arc/voice.py
    m2 serve --port 8791 --no-audio            (from Z:/Work/gitHub/FLMaestro)
    python paper/video/arc/film.py export

## Clips that exist (git-ignored `paper/video/footage/`)

| Clip | Where | Used for |
|---|---|---|
| `x2-resonant-principle`, `r1-show-effects`, `r2-figure-modes`, `w2-morph`, `t2-thread-winding` | `footage/` (first film) | Section 2, where it started |
| `w6-town-sealed`, `r7-city-orbit` | `footage/` (first film) | Section 3, the town |
| `t05-sponza-packets-before`, `t06-sponza-packets-fixed`, `t09-sponza-split`, `t07-sponza-tile-heatmap`, `t04-hybrid-tri-direct` | `footage/three/` | Sections 3 and 5 |
| `t24-sponza-tri-bvh`, `t25-balls-tri-parity`, `t26-balls-support-maps` | `footage/three/` | Section 6, the same job on both sides |
| `t11-hybrid-surfels`, `t12-hybrid-tri-plus-bounce` | `footage/three/` | Section 7, the light grid |

Looked at before the cut (one frame each): every reused clip shows what its line says. The town as wave
packets is `r7-city-orbit` (the finished town), not `s1-town-streaming`.

## Clips recorded for this film, 2026-12-27 (1280 by 800, 60 frames a second, VP9, `?hideui=1`; git-ignored `paper/video/footage/arc/`)

Recorded from the page's canvas through `paper/video/recv.mjs`, with a slow drag sent to the page for the camera.

| Clip | Page | What it shows | Length |
|---|---|---|---|
| `a01-living-world` | `resonant/living-world.html?hideui=1` | Slow pan across the courtyard with the figures wading; used three times, each use continuing where the last stopped | 35 s |
| `a02-bit-radiance` | `resonant/bit-radiance.html?hideui=1&preset=courtyard`, "Animate Breaches" ticked | Courtyard with the moving slabs, slow pan | 11 s |
| `a03-megacrowd` | `wild/megacrowd-vct.html?hideui=1&n=65536` | 65,536 bodies: low view, a view from above, then the page's close-up camera (the first change of view is a stray click during recording, kept as a cut) | 16 s |
| `a04-cone-gloss-v2` | `wild/cone-gloss-v2.html?hideui=1&view=7&n=4096` | Split: cones left, one ray with a denoiser right; slow orbit; plays forward then back | 12.5 s |
| `a05-levelset-fast` | `resonant/levelset-fast.html?hideui=1&mode=5&preset=overview` | Split: level set left, marching cubes right; the pour restarted four times so the splash shows | 16 s |
| `a06-bit-clouds` | `resonant/bit-clouds-game.html?hideui=1&regime=fire_ash_plume&view=split_bit_beer`, then `split_bit_froxel` after 11 s | Plume with fire: our method left, the game-style method right | 22.5 s |
| `a07-soft-tear` | `wild/soft-tear.html?hideui=1`, "Launch Blade Barrage" pressed after 1.2 s | Four banners and two blocks being cut | 10 s |
| `a08-balls-16k` | `wild/balls.html?hideui=1` | 16,384 bodies, 1,024 glowing, slow orbit | 14 s |
| `a09-balls-262k` | `wild/balls.html?hideui=1&n=262144` | 262,144 bodies; the page ran at about 20 frames a second while being recorded, and the clip shows that | 13 s |
| `a10-clipmap-flight` | `resonant/clipmap-world.html?hideui=1&preset=valley_overview` | One-way flight along the page's own valley curve from z = -70 to 110 m, set frame by frame through `__CLIPMAP_APP__.setCamera`, about 5.6 m/s. The page's own 60 m/s flight is a 6 s loop that spends a third of each lap close to a hillside, so it was not used | 32 s |
| `a11-clipmap-cascades` | the same with `&view=cascade_overlay` | The same flight coloured by which of the four grids lights each pixel | 29 s |

The page's own split labels on `a06` are HTML and are not in the recording; the card names the halves.
Clips with moving bodies, fluid or cloth are never reversed; `a04` and five Sponza clips with a still scene
play forward then backward (list in `prep.py`).

## Stills

| Still | Source | Note |
|---|---|---|
| `native-hw-tri.png` | `native/dxr_bench/render_hw_tri.png` | Native triangle rasterisation, courtyard |
| `native-tile-pkt.png` | `native/dxr_bench/render_tile_pkt.png` | Native packets as plain discs, same view; plants and thin edges are visibly rougher |
| `native-hybrid.png` | `native/dxr_crossover/render_hybrid_gi.png` | Sponza with 24 coloured boxes and 8 wall openings, lit by hardware first bounce plus grid |

A wipe between the two stills under the last two lines of section 10 would show the difference better than a hard cut.

## Cards (made in MusicMachine)

How this was made; What else did not work; Claims that did not survive a second run; The light grid against
triangle ray tracing in software; The light grid against ray-tracing hardware; Where it started, and where it
is; Still owed; Credits (laid by `film.py`, silent).

## Not in the film

The codec figures in detail, curved packets, slice-shaped cuts on the notched plate, the hall of mirrors, the
buffer views, caustics, jointed figures: all in the notes and the earlier cuts. The section on how numbers are
checked names no agent; say "a second agent" throughout.

## To check before publishing

Every figure against PAPER_NOTES.md once more (sections: audits of hand-offs 44 to 60, equal features, ball
scene baseline). Pronunciation of "Sponza" and "caustics". The line "we estimate that a better organised hardware scene would
close most of that gap" rests on one measured part (a top-level-only rebuild, 0.021 ms) and arithmetic; if the
second agent measures the instanced set-up, replace the estimate with the figure.
