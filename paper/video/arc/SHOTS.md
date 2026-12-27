# Shot list: "We tried to replace the triangle" (working title), second version, 2026-12-27

The order of shots is the order in `narration.txt`, which carries each shot's on-screen text beside the words.
About 9 minutes 22 seconds at the second cut's speaking rate (112 spoken lines, 1,417 words, 40 shots);
not recorded, not voiced, not cut. Build scripts: copy `prep.py`, `voice.py` and `film.py` from
`paper/video/three/` when the cut starts.

## Clips that exist (git-ignored `paper/video/footage/`)

| Clip | Where | Used for |
|---|---|---|
| `x2-resonant-principle`, `r1-show-effects`, `r2-figure-modes`, `w2-morph`, `t2-thread-winding` | `footage/` (first film) | Section 2, where it started |
| `w6-town-sealed`, `s1-town-streaming` | `footage/` (first film) | Section 3, the town |
| `t05-sponza-packets-before`, `t06-sponza-packets-fixed`, `t09-sponza-split`, `t07-sponza-tile-heatmap`, `t04-hybrid-tri-direct` | `footage/three/` | Sections 3 and 5 |
| `t24-sponza-tri-bvh`, `t25-balls-tri-parity`, `t26-balls-support-maps` | `footage/three/` | Section 6, the same job on both sides |
| `b4-balls-16k`, `b7-balls-262k` | `footage/` (ball scene film) | Sections 6 and 8 |
| `t11-hybrid-surfels`, `t12-hybrid-tri-plus-bounce` | `footage/three/` | Section 7, the light grid |

Check before the cut: that `s1-town-streaming` shows the Hill Valley town (it was recorded for the first
film; if it shows another scene, record the town in `resonant/engine.html`), and that `b7-balls-262k` is
the support-map picture, since its card quotes both renderers.

## Clips to record (1280 by 800, 60 frames a second, `?hideui=1`, through `paper/video/recv.mjs`)

| Clip | Page | What to show | Length |
|---|---|---|---|
| `a01-living-world` | `resonant/living-world.html?hideui=1` | Slow orbit of the courtyard with the figures wading; used three times (open, section 9, close), so record 20 s | 20 s |
| `a02-bit-radiance` | `resonant/bit-radiance.html?hideui=1&preset=courtyard` | The wall openings going from closed to open and the slabs moving, so the change of light on the far wall is visible | 10 s |
| `a03-megacrowd` | `wild/megacrowd-vct.html?hideui=1` | 65,536 bodies, overview, then push in until single bodies and their change of shape read | 10 s |
| `a04-cone-gloss-v2` | `wild/cone-gloss-v2.html?hideui=1`, view 7 (split: cones against one ray with a denoiser) | Still camera, 4,096 bodies; the two halves should look alike | 8 s |
| `a05-levelset-fast` | `resonant/levelset-fast.html?hideui=1`, view 5 (split against marching cubes), camera `splash_closeup` | The splash; holes in the marching-cubes half should be visible | 8 s |
| `a06-bit-clouds` | `resonant/bit-clouds-game.html?hideui=1&regime=fire_ash_plume&view=split_bit_beer` | Plume with fire, our method beside the Beer-powder method; then `view=split_bit_froxel` for the last 4 s | 10 s |
| `a07-soft-tear` | `wild/soft-tear.html?hideui=1` | Press "Launch Blade Barrage" and record the banners tearing | 8 s |

Clips with moving bodies, fluid or cloth are never reversed. `a04` may play forward then backward if the
line runs long.

## Stills

| Still | Source | Note |
|---|---|---|
| `native-hw-tri.png` | `native/dxr_bench/render_hw_tri.png` | Native triangle rasterisation, courtyard |
| `native-tile-pkt.png` | `native/dxr_bench/render_tile_pkt.png` | Native packets as plain discs, same view; plants and thin edges are visibly rougher |
| `native-hybrid.png` | `native/dxr_crossover/render_hybrid_gi.png` | Sponza with 24 coloured boxes and 8 wall openings, lit by hardware first bounce plus grid; not looked at by the orchestrator yet |

A wipe between the two stills under the last two lines of section 10 would show the difference better than a hard cut.

## Cards (made in MusicMachine)

How this was made; What else did not work; Claims that did not survive a second run; The light grid against
triangle ray tracing in software; The light grid against ray-tracing hardware; Where it started, and where it
is; Still owed; Credits.

## Not in the film

The codec figures in detail, curved packets, slice-shaped cuts on the notched plate, the hall of mirrors, the
buffer views, caustics, jointed figures: all in the notes and the earlier cuts. The section on how numbers are
checked names no agent; say "a second agent" throughout.

## To check before voicing

Every figure against PAPER_NOTES.md once more (sections: audits of hand-offs 44 to 60, equal features, ball
scene baseline). Pronunciation of "Sponza" and "caustics". The line "we estimate that a better organised hardware scene would
close most of that gap" rests on one measured part (a top-level-only rebuild, 0.021 ms) and arithmetic; if the
second agent measures the instanced set-up, replace the estimate with the figure.
