# Shot list: "Three methods, one frame"

All at 1280 by 800, `?hideui=1`. "HAVE" = the page shows it today. "NEED" = a buffer view to be added
(brief below, sent to the second agent). Clips go to the git-ignored `paper/video/footage/three/`.

| # | Section | Shot | Source | State |
|---|---|---|---|---|
| 1 | 1 | Title over slow move through the hybrid Sponza | `resonant/sponza-hybrid.html?view=0&preset=courtyard` | HAVE |
| 2 | 2 | Triangle depth buffer | hybrid `view=depth` | NEED |
| 3 | 2 | Sun shadow map | hybrid `view=shadowmap` | NEED |
| 4 | 2 | Triangles, direct light | hybrid `view=2` | HAVE |
| 5 | 3 | Packets only, courtyard | `resonant/sponza.html?view=0` | HAVE |
| 6 | 3 | Tile heatmap (packets per tile) | `resonant/sponza.html?view=4` | HAVE |
| 7 | 3 | Packets drawn as outlined discs, sized as stored | sponza `view=discs` | NEED |
| 8 | 3 | Split: triangles left, packets right, close on an arch | either page, `view=split` | NEED |
| 9 | 4 | Bounced light only | `resonant/sponza.html?view=3` or hybrid `view=3` | HAVE |
| 10 | 4 | The light-carrying packets as dots coloured by the light they hold, with grid cells | hybrid `view=surfels` | NEED |
| 11 | 5 | Wipe: direct only to with bounced light | hybrid `view=2` then `view=1` | HAVE |
| 12 | 6 | Body id buffer | hybrid or atrium `view=ids` | NEED |
| 13 | 6 | Normals buffer | `view=normals` | NEED |
| 14 | 6 | Shadow tiles (count of bodies per tile) | `view=shadowtiles` | NEED |
| 15 | 6 | Neighbour grid occupancy | `view=grid` | NEED |
| 16 | 6 | A body morphing, close | atrium, `preset=mirror` | HAVE |
| 17 | 7 | Full hybrid, then layer ownership | hybrid `view=0`, `view=4` | HAVE |
| 18 | 8 | Hall of mirrors, two presets | `wild/atrium.html?preset=hall`, `mirror` | HAVE |
| 19 | 9 | Table card: what failed / what worked / what is owed | made in MusicMachine | to make |
| 20 | 9 | Credit card | made in MusicMachine | to make |

## Brief for the buffer views (second agent)

Add debug views to `resonant/sponza-hybrid.html`, `resonant/sponza.html` and `wild/atrium.html`, selectable by
`?view=<name>` and from the View list, each a plain full-screen display of data the page already has:
`depth` (linear, near bright), `shadowmap`, `normals`, `ids` (body id as a hashed colour), `shadowtiles` and `grid`
(counts as a heat scale), `surfels` (light-carrying packets as dots in their held colour, grid cell edges faint),
`discs` (every packet as an outlined disc at its stored radius), and `split` (left half triangles direct, right
half the page's main mode, with a 2 pixel divider). No change to the default path or its timings; say in the
hand-off which views read real buffers and which are re-derived for display. Also, for the film's honesty:
time the bounced-light pass over 32 repeats so its cost has a resolution finer than the timer's 0.066 ms step.
