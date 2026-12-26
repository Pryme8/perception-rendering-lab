# Ball scene film: shot list (draft 1)

About three and a half minutes. One block of shots per narration section, cut to the narration. Numbers on
screen must match PAPER_NOTES.md ("Ball scene at scale and packet matter" and its correction, 2026-12-25).
Clips were recorded on 2026-12-25 (table at the end). Clips are recorded with `paper/video/record.js` and `recv.mjs`, canvas only, at
1280 by 800, in real time. Record with the Browser pane visible and nothing else using the GPU.

All ball clips: `wild/balls.html?hideui=1` plus the options given. Camera through `balls.cam` (yaw, pitch, zoom).

| # | Narration section | Picture | Source |
|---|---|---|---|
| 1 | Cold open | Slow orbit over the default scene, starting close so single bodies and mirrors read, pulling back to the whole arena | Clip b1: default (16,384 bodies, 1,024 lights), zoom from about 2.5 to 0.8, 14 s |
| 2 | Who is talking | Title card: "A thousand lights, no triangles" / "a follow-up report". Then b1 continues under the voice | Card |
| 3a | One function: "one small function" | Drawn diagram: one convex shape, an arrow sweeping round it, a dot marking the farthest point in each direction. Four labels light in turn: draw, collide, shadow, reflect | Drawn |
| 3b | One function: "two shapes can be blended" | Close-up of morphing bodies beside a mirror ball; hold on one body going box to pill and back | Clip b2: `?n=1024&lights=48`, zoom about 3, 12 s |
| 4 | One grid | Diagram over footage: a grid drawn across the arena; one cell highlighted, first with "physics: neighbours", then "light: nearby lamps", then a ray stepping cell to cell for "reflections" | Drawn over a still from b2 |
| 5 | Scaling up | Five clips in a row, each 5 to 6 s, same camera move, with a counter card in the corner: bodies, lights, ms a frame, frames a second | Clips b3 to b7, below |
| 6a | How right is it | Split screen: fast picture, slow reference, and the difference brightened. Caption "RGB RMS error 0.023 at 16,384 bodies; reference noise 0.008" | Needs a small hook to show the reference and difference images from `balls.accuracy`; not built |
| 6b | "Some of that speed was bought" | Card: "Far lights are grouped: no sharp shadows from them" | Card |
| 7 | Matter | Three blobs fall, fuse and splash; let the torn edges show | Clip m1: `resonant/matter.html?hideui=1`, reset then record 6 s; then preset `split`, 5 s |
| 8 | What this is not | Card, three lines: "No single technique is new" / "No triangle scene with the same lighting to compare" / "One computer, one run each" | Card |
| 9a | Close: "You do not have to take our word" | Screen capture of the README section "Reproduce the numbers", then the console running `balls.accuracy` and printing 0.0234 | To record |
| 9 | Close: "The links are below" | Links card: github.com/Pryme8/perception-rendering-lab and the Pages site; credit "Andrew V. Butt Sr., aka Pryme8"; "Built with AI agents; measurements re-run before reporting". b1 behind | Card |

## Scaling clips and their counter cards (section 5)

GPU time is the median of 40 frames at 1280 by 800, orchestrator's run. Frames a second is 1000 divided by it,
rounded down; the recording itself may run slower because the recorder shares the GPU. Say so in the description.

| Clip | Options | Card |
|---|---|---|
| b3 | `?n=1024&lights=48` | 1,024 bodies · 48 lights · 5.0 ms |
| b4 | default | 16,384 bodies · 1,024 lights · 13.6 ms · 73 fps |
| b5 | `?n=16384&lights=16384` | 16,384 bodies · 16,384 lights · 15.7 ms · 63 fps |
| b6 | `?n=131072&lights=1024` | 131,072 bodies · 1,024 lights · 31.5 ms · 31 fps |
| b7 | `?n=262144&lights=1024` | 262,144 bodies · 1,024 lights · 48.4 ms · 20 fps · 504 MB |

## Known problems to solve while recording

- **Big scenes need a closer camera.** At 262,144 bodies the default view shows the pile as fine grain
  (`paper/figures/sm-balls-262k.png`). Start each scaling clip close and pull back, so the count is felt.
- **All lights on washes out.** With every body glowing the picture goes pastel
  (`paper/figures/sm-balls-16k-allglow.png`). Either show it briefly and say so, or lower the glow for that clip
  and note it; do not hide it.
- **The matter splash is over in about a second.** Record at 60 frames a second or raise the viscosity
  (`?visc=`) so the merge can be seen; if viscosity is changed, the timing figures quoted do not apply to it.
- **Shot 6a needs code** in `wild/balls.html` (the second agent's file): a way to put the reference and the
  difference on the canvas. Without it, use a card with the numbers only.
- **Section 5 says "runs out of memory".** The exact statement is that buffers reach 504 MB against a 512 MB
  limit requested from the browser on this machine. Keep the card precise even though the voice is plain.

## Still figures already captured (1280 by 800)

`paper/figures/sm-balls-1k.png`, `sm-balls-16k.png`, `sm-balls-16k-allglow.png`, `sm-balls-262k.png`,
`res-matter-fuse.png`, `res-matter-splash.png`.

## Recorded clips (2026-12-25, orchestrator)

In `paper/video/footage/` (git-ignored), WebM VP9, 1280 by 800, canvas only, real time, Browser pane visible.
"Drawn" is the frame rate the page reached while the recorder was running; "in file" is what the recorder kept.
Each scaling clip starts about 10 units from the pile and pulls back to the whole arena.

| File | Length | Scene | Drawn | In file |
|---|---:|---|---:|---:|
| `b1-balls-open.webm` | 14 s | 16,384 bodies, 1,024 lights; close, then pull back with a slow turn | 77 fps | 30 fps |
| `b2-balls-closeup.webm` | 12 s | 1,024 bodies, 48 lights; held close on mirrors and morphing bodies | 164 fps | 30 fps |
| `b3-balls-1k.webm` | 6 s | 1,024 bodies, 48 lights | 164 fps | 30 fps |
| `b4-balls-16k.webm` | 6 s | 16,384 bodies, 1,024 lights | 76 fps | 30 fps |
| `b5-balls-16k-allglow.webm` | 6 s | 16,384 bodies, all glowing (washed out to pastel, as noted above) | 67 fps | 30 fps |
| `b6-balls-131k.webm` | 7 s | 131,072 bodies, 1,024 lights | 28 fps | 19 fps |
| `b7-balls-262k.webm` | 8 s | 262,144 bodies, 1,024 lights | 16 fps | 15 fps |
| `m1-matter-drop.webm` | 7 s | Matter, "Drop and fuse", 16,384 packets, default viscosity | 165 fps | 60 fps |
| `m2-matter-split.webm` | 6 s | Matter, "Collide and split" | 165 fps | 60 fps |

Notes for the edit:
- The drawn rates with the recorder running are a little below the quoted GPU times would give (28 against 31
  at 131,072; 16 against 20 at 262,144). Put the measured GPU time on the counter cards, and say in the
  description that recording costs some frame rate.
- b6 and b7 hold fewer than 30 frames a second in the file; do not speed them up or interpolate them.
- In m1 the three blobs fuse within the first third of a second and have splashed flat by 0.6 s; slow the
  first second to quarter speed (15 source frames a second remain) and label it "slowed 4 times".
- Not recorded: shot 6a (fast against reference), which needs code in `wild/balls.html`; the diagrams and cards.

## Added after the second agent's hand-off 19 (2026-12-25)

- **Shot 6a is now possible.** `balls.showCompare('split' | 'fast' | 'ref' | 'diff' | 'off')` after
  `balls.accuracy(...)` puts the fast picture, the slow reference and their difference times 8 on the canvas.
  Stills captured at 1,024 bodies, 48 lights, every pixel evaluated (no upsampling):
  `paper/figures/sm-balls-compare-fast.png`, `-ref.png`, `-diff.png`, `-split.png`. In the split view each panel
  is a different third of the picture, not the same region three times; for a like-for-like shot, cut between
  the full `fast`, `ref` and `diff` stills.
- **The card for 6a must quote the figure for what is shown:** at 1,024 bodies the error is 0.041 (matte 0.054,
  mirror 0.045, reference noise 0.013). The 0.023 in the narration is the 16,384-body figure, where the
  reference is evaluated at every fourth pixel and the on-canvas view is upsampled. Show both numbers on the card.
  The difference picture shows the error sits mostly where glowing bodies light their neighbours.
- **All-glowing clip re-recorded with lower glow:** `b5b-balls-16k-allglow-glow012.webm`, 6 s,
  `?n=16384&lights=all&glow=0.12`, drawn at 94 fps while recording. Shapes, shadows and mirrors read. Label it
  "glow lowered to 0.12 for visibility"; the 15.7 ms on the counter card was measured at glow 1, and the timing
  at glow 0.12 has not been measured. Still: `paper/figures/sm-balls-16k-allglow-dim.png`.
- **Shot 9a** (README and console on screen) is not recorded: the recorder captures the canvas only. Record it
  as an ordinary screen capture, or use a card.

## First cut (2026-12-25, orchestrator)

`paper/video/footage/balls/ball-scene-film.mp4` (git-ignored): 3 min 26 s, 1920 by 1080, 30 frames a second,
H.264 and AAC, 192 MB, -17 LUFS. Built by `prep.py`, `voice.py` and `film.py` in this folder; the M2 project is
`m2/film.json` and the cut list is `m2/cut.txt`. Voice: Kokoro, the first film's blend. Bed: the first film's.

Differences from the shot list above:
- Shots 3a and 4 are still diagrams (`diagram-support.png`, `diagram-grid.png`, drawn by `prep.py`) beside
  bullet text, not animations.
- Shot 6a is three full-frame stills in turn (fast, reference, difference), with both error figures on screen.
- Shot 9a (README and console on screen) is replaced by the "Check it yourself" card.
- Every clip plays at real speed and is cut or held to fit its words; the scaling clips are cut after 4 to 5 s,
  so the pull-back does not always finish. The matter drop is slowed four times for its first 5 s and says so.
- Clips are 16:10 and are scaled to fill 16:9, so a strip is lost top and bottom.
Checked: 19 still frames from the timeline (`m2/check-*.png`, not tracked), a contact sheet of six frames from
the export, loudness, and that the only black is the trimmed tail. Not watched end to end with sound.
