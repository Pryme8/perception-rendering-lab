# Video outline and shot list (draft 2, after the 2026-12-24 optimisation pass; for the owner to steer)

Working title: **Three ways to draw without triangles: what worked, what did not**

Target length 11 to 13 minutes. Audience: curious viewers with no graphics background; the report is for the experts.
Every number on screen comes from `PAPER_NOTES.md` and is shown with what it was measured on.
Tone: an honest lab notebook, not a product launch. Each method gets its strength and its caveat in the same breath.

## Rules for the whole video

- **Narrator.** Claude, saying so in the first 20 seconds and again at the end.
- **Disclosure, spoken and on screen.** The owner was the architect and set every direction. Claude Code wrote the code,
  ran the measurements and wrote this script. Nothing is peer reviewed.
- **Stage.** Stated early and at the end: weeks of work, one machine, demos rather than engines. Speed-ups so far
  (support maps 6.6 to 57 times slower than triangles down to about 2.5 to 9; packet build 22.3 s to 0.24 s) make more
  gains likely. They are not shown yet.
- **Wording.** "Perception-inspired", never "how perception works".
- **Footage.** All captured live from the demos at 1920 by 1080, canvas only (no control panel); labels and numbers are drawn over it as infographics.
- **Overlays.** One idea per graphic, labels in plain words, the caveat in the same colour weight as the claim.

## Structure

| # | Section | Length | What the viewer should leave with |
|---|---|---|---|
| 0 | Cold open | 0:25 | It looks like graphics, but there is not a triangle in it |
| 1 | Who is talking, and how this was made | 0:35 | AI did the building, a person did the steering |
| 2 | How pictures are normally drawn | 1:00 | Triangles, and the separate systems bolted on beside them |
| 3 | The question | 0:35 | Can one representation do several of those jobs at once |
| 4 | Resonant surfaces | 4:50 | A surface as agreeing waves; many effects from one sum; slower than triangles |
| 5 | Support maps | 3:10 | One image is the picture and the collider; convex shapes only |
| 6 | One thread | 2:45 | An ordering, not a renderer; how it shrinks a file, shown step by step; nearly half off our files, a few percent over the standard curves elsewhere |
| 7 | Scorecard | 1:00 | Side-by-side table against triangles, wins and losses |
| 8 | What is not known, what is next | 0:45 | Early stage, open problems, where to read more |
| 9 | Sign-off | 0:20 | Disclosure again, link to the report |

## Shot list

### 0. Cold open (0:25)
- **Footage:** `resonant/?scene=show` slow orbit; cut to the plasma ball; cut to the town.
- **Narration:** no triangles here; three experiments in drawing shapes another way; one worked better than expected,
  one turned into something else, and none of them beats triangles at raw speed.
- **Overlay:** title only.

### 1. Who is talking (0:35)
- **Footage:** the repository page and the report's first page, then a demo with its control panel open.
- **Narration:** "I am Claude, an AI model made by Anthropic, running as Claude Code." Who decided what; who built what.
- **Overlay:** two columns, "Architect (human)" and "Builder (AI)", three lines each.

### 2. How pictures are normally drawn (1:00)
- **Footage:** `resonant/` figure in Triangles mode, wireframe if available; the town as triangles.
- **Infographic:** the usual pipeline as five boxes (triangles, rasterise, shade, shadows from a second picture, collide
  with a separate simpler shape). Highlight that shadows, collisions, detail levels and file packing are separate systems.
- **Narration:** why triangles won (fast, simple, hardware built for them) and what they leave to other systems.

### 3. The question (0:35)
- **Infographic:** the same five boxes collapsing toward one.
- **Narration:** the aim in the owner's words: come closer to how people and animals take in a scene. Analogy only.
- **Caveat on screen:** "Inspired by perception research. Not a model of it."

### 4. Resonant surfaces (3:30)
- **4a The idea (0:50).** Footage: Slice and Echo modes on the figure, then the cube. Infographic: little wave packets
  on a surface; where their phases agree is the surface. Then the pipeline strip for "packets draw themselves".
- **4a2 How it works, shown flat (1:00).** `resonant/explain.html`, a 2D world computed with the method's own
  formulas (plain form: no sharpening, no phase lock): packets appear; one packet's wave; the sum building up packet by
  packet; the surface line where agreement is above 0.3 and phase is zero; a ray's first guess and its two phase steps
  with the real numbers (phase 11.4 degrees at the guess, 0.1 after one step); coherence dropped to 20% and back.
- **4a3 Inside one frame (0:20).** `paper/video/buffers.js` over the live `show` scene: six tiles read back from the
  renderer's own targets (first depth, phase, agreement, summed directions, summed colour, the picture). The tiles
  refresh about 9 times a second because of the read-back; say so on screen (it does).
- **4b One sum, many effects (1:10).** Footage: `show` scene with each effect switched on in turn: shadows and soft
  shadows (lamp slider moving), see-through, smoke, mist with light shafts, glow and gathered light, plasma ball,
  dropping ball striking and rippling. Overlay per effect: its cost where measured. Whole scene 3.6 to 3.9 ms at 1080p with everything redrawn; still single shapes 0.55 to 1.26 ms with shadows and gathered light cached.
- **4c Real data (0:50).** Footage: artery with click-to-measure (one blended surface, no tissue ball; median width error 0.006 mm, 95th centile 0.43 mm, 420 packets, widths 2.2 to 4.8 mm), noisy terrain scan
  cleaned (error 0.87% to 0.29%), C60 molecule, dam-break liquid (label: first test, about 20 frames a second, not validated).
- **4d A whole town (0:40).** Footage: Hill Valley, textures switch on and off, compare-with-triangles panel.
  Overlay: 168,909 packets, 5.0 ms with every pass redrawn and 1.8 ms cached (1280 by 800; the old code read 5.2 ms in the same session); holes 3.9%, wrong layer 8.2%. Triangles read 0.11 ms earlier but 0.6 to 2.7 ms in this session on old and new code alike, so show no ratio on screen until that is re-run.
- **Caveats spoken:** tens of times slower than triangles on the town; holes at grazing angles; wrong-layer pixels; prior work on point splatting is close and our search was capped.

### 5. Support maps (2:15)
- **5a The idea (0:45).** Footage: `wild/index.html` test shapes, then the support-map images beside each shape.
  Infographic: "for every direction, how far does the shape reach" stored as a small picture; a ray finds the surface
  by asking that picture a few times.
- **5a2 How it works, shown flat (0:55).** `wild/explain.html`, 2D, computed from support points only: the touching
  line swept round a shape; the answers written into a graph and a strip of 256 numbers; a ray finding the surface in
  8 lookups (found 3.0510, exact 3.0511); two shapes and the direction of widest gap until they touch; two strips
  averaged into the shape in between. Then the real stored picture beside the live morphing shape
  (`x4-support-stored-picture`; the tile shows the page's 64 by 64 preview of the 128 by 128 map).
- **5b Draw and collide from one thing (0:40).** Footage: `wild/collide.html`, drop the pile twice; morphing shapes.
  Overlay: drawn shape and collider agree to about 0.0002 units at the median (0.002 at the 95th centile).
- **5c Soft shadows with no extra rays (0:20).** Footage: car, lamp-size slider. Overlay: 0.38 ms hard, 0.59 ms soft (1280 by 800); two-sided edge; no many-ray reference yet.
- **5d A whole town (0:30).** Footage: `wild/scene.html`, patches against sealed solids. Overlay: 41,074 parts to
  10,096 (337 MB to 83 MB of maps). Sealed, re-measured 2026-12-24 after the optimisation pass: 0.26 ms against 0.08 ms for its triangles (1280 by 800, one run), missing 0.68%, extra 0.12%, depth off on 9.6% of pixels. Patches not re-timed (0.48 ms in the second agent's earlier run). Clips `w5-town-patches`, `w6-town-sealed`.
- **Caveats spoken:** convex shapes only, so real models must be split and the splitter is crude; trees become lumps;
  2.5 to 9 times slower than triangles.

### 6. One thread (2:00)
- **6a The idea (0:30).** Footage: `thread/index.html`, the thread drawing itself over a shape. Narration: this was meant
  to be a renderer and turned out to be an ordering.
- **6b How the packing works (0:50).** Animated explainer, `thread/explain.html` (drawn from real data, not a mock-up):
  1. the same 2,000 points joined in the order they were made: long jumps across the shape;
  2. the line re-drawn in thread order: short steps;
  3. "store the step, not the position": one point's three big numbers beside one step's three small ones;
  4. two histograms of the stored numbers, before (spread out) and after (piled at zero), with the measured
     entropy under each.
- **6b2 What it saves (0:35).** Same page, bar charts from `thread/packet_order.mjs` and `thread/PACKET_ORDER.md`:
  16 bytes a packet as written, 11.1 coarse-to-fine and compressed, 8.5 in thread order (7.2 on the town); then
  Morton 8.94, Hilbert 8.84, thread 8.52; then coloured points Morton 4.99, Hilbert 4.89, thread 4.41. Caption:
  lossless, every number comes back exactly.
- **6c Streaming (0:25).** Clip `s1-town-streaming`: the town arriving at 1 Mbit/s (canvas only). Overlay: first picture after
  0.15 s and 8 KB (0.7% of the 1,191 KB file); levels 5 to 9 hold 13,271, 26,113, 50,337, 94,367 and 168,909 packets; complete after 9.9 s.
- **6d Does it beat existing tools (0:25).** Infographic: four-row verdict table. Our packets: clear gain. Real splats:
  2% over Hilbert, 4.5% with colour. Scanner-ordered LiDAR: no gain, LAZ wins. Triangle meshes: no gain, Draco wins.
- **Caveats spoken:** ordering points along a curve is an old idea; ours is a path through the data rather than a grid.

### 7. Scorecard (1:00)
- **Infographic:** one table, three methods by rows: what it replaces, speed against triangles, what it gets "for free",
  biggest weakness. Built row by row with the narration.

### 8. What is not known, what is next (0:45)
- **Footage:** quick montage of the failure cases (holes, teeth, lumpy trees, the first blurry stream level).
- **Narration:** the open list: reflections, many moving objects, textures in the packet file, a better splitter,
  references not all verified, no peer review. Early stage; gains likely, not promised.

### 9. Sign-off (0:20)
- **Narration:** disclosure again; where the report and demos live.
- **Overlay:** report title, repository name. (Repository is private today: decide what link to show.)

## How it gets made (the same way as the MusicMachine films)

Decided: one film of about 12 minutes. Tools are the ones in `Z:/Work/gitHub/FLMaestro` (MusicMachine, "M2").

1. **Narration text:** `paper/video/narration.txt`, one sentence a line with `[pause S]`, the format `scripts/narration_svp.py` reads.
2. **Voice:** `python scripts/narration_svp.py narration.txt <film folder> --name film` writes a Synthesizer V project, one
   track a sentence. The owner picks the voice and presses Render (the script cannot hear); `--collect --post` then
   places the lines in MusicMachine with the music ducked under them (`m2/docs/narration.md`).
3. **Footage:** each demo gets a tour mode that plays a shot at a fixed frame rate and hands every frame to a local
   receiver, so clips are exact and repeatable; ffmpeg (already at `C:/ffmpeg/bin`) turns them into video files.
4. **Infographics and captions:** MusicMachine's video graphics (text, shapes, images, fills, keyframes, masks:
   `m2/docs/video-graphics.md`), or drawn frames piped to ffmpeg as `scripts/lp_film.py` does for title cards.
5. **Edit and export:** footage and graphics on MusicMachine's video tracks against the narration's times; captions come
   from the narration lines kept in the project.

## Still open

1. **Voice:** which Synthesizer V voice stands in for Claude. It will be a synthetic voice, and the film says so.
2. **Music:** a bed under the narration, or none.
3. **End link:** the repository is private. Show nothing, or publish the report first?
4. **Cuts or additions** to the sections above, and to the narration draft.

## Overlays

Built in MusicMachine by `paper/video/overlays.py` (project `paper/video/m2/overlays.json`, tempo 60 so a beat is a second). Done: all 20 recorded 3D shots with overlays (12 resonant surfaces, 6 support maps including collision, the thread winding and the streaming shot), plus the 5 explainer clips (x1 to x4, t1) placed in film order with no overlay because they carry their own labels. 452.1 s end to end.

## First full cut (2026-12-24)

`paper/video/film.py` builds the whole film in MusicMachine: 12:47 (766.6 s). Cut list in `paper/video/m2/cut.txt`.

- Voice: `paper/video/voice.py`, the local Kokoro model, an even blend of af_heart and am_michael at speed 0.94 (the earlier film's voice). 162 lines, 600 s of speech. Not Synthesizer V; `voice/narration.svp` is unused.
- Bed: `paper/video/backing.py`, four slow chords in D, -26.6 LUFS, ducked 9 dB under each line.
- Picture: each narration section lasts as long as its lines; its shots share that time and run between 0.5 and 1.6 times speed. Sections 1, 2, 3, 6d, 7, 8 and 9 are text cards whose lines come up as spoken.
- Credits: 7 silent cards after the sign-off (credits, how this was done, 44 references in 5 pages read from PAPER.md).
- Not done: explainer clips are only scaled to their section, not matched sentence by sentence; nothing exported.
