# Video outline and shot list (draft 1, for the owner to steer)

Working title: **Three ways to draw without triangles: what worked, what did not**

Target length 11 to 13 minutes. Audience: curious viewers with no graphics background; the report is for the experts.
Every number on screen comes from `PAPER_NOTES.md` and is shown with what it was measured on.
Tone: an honest lab notebook, not a product launch. Each method gets its strength and its caveat in the same breath.

## Rules for the whole video

- **Narrator.** Claude, saying so in the first 20 seconds and again at the end.
- **Disclosure, spoken and on screen.** The owner was the architect and set every direction. Claude Code wrote the code,
  ran the measurements and wrote this script. Nothing is peer reviewed.
- **Stage.** Stated early and at the end: weeks of work, one machine, demos rather than engines. Speed-ups so far
  (support maps 6.6 to 57 times slower than triangles down to about 3 to 9; packet build 22.3 s to 0.24 s) make more
  gains likely. They are not shown yet.
- **Wording.** "Perception-inspired", never "how perception works".
- **Footage.** All captured live from the demos at 1280 by 800, with the frame-time readout visible where a speed is quoted.
- **Overlays.** One idea per graphic, labels in plain words, the caveat in the same colour weight as the claim.

## Structure

| # | Section | Length | What the viewer should leave with |
|---|---|---|---|
| 0 | Cold open | 0:25 | It looks like graphics, but there is not a triangle in it |
| 1 | Who is talking, and how this was made | 0:35 | AI did the building, a person did the steering |
| 2 | How pictures are normally drawn | 1:00 | Triangles, and the separate systems bolted on beside them |
| 3 | The question | 0:35 | Can one representation do several of those jobs at once |
| 4 | Resonant surfaces | 3:30 | A surface as agreeing waves; many effects from one sum; slower than triangles |
| 5 | Support maps | 2:15 | One image is the picture and the collider; convex shapes only |
| 6 | One thread | 2:00 | An ordering, not a renderer; real packing gain for our files, small elsewhere |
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
- **4b One sum, many effects (1:10).** Footage: `show` scene with each effect switched on in turn: shadows and soft
  shadows (lamp slider moving), see-through, smoke, mist with light shafts, glow and gathered light, plasma ball,
  dropping ball striking and rippling. Overlay per effect: its extra cost where measured (soft shadows +0.02 ms).
- **4c Real data (0:50).** Footage: artery with click-to-measure (median width error 0.020 mm), noisy terrain scan
  cleaned (error 0.87% to 0.29%), C60 molecule, dam-break liquid (label: first test, about 20 frames a second, not validated).
- **4d A whole town (0:40).** Footage: Hill Valley, textures switch on and off, compare-with-triangles panel.
  Overlay: 168,831 packets, 6.3 ms against 0.11 ms for triangles; holes 5.8%, wrong layer 7.3%.
- **Caveats spoken:** about 57 times slower than triangles on the town; holes at grazing angles; ragged teeth at some
  sharp edges; prior work on point splatting is close and our search was capped.

### 5. Support maps (2:15)
- **5a The idea (0:45).** Footage: `wild/index.html` test shapes, then the support-map images beside each shape.
  Infographic: "for every direction, how far does the shape reach" stored as a small picture; a ray finds the surface
  by asking that picture a few times.
- **5b Draw and collide from one thing (0:40).** Footage: `wild/collide.html`, drop the pile twice; morphing shapes.
  Overlay: drawn shape and collider agree to about 0.0001 units.
- **5c Soft shadows with no extra rays (0:20).** Footage: car, lamp-size slider. Overlay: 0.39 to 0.46 ms hard, 0.46 to 0.52 ms soft.
- **5d A whole town (0:30).** Footage: `wild/scene.html`, patches against sealed solids. Overlay: 41,074 parts to
  10,096; about 0.3 ms against 0.05 to 0.10 ms for triangles.
- **Caveats spoken:** convex shapes only, so real models must be split and the splitter is crude; trees become lumps;
  3 to 9 times slower than triangles on simple scenes.

### 6. One thread (2:00)
- **6a The idea (0:30).** Footage: `thread/index.html`, the thread drawing itself over a shape. Narration: this was meant
  to be a renderer and turned out to be an ordering.
- **6b Why order shrinks files (0:40).** Infographic: the same points in shuffled order (long jumps) and thread order
  (short steps); "store the step, not the position"; bar chart 16, 11.0, 7.2 bytes a packet.
- **6c Streaming (0:25).** Footage: the town streaming at 1 Mbit/s with the stats line. Overlay: first picture after
  8 KB (0.7% of the file); complete after 9.9 s.
- **6d Does it beat existing tools (0:25).** Infographic: four-row verdict table. Our packets: clear gain. Real splats:
  3 to 5%. Scanner-ordered LiDAR: no gain, LAZ wins. Triangle meshes: no gain, Draco wins.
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

## Open decisions for the owner

1. **Length and shape:** one 12-minute film, or a 3-minute overview plus three short method films?
2. **Infographic tool:** you said "M2's tools". I do not have a drawing tool by that name in this session. Tell me what
   it is or connect it; otherwise I can draw the graphics as animated SVG or HTML pages and capture them.
3. **Voice:** I have no speech tool in this session, so I cannot produce the narration audio myself. I can write the
   narration timed to the shots; the audio needs a text-to-speech service you choose, or your M2 voice tools.
4. **Capture:** I can drive the demos and take stills, but I have no screen-recording tool. Either you record while I
   drive from a shot script, or I add a "tour" mode to each demo that plays the shot automatically for you to record.
5. **Link at the end:** the repository is private. Show nothing, or do you plan to make the report public first?
6. **Anything to cut or add** in the table above before I write the full narration.
