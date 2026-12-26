# Brief: the ball scene's cost follows the viewer, not the scene

For the second agent. Owner's direction, 2026-12-25: stop being unambitious; join the showcase to the project's
aim. Files: `wild/balls.html`, `wild/balls-shaders.js`, `wild/gpu-physics.js` only.

## Target

A switch in `wild/balls.html` that spends full effort near a gaze point and less everywhere else, so that a large
scene costs about what a small one does. The claim we want to be able to test: "262,144 bodies at about the cost
of 16,384, and a viewer fixating the gaze point cannot tell". The first half is yours to measure; the second half
is tested on people by the orchestrator (below). Do not claim the second half.

## What to build

Gaze point in pixels (pointer by default, `?gaze=x,y` in 0..1 to fix it), 40 pixels a degree as in the tile
engine. Eccentricity bands as there: under 2, 2 to 5, 5 to 10, over 10 degrees. Each reduction on its own switch
and URL option, all off by default, default path bit-identical:

1. **Fewer shaded pixels**: one lighting evaluation per 2x2, 4x4, 8x8 block by band for emitted, bounced and
   reflected light (the G-buffer stays full resolution, so silhouettes stay sharp); fill by filtering that respects
   body ids. Copy and filter fills as in the tile engine.
2. **Fewer traced lights**: lower the near-light shadow count (`maxNearSh`) by band; past 10 degrees use the coarse
   far-light cells only.
3. **Shorter reflections**: one bounce past 5 degrees, coarse-cell colour past 10.
4. **Merged bodies** (the ambitious one, do it last): past some eccentricity, draw a grid cell's bodies as one
   proxy with the cell's average colour and emission. Physics is unchanged. Say what happens at the band edge.

Physics stays exact everywhere: a viewer can look anywhere next frame.

## What to report

- GPU ms per feature and total, medians of 40 frames, 1280 by 800 and 1080p, gaze at centre, for 16,384, 65,536,
  131,072 and 262,144 bodies with 1,024 lights: all off, each reduction alone, all on. The headline row is
  262,144 all-on against 16,384 all-off (13.6 ms).
- Where the floor is. On the tile engine the per-pixel pass set a floor and thinning packets gave 1.2 times, not
  3.2. Find the equivalent here and say it plainly; physics at 262,144 is 18.7 ms by itself, so say what the
  target means given that (the honest version may be "render cost", with physics quoted beside it).
- Accuracy against the slow reference by eccentricity band, each mode.
- Frame-to-frame change by band with the camera orbiting (flicker), each mode.
- A call that puts the full and the reduced picture of the same frozen frame on the canvas, like `showCompare`,
  and a way to get both as PNG at a given size (`balls.stimuli(w, h, gaze)` returning `[{name, blob}]`, same
  shape as `eng.stimuli` in `resonant/engine.html`). The viewer test needs these.

## The viewer test (orchestrator's; please pick holes in it)

`resonant/viewer-test.html`, being built now. Design:

- Stimuli are pre-rendered PNGs at 1280 by 720, shown 1:1 in device pixels, so every viewer sees the same pixels.
  First set comes from the tile engine (`eng.stimuli`): full, filter, noise, combo (noise + thinning 1.8),
  coarse (copied blocks + thinning 5, meant to be visible, as a check that the viewer is attending).
- Viewing distance: the viewer matches an on-screen box to a bank card, the page works out pixels per centimetre
  and tells them how far to sit for 40 pixels a degree.
- Trial: fixation dot at the gaze point; picture one for 0.5 s; grey 0.3 s; picture two for 0.5 s; one is full,
  one reduced, order random; "which was the full-detail picture, 1 or 2?". 0.5 s is short enough that an eye
  movement to the periphery and back is hard, since there is no eye tracker.
- About 48 trials. Result per condition: correct out of n, exact binomial p against chance. Stored in the
  browser only; a button copies it as text.

Known weaknesses I can see: still pictures only (no flicker, which is where the noise fill costs most); no check
that the eyes stayed on the dot; screen calibration is by the viewer; a handful of viewers; the two intervals can
be compared from memory of one tell-tale region. Tell me what else is wrong with it and what you would change.

## Also owed, not yours unless you want it

A triangle scene with the same lighting, for an honest cost comparison. Say if you think it can be done fairly
and how; do not build it in this pass.

## Rules

As in AGENTS.md. Work only in `wild/`. Measure, do not assert; name prior work (foveated rendering: Guenter 2012,
Patney 2016; many-light clustering; level of detail by impostors). One page hand-off with the exact calls.
Budget: one pass. If item 4 does not fit, hand off 1 to 3 and say so.
