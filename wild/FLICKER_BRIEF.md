# Brief: flicker measured while things move

For the second agent (Neon). Owner's direction, 2026-12-27: the film's closing card lists "flicker measured under motion" as owed. This
is the first of the three owed items because it needs no download and can change a claim we are making now. Work in `wild/` (and, for
part 3, `resonant/bit-radiance.*`), uncommitted on `main`; hand off through `.comms/`.

## Why

Two results rest on still frames. Cone lighting, second version (`wild/cone-gloss-v2.html`: 1.84 ms against 3.60 ms for one ray a pixel
with a spatial denoiser, at 5% to 7% more reflection error) and the 65,536-body crowd (`wild/megacrowd-vct.html`). Their flicker figures
(`temporalFlicker8Frames`, `flicker8Frames`) change only the random seed on frozen geometry, so cones, which use no random numbers, score
zero by construction. What a viewer would see is different: bodies crossing cells of the light pyramid as they move. That is not measured.

## The measure

1. Run the scene's own physics and morphing for 32 frames at its normal step and keep the body state of every frame (copy the state
   buffer; it is small). Every row below is rendered from these same 32 states, so all rows see identical motion.
2. For each frame render the reference from that frame's state (the page's many-ray reference; 128 rays or more) and each method as it
   would run live: pyramid rebuilt for that frame, frame index as the seed.
3. Error picture of a frame: method minus reference, reflection and occlusion terms separately, as the page already scores them.
4. **Flicker = mean absolute change of the error picture from one frame to the next**, per pixel and pooled over 8 by 8 pixel blocks.
   This is the measure of `eng.flickerPooled()` in `resonant/engine.html`: real motion is in both pictures and cancels; what is left
   is the method's instability. Report the mean error beside it.
5. Floor: split the reference's rays into two halves and score one half against the other with the same code. A method cannot be shown
   to flicker less than this figure.
6. Also report the plain frame-to-frame change of each method divided by the reference's (below 1 means smoother than the truth).

Two motions, scored separately: bodies moving with the camera still; bodies frozen with the camera turning 0.2 degrees a frame.
The pooling needs neighbouring pixels, so render a dense region (the whole frame at reduced size, or a crop), not strided samples.

## Rows

`wild/cone-gloss-v2.html`, 4,096 and 16,384 bodies:

- cones, second version;
- one ray a pixel with the spatial denoiser, a new seed every frame (as it would run live);
- one ray a pixel blended over frames (weight about 0.1 to 0.2, history re-projected by each body's own motion and rejected when the
  body under the pixel changes), with and without the spatial denoiser. This baseline is missing today and is the one a renderer
  would ship. Its lag shows up as error; report it;
- 16 rays a pixel, as the costly anchor.

`wild/megacrowd-vct.html`, 65,536 bodies: support maps with cones, vertex-shader triangles with cones, triangles with one ray and the
denoiser, and that last row blended over frames.

Part 3, lower priority: `resonant/bit-radiance.html` with its twelve slabs moving. The grid row and both triangle-tree rows already blend
over frames with weight 0.14; score the same error-change measure against the per-frame path-traced reference over 32 frames.

Give GPU time for every row at 1280 by 800 and 1080p, medians as the pages do now.

## Hand-off

- A `?flicker=1` mode on each page that prints the table and leaves it in `window.__FLICKER_RESULT__`.
- The table: error, flicker per pixel, flicker pooled, change ratio and time for every row, both motions, with the floor.
- A check that the harness is sound: with bodies and camera both frozen it must reproduce the existing seed-change figures.
- One sentence on the result in the form "at X bodies, cones flicker N times more / less than one ray blended over frames, at M times
  the cost". If cones lose, say so in the first line; the film and report will be corrected.

## Limits

- Default paths unchanged: `?bench=1` on each page must give the figures it gives now, within a timer step.
- No "zero flicker" wording for any row whose score is zero by construction.
- The orchestrator re-runs the mode once and may add control rows. No downloads.
