# Brief: the wave-blended packet renderer in native code

For the second agent (Neon). Owner's direction, 2026-12-27: the film's closing card lists "the wave-blended packet renderer in native
code" as owed. Second in order, after `wild/FLICKER_BRIEF.md`. Work in `native/dxr_bench/` only, uncommitted on `main`; hand off through
`.comms/`. Your edits in `native/dxr_crossover/` are still without a hand-off: hand those off first or leave that folder untouched here.

## Why

`native/dxr_bench/` draws packets two ways, and both keep the nearest hard disc: `csTileResolve` takes the smallest ray distance among
the discs that pass the size and clip tests, and the 64-bit atomic path does the same per pixel. Neither sums packets, weights them or
applies the phase rule. So the recorded "packets cost 1.2 to 2.0 times native triangle rasterisation, 5% of pixels more than 10 cm off"
is a figure for point splatting, not for the method of the report's Section 2. In the browser the real method costs about 12 times the
triangles with direct light on both sides (1.57 against 0.13 ms at 1280 by 800). Nobody knows what that ratio is without the browser.

## Do

1. **Same packets.** The native program scatters its own 320,000 packets; the browser page builds 347,305 with its own builder. Add an
   export to `resonant/sponza.html` (the default configuration the page opens with) and a loader in the native program, so both draw
   the same list: position, normal, sizes, clip planes, phase, colour and flags. Keep `scatterSponzaPackets` for the existing rows.
2. **Same resolve.** Port the resolve that `resonant/sponza.html` opens with from `resonant/sponza-shaders.js` to HLSL as a new method,
   `wave_pkt`, beside `tile_pkt`: depth-ordered tile lists, the seed search, the weighted complex sum (`re += w * cos(ph)`), the phase
   step, the existence test and the edge cuts. Say in the hand-off which shader variant you ported and which switches were on.
3. **Same shading on both sides.** Direct sun with the shadow map and textures on `hw_tri` and on `wave_pkt`. No bounced light in
   either timing row.

## Gate before any timing is quoted

On the five camera positions the browser page's score uses (`courtyard`, `colonnade`, `banners`, `gallery`, `bannerBack`; scored there
by `sponza.compare(view, config)`):

- native `wave_pkt` depth against the browser page's packet depth for the same view: at least 99% of pixels within 1 cm, or an
  explanation of the difference;
- native `wave_pkt` against native triangle depth, with the browser's definitions of agreement, holes and overhang. The browser has
  88% to 95% agreement on four views and 81% on the banners seen from behind, overhang 4% to 7%, holes 1.4% to 4.6%. The native
  figures should match those within a point.

If the gate fails, hand off the mismatch and stop; a fast renderer that draws a different picture answers nothing.

## Report

- GPU time at 1280 by 800 and 1080p, courtyard and colonnade, the program's usual protocol (3 rounds of 40), split by pass:
  `hw_tri`, `tile_pkt` (nearest disc, as now), `wave_pkt`. Beside each, the browser's time for the same view on this GPU.
- Depth RMS, the share of pixels more than 10 cm off, holes and overhang for `wave_pkt` and `tile_pkt`.
- Memory for packets and tile lists.
- One sentence: "with direct light on both sides, wave-blended packets cost N times native triangle rasterisation at 1280 by 800 and
  M times at 1080p". Whatever N is. A ratio that stays near the browser's 12 is as useful a result as one that falls.

## Limits

- Existing rows of `RESULTS.json` unchanged apart from run-to-run noise; `build_and_run.ps1` still builds with warnings as errors.
- No level of detail on one side only, no tricks on the packet side that the browser page does not have. If you find a speed-up,
  hand it off as a separate row with its own picture score.
- Wording: "packets" in a native timing means `wave_pkt` from now on; the nearest-disc rows are called point splatting.
- The orchestrator rebuilds from source and re-runs before anything is recorded. No downloads.

## Not in this brief

A real game engine as the baseline (the third owed item) waits for the owner to choose the engine and approve the download.
Do not start it.
