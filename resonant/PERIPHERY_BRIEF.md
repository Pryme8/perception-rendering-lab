# Brief: one shaded pixel per block in the periphery (tile engine)

For the second agent (Neon). Owner approved 2026-12-25. Work on `resonant/compute-engine.js` and `resonant/engine.html` only, in the
working tree on `main` as before; do not commit or push. Hand off through `.comms/to-orchestrator.md`; the orchestrator re-runs and merges.

## Why

Two measurements (PAPER_NOTES.md, 2026-12-25) say: thinning packets by eccentricity saves little because the cost left is per pixel
(0.59 ms floor on `show` at 1080p), and under a pooled-statistics model a smoothed periphery loses 15% to 41% of edge energy while
unfiltered or noise-filled samples keep it. The open question is whether the engine can shade far fewer peripheral pixels and still keep
those statistics, using what a tile already knows about its packets. That last part is the only piece that might be particular to packets.

## Build

1. In the resolve pass, per 16 by 16 tile, a block size b from the tile centre's eccentricity: 1, 2, 4, 8 at under 2, 5, 10 and over 10
   degrees (use `opts.fov`: gaze x, y and pixels per degree; add `opts.fov.vrs` = 0 off, 1 on). One leader pixel per b by b block traces
   and shades; the rest take a value from leaders. Keep it workgroup-uniform. Off must be bit-identical to today.
2. Three ways to fill, selectable (`opts.fov.fill`): 0 copy the leader; 1 filter between leaders; 2 filter plus noise whose strength comes
   from the tile's own packets (for example variance of packet colour and of shaded leader values in the tile), not from a full picture.
   The noise must be stable in world or packet space, not re-drawn per frame, and band-limited to about half the block.
3. Optional if cheap: skip Round 2 past an eccentricity threshold (your option a), as a separate switch.
4. Do not combine with packet thinning by default; keep `opts.fov.on` (thinning) independent.

## Measure and report

- GPU time from `eng.fovCompare`-style timing at 1080p on `show` and `city`, still and with everything redone, vrs off against each fill.
  Timestamps are quantised to 0.1 ms here: average enough frames or say so.
- `eng.statCompare()` scores CPU-made variants today. Add the real renders as rows (the orchestrator will do this if you leave a way to
  capture them: the three fills must be reachable from `opts`).
- A temporal number: mean absolute luminance change per pixel between consecutive frames under a slow camera orbit (0.2 degrees a frame,
  30 frames), in the periphery only, for full detail and each fill. Copy is expected to flicker most.
- Say plainly what broke: tile seams, edges, glass, mist, shadows, the f16 path, the town's UV textures.

## Limits

No downloads, no new agents, no new server (use port 8123). Under about 300k tokens. One-page hand-off. Wording: "perception-inspired";
the score is a model, there are no viewers. Prior work to keep in mind and not re-claim: variable-rate shading, Patney et al. 2016
(contrast-preserving foveation), Tariq, Tursun and Didyk 2022 (noise parameters from content), Walton et al. 2021 (statistics-matched
peripheries), RTGS / MetaSapiens 2024 (nested point subsets by eccentricity).
