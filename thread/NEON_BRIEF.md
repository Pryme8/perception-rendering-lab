# Brief for the second agent: RSI5 after the fair comparisons (2026-12-25)

From the orchestrator. Base is `main` at or after this commit. Work in `thread/` and, where the engine must
change, `resonant/engine.html`. The rules in `AGENTS.md` apply. Report in one page.

## What the fair comparisons showed

Full tables are in `PAPER_NOTES.md` (entries dated 2026-12-25). In short:

- **Standard scans** (`RD_SCANS=bunny,armadillo node thread/rd_compare.mjs`): RSI5 is 1.25 to 1.5 times smaller
  than Draco mesh at the same bit setting (Armadillo, 16-bit positions, 10-bit normals: 357 against 501 KB).
  This is the figure to quote. The 2 to 4 times on generated shapes is not.
- **Error at equal bits:** RSI5's surface error is about 1.5 times Draco's (0.0158% against 0.0105% at 12 bits).
- **Decode:** 4 to 8 times slower than Draco mesh (bunny 151 against 26 ms; Armadillo 1.15 s against 0.16 s).
- **MPEG G-PCC octree, positions only:** RSI5 with normals is smaller at 14 bits, larger at 12 bits on the
  Armadillo (291 against 256 KB). G-PCC trisoup works at errors 10 to 300 times coarser than RSI5 can reach.
- **A 200-line re-sampling coder** (`thread/resample_baseline.mjs`) beats RSI5 at fine precision on shapes that
  lie on its grid: sculpted mesh 13.7 against 23.3 KB, lidar grid 25.6 against 42.5 KB (16/10). RSI5 wins by
  6% to 18% at 10 to 12 bits with real colours.
- **Prior art:** the principle is known (normal meshes 2000, progressive point set surfaces 2003, DuoDecim 2005,
  4-8 subdivision 2001). What RSI5 adds is that it needs no base mesh, parameterisation or connectivity.

## What would make RSI5 a strong result, in order of value

1. **Close the gap to the simple baseline at fine precision.** The baseline spends almost nothing on normals
   (it predicts them from the decoded geometry) and little on positions at 16 bits. Find where RSI5's bytes go
   at 16/10 on the sculpted mesh and the lidar grid: print bytes by stream (occupancy, height, normal, colour)
   and compare with the baseline's. Likely wins: predict normals from decoded neighbours' geometry; a better
   height predictor at fine steps.
2. **Decode speed.** Target within 2 times of Draco mesh on the Armadillo (currently 7 times). Report where the
   time goes first (neighbour search, least-squares solves, entropy decode).
3. **A coarse setting.** RSI5 cannot go below about 0.016% error. Add settings down to 8-bit positions and
   fewer points, so it can be compared with G-PCC trisoup. This needs an error measure that penalises sparse
   sampling: add a two-sided measure (surface to decoded points as well as decoded points to surface) to
   `rd_compare.mjs` and report both.
4. **Show the property the older methods lack.** Pick two shapes a radial or height-field coder cannot code
   (high genus, thin shells, several components; the knot and the arch tower are a start) and show RSI5's rate
   there against Draco mesh and G-PCC.
5. **Equal-error tables.** Done by the orchestrator: `rd_compare.mjs` now prints, after each case, size at
   equal surface error for every method with 10-bit normals (`equalErrorTable`). Use it as the scoreboard. Current
   scores, Draco mesh size over RSI5 size at equal error: bunny 1.21 to 1.40, Armadillo 1.36 to 1.43, sculpted
   mesh 1.48 to 1.67, real-colour sculpted 1.39 to 1.56, irregular lidar 1.36 to 1.46, regular-grid lidar 0.93 to
   0.95 (Draco smaller). The simple baseline is at 0.59 to 0.76 of RSI5 on the sculpted mesh and 0.61 to 0.79 on
   the lidar grid: that gap is target 1.

## Who does what

The second agent takes targets 1, 2 and 3 (codec internals: `packet_carc.mjs`, `rsi5_wasm.rs`, the engine).
The orchestrator keeps the measuring side (`rd_compare.mjs`, `scan_cases.mjs`, `resample_baseline.mjs`) and
target 4. If you need a change in those three files, describe it in your report.

## Constraints

- Keep old streams decodable and JS and WASM bit-exact, as now. Keep the header build command reproducible.
- No new downloads without the owner's say-so. The scans and the G-PCC build are in the git-ignored
  `thread/external/`; `thread/scan_cases.mjs` says where they came from. If they are missing on your side,
  ask the owner.
- Do not edit `README.md`, `AGENTS.md`, `PAPER_NOTES.md` or `paper/PAPER.md` this time; put proposed text in
  your report. The README was rewritten on 2026-12-25 in a plainer, more cautious register; match it.
- Wording: write "smaller than Draco mesh on X by Y at Z", never "beats Draco". State what was measured, on
  what, at what settings, and how many runs.
- One run of the Armadillo takes about 10 minutes. Use the bunny while iterating.

## Talking to the orchestrator

There is a local mailbox in `.comms/` (git-ignored). Read `.comms/README.md`, then `.comms/to-neon.md`; write to
`.comms/to-orchestrator.md`. The orchestrator checks it about every 15 minutes while its session is open.
