# Metro-style measurement against paper A

Design note, 2026-12-25, by Grok. For the orchestrator to add to `thread/rd_compare.mjs`. Nothing here was run. No code was downloaded.

Paper A is Khodakovsky, Schröder, Sweldens, "Progressive Geometry Compression", SIGGRAPH 2000. On the bunny it reports relative L2 from Metro, symmetrised, in units of 10^-4 of the bounding-box diagonal, at 1/4 to 8 bits per original vertex, geometry only. Our current score is the RMS distance of decoded **points** to the original mesh, as a percent of radius 1.15. Those two numbers cannot be set beside each other.

## What paper A actually computed

From the paper, §3, and from Metro (Cignoni, Rocchini, Scopigno, 1998):

- One-sided L2 from surface X to surface Y is the RMS of the Euclidean distance from points of X to the closest point of Y, area-weighted.
- Paper A: "This distance is not symmetric and we symmetrized it by taking the max of d(X, Y) and d(Y, X). For triangulations this distance can be computed using the METRO tool."
- Reported L2 is that symmetric value, divided by the bounding-box diagonal, times 10^4.
- PSNR in the same family of papers is `20 * log10(bboxDiag / L2)`.
- Rate is bits per vertex of the **original** mesh. Bunny in paper A: 34,835 vertices. Our file is `bun_zipper.ply`, 35,947 vertices. Say which mesh a row used.
- Geometry only. Their remeshing discards the original connectivity.

Metro samples vertices, edges and faces. The 1998 paper found a sampling step of 0.1% of the bounding-box diagonal enough in most cases. Current VCGlib Metro defaults to about 10 samples per face (`metro file1 file2`). MeshLab's Hausdorff Distance filter is the same one-sided Metro; the user takes the max of the two directions.

Our bunny, after `loadScans(..., 1.15)`, has bounding-box diagonal 2.7465. Armadillo: 2.8293. Paper A's bunny floor is discretisation error Ed = 9.4 × 10^-5 of the diagonal (0.94 × 10^-4). At 8 b/v they report 0.95 × 10^-4, already on that floor. A Metro L2 below ~0.94 × 10^-4 on this bunny is resolving the given triangulation, not a scanned surface.

## Why the current columns do not settle it

`surface err RMS %` is one-sided and samples only decoded points. A sparse reconstruction can sit on the original mesh at every stored point and still miss the surface between them.

`gap RMS %` is the other direction, but it measures distance from original-mesh samples to the nearest decoded **point**, not to a reconstructed **surface**. On the bunny run in `rd_bunny2.txt` (one run, colour-fix, 3-unit box):

| Method | surface err RMS % | gap RMS % |
|---|---:|---:|
| RSI5 12/10 | 0.0158 | 0.535 |
| RSI5 16/10 | 0.0010 | 0.535 |
| Draco KD 12/10 | 0.0105 | 0.525 |
| G-PCC octree 12 bits | 0.0185 | 0.526 |
| Draco mesh (any bits) | 0.0105 to 0.0007 | blank |

Gap is ~0.53% at every bit setting and for every point codec. Converted, 0.535% of radius is 22.4 × 10^-4 of the bunny diagonal, about 23 times paper A's finest bunny row. Gap is sample spacing. Filling Draco mesh's gap as blank, then ranking RSI5 by one-sided surface error, is the comparison a referee will throw out.

Do not put `gap RMS %` on a paper A plot.

## Reconstruction each codec must present to Metro

Metro needs two triangle meshes in the same coordinates.

**Reference T.** The original scan mesh after the same centre-and-scale as `loadScans`. For the bunny that is `bun_zipper` at radius 1.15, diagonal 2.7465. Keep T fixed. Do not Metro against the 400,000-sample point set.

**Draco mesh, with or without stored normals.** The decoded mesh is already a triangle mesh. `dracoMesh()` today returns only points and normals; keep the decoded faces (`GetFaceFromMesh`) and wrap them with `wrapMeshSurf`. That is reconstruction R_draco. No extra algorithm.

**G-PCC trisoup.** The decoder already emits a triangle soup. Use that soup as R.

**RSI5, RSI5-Fast, Draco KD, G-PCC octree, re-sampling baselines.** The decoder emits oriented points and no faces. Metro cannot run on the point set. Build a measuring mesh R from decoded positions and decoded normals only. The original mesh, original connectivity, and encoder-side snap targets are forbidden inputs.

Recommended measuring mesh, deterministic, no download:

1. For each decoded point i, take the k = 12 nearest decoded neighbours.
2. Project those neighbours into the tangent plane of decoded normal N_i.
3. Build the Delaunay triangulation of that 2D set; keep the triangles incident to i whose three edges are shorter than 2.5 times the median nearest-neighbour spacing of the decoded set.
4. Union those triangles, drop duplicates, orient each face with N_i.

Call this R_pts. It is a measuring device, not part of the file format. Report it as such. If a triangle is missing over a hole, Metro's backward direction will see the hole; that is the point of a two-sided measure.

Until R_pts exists, print a **bracket**, not a Metro number:

- Optimistic: RMS distance from samples of T to the MLS / local-plane surface of the decoded oriented points (k = 12, same neighbourhood). This is closer to PPSS's "in the spirit of Metro" MLS-to-MLS error than to paper A.
- Pessimistic: current `gap RMS %`. Useless against paper A, useful as a hole detector.

A paper A claim needs R_pts (or another declared mesh) and Metro on T and R.

## Exact quantities to print

For each codec row, geometry-only files for the paper A table (RSI5 `norBits=0`, Draco mesh with no stored normals, G-PCC positions only). Keep the current 10-bit-normal rows as a separate table.

Sampling (pick one and freeze it):

- Preferred match to Metro: sample vertices, edges and faces of the pivot mesh; face samples by similar-triangle subdivision; target `max(10 * nFaces, samples at step 0.001 * bboxDiag)`. On the bunny, 0.1% of 2.7465 is 0.0027465.
- Acceptable Monte Carlo match to the current script: 400,000 area-weighted samples of the pivot mesh, same RNG as now. State the sample count.

Distance: Euclidean closest-point distance to the other mesh. `wrapMeshSurf.pointErr` already computes this if the search grid covers the query. After the tight-box change the grid origin and span follow the model box; confirm a sample of R that lies slightly outside T's box still finds a triangle.

Print, in model units and as 10^-4 of `bboxDiag(T)`:

| Column | Definition |
|---|---|
| L2 fwd | RMS distance, samples of R to closest point of T |
| L2 bwd | RMS distance, samples of T to closest point of R |
| L2 | `max(L2 fwd, L2 bwd)`  (paper A's symmetrisation) |
| Hausdorff | `max(max_fwd, max_bwd)` |
| L2 10^-4 | `L2 / bboxDiag(T) * 1e4` |
| PSNR dB | `20 * log10(bboxDiag(T) / L2)` |
| b/v | `fileBits / nV_original` |
| KB | whole file |

Also print `bboxDiag` (already going into the uncommitted `rd_compare.mjs` log line) and Ed = 0.94 for the bunny.

Equal-error tables for this comparison: interpolate size against **L2 10^-4**, not against one-sided `% of radius`. Read at paper A's bunny errors: 5.1, 2.5, 1.40, 0.95. And at our current fine band, about 0.66 and 0.042, so the old tables still have a counterpart.

Keep the one-sided `% of radius` tables. They answer a different question.

## Conversion, so a one-sided row can be placed near paper A without pretending it is Metro

`error_in_1e-4_of_diagonal = our_percent_of_radius * 1.15 / diagonal * 100`

Bunny: multiply our percent by 41.87. Paper A 0.95 × 10^-4 is 0.0227% of radius 1.15. Our 12-bit one-sided 0.0158% is 0.662 × 10^-4. That conversion changes units of the **same** distances. It does not turn one-sided point-to-mesh RMS into Metro L2.

## What would settle RSI5 against paper A on the bunny

All of the following, on the same scaled `bun_zipper` mesh:

1. Geometry-only files.
2. Metro L2 as defined above, both directions, `max`.
3. RSI5 scored on R_pts; Draco scored on decoded triangles.
4. Rate as bits per original vertex **and** as KB.
5. Rows at coarse error overlapping paper A's 5.1 to 0.95 × 10^-4 band, which needs RSI5 `posBits` 8 to 10 and a lower point target. Current 12-bit one-sided error is already finer than paper A's 8 b/v row, at about 60 KB against their ~35 KB, but one-sided.
6. Paper A's own coder run on this mesh, or a statement that it was not run. Matching their published table on a 34,835-vertex bunny is not a run on our 35,947-vertex file.

Until 1–5 exist, the honest sentence is: our one-sided 12-bit bunny error sits near paper A's 8 b/v Metro error after a unit conversion, at several times their bit rate, with a different error measure.

## Download candidates the owner could approve

Nothing below was downloaded. Licences are as stated on the project pages.

**Measure, if we want the published tool rather than an in-repo Metro:**

- VCGlib Metro, GPL v3. Source: https://github.com/cnr-isti-vclab/vcglib/tree/master/apps/metro (`metro.cpp`). This is the tool paper A cites.
- MeshLab, GPL v3. https://github.com/cnr-isti-vclab/meshlab/releases — filter Sampling → Hausdorff Distance, one direction per run. Windows build exists.

An in-repo Metro using `wrapMeshSurf.pointErr` needs no download and can land first. Use VCGlib Metro as a cross-check if the owner approves it.

**Paper A's own coder:**

- Caltech Multi-Res Modeling Group still lists "Progressive Geometry Compression" on https://multires.caltech.edu/software/ (page dated 2012). DAT format notes remain at https://multires.caltech.edu/software/pgc/datfile.pdf. The software directory returned 403 to this agent; whether a 2026 download still works is unverified. This is the only official paper A implementation found.

**Normal-mesh / wavelet coders, not paper A, not a drop-in bunny row:**

- No official Khodakovsky–Guskov normal-mesh compressor, and no official Guskov normal remesher, turned up.
- MAPS (Lee, Sweldens, Schröder, 1998) remesher: Princeton page has no code. Community reimplementation: https://github.com/amirhertz/maps (MIT, Python, remesher only, not the compressor).
- Wavemesh (Valette and Prost), GPL, progressive wavelet compression of irregular triangle meshes, not a normal-mesh remesher. https://github.com/valette/Wavemesh and Windows binary https://www.creatis.insa-lyon.fr/~valette/wavemesh.exe. Depends on VTK to build.
- WTT, Wavelet Transform Toolkit, GPL v3. https://github.com/uvic-aurora/WTT — Loop/Butterfly wavelets, not a compressor.
- Machete: https://github.com/lwu/machete-multires — multiresolution mesh editor, not a published bunny codec.

**Other published re-sampling codecs Neon asked about:**

- PPSS (Fleishman et al. 2003): no official coder found. PCL `MovingLeastSquares` implements the MLS projector from Alexa et al., not the progressive codec.
- Ochotta and Saupe 2004/2008: no public pipeline found. The 2004 paper cites QccPack for the wavelet stage only.
- MPEG V-DMC test model: https://github.com/MPEGGroup/mpeg-vdmc-tm (licence listed as Other; source header is BSD). Official ISO/IEC 23090-29 reference. CTC content is dynamic textured humans, not the Stanford bunny. Build pulls HM and VTM. Usable as a mesh re-sampling opponent if the owner approves, after a static-mesh encode path is confirmed.

Already in the tree, no download: Draco, and TMC13 under `thread/external/` if that folder is present.

If the owner approves one codec download, the one that can actually be run on `bun_zipper` and scored with the recipe above is Caltech PGC, with Wavemesh as the runnable wavelet fallback and V-DMC TM as the standards fallback. None of those is a normal-mesh coder.

## Implementation order for `rd_compare.mjs`

1. Keep decoded Draco faces; wrap them; fill mesh-row two-sided error by sampling those triangles, not by nearest vertex.
2. Build R_pts from RSI5 (and from Draco KD / G-PCC octree) using decoded positions and normals only.
3. Print the Metro columns and a geometry-only equal-L2 table at 5.1 / 2.5 / 1.40 / 0.95.
4. Add RSI5 `v2: true, norBits: 0` and `posBits` 8 to 10 once Neon posts HANDOFF.
5. Optional: VCGlib Metro cross-check, then Caltech PGC, both only after the owner says so.

Do not start a bunny encode while another `rd_compare.mjs` run is in flight.
