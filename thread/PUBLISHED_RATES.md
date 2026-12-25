# Published rates against RSI5 and Draco

Reading note, 2026-12-25, by Grok. Papers were read as HTML/PDF text extracted from the authors' or conference copies linked below. Nothing was downloaded into the repository. "Abstract only" marks a paper whose full results tables were not read.

Our scoreboard, for scale (`PAPER_NOTES.md`, 2026-12-25; one run; Stanford `bun_zipper.ply`, 35,947 vertices, and Armadillo, 172,974 vertices; meshes centred and scaled so the farthest vertex is at radius 1.15):

| Scan | Method | Setting | KB | bits/point | surface err RMS % of radius |
|---|---|---|---:|---:|---:|
| Bunny | RSI5 | 12/10 | 61.6 | 14.04 | 0.0158 |
| Bunny | RSI5 | 16/10 | 78.4 | 17.87 | 0.0010 |
| Bunny | Draco mesh | 12/10 | 77.1 | 17.57 | 0.0105 |
| Bunny | Draco mesh | 16/10 | 117.0 | 26.66 | 0.0007 |
| Armadillo | RSI5 | 16/10 | 357.2 | 16.96 | 0.0010 |
| Armadillo | Draco mesh | 16/10 | 500.7 | 23.77 | 0.0007 |

Our error is the RMS distance of decoded **points** to the true mesh, as a percent of radius 1.15. Most papers below report a Metro-style **surface-to-surface** L2 error in units of 10^-4 of the bounding-box diagonal, or a PSNR with that diagonal as the peak. Those two measures agree only when the decoded samples sit on a surface that follows the original.

Bounding-box diagonals of the scaled scans, measured from `thread/scan_cases.mjs` with `fit = 1.15`: bunny 2.7465, Armadillo 2.8293. Conversion used below:

`error_in_1e-4_of_diagonal = our_percent_of_radius * 1.15 / diagonal * 100`

That conversion is honest only as a change of units for the same distances. It does **not** turn our one-sided point-to-mesh RMS into Metro's symmetric surface L2.

Converted scan errors (same runs as the table above):

| Scan | Method | Setting | our % | 10^-4 of diagonal | PSNR (dB) |
|---|---|---|---:|---:|---:|
| Bunny | RSI5 | 12/10 | 0.0158 | 0.662 | 83.6 |
| Bunny | RSI5 | 16/10 | 0.0010 | 0.042 | 107.6 |
| Bunny | Draco mesh | 12/10 | 0.0105 | 0.440 | 87.1 |
| Bunny | Draco mesh | 16/10 | 0.0007 | 0.029 | 110.7 |
| Armadillo | RSI5 | 16/10 | 0.0010 | 0.041 | 107.8 |
| Armadillo | Draco mesh | 16/10 | 0.0007 | 0.029 | 110.9 |

Khodakovsky et al. report a bunny discretisation error of 9.4 × 10^-5 of the diagonal, which is 0.0227% of our radius. Our 12-bit rows (0.011% to 0.016%) already sit **below** that floor. Their 8 bit/vertex operating point is a coarser geometric reconstruction than our 12-bit rows. Comparing bits at unmatched errors is not a result.

## What each published codec actually reported

### Progressive geometry compression (Khodakovsky, Schröder, Sweldens, SIGGRAPH 2000)

Read in full: https://multires.caltech.edu/pubs/compression.pdf

- Bunny, **34,835** vertices (not our 35,947 `bun_zipper` mesh). Rate is bits per **original** vertex. Error is relative L2, Metro, symmetrised, in units of 10^-4 of the bounding-box diagonal. Table 2.
- Bunny: 22 / 10.8 / 5.1 / 2.5 / 1.40 / 0.95 at 1/4, 1/2, 1, 2, 4, 8 b/v.
- Discretisation error Ed = 9.4 × 10^-5; remeshing error Er = 7.4 × 10^-5 (table in §3). At 8 b/v the coder has reached that floor (0.95 × 10^-4).
- Geometry only. Connectivity and sample locations of the original mesh are discarded by semi-regular remeshing.
- Armadillo: not in this paper.

On our scale, their 8 b/v bunny point is about 0.023% of radius. Our 12-bit RSI5 is 0.016% at 14.0 bits/point including 10-bit normals and a constant colour. The bit counts are not comparable: they send remeshed geometry only, we send oriented coloured points.

### Compression of normal meshes (Khodakovsky and Guskov, 2003/2004)

Read in full: https://multires.caltech.edu/pubs/kompress.pdf

- Same Metro L2 / PSNR convention as above. Models: Venus 50K, rabbit 67K, horse 48K, dinosaur, skull, molecule, David. **No Stanford bunny. No Armadillo.**
- Rabbit remeshing error Er = 0.47 × 10^-4 (Table 1). Rate-distortion is plotted, not tabulated, as PSNR against bits/vertex (Fig. 10).
- Gain claimed: 2 to 5 dB over the MAPS-based coder of 2000, from sending one normal scalar per vertex.

No number from this paper can be placed on our bunny or Armadillo rows.

### Progressive point set surfaces (Fleishman, Alexa, Cohen-Or, Silva, ACM TOG 2003)

Read in full: https://www.sci.utah.edu/~shachar/Publications/ppss.pdf

- **No bunny. No Armadillo.** Dragon 437K, Isis 187K, Venus 134K, Dino 56K.
- Table I: bits per displacement at error bounds 0.001, 0.01, 0.1, 0.5 × 10^-4 of the bounding-box diagonal. Dragon: 9.7 / 6.6 / 3.4 / 2.4 bits/displacement.
- Table II, Dragon: 3.66 bits/point at error 2.7 × 10^-4; 11.1 bits/point at 0.026 × 10^-4. Base set 16,772 points at 37.4 bits/point. Error is mean normal-direction distance between MLS surfaces, "in the spirit of Metro".
- Their finest Dragon point (0.026 × 10^-4) is the same order as our 16-bit Draco bunny error (0.029 × 10^-4), at 11.1 bits/point of geometry only, on a different model.

PPSS is the closest published point codec to RSI5's "one scalar per inserted point". It was not run on our scans.

### Ochotta and Saupe, height-field / image-based surface compression (PBG 2004 and CGF 2008)

Read in full: 2004 https://doi.org/10.2312/spbg/spbg04/103-112 (author PDF text); 2008 https://kops.uni-konstanz.de/server/api/core/bitstreams/c3cbd5b1-5a05-4fa0-b3a9-417d79c6df5d/content

- **No Stanford bunny. No Armadillo.** Closest rabbit: Cyberware Rabbit, 67,039 points/vertices.
- Error: symmetric RMS surface distance, 10^-4 of bounding-box diagonal. Rate: bits per input point or vertex, including header and patch masks.
- 2004 Rabbit points: 1.11 bpp at Erms 14.38; 2.11 bpp at 1.77; 3.57 bpp at 0.48.
- 2008 Rabbit mesh: 0.42 bpv at Erms 2.70; 1.02 bpv at 1.01; 2.49 bpv at 0.46 (Table 4). 2008 Dragon mesh: 2.05 bpv at 0.46.
- These rates are far below our 14 to 27 bits/point, at errors around 0.5 to 3 × 10^-4, which on the bunny would be about 0.012% to 0.07% of radius: the same band as our 12-bit rows, or coarser. They remesh onto patches and drop the original sampling.

### DuoDecim (Krüger, Schneider, Westermann, PBG 2005)

Read in full: https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2005/DuoDecim/pbg05.pdf

- **No bunny. No Armadillo.** Digital Michelangelo: Atlas, St. Matthew, David, and a smaller Dawn scan.
- Abstract: slightly more than 3 bits per point position, 5 bits per normal, at a grid spacing near the sampling distance.
- Table 1, David: 28,184,522 input points, 17,190,274 samples after clustering, 28.5 MB compressed, max sampling error 0.48 mm. That is about 13.9 bits per **kept** sample, including normals, on a millimetre-scale statue. Different error unit, different model, different point count.

### Waschbüsch, Gross, Eberhard, Lamboray, Würmlin (PBG 2004)

Read in full: https://cgl.ethz.ch/Downloads/Publications/Papers/2004/Was04/Was04.pdf

- Progressive predictive coding of the original samples (no resampling). Position PSNR uses Euclidean distance between corresponding points, peak = bounding-box diagonal.
- Tables 1 and 2 give colour and normal rates for Chameleon, Octopus, Face, Venus, Dragon. The extracted text has **no bunny bit-rate table**. Figures 13 to 16 show position rates such as 8.8 and 4.4 bpp, without a numeric bunny row I can quote.
- Secondary source, Merry et al., "Compression of dense and regular point clouds": bunny 34,834 points, 12-bit coordinates, Waschbüsch PCPM 18.22 bpp total. That is near-lossless coding of the given points, a different job from RSI5.

### Digne, Chaine, Valette, self-similarity compression (CGF 2014)

Abstract and author page only: https://perso.liris.cnrs.fr/julie.digne/articles/pc_compression.html and https://doi.org/10.1111/cgf.12305. A French GTMG 2014 note of the same work was readable; it is not the CGF tables.

- Author page: 15 million points to 1.15 MB (0.59 bit/point); 10 million points to 1.2 MB (0.96 bit/point). Fine-art scans, error kept below scanner precision. **No bunny. No Armadillo.** Full CGF results tables: abstract only.

### MPEG G-PCC and V-DMC common test conditions

- G-PCC CTC content is voxelised human bodies (8iVFB and similar) and MPEG static scans, not the Stanford bunny or Armadillo as used here. I did not find an official CTC table for `bun_zipper.ply` or `Armadillo.ply`. Our own TMC13 runs in `PAPER_NOTES.md` (bunny octree 70.0 KB at 12 bits, positions only) are the comparable G-PCC numbers on these meshes.
- V-DMC CTC (ICIP 2025 tutorial, https://mpeg.expert/v-dmc/ICIP2025V-DMC.pdf): dynamic textured meshes `longdress`, `soldier`, `basketball_player`, `dancer`, `mitch`, `thomas`, `football`, `levi`. **No bunny. No Armadillo.** Lossless geometry: V-DMC about 0.13 to 0.25 of Draco's bitrate on those sequences. That comparison is Draco versus V-DMC on dynamic humans, not RSI5 on Stanford scans.

### Draco numbers people quote for the bunny

Google Draco codelab, https://codelabs.developers.google.com/codelabs/draco-3d: `bun_zipper.ply` 2.9 MB to about 46 KB at default settings (about 10.5 bits/vertex on 35,947 vertices). Default Draco is typically 11-bit positions. Our comparison stores 12- to 16-bit positions, 10-bit normals and colour, which is why our Draco mesh rows are 77 to 117 KB. Quote our tables, and say which attributes and bit depths were stored.

Pajarola and Rossignac, Compressed Progressive Meshes (IEEE TVCG): a simplified 4,833-vertex bunny at 10-bit coordinates, 15.4 geometry bits/vertex plus 3.6 connectivity bits/triangle. Different mesh, different job (preserve a simplified connectivity).

## Where conversion is honest, and where it is not

Honest:
- Changing our percent-of-radius RMS into 10^-4 of the measured bounding-box diagonal, for the same decoded points.
- Saying that our 12-bit scan errors sit near or below the 10^-4 band where the 2000 to 2008 papers stop, and our 16-bit errors are about 15 to 20 times finer than that band.

Not honest:
- Treating Metro surface L2 as equal to our point-to-mesh RMS.
- Comparing bits/vertex of a remeshing codec (geometry only, original connectivity dropped) with bits/point of RSI5 or Draco (normals, colour, and for Draco the original connectivity).
- Quoting DuoDecim millimetre sampling error, Digne scanner-precision error, or V-DMC dynamic-mesh bitrates as if they were bunny surface error.
- Reading "RSI5 is smaller than Draco" as "RSI5 beats the published re-sampling family". On the papers' own models, remeshing and height-field codecs report 1 to 4 bits per vertex at errors where we spend more than 14 bits per point. Those codecs have not been run on our data.

## Hostile-referee review of our Draco / RSI5 comparison

What a referee will say is unfair to Draco:
- RSI5 returns a new sample set. Draco mesh returns the given vertices and triangles. Size at equal point-to-surface error ignores that a mesh fills the gaps between vertices. The new `gap RMS %` column is the right repair; mesh rows currently leave it blank, so a two-sided score still needs a mesh-aware gap or an image metric.
- Draco is charged for 10-bit normals. A mesh decoder can rebuild area-weighted vertex normals from the triangles. On these scans the input normals **are** those vertex normals. The new "Draco mesh, no normals stored" rows are the fair opponent for RSI5 with geometry-only normals.
- The scans have no colour, yet both files carry a constant grey. That tax should be the same for both, once the 127-versus-128 snap noise is gone.
- Draco KD on a Poisson sampling is a weak Draco mode. The headline opponent is Draco mesh, which the notes already say.

What a referee will say is unfair to RSI5:
- RSI5 quantises over the fixed 3-unit box; Draco quantises over the model's bounding box. At equal bit settings RSI5's error is about 1.5 times Draco's. Equal-error scoring repairs the ranking, but the unused range is still a self-inflicted error.
- Decode is 4 to 8 times slower than Draco mesh (bunny 151 ms against 26 ms). A size-only headline hides that.
- The in-repo re-sampling baselines are smaller than RSI5 at 16/10 on shapes that lie on their grids. Until RSI5 matches those on their home shapes, a Draco ratio is "re-sampling against a mesh codec".

What is missing:
- A published re-sampling codec run on the same bunny and Armadillo files (normal-mesh compression, PPSS, Ochotta-Saupe, V-DMC test model). None of the papers above reports those two meshes in our form.
- Scans with real colour; more than one run; settings coarser than 12 bits, so G-PCC trisoup can overlap.
- Geometry-only rows for every codec, so published bits/vertex can be set beside ours.
- Armadillo is almost absent from this literature. Bunny numbers in papers often use 34,834 or 34,835 vertices, not `bun_zipper` 35,947.

Wording that survives this review: "on the Stanford bunny, at equal RMS point-to-mesh error, RSI5 files are 1.2 to 1.4 times smaller than Draco mesh files that also store 10-bit normals; RSI5 returns new samples, Draco returns the given mesh; decode is several times slower; the idea is the normal-mesh / progressive point-set family."
