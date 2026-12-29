# Three alternatives to triangle rendering, built on ideas from perception research: resonant surfaces, support maps and one thread

**Technical report, draft of 24 December 2026. Not peer reviewed.**

**Pryme8** (architect: direction, selection of ideas, acceptance of results)
**Claude, Anthropic** (AI system: concepts, mathematics, code, measurements, literature searches, this text)

> **Disclosure of AI use.** This work was produced by a person directing an AI system. The human author set the
> aim, asked the questions that started each method, chose which ideas to pursue or drop, judged the pictures
> and is accountable for the work. The AI system (Claude, Anthropic; the main session on Claude Fable 5.2, side
> tasks by separate Claude agents) proposed most of the concepts, derived the mathematics, wrote all of the code, ran
> the measurements and the literature searches, and drafted this report. Nothing here has been checked by an
> independent person. Section 9 lists what a reviewer should distrust first.

![Six pictures from the three methods](figures/fig-teaser.png)

*Figure 1. Top: resonant surfaces (a figure of 11,047 wave packets with gathered light; a plasma ball; the
figure dissolving into smoke from the same wave sum). Bottom: a glowing ball lighting a slab (resonant
surfaces); a car of 19 convex parts drawn from support maps; 36 bodies drawn and collided from the same
support maps. All pictures are unretouched frames from the WebGPU demos in this repository.*

## Abstract

We describe three ways of representing and drawing 3D shapes that do not use triangles, built as working
WebGPU demos and measured against references.

1. **Resonant surfaces.** A shape is a list of oriented wave packets. The surface is the set of points where
   the summed complex wave has zero phase and the packets agree. One sum gives depth, normal, colour,
   a test for whether a surface exists at a pixel, shadows, a distance query for collisions, smoke, and
   level of detail. Perpendicular surface RMS error against the source mesh is 0.004 to 0.075% of model size
   (0.08 to 0.14% along the ray); grid-free GPU cost at 1080p is 0.55 to 1.26 ms on static single shapes
   (1.34 to 2.35 ms dynamic with shadows and gathered light) and 3.6 to 3.9 ms dynamic on the moving
   showcase with shadows, gathered light, glass and mist — several times slower than triangles on static scenes.
   On a whole building (Sponza, Section 2.10) 88% to 95% of pixels agree in depth with the triangle view on
   four camera positions of five, at 9 to 10.6 times the triangles' cost when both do direct light only and at
   about the same cost when both redo the same bounced light every frame, with less accurate lighting
   (Section 2.11); packets that also store curvature need
   4 to 8 times fewer packets for the same error on smooth test shapes.
2. **Support maps.** A convex part is an image of its farthest point in every direction. The image is drawn
   directly and is also the collider, and yields two-sided centered soft shadows directly from the 2D silhouette
   without extra shadow rays. Sums and blends of images are valid shapes. We show that the depth image of a
   convex body under parallel projection is the Legendre transform of its support function. Triangles remain
   2.5 to 9 times faster on static scenes. On 4,096 to 262,144 colliding bodies that light and reflect each
   other, a triangle baseline with level of detail and a two-level BVH costs 0.8 to 1.04 times as much for the
   same lighting, at twice the picture error and 18 to 136 MB more memory (Section 4.5).
3. **One thread.** A shape is one curve wound over the surface so that any prefix is the whole shape at lower
   detail. As a renderer it is point splatting; as a storage order for the packets of method 1 it reduces a
   packet from 16 bytes to 8.51 (12k synthetic shapes; 7.2 on a 169k-packet town) and beats both Morton and
   3D Hilbert curves on unordered point clouds and real Gaussian splats. A re-sampling packet codec built on it, `RSI5`, makes
   files 1.2 to 1.4 times smaller than Draco's mesh mode on two standard scans at equal surface error (against Draco storing normals; when Draco rebuilds normals from its triangles it is level with RSI5, 0.87 to 1.17 times RSI5's size),
   decoding 4 to 8 times slower; it returns new points, not the original mesh, and its principle is
   that of normal meshes and progressive point set surfaces (Section 5.1).

None of the three beats triangles at drawing a static scene. With the same dynamic lighting on both sides,
packets and support maps cost about the same as triangles ray traced in software (WebGPU has no hardware ray
tracing); the fastest stack we measured in the browser draws triangles and takes bounced light from a small
grid of surface elements, at a lighting accuracy between two triangle-traced lights (Section 3.1). In a native
test against ray-tracing hardware on the same building that grid is 2.4 to 4.6 times slower and 3 to 5 times
less accurate on a still scene and 3.6 times smaller; when geometry changes the hardware stays cheaper or level in
all but one of the cases tried (Section 3.2). Against light probes it is the more accurate in a kilometre-wide world and the less
accurate in a small courtyard (Sections 3.3 and 3.9). Each method makes something else cheap or free that triangles need separate systems for. We state what is proved, what is measured, what is only seen, and what
is not new.

## 1. Aim and scope

**Stage of the work.** All three are at a very early stage of research and development: weeks of work, one machine, demos rather than
engines. The numbers here are a first measurement, not a ceiling. Where effort went into speed it paid quickly
(support maps went from 6.6 to 57 times slower than triangles to about 3 to 9; the resonant packet build for a
345,451-packet town went from 22.3 s to 0.24 s by moving to the GPU), and much is still untried, so further gains
in speed and capability look likely. They are not yet shown.

This is a rendering paper. The human author's aim was to try rendering methods that start from ideas in
perception research and to see what they are worth as renderers. It is not a study of perception and does not
set out to reproduce perceived reality. Three ideas were borrowed:

- Simple cells in primary visual cortex are well modelled by Gabor functions [Daugman 1985; Jones and Palmer
  1987]. The packets of method 1 are 3D Gabor functions.
- Features in images are perceived where frequency components agree in phase [Morrone and Burr 1988; Kovesi
  1999]. In method 1 a surface exists where the packets agree in phase.
- Vision is coarse to fine. Methods 1 and 3 order their data so that any prefix is a coarser whole.

They are starting points for the methods, not claims about how perception works, and no result below depends
on them. The methods are judged as renderers: by error against a reference, time and memory.

Everything was built and measured on one machine (NVIDIA GPU, Chromium, WebGPU). Times are GPU timestamp
queries unless stated; the browser rounds these to about 0.07 to 0.1 ms.

## 2. Resonant surfaces

### 2.1 Definition

A packet $`i`$ has a position $`x_i`$, a unit normal $`n_i`$, a lateral size $`\sigma_t`$, a thickness
$`\sigma_n`$, a phase $`\varphi_i`$ and a sharpness $`p_i`$. Write

```math
d_i(x) = (x - x_i)\cdot n_i, \qquad \rho_i(x)^2 = |x-x_i|^2 - d_i(x)^2,
```

```math
a_i(x) = A\,\exp\!\Big(-\frac{\rho_i^2}{2\sigma_t^2}-\frac{d_i^2}{2\sigma_n^2}\Big), \qquad
g_i(x) = a_i(x)\,e^{p_i d_i(x)}, \qquad \theta_i(x) = K d_i(x) + \varphi_i, \qquad K = \frac{2\pi}{\lambda}.
```

The wave sum, its weight and its coherence are

```math
S(x) = \sum_i g_i(x)\,e^{\,i\theta_i(x)}, \qquad G(x) = \sum_i g_i(x), \qquad c(x) = \frac{|S(x)|}{G(x)} .
```

**Definition 1 (resonant surface).** For a threshold $`\tau>0`$ the surface is

```math
\mathcal{S} = \{\,x : \arg S(x) = 0,\ \ c(x)\,\textstyle\sum_i a_i(x) \ge \tau \,\}.
```

In the demo $`\sigma_t = 1.1h`$ with $`h`$ the packet spacing, $`\sigma_n = \max(\lambda/4,\,1.3\,\text{voxel})`$,
and the strength threshold is 0.3.

### 2.2 What can be proved

**Proposition 1 (planes are exact).** Let every packet lie on a plane $`\Pi`$ with unit normal $`n`$, with
$`n_i=n`$ and $`\varphi_i=0`$. Then for every $`x`$, $`\arg S(x) = K d(x) \bmod 2\pi`$ and $`c(x)=1`$, where
$`d`$ is the signed distance to $`\Pi`$. So within $`|d|<\lambda/2`$ the zero-phase set is exactly $`\Pi`$,
whatever the packet positions, weights and sharpness.

*Proof.* $`d_i(x)=d(x)`$ for every $`i`$, so $`S = e^{iKd}\sum_i g_i`$ with $`\sum_i g_i>0`$. ∎

**Proposition 2 (coherence measures agreement).** $`0\le c(x)\le 1`$, with $`c(x)=1`$ exactly when all
$`\theta_i(x)`$ with $`g_i(x)>0`$ are equal modulo $`2\pi`$. If all of them lie within $`\delta<\pi/2`$ of some
angle $`\bar\theta`$, then $`c(x)\ge\cos\delta`$.

*Proof.* The first part is the triangle inequality and its equality case. For the second,
$`|S|\ge \mathrm{Re}\,(e^{-i\bar\theta}S)=\sum_i g_i\cos(\theta_i-\bar\theta)\ge G\cos\delta`$. ∎

So $`c`$ is a per-point confidence: 1 where the packets describe one surface, lower where they disagree
(two surfaces closer than about $`\lambda/2`$, a fold, or scrambled phases). Scrambling the phases on purpose
makes a shape tear and dissolve with every packet still in place (Section 2.5).

**Proposition 3 (small phases give implicit moving least squares).** Let $`\varphi_i=0`$, let
$`\mathrm{Im}\,S(x)=0`$, and let $`D=\max_i |d_i(x)|`$ over packets with $`g_i(x)>0`$, with $`KD\le 1`$. Then the
implicit moving-least-squares function $`f(x)=\sum_i g_i d_i / \sum_i g_i`$ [Kolluri 2005] satisfies

```math
|f(x)| \le \frac{K^2 D^3}{6}.
```

*Proof.* $`\mathrm{Im}\,S=\sum_i g_i\sin(Kd_i)=0`$, so
$`\sum_i g_i d_i=\sum_i g_i\,(d_i-\sin(Kd_i)/K)`$, and $`|d-\sin(Kd)/K|\le K^2|d|^3/6`$. Divide by $`G`$. ∎

So where the packets nearly agree, the resonant surface is the implicit MLS surface of the same oriented
points up to a third-order term. The differences from implicit MLS are the parts that do not survive this
limit: the phase wraps, so the sum can cancel, which gives the existence test of Proposition 2; and a
change of phase moves the surface without moving any packet.

**Proposition 4 (sharpness is a soft maximum).** Fix $`x`$ and let all $`p_i=p>0`$. Let $`d_*=\max_i d_i(x)`$
be attained by packet $`*`$. Then

```math
0 \le d_* - \frac{\sum_i a_i e^{p d_i} d_i}{\sum_i a_i e^{p d_i}} \le \frac{1}{e\,p}\sum_{j\ne *}\frac{a_j}{a_*}.
```

*Proof.* With $`D_j=d_*-d_j\ge 0`$ the middle term is
$`\sum_j a_j e^{-pD_j}D_j/\sum_j a_j e^{-pD_j}`$. The denominator is at least $`a_*`$, and
$`D e^{-pD}\le 1/(ep)`$. ∎

As $`p\to\infty`$ the surface near an outward fold tends to $`\{\max_i d_i=0\}`$, the boundary of an
intersection of half-spaces, which has an exact edge; the rounding shrinks like $`1/p`$. Negative $`p`$ does
the same for inward folds. Measured on a cube (Section 2.6): the edge is cut back 4.8% of the half-width at
$`p=0`$ and 0.1% at $`p=80`$. A global $`p`$ damages curved shapes (blob: worst error 0.2% at $`p=30`$, 9% at
$`p=80`$), so $`p_i`$ is set per packet: full on flat faces and folds, zero where the surface curves.

**Remark (curvature bias and phase lock).** For packets on a sphere of radius $`R`$ with $`\varphi_i=0`$,
Proposition 3 and a Gaussian footprint give a first-order outward bias of the surface of about
$`\sigma_t^2/R`$ (the weighted mean of $`\cos\alpha`$ over the footprint is $`1-\sigma_t^2/R^2`$ to second
order). We remove it by *phase lock*: each $`\varphi_i`$ is adjusted so that the summed phase, not the
packet's own, is zero at $`x_i`$. This is exact at packet centres by construction when the iteration
converges; we have not proved convergence. The estimate $`\sigma_t^2/R`$ is a derivation, not a measurement.

### 2.3 Drawing without a grid

The first renderer sums the field into a $`160^3`$ grid and marches rays through it. The second, used for
everything below, needs no grid and is a variant of surface splatting [Zwicker et al. 2001; Botsch et al.
2005] in which what is accumulated is a complex wave.

1. **First depth.** Each packet draws a disc on its zero-phase plane. The nearest gives $`t_0`$ per pixel.
2. **Wave sum.** Each packet draws its footprint and adds $`g_i e^{i\theta_i}`$, $`g_i`$, $`a_i`$, $`g_i n_i`$ and
   $`g_i\,\text{colour}_i`$, evaluated at $`o+t_0 r`$, with additive blending.
3. **Phase step.** $`t_1 = t_0 - \theta/(K s)`$ with $`\theta=\arg S`$ and
   $`s = r\cdot\sum_i g_i n_i\,/\,|S|`$.
4. **Confirm.** Steps 2 and 3 once more at $`t_1`$. The pixel is kept if the strength passes, $`|\theta|<0.5`$
   and the ray is not grazing.

**Proposition 5 (the phase step).** Along the ray $`x(t)=o+tr`$, wherever all contributing $`\theta_i`$ are
equal,

```math
\frac{d}{dt}\arg S = K\,\frac{r\cdot\sum_i g_i n_i}{\sum_i g_i} = K s .
```

If in addition the packets are coplanar (Proposition 1) and $`|K d(x(t_0))|<\pi`$, one step lands exactly on
the plane.

*Proof.* $`S'=\sum_i g_i' e^{i\theta_i}+iK\sum_i g_i (r\cdot n_i)e^{i\theta_i}`$. With a common phase
$`\theta`$, $`S'/S=\sum g_i'/\sum g_i + iK\sum g_i (r\cdot n_i)/\sum g_i`$, and $`d(\arg S)/dt=\mathrm{Im}(S'/S)`$;
also $`|S|=\sum g_i`$. On a plane $`\arg S`$ is linear in $`t`$, and a Newton step on a linear function is
exact. ∎

Away from these conditions the step is a Newton step with an error we have not bounded; the confirm round
is there because of it. Measured without the confirm round, RMS depth error rises from 0.26 / 0.014 / 0.03%
to 0.30 / 0.05 / 0.09% (figure / knot / cube) and cube edges become ragged.

### 2.4 Two wavelengths

Each packet also carries a wave $`m=2.5`$ times longer in two spare channels of the same sum. Let a depth sit
a distance $`e`$ outside the surface. The short wave gives $`e_1=\theta_1/K_1=e-k\lambda_1+\varepsilon_1`$ for
an unknown integer $`k`$; the long wave gives $`e_2=\theta_2/K_2=e+\varepsilon_2`$ when $`|e|<\lambda_2/2`$.

**Proposition 6 (unwrapping).** If $`|e|<m\lambda_1/2`$ and $`|\varepsilon_2-\varepsilon_1|<\lambda_1/2`$, then

```math
\hat e = e_1 + \lambda_1\,\mathrm{round}\!\Big(\frac{e_2-e_1}{\lambda_1}\Big) = e+\varepsilon_1 .
```

*Proof.* $`(e_2-e_1)/\lambda_1 = k+(\varepsilon_2-\varepsilon_1)/\lambda_1`$, which rounds to $`k`$. ∎

The range in which a first guess can be corrected grows from $`\lambda_1/2`$ to $`m\lambda_1/2`$ at the short
wave's accuracy. This is the standard two-frequency unwrapping of interferometry and time-of-flight
cameras, applied to a geometry sum. Measured effect, Section 2.6.

### 2.5 What the same sum also gives

Each item below reuses the passes of Section 2.3. "By eye" means judged from pictures only.

- **Ripples.** A strike changes $`\varphi_i`$; packets do not move. Edges stay shared (by eye).
- **Shadows.** The same passes from the light give a depth picture. Cube: 0.00% of pixels wrongly shadowed;
  knot: 1.57% wrongly lit.
- **Collision query.** The phase at a point is a signed distance within about $`0.4\lambda`$ of the surface.
  Knot: 0.04 to 0.06% distance error.
- **Smoke.** Packets released from the surface stay in the sum, drift and widen. A pixel that fails the
  agreement test but still holds strength $`\sum a_i`$ is drawn as haze with opacity
  $`1-e^{-\beta\sum a_i}`$ (by eye). Figure 1, top right.
- **See-through.** A glass object owns alternate pixels; the final pass reads both layers from neighbours
  (by eye).
- **Plasma.** A tendril is a bundle of strands of short-lived packets whose phase is their offset from the
  bundle's middle. The white core is the agreeing part $`|S|`$; the violet halo is plain strength (by eye).

![Knot, cube and glass ball](figures/fig-resonant.png)

*Figure 2. Resonant surfaces. Left: torus knot, 15,928 packets, colour stored per packet (the stripes are
its texture). Middle: cube, 5,964 packets, with per-packet sharpness and edge discs. Right: see-through ball.*

### 2.6 Measurements

Accuracy of the grid-free renderer against the source triangle mesh, 20,000 random pixel rays, distances
as a percentage of model size:

| Model | Packets | Missing pixels | Extra pixels | RMS depth error | Worst |
|---|---|---|---|---|---|
| Cube, three faces in view | 5,964 | 0.000% | 0.13% | 0.0015% | not recorded |
| Cube, default view | 5,964 | 0.000% | 0.24% | 0.086% | 4.99% |
| Torus knot | 15,928 | 0.82% | not recorded | 0.082% | not recorded |
| Figure | 11,047 | 2.59% | not recorded | 0.197% | not recorded |

The 3 to 5% worst case on the cube occurs on rays that skim a face. Its cause is not known.

Level of detail by keeping a prefix of the packet file (missing pixels, 5,000 rays, about 290 to 660 hits,
so 1 to 3 points of noise):

| Packets kept | Knot, one wave | Knot, two waves | Figure, one wave | Figure, two waves |
|---|---|---|---|---|
| 1,500 and above | 0.3 to 1.7% | same | 1.0 to 2.4% | same |
| 700 | 15.9% | 6.8% | 12.2% | 1.0% |
| 300 | 62.7% | 29.5% | 59.9% | 8.7% |

GPU time per frame, all active passes (1920×1080, RTX 5080, GPU timestamp queries; *static* caches shadow and
gathered-light targets after 12 settle frames with `prevTex` reset on lighting changes; *dynamic* redraws every
shadow and GI pass every frame, as moving scenes such as `show`, `drop`, `liquid`, `plasma` and ripples must do;
earlier numbers redrew everything every frame):

| | Grid march | Grid-free (base, all passes) | Grid-free (updated, static / dynamic) | Triangles |
|---|---|---|---|---|
| Figure, 1080p (no shadows/GI) | 0.11 ms (+0.39 ms re-sum) | 0.55 ms | 0.55 ms / 0.57 ms (4 passes) | 0.01 ms |
| Figure, 1080p (shadows + GI) | not applicable | 1.50 ms | 0.56 ms static (4p) / 1.34 ms dynamic (12p) | 0.01 ms (plain) |
| Knot, 1080p (no shadows/GI) | 0.17 ms (+0.95 ms re-sum) | 1.03 ms | 1.11 ms / 1.18 ms (4 passes) | 0.02 ms |
| Knot, 1080p (shadows + GI) | not applicable | 2.47 ms | 1.15 ms static (4p) / 2.26 ms dynamic (12p) | 0.02 ms (plain) |
| C60 (`c60`, shadows + GI), 1080p | 0.20 ms (+0.98 ms re-sum) | 4.49 ms | 2.16 ms static (4p) / 3.70 ms dynamic (12p) | 0.04 ms (plain) |
| Showcase (`show`, moving ball + shadows + GI + glass + mist), 1080p | 0.17 ms (+0.79 ms re-sum) | 3.79 ms | moving: 3.58–3.92 ms dynamic across runs (12p every frame; 3.60 and 3.62 ms in an independent re-run after the edge fix) | 0.02 ms (plain) |
| Knot, 4K | 0.44 ms | 2.89 ms (earlier run) | not re-measured | not measured |

Triangles: under 0.07 ms for 12,000 to 200,000 triangles and 1.1 ms for 2 million. Memory: 47 MB for the grid;
166 MB of screen buffers at 1080p (`10 × rgba16float` + 32-bit depth). Upgrading the two camera depth targets
(`vis`, `step`) to `rgba32float` was tested and reverted: ablation showed it did not reduce skimming-ray error on
the cube (`4.916%` unchanged), slightly raised holes on `figure` (`1.759% → 1.843%`) and `knot`
(`0.776% → 0.882%`), and added `+1.05 ms` (`+29%`) on `show` at 1080p (`3.64 → 4.69 ms`) plus `+33 MB` VRAM,
improving only the noisy `scan` splat median error (`0.034% → 0.022%`). On scenes with shadows and gathered light,
a 3-target lite shadow sum, compact 48-byte GI buffer, skipping idle smoke/arc passes, and perspective-exact
oriented ellipsoid footprints (inspired by FlashGS [Feng et al. 2025‡]) cut dynamic 1080p cost on `c60` from
4.49 to 3.61 ms (`-20%`) and on moving `show` from 3.79 to 3.52–3.64 ms, while static-scene lighting caching
(resetting stale `prevTex` on lighting/scene changes and settling in 12 GI rounds to within `max 0.00031 / RMS
0.00006` of 72 rounds even after dropping `glow` from `3.0` to `0.0` on `c60`) cuts settled `figure`/`knot`/`c60`
to 0.60 / 1.25 / 2.06 ms. (This paragraph's timings were taken before the edge fix described next; the table above was taken after it. The two runs differ by up to 0.1 ms on single shapes and are both kept as the range quoted in the summary.)

**Accuracy re-measurement, edge-clipping fix, and shader ablation (20,000 rays against the source mesh, 1280×800, updated `f16`-depth renderer).**
Replacing neighbour-estimated clip planes with exact geometric boundary and outward-crease clip planes extracted from the source triangle soup (skipping destructive clipping at inward concave seams such as the cube–floor contact, and preserving neighbour-estimated clips for `.rsp` round-trip files without meshes), plus smooth silhouette edge coverage and checkerboard glass-rim background fallback, eliminated ragged open-plane perimeters, jagged cube–floor bites, and 1-pixel rim speckles while sharpening quantitative accuracy:
- **Cube (5,964 packets, default view):** 0.000% holes, **0.071% extra** (down 6.4× from 0.457%), **0.014% wrong layer** (down 47× from 0.657%); ray-along median 0.0006%, 95th centile 0.0009%, RMS **0.118%** (was 0.125%), worst 4.706%; perpendicular surface RMS **0.0037%**, 95th centile **0.0007%**, worst **0.167%**. Three-face view: 0.000% holes, **0.052% extra** (was 0.311%), 0.000% wrong layer, median 0.0015%, p95 0.0038%, **RMS 0.011%** (down 5.2× from 0.057%), **worst 0.907%** (down 3.4× from 3.105%), perpendicular surface RMS **0.0018%**, worst **0.142%**.
- **Figure (11,047 packets):** 1.843% holes, 0.335% extra, 0.084% wrong layer, ray-along median 0.046%, p95 0.258%, RMS **0.138%** (was 0.193%), worst **1.543%** (was 4.41%); perpendicular surface RMS **0.075%**, p95 **0.147%**, worst **0.859%**.
- **Torus knot (15,928 packets):** **0.776% holes**, 0.000% extra, 0.035% wrong layer, ray-along median 0.040%, p95 0.152%, RMS **0.084%**, worst **1.030%**; perpendicular surface RMS **0.038%**, p95 **0.072%**, worst **0.182%**.
- **Ablation of the three shader changes:** raising the `FIELD_FRAG` sharpness clamp from `±8` to `±40` (cap
  `4000`) alone produced zero measurable change on `cube`, `figure` and `knot` to four decimal places; scaling
  `lim` by `1/max(-slope, 0.25)` accounted for the `figure` RMS/worst shift (1 grazing ray crossing into
  `wrongLayer`); `f32` depth targets (reverted) slightly increased `figure`/`knot` holes while lowering `scan`
  splat-vs-field median from 0.034% to 0.022%. `artery` calibre width (median 0.021 mm, p95 0.37 mm, n=257) and
  `scan` CPU field error (0.294% lock off, 0.523% lock on) are unchanged.

**A negative result.** Agreement between the two wavelengths cannot replace the confirm round. One round
plus agreement gives the same error as one round alone (cube RMS 0.092% against 0.033% with the confirm
round). Both waves share packets and weights, so they err together.

### 2.7 Limits

Surfaces closer than about $`\lambda/2`$ fuse. Rays skimming a flat face can be wrong by up to 4.9% along the
ray, though the perpendicular surface error there is at most 0.18% (above). The figure still loses 1.84% of
its pixels (mostly first-stage misses on tight creases). One surface per pixel. Section 2.8 tests one
imported scene (Hill Valley, 352,223 triangles); no rigged/skinned character animation or general glTF PBR
pipeline has been tested.

### 2.8 Demonstrations, uses and a whole scene (added 2026-12-24)

All of these are scenes in the same demo (`resonant/?scene=<name>`), drawn by the path of Section 2.3 with the
shadows and gathered light of Section 3. Measured at 1280 by 800 on the one machine of Section 10.

| Scene (`name`) | What it shows | Measured |
|---|---|---|
| One sum, everything (`show`) | Curved and sharp-edged shapes, shadows, gathered light from a glowing ball, a glass ball, mist, and the ball finding the floor through the collision query, in one picture | 37,707 packets; moving scene (all 12 passes run every frame): **3.49 ms** dynamic at 1920×1080 after GI-spread grid and `RESOLVE` glass fast-path (was 3.6–3.9 ms with edge-AA, base 3.79 ms at 1080p, 4.1 ms earlier at 1280×800; timestamp queries) |
| Artery with an aneurysm (`artery`) | Vessels of 3.0 to 4.4 mm inside see-through tissue; a click measures the width of the vessel there by walking inwards and asking the same sum for the opposite wall | 610 packets tested away from forks: median error 0.020 mm, 90th centile 0.044 mm, 26 (4.3%) wrong by more than a tenth, 6 with no answer; packet spacing 0.43 mm |
| Molecule C60 (`c60`) | Sixty overlapping spheres at the corners of a truncated icosahedron, fused by the sum | 35,715 packets; 3.8% of probe points have no surface (the inward seams between atoms); error 0.98% of size |
| Terrain from a noisy scan (`scan`) | Packets made straight from 150,000 points with a direction each; no triangle and no meshing step | Input noise 0.87% of size (RMS); summed surface 0.29% with the phase lock off, 0.52% with it on |
| Liquid (`liquid`) | 1,792 particles moved by a small fluid solver (double-density relaxation); those at the skin carry packets, and the sum makes one surface | About 20 frames a second, limited by the solver on the CPU. A first test: the flow is not validated against anything |
| City (`city`) | The Hill Valley town that Babylon.js uses as a demo scene, fetched at run time, cropped to the town and converted | See below |

![The showcase scene](figures/res-show.png)

*Figure 6. One sum, everything: nothing in this picture is a triangle, a shadow volume, a light probe or a collision mesh.*

![Artery, molecule, terrain and liquid](figures/res-artery.png)

*Figure 7. The artery scene. Further captures: `figures/res-c60.png`, `figures/res-scan.png`, `figures/res-liquid.png`.*

**The terrain result is Proposition 3 at work.** With the phase lock off the surface is the weighted average of
the packets' planes, so independent noise is averaged down (here by a factor of 3.0). The lock makes the surface
pass through every packet centre, noise included. Clean models want the lock; measured points do not.

**A whole scene.** The town has 352,223 triangles and 122 textures after the crop (the file also holds a sky dome
a kilometre across). Converted to 168,831 packets (a request for 200,000):

| | Packets | Triangles (same geometry, one draw call, colours at the corners, no shadows) |
|---|---|---|
| GPU time per frame | 6.3 ms with shadows and gathered light | 0.11 ms |
| Data | 2.70 MB as 16-byte packets; 1.21 MB packed (below) | 28.5 MB as position, normal and colour per corner |
| Rays that should hit a surface and do not | 5.8% (1,500 rays against the triangles) | reference |
| Rays that land on a different layer | 7.3% | reference |
| Error where both agree | median 0.0005% of scene size, 95th centile 0.61% | reference |
| One-time conversion | about 32 s on the CPU: 20 s reading and flattening the scene, 6 s choosing packets, 5 s building | none |

So a whole scene loads, is recognisable and keeps its textures as packet colours, at about sixty times the GPU
cost of plain triangles and with a twentieth of a perfect picture missing. A packet here is 0.4 m across: thin
things (railings, wires, leaf cards) and texture detail finer than that are lost. At 345,445 packets the build
took 15 s and the frame rate fell to about 25. Three things were learned on the way: a square root of a number
rounded just below zero had been making some flat-ground packets' sharpness undefined, which blanked 38% of the
picture until fixed (it may also lie behind the grazing error of Section 2.7; not re-measured); the phase lock
makes this scene worse (median error 1.4% with, 0.0003% without, at 345,445 packets), because layers closer than
a wavelength disturb it; and the build needs a neighbour search finer than the grid's cells at this size.

![Hill Valley as packets](figures/res-city.png)

*Figure 8. Hill Valley from 168,831 packets. `figures/res-city-tri.png` is the same view as triangles.*

**The same scene packed in thread order (Section 5).** Inside each level of detail the packets are put in the
order of a nearest-unvisited walk, each is written as its difference from the one before, and the bytes are
deflated (`.rsz`, "Save packed" in the demo). Levels stay in order, so a prefix is still a coarser model.

| Hill Valley, 168,831 packets | Bytes | Per packet |
|---|---|---|
| Plain 16-byte records (`.rsp`) | 2,701,320 | 16.0 |
| The same, deflated | 1,816,358 | 10.8 |
| Progressive order, differences, deflate | 1,855,912 | 11.0 |
| Thread order, differences, deflate (`.rsz`) | 1,210,163 | 7.2 |

Packing took 0.30 s and unpacking 0.03 s. After a round trip every position and colour is the same integer as
before and normals differ by at most 0.02 degrees; the picture drawn from the unpacked file differs from the
original by 0.4 of 255 a channel on average, with 0.45% of lit pixels differing by more than 60 (packets within
a level are now in a different order, which moves the gathering places of Section 3). The original scene file
is 60.8 MB, but that includes full-size textures and the parts cropped away, so it is not a like-for-like figure.

**Pictures looked up per pixel.** One colour a packet blurs a texture to the packet's size (0.4 m in the town).
Each packet from a textured triangle now also carries its place in the picture and how that place changes along
the surface: with $u_i$ the texture coordinate at the centre $c_i$ and $g_i$ its gradient in the triangle's plane,
a pixel at $x$ takes the colour $T(u_i + g_i\cdot(x - c_i))$ from packet $i$, and the sum blends these with the
same weights as before. Packets cut from one triangle give the same answer, so inside a triangle the blend is the
texture itself; across a seam two textures cross-fade over a packet's width. This costs 12 more numbers a packet
(36 against 24 on the GPU) and the textures themselves (122 layers at 512 by 512, about 170 MB with their smaller
copies). GPU time for the town was 5.20 ms without and 5.24 ms with, which is inside the run-to-run spread. Mean
brightness step between neighbouring pixels rose from 28.1 to 33.0 of 255; there is no textured-triangle reference
in the demo yet, so sharpness is otherwise judged by eye (`figures/res-city-flat.png` against Figure 8). The
packet files do not store this yet: a saved model falls back to one colour a packet.

**Soft shadows.** The lamp can be given a size. For each pixel, 12 taps in the light's picture find the mean
distance $d_b$ of whatever blocks the lamp; with the pixel at distance $d$ and lamp radius $r$ the shadow edge is
given width $r\,(d - d_b)/d_b$ (similar triangles), and 20 taps average the shadow test over that width. The
light's picture is the one already drawn for hard shadows, so nothing new is rendered. Measured extra GPU time:
0.02 ms in the final pass (showcase scene at 777 by 949, 0.31 to 0.33 ms; the town at 1280 by 800 the same). Edges
are sharp where a thing touches the ground and widen with distance, by eye; not compared with a ray-traced area
light. `figures/res-city-soft.png`.

**The build on the graphics card (added 2026-12-25).** Everything in the build that sums over a packet's
neighbours now runs as compute passes: the sharpness of each packet, the faces round a corner that cut its disc,
and the phase lock (two rounds for the plain sum and two for the sum that keeps each face to itself, each round
reading all phases from one buffer and writing to another). The CPU only sorts packets into a hashed grid. The
results agree with the CPU build: sharpness to 2 parts in a million, the same cutting faces for every packet, and
locked phases within 0.0005 radians at the 99th centile (worst 0.05) on the cube, figure, knot and showcase.

| Build (neighbour sums) | Packets | CPU | Graphics card |
|---|---|---|---|
| Figure | 11,047 | 417 ms | 24 ms |
| Knot | 15,928 | 1,005 ms | 47 ms |
| Showcase | 37,707 | 3,165 ms | 77 ms |
| Hill Valley (no lock) | 345,451 | 22.3 s | 0.24 s |

Wall-clock times in the page, one run each. Choosing the packets is still on the CPU but now uses plain arrays
(12.7 s to 3.5 s for the same 345,451 packets). Loading the town at that size is now about 11 s after the
download, of which 6 s is reading the scene's meshes and textures; the "32 s" in the table above was measured
before this change, at 168,831 packets.

### 2.9 Gaze-dependent detail (added 2026-12-25)

Three experiments ask whether the tile renderer can spend less away from a gaze point. They are perception-inspired: the scores are
models of acuity and of pooled peripheral statistics, the gaze is a fixed point (the picture centre) or the pointer, and there were no
viewers and no eye tracker. All figures are one run at 1920 by 1080 with an assumed 40 pixels per degree, GPU time from timestamp queries
quantised to 0.1 ms and averaged over 40 frames, on the showcase scene and on Hill Valley with its textures.

**Thinning packets.** A packet is kept only if its index lies inside the prefix its own eccentricity allows; parts are stored in
progressive order, so one stream thins smoothly. With packet spacing allowed to grow 1.8 times, 3.2 times fewer packets are drawn for 1.5
times less time on a still showcase scene (0.98 to 0.66 ms): what remains is per-pixel work. Beyond a ratio of about 1.8 silhouettes go
ragged, because the packets that carry edge cuts are dropped while the rest widen.

**Shading fewer pixels.** Each 16 by 16 tile shades one pixel per block of 1, 2, 4 or 8 pixels (under 2, 5, 10 and over 10 degrees; 4.6%
of all pixels) and fills the rest by copying, by filtering, or by filtering plus noise fixed in world space. The noise strength is a local
albedo contrast computed once per packet when the scene is built, so it needs no full-resolution picture. Alone this cuts the still-scene
time by about 1.2 times: what remains is per-tile packet work.

**Both together.** The two limits are complementary, and together they give 1.7 times on the showcase (1.02 to 0.60 ms) and 2.3 times on
the town (1.39 to 0.62 ms; 2.6 times with the second evaluation round skipped past 2 degrees, 3.1 times at a spacing ratio of 3). With
everything redone each frame the town goes from 2.75 to 2.08 ms. The town's textured triangles take 0.066 ms, so the renderer remains
about 7 to 9 times slower than triangles in the best of these modes.

**What the periphery keeps.** Against the full picture, in statistics pooled over discs half as wide as their eccentricity, on the town:
filtering loses 4.9% of contrast and 32% and 17.5% of gradient energy at 4 and 12 pixels; the packet-derived noise brings these to 3.2%,
21% and 11.8%, and thinning plus noise to 3.2%, 19.5% and 11.6%. A fill that reads the full picture's variance, which no renderer has,
reaches 1.0%, 12.6% and 6.8%. On the showcase, whose surfaces are nearly one colour, the noise changes little. Under a camera orbit of 0.2
degrees a frame the mean change per peripheral pixel is 1.35 times that of full detail on the town and 2 times on the showcase with the
noise on. Copying the shaded pixel scores best on the static model, and equal to full detail on the temporal one by construction, so
neither measure can rank copying against noise.

**Standing.** Nested point subsets by eccentricity (RTGS / MetaSapiens, 2024), variable-rate shading, contrast-preserving foveation
(Patney et al. 2016), statistics-matched peripheries (Walton et al. 2021) and content-driven peripheral noise (Tariq, Tursun and Didyk
2022) are published. What is particular here is small: the noise strength is stored on the primitives and the thinning comes from the
storage order. Whether that is new was not searched. Known defects: stepped silhouettes and shadow edges in the periphery, a visible step
where the block size doubles, grain that moves faster than its own width between 5 and 10 degrees.

### 2.10 A whole building: disc faults, edge cuts, curvature (added 2026-12-26)

Section 2.8 drew a town. This section takes a harder scene, the Sponza atrium (262,267 triangles, thin
banners, arches, cut-out foliage), scores the packet picture pixel by pixel against the triangle picture of
the same scene, and reports what repaired it and what did not. Page: `resonant/sponza.html`. Five fixed
camera positions; GPU time from timestamp queries at 1280 by 800 / 1920 by 1080, medians, one run. The score
compares depth per pixel: *overhang* is packet where the triangle view has none in front, *holes* the reverse,
*agreement* the share of pixels whose depths match. The comparison harness was written by the second agent
and re-run by the orchestrator; the triangle picture is the only reference.

| | First version | Repaired (the page's default) |
|---|---|---|
| Packets | 210,000 | 347,305 |
| Overhang, share of the frame | 25% to 41% | 4% to 7% |
| Holes | 3.8% to 6.3% | 1.4% to 4.6% |
| Agreement with the triangle view | 53% to 70% | 88% to 95% on four views, 81% on banners seen from behind |
| Time, multi-bounce light | 1.77 / 2.56 ms | 2.10 / 2.69 to 2.75 ms |
| Triangles, direct light | 0.13 / 0.20 ms | same |

![Sponza from packets, first version](figures/gal-sponza-before.jpg)
![Sponza from packets, repaired](figures/gal-sponza-fixed.jpg)

*Sponza from packets before and after the repairs, same camera.*

**What repaired it.** (a) Packet size and density follow the local feature size; the first version clamped
every packet to 0.42 to 1.12 times the mean spacing. (b) Edges get clip planes taken from the source
triangles; the first version built none. (c) Each screen tile keeps its packets in depth order and a pixel
stops at the first surface: every score is identical to the unordered path, and packets tested per pixel fall
from 156 to 220 down to 48 to 118. Start-up fell from about 20 s to 4.4 s. Clip lines for splats and
feature-adapted splat size are published (Zwicker et al. 2004; Botsch et al. 2005; cited from abstracts);
nothing in (a) to (c) is claimed as new.

**What is left.** Of the remaining overhang, 31% to 72% is a disc running past an edge onto a different
surface (2.2% to 5.4% of the frame); the rest is an offset on the same surface. Cut-out textures and glass
run behind switches: a build-time distance cap and a three-layer fall-through bring cut-out overhang from
about 1% to 1.8% of the frame to 0.1% to 0.2% at the price of more holes and a doubled resolve pass; glass
by peeling layers from the tile list keeps the order of four panes where weighted blended transparency
(McGuire and Bavoil 2013) does not, at 30 to 50 times the cost of a triangle glass pass.

**Phase against a plain average.** The zero-phase rule of Section 2.1 was compared with a plain weighted
average of the same packets (implicit moving least squares in its simplest form), same packets, same time.
On Sponza the phase gives fewer holes on all five views (1.4% to 4.6% against 2.0% to 5.9%) and lower depth
error (9.3 to 10.8 mm against 10.1 to 12.2 mm); the plain average gives less overhang on all five (for
example 4.74% against 7.06%); agreement is higher for the phase on three views and lower on two. In a CPU
model on smooth shapes (`resonant/curved_packets.mjs`) the two rules agree within a few percent. So the
phase has a measurable effect only where surfaces crease or pass close to each other, and the effect is a
trade, not a win. One scene, one run, our own implementation of the plain average.

**Curved packets.** A packet may also store a symmetric curvature tensor $`B`$, fitted at build time from
neighbouring normals, so that its surface is $`d_n = \tfrac12\, q^{\top} B q`$ and its normal $`n - Bq`$ for
a tangent offset $`q`$. In the tile engine (`resonant/engine.html?curved=1`, half-float path) on three shapes
with exact answers, RMS surface error as a percentage of the shape's size, flat against curved:

| Packets | Sphere | Torus | Bumpy sphere |
|---|---|---|---|
| about 480 | 0.0877 / 0.0232 | 0.186 / 0.186 | 0.117 / 0.123 |
| about 1,930 | 0.0270 / 0.0026 | 0.0493 / 0.0205 | (973 packets) 0.0574 / 0.0227 |
| about 3,860 | | 0.0198 / 0.0048 | 0.0116 / 0.0025 |
| about 15,470 | 0.0025 / 0.00006 | 0.0048 / 0.0003 | 0.0028 / 0.00021 |

Curved packets reach the accuracy of flat ones with about 4 times fewer packets on the torus and bumpy
sphere and 8 times fewer on the sphere, once the shape is resolved; below about 1,000 packets on the torus
there is no gain or a loss. At equal count they cost 10% to 25% more resolve time; at equal accuracy about
1.7 to 2 times less GPU time (bumpy sphere: 3,867 curved packets 0.39 ms against 15,498 flat 0.66 ms). On
the existing scenes, scored against their own coarse source meshes, there is no accuracy gain. On Sponza
curvature raises agreement by 0.04 to 1.25 points, lowers overhang on all five views, adds holes on four and
costs about 0.35 ms. Per-point curvature is prior work (differential points, Kalaiah and Varshney 2001;
algebraic point set surfaces, Guennebaud and Gross 2007; both cited from memory, not re-read).

**A negative result: slice-shaped cuts.** To stop discs overhanging inside corners, an "either cut" pair
(keep what lies inside one cut or the other, with the corner point) was added behind `?wedge=1` and tested on
three notched shapes with exact answers at 60 to 8,000 packets. The picture did not change by a single
pixel. The existing two straight cuts per packet already bring overhang from 5% to 38% of the shape's
pixels down to 0.03% or less on flat plates with no holes, because a cut only decides which disc starts the
per-pixel search and about eight overlapping discs cover each point. What remains on a notched block (0.1%
to 1%) sits at outside corners and crease edges.

![A plate without edge cuts](figures/gal-cross-no-cuts.jpg)
![The same plate with edge cuts](figures/gal-cross-cuts.jpg)

*A plus-shaped plate from 488 packets, without and with edge cuts: overhang 18% and 0.015% of the shape.*

**Tried and not kept.** Occlusion culling from the previous frame (no measurable gain), a rasterised
occlusion pass, 8 by 8 pixel tiles, a compact seed record and a two-pass solve-then-shade resolve all cost
more than they save here. Anisotropic packets cut the count by 32% for 0.7 to 2.1 points less agreement on
four views.

**Where this leaves the method.** With direct light on both sides, packets alone are 9 to 10.6 times slower
than the triangles of the same building in the browser (1.46 against 0.15 ms; an earlier figure of 12 came from a
coarser timer reading) and 5.7 to 8 times slower in native code (Section 2.12). (The 2.10 ms figure includes bounced light that
the triangle figure does not.) Their edges are softer and thin parts go missing. The gains of this section are in
picture quality and in knowing where the remaining error comes from. Section 2.11 compares at equal lighting.
Not done: dense scans, the f32 path for curvature, curvature in the packet files.

### 2.11 The same lighting on both sides (added 2026-12-26)

The comparison above sets packets that redo bounced light every frame against triangles that do not. A second
agent built a triangle renderer with the same lighting on the same page (`resonant/sponza.html?triParity=1`,
`resonant/sponza-tri-parity.js`): a 2,048 by 2,048 sun shadow, three moving lanterns with dual-paraboloid
shadow maps, and bounced light from rays traced through a binned-SAH BVH over all 262,267 triangles (or over a
16,174-triangle stand-in), started from the same 7,340 surface points and read back through the same 32 by 16
by 24 probe grid. It also built a reference: 512 rays and 4 bounces from each surface point, with exact
shadows at every hit (split-half noise 0.005). The orchestrator re-ran both and added one variant. All times
are GPU time at 1280 by 800 / 1080p on the courtyard view, medians of three interleaved rounds of 30 frames;
the timer steps by 0.066 ms. Error is RMS against the reference on a 0 to 1 scale.

| Stack | Total | Bounce step | Error at the surface points (correlation) | Picture error (courtyard / colonnade) |
|---|---:|---:|---:|---:|
| Triangles, direct light only | 0.13 / 0.20 ms | 0 | | |
| Triangles, BVH bounce light as first built (lanterns unshadowed at bounce hits) | 1.38 / 1.57 ms | 0.85 ms | 0.113 (0.945) | 0.104 / 0.061 |
| Triangles, BVH bounce light with lanterns shadowed at bounce hits | 2.10 / 2.29 ms | 1.6 ms | 0.051 (0.984) | 0.030 / 0.015 |
| The same on the 16,174-triangle stand-in | 1.77 / 1.97 ms | 1.25 ms | 0.057 (0.981) | 0.032 / 0.016 |
| Triangles for visibility, packets for bounced light and lantern shadows | 0.79 / 1.18 ms | 0.20 ms | 0.137 (0.886) | 0.082 / 0.039 |
| Packets alone | 2.10 / 2.75 ms | 0.52 ms | 0.137 (0.886) | 0.145 / 0.100 |

Three things follow. Packets alone cost 0.84 to 1.2 times the accurate triangle stack over both views and both
resolutions, not the 9 to 10.6 times of direct light alone, with 5 to 7 times its picture error. Triangles with packet-carried light are the
fastest stack, 1.9 to 3.4 times faster than the accurate triangle stack, at about 2.6 times its picture error
and 2.7 times its error at the surface points. And the bounce step is where packets are cheap: 0.20 ms against
0.85 to 1.6 ms, because a ray crosses 7,340 coarse discs in a grid and not a tree over a quarter of a million
triangles; that coarseness is also why the result is less accurate.

Limits. The triangle bounce light is our own surface-point design with triangle rays, not a published
engine's method, and it runs in a shader: a native engine with hardware ray tracing would trace far faster.
The reference uses one colour per triangle and the same surface points and probe grid as every stack, so it
favours the triangle rows by an unknown amount and is not a per-pixel path-traced picture. Removing the
brightness boost that both bounce shaders apply changes neither side much (0.113 to 0.103; 0.137 to 0.138).
Shadowing lanterns at bounce hits from the shadow maps the triangle stack already renders, which should cost
far less than the rays used here, was not built. One machine, one run by each of two parties. A variant of the
scene with moving parts and holes in the walls (`resonant/sponza-destruct.html`) runs at 1.84 / 2.43 ms for
packets alone and 1.18 / 1.77 ms for the hybrid, but its triangle rows rebuild a tree over all 262,555
triangles each frame although only 288 move, so it is a demonstration and not a comparison.

### 2.12 Further packet experiments (added 2026-12-27)

Pages built by a second AI agent; each page's own benchmark (`?bench=1`) was re-run once by the main session,
which also ran temporary variants where a baseline looked unfair. Times are GPU timestamp queries at 1280 by
800 / 1080p, one run, on a timer that steps by 0.066 ms. None of these is a result against triangles.

| Experiment (page) | Packets | Closest conventional method | Reading |
|---|---|---|---|
| Root-finding on the packets' implicit surface in place of blending discs (`resonant/levelset-packets.html`, 20,327 curved packets on an analytic sculpture) | outline mismatch 0.77% to 0.020%, depth RMS 2.96 to 0.53 mm, at 4.46 / 5.24 ms against 1.44 / 2.62 ms for blended packets | 250,554 triangles: 0.041%, 1.27 mm, 0.07 / 0.13 ms | Fixes most of the outline error of blended packets at 1.6 to 3 times their time; level with triangles on outline and 40 to 130 times slower |
| Curved anisotropic packets (`resonant/curved-aniso.html`) | about 4.5 times fewer packets than flat ones for similar error, at more GPU time than the dense flat set | triangles at equal memory are better on every measure and 12 to 53 times faster | A gain inside the packet method only |
| Sub-pixel geometry, 12 million triangles' worth (`resonant/subpixel-wall.html`) | four-level packet tree, 185,952 drawn: 0.98 / 1.51 ms, RGB RMSE 0.041, frame-to-frame change 0.0168 (reference 0.0202) | triangle levels of detail with 4x MSAA: 0.26 / 0.33 ms, 0.038, 0.0291 | The packet picture is smoother than the reference in motion, not equal to it; triangles are 3.8 to 5.6 times faster and slightly more accurate on the still picture. No temporal antialiasing baseline |
| Up to 113 translucent layers a pixel (`resonant/fuzzy-matter.html`, 72,138 packets) | 1.11 / 1.51 ms, RGB RMSE 0.0101 | the same cards sorted back to front and blended: 0.33 / 0.46 ms, 0.0093 (main session's variant; the sort took 20 to 36 ms on the CPU and is not in that time; no GPU sort was built) | More accurate than weighted blended transparency (0.0245) and 8-layer peeling (0.0232); not than sorted blending |
| One packet buffer through solid, shards, liquid and mist (`resonant/matter-gi.html`, 65,536 particles) | 0.66 / 0.72 ms solid, 1.57 / 2.03 ms liquid | marching cubes rebuilt each frame with the same light: 0.52 to 0.66 ms solid, 0.79 to 0.98 ms liquid, and more accurate on the liquid on every measure but holes | A demonstration that one renderer covers four states |
| Packets in native code (`native/dxr_bench/`, DirectX 12) | 1.2 to 2.0 times the cost of native triangle rasterisation | | The native resolve keeps the nearest hard disc: no blending and no phase rule, and 5% of pixels are more than 10 cm off in depth. It is point splatting, not the method of Section 2 |
| Wave-blended packets in native code (`native/dxr_bench/`, 347,305 packets, direct sun and shadow) | 1.30 / 1.65 ms courtyard, 1.03 / 1.19 ms colonnade | native triangles 0.16 / 0.20 and 0.14 / 0.17 ms: 6.9 to 8.1 times | The method of Section 2: agrees with the browser's packet depth to 1 cm on 99.999% of pixels. Only 9% to 17% less time than in the browser, so the gap to triangles belongs to the method |

Discs written to the frame with a 64-bit atomic minimum overtake hardware triangles above 2.2 million
primitives at 1280 by 800, about four to a pixel (3.4 million when the triangles are not shaded), and not at
1080p (`native/dxr_crossover/`). Neither side has level of detail, and the effect is the known one behind
compute-shader point rendering and software rasterisation of very small triangles.

**A faster native renderer** (`native/wave_fast/`, second agent, rebuilt and re-run by the main session). Storing
packets along a space-filling curve in small records and drawing a depth pass first, so that each tile searches only a
thin band, brings the native renderer from 1.31 to 0.99 ms in the courtyard and from 1.03 to 0.80 ms in the colonnade
at 1280 by 800, with the same scores against the triangle picture to 0.01 points. That is 5.7 to 6.2 times native
triangles with direct light and a sun shadow on both sides, at both resolutions.

**A smaller packet** (`native/packet_format/`). The packet of the Sponza page takes 176 bytes, much of it unused or
derivable. Quantised to 32 bytes (positions to 0.45 mm, normals to 22 bits, uv coordinates inside a shared table of
rectangles) the scene falls from 61.1 to 11.4 MB. Agreement with the triangle picture is unchanged on five views to
0.03 points, 0.05% to 0.18% of pixels differ by more than 10/255 on two views, and the native renderer decodes the
buffer at no measurable cost (1.29 ms in the courtyard with either). At 19 bytes agreement drops by up to 0.6 points.
The triangle mesh quantised in the same way takes 4.65 MB, so packets are not a compact form of a mesh.

## 3. Light gathered by the packets

Direct light and shadows are per pixel. Everything else (sky, bounces, light from glowing objects) is
gathered at a small set of places and spread.

The packet file is in progressive order: its first $`M`$ packets are spread evenly over the model for every
$`M`$. That order is used three times: as level of detail, as the places where light is gathered (the first
1,024), and as the scene the rays see (the first 384, as discs).

**Algorithm.** Every frame, each gathering place $`i`$ with normal $`n_i`$ sends $`N=64`$ fixed rays
$`\omega_1..\omega_N`$, distributed with density proportional to $`\cos`$ of the angle to $`n_i`$, and stores

```math
B_i \;=\; \frac1N\sum_{k=1}^{N} L(i,\omega_k),\qquad
L(i,\omega)=\begin{cases}\text{sky}(\omega) & \text{no disc hit}\\[2pt]
\rho_j\,(E_j + e_j + B_j^{\text{prev}}) & \text{disc } j \text{ hit from the front}\\[2pt]
0 & \text{disc hit from behind}\end{cases}
```

where $`\rho_j`$ is the hit packet's colour, $`E_j`$ its direct light (one shadow lookup), $`e_j`$ its glow and
$`B_j^{\text{prev}}`$ the value gathered there in the previous frame. A second pass gives every packet a
normalised Gaussian mix of nearby places whose normals agree, and the wave sum of Section 2.3 carries that
to the pixel exactly as it carries colour. A diffuse surface then shows colour $`\times\,(\text{direct}+B)`$.

**Proposition 7 (what is estimated).** For rays drawn with density $`\cos\vartheta/\pi`$ over the hemisphere,
$`\mathbb{E}[B_i]=\frac{1}{\pi}\int L\cos\vartheta\,d\omega`$, the irradiance divided by $`\pi`$, so
$`\rho\,B`$ is the reflected radiance of a diffuse surface. Our rays are a fixed spiral set, so $`B_i`$ is a
deterministic quadrature of that integral, not an unbiased estimate; in exchange a still scene gives
bit-identical values every frame (measured: maximum change between two frames 0).

**Proposition 8 (bounces converge geometrically).** Let $`\rho_{\max}<1`$ bound every colour channel of every
packet. With the scene and lights fixed, the values $`B^{(k)}`$ after $`k`$ frames satisfy

```math
\|B^{(k)}-B^{*}\|_\infty \le \rho_{\max}^{\,k}\,\|B^{(0)}-B^{*}\|_\infty
```

for a unique fixed point $`B^*`$.

*Proof.* One frame is $`B\mapsto b+AB`$ with $`A_{ij}=\rho_j\cdot(\text{share of place } i\text{'s rays that hit
disc } j \text{ from the front})`$. Rows of $`A`$ sum to at most $`\rho_{\max}`$, so the map is a contraction in
the maximum norm. ∎

**Measured.** Sky light only, against rays traced on the source mesh (70 packets, 160 rays each; the
reference itself has noise near 0.01):

| Model | Reference mean | Gathered mean | RMS difference | Correlation |
|---|---|---|---|---|
| Torus knot | 0.0664 | 0.0630 | 0.0078 | 0.982 |
| Figure | 0.0819 | 0.0807 | 0.0105 | 0.962 |

Cost at 777×949: rays 0.26 ms, spread 0.22 ms (on the 37,707-packet `show` scene at 1920×1080, replacing the
brute-force `N × K` loop in `SPREAD_FRAG` with an exact `8×8×8` spatial grid over the 1,024 gatherers cut spread
from 0.212 ms to **0.098 ms**, `2.16×` faster, agreeing with brute force to `maxAbs = 0.00024` / `meanAbs = 0.000007`
in `f16` on `c60`). After the sky brightness was doubled, the packets whose light
changed were 94% of the way after one frame and 99.7% after four, as Proposition 8 predicts for light-coloured
surfaces. Layout matters: 1,024 pixels each looping over 64 rays cost 3.4 ms; the same rays as 16 copies of
the picture with 4 rays each cost 0.26 ms.

An earlier version gathered 4 random rays per packet per frame with a running average. It matched the
reference equally well at 0.25 to 0.30 ms but took 48 frames to reach 90% after a change, which the human
author rejected on sight.

![Flat light, gathered light, glowing ball](figures/fig-light.png)

*Figure 3. Left: flat stand-in for indirect light. Middle: gathered light; the shadow fills with sky and the
ball's underside is lit from the slab. Right: the ball given glow 1.5 lights the slab.*

**Limits.** Only the sky term has a reference; bounce and glow are judged by eye. Detail finer than the
spacing of 1,024 places is smoothed away. A small glowing object can fall between the 384 discs. One lamp.
The method is in the family of irradiance caching [Ward et al. 1988] and surfel gathering [Bunnell 2005];
what is specific here is that one file order supplies the cache, the occluders and the level of detail.

### 3.1 A grid of surface elements in place of packets (added 2026-12-27)

The packet-carried bounced light of Section 2.11 scored 0.137 against the path-traced reference where triangle
rays scored 0.051. Its replacement is not made of packets. The building's triangles are sampled once, on the
CPU, into 232,945 small oriented surface elements held in a 128 by 64 by 96 grid with a coarse skip mask (12
bytes an element, 4.3 MB); rays for bounced light step through the grid instead of through a triangle tree, and
the elements are relit every frame. Parts that move or open are handled by cutting holes with a function and
updating a few hundred elements on the GPU. Grids of surface elements for bounced light exist in shipping
engines (said from memory; no search was made), so this is our version of a known design.

Sponza with four holes cut by a function and twelve moving slabs (`resonant/bit-radiance.html?bench=1`, second
agent; re-run once by the main session, which added the two 8-ray tree rows). Triangles are rasterised for
visibility on every row. Error is RMS against 512-ray, 4-bounce path tracing through the triangle tree with the
same holes and slabs, at 7,340 surface points (noise 0.006). Every row blends over frames with weight 0.14.

| Bounced light from | Rays a point | Bounce step, ms | Frame, courtyard, ms | Error (correlation) |
|---|---:|---:|---:|---:|
| Grid of surface elements | 8 | 0.20 | 0.79 / 0.98 | 0.042 (0.990) |
| Triangle rays, 16,174-triangle proxy tree | 8 | 0.39 | 0.98 / 1.25 | 0.046 (0.988) |
| Triangle rays, full tree, lantern shadow maps | 8 | 0.52 to 0.59 | 1.11 / 1.38 | 0.035 (0.993) |
| Triangle rays, full tree, lantern shadow maps | 32 | 0.98 | 1.57 / 1.77 | 0.030 (0.995) |
| Triangle rays, full tree, lantern shadow rays | 32 | 2.10 | 2.69 / 2.95 | 0.022 (0.997) |

At equal rays the grid's bounce step costs 2.0 times less than the proxy tree and 2.7 to 3.0 times less than
the full tree, and the frame 1.25 to 1.6 times less, at an error between the two. On the still building
(`resonant/sponza-gi-v2.html`) the same holds at 32 rays a point: 0.79 / 0.98 ms against 1.11 / 1.38 (proxy
tree) and 1.44 / 1.64 (full tree), error 0.043 against 0.040 and 0.025. After the holes open the grid's error
goes from 0.045 to 0.071 on the next frame and is back to 0.050 after four frames.

Limits. The tree is traced in a shader; "triangle rays" here always means software ray tracing. The moving
geometry is four analytic holes and twelve slabs; the static elements are built once from the mesh, so
arbitrary change is not shown. One scene. The triangle rows are our own.

**Flicker while geometry moves (added 2026-12-27).** With twelve moving slabs the grid first flickered 9.4
times more than the full triangle tree (`?flicker=1`), because a rule discarded the history of points near a changed
brick, so that they showed one frame of 8 rays. The page now always blends, as the triangle rows do: flicker is 1.4 times
that of the tree at 32 rays (0.0028 against 0.0020) and level with it at 8 rays (0.0029), and the error falls from 0.032 to
0.027, level with the full tree. The price is slower settling (`?settle=1`): 13 frames to 90% when a wall opens against 5 for
triangle rays, and 16 against 16 after a lantern jump. With a lantern moving at the page's own speed the error is 0.0186
against 0.0174 for the full tree.

### 3.2 The grid against ray-tracing hardware, in native code (added 2026-12-27)

WebGPU has no hardware ray tracing, so the comparison above cannot say how the grid stands against the method
a current engine would use. The second agent wrote two native programs in C++ and DirectX 12
(`native/dxr_bench/`, `native/dxr_crossover/`; built by `build_and_run.ps1`, needing Visual Studio 2022, the
Windows SDK and the Sponza model). The main session rebuilt both from source and re-ran them; figures are GPU
timestamps on an RTX 5080, which are fine-grained, unlike the browser's.

| Sponza, bounced light | Grid of surface elements | Hardware rays (DXR) |
|---|---|---|
| Still scene, trace time, 58,000 to 233,000 rays a frame | 2.4 to 3.8 times slower | |
| Still scene, 1.87 million rays a frame (main session's variant) | 4.2 to 4.6 times slower | |
| Error against the reference | 3.4 to 5.4 times higher; does not fall with more rays | |
| Memory | 4.3 MB | 15.5 MB for the acceleration structure (36.5 MB with the vertex data a triangle renderer already holds) |
| Cost of any change to the scene | 0.003 to 0.016 ms | at least 0.13 ms (refit) or 0.29 ms (rebuild) for one of 60 chunks |
| Whole step, one chunk changed, 58,000 rays | 0.14 ms | 0.19 ms (refit), 0.35 ms (rebuild) |
| Whole step, one chunk changed, 233,000 rays | 0.25 ms | 0.22 ms (refit), 0.39 ms (rebuild) |
| Whole step, 1.87 million rays, whole scene rebuilt | 1.25 to 1.56 ms | 0.85 to 0.91 ms |

So on a still scene the hardware is faster and more accurate at every ray count tried. The grid is smaller. The rows
with a changed chunk are for holes cut into the building, where the hardware rebuilds or refits its tree. It does not
have to: with the building left fixed and the holes tested per ray, it costs 0.057 ms (0.096 with the top level
rebuilt) against the grid's 0.142 at one hole and 58,000 rays, and stays cheaper for up to 60 holes and up to 1.87
million rays, at about a fifth of the error.

Bending and shattering cannot be tested per ray, so both sides must rebuild: the hardware its tree, the grid its cells
from the moved triangles (`test1_bent_shattered`; the main session added other parts of the building and pieces that fly
three times as far). Best hardware mode against the grid, whole step:

| Geometry | Parts changed of 60 (triangles) | 58,000 rays | 233,000 rays | Error at 233,000 |
|---|---|---:|---:|---:|
| Bent | 1 (346 to 26,051) | 0.16 to 0.21 against 0.20 to 0.27 ms | 0.19 to 0.24 against 0.35 to 0.42 | 0.0035 against 0.017 to 0.021 |
| Bent | 8 (3,967 to 61,460) | 0.19 to 0.22 against 0.32 to 0.34 | 0.22 to 0.26 against 0.46 to 0.49 | 0.004 to 0.008 against 0.019 to 0.037 |
| Bent | all (262,267) | 0.30 against 0.43 to 0.45 | 0.33 against 0.53 to 0.55 | 0.010 against 0.057 |
| Shattered | 1 (346 or 4,371) | 0.18 to 0.28 against 0.23 to 0.34 | 0.22 to 0.34 against 0.38 to 0.49 | 0.0035 against 0.016 to 0.019 |
| Shattered | 1 (26,051) | 0.39 against **0.28** | 0.42 against 0.43 | 0.005 against 0.053 |
| Shattered | 8 (3,967 to 61,460) | 0.22 to 0.42 against 0.34 to 0.46 | 0.27 to 0.47 against 0.48 to 0.61 | 0.004 to 0.006 against 0.024 to 0.053 |
| Shattered | all (262,267) | 0.62 against 0.62 to 0.66 | 0.72 to 0.75 against 0.71 to 0.75 | 0.010 against 0.085 to 0.105 |

The hardware is cheaper or level everywhere except when one dense part shatters and few rays are traced, where the grid
costs 1.4 times less at 6 times the error. Refitting a shattered tree made tracing up to 38 times slower than rebuilding it, so
large shattered parts have to be rebuilt. With one or eight parts changed, only light arriving at untouched places away from the change is scored.

A hybrid uses hardware rays for the first bounce and the grid for the rest (24 moving boxes, 8 wall openings):
0.109 / 0.137 ms at 3.3% / 2.8% error. The handed-off comparison had the hardware row rebuild 30 carved chunks
a frame; with the building left fixed and openings tested per hit, as the suite's own reference does (main
session's variant), hardware rays throughout cost 0.202 / 0.265 ms at 2.7% / 1.8%. The hybrid is therefore
about 1.9 times cheaper at 1.2 to 1.6 times the error. That holds only when the moving parts cannot be
instanced. With the boxes as instances, hardware rays throughout cost 0.114 / 0.177 ms at 2.7% / 1.8% (added to
the suite later and re-run by the main session), so hardware at 8 rays has both a lower time and a lower error
than the hybrid at 32, and the hybrid has no advantage on this scene.

For holes, against a hardware side that rebuilds or refits (the slower way to do it), a sweep of the ray count with one of
60 chunks changed puts the break-even at 0.15 million rays a frame against a
refit, 0.52 million against rebuilding that chunk and 0.97 million against rebuilding everything. The grid is
cheaper below those counts, at about five times the error.

Limits. One scene, one GPU, our own hardware-ray renderer and not an engine's.

### 3.3 Nested grids over a kilometre (added 2026-12-27)

One grid covers one building. `resonant/clipmap-world.html` (second agent) nests four grids of 128 by 48 by 128
cells around the camera, with cells of 0.125, 0.5, 2 and 8 m, and scrolls them as the camera moves, rebuilding
only the slices that enter (1,489 of 49,152 bricks a frame at 60 m/s). The world is 1,024 m square and made of
analytic shapes drawn by sphere tracing: no triangles and no packets. Occupancy takes 384 KB and the radiance
and surface caches bring the grids to 12.4 MB. Re-run once by the main session on a quiet GPU: 3.61 ms a frame
at 1280 by 800 and 6.70 ms at 1080p, of which bounced light is 2.03 ms at the smaller size; over 64 frames of
flight the peak is 4.59 / 8.19 ms.

RGB RMSE against the page's own reference (256 paths a pixel, two bounces, traced against the analytic scene
at 512 by 320; direct light and primary rays are the same code on both sides). Rows marked * were added by the
main session in a temporary copy.

| Grids traced, first version | Courtyard | Valley |
|---|---:|---:|
| All four (the method) | 0.076 | 0.074 |
| Finest three * | 0.057 | 0.047 |
| Second grid alone, 64 m at 0.5 m cells * | 0.073 | 0.074 |
| Third grid alone, 256 m at 2 m cells * | 0.216 | 0.062 |
| Finest alone (handed-off baseline) | 0.123 | 0.080 |
| Coarsest alone (handed-off baseline) | 0.179 | 0.227 |
| No bounced light * | 0.197 | 0.275 |

The bounced light is worth having (0.075 against 0.20 to 0.27 without it). The coarsest grid makes the result
worse as built: three grids beat four on both views. A single middle grid matches four on each view, though not
the same grid on both; those starred single-grid rows read radiance lit with all four grids present and are
favoured. Opening a 4 m hole in a wall raises interior bounced light by 5.3% where the reference rises 9.5%.

**Second version.** The coarse grids were then repaired (how full a cell must be to count, the distance to the
terrain, ray offsets, sky weights), and a baseline was added: four nested grids of light probes with visibility,
8,192 probes in all, traced against the same data with the same number of rays. Error is now 0.044 in the courtyard
and 0.025 in the valley, against 0.060 and 0.029 for the probes. The repair was tuned on those two views, so the
main session scored ten others:

| Ten unseen views | Mean RGB RMSE | Four grids lower on |
|---|---:|---:|
| Four grids, second version | 0.027 | |
| Four grids, first version | 0.040 | 9 of 10 |
| Four nested probe grids, equal rays | 0.036 | 9 of 10 |
| Finest three grids, second version | 0.033 | 7 of 10 |

The lead is in accuracy only: the probe grids' bounced light costs 0.33 ms against 2.03 ms, and their whole frame
1.91 / 3.20 ms against 3.61 / 6.70. Opening the wall now raises interior light by 11.9% where the reference rises
9.5%.

Limits. The probe grid is the second agent's own implementation, traced against our data. Nothing else from
outside is compared: no triangle scene, screen-space method or hardware rays. Camera-centred nested grids with wrap-around addressing are established (clipmaps for textures
and terrain, cascaded voxel lighting and distance-field cascades in games; from memory, not searched).

Later the same day the bounced light was traced once per block of 4 by 4 pixels, blended over frames and spread
back along edges. Over twelve views the error is 0.0343 (0.0347 when every pixel traces, 0.0406 for nested probe
grids) and the frame takes 2.22 ms in the courtyard and 2.41 ms in the valley at 1280 by 800, against 4.58 and 5.08
before and 2.10 and 2.23 for the probe grids. The probe grids do not blend over frames. Tracing fewer pixels this
way is established practice.

**Measured again, 2026-12-28.** The same change fixed faint sun shadows cast by the bounding boxes of distant
buildings, in the picture and in the reference, so the scores in the two tables above belong to an older picture.
Medians of three runs on the current page: over the ten unseen views 0.0339 with light per block, 0.0342 per pixel,
0.0394 for the probe grids, 0.0401 for the finest three grids (per pixel) and 0.230 without bounced light. The
per-block light has the lower error than the probe grids on 8 of 10; four grids beat three on 6 of 10 and are level
with them on the two tuned views. In flight at 60 m/s a frame takes 1.70 / 3.03 ms at 1280 by 800 / 1080p against
1.65 / 2.86 for the probe grids, scrolling included. After a wall opens the first frame is within 2% of the settled
error, because the old light is thrown away; light that changes without such a signal was not tested. Dark patches at
the feet of piers were stronger than in the reference.

**Dark corners repaired, 2026-12-28.** At the feet of the courtyard piers 17% to 45% of the rays started inside a voxel
already marked solid and stopped at once, often on a cell stored as black. Such rays may now walk up to three voxels
to get out (finest grid only), and the blend into the next grid is narrower, because it put floors and ceilings on
cells four times larger. Medians of three new runs replace the figures above: ten views 0.0333 per block, 0.0335 per
pixel, 0.0394 for the probe grids and 0.0396 for the finest three grids; courtyard view 0.036 (was 0.044), where the
narrower blend also helps the probe grids (0.061 to 0.044). In flight 1.70 / 3.05 ms against 1.64 / 2.85 for the
probe grids; on still views 9% to 12% more than them. One of the ten views was looked at during the repair; without
it the means are 0.0305 against 0.0355, lower on 7 of 9. Bounced light indoors was still too warm: some cells counted as
sunlit although they lie in shadow.

**Indoor light repaired and the reference corrected, 2026-12-28.** The figures above were all scored against a
faulty reference. It stopped after two bounces, which made rooms too dark; rays that ran out of steps counted as sky;
and the sun shadow, in the picture and the reference alike, had an edge about 7 degrees wide and one-sided, where the sun's
is about half a degree. In the grid, a cell that holds two surfaces (a roof and the ceiling under it) gave the sunlit side's light
to the shaded one, cells gathered light along the same five directions everywhere, and one bounce pass was too few.
Each side of a cell that is open to air is now lit on its own, the directions differ from cell to cell, and a rebuild runs
six bounce passes. Medians of three runs, all methods against the corrected reference:

| RGB RMSE | Ten views | All twelve | Eight views chosen afterwards |
|---|---:|---:|---:|
| Four grids, light per 4 by 4 pixels | 0.0214 | 0.0220 | 0.0262 |
| Four grids, light per pixel | 0.0219 | 0.0224 | 0.0270 |
| Four nested probe grids | 0.0294 | 0.0299 | 0.0428 |
| Finest three grids, light per pixel | 0.0339 | 0.0332 | not run |
| No bounced light | 0.2414 | 0.2449 | not run |

The per-block light is closer than the probe grids on all ten views and all eight later ones, by under 5% on some; the probe
grids read the same cells and gained as well. A frame in flight takes 1.73 / 3.08 ms at 1280 by 800 / 1080p against 1.67 / 2.86
for the probe grids; still views included, that is 4% to 12% more. When a wall opens the cells keep their stored light while
they are relit: error 0.039 in the first frame, 0.037 after 32. Interior bounced light rises 14.5% where the reference
rises 18.6%. Still wrong: ceilings, inner corners and places far from an opening are up to about 20% too dark.

### 3.4 Other grids: a fluid surface, clouds, caustics (added 2026-12-27)

Three more pages by the second agent use grids and no packets. Each was re-run once by the main session.

**Fluid surface** (`resonant/levelset-fast.html`). 65,536 simulated particles are splatted to a 128 by 64 by
128 density grid in a box fitted to the fluid each frame (34 mm cells), and the surface is found by ray
marching.

| | ms | Holes | Depth RMS | Normals | PSNR |
|---|---:|---:|---:|---:|---:|
| Ray-marched density grid | 1.51 / 1.57 | 0.06% | 32 mm | 1.1 deg | 41.0 dB |
| Marching cubes, 96 by 64 by 96 | 0.98 / 1.11 | 2.1% | 149 mm | 10.6 deg | 28.5 dB |
| Marching cubes, 128 by 64 by 128 (main session's variant) | 1.11 / 1.25 | 1.6% | 191 mm | 8.6 deg | 28.4 dB |

About 1.3 to 1.5 times the cost of marching cubes for far lower error against the exact field. The fluid is a
live simulation, so depth RMS moves by tens of millimetres between runs; marching cubes at 34 mm cells in a
fitted box could not be tested. Ray-marched and screen-space fluid surfaces are a known family (from memory).

**Clouds, smoke and fire** (`resonant/bit-clouds.html`, `resonant/bit-clouds-game.html`). Light scattered many
times is gathered by cones through a pyramid of stored radiance. On three scenes, RGB RMSE against a converged
path-traced reference, scored at 320 by 200 on one volume:

| Method | RGB RMSE | ms at 1280 by 800 | ms at 1080p |
|---|---:|---:|---:|
| Cones through a radiance pyramid | 0.033 to 0.052 | 1.57 to 1.77 | 2.36 to 2.75 |
| Multi-octave Beer-powder march, as built here | 0.055 to 0.096 | 1.18 to 1.57 | 2.03 to 2.69 |
| Froxel grid, 160 by 90 by 64, as built here | 0.052 to 0.088 | 0.92 to 1.05 | 1.57 to 1.84 |
| Single scattering | 0.197 to 0.220 | | |

The cone method has 1.6 to 2.0 times lower error than the two game-style methods, at up to 1.3 times the cost
of one and 1.5 to 1.7 times the cost of the other; under a moving camera its error changes least, by a small
margin (0.016 to 0.026 against 0.018 to 0.030). Both baselines are the second agent's own implementations with
its own settings, not an engine's. The main session added two tests. On six unseen views (other camera
directions, times and suns) the cone method scores 0.031 to 0.046, 1.2 to 2.6 times lower than the better of the
two. Against a Beer-powder march whose gains are fitted by least squares to the very picture it is scored on, it
is still 1.5 to 1.8 times lower.

**Caustics** (`resonant/bit-caustics.html`). Six analytic lenses over a height-field water surface, 262,144
photons a frame: 1.18 / 1.84 ms. This is photon mapping with analytic shapes. Its triangle row ray-traces
primary visibility, which a triangle renderer would rasterise, and no rasterised caustic map is among the
rows, so there is no fair baseline; the multiples against path tracing compare with a method known to fail on
caustics. A demonstration only.

`resonant/living-world.html` runs these together with jointed support-map figures, 32,768 fluid particles and
13,863 translucent packets at 1.90 / 2.75 ms. A triangle renderer for the same simulation (`?triParity=1`) uses rasterised first visibility,
marching cubes, GPU-sorted blending, a probe grid, screen-space reflections and refraction and a rasterised
caustic map. Against a path-traced reference over five views it takes 0.92 / 1.38 ms at RGB RMSE 0.104, ours has
0.101, and the reference's own noise is 0.037. In a later run, at another moment of the simulation, the errors were 0.103 and
0.106, so neither side is ahead on error. Triangles therefore draw this scene in about half the time at
the same error; ours changes less from frame to frame (0.0067 against 0.0086 on 8 by 8 blocks) and uses 82
against 95 MB. The reference uses our shape definitions, which favours our side. The page also scores single effects;
its isolated reflection score is not used here, because both renderers read light caches that the reference
does not have in that mode; this has since been repaired (ours 0.065, triangles 0.078).

*Which of our parts help a triangle renderer.* `?swapStudy=1` replaces the triangle renderer's parts by ours one at a time. Our bounced light
(+0.20 to 0.26 ms, higher error) and translucent packets (+0.26 to 0.39 ms, no gain) do not earn their time. Screen-space reflections backed by
our cones where the screen has no answer lower the error by 3% to 7% for 0.07 to 0.13 ms under every reference tried. Adding our water and
caustics as well gives 0.088 against 0.099 at 1.12 against 1.05 ms, and keeps its lead on five views it was not chosen on (0.083 against 0.094). But
the reference reads the water through our own interpolation and computes caustics with our own simplified equations. When it reads the
water as the mesh does, our water is worse than marching cubes (0.098 against 0.097); when its caustics come from the actual water surface, our
caustics are no better either (0.095 against 0.094). Those references lean towards the mesh, so the gains of our water and caustics are not shown either way.

*Noise between frames.* The page as measured above changed strongly from frame to frame. Four causes were found by switching parts off: the
water simulation never came to rest (its pressure forces did not balance, and neighbours in crowded cells were dropped in random order);
bounced light was re-sampled with little memory; caustic photons landed in single texels; and edges had no anti-aliasing. The page now uses a
balanced water step, longer light memory, a wider caustic filter with memory, and temporal anti-aliasing, all established techniques, behind one switch.
Mean second difference of each pixel over time, which scores jitter: 0.062 to 0.025 on the overview and 0.087 to 0.042 among the figures,
part of it from calmer water. With the scene frozen, noise on 8 by 8 blocks falls from 0.0040 to 0.0010. The price is 0.26 ms (2.23 / 3.34 ms
a frame) and some lag: in motion the error against a clean picture of the same moment rises from 0.017 to 0.022 on the overview and 0.014 to 0.022 among the figures.
In a second pass the smoothing follows the water's flow and the crystals' exact motion, weighs samples by sub-pixel position and trusts the new
frame more where the old picture disagrees. This removes 70% to 80% of the lag it had added (added error 0.0046 to 0.0015 on the overview,
0.0049 to 0.0011 among the figures) at no measurable cost. Following the water's particles does little by itself, because waves and refraction do
not travel with the water. The same pass fixed a fault in the scene: the figures' stride rate grew with the clock, and after five minutes the
jitter of the shown picture was 0.064; it is now 0.035, against 0.031 at the start.
The comparison with triangles above was made before these changes, near the start of the clock and with the smoothing off.

### 3.5 Against a game engine's own bounced light (added 2026-12-27)

Every baseline above is our own code. As a first outside one, the same Sponza file was loaded in Godot 4.8 with the same
camera, sun, three moving shadowed lanterns and twelve moving slabs, plain diffuse materials, and the frame timed with the
engine's own GPU timer (`native/godot_baseline/`; Vulkan, RTX 5080, median of 120 frames, two runs within 3.2%).

| Courtyard, lights and slabs moving, 1280 by 800 / 1080p | Frame, ms | Added by the bounced light, ms |
|---|---:|---:|
| Godot, no bounced light | 0.53 / 0.75 | |
| Godot, SDFGI (cascaded distance fields), default settings | 0.92 / 1.14 | 0.39 / 0.39 |
| Godot, VoxelGI, 128 cells | 0.73 / 1.02 | 0.20 / 0.27 |
| Godot, VoxelGI, lighting at half size | 0.61 / 0.87 | 0.08 / 0.12 |
| Ours, browser: triangles with the grid light of Section 3.1, 8 rays | 0.79 / 0.98 | 0.20 |
| Ours, native: the grid's whole bounce step (Section 3.2) | | 0.13 |

The grid light costs about what Godot's voxel method costs and about half what its cascaded method costs; whole frames
are level. No speed advantage is shown. What differs is the cost of change: re-baking VoxelGI, which a change to fixed
geometry needs, took 1.4 to 1.5 s at 128 cells, against 0.003 to 0.016 ms for the grid; and by Godot's documentation
moving objects do not block or bounce light in either of its methods (not measured here).

Limits. Accuracy is not compared: Godot has no path tracer and its shading and exposure differ from ours. Godot runs
natively and our frame figures come from the browser; its frame includes work ours does not. Default quality settings,
one scene, one GPU.

### 3.6 Flow through shapes without a grid (added 2026-12-27)

`flow/index.html` runs water with dye or air with smoke through a Tesla valve, a channel whose side loops hold a stream
back in one direction only. The fluid is particles (smoothed particle hydrodynamics in the transport-velocity form of
Adami, Hu and Adams, 2013), neighbours are found through a hash with no stored cells and no outer box, and every wall is
the hull of two circles, given by its support function. In a plain channel the pressure drop is within 0.3% of the exact
value with 32 particles across, in a square pipe within 1.5% with 20.

Ratio of the pressure needed the hard way to the easy way at the same flow, one run each:

| Reynolds number, by channel width | 50 | 150 | 300 | 600 |
|---|---:|---:|---:|---:|
| Channel 2.1 times as deep as wide, 14 particles across | 1.10 | 1.59 | 2.12 | 2.29 |
| Flat flow, 32 particles across (nearest speeds) | 1.08 | 1.75 at 100, 3.41 at 200 | 3.91 | 4.54 at 500 |

Nguyen, Abouezzi and Ristroph (2021) measured close to 1 up to about 100, a switch between 100 and 300, and about 2 from
300 to 1,500 on Tesla's channel plan with the same proportions of depth to width. Our plan differs and repeats without
ends, so this is agreement in trend and size, not a reproduction. With 18 particles across instead of 14 the ratio at 300 is 2.23. The flat flow overstates the effect about twice.
Neither the particle method nor the valve is new.

### 3.7 Pouring water (added 2026-12-28)

`flow/pour.html` empties equal tanks through two upright valves, one with the easy way down. The water has a free surface
and surface tension; the method is established weakly compressible particle hydrodynamics, with walls from support
functions and no grid. Against known answers at 24 particles across the channel: pressure in still water within 3.7% of the
depth, standing waves within 1.5% in period, drops of two sizes within 4% (one of them sets the strength of the tension).
Half of the water is through after 11.7 to 12.0 time units the easy way and 18.3 to 20.9 the hard way, a ratio of 1.57 to
1.74 over four resolutions, one run each. No experiment was found or searched for to compare this with. The flow is flat,
there is no air, and the liquid stands for one about 7 times as thick as water in an 8 mm channel. Tables and limits are in
`flow/POUR.md`.

### 3.8 The drop-in kit: light grid and smoke in one frame (added 2026-12-28)

`resonant/bit-kit/` packs the light grid of Section 3.1 and the cone lighting of Section 3.4 as two modules that light each
other: smoke shades surfaces, and lit walls, sky and fires light the smoke. A path tracer that follows the scene's triangles and
the same smoke, with no grid and no cones (`reference.js`), scores them in one courtyard at one instant, 320 by 200.
"Brightness" is the ratio of totals, "error" the relative RMS.

| Bounced light on surfaces, no smoke | From above: brightness / error | Inside the vaulted walk |
|---|---:|---:|
| Before | 0.70 / 0.41 | 0.52 / 0.56 |
| After four faults were repaired | 0.97 / 0.12 | 0.97 / 0.14 |

The faults were in the bookkeeping: sample points buried in walls, surface pieces that ignored how much of their cell they
cover, coarse sun shadows, and moving boxes that read light from the wrong place. Clouds seen from above have 0.95 of the right
brightness and mist 1.00; seen from inside the walk, mist is 32% too bright, and smoke just above flames up to twice too bright.
The torch scene takes 1.88 ms a frame at 1280 by 800.

### 3.9 A small scene, where probes win (added 2026-12-28)

`resonant/rc3d-bitfield.html` lights a 24 m courtyard in three ways that trace through the same 96 KB of occupancy bits. PSNR
in dB against a 20-bounce reference, one run; the denser probe grid and that reference are the main session's control rows,
made in a temporary copy.

| | Light grid | Radiance cascades | Probes, 65,536 rays | Probes, 221,184 rays |
|---|---:|---:|---:|---:|
| Courtyard | 26.7 | 28.9 | 22.7 | **30.0** |
| Colonnade | 25.5 | 27.6 | 24.8 | **29.6** |
| Breach | 27.8 | 29.1 | 22.8 | **31.4** |
| Alcove | 19.9 | 28.0 | 31.3 | **32.3** |
| Frames to 90% after a wall opens / a lantern jumps | 16 / over 24 | **2 / 4** | over 24 | over 24 |
| ms, 1280 by 800 / 1080p | 1.98 / 2.72 | 1.39 / 2.23 | **1.01 / 1.75** | 1.35 / 2.10 |

The light grid's lead over probes in Section 3.3 belongs to the open world. Here a denser probe grid is more accurate on every
view and faster. Radiance cascades, an established method, are not the most accurate either, but settle in 2 to 4 frames with almost
no noise. Denser probes were not tried in the kilometre world.

The page was improved after this table was made (full strength for each bounce, a better choice of probes near walls, a parapet moved
by 4 cm). Scored against its own 4-bounce reference it now gives 29.4, 27.0, 29.2 and 29.1 dB for the cascades and 28.3, 28.5, 30.3
and 30.4 dB for the denser probes, in 1.32 / 2.10 against 1.27 / 1.88 ms: the denser probes lead on three views of four. The
two sets of figures cannot be compared with each other. A thin dashed line along the cornice, absent from the reference, remains.

### 3.10 Smoke that travels, and translucent solids (added 2026-12-28)

Two follow-ups to Section 3.4 by the second agent, each re-run once; all baselines are our own.

*Smoke without a fixed block* (`resonant/moving-smoke-grids.html`, `resonant/sparse-brick-smoke.html`; 32,768 particles). Three
small boxes that follow the plumes have 24% to 39% lower error than one fixed grid over the scene. One pool of small bricks, found by
a hash and present only where there is smoke, has 1.5 to 1.7 times lower error again than such boxes at their best size (RMSE 0.020 to
0.025 on three views) and 1.7 to 2.4 times lower than two nested grids around the camera. With both drawn at half size and sharpened
along edges it takes 1.04 to 1.2 times the boxes' time (2.0 ms at 1280 by 800). Sparse grids for smoke are established.

*Wax, jade, leaves and cloudy water* (`resonant/unified-sss-media.html`) share one volume and one radiance pyramid with mist and a torch.

| PSNR in dB, 512 paths and up to 96 bounces | One volume | Screen-space blur | The same with light through thin parts | Single scattering |
|---|---:|---:|---:|---:|
| Overview | **25.6** | 14.5 | 15.9 | 14.9 |
| Statue against the light | **25.8** | 11.3 | 16.8 | 13.2 |
| Leaves and water | **26.0** | 17.7 | 18.8 | 17.3 |
| Torch out of view | **27.4** | 9.7 | 17.3 | 14.3 |
| ms, 1280 by 800 / 1080p | 3.64 / 5.51 | **0.89 / 1.77** | not timed | 2.49 / 3.94 |

Against the stronger blur, to which the main session added light through thin parts, that is 2.3 to 3.2 times lower error for 2.6
to 2.9 times the time. Edges finer than the 12 cm cells go soft. One scene, one lighting setup, no score in motion.
Drawn at half size and sharpened along edges, a later version takes 2.82 / 3.47 ms and loses at most 0.15 dB against the full-size
draw (26.2, 26.5, 27.1 and 27.4 dB against 1,024 paths and 12 bounces); the blur with thin parts takes 0.98 / 1.90 ms.
`resonant/sparse-unified-world.html` puts simulated fire and fog in the same pool of bricks as these solids at 2.16 / 3.34 ms; it has
no reference and no baseline.

### 3.11 A finished scene (added 2026-12-28)

These parts were put to work in a jungle river at dusk, built to look like a set of concept drawings rather than to win a test
(folder `game/`). Its rocks, trees and ruins were shaped with the generator Hunyuan3D 2 from drawings. Solid things are
triangles, about 1,500 to a model, blended into each other with Babylon.js. The light grid carries skylight, moonlight and the light
of fires and mushrooms (24,110 surface points, 8 rays each, every second frame). The kit's cones light simulated mist, smoke and
flames. Waterfalls are particles that run over rocks given by support functions. Bushes and tree crowns are soft distance shapes
in place of triangles. No wave packets are used: for solid surfaces they are still several times slower than triangles.

A frame takes 10.8 ms of GPU time from the opening view and 4.3 to 11.6 ms over nine places (1376 by 768, RTX 5080, one session).
Switching parts off in the opening view shows what they cost: falling water 3.0 ms, soft foliage 2.4 ms, mist and flames 1.3 ms.
Accuracy was not measured. The scene shows that the parts run together in one frame, and nothing more than that.

## 4. Support maps

### 4.1 Definition and standard facts

A convex body $`K`$ has support function $`h(n)=\max_{x\in K} n\cdot x`$ and support point $`x(n)`$ attaining
it. We store $`x(n)`$ over the sphere of directions as a 128×128 image, one per convex part.

Per direction, so per texel: $`x_{A\oplus B}=x_A+x_B`$ (Minkowski sum); $`(1-s)x_A+s\,x_B`$ is the support
point of the convex body $`(1-s)A\oplus sB`$; the hull of $`A\cup B`$ takes whichever of $`x_A,x_B`$ has the
larger $`n\cdot x`$; a linear map $`M`$ gives $`M\,x(M^{\mathsf T}n)`$. These are classical.

**Proposition 9 (ray entry).** For a ray $`o+td`$, let $`F(n)=n\cdot(x(n)-o)/(n\cdot d)`$. The ray meets $`K`$
if and only if $`\sup_{n\cdot d<0}F(n)\le\inf_{n\cdot d>0}F(n)`$, and then it enters at
$`t_{\text{in}}=\sup_{n\cdot d<0}F(n)`$. The maximising $`n`$ is the surface normal there.

*Proof.* $`K=\bigcap_n\{x:n\cdot x\le h(n)\}`$. The point $`o+td`$ satisfies the constraint for $`n`$ iff
$`t\,(n\cdot d)\le h(n)-n\cdot o`$, which is $`t\ge F(n)`$ when $`n\cdot d<0`$ and $`t\le F(n)`$ when
$`n\cdot d>0`$. ∎

**Proposition 10 (depth is a Legendre transform).** Fix a direction $`d`$ and unit vectors $`e_1,e_2`$ square
to it and to each other. For parallel rays $`o=a e_1+b e_2`$ along $`d`$, define
$`\tilde h(u,v)=h(-d+u e_1+v e_2)`$. Then $`\tilde h`$ is convex and the entry depth is its convex conjugate:

```math
t_{\text{in}}(a,b)=\sup_{u,v}\big[\,a u+b v-\tilde h(u,v)\,\big]=\tilde h^{*}(a,b).
```

*Proof.* $`h`$ is convex and positively homogeneous, so the directions with $`n\cdot d<0`$ can be written
$`n=-d+ue_1+ve_2`$ without loss, and $`\tilde h`$ is $`h`$ composed with an affine map. Then $`n\cdot d=-1`$ and
$`F(n)=n\cdot o-h(n)=au+bv-\tilde h(u,v)`$. Apply Proposition 9. ∎

We checked this numerically on an ellipsoid (worst difference $`3.6\times10^{-6}`$, the step of the
brute-force search). We did not find the statement in our searches, but it follows in two lines from
classical convex duality and may well be known. In practice it means drawing a small proxy of the part
already computes a first bound on the depth: with 42 directions that bound is off by up to 7% of the
radius on a ball, so it starts the search and does not replace it.

**The transform as a drawing method (added 2026-12-27).** The supremum is attained where
$`\nabla\tilde h(u,v)=(a,b)`$, and the gradient of a support function is the support point, which is what each
texel of the map stores. The transform can therefore be evaluated for a whole image by projecting every
texel's point to the screen and filling between neighbours, that is, by drawing the map's own grid as a mesh.
On three shapes with exact answers this is as accurate as the per-pixel search at the same map size or more so
(RMS at 128 by 128: ellipsoid 0.011% against 0.015%, cylinder 0.003% against 0.062%). At 1280 by 800
without shadows it is 2.8 to 7 times faster on scenes of up to 17 parts (car 0.026 against 0.072 ms), level on
100 shapes, and 2.3 times slower when those are small on screen; a 64 by 64 grid is faster on every scene tried, at three times the
error on the ellipsoid. This closes a question we had left open, and in favour of triangles: the fast transform of a support
map is a triangle mesh whose vertices are the map. It keeps the blending of shapes with nothing rebuilt. The search below
remains for soft shadows, reflections, cut-outs and single rays. The duality is classical; we have not searched for this use of it.

### 4.2 Drawing and colliding

Each part is drawn through a 42-plane proxy after a depth pre-pass. Per pixel a 2D outline test proves a
miss or finds a triangle of support points that the ray passes through; portal refinement in the manner of
Minkowski Portal Refinement [Snethen 2008] moves it out to the surface. The portal gives a distance at or
just inside the surface and the touching plane one at or just outside, so each pixel carries a bracket on
its own error.

Collision uses the same images: $`A\cap B\neq\emptyset`$ iff the origin lies in $`A\ominus B`$, whose support
function is $`h_A(n)+h_B(-n)`$; GJK [Gilbert et al. 1988] and EPA run on the images, on the CPU in the live
demo and in a compute shader in a first test.

![Car, morph, 100 shapes, torus in 16 parts](figures/fig-support.png)

*Figure 4. Support maps. Car of 19 convex parts; a blend between two shapes; 100 shapes; a torus split into
16 convex parts by a simple axis-aligned splitter.*

### 4.3 Measurements

All figures in this section were measured by side AI agents. The orchestrating session checked that the
demos run and re-ran one earlier set of numbers, not these.

Accuracy against exact intersection, about 100,000 rays a shape: surface RMS error 0.002% (box), 0.015%
(ellipsoid), 0.062% (cylinder) of a shape about 1 unit in radius; median normal error 0.02° to 0.42°.

GPU time at 1280×800, no shadows, against meshes of 5,120 triangles a shape sampled from the same maps:

| Scene | First version | Now | Triangles | Ratio now |
|---|---|---|---|---|
| Car | 0.334 ms | 0.085 ms | 0.013 ms | 6.5 |
| Morph | 0.138 | 0.085 | 0.010 | 8.5 |
| 100 shapes | 1.321 | 0.161 | 0.023 | 7 |
| Torus, 16 parts | 0.324 | 0.088 | 0.010 | 9 |

Triangle times are at the timer's resolution, so the ratios are rough.

Drawn surface against collider, 2,990 random pairs: the separation reported by the collider and the gap
between the drawn surfaces differ by 0.00012 units at the median, 0.005 at the 99th percentile, 0.063 at
worst. Replacing the collider by a stand-in and placing bodies at "just touching":

| Collider | Median / 95th drawn gap or overlap | Visibly wrong (over 0.01) |
|---|---|---|
| Box | 0.19 / 0.55 | 96% |
| 42-vertex hull | 0.006 / 0.027 | 36% |
| 162-vertex hull | 0.0011 / 0.0065 | 1.8% |
| 642-vertex hull | 0.0003 / 0.0018 | 0% |

GPU narrow phase (split into lightweight GJK pass + indirect-dispatched EPA pass on overlapping pairs only,
eliminating the 4.3 KB per-thread EPA private stack on non-overlapping pairs): 4,096 pairs in **2.03–2.05 ms** GPU
(`2,001–2,016 pairs/ms`, 2.8–4.3 ms round trip) against 57.7–67.8 ms on the CPU (`28–33×` raw speedup); 16,384
pairs in **2.25–2.29 ms** GPU (`7,142–7,269 pairs/ms`, 5.1–6.3 ms round trip) against 228–236 ms on the CPU
(`100–105×` raw speedup; base 2.818 ms GPU), with 0 touching disagreements and 0 EPA failures. Below a few hundred
pairs the CPU remains faster because of readback latency.

In `wild/collide.html` (36 rigid and morphing bodies, 1280×800), moving from the full-screen per-pixel loop to
the 42-plane proxy renderer with hardware-filtered `rgba32float` texture arrays, a separate hard-shadow path,
two-sided soft shadows, specialized shadowless proxy pipelines, and light-space `32×32` tile shadow binning cut
GPU render time from 0.472 / 0.714 / 0.859 ms (base) to **0.081 ms** (no shadows, `5.8×`), **0.288 ms** (hard
shadows, `2.5×`, vs `0.422 ms` untiled), and **0.446 ms** (two-sided soft shadows, lamp size 0.06, `1.9×`, vs
`0.635 ms` untiled; `0` pixel difference vs untiled).
Drawn vs collider separation over 2,990 random pairs agrees to **0.00017** units at the median, **0.00209** at
the 95th percentile, **0.00586** at the 99th, and **0.0629** worst (`0` EPA failures, after guarding degenerate
silhouette portals in `refine()`).

**Full GPU-resident rigid-body physics, 3D spatial grid broad phase, and GPU shadow tile binning (`wild/gpu-physics.js`, `wild/collide.html`).** To eliminate the CPU–GPU
readback bottleneck that kept the earlier narrow-phase shader slower than the CPU below a few hundred pairs, we
moved the entire rigid-body simulation loop onto the GPU (`csPrep` → `16×16×16` exact 3D uniform spatial grid broad
phase `csGridCount`/`csGridScan`/`csGridFill`/`csGridBroad` with 5 arena walls → `csPrepInd` → `csPhysGjk` →
`csPhysEpa` via indirect dispatch → 6 iterations of fixed-point `i32` atomic relaxed-Jacobi
`csSolveContacts`/`csSolveApply` → `csIntegrate`), plus a 100% GPU-resident `32×32` light-space shadow tile binner
(`csShBounds` → `csShCount` → `csShScan` → `csShFill` → `copyBufferToBuffer` into `ubo`, `0.028–0.046 ms`, verified
**0 pixel difference** out of 1,024,000 pixels vs untiled hard and soft shadows), reading and writing the
renderer's shared `parts` (`pbo`) storage buffer directly with **zero CPU readback per frame** (morphing shapes
update their support weights live on GPU inside static conservative 42-plane bounding proxies). Measured alone on
RTX 5080 at `1280×800` after 90 warm-up frames (2 substeps/frame, `0` NaN and `0` out-of-bounds across all runs;
exact pair/EPA/contact count parity verified against $O(N^2)$ brute-force broad phase across 256–1,024 bodies):

| Bodies | GPU physics (2 substeps, 3D grid) | GPU sh bin | Render (no sh) | Render (hard, GPU tiled) | Render (soft 0.06, GPU tiled) | Combined GPU (phys + bin + soft) | Active pairs / EPA / contacts |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 36 | **0.846 ms** | 0.046 ms | 0.087 ms | 0.256 ms (was 0.355) | 0.426 ms (was 0.525) | **1.512 ms** | 68 / 38 / 187 |
| 128 | **1.903 ms** | 0.044 ms | 0.233 ms | 0.961 ms (was 1.741) | 1.714 ms (was 2.475) | **4.064 ms** | 787 / 416 / 917 |
| 256 | **2.463 ms** | 0.041 ms | 0.430 ms | **2.441 ms** (2.21× vs 5.406) | **4.906 ms** (1.54× vs 7.539) | **7.443 ms** (was 10.242) | 2,958 / 1,553 / 2,571 |
| 512 | **2.759 ms** | 0.033 ms | 0.520 ms | 3.124 ms | 6.356 ms | **9.330 ms** | 6,031 / 3,109 / 4,877 |
| 1,024 | **2.968 ms** (vs 3.102 brute) | 0.028 ms | 0.672 ms | 4.350 ms | 9.288 ms | **12.250 ms** | 13,861 / 7,215 / 10,182 |

At 256 bodies, GPU-side `32×32` shadow tile binning cut hard shadows by `2.21×` (`5.406 → 2.441 ms`), soft shadows
by `1.54×` (`7.539 → 4.906 ms`), and combined simulation + soft-shadow rendering from `10.242` to `7.443 ms`
(`134 FPS`). Switching `wild/collide.html` to a **2-pass deferred support-map renderer** (Pass 1 writes `rgba32float`
world position + `pi` and `rgba16float` normal with zero shadows, eliminating 3–6× `@builtin(frag_depth)` overdraw
on `sunlight()`; Pass 2 runs one fullscreen shadow + lighting pass using 8-iter `portalAhead()`, world-space
sphere-cone pre-cull, and conservative 16-bit light-depth Z-rejection packed into `64×64` circle-culled GPU shadow
tiles—verified bit-for-bit identical PNG against untiled brute-force soft shadows on 256 bodies), grouping the 1,024
bodies into 12 instanced proxy draws, and reading support maps via hardware `textureSampleLevel` + coalesced
`gridPosR` in GPU physics cuts **1,024 live-morphing bodies** (`13,767` pairs, `7,017` EPA jobs, `9,981` contacts)
further to **`2.663 ms` physics**, **`0.799 ms` hard shadows**, **`0.942 ms` soft shadows (`8.06×` faster than
Pass 5's `7.593 ms`)**, and **`3.807 ms` combined (`262 FPS`, `2.86×` faster than `10.878 ms`)** at `1280×800`
(`256` bodies: `2.146` phys / `0.728` soft / **`3.214 ms` combined**; `512` bodies: `2.320` phys / `0.808` soft /
**`3.539 ms` combined**; cost: `+24 MB` of G-buffer targets). In Pass 10 (`wild/gpu-physics.js`), adding a 1-call
convex separating-axis early-out in `csPhysGjk`, trimming `csPhysEpa`'s private stack arrays (`ev[24]/ef[44]/ee[36]`,
20 max iterations, `5e-4` stop tolerance, `8×` tighter than `SLOP = 0.004`), skipping zero-impulse atomics in
`csSolveContacts`, and adding center-down wall culling + conservative body sleeping cuts **1,024-body GPU physics**
(`120` frames, `13,669` pairs, `7,052` EPA jobs, `9,968` contacts, `0` NaN/OOB, `>97%` active) from `2.663–2.854 ms`
to **`1.235 ms` (`2.16×–2.31×` faster)** and the combined soft-shadowed frame to **`2.229 ms` (`449 FPS`; `256`
bodies `1.076` phys / `1.813 ms` combined; `512` bodies `1.140` phys / `1.940 ms` combined; falling `1,024` at 30
frames `0.882` phys / `2.174 ms` combined)**, with unchanged drawn-vs-collider agreement (median `0.00017`, `0` EPA
failures) and `col.gpuNarrow(4096)` parity (`0` touching disagreements).

![256 GPU-simulated support-map bodies](figures/sm-collide-gpu256.png)

*Figure 4b. 256 rigid and live-morphing support-map bodies simulated 100% on the GPU (`wild/collide.html`, zero
CPU readback; with GPU-resident 32×32 shadow tile binning: 2.46 ms physics + 4.91 ms soft-shadow render = 7.44 ms
combined at 1280×800; scales to 1,024 bodies in 12.25 ms).*

**Non-triangle baseline: analytic SDF sphere tracing — linear scan & apples-to-apples proxy-bounded (`wild/sdf-baseline.html`).** To compare against a widely
used non-triangle implicit representation on the exact same GPU and scenes (addressing Threat to Validity #5), we
implemented Hart (1996) sphere tracing in two modes: (a) **unaccelerated linear scan** (96 primary steps, 48-step
hard / IQ $k=16$ soft shadows over all primitives) and (b) **apples-to-apples proxy-bounded SDF** (single instanced
draw of tight OBB proxies per primitive, slab-bounded per-primitive sphere tracing up to 64 steps, 4-tap single-primitive
normals, specialized shadowless pipelines, and the exact same `32×32` light-space shadow tile binner from
`support-shaders.js`) on `test` (3 shapes), `car` (19 rounded/box/cylinder parts + 4 CSG wheel-well cuts), `bench`
(100 shapes) at `1280×800`, and `c60` (60 spheres) at `1920×1080`:

| Scene (resolution) | Linear SDF (off / hard / soft) | **Proxy-bounded SDF + 32×32 tiles (off / hard / soft)** | **Ours: Support Maps or Resonant Compute** | Comparison vs proxy SDF |
|---|---:|---:|---:|---|
| `test` 3 shapes (1280×800) | 0.555 / 1.222 / 1.221 ms | **0.038 / 0.151 / 0.168 ms** | Support Maps: **0.053 / 0.109 / 0.147 ms** | Proxy SDF `1.39×` faster off; **SM `1.39×` / `1.14×` faster hard / soft** |
| `car` 19 parts + 4 CSG cuts (1280×800) | 3.742 / 8.423 / 8.435 ms | **0.142 / 0.868 / 1.075 ms** | Support Maps: **0.174 / 0.334 / 0.453 ms** | Proxy SDF `1.23×` faster off; **SM `2.60×` / `2.37×` faster hard / soft** |
| `bench` 100 shapes (1280×800) | 15.728 / 39.515 / 39.458 ms | **0.090 / 0.454 / 0.576 ms** | Support Maps: **0.161 / 0.269 / 0.389 ms** | Proxy SDF `1.79×` faster off; **SM `1.69×` / `1.48×` faster hard / soft** |
| `c60` 60 spheres (1920×1080) | 11.824 / 23.915 / 23.897 ms | **0.305 / 2.266 / 4.058 ms** | Resonant Compute (sh+GI): **0.869–0.879 static / 1.752–1.794 dyn** | Proxy SDF faster off; **Resonant `2.3–4.7×` faster than proxy SDF soft shadows (while adding multi-bounce GI)** |

The apples-to-apples proxy-bounded SDF comparison yields a clean separation of strengths: without shadows, closed-form
analytic SDF primitives beat Support Maps by `1.2–1.8×` (evaluating one algebraic formula beats ~12 texture reads per
hit pixel), though analytic SDFs cannot represent arbitrary convex hulls (like Hill Valley's 10,096 sealed solids) or
exact Minkowski blends/morphs. **With shadows enabled, Support Maps beat even proxy-bounded + 32×32-tiled analytic SDF
by `1.1–2.6×` across every scene** (`car`: `0.334` vs `0.868 ms` hard, `0.453` vs `1.075 ms` soft), because SDF shadow
rays must still march 48 steps along the ray through the tile's primitives, whereas Support Maps' 2D silhouette outline
+ 2D EPA/GJK clearance resolves both hard and physically centered two-sided soft shadows directly in 2D without ray
stepping.

![Analytic SDF car baseline](figures/sm-sdf-car.png)

*Figure 4c. Analytic SDF sphere-traced car baseline (`wild/sdf-baseline.html`, 19 primitives + 4 CSG wheel-well
cuts; linear scan 8.44 ms soft, proxy-bounded + 32×32 tiled 1.08 ms soft, vs 0.45 ms for Support Maps on the same GPU).*

**Centered two-sided soft shadows, light-space tile binning, and 64-ray area-light reference.** An initial
one-sided version only softened outside the hard shadow (growing shadows with lamp size) because its inward search
produced rings and arcs. The updated shader (`wild/support-shaders.js`, shared by `index.html` and `collide.html`)
uses specialized shadowless proxy pipelines when shadows are off (stripping the 16-vertex EPA arrays), keeps the
fast `partHit` loop when lamp size is 0, and bins occluders into a `32×32` orthographic light-space tile grid
(`buildShadowTiles`, inflating each part's radius conservatively by `amp * maxT * 1.08 + 0.02` so every pixel
checks only the parts whose penumbra cone can reach it — verified **0 pixel difference** out of 1,024,000 pixels
against the full `O(N)` loop on `car` and `bench`, hard and soft). For `amp > 0` it combines a Step-1-only 2D
outline test (skipping 3D portal refinement whenever `bq < -rb - 2e-3 * len`, and falling back to exact entry
`t_in > 2e-3 * len` otherwise so points inside CSG cutouts or overlapping sibling parts do not self-shadow) with:
- **Inside the silhouette:** 16-vertex 2D EPA from the enclosing outline triangle (stopping at `2e-4 * rb`,
  with an early umbra exit returning `0` whenever the inscribed triangle's minimum edge distance already
  exceeds `amp * maxT`, so deep umbra costs zero EPA iterations).
- **Outside the silhouette:** exact 10-step 2D GJK distance to the convex silhouette (replacing an earlier
  7-lookup cross-product loop that degenerated at rounded corners).
Both sides project onto the exact closest point along the silhouette edge (`mix(t_i, t_j, u)`) so the blocker
distance $t$ and penumbra half-width $a\,t$ match continuously across the silhouette boundary and harden naturally
at contact points.

Measured alone on RTX 5080 at 1280×800 (`128²` maps, proxy renderer, untiled → `32×32` tiled):

| Scene | No shadows | Hard (untiled → tiled) | Soft 0.06 (untiled → tiled) | Triangles (no sh) |
|---|---:|---:|---:|---:|
| Car (19 parts + 4 cuts) | 0.168 ms | 0.419 → **0.337 ms** (1.24×) | 0.639 → **0.468 ms** (1.37×) | 0.013 ms |
| 100 shapes (`bench`) | 0.160 ms | 1.178 → **0.270 ms** (4.36×) | 1.581 → **0.394 ms** (4.01×) | 0.023 ms |
| Torus (16 parts) | 0.089 ms | 0.380 → **0.237 ms** (1.60×) | 0.592 → **0.376 ms** (1.57×) | 0.010 ms |
| Morph (1 part) | 0.027 ms | 0.100 → 0.117 ms | 0.168 → **0.167 ms** | 0.010 ms |

Convergence as lamp size approaches zero (`soft = 0.0005` vs hard `soft = 0`) matches hard shadows to 7
silhouette-edge pixels on `car` (down from 1,299 false self-shadowed cutout/overlap pixels before fixing
`t_in > 2e-3`).

**Accuracy against 64-ray area-light ground truth (`wild.shadowAccuracy`).** Over `256×256` camera rays per scene,
each hit point traces 64 Vogel-disc shadow rays across the circular lamp of angular half-width `amp` (`partHit`
against all occluders) and compares visibility against our single-pass two-sided outline estimator:

| Scene (lamp `amp`) | Surface px / Penumbra px | All-px MAE / RMSE | Correlation $r$ | Penumbra MAE / RMSE | Penumbra Bias / P95 |
|---|---:|---:|---:|---:|---:|
| Car (`0.06`) | 62,754 / 389 | 0.0002 / 0.0029 | **0.9998** | 0.0314 / 0.0374 | +0.0020 / 0.0668 |
| Car (`0.12`) | 62,754 / 759 | 0.0004 / 0.0044 | **0.9995** | 0.0312 / 0.0397 | +0.0029 / 0.0722 |
| Test 3 shapes (`0.06`) | 62,071 / 1,073 | 0.0005 / 0.0047 | **0.9997** | 0.0292 / 0.0359 | −0.0060 / 0.0599 |
| 100 shapes (`0.06`) | 61,941 / 3,082 | 0.0015 / 0.0085 | **0.9995** | 0.0305 / 0.0382 | −0.0092 / 0.0680 |
| Morph (`0.06`) | 62,976 / 471 | 0.0002 / 0.0032 | **0.9997** | 0.0297 / 0.0366 | −0.0023 / 0.0622 |

Across all five cases the single-pass outline penumbra achieves $r \ge 0.9995$, ~3% penumbra MAE (`0.029–0.031`),
and near-zero bias (`−0.009` to `+0.003`) without casting multiple shadow rays. Remaining penumbra error comes
from overlapping multi-occluder penumbrae (`min` combination instead of joint solid-angle integration) and the
cubic `smoothstep` profile against the circular-disc cap area.

**Whole scene (`wild/scene.html`, 1280×800, 32² maps).** Baking the support-map atlas on the GPU via a compute
shader (with 256-byte aligned row stride), collapsing all parts into two batched draws (`hide` + `shade`, carrying
`partId` per vertex), adding an identity-matrix fast path and frustum culling, and eliminating per-frame array
allocations cut cost substantially. Verified directly against base `24f4c13` on a local 400-box synthetic city
(`sealed`, 1,691 parts: GPU **0.443 → 0.140 ms**, `3.2×` faster, `0` extra / `1.29%` missing vs `1.28%` base).
On Hill Valley (351,341 triangles, earlier run; not re-downloaded in the final audit pass to avoid the 60 MB
external fetch):
- **Convex surface patches (41,074 parts, 337 MB):** GPU time fell from 1.8–1.9 ms (0.9 ms earlier best) to
  **0.48 ms** (triangles 0.10 ms, ~4.8×); CPU frame time fell from 7–12 ms to **0.3 ms** (`23–40×` faster).
  Extra 0.45%, missing 3.42%, depth off >0.05 of 20 units: 5.68%.
- **Sealed solids (1,008 objects, 10,096 parts, 83 MB):** GPU time fell from 0.29–0.34 ms to **0.25 ms**
  (~2.5× triangles); CPU frame time fell from 2–3 ms to **0.2 ms**. Missing pixels drop to 2.05% (extra
  0.13%), while depth errors above 0.05 units double to 11.46%, trees become lumps and window colours are lost.
  Flood fill from outside does not seal open backs or floors; the gain comes from larger fitted hulls.
- **2-pass deferred `64×64` Z-sorted tiled hard & soft shadows in `wild/scene.html` (Pass 10):** Added a deferred
  G-buffer (`rgba32float` pos/id + `rgba16float` norm + `rgba8unorm` alb), static `64×64` light-space tiles sorted
  descending by quantized `zHi` (`(zHiQ << 16) | idx`, early-breaking once `zHi <= zP`), identity-rotation
  `shadowPart()`, and a `2048²` `depth32float` shadow-map reference (`1`-tap hard / `5`-tap PCF soft, rendered each
  frame) for the triangle path. Verified offline at `1280×800` on a 60-building procedural `.obj` town (`2,776`
  triangles, side-lit camera, `0` errors; Hill Valley not re-fetched offline): in `sealed` mode (`373` convex parts,
  `38,605` tile refs = `9.4/tile`), support maps run in **`0.126 ms` unshadowed / `0.256 ms` hard / `0.360 ms`
  analytical two-sided soft (`amp = 0.03`)** vs triangles **`0.014 / 0.046 / 0.049 ms`** (`8.8×` off → `5.6×` hard /
  `7.3×` soft), matching triangle hard-shadowed luminance to `0.0084` RMS with identical depth agreement (`0.00%`
  extra, `0.53%` missing, `0.07%` depthOff); `patch` mode (`452` parts, `50,692` refs) runs in `0.102 / 0.253 /
  0.395 ms` (`5.6×` hard / `8.0×` soft).

**Town shadows, rebuilt (added 2026-12-26).** `wild/scene.html` now bins shadow casters into 128 by 128
light-space tiles with oriented boxes (246,356 references on Hill Valley, 1,469,007 before). Compared with the
previous version in one session at 1280 by 800, the picture is identical (luminance at 320 by 200 equal at
every sample in all three modes) and shadows are 3 to 6 times cheaper: convex patches (41,074 parts) 4.73 to
0.84 ms hard and 5.55 to 1.13 ms soft; sealed solids (10,096 parts) 1.05 to 0.33 ms and 1.28 to 0.56 ms;
triangles with a shadow map about 0.10 ms. With shadows on, support maps on the town are now about 3 to 12
times slower than the triangles, where they were 11 to 56 times. The sealed "after" figures were taken while
another job ran and read high.

### 4.4 Assessment

A mesh sampled from the same support function also blends and sums vertex by vertex, and a fine enough hull
also collides where it is drawn. So the gain is not accuracy and not speed. It is that one fixed-size image
is the picture, the collider, the operand of shape arithmetic, and the source of single-pass soft penumbrae,
with no proxy to choose or keep in step. Concave shapes must be split into convex parts, and our splitter is
crude (the torus gains 5.8% volume). The thin near-camera arc of wrong pixels previously seen in one close
view of the 100 shapes was traced to `insideProxy()` using a fixed `0.15` margin in unscaled local units
(smaller than the near-plane clip on scaled parts); widening the margin to `0.24 / min(s)` removed it in
visual close-up checks.

### 4.5 Many bodies with full lighting, against a triangle baseline that does the same (added 2026-12-26)

`wild/balls.html` stirs 4,096 to 262,144 rigid bodies in an arena (78% spheres, 22% other convex solids, about
15% morphing between two shapes, about 16% mirror-like, 1,024 glowing). Collisions, a soft sun shadow,
shadowed light from the glowing bodies, one bounce of colour and one to two bounces of reflection are redone
every frame from one grid shared by physics and lighting. At 1280 by 800 it costs 11.6 ms at 16,384 bodies and
35.6 ms at 262,144, physics included (17.0 ms at 16,384 bodies at 1080p). Against a 64-ray reference at 16,384
bodies the RGB RMS error is 0.024 (reference noise 0.008); 600 frames ran with no invalid values.

A second agent built the triangle counterpart on the same page (`?triParity=1`, `wild/balls-tri-parity.js`):
frustum culling, three levels of detail (320, 80 or 20 triangles by size on screen), per-frame vertex blending
for morphing bodies, a two-level BVH whose top level is rebuilt on the GPU each frame (0.2 to 0.66 ms), exact
ray-sphere tests for spheres, a 2,048 by 2,048 soft shadow map, and the same emitter grid, bounce and
reflections traced through that BVH. Orchestrator's re-run, medians of three interleaved rounds of 20 frames:

| Bodies | Direct light: support maps / triangles | All lighting, no physics | With physics |
|---:|---:|---:|---:|
| 4,096 | 0.72 / 0.20 ms | 9.4 / 9.5 ms | 10.4 / 10.2 ms |
| 16,384 | 1.25 / 0.33 ms | 10.6 / 11.0 ms | 12.5 / 12.8 ms |
| 65,536 | 2.29 / 0.72 ms | 13.1 / 11.5 ms | 17.0 / 15.6 ms |
| 131,072 | 3.08 / 1.18 ms | 14.4 / 11.7 ms | 22.0 / 19.1 ms |
| 262,144 | 4.59 / 1.90 ms | 17.7 / 13.9 ms | 32.5 / 28.8 ms |

For all the lighting, triangles cost 1.01 to 1.04 times support maps up to 16,384 bodies and 0.79 to 0.88
times from 65,536; for direct light alone they are 2.4 to 3.8 times faster at every count. Their picture is
twice as far from the reference (0.048 against 0.024 overall, 0.086 against 0.029 on mirrors; 1.1% of pixels
show a different body outline) and they need 18 to 136 MB more memory. With only convex solids and no spheres
(orchestrator's variant, two rounds) triangles cost 0.96, 0.76 and 0.68 times support maps at 16,384, 65,536
and 262,144 bodies, with error 0.051 against 0.027. So support maps have no speed advantage here; they are
more accurate at these mesh resolutions, smaller, and use one description for drawing, collision and rays,
with morphing that rebuilds nothing. Not tried: a finer top level of detail on the triangle side, which
would trade time for error. Both sides trace in software.

An experiment on the same bodies (`wild/cone-gloss.html`, second agent) asked whether one widening cone,
tested against a body by two support-map queries, can replace many rays for rough reflections and soft
ambient occlusion. See PAPER_NOTES.md for the table; in short, cones match about 13 rays a pixel for ambient
occlusion at a third to a quarter of their cost but are slower than one ray a pixel with a spatial denoiser,
and for reflections they are slower than the 16 rays they match.

### 4.6 Further support-map experiments (added 2026-12-27)

Pages by the second agent, each benchmark re-run once by the main session. Physics is the same code on every
row of each table. The reference for shape is the support function itself, so the support maps' accuracy lead
is by construction; shapes authored as meshes would reverse it.

**Every body different and changing** (`wild/unique-morph.html`, 65,536 bodies, each with its own
eight-parameter convex shape that changes every frame, overview camera):

| | Total, ms | Depth RMS | Normal error | RGB RMSE |
|---|---:|---:|---:|---:|
| Support maps | 3.60 / 4.19 | 0.57 mm | 0.25 deg | 0.020 |
| Triangles, 80 to 1,280 a body by size | 2.10 / 2.03 | 30.1 mm | 7.7 deg | 0.042 |
| Triangles, 320 a body | 2.69 / 2.69 | 10.8 mm | 3.1 deg | 0.028 |
| Triangles, 1,280 a body | 9.04 / 9.04 | 4.3 mm | 0.94 deg | 0.023 |

Physics is 0.66 ms of every row; it was 3.5 ms before the overlap solver of `native/dxr_support/` was ported to this page
(all 157,090 penetrating contacts of the old route found). Support maps cost 1.3 to 2.1 times the two cheaper triangle rows, with 19 to 53 times lower depth error; the
triangle side needs between 320 and 1,280 triangles a body to match the picture. Shape data is 4.2 MB against
an 86 MB vertex arena as built.

**The same with cone lighting** (`wild/megacrowd-vct.html`). With triangles that evaluate the support function
in the vertex shader and the same cone lighting, triangles are 1.05 to 1.25 times faster than support maps at
16,384 and 65,536 bodies (4.26 against 4.92 ms at 65,536, overview), with about ten times the depth error
(29.6 against 2.75 mm).

**Cone lighting, second version** (`wild/cone-gloss-v2.html`). Section 4.5 recorded cones as slower than the
rays they replace. The second version traces the near field against support maps and looks up the far field
in a four-level, six-direction pyramid of stored light (3.6 MB) rebuilt every frame.

| 4,096 bodies | Total, ms | Reflection RMSE | Occlusion RMSE |
|---|---:|---:|---:|
| Cones, second version | 1.84 | 0.060 | 0.044 |
| One ray a pixel with a spatial denoiser | 3.60 | 0.056 | 0.045 |
| Cones, first version | 33.0 | 0.047 | 0.050 |
| 16 rays a pixel | 46.3 | 0.044 | 0.043 |

About 1.9 times cheaper than one ray with a denoiser at 5% to 7% more reflection error (2.29 against 4.26 ms
at 16,384 bodies). The page's zero-flicker figure changes only the random seed on frozen geometry. Measured
while bodies move (`?flicker=1`: change of the error picture between frames), cones flicker 1.3 to 1.5 times
less than one ray blended over frames with a history clamp and a denoiser, at about half the cost and lower
error. When only the camera turns, the blended ray without a denoiser has lower error than cones (0.021
against 0.030). On 65,536 bodies seen from close the two are level on flicker and cones have twice the
error. Rays at half resolution are a missing baseline. Voxel cone tracing is an established method.

**The same kind of body in ray-tracing hardware** (`native/dxr_support/`, main session). DirectX 12 lets a program
give the hardware a box and answer the hit itself. Here each body is one box and the answer is the
support-function search; the baseline samples the same function into meshes, rewrites every vertex and refits the
tree each frame. Settings: RTX 5080, DirectX 12 with inline ray queries, 1280 by 800, three rays a pixel at most (camera, sun shadow, one random
bounce), all from the same ray lists; median of 24 moving frames; the timed frame holds the geometry update, the tree update and the
trace. Every body has its own eight-parameter shape that changes every frame. "Wide" sees the whole crowd, "close" stands in front of it.

| | 4,096 wide / close | 16,384 wide / close | 65,536 wide / close | Depth error at 16,384 | Normal error | Memory at 16,384 |
|---|---:|---:|---:|---:|---:|---:|
| Support maps, medium search | 1.08 / 0.94 | 1.21 / 1.03 | 1.45 / 1.19 | 2.8 / 2.9 mm | 1.6 / 1.6 deg | 5 / 5 MB |
| Support maps, fine search | 1.32 / 1.15 | 1.49 / 1.26 | 1.76 / 1.43 | 0.5 / 0.6 mm | 0.2 / 0.2 deg | 5 / 5 MB |
| Triangles by size, one pixel | 0.70 / 1.07 | 0.87 / 1.89 | 1.48 / 2.91 | 24.1 / 9.0 mm | 4.8 / 1.3 deg | 152 / 437 MB |
| Triangles by size, half a pixel | 1.64 / 1.44 | 1.94 / 3.92 | 2.93 / 7.33 | 12.7 / 6.6 mm | 2.6 / 1.0 deg | 437 / 1015 MB |
| Triangles, 80 a body, refitted | 0.39 / 0.37 | 0.60 / 0.56 | 1.42 / 1.34 | 34.4 / 35.8 mm | 7.8 / 7.5 deg | 104 / 104 MB |
| Triangles, 320 a body, refitted | 0.63 / 0.59 | 1.49 / 1.40 | 4.78 / 4.58 | 13.8 / 14.6 mm | 3.0 / 2.9 deg | 411 / 411 MB |
| Triangles, 1,280 a body, refitted | 1.49 / 1.43 | 4.98 / 4.69 | not run (over 6 GB) | 5.8 / 6.0 mm | 0.9 / 0.9 deg | 1641 / 1641 MB |

Total ms unless stated. "By size" picks 20, 80, 320 or 1,280 triangles a body by the size of its error on screen.

Support maps update 3 to 12 times faster than triangles by size at one pixel and trace 2.7 to 3.6 times slower.
The total is lower for support maps on the close view (1.1, 1.8 and 2.5 times), level on the wide view at 65,536
bodies and higher there below that. With more rays the lead goes: the two tie at about 3.8 times these rays at
65,536 bodies seen close. The result depends on every shape changing every frame; rigid or shared meshes need no
refit. The error lead is by construction, as above. The mesh levels were fixed for a still camera and the refits
ran for 24 frames from a fresh tree, both in the triangles' favour. No prior-art search has been made for this
combination.

**With physics and a moving camera** (`native/dxr_support/moving.cpp`). The test above gives near bodies full detail
even when they are off screen, which flatters support maps. This one corrects that and adds real motion.
Setting: RTX 5080, DirectX 12, 1280 by 800, about 2.4 million rays a frame (camera, sun shadow, one random bounce; a floor found without tracing).
Bodies collide and are stirred by the physics of `wild/unique-morph.html`, ported to `physics.hlsl` (two steps of 1/120 s a frame; pair and
contact counts within 1% of the page at 16,384 bodies). The camera flies from outside the arena down to the pile in 240 frames. Motion is
bit-identical for every row. Far, near: mean over the first and last third of the flight. Update and trace only; physics is separate.

| 1280 by 800 | 4,096: far / near / mean | 16,384: far / near / mean | 65,536: far / near / mean | Worst frame at 65,536 | Depth error at 65,536 | Peak memory at 65,536 |
|---|---:|---:|---:|---:|---:|---:|
| Support maps, medium search | 0.95 / 0.81 / 0.91 | 1.10 / 1.01 / 1.08 | 1.33 / 1.29 / 1.35 | 1.7 | 2.6 mm | 21 MB |
| Support maps, fine search | 1.15 / 0.97 / 1.10 | 1.32 / 1.22 / 1.32 | 1.61 / 1.59 / 1.65 | 2.1 | 0.5 mm | 21 MB |
| Triangles, one pixel, coarse off screen, 32 trees | 0.79 / 0.89 / 0.89 | 0.93 / 1.38 / 1.21 | 1.17 / 2.39 / 1.87 | 2.9 | 40.9 mm | 494 MB |
| Triangles, one pixel, coarse off screen, 8 trees | 0.66 / 0.76 / 0.76 | 0.77 / 1.29 / 1.09 | 1.03 / 2.34 / 1.79 | 3.8 | 40.5 mm | 507 MB |
| Triangles, one pixel, coarse off screen, one tree | 0.68 / 0.74 / 0.76 | 0.83 / 1.31 / 1.13 | 1.15 / 2.57 / 1.99 | 11.2 | 40.4 mm | 555 MB |
| Triangles, one pixel, 32 trees | 0.81 / 1.52 / 1.21 | 0.94 / 2.75 / 1.91 | 1.16 / 4.29 / 2.78 | 6.0 | 40.9 mm | 938 MB |
| Triangles, half a pixel, coarse off screen, 32 trees | 1.33 / 1.05 / 1.28 | 1.80 / 2.13 / 2.12 | 2.27 / 4.10 / 3.38 | 6.4 | 20.6 mm | 978 MB |
| Triangles, two pixels, coarse off screen, 32 trees | 0.57 / 0.66 / 0.64 | 0.63 / 0.94 / 0.82 | 0.84 / 1.51 / 1.20 | 2.0 | 62.9 mm | 270 MB |
| Triangles, 80 a body, 32 trees | 0.56 / 0.54 / 0.55 | 0.84 / 0.83 / 0.84 | 1.93 / 1.83 / 1.88 | 2.6 | 33.0 mm | 356 MB |
| Triangles, 320 a body, 32 trees | 0.86 / 0.82 / 0.85 | 1.92 / 1.87 / 1.89 | 5.54 / 5.39 / 5.46 | 6.2 | 13.2 mm | 1403 MB |

"Coarse off screen": bodies outside the view, with a margin, get at most 80 triangles. "32 trees": the bodies are split into 32 groups in space, all
refitted each frame and one rebuilt each frame with fresh detail levels. "One tree": rebuilt every 30 frames.

Support maps cost 1.2 times more than the best triangle layout at 4,096 bodies, are level at 16,384 and cost 1.3
times less at 65,536 (1.8 times near the pile). These figures replace the leads of the still-camera test. Physics is
the same on both sides and takes 1.03 ms at 65,536 bodies, so the whole frame takes 2.38 against 2.83 ms. The planning of triangle
detail runs on the processor and is not charged. Memory (21 against about 500 MB) and the absence of rebuild spikes
stay in support maps' favour; the error lead is by construction.

The physics took 6.9 ms in the first version of this test. Three quarters of it went into measuring overlap by growing a polytope (EPA).
The overlap is the minimum over directions of the support function of the two bodies' difference, so it can be found from the maps directly:
each pair starts from its direction of the last step and is refined by Newton steps on the sphere, with the old route as a fallback.
With contact sums packed into 64-bit atomics, a frame of two steps falls from 0.85 / 1.93 / 6.28 to 0.16 / 0.31 / 0.93 ms at 4,096 / 16,384 /
65,536 bodies, timed alone. Against a double-precision search on the processor it misses none of about 6,000 pairs at each count, and its
overlap is closer than that of the polytope route (99th percentile 0.03 against 0.45 to 0.77 mm too large). Solvers of this kind are established;
no prior-art search was made.

**Jointed figures** (`wild/support-skin-rig.html`, 2,048 figures of 14 rigid limbs): 28,672 limbs draw and
collide from 1.8 MB with no mesh, at about twice the cost of 1,280-triangle skinned figures (1.18 to 1.25
against 0.66 to 0.72 ms in the crowd view). The page's zero volume error and zero collider error are true by
construction, and its triangle rig is linear blend skinning at its classic failure case; triangle limbs posed
rigidly were not built.

**Cloth that tears** (`wild/soft-tear.html`): a tie on time with triangle cloth that splits its vertices
(0.82 / 1.44 ms on both). The triangles agree with the collider about 300 times better and flicker less.

**Support maps, translucent packets and a voxel light in one scene** (`resonant/unified-bitfield.html`, 16,384
bodies, 48,000 translucent cards): 2.10 / 3.15 ms without physics. The same triangles with the same light are
faster (1.57 / 2.23 ms), so this is a demonstration that the pieces run together and not a win over a triangle
stack.

## 5. One thread

Samples on the surface are ordered into one curve. Pass $`k`$ keeps points at least
$`r_k=r_{\text{final}}\,2^{(P-k)/2}`$ from each other and from all earlier passes, so each pass about doubles
the count; inside a pass the curve walks to the nearest unvisited point.

**Proposition 11 (every prefix covers).** If each pass is maximal (no further point can be added at spacing
$`r_k`$), then after pass $`k`$ every point of the surface is within $`r_k`$ of a sample, and samples are at
least $`r_k`$ apart.

*Proof.* A surface point farther than $`r_k`$ from every sample could be added, contradicting maximality. ∎

The demo selects from a finite candidate set, so the statement holds with respect to those candidates.

As a renderer this is point splatting with ribbons between consecutive samples (holes at ribbon width 0.7:
0.6% against 3.9% for separate discs). Its use is as an order. Positions are stored as steps from the
previous sample and normals as one twist angle about the step.

| | Bytes a sample / packet |
|---|---|
| Thread order, entropy estimate (bunny, 30,167 samples) | 3.90–4.06 |
| Same samples in random order, entropy estimate | 7.00 |
| Packet file today, fixed record | 16.00 |
| Packet file, current progressive order, delta + deflate | 11.14 |
| Packet file, levels + Morton, delta + deflate | 8.94 |
| Packet file, levels + 3D Hilbert, delta + deflate | 8.84 |
| Packet file, thread (levels + walk), delta + deflate | 8.52 |
| Packet file, **farthest levels + walk**, delta + deflate | **8.51** |
| Packet file, whole-file 3D Hilbert (not progressive) | 8.01 |
| Packet file, whole-file walk (not progressive) | 7.58 |

The first two rows are estimates, not written files. The remaining rows are lossless verified files written by
`thread/packet_order.mjs` (mean over sphere, cube and torus knot of ~12,000 packets, 3 seeds each; seed spread
≤0.042 B/packet). Slicing **farthest-point order** into the progressive level sizes and walking each level
(`farthest levels + walk`) keeps the same 8.51 B/packet size while cutting prefix gap from 1.60× ideal to
**1.43–1.52×** and thin-coverage area from 2.45% to 1.94%. Second-order linear position prediction
($\hat p_i = p_{i-1} + \alpha(p_{i-1}-p_{i-2})$) gave no gain (`8.52` B/packet at $\alpha=0.5$, `8.60` at
$\alpha=1.0$) because a nearest-neighbour walk over scattered points turns frequently.

**Against 3D Hilbert, Morton, Draco, LAZ, and meshoptimizer (`thread/PACKET_ORDER.md`).** Replacing the
original uniform-grid walk with a balanced median-split KD-tree (`thread/fast_thread.mjs`, 3-way partition +
in-leaf swap-removal) sped up sparse point clouds by up to **112×** (243,775-point simulated laser scan:
28.96 s → **0.26 s**; 110k real airborne LiDAR `autzen_trim.laz`: 0.85 s → **0.09 s**; 345k `Halo_Believe.splat`:
1.08 s → **0.32 s**), bringing thread build cost within ~2× of a 3D Hilbert sort (Skilling 2004). Measured
losslessly against exact 3D Hilbert across all datasets:
- **Unordered smooth surface (200k knot, 16-bit pos + RGB):** Morton 4.99 → 3D Hilbert **4.89** → thread
  **4.41** B/pt (Draco sequential on thread **4.18**; Draco kd-tree 6.97).
- **Real Gaussian splats (20-byte quantised records):** `gs_Skull` (163k): Morton 15.35 → 3D Hilbert **15.21**
  → thread (space) **14.91** → thread (colour weight 300) **14.51** B/splat (−0.70 B/splat vs 3D Hilbert; Draco
  kd-tree 14.81, Draco sequential on 3D Hilbert 14.93 vs thread 14.66). `Halo_Believe` (345k): Morton 15.01 →
  3D Hilbert **14.90** → thread (space) **14.56** → thread (colour weight 30/300) **14.22** B/splat (−0.68 vs
  3D Hilbert; Draco kd-tree 14.52).
- **Real airborne LiDAR (`autzen_trim.laz`, 110k pts):** on whole 34-byte records, scanner order wins (LAZ
  5.47, delta+deflate file order 6.36, thread 7.94, 3D Hilbert 10.06, Morton 10.34). On spatial+colour fields
  only (20 B raw), thread (5.53) edges file order (5.59) and beats 3D Hilbert (6.16) and Morton (6.29).
- **Triangle meshes:** thread shrinks vertices 13–52% but hurts meshoptimizer's index coder; Draco mesh mode
  beats all by 2.5–3.2×.
- **LLM weights (negative result, `thread/llm/`):** permuting hidden neurons of DistilGPT-2 MLP blocks gave
  <0.1% on f32 (<1% on int8); theoretical permutation ceiling is only 0.00083 B/weight.
- **Branching MST, relational anchors, spectral lifting, and rigid-transform instancing (`thread/relational_compare.mjs`,
  all lossless-verified):**
  - *Minimum Spanning Tree (Merry et al. 2006):* across `sphere`/`cube`/`knot` (12k packets, whole file), MST
    averages **7.54 B/pt** (`9.32` / `3.77` / `9.54`) against **7.58 B/pt** (`9.48` / `3.64` / `9.63`) for whole-file
    `One Thread` (0.5% difference: removing dead-end chain jumps trims residuals by 0.14–0.43 B/pt, while coding
    tree branching degrees costs ~0.27 B/pt). On `gs_Skull.splat` (32,768 splats), MST is `15.66` vs `15.58` for
    `One Thread`. On a multi-component scene (`arch`: 8 identical rotated building modules, 12k packets), MST wins
    by 16% (`2.97` vs `3.54` B/pt).
  - *Single global reference, local hub-and-spoke anchors (`C = 32`), and anchor PCA + exact integer Haar lifting:*
    all lose to `One Thread` on every dataset (`+10–81%` global ref; `+0.45–1.79` B/pt hub-and-spoke due to the
    $\sqrt{C/\pi}$ cluster-radius penalty; `+0.54–1.08` B/pt PCA+Haar due to 9-shear integer lifting spread and
    chunk resets).
  - *Rigid-transform instancing (`(anchor_id, R, t)` + exact residuals):* world-axis KD-tree chunking destroys
    rotational symmetry (`7/512` chunks matched on `arch`, `4.73` B/pt). Segmenting natural connected components
    instead matches `7/8` rotated copies on `arch` and compresses losslessly to **0.85 B/pt** (`4.16×` smaller than
    `One Thread`, `5.5×` smaller than 3D Hilbert), while giving no gain on non-repeating organic shapes (`sphere`,
    `knot`, `gs_Skull`).
- **2nd-order parabolic osculating-surface prediction, zero-topology causal spatial k-NN MLS, CARC, and Context Octree (`thread/advanced_compress.mjs`, `thread/packet_carc.mjs`, all lossless bit-exact verified):**
  Because each oriented packet already carries its surface normal, three zero-topology-overhead levers compound cleanly on top of `One Thread`: (1) **exact integer 2nd-order parabolic osculating-surface geometry prediction** (predicting the dominant-axis step $\widehat{\Delta p_a}$ from the previous normal plus a 2D second-fundamental-form curvature fit over already-decoded causal neighbors); (2) **zero-topology causal spatial k-NN linear MLS attribute prediction** (once $p_k$ is decoded, querying a causal hash of decoded points $0..k-1$ to predict normals and RGB via local 2D tangent gradients, removing dead-end jump spikes with 0 topology bits); and (3) a **step-distance-conditioned 30-bit adaptive binary range coder (`CARC`)** replacing byte-split `deflate`. Measured losslessly against 3D Hilbert, `One Thread` + `deflate`/`Brotli-11`, and a 16-level 6-neighbor **Context-Coded Octree** (G-PCC / Peng–Kuo style):

  | Dataset | Raw B | Hilbert+Def | Thread+Def | Thread+Brotli | Draco KD-tree | Draco Seq (thr) | **Pred+CARC** | Octree+Causal | vs Thr+Def | vs Thr+Brotli | vs Draco KD |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `sphere` (12k pkts) | 13 | 10.01 | 9.48 | 8.49 | 9.86 | 8.69 | **5.27** | 6.17 | **−44.5%** | **−38.0%** | **−46.6%** |
  | `cube` (12k pkts) | 13 | 3.85 | 3.64 | 3.21 | **3.13** | 3.96 | 3.15 | 3.40 | −13.4% | −1.8% | +0.8% |
  | `knot` (12k pkts) | 13 | 10.18 | 9.63 | 8.81 | 10.07 | 8.95 | **6.10** | 6.79 | **−36.7%** | **−30.8%** | **−39.4%** |
  | `arch` (8 copies, 12k) | 13 | 4.71 | 3.54 | **2.95** | 3.72 | 4.24 | 3.42 (0.53 w/ `RSI3`) | 4.22 | −3.3% | +16.1% | −8.0% |
  | `gs_Skull.splat` (50k) | 20 | 15.85 | 15.38 | 14.80 | 15.18 | 15.01 | 14.79 (`SO(3)`: 14.79) | **14.69** | −3.8% | 0.0% | −2.6% |
  | `Halo_Believe.splat` (50k) | 20 | 16.00 | 15.75 | 15.12 | 15.34 | 15.21 | 15.06 (`SO(3)`: 15.06) | **14.98** | −4.4% | −0.4% | −1.8% |
  | `autzen_trim.laz` (110k pos) | 6 | 3.23 | 2.85 | **2.47** | 2.83 | 3.05 | 2.66 | 2.88 | −6.7% | +7.5% | −6.1% |

  This separates the domains cleanly: on **oriented surfaces** (Resonant packets), exploiting the surface normal with parabolic geometry + causal k-NN MLS + CARC cuts lossless size by **36.7–44.5%** vs Thread+Def, **30.8–38.0%** vs Thread+Brotli, and **39.4–46.6%** vs Google Draco KD-tree (at maximum compression `SetSpeedOptions(0,0)`), beating both Draco KD-tree (`3.07` vs `4.16` on `sphere`, `3.31` vs `4.08` on `knot`) and a 16-level Context Octree on geometry by **8.7–24.8%** (while Draco WASM encodes/decodes ~4–10× faster in C++/WASM: `6–78 ms` / `3–23 ms` vs pure-JS `39–337 ms` / `36–270 ms`); on **volumetric Gaussian splats** without surface normals, Context Octree edges out positions (`3.58`/`3.78` vs `3.69`/`3.86`), Thread+Brotli ties `Pred+CARC`, and $SO(3)$ quaternion sign canonicalization (`q ≡ -q`) gives **0.00 B/pt**, confirming real splat attributes are locally near-white-noise and need lossy codebooks rather than lossless prediction. On multi-copy `arch` and real airborne LiDAR (`autzen_trim.laz`), `Pred+CARC` still beats Draco KD-tree (`−8.0%` / `−6.1%`), while Thread+Brotli (`2.95` / `2.47`) remains smallest due to cross-copy and scanline LZ77 matches.
- **Progressive hierarchical parent-subdivision (`thread/progressive_compress.mjs`, `RSI4` in `resonant/engine.html`, lossless verified):** In `One Thread + deflate`, progressive levels paid `+0.93 B/pt` (`8.51` vs `7.58 B/pt`). Anchoring each level-$L$ point to its nearest coarse parent in $0..L-1$ (coding per-parent child count $m_c$ with CARC, `0.24 B/pt`) converts 180° causal extrapolation into **360° coarse-to-fine interpolation** for both the osculating paraboloid and MLS attributes. Mean across `sphere`/`cube`/`knot` drops from `8.51 B/pt` (progressive `.rss`) to **`4.93 B/pt` (`−42.1%`)** — within `+0.09 B/pt` of non-progressive whole-file coding (`4.84 B/pt`), and on `sphere` the progressive stream (**`5.00 B/pt`**, normals `1.61 → 1.06 B/pt`) beats non-progressive whole-file (`5.27 B/pt`) while streaming `247` base packets in `2.5 KB`.
### 5.1 RSI5: a re-sampling packet codec (rewritten 2026-12-25)

**What it is.** `RSI5` is the file format for resonant-surface packets (`thread/packet_carc.mjs`, `thread/rsi5_wasm.rs`,
used by `resonant/engine.html`). It does not store the points it is given. Starting from a coarse set, it places
each new packet at a slot the decoder can compute for itself (alternating 45-degree slots in a tangent frame,
snapped onto the surface along one world axis), and sends only whether the slot is used and one height residual
against a local cubic Hermite prediction. Normals and colours are predicted from decoded parents. Slots that
cannot hold a packet cost no bits. Position and normal precision are settings (10 to 16 and 8 to 16 bits). The
decoder is integer-exact: the JavaScript and WebAssembly decoders agree bit for bit on every stream tested.
"Lossless" in earlier notes meant only that RSI5's own packets decode exactly; against the source surface RSI5
is a re-sampling with the surface error quoted below.

**Standard scans.** Stanford bunny (35,947 vertices) and Armadillo (172,974 vertices), scaled into the same box,
no colour, 10-bit normals, one run each (`RD_SCANS=bunny,armadillo node thread/rd_compare.mjs`). RSI5 makes as many
points as the mesh has vertices. Error is the RMS distance of decoded points to the mesh, as % of model radius.

| Scan | Position bits | RSI5 KB (error %) | Draco mesh KB (error %) | G-PCC octree, positions only, KB (error %) |
|---|---|---:|---:|---:|
| Bunny | 12 | 61.6 (0.0158) | 77.1 (0.0105) | 70.0 (0.0185) |
| Bunny | 14 | 69.3 (0.0043) | 91.4 (0.0026) | 96.6 (0.0046) |
| Bunny | 16 | 78.4 (0.0010) | 117.0 (0.0007) | not run |
| Armadillo | 12 | 290.7 (0.0154) | 425.2 (0.0115) | 256.4 (0.0184) |
| Armadillo | 14 | 317.0 (0.0042) | 448.7 (0.0029) | 384.8 (0.0046) |
| Armadillo | 16 | 357.2 (0.0010) | 500.7 (0.0007) | not run |

RSI5 is 1.25 to 1.5 times smaller than Draco's mesh mode (Edgebreaker, float positions and normals with Draco's
own quantisation) at the same bit setting, but its error at equal bits is about 1.5 times Draco's. Interpolating
each codec's curve (log size against log error) to equal surface error between 0.001% and 0.01%, Draco mesh is
1.21 to 1.40 times the size of RSI5 on the bunny and 1.36 to 1.43 times on the Armadillo; G-PCC octree
(positions only) is 1.19 to 1.39 times on the bunny and 0.93 to 1.20 times on the Armadillo. It decodes 4 to 8 times slower (bunny 151 against
26 ms; Armadillo 1.15 s against 0.16 s); a fast mode roughly halves that for up to 10% more bytes. Against the MPEG
G-PCC reference software (TMC13, octree, lossless on the stated grid, positions only while RSI5 also carries
normals) RSI5 is smaller at 14 bits and larger at 12 bits on the Armadillo. G-PCC's surface mode (trisoup) gives
4 to 16 KB at 0.16% to 0.32% error, a range RSI5 cannot reach, so no ratio is given.

**Generated shapes.** On smooth shapes of about 12,000 points that we generated (`node thread/rd_compare.mjs`),
RSI5 is 2 to 4 times smaller than Draco mesh on a sphere and a knot and 1.2 to 1.8 times on a sculpted mesh; with
real aerial colours 1.4 to 1.6 times; on a lidar height field laid out as a regular grid the two are level, with
Draco 5% to 6% smaller at 14 to 16 bits. These shapes flatter RSI5 and should not be quoted as the result.

**Against coders that also re-sample.** Draco keeps the given vertices and connectivity, so it is not a
like-for-like opponent. Two minimal coders of our own in the style of earlier work (`thread/resample_baseline.mjs`;
one radius per vertex of a subdivided icosahedron with butterfly prediction, and one height per cell of a grid)
are 1.2 to 1.7 times smaller than RSI5 at 16-bit positions on shapes laid out on their grids (sculpted mesh 13.7
against 23.3 KB; lidar grid 25.6 against 42.5 KB), while RSI5 is 6% to 18% smaller at 10 to 12 bits with real
colours. Those coders work only when the surface is a radial function or a height field; they cannot code the
knot. Most of RSI5's margin over Draco is therefore what any coder gains by not sending lateral coordinates and
connectivity.

**Prior work.** The principle is known. Normal meshes (Guskov, Vidimce, Sweldens and Schroder 2000) store one
scalar per vertex of a re-meshed surface; progressive geometry compression (Khodakovsky, Schroder and Sweldens
2000) argues that sample positions within the surface carry no geometry; progressive point set surfaces
(Fleishman, Cohen-Or, Alexa and Silva 2003) do the same for points without a mesh and are the closest single
paper; DuoDecim (Kruger, Schneider and Westermann 2005) re-samples points onto a fixed lattice; Ochotta and Saupe
(2004) code height fields over planes; the slot pattern is that of 4-8 subdivision (Velho and Zorin 2001);
displaced micro-meshes and MPEG V-DMC code scalar displacements over a subdivided base mesh. These were found by a
capped search and read as abstracts (links in `PAPER_NOTES.md`). What RSI5 adds is narrow: no base mesh,
parameterisation or connectivity; world-axis slots with free dead slots; an integer-exact decoder; output that is
directly renderable packets.

**Limits.** Two scans, no colour, one run each, 10-bit normals only, nothing coarser than 12-bit positions. No
published re-sampling codec has been run on the same data. The error measure does not penalise sparse sampling.
The scans and the G-PCC build are outside the repository (`thread/scan_cases.mjs` says where they come from).
Earlier figures in this report's history (5.2, 3.1 and 1.55 times against Draco mesh) used a handicapped Draco
setup and are withdrawn.

![One thread at 8%, 35% and 100% of its length](figures/fig-thread.png)

*Figure 5. One thread: the first 8% of the curve, the first 35%, and all of it.*

**Decoder speed (added 2026-12-26).** With WebAssembly SIMD the first-version decoder reads 12,000 points
in 22 to 49 ms (49 to 70 ms before) and 48,000 in about 200 ms; file sizes are unchanged and the rebuilt
binary is byte-identical. Draco mesh decodes 12,000 vertices in 7 to 9 ms, so RSI5 remains about 3 to 6
times slower to decode. Timings were taken while the browser was busy.

## 6. Related work and what is not new

Sources marked † are cited from memory or from search-result summaries and must be read in full before any
novelty claim is submitted.

- **Point-based surfaces.** Surface splatting [Zwicker et al. 2001; Botsch et al. 2005] has the same pass
  structure as Section 2.3. Implicit moving least squares [Kolluri 2005] and its robust variant [Öztireli
  et al. 2009] define the surface that Proposition 3 recovers in the small-phase limit. QSplat [Rusinkiewicz
  and Levoy 2000] and Sequential Point Trees [Dachsbacher et al. 2003] are progressive point orders.
- **Gabor kernels and phase.** Procedural phasor noise [Tricard et al. 2019] takes the phase of summed Gabor
  kernels for texture. Gabor-kernel scene representations (Gabor Fields†, 3DGabSplat†, 3D Gabor Splatting†),
  complex-valued splats for holography† and coherent sensing (Dirichlet splatting†), and metric-phase fields
  (PhaseSurf†) exist. 3D Gaussian splatting [Kerbl et al. 2023] is the nearest widely used relative.
- **Support functions.** GJK [Gilbert et al. 1988], GJK ray casting [van den Bergen 2004], Minkowski Portal
  Refinement [Snethen 2008], support tables on the GPU for collision
  ([Genesis support field](https://genesis-world.readthedocs.io/en/v1.2.1/_sources/user_guide/advanced_topics/support_field.md.txt)),
  the extended Gaussian image ([Horn](https://people.csail.mit.edu/bkph/papers/EGI.pdf)),
  3D Convex Splatting ([CVPR 2025](https://arxiv.org/abs/2411.14974)), convex decomposition
  ([CoACD](https://arxiv.org/abs/2205.02961)).
- **Curves over surfaces.** [Surface-Filling Curve Flows](https://dgp.toronto.edu/projects/surface-filling-curves/surface-filling-curves.pdf),
  [Connected Fermat Spirals](https://haisenzhao.github.io/CFS),
  [single-strip triangulation](https://arxiv.org/abs/cs/0405036).
- **Light.** Irradiance caching [Ward et al. 1988], reflective shadow maps [Dachsbacher and Stamminger 2005],
  surfel gathering [Bunnell 2005].

- **Ordering points for compression** (added 2026-12-24 from a literature survey; see the note below).
  Coding order as a compression tool goes back to [Devillers and Gandoin 2000]. Predictive point-cloud
  compression [Gumhold et al. 2005‡] and spanning-tree coding [Merry et al. 2006‡] build a prediction tree
  through the points and code residuals, which is the closest published relative of the thread in Section 5:
  the thread is the special case of a tree with no branches. Octree coding [Huang et al. 2006‡] is the
  standard geometry coder and is progressive by construction. For attributes, a Hilbert scan was measured to
  keep neighbours closer than Morton order, with 6.1% and 6.5% coding gains [Chen et al. 2022‡], and scan
  orders that take the attributes into account report gains of up to 2 to 9% over Morton [Yin et al. 2025‡].
  Our measured 4.5% gain of a colour-aware thread over 3D Hilbert (5.4% over Morton) on real splats
  (`thread/PACKET_ORDER.md`) confirms the same attribute-aware effect as [Yin et al. 2025‡]; Dual-Hilbert
  splat compression [Zhu et al. 2026‡] and adaptive-origin Morton (AOMO) [Chen et al. 2026‡] target the same
  boundary-jump problem. We benchmark directly against both an exact 3D Hilbert order and a branching
  minimum-spanning-tree coder [Merry et al. 2006‡] (Section 5).
- **Progressive streaming.** QSplat and Potree [Schuetz 2015‡] stream a hierarchy coarse to fine; octree
  differencing does the same for live scans [Kammerl et al. 2012‡]. For Gaussian splats, compression is
  surveyed in [Bagdasarian et al. 2025‡], a learned importance order gives any splat count as a prefix
  [Milef et al. 2025‡], and hierarchies are built in [Kerbl et al. 2024‡; Pan et al. 2026‡]. A prefix order
  used as level of detail is therefore established; what Section 5 adds is the measurement that a
  nearest-neighbour walk inside each level (or inside farthest-point levels) costs about 1% over one block
  while beating Morton and 3D Hilbert.
- **Other non-triangle renderers.** Surfels [Pfister et al. 2000], point set surfaces [Alexa et al. 2003],
  sphere tracing of implicit surfaces [Hart 1996], deformable radial kernel splatting [Huang et al. 2025‡],
  fast tight-footprint Gaussian splatting (FlashGS [Feng et al. 2025‡], RadSplat [Niemeyer et al. 2025‡]),
  and ray-traced Gaussian particles [Moënne-Loccoz et al. 2024‡; Xu et al. 2026‡] are the families a reviewer
  will compare against. Their published timings are against each other (NeRF or 3DGS), not against matched
  triangle rasterization, so our triangle comparisons have no direct counterpart there. Cone-traced
  displacement soft shadows [Halli et al. 2025‡] are adjacent to Section 4's silhouette penumbrae but rely on
  precomputed heightfield cones rather than convex support maps.
- **Perception.** Phase alignment across space and frequency was recently used to synthesise peripheral
  image detail that observers cannot tell from the rendered image [Kergaßner and Didyk 2026‡]. It is the
  nearest rendering work built on the phase model of [Morrone and Burr 1988], but it acts on the image, not
  on a 3D surface, and it is a result about observers, which this paper does not attempt.

‡ Found by a Consensus literature survey (2026-12-24); title, authors, venue and DOI checked against OpenAlex;
read as abstract or survey summary only, not in full. The survey reported no close match for: a surface as the
set where summed wave packets agree in phase; two-wavelength unwrapping applied to point-sample surfaces;
convex parts drawn from sampled support functions; soft shadow edges from a support function. A survey of
this kind sees only what its index returned, so this strengthens but does not settle the claims below.

**Not found in our searches** (about 15 searches a method, mostly summaries; "not found" is not "does not
exist"): a surface defined as the zero-phase set of summed wave packets with coherence as the existence
test; ripples as phase shifts of geometry-defining packets; smoke as the incoherent remainder of the same
sum; a renderer that draws convex parts directly from support-point images; Proposition 10 as stated; one
progressive file order serving as detail level, light cache and occluder set.

**Added 2026-12-27.** The methods of Sections 2.12, 3.1 to 3.4 and 4.6 are our versions of established ones,
named here from memory and not searched or read for this report (this also holds for the radiance cascades, sparse smoke grids and
screen-space subsurface blur of Sections 3.9 and 3.10): bounced light from grids of surface elements
and from voxel cone tracing; clipmaps and cascaded voxel or distance-field lighting; photon mapping for
caustics; ray-marched and screen-space fluid surfaces; Beer-powder cloud marching, froxel fog and multi-octave
scattering approximations; compute-shader point rasterisation and software rasterisation of very small
triangles. No novelty is claimed for any of them. What is ours is the measurement of where each is worth its
cost against a baseline doing the same job.

## 7. What each method is for

| | Costs | Gives without a separate system |
|---|---|---|
| Resonant surfaces | 0.55–1.10 ms static single shapes, 1.25–2.11 ms dynamic (shadows+GI), **3.49 ms** dynamic moving showcase at 1080p (many times triangle time); 166–174 MB of screen buffers (`f16` depth) | Level of detail by truncation, existence confidence, ripples, dissolve and smoke, distance query, light cache |
| Support maps | 2.5 to 9 times triangle time without shadows (0.25–0.48 ms on Hill Valley, 0.17 / 0.34 / 0.47 ms on `car` and 0.16 / 0.27 / 0.39 ms on 100 shapes for off / hard / soft shadows at 1280×800); convex parts only | Collider identical to the picture; two-sided soft penumbrae (`r >= 0.9995` vs 64-ray area light) without extra shadow rays; sums, blends and hulls as image arithmetic |
| One thread | Not a renderer; ~2× Hilbert sort time via KD-tree | Smaller packet/point/splat files (beating Morton and 3D Hilbert), progressive loading |
| Grid of surface elements (Sections 3.1 to 3.3; not one of the three methods) | 0.2 ms a frame for bounced light on Sponza in the browser, 4.3 MB; slower and less accurate than hardware rays on a still scene | Bounced light that follows moving parts and opened walls without ray-tracing hardware, in little memory |

Uses that follow from these properties and that we have not tested: displaying sensor data that is already
amplitude and phase (ultrasound, optical coherence tomography, sonar) with the coherence value as a
confidence map; lighting scanned point clouds without building a mesh; clearance checking where the picture
and the collider must not differ (robot grasping, surgical tools).

## 8. Future directions: modern GPU algorithms and proposed hardware architecture

All three methods above run slower than conventional triangles on current GPUs for one structural reason: modern
GPUs devote their fixed-function silicon (triangle setup, Hi-Z, ROP blending, texture filtering, RT BVH traversal)
to triangle rasterization and ray–triangle intersection. This section separates **what we have already adapted
for current GPUs** (measured in Sections 2–5) from **unbuilt software adaptations** and **proposed chip
architecture** (neither simulated nor fabricated).

### 8.1 Adapting real-time GPU rendering techniques

Six techniques borrowed from modern real-time engines are implemented and measured in this repository:
(1) perspective-exact oriented ellipsoid footprints for wave packets (following FlashGS [Feng et al. 2025‡]);
(2) `32×32` light-space 2D tile shadow binning (`buildShadowTiles`, cutting 100-shape hard/soft shadows `4.0–4.4×`
with zero pixel error); (3) specialized shadowless proxy pipelines stripping EPA register state; (4) an exact
`8×8×8` spatial grid for `SPREAD_FRAG` (`2.16×` faster GI spread with FP16 ULP equivalence); (5) a 5-tap
`tTex` `anyGlass` pre-check and refracted-`uBack` guard in `RESOLVE('draw')` (recovering `~0.30 ms` on `show`);
and (6) a **purpose-built compute-first tile-based WebGPU engine for Resonant Surfaces** (`resonant/engine.html`
and `resonant/compute-engine.js`, zero Babylon.js, zero fullscreen MRT stack).

**Measured prototype: compute-first tile engine (`resonant/engine.html`, 1920×1080, RTX 5080, alone on GPU).**
Unlike 3D Gaussian Splatting, which must run a per-frame GPU radix sort because alpha blending is non-commutative,
both Round 0 (`min(t)`) and Rounds 1–2 (complex wave summation) of Resonant Surfaces are **commutative and
order-independent**. The engine therefore projects packets once, assigns them to `16×16` screen tiles via linear
$O(M)$ atomic counting-binning (`csProject` + single-workgroup `csScan` + `csBin`, **0.03–0.09 ms total** with
zero radix sort), and executes Round 0, Round 1, Round 2, full-resolution dual-layer glass (tracking `(tOpaque,
tGlass)` simultaneously in FP32 registers with zero screen-door checkerboard artifacts), shadowed volumetric mist,
and GGX shading + 1024² FP32 shadow sampling inside one compute kernel (`csMain`) using `6 KB` of workgroup shared
memory (`BATCH = 64` packets) and FP32 registers. Multi-bounce global illumination runs purely in compute
(`csGiGather` at 1 workgroup per gatherer, **0.122 ms**, `2.8×` faster than Babylon's two-pass `giR`+`giA`, plus
an `8×8×8` spatial-grid `csGiSpread` in **0.058–0.098 ms**). Screen + 1024² FP32 shadow VRAM drops from **174 MB**
(Babylon.js MRT stack) to **12.0 MB (`14.5×` less)**. Repeating components remain natively instanced in VRAM as one
canonical packet buffer plus 64-byte `(R, t, s)` instance records (moving the bouncing ball in `show` uploads 320
bytes instead of 5.4 MB), and save/load end-to-end as binary `.rsi` (`RSI2`) files combining thread-ordered delta +
deflate canonical packets, 40-byte rigid instance tables, and sparse exact crease clip planes:

| Scene (1920×1080, full features) | Canonical / Logical pkts (inst) | Babylon MRT static / dyn | Compute tile static / dyn | `.rsi` (`RSI2`) size (B/logical pkt) | Triangles |
|---|---:|---:|---:|---:|---:|
| `cube` (sh) | 5,736 / 5,736 (1) | — | **0.393** / 0.663 ms | — | 0.004 ms |
| `figure` (sh + GI) | 8,708 / 8,708 (1) | 0.586 / 1.250 ms | **0.359** (`1.63×`) / **1.026 ms** (`1.22×`) | — | 0.006 ms |
| `knot` (sh + GI) | 15,488 / 15,488 (1) | 1.096 / 2.111 ms | **0.689** (`1.59×`) / **1.507 ms** (`1.40×`) | — | 0.008 ms |
| `c60` (sh + GI) | 28,301 / 28,301 (1) | 2.193 / 3.593 ms (35.7k) | **0.889** (`2.47×`) / **1.780 ms** (`2.02×`) | — | 0.010 ms |
| `show` (5 inst, sh + GI + full-res glass + mist) | 36,452 / 36,452 (5) | moving: 3.485 ms | **1.279** / **2.516 ms** (`1.39×`) | **189.3 KB** prog (`5.19`) / **174.3 KB** (`4.78`) | 0.010 ms |
| `arch8` (8 bldgs + floor, sh + GI) | 5,222 / 14,301 (9) | — | **0.889** / 1.516 ms | 31.3 KB prog (`2.19`) / 27.9 KB (`1.95`) | 0.016 ms |
| `arch64` (64 bldgs + floor, sh + GI) | **9,112 / 90,823** (65, `10×` less VRAM) | — | **1.403** / **2.775 ms** | **52.3 KB** prog (`0.575`) / **48.1 KB** (`0.529`) | 0.015 ms |

*Notes:* `RSI5` (`codec = 3`, default `14/10` precision + quantized `C2` crease clips, with automatic `RSI4` `codec = 2` fallback) shrinks `arch64.rsi` to **`17.5 KB`**
(`0.197 B/logical pkt`, `81.1×` vs `.rsp`) and `show.rsi` to **`41.7 KB`** (`1.171 B/pkt`, `13.7×` vs `.rsp`). Adding
exact workgroup-atomic `[tileMinT, tileMaxT]` **front-slab tile compaction** after Round 0 (caching slabs with
`≤ 64` packets directly in workgroup memory so Rounds 1–2 stream zero global VRAM), **adaptive backface cone
culling** in `csProject` (`0.35` on creased scenes with `gateCos = 0.77`, `0.55` on smooth curved scenes),
**post-convergence dominant-packet UV lookup with per-triangle UV clamping and alpha-cutout guard** (sampling
`atlasTex` once per converged pixel instead of inside the packet loop, eliminating Hill Valley's black trim-sheet
and cutout outlines while cutting UV lookup overhead from `+0.421 ms` to **`+0.010 ms`**), and GPU `csSharp` crease
clips on Hill Valley cuts 1920×1080 Gaussian frame times further to: **`show` `1.008 ms` static / `1.739 ms` dynamic**
(`0.951 / 1.686 ms` FastPoly; F32 `1.086 / 1.825 ms`; `holes 0.081%`, `surfRms 0.0889%`), **`arch64` `0.982 / 1.770 ms`**
(`surfRms 0.0494%`), `c60` `0.823 / 1.626 ms`, `knot` `0.534 / 1.167 ms`, `figure` `0.361 / 1.021 ms`, `cube` `0.259 /
0.440 ms` (`0.0000%` RMS), and **Hill Valley (`city`, 167,197 pkts, 101 textures at 512²) `1.36–1.40 ms` static /
`3.17 ms` dynamic** (`1.33 / 3.15 ms` FastPoly; `1.36 / 2.63 ms` with `progLod`; F32 `1.51 / 3.33 ms`; `0.062 ms`
pure-WebGPU textured triangles = `22×` static; 2k-ray accuracy `holes 2.04%`, `surfRms 0.159%`, zero black outlines).

![Compute tile engine showcase](figures/res-engine-show.png)

*Figure 5a. Pure-WebGPU compute tile engine (`resonant/engine.html?scene=show`): full-resolution dual-layer glass
in FP32 registers (no checkerboard), compute multi-bounce GI, shadowed volumetric mist, and exact crease clips at
1.28 ms static / 2.52 ms dynamic (1080p, 12.0 MB screen + shadow VRAM).*

![Instanced 64-building town loaded from 52.5 KB RSI2](figures/res-engine-arch64.png)

*Figure 5b. 64 instanced buildings (90,823 logical packets from 9,112 canonical packets = 854 KB VRAM) reloaded
from a 52.5 KB `.rsi` (`RSI2`) file with sparse exact crease clips (`0.579` bytes per logical packet, 1.40 ms
static / 2.78 ms dynamic at 1080p).*

**Additional GPU ablations in the compute tile engine (`resonant/compute-engine.js`, `resonant/engine.html`, 1920×1080, RTX 5080):**
- **GPU instance frustum culling (`csCullInst`):** Exact 4-plane + near/far bounding-sphere culling runs per instance before `csProject`. On a zoomed/panned view of `arch64` (`dist = 3.8`, `target = [2.2, 0, 1.8]`), it culls 25/65 offscreen buildings (`65 → 40`), nearly halves tile references (`4.99M → 2.59M`, preventing near-plane `az <= 1e-5` ellipsoid full-screen tile explosions), and speeds up resolve **`4.215 → 3.244 ms` (`1.30×`)** and total static frame **`6.384 → 5.369 ms` (`1.19×`)** at negligible cost when all instances are onscreen.
- **Screen-space progressive prefix LoD (`progLod`, `lodMinPx = 5.5`):** Exploits the progressive Poisson-disc packet ordering in each canonical slice by keeping a prefix `keepCnt` and scaling tangent width `st *= sqrt(N / keepCnt)` when projected packet spacing falls below `lodMinPx` pixels (capped at `1.45×` spacing on sharp-creased parts). On `show` (`dist = 3.1`), hero camera accuracy stays intact (`holes 0.081% → 0.000%`, `surfRms 0.0900% → 0.0910%`) while dynamic frame time drops **`2.547 → 1.932 ms` (`1.32×`)** via automatic prefix LoD in the 1024² shadow map. On `arch64`, dynamic time drops `2.737 → 2.512 ms` (`dist = 9.5`, `surfRms 0.050% → 0.064%`) and at `dist = 15` static drops **`0.855 → 0.660 ms` (`1.30×`)** and dynamic **`1.914 → 1.565 ms` (`1.22×`, `surfRms 0.045% → 0.079%`)** with unchanged `0.0001%` median error.
- **`shader-f16` split-SoA shared-memory tiles (`ProjEval16` 48 B + Round-0-only `ProjClip16` 24 B, `f32` `pos`/`phase`):** Cuts `evalSumAt` workgroup shared memory **`2.33×` (`7 KB → 3 KB`)** and eliminates per-packet divisions with identical 5,000-ray surface accuracy (`show` `0.1608%` RMS exact match; `cube` `0.0000%`; `c60` `0.4640%` vs `0.4651%`). On RTX 5080 Blackwell, GPU time is within `±1–2%` of `f32` (`c60` `0.879 → 0.869 ms`, `arch64` dyn `2.773 → 2.733 ms`, `show` dyn `2.496 → 2.492 ms`), confirming `evalSumAt` on Blackwell is SFU/ALU-bound (`exp`/`cos`/`sin`) rather than shared-memory-bandwidth-bound.
- **Negative empirical result — WebGPU `subgroups` quad-portal sharing in Support Maps (`wild/support-shaders.js`, tested and reverted):** We tested two subgroup-cooperative primary-ray strategies using `quadBroadcast` in `fsProxy` on RTX 5080 (`1280×800`): (1) parallel 4-lane silhouette diamond (1 parallel `sup()` per lane instead of 3–5 serial Phase-1 reads) and (2) leader-quad flat-face zero-lookup broadcast. Both regressed speed across all four scenes (`car` off `0.174 → 0.188 / 0.222 ms`, `bench` off `0.161 → 0.208 / 0.266 ms`, `torus` `0.090 → 0.102 / 0.139 ms`, `test` `0.053 → 0.059 / 0.080 ms`), and leader-quad broadcast degraded grazing cylinder rim accuracy (`tCyl` `surfRms 0.062% → 7.10%`). Root causes: WGSL subgroup uniformity forbids `quadBroadcast` after per-fragment hidden-depth `discard` (disabling early occlusion culling on `bench`), L1 texture cache already serves coherent 2×2 quad lookups cheaply, and serializing lane 0 doubles warp latency on curved surfaces. Reverted from the production shader.

**Negative empirical result — compact polynomial envelope + minimax `sincos` (`fastKernel` toggle in
`resonant/engine.html`):** We tested replacing the Gaussian `exp` + `cos`/`sin` in `evalSumAt` with a compact
cubic polynomial envelope $(1 - r^2)^3$ and degree-3 minimax `sincos` approximation. On RTX 5080 at 1080p, it
saved only **3–4%** on curved scenes (`figure` `1.026 → 0.99 ms`, `knot` `1.507 → 1.45 ms`), was slightly
**slower (+3%)** on sharp scenes where `sharp != 0` still branches, and nearly **doubled surface RMS error**
(`figure` `0.137% → 0.215%`, `knot` `0.086% → 0.137%`). Profiling indicates `evalSumAt` on Blackwell is bound by
tile-loop control flow and shared-memory loads rather than SFU transcendental throughput; simply skipping
`exp(sharp * dn)` when `abs(sharp) < 1e-4` keeps full Gaussian accuracy without paying the penalty. `fastKernel`
is left off by default.

Four further software adaptations are well-established on current GPUs and target the remaining measured
bottlenecks (**unbuilt**):

1. **Hi-Z cluster culling and screen-error prefix LoD (Resonant + One Thread).** Progressive `.rss` files already
   store coarse-to-fine levels; grouping packets into bounding-sphere clusters (analogous to Nanite cluster DAGs)
   and testing each cluster against a hierarchical-Z pyramid lets a GPU cull occluded clusters and pick each
   cluster's packet prefix by projected screen spacing ($\Delta_{\text{screen}} \approx 1\text{–}2$ px), eliminating
   over-drawing fine packets in the distance.
2. **Visibility-buffer rim-only support search and quad portal warm-starting (Support Maps).** In `wild/`, every
   covered pixel runs ~12 support lookups even deep inside flat or gently curved interiors. Rasterizing an
   inscribed or coarse polytope mesh into a visibility buffer and running the full portal search only on
   silhouette/rim tiles (where neighboring triangle normals or depths diverge)—or running 1 portal solve per
   `2×2` pixel quad and warm-starting the other 3 pixels from the converged `(A, B, C)` simplex—would cut per-pixel
   support reads by `3–4×` on interiors while preserving exact curved silhouettes.
3. **GPU-side shadow binning for support maps.** (The separable discrete Legendre transform proposed here
   earlier is superseded: Section 4.1 evaluates the transform by drawing the map's grid, which would also
   serve for orthographic shadow maps. Not built for shadows.) Moving `buildShadowTiles` to a compute shader would bring the `4×` shadow
   speedup of Section 4.3 to GPU-resident physics worlds (`wild/collide.html` at 256 bodies).
4. **LBVH / ReSTIR reuse for packet global illumination (Resonant).** `csGiGather` currently tests 64 rays
   against 384 discs linearly (`0.122 ms` in compute, `0.34 ms` in Babylon). Indexing the coarse discs in a 2-level
   LBVH or Morton-ordered BVH and applying temporal reservoir resampling (ReSTIR) would allow 4–8× more occluder
   discs without raising per-frame ray cost.

### 8.2 Proposed GPU hardware architecture (not built or simulated)

Even with the software adaptations above, these representations expose five structural mismatches with current
GPU silicon. The architectural additions below are **proposed research directions** directly motivated by the
bottlenecks measured in Sections 2–5; none have been taped out or cycle-simulated:

1. **Programmable tile-local on-chip accumulator with complex MAC (`cmac`).** Triangle rasterizers stream fragments
   through fixed-function ROP blend units backed by global DRAM/L2. Scatter-accumulate renderers (resonant wave
   packets, 3D Gaussian splatting, surfels) instead need many small overlapping footprints summed at one pixel
   before resolving once. Dedicated tile-local on-chip memory (`64–128 KB` per shader core cluster) wired directly to a
   fused FP32/FP16 complex multiply-accumulate instruction (`cmac`: $(a+bi) \mathrel{+}= w\,(c+di)$) and native
   tile-wide reduction/resolve would make multi-attribute wave accumulation register-speed rather than DRAM-bound.
2. **Fixed-function quadratic / ellipsoid footprint rasterizer.** Current GPUs only rasterize linear triangles,
   forcing every circular disc or oriented 2D ellipse to be wrapped in an oversized 2-triangle quad (wasting
   `~21–50%` of fragments outside the ellipse, and far more on grazing anisotropic packets). Adding a native
   conic/ellipsoid setup mode to the hardware rasterizer—evaluating $A x^2 + B xy + C y^2 + D x + E y + F \le 1$
   directly in the tile stamp generator—would eliminate quad overdraw and vertex-shader corner expansion for all
   splat- and packet-based renderers.
3. **Fused wave-packet SFU (`GABOR` / `CEXP`).** Resonant surfaces (and Gabor/phasor representations generally)
   are bottlenecked by evaluating $w = e^{-r_t^2 - r_n^2 + p d_n}(\cos\phi + i\sin\phi)$ per packet-pixel pair.
   Today's SFUs issue `exp2`, `cos`, and `sin` at 1/4–1/8 the throughput of FP32 FMA. A small fused table-lookup +
   piecewise-quadratic interpolation unit (`GABOR(r2, dn, phi) -> (w_re, w_im, w_env)`) running at half or full
   FMA rate would remove the primary ALU bottleneck of complex wave fields at modest die area.
4. **Convex Support Traversal Unit (CSTU) and hardware `TEXTURE_OCTAHEDRAL` TMU.** Just as modern GPUs added
   dedicated RT Cores for BVH traversal and ray–triangle tests, support-map rendering and GPU narrow-phase physics
   share one tiny inner kernel: bilinear lookup on an octahedral sphere map plus 2D simplex/portal/GJK/EPA updates.
   Three hardware features would bring support maps near triangle parity while accelerating physics simultaneously:
   - *Native `TEXTURE_OCTAHEDRAL` addressing in the TMU:* hardware octahedral folding with seam-aware border
     mirroring and full-rate FP32 bilinear filtering (avoiding the current 1/2–1/4 rate `rgba32float` filter path
     and manual shader `octEnc` ALU).
   - *Fixed-function Support Traversal Unit (CSTU):* a register-resident 3-vertex portal / 4-vertex GJK simplex
     stepper with a hardware 16-vertex 2D EPA scratchpad, executing `enter()`, `shadowPart()`, and `NARROW_GJK/EPA`
     off the general shader register file (eliminating the register-pressure spills measured in Section 4.3).
   - *Fine-grained intra-loop lane compaction:* evolved Shader Execution Reordering (SER) that compacts converged
     lanes *between* iterations of variable-length iterative loops (`enter`, `shadowPart`, `GJK`), eliminating the
     warp-tail latency where 1 grazing silhouette pixel holds 31 converged neighbors idle.
5. **Streaming prefix delta-zigzag DMA reconstructor.** Modern GPUs already include hardware LZ/GDeflate
   decompression engines (DirectStorage / RTX IO). Pairing a lightweight fixed-function bit-plane delta + zigzag
   prefix-sum filter onto that DMA engine would unpack thread-ordered `.rsz`/`.rss` packet streams directly from
   NVMe/network into GPU vertex/storage buffers at wire speed with zero CPU staging.

## 9. Reproducing

```
npm install
npm start
```

Open `http://localhost:8123` in Chrome or Edge with WebGPU. Demos: `resonant/`, `resonant/engine.html`, `wild/`,
`wild/collide.html`, `wild/sdf-baseline.html`, `thread/`. Each folder has a `CONCEPT.md` with every table in full
and the settings behind it. `thread/packet_order.mjs` and `thread/relational_compare.mjs` regenerate the
compression tables with Node. Each demo exposes its measurement functions on `window` (`rs`, `eng`, `wild`, `col`,
`sdf`); the accuracy and timing tables come from those functions, not from offline tools.

The pages of Sections 2.10 to 2.12, 3.1, 3.3, 3.4, 3.9, 3.10, 4.5 and 4.6 print their tables when opened with `?bench=1`
(add `&hideui=1` to hide the controls); the result is also left in `window.__BENCH_RESULT__` on the newer ones.
The Sponza pages need the Sponza model in `thread/external/sponza/`, which is not in the repository. The
native tests of Section 3.2 build and run with `native/dxr_bench/build_and_run.ps1` and
`native/dxr_crossover/build_and_run.ps1` on Windows with Visual Studio 2022 and a GPU with DirectX ray tracing.

## 10. Threats to validity

1. **One machine, one browser, one GPU.** Nothing was run elsewhere.
2. **Timer resolution.** Triangle baselines sit at or under the timer's step, so ratios against them are
   rough. Other tabs were sometimes using the GPU during side agents' runs.
3. **Self-measurement.** The same AI system wrote the code, the reference and the comparison. Support-map
   and thread numbers come from side agents and were mostly not re-run.
4. **Small samples.** The detail-level table rests on 290 to 660 rays a cell.
5. **Baselines.** We compared against triangles, exact intersection, and both unaccelerated linear-scan and
   proxy-bounded + `32×32`-tiled analytic SDF sphere-tracing baselines (`wild/sdf-baseline.html`), not against
   BVH-accelerated general SDFs, implicit MLS, surfel splatting, or 3D Gaussian splatting.
6. **Judged by eye.** Materials, mist, see-through, smoke, plasma, bounced light and glow have no reference.
7. **Models.** Mostly generated or simple shapes plus one imported production demo scene (Hill Valley, 352k
   triangles) and three real external point/splat datasets (`autzen_trim.laz`, `gs_Skull.splat`,
   `Halo_Believe.splat`); no rigged/animated assets or wide multi-asset benchmark suite.
8. **Prior work.** Searches were capped and read mostly as summaries. Items marked † or ‡ were not read in full.
9. **Perception.** The ideas come from perception research; nothing here tests perception, and no result
   relies on viewers. Section 2.9 is scored by published models only.
10. **Open faults and unbuilt proposals.** Up to 4.9% ray-along depth error on rays skimming a flat face in
    resonant surfaces (perpendicular surface error ≤0.184%); 1.84% of the figure's pixels missing; thread order
    has not been compared against splat-specific lossy formats (SPZ, SOG); the unbuilt software adaptations in
    Section 8.1 and the proposed hardware architecture in Section 8.2 have not been implemented, simulated, or
    fabricated.
11. **Comparisons at equal lighting** (Sections 2.11 and 4.5). The triangle baselines were written by the same
    agents as the methods they are compared with, run in WebGPU with ray tracing in shaders, and were not
    compared with a production engine or with hardware ray tracing. The lighting reference shares its surface
    points, probe grid and per-triangle colours with the triangle rows.
12. **The codec comparison.** `RSI5` was compared with Draco and G-PCC on two scans without colour, one run
    each, and with re-sampling coders we wrote ourselves, not published ones. Draco solves a harder problem
    (it keeps the given mesh). The 2 to 4 times figures come from shapes we generated.
13. **Work added on 2026-12-27** (Sections 2.12, 3.1 to 3.4, 4.6). The pages and their baselines were written
    by one AI agent and re-run once by another, which corrected several headlines; no person has checked the
    code. Several references are the home method's own definition (support functions, the fluid's kernel sum),
    so accuracy leads there are partly by construction. Flicker is measured on still or frozen scenes only.
    The cloud, fog, marching-cubes and triangle-ray baselines are our implementations, not an engine's. The
    native test is one scene on one GPU against our own hardware-ray renderer. The one engine baseline
    (Godot 4.8, Section 3.5) compares cost only, at default settings, with no accuracy figure.
14. **Work added on 2026-12-28** (Sections 3.8 to 3.11). One scene and one run for each test, scored on still pictures except
    where frames are named. Several control rows were made in temporary copies that are not in the repository. The finished
    scene of Section 3.11 has no accuracy figure, and its times come from one session.

## 11. Contributions

**Pryme8** conceived the project and its aim; asked the questions that led to each method (waves as
surfaces; two wavelengths and packets as level of detail; a single thread; collision, materials, smoke,
plasma and global illumination from the same data); rejected results that did not look right (edge
artefacts, blotchy and slowly settling light, bulbous plasma) and so set the acceptance bar; and decided
what to keep.

**Claude (Anthropic)** proposed the specific formulations (the complex wave sum with a soft-maximum weight,
phase lock, the grid-free passes and phase step, edge discs, the two-wavelength unwrapping, single-sum smoke,
the per-file-order light gathering, support-map rendering and the Legendre relation, the thread order);
wrote the propositions and proofs; implemented and measured everything; ran the literature searches; and
wrote this report. Side tasks (one thread, support maps, the packet-order experiment, the collision study)
were carried out by separate AI agents under the main session's briefs.

From 2026-12-24 a second AI agent, a different system working in the same repository, built most of the
engine and showcase code and all of the pages, baselines, references and native programs of Sections 2.10 to
2.12, 3.1 to 3.4, 4.5 and 4.6. The main session re-ran each of its benchmarks before recording a figure,
added control rows where a comparison looked unfair, and wrote the readings given here; where the two
disagreed the corrected figure is the one reported. A third AI agent reviewed claims and measures for the
codec work of Section 5.1.

An AI system cannot take responsibility for a publication. Responsibility for this report rests with the
human author.

## References

Entries without a link are given from memory and should be checked against the publication.

- Alexa, Behr, Cohen-Or, Fleishman, Levin, Silva. Computing and rendering point set surfaces. IEEE TVCG, 2003.
  [doi](https://doi.org/10.1109/tvcg.2003.1175093)
- Bagdasarian, Knoll, Li, Barthel, Hilsmann, Eisert, Morgenstern. 3DGS.zip: a survey on 3D Gaussian splatting
  compression methods. Computer Graphics Forum, 2025. [doi](https://doi.org/10.1111/cgf.70078)
- Basu, Varshney. Universal source coding of deep neural networks. arXiv:1804.02800, 2018.
- Botsch, Hornung, Zwicker, Kobbelt. High-quality surface splatting on today's GPUs. Point-Based Graphics, 2005.
- Bunnell. Dynamic ambient occlusion and indirect lighting. GPU Gems 2, 2005.
- Chen, Chou, Huang, Lai, Chi, Chen. Adaptive oct-origin Morton optimization (AOMO) for efficient point cloud
  compression. IEEE ICCE-Taiwan, 2026. [doi](https://doi.org/10.1109/icce-taiwan71481.2026.11652838)
- Chen, Yu, Wang. Hilbert space filling curve based scan-order for point cloud attribute compression.
  IEEE Trans. Image Processing, 2022. [doi](https://doi.org/10.1109/tip.2022.3186532)
- Dachsbacher, Stamminger. Reflective shadow maps. I3D, 2005.
- Dachsbacher, Vogelgsang, Stamminger. Sequential point trees. SIGGRAPH, 2003.
- Daugman. Uncertainty relation for resolution in space, spatial frequency, and orientation optimized by
  two-dimensional visual cortical filters. J. Opt. Soc. Am. A, 1985.
- Devillers, Gandoin. Geometric compression for interactive transmission. IEEE Visualization, 2000.
  [doi](https://doi.org/10.1109/visual.2000.885711)
- Feng, Chen, Fu, Liao, Wang, Liu, Hu, Xu, Pei, Li, Li, Sun, Zhang, Dai. FlashGS: efficient 3D Gaussian
  splatting for large-scale and high-resolution rendering. CVPR, 2025.
  [doi](https://doi.org/10.1109/cvpr52734.2025.02482)
- Gilbert, Johnson, Keerthi. A fast procedure for computing the distance between complex objects in
  three-dimensional space. IEEE J. Robotics and Automation, 1988.
- Gumhold, Karni, Isenburg, Seidel. Predictive point-cloud compression. SIGGRAPH Sketches, 2005.
  [doi](https://doi.org/10.1145/1187112.1187277)
- Halli, Saaidi, Satori, Tairi. Per-pixel displacement mapping using cone tracing. IRECOS, 2025.
  [doi](https://doi.org/10.15866/irecos.v20i2.27846)
- Hart. Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces. The Visual
  Computer, 1996. [doi](https://doi.org/10.1007/s003710050084)
- Huang, Lin, Sun, Yang, Lyu, Cao, Qi. Deformable radial kernel splatting. CVPR, 2025.
  [doi](https://doi.org/10.1109/cvpr52734.2025.02004)
- Huang, Peng, Kuo, Gopi. Octree-based progressive geometry coding of point clouds. Point-Based Graphics, 2006.
  [doi](https://doi.org/10.2312/spbg/spbg06/103-110)
- Jones, Palmer. An evaluation of the two-dimensional Gabor filter model of simple receptive fields in cat
  striate cortex. J. Neurophysiology, 1987.
- Kammerl, Blodow, Rusu, Gedikli, Beetz, Steinbach. Real-time compression of point cloud streams. ICRA, 2012.
  [doi](https://doi.org/10.1109/icra.2012.6224647)
- Kerbl, Kopanas, Leimkühler, Drettakis. 3D Gaussian splatting for real-time radiance field rendering.
  SIGGRAPH, 2023.
- Kerbl, Meuleman, Kopanas, Wimmer, Lanvin, Drettakis. A hierarchical 3D Gaussian representation for real-time
  rendering of very large datasets. ACM Trans. Graphics, 2024. [doi](https://doi.org/10.1145/3658160)
- Kergaßner, Didyk. It’s not just a phase: creating phase-aligned peripheral metamers. SIGGRAPH, 2026.
  [doi](https://doi.org/10.1145/3799902.3811056)
- Kolluri. Provably good moving least squares. SODA, 2005.
- Kovesi. Image features from phase congruency. Videre, 1999.
- Merry, Marais, Gain. Compression of dense and regular point clouds. Computer Graphics Forum, 2006.
  [doi](https://doi.org/10.1111/j.1467-8659.2006.00993.x)
- Milef, Seyb, Keeler, Nguyen-Phuoc, Božič, Kondguli, Marshall. Learning fast 3D Gaussian splatting rendering
  using continuous level of detail. Computer Graphics Forum, 2025. [doi](https://doi.org/10.1111/cgf.70069)
- Moënne-Loccoz, Mirzaei, Perel, de Lutio, Martinez Esturo, State, Fidler, Sharp, Gojcic. 3D Gaussian ray
  tracing: fast tracing of particle scenes. ACM Trans. Graphics, 2024. [doi](https://doi.org/10.1145/3687934)
- Morrone, Burr. Feature detection in human vision: a phase-dependent energy model. Proc. R. Soc. B, 1988.
- Niemeyer, Manhardt, Rakotosaona, Oechsle, Duckworth, Gosula, Tateno, Bates, Käser, Tombari. RadSplat:
  radiance field-informed Gaussian splatting for robust real-time rendering with 900+ FPS. 3DV, 2025.
  [doi](https://doi.org/10.1109/3dv66043.2025.00018)
- Öztireli, Guennebaud, Gross. Feature preserving point set surfaces based on non-linear kernel regression.
  Eurographics, 2009.
- Pan, Zhou, Zha. Learning differentiable hierarchies in 3D Gaussian splatting. CVPR, 2026.
  [doi](https://doi.org/10.1109/cvpr54509.2026.03815)
- Pfister, Zwicker, van Baar, Gross. Surfels: surface elements as rendering primitives. SIGGRAPH, 2000.
  [doi](https://doi.org/10.1145/344779.344936)
- Rusinkiewicz, Levoy. QSplat: a multiresolution point rendering system for large meshes. SIGGRAPH, 2000.
- Schuetz. Potree: rendering large point clouds in web browsers. Diploma thesis, TU Wien, 2015.
  [doi](https://doi.org/10.34726/hss.2015.27710)
- Skilling. Programming the Hilbert curve. AIP Conf. Proc. 707, 381–387, 2004.
- Snethen. XenoCollide: complex collision made simple. Game Programming Gems 7, 2008.
- Tricard, Efremov, Zanni, Neyret, Martínez, Lefebvre. Procedural phasor noise. SIGGRAPH, 2019.
- van den Bergen. Ray casting against general convex objects with application to continuous collision
  detection. 2004.
- Ward, Rubinstein, Clear. A ray tracing solution for diffuse interreflection. SIGGRAPH, 1988.
- Xu, Zhao, Sun, Mullia, Fei, Georgiev. Stochastic ray tracing for the reconstruction of 3D Gaussian
  splatting. CVPR, 2026. [doi](https://doi.org/10.1109/cvpr54509.2026.01773)
- Yin, Zhang, Yan, Zhang, Wang, Ma. Joint structure-texture scan-order for point cloud attribute compression
  using affine transformation. ACM TOMM, 2025. [doi](https://doi.org/10.1145/3729232)
- Zhu, Liao, Yu. Dual-Hilbert scan for efficient video-based Gaussian splatting compression. IEEE ISCAS, 2026.
  [doi](https://doi.org/10.1109/iscas66217.2026.11562266)
- Zwicker, Pfister, van Baar, Gross. Surface splatting. SIGGRAPH, 2001.
