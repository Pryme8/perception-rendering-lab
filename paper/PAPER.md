# Three perception-inspired alternatives to triangle rendering: resonant surfaces, support maps and one thread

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
   level of detail. Accuracy against the source mesh is 0.04 to 0.3% of model size; cost is 0.4 to 2.9 ms a
   frame, which is several times slower than triangles on static scenes.
2. **Support maps.** A convex part is an image of its farthest point in every direction. The image is drawn
   directly and is also the collider. Sums and blends of images are valid shapes. We show that the depth
   image of a convex body under parallel projection is the Legendre transform of its support function.
   Triangles remain 3 to 9 times faster.
3. **One thread.** A shape is one curve wound over the surface so that any prefix is the whole shape at lower
   detail. As a renderer it is point splatting; as a storage order for the packets of method 1 it reduces a
   packet from 16 bytes to 8.5.

None of the three beats triangles at drawing a static scene. Each makes something else cheap or free that
triangles need separate systems for. We state what is proved, what is measured, what is only seen, and what
is not new.

## 1. Aim and scope

**Stage of the work.** All three are at a very early stage of research and development: weeks of work, one machine, demos rather than
engines. The numbers here are a first measurement, not a ceiling. Where effort went into speed it paid quickly
(support maps went from 6.6 to 57 times slower than triangles to about 3 to 9; the resonant packet build for a
345,451-packet town went from 22.3 s to 0.24 s by moving to the GPU), and much is still untried, so further gains
in speed and capability look likely. They are not yet shown.

The human author's aim was rendering that comes closer to how people and animals perceive the world than
conventional renderers do. The methods borrow three ideas from perception research:

- Simple cells in primary visual cortex are well modelled by Gabor functions [Daugman 1985; Jones and Palmer
  1987]. The packets of method 1 are 3D Gabor functions.
- Features in images are perceived where frequency components agree in phase [Morrone and Burr 1988; Kovesi
  1999]. In method 1 a surface exists where the packets agree in phase.
- Vision is coarse to fine. Methods 1 and 3 order their data so that any prefix is a coarser whole.

These are analogies. We ran no perceptual experiment and make no claim about how perception works. The
defensible phrase is "perception-inspired".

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

GPU time per frame, all passes:

| | Grid march | Grid-free | Triangles |
|---|---|---|---|
| Figure, 1080p | 0.10 ms (+0.4 to 0.6 ms re-sum after any change) | 0.38 ms | under 0.07 ms |
| Knot, 1080p | 0.14 ms (+0.9 to 1.2 ms re-sum) | 0.82 ms | under 0.07 ms |
| Knot, 4K | 0.44 ms | 2.89 ms | not measured |
| Ball scene with shadows, 777×949 | not applicable | 1.47 ms | not measured |

Triangles: under the timer's resolution for 12,000 to 200,000 triangles and 1.1 ms for 2 million. Memory:
47 MB for the grid; 116 to 141 MB of screen buffers at 1080p for the grid-free path.

**A negative result.** Agreement between the two wavelengths cannot replace the confirm round. One round
plus agreement gives the same error as one round alone (cube RMS 0.092% against 0.033% with the confirm
round). Both waves share packets and weights, so they err together.

### 2.7 Limits

Surfaces closer than about $`\lambda/2`$ fuse. Rays skimming a flat face can be wrong by 3 to 5%. The figure
loses 2.6% of its pixels. One surface per pixel. No imported real-world model has been tested; all models
are generated in the demo or converted from simple meshes. No animation of characters.

### 2.8 Demonstrations, uses and a whole scene (added 2026-12-24)

All of these are scenes in the same demo (`resonant/?scene=<name>`), drawn by the path of Section 2.3 with the
shadows and gathered light of Section 3. Measured at 1280 by 800 on the one machine of Section 9.

| Scene (`name`) | What it shows | Measured |
|---|---|---|
| One sum, everything (`show`) | Curved and sharp-edged shapes, shadows, gathered light from a glowing ball, a glass ball, mist, and the ball finding the floor through the collision query, in one picture | 37,707 packets; all passes together 4.1 ms of GPU time (timestamp queries) |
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

Cost at 777×949: rays 0.26 ms, spread 0.22 ms. After the sky brightness was doubled, the packets whose light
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

GPU narrow phase: 4,096 pairs in 2.3 ms against 66 ms on the CPU, but 3.8 ms once results are read back,
and slower than the CPU below a few hundred pairs.

**Soft shadows from the outline.** With a lamp of angular size a, the ray to the lamp that misses a part still
passes its outline at some clearance c = max over directions e square to the ray of e . (x - s(e)), where s is the
part's support map. Seven lookups find c, and the lamp is counted as hidden in proportion to c / (a t), t being the
distance to the blocker. No extra rays are cast. Cost at 777 by 949: car 0.39 to 0.46 ms hard, 0.46 to 0.52 ms
soft; 100 shapes 0.79 against 1.25 ms. The soft edge lies outside the hard shadow only, parts combine by the
darkest, and the result was judged by eye with no many-ray reference.

**Sealed solids for scene files.** Grouping the town's triangles into 1,008 objects, voxelising each (32 on the
long side) and fitting hulls to the pieces gives 10,096 parts instead of 41,074, 83 MB of maps instead of 337, and
0.29 to 0.34 ms of GPU time instead of 0.82 to 1.13 (triangles 0.05 to 0.10 ms; lowest of five medians, noisy).
Missing pixels fall (3.40/1.26/5.86% to 2.03/0.88/0.87% in three views) but small depth errors above 0.05 units
about double in two views (5.7 to 11.4%), trees become lumps and window colours are lost. Flood fill from outside
does not seal open backs or floors; the gain comes from larger fitted hulls.

### 4.4 Assessment

A mesh sampled from the same support function also blends and sums vertex by vertex, and a fine enough hull
also collides where it is drawn. So the gain is not accuracy and not speed. It is that one fixed-size image
is the picture, the collider and the operand of shape arithmetic, with no proxy to choose or keep in step.
Concave shapes must be split into convex parts, and our splitter is crude (the torus gains 5.8% volume).
An unexplained thin arc of wrong pixels (0.4% of the image) appears in one close view of the 100 shapes.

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

| | Bytes a sample |
|---|---|
| Thread order, entropy estimate (bunny, 30,167 samples) | 4.06 |
| Same samples in random order, entropy estimate | 7.00 |
| Packet file today, fixed record | 16 |
| Packet file, current progressive order, delta + deflate | 11.1 |
| Packet file, thread order, delta + deflate | 8.5 |

The first two rows are estimates, not written files. The last three are files written by a script on a
sphere, a cube and a torus knot of about 12,000 packets. Prefixes of the thread order are slightly less
even than today's order (gap 1.60 against 1.55 of ideal); a farthest-point order is more even than both
(1.1 to 1.2).

![One thread at 8%, 35% and 100% of its length](figures/fig-thread.png)

*Figure 5. One thread: the first 8% of the curve, the first 35%, and all of it.*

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
  Our measured 3 to 5% gain of a colour-aware thread over Morton on splats (thread/PACKET_ORDER.md) is the
  same size of effect, so it is a confirmation and not a new finding. We have not yet compared against a
  Hilbert order or a branching prediction tree; both are the fair baselines and are owed.
- **Progressive streaming.** QSplat and Potree [Schuetz 2015‡] stream a hierarchy coarse to fine; octree
  differencing does the same for live scans [Kammerl et al. 2012‡]. For Gaussian splats, compression is
  surveyed in [Bagdasarian et al. 2025‡], a learned importance order gives any splat count as a prefix
  [Milef et al. 2025‡], and hierarchies are built in [Kerbl et al. 2024‡]. A prefix order used as level of
  detail is therefore established; what Section 5 adds is only the measurement that a nearest-neighbour walk
  inside each level costs about 1% over one block.
- **Other non-triangle renderers.** Surfels [Pfister et al. 2000], point set surfaces [Alexa et al. 2003],
  sphere tracing of implicit surfaces [Hart 1996] and ray-traced Gaussian particles [Moënne-Loccoz et al.
  2024‡] are the families a reviewer will compare against. Their published timings are against each other,
  not against triangles, so our triangle comparisons have no direct counterpart there.
- **Perception.** Phase alignment across space and frequency was recently used to synthesise peripheral
  image detail that observers cannot tell from the rendered image [Kergaßner and Didyk 2026‡]. It is the
  nearest rendering work built on the phase model of [Morrone and Burr 1988], but it acts on the image, not
  on a 3D surface, and it includes the observer study that our work lacks.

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

## 7. What each method is for

| | Costs | Gives without a separate system |
|---|---|---|
| Resonant surfaces | At least 5 to 12 times triangle time at 1080p (triangles are under the timer's step); 116 to 141 MB of buffers | Level of detail by truncation, existence confidence, ripples, dissolve and smoke, distance query, light cache |
| Support maps | 3 to 9 times triangle time; convex parts only | Collider identical to the picture; sums, blends and hulls as image arithmetic |
| One thread | Not a renderer | Smaller packet files, progressive loading |

Uses that follow from these properties and that we have not tested: displaying sensor data that is already
amplitude and phase (ultrasound, optical coherence tomography, sonar) with the coherence value as a
confidence map; lighting scanned point clouds without building a mesh; clearance checking where the picture
and the collider must not differ (robot grasping, surgical tools).

## 8. Reproducing

```
npm install
npm start
```

Open `http://localhost:8123` in Chrome or Edge with WebGPU. Demos: `resonant/`, `wild/`, `wild/collide.html`,
`thread/`. Each folder has a `CONCEPT.md` with every table in full and the settings behind it.
`thread/packet_order.mjs` regenerates the file-size table with Node. Each demo exposes its measurement
functions on `window` (`rs`, `wild`); the accuracy tables come from those functions, not from offline tools.

## 9. Threats to validity

1. **One machine, one browser, one GPU.** Nothing was run elsewhere.
2. **Timer resolution.** Triangle baselines sit at or under the timer's step, so ratios against them are
   rough. Other tabs were sometimes using the GPU during side agents' runs.
3. **Self-measurement.** The same AI system wrote the code, the reference and the comparison. Support-map
   and thread numbers come from side agents and were mostly not re-run.
4. **Small samples.** The detail-level table rests on 290 to 660 rays a cell.
5. **Baselines.** We compared against triangles and against exact intersection, not against implicit MLS,
   surfel splatting, sphere-traced distance fields or 3D Gaussian splatting.
6. **Judged by eye.** Materials, mist, see-through, smoke, plasma, bounced light and glow have no reference.
7. **Models.** Generated or simple; no scanned or production asset.
8. **Prior work.** Searches were capped and read mostly as summaries. Items marked † are unverified.
9. **Perception.** No perceptual experiment was run.
10. **Open faults.** 3 to 5% worst-case depth error on rays skimming a flat face (resonant surfaces); 2.6% of
    the figure's pixels missing; a thin arc of wrong pixels in one support-map view.

## 10. Contributions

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

An AI system cannot take responsibility for a publication. Responsibility for this report rests with the
human author.

## References

Entries without a link are given from memory and should be checked against the publication.

- Alexa, Behr, Cohen-Or, Fleishman, Levin, Silva. Computing and rendering point set surfaces. IEEE TVCG, 2003.
  [doi](https://doi.org/10.1109/tvcg.2003.1175093)
- Bagdasarian, Knoll, Li, Barthel, Hilsmann, Eisert, Morgenstern. 3DGS.zip: a survey on 3D Gaussian splatting
  compression methods. Computer Graphics Forum, 2025. [doi](https://doi.org/10.1111/cgf.70078)
- Botsch, Hornung, Zwicker, Kobbelt. High-quality surface splatting on today's GPUs. Point-Based Graphics, 2005.
- Bunnell. Dynamic ambient occlusion and indirect lighting. GPU Gems 2, 2005.
- Chen, Yu, Wang. Hilbert space filling curve based scan-order for point cloud attribute compression.
  IEEE Trans. Image Processing, 2022. [doi](https://doi.org/10.1109/tip.2022.3186532)
- Dachsbacher, Stamminger. Reflective shadow maps. I3D, 2005.
- Dachsbacher, Vogelgsang, Stamminger. Sequential point trees. SIGGRAPH, 2003.
- Daugman. Uncertainty relation for resolution in space, spatial frequency, and orientation optimized by
  two-dimensional visual cortical filters. J. Opt. Soc. Am. A, 1985.
- Devillers, Gandoin. Geometric compression for interactive transmission. IEEE Visualization, 2000.
  [doi](https://doi.org/10.1109/visual.2000.885711)
- Gilbert, Johnson, Keerthi. A fast procedure for computing the distance between complex objects in
  three-dimensional space. IEEE J. Robotics and Automation, 1988.
- Gumhold, Karni, Isenburg, Seidel. Predictive point-cloud compression. SIGGRAPH Sketches, 2005.
  [doi](https://doi.org/10.1145/1187112.1187277)
- Hart. Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces. The Visual
  Computer, 1996. [doi](https://doi.org/10.1007/s003710050084)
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
- Öztireli, Guennebaud, Gross. Feature preserving point set surfaces based on non-linear kernel regression.
  Eurographics, 2009.
- Pfister, Zwicker, van Baar, Gross. Surfels: surface elements as rendering primitives. SIGGRAPH, 2000.
  [doi](https://doi.org/10.1145/344779.344936)
- Rusinkiewicz, Levoy. QSplat: a multiresolution point rendering system for large meshes. SIGGRAPH, 2000.
- Schuetz. Potree: rendering large point clouds in web browsers. Diploma thesis, TU Wien, 2015.
  [doi](https://doi.org/10.34726/hss.2015.27710)
- Snethen. XenoCollide: complex collision made simple. Game Programming Gems 7, 2008.
- Tricard, Efremov, Zanni, Neyret, Martínez, Lefebvre. Procedural phasor noise. SIGGRAPH, 2019.
- van den Bergen. Ray casting against general convex objects with application to continuous collision
  detection. 2004.
- Ward, Rubinstein, Clear. A ray tracing solution for diffuse interreflection. SIGGRAPH, 1988.
- Yin, Zhang, Yan, Zhang, Wang, Ma. Joint structure-texture scan-order for point cloud attribute compression
  using affine transformation. ACM TOMM, 2025. [doi](https://doi.org/10.1145/3729232)
- Zwicker, Pfister, van Baar, Gross. Surface splatting. SIGGRAPH, 2001.
