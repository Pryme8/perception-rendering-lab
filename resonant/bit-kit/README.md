# Bit-Kit — Drop-In WebGPU `BitSurfelGI` & `BitMipVolumetrics`

Two standalone, zero-dependency WebGPU ES modules that drop on top of **any standard rasterized triangle renderer** (raw WebGPU or Babylon.js `WebGPUEngine`):

1. **`bit-surfel-gi.js` (`BitSurfelGI`)** — Multi-bounce dynamic-topology diffuse GI backed by a **`96 KB`** 2-level 64-bit brick occupancy bitfield (`128×64×96`) and a **`12 B/surfel`** `RGB9E5` oriented surface cache, baked into a 6-face `rgba16float` Ambient-Cube `probeTex` for O(1) 3-tap trilinear lookup in any triangle fragment shader. Wall breaches and moving colored boxes update the 64-bit bitfield on the GPU in `< 0.02 ms` with **zero BVH rebuild**.
2. **`bit-mip-volumetrics.js` (`BitMipVolumetrics`)** — Real-time multi-bounce clouds, smoke, mist, and fire backed by a **`16.25 KB`** 2-level 64-bit occupancy bitmask and a 4-level 6-face directional radiance mip pyramid (`8×` 14-cone Voronoi Henyey-Greenstein bounces + Mach-band-free `sqrt(tSun)` transmittance), depth-aware raymarched and composited directly over any scene's `sceneColorTex` + `sceneDepthTex`.

Live interactive playground (standard 15.9k-triangle sunlit ruin courtyard + `2048²` shadow map + both drop-in modules):
- `http://localhost:8123/resonant/bit-kit/index.html`
- Benchmark mode: `http://localhost:8123/resonant/bit-kit/index.html?bench=1`
- Clean viewport (no HUD): `http://localhost:8123/resonant/bit-kit/index.html?hideui=1`

---

## Quick Start: Raw WebGPU (~20 Lines JS + 5 Lines WGSL)

### 1. JavaScript Setup & Per-Frame Calls

```js
import { BitSurfelGI } from './bit-surfel-gi.js';
import { BitMipVolumetrics } from './bit-mip-volumetrics.js';

// Create both drop-in modules over your scene's world AABB
const bounds = { boundsMin: [-12, 0, -12], boundsMax: [12, 12, 12] };
const bitGI = await BitSurfelGI.create(device, {
  ...bounds,
  gridDim: [128, 64, 96],
  probeDim: [48, 24, 36],
  raysPerSurfel: 8,
  maxSurfels: 8192,
});
const bitVol = await BitMipVolumetrics.create(device, {
  ...bounds,
  volDim: [128, 64, 128],
  hgG: 0.65,
  bounces: 3,
});

// Voxelize ANY standard indexed (or non-indexed) triangle mesh once on load
bitGI.setStaticMesh(positionsFloat32, indicesUint32, colorsFloat32OrMaterialFn);
bitVol.setPreset('torch_smoke_plume'); // or 'sunlit_clouds' | 'volcanic_fire_ash' | 'courtyard_mist'

// Bind BitSurfelGI's 3 resources (probeTex, sampler, uniform) to @group(1) of your triangle pipeline
const giBindGroup = device.createBindGroup({
  layout: yourTrianglePipeline.getBindGroupLayout(1),
  entries: bitGI.getBindGroupEntries(0),
});

// Per-frame (inside your existing render loop):
bitGI.setBreachSpheres(activeBreaches);   // optional: instant GPU 64-bit wall carving
bitGI.setDynamicBoxes(movingColoredBoxes);// optional: instant GPU dynamic OBB bounce

const enc = device.createCommandEncoder();
bitGI.step(enc, { sunDir, sunColor, skyColor, skyBottom, bounceGain: 1.25, frameIndex });

// ... run your normal shadow map & triangle render pass into sceneColorTex (rgba16float) + sceneDepthTex (depth32float)
//     with pass.setBindGroup(1, giBindGroup) ...

bitVol.stepAndComposite(enc, {
  width, height, camera, sunDir, sunColor, skyColor, time,
  fireIntensity: 1.15, cloudDensity: 1.05, smokeAlbedo: 0.58, multiBounceOn: true,
  sceneColorTex, sceneDepthTex, outputColorTex: compColorTex,
});
// ... tonemap/blit compColorTex to your swapchain ...
device.queue.submit([enc.finish()]);
```

### 2. WGSL Fragment Shader Integration (5 Lines)

Embed `BitSurfelGI.WGSL_SAMPLE_SNIPPET` (defaults to `@group(1) @binding(0..2)`; call `BitSurfelGI.wgslSampleSnippet(group, baseBinding)` to relocate) and call `sampleBitSurfelGI(worldPos, worldNormal)` inside your existing PBR/Lambert shader:

```wgsl
${BitSurfelGI.WGSL_SAMPLE_SNIPPET}

@fragment fn fsMain(in: FragIn) -> @location(0) vec4f {
  let direct = evalDirectSunAndShadows(in.worldPos, in.worldNormal, albedo);
  let giIrradiance = sampleBitSurfelGI(in.worldPos, in.worldNormal); // O(1) 3-tap trilinear lookup
  let indirect = albedo * (1.0 / 3.14159265) * giIrradiance;
  return vec4f(direct + indirect, 1.0);
}
```

### 3. Letting Smoke, Fire and Scene Light Each Other

On their own the two modules do not see each other. Connect them once:

```js
bitVol.connectScene({ shadowMap: sunShadowDepthView, airView: bitGI.airView });
bitGI.connectMedium(bitVol.getMedium());
```

Then split the smoke step in two, in this order each frame:

```js
drawSunShadowMap(enc);
bitVol.stepLighting(enc, { ...volOpts, sunShadowMatrix, sunShadowBias: 0.002 }); // walls and boxes cut shafts
bitGI.step(enc, { ...giOpts, mediumId: presetNumber });                         // fire and smoke light the grid
drawScene(enc);
bitVol.composite(enc, { width, height, sceneColorTex, sceneDepthTex, outputColorTex });
```

In the surface shader add `BitSurfelGI.wgslMediumSnippet(1, 3)`, bind `bitGI.getMediumBindGroupEntries(3)`, multiply the sun by `sampleSmokeSun(worldPos)` and add `albedo / PI * sampleFireLight(worldPos, normal)`. Call `bitVol.clearMedium()` on frames without smoke.

- The shadow matrix maps world space to clip space with depth 0 to 1, nearer is smaller.
- Firelight comes from a 48 x 24 x 48 grid. Each cell looks at the flames along 4 by 7 lines, past walls, boxes and smoke, and keeps the direction, strength and colour of what it sees. A second fire far from the first would be merged with it.
- A quarter of the grid cells near walls and boxes refreshes each frame, a sixteenth of those in open air. Fire shadows are soft, and an object the light grid does not know of casts none.
- Against a reference that traces the scene's real triangles, the floor gets 0.84 to 0.86 of the torch's light and 0.97 to 0.99 of the volcanic fire's (four moments, one scene).
- Smoke behind a wall can still pass a little scattered light through the wall.
- `stepAndComposite()` still works for smoke on its own.

### 4. Units and Multi-Bounce Feedback

- `sunColor`, `skyColor`, `skyBottom` and `emissive` are **irradiance** (pi times radiance), and `sampleBitSurfelGI` returns irradiance, so the `1 / pi` above belongs there. If your renderer stores sky or emissive as radiance, multiply by pi first.
- `multiBounceFeedback` defaults to `1.0` (with an internal `min(alb, 0.92)` bounce-albedo cap to prevent runaway feedback on unit-albedo meshes). Pass a smaller value only if you want damped bounces.
- `emaAlpha` defaults to `0.02`: light is blended over about 50 frames. Opening a wall drops the old light at once; a change of sun, sky, `bounceGain` or number of boxes blends it out quickly; moving boxes keep it. `raysPerSurfel: 16` is steadier still. `dropHistoryOnChange: true` restores the old rule, which flickers around moving boxes.
- Checked against known answers with sky light only: exact on an open floor, zero in a sealed room with 0.4 m walls, 1% to 5% low in an open pit (3% to 4% low in an albedo-0.8 white pit at default `multiBounceFeedback: 1.0`), 17% low half a metre from a tall wall.

---

### 5. Moving Objects

The baked light texture belongs to the fixed scene. A surface that moves through open air should read the light there instead:

```js
const module = device.createShaderModule({ code: BitSurfelGI.wgslAirSnippet(1, 7) + yourShader });
// entries: ...bitGI.getAirBindGroupEntries(7)
```

`sampleBitSurfelAir(worldPos, normal)` returns irradiance, like `sampleBitSurfelGI`.

### 6. Shapes That Push the Smoke (`smoke-flow.js`)

```js
import { SmokeFlow, supportPoint } from './smoke-flow.js';
const flow = await SmokeFlow.create(device, { boundsMin, boundsMax });
bitVol.connectFlow(flow);

// each frame, before bitVol.stepLighting()
flow.setShapes([{ id: 'ball', kind: 'ellipsoid', center, axes, halfExtents: [1, 1, 1] }], dt);
flow.step(enc, { dt, time, presetId: bitVol.presetId });
bitVol.stepLighting(enc, { ...volOpts, bendSmoke: true });
```

- Kinds: `ellipsoid`, `box`, `capsule`, `cylinder`, `cone`, `octahedron`, with `round` and a blend between two kinds (`blendTo`, `blend`). At most 16 shapes. Keep the `id` of a shape the same from frame to frame: its speed comes from its last position.
- The smoke stays a formula. A 64 x 32 x 64 grid of air movement says how far each bit of it has been carried from where the formula puts it, and how much a shape has cleared away. Both fade back over `heal` seconds (3 by default). Smoke spread over more room gets thinner in proportion, so pushing never adds fire or smoke by more than about 1%.
- With no shapes and nothing left to fade, the pass is skipped and the picture is the same as without it.
- Cost measured on one RTX 5080: 0.06 ms with 12 pressure rounds, 0.03 ms without them; 5.8 MB.
- Limits: walls of the scene do not stop the moving air, the air grid's cells are 37.5 cm, so shapes under about half a metre hardly register, and the carried distance is capped at 4 m. It is a look, not a checked fluid simulation.

---

## Checked Against a Reference

`reference.js` follows light paths through the scene's real triangles and the same smoke field, with no grid and no cones. In a closed test with a known answer of 1 it averages 0.9997. Run it from the page's console:

```js
await bitKitDebug.score({ cams: ['hero', 'breach'], paths: 1536 })
```

RTX 5080, 320 x 200, one instant, plain diffuse colours. Brightness is the ratio of totals (1 is right); error is relative RMS.

| Bounced light on surfaces, no smoke | Before: brightness / error | Now |
|---|---:|---:|
| Courtyard from above | 0.70 / 0.41 | 0.97 / 0.12 |
| Inside the cloister | 0.52 / 0.56 | 0.97 / 0.14 |

| With smoke, both modules | Surfaces: from above / cloister | Smoke: from above / cloister |
|---|---:|---:|
| Mist | 0.96 / 1.00 | 1.00 / 1.32 |
| Clouds | 1.00 / 0.95 | 0.95 / none in view |
| Torch | 0.89 / 0.88 | 0.89 / 1.03 |
| Volcanic | 0.97 / 1.25 | 0.97 / 1.37 |

(Brightness only.) Known faults: smoke seen from inside the cloister is up to 37% too bright, dark smoke just above flames up to twice too bright, thin red lines where walls meet the floor. The fire rows are noisy, so read them as rough.

What the light grid needs from you: closed meshes. It drops surface samples that lie inside solid geometry and spends them on visible surfaces, and it can only tell inside from outside on closed shapes.

---

## Quick Start: Babylon.js (`WebGPUEngine`) Integration

Babylon.js `WebGPUEngine` exposes the underlying `GPUDevice` and lets you plug both modules into standard Babylon meshes and render targets:

```js
import { BitSurfelGI } from './bit-surfel-gi.js';
import { BitMipVolumetrics } from './bit-mip-volumetrics.js';

// 1. After awaiting engine.initAsync():
const device = engine._device; // underlying WebGPU GPUDevice
const bitGI = await BitSurfelGI.create(device, {
  boundsMin: [-12, 0, -12], boundsMax: [12, 12, 12],
});
const bitVol = await BitMipVolumetrics.create(device, {
  boundsMin: [-12, 0, -12], boundsMax: [12, 12, 12],
});

// 2. Feed static Babylon.js mesh geometry directly (world-baked positions & indices):
const merged = BABYLON.Mesh.MergeMeshes(staticMeshes, false, true);
const pos = new Float32Array(merged.getVerticesData(BABYLON.VertexBuffer.PositionKind));
const idx = new Uint32Array(merged.getIndices());
const col = merged.getVerticesData(BABYLON.VertexBuffer.ColorKind); // optional Float32Array
bitGI.setStaticMesh(pos, idx, (p, n, triIdx) => [0.72, 0.67, 0.57]);

// 3. Wrap BitSurfelGI's probeTex as a Babylon ExternalTexture or bind via WGSL ShaderMaterial:
//    In a WGSL ShaderMaterial (shaderLanguage: BABYLON.ShaderLanguage.WGSL), include
//    BitSurfelGI.wgslSampleSnippet(1, 0) and attach bitGI.probeTex / bitGI.probeSampler / bitGI._sampleUBuf,
//    or sample bitGI.probeTex inside a Babylon WebGPU custom material / render-pass hook.

// 4. Before scene.render(), advance BitSurfelGI on a WebGPU command encoder:
scene.onBeforeRenderObservable.add(() => {
  const enc = device.createCommandEncoder();
  bitGI.step(enc, {
    sunDir: [-0.73, 0.64, -0.24],
    sunColor: [4.2, 3.6, 2.75],
    skyColor: [0.36, 0.58, 1.02],
    skyBottom: [0.24, 0.19, 0.14],
    bounceGain: 1.25,
    frameIndex: engine.frameId,
  });
  device.queue.submit([enc.finish()]);
});

// 5. Composite BitMipVolumetrics after rendering your scene to an HDR RenderTargetTexture
//    with depth-stencil (in Babylon.js v9, extract underlying GPUTextures from
//    rtt.renderTarget._textures[0] and rtt.renderTarget._depthStencilTexture — BitMipVolumetrics
//    automatically creates a 'depth-only' view for depth24plus-stencil8 textures!):
engine.onEndFrameObservable.add(() => {
  const colorGpuTex = rtt.renderTarget?._textures?.[0]?._hardwareTexture?.underlyingResource;
  const depthGpuTex = rtt.renderTarget?._depthStencilTexture?._hardwareTexture?.underlyingResource;
  if (!colorGpuTex || !depthGpuTex) return;
  const enc = device.createCommandEncoder();
  bitVol.stepAndComposite(enc, {
    width, height,
    camera: {
      position: camera.position.asArray(),
      invViewProj: BABYLON.Matrix.Invert(camera.getTransformationMatrix()).m,
    },
    sunDir: [-0.73, 0.64, -0.24],
    sunColor: [4.2, 3.6, 2.75],
    skyColor: [0.36, 0.58, 1.02],
    time: performance.now() * 0.001,
    sceneColorTex: colorGpuTex,
    sceneDepthTex: depthGpuTex,
    outputColorTex: compGpuTex,
  });
  device.queue.submit([enc.finish()]);
});
```

> **Verification note:** Steps 1, 2, 4, and 5 above (`BABYLON.WebGPUEngine`, `engine._device`, `Mesh.MergeMeshes` → `BitSurfelGI.setStaticMesh` + `step`, `RenderTargetTexture` `rgba16float` + `depth24plus-stencil8` extraction, `BABYLON.Matrix.Invert(camera.getTransformationMatrix()).m`, and `BitMipVolumetrics.stepAndComposite`) were verified live against `node_modules/babylonjs` (`v9.40.0`) in headless Chromium WebGPU with `0` GPU errors and `12,845` composited volumetric pixels over a `256×256` RTT. Step 3 (attaching `bitGI.probeTex` inside a Babylon `ShaderMaterial` custom bind group) was not run in a separate Babylon material harness — only raw WebGPU WGSL integration was executed end-to-end.

---

## API Reference

### `BitSurfelGI` (`resonant/bit-kit/bit-surfel-gi.js`)

| Member | Signature / Purpose |
|---|---|
| `BitSurfelGI.create(device, options)` | Async factory. Options: `boundsMin`, `boundsMax`, `gridDim` (default `[128,64,96]`), `probeDim` (default `[48,24,36]`), `raysPerSurfel` (`4..16`, default `8`), `maxSurfels` (default `8192`). |
| `setStaticMesh(positions, indices, colorsOrFn)` | Area-weighted deterministic eval-surfel scatter + `128×64×96` 2-level 64-bit occupancy voxelizer + `12 B/surfel` cache. Accepts indexed or non-indexed meshes, per-vertex RGB, per-triangle RGB, or `(pos, nor, triIdx) => [r,g,b]`. |
| `setBreachSpheres(spheres)` | Up to 8 spherical breaches (`{ center, radius }` or `[x,y,z,r]`). Carves the `96 KB` 64-bit occupancy bitfield on the GPU with zero BVH rebuild. |
| `setDynamicBoxes(boxes)` | Up to 12 oriented boxes (`{ center, halfExtents, axes?, yaw?, pitch?, roll?, color, emissive? }`). Injected into occupancy + `1,152` dynamic `RGB9E5` micro-surfels. |
| `step(commandEncoder, opts)` | Runs `csBitUpdateDyn` → `csBitRelight` (+ `csBitRelightDyn`) → `csBitGiTrace` → `csProbeBake`, updating `this.probeTex` (`rgba16float`, `[PX, PY, PZ * 6]`). Options: `relightTurns` (default `4`: a quarter of the surface pieces re-lit a frame, all of them when a wall changes), `wallSpan` (default `1.6`: how fast old light goes when a wall opens; larger is steadier and slower), `sunDir`, `sunColor`, `skyColor`, `skyBottom`, `bounceGain`, `raysPerSurfel`, `frameIndex`, `emaAlpha`, `multiBounceFeedback`. |
| `getBindGroupEntries(baseBinding)` | Returns 3 `GPUBindGroupEntry` items (`probeView`, `probeSampler`, `sampleUBuf`) matching `WGSL_SAMPLE_SNIPPET`. |
| `BitSurfelGI.WGSL_SAMPLE_SNIPPET` | 15-line WGSL helper defining `sampleBitSurfelGI(worldPos: vec3f, worldNormal: vec3f) -> vec3f` at `@group(1) @binding(0..2)`. Use `wgslSampleSnippet(group, baseBinding)` to relocate. |
| `getStats()` | Exact tracked VRAM (`bitOccupancyKB`, `bitMetaTotalKB`, `surfelCacheMB`, `probeGridMB`, `totalVramMB`, `activeSurfels`, `cacheSurfels`, `occupiedCells`). |
| `destroy()` | Releases all GPU buffers and textures. |

### `BitMipVolumetrics` (`resonant/bit-kit/bit-mip-volumetrics.js`)

| Member | Signature / Purpose |
|---|---|
| `BitMipVolumetrics.create(device, options)` | Async factory. Options: `boundsMin`, `boundsMax`, `volDim` (fixed `[128,64,128]`), `hgG` (default `0.65`), `bounces` (default `3`, always odd; scattering carries on from the last frame, so many rounds a frame are not needed), `carryLight` (default on). Computes exact Voronoi 14-cone HG weights for any `hgG`. |
| `setPreset(name)` | Switches live procedural preset: `'torch_smoke_plume'`, `'sunlit_clouds'`, `'volcanic_fire_ash'`, or `'courtyard_mist'`. Throws on unknown name. |
| `stepAndComposite(commandEncoder, opts)` | Runs clear → volume generate + `16.25 KB` bitmask → 26-neighbor dilation → bitmask `sunTrans` (`sqrt(tSun)`) → 4-level 6-face directional pyramid × `bounces` 14-cone HG passes → depth-aware primary raymarch composited onto `outputColorTex` (`rgba16float` storage texture). Accepts `camera` with `position` + either `invViewProj` or `(forward, right, up, fovY, near, far)`. |
| `getStats()` | Exact tracked VRAM (`bitmaskKB`, `dilatedMaskKB`, `volFieldMB`, `pyramidMB`, `totalVramMB`, `preset`, `bounces`, `hgG`). |
| `destroy()` | Releases all GPU buffers and textures. |

---

## Measured Performance & VRAM (`?bench=1`)

Measured in headless Chromium (Dawn WebGPU, hardware `timestamp-query`, 3 interleaved rounds, median of 18 timed frames per mode per resolution) on the `15,916` static + `72` dynamic triangle courtyard with a `2048²` shadow map, `1` active wall breach, `6` dynamic colored crates, `BitSurfelGI` (`8` rays/surfel, `8,192` eval surfels, `68,062` cache surfels), and `BitMipVolumetrics` (`torch_smoke_plume`, `8` multi-bounce passes):

### GPU Frame Time (Timestamp Queries)

| Mode | `1280×800` Total (ms) | `1280×800` Marginal (ms) | `1920×1080` Total (ms) | `1920×1080` Marginal (ms) |
|---|---:|---:|---:|---:|
| `direct_tris_only` (baseline raster + `2048²` shadow) | `0.066` | — | `0.131` | — |
| `tris_plus_bit_gi` (`+ BitSurfelGI`) | `0.524` | **`+0.458`** (`0.426` GI) | `0.590` | **`+0.459`** (`0.393` GI) |
| `tris_plus_bit_vol` (`+ BitMipVolumetrics`, 8 bounces, older setting) | `1.114` | **`+1.048`** (`1.049` Vol) | `1.376` | **`+1.245`** (`1.245` Vol) |
| `tris_plus_both_modules` (both, lighting each other) | **`2.359`** | **`+2.293`** | **`2.621`** | **`+2.490`** |

These rows are one later run in the app's browser pane with the modules connected (timer steps of about 0.066 ms).

- Startup time (`bootMs`, including mesh build, watertight conservative voxelization, and all async pipeline compiles): **`1.36 s`** (`< 4 s`).

### Tracked GPU VRAM Breakdown

| Module | Component | Size |
|---|---|---:|
| **`BitSurfelGI`** | Live 64-bit brick occupancy (`128×64×96`) | **`96.00 KB`** |
| | Full bit-meta + prev-state + dirty mask | `439.50 KB` |
| | Surfel cache (`68,062` surfels × `12 B/surfel`) | `0.779 MB` |
| | 6-face `rgba16float` Ambient-Cube `probeTex` (`48×24×36×6`) | `1.898 MB` |
| | Eval surfels + spatial cell table + ping-pong irrad | `1.213 MB` |
| | Firelight and open-air light (`rgba16float`) | `2.344 MB` |
| | **`BitSurfelGI` Total** | **`6.666 MB`** |
| **`BitMipVolumetrics`** | 2-level 64-bit brick + coarse bitmask | **`16.25 KB`** |
| | 26-neighbor dilated brick mask | `16.00 KB` |
| | `128×64×128` volField + `64×32×64` sunTrans (`rgba16float`) | `9.000 MB` |
| | Ping-pong 4-level 6-face directional radiance pyramid | `13.711 MB` |
| | **`BitMipVolumetrics` Total** (with fire-light buffers) | **`23.251 MB`** |
| **Combined Stack** | Both drop-in modules together | **`29.917 MB`** |

### Verified GPU Ablation & Dynamic Topology Deltas (`1280×800`)

| Metric | Measured Value | What It Proves |
|---|---:|---|
| `giVsDirectRms` | `0.1923` | `BitSurfelGI` produces a strong, visible lighting lift over direct-only triangles. |
| `volVsDirectRms` | `0.2503` | `BitMipVolumetrics` visibly composites fire & smoke over the triangle frame. |
| `bothVsDirectRms` | `0.2799` | Combined stack visibly changes both shadowed architecture and air volume. |
| `mbVsSingleScatterRms` | `0.0925` | 8× (older setting) 14-cone Voronoi HG multi-bounce measurably differs from single scattering. |
| `breachGiLiftPct` | **`+39.7%`** | Blasting 4 wall breaches raises shadowed West Cloister GI luminance from `0.265` → `0.370` (after 160 frames) with zero BVH rebuild. |
| `crateColorBounceDelta` | `0.0457` RMS | Toggling the 6 dynamic colored crates injects measurable live color bleed into the GI buffer. |

---

## Limitations & Trade-Offs

- **Grid Resolution (`BitSurfelGI`)**: Occupancy & shadow rays run at the configured voxel grid (`128×64×96` over `24×12×24 m` = `18.75 cm` cells). Very thin geometry (e.g., `< 10 cm` curtains or railings) can leak or thicken slightly in indirect bounce; keep `boundsMin..boundsMax` tight around the play area.
- **Direct Light Model inside `BitSurfelGI`**: Cache surfels trace sun visibility through the `96 KB` bitfield (no external shadow map required). Point lights or emissive static meshes are not yet parameterized in `step()` (dynamic box `emissive` is supported).
- **Fixed Volume Grid (`BitMipVolumetrics`)**: Currently uses a fixed `128×64×128` density volume and `64×32×64` 4-level directional pyramid (`22.75 MB`), stretched to `boundsMin..boundsMax`. Custom user density fields require swapping the `csVolGenerate` kernel (currently 4 built-in procedural artist presets).
- **WebGPU Feature Requirements**: Both modules use `rgba16float` 3D storage textures (core WebGPU) and stay within default WebGPU limits (`<= 8` storage buffers/stage, `<= 3` storage textures/stage, `<= 16 KB` workgroup memory). GPU timing readouts in `index.html` use `timestamp-query` when available and gracefully degrade to `n/a` when absent.
