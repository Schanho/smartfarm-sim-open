# Render recipe: photoreal vegetation in Isaac Sim 5.1 (headless)

Measured on 2026-12-25: Isaac Sim 5.1.0-rc.19, Isaac Lab 2.3.2, RTX 5090 32 GB.
The card was shared with other jobs (about 97 % load) during all timings, so **times are upper bounds**.
Every statement is marked by its type where it matters: *measured* (numbers from images or timers), *seen* (judged by looking at the image), *assumed*.
Images: `docs/img/render_tests/` (not in the shared package; the numbers in the text do not need them).

## 0. Short version

```bash
# still image, path traced
bash run.sh render --usd out/scenes/x.usda --cams out/scenes/x_cams.json --mode pt --spp 256 --post 0.6 --out docs/img/x
# quick look (RTX Real-Time 2.0, about 5 s per camera after loading)
bash run.sh render --usd out/scenes/x.usda --cams front,close --mode rt --out /tmp/sfs/x
# overcast light as in our reference video
bash run.sh render ... --hdri kloofendal_overcast_puresky --sky-lux 25000
# class and instance masks
bash run.sh render ... --labels
```

```python
from sfgen import usd_materials as M
leaf  = M.leaf_material(stage, "/X/Looks/Leaf", "tex/top.png", "tex/bottom.png", normal="tex/n.png", roughness="tex/r.png")
fruit = M.fruit_material(stage, "/X/Looks/Fruit", "tex/fruit.png", normal="tex/fruit_n.png")
roof  = M.film(stage, "/X/Looks/Film")            # or M.glass
M.bind(mesh_prim, leaf); M.add_label(organ_xform_prim, "leaf")
```

| Question | Answer |
|---|---|
| Leaf | `SfLeaf` (own MDL, thin walled, separate back side, diffuse transmission) |
| Fruit | `SfFruit` (cheap) everywhere; `SfFruitSSS` only for path traced close-ups or pale fruit |
| Roof | `SfCover` (`film`, `glass`). Never OmniGlass, it blocks the sun |
| Stills | path tracing, 256 spp + OptiX denoiser, bounces 6 / 12 |
| Training | Real-Time 2.0, 16 environments 640x480: 136 images/s with all masks |
| Exposure | sunny 12.5 - 13.7 EV100, overcast 9.3 - 10.4 EV100, or automatic metering |

## 1. Renderer modes

| `--mode` | `/rtx/rendermode` | Note |
|---|---|---|
| pt | `PathTracing` | RTX Interactive, reference quality |
| rt | `RealTimePathTracing` | RTX Real-Time 2.0. Its settings are under `/rtx/rtpt/*`, not `/rtx/pathtracing/*` |
| rtl | `RaytracedLighting` | legacy mode. In Isaac Lab headless the readback shows that it is replaced by `RealTimePathTracing`. Do not use |

So the normal Isaac Lab TiledCamera already is Real-Time 2.0 (*measured* by reading the setting back).
The first start after a change of an MDL file compiles shaders for 80 - 150 s, later starts take 8 - 20 s.

## 2. Leaf (`1_leaf_backends.jpg`, `9_backlit_overcast.jpg`, `11_highlight_bleach.jpg`)

Columns in `1_leaf_backends.jpg`: SfLeaf, OmniSurface, OmniPBR, UsdPreviewSurface. Left PT, right RT. The lower picture looks up against the sky.

| Material | Light passes in PT | in RT 2.0 | Other back texture | PT ms per spp | RT ms per frame |
|---|---|---|---|---|---|
| **SfLeaf** | yes | yes | **yes** | 22.8 | 12.6 / 16.2 |
| OmniSurface thin walled | yes | yes | no | 26.6 | 16.3 / 16.9 |
| OmniPBR | no, dark | no, dark | no | 17.4 | 14.2 / 14.5 |
| UsdPreviewSurface | no, dark | no, dark | no | 19.7 | 14.1 / 16.0 |

1280x720, minimum over the frames, two rounds for RT. The RT differences are inside the noise. In PT, SfLeaf costs about 30 % more than OmniPBR.

- **MDL trap:** Real-Time 2.0 silently drops `df::diffuse_transmission_bsdf` inside `df::normalized_mix`. It works as
  `df::weighted_layer(weight 0.5, layer: transmission, base: weighted_layer(reflection))` (8 variants tested). Keep that form.
- `df::fresnel_layer` wants a float `ior`. A compile error shows as a pure red material; look for `comp error` in the log.
- `transmission_tint` = linear hemispherical transmittance. Presets in `usd_materials.py`: mature (0.085, 0.145, 0.026),
  young (0.155, 0.250, 0.045), old (0.060, 0.030, 0.006), petal 0.30. Tuned by eye on the reference photos, not measured on leaves.
  Too little blue (below about 0.02) gives neon lime when the sun is behind the leaf.
- `transmission` map: sRGB, veins darker, blade near white. It is multiplied with the tint. Visible veins in back light come from this map.
- Roughness map is centred on 0.5 (value times 2 multiplies the constant). Top 0.42, underside 0.65.
- Reflectance + transmittance of one side must stay below 1.

### Colours

sRGB values picked from the photos, and albedos that gave these colours in the render:

| Surface | Photo sRGB | Albedo (linear) to use |
|---|---|---|
| Leaf top | 73,92,62 to 98,120,95 | (0.045, 0.085, 0.035) |
| Leaf underside | 124,142,99 | (0.22-0.25, 0.29-0.34, 0.15-0.16) |
| Young leaf | 116,146,79 | texture |
| Petiole | 84,93,44 | texture |
| Ripe fruit | 173,29,13 (sun), 138,33,22 (shade) | (0.35-0.50, 0.012-0.016, 0.008-0.010) |
| Gutter | 182,180,173 lit, 185,194,199 wall | 0.62, never above 0.70 |
| Ground cover | 217,217,212; sunny 198,189,178 | 0.60-0.70 (*assumed*, looked right) |
| Substrate | 14,7,9 | 0.01-0.03 (*assumed*) |

## 3. Fruit (`2_fruit.jpg`)

From left to right: `SfFruit`, five parameter variants of `SfFruitSSS`, plain OmniPBR. Upper row PT, lower row RT.

- `SfFruit`: the diffuse part uses a softened normal (factor 0.45), a little red bleeds in at grazing angles, on top a gloss coat (roughness 0.16, weight 0.9).
  It looks nearly the same in PT and RT and needs no volume bounces. **Default.**
- `SfFruitSSS` wraps `OmniSurfaceBase`. It needs `/rtx/pathtracing/maxVolumeBounces = 64` (with 4 it is too dark) and in RT
  `/rtx/raytracing/subsurface/enabled = true`. Even then RT shows a dark grey shadow side. 1800x520, 128 spp: 1.06 s with 4 volume bounces, 2.9 s with 64.
  On red ripe fruit the gain is small (*seen*).
- Full Fresnel on the coat gives a grey rim against a bright sky, therefore it is limited to 0.40 at grazing angles.
- Seed pits: blur the normal map widely. Hard pits look like a raspberry.

## 4. Roof and walls (`3_roof_options.jpg`)

| Roof | Sunny floor | Shadows of the frame |
|---|---|---|
| none | about 13,000 nits | yes |
| OmniGlass thin walled, or any specular / glossy transmission | 3,000 - 5,500 nits, RT almost black | none, the sun is blocked |
| `SfCover` film | bright | yes, on the floor and on the film |
| `SfCover` glass | bright | yes |
| film + `primvars:doNotCastShadows` | as without roof | yes, but no light loss in the sheet and no shadows on it |

- `SfCover` lets the direct part pass as fractional cutout opacity; the rest is a scattering skin that glows in the sun.
  `film` direct 0.55 (total about 0.83), `glass` direct 0.86 (total about 0.89). total = direct + (1 - direct) x scatter transmission.
- One layer of polygons, no thickness, no second inner face. `/rtx/pathtracing/fractionalCutoutOpacity` must be true.
- RT 2.0 loses some thin frame shadows far from the camera.
- `clear_solid_glass` (OmniGlass) only for bottles and lenses.

## 5. Light

Calibrated with a white test plane and the `HdrColor` annotator (*measured*):

| Light | Rule |
|---|---|
| DomeLight | texture value x intensity = nits |
| DistantLight | illuminance on a plane facing the sun = **pi x intensity** (lux), whatever `angle` and `normalize` say. intensity = lux / pi |
| HDRI azimuth | column u (0..1) of the lat-long image lies at -360 u degrees from +X, counter clockwise, dome not rotated |
| `/rtx/sceneDb/ambientLightIntensity` | set 0. Isaac Lab presets use 1.0, that adds flat grey light |

| Weather | Sky | Sun |
|---|---|---|
| Sunny | `kloofendal_48d_partly_cloudy_puresky`, 18,000 lx horizontal without sun | 75,000 lx direct normal, elevation 47.9 deg, colour (1, .945, .87), angle 0.53 deg |
| Overcast | `kloofendal_overcast_puresky`, 25,000 lx | none |

The lux values are typical daylight values that I chose (*assumed*), not measured in the reference greenhouse.
The sun is cut out of the HDRI (`python -m sfgen.sky <file.hdr>` writes `<name>_nosun.hdr` and `<name>_sky.json`) and replaced by a DistantLight.
That gives sharp shadows and less noise than a sun inside the dome texture.

## 6. Exposure and tone mapping (`4_tone_mapping.jpg`)

nits = HdrColor x 0.907 x fNumber^2 / exposureTime (ISO 100), because HdrColor is already multiplied with the tone mapper exposure. For f/5 and 1/50 s the factor is 1134.

`--tone photo` (default, `sfgen/camera_post.develop`): own camera response made from the HDR image.
- Metering: the lower EV100 of "97th percentile becomes 0.95" and key 0.30. Paper white ends at sRGB 230 - 240 and does not clip.
- Luminance p95 / p99 of the renders 234-236 / 237-241. Video frames: p5 23-44, p50 70-125, p95 233-241, p99 238-244.
- Automatic white balance at 75 %.
- `bleach = 0.45`: very bright colours lose saturation as on a sensor. Without it leaves with the sun behind them become neon lime (`11_highlight_bleach.jpg`). The normal view does not change visibly.

Metered EV100: sunny front view 12.7 - 13.0, close-up 13.2 - 13.7, wide 13.7, aisle of the real scene 12.5; overcast inside 9.3 - 10.4; from below against the sun 10.7 - 10.8.

`--tone rtx`: tone mapper of the renderer, the only choice for TiledCamera. Mean difference to `photo` in 8-bit steps at the best exposure of each operator:

| Operator (`/rtx/post/tonemap/op`) | Difference | Best EV100 (photo was 12.95) |
|---|---|---|
| **1 linear** | **5.8** | 13.33 |
| 6 ACES (default) | 10.2 | 13.67 |
| 4 Hejl | 11.0 | 13.67 |
| 7 Iray | 11.2 | 13.00 |
| 5 Hable UC2 | 14.7 | 12.33 |
| 3 modified Reinhard | 15.2 | 12.67 |
| 2 Reinhard | 15.5 | 12.67 |

Use op 1 with `exposureTime 0.02`, `filmIso 100`, `fNumber = sqrt(0.02 * 2^(EV100 + 0.4))`. The default f/5 with 1/50 s equals EV100 10.3: about right for overcast light, 2.5 - 3 stops too bright for the sunny greenhouse (picture mean 250 of 255, completely white).

## 7. Path traced stills (`5_samples.jpg`)

1920x1080, strawberry bed, about 1.9 million quads. PSNR against 2048 spp (167 s).

| spp | with denoiser | PSNR | PSNR without denoiser |
|---|---|---|---|
| 64 | 2.9 s | 36.6 dB | 21.1 dB |
| 128 | 7.7 s | 38.9 dB | 25.1 dB |
| **256** | **23.3 s** | **41.7 dB** | 29.4 dB |

16 - 64 spp with denoiser smears the gloss between the leaf veins (*seen*). 64 is fine for a check, use at least 256 for a picture that is shown.

| max bounces / specular + transmission | Time | Mean nits | PSNR |
|---|---|---|---|
| 3 / 4 | 6.7 s | 4112 | 37.4 dB |
| 4 / 6 | 8.3 s | 4244 | 43.7 dB |
| **6 / 12** | 8.5 s | 4260 | 44.0 dB |
| 12 / 24 | 8.5 s | 4261 | 44.0 dB |

Real scene `strawberry_hero` (an earlier version), 256 spp: 1280x720 19.6 s, 1280x800 34 s, 900x1600 53 s. Process 4.8 - 7.3 GB of GPU memory, about 50 MB more for each additional small camera.
Lowering `totalSpp` does not restart the accumulation, a changed `maxBounces` does. `render_isaac.py` uses that between cameras.

Real-Time 2.0 at 1920x1080: 33 - 38 frames/s. PSNR to path tracing 20.4 dB after 4 frames, 23.3 dB after 64 (measured while the SSS fruits were still dark in RT, so the true value should be better). `10_real_scene_sun_pt_vs_rt.jpg` shows both side by side: same light, slightly fewer thin shadows and softer leaf gloss in RT. That sheet was made before the depth of field factor and the `bleach` step were added, so its RT close-up has no blur and both close-ups are too lime.

## 8. Training cameras (`6_tiled_camera_labels.jpg`)

`scripts/bench_tiled.py`, 640x480, test bed as `instanceable` reference, Isaac Lab preset "quality":

| Environments | Data | ms per step | Images/s | GPU memory |
|---|---|---|---|---|
| 1 | rgb, depth, semantic, instance | 50.2 | 20 | 6.1 GB |
| 4 | same | 52.4 (second run 48.5) | 76 (82) | 6.5 GB |
| 16 | same | 117.4 | 136 | 8.3 GB |
| 16 | rgb only | 98.0 | 163 | 8.0 GB |
| 32 | same as first row | 162 | 198 | 11.2 GB |

The row with 32 was measured with a camera that saw mostly sky; expect less. 16 environments stay below 10 GB of GPU memory.
Only rendering is timed (no robot, no physics contacts). The bed is one test bed, the full greenhouse is heavier.

```python
RENDER = sim_utils.RenderCfg(rendering_mode="quality", carb_settings={
    "/rtx/rendermode": "RealTimePathTracing", "/rtx/sceneDb/ambientLightIntensity": 0.0,
    "/rtx/post/tonemap/op": 1, "/rtx/post/tonemap/exposureTime": 0.02, "/rtx/post/tonemap/filmIso": 100.0,
    "/rtx/post/tonemap/fNumber": math.sqrt(0.02 * 2 ** (EV + 0.4)),       # EV 12.9 sunny, 10 overcast
    "/rtx/pathtracing/fractionalCutoutOpacity": True, "/rtx/raytracing/subsurface/enabled": True,
    "/rtx/rtpt/maxBounces": 4, "/rtx/rtpt/maxSpecularAndTransmissionBounces": 6})
```

Give the camera pose at spawn time (`OffsetCfg(pos, rot, convention="opengl")`). `set_world_poses_from_view()` after `sim.reset()` did not change the picture here; the reason was not investigated.

## 9. Labels

`M.add_label(prim, "leaf")` applies `UsdSemantics.LabelsAPI` with the instance name `class`. Works with plain usd-core and in Isaac Sim 5.1.

- Put the label on the Xform of the organ. Child meshes inherit it, also inside `instanceable` references.
- One Xform per organ gives one id per organ in the instance mask. A mesh that merges many leaves is one instance.
- TiledCamera: `data_types=["semantic_segmentation", "instance_segmentation_fast"]`, `colorize_semantic_segmentation=False`,
  `colorize_instance_segmentation=False`. Ids are int32, names are in `cam.data.info[key]["idToLabels"]` and `["idToSemantics"]`.
- `render_isaac.py --labels` writes `*_sem.png`, `*_inst.png` and json legends with pixel counts.
- The number of a class differs from camera to camera. Always go through the legend (`idToLabels`), never hard-code ids.
- Objects behind the film stay visible in the masks, the film does not hide them (*seen*).

## 10. Camera imperfections (`7_dof_post.jpg`)

- Depth of field: give `"aperture_mm"` (real lens opening) in the camera json: phone 2.2, RealSense D405 about 1, large camera about 10.
  USD focal length is in tenths of a scene unit, so in a metre stage the raw `fStop` is a big number (hfov 48, 10 mm: 404); the script computes it.
- **Real-Time 2.0 needs an fStop ten times smaller for the same blur** (*measured*: with the path tracing value nothing was blurred).
  The script divides by 10 in rt mode, also for a raw `"fstop"` in the json. With this 5 and 10 mm match path tracing, 2.2 mm stays almost sharp in rt at 0.5 m distance.
  Background sharpness (variance of the Laplacian) for 0 / 2.2 / 5 / 10 mm: pt 455 / 222 / 181 / 123, rt 560 / 480 / 207 / 107.
  A TiledCamera in a metre stage needs the same: `f_stop = focal_length / 100 / aperture_in_m` for rt. Not tried in a TiledCamera.
- `--post 0.6` adds blur, glow, vignetting, shot and read noise and sharpening. 1.0 looked slightly too strong.
- For training call `camera_post.imperfections(ldr, strength, seed)` on the TiledCamera image with random strength 0.2 - 0.8 (*assumed* range).

Camera json: `{"name": {"eye": [x,y,z], "target": [x,y,z], "hfov": 60, "aperture_mm": 2.2, "focus": 0.4, "ev": 12.9, "roll": 0, "res": [1280, 720]}}`. Only eye and target are needed.

## 11. Traps

1. Do not overwrite a USD, MDL or texture file while an Isaac process has it open; the process crashes.
2. A full GPU (other jobs) shows as "Out of GPU memory" or HydraEngine error 6. `run.sh render` waits in `scripts/gpu_run.sh` until enough memory is free.
3. `get_data()` is empty until `rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)` was called.
4. End scripts with `sys.stdout.flush(); os._exit(0)`.
5. `set_mdl_mode("copy")` copies the MDL files into `materials/` next to the asset, for an asset that must work outside this repository. Default `"ref"` stores a relative path to `sfgen/mdl`.
6. Blender and usdview do not read MDL. They get the UsdPreviewSurface fallback, which has no transmission.

## 12. Compared with the reference photo

`8_reference_vs_render_overcast.jpg`: `farm_video_001.png` next to `strawberry_hero` in the overcast light (*seen*).
Close: green of the leaves, white of the gutter and ground, dark substrate, contrast.
Different: the photo floor is slightly grey-green, the render floor slightly pink with more brown stains; the render shows sharper vein relief on the leaves, the photo is softer (video compression). The pale undersides in the photo have no counterpart in this camera view, compare them with `9_backlit_overcast.jpg`.
With the sun behind them the leaves glow yellow-green with visible veins, as in `farm_target_picture`.

## 13. What was tested, what was not

Tested, images looked at: `--mode pt` and `rt`, camera json, presets, `--sun el,az,lux`, `--exposure`, `--tone rtx`, `--post`, `--labels`, `--save-hdr`, both HDRIs, `bench_tiled.py` with 1, 4, 16 and 32 environments.
`set_mdl_mode("copy")` and `run.sh usd`: files are written with the right relative paths, the copy was not rendered.

Not tested: `--cams usd` and `auto`, `--keep-lights`, `dirt_tex` of `SfCover`, `opacity_tex` of `SfLeaf`, noise and vignetting of the renderer itself, DLSS modes against each other,
full greenhouse in a TiledCamera, comparison with a real RealSense picture (no reference picture was available, only our own phone photos).

Test scenes: `run.sh usd tests/make_render_testscene.py tex leaf bed fruit roofs cost` writes `out/render_test/`.
