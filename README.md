# Video Upscaler

Restore progressive SDR footage locally. The default uses NomosUni SPAN for compression cleanup and blends it with a Lanczos resize of the source at 1080p. Temporal cleanup uses adjacent frames in still areas and backs off near motion and cuts. A fixed shadow curve lifts dim areas without per-frame exposure changes. The default adds no grain and keeps the original frame cadence.

## WebGPU playback app

Open `player/Start-Player.cmd` on Windows, or run the following from `player` with Node.js 22.12 or later:

```powershell
npm ci
npm run build
npm start
```

Open a local video in the player. **Enable upscale** switches between filtered and original playback while retaining the selected settings. **Anime4K · Playback detail** does both restoration passes before doubling, when the frame has fewer pixels. **Balanced** uses a lighter single restore and doubling pass. **A+A UL** uses the public [Anime4K WebGPU](https://github.com/Anime4KWebBoost/Anime4K-WebGPU) UL restoration and upscale stages with a second restore after enlargement. The resolution limit controls output size. The strength slider blends source texture into the result. Bilateral denoise, line darkening, and line thinning each have a switch. Enable **Compare with original** and drag the divider to compare both treatments of the same decoded frame. The player displays filter resolution, rendering latency, and skipped filter frames.

The player uses the browser's local file decoder and WebGPU. The video stays on the machine. The Windows launcher opens Chrome or Edge in a local app window and requests the high-performance GPU. In browsers without a WebGPU adapter, original playback remains available. Use `npm run preview -- --open` to open it in a regular browser tab. A browser test can be run with `npm run test:browser` while the preview server is running. Set `PLAYER_TEST_VIDEO` to a local sample path, or place `test4.mp4` at the repository root.

**ArtCNN · Clean lines (2×)** doubles anime luma with the ArtCNN C4F16 DS model and preserves the source chroma. Put the [official v1.6.2 shader](https://github.com/Artoriuz/ArtCNN/releases/download/v1.6.2/ArtCNN_C4F16_DS.glsl) at `models/ArtCNN_C4F16_DS.glsl` before building or running `Start-Player.cmd`. The weights stay local and the player uses half precision when the adapter supports it. **Edge clarity** lifts local edge contrast with a neighborhood limit. **Vivid SDR color** applies the project's SDR color and contrast curve. Both switches also work with the Anime4K modes and can be evaluated with the same-frame comparison slider.

Playback follows the decoded source cadence. A 60 fps input can present 60 source frames per second when the selected filter fits the GPU budget. The separate [RIFE workflow](#double-the-frame-rate) can prepare an interpolated 60 fps clip ahead of playback.

In the Chrome test on the GTX 1660 Ti, Playback Detail processed about 28 frames/s at 2868 × 2156 on `test4`. A+A UL processed about 9 frames/s at 2873 × 2160 on the same scene. Balanced processed 56 frames/s at a 1080p output on a separate native 60 fps excerpt. These are short playback measurements with the app's frame scheduling and browser decode active.

## Run on Windows

Source footage, rendered previews, and model weights are local files. Place your own footage in the workspace and put the models for your chosen mode in the `models` directory.

From this directory, with the project's existing virtual environment and local model weights:

```powershell
# Render five seconds of the original for a quick quality check.
.venv/Scripts/python.exe upscale_clip.py test.mov preview.mp4 --start 10.04 --duration 5

# Restore the whole clip.
.venv/Scripts/python.exe upscale_clip.py test.mov test_restored.mp4
```

For a new environment, install CUDA PyTorch as described in [requirements.txt](requirements.txt), then install the remaining dependencies with `python -m pip install -r requirements.txt`. The default weights are `models/4xNomosUni_span_multijpg.safetensors`. Use `--no-model` if you want to run without weights or a GPU.

Use at least five seconds for a visual comparison. Use the same excerpt and resolution on both sides when judging a finish.

## GPU playback filters

`playback_filter.py` runs one or more libplacebo shaders through FFmpeg and Vulkan. Repeat `--shader` to append shaders in order. `--finish vivid` applies the SDR color curve on the GPU and `--clarity` adds bounded local contrast. `--benchmark` times decoding and GPU filtering without an output encode. The measurements include initialization and exclude a player compositor.

```powershell
# Measure the rendering path without creating a video.
.venv/Scripts/python.exe playback_filter.py compressed_live.mp4 --shader models/playback-live.glsl `
  --finish vivid --clarity 0.75 --vulkan-device NVIDIA --benchmark

# Export the same stack for visual review.
.venv/Scripts/python.exe playback_filter.py compressed_live.mp4 enhanced_live.mp4 `
  --shader models/playback-live.glsl --finish vivid --clarity 0.75 --vulkan-device NVIDIA
```

### Train a small live-action shader

`train_playback_model.py` fits a 956-weight 2× luma CNN from 8-bit `yuv420p` clip pairs with matching frame timestamps. Create low-resolution clips by downscaling the reference to half width and height and encoding at the intended playback compression level. Use multiple sources or compression strengths through repeated `--pair LOW HIGH` options. The model predicts bounded detail corrections and exports a GLSL shader usable by libplacebo. Keep trained shaders under `models`.

```powershell
.venv/Scripts/python.exe train_playback_model.py models/playback-live.glsl `
  --pair compressed_live_train.mp4 live_train_master.mp4 --steps 3000
```

For animation, try the official [ArtCNN C4F16 DS shader](https://github.com/Artoriuz/ArtCNN/releases/download/v1.6.2/ArtCNN_C4F16_DS.glsl) as a playback filter. For a meaningful storage test, use footage held out of training. Compare a plain upscale and shader output from the same compressed stream with a similar-rate native-resolution encode. `evaluate_playback.py REFERENCE CANDIDATE ...` reports luma PSNR, edge RMSE, and temporal error. Measure storage bitrate on the compressed input streams. The review exports use their own encoding settings.

### Playback and storage check

These excerpts were held out of training. The half-resolution stream was encoded with AVC and used unchanged for the plain Lanczos resize and the GPU shader. The quality comparison used the original tonal balance.

| Excerpt | Half-resolution stream | Lanczos luma PSNR | Shader luma PSNR | Native encode at similar rate |
| --- | ---: | ---: | ---: | --- |
| `test3`, 6 seconds | 763.5 kbps | 35.52 dB | 35.56 dB, trained luma CNN | 34.46 dB at 767.8 kbps |
| `test4`, 5 seconds | 272.6 kbps | 35.37 dB | 35.33 dB, ArtCNN DS | 36.66 dB at 269.3 kbps |

On the GTX 1660 Ti, the live-action shader with Vivid and clarity measured 93.7 fps at 3832 × 1640. ArtCNN DS measured 28.5 fps at 2868 × 2156, and 80.1 fps at 1432 × 1076. These are decode and filter throughput measurements.

## Clearer definition by source type

Choose a profile based on the source. The profiles default to the original tonal balance and frame cadence. They leave still-area averaging and grain off so you can evaluate detail directly.

| Profile | Use it for | Processing |
| --- | --- | --- |
| `--enhance animation` | Low-resolution cartoons with ragged contours or noisy fills | Real-ESRGAN AnimeVideo v3 reconstructs linework at 4× before resizing to the requested height. |
| `--enhance live-action` | Older or visibly compressed live action | Real-ESRGAN General v3 cleans compression. The result is blended with a conventional resize to retain some original texture. |
| `--enhance hd-detail` | HD footage with real texture that needs better definition | Two luma frequency bands strengthen existing detail within the local source range. This mode uses no model and keeps native dimensions by default. |
| `--enhance adaptive` | Live-action footage that cuts between different lighting conditions | A shot analysis pass measures subject exposure and warm highlights before choosing local lighting, definition, and flame contrast. |

```powershell
.venv/Scripts/python.exe upscale_clip.py cartoon.mp4 cartoon_preview.mp4 --enhance animation --target-height 720 --start 1 --duration 5
.venv/Scripts/python.exe upscale_clip.py bench_5s.mp4 skating_preview.mp4 --enhance live-action --duration 5
.venv/Scripts/python.exe upscale_clip.py test3.mp4 hd_detail_preview.mp4 --enhance hd-detail --start 6.3 --duration 6
```

For live action, `--denoise-strength 0.25` interpolates the official weak and strong denoise checkpoints, as in [upstream Real-ESRGAN inference](https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py). Use 0 for the weak checkpoint or 1 for the strong checkpoint. `--ai-strength` separately controls how much of the rendered model output to blend in. For HD detail, use `--detail` to control the luma boost. Its default is 0.9.

Animation defaults to an output height of twice the source height within the 1080–2160 range. Sources taller than 2160 keep their height. `--target-height` overrides that choice, and `--target-height 0` exports at the model's full 4× scale. Output dimensions preserve the source display aspect ratio. On CUDA, exact integer downscales use area reduction before transferring the model output to the CPU.

Download the required checkpoints to `models` using these filenames. Both general checkpoints are needed for denoise strengths between 0 and 1.

| Checkpoint | SHA-256 |
| --- | --- |
| [realesr-animevideov3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth) | `B8A8376811077954D82CA3FCF476F1AC3DA3E8A68A4F4D71363008000A18B75D` |
| [realesr-general-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth) | `8DC7EDB9AC80CCDC30C3A5DCA6616509367F05FBC184AD95B731F05BECE96292` |
| [realesr-general-wdn-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth) | `1641F8C4464B9F097C9FDDA5589273713F67CF59F3D909E0BD688F0CEE269DCA` |

In a matched-size comparison, the animation profile cleaned up lettering on BigMP4’s public cartoon sample, and the live-action profile reduced blocking on the 480p skating sample. The live-action model softened some of the recorded skin texture on the HD close-up, so the HD detail profile is a better fit for that shot. On the test GTX 1660 Ti, the model previews used the existing automatic FP32 fallback. Use `--fp32` to start there directly if half precision overflows on your system.

## Anime4K shader presets

`anime4k_clip.py` runs the upstream [Anime4K shader chains](https://github.com/bloc97/Anime4K/blob/master/md/GLSL_Instructions_Advanced.md) through FFmpeg's `libplacebo` Vulkan filter. It offers the medium-size A, B, C, A+A, B+B, and C+A chains with optional `--darken-lines` and `--thin-lines`. Mode A+A repeats line restoration at a higher scale. Mode B uses a softer restoration pass, and Mode C denoises during enlargement.

Extract the GLSL files from the [Anime4K v4.0.1 release](https://github.com/bloc97/Anime4K/releases/tag/v4.0.1) into `models/anime4k`. Use an FFmpeg build with Vulkan and `libplacebo` enabled. `--vulkan-device NVIDIA` selects the matching GPU on a multi-GPU system.

```powershell
.venv/Scripts/python.exe anime4k_clip.py test4.mp4 anime4k_preview.mp4 --mode a+a --vulkan-device NVIDIA --start 9.3 --duration 5 --crf 13
```

For a custom chain, repeat `--stage` in the desired order. The CNN stages have `:m` and `:ul` variants. `auto-downscale` uses the upstream target-dependent fit shaders. `denoise` uses bilateral mean and `deblur` uses DoG. Each shader runs at its upstream processing hook.

This example uses UL for both restoration and both upscale stages, then applies bilateral mean. Remove the final `--stage denoise` to compare the same chain without that pass.

```powershell
.venv/Scripts/python.exe anime4k_clip.py test4.mp4 anime4k_ul_preview.mp4 `
  --stage clamp-highlights --stage restore:ul --stage upscale:ul --stage restore:ul `
  --stage auto-downscale --stage upscale:ul --stage denoise `
  --vulkan-device NVIDIA --start 9.3 --duration 5 --crf 13
```

## Multi-frame remaster

Use `--remaster` for footage with visible compression, soft moving edges, or unstable detail. RealBasicVSR estimates motion between nearby frames, aligns their features, and reconstructs an enlarged frame. This mode uses OpenMMLab's checkpoint trained without an adversarial loss. It keeps shadow lift, sharpening, and grain at zero by default. Use the preview to check faces and fast motion before starting a long render.

```powershell
.venv/Scripts/python.exe upscale_clip.py test.mov remaster_preview.mp4 --remaster --start 11.5 --duration 5 --crf 15
```

The model looks for [OpenMMLab's non-adversarial checkpoint](https://download.openmmlab.com/mmediting/restorers/real_basicvsr/realbasicvsr_wogan_c64b20_2x30x8_lr1e-4_300k_reds_20211027-0e2ff207.pth) at `models/RealBasicVSR-nogan.pth`. Its SHA-256 is `0E2FF2070A160BF19B26C194F82A0EE2CA8C6C4395A2BF927C768DE048F156C1`. The inference code uses PyTorch and the [OpenMMLab Apache 2.0 license](pipeline/LICENSE.openmmlab).

- `--window 8` sets how many frames are emitted before moving to the next overlapping window. A longer window reduces repeated context work and uses more memory.
- `--ai-strength 0.75` blends the model with a conventional resize. This can retain more texture in clean footage.
- `--tile 384` caps the size of a source region when VRAM is tight. The remaster selects tiles automatically for larger sources and retries with smaller tiles on CUDA memory errors.
- Reconstruction uses overlapping strips for the local 4x layers. Larger frames move saved backward features to system RAM to leave room for the active GPU computation.

The review clips use the original display aspect ratio and frame timing. Motion alignment can reduce compression artifacts and fine detail can still soften, particularly in dark faces and backgrounds. Results depend on the quality of the source master.

## Cinematic finish

`--finish cinematic` applies a fixed SDR tone curve and local contrast through the midtones. The curve keeps deep shadows and rolls off clarity near peak white. With a restoration model, the finish only strengthens texture where the model and source edges agree. It also limits broad luminance and chroma changes from the model to protect features such as skin tone and specular highlights. The same tone curve applies throughout the shot.

```powershell
.venv/Scripts/python.exe upscale_clip.py test2.mp4 cinematic_preview.mp4 --remaster --finish cinematic --start 15.6 --duration 5 --target-height 1440 --crf 13 --preset slow
```

Use `--finish original` for the original tonal balance. Pair `--finish cinematic` with `--no-model` for a fast grade audition. On a wide 1914 × 784 source the 1440p-height export is 3516 × 1440. For large sources, overlapping spatial tiles are feathered together before the final resize.

## Vivid color and contrast

`--finish vivid` deepens lower midtones, lifts brighter midtones, and gives muted colors more saturation. The curve rolls off near white and limits the color increase near the SDR gamut edge. The finish applies the same curve across frames and exports SDR video. Combine it with `--enhance hd-detail` for more definition and color at native resolution.

```powershell
.venv/Scripts/python.exe upscale_clip.py test3.mp4 vivid_preview.mp4 --enhance hd-detail --finish vivid --start 6.3 --duration 6 --crf 13
```

## Double the frame rate

Run `interpolate_clip.py` on a finished progressive SDR clip with a zero-based, constant-rate timeline. A 30 fps input becomes 60 fps. The script keeps the original frame positions, holds frames at detected cuts and the end, and copies the original audio. `--finish vivid` combines the color grade and interpolation before the final encode.

Download the Windows archive from the [RIFE ncnn Vulkan release](https://github.com/nihui/rife-ncnn-vulkan/releases/tag/20221029). Place `rife-ncnn-vulkan.exe`, `vcomp140.dll`, and the `rife-v4.6` model directory in `models/rife-runtime`. The script also uses FFmpeg. Use `--uhd` to select RIFE's mode for large frames and `--gpu` to select a Vulkan device when a computer has multiple GPUs.

```powershell
.venv/Scripts/python.exe interpolate_clip.py test4_animation_2x.mp4 test4_vivid_60fps.mp4 --finish vivid --uhd --crf 13
```

## Adaptive shot finish

`--enhance adaptive` uses the [RVM person matte](https://github.com/PeterL1n/RobustVideoMatting) to estimate subject exposure and distinguish warm highlights outside the subject. The analysis identifies cuts and uses median measurements to pick a fill and flame-detail strength per shot. It excludes isolated flashes from those measurements and preserves them during finishing. The matte limits fill and stronger sharpening to people. A mask based on hue and brightness controls the flame adjustment and rolls back part of the Vivid grade in strong flame regions.

The mode uses the same RVM weights as portrait mode and defaults to native dimensions with the Vivid SDR finish. `--finish original` disables the Vivid curve while keeping the local adjustments. It preserves the source frame timing and streams the original audio packets into the result.

```powershell
.venv/Scripts/python.exe upscale_clip.py test3.mp4 adaptive_preview.mp4 --enhance adaptive --start 6.3 --duration 6 --crf 13
```

## Faithful focus correction and method checks

For footage at roughly HD width with mild focus softness, start with native-resolution focus correction. It reverses part of an assumed camera blur, limits overshoot to the local source range, and preserves source chroma. The input and focus width determine the amount of sharpening.

```powershell
.venv/Scripts/python.exe upscale_clip.py test2.mp4 focus_preview.mp4 --deconvolve 1.15 --start 15.6 --duration 5 --target-height 1440 --crf 13
.venv/Scripts/python.exe benchmark_restoration.py test2.mp4 --start 15.9 --crop 790 162 384 320 --frames 10 --include-temporal
```

The benchmark adds known motion blur, focus blur, or downscaling and AVC compression to a source crop. It compares each recovery to those source frames. PSNR measures luma accuracy and edge RMSE measures gradient error. These controlled tests identify likely failure modes. Inspect the production shot before selecting a method.

The benchmark uses the [NAFNet GoPro width-32 weights](https://drive.google.com/file/d/1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj/view) in `models/NAFNet-GoPro-width32.pth`. SHA-256: `19394E6155D12EF6371D1D57496F87F0EC88F92BDFFA27C0792690722D5D1A5C`. The [NAFNet implementation](https://github.com/megvii-research/NAFNet) serves as a motion-deblur comparison. It added false cheek contours on the supplied film excerpt, so native focus correction is the better fit for that shot.

On a 10-frame `test2.mp4` crop with known focus blur, focus correction at 1.15 improved luma PSNR from 47.28 to 48.90 dB. On the half-size AVC test, Lanczos scored 38.14 dB and RealBasicVSR scored 31.57 dB. The severity and type of degradation matter more than which method has the highest advertised upscaling factor.

On the GTX 1660 Ti, the same three 480p RealBasicVSR outputs peaked at 2,724 MiB allocated with full-frame reconstruction and 756 MiB with strips. Their measured average pixel difference was 0.00000 at 8-bit scale. A separate three-input-frame native `test2` test fit in 1,633 MiB without spatial tiles. Peak memory varies with dimensions and window length.

## Portrait finish

Portrait mode uses a recurrent human matte to keep the subject in focus. It applies bounded sharpening to the subject and measures the source's local edge spread to limit added circular-aperture blur to background areas with evidence of existing softness. Sharp background edges and bright flame regions are protected. It preserves the source size by default and supports previewing individual shots.

```powershell
.venv/Scripts/python.exe upscale_clip.py test3.mp4 portrait_preview.mp4 --portrait --finish cinematic --bokeh 30 --detail 0.52 --start 6.2 --duration 5 --crf 14 --protect-box 46 354 232 69 --protect-box 1728 14 184 72
```

`--bokeh` controls the blur radius in source pixels. `--detail` controls the amount of subject sharpening. Repeat `--protect-box X Y WIDTH HEIGHT` to protect persistent light graphics such as logos. The optional cinematic finish applies modest midtone contrast and limits its clarity adjustment to the subject. Use `--finish original` for the original tonal balance.

For a shot with fire, `--flame-detail 0.90` adds local contrast and a highlight-protected midtone lift to the recorded flame. The mask uses warm bright regions outside the subject, so use the control for shots that contain fire. Preview a section with the crowd and flames using:

```powershell
.venv/Scripts/python.exe upscale_clip.py test3.mp4 selective_preview.mp4 --portrait --finish cinematic --bokeh 30 --detail 0.52 --flame-detail 0.90 --start 6.2 --duration 5.6 --crf 14 --protect-box 46 354 232 69 --protect-box 1728 14 184 72
```

Download the official [RVM MobileNetV3 TorchScript model](https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.torchscript) to `models/rvm_mobilenetv3_fp32.torchscript`. Its SHA-256 is `F01E0C9338B9A6A31B881EA6D4360D70C1E549701B3792E14C9ED88D6196C5A1`. The model comes from the upstream [Robust Video Matting project](https://github.com/PeterL1n/RobustVideoMatting).

| Control | Effect |
| --- | --- |
| `--ai-strength 0.35` | Keep more of the original texture. The default is 0.55. |
| `--no-model` | Use source-based temporal cleanup, lighting, detail, and resizing. |
| `--shadow-lift 0.05` | Lift dim areas a little more. Use 0 for the original shadow curve or a negative value to darken. |
| `--detail -0.15` | Slightly soften hard edges. The default is 0.15, with capped luma sharpening. |
| `--temporal 0` | Disable the three-frame still-area cleanup. |
| `--target-height 720` | Choose a smaller output for very soft footage. |
| `--model models/4xNomos8kSC.pth --fp32` | Try the sharper RRDB model at a higher render cost. |
| `--overwrite` | Replace an existing output after the render completes. |

Output is H.264 with square pixels and even dimensions. Audio keeps its original compressed packets. Use an MKV output if the input audio codec requires a more flexible container. Preview audio boundaries are rounded to whole packets. Frames with valid, unique source timestamps keep their timing to the output container's precision. Duplicate timestamps are nudged forward by one encoder tick.

Use the preview command before a long render. The source determines how much real texture can be recovered. Strong motion blur, clipped highlights, and heavily compressed faces can remain soft even at 1080p.

Run the regression checks with `.venv/Scripts/python.exe -m unittest discover -s tests`. The timing test generates a small fixture with FFmpeg.
