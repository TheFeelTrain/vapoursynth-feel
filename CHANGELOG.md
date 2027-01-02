# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- BasedAA accepts `supersampler=False` to antialias at the input size without upscaling, matching `based_aa` and `feel_aa` with `supersampler=False`
- Grainer accepts the integers 0 to 4 for `type` as shorthand for `gauss`, `perlin`, `simplex`, `fbm_simplex`, and `poisson`, matching vs-noise and AddNoise

### Changed

- BM3D matches blocks as release 12 of the CPU plugin does, so its output changes slightly
  - The search goes on past a frame without any match
  - Blocks at an equal distance go by their time and position, also in a group that isn't full

### Fixed

- Recalculate no longer ends vectors slightly early at the bottom and right edges when reusing a super clip made for larger blocks
- AnalyseMany, Recalculate, and `feel_degrain` no longer refuse large motion searches on devices with lower resource limits
- Analyse, AnalyseMany, Recalculate, Degrain, and Compensate refuse a vector frame larger than the device can bind, with an error naming the frame

## [v2.1.1] - 2026-12-28

### Fixed

- DFTTest no longer fails to create on macOS (MoltenVK)

## [v2.1.0] - 2026-12-27

### Added

- 12 new filters and functions have been added
  - AddNoise, a GPU version of vs-noise. The noise step used inside of the Grainer filter without additional processing
  - Compensate, a GPU version of MVUtensils' filter that takes the vectors of AnalyseMany as well. The moved neighbors come in one clip for a temporal denoiser, or with `interleave=0` as separate clips
  - ContraDehalo, a GPU version of `vsrgtools.contrasharpening_dehalo` to restore sharpness after dehaloing
  - Median, a GPU version of zsmooth's filter with a radius of up to 3
  - Model, which runs ArtCNN's ONNX files like a vs-mlrt plugin. `vsfeel.Backend` uses it for vs-jetpack's `ArtCNN`
    - For NVIDIA cards, it uses matrix hardware acceleration (tensor cores) on both Linux and Windows. Note that RTX 20 cards require driver 615 or newer.
    - For AMD 7000 series cards and newer, matrix units are available on Linux only. Windows, older AMD cards, and other drivers use the ~20% slower standard version.
  - OcclusionMask, SADMask, SCDetection, and VectorLengthMask, GPU versions of MVUtensils' filters that also accept vectors from AnalyseMany
  - RemoveGrain, a GPU version of zsmooth's filter with all of its modes
  - `vsfeel.feel_clamp`, a GPU version of `vsdenoise.mc_clamp` that takes the motion vectors of `feel_degrain`
  - `vsfeel.prefilter_to_full_range`, a GPU version of vs-jetpack's function. `feel_degrain` now uses it for every curve, also when a preset such as QTGMC's sets `slope`
- FineDehalo accepts `thmi`, `thma`, `thlimi`, and `thlima` above 255 on float clips, matching vs-jetpack
- Grainer accepts the B and C of a bicubic filter in `sharp`, as in `sharp=[1/3, 1/3]`, matching `Bicubic(b, c)` in vs-jetpack
- Grainer accepts `scale` from 0.25 to 1, for each axis separately if needed, matching vs-jetpack

### Fixed

- EEDI3 and EEDI3H with `hp=1` no longer hang RTX 50 cards when a plane has certain odd sizes, such as the chroma of a 4:2:0 clip cropped to 1914 pixels
- NLMeans no longer hangs RTX 50 cards with `d=0`, `a=1`, and `s=7` on a 16-bit YUV444 or RGB clip with an `rclip`
- `feel_aa`'s built-in Prewitt edge mask matches `based_aa` up to the edge of the frame, and `show_mask` returns a full-range clip. In half floats, `show_mask` keeps the range of the source, as in `based_aa`
- `feel_aa` no longer ignores the settings of an edge detector, such as `Prewitt(multi=2)`
- `feel_degrain`'s error for `blksize=8` with the default `refine` says what to change
- FineDehalo's error for a `blur` above 7 names an argument that exists
- Grainer takes a flag for each side in `protect_edges`, such as `[1, 0]` or `[4096, 0]`, like vs-jetpack, instead of removing all grain
- EEDI3, EEDI3H, and EEDI3AA no longer slow down on 2160p clips on an RTX 4090. EEDI3 and EEDI3AA are up to 3.3x faster there, and `feel_aa` is 2.9x faster at 1080p
- FineSharp, ContraSharp with `fine`, and FineDehalo no longer round some samples differently on Windows compared to Linux

## [v2.0.0] - 2026-12-25

### Added

- Documentation at https://docs.thefeeltra.in/ has a page for every filter and function
- Over 20 new filters and functions have been added
  - AWarp, a GPU version of HolyWu's AWarp
  - AWarpSharp, a GPU version of `vsrgtools.awarpsharp`
  - BasedAA, a GPU version of `vsaa.based_aa` with NNEDI3 as the upscaler
  - ContraSharp, a GPU version of `vsrgtools.contrasharpening`
  - DebandDetailMask, a GPU version of `vsdeband.deband_detail_mask`
  - Deblock and DCTFilter, GPU versions of HolyWu's plugins of the same names
  - DeblockQED, a GPU version of `vsdenoise.deblock_qed`
  - DehaloAlpha, a GPU version of `vsdehalo.dehalo_alpha`
  - EdgeCleaner, a GPU version of `vsdehalo.edge_cleaner`
  - FineDehalo, a GPU version of `vsdehalo.fine_dehalo`
  - FineSharp, a GPU version of `vsrgtools.fine_sharp`
  - Grainer, a GPU version of `vsdeband.Grainer`
  - HQDering, a GPU version of `vsdehalo.hq_dering`
  - Hysteresis, a GPU version of the vapoursynth-hysteresis plugin
  - Retinex, a GPU version of `vsmasktools.retinex`
  - Super, Analyse, AnalyseMany, Recalculate, and Degrain, GPU versions of MVUtensils' filters
  - Unsharpen, a GPU version of `vsrgtools.unsharpen`
  - `vsfeel.feel_degrain`, a GPU version of `vsdenoise.mc_degrain`
- Bilateral at `fast=1` is about twice as fast and less exact, like vszip's Bilateral
- Repair supports all of zsmooth's modes `0-24` and vs-jetpack's `26-28`, and accepts `repairclip`, zsmooth's name for its reference clip

### Removed

- Every filter no longer accepts `device_id` and `num_streams`, which did nothing. GaussBlur still accepts `num_streams` because vs-jetpack 3.0.0 passes it. In Bilateral, the arguments after them move up two places for positional calls.
- EEDI3, EEDI3H, and EEDI3AA no longer accept `opt`, `ucubic`, and `cost3`, which did nothing. `vcheck` and everything after it move up three places for positional calls.
- GaussBlur no longer accepts a blur radius above 8191 (a `sigma` of about 2700)
- `vsfeel.feel_dehalo`, use `core.vsfeel.FineDehalo`
- `vsfeel.feel_sharp`, use `core.vsfeel.FineSharp`
- `vsfeel.feel_contrasharp` and its older name `vsfeel.feel_contrasharpening`, use `core.vsfeel.ContraSharp`
- macOS x86_64 wheels, because VapourSynth R83 drops GPU API support there

### Changed

- Most filters are significantly faster, depending on the GPU and the settings:
  - EEDI3, EEDI3H, and EEDI3AA 2.8x to 17x, and up to 24x on Turing, especially without `mclip`
  - WNNM 2.5x to 8x, especially with `group_size` above 8
  - NLMeans 2x to 4x on NVIDIA GPUs and 4x to 9x on AMD GPUs
  - BM3D 1.5x to 2.3x on NVIDIA GPUs, up to 4.7x on Turing, and 1.2x to 1.7x on AMD GPUs
  - DFTTest 1.7x to 5x, especially with `sosize` above 8
  - NNEDI3 1.6x to 3.6x
  - GaussBlur 1.4x to 3.2x
  - Deband 1.1x to 2.5x on NVIDIA GPUs, and up to 1.8x on AMD GPUs at 4 or more rounds
  - Box 1.2x to 2x at half size
  - Repair 1.1x to 1.3x on NVIDIA GPUs
- The license is now the GPL, version 3, because many filters are based on GPL filters. Versions up to 1.5.1 were released under the MIT license, which still applies to the plugin's own code in them, but not to the code and data they contain from other projects. `THIRD-PARTY-LICENSES` lists those.
- `feel_aa` uses Bilateral with `fast=1`, which makes it up to 7% faster without a visible difference
- EEDI3, EEDI3H, GaussBlur, NLMeans, and WNNM use less VRAM
- EEDI3, EEDI3H, and EEDI3AA compute one frame instead of up to eight for a seek, so scrubbing is faster
- BM3D, WNNM, NNEDI3, EEDI3, EEDI3H, EEDI3AA, and GaussBlur start up to 5x faster the first time on a GPU, before its driver has cached them
- WNNM is closer to vszip with a `group_size` up to 16. The other filters above change only by rounding.
- BM3D picks the same blocks on every NVIDIA GPU, which changes small patches of the output on Turing, Ampere, and Ada
- NNEDI3 is more exact in 16-bit float, and works on GPU drivers without 32-wide subgroups

### Fixed

- Half-float output rounds to nearest even on NVIDIA GPUs instead of truncating, and Deband no longer turns a finite half-float sample into infinity
- Box no longer shifts subsampled chroma against luma on clips with left, top, or bottom chroma location
- EEDI3, EEDI3H, and EEDI3AA apply `mclip` to the right part of the chroma planes on 4:2:0 and 4:2:2 clips
- WNNM at `radius=0` picks the same blocks as vszip when several match equally well, and no longer spreads NaN or infinite samples to distant parts of the frame
- BM3D with `radius` above 0 no longer fails every later frame after one frame fails or after a seek, and returns to full speed after seeking backwards
- BM3D works through vs-jetpack 3.0's `backend=vsfeel.Backend`
- DFTTest rejects `slocation`, `ssx`, `ssy`, and `sst` curves that do not start at frequency 0, which corrupted the output
- DFTTest and WNNM no longer free GPU memory that earlier frames still read when a frame fails right after running short of VRAM
- EEDI3, EEDI3H, EEDI3AA, and WNNM no longer depend on driver behavior that Vulkan does not guarantee, which could have caused wrong output or a hang
- NLMeans no longer turns single pixels black with `wref=0`
- NLMeans with a very large search no longer risks a driver reset on slower GPUs
- Deband handles differences of exactly `threshold` correctly, which matters for some thresholds in video that was once 8-bit
- Deband and Repair no longer reject per-plane values for planes the clip does not have
- `vsfeel.NNEDI3` no longer fails when it scales a clip with chroma, and stays on the GPU at every size
- `with vsfeel.Backend():` works with vs-jetpack functions that merge the result with a CPU clip, such as `decrease_size` and `dehalo_alpha`. Bilateral and GaussBlur return a CPU clip there if they get one, which costs an extra download

## [v1.5.1] - 2026-12-03

### Changed

- Rename `vsfeel.feel_contrasharpening` to `vsfeel.feel_contrasharp` just to make it a little shorter

## [v1.5.0] - 2026-12-03

### Added

- `core.vsfeel.Deband`, matching placebo's deband but with per-plane `iterations`, `threshold`, `radius`, and `grain`
- `core.vsfeel.Repair`, matching zsmooth's Repair for modes `1-4` and `11-14`
- `vsfeel.feel_contrasharpening` and `vsfeel.feel_sharp`, GPU versions of `vsrgtools.contrasharpening` and `vsrgtools.fine_sharp`
- `vsfeel.feel_dehalo`, a GPU version of `vsdehalo.fine_dehalo`
- Box accepts upscales as well as downscales

### Changed

- Bilateral, GaussBlur, DFTTest, and WNNM are faster on NVIDIA GPUs (about 39%, 25%, 9%, and 5% faster respectively on an RTX 5060)
- DFTTest uses about 67 MiB less VRAM per frame at 1080p
- NLMeans reuses its temporal window across frames, up to 3% faster and uses less VRAM
- BM3D, WNNM, and DFTTest share one VRAM budget across instances in the same script

### Fixed

- WNNM still creates when its temporal cache does not fit, running without it instead of failing


## [v1.4.0] - 2026-11-23

### Added

- BM3D accepts a `matrix` argument to set the color matrix instead of deriving it from the clip's resolution

### Changed

- Most filters are much faster on NVIDIA GPUs, measured on an RTX 5060:
  - WNNM about 6.5x
  - Bilateral about 4x
  - GaussBlur about 3x
  - NLMeans, DFTTest, and NNEDI3 about 2.5x
  - EEDI3 and EEDI3AA about 1.7x
- GaussBlur is up to 6x faster at sigmas between 2 and 10, and EEDI3 and EEDI3AA are up to 45% faster at 2160p
- Bilateral is 2.1x faster at very large radii, and Box is up to 40% faster when only one dimension is scaled
- DFTTest is up to 13% faster at `sosize` 8 and below and about 3% faster at defaults, NLMeans is 5-7% faster across search radii, and both are faster on GPUs with smaller memory caches
- WNNM is about 8% faster at `radius=0` and about 5% faster at higher radii
- BM3D, EEDI3, EEDI3H, EEDI3AA, NNEDI3, and WNNM use less VRAM for the same output
- Filter creation is faster when a script makes many filters
- BM3D matches bm3dvk2's color handling, filtering RGB input in the opponent color space

### Fixed

- All filters reject oversized frames and invalid arguments at creation instead of failing on every frame
- BM3D no longer uses excessive memory during reverse or random playback
- BM3D no longer loses denoise strength at large temporal radii on some GPUs
- DFTTest no longer hangs on some GPU drivers
- Bilateral matches vszipcl at frame edges on some GPUs

## [v1.3.4] - 2026-11-05

### Changed

- Bilateral respects explicit `block_x` and `block_y` on more GPUs and matches vszipcl at very large radii

### Fixed

- BM3D no longer slows down after a seek, corrupts limited-range RGB or multi-plane output, or crashes on missing frames
- DFTTest's 32-bit float output and NLMeans's 16-bit output now match the reference more closely, and DFTTest no longer corrupts tall frames with high spatial overlap
- DFTTest rejects invalid `slocation` values, and DFTTest, NNEDI3, and WNNM reject oversized frames at creation
- EEDI3, EEDI3H, EEDI3AA, and NNEDI3 clear stale field tags, and EEDI3AA matches its two-pass equivalent exactly in 32-bit float
- NNEDI3 rejects `dh=True` with a `planes` subset and works on more GPU drivers
- A failed upstream frame is reported as an error instead of crashing
- Cache paths with Windows separators work, and invalid numeric environment settings fall back to their defaults
- `feel_aa` validates `rfactor` and `pscale`, and is faster with a host prefilter

## [v1.3.3] - 2026-11-04

### Changed

- NLMeans is 20-30% faster, especially on luma-only processing
- BM3D's `radius` argument can be set per plane like `sigma`

### Fixed

- All filters reject unknown-length or variable-format clips at creation, and failed creation no longer leaks resources
- BM3D rejects invalid arguments and frames that are too large
- DFTTest rejects invalid parameters and frames the device cannot process, and no longer reads partial data on some devices
- WNNM rejects very large frames and its trace mode no longer leaks memory

## [v1.3.2] - 2026-10-31

### Changed

- WNNM is about 16% faster when all three 1080p planes are processed

### Fixed

- WNNM no longer crashes, double-frees clips, or corrupts frames when caches or inputs fail on some drivers
- WNNM works on more GPUs, no longer rejects large configurations that fit, and handles 16-bit boundary frames more efficiently

## [v1.3.1] - 2026-10-30

### Changed

- WNNM's `radius` argument can be set per plane like `sigma`

### Fixed

- Bilateral rejects invalid `block_x` and `block_y` values instead of silently using defaults
- BM3D follows a 16-bit clip's `_Range` and validates its arguments even when every sigma is zero
- Box no longer crashes on illegal output sizes and matches resize2 when scaling cropped or odd-sized sources
- DFTTest rejects invalid filter parameters instead of returning NaNs

## [v1.3.0] - 2026-10-25

### Added

- `core.vsfeel.WNNM`, a Vulkan implementation of the WNNM patch denoiser
- WNNM accepts 16-bit integer and half-float input and output

### Changed

- DFTTest is about 30% faster, and up to 6.7x faster with larger temporal windows

### Fixed

- Windows builds use the current MinGW runtime

## [v1.2.0] - 2026-10-21

### Added

- `vsfeel.feel_aa`, a copy of `vsaa.based_aa` that keeps processing on the GPU
- `core.vsfeel.Box`, a Vulkan box downscale
- All filters support half-float input and output

### Changed

- GaussBlur is over 2x faster, BM3D about 18% faster, and Bilateral about 15% faster

## [v1.1.2] - 2026-10-18

### Changed

- BM3D is now registered as `core.vsfeel.BM3D` instead of `core.vsfeel.BM3Dv2`

### Fixed

- BM3D no longer runs at 1 fps on Nvidia GPUs

## [v1.1.1] - 2026-10-05

### Fixed

- BM3D through vs-jetpack's `backend=vsfeel.Backend` raised "Use of invalidated Core" after a vsview script reload

## [v1.1.0] - 2026-10-05

All filters now have full feature parity with other implementations and are more accurate.

### Added

- BM3D supports 16-bit integer input and output
- BM3D supports the joint 4:4:4 `chroma=True` mode for denoising chroma planes
- EEDI3, EEDI3H, and EEDI3AA implement `hp` (half-pel search), matching eedi3vk2

### Changed

- EEDI3AA is about 8% faster, and BM3D about 5% faster with less run-to-run variance
- BM3D accepts up to `radius=16` and now matches VapourSynth-BM3D output

### Fixed

- EEDI3 and EEDI3H now match eedi3vk2 exactly in 32-bit float
- NLMeans more closely matches vszipcl
- The shader cache is only rewritten when a process compiled something new

## [v1.0.0] - 2026-10-01

The plugin now uses the core's GPU device, queues, and transfers instead of managing its own.

### Added

- macOS and arm64 wheels, plus capability checks at filter creation

### Changed

- All nine filters use the core's GPU device, queues, and transfers
- Frame caches follow the core's GPU memory budget, and invalid input is rejected at creation

### Fixed

- Resource leaks, frame-cache races, and EEDI3AA plane-merge errors

## [v0.2.2] - 2026-09-21

### Added

- `VSFEEL_DEBUG=1` prints a device banner and a full error trace, while `VSFEEL_DEBUG=2` adds per-frame traces and GPU timings

### Changed

- BM3D sizes its cache to the working set, and upload staging is only used on GPUs that benefit from it

### Fixed

- BM3D no longer hangs on long jobs or reuses stale cache data
- Several device detection, upload, and timing probe fixes, plus small DFTTest and NNEDI3 fixes

## [v0.2.1] - 2026-09-20

### Fixed

- BM3D now works on more GPUs, including ones without float atomics

## [v0.2.0] - 2026-09-20

### Changed

- The Vulkan requirement was lowered from 1.4 to 1.3
- BM3D, EEDI3, and EEDI3AA are faster

## [v0.1.0] - 2026-09-18

### Added

- First release: Bilateral, BM3D, GaussBlur, DFTTest, NLMeans, EEDI3, EEDI3H, EEDI3AA, and NNEDI3
- A benchmark harness, vs-jetpack backend integration, and Windows and Linux wheels

[v2.1.1]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v2.1.0...v2.1.1
[v2.1.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v2.0.0...v2.1.0
[v2.0.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.5.1...v2.0.0
[v1.5.1]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.5.0...v1.5.1
[v1.5.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.4.0...v1.5.0
[v1.4.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.3.4...v1.4.0
[v1.3.4]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.3.3...v1.3.4
[v1.3.3]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.3.2...v1.3.3
[v1.3.2]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.3.1...v1.3.2
[v1.3.1]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.3.0...v1.3.1
[v1.3.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/v1.2.0...v1.3.0
[v1.2.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/1.1.2...v1.2.0
[v1.1.2]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/1.1.1...1.1.2
[v1.1.1]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/1.1.0...1.1.1
[v1.1.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/1.0.0...1.1.0
[v1.0.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/0.2.2...1.0.0
[v0.2.2]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/0.2.1...0.2.2
[v0.2.1]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/0.2.0...0.2.1
[v0.2.0]: https://github.com/TheFeelTrain/vapoursynth-feel/compare/0.1.0...0.2.0
[v0.1.0]: https://github.com/TheFeelTrain/vapoursynth-feel/releases/tag/0.1.0
