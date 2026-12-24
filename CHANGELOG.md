# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `vsfeel.feel_deblock`, a GPU version of `vsdenoise.deblock_qed`
- Repair has all of zsmooth's modes, `0-24`, and accepts `repairclip`, zsmooth's name for its reference clip

### Removed

- `device_id` and `num_streams` are removed from every filter, where they did nothing. GaussBlur still accepts `num_streams` because vs-jetpack 3.0.0 passes it. In Bilateral, `use_shared_memory`, `ref`, `block_x`, and `block_y` move up two places for positional calls.
- EEDI3, EEDI3H, and EEDI3AA no longer accept `opt`, `ucubic`, and `cost3`, which did nothing. `vcheck` and everything after it move up three places for positional calls.
- `feel_dehalo` no longer accepts 8-bit clips
- `vsfeel.feel_contrasharpening` is removed, use `vsfeel.feel_contrasharp`
- macOS x86_64 wheels are no longer built due to VapourSynth R83 dropping GPU API support

### Changed

- All filters are faster on NVIDIA Turing GPUs. Up to 38% measured on an RTX 2080 Ti.
- BM3D is over 2x faster on NVIDIA Ampere, Ada, and Blackwell GPUs, and on an RTX 5070 Ti Laptop another 1.3-1.5x on top. The output differs only by rounding.
- BM3D is about 10% faster on the RX 7900 XTX and 18% faster on the RTX 5060
- BM3D at `radius=0` is 3-5% faster with 32-bit float input, and 7-13% with `ref`. On a Radeon 8060S every input format also takes 5-11% less GPU time.
- NVIDIA GPUs read and write frames in place instead of copying them first. Repair is 1.6-2.2x faster, NNEDI3 1.4-3.2x, GaussBlur 1.2-1.8x, and Deband about 1.1x on an RTX 3060 and 5060
- Deband skips planes that cannot change. On a Radeon 8060S it is up to 1.6x faster with 16-bit clips and `grain=0`. The output is the same, except that a few samples can move by one code with grain.
- DFTTest is about 2x faster, up to 2.5x at `tbsize=7`. The output differs only by rounding.
- EEDI3, EEDI3H, and EEDI3AA are 2x to 4x faster on a Radeon 8060S and 2.2x to 3.6x on an RTX 5090, and use less VRAM, with the same output
- EEDI3, EEDI3H, and EEDI3AA compute one frame instead of up to eight for a seek, so scrubbing is faster and uses less VRAM
- GaussBlur is up to 1.7x faster on the RTX 5070 Ti Laptop and 5090, and 1.6x to 3.9x on a Radeon 8060S. It uses less VRAM up to a sigma of 27, or 13 on NVIDIA. The output is the same, except that a few 16-bit float samples round the other way.
- NLMeans is about 3x to 8x faster on an RTX 5070 Ti Laptop and 4x to 14x on a Radeon 8060S, and 1.2x to 5x for 4:2:0 chroma. It uses much less VRAM. The output differs only by rounding.
- NNEDI3 is 1.5-2x faster at 1080p on NVIDIA GPUs and 1.3-1.9x on AMD GPUs, and 1.8-2.7x with its default network. The output differs only by rounding.
- NNEDI3 is more exact in 16-bit float: samples move by up to 0.0024 on real footage
- NNEDI3 works on GPU drivers without 32-wide subgroups
- Repair is 9-20% faster depending on the mode, and with 16-bit integer clips another 1.1-1.4x on an RTX 5090 and 1.3x on an RTX 5070 Ti Laptop. The output is the same.
- WNNM is 2x faster at its defaults on an RTX 5070 Ti Laptop and 1.7x on a Radeon 860M, 2.8x to 3.4x on both with `radius` above 0, and 5.5x and 3x at `group_size=16`. It uses less VRAM with `radius` above 0. Blocks above 8x8 gain about 1.1-1.3x.
- WNNM is much closer to vszip with a `group_size` up to 16: on real footage about 1 luma sample in a million differs by more than 0.0001, down from 200 to 800. Overlapping blocks at `radius=0` differ as before.
- WNNM with a `group_size` above 8 uses less VRAM and is much faster: on a Radeon 8060S more than 2x at 16 and 8x at 32, and 3x and 15x with `radius=1`
- WNNM is about 16% faster at `radius=0` and uses less VRAM for the same output
- WNNM at `radius=0` with a `bm_range` of 13 or more uses much less VRAM for the same output, and is about 3x faster on a Radeon 8060S
- WNNM with `radius` above 0 no longer slows down with many threads, and its caches use less VRAM at 1080p. With 32 threads on a Radeon 8060S it is about 1.3x faster at `radius=1` and 1.6x at `radius=3`.
- WNNM is about 50% faster on NVIDIA GPUs and about 30% faster on AMD GPUs
- WNNM is up to 46% faster with overlapping spatial blocks

### Fixed

- Deband no longer turns a finite half-float sample into infinity
- Deband and Repair no longer reject per-plane values for planes the clip does not have
- Box no longer shifts subsampled chroma against luma on clips with left, top, or bottom chroma location
- Half-float output now rounds to nearest even on NVIDIA GPUs, which previously truncated it a half step low
- DFTTest no longer frees GPU memory that earlier frames still read when a frame fails right after running short of VRAM
- EEDI3, EEDI3H, and EEDI3AA pass their direction data between GPU threads in a way Vulkan guarantees. Before, a driver could have used stale directions.
- WNNM at `radius=0` picks the same blocks as vszip when several match equally well, which slightly changes the output on clean or 8-bit sources
- WNNM is faster and closer to vszip with an odd `group_size` above 8, or when a small `bm_range` or `block_size` limits a group to an odd size above 8
- WNNM no longer spreads NaN or infinite samples to distant parts of the picture
- WNNM with `radius` above 0 passes search positions between GPU threads in a way Vulkan guarantees. Before, a driver could match wrong blocks or hang.
- WNNM no longer frees GPU memory that earlier frames still read when a frame fails right after running short of VRAM
- BM3D through vs-jetpack's `backend=vsfeel.Backend` works with vs-jetpack 3.0
- EEDI3, EEDI3H, and EEDI3AA apply `mclip` to the right part of the chroma planes on 4:2:0 and 4:2:2 clips
- DFTTest rejects `slocation`, `ssx`, `ssy`, and `sst` curves that do not start at frequency 0, which corrupted the picture
- BM3D with `radius` above 0 no longer fails every later frame after one frame fails or after a seek
- BM3D with `radius` above 0 returns to full speed after seeking backwards
- `feel_dehalo` no longer shifts the picture when `pre_ss` is above 1 and a chroma plane is selected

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
