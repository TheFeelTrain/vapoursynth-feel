# ArtCNN — notes

**Status: shipped.** `core.vsfeel.Model` runs ArtCNN's networks from their ONNX files, with vs-mlrt's arguments: the C and R layouts with any number of blocks, 16, 32, 64, or 96 channels, and 1 to 4 (2x), 1 to 1, 3 to 2, or 3 to 3 planes. That is all 12 ONNX files of release 1.6.2. On NVIDIA (Linux and Windows, from driver 615 on Turing; all Ampere and newer) and on AMD RADV (RDNA 3, 3.5, and 4) `VK_KHR_cooperative_matrix` runs by default through a shared second `VkDevice` (`src/core/foreign_device.{h,cpp}`) up to 96 channels; RDNA 2 and older and Windows default to plain Winograd.

Scoreboard — sustained 1080p screens (`1920x1080` `GRAYS` input, 20s runs after warmup, `requests=4`, `threads=4`, default settings, `dips=0` on every run):

| Model | Radeon 8060S (plain) | RTX 5070 Ti Laptop (plain) | RTX 5090 Desktop 500 W (plain) | Accuracy vs ORT FP32 (1080p / BBB) |
|---|---:|---:|---:|---|
| `C4F16` | 285.1 fps | 324.9 fps | 541.5 fps (host-bound) | 83.5 dB / 78.2 dB |
| `C4F32` | 110.2 fps | 133.4 fps | 414.6 fps | 85.4 dB / 79.9 dB |
| `R8F64` | 7.7 fps | 7.7 fps | 23.4 fps | 90.9 dB / 85.0 dB |

Peak 16-request VRAM screens on RTX 5070 Ti Laptop (`GRAY16` / `YUV444P16`, default cache budget):

| Model | 1080p | 2160p |
|---|---:|---:|
| `C4F16` | 0.3 GB (271 MiB) | 0.5 GB (527 MiB) |
| `C4F32` | 0.6 GB (655 MiB) | 1.1 GB (1169 MiB) |
| `R8F64` | 0.8 GB (832 MiB) | 1.2 GB (1267 MiB) |
| `R8F64_Chroma` | 0.8 GB (832 MiB) | 1.4 GB (1395 MiB) |

## Implementation

- **ONNX reader** (`src/filters/artcnn/onnx.cpp`): protobuf by hand, no dependency, and nothing of VapourSynth in it, so that a fuzzer can link it alone. It follows the graph from input to output and compares each node's inputs, attributes, and weight shapes. In both layouts every node needs the one before it, so only one order is possible and one pass is enough. Anything else is an error that names the node. Limits against hostile files: 64 MiB, 4096 nodes, 256 layers, and weights are copied only after their shape was accepted. Run on 2026-12-26 under ASan and UBSan without a finding: 1.4 million libFuzzer inputs, and 665,000 truncations, bit flips, and spliced files.
- **Weights** are float32 in the first and last layer and rounded to half once, after the Winograd transform. The filter's first version rounded them before it, too: on two real frames that was 3 dB closer to ONNX Runtime for `C4F16`, 2 dB further for `C4F16_DS` and `C4F32`, and the same on average over seven networks (79.6 against 79.7 dB).
- **Float planes go to the network as they are**, as in vs-mlrt, so float chroma is 0..1 here. vsscale shifts chroma itself, takes float only, and joins the result with CPU planes, so a CPU clip gets a CPU clip back through `vsfeel.Backend`. That passes vsscale's `isinstance` check through a `__class__` property and has nothing else of its base class; the check is the same in vs-jetpack 2.2.6, 2.2.7, and 3.0.0.
- **Three-stage compute graph** (`src/filters/artcnn/artcnn.comp`, `src/filters/artcnn/variants.cmake`):
  - `ENTRY_FIRST` (`1 -> F`) / `ENTRY_FIRST_CHROMA` (`3 -> F`, also for RGB): 3x3 zero-padded convolution into packed FP16 feature tensors. Uses `PIXEL_MAJOR` specialization constant (`0` for plain group-major `[y][group][x]`, `1` for cooperative pixel-major `[y][x][group]` at `F <= 32` and on AMD coopmat, `2` for block-16 `[y][cb16][x][16 ch]` on NVIDIA coopmat at `F = 64`, and `!= 0` for block-16 at `F = 96`). At `F = 16` and `F = 64`, `ENTRY_FIRST` stores both `f16vec4` halves as one 16-byte struct (`FirstH8`) while preserving explicit `OpFConvert` for `tools/spirv_rte_half.py`.
  - `ENTRY_WINO` / `ENTRY_WINO_T2` / `ENTRY_WINO_T4` / `ENTRY_WINO_COOPMAT` / `ENTRY_WINO_COOPMAT_AMD`: internal `F -> F` 3x3 Winograd `F(2x2, 3x3)` with fused bias, ReLU/SiLU, and optional skip add. Plain FP32 `ENTRY_WINO` stays as the automatic fallback when `feat_shader_float16` is absent (its `store_smem`/`write_pixel` still use `packHalf2x16` without `RoundingModeRTE 16`, left as-is since modern NVIDIA and AMD GPUs take `FP16_ACC`).
  - `ENTRY_TAIL` (`F -> 4`, 2x2 DCR DepthToSpace + `[0, 1]` clip) / `ENTRY_TAIL_COOPMAT` (16x8x16 FP32-acc tensor-core tail) / `ENTRY_TAIL_CHROMA` (`F -> 1`, `2`, or `3` planes at 1x; 2 are U and V).
- **Outputs**: a chroma network's frame reuses the source's Y plane without a copy (`newVideoFrame2`), and only planes 1 and 2 are marked written. With `flexible_output_prop` each output plane is a gray GPU frame in the frame properties, which is what vsscale's chroma scalers ask for; `std.PropToClip` passes them on without leaving the GPU.
- **16-bit integer `_Range`**: `artcnn_u16_range` maps 16-bit samples to `[0, 1]` and back using `_Range` (`1` = full, `0` or absent = limited, matching `zimg` and the other vsfeel filters; RGB is full unless marked). Full-range chroma uses neutral `32768` (`uv_off = 0.5`).
- **Strip tiling & lazy shared scratch**: frames split vertically into strips whose per-layer start row `y0[l]` rounds down to an even row (`(out_y0 - rem) & ~1`) so 2x2 Winograd tile parity stays bit-identical to full-frame execution. Three (`C`) or four (`R`) scratch buffers are allocated lazily on the first rendered frame under `frame_lock`, serialized by compute storage barriers, and bounded to 2 concurrent in-flight frames. `R` networks and those with 64 or more channels submit one strip per command buffer (`strips_per_submit = 1`). On the plain path a network that costs more than twice `R8F64` per pixel gets shorter strips (`R16F96` has 256 rows at 1080p, about 0.25 s each on a busy Radeon 8060S); on the cooperative-matrix path `R16F96` uses `tuning.artcnn_f96_coopmat_strip_px` (`1920 * 544` on NVIDIA and discrete Radeon, two 544-row strips at 1080p; `1920 * 272` on integrated Radeon, four 272-row strips, keeping smaller APUs such as 780M/860M well below driver timeouts). vs-mlrt's `overlap` and `tilesize` are only checked.
- **Secondary command buffers on NVIDIA** (`artcnn_ensure_wino_sec_cbs`): when `vsfeel_tuning().artcnn_sec_cb` is enabled (NVIDIA default `true`, AMD `false`), each strip's Winograd loop is recorded once into a `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT` secondary buffer after scratch allocation and executed via `vkCmdExecuteCommands` between dynamic `ENTRY_FIRST` and `ENTRY_TAIL`. `freeGPUExecPool` (or `ForeignSession::wait_idle()` on the foreign device) drains all submissions before destroying the secondary pool.
- **Tests**: `tests/test_artcnn.py` writes small random networks as ONNX files (`tests/artcnn_network.py`) and compares with the same network in numpy, which was checked once against ONNX Runtime. The released files run where vs-jetpack has downloaded them with `--global`.

## Performance

- **Avoiding the NVIDIA sustained-run slow phase**: repeated per-frame inline recording of the Winograd loop triggered a ~22x slow phase on NVIDIA after ~5–15 seconds (e.g. 0.23 ms -> 5.21 ms per dispatch in a paired standalone test). Executing the Winograd loop via a secondary command buffer avoids the slow phase completely — re-recording the secondary buffer each time avoided it as well; the driver's internal cause is unknown. It follows the driver, not the generation: recorded inline, `R8F64` at 1080p collapses within 30 s on an RTX 3060 (driver 620.73.04) and an RTX 4070 (615.71.09) and dips briefly on an RTX 5070 Ti (615.78.08), and stays steady on an RTX 3060, a 4090 (both 595.99.02), and a 2080 Ti (595.112.07). Verified 0 dips across 60s 1080p `GRAYS` screens (`requests=4`, `threads=4`) on both RTX 5070 Ti Laptop and RTX 5090 Desktop across `C4F16`, `C4F32`, and `R8F64`.
- **Group-major plain layout + shared input transform + prefetch**: plain Winograd stores `[y][group of 8][x]` so lanes fetch contiguous 16-byte groups. Prefetching the next 34x10 tile into registers before the current block's dot products and staging the transformed tile in the same 16 KiB shared array keeps barriers at `4 * (F / 8) - 1` and avoids bank conflicts via even/odd column splitting.
- **Vendor-specific Winograd tile shapes** (`src/core/vsfeel_devices.h`; all fps below are 20s 1080p `GRAYS` `requests=4`, `threads=4` screens):
  - **AMD RADV**: `ENTRY_WINO` (`T1`, 1 tile/lane, 64-lane Wave64) wins every model. 64-row strips on plain `C4F32` keep three 1920-wide scratch tensors under 28 MiB in cache (79.6 -> 110.2 fps on Radeon 8060S).
  - **NVIDIA `F=16`, `F=64`**: `ENTRY_WINO_T2` (2 tiles/lane, 32-lane warp) wins (`C4F16` 324.9 fps, `R8F64` 7.7 fps on 5070 Ti; 23.4 fps on 5090).
  - **NVIDIA `F=32`**: `ENTRY_WINO_T4` (4 tiles/lane, 128 threads, 128 tiles/WG, 32 KiB shared memory, incremental exact-rounding fold) halves the weight reads per tile, and only the 50 series gains from it: `C4F32` +19.2% on the 5070 Ti laptop (111.9 -> 133.4 fps) and +22.6% on the 5090 (338.2 -> 414.6). The others run `ENTRY_WINO_T2`. `Tuning::artcnn_wino_t4_f32` follows `meshAndTaskShaderDerivatives`, which only the 50 series reports. `C4F32` fps by tiles per thread, 1080p `GRAYS`, frames in video memory, 2026-12-26:

    | Card (driver) | 1 | 2 | 4 |
    |---|---|---|---|
    | RTX 2080 Ti (595.112.07) | 56 | **71** | 51 |
    | RTX 3060 (595.91.07) | 41 | **52** | 50 |
    | RTX 4070 (615.71.09) | 96 | **124** | 121 |
    | RTX 4090 (595.99.02) | 240 | **294** | 286 |
    | RTX 5070 (595.91.07) | 101 | 131 | **139** |

- **Driver 595 has two oddities**. The normal path is slow in `R8F64`, except on the RTX 5070 Ti (each value from another machine):

    | Card | 580 | 595 | 615 | 620 |
    |---|---|---|---|---|
    | RTX 5090 | | 24.4 | | 27.8, 29.4 |
    | RTX 5070 Ti | | 13.6 | 13.1 | 13.5, 13.6 |
    | RTX 5070 | | 8.1, 8.3 | 9.7 | |
    | RTX 4090 | | 15.3 | 19.1 | 20.2 |
    | RTX 4070 | | 5.5, 5.7 | | 7.5 |
    | RTX 3060 | 3.4 | 2.3 | | 3.4, 3.5 |

  And on the 5090 and 5070 it is 74 dB from ONNX Runtime with 595, 88 dB with every other driver and card tried. Neither has a workaround.
- **The matrix path in `R8F64` needs a new driver on the RTX 5070 Ti**: 33.0 fps with 595.99.02 and 32.4 with 610.57.04, against 39.3 with 620.73.04, on three machines, while TensorRT stays between 33.4 and 34.9. The RTX 5070 and 5090 already have their full speed with 615.71.09, and the RTX 4070 and 4090 with 595.
- **Explicit FP16 rounding**: `ENTRY_FIRST` writes `f16vec4` directly at every width (`FirstH8` at `F = 16, 64`; paired `f16vec4` at `F = 32, 96`) so SPIR-V uses round-to-nearest-even, and `C4F32`/`R8F64` fold outer Winograd rows first, raising `R8F64` plain accuracy from 73.7–76.6 dB to 85.0–90.9 dB against CPU ORT FP32; moving `F = 16` off `packHalf2x16` also raised Radeon 8060S `C4F16` (two 1080p frames) from `76.1 -> 80.6–80.7 dB` plain and `77.0–77.1 -> 84.1–84.2 dB` AMD WMMA (`GRAYS`; `73.7–74.3 -> 75.7–76.7 dB` `GRAYH`, neutral `0.99–1.00x` median speed) and raised RTX 2080 Ti (620.70.06) `C4F16` plain 10-frame 1080p mean from `74.77 -> 77.30 dB` `GRAYH` (+2.5 dB on average, better in 9 of 10 frames with bright-frame exceptions) and `77.84 -> 82.42 dB` `GRAYS` (better in 8 of 10 frames), matching RTX 3060 (`77.30` / `82.42 dB`) and eliminating Turing's systematic dark bias while RTX 3060 and RTX 4070 plain outputs stay bit-identical.
- **Against TensorRT at its best** (TensorRT 11.5.0.63, TensorRT-RTX 1.8.2.18, vs-jetpack 3.0.0 with `fp16=True`, 1080p, half-float clips, 16 requests, both orders, 2026-12-26). fps, ours / our cooperative matrix path / TensorRT / TensorRT-RTX, with the fewest streams within 2% of the fastest in brackets. From RAM to RAM:

  | Card (driver) | `C4F16` | `C4F32` | `R8F64` |
  |---|---|---|---|
  | RTX 5090 (595.112.07) | 939 / 979 / 766 (4) / 630 (3) | 432 / 835 / 663 (4) / 512 (3) | 24.4 / 62.3 / 44.2 (2) / 69.3 (2) |
  | RTX 4090 (620.70.06) | 611 / 955 / 832 (4) / 821 (3) | 300 / 432 / 438 (2) / 457 (3) | 20.3 / 45.9 / 40.2 (1) / 53.1 (2) |
  | RTX 5070 Ti (615.71.09) | 515 / 997 / 764 (3) / 621 (3) | 228 / 437 / 403 (2) / 315 (2) | 13.6 / 33.6 / 22.6 (2) / 34.0 (2) |
  | RTX 5070 (595.99.02) | 355 / 901 / 598 (2) / 436 (2) | 144 / 324 / 288 (2) / 233 (2) | 8.1 / 22.2 / 16.1 (2) / 23.9 (2) |
  | RTX 4070 (595.112.07) | 249 / 409 / 441 (3) / 399 (3) | 109 / 205 / 206 (2) / 193 (2) | 5.7 / 19.3 / 16.7 (2) / 21.5 (2) |
  | RTX 3060 (620.73.04) | 139 / 255 / 238 (3) / 202 (3) | 54.9 / 119 / 98.8 (2) / 96.9 (2) | 3.3 / 9.4 / 8.5 (4) / 9.7 (3) |
  | RTX 2080 Ti (595.112.07) | 172 / --- / 345 (3) / --- | 70.1 / --- / 175 (3) / --- | 3.9 / --- / 14.9 (3) / --- |
  | RTX 5070 Ti Laptop, 140 W (615.78.08) | 326 / 710 / 459 (3) / 326 (2) | 135 / 249 / 221 (2) / 181 (2) | 7.8 / 19.5 / 13.5 (2) / 19.4 (2) |

  With frames that stay on the GPU on both sides, TensorRT through vs-mlrt pull request Ichunjo/vs-mlrt#1:

  | Card (driver) | `C4F16` | `C4F32` | `R8F64` |
  |---|---|---|---|
  | RTX 5090 (595.112.07) | 1037 / 2263 / 1508 (1) / 1124 (1) | 433 / 857 / 719 (3) / 548 (2) | 24.4 / 62.5 / 43.8 (3) / 68.1 (1) |
  | RTX 4090 (620.70.06) | 900 / 2030 / 856 (1) / 858 (1) | 334 / 568 / 437 (1) / 450 (3) | 20.4 / 47.0 / 42.0 (1) / 52.4 (1) |
  | RTX 5070 Ti (615.71.09) | 517 / 1218 / 756 (1) / 580 (2) | 229 / 440 / 387 (3) / 301 (2) | 13.6 / 33.8 / 23.4 (3) / 33.7 (3) |
  | RTX 5070 (595.99.02) | 359 / 925 / 558 (1) / 415 (2) | 145 / 325 / 276 (1) / 225 (1) | 8.0 / 22.3 / 16.3 (3) / 23.6 (1) |
  | RTX 4070 (595.112.07) | 332 / 758 / 418 (1) / 377 (1) | 120 / 265 / 217 (1) / 186 (1) | 5.7 / 19.7 / 17.2 (3) / 21.5 (1) |
  | RTX 3060 (620.73.04) | 156 / 341 / 229 (1) / 193 (3) | 57.9 / 137 / 109 (1) / 94.7 (1) | 3.3 / 9.6 / 8.5 (1) / 9.5 (1) |
  | RTX 2080 Ti (595.112.07) | 197 / --- / 324 (1) / --- | 74.0 / --- / 172 (1) / --- | 4.0 / --- / 14.7 (1) / --- |
  | RTX 5070 Ti Laptop, 140 W (615.78.08) | 328 / 728 / 462 (2) / 331 (1) | 135 / 250 / 214 (1) / 177 (1) | 7.8 / 19.3 / 13.3 (1) / 19.3 (1) |

  TensorRT-RTX refuses Turing, and our matrix path is off there below driver 615, see below.
- **Against MIGraphX** (vapoursynth-mlrt-migx 17.1, 1080p, 32-bit float clips, the only ones it takes, from RAM to RAM, 16 requests, 2026-12-26). fps, ours / MIGraphX as two filters that take turns:

  | Card | `C4F16` | `C4F32` | `R8F64` |
  |---|---|---|---|
  | RX 7900 XTX, plain path | 487 / 184 | 244 / 157 | 19.3 / 17.4 |
  | Radeon 8060S, plain path | 283 / 137 | 96 / 62 | 6.0 / 5.2 |
  | Radeon 8060S, matrix path | 307 / 137 | 103 / 62 | 6.7 / 5.2 |

  One filter with two streams gives some wrong frames. The 8060S shares its memory with the CPU, so other programs disturb it: `C4F32` scattered by 7% on our side and 21% on MIGraphX's. On a quieter machine, runs of 20 s gave 286 / 139, 95 / 63 and 6.6 / 5.1 with the plain path. The matrix path's row, which the Performance page shows, is the median of three rounds with Mesa 26.2.4; MIGraphX's values are from the plain path's round, in a container with Mesa 25.2.8 (our plain path ran at the same speed with both).
- **Where TensorRT loses time**: with one stream the card idles during the copies. On the 5070 Ti laptop an inference takes 1.99 ms for `C4F16`, 4.42 for `C4F32` and 74.4 for `R8F64`, the upload 0.29 and the download 1.16. More streams, or frames that stay on the GPU, overlap them.
- **Rented hosts differ**: `C4F16` ran at 576 and 795 fps in TensorRT on two RTX 5070 Ti hosts, ours at 520 and 477. For the Performance page, a host counts only if neither TensorRT nor vsfeel is more than 5% below the best earlier round with that card. If the third host doesn't meet it either, the best of the three counts.
- **The page's RTX rows** are from one host per card, both sides on it, on f110717 with TensorRT in the fastest of its settings (from 2026-12-27 on):

  | Card | Driver | Networks |
  |---|---|---|
  | RTX 5090 | 615.71.09 | `R8F64`, `R16F96` |
  | RTX 5090, another host | 620.73.04 | `C4F32`, `C4F16` |
  | RTX 4090 | 595.99.02 | all four |
  | RTX 5070 Ti | 620.73.04 | `R8F64`, `C4F32` |
  | RTX 5070 Ti, another host | 595.99.02 | `R16F96`, `C4F16` |
  | RTX 5070 | 615.71.09 | all four |
  | RTX 4070 | 595.112.07 | all four |
  | RTX 3060 | 620.85.02 | all four |
  | RTX 2080 Ti | 620.70.06 | `R8F64`, `R16F96` |

  These are the best of three hosts, but still below the limit in the next point: on the RTX 4090, TensorRT is 12% low in `C4F16` and ours 7%. On the RTX 5070 Ti, TensorRT is 5% low in `C4F16`. On the RTX 5070, ours is 22% low in `C4F16`. On the RTX 4070, TensorRT is 6% low in `C4F32`.

  The RTX 2080 Ti's `C4F16` and `C4F32` are left out, because our runs scattered by 42% and 14% on the only host where TensorRT was close to its best (Xeon E5-2673 v4). We were behind there: 192 / 341 and 129 / 166 fps with f16 clips. On the other host, TensorRT was 53% and 10% low, and it was 173 / 168 and 143 / 160.

- **Clip format**: TensorRT works in half floats, and vs-jetpack converts other clips on the CPU. On the 5070 Ti `C4F16` drops from 792 to 364 fps with 32-bit float clips, ours from 514 to 511. Compare with half-float clips. The page chooses TensorRT's setting with them for f32, too. On the RTX 5090, 5070, 4070 and 3060 hosts of the page it was also the best one with f32 clips, in all 12 cases. On hosts with a slow or busy CPU, which don't count, it was up to 15% behind.
- **Cooperative matrix path** (`VSFEEL_ARTCNN_COOPMAT`, on by default on NVIDIA Linux/Windows and AMD RADV via `src/core/foreign_device.{h,cpp}`): uses `VK_KHR_cooperative_matrix` on a shared second `VkDevice` so stock VapourSynth R81–R83 runs matrix-core kernels without core changes. NVIDIA uses Wave32 16x16x16 FP16 Winograd (`ENTRY_WINO_COOPMAT`) and 16x8x16 FP32 tail (`ENTRY_TAIL_COOPMAT`). Tested on Windows 11 with an RTX 5070 Ti Laptop in a VM (`foreign=1 coopmat=1`, bit-identical to Linux on both paths, steady memory over 5,209 frames). NVIDIA's Windows driver leaves 3 event handles per `VkDevice` (reproduced in a standalone program without the plugin), so we do not work around it.
  - **64 channels (`R8F64`)**: shares the block-16 `[y][cb16][x][16 ch]` feature layout (`PIXEL_MAJOR == 2`), 16-byte `FirstH8` stores in `ENTRY_FIRST` (-35% stage time on RTX 5090, 0.257 -> 0.167 ms), and a dedicated 128-thread `32x8` `ENTRY_WINO_COOPMAT` kernel (`CM_NW = 1`, 1 tile-row x all 64 output channels per subgroup -> 1x `B^T d B`, 32,032 B unified shared memory, 2-slice `(r, r+1)` weight loads cutting workgroup barriers from 32 to 15/layer, 2-register `B` pipelining, single `ob == 2` `subgroupBarrier()` holding 166 registers <= 168 with 0 spill -> 3 WGs/SM = 12 warps/SM on Blackwell/Ada/Ampere, 2-row batched epilogue in unified shared memory with FP16 SiLU via `unpackFloat2x16`/`packFloat2x16` bitcasts so `spirv_rte_half.py` leaves the Winograd module untouched and Turing avoids `PackHalf2x16` truncation, bringing RTX 20 cards back to 76.3 dB). Ampere+ cards with `>= 46` SMs (`warps >= 48 && compute_units >= 46`) default to `artcnn_large_strip_px = 1920 * 1088` on the coopmat path (full 1080p frame without the second strip's halo; 4x544 at 2160p); the `vram_limit / 8` guard limits full-frame to cards with 16 GB or more (a 12 GB RTX 4070 halves to 544 rows because `limit / 8` = 1,039 MB vs 1,062 MB needed; forcing full-frame there gave +3% for +450 MiB VRAM). Measured at 1080p `GRAYH` (`16` requests, 2026-12-26; 76.3 dB vs ORT FP32 across Turing–Blackwell, worst 0.00165, `bad=0`, against TensorRT-RTX 66.8 dB):
    - RTX 5090 (575 W, driver 620.73.04): `R8F64` **80.53 fps** GPU / **79.24 fps** RAM (76.46 fps at `strip_h=544`, up from 69.48 / 68.38 fps on prior coopmat, +15.9%; +12.7% over TensorRT-RTX 71.43 fps; 84% memory-bus busy, 1.6 / 1.5 GB VRAM).
    - RTX 5070 Ti (300 W, driver 620.73.04): `R8F64` **39.35 fps** GPU / **39.04 fps** RAM (37.72 fps at `strip_h=544`, up from 34.36 / 34.06 fps on prior coopmat, +14.5%; +15.7% over TensorRT-RTX 34.0 fps; 97.5% memory-bus busy, 1.6 / 1.5 GB VRAM).
    - RTX 4070 (620.73.04), RTX 3060 (615.71.09), RTX 2080 Ti (620.70.06), alternating GPU runs at 544 rows vs prior coopmat (`e7c6b2f`): **23.24** vs 19.58 fps (+19%, 76.34 dB), **11.78** vs 9.68 fps (+22%, 76.34 dB), and **16.12** vs 13.99 fps (+15%, **76.33** vs 72.27 dB on Turing; `R8F64_Chroma` 79.3–79.7 dB, `R8F64_JPEG444` 77.3–77.8 dB).
  - **96 channels (`R16F96`)**: feature tensors use block-16 layout `[y][cb16][x][16 ch]` so each 16-channel slice is contiguous per row; `ENTRY_WINO_COOPMAT` runs 384 threads (6x2 subgroups over 32x12 pixels, 3 output 16-channel blocks per subgroup, `<= 168` registers, 45.6 KiB shared memory) in Winograd row order `(0, 3, 1, 2)` so outer rows keep inner rows in registers while the next 16-channel input tile prefetches during `r = 3` and writes into dead `s_in` at `r = 1` (25 workgroup barriers/layer, 2-row epilogue in dead `s_u`). Measured at 1080p `GRAYH` (`16` requests, driver 620.73.04, 2026-12-26; Turing–Blackwell ~75.7 dB at 1080p / ~77.3 dB on 640x360 crops vs ORT FP32):
    - RTX 5070 Ti (300 W): `R16F96` plain 2.65 fps (76.0 dB vs ORT FP32) -> cooperative matrix **9.43 fps** GPU / **9.37 fps** RAM (75.6–75.8 dB, worst 0.0016–0.0019, 1.6 / 1.2 GB VRAM; up from 7.44 / 7.40 fps in the 256-thread `32x8` v1), against TensorRT best **5.68 fps** (4 streams, 6.6 GB, 65.6 dB) and TensorRT-RTX best **5.48 fps** (3 streams, 5.1 GB, 65.1 dB).
    - RTX 5090 (575 W): `R16F96` plain 5.76 fps (76.0 dB vs ORT FP32) -> cooperative matrix **19.75–19.95 fps** GPU / **19.68–19.82 fps** RAM (75.6 dB, worst 0.0019, 1.6 / 1.4 GB VRAM; up from 16.24 / 16.18 fps in v1).
  - **FP16 epilogue across all widths (`F=16, 32, 64, 96`)**: every `ENTRY_WINO_COOPMAT` epilogue shares `cm_apply_act_f16` and computes bias, ReLU/SiLU, and skip add in native `f16vec2` using `unpackFloat2x16`/`packFloat2x16` bitcasts (avoiding both `OpFConvert`, so `spirv_rte_half.py` does not add `RoundingModeRTE 16` to Winograd modules, and `packHalf2x16` on output activations, which Turing truncates toward zero). The FP32 per-channel bias still converts through `packHalf2x16` (driver rounding) so `OpFConvert` stays out of the Winograd modules; at most half an FP16 ULP on a small constant added once per layer has negligible effect on picture quality. Together with the `F = 16` `ENTRY_FIRST` RTE fix, RTX 2080 Ti (620.70.06) cooperative-matrix accuracy vs ORT FP32 rose from `71.62 -> 76.82 dB` `GRAYH` and `72.25 -> 81.47 dB` `GRAYS` on `C4F16` (10-frame 1080p mean, matching RTX 3060 `76.88` / `81.78 dB`; 640x360 crops `70.02 -> 74.99 dB`), `75.92 -> 77.15 dB` on `C4F32` (853x481 `74.33 -> 75.12 dB`), and `72.81 -> 77.33 dB` on `R16F96` (853x481 `71.49 -> 75.85 dB`, 1080p `71.70 -> 75.68 dB`, matching RTX 5070 Ti `75.75 dB` and plain `76.09 dB`), while RTX 3060 (620.70.06) and RTX 4070 (620.73.04) stay within `0.02 dB`, with neutral alternating 1080p GPU speed across RTX 2080 Ti, 3060, 4070 (`0.98–1.04x`), and RTX 5070 Ti (620.85.02: `C4F16` `0.998x` mean / `1.002x` median over 6+6 runs, `C4F32` `1.000x`, `R16F96` `1.002x`).
- **AMD RADV Wave64 cooperative-matrix Winograd (`ENTRY_WINO_COOPMAT_AMD`)**: uses 16x16x16 FP16→FP32 WMMA with swapped GEMM `Y[oc, tile] = U[oc, ic] * V[ic, tile]` so weights (`A=U`, RowMajor) stream directly from contiguous global memory (zero weight LDS) while transformed inputs (`B=V`, ColumnMajor) sit in 24-stride padded LDS (`<= 12 KiB` LDS, `<= 120` VGPRs, A-before-B VMEM clauses, FP32 accumulation and Winograd fold). For `F=96` (`R16F96`), 6 Wave64 waves (`384` threads) cover `16x8` pixels (`32` tiles) over the block-16 `[y][cb16][x][16 ch]` feature layout, with each wave owning 1 output 16-channel block × 2 tile-groups (2× `A` weight reuse in registers, 6× `B` reuse in `6,144 B` shared `v_lds`, `11,904 B` total LDS, `120` VGPRs, 0 spills, `12` subgroups/SIMD).
  - **Radeon 8060S `R16F96` (1080p `GRAYS` GPU-resident, `requests=4`, 2026-12-26)**: in quiet alternating 8-run ABBA at default `strip_h=272` (host load `4.4–7.0`, `run=1–6`), plain ran `1.152 ± 0.104 fps` (median `1.107`, `[1.307, 1.105, 1.108, 1.089]`) and `F=96` WMMA ran **`1.387 ± 0.046 fps`** (median **`1.393`**, `[1.437, 1.388, 1.397, 1.326]`, **`+20.4%` mean / `+25.9%` median**, `4/4` pairs, `~174–189 ms/strip`). In an earlier 8-run ABBA under heavier CPU load (`6.5–16.4`), `F=96` WMMA at `strip_h=272` beat the 192-thread `16x4` `KB=2` variant (`1.226` vs `1.177 fps`, `+4.1%`), and `strip_h=544` ran `1.368 fps` (`+11.6%` vs `272`, `~363–368 ms/strip` under load — kept for discrete Radeon only via `artcnn_f96_coopmat_strip_px`, because ~363 ms on 8060S is estimated to exceed 1 s on smaller APUs such as 780M/860M). Against CPU ORT FP32 on three 640x360→1280x720 clips (`bbb_f10`, `a1-320`, `a3-700`), `R16F96` WMMA improved accuracy on every frame: `GRAYS` `85.48 -> 91.71 dB` (+6.23 dB), `87.49 -> 90.78 dB` (+3.29 dB), and `94.13 -> 100.43 dB` (+6.30 dB); `GRAYH` `77.11 -> 77.63 dB`, `76.05 -> 76.22 dB`, and `87.85 -> 88.68 dB`.
  - **Integrated vs discrete Radeon strip heights** (`VkPhysicalDeviceProperties::deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`): integrated APUs (Radeon 8060S, 32 MiB MALL, shared LPDDR5X) keep `C4F16 = 128`, `C4F32 = 64`, and `R8F64 = 544` (`1920 * 544` px) so three scratch tensors fit MALL. Discrete Radeon cards (dedicated GDDR + larger Infinity Cache) lost 19–29% on `C4F16`/`C4F32` at those strip heights and now default to `C4F16 = 384` (two active ping-pong tensors under 48 MiB at 1080p), `C4F32 = 0` (full frame, matching NVIDIA), and `artcnn_large_strip_px = 1920 * 1088` for `R8F64`-class networks (`<= 64` channels, `cost < 2`): full 1080p frame with no second halo (submission time estimated at ~40–50 ms on RX 7900 XTX from the measured 544-row runs of 24.08 and 19.12 fps), and four 544-row strips at 2160p, while heavier plain-only models such as `R16F96` stay on the pre-existing `1920 * 544` base. A full 1080p `R8F64` frame needs 1013 MiB of scratch, which just fits a 1024 MiB (`vram_limit / 8`) allowance at a reported 8 GiB limit and halves whenever the core's reported limit (which can be below physical VRAM) is smaller; the VRAM-guard halving rounds up to a multiple of 8 on every vendor (e.g. `544` instead of `536` rows when halving 1080p under a 6 GiB limit, avoiding a thin tail strip).
  - **RX 7900 XTX 1080p `f32` GPU strip sweep** (4 ABBA rounds, single rounds within 1%, `requests=4`, `threads=4`, 2026-12-26; fps plain / WMMA):

    | Model | Small strip | Medium strip | Large / full |
    |---|---|---|---|
    | `R8F64` | 64 rows: 13.26 / 17.06 | 192 rows: 17.33 / 21.82 | 544 rows: 19.12 / **24.08** (+26%, 4/4) |
    | `C4F32` | 64 rows: 240.0 / 263.8 | 192 rows: 308.0 / 330.1 | full: 320.7 / **341.5** (+34% / +29% vs 64) |
    | `C4F16` | 128 rows: 600.0 / 647.0 | 384 rows: **778.7 / 766.7** (+30% / +19% vs 128) | full: 720.8 / 732.4 |
    | `R16F96` | 272 rows: 3.74 / 4.28 | 544 rows: 4.13 / **4.74** (default) | full: 4.36 / 5.05 |

    `R16F96` (2 ABBA rounds of 10 s) keeps 544 rows: the full frame is 6% faster, but takes 1,519 instead of 908 MiB of scratch and about 200 instead of 105 ms per submission, and smaller cards take longer still.

  - **Radeon 8060S 1080p ABBA** (4 rounds x 7s + 1.5s warmup, `requests=4`, `threads=4`, with nothing else on the GPU, 2026-12-26; APU shared TDP with host load 3.9–17.1 gave 2–4% CV when quiet and 7–17% CV under background CPU load; BBB PSNR vs ORT FP32):

    | Model | `f32` GPU plain / WMMA | `f32` RAM plain / WMMA | `u16` GPU plain / WMMA | `u16` RAM plain / WMMA | `f32` BBB PSNR plain / WMMA |
    |---|---|---|---|---|---|
    | `R8F64` | 5.45 ± 0.57 / **6.57 ± 0.62** (+20.5%) | 5.74 ± 0.44 / **6.43 ± 1.05** (+12.2%) | 6.79 ± 0.26 / **7.48 ± 0.20** (+10.1%) | 5.08 ± 0.87 / **6.13 ± 1.08** (+20.6%) | 85.39 / **91.00 dB** (+5.61 dB) |
    | `C4F32` | 76.34 ± 12.7 / **86.61 ± 11.7** (+13.5%) | 75.51 ± 8.88 / **91.50 ± 3.76** (+21.2%) | 93.14 ± 3.10 / **101.11 ± 3.78** (+8.6%) | 90.34 ± 3.05 / **100.03 ± 2.14** (+10.7%) | 81.80 / **85.36 dB** (+3.56 dB) |
    | `C4F16` | 277.3 ± 10.1 / **316.3 ± 2.9** (+14.1%) | 227.3 ± 16.2 / **234.7 ± 10.5** (+3.3%) | 268.0 ± 18.8 / **288.9 ± 23.7** (+7.8%) | 271.6 ± 8.4 / **297.5 ± 6.7** (+9.5%) | 76.19 / **77.11 dB** (+0.92 dB) |

  **AMD generations**: RADV enables `VK_KHR_cooperative_matrix` only for `gfx_level >= GFX11 && !use_llvm`, so RDNA 2 and older fall back to plain Winograd automatically. RDNA 3 (GFX11), RDNA 3.5 (GFX11.5), and RDNA 4 (GFX12) all report identical `16x16x16` FP16→FP16/FP32 matrix sizes (sizes alone cannot tell RDNA 3 from RDNA 4), while RADV enables `VK_COMPONENT_TYPE_BFLOAT16_KHR` `16x16x16` matrices for `gfx_level >= GFX12`. RDNA 4 runs the same SPIR-V without RDNA 3's half-wave A/B register replication (not yet measured on hardware).
- **Turing takes the matrix path from NVIDIA driver 615 on** (`warps_per_sm == 32`); drivers below 615 stay on the plain path even with `VSFEEL_ARTCNN_COOPMAT=1`. Earlier drivers hit a Turing compiler synchronization bug (confirmed in ggml-org/llama.cpp#19075) that corrupts random pixels in `C4F32` and `R8F64`. Measured across 327,428 frames of `C4F32` and `R8F64` (360p and 1080p, 2026-12-26):

  | Card | Chip | Driver | Frames compared | Wrong pixels |
  |---|---|---|---:|---:|
  | RTX 2080 Ti | TU102 | 595.99.02 | — | every run |
  | RTX 2080 Ti | TU102 | 595.112.07 | — | every run |
  | RTX 2060 | TU106 | 615.71.09 | 66,524 | 0 |
  | RTX 2080 Ti | TU102 | 620.70.06 | 64,350 | 0 |
  | RTX 2070 Super | TU104 | 620.73.04 | 82,059 | 0 |
  | Titan RTX | TU102 | 620.73.04 | 114,495 | 0 |

  This gate holds for all four widths (`F=16, 32, 64, 96`) on driver 620.70.06 (RTX 2080 Ti, 0 wrong pixels, every frame bit-identical across runs): `F=64` verified across 18,415 strips (2,677 1080p + 13,061 640x360 frames, max diff 0.00098 vs plain), and after the FP16 rounding updates, 1080p soaks verified `C4F16` (12,272 frames), `C4F32` (2,887 frames), and `R16F96` (177 frames / 708 strips, max diff 0.00122 vs plain).

## Historical

- **2026-12-25 — Initial luma filter and cooperative-matrix path.** Implemented `C4F16`, `C4F32`, `R8F64` with shrinking-halo strip tiling, lazy shared scratch, plain Winograd `T1`/`T2`, and `VK_KHR_cooperative_matrix` Winograd + tail.
- **2026-12-26 — Secondary command buffers, plain Winograd speedups, and all nine models.** Eliminated the NVIDIA sustained-run slow phase with secondary command buffers; added group-major layout, tile prefetch, 64-row RADV `C4F32` strips, and NVIDIA `T4` for `F=32` (+6% to +44% plain fps across all three GPUs); added all nine models with zero-copy Y chroma and 16-bit `_Range`; dropped FP32-acc cooperative-matrix variants and unused debug knobs.
- **2026-12-26 — `ArtCNN(model=)` became `Model(network_path)`.** The nine embedded networks (5.7 MB) went away for an ONNX reader, and the JPEG networks and `R16F96` came in.

## Open work

- **Our copies cost more than TensorRT's on some hosts.** On an RTX 4070 with 8 PCIe 4.0 lanes and a Ryzen 9 3950X (driver 595.112.07, 2026-12-26), `C4F16` drops from 332 fps with frames on the GPU to 249 from RAM to RAM, and the matrix path from 758 to 409, while TensorRT keeps its speed (418 and 441). On an RTX 5070 Ti with a Ryzen 9 9950X our normal path loses nothing (512 to 515), the matrix path 1218 to 997. On the 4070 the times nearly add up (3.0 ms on the GPU and 1.2 for the download, against 4.0), as if the download waited for the shader. Not traced.
- Drop `src/core/foreign_device.{h,cpp}` and run on core's device once VapourSynth's Vulkan core requests `VK_KHR_cooperative_matrix`, enables `cooperativeMatrixFeatures`, and exposes enabled device extensions to plugins.
- `feel_aa` could use `vsfeel.Backend` by default. Its frames would still go through RAM, because vsscale clamps the clip with `vszip.Limiter` before any backend sees it; calling `Model` directly there would avoid that and allow 16-bit input.

## Do not retry

All fps comparisons below are 1080p `GRAYS` `requests=4`, `threads=4` screens.

- **`ENTRY_WINO_T4` for `F=64`**: 256 threads with 4 tiles/lane hit the 255-register ceiling on Blackwell (1 CTA/SM), slowing `R8F64` on 5070 Ti from 7.8 to 7.7 fps. Keep `T4` gated to `F=32` on NVIDIA only.
- **`T2M16` (16-channel-at-a-time Winograd loop)**: doubled shared memory and register pressure, regressing both `C4F32` (120.0 vs `T4` 133.6 fps) and `R8F64` (7.5 vs `T2` 7.8 fps) on 5070 Ti.
- **Delayed-zero prefetch clamping**: clamping out-of-bounds coordinates in `prefetch()` and masking to zero in `stage_block()` added address ALU and extra global loads, regressing Radeon 8060S (`C4F32` 110.2 -> 101.3 fps, `R8F64` 7.7 -> 7.3 fps) and 5070 Ti (`C4F32` `T4` 133.3 -> 119.5 fps).
- **Staging all Winograd weights in shared memory (RADV)**: raised `R8F64` shared allocation to 32 KiB and dropped 1080p Radeon 8060S throughput to 4.65 fps.
- **Winograd `F(4x4, 3x3)` FP32 prototype (RADV)**: needed 192 VGPRs, ran at 3.2 fps on `R8F64`, and broke strip invariance because 4-row tile parity depends on the lower halo.
- **Forcing `RADV_PROFILE_PSTATE=none` during RGP captures on RDNA 3.5**: triggers a GPU hang/reset (Mesa #5260); always leave Mesa's default profiling state intact.
- **RowMajor `B` (`v_lds`) in `ENTRY_WINO_COOPMAT_AMD`**: loses bank-conflict-free ColumnMajor `coopMatLoad` on RDNA 3.5, regressing Radeon 8060S across all widths (`R8F64` -18.6%, `C4F32` -6.9%, `C4F16` -10.8%).
- **Interleaved in-place `A` reload (`pipeA`) in `ENTRY_WINO_COOPMAT_AMD`**: breaks ACO's contiguous VMEM load clauses, regressing Radeon 8060S `R8F64` by -15.2%.
- **Prefetching `kb=1` weights into live temporaries (`T0..T3`) during `kb=0` in `F=64` `ENTRY_WINO_COOPMAT_AMD`**: raised VGPRs from 120 to 144, dropping occupancy from 12 to 10 waves/SIMD.
- **`[[dont_unroll]]` on the `wpi` loop in `ENTRY_WINO_COOPMAT_AMD`**: prevented cross-row scheduling in ACO (shader latency 24k → 41k cycles).
- **192-thread `16x4` `KB=2` layout for `F=96` `ENTRY_WINO_COOPMAT_AMD`**: same 12 subgroups/SIMD occupancy (`120` VGPRs) as the 384-thread `16x8` 2-tile-group kernel, but doubles global weight `A` loads, increases VMEM clauses (`25/35` vs `19/31`), and increases input halo ratio (`1.69x` vs `1.41x`), trailing in alternating 8060S runs (`1.177` vs `1.226 fps`, -4.0%).
- **Direct SSBO `coopMatLoad(w_buf)` in NVIDIA `F=96` `ENTRY_WINO_COOPMAT`**: bypassing `s_u` causes NVIDIA's compiler to emit scalar global loads and hidden shared-memory staging, regressing standalone 49-layer `R16F96` time on RTX 5070 Ti from 111.5 ms to 204–489 ms.
- **FP32 accumulation in NVIDIA `F=96` `ENTRY_WINO_COOPMAT`**: halves Blackwell HMMA throughput; even in a zero-spill 256-thread variant, 49-layer time rose +31% on RTX 5070 Ti (122.3 -> 160.6 ms) and +32% on RTX 5090 (48.3 -> 63.8 ms).
- **Higher-thread (`576`/`768` T) or single-half (`CM_NW=1`, `32x10`/`32x12`) NVIDIA `F=96` shapes, shared pre-transformed `s_v`, and precomputed input-index arrays**: exceed NVIDIA's per-thread register budget (spilling into shared memory) or add shared-memory barrier traffic (`149–232 ms` on 5070 Ti, `45.8` vs `43.0 ms` on 5090 for precomputed indices).
- **1-per-`ob` interleaved weight loads in NVIDIA `F=96` `ENTRY_WINO_COOPMAT`**: serializes global weight requests against MMA work, regressing `128`-thread 49-layer time on RTX 5090 from 43.7 to 57.6–67.9 ms.
- **1D/2D and per-group L2 cache tiling for `R8F64` (NVIDIA)**: 2D tiles (e.g. `480x360`, `640x360`, `960x540`) and whole-network horizontal strips on 36 MiB L2 (5070 Ti Laptop) and 96 MiB L2 (RTX 5090) pay shrinking-halo recomputation across 25 layers (52+ pixel border per tile) and extra dispatches that outweigh L2 savings; per-group L2-resident horizontal strips (1080p `strip_h = 48/64/96`, 1–2 residual blocks per group, 128-thread kernel on RTX 5070 Ti desktop, 48 MiB L2) also lost 10–15% vs full-frame (26.5–28.0 vs 23.9 ms) because L2 buffer reuse saved 1.2–3.2 ms while waiting at the end of each strip (wave-tail drain across serialized strips) cost 2.4–4.3 ms plus 1.5–2.7 ms of halo and small-dispatch overhead (empty barriers themselves were only 0.01–0.11 ms).
- **Winograd `F(4x2, 3x3)` and `F(4x4, 3x3)` on NVIDIA `F=64` cooperative matrices**: on real `R8F64` weights and 1080p clip frames, `F(4x4)` dropped 5.3–7.2 dB in Python FP16 simulation (below the 73 dB floor once hardware FP16 tensor accumulation is applied); `F(4x2)` kept accuracy (`-2.0 dB`, 87.7 vs 89.7 dB in Python), but 6 horizontal transform points inflated input/output transforms and accumulator/smem footprint past 168 registers and 32 KiB/WG, losing 25–50% speed vs `F(2x2)` on RTX 5090.
- **6-warp (`32x12` at 192T), 1-WG/SM (`32x12` at 384T / `32x16` at 512T), `CM_W2=2` overlapped weight prefetch, and `r=(0,3,1,2)` row reuse on NVIDIA `F=64`**: 192T splits `(2, 2, 1, 1)` across Blackwell's 4 warp schedulers, dropping to 1 WG/SM (6 warps/SM) above 128 registers (`63.1` vs `80.5 fps` on 5090); 384T/512T lose inter-WG barrier overlap (-20% on `F=64`); `CM_W2=2` (`76.9 fps`) and `r=(0,3,1,2)` (`78.3 fps` at `CM_FENCE=1`, or 174 regs > 168 at `CM_FENCE=2`) both trail the 128T `CM_W2=1` kernel (`80.5 fps`).
- **Emitting `OpFConvert` (`f16vec2(float)`) inside `F=64` `ENTRY_WINO_COOPMAT`**: triggers `tools/spirv_rte_half.py` to add `OpExecutionMode RoundingModeRTE 16` to the entire Winograd shader, expanding Blackwell SASS from 43.6 to 70.9 KiB and dropping `R8F64` on RTX 5090 from `80.53` to `78.36 fps`; use `unpackFloat2x16`/`packFloat2x16` bitcasts (with `packHalf2x16` for FP32 bias) so `RoundingModeRTE 16` stays off the Winograd module.

## Debug env vars

- `VSFEEL_ARTCNN_COOPMAT=0|1`: override the cooperative-matrix path (default on for NVIDIA on Linux and Windows with driver >= 615 on Turing, and AMD RADV RDNA 3+; falls back to plain on Turing below driver 615 and when the device lacks the extension or external handles).
- `VSFEEL_ARTCNN_COOPMAT_AMD=0|1`: override the AMD Wave64 cooperative-matrix kernel when `VSFEEL_ARTCNN_COOPMAT=1` (default on for AMD RADV; `0` falls back to the Wave32 cooperative-matrix kernel).
- `VSFEEL_LIMIT_FLOAT16=0` — tests only: a GPU without half-float arithmetic (NVIDIA before Turing),
  which gets the plain FP32 kernels.
- `VSFEEL_FOREIGN_DEVICE=0|1`: override the shared second `VkDevice` used for extensions VapourSynth's core device does not enable (default on).
- `VSFEEL_FOREIGN_IMPORT_CACHE=<blocks>`: override the max number of imported core memory blocks cached on the foreign device (default `8`, clamped `4..256`; on Windows, imported blocks count against VRAM twice).
- `VSFEEL_ARTCNN_SEC_CB=0|1`: override pre-recorded Winograd secondary command buffers (default on NVIDIA, off on AMD).
- `VSFEEL_ARTCNN_STRIP_H=<rows>`: override strip height in input rows (`0` disables stripping).
- `VSFEEL_ARTCNN_TILES=1|2|4`: override plain FP16 Winograd tiles per lane (`4` applies to `F=32` only; default from device tuning).
