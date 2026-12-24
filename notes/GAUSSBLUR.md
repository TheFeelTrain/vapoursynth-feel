# GaussBlur — notes

Status: **shipped on the R80 GPU API**. The core owns every transfer; the filter
owns its pipelines, one weights buffer and one exec pool. A radius up to 80
(sigma 27; 40 on NVIDIA) takes **one pass** without a scratch buffer, wider kernels take
**two passes** through a float buffer. u16 and f32 are bit-exact against vszipcl
at every sigma; f16 is stored half around f32 arithmetic and may land on the
other side of a rounding tie (under 0.01% of samples, one step).

Radeon 8060S, RADV 26.2.4, real footage held in VRAM, fps (*vszip approximates here*):

| | before | now | vszip 25 |
|---|---|---|---|
| 1080p u16, sigma 0.5 | 20 680 | 22 692 | 24 315 |
| 1080p u16, sigma 1.5 | 9 421 | 20 648 | 19 330 |
| 1080p u16, sigma 4 | - | 23 680 | 10 024 |
| 1080p u16, sigma 8 | 9 153 | 17 500 | *11 590* |
| 1080p u16, sigma 20 | 6 304 | 10 646 | *9 009* |
| 1080p u16, sigma 56 | 1 125 | 4 386 | *4 405* |
| 1920x1079 u16 (vszip exact), sigma 8 / 56 | - | 20 531 / 4 617 | 8 741 / 1 162 |
| 1080p f32, sigma 1.5 / 8 | 6 928 / 6 666 | 10 990 / 11 158 | 11 421 / *8 147* |
| 1080p f32, sigma 56 | 1 125 | 3 867 | *3 761* |
| 2160p u16, sigma 1.5 / 8 | 1 968 / 1 905 | 6 293 / 5 348 | 6 260 / *3 505* |
| 2160p u16, sigma 56 | 287 | 1 062 | *1 250* |

vszip switches to a half-resolution approximation from sigma 6 on planes with
even sides of 64 or more (its `pyramid` mode). Crop one row to compare with its
exact path. vszipcl is the reference for the output, not for speed.

## Implementation

`gaussblur.comp` has three entries built from two parts: `blur_column` (16 rows
of one column) and `blur_tile_rows` (rows of a tile in shared memory).

| entry | workgroup | reads | writes |
|---|---|---|---|
| `gauss` | 256x1 | plane, by column | tile, then plane |
| `vert` | 64x1 | plane, by column | f32 scratch |
| `horiz` | 256x1 | f32 scratch into the tile | plane |

- **`CONVOLVE` slides the samples, not the weights.** N outputs share N + KLEN - 1
  samples and each weight is one scalar for all of them, so the loop body is N
  fused multiply-adds per tap and nothing else. Taps outside the kernel are never
  emitted, which is also what keeps a NaN or infinity inside its own window.
- **Tile** (`single_pass_tile`): 32 rows of up to 256 columns to radius 32, then
  16 rows of up to 512, both 32 KiB. A lane blurs 4 samples of a row in the
  narrow tile and 12 in the wide one. The width divides the plane evenly.
- **Two passes**: the horizontal tile has 8 rows, fewer when the borders no longer
  fit, and then fewer lanes. They also run at small sigma where the single pass'
  tile does not fit the device, which on 16 KiB is any but a narrow plane.
- **Weights are uniform buffers**, one block per plane setting, picked by a
  specialization constant. A block holds a radius up to 8191. `weights()` reads
  them in one of three ways, chosen at creation:
  - directly: Radeon, and NVIDIA's two passes;
  - through a register, NVIDIA's single pass: a uniform value in every multiply-add
    is slow on Ampere (0.82x of storage at sigma 10 on an RTX 3060). A Radeon 8060S
    loses up to 22% this way (`gauss_copy_weights` in the device table);
  - from storage on lavapipe, which crashes on a uniform load in a subgroup without
    an active thread (Mesa 26.2.4, 26.3.3 and main; storage loads are guarded).
- **Frame path**: every plane's first pass, one barrier if any plane has a second.
  Identical planes share pipelines but never scratch, which would race.
- Stores are groups of four samples, so the last one of a row may reach into its
  padding. The pitch is a multiple of 32 bytes, so it never leaves the row.

### Unsharpen

`core.vsfeel.Unsharpen` is `vsrgtools.unsharpen`, clip + (clip - blurred) * strength. It is
the same entries built with `SHARPEN`, which changes only the store. That costs up to 20% at
2160p on an RTX 5070 Ti and 5% on a Radeon 8060S. `given` does it alone, for a finished
blurred clip. GaussBlur's own modules do not change with it.

- The blurred samples of whole numbers are rounded to the clip's depth before the
  difference, as the reference's are, and the last step is one `fma`, as akarin.Expr's is.
- **The blur is not the one of `unsharpen(clip)`.** That is zimg on the CPU, a Gaussian
  resize to the same size: 14-bit weights, rounded between the directions, the edge sample
  repeated. It has one tap more on the right and below, 0.001 at sigma 1.5, which moves the
  picture 0.005 pixels left and up. In 16 bits that is up to 55 steps on the test clip and
  136 at most, more in the outer 5 rows and columns. With vsfeel's backend, or a finished
  blurred clip, integers are identical and floats differ by rounding.

## Performance

- **Small and medium sigma are memory-bound.** The two-pass form moved 25 MB per
  1080p u16 frame, 16.6 of them scratch, and ran at the DRAM limit of a Radeon
  8060S from sigma 1.4 to 10. One pass moves 8.3 MB. A plain copy kernel is no
  faster than the blur at sigma 1.5 there (24.7k fps u16, 12.3k f32), so nothing
  is left to win below about sigma 3.
- **The narrow tile stores whole cache lines** (4 samples per lane, lanes side by
  side): +18% over 12 samples per lane on f32 at sigma 1.5. Above radius 32 the
  arithmetic counts more, and 12 is up to 7% faster.
- **The wide tile is about border columns.** At radius 59, 256 columns blur 1.9
  columns per output column and 512 blur 1.3: 112 → 93 us (u16, sigma 20).
- **Uniform weights help where the arithmetic counts.** GPU time against the same
  kernels with the weights in storage, 1080p, u16 / f32 (2026-12-24):

  | sigma | 1.5 | 4 | 6 | 10 | 20 (two passes) |
  |---|---|---|---|---|---|
  | RTX 5070 Ti Laptop | 0.99 / 0.99 | 1.09 / 1.06 | 1.17 / 1.24 | 1.62 / 1.54 | 1.12 / 1.09 |
  | RTX 2080 Ti | 1.04 / 1.04 | 1.09 / 1.10 | 1.20 / 1.13 | 1.22 / 1.18 | 1.05 / 0.99 |
  | RTX 3060 | 1.08 / 1.02 | 1.04 / 1.06 | 1.15 / 1.08 | 0.98 / 1.07 | 1.06 / 1.06 |

  In fps on the laptop, 8 requests: 1.40 / 1.34 at sigma 10. A Radeon 8060S is
  level from sigma 0.5 to 20.
- **Large sigma is arithmetic.** At sigma 56 the two passes need 1.4 G
  multiply-adds; at one per lane and cycle the 8060S takes 194 us and the kernels
  about 210. Dual-issue code (32-lane subgroups, 80% paired) was not faster.
- **Crossover** (8060S): u16 ties at radius 74 and loses 6% at 89; f32 still wins 11%
  at 89. 80 serves both.
- **A rolled-up tap loop is the failure to look for.** A `min()` in a trip count
  kept RADV from unrolling and put selects around every sample. Check `v_cndmask`
  in `RADV_DEBUG=asm`: one or two (the edge mirror) is right.

Bench: `MANGOHUD=0 uv run tools/benchmark.py --filter gaussblur
[--gaussblur-args "sigma=X"] [--format u16|f16|f32]`.

## Historical

- **2026-12-23 — one pass to radius 80, kernels rewritten.** Replaces the fused
  kernel to radius 3 (it read the plane once per tap and column), the rolling
  weight window (a register move per output and tap) and the horizontal pass that
  read its scratch one element at a time off NVIDIA (727 → 100 us at sigma 56 on
  an 8060S). The Turing crossover of 2 and `VSFEEL_GAUSS_HORIZ_LDS` described
  those kernels and are gone.
- **2026-12-08 — undecorated half conversion is driver-defined** (NVIDIA
  truncates; `tools/spirv_rte_half.py` stamps `RoundingModeRTE 16`).
- **2026-11-29 — coalesced stores let the output copy go** (+25% u16 on an RTX
  5060). Scattered stores into a core plane are per-sector writes there.
- **2026-11-16 — input copy per frame** (+65% on an RTX 5060, a loss on an RX 7900
  XTX and on Turing). Measured with kernels that read each sample many times.
- **Half scratch and half arithmetic** lost: scalar half loads still cost a slot
  each plus a conversion.
- **u16 variants were invalid Vulkan** until `vulkan1.1` (SPIR-V 1.0 declared
  16-bit storage as Uniform).

## Open work

- Where two passes overtake one is unmeasured on NVIDIA below GB20x. On an RTX 5070
  Ti Laptop two passes are 5% slower at radius 36 and 6-8% faster at 48; on a 5090 the two
  are level at 60 (1080p) and two passes win by 8% at 2160p. One pass loses
  12-27% at 90 on both.
- Two passes between sigma 27 and 45 are still partly memory-bound. Running them
  in bands whose scratch stays in the L2 cache is untried.
- A half-resolution mode like vszip's would be the next step at large sigma. It
  changes the output, so it needs its own decision.

## Do not retry

- **32-lane subgroups** on RADV: 5-7% slower at sigma 56, 9% at sigma 16.
- **12, 20 or 24 rows per column** instead of 16: within 2% at sigma 56.
- **Half scratch** (-25%): see Historical.
- **A branch per tap** in the convolution: it blocks load pipelining.
- **Weights broadcast once per subgroup**: 0.08x on an RTX 3060, 0.4x on an RTX 5070
  Ti Laptop, both at sigma 10.
- **12 samples per lane in the narrow tile** on NVIDIA: 0.90x to 1.11x of 4 samples
  from sigma 1.5 to 10, no pattern (RTX 5070 Ti Laptop).

## Debug env vars

- `VSFEEL_GAUSS_TIMING=1` — host stages at destruction (summed over concurrent
  frames: read as split, not absolute).
- `VSFEEL_GAUSS_GPUTRACE=<n>` / `VSFEEL_GAUSS_GPUTRACE_RANGE=<n>` (default 100/40;
  in-CB stamps, printed at destruction; 0 disables; needs timestamp bits). `k0` is
  the single or the vertical pass, `k1` the horizontal one. Planes overlap.
- `VSFEEL_GAUSS_THRESHOLD=<r>` — widest radius of the single pass, 0..128 (0 is
  always two passes). `VSFEEL_DEBUG=1|2`, `VSFEEL_TRACE=1|2` shared trail.
