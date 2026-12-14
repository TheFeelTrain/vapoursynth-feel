# EEDI3AA — notes

Status: **shipped** — `core.vsfeel.EEDI3AA` (`Eedi3AaCreate`, `src/filters/eedi3/eedi3.cpp`), on the shared
`EEDI3`/`EEDI3H` argument string: the exact `based_aa` chain
`Merge(H(Merge(V(x))))` in **one plugin call, one submit**, both 50/50 merges
folded into the kernels. Runs on the R80 GPU API (`vnode:gpu` in/out, one exec
pool) and batches output frames per submission like `EEDI3` (see
`notes/EEDI3.md`); `field`, `mdis`, `nrad` and `vcheck` are unchanged. Bit-exact
vs the two-call chain for u16, f16 and f32. Specialised `dh=false`, `field>1`,
single-rate. The `vsfeel/vsaa.py` wrapper, the `eedi3aa` benchmark entry and
`tests/test_eedi3aa.py` ship.

Scoreboard — real based_aa clip (jpbd 2x Point → 3840x2160; the table is a
pre-wall-clock 1000 f/ns=8 session, medians of 3; the current harness uses
`--seconds` and the ratios are the part to quote):
`tools/benchmark.py --filter eedi3aa --format <u16|f16|f32>` (the default
device-resident, resident-output mode), medians of 3):

| bit depth | vsfeel | vszipcl chain | eedi3vk2 chain |
|---|---|---|---|
| u16 | 176 | 26 | 37 |
| f16 | 161 | - | - |
| f32 | 125 | 24 | 32 |

`README.md`'s f16 row (155) is a different session; this session measured 161.

- **4.7x the faster reference chain on u16, 4.0x on f32, +28% over f32 on f16.**
  f16 keeps the intermediate `v`/O_0 half (the chain's frames are half) and the
  rest f32; the merge's narrowing is spelled out (see `notes/EEDI3.md`'s f16
  section), which is what makes the half chain bit-exact.
- Same-session A/Bs, still valid as relative results: the R80 port's
  interleaved pair (+4%) and the fused call against the two-call chain
  (1.01–1.07x, 6x600 f order-reversed). The absolute fps they were recorded
  next to, and the batch-knee sweep, are void (Historical).

## Implementation

### Semantics that must be reproduced exactly

Measured, not assumed — do not re-derive from intuition.

- **`std.Merge(a,b)` weight 0.5** (`.scratch/merge_semantics.py`, random GRAY16, 512
  samples): u16 `(a+b+1)>>1` (0 mismatches; `(a+b)>>1` 263 wrong, half-even
  131); f32 `v1 + (v2 - v1) * 0.5` bitwise. The fused merge is **integer u16,
  after** the vcheck's quantisation; the f32 arms use the reference expression
  with the chain's operand order, so f32 is bit-exact too.
- **Parity** (`Eedi3GetFrame`'s `field`, `Eedi3AaGetFrame`'s `base`/`fh0`):
  `field = d->field & 1`, overridden by the frame's `_FieldBased` (TOP→1,
  BOTTOM→0), then `(n&1) ^ field`. Vertical sub-frames take the input's
  `_FieldBased`; horizontal ones take `field & 1` with **no override**, because
  their input `v` is a progressive scratch region, not a frame
  (`Eedi3AaGetFrame`, the `fh0`/`fh1` comment) — wrong here is a silent
  one-parity-wide error.
- **Merge pairing:** output frame `k` pairs sub-frames `2k`/`2k+1`, both from
  input frame `k` (`Eedi3AaGetFrame`, one `Eedi3Job` per sub-pass per frame).
- **Props:** N frames at the input's fps, `_FieldBased` progressive; the fused
  filter must **not** halve `_DurationNum` the way each chained call does
  (`Eedi3GetFrame` halves it under `d->field > 1`; `Eedi3AaGetFrame` only sets
  `_FieldBased`).
- **Additive only:** EEDI3/EEDI3H and their tests stay untouched. Out of scope
  (falls back to the chain): `direction != BOTH`, `double_rate=False`,
  `transpose_first`, a `Deinterlacer` sclip, unsupported formats.

- `ENTRY_ASSEMBLEV` is the vertical merge (one dispatch per plane) and
  `ENTRY_COMPOSE` carries `comp_fuse` 1/2: sub-pass 0 parks its plane in the
  device-local `o0` region, sub-pass 1 reads it back and averages —
  `ENTRY_ASSEMBLEV`/`ENTRY_COMPOSE` in `src/filters/eedi3/eedi3.comp`, the `comp_fuse` arms in
  the compose entry point.
- `record_pass(d, cmd, jobs, njobs, phase)` over `PassPhase`
  `kPrep`/`kHp`/`kRow`/`kVcheck`/`kTail`; one `Eedi3Job` per frame per sub-pass
  (`Eedi3Job`/`PassPhase`/`record_pass`, `src/filters/eedi3/eedi3.cpp`).
- `Eedi3AaGetFrame`: one exec context and one CB for the whole batch. Four
  sub-pass groups run in order — vertical v0, vertical v1 (`kAssembleV`),
  horizontal h0, horizontal h1 (`kCompose`) — each `kPrep` → barrier → (`kHp` →
  barrier when `hp`) → `kRow` → barrier → `kVcheck` → barrier → `kTail`, with a
  barrier between groups (`Eedi3AaGetFrame`'s four-sub-pass loop). All four share
  the frame's one scratch buffer (the `GpuBuffer scratch` in
  `Eedi3AaGetFrame`); the vertical merge writes the intermediate `v` into the
  scratch's `v` region and the horizontal pass reads it from there, so nothing is
  gathered to the host and
  there is no CPU blit.
- Output is `newGPUVideoFrame` when every plane is processed, else
  `newVideoFrame2` sharing the unprocessed planes from the source
  (`Eedi3AaGetFrame`).
- The scratch is allocated and filled with 0 once per frame (the batch loop calls
  `Eedi3AaGetFrame` per frame), so a pass reading a region it never wrote gets
  the benign value; `VSFEEL_EEDI3_NOCLEAR=1` opts out and `VSFEEL_EEDI3_POISON`
  overlays a chosen pattern (`eedi3_fill_scratch` / `eedi3_poison_scratch`,
  called from `Eedi3AaGetFrame`).
- `vsfeel_eedi3_create` `aa` mode: vertical geometry in `planes`, horizontal (the
  transpose) in `aplanes`, sized up front for the larger of the two; every region
  the two geometries share is placed once at `max(V, H)` and they alias it
  (`vsfeel_eedi3_create`'s `d->aa` / `aplanes` branch).
- `vsfeel/vsaa.py`: `EEDI3(vsaa.deinterlacers.EEDI3)` overrides `antialias` to
  emit one `EEDI3AA` call when a `_fusable_geometry`/`_fusable_format` check
  passes, else `super()`; `vsfeel.EEDI3` is a PEP-562 lazy re-export, so
  `import vsfeel` never needs vsaa.
- `tools/benchmark.py`: reference arms are the `vsaa` EEDI3 antialiaser itself
  (`should_h`/`supports_mclip`/the `Interleave([s,s])` sclip/`field = tff + 2`
  all come from vsaa, so they cannot drift); the fused arm calls
  `core.vsfeel.EEDI3AA` directly.

### `feel_aa` — the whole chain resident (`vsfeel/vsaa.py`)

`feel_aa(clip, ...)` is `vsaa.based_aa` with the chain on the device: the input is
uploaded once and the mask, EEDI3AA, downscale and postfilter all run on it, so
nothing 4K crosses the bus.

Its defaults follow `based_aa` (`ArtCNN` supersamples; the downscale keeps
`based_aa`'s rule, `Box` at an exact integer ratio and `Catrom` otherwise) with
the antialiaser and postfilter pinned to vsfeel's own. The **measurement** below
is the `NNEDI3` supersampler, which is the configuration to quote: `ArtCNN` is a
learned model whose cost is its own, so it is not a config this repository grades.

At `rfactor=2, supersampler=vsfeel.NNEDI3(), use_mclip=True` the reference graph
inserts 7 transfers and `feel_aa` none, so the whole gain is those transfers --
which makes it a property of the driver as much as of the filter. Medians of 3,
2000 f of 1080p jpbd YUV420P16, `vspipe -e 1999 ... --`:

| RADV | `based_aa` | `feel_aa` | |
|---|---:|---:|---|
| default | 128.6 | 143.9 | **+11.9%** |
| `RADV_EXPERIMENTAL=transfer_queue` | 142.4 | 144.6 | **+1.5%** |

The flag is visible in the banner the core prints: without it, "no transfer
family so transfers use a second compute queue"; with it, that clause is gone.
A real transfer family lets the copies run on the DMA queue and overlap, so
`based_aa` gains **10.8%** from the flag alone and `feel_aa`, having no copies to
accelerate, moves 0.5% (noise). **At 1080p with a transfer queue the two chains
are the same speed** -- the +11.9% is a measurement of the default driver, not a
property `feel_aa` can claim in general. Quote it with its driver state or quote
both rows.

**A scaler with no device path is allowed, not refused, and costs about 3%.** The
fallback is measured with Lanczos forced through the host rather than ArtCNN
(identical graph, only the residency differs): 149.69 -> 145.20 fps at 1200 f,
medians of 3, 1080p jpbd YUV420P16 downloaded output, default driver.

The host frame is read by EEDI3AA's `clip` and `sclip` and again by the pscale
blend, so the core was inserting four transfers -- the scaler's own 1080p
download plus three 4K uploads. `_ensure_resident` uploads it once instead,
taking the auto-inserted count to one. That is the right structure, but on this
box it is **not** where the 3% is: the same pair measured 149.27/144.79 before
the change, so collapsing the redundant copies moved it ~0.3%, inside noise. The
cost is the scaler's own round trip and its host-side work, which on an
EEDI3AA-bound chain (~5.7 of 6.7 ms) and a ReBAR box mostly overlaps. The floor
is still the transfer time, ~1.4 ms/frame, so it grows with the supersample and
would be exposed on a lighter chain or a device without a ReBAR heap.

Four library steps had to be replaced, each a wrapper around a CPU-only plugin:

- `core.std.Prewitt`/`Sobel` instead of vsmasktools' routing, which sends every
  integer clip to the `edgemasks` plugin (see Performance: that operator is the
  incorrect one at the border);
- `core.std.BoxBlur` instead of vszip's (`box_blur`), identical on float and
  1 LSB apart on integers;
- `core.std.Expr` for `pscale_blend` and `MeanMode.MEDIAN`, whose vsexprtools
  path goes through the CPU-only `akarin` plugin;
- the scalers themselves. vskernels' `scale` cannot be used on a resident clip
  at all -- vstools' function proxy downloads the frame before every call it
  wraps, even for `Point` -- so the kernel name and parameters go to
  `core.resize` directly, and `vsfeel.NNEDI3` overrides its closing
  `ComplexScaler` with a resident one.

`Box` is `resize2.Custom` (CPU-only), so the chain calls `core.vsfeel.Box`
instead; it scales either way on the device, including the upscale a Box
supersampler at `rfactor` > 1 asks for. See `notes/BOX.md` for what it
reproduces and how closely.

`ArtCNN()` needs `platformdirs` for its ONNX model cache, so the `jetpack` and
`dev` dependencies pull `vsjetpack[scale]`, the smallest extra that has it.
`[full]` adds a dozen plugins the suite never touches, among them
`vapoursynth-bm3dcpu`, which is built against API 3 and prints a deprecation on
every VapourSynth process. `amd` is unusable: `mlrt-migx` registers an LLVM
analysis a second time and aborts the process at plugin autoload, before any
filter runs.

### Tests

`tests/test_eedi3aa.py` — **u16 exact oracle** over field 2/3, mdis
3/20/40, nrad 0..3, vcheck 0..3, alpha/beta/gamma corners, Gray8/16/32 mclip
present/absent, aliased and distinct sclip; the same for f32 under a 1e-6 bound
(measured max 5.96e-8) and for **f16, where the chain oracle is exact** over the
f32 case list with Gray8/GrayH/none mclip and the three sclip forms (the fused
half chain reproduces the chain's per-frame half rounding); `_FieldBased`
progressive/TFF/BFF input (u16 and f16); YUV420 all
planes (u16/f32) and YUV420PH (f16), `planes=[0]` (chroma passthrough) and
`planes=[1]` (chroma-only must take the fused merge vs the chain); odd
processed-plane width and odd subsampled chroma width rejected; determinism,
multi-stream and parallel load; props (N frames, input fps, `_FieldBased`
progressive) vs the chain; input validation.
`tests/test_python_backend.py` adds the wrapper cases (fused == chain, the
`direction != BOTH` fallback, backend selection, odd-geometry fallback,
forwarded parameters the plugin does not declare).

## Performance

The `ns=` and frame-count configs in this section predate the wall-clock
harness; current `tools/benchmark.py` runs use `--seconds`, so quote the ratios
and the mechanisms, not those absolute frame counts.

**Absolute fps is state-dependent; the table is one session's medians.** The same
build has measured 161 to 198 fps on this workload with *identical* GPU work (two
runs 11% apart reported phase sums of 22719 and 22921 µs per batch, so the kernels
and clocks matched and only the gaps between submissions differed). Grade on
same-session interleaved pairs (`notes/METHOD.md`).

`VSFEEL_EEDI3_GPUTRACE=1` stamps every phase of every sub-pass inside the
submission's command buffer (it waits that submission out, so it serializes the
pipeline: a diagnostic, never a benchmark config). 2x2160p u16, mclip+sclip,
batch 4, per batch of ~3 frames:

| sub-pass | prep | row | vcheck | tail |
|---|---|---|---|---|
| v0 (vertical, parity 0) | 1971* | 3729 | 128 | - |
| v1 (vertical, parity 1) | 291 | 3625 | 132 | 172 (assembleV) |
| h0 (horizontal) | 409 | 3009 | 135 | 73 (compose) |
| h1 (horizontal) | 416 | 2989 | 135 | 178 (compose+fuse) |

\* v0's prep also carries the command buffer's prologue: the wait for the input
upload's producer pairs, which is PCIe time, not compute. The real prep is ~291
us per sub-pass.

So the **row kernel is 77% of the GPU time**, prep 18%, vcheck 3%, tail 2.4%.
That GPU time is hidden, not the frame: ablating the row kernel end to end
changes the graded run by −0.4% (176.1 → 175.5 fps, interleaved 6×2-repeat A/B,
default: resident GPU input, no download), because the per-output-frame
transfer bill is the frame (`notes/EEDI3.md`). The kernel itself is attributed
in `notes/EEDI3.md`'s Performance section; the short version is that it is
ALU-issue bound at ~1 IPC, not load bound.

**Where `feel_aa` still differs from `based_aa`**, measured on 1080p against the
reference chain:

- u16: only the mask. `vsaa` builds it through `edgemasks`, whose
  Prewitt is wrong on the 1-pixel border ring (up to 41228, quantised to 8-bit
  steps) where `core.std.Prewitt` matches the reference formula exactly; the
  rest of the chain is bit-exact.
- f32: the same operators on different devices. The core's CPU and GPU
  paths round differently (`std.Prewitt` by ~5e-7 on this clip), and where that
  straddles the mask's binarize threshold a few pixels move by up to ~1.5e-2 —
  `mask=False` drops the bound to 1e-5, which is how the flip was isolated.
- f16: both chains round every step to half, so they agree to ~1e-5 mean and
  ~1e-3 max (measured 1.1e-5/9.8e-4, 360p GRAYH, Point/Catrom), with the same
  mask-threshold flips as f32 underneath.
- a `Point` supersample at a fractional `rfactor` cannot match: the core's GPU
  Point resize samples a fractional ratio with a different phase than its CPU
  path (0.78 apart on a bare 1.5x upscale). Integer ratios are unaffected.

## Historical

- **2026-11-19 — the vertical merge is fused into the vcheck (+1% RTX 5060,
  +3.3% RX 7900 XTX).** The AA chain's `ENTRY_ASSEMBLEV` merge ran as a second
  dispatch over the whole v frame; the para vcheck now writes each parity's
  merged rows directly (`v[y] = merge(src[y], vout[y>>1])`), deleting the
  dispatch and the vout round-trip. The fusion is all-or-nothing across every
  vertical job and plane and only on the para vcheck; other paths, EEDI3 and
  EEDI3H pay three extra descriptor writes and nothing else. u16/f16/f32 merge
  math matches the assembler bit for bit; the EEDI3/EEDI3H/EEDI3AA suites pass.
  Same-session ABBA, 1080p16 field=3 mdis=20 nrad=2: RTX 5060 35.70→36.26 /
  35.52→35.90 / 36.22→36.54 fps (three sessions); RX 7900 XTX 192.4→198.9 fps
  (36 samples, spread 13%, default cache).
- **2026-11-16 — output staging ships for the compose tail (+24%).** The fused
  chain publishes once after the four sub-pass groups; the vertical EEDI3 BLIT
  stays direct. `VSFEEL_EEDI3_OSTAGE` overrides.
- **2026-11-16 — the clip, sclip and mask planes are staged per batch (+25%,
  1080p16).** On an RTX 5060 the pads' in-place reads measured several times
  slower than a private copy, so each submission's planes are staged first:
  **20.8 -> 26.0 fps**. The copy costs 7.7% on the RX 7900 XTX, so staging is
  NVIDIA-only by default (see `notes/BILATERAL.md`).
- **2026-10-18 — f16 ships as a third depth and is bit-exact against the chain.**
  The intermediate `v`/parked O_0 and the io frames are half, everything else
  f32; 161 fps against f32's 125 (+28%) at the scoreboard config. The first cut
  was not exact because the compiler folded the merge's per-frame half rounding
  into an f16 FMA (one half ulp, amplified to ~2% of pixels by the horizontal
  DP); `half_rne` in `src/filters/eedi3/eedi3.comp` fixed it. See `notes/EEDI3.md`'s f16
  section and its Historical entry.

- **2026-10-12 — banner re-measured; the previous table is void.** Its absolute
  fps (96.3 pre-port, the 159.2/153.2 port pair, the 45.3/25.8/28.1 reference
  chains) and the batch-knee sweep (183.1 → 198.7) were taken against the
  pre-fix benchmark harness (`notes/METHOD.md`). The two same-session A/B
  *results* are kept in the banner; the 1.6–1.8x projection the old banner
  closed on is superseded by the current 4.7x/4.0x.
- **2026-10-02 — the `oracle_f32[case4-*]` failures were the EEDI3 core, not
  the AA chain.** They measured 0.002 against the 1e-6 oracle because the fused
  chain's f32 EEDI3 sub-passes lost DP argmins to missing `precise` qualifiers
  and incremental window sums; both are fixed in `src/filters/eedi3/eedi3.comp` and the case
  is back at 0. The premise (which pixels the distinct sclip leaves alone) was
  never content-specific.

**Cost model** (pre-R80 and pre-wall-clock; 2x-2160p, mdis=20, vcheck=2, ns=1,
steady state, four sub-passes / two submissions) from the
`VSFEEL_EEDI3_GBENCH` profiler:

| stage | x4 / frame | share |
|---|---|---|
| vcheck (serial row walk) | ~11 ms | **47%** |
| row kernel (DP + backtrack + interpolate) | ~9.7 ms | **42%** |
| compose / assemble-v | 1.87 ms | 7.6% |
| xpose + pad builder | ~0.5 ms | <2% |
| **total** | **~23.2 ms** | |

`gpu_busy_percent` polls 100 for an ns=8 run and the wall matches the total: the
frame **is** GPU work. `timestampPeriod` is 10 ns/tick on Navi31 (assuming 1.0
under-reported every stage 10x).

- **1.33x is the ceiling for vcheck-side work.** `VSFEEL_EEDI3_NOVC` (deletes
  vcheck + vcopy) is the only large lever: 84 → 111 fps at ns=8 on the 2x-2160p
  synthetic; the other 53% is the EEDI3 algorithm. Round 2's host-split
  conclusion was wrong — "58 ms of 72 ms is fence waits" is uninterpretable at
  ns=8 (those waits include the other seven streams); the truth is GPU-bound.
- **`NOPAD`/`NOXPOSE` are worth ~0%** (ns=1: 30.86 → 31.01 → 30.98 fps); an
  earlier +15%/+17% quote was clock noise. Do not spend anything there.
- **V-then-H is a data dependency, not a choice**: H's cost windows are computed
  on the vertically interpolated values, and fusing both DPs into one kernel is
  not expressible (H needs the vertical walk's committed result over a
  neighbourhood while that walk is column-sequential).
- **The two sub-passes within a direction are independent** (V0 even rows, V1
  odd, same frame, results only merged), serialized **only** by shared scratch
  (`pad_dev`, pbt, R'). Giving each its own would overlap them but would **not**
  raise ns=8 throughput — the GPU is saturated; it is an ns=1 latency win.
  Streams already reach that ceiling: ns=4..32 measured 75.9 / 87.4 / 88.6 /
  90.5 / 90.6 / 90.4 fps (flat from 8 up).
- **Row kernel is ~25%, not 35%.** Real based_aa clip, 2000 f, ns=8, 5
  interleaved reps (within-arm spread 1.3%): fused 98.2 → 150.4 fps with the row
  kernel deleted, but that arm leaves `dmap` stale so vcheck takes its cheap
  `dirc == 0` branch; the faithful ablation (`PROBE=12`, real dmap) is ~1.25x.
- **The LDS vcheck is not selected by default**: the gate is
  `p.vcheck_lds = !p.vcheck_para && want_lds && d->have_lds && key.width <= MAXW_LDS`,
  and `VPARA` defaults to 6, so `vcheck_para` is true and the LDS ping-pong is
  off. `VSFEEL_EEDI3_VCLDS=1` together with `VSFEEL_EEDI3_VPARA=0` selects it;
  `MAXW_LDS` (`src/filters/eedi3/eedi3.cpp`, from `-DEEDI3_MAXW_LDS`) is a **column count**,
  not bytes (3840 ≤ 4096). `ENTRY_VCHECK` otherwise uses the global-read
  (empty-row-skipping) form, and the two horizontal planes are 50/50-merged
  inside `ENTRY_COMPOSE` in VRAM (vcheck 0 falls back). Together, round 6:
  fused 89.7 → 108.8 fps (pre-wall-clock 1200 f × 4 order-reversed reps),
  bit-exact vs the old path (30 real 4K frames, 497 MB/arm byte-identical);
  `benchmark.py --filter eedi3aa` then measured ~121 fps at ns=8 (vszipcl 48.6,
  eedi3vk2 36.2).
- **Dead end — GPU K compaction (`ENTRY_ASSEMBLEK`).** One kernel merging
  src+vout *and* emitting both compacted column matrices was **bit-exact for
  luma but left every chroma plane untouched by the dispatch**, in ReBAR and
  non-ReBAR alike; ramp/constant probes showed plane 0 written and planes 1/2
  never written, and forcing plane 0's pipeline, reversing dispatch order,
  disabling the pipeline cache and enabling validation changed nothing. Never
  diagnosed; reverted. If retried, first prove the dispatch runs for a *second*
  plane (a 5-line ramp probe settles it).
- **Dead end — CPU merge / DSTHOST.** CPU merge of the kept columns (compose
  writes interp-only, CPU interleaves): **−4.8%** over 8 order-reversed reps
  (385.5 → 366.9 fps on EEDI3H), because the extra 16.6 MB source re-read +
  merge ALU costs more than the 8.3 MB PCIe + 8.3 MB VRAM it saves.
  Direct-to-frame host-pointer import (`VSFEEL_EEDI3_DSTHOST=1`): 534 → 216.6 fps
  (**−59%**) — the per-frame import/destroy is a global VM cost a pointer cache
  would not remove.
- **Dead end — mask gather / pbt / vcheck.** `gather_mask_bitmat` k-outermost
  order: 64 concurrent row streams defeat the prefetcher, ~2× slower than the
  y-outermost 16-row group. The mask gather's ALU is not where the time is
  (16.6 MB of mask reads is inherent; the byte transpose is ~0.3 ms/frame at
  ns=1 vs ~0.8 ms of read). 2-bit `pbt` packing and breaking the walk's serial
  load chain are both measured dead on the current kernel (`notes/EEDI3.md`
  round 20); `PROBE=4` ("no pbt store") is not a valid pbt probe — it
  short-circuits the whole row kernel (v_row 2.9 → 0.005 ms), ablating the DP
  rather than the stores. A parallel vcheck reading the *un*modified previous
  row is rejected: it changes the output and the AA suite is a bit-exact oracle.

### Round history

- **2026-10-05 — the wrapper forwards `hp`, and reads the native signature.**
  vs-jetpack 2.2.6 sends EEDI3's `hp` (2.2.4 carried the field but never put it
  in `get_deint_args`), and vsfeel registers `hp` as the half-pel search, so the
  2026-09-29 note's "accepted no-op" reading no longer holds for it: the
  signature filter forwards it, and the chain and the fused path match the
  plugin call bit-exactly with `hp` set. The same round, the BM3D wrapper
  decided what to forward from its own *advertised* signature (which always
  appends `chroma`), so a build whose BM3D has no `chroma` still received
  `chroma=0` and failed; the native signature decides now. No perf change.

- **2026-11-10 — the batch knee is 8, so the plan follows the cap and AA is
  11.5% faster.** B=4 (the 2026-10 auto plan) 177.5 vs B=7 197.9 fps at the
  scoreboard's geometry (2x2160p u16, ABBA, n=12). The byte targets behind that
  4 were the knee below, which this note already records as taken against the
  pre-fix harness. The plan is now "as many frames as `vram/12` holds, up to 8",
  which gives AA 7 at 2x2160p (its frame is 162.4 MiB) and EEDI3 8.
  `VSFEEL_EEDI3_SCRATCH_MB` is the cap override. The scoreboard's 176 fps was
  measured with the old plan.

- **2026-10-03 — the batch knee moves to 4 and the row kernel is priced.** Re-swept
  the batch under the harness's own RADV env (the transfer queue is what sets the
  knee): B=3 189 / **B=4 198** / B=5 197 / B=6 175 fps, so the auto rule's target
  went 512 → 768 MiB with the cap at `budget/12`. With the shared core's row-kernel
  work (notes/EEDI3.md), an order-reversed 4×1000 f same-session pair measures
  183.1 → **198.7 fps (+8.5%)**; 971 tests pass. The GPUTIME attribution (Performance)
  is new: it is what showed the row kernel at 77% of the GPU and the input-upload
  wait hiding inside v0's prep, i.e. that this filter is GPU bound where the
  vertical one is transfer bound.

- **Round 2 — implemented**, 585/585 tests green. The 1.6–1.8x projection
  failed: worth 1.0–1.07x over the vsfeel chain, only the two `std.Merge` nodes
  and the intermediate frame materialisation (~9%).
- **Round 3 — benchmark fidelity.** The arms were a hand-rolled based_aa
  reimplementation assuming the opposite of the plugins' real capabilities:
  vszipcl and vszipcu both register `EEDI3H`, support no mclip; eedi3vk2 has no
  EEDI3H but does support mclip. Noise clip (640x360 → 2x Point, 16 frames,
  ns=8): **eedi3vk2 129.6 fps without mclip vs 190.2 with it (~+47%)**. Fixed
  by driving the arms through the `vsaa` antialiaser itself (145 tests passed).
- **Rounds 4/5 — cost model, then corrections.** The profiler gave the table
  above and superseded round 2; it was never committed, and "the LDS vcheck is
  off at 3840" was wrong (see the `MAXW_LDS` bullet).
- **Round 7 — correctness (pre-R80; the host staging path is gone).**
  `Eedi3AaGetFrame` never *invalidated* the two
  GPU-written staging regions it reads (merged `v`, the composed planes), only
  flushed them, so a non-coherent device would gather a stale `v`; mirrored
  EEDI3's invalidate per fence wait. No perf change; no-op here (133/133 with a
  forced-`coherent=false` build, zero VUIDs).
- **2026-09-25 — the per-submission scratch is cleared before any pass runs**
  (`src/filters/eedi3/eedi3.cpp`), so a pass reading a region it never wrote in that submission
  gets 0, the benign value for every flag in it, instead of recycled pool
  contents. Measured inert on healthy frames (no pixel changes); `..._NOCLEAR=1`
  restores the old behaviour. No perf change.
- **Round 8 — hardening (superseded by the R80 port).** The hand-built
  32-byte-aligned `VkMappedMemoryRange`s and the `deint_row_u16/f32`
  streaming-store predicate were removed with the upload/download path; no live
  code to preserve.
- **Superseded design brief**: its buffer-reuse map, implementation order, reuse
  map, testing plan, benchmarking plan and risk list are all realised in code.
  Its `VSFEEL_EEDI3AA_QUEUES` knob never existed, and neither does the
  `VSFEEL_EEDI3_QUEUES` cap it named — the core owns the one compute queue.
- **2026-09-29 — odd AA plane geometry rejected.** `a.rows = in_w / 2` left the
  last column of an odd processed plane width unwritten (the compose kernel
  stores only columns `2k`/`2k+1`), i.e. recycled VRAM every frame; the
  create-time parity guard now checks both axes for `d->aa`, and `vsfeel/vsaa.py`
  falls back to the chain for odd geometry. No perf change.
- **2026-09-29 — the fused 50/50 merge is per plane.** The fuse flag was read
  once from `planes[0].o0_bytes`, so a `planes` subset omitting plane 0
  (`planes=[1]`) dispatched `comp_fuse=0` and wrote one unmerged horizontal
  sub-pass; each plane now reads its own `cfg.o0_bytes`. Measured 1229 codes off
  the chain at u16, `planes=[1]`, mdis=5, nrad=1, frame 0 of the noise clip,
  before the fix. No perf change.
- **2026-09-29 — the wrappers drop parameters the plugin does not declare.**
  vs-jetpack's EEDI3 dataclass forwards its own keys (`hp` at the time, which no
  vsfeel entry registered), and VapourSynth rejects unknown keywords before
  dispatch, so every wrapper path failed to build. `FeelBackend._dispatch` and
  the fused path now filter kwargs against the plugin's own `__signature__`
  (`vsfeel/backend.py`); the argument string later grew
  `hp`/`ucubic`/`cost3`/`opt` as accepted no-ops, so the filter is now defensive.
  No perf change.

## Open work

- **The row kernel is the remaining lever: 77% of GPU time and 39% of the
  graded frame** (the rest is the transfer bill, `notes/EEDI3.md`). A win there
  changes the shared EEDI3 core, which speeds EEDI3/EEDI3H by the same factor
  and leaves the ratio where it is. Its measured items are the ring-shift
  register (`PROBE=15`, ~12% of it) and the three-window redundancy
  (`PROBE=14`, 8.2%, needs a 2|u|-deep delay line); the vcheck is 3% of GPU
  time, so a parallel form cannot move the ratio.

### Do not retry

- **A commit between the two horizontal sub-passes** publishes h0's unwritten
  plane (h0 stores to the o0 scratch); commit once, after h1.
- **Row-kernel / `pbt` levers on the AA workload** (SGSIZE 64 / K=1, `pbt`
  packing): measured dead. Attribution and the live item are in
  `notes/EEDI3.md` (Performance / Open work).

## Debug env vars

All are `VSFEEL_EEDI3_*`; there is no `..._EEDI3AA_*` namespacing. EEDI3AA reads
the shared core's knobs plus its own `..._NOCLEAR`/`..._POISON`.

- `..._BATCH=<n>` — output frames per submission (default from the scratch
  target, see `notes/EEDI3.md`); `=1` is the A/B control.
- `..._GPUTRACE=1` — per-phase GPU timestamps inside the
  submission's own command buffer (serializes the pipeline; diagnostic only).
  The former `..._GPUTIME` spelling still works.
- `..._SKIP=<kernels>` — omit `mask,pad,row,vcheck,tail` from the
  recording, to price a kernel end to end. Changes the output.
- `..._VPARA=<n>` — vcheck form: 0 = serial row walk (A/B control), 1..6 =
  parallel with that many Jacobi steps (default 6).
- `..._VCLDS=1` — force the LDS vcheck ping-pong back; needs `..._VPARA=0` (the
  two forms are mutually exclusive). Global reads are the default.
- `..._NOCLEAR=1` — skip the per-submission scratch clear.
- `..._POISON=<hex>[:<region>]` — fill the scratch, or one region (`pad`, `dst`,
  `dmap`, `rempty`, `vout`, `o0`, `v`, …), with a pattern, so two runs differ
  exactly on the pixels that depend on unwritten scratch. Changes output by
  design.
- `..._TIMING=1` — per-frame host stage split (acquire/alloc/record/submit).
- `..._STAGE=1|0` — stage the clip, sclip and mask planes per batch, or read
  them in place (default: the device row; see `notes/EEDI3.md`).
- `..._OSTAGE=1|0` — publish the output through a private copy, or write the
  plane directly (default: the device row).
- `..._SYNC=1` — additionally wait each submission out and report its wall time.
- `..._TRACE=1` — one-shot creation banner: VRAM accounting, per-plane region
  layout.
- `EEDI3_PROBE` / `EEDI3_MAXW` — CMake cache vars: shader ablation level and the
  LDS vcheck max width (`-DMAXW`, `-DEEDI3_MAXW_LDS`); see `notes/EEDI3.md`.
