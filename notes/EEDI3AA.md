# EEDI3AA — notes

Status: **shipped** — `core.vsfeel.EEDI3AA` fuses the exact `based_aa` chain
`Merge(H(Merge(V(x))))` in one call, one submit, both merges in-kernel (bit-exact
vs two-call chain u16/f16/f32). `dh=false`, `field>1`, single-rate; shares
`EEDI3`/`EEDI3H` args/kernels/batching (`notes/EEDI3.md`). `vsaa.py` wrapper,
`eedi3aa` benchmark entry, `tests/test_eedi3aa.py` ship.

Scoreboard — based_aa clip 3840x2160, medians of 3 (pre-wall-clock; ratios
only): u16 176 vs chains 26/37 (**4.7x**), f16 161, f32 125 vs 24/32 (**4.0x**).
f16 keeps intermediate `v`/O_0 half, rest f32; spelled-out narrowing
(`notes/EEDI3.md`) makes the half chain bit-exact. Absolutes are session-state
(161-198 fps identical work): grade on same-session pairs (`notes/METHOD.md`).

## Implementation

Semantics measured, not assumed:
- **`std.Merge` 0.5**: u16 `(a+b+1)>>1`, f32 `v1+(v2-v1)*0.5` bitwise. Fused merge
  is integer u16 after vcheck quantisation; f32 uses the chain's operand order.
- **Parity**: `field = d->field & 1`, overridden by `_FieldBased` (TOP→1,
  BOTTOM→0), then `(n&1)^field`. Vertical takes input `_FieldBased`;
  horizontal takes `field&1` with **no override** (input `v` is progressive
  scratch; comment at `fh0` in `eedi3.cpp`) — wrong here is a silent
  one-parity-wide error. Pairing: output `k` ← sub-frames `2k`/`2k+1` of input
  `k`. Props: input fps, `_FieldBased` progressive; must **not** halve
  `_DurationNum` as each chained call does. Additive only (EEDI3/H untouched);
  out of scope falls back: `direction != BOTH`, `double_rate=False`,
  `transpose_first`, Deinterlacer sclip, unsupported formats.
- `ENTRY_ASSEMBLEV` vertical merge; `ENTRY_COMPOSE` `comp_fuse` 1/2 (sub-pass 0
  parks in device-local `o0`, sub-pass 1 averages). `record_pass` over
  `kPrep/kHp/kRow/kVcheck/kTail`, one `Eedi3Job`/frame/sub-pass. One CB for the
  batch: v0, v1, h0, h1 groups with barriers; all share one scratch (`v` region
  feeds horizontal; no host gather). Output fresh GPU frame or shared
  unprocessed planes. The scratch is not cleared: no output depends on what it held
  (`POISON` fills it to prove that; `eedi3_fill_scratch`). AA geometry: vertical in `planes`,
  transposed in `aplanes`, shared regions aliased at `max(V,H)`.
- `vsaa.py`: `EEDI3.antialias` emits one `EEDI3AA` when
  `_fusable_geometry`/`_fusable_format` pass, else `super()`. Benchmark
  reference arms are vsaa itself (cannot drift); fused arm calls the plugin.

### `feel_aa` — whole chain resident (`vsfeel/vsaa.py`)
`based_aa` with input uploaded once; mask/EEDI3AA/downscale/postfilter on device
(nothing 4K crosses). Defaults follow `based_aa` (Box at exact integer ratio,
Catrom otherwise; antialiaser/postfilter pinned to vsfeel). The quotable
measurement is the NNEDI3 supersampler (ArtCNN cost is its own, ungraded here):
at `rfactor=2`, reference inserts 7 transfers, `feel_aa` none — so the gain is
transfers, i.e. driver property: default RADV 128.6 → 143.9 (**+11.9%**), with
`RADV_EXPERIMENTAL=transfer_queue` 142.4 → 144.6 (**+1.5%**; the flag alone
gives based_aa +10.8%). At 1080p with a transfer queue the chains tie; quote
both rows or the driver state. A scaler with no device path costs ~3%: measured
with Lanczos forced through the host rather than ArtCNN (identical graph, only
residency differs) **149.69 → 145.20 fps at 1200 f, medians of 3, 1080p jpbd
YUV420P16 downloaded output**, default driver. `_ensure_resident` already
collapses 4 auto transfers to 1 — the rest is the scaler's own round trip,
floor ~1.4 ms/frame, exposed on a lighter chain or a device without a ReBAR
heap. Four CPU-only steps
replaced (see `vsaa.py`): the edge mask (BasedAA's for Prewitt, `std.Sobel`),
`std.BoxBlur`, `std.Expr` (akarin avoidance), `core.resize` direct
(vstools proxy downloads even for Point) + resident NNEDI3 scaler; Box via
`core.vsfeel.Box` (resident upscale too, `notes/BOX.md`). Dependency notes:
`ArtCNN` needs `platformdirs` via `vsjetpack[scale]`; avoid `[full]`
(API3 bm3dcpu deprecation noise) and `amd` (mlrt-migx double LLVM registration
aborts at autoload).

### Tests
`tests/test_eedi3aa.py`: u16 exact oracle (field 2/3, mdis 3/20/40, nrad/vcheck
ranges, corners, Gray8/16/32 mclip, aliased/distinct sclip; f32 ≤1e-6 measured
5.96e-8; f16 chain-exact over f32 list), `_FieldBased` variants, YUV420 planes,
`planes=[1]` fused-merge pin, odd-width rejection, determinism/parallel/props,
validation. `test_python_backend.py`: fused==chain, fallbacks, odd geometry,
undeclared-param filtering.

## Performance

Row kernel is 77% of GPU time (prep 18%, vcheck 3%, tail 2.4%; GPUTRACE batch 4;
v0 prep includes input-upload wait, real ~291 µs), but GPU time is hidden:
ablating the row kernel moves the graded run -0.4% — the per-frame transfer bill
is the frame (`notes/EEDI3.md`; kernel ~1 IPC issue-bound there). Where
`feel_aa` still differs from `based_aa`, with our EEDI3 on both sides (360p):
u16 and f16 bit-exact with Point and Box, with Catrom on the GPU 2 codes (as the
upscaler, up to 37 in single pixels) and 4e-3; f32 ≤4e-7. The Prewitt mask is BasedAA's;
until 2.0.0 it came from `core.std`, chosen for its border, and moved pixels there;
fractional-rfactor Point supersample cannot match (GPU/CPU phase differs 0.78;
integer ratios unaffected).

- **An RTX 4090 wants small batches** (2026-12-26): up to 640 MiB of scratch, also for
  EEDI3H, and 448 for EEDI3 (`Tuning::eedi3h_batch_mib`, `eedi3_batch_mib`). fps with
  frames in video memory, 16 requests, driver 595.99.02, `vram/12` (1334 MiB) / capped:

  | | u16 | f32 |
  |---|---|---|
  | `feel_aa` at 1080p | 224 / 634 | 292 / 409 |
  | EEDI3AA at 2160p | 140 / 426 | 259 / 347 |
  | with `mclip` | 238 / 794 | 353 / 535 |
  | EEDI3 at 2160p | 684 / 1786 | 1695 / 1641 |
  | with `mclip` | 1017 / 2714 | 1712 / 2169 |
  | EEDI3H at 2160p | 1723 / 1710 | 1465 / 1467 |
  | with `mclip` | 2312 / 3257 | 2585 / 2492 |

  VapourSynth makes frames and the buffers of `createGPUBuffer` exportable, and the row
  pass gets slow there once many frames of a batch use both. With the export request
  alone taken out by a Vulkan layer, EEDI3 does 1903 instead of 684 fps. Why is unknown.
  Two other ways out lose elsewhere: a scratch that isn't exportable
  (`allocateGPUMemory`) gains the same, but costs an RTX 3090 up to 17% and a 3060 up to
  9%; 768 MiB for every card costs an RTX 5090 up to 29%. An RTX 4090 D was not
  measured and keeps `vram/12`.

## Historical

- **2026-12-23 — 3.2x (u16) and 3.8x (f32) faster on a Radeon 8060S at 3840x2160,
  output bit-identical**: the shared row kernel (`notes/EEDI3.md`), and no scratch
  clear (about 10% of a 1080p f32 frame). The scoreboard and shares here are older.
- **2026-11-19 — vertical merge fused into vcheck** (+1% 5060, +3.3% XTX):
  para vcheck writes merged rows directly, deleting a dispatch + vout trip;
  all-or-nothing, para-only, bit-identical merge math.
- **2026-11-16 — output staging for compose tail (+24%)** (publish once after
  four groups; vertical BLIT direct). **Planes staged per batch (+25%)**
  (in-place pad reads slow on 5060; 7.7% cost XTX, NVIDIA-only).
- **2026-10-18 — f16 third depth, chain-exact** (half `v`/O_0; first cut folded
  narrowing into an FMA — `half_rne` fixed it, `notes/EEDI3.md`).
- **2026-10-12 — previous banner/batch-knee void** (pre-fix harness; same-session
  results kept, 1.6-1.8x projection superseded by 4.7x/4.0x).
  **2026-10-02 — `oracle_f32` failures were EEDI3-core `precise`/window-sum
  bugs**, fixed in `eedi3.comp` (not AA-specific).
- **Pre-R80 cost model (mechanisms only; totals void):** vcheck was 47% (serial
  walk), row 42%; `NOVC` ceiling 1.33x; round-2 host-split reading was wrong at
  ns=8 (waits included other streams — GPU-bound). `NOPAD`/`NOXPOSE` ~0% (clock
  noise). V-then-H is a data dependency (H windows need committed V values;
  column-sequential walk cannot fuse). Direction sub-passes independent except
  shared scratch — overlap is ns=1 latency only (GPU saturated from ns=8).
  Row kernel ~25% by faithful ablation (`PROBE=12`; deleted-row arm leaves
  `dmap` stale → cheap vcheck). Compose merges in VRAM (vcheck 0 falls back).
- **Dead ends:** GPU K-compaction `ENTRY_ASSEMBLEK` (chroma planes untouched, undiagnosed —
  re-probe dispatch on a second plane first); CPU merge (-4.8%) and DSTHOST
  (-59%) (re-reads/import VM cost); k-outermost mask gather (~2x, prefetcher);
  `pbt` packing / walk-chain breaking (dead in `notes/EEDI3.md` round 20;
  `PROBE=4` is not a pbt probe); unmodified-row parallel vcheck (changes output;
  suite is bit-exact oracle).
- **2026-10-05 — wrapper forwards `hp`, reads native signature** (vs-jetpack
  sends it; signature filter forwards; BM3D wrapper previously keyed on its
  advertised signature which always appends `chroma` — native now decides).
- **2026-11-10 — batch knee 8** (plan `vram/12` up to 8; AA 7 at 2x2160p;
  `SCRATCH_MB` override; scoreboard pre-dates it). **2026-10-03 — knee 4 +
  row priced** under harness RADV env (transfer queue sets the knee).
- **Rounds 2-8:** fused worth only 1.0-1.07x over chain (two Merges + materialisation
  ~9%); benchmark arms must go through vsaa itself (capability matrix fixed
  Round 3: vszipcl/cu have EEDI3H no mclip, vk2 reverse — mclip worth +47%);
  rounds 4/5 cost model; Round 7 invalidate fix
  (pre-R80 host path gone); scratch cleared per submission (`NOCLEAR` restores);
  Round 8 hardening deleted with port; design brief realised (`QUEUES` never
  existed — core owns the queue).
- **2026-09-29 — odd AA geometry rejected** (`in_w/2` left last column
  unwritten; both-axes parity guard, wrapper falls back). **Merge is per plane**
  (reading `planes[0].o0_bytes` skipped the fuse for `planes=[1]` — 1229 codes
  off; each plane reads its own). **Wrappers drop undeclared params** (native
  `__signature__` filter in `backend.py`; defensive since args grew no-ops).

## Open work

- Row kernel is the lever: its open items are in `notes/EEDI3.md`. A win there speeds
  the shared EEDI3/EEDI3H core by the same factor and leaves the ratio where it is.

## Do not retry

- **Commit between horizontal sub-passes** (publishes h0's unwritten plane;
  commit once after h1).
- **Row/`pbt` levers on AA** (SGSIZE64/K=1, packing): dead, `notes/EEDI3.md`.

## Debug env vars

All `VSFEEL_EEDI3_*` (no AA namespacing); shared knobs in `notes/EEDI3.md`.

- `..._BATCH=<n>` (default `vram/12` plan; `=1` A/B control). `..._GPUTRACE=1`
  per-phase stamps (diagnostic; `_GPUTIME` alias). `..._SKIP=<kernels>` ablation.
  `..._VPARA=0` serial vcheck. `..._STAGE`/`..._OSTAGE` staging (off). `..._SYNC`,
  `..._TIMING`, `..._TRACE` banner.
- `..._POISON=<hex>[:<region>]` — overlay
  pattern to expose unwritten-region dependence (changes output).
