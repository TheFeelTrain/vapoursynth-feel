# Method — notes

Method that is not one filter's: how to find where a reference kernel's lead
comes from, and the discipline that keeps a port honest. These rules are binding
the way a filter note is; start at `## Typical workflow` when porting a filter or
optimizing one.

## Typical workflow

The order to work in; the two sections below are the detail behind it.

1. Read the reference implementation for the filter in `reference/`.
2. Check the current vsfeel implementation and its tests.
3. `uv sync` once per checkout (and after dependency changes), then build and
   install with `tools/install.sh` and take a benchmark + test baseline; build,
   install and test are never one chained command.
4. **Measure the host/GPU split before optimizing** (the chrono probe), then run
   an ablation ladder (remove-all / remove-half) to find which side is actually
   the limiter. Do not assume it is the kernels.
5. Optimize / port, keeping each candidate behind an env opt-out so it can be
   A/B'd in situ (`--ab-b-env VAR=1` for knobs, `--ab-so new.so old.so` for
   binaries); rebuild, install and re-measure after each candidate.
6. Re-benchmark and re-test; keep going until vsfeel is faster than the
   references while still passing all tests.

## Comparing a vsfeel kernel against the reference kernels

When a vsfeel filter is slower than a reference on the same GPU, the win is
almost always kernel *codegen* or *launch structure*, not the algorithm.
vszipcl (OpenCL) is the AMD reference; vszipcu is CUDA and NVIDIA-only, so it
is compared on an NVIDIA box. This is the method that worked for DFTTest:

1. **Profile each GPU kernel of the references directly** before theorizing.
   For ROCm references use `rocprofv3 -S --kernel-trace --memory-copy-trace --
   vspipe test.py /dev/null` with a synthetic BlankClip input (decode never hides
   the kernels). Time your own kernels with warm in-command-buffer timestamps:
   reset the pool and stamp inside the one submitted CB, arm on a warm frame
   (frame 0 runs at idle clocks; check `pp_dpm_sclk`), read back with
   `vkCmdCopyQueryPoolResults` + `WAIT_BIT` (reset and stamps share one CB or
   pool reuse races; a never-submitted CB reads back epoch values). Correlate
   structure (caches, launch config, streams) before trusting a theory:
   DFTTest's frame cache was worth only ~+24%, not the whole lead.
2. **Compare compiled instruction streams, not just time.** Disassemble OpenCL
   references offline (`/opt/rocm/llvm/bin/clang -x cl -target amdgcn-amd-amdhsa
   -mcpu=gfx1100 -O3 -cl-std=CL1.2 -cl-denorms-are-zero <filter>_kernels.cl`, then
   `llvm-objdump -d`); for our SPIR-V, `RADV_DEBUG=asm` dumps ACO ISA and
   `RADV_DEBUG=shaderstats` prints VGPR/LDS/occupancy (with
   `MESA_SHADER_CACHE_DISABLE=1` — a cache hit dumps nothing). Counts are only
   comparable at equal unroll structure (a fully-unrolled kernel vs a rolled
   dual-issued body can differ 10x on paper and tie): check loop-branch counts
   first, and always report Subgroups-per-SIMD, LDS and spill/scratch beside the
   count — a lower count with halved occupancy is a regression. Count guards
   (`v_cmp*`, `v_cndmask*`, predicated/address ops) separately from FP ops
   (`v_fma`, `v_rcp`, `v_mov`, `s_mov`, `v_dual_*`): guards can outnumber FMAs,
   and a 3x instruction-count gap means ~2.5x time.
   Schedule-damage signatures when diffing: doubled `buffer_load_*` (a branch
   if-converted into loads on both sides), an `s_load_b128` spike (push-constant
   pressure past the guaranteed 128 B), `v_dual_*` drop + `s_waitcnt` explosion
   (broken dual-issue). Code carrying no pipe work hides behind the pipes, so
   shrinking it can measure flat.
3. **Find the bloat source in the higher-level IR first.** DFTTest's culprit
   was `filter_type` as a **runtime push constant**: all 7 filter branches
   stayed alive with full-precision divisions while OpenCL's `#if FILTER_TYPE`
   template kept one reciprocal. Fix: make it a Vulkan **specialization
   constant** (`layout(constant_id = N)`, `VkSpecializationInfo` at pipeline
   creation, `if (FILTER_TYPE == ...)` chains — `#if` can't see spec constants
   but an if on one folds). Result: ~40% fewer instructions, ~14% faster.
4. **Check the host dispatch matches the shader's workgroup config.** A stale
   `blocks/4` grid with a `SUB_BLOCKS=8` shader launches 2x idle workgroups.
5. **Cut a ranked intermediate to the depth its *consumer* reads.** BM3D's
   temporal search kept a per-lane top-8 because the *spatial* search needs all
   eight, but the temporal consumer only ever reads the top `PS_NUM`
   (`merge_group(PS_NUM)` feeds `ginsert8` and the next step's centres).
   Rebuilding it at depth `PS_NUM` cut the insert's shift from seven steps to
   one and its live registers from 24 to 6: ~23% off the kernel, VGPR 216 →
   192, occupancy 7 → **8 waves/SIMD** — two wins from one cut, because the
   register half crossed an occupancy cliff. The equivalence is a lemma, not a
   hope: in a k-way merge the k-th output is the k-th smallest of the union, so
   per-lane depth k is sufficient for a global top-k. Audit every top-k,
   candidate list and best-match set by asking what the *downstream* stage
   reads, not what the producer computes — the producer is almost always wider.
   Moving such a structure to shared memory instead is a trap; see "Respect the
   compiler's register tradeoffs" under Porting discipline below.
6. **Unroll a rolled scan loop by hand, N candidates wide, and hoist the loads.** `#pragma
   unroll` is a no-op in glslc/GLSL (byte-identical SPIR-V), and ACO only unrolls where
   registers allow. When a loop body ends in a long serial chain — a sorted insert, a
   dependency-carrying reduction — the next iteration's *independent* loads sit behind it,
   and every resident wave reaches the same `s_waitcnt` at once, so occupancy cannot hide
   it. Issuing four candidates' loads before consuming any took BM3D's estimation kernel
   ~20% off. Sweep the width: 2/4/8 is a shallow optimum, because register pressure
   eventually wins.
- **Declared shared memory changes a kernel's speed on NVIDIA, even unused**: 1.07x to
  1.25x on Turing, down to 0.93x on the 50 series (`notes/DEBAND.md`).
- **A GPU stamp is not a kernel time until it passes the memory roofline and the
  submission's own state.** The first interval of a submission also carries the previous
  frame's drain, so a 1x1 dispatch reported 1941 µs before the identical full dispatch
  reported 32 µs; 25 MB in 32 µs is 780 GB/s on a ~448 GB/s part, so it was no kernel.
  Cross-check every stamp against the bandwidth and the frame's actual work before quoting
  it.

General lesson: make every branch fixed per invocation (filter type, bit depth, window
shape) a specialization constant or `#if` so the shader compiles to its cheapest form. A
guard varying per *element* but fixed by the loop indices is the same target one level
down: split/peel so the statically-true/false region carries no test, with compile-time
bounds (a runtime bound stops the unroll and gives the gain back). For branches varying
per frame, ship two pipelines (a branchless fast variant plus a mixed fallback,
host-picked per dispatch): a uniform `if` in a hot loop if-converts into loads on both
sides (measured 2x slower) and ACO will not save you.

## Porting discipline

**Design floors: 256 invocations, 32 KiB of workgroup memory.** The core
refuses anything below Vulkan 1.4; core Vulkan's 128 invocations cannot exist
there, and no 1.4 part is known to ship the 16 KiB it still permits.

Lessons from porting DFTTest and NLMeans that go beyond the method above:

- **MVP first, verbatim.** Port tables, index math, and formulas from the
  reference line-for-line and get the tests passing before optimizing
  anything. Afterwards, every bug you find will be in your own new code, not
  in the ported algorithm.
- **Hold a bit-exact oracle against the closest reference where one exists.**
  Exactness (not just tolerance) is what makes aggressive structural changes
  verifiable in minutes — loose bounds cannot catch a one-column indexing
  slip. Pair small targeted tests with real-content checks; they catch
  disjoint bug classes. When grading two builds against it, read the whole
  failure inventory, not a sample: which cases moved, and by how much, says
  which code path changed. If a bound is unavoidable, scope it to the path that
  measured it and leave the strict assertions everywhere else, saying why in the
  test.
- **A recorded dead end decays: re-test it against the CURRENT code, and
  record the mechanism, not the verdict.** "Host-visible VRAM is poison (27.6
  fps)" and "reading staging directly collapses to 178 fps" were both true for
  the technique that was tried (ordinary cached stores into uncached memory)
  and both false for a different technique on the same memory (NT stores: +29%
  on EEDI3). Before inheriting a dead end, ask whether your variant actually
  shares the failed mechanism. The strongest signal that one is stale is that
  **another filter in this repo already ships the thing the notes call
  impossible** — nnedi3 had the exact ReBAR NT-store upload. When notes and
  shipped code disagree, read the code.
- **A creation-time variant needs a test pinning it.** A kernel, precision or
  tiling chosen from a device limit or a parameter is invisible in the pixels: a
  silent fallback passes every correctness test and shows only as fps. Assert
  the choice from the creation banner's own numbers, forcing the boundary with a
  device-limit knob so sibling planes take different variants.
- **For a semantics-preserving rewrite, build inputs that straddle the new
  code's decision boundaries.** The oracle alone was not enough: EEDI3's
  replacement mask predicate was off by one (`>= 130` for `>= 129`) and both
  binary masks and uniformly-random masks passed, since neither can see a
  threshold error; only masks concentrated at 120–139 exposed it. Run the old
  and new implementations side by side across distributions that target every
  threshold, rounding and tie-break. Comparing both against a reference is
  weaker: the reference may itself be permissive.
- **Test every threshold with 8 bit material raised to 16.** Its differences sit exactly
  on thresholds, where a rounding that a driver merges decides (`notes/DEBAND.md`). To find
  such places, compare with a build with `NoContraction` on all float operations.
- **Compose variants from shipped filters before writing new code.** A
  geometric or parametric transform of an existing filter is often a few
  invokes with zero new state: correct by construction, with a free
  self-consistency oracle; new kernels are for what composition cannot do.
- **Only noise-clip comparisons against the reference prove correctness.**
  Constant/BlankClip input hides bugs (the references themselves deviate at
  borders on such input).
- **Trust only end-to-end benchmark fps medians over full windows.**
  Three 2 s runs, three more when they spread over 3% (5 s runs when pinned). The
  first second, up to 15% slower, is not counted. No longer runs: at the power limit,
  NVIDIA drivers 615 and 620 stall 4 s after the first frame, which took 10% off 3 s runs.
  GPU traces swing run-to-run, and a deep pipeline's per-kernel timings include
  other frames' work: attribute kernels only in serialized traces. A change
  that does not move the fps median did not happen. Identical binaries swing
  too: compare same-session pairs or full-window medians, never short bursts,
  and repeat 3x before debugging a one-shot trace that moved. When one plugin
  swings while the other stays flat, triage in order: repeat the same command
  5x, interleave alone-vs-pair, poll `pp_dpm_sclk` / `gpu_busy_percent`
  *during* the run (a single read afterwards only sees idle), then thermals and
  host load, then **harness memory** (the bimodal rule below). Same-session
  pairs stay fair through all of it; grade on those, and repeat the run before
  trusting an absolute number.
- **Do not let frames of one filter share a submission.** It gains 1.4x to 2.1x on
  a single light filter (RTX 5090, 16 requests), but a frame that queues at every
  filter loses its back-to-back run through a chain, and with it the cache:
  GaussBlur, Repair, GaussBlur at 1080p on an RTX 5060 fell to 0.72x in f32 and
  0.85x in 16-bit 4:2:0, even with one frame per submission. Smaller batches,
  priority for frames inside a chain and sharing only at the first filter did not
  help (2026-12-24).
- **A GPU filter's fps carries the chain's transfers unless the output side is
  dropped, which is the benchmark's default.** vspipe's output node is a CPU
  node, so left alone the core downloads a GPU-resident output — a per-frame
  transfer that scales with the frame size and that any filter faster than it
  loses to. The benchmark instead runs vspipe with its `--` no-output target,
  which consumes the output with `sgfAllowGPUResident`: nothing reads the
  pixels, so no download is inserted, the graph stays as the script built it,
  and only the filter's own compute is measured. `--download` puts the output
  transfer back, so an A/B between the two says whether it is transfer-bound.
  **Read the residual before the number.** With the download gone what survives
  is the harness's own per-frame cost, and the cached frames must be served from
  an `m`-frame node whose cache is pinned
  (`std.SetVideoCache(node, mode=1, fixedsize=1, maxsize=m)`): an unpinned node
  whose only consumer requests strict-spatial frames has caching disabled
  (`VSNode::updateCacheState`), so every timed frame redoes the upstream work —
  a full-size BlankClip generation and a fresh `GPUUpload`. Pinned, the residual
  is a few µs/frame and independent of the frame size, which is what
  `tools/benchmark.py` does. A filter whose compute is smaller still can be read
  with in-command-buffer GPU timestamps (the per-filter probes in the notes).
- **Prove the host/GPU split before optimizing anything.** Add a small env-gated
  chrono probe around the frame path and read it on real content first: kernel
  work that looks dominant from reading code is routinely not the bottleneck.
  Reset the stage clock after each blocking acquire, cross-check summed stages
  against wall-clock (milliseconds for a microsecond memcpy is a bug), and read
  `record`/`submit` for host cost: `acquire` is the exec ring sleeping. Keep
  durable probes in-tree; delete one-shots.
- **"I removed the work and nothing changed" is a RESULT, not a failed probe.**
  On EEDI3, deleting the entire DP + backtrack + interpolate changed fps by −1%:
  the GPU kernel was fully hidden behind the host path at that stream count. The
  correct conclusion is *the frame is host-bound and the GPU has spare
  capacity* — stop tuning kernels and go count CPU bytes. Frame cost is roughly
  `max(GPU, host)` per stream, so which side you are on can only be read off an
  ablation, never inferred from kernel timings. Build the ladder as remove-all →
  remove-half → remove-one so the answer is unambiguous.
- **An isolated microbenchmark proposes; only an in-situ same-session A/B
  decides.** A standalone C program said plain `memcpy` beat the NT-store path
  3.7×; in the real filter that same change *lost* (blit 6.1 → 10.4 ms/frame,
  481 → 401 fps), because the isolated test has no competing streams, no other
  cache pressure and no write-combining contention. Prefer a **runtime knob plus
  a same-session sweep of the real binary** — ten lines, and both arms are
  measured under identical conditions. Reach for the scratch C program only to
  rule a mechanism *out*, never to pick a winner.
- **Price an input read before pricing a kernel, and again after a core update.**
  In November 2026 a core frame plane was 1.2x-5.7x slower to read than a private
  copy on an RTX 5060; in December, with R82, the copy only cost on all five
  NVIDIA cards tried, another RTX 5060 included.
  Gate a device workaround on the vendor, part and compiler in
  `src/core/vsfeel_devices.h`, never the OS.
- **Minimize bytes moved, then minimize copies — and count reads per source
  byte, not just copies.** Transfer buffers in the narrowest
  exactly-representable type and widen on load (native u16 pad instead of f32
  halved EEDI3's pad-build and pad-read traffic at once). Then audit the
  frame for a buffer whose *same source bytes* two different loops read:
  merging the second pass into the first while the row is still cache-hot is
  nearly free (+3.5% on EEDI3, deleting a frame-sized DRAM re-read).
- **Do not invoke a graph node to normalize an input your kernel only reads as
  a predicate.** EEDI3 used to force every mask through `SetFrameProps(_Range=1)
  -> resize.Point -> Gray8` for a whole extra full-frame pass; Gray8/16/f32/f16
  masks are now read directly and the u16 predicate is exactly `v >= 129`, so
  the node is gone for an instant +8% on the native path (10/12-bit masks still
  take the conversion). Whenever a filter adds a std/resize/format node at
  create time, ask what the consumer actually needs from it; a monotone
  transform or a threshold can usually be folded into the native data. Verify
  equivalence exhaustively when the domain is small; 65536 values is a proof.
- **Sweep workgroup shape across workload configs, not just the default.**
  The best tile is a function of the algorithm's workload params (window
  radius, taps, halo overfetch), not a universal constant — a shape that
  ties at one config can win 50% at another and collapse at a third, so
  sweep the matrix (block candidates × representative configs) and re-verify
  under the shipped configuration, since overlap changes amplify or shrink
  shape effects. Where the matrix shows a clear workload-dependent winner, auto-
  select the default from the workload params (only when the user leaves the
  args unset — the `mapGetInt` error flag distinguishes explicit from
  default, and explicit args are always respected). Never inherit shapes
  across redesigns: a spill-free shape at one radius can spill at another,
  so check `shaderstats` (VGPR spill/scratch) per matrix cell. Re-run the
  sweep after every structural change: when the gain shrinks as a workload
  parameter grows, the remaining cost is in a sibling path whose share grows
  with it (boundary rows/columns, tail iterations, the small/fallback case),
  and the same mechanism usually applies there too.
- **Spec constants can size arrays when the dimension is a spec-constant
  expression** (NLMeans' `NLM_S` LDS tiles); `-D` is for a non-specialized literal.
- **Respect the compiler's register tradeoffs.** ACO raises VGPRs deliberately
  for load ILP at an occupancy cost; forcing registers down often regresses.
  Read `RADV_DEBUG=shaderstats` before assuming more waves would help.
  **LDS is not a way out.** Three attempts to move kernel-live data into shared
  memory (a resolved match group, per-lane sorted lists, loop-invariant
  centres) each *raised* VGPRs 216 → 240 and dropped occupancy 7 → 6
  waves/SIMD; two lost 5–90%. Staging only helps a constant index: a dynamic
  one adds address registers and longer live ranges. Diff VGPR and
  subgroups/SIMD on every edit; one register step is a wave here.
  `requiredSubgroupSize` is the same lever: forcing wave32 halves
  Subgroups-per-SIMD; VOPD's f32 packing does not compensate (GFX11 has no
  INT VOPD). A blanket sweep (1080p, 5 s runs, 12-sample ABBA medians) lost
  on every filter with a sizable kernel: Box 25.4%, Bilateral 4.5%, EEDI3
  3.2%, EEDI3AA 1.7%, WNNM 1.6%, GaussBlur 1.5%, BM3D 1.9% (DFTTest and
  NNEDI3 neutral). Never blanket-flip it.
- **RADV can drop half of a condition** (Mesa 26.2.4, 32-lane waves): of `row < pc.rows
  && lane != n`, also as `lane < 31` or `lane > 0`, only the lane's half stays, and so for
  `a || lane == n`. Make it one comparison, as `in_plane()` in `eedi3.comp`. To find it:
  `RADV_DEBUG=asm` has `s_bitset0_b32 exec` or `s_bitset1_b32 exec`.
- **Reduced-precision storage needs explicit range management** (fp16 hit a
  subnormal cliff; scaling values up on store and down on load fixed it).
  Measure the actual drift against the reference and agree on the accuracy
  policy with the user before relaxing any tolerance. The same care applies to
  any fold that rounds an operand *before* a subtraction: near-equal operands
  are where the cancellation lives, so test the fold on that case.
- **One descriptor set per buffer role; aliased sets fail silent and look
  fast.** If two paths need different buffers on the same binding (e.g. pad
  reads upload while fused writes download on binding 1), they need separate
  sets — sharing one silently redirects writes out of bounds (all-zero output
  at *higher* fps). BlankClip never catches this. After any memory-path
  change, noise-diff against the reference *before* trusting fps.
- **Check bounds with GPU-assisted validation, and with a control**
  (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_GPUAV_ENABLE=true`). The layer
  compares every dispatch of a command buffer with the buffers bound last, so with several
  dispatches it hides real errors, and reads through addresses it checks only against
  whole buffers. Give every dispatch a descriptor set of its own in a test build, end
  each range where the plane ends, and guard address reads. A read one element past the
  end whose value nothing uses is a control that is safe in any kernel. Try odd sizes:
  EEDI3 wrote past its plane only at a width of 31.
- **A bimodal measurement is a bug to chase, and the harness's memory budget
  is part of the measurement.** One binary swung 143–260 fps on consecutive
  f32 runs while the GPU-bound reference stayed flat at ~190: the framework's
  `max_cache_size` and the harness's decoded-frame cache are additive, and
  together they exceeded RAM. Shrink the *test-specific* cache, not the shared
  one: lowering `max_cache_size` made the timed region re-run the upstream
  chain and collapsed *every* plugin by 3–4×.
- **A subprocess that aborts with `free(): invalid pointer` after printing
  `RESULT` is MangoHud, not the filter** — its implicit Vulkan overlay layer
  aborts on teardown under high concurrency; `tools/test.sh` forces `MANGOHUD=0`.
- **Decompose kernel cost with short-lived probes**, not theory: kill the
  theory with arithmetic first (bandwidth: taps × bytes × pixels vs bus; value
  range vs subnormal; tile halo overfetch vs LDS budget), then ladder the
  probes: remove-all (empty/box kernel) for the ceiling, remove-half (one cost
  center) to attribute. Implement them as temporary `-D` variants or env flags,
  back the `.comp` up first, measure, revert immediately. Re-rank the
  shares by addressability: the largest is usually the algorithm's own floor
  (a per-tap transcendental, a format's resolution), so work the next one down
  — and pin the rest with an arm. Expect plausible theories to be wrong — one
  seemingly expensive memory-access pattern measured neutral because it was
  L2-resident.
  When the model names a cost, delete it in a scratch build and measure: a
  probe that disagrees with a confident model (barriers modeled 10x over real
  cost here) is always right. **Start with the guards**: a per-element mask,
  select, clamp, skip test or bounds check costs issue slots whether or not it
  fires, often more than the arithmetic it protects. Delete it in a scratch
  build (wrong output is the point), revert, and read its speed as a price tag,
  never a result; if an ablation built for one hypothesis moves the frame
  beyond what that hypothesis explains, drop it. Price a guard by its *dynamic*
  count: a body test is paid per iteration, and N items per thread multiply it.
  Where profilers are unavailable, bound cost centers with workload-shape
  variants instead: inputs that isolate each stage (all-skip, full-work, no
  auxiliary data) read ceilings straight off end-to-end fps.
  **An ablation that changes the data is not an ablation.** BM3D's
  `NOSEARCH=1` kill-switch made every candidate tie, suppressing the temporal
  search's insert branch, so its 0.741 ms was not "the spatial search costs
  2.1 ms". Prefer a **workload sweep** (vary the radius, take the marginal ms
  per candidate): it changes how much work happens without changing the
  branches, and it localized BM3D's cost.

### Do not retry

- **Recycling staged buffers in a ring.** Flat except for -2.5% on DFTTest
  (RTX 5060, ABBA n=12), so the allocation is not the staging cost.
