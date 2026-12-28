# AGENTS.md — vapoursynth-feel

Guidance for AI coding agents working on this repository. This file is about
the vsfeel project as a whole; per-filter implementation notes live next to
the filters themselves.

## What this project is

`vsfeel` is a VapourSynth plugin that provides GPU-accelerated video filters
implemented in **Vulkan** (GLSL compute shaders compiled to SPIR-V with
`glslc`, driven from C++ host code). Each filter is named after, and produces
results equivalent to, a reference implementation in the `reference/` folder.

The primary GPU this project is developed and tuned against is an **AMD Radeon
RX 7900XTX (RDNA3, gfx1100)**. Optimizations are targeted at that GPU, but
other configurations should be considered when possible.

## The `reference/` folder is READ-ONLY

The `reference/` directory contains the source of the reference
implementations (e.g. `vapoursynth-zipcl`, `vapoursynth-zipcu`,
`vs-dfttest2`, `VapourSynth-BM3DCUDA`).

- **Do not modify anything inside `reference/`.** It is for reading only, so
  you can port algorithms and understand expected behaviour.
- `reference/` is gitignored (a local reading library, not tracked source), so
  a fresh checkout clones it with `tools/reference_sync.py` (its CATALOGUE
  table lists every upstream repo, tracked branch and purpose). If a reference
  you need is missing, sync just that one (`tools/reference_sync.py <name>`,
  aliases included) rather than cloning all of them: only fetch the references
  the current session is actually using (working on WNNM alone needs
  `vapoursynth-nssfactory`, not twenty repos). Refresh with
  `tools/reference_sync.py --status`; never hand-edit a checkout inside
  `reference/` to "update" it.
- `upstreams.toml` says which upstream commit every filter follows, and which
  later upstream changes it doesn't have. A new filter needs an entry there, and
  a port of an upstream change moves its commit. `tools/upstreams.py` then writes
  `docs/upstreams.md` (a test compares them), and with `--changes` it lists what
  is new in the upstreams.
- The references are the source of truth for **numerical correctness**: a
  vsfeel filter's output should match the reference output closely (exact or
  within a ulp / small tolerance of float rounding differences between
  backends).

The R80 GPU API the plugin builds on is documented in the same checkout
(`reference/vapoursynth`, also read-only): the contract is
`include/VSVulkan4.h` with prose in `doc/gpufilters.rst` and
`doc/api/vsvulkan4.h.rst`, and the core's side (device creation, exec pool
protocol, allocator) is `src/core/vsvulkan.cpp`,
`src/core/vsvulkanexec_protocol.md` and the neighbouring `vsvulkan*.{h,cpp}`.
Read the header first; the `.cpp` settles what the core actually enables.

## The goal

Make every vsfeel filter **faster than the reference implementations**.
Concretely, the benchmark should show vsfeel beating the fastest
reference (usually vszipcl) by a comfortable margin.

Speed matters more than code size or elegance. Do not be afraid to rewrite a
filter wholesale if it makes it meaningfully faster, as long as it stays
correct and passes all tests.

When tuning, use the benchmark (below) to measure before/after, and treat the
GPUs documented here as the target.

## Porting and tuning method

`notes/METHOD.md` holds the cross-cutting method, and is binding. Start at its
`## Typical workflow`; the rest is the detail: comparing a vsfeel kernel against
the reference kernels (profiling, ACO ISA and instruction-count diffs,
specialization constants) and the porting discipline (MVP first, bit-exact
oracles, ablation ladders, benchmark hygiene, keeping `notes/<filter>.md`
current).

## Shared plumbing (src/core/vsfeel.h)

All filters share an inline (zero-overhead, C++20) plumbing layer in
`src/core/vsfeel.h`. New filters must build on it — do not re-invent this wheel:

- **Record through the exec pool**: one command buffer per output frame from
  `gpuExecAcquire` / `gpuExecCommandBuffer`, declare inputs with
  `gpuExecReadsFrame` and outputs with `gpuExecWritesPlane`, then
  `gpuExecSubmit`; `gpuExecAbandon` on every error path before submit. The pool
  owns the ring, the timeline and the scratch lifetime and turns producer pairs
  into device-side waits, so the host never waits per frame. Copy the pattern
  from gaussblur/bilateral/nnedi3 (stateless), dfttest (temporal), or bm3d (cached).
- **Several pipelines**: a filter with more than one puts them into a
  `GpuPipelines` (`add`, then `compile`), which compiles them side by side, makes
  equal ones once, and owns them. The handles are empty until `compile` returns.
  Creation then takes as long as the slowest kernel. A driver needs no lock for
  this, as a `VkPipelineCache` guards itself.
- **Input staging**: `gpu_stage_plane` records one `vkCmdCopyBuffer2` per input
  plane per frame into filter-owned device-local memory, and
  `gpu_stage_barrier` orders the copies before the first reader; bind the copy
  instead of the core plane. Off by default (`VSFEEL_STAGE`), because the copy only
  costs on every GPU measured. Record every copy before the barrier.
- **Output staging**: `gpu_out_stage_begin` hands a plane-sized private buffer
  and `gpu_out_stage_commit` orders the consumer's stores, then bulk-copies it
  into the core plane. Use it only where the stores are not coalesced (it lost
  7% on coalesced `col2im` stores and won up to 76% on strided ones), and
  commit after the last write. Off by default (`VSFEEL_OSTAGE`).
- **Device data lives in one data header**: `src/core/vsfeel_devices.h` holds
  the measured speed choices per GPU. A `Tuning` starts with the safe
  defaults and `tuning_for()` lists what each GPU family changes. To add a
  choice, add a field with a safe default, set it for the families that measured
  a win, and read its `VSFEEL_*` override in `vsfeel_tuning()` (`vsfeel.cpp`).
  The default is deliberately not the RX 7900 XTX: that baseline applies to AMD
  on RADV only. A filter reads `vsfeel_tuning()`, and never tests a vendor or
  device id itself; a vendor-wide correctness gate uses `vsfeel_is_nvidia()`,
  which is a compiler property and not a tuning choice.
- **Cross-frame caches stay possible without owning a submission**: the slot's
  ready flag is *submitted*, not a timeline value, and a full
  `vkCmdPipelineBarrier` at the start of the reader's first command buffer
  supplies the dependency. Never signal or hand-roll the pool's timeline;
  `src/filters/bm3d/bm3d.cpp`'s cross-frame ordering comment is the worked
  mechanism.
- **Persistent caches claim capacity, and give it back under pressure**: an
  optional cache (BM3D's finished-frame cache, WNNM's ring of temporal
  sums) takes `vsfeel_cache_claim` and
  plans against the grant. The claim shares three quarters of the currently
  available allowance (the tighter of the core's limit and the driver's live
  budget, less what the core has already allocated) across the filters of the
  graph, because the per-filter fractions bound one instance and not a graph,
  and the core cannot reclaim a ring a submission may still read. It is a
  reservation, not an allocation, released by the claim's destructor. A cache
  that can retire calls `vsfeel_cache_poll` at a frame boundary and shrinks to
  the grant it returns (an eighth deadband, then a cooldown before it regrows);
  a cache whose size is a pipeline specialization constant cannot shrink after
  creation. Never resize a mandatory buffer, and never claim one whose absence
  is an error. `VSFEEL_CACHE_BUDGET` lowers the capacity for a test;
  `VSFEEL_CACHE_ALLOCATED` fakes the core's own use; `VSFEEL_CACHE_POLL_MS` sets
  the poll interval.
- **Debug flags** go through `vsfeel_debug_flag` / `vsfeel_debug_trace` /
  `vsfeel_debug_probe`, never `env_flag` directly, with one env name per filter.
  The levels, what each helper prints and what `VSFEEL_DEBUG=1|2` turns on are
  in the `Debug switches` block of `src/core/vsfeel.h`; a level-2 run is
  instrumented, so never benchmark it.
- **Gate a GPU-timing probe on `GPUDevice::timestamp_valid_bits`** (via
  `vsfeel_probe_timestamps`): a timestamp write on a queue family reporting 0 is
  invalid usage, and a driver that takes one anyway can hang the engine (a
  machine-wide freeze, not a lost device). Gate the *flag*, not only the pool.
- **Errors and the frame trail**: every `set_error` lambda calls
  `vsfeel_trace_error(filter, frame, message, d->gpu.get())` first (a null device
  is fine), and the frame path opens with `vsfeel_trace_frame_begin()` plus a
  `vsfeel_trace_mark(stage)` before each step, so the first error names the step
  that failed. Reporting through `vsapi->mapSetError` directly bypasses both.

**ODR rule (learned the hard way):** a filter-local struct used to instantiate
a shared template needs a **unique name per filter** (`Bm3dStream`, never
`VK_Resource`): the same mangled name with a different `sizeof` across TUs lets
the linker COMDAT-fold one instantiation over the others and corrupt in-flight
resources. It stands for any shared template a filter instantiates.

**What stays per-filter:** frame caches (BM3D
estimate/source rings), shaders + launch config, sync choreography and cache
sizing. Never a command pool, timeline or fence of your own.

## Comments and docstrings

Keep them short and only where the code is not self-explanatory: aim for 3
lines or less, say *why* rather than *what*, and do not restate the code. Test
docstrings are a few lines at most. Notes files (`notes/<filter>.md`) may be
longer, but do not pad them. Never cite work-order or report IDs (`WO-55`,
`§I.11`, `T9`) in code, comments, docstrings or notes.

## Changelog (CHANGELOG.md)

Keep a Changelog format, newest first, with an `## [Unreleased]` section for
what has landed since the last tag. Write the entry with the change, not at
release time. One bullet per user-visible symptom, under `Added`, `Changed`,
`Fixed`, or `Removed`: one unwrapped source line that names the filter or
component first. Entries read like this:

```markdown
- BM3D accepts up to `radius=16` instead of 4, matching vszipcl
- BM3D no longer reuses stale cached data
- Upload fixes for EEDI3 and BM3D on devices without a ReBAR heap
```

- **Short and high level.** What a user notices, not how it works: no kernel or
  function names, no buffer budgets, no rationale, and no "Added support for ..."
  openers. A fix to the development tooling (`tools/`, the lint and notes gates,
  the benchmark harness) is not an entry either. Strictly user-facing changes.
- **Write for the upgrade, not the implementation.** Say what changes in
  output, speed, compatibility, or errors. Drop internals such as workgroups,
  dispatches, pipelines, subgroups, buffers, scratch memory, addressing,
  memory models, or ReBAR; keep a term only when it names a parameter, format,
  or device capability the user needs.
- **Merge by symptom.** One bullet per user-visible symptom, not per internal
  cause. When several fixes produce the same user-visible result, they share a
  bullet. The mechanism belongs in `notes/<filter>.md`.
- **Keep the section scannable.** Aim for roughly 3-8 bullets per release and no
  more than about 10 in `[Unreleased]`; past that, merge related entries rather
  than growing the list. A release is not a debugging log.
- **Oxford comma.** In every list of three or more items, put a comma before the
  final `and` or `or`.
- **No em-dashes.** Use a comma, a full stop, or parentheses.
- **Only what the last release did differently.** An entry is read by someone
  upgrading from the last tag, so a bug in something that has only ever existed
  in the `[Unreleased]` section is not an entry: no release ever had it, and
  fixing it only makes the unreleased feature work as first documented.

Version numbers are SemVer, and what lands in `[Unreleased]` decides the next one. A **minor**
is anything a user can now do that they could not before: a new filter, input format, bit depth,
argument, or a new capability on an existing one (per-plane control, a new mode). A **patch** is a
backwards-compatible fix, a speed, memory or accuracy change, including output that moves toward
the reference. A **major** is anything that stops an existing script working: a removed or renamed
argument or function, a value that used to be valid now rejected, or a raised minimum VapourSynth
or Vulkan version. Rejecting input that was never valid is a fix. Operationally: a release with
any `### Added` entry is a minor, and when a change could be argued either way, bump the minor.

The notes files carry the mechanism; the changelog carries the result.

## Documentation (docs/)

`docs/` is the user documentation, one page per filter and Python function,
published by `.github/workflows/docs.yml`. A new or changed argument goes onto
the filter's page, and a new page into its group in `nav` in `zensical.toml` and
in `docs/index.md`. Keep the shape of the other pages: whose filter it is based
on, what it does in one or two sentences, the signature in the registered order, a
list of the parameters, and examples. Every parameter has an entry with its type,
default, range, and what it does, except an input clip with nothing special about
it. Its name is a heading (`- ###`), so that the menu on the right lists it. If the
filter replaces a vs-jetpack function, two blocks titled `vs-jetpack` and `vsfeel`
show the same calls in the same order. Plain words that a beginner understands,
nothing about how it works inside.

`tools/benchmark_page.py` writes `docs/performance.md` and the tables of the README and
of `docs/vram.md` from `docs/benchmarks/`, so don't edit those by hand. With a GPU's name
it measures the installed one first, with `cpu` the installed CPU, for the references that
run there, and with `vram` how much VRAM the filters take. A new filter gets a row in its
`FILTERS`, or in `tools/benchmark_chains.py` if it replaces a vs-jetpack function.

```bash
uv run --isolated --only-group docs zensical serve           # preview on http://localhost:8000
uv run --isolated --only-group docs zensical build --strict  # as the workflow does, fails on broken links
```

## Environment (uv)

The dev environment is the project venv, not the system Python or the system
VapourSynth: `uv sync` builds `.venv` from `uv.lock` and `.python-version` (a
uv-managed CPython), and `tools/install.sh` installs the plugin into that venv's
plugin directory. The `dev` group requires `vapoursynth>=82` (the stable PyPI
release) and supplies pytest/xdist, numpy, vsjetpack and the reference plugins
the suite and the benchmark compare against (`vszipcl` from git plus `fmtconv`
from JET's vs-wheels index, `eedi3vk2`, `nnedi3vk`, `bm3dvk`, `bm3dvk2`,
`knlmmeansvk`, `zsmooth`, `bestsource`, `edgemasks`, `resize2`, `descale`).
`nss_vk`/`nss_cuda` have no wheel, so `tools/nssfactory/` repackages the
pinned r4 release libraries (`tools/fetch_nssfactory.py`) as a wheel the `dev`
group depends on by path; `uv sync` installs them like any other plugin.
`uv sync --group lint` adds the pinned clang-format/clang-tidy/ruff. Never `pip install` into this tree, and never rely
on a system plugin being visible. `tools/*.sh` and `uv run` pick the venv up on
their own. One-time per venv, run `.venv/bin/vapoursynth config`: `vspipe`
embeds CPython through VSScript, whose autodetection cannot find a
`libpython` for uv's statically linked CPython, and the registration is what
makes the benchmark and the vspipe hang tests work.

## Testing

Every filter needs **comprehensive unit tests** in `tests/`, run with pytest.
The committed `tests/bigbuckbunny_360p_grain.mp4` clip is the standard test
input. The fixtures expose its first 24 frames (`CLIP_FRAMES`): the helpers
iterate every frame they are handed, so the whole file would make a full run
much longer without covering anything new. A test that needs a longer run asks
for one explicitly.

- Tests must verify **correctness against the reference behavior** and that
  **frames requested at the same time** equal the serial ones, once per
  concurrency path. BM3D has several: radius 0 or more, gray, color, and RGB.
- A comparison must also fail on NaN. Python's `max(worst, nan)` drops it:
  use `np.maximum`, or assert that both sides are finite.
- The `tests/` folder has `conftest.py` with shared fixtures/helpers
  (`WIDTH`, `HEIGHT`, `CLIP_PATH`, `frame_to_ndarray`, ...).
- `test_gaussblur.py` and `test_repair.py` are tables over `tests/harness.py`: a
  new case is a row, and the harness already checks request order, staging
  switches, skipped planes, frame properties and half storage.
- **Work the test ladder below; never use the full suite as an edit loop.**
  Iterate on the narrowest failing case, then the affected files, and run the
  full gate once before hand-off.
- Run the whole suite with **`tools/test.sh`** (extra args are passed through,
  default target `tests`). It uses pytest-xdist (`dev` dependency group) with
  `--dist loadfile` and caps workers at 8. Do not raise the cap and
  do not drop `loadfile`: 16 workers fail with `vkQueueSubmit failed` (GPU
  exhaustion), and a plain `-n 8` is flaky because NLMeans `a=64, d=16`
  hard-recovers the GPU whenever another client shares it — file-level
  distribution stops that config overlapping another heavy file. See
  `notes/NLMEANS.md`. `VSFEEL_TEST_WORKERS=1 tools/test.sh` forces serial.
- **The suite loads the installed plugin, not `build/libvsfeel.so`** — build and
  install first, or you are testing the previous binary.
- A rewrite is only acceptable if all tests still pass.

### Choosing what to run

| Scope | Command | Rough cost |
| --- | --- | --- |
| One failing case | `tools/test.sh tests/test_x.py::test_y -q -x` | seconds |
| The working-tree changes | `tools/test_changed.sh` | seconds to one filter file |
| Broad smoke, BM3D excluded | `tools/test.sh` | about 2 minutes |
| Full gate, once before hand-off | `tools/test.sh --all` | about 5 minutes |

The costs are deliberately rough. Do not replace them with measured durations:
they go stale as soon as tests are added.

`tools/test_changed.sh` reads `git diff` plus staged and untracked files, maps
`src/<filter>.*` to `tests/test_<filter>.py` (plus the BM3D matcher and the
EEDI3 variants), and runs only those files. It escalates to `--all` for shared
plumbing (`src/core/vsfeel.h`, `src/core/vsfeel.cpp`, `tests/conftest.py`,
`CMakeLists.txt`, the environment and build files) or an unrecognised path;
`--list` prints the selection without running it.

`tools/test.sh` without `--all` skips `tests/test_bm3d.py`. BM3D is the single
largest block of suite time, so it is opt-in: it runs when named explicitly,
when an option contains `bm3d`, or with `--all`. `--lf` replays the last failures
and never applies the skip. The full gate is required once
before you report work complete, after shared plumbing changes, and after a new
binary is installed. CI runs the GPU-less tests and, on lavapipe (Mesa's CPU
Vulkan driver), the table-driven filter files; the rest of the suite has no
remote fallback. If a change spans several filters or the mapping is uncertain,
use `--all` rather than the default run.

### What earns a test

Every test must name the regression it catches that the rest of the suite would
not. Before adding one, search `tests/` for the same behavior on the same depth
and code path, and extend that test (or its parametrization) instead. The full
suite gates every change, so its runtime is a shared cost, and a near-duplicate
test pays that cost forever.

Do not add:

- **Tests of the reference or its chain.** Whether vszipcl, bm3dvk2 or
  `based_aa` transfers frames, chooses a host scaler, or accepts an argument is
  not vsfeel behavior. Assert what vsfeel does.
- **Default-parameter smoke tests.** `tests/test_defaults.py` is the one place
  that pins defaults against the reference. Add a row there; a call that only
  asserts the default run produced a frame adds no coverage.
- **Shape-, format- or finiteness-only tests** where a reference comparison
  already reads the same planes: wrong geometry, plane count, sample type or
  channel order fails that comparison. Fold the cheap format assertion into the
  comparison test rather than adding a separate function.
- **Another pass over an already-covered path.** Zero-sigma passthrough, f16
  acceptance and "creation succeeds" are pinned per filter and depth by the
  existing tests. A sibling test earns its place only when it reaches a distinct
  kernel, storage width or creation-time choice, and its docstring should say
  which one.
- **A comparison of two equal calls** where the same path is already compared with
  the reference bit for bit. Within a tolerance, a result that changes from run to
  run can pass.
- **A full sweep per format.** Sweep the options on one format, and give the other
  formats the cases that reach a different kernel or host path, such as loading a
  guide or a mask.
- **Tests about the test harness.** Do not add pytest tests that shell out to
  `tools/test.sh` or `tools/test_changed.sh` to pin their flags, defaults or
  output. Run the script when changing it. A harness test pays its runtime on
  every suite run and cannot fail on a filter regression. Build tools with real
  logic (`benchmark.py`, `shader_limits.py`, the header generator) still earn
  tests; the test runner and the change selector are verified by running them.

### Reference-comparison coverage and tolerance policy

- **Sweep parameters against the reference** — every scalar parameter, every
  supported input depth, plus special paths (joint processing, guide clips,
  cropped frames). Crash-prone references run in a subprocess.
- **Measure before setting a tolerance**, then document mechanism and
  measured values. Tiers: `1e-6` for ulp-level float32 math; measurement-
  bounded bounds (a few e-3) where discrete decisions flip on rounding order;
  integer output in whole codes (`<= 1 LSB`); self-consistency stays exact.
- Read planes back stride-aware and `.copy()` ctypes arrays: both alias recycled
  frame memory and produce phantom nondeterminism.

## How benchmarking works

The benchmark is `tools/benchmark.py`. It is data-driven: every filter is one
entry in a `FILTERS` registry describing its CLI args, the input clip
expression, and a builder that maps each supported plugin to the vpy call that
runs it. Plugins are described separately in `PLUGINS`.

- Timing is done with `vspipe`, so results are comparable across plugins and
  with the earlier per-plugin scripts.
- Usage:
  - `uv run tools/benchmark.py` — all filters
  - `uv run tools/benchmark.py --filter <name>` — one filter
  - `uv run tools/benchmark.py --filter <name> vsfeel vszipcl` — a subset of
    plugins, to compare against references
  - Timing is adaptive by default: each plugin gets three 2 s runs, and three
    more only when their spread exceeds `--spread` (default 3%), so a
    stable plugin costs 6 s and a noisy one about the old 15 s. `--repeat` and
    `--seconds` pin the classic fixed schedule (3 x 5 s by default) on every
    plugin for runs that must be directly comparable; `--clip PATH` and
    `--format u16|f16|f32` control the input
  - By default every arm gets device-resident frames, the chain a GPU filter
    actually runs in (a CPU filter pays the download it would pay there), and
    vspipe runs with its `--` no-output target, which leaves a GPU resident
    output resident instead of downloading it. That times a GPU filter's own
    compute; `--cpu-cache` and `--download` restore the CPU-fed, downloaded
    chain. `notes/METHOD.md` has what the mode's residual costs.
- The default clip is `clip.mkv` at the repo root: untracked, so every checkout
  supplies its own. Without it the harness prints a note and falls back to
  `--synthetic`; an explicit `--clip` still has to exist.
- Set `MANGOHUD=0` for every benchmark run. It does not change results, it just
  suppresses extra messages in the output.
- By default the run **caches real frames in device memory**: the first
  `--cache-frames` (default 1000) frames are decoded while vspipe evaluates the
  script and uploaded once to VRAM, so the timed window starts at the first
  output frame and timing measures filter throughput on real content without
  the BestSource decode bottleneck. `--cpu-cache` keeps them in RAM instead,
  and `--gpu-cache-mb` (default: a quarter of the card's VRAM) bounds whichever
  cache holds them. Frames loop for as long as the run needs, so temporal
  filters see a seam every N frames — fine for throughput, not for output
  inspection.
- `--vs-cache-mb` pins `core.max_cache_size` (default: three quarters of RAM,
  capped at 48 GiB) and `--gpu-limit-mb` pins `core.max_vram_cache_size`
  (default: the core's own).
  `--verbose` makes the harness forward each generated script's
  `[bench] vram budget=... limit=... host_cache=...` line; quote it with any
  ratio, because the regime moves a filter by tens of percent on a small card,
  but it is off by default since its figures drift by tens of MiB from arm to
  arm (the budget is the driver's live estimate). The run header also names each
  arm's input residency: an arm outside `FilterSpec.gpu_plugins` pays a per-frame
  download, so a ratio that only holds in the default mode belongs to a transfer,
  and a cross-machine pair needs the same mode on both sides. Check the reference
  arm's numerics class too: `nnedi3vk` defaults to NVIDIA's fp16
  cooperative-vector path there, and `vszipcu` is a CUDA build.
- **Every run is timed by wall clock** (2 s per run under the adaptive default,
  5 s when `--repeat` pins it): the harness stops vspipe
  once its progress reports span the window and reports the frames counted over
  it, so a slow reference costs no more than a fast filter. The first second is
  not counted; do not shrink `--seconds` to iterate faster (the harness warns
  below 2 s).

To benchmark a single filter against the references:

```bash
uv run tools/benchmark.py --filter dfttest vsfeel vszipcl
```

This prints fps for each plugin and ranks them. Compare vsfeel's fps against
the fastest reference. Judge optimizations on medians over full windows, never
on a single short burst.

To compare two vsfeel builds or two env configs against each other, use the
benchmark's A/B mode instead of writing a scratch script:

```bash
uv run tools/benchmark.py --filter bm3d --ab-so build/libvsfeel.so old/libvsfeel.so --ab-names new,old
uv run tools/benchmark.py --filter bm3d --ab-a-env VSFEEL_BM3D_SPLIT_KERNEL=0 --ab-b-env VSFEEL_BM3D_SPLIT_KERNEL=1 --ab-names fused,split
```

Each round measures both arms interleaved (alternating order, or ABBA with
`--ab-order abba`); `.so` copies are sha-verified and the original installed
binary is restored afterwards. Without explicit plugins only vsfeel runs.

Two-tier measurement keeps the iteration loop tight: screen candidates with a
fast custom `.vpy` + `vspipe`, and grade only on full `benchmark.py` same-session
pairs over full windows, as medians rather than single short bursts. The
measurement rules behind that are in `notes/METHOD.md`.

## Building and installing

**Build with `tools/install.sh`. It builds *and* installs in a single command.**
There is no separate copy step and no reason to run `cmake` by hand — a
hand-built `libvsfeel.so` that was never copied into the plugin directory is
invisible to VapourSynth, so the tests and the benchmark quietly keep exercising
the previous binary.

```bash
uv sync                          # create/refresh the venv (first time, and after dependency changes)
tools/install.sh                 # configure + build + install, then hash-verify
tools/install.sh -h              # -b build dir, -p plugin dir, -c build type
```

It builds with one job per CPU core. `CMAKE_BUILD_PARALLEL_LEVEL` sets another number.

That one command configures `build/` (Release) with CMake + `glslc` (the Vulkan
shader compiler), compiles the plugin, copies `libvsfeel.so` into
VapourSynth's plugin directory, and **fails unless the installed copy's sha256
equals the build's**. It asks `vapoursynth.get_plugin_dir()` where the running
Python loads plugins from, so the project venv installs into the venv's plugin
directory (the system tree is never touched); its headers are passed explicitly
as `VS_INCLUDE_DIR` so the build cannot pick up a distribution `pkg-config` file
for a different VapourSynth release instead. `VSFEEL_PYTHON` overrides the
interpreter, `VSFEEL_BUILD_DIR` and `VSFEEL_PLUGIN_DIR` the autodetection. A run
whose plugin directory already matches the build is a no-op.

The bare CMake rules are only for a compile-only check that must not touch the
installed plugin:

```bash
cmake -S . -B build -D CMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

**Never chain build → install → test into one shell command.** If the compile
fails, the previous `.so` stays installed and the test run silently "passes"
against a binary that does not contain your change. Build and install with
`tools/install.sh`, then test as a separate command.

`VSFEEL_AVX2` compiles the host code with `-mavx2` for local builds. Wheel
builds pass it `OFF`: the generic wheel tag cannot express an AVX2 floor, and
the flag only auto-vectorises setup/copy code. The host-side cost is below noise
in local benchmarks; the GPU kernels are unaffected either way.

Vulkan headers (`Vulkan-Headers`) are pinned and fetched by `FetchContent` at
configure time, so no Vulkan SDK is needed to link — only `glslc` from one.
**Nothing links a Vulkan library**: the R80 GPU API hands the plugin the core's
dispatch table (`VSVulkanFunctions` via `getVulkanFunctions`), no `vk*` function
is called directly, and `VSVulkan4.h` defines `VK_NO_PROTOTYPES` before pulling
in `vulkan_core.h`, so a direct call cannot even be compiled. That is what lets
the Linux wheel be repaired to manylinux (`libvulkan.so.1` is on no manylinux
whitelist) and the Windows DLL need no import library. The plugin builds with
`-fvisibility=hidden` and exports only `VapourSynthPluginInit2`.

The SPIR-V shaders are compiled at build time and embedded into a generated C++
header (`spirv_binaries.h`) via `tools/gen_spirv_header.py`. Adding a shader
variant is one line in the component's `variants.cmake`, beside its kernels — an
`"<out>|<source>|<defs>"` entry naming the output, the `.comp` file (with
`${CMAKE_CURRENT_LIST_DIR}`) and every `-D`; `--target-env=vulkan1.4` is not in
the table because every variant uses it (the R80 core's device baseline).
`add_spv_variant()` turns each entry into the `glslc` rule and collects the
outputs into `VK_SPV_OUTPUTS`, which is generated, not edited by hand. The
header script (`--out <header> [--hash-out <header>] <spv...>`) derives symbol
names from the filenames (`<stem>.spv` → `<stem>_spv` / `<stem>_spv_size`), so
it never needs editing for new variants. `--hash-out` writes `spirv_hash.h`:
the whole-build hash plus one content hash per filter family (the leading
alphanumeric run of a variant's output name), which names the runtime pipeline
cache files.

### How the shader pipeline fits together

Each `src/filters/*/*.comp` file holds several entry points selected by `-D`
defines (e.g. `-DENTRY_FUSED -DRADIUS=1 -DIO_U16`); the `variants.cmake` beside
it lists one entry per variant. A CMake `foreach` loop compiles one `.spv` per
entry into `build/vk_spv/`, and `gen_spirv_header.py` packs them all into
`spirv_binaries.h` as `uint32_t` arrays. The C++ side picks the arrays it needs
(usually per bit depth / radius at filter creation) and creates one
`VkShaderModule` + `VkPipeline` per variant. So a new fast-path variant means:
an `#if` block in the `.comp`, one entry in that filter's `variants.cmake`, and
a module/pipeline pair in the filter's creation function — nothing else.

Every module that narrows to half also carries `OpExecutionMode RoundingModeRTE
16` (`tools/spirv_rte_half.py`): an undecorated `OpFConvert` is driver-defined,
NVIDIA lowers it toward zero while the references round to nearest even, and the
capability is only valid on a device that reports
`shaderRoundingModeRTEFloat16`; every target part does.

Every variant rule also depends on a generated `<out>.spv.flags` stamp holding
the complete `glslc` command (compiler path and version, target environment,
fixed and variant flags, source). Ninja would rebuild on a command change by
itself, but the default Makefiles generator does not: without the stamp a
changed `-D`, target env or compiler leaves a stale
`.spv` in place and silently ships the old kernel (a stale probe kernel already
invalidated a round of measurements once). The stamp is written with
`file(GENERATE)` and content-hashed, so an unrelated `CMakeLists.txt` edit does
not recompile the shaders. The generated header has its own argument stamp so
removing a variant regenerates it. Do not remove either.

### Persistent pipeline cache (makes creation and the test suite fast)

Compiling the compute shaders from SPIR-V dominates filter creation on RADV:
the first variant takes seconds, versus a fraction of a second once the driver
has it. The plugin therefore keeps one `VkPipelineCache` per filter family,
seeded from and flushed to a file:

- default location: `$XDG_CACHE_HOME/vsfeel/`
  (`~/.cache/vsfeel/...`; `%LOCALAPPDATA%\vsfeel` on Windows), with an automatic
  fallback to `$TMPDIR/vsfeel/` when the home cache is not writable (read-only
  home, sandbox, CI). File names are
  `pipeline_cache_<pipelineCacheUUID>_<familyhash>_<family>.bin`;
- `VSFEEL_PIPELINE_CACHE=<path>` overrides the location. An existing directory
  (or a path ending in `/` or `\`) holds the standard file names; any other path
  is a file prefix, so `/tmp/cache.bin` becomes
  `/tmp/cache_<familyhash>_<family>.bin`. `VSFEEL_PIPELINE_CACHE=0`, or an empty
  value, disables the cache entirely (useful when checking that a shader change
  actually recompiles);
- the driver's `pipelineCacheUUID` and a content hash of the modules that family
  compiles are both in the filename, so a driver, device or kernel change
  misses instead of feeding the driver incompatible data or appending to an
  older build's entries. Editing one shader only invalidates its own family; a
  tag that matches no generated family falls back to the whole-build hash.
  Files from an older hash are pruned for the current UUID and a known family,
  while another build's unknown family is left alone;
- a process holds the blob in memory between filter instances and writes it
  **once**, when the core unloads the plugin or the process exits. The write is
  skipped when the blob is the size it was loaded at, and a concurrent
  process's larger file is never replaced by a smaller one. This is what keeps
  a filter sweep from rewriting hundreds of MB for every node it creates;
- tests keep this cache in a per-user directory under `$XDG_RUNTIME_DIR` or
  `/dev/shm` (see `tools/test.sh`), so a cold run writes RAM, not the SSD.

Cold runs are slower because they build the cache. The first run after a driver
or `glslc` update, and after editing a shader, pays the compile for the affected
families by design.

## Code quality (lint)

`tools/lint.sh` is the single entry point, and CI runs exactly it
(`.github/workflows/lint.yml`). The pinned clang-format/clang-tidy/ruff come
from the `lint` dependency group (`uv sync --group lint`), and the script puts
`.venv/bin` first on `PATH`, so a local run and CI use the same versions --
except `cppcheck`, which is installed from Homebrew on CI and from the distro
locally. Both follow upstream's current release (the apt package lags and has
shipped parser regressions), but they are not pinned, so a version step can
still differ. `lint.sh` prints each gate's version so that difference is visible
in the log; a finding that reproduces on neither box is a version difference,
not a defect. Six gates:

- **format** — `clang-format --dry-run --Werror` over `src/**/*.cpp` and
  `src/**/*.h` (`.clang-format`); `tools/lint.sh --fix` rewrites in place.
- **shaders** — the build's `shader-validate` target: every variant is compiled
  with `glslc -Werror` and each emitted module is checked with `spirv-val`
  against `vulkan1.4`. A shader that compiles but is not valid SPIR-V fails the
  build here (this is what caught a 16-bit constant needing `Int16`).
- **tidy** — `clang-tidy` over the compile database (`.clang-tidy`).
- **cppcheck** — over the same database; the one tool whose version is not
  pinned, so its findings can differ between a developer's box and CI.
- **ruff** — `ruff check` and `ruff format --check` over `vsfeel/`, `tools/`,
  `.github/scripts/`, `hatch_build.py`, `tools/gen_spirv_header.py`,
  `tools/spirv_rte_half.py` and `tests/` (see `[tool.ruff.lint]` in
  `pyproject.toml` for the curated check set).
- **notes** — `tools/notes_check.py` over `notes/*.md`, against
  `notes/AGENTS.md`: the fixed parts and their order, both line budgets, the
  file index, report IDs. It reads no build directory, so it also runs on a
  bare checkout.

The shaders, tidy and cppcheck gates need a configured `build/` — they read
`compile_commands.json` and `build/vk_spv/`, which `tools/install.sh` writes. A
gate whose tool is missing reports `skipped`; a gate whose build directory is
missing fails, because then it did not run.

After the shader gate, the remaining gates run concurrently, so a full run
costs about the slowest one. The analysers read a derived view in
`build/lint/`: `tools/lint_stub.py` replaces the generated SPIR-V arrays
in `build/spirv_binaries.h` with a stub that keeps every symbol, then
rewrites the compile database to resolve it first. Parsing that data-only
header once per translation unit was most of a lint run; neither gate reports
on it, since both keep findings in `src/`. `VSFEEL_LINT_JOBS` caps the
analyser workers (default: CPU count, max 16).

After changing a shader or a `-D`, run `uv run python tools/shader_limits.py` for
the workgroup/LDS table; `--check` compares that table against the `GpuWorkgroup`
literals at each `gpu_create_pipeline` or `pipelines.add` call site and fails on a
mismatch. The lint run does it for you (`tools/lint.sh shaders`), and CI runs both so the table lands
in the log next to the validation.

The `.comp` shaders are deliberately **not** clang-format'd: clang-format parses
GLSL as C++ and reflows the buffer blocks and the push-constant struct into
unreadable shapes. They are hand-formatted to the same 80 columns and gated by
the shader build instead; `.editorconfig` records the whitespace conventions for
both.

CI pins `clang-format`/`clang-tidy` to the version the tree was formatted with
(the PyPI wheels), because formatter output changes between LLVM majors and the
runner's apt packages are older. `VSFEEL_WERROR=ON` (a configure option, off by
default) turns the host warning baseline into an error; the lint job sets it.

## Use web searches

Use web searches often. If you feel like you are getting stuck, do not be
afraid to search for hints. Search even when you think you don't need to — it
is always better to have more information. Look up relevant topics such as
GPU/Vulkan/GLSL/RDNA3 performance, shader optimization techniques, and the
reference projects' own documentation and discussions.

## Scratch files

Do all scratch work (temporary scripts, probe outputs, intermediate artifacts)
in the repo's `.scratch/` folder instead of the system `/tmp`. Under the sandboxed
shell, `/tmp` is a fresh tmpfs per shell call, so files written there are
cleared between commands. Anything a later command needs must live under the
workspace (`.scratch/`).

## Commits

Do not make any commits yourself. If you want a commit or a checkpoint, stop
and ask the user to make it for you. Leave your changes staged/unstaged in the
working tree and describe what should be committed.
