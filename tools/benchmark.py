#!/usr/bin/env uv run
"""Benchmark vsfeel filters against the reference implementations.

The benchmark is data-driven: every filter is described by one entry in the
FILTERS registry below (its CLI args, the input clip expression, and a builder
that maps each supported plugin to the vpy call that runs it). Plugins are
described separately in PLUGINS. Adding a new filter = one new entry; adding a
new reference plugin = one new entry. A registered plugin the core does not
load (not installed) is listed as unavailable and never run, so it cannot
flood the output with a traceback per repeat.

Timing is done with vspipe so results stay comparable across plugins.

Usage:
    uv run tools/benchmark.py                                   # all filters
    uv run tools/benchmark.py --filter gaussblur                # one filter
    uv run tools/benchmark.py --filter gaussblur vsfeel vszipcl # subset of plugins
    uv run tools/benchmark.py --filter gaussblur --gaussblur-args "sigma=5.0"
    uv run tools/benchmark.py --filter bm3d --bm3d-args "sigma=0.7, radius=2, th_mse=None"
    uv run tools/benchmark.py --filter gaussblur --repeat 5      # median of 5, alternating order
    uv run tools/benchmark.py --filter bm3d --ab-so build/libvsfeel.so old/libvsfeel.so --ab-names new,old
    uv run tools/benchmark.py --filter bm3d --ab-b-env VSFEEL_BM3D_DERIVE=1 --ab-names legacy,derived
    uv run tools/benchmark.py --filter bm3d --ab-so a.so b.so --ab-rounds 3 --ab-order abba
    uv run tools/benchmark.py --seconds 10 --clip /path/to/input.mkv
    uv run tools/benchmark.py --no-cache          # live decode: full chain incl. BestSource
    uv run tools/benchmark.py --filter gaussblur --cpu-cache --download  # old default
    uv run tools/benchmark.py --check-fresh       # refuse to run against a stale .so

Timing is adaptive by default: each plugin gets three 2 s runs, and only if their
spread exceeds --spread (default 3%) does it get three more, so a stable
plugin costs 6 s where the old fixed schedule cost 15 s and a noisy one costs
about what the old schedule did. The median is reported with min/max/spread,
and the plugin order alternates between runs so clock/thermal drift hits both
arms of a comparison equally. Passing --repeat and/or --seconds pins the classic
fixed schedule instead: every plugin gets exactly those runs at that length.
Each vspipe run gets the environment from ``vspipe_env()`` -- MANGOHUD off, and
RADV's transfer-only SDMA queue opted into -- and is killed after --timeout
seconds.

The generated script pins ``core.num_threads`` below the container's CPU limit
(affinity and cgroup quota) and runs the OpenCL/CUDA references with
``num_streams=2``; ``--threads`` overrides the thread count.

Each filter takes its params as one ``--<filter>-args`` key=value string
(``--help`` lists each filter's keys and defaults; the literal ``None`` means
unset, commas inside ``[...]`` do not split so ``planes=[0,1]`` works). Unknown
keys and bad values abort instead of silently benchmarking defaults.

By default the first --cache-frames frames of the real clip are decoded and
held in RAM while vspipe is still evaluating the script (the timed window
starts at the first output frame), so timing reflects real-content filter
throughput without the BestSource decode bottleneck. --synthetic swaps real
content for a BlankClip; --no-cache restores live decoding.

Every run is timed by wall clock, not by frame count: it runs until vspipe's
progress reports span its window, and fps is the frames it counted over the
measured span. A slow reference therefore costs the same wall time as vsfeel,
where a fixed frame count made it dominate the run. The window starts a second
after the first frame: until then clocks rise and caches fill, and some plugins
lose 15% of their speed.

The default path is the chain a GPU filter actually runs in. The cached frames
are also uploaded to the device and handed to every arm, so a filter that takes
vnode:gpu input consumes them directly and a CPU filter pays the
std.GPUDownload it would pay mid-chain; and vspipe runs with its ``--``
no-output target, which leaves a GPU resident output resident: nothing reads the
pixels, so the implicit download is not inserted and the fps is the script's own
cost. --cpu-cache keeps the cached frames in RAM instead (a GPU filter pays the
upload), and --download writes to /dev/null so the output transfer is timed
too. The two together measure the CPU-fed, downloaded chain that used to be the
default. --adaptive-cache splits the difference per arm instead of per run:
GPU filters consume preloaded device frames like the default path while CPU
filters read preloaded RAM frames like --cpu-cache, so each arm is timed the
way its own chain would run it, with no transfer on either side. The filter
still runs its full-frame kernels; notes/METHOD.md has what
the mode's residual costs.

A/B mode (--ab-so and/or --ab-a-env/--ab-b-env) compares two builds or two env
configs in one session instead of a scratch script: each round measures arm A
then arm B (alternating the first arm per round, or ABBA with --ab-order abba),
every --ab-so copy is verified by sha, and the previously installed .so is
restored afterwards even on failure. Without explicit plugins only vsfeel runs:
a reference would measure the same binary in both arms. The final ``ab:`` line
reports the median ratio B-vs-A with the delta.
"""

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import html
import json
import math
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
# The benchmark clip is machine-local and untracked, so the default is a repo
# path rather than one user's absolute file; a checkout without it runs
# --synthetic instead.
DEFAULT_CLIP = str(REPO_ROOT / "clip.mkv")
CLIP_URL = "https://thefeeltra.in/clip.mkv"
NO_CLIP = (
    f"--json needs the clip that all results are measured with: save {CLIP_URL} as {DEFAULT_CLIP}"
)
DEFAULT_TIMEOUT = 900  # seconds per vspipe run (H1: a hang must not hang the harness)
# The fixed schedule a pinned --seconds/--repeat pair gets. Each run is timed by
# vspipe's own progress reports.
DEFAULT_SECONDS = 5.0
DEFAULT_REPEAT = 3
# The adaptive default: three short runs per plugin, plus three more only when they
# disagree by ADAPTIVE_SPREAD_PCT or more. Not longer ones: 4 s after the first frame,
# NVIDIA drivers 615 and 620 stall for up to 3 s if the card is at its power limit.
ADAPTIVE_SECONDS = 2.0
ADAPTIVE_REPEATS = 3
ADAPTIVE_ESCALATE_SECONDS = 2.0
ADAPTIVE_ESCALATE_REPEATS = 3
ADAPTIVE_SPREAD_PCT = 3.0
WARMUP_SECONDS = 1.0  # not counted, at the start of every run
# The generated script's clip length. vspipe stops when the clip runs out, and
# the clip is a loop over the cached frames, so this is metadata only: it just
# has to outlast the timed window at even a very high fps.
TIME_RUN_FRAMES = 4_000_000
# Both cache budgets default to a quarter of the card's VRAM. AA real-clip runs
# cache the 2x luma AND the 2x mask, and this budget is exclusive of
# VapourSynth's own frame cache, which is additive.
FALLBACK_CACHE_MB = 6144

_DEFAULT_CACHE_MB: int | None = None


def _device_vram_bytes() -> int | None:
    """The active Vulkan device's largest device-local heap, in bytes.

    Probed in a child process so the harness never holds a Vulkan device next
    to the arms it times.
    """
    probe = "import vapoursynth as vs\nprint(vs.core.vulkan_device_info['device_memory'])\n"
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        return int(result.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return None


def default_cache_mb() -> int:
    """A quarter of the device's VRAM in MiB: the default cache budget.

    A driver reports the heap a little under the card's nominal capacity (24
    GiB reads as 23.98 GiB), so the quarter is rounded to the nearest GiB and
    a 24 GiB card still gets 6144 MiB. Falls back to 6144 when the device
    cannot be queried.
    """
    global _DEFAULT_CACHE_MB
    if _DEFAULT_CACHE_MB is None:
        vram = _device_vram_bytes()
        if vram:
            gib = max(1, round(vram / (1 << 30)))
            _DEFAULT_CACHE_MB = gib * 1024 // 4
        else:
            _DEFAULT_CACHE_MB = FALLBACK_CACHE_MB
    return _DEFAULT_CACHE_MB


def _total_ram_bytes() -> int | None:
    """Physical memory the OS reports, in bytes."""
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        pass
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
    return None


# The host pool was a flat 48 GiB: generous on purpose, since shrinking it
# re-runs the decode/mask chain and collapses every plugin. The cap keeps the
# tuned value, while the fraction keeps a 16 or 32 GiB machine off it.
HOST_CACHE_CAP_MB = 48 * 1024


def default_host_cache_mb() -> int:
    """Three quarters of system RAM in MiB, capped at 48 GiB.

    The OS reports a little under the installed capacity (a 64 GiB box reads
    as 62.4 GiB), so the result is rounded up to the next even GiB; that puts
    a 64 GiB machine back at the flat 48 GiB the benchmark was tuned on.
    Falls back to the cap when RAM cannot be read.
    """
    ram = _total_ram_bytes()
    if not ram:
        return HOST_CACHE_CAP_MB
    mib = ram * 3 // 4 // (1 << 20)
    return min(HOST_CACHE_CAP_MB, -(-mib // 2048) * 2048)


DEFAULT_HOST_CACHE_MB = default_host_cache_mb()


def _cgroup_cpu_quota() -> float | None:
    """CPUs this cgroup allows, from cgroup v2 or v1; None when unlimited."""
    try:
        fields = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if fields[0] != "max":
            return float(fields[0]) / float(fields[1])
        return None
    except (OSError, IndexError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
    except (OSError, ValueError):
        return None
    return quota / period if quota > 0 and period > 0 else None


def _effective_cpu_limit() -> float:
    """The CPUs this process may use: min(affinity, cgroup quota)."""
    try:
        limit = float(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        limit = float(os.cpu_count() or 1)
    quota = _cgroup_cpu_quota()
    return min(limit, quota) if quota is not None else limit


def _even_threads(limit: float) -> int:
    """The even frame-thread count at or below ``limit`` (9.6 -> 8)."""
    whole = max(2, math.floor(limit))
    return whole if whole % 2 == 0 else whole - 1


def _gpu_limit_line(gpu_limit_mb: int | None) -> str:
    """The --gpu-limit-mb pin, guarded for cores without the VRAM knob.

    A truthiness test used to drop an explicit value the same as the unset
    default, silently restoring the core's own limit, and a bare assignment
    aborted script evaluation on a core predating the R80 GPU API with an
    AttributeError from deep inside the binding; the guard makes that a
    [bench] line instead, which the harness forwards. (0 never reaches here:
    the core's own rule is a positive number, so the CLI rejects it.)
    """
    if gpu_limit_mb is None:
        return ""
    return (
        'if hasattr(core, "max_vram_cache_size"):\n'
        f"    core.max_vram_cache_size = {gpu_limit_mb}\n"
        "else:\n"
        '    print("[bench] this core has no max_vram_cache_size; '
        '--gpu-limit-mb ignored", file=sys.stderr)\n'
    )


def make_vpy(
    clip: str,
    extra: str,
    chain: str,
    frames: int,
    synth_format: str | None,
    cache_frames: int | None = None,
    cache_conv: str | None = None,
    gpu_cache: bool = True,
    gpu_cache_mb: int | None = None,
    scale: float = 1.0,
    vs_cache_mb: int = DEFAULT_HOST_CACHE_MB,
    gpu_limit_mb: int | None = None,
    threads: int = 0,
    synth_pin: int = 64,
) -> str:
    # --scale N grades the filter at N times the source resolution (2 = 1080p ->
    # 4K). The upscale is a Point resize folded into the *cached* frames (and
    # their GPU copies), so it runs while the script is evaluated and the timed
    # region is the filter's own work at that size -- the way to make a fixed
    # workload bigger without touching the filter's parameters.
    # The filter's own parameters (e.g. gaussblur's sigma) are NOT scaled: pass
    # sigma=N*sigma to keep the same effective blur.
    def scaled(expr: str) -> str:
        if scale == 1:
            return expr
        # round(): resize takes integer dimensions, and a fractional scale
        # (1.5 = 1080p -> 1620p, close to 1080p's cache behaviour without the
        # 4x working set of 2x) must land on whole pixels.
        return (
            f"core.resize.Point({expr}, round(clip.width * {scale}), round(clip.height * {scale}))"
        )

    scale_lines = ""
    if scale > 1 and cache_frames is None:
        # no preload to fold the resize into; it stays in the timed region
        scale_lines = (
            f"clip = core.resize.Point(clip, round(clip.width * {scale}), "
            f"round(clip.height * {scale}))\n"
        )
    # The default path also defines `clip_gpu`: the same frames, already resident
    # on the device. The upload happens while the script is evaluated (before
    # vspipe starts timing), exactly like the CPU preload, so a GPU-capable filter
    # can be timed without the GPUUpload stage in the graph. Every arm is given
    # it: plugins that declare vnode:gpu/vnode:all consume it directly, and the
    # rest are called on std.GPUDownload(clip_gpu) so they pay the transfer a real
    # chain would charge them. Handing a legacy plugin the CPU cache instead is
    # not a fair comparison -- its neighbour's input sits in VRAM and it would
    # never see that cost. --cpu-cache drops clip_gpu and keeps the CPU cache.
    #
    # Two traps when measuring transfers against this:
    #  - `std.GPUDownload(<CPU clip>)` is a silent no-op. gpuTransferCreate
    #    returns its input unchanged whenever the residency already matches, so
    #    a "download" arm built on a CPU clip does no GPU work at all and makes
    #    an upload arm look expensive next to nothing. Only
    #    `GPUDownload(GPUUpload(clip))` exercises a real transfer.
    #  - Serving the cached GPU frames through a Python ModifyFrame costs more
    #    than the upload it removes: that node is fmParallelRequests, so its
    #    callback serializes the whole front of the chain. clip_gpu is therefore
    #    a plain node and the GPU frames are served from its pinned cache.
    gpu_lines = ""
    if synth_format:
        # synthetic clip: measure pure filter throughput, no decode bottleneck
        clip_expr = (
            f"core.std.BlankClip(width={round(1920 * scale)}, "
            f"height={round(1080 * scale)}, format={synth_format}, "
            f"length={frames})"
        )
        cache_setup = ""
        # Warm and pin the device frames like the cache_frames path, or the core
        # re-uploads every timed frame.
        if gpu_cache:
            gpu_lines = (
                "_gpu_src = core.std.GPUUpload(clip=clip)\n"
                "_gpu_src = _pin_cache(_gpu_src, _synth_pin)\n"
                "_gpu_warm = [_gpu_src.get_frame(n) for n in range(_synth_pin)]\n"
                "clip_gpu = _gpu_src\n"
            )
        else:
            gpu_lines = ""
    elif cache_frames:
        # real clip, but decode + convert + hold the first N frames in Python
        # while the script is being evaluated (before vspipe starts timing),
        # then serve them through a ModifyFrame shim and loop to reach the
        # requested frame count. `cache_conv` is the cache expression (e.g.
        # "depth(get_y(clip),16)" or a 2x Point upscale), so the timed region
        # measures only filter throughput on the correct input format — the
        # chain's own input expression then reduces to an identity.
        clip_expr = f"BestSource(cachepath=None).source({clip!r}, 32)"
        conv = f"clip = {scaled(cache_conv)}\n" if cache_conv else ""
        # The cache is whole frames in VRAM by default and in RAM with
        # --cpu-cache; --gpu-cache-mb bounds whichever holds them, so
        # --cache-frames cannot pin an unbounded amount of host memory.
        size_lines = (
            # Per-plane sizes: a 4:2:0 frame is 1.5 samples per pixel, not
            # num_planes, so counting every plane at full size halved the
            # span a subsampled arm pinned (258 frames of 1080p 4:2:0 for a
            # 6 GiB budget instead of 495) and cut the loop period with it.
            "_fbytes = sum(\n"
            "    (clip.width >> (clip.format.subsampling_w if p else 0))\n"
            "    * (clip.height >> (clip.format.subsampling_h if p else 0))\n"
            "    for p in range(clip.format.num_planes)\n"
            ") * clip.format.bytes_per_sample\n"
            f"_cap = max(1, {gpu_cache_mb} * 1024 * 1024 // _fbytes)\n"
            f"m = min({cache_frames}, _cap, clip.num_frames)\n"
        )
        # The cap has to be measured on the cached format, so the conversion
        # comes first on both cache paths.
        head = conv + size_lines
        cache_setup = (
            f"{head}"
            "_src_frames = [clip.get_frame(n) for n in range(m)]\n"
            "def _serve_cached(n, f):\n"
            "    return _src_frames[n % m]\n"
            # The served frames must have only m distinct indices, and the
            # serving node must have its cache pinned (see _pin_cache), or the
            # per-frame work is redone for every output frame: ModifyFrame asks
            # its input for frame n each time, so a distinct-index BlankClip
            # regenerated a full-size frame per request (measured 129us at
            # 1080p GRAY16, 284us at 1620p) and the upload was repeated too.
            # That was the whole harness residual: a bare BlankClip->-- graph
            # ran at 7775 fps at 1080p, so every fast filter was measured
            # against the harness. Loop over m frames with a pinned cache and
            # the same graph runs at 694k fps (1.4us/frame).
            f"_blank = clip.std.BlankClip(length=1) * m\n"
            "_served = _blank.std.ModifyFrame(_blank, _serve_cached)\n"
            "_served = _pin_cache(_served, m)\n"
            f"clip = (_served * -(-{frames} // m)).std.Trim(0, {frames - 1})\n"
        )
        if gpu_cache:
            # clip_gpu stays a plain native node: the uploads are warmed into the
            # core's own frame cache here (outside the timed region) and the
            # cached frames are then served straight from it -- which only works
            # because the cache is pinned, since the node's single consumer
            # requests strict-spatial frames and the core disables caching for
            # those (VSNode::updateCacheState). Serving the frames through a
            # Python ModifyFrame instead costs more than the upload it removes:
            # that node is fmParallelRequests, so its callback serializes the
            # whole front of the chain, so the upload it removes is not worth it.
            gpu_lines = (
                "_gpu_src = core.std.GPUUpload(clip=_served)\n"
                "_gpu_src = _pin_cache(_gpu_src, m)\n"
                "_gpu_warm = [_gpu_src.get_frame(n) for n in range(m)]\n"
                f"clip_gpu = (_gpu_src * -(-{frames} // m)).std.Trim(0, {frames - 1})\n"
            )
    else:
        clip_expr = f"BestSource(cachepath=None).source({clip!r}, 32)"
        cache_setup = ""
        # --cpu-cache leaves the cached clip in RAM; otherwise the cache path
        # uploads the *converted* clip (as above): `clip_gpu` has to be the
        # frames the chain would otherwise read, format and depth included, not
        # the raw source.
        conv = f"clip = {scaled(cache_conv)}\n" if (gpu_cache and cache_conv) else ""
        # The scale must be applied exactly once: `conv` already folds it into
        # the converted clip, so the standalone upscale line is only for the
        # path that has no conversion expression (e.g. --cpu-cache).
        gpu_lines = ("" if conv else scale_lines) + (
            conv + "clip_gpu = core.std.GPUUpload(clip=clip)\n" if gpu_cache else ""
        )
    gpu_limit_line = _gpu_limit_line(gpu_limit_mb)
    threads_line = f"core.num_threads = {threads}\n" if threads else ""
    # The synthetic clip is only `frames` long.
    synth_pin_line = (
        f"_synth_pin = {min(synth_pin, frames)}\n" if synth_format and gpu_cache else ""
    )
    return f"""\
from vssource import BestSource
from vstools import core, depth, get_y
import sys
import vapoursynth as vs

def _pin_cache(node, budget):
    # Pin a fixed-size frame cache on the node that serves the pre-decoded
    # frames. A node whose only consumer requests strict-spatial or no-reuse
    # frames has caching disabled outright (VSNode::updateCacheState), so
    # without this the frame generation and the GPU upload happen again for
    # every timed frame; that was the harness's whole per-frame residual.
    core.std.SetVideoCache(node, mode=1, fixedsize=1, maxsize=budget)
    return node

{synth_pin_line}
# Big enough that the timed region never re-runs the decode/mask chain (a
# small value here collapses every plugin: measured 61 fps vs 220 for vsfeel
# and 39 vs 200 for vszipcl at 8 GB). This is the *host* pool: GPU frames are
# cached against a separate VRAM limit (--gpu-limit-mb), and shrinking this one
# also throttles the core's staging admission, so it is not a free knob.
core.max_cache_size = {vs_cache_mb}
{threads_line}
{gpu_limit_line}
try:
    _vi = core.vulkan_device_info
    print(
        "[bench] vram "
        f"budget={{_vi['budget'] >> 20}} MiB allocated={{_vi['allocated'] >> 20}} MiB "
        f"limit={{_vi['limit'] >> 20}} MiB host_cache={{str(core.max_cache_size)}} MiB",
        file=sys.stderr,
    )
except Exception:
    pass

clip = {clip_expr}

{cache_setup}
{gpu_lines}
{extra}

{chain}.set_output()
"""


# ---------------------------------------------------------------------------
# AA-style vpy (EEDI3 anti-aliasing benchmark, mirrors vsaa.based_aa)
# ---------------------------------------------------------------------------

# The io variants a benchmark arm can select with --format. Each entry is the
# VapourSynth bit depth, the vpy sample-type token, and the GRAY/YUV/RGB format
# suffix: u16 is 16-bit integer, f16 is float16 (GRAYH/YUV420PH/RGBH) and f32
# is float32 (GRAYS/YUV420PS/RGBS).
FORMAT_TYPES = {
    "u16": (16, "vs.INTEGER", "16", "P16", "48"),
    "f16": (16, "vs.FLOAT", "H", "PH", "H"),
    "f32": (32, "vs.FLOAT", "S", "PS", "S"),
}

AA_MASK_FORMAT = "u16"  # the AA mask/depth chain runs at u16 like the ss clip


def _depth_expr(arg: str, io_format: str) -> str:
    """The vpy ``depth(...)`` call converting ``arg`` to ``io_format``."""
    bits, sample_type, *_ = FORMAT_TYPES[io_format]
    return f"depth({arg}, {bits}, sample_type={sample_type})"


def make_aa_vpy(
    clip: str,
    extra: str,
    chain: str,
    frames: int,
    cache_frames: int | None = 400,
    eedi3_field: int = 3,
    io_format: str = AA_MASK_FORMAT,
    cache_bytes: int | None = None,
    gpu_cache: bool = True,
    download_inputs: bool = False,
    upscale: bool = True,
    scale: float = 1.0,
    vs_cache_mb: int = DEFAULT_HOST_CACHE_MB,
    gpu_limit_mb: int | None = None,
    threads: int = 0,
) -> str:
    """Real-clip vpy that mirrors vsaa.based_aa's EEDI3 usage:

    - luma of the source at `io_format` (u16/f16/f32, like the ss clip)
    - edge mask: Prewitt -> binarize(mask_thr=60 scaled to depth) -> box_blur(Maximum)
    - both luma and mask are Point-upscaled 2x (the "supersampling"; the user
      chose a plain Point upscale over ArtCNN)
    - up to `cache_frames` 2x luma AND 2x mask frames are decoded into RAM
      while vspipe evaluates the script, so the timed region covers only the
      EEDI3 call (with its mclip/sclip), not the CPU mask/upscale work; the
      script additionally caps the hold at `cache_bytes` computed from the
      actual frame size, so the budget scales with bit depth.
      cache_frames=None keeps a live decode (full chain incl. mask work).
    The chain string receives `clip` (the 2x luma), `mclip` (the 2x mask) and
    `sclip`. based_aa runs its default EEDI3 in double-rate mode (field = 3:
    tff + double_rate*2), so the filter outputs 2 frames per input frame and
    sclip must describe the output: one frame per OUTPUT frame, built exactly
    like based_aa does with Interleave([s, s]). When eedi3_field <= 1 the
    sclip is the plain clip. Only the fused `core.vsfeel.EEDI3AA` arm consumes
    `sclip` directly; the reference arms are the vsaa antialiaser, which takes
    the single-rate `clip` as its sclip and interleaves it itself, just as
    based_aa does.

    ``upscale=False`` keeps the mask but skips the Point upscale: the plain
    EEDI3/EEDI3H mclip benchmarks run at the source resolution, and their
    chains use `clip`/`mclip` only (`sclip` stays defined but unused).

    ``scale`` (default 1) is --scale: the luma is Point-upscaled to N times
    the source before the mask chain and the AA resize, so the grade is the
    filter's own work at N x source with eedi3aa's 2x supersample stacked
    on top. Like make_vpy, the resize is off the clock whenever the frames
    are preloaded and timed with --no-cache.
    """
    if cache_frames is not None:
        if cache_bytes:
            cap_lines = (
                "_ss_b = (ss.width * ss.height * ss.format.bytes_per_sample\n"
                "         * ss.format.num_planes)\n"
                "_msk_b = (mclip.width * mclip.height * mclip.format.bytes_per_sample\n"
                "          * mclip.format.num_planes)\n"
                f"_cap = max(1, {cache_bytes} // max(1, _ss_b + _msk_b))\n"
                f"m = min({cache_frames}, _cap, ss.num_frames)\n"
            )
        else:
            cap_lines = f"m = min({cache_frames}, ss.num_frames)\n"
        if gpu_cache:
            # The default path puts the cached frames on the device, so the timed
            # region has no GPUUpload stage in the graph. Both device caches are
            # warmed into the core's own frame cache while the script is
            # evaluated (outside the timed region), exactly like make_vpy's
            # clip_gpu; serving them through a Python ModifyFrame instead costs
            # more than the upload it removes (see make_vpy).
            #
            # download_inputs is the other half of the same comparison: an arm
            # whose filter does NOT take vnode:gpu still has to consume the
            # device-resident frames the graph produced, i.e. it pays
            # std.GPUDownload -- which is exactly what it would pay mid-chain.
            if download_inputs:
                names = (
                    "clip = core.std.GPUDownload(clip=clip_gpu)\n"
                    "mclip = core.std.GPUDownload(clip=mclip_gpu)\n"
                    "sclip = core.std.GPUDownload(clip=sclip_gpu)\n"
                )
            else:
                names = "clip = clip_gpu\nmclip = mclip_gpu\nsclip = sclip_gpu\n"
            cache_build = (
                "_gpu_ss = core.std.GPUUpload(clip=_ss_served)\n"
                "_gpu_ss = _pin_cache(_gpu_ss, m)\n"
                "_gpu_msk = core.std.GPUUpload(clip=_msk_served)\n"
                "_gpu_msk = _pin_cache(_gpu_msk, m)\n"
                "_gpu_warm = [_gpu_ss.get_frame(n) for n in range(m)]\n"
                "_gpu_mwarm = [_gpu_msk.get_frame(n) for n in range(m)]\n"
                f"clip_gpu = (_gpu_ss * -(-{frames} // m)).std.Trim(0, {frames} - 1)\n"
                f"mclip_gpu = (_gpu_msk * -(-{frames} // m)).std.Trim(0, {frames} - 1)\n"
                f"sclip_gpu = {{sclip_expr}}\n"
            ) + names
            gpu_sclip = (
                "core.std.Interleave([clip_gpu, clip_gpu])"
                if upscale and eedi3_field > 1
                else "clip_gpu"
            )
            cache_build = cache_build.replace("{sclip_expr}", gpu_sclip)
        else:
            cache_build = (
                f"clip = (_ss_served * -(-{frames} // m)).std.Trim(0, {frames} - 1)\n"
                f"mclip = (_msk_served * -(-{frames} // m)).std.Trim(0, {frames} - 1)\n"
            )
        cache_lines = f"""\
{cap_lines}_ss_frames = [ss.get_frame(n) for n in range(m)]
_msk_frames = [mclip.get_frame(n) for n in range(m)]
def _serve_ss(n, f):
    return _ss_frames[n % m]
def _serve_msk(n, f):
    return _msk_frames[n % m]
# m-frame looped inputs with pinned caches: see the _blank comment in make_vpy
_blank = ss.std.BlankClip(length=1) * m
_ss_served = _blank.std.ModifyFrame(_blank, _serve_ss)
_ss_served = _pin_cache(_ss_served, m)
_blankm = mclip.std.BlankClip(length=1) * m
_msk_served = _blankm.std.ModifyFrame(_blankm, _serve_msk)
_msk_served = _pin_cache(_msk_served, m)
{cache_build}
sclip = {"core.std.Interleave([clip, clip])" if upscale and eedi3_field > 1 else "clip"}
"""
    else:
        # --no-cache (or --cache-frames 0): no preload to move off the clock,
        # but the default path still has to put the live frames on the device or
        # the run is reported as GPU-fed while the graph holds no GPU node at
        # all. --cpu-cache builds the plain CPU chain instead.
        if gpu_cache:
            gpu_sclip = (
                "core.std.Interleave([clip_gpu, clip_gpu])"
                if upscale and eedi3_field > 1
                else "clip_gpu"
            )
            if download_inputs:
                names = (
                    "clip = core.std.GPUDownload(clip=clip_gpu)\n"
                    "mclip = core.std.GPUDownload(clip=mclip_gpu)\n"
                    "sclip = core.std.GPUDownload(clip=sclip_gpu)\n"
                )
            else:
                names = "clip = clip_gpu\nmclip = mclip_gpu\nsclip = sclip_gpu\n"
            cache_lines = (
                "clip_gpu = core.std.GPUUpload(clip=ss)\n"
                "mclip_gpu = core.std.GPUUpload(clip=mclip)\n"
                f"sclip_gpu = {gpu_sclip}\n"
            ) + names
        else:
            sclip_expr = "core.std.Interleave([ss, ss])" if upscale and eedi3_field > 1 else "clip"
            cache_lines = f"clip = ss\nsclip = {sclip_expr}\n"
    luma_expr = _depth_expr("get_y(src)", io_format)
    # --scale N grades the chain at N x source: the luma is upscaled before
    # the mask chain derives from it, and the AA's own resize follows, so
    # eedi3aa's 2x supersample stacks on top of the grade.
    scale_lines = (
        f"luma = core.resize.Point(luma, round(luma.width * {scale}), "
        f"round(luma.height * {scale}))\n"
        if scale > 1
        else ""
    )
    if upscale:
        resize_lines = (
            '# Point 2x upscale of input + mask (user: "double the size of the input frames\n'
            '# in the cache ... a simple Point upscale is good enough")\n'
            "ss = core.resize.Point(luma, luma.width * 2, luma.height * 2)\n"
            "mclip = core.resize.Point(mask, mask.width * 2, mask.height * 2)\n"
        )
    else:
        resize_lines = "ss = luma\nmclip = mask\n"
    gpu_limit_line = _gpu_limit_line(gpu_limit_mb)
    threads_line = f"core.num_threads = {threads}\n" if threads else ""
    return f"""\
from vssource import BestSource
from vstools import core, depth, get_y
from vsmasktools import EdgeDetect, Morpho, Prewitt
from vsrgtools import box_blur
from vstools import scale_mask
import sys
import vapoursynth as vs

def _pin_cache(node, budget):
    # See the _pin_cache comment in make_vpy.
    core.std.SetVideoCache(node, mode=1, fixedsize=1, maxsize=budget)
    return node

# See the make_vpy template's note on --vs-cache-mb.
core.max_cache_size = {vs_cache_mb}
{threads_line}
{gpu_limit_line}
try:
    _vi = core.vulkan_device_info
    print(
        "[bench] vram "
        f"budget={{_vi['budget'] >> 20}} MiB allocated={{_vi['allocated'] >> 20}} MiB "
        f"limit={{_vi['limit'] >> 20}} MiB host_cache={{str(core.max_cache_size)}} MiB",
        file=sys.stderr,
    )
except Exception:
    pass

src = BestSource(cachepath=None).source({clip!r}, 32)
luma = {luma_expr}
{scale_lines}
# vsaa.based_aa mask chain (defaults: Prewitt, mask_thr=60). The threshold
# must be scaled to 32 (not to `io_format`): Morpho.binarize_mask re-scales its
# midthr from the f32 range to the clip's format, so passing an
# already-16-bit-scaled 15420 becomes 65535 and the mask comes out all zero
# (which silently disables mclip and turns EEDI3 into a row copier).
# vsaa/funcs.py:171 does exactly this with scale_mask(mask_thr, 8, 32).
mask = EdgeDetect.ensure_obj(Prewitt).edgemask(luma)
mask = Morpho.binarize_mask(mask, scale_mask(60, 8, 32))
mask = box_blur(mask.std.Maximum())

{resize_lines}
{cache_lines}
{extra}

{chain}.set_output()
"""


# ---------------------------------------------------------------------------
# Plugin registry
# ---------------------------------------------------------------------------


@dataclass
class Plugin:
    name: str
    loader: str | None = None  # extra vpy line required to make it available


PLUGINS = {
    "vsfeel": Plugin("vsfeel"),
    "vszipcl": Plugin("vszipcl"),
    "vszipcu": Plugin("vszipcu"),
    "vszip": Plugin("vszip"),
    # Deband's oracle: libplacebo's own pl_shader_deband through vs-placebo.
    "placebo": Plugin("placebo"),
    "eedi3vk2": Plugin("eedi3vk2"),
    "nnedi3vk": Plugin("nnedi3vk"),
    "bm3dvk": Plugin("bm3dvk"),
    "bm3dvk2": Plugin("bm3dvk2"),
    "knlmvk": Plugin("knlmvk"),
    # WNNM's oracles: nssfactory's nss_vk/nss_cuda (r4 repackaged by tools/nssfactory/).
    "nss_vk": Plugin("nss_vk"),
    "nss_cuda": Plugin("nss_cuda"),
    # Box's oracle: resize2's custom-kernel entry with the same box kernel
    # tests/test_box.py drives through vskernels.Box.
    "resize2": Plugin(
        "resize2",
        loader="def _box_kernel(x):\n    return 1.0 if -0.5 <= x < 0.5 else 0.0",
    ),
    # Hysteresis' oracle, on the CPU.
    "hysteresis": Plugin("hysteresis"),
    # Repair's oracle: zsmooth's CPU Repair.
    "zsmooth": Plugin("zsmooth"),
}


def _plugin_loader(plugin: str) -> str:
    """Extra vpy line a plugin needs, with a clear error for an unknown name.

    ``PLUGINS[plugin].loader`` used to raise a bare ``KeyError`` from deep
    inside the run loop; a typo in ``--plugins`` is now reported at resolve
    time instead of being silently dropped.
    """
    if plugin not in PLUGINS:
        raise SystemExit(
            f"unknown plugin {plugin!r}: not in PLUGINS ({', '.join(sorted(PLUGINS))})"
        )
    return PLUGINS[plugin].loader or ""


def resolve_plugins(requested: list[str], calls: dict[str, str], title: str) -> list[str]:
    """Filter ``requested`` down to the plugins that provide this filter.

    A name outside PLUGINS can never run anything, so it aborts: a typo used
    to leave a shorter-but-successful comparison behind a stderr note. A
    registered plugin that simply does not implement this filter still skips
    with that note, which ``--filter all <plugin>`` depends on.
    """
    out: list[str] = []
    for p in requested:
        if p not in PLUGINS:
            sys.exit(f"unknown plugin {p!r}: not in PLUGINS ({', '.join(sorted(PLUGINS))})")
        if p not in calls:
            print(f"  [ignoring plugin {p!r}: does not provide {title}]", file=sys.stderr)
        elif p not in out:
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# Filter registry
# ---------------------------------------------------------------------------


@dataclass
class Arg:
    """One filter parameter in the ``--<filter>-args`` key=value string.

    ``key`` is the parameter name used in the string, inside the vpy call and
    in the printed description; ``dest`` is the namespace attribute carrying
    the resolved value (prefixed so different filters never collide when run
    together). ``type`` converts the string value (bool Args use _str_to_bool);
    the literal ``None`` always means None.
    """

    key: str
    dest: str
    type: type
    default: Any
    help: str = ""
    # A list-valued param: the CLI form is ``[a,b]`` (see _split_arg_pairs),
    # the value here is the bracket-less inner text, and the printed
    # description puts the brackets back.
    list_arg: bool = False


def _render_arg(arg: Arg, value: Any) -> str:
    """One param as the CLI spells it, list params bracketed."""
    if arg.list_arg and value is not None:
        return f"[{value}]"
    return str(value)


def _str_to_bool(v: str) -> bool:
    """argparse parser for bool flags (accepts 0/1/true/false/yes/no/on/off)."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {v!r}")


@dataclass
class FilterSpec:
    title: str
    args: list[Arg]
    build: Callable[[argparse.Namespace, str, "FilterSpec"], dict[str, str]]
    input: str = "depth(get_y(clip), 16)"  # clip expression the filter is applied to
    # Makes what the filter gets out of the converted clip, given its expression and the
    # --format. It runs once, while the frames are preloaded. `input` runs again in the
    # timed chain, where converting a converted clip does nothing.
    prepare: Callable[[str, str], str] | None = None
    synth_format: str | None = "vs.GRAY16"  # BlankClip format for --synthetic (None disables)
    # When set, the real-clip benchmark uses the custom mask vpy (see
    # make_aa_vpy). aa_scale=2 mirrors based_aa's 2x supersampling; 1 runs the
    # filter at the source resolution with the mask (plain EEDI3/EEDI3H mclip).
    aa: bool = False
    aa_scale: int = 2
    # Plugins whose call for this filter takes a GPU-resident input, i.e. the
    # filter is declared vnode:gpu or vnode:all. Only these get `clip_gpu`
    # directly; every other arm is handed the same frames through
    # std.GPUDownload, so one run still compares like with like.
    gpu_plugins: frozenset[str] = frozenset()


def _bm3d_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    common = (
        f"sigma={ns.bm3d_sigma}, "
        f"bm_range={ns.bm3d_bm_range}, ps_range={ns.bm3d_ps_range}, "
        f"block_step={ns.bm3d_block_step}"
    )
    # vsfeel's radius is per plane; the references take one value for all
    # planes, so only a uniform list has a reference arm to compare against.
    # A literal None means "unset": leave radius off every call (all plugins
    # default to 0), rather than feeding str(None) to int().
    if ns.bm3d_radius is None:
        radii: list[int] = []
        uniform = True
    else:
        try:
            radii = [int(v) for v in str(ns.bm3d_radius).split(",") if v.strip()]
        except ValueError:
            sys.exit(f"--bm3d-args radius=[{ns.bm3d_radius}]: expected integers, e.g. [1, 0, 2]")
        if not radii:
            sys.exit("--bm3d-args radius=[]: expected one value or [y,u,v]")
        uniform = len(set(radii)) == 1
    requested = getattr(ns, "plugins", None) or []
    if not uniform and (
        any(p in requested for p in ("vszip", "vszipcl", "vszipcu", "bm3dvk", "bm3dvk2"))
        or (not requested and not _ab_active(ns))
    ):
        sys.exit(
            f"--bm3d-args radius=[{ns.bm3d_radius}]: the references take one "
            "radius for all planes, so a per-plane radius has a vsfeel arm "
            "only; run it as '--filter bm3d vsfeel' (or pass a uniform list)"
        )
    # th_mse only exists in vsfeel, and a value that accepts every candidate
    # makes its groups as large as the references' fixed eight: the only way to
    # compare the two matchers on the same amount of filtering work.
    feel = common
    if ns.bm3d_radius is not None:
        feel = f"{feel}, radius=[{ns.bm3d_radius}]"
    if ns.bm3d_th_mse is not None:
        feel = f"{feel}, th_mse={ns.bm3d_th_mse}"
    calls = {"vsfeel": f"core.vsfeel.BM3D({clip}, {feel})"}
    if uniform:
        same = common
        if ns.bm3d_radius is not None:
            same = f"{same}, radius={radii[0]}"
        # vszip's BM3D aggregates radius>0 internally (no stacked clip), so
        # it takes the same final-frame call as vsfeel; its other defaults
        # (ps_num=2, ps_range=4, block_step=8, bm_range=9, extractor_exp=0)
        # already equate, and th_mse is vsfeel-only so it stays off `same`.
        # BM3D already defaults to 4 streams, unlike the other references.
        calls.update(
            {
                "vszip": f"core.vszip.BM3D({clip}, {same})",
                "vszipcl": f"core.vszipcl.BM3Dv2({clip}, {same})",
                "vszipcu": f"core.vszipcu.BM3Dv2({clip}, {same}, fast_fused=1)",
                "bm3dvk": f"core.bm3dvk.BM3Dv2({clip}, {same})",
                # These arms derive the color matrix from the resolution when
                # none is given, and their other defaults (8x8 blocks, 8-wide
                # groups, bm/ps step 1, hard_thr 2.7, th_mse = sigma[0]*80 +
                # 400) already equate, so all of them do equal work.
                "bm3dvk2": f"core.bm3dvk2.BM3D({clip}, {same})",
            }
        )
    return calls


def _bilateral_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    # vszip calls its counterpart BilateralDirect. The arguments mean the same
    # there: up to a radius of 2 both read the full square and agree within one
    # 16-bit code. From a radius of 3 on the work is UNEQUAL: vszip reads a
    # thinned disk with importance weights, 173 of the 361 samples at
    # sigma_spatial=3 and about half at any sigma, and no argument turns that
    # off. Its output is another one, too: at the defaults 96% of the test
    # clip's samples differ, by up to 190 codes. vszipcl and vszipcu do all 361.
    # vsfeel does either: all of them by default, vszip's with fast=1.
    #
    # BilateralRecursive, the renamed VapourSynth-Bilateral, is a CPU-only
    # approximation and not an arm.
    args = f"sigma_spatial={ns.bilateral_sigma_spatial}, sigma_color={ns.bilateral_sigma_color}"
    # block shape is a vsfeel-only knob; the references do not accept it
    vsfeel_args = args
    if getattr(ns, "bilateral_block_x", 0):
        vsfeel_args += f", block_x={ns.bilateral_block_x}"
    if getattr(ns, "bilateral_block_y", 0):
        vsfeel_args += f", block_y={ns.bilateral_block_y}"
    if getattr(ns, "bilateral_fast", 0):
        vsfeel_args += ", fast=1"
    return {
        "vsfeel": f"core.vsfeel.Bilateral({clip}, {vsfeel_args})",
        "vszip": f"core.vszip.BilateralDirect({clip}, {args})",
        "vszipcl": f"core.vszipcl.Bilateral({clip}, {args}, num_streams=2)",
        "vszipcu": f"core.vszipcu.Bilateral({clip}, {args}, num_streams=2)",
    }


def _gauss_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    args = f"sigma={ns.gauss_sigma}"
    return {
        "vsfeel": f"core.vsfeel.GaussBlur({clip}, {args})",
        "vszip": f"core.vszip.GaussBlur({clip}, {args})",
        "vszipcl": f"core.vszipcl.GaussBlur({clip}, {args}, num_streams=2)",
        "vszipcu": f"core.vszipcu.GaussBlur({clip}, {args}, num_streams=2)",
    }


def _deband_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    # All five plugins share the vszipcu parameter surface (per-plane arrays are
    # accepted by vszipcl/vszipcu/vsfeel and vszip's DebandPlacebo; one value
    # covers every plane here, and placebo has no per-plane form at all), so
    # the same arguments go to each. vszip's u8-only dither stage needs no
    # flag here: the benchmark never feeds it 8-bit input.
    # The harness feeds a Gray clip, so placebo's default plane mask (plane 0)
    # already covers the whole frame; a colour input would need it passed
    # `planes` too, or the reference would process one plane of three.
    args = (
        f"iterations={ns.deband_iterations}, threshold={ns.deband_threshold}, "
        f"radius={ns.deband_radius}, grain={ns.deband_grain}"
    )
    return {
        "vsfeel": f"core.vsfeel.Deband({clip}, {args})",
        "vszip": f"core.vszip.DebandPlacebo({clip}, {args})",
        "vszipcl": f"core.vszipcl.Deband({clip}, {args}, num_streams=2)",
        "vszipcu": f"core.vszipcu.Deband({clip}, {args}, num_streams=2)",
        "placebo": f"core.placebo.Deband({clip}, {args})",
    }


def _box_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    # Scale by a ratio, so the target follows --clip and --scale. Both
    # arms get the same integer target; the kernel the reference needs is
    # defined by PLUGINS["resize2"].loader in that arm's vpy. `axis` is what
    # makes Box's one-axis paths (and the identity one) measurable: the other
    # axis keeps the source dimension, so vsfeel runs one pass instead of two.
    ratio = ns.box_ratio
    axis = ns.box_axis
    # A typo'd axis used to fall through to the no-op shape and silently
    # benchmark the identity; a non-positive ratio cannot name a target size.
    if not ratio > 0:
        sys.exit(f"--box-args ratio={ratio}: must be > 0")
    if axis not in ("both", "height", "width", "none"):
        sys.exit(f"--box-args axis={axis!r}: must be one of both, height, width, none")
    width = f"round({clip}.width / {ratio})" if axis in ("both", "width") else f"{clip}.width"
    height = f"round({clip}.height / {ratio})" if axis in ("both", "height") else f"{clip}.height"
    return {
        "vsfeel": f"core.vsfeel.Box({clip}, width={width}, height={height})",
        "resize2": f"core.resize2.Custom({clip}, _box_kernel, 1, {width}, {height})",
    }


def _dfttest_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    # all four plugins share the vszipcu parameter surface; vszip's Vulkan
    # backend requires sbsize=16 (the default here) and rejects f16 input.
    args = (
        f"ftype={ns.dfttest_ftype}, sigma={ns.dfttest_sigma}, sigma2={ns.dfttest_sigma2}, "
        f"pmin={ns.dfttest_pmin}, pmax={ns.dfttest_pmax}, sbsize=16, sosize={ns.dfttest_sosize}, "
        f"tbsize={ns.dfttest_tbsize}, swin={ns.dfttest_swin}, twin={ns.dfttest_twin}, "
        f"sbeta={ns.dfttest_sbeta}, tbeta={ns.dfttest_tbeta}, zmean={ns.dfttest_zmean}, "
        f"f0beta={ns.dfttest_f0beta}"
    )
    return {
        "vsfeel": f"core.vsfeel.DFTTest({clip}, {args})",
        "vszip": f"core.vszip.DFTTest({clip}, {args})",
        "vszipcl": f"core.vszipcl.DFTTest({clip}, {args}, num_streams=2)",
        "vszipcu": f"core.vszipcu.DFTTest({clip}, {args}, num_streams=2)",
    }


def _wnnm_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    # Per-plane sigma, like the reference: the default [0, 3, 3] is chroma only
    # (0 copies the plane through, which is how vszip skips luma).
    common = (
        (f"sigma=[{ns.wnnm_sigma}], " if ns.wnnm_sigma else "")
        + f"block_size={ns.wnnm_block_size}, "
        f"block_step={ns.wnnm_block_step}, group_size={ns.wnnm_group_size}, "
        f"bm_range={ns.wnnm_bm_range}, "
    )
    tail = f"ps_num={ns.wnnm_ps_num}, ps_range={ns.wnnm_ps_range}"
    # vsfeel's radius is per plane like its sigma; the references take one value
    # for all planes, so only a uniform list has a vszip/nss_vk arm to compare
    # against. The literal None leaves radius off every call: all three plugins
    # default an absent radius to 0 (spatial only), so the arms stay comparable.
    if ns.wnnm_radius is None:
        radii: list[int] = []
        uniform = True
    else:
        try:
            radii = [int(v) for v in str(ns.wnnm_radius).split(",") if v.strip()]
        except ValueError:
            sys.exit(f"--wnnm-args radius=[{ns.wnnm_radius}]: expected integers, e.g. [1, 0, 2]")
        if not radii:
            sys.exit("--wnnm-args radius=[]: expected one value or [y,u,v]")
        uniform = len(set(radii)) == 1
    requested = getattr(ns, "plugins", None) or []
    if not uniform and (
        any(p in requested for p in ("vszip", "nss_vk", "nss_cuda"))
        or (not requested and not _ab_active(ns))
    ):
        sys.exit(
            f"--wnnm-args radius=[{ns.wnnm_radius}]: vszip, nss_vk and nss_cuda take "
            "one radius for all planes, so a per-plane radius has a vsfeel arm only; "
            "run it as '--filter wnnm vsfeel' (or pass a uniform list)"
        )
    radius = f"radius=[{ns.wnnm_radius}], " if ns.wnnm_radius is not None else ""
    calls = {
        "vsfeel": f"core.vsfeel.WNNM({clip}, {common}{radius}{tail})",
    }
    if uniform:
        same = f"radius={radii[0]}, " if radii else ""
        calls["vszip"] = f"core.vszip.WNNM({clip}, {common}{same}{tail})"
        calls["nss_vk"] = f"core.nss_vk.WNNM({clip}, {common}{same}{tail})"
        calls["nss_cuda"] = f"core.nss_cuda.WNNM({clip}, {common}{same}{tail})"
    return calls


def _nlmeans_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    args = (
        f"d={ns.nlmeans_d}, a={ns.nlmeans_a}, s={ns.nlmeans_s}, h={ns.nlmeans_h}, "
        f"wmode={ns.nlmeans_wmode}, wref={ns.nlmeans_wref}, "
        f"channels='{ns.nlmeans_channels}'"
    )
    return {
        "vsfeel": f"core.vsfeel.NLMeans({clip}, {args})",
        "vszip": f"core.vszip.NLMeans({clip}, {args})",
        "vszipcl": f"core.vszipcl.NLMeans({clip}, {args}, num_streams=2)",
        "vszipcu": f"core.vszipcu.NLMeans({clip}, {args}, num_streams=2)",
        "knlmvk": f"core.knlmvk.KNLMeans({clip}, {args})",
    }


def _eedi3_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    """Plain 1x EEDI3 with the optional 1080p mask; based_aa is `eedi3aa`.

    vsfeel, eedi3vk2 and vszip take mclip; vszipcl and vszipcu have no such
    parameter. vszip's are the dual-residency Vulkan builds (25.0.0): they
    must get GPU-resident clip/mclip/sclip or they silently run the CPU
    backend, which is why this filter lists vszip in gpu_plugins.
    """
    use_mclip = getattr(ns, "eedi3_mclip", True)
    common = (
        f"field={ns.eedi3_field}, mdis={ns.eedi3_mdis}, nrad={ns.eedi3_nrad}, "
        f"alpha={ns.eedi3_alpha}, beta={ns.eedi3_beta}, gamma={ns.eedi3_gamma}, "
        f"vcheck={ns.eedi3_vcheck}, vthresh0={ns.eedi3_vthresh0}, "
        f"vthresh1={ns.eedi3_vthresh1}, vthresh2={ns.eedi3_vthresh2}"
    )
    if ns.eedi3_hp:
        common += ", hp=1"
    if getattr(ns, "synthetic", False):
        # The synthetic vpy defines only `clip` (there is no mask).
        return {
            "vsfeel": f"core.vsfeel.EEDI3({clip}, {common})",
            "vszip": f"core.vszip.EEDI3({clip}, {common})",
            "eedi3vk2": f"core.eedi3vk2.EEDI3({clip}, {common})",
            "vszipcl": f"core.vszipcl.EEDI3({clip}, {common}, num_streams=2)",
            "vszipcu": f"core.vszipcu.EEDI3({clip}, {common}, num_streams=2)",
        }
    masked = f"{common}, mclip=mclip" if use_mclip else common
    return {
        "vsfeel": f"core.vsfeel.EEDI3({clip}, {masked})",
        "vszip": f"core.vszip.EEDI3({clip}, {masked})",
        "eedi3vk2": f"core.eedi3vk2.EEDI3({clip}, {masked})",
        "vszipcl": f"core.vszipcl.EEDI3({clip}, {common}, num_streams=2)",
        "vszipcu": f"core.vszipcu.EEDI3({clip}, {common}, num_streams=2)",
    }


def _eedi3h_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    """Plain 1x EEDI3H with the optional 1080p mask.

    eedi3vk2 has no EEDI3H, and vszipcl/vszipcu have no mclip, so only the
    vsfeel and vszip calls can take the mask. Like _eedi3_build, vszip needs
    GPU-resident inputs to reach its Vulkan backend (see gpu_plugins).
    """
    use_mclip = getattr(ns, "eedi3_mclip", True)
    common = (
        f"field={ns.eedi3_field}, mdis={ns.eedi3_mdis}, nrad={ns.eedi3_nrad}, "
        f"alpha={ns.eedi3_alpha}, beta={ns.eedi3_beta}, gamma={ns.eedi3_gamma}, "
        f"vcheck={ns.eedi3_vcheck}, vthresh0={ns.eedi3_vthresh0}, "
        f"vthresh1={ns.eedi3_vthresh1}, vthresh2={ns.eedi3_vthresh2}"
    )
    if ns.eedi3_hp:
        common += ", hp=1"
    if getattr(ns, "synthetic", False):
        # The synthetic vpy defines only `clip` (there is no mask).
        return {
            "vsfeel": f"core.vsfeel.EEDI3H({clip}, {common})",
            "vszip": f"core.vszip.EEDI3H({clip}, {common})",
            "vszipcl": f"core.vszipcl.EEDI3H({clip}, {common}, num_streams=2)",
            "vszipcu": f"core.vszipcu.EEDI3H({clip}, {common}, num_streams=2)",
        }
    if use_mclip:
        vsfeel = f"core.vsfeel.EEDI3H({clip}, {common}, mclip=mclip)"
    else:
        vsfeel = f"core.vsfeel.EEDI3H({clip}, {common})"
    return {
        "vsfeel": vsfeel,
        "vszip": f"core.vszip.EEDI3H({clip}, {common}, mclip=mclip)"
        if use_mclip
        else f"core.vszip.EEDI3H({clip}, {common})",
        "vszipcl": f"core.vszipcl.EEDI3H({clip}, {common}, num_streams=2)",
        "vszipcu": f"core.vszipcu.EEDI3H({clip}, {common}, num_streams=2)",
    }


def _vsaa_eedi3_backend(plugin: str) -> str | None:
    """Name of the ``vsaa`` ``EEDI3.Backend`` member that drives ``plugin``.

    ``based_aa`` reaches a reference plugin through this enum, over
    ``EEDI3.Backend.EEDI3`` / ``EEDI3H``. Deriving the member from the plugin
    name keeps the benchmark honest about which plugin actually ships EEDI3H:
    ``EEDI3.Backend.should_h`` is True only for vszipcl/vszipcu, while
    eedi3vk2 does *not* register EEDI3H and takes the transpose -> EEDI3 ->
    transpose fallback.
    """
    try:
        from vsaa import EEDI3 as _VsaaEEDI3
    except ImportError:
        return None
    return next((m.name for m in _VsaaEEDI3.Backend if m.value == plugin), None)


def _eedi3aa_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    """The fused based_aa EEDI3 chain: vsfeel.EEDI3AA vs based_aa's own chain.

    ``vsfeel`` runs the fused single call. Every reference plugin runs the
    *actual* ``vsaa`` antialiaser ``based_aa`` drives, so the chain cannot
    drift from the wrapper: vsaa owns ``should_h`` (native EEDI3H only where
    the plugin ships it — vszipcl and vszipcu; eedi3vk2 falls back to
    transpose -> EEDI3 -> transpose), ``supports_mclip`` (forwarded to both
    the native and the fallback path) and the double-rate
    ``Interleave([s, s])`` sclip, and derives the plugin's ``field`` from
    ``(tff, double_rate)``. ``field`` is mapped back onto that pair
    (based_aa's field is ``tff + double_rate*2``).

    ``clip`` is the 2x supersampled luma (based_aa's ``ss``), ``mclip`` the
    2x mask and ``sclip`` the already-interleaved 2N clip: the fused arm takes
    it directly (``core.vsfeel.EEDI3AA`` consumes the 2N clip, exactly as
    ``vsfeel.vsaa.EEDI3`` hands it over) while the reference arms pass the
    single-rate ``clip`` as sclip, which is what based_aa does (its
    antialiaser interleaves it itself).
    """
    use_mclip = getattr(ns, "eedi3_mclip", True)
    field = ns.eedi3_field
    if field not in (2, 3):
        # EEDI3AA is the fused *double-rate* chain (four sub-passes + two
        # merges); a single-rate field has no fused form to grade.
        raise SystemExit(
            "the eedi3aa benchmark grades the double-rate chain only "
            f"(field 2 or 3), got field={field} in --eedi3aa-args"
        )
    if importlib.util.find_spec("vsaa") is None:
        # Without the wrapper the reference arms are dropped from `calls`, and
        # resolve_plugins would then blame each plugin for not providing the
        # filter when the missing piece is the vsaa package itself.
        print(
            "  [vsaa is not importable: the eedi3aa reference arms cannot run, "
            "only the fused vsfeel arm is graded]",
            file=sys.stderr,
        )
    # vsfeel's plugin takes the three thresholds separately; the vsaa
    # antialiaser carries based_aa's `vthresh=(v0, v1, v2)` object field and
    # expands it itself.
    common_plugin = (
        f"alpha={ns.eedi3_alpha}, beta={ns.eedi3_beta}, gamma={ns.eedi3_gamma}, "
        f"nrad={ns.eedi3_nrad}, mdis={ns.eedi3_mdis}, vcheck={ns.eedi3_vcheck}, "
        f"vthresh0={ns.eedi3_vthresh0}, vthresh1={ns.eedi3_vthresh1}, "
        f"vthresh2={ns.eedi3_vthresh2}"
    )
    common_vsaa = (
        f"alpha={ns.eedi3_alpha}, beta={ns.eedi3_beta}, gamma={ns.eedi3_gamma}, "
        f"nrad={ns.eedi3_nrad}, mdis={ns.eedi3_mdis}, vcheck={ns.eedi3_vcheck}, "
        f"vthresh=({ns.eedi3_vthresh0}, {ns.eedi3_vthresh1}, {ns.eedi3_vthresh2})"
    )
    # based_aa's default antialiaser runs double-rate, so field = tff + 2.
    tff = field - 2

    if getattr(ns, "synthetic", False):
        # The synthetic vpy defines only `clip` (no ss/mask): mirror
        # based_aa's sclip=ss with the clip itself and run maskless.
        out = {
            "vsfeel": (
                f"core.vsfeel.EEDI3AA({clip}, field={field}, {common_plugin}, "
                f"sclip=core.std.Interleave([{clip}, {clip}]))"
            ),
        }
        for p in ("eedi3vk2", "vszip", "vszipcl", "vszipcu"):
            member = _vsaa_eedi3_backend(p)
            if member is None:
                continue
            streams = "" if p in ("eedi3vk2", "vszip") else ", num_streams=2"
            out[p] = (
                "from vsaa import EEDI3 as _VsaaEEDI3\n"
                f"_VsaaEEDI3(backend=_VsaaEEDI3.Backend.{member}, {common_vsaa})"
                f".antialias({clip}, tff={tff}, sclip={clip}{streams})"
            )
        return out

    aux = "sclip=sclip, mclip=mclip" if use_mclip else "sclip=sclip"
    aa_aux = "sclip=clip" + (", mclip=mclip" if use_mclip else "")
    out: dict[str, str] = {
        "vsfeel": (f"core.vsfeel.EEDI3AA({clip}, field={field}, {common_plugin}, {aux})"),
    }
    for p in ("eedi3vk2", "vszip", "vszipcl", "vszipcu"):
        member = _vsaa_eedi3_backend(p)
        if member is None:
            continue
        streams = "" if p in ("eedi3vk2", "vszip") else ", num_streams=2"
        out[p] = (
            "from vsaa import EEDI3 as _VsaaEEDI3\n"
            f"_VsaaEEDI3(backend=_VsaaEEDI3.Backend.{member}, {common_vsaa})"
            f".antialias({clip}, tff={tff}, {aa_aux}{streams})"
        )
    return out


def _nnedi3_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    common = (
        f"field={ns.nnedi3_field}, dh={ns.nnedi3_dh}, "
        f"nsize={ns.nnedi3_nsize}, nns={ns.nnedi3_nns}, qual={ns.nnedi3_qual}, "
        f"etype={ns.nnedi3_etype}, pscrn={ns.nnedi3_pscrn}"
    )
    if ns.nnedi3_planes:
        common += f", planes=[{ns.nnedi3_planes}]"
    return {
        "vsfeel": f"core.vsfeel.NNEDI3({clip}, {common})",
        # vszip's INT16-HQ predictor is its default and runs the FP32
        # arithmetic where nnedi3vk does too, so the bare call is the
        # equal-work arm (measured <=1 code vs vsfeel on the test clip).
        "vszip": f"core.vszip.NNEDI3({clip}, {common})",
        "nnedi3vk": f"core.nnedi3vk.NNEDI3({clip}, {common})",
        "vszipcu": f"core.vszipcu.NNEDI3({clip}, {common}, num_streams=2)",
    }


def _repair_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    # A real Repair pair reads two buffers, and aliasing them let both reads hit
    # the same lines and inflated every number. The input shifted by one frame is
    # the cheapest distinct reference: two nodes per frame and no extra VRAM, and
    # the content is irrelevant to a throughput grade.
    ref = f"(core.std.Trim({clip}, 1) + core.std.Trim({clip}, 0, 0))"
    return {
        "vsfeel": f"core.vsfeel.Repair({clip}, {ref}, mode={ns.repair_mode})",
        "zsmooth": f"core.zsmooth.Repair({clip}, {ref}, mode=[{ns.repair_mode}])",
    }


def _hysteresis_masks(luma: str, io_format: str) -> str:
    # hq_dering's edges, at its default of 60 of 255
    limit = 60 * 257 if io_format == "u16" else 60 / 255
    return f'core.std.Prewitt({luma}).std.Expr("x {limit} < 0 x ?")'


def _hysteresis_build(ns: argparse.Namespace, clip: str, spec: FilterSpec) -> dict[str, str]:
    # The next frame's edges as the strict mask: two buffers, as in _repair_build.
    seeds = f"(core.std.Trim({clip}, 1) + core.std.Trim({clip}, 0, 0))"
    return {name: f"core.{name}.Hysteresis({seeds}, {clip})" for name in ("vsfeel", "hysteresis")}


FILTERS: dict[str, FilterSpec] = {
    "bm3d": FilterSpec(
        title="BM3D",
        args=[
            Arg("sigma", "bm3d_sigma", float, 0.7),
            Arg(
                "radius",
                "bm3d_radius",
                str,
                "2",
                "per-plane temporal radius as [y,u,v] in vsfeel; a missing "
                "entry repeats the previous and 0 searches spatially only",
                list_arg=True,
            ),
            Arg("bm_range", "bm3d_bm_range", int, 9),
            Arg("ps_range", "bm3d_ps_range", int, 4),
            Arg("block_step", "bm3d_block_step", int, 8),
            Arg(
                "th_mse",
                "bm3d_th_mse",
                float,
                None,
                "vsfeel only: matching threshold in 8-bit MSE units (default: "
                "the stage's sigma-scaled value)",
            ),
        ],
        build=_bm3d_build,
        input="depth(get_y(clip), 32)",
        synth_format="vs.GRAYS",
        # vszip's BM3D is dual residency: GPU input takes its Vulkan
        # backend, CPU input its CPU backend (R82 / vszip 25.0.0).
        gpu_plugins=frozenset({"vsfeel", "vszip", "bm3dvk", "bm3dvk2"}),
    ),
    "bilateral": FilterSpec(
        title="Bilateral",
        args=[
            Arg("sigma_spatial", "bilateral_sigma_spatial", float, 3.0),
            Arg("sigma_color", "bilateral_sigma_color", float, 0.02),
            Arg(
                "block_x",
                "bilateral_block_x",
                int,
                0,
                "workgroup width (0 = the filter's rule)",
            ),
            Arg(
                "block_y",
                "bilateral_block_y",
                int,
                0,
                "workgroup height (0 = the filter's rule)",
            ),
            Arg("fast", "bilateral_fast", int, 0, "1 = the samples vszip reads"),
        ],
        build=_bilateral_build,
        # vsfeel's and vszip's bilaterals are vnode:gpu; the OpenCL/CUDA
        # references take the downloaded frames.
        gpu_plugins=frozenset({"vsfeel", "vszip"}),
    ),
    "gaussblur": FilterSpec(
        title="GaussBlur",
        args=[
            Arg("sigma", "gauss_sigma", float, 3.0),
        ],
        build=_gauss_build,
        # vsfeel's and vszip's GaussBlur are vnode:gpu; the OpenCL/CUDA
        # references take the downloaded frames.
        gpu_plugins=frozenset({"vsfeel", "vszip"}),
    ),
    "deband": FilterSpec(
        title="Deband",
        args=[
            # vs-jetpack's placebo_deband wrapper defaults, i.e. what a real
            # script gets: 4 rounds, no grain. Below the 8+ round region, so
            # the grain-off exact-load path is what is timed.
            Arg("iterations", "deband_iterations", int, 4),
            Arg("threshold", "deband_threshold", float, 3.0),
            Arg("radius", "deband_radius", float, 16.0),
            Arg("grain", "deband_grain", float, 0.0),
        ],
        build=_deband_build,
        # vsfeel's Deband is vnode:gpu; vszip's DebandPlacebo is dual
        # residency (GPU input -> Vulkan). vszipcl, vszipcu and placebo
        # take the downloaded frames.
        gpu_plugins=frozenset({"vsfeel", "vszip"}),
    ),
    "box": FilterSpec(
        title="Box",
        args=[
            Arg("ratio", "box_ratio", float, 2.0, "scale ratio (2 = half size, 0.5 = double)"),
            Arg(
                "axis",
                "box_axis",
                str,
                "both",
                "which axes to scale: both, height, width, or none",
            ),
        ],
        build=_box_build,
        # vsfeel's Box is vnode:gpu under the R80 GPU API; resize2 takes the
        # downloaded frames.
        gpu_plugins=frozenset({"vsfeel"}),
    ),
    "dfttest": FilterSpec(
        title="DFTTest",
        args=[
            Arg("ftype", "dfttest_ftype", int, 0),
            Arg("sigma", "dfttest_sigma", float, 8.0),
            Arg("sigma2", "dfttest_sigma2", float, 8.0),
            Arg("pmin", "dfttest_pmin", float, 0.0),
            Arg("pmax", "dfttest_pmax", float, 500.0),
            Arg("sosize", "dfttest_sosize", int, 12),
            Arg("tbsize", "dfttest_tbsize", int, 3),
            Arg("swin", "dfttest_swin", int, 0),
            Arg("twin", "dfttest_twin", int, 7),
            Arg("sbeta", "dfttest_sbeta", float, 2.5),
            Arg("tbeta", "dfttest_tbeta", float, 2.5),
            Arg("zmean", "dfttest_zmean", int, 1),
            Arg("f0beta", "dfttest_f0beta", float, 1.0),
        ],
        build=_dfttest_build,
        input="depth(get_y(clip), 16)",
        # vsfeel's DFTTest is vnode:gpu; vszip's is dual residency (GPU
        # input -> Vulkan; its Vulkan backend rejects f16, see _dfttest_build).
        gpu_plugins=frozenset({"vsfeel", "vszip"}),
    ),
    "nlmeans": FilterSpec(
        title="NLMeans",
        args=[
            Arg("d", "nlmeans_d", int, 2),
            Arg("a", "nlmeans_a", int, 2),
            Arg("s", "nlmeans_s", int, 4),
            Arg("h", "nlmeans_h", float, 0.2),
            Arg("wmode", "nlmeans_wmode", int, 0),
            Arg("wref", "nlmeans_wref", float, 1.0),
            Arg("channels", "nlmeans_channels", str, "UV"),
        ],
        build=_nlmeans_build,
        # chroma denoising on the subsampled planes is NLMeans' main use case
        input="depth(clip, 16)",
        synth_format="vs.YUV420P16",
        # vsfeel's NLMeans is vnode:gpu; knlmvk always was; vszip's is dual
        # residency (GPU input -> Vulkan).
        gpu_plugins=frozenset({"vsfeel", "vszip", "knlmvk"}),
    ),
    "wnnm": FilterSpec(
        title="WNNM",
        args=[
            Arg(
                "sigma",
                "wnnm_sigma",
                str,
                "0, 3, 3",
                "per-plane sigma as [y,u,v]; a missing entry repeats the previous "
                "and 0 copies the plane through",
                list_arg=True,
            ),
            Arg("block_size", "wnnm_block_size", int, 8),
            Arg("block_step", "wnnm_block_step", int, 8),
            Arg("group_size", "wnnm_group_size", int, 8),
            Arg("bm_range", "wnnm_bm_range", int, 7),
            Arg(
                "radius",
                "wnnm_radius",
                str,
                "1",
                "per-plane temporal radius as [y,u,v]; a missing entry repeats the "
                "previous and 0 searches spatially only",
                list_arg=True,
            ),
            Arg("ps_num", "wnnm_ps_num", int, 2),
            Arg("ps_range", "wnnm_ps_range", int, 4),
        ],
        build=_wnnm_build,
        # Chroma denoising with a temporal search is the main use case; WNNM is
        # float-only in the reference (sigma is in the 0..1 domain).
        input="depth(clip, 32)",
        synth_format="vs.YUV420PS",
        # vszip's WNNM stays CPU-only in 25.0.0 (no Vulkan backend), so it is
        # deliberately not listed here: listing it would hand it clip_gpu and
        # force a download. nss_vk takes GPU frames from R80 and nss_cuda
        # from R81; on R80 the core downloads for nss_cuda, so it must not be
        # handed clip_gpu there.
        gpu_plugins=frozenset({"vsfeel", "nss_vk", "nss_cuda"}),
    ),
    "eedi3": FilterSpec(
        title="EEDI3",
        args=[
            # Double-rate interpolation (field=3) at 1080p, with the optional
            # vsaa edge mask. The 2x based_aa chain is the separate eedi3aa
            # entry.
            Arg("field", "eedi3_field", int, 3),
            Arg("mdis", "eedi3_mdis", int, 20),
            Arg("nrad", "eedi3_nrad", int, 2),
            Arg("alpha", "eedi3_alpha", float, 0.125),
            Arg("beta", "eedi3_beta", float, 0.25),
            Arg("gamma", "eedi3_gamma", float, 40.0),
            Arg("vcheck", "eedi3_vcheck", int, 2),
            Arg("vthresh0", "eedi3_vthresh0", float, 12.0),
            Arg("vthresh1", "eedi3_vthresh1", float, 24.0),
            Arg("vthresh2", "eedi3_vthresh2", float, 4.0),
            Arg(
                "mclip",
                "eedi3_mclip",
                _str_to_bool,
                True,  # pyright: ignore[reportArgumentType]
                "pass the 1080p edge mask as mclip (default: true)",
            ),
            Arg(
                "hp",
                "eedi3_hp",
                _str_to_bool,
                False,  # pyright: ignore[reportArgumentType]
                "run the half-pel search (hp=1) on every plugin that implements it",
            ),
        ],
        build=_eedi3_build,
        # 1x EEDI3 with the 1080p mask; the 2x based_aa chain is eedi3aa.
        input="depth(get_y(clip), 16)",
        aa=True,
        aa_scale=1,
        # vsfeel's EEDI3 is vnode:gpu; vszip's is dual residency and needs
        # GPU-resident clip/mclip/sclip to reach Vulkan. Without this the
        # arm would silently run vszip's CPU backend.
        gpu_plugins=frozenset({"vsfeel", "vszip"}),
    ),
    "eedi3h": FilterSpec(
        title="EEDI3H (horizontal)",
        args=[
            # Same surface as the eedi3 entry; EEDI3H interpolates columns.
            Arg("field", "eedi3_field", int, 3),
            Arg("mdis", "eedi3_mdis", int, 20),
            Arg("nrad", "eedi3_nrad", int, 2),
            Arg("alpha", "eedi3_alpha", float, 0.125),
            Arg("beta", "eedi3_beta", float, 0.25),
            Arg("gamma", "eedi3_gamma", float, 40.0),
            Arg("vcheck", "eedi3_vcheck", int, 2),
            Arg("vthresh0", "eedi3_vthresh0", float, 12.0),
            Arg("vthresh1", "eedi3_vthresh1", float, 24.0),
            Arg("vthresh2", "eedi3_vthresh2", float, 4.0),
            Arg(
                "mclip",
                "eedi3_mclip",
                _str_to_bool,
                True,  # pyright: ignore[reportArgumentType]
                "pass the 1080p edge mask as mclip (default: true)",
            ),
            Arg(
                "hp",
                "eedi3_hp",
                _str_to_bool,
                False,  # pyright: ignore[reportArgumentType]
                "run the half-pel search (hp=1) on every plugin that implements it",
            ),
        ],
        build=_eedi3h_build,
        # 1x EEDI3H with the 1080p mask.
        input="depth(get_y(clip), 16)",
        aa=True,
        aa_scale=1,
        # vsfeel's EEDI3H is vnode:gpu; vszip's is dual residency (see eedi3).
        gpu_plugins=frozenset({"vsfeel", "vszip"}),
    ),
    "eedi3aa": FilterSpec(
        title="EEDI3AA (based_aa)",
        args=[
            # based_aa's default antialiaser in double-rate mode
            # (field = tff + double_rate*2 = 3).
            Arg("field", "eedi3_field", int, 3),
            Arg("mdis", "eedi3_mdis", int, 20),
            Arg("nrad", "eedi3_nrad", int, 2),
            Arg("alpha", "eedi3_alpha", float, 0.125),
            Arg("beta", "eedi3_beta", float, 0.25),
            Arg("gamma", "eedi3_gamma", float, 40.0),
            Arg("vcheck", "eedi3_vcheck", int, 2),
            Arg("vthresh0", "eedi3_vthresh0", float, 12.0),
            Arg("vthresh1", "eedi3_vthresh1", float, 24.0),
            Arg("vthresh2", "eedi3_vthresh2", float, 4.0),
            Arg(
                "mclip",
                "eedi3_mclip",
                _str_to_bool,
                True,  # pyright: ignore[reportArgumentType]
                "pass the vsaa edge mask as mclip (default: true)",
            ),
        ],
        build=_eedi3aa_build,
        # Grades the whole based_aa EEDI3 chain: vsfeel's fused call against
        # the chain vsaa.based_aa itself runs on each reference plugin
        # (see _eedi3aa_build — the reference arms ARE the vsaa antialiaser).
        input="depth(get_y(clip), 16)",
        aa=True,
        # vsfeel's EEDI3AA is vnode:gpu; vszip's EEDI3/EEDI3H are dual
        # residency and need GPU-resident inputs to reach Vulkan (see eedi3).
        gpu_plugins=frozenset({"vsfeel", "vszip"}),
    ),
    "nnedi3": FilterSpec(
        title="NNEDI3",
        args=[
            Arg("field", "nnedi3_field", int, 3),
            Arg("dh", "nnedi3_dh", int, 0),
            Arg("planes", "nnedi3_planes", str, None),
            Arg("nsize", "nnedi3_nsize", int, 0),
            Arg("nns", "nnedi3_nns", int, 4),
            Arg("qual", "nnedi3_qual", int, 2),
            Arg("etype", "nnedi3_etype", int, 0),
            Arg("pscrn", "nnedi3_pscrn", int, 4),
        ],
        build=_nnedi3_build,
        # vsfeel's NNEDI3 is vnode:gpu; vszip's is dual residency (GPU
        # input -> Vulkan). nnedi3vk and vszipcu take the downloaded frames.
        gpu_plugins=frozenset({"vsfeel", "vszip"}),
    ),
    "hysteresis": FilterSpec(
        title="Hysteresis",
        args=[],
        build=_hysteresis_build,
        prepare=_hysteresis_masks,
        # The reference is a CPU filter and takes the downloaded frames.
        gpu_plugins=frozenset({"vsfeel"}),
    ),
    "repair": FilterSpec(
        title="Repair",
        args=[
            Arg("mode", "repair_mode", int, 3, "repair mode (1-24)"),
        ],
        build=_repair_build,
        # vsfeel's Repair is vnode:gpu under the R80 GPU API; zsmooth is a
        # CPU filter and takes the downloaded frames.
        gpu_plugins=frozenset({"vsfeel"}),
    ),
}

DOCS_URL = "https://thefeeltrain.github.io/vapoursynth-feel/"
# The README's filter table: its rows and the reference each is graded against,
# the fastest plugin that does the same work on GPU frames. No plugin does that
# for Repair and Hysteresis, so zsmooth and hysteresis stand in, which run on the CPU.
README_ROWS = {
    "bilateral": "vszip",
    "bm3d": "vszip",
    "deband": "vszip",
    "dfttest": "vszip",
    "eedi3": "vszip",
    "gaussblur": "vszip",
    "hysteresis": "hysteresis",
    "nlmeans": "vszip",
    "nnedi3": "vszip",
    "repair": "zsmooth",
    "wnnm": "nss_vk",
}
ON_CPU = ("hysteresis", "zsmooth")
# vsfeel arguments that make a row the same work (see _bilateral_build).
README_ARGS = {"bilateral": "fast=1"}
# Frames vspipe asks for at once, instead of its default, the thread count, which differs
# between machines. zsmooth's Repair gets slower with more than 8.
README_REQUESTS = {**dict.fromkeys(README_ROWS, 16), "repair": 8}
README_CACHE_FRAMES = 100  # more only fill the VRAM, which slows some filters down
README_NOTE = (
    "Output of `tools/benchmark.py --readme` with 16 frames in flight (8 for Repair). Frames stay "
    "in VRAM, or in RAM for the references with a *, which run on the CPU. Bilateral runs with "
    "`fast=1`, the counterpart of vszip's. Hover names for parameters."
)
# Arguments the rows pass that are the plugins' defaults anyway, so the table's hover
# text leaves them out.
README_DEFAULTS = {
    "bilateral": "sigma_spatial=3.0, sigma_color=0.02",
    "bm3d": "bm_range=9, ps_range=4, block_step=8",
    "deband": "threshold=3.0, radius=16.0",
    "dfttest": "ftype=0, sigma=8.0, sigma2=8.0, pmin=0.0, pmax=500.0, sbsize=16, sosize=12, "
    "tbsize=3, swin=0, twin=7, sbeta=2.5, tbeta=2.5, zmean=1, f0beta=1.0",
    "eedi3": "mdis=20, nrad=2, beta=0.25, vcheck=2, vthresh2=4.0",
    "nlmeans": "a=2, s=4, wmode=0, wref=1.0",
    "nnedi3": "dh=0, etype=0",
    "wnnm": "block_size=8, block_step=8, group_size=8, bm_range=7, ps_num=2, ps_range=4",
}


# ---------------------------------------------------------------------------
# vspipe timing
# ---------------------------------------------------------------------------

_PROGRESS_RE = re.compile(rb"Frame:\s*(\d+)/")
_FPS_RE = re.compile(r"Output\s+(\d+)\s+frames?\s+in\s+([\d.]+)\s+seconds?\s+\(([\d.]+)\s*fps\)")


@dataclass
class Timing:
    """One measured run: fps over the frames counted in the timed window."""

    fps: float
    frames: int
    seconds: float


def _tail(text: str | bytes | None, lines: int = 15) -> str:
    if not text:
        return ""
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    return "\n".join(text.splitlines()[-lines:])


def vspipe_env() -> dict[str, str]:
    """MANGOHUD off (it is only a display overlay), and RADV's transfer-only SDMA
    queue opted into: without it every GPU filter's download is a graphics-engine
    copy that competes with the kernel (+10-31% with it; `notes/BILATERAL.md`).
    Any other experimental flags the caller set are preserved.
    """
    env = {**os.environ, "MANGOHUD": "0"}
    flags = [f for f in env.get("RADV_EXPERIMENTAL", "").split(",") if f]
    if "transfer_queue" not in flags:
        flags.append("transfer_queue")
    env["RADV_EXPERIMENTAL"] = ",".join(flags)
    return env


def vspipe_binary() -> str:
    """The vspipe belonging to the interpreter running this script.

    A bare ``vspipe`` resolves through PATH, which on a dev box is the system
    VapourSynth — a different core, loading a different plugin directory from
    the project venv's. That silently benchmarks the system libvsfeel (or a
    stale copy) instead of the one tools/install.sh just installed. VSPIPE
    overrides the lookup.
    """
    override = os.environ.get("VSPIPE")
    if override:
        return override
    suffix = ".exe" if os.name == "nt" else ""
    sibling = Path(sys.executable).with_name(f"vspipe{suffix}")
    return str(sibling) if sibling.is_file() else "vspipe"


_AVAILABLE_PLUGINS: frozenset[str] | None = None


def _available_plugins() -> frozenset[str]:
    """The registered plugin namespaces the benchmark's core actually loads.

    Probed with one ``vspipe --info`` run rather than an in-process import, so
    it sees the same core and plugin directory as the timed runs (VSPIPE may
    point at another install). Cached: the set cannot change mid-invocation.
    """
    global _AVAILABLE_PLUGINS
    if _AVAILABLE_PLUGINS is not None:
        return _AVAILABLE_PLUGINS
    names = sorted(PLUGINS)
    with tempfile.TemporaryDirectory() as tmp:
        found_path = Path(tmp) / "plugins.txt"
        probe = Path(tmp) / "plugins.py"
        probe.write_text(
            "import vapoursynth as vs\n"
            "core = vs.core\n"
            f"found = [n for n in {names!r} if hasattr(core, n)]\n"
            f"with open({str(found_path)!r}, 'w') as fh:\n"
            "    fh.write('\\n'.join(found))\n"
            "core.std.BlankClip(format=vs.GRAY8, length=1).set_output()\n"
        )
        try:
            result = subprocess.run(
                [vspipe_binary(), "--info", str(probe), "-"],
                capture_output=True,
                text=True,
                timeout=120,
                env=vspipe_env(),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(
                f"  [plugin check failed ({exc}); assuming every plugin is installed]",
                file=sys.stderr,
            )
            _AVAILABLE_PLUGINS = frozenset(names)
            return _AVAILABLE_PLUGINS
        if result.returncode != 0 or not found_path.exists():
            print(
                "  [plugin check failed; assuming every plugin is installed]",
                file=sys.stderr,
            )
            tail = _tail(result.stderr, 8)
            if tail:
                print(textwrap.indent(tail, "    "), file=sys.stderr)
            _AVAILABLE_PLUGINS = frozenset(names)
            return _AVAILABLE_PLUGINS
        _AVAILABLE_PLUGINS = frozenset(found_path.read_text().split())
    return _AVAILABLE_PLUGINS


def _vspipe_cmd(vpy_path: Path, no_download: bool, requests: int = 0) -> list[str]:
    """The vspipe command line; ``--progress`` supplies the timing window.

    ``requests`` is the number of frames asked for at once, 0 for vspipe's default, the
    core's thread count.
    """
    outfile = "--" if no_download else os.devnull
    count = ["--requests", str(requests)]
    return [vspipe_binary(), "--progress", *count, str(vpy_path), outfile]


def _timing_from_reports(reports: list[tuple[float, int]], seconds: float) -> Timing | None:
    """fps over the first report span that reaches ``seconds`` after the warm-up, or None."""
    warm = [r for r in reports if r[0] - reports[0][0] >= WARMUP_SECONDS]
    if len(warm) < 2:
        return None
    t0, n0 = warm[0]
    for t, n in warm[1:]:
        elapsed = t - t0
        if elapsed >= seconds:
            frames = n - n0
            if frames > 0:
                return Timing(frames / elapsed, frames, elapsed)
            return None
    return None


def _report_tail(raw: bytearray, lines: int = 15) -> None:
    tail = _tail(raw.decode(errors="replace"), lines)
    if tail:
        print(textwrap.indent(tail, "    "), file=sys.stderr)


_BENCH_LINES_SHOWN: set[str] = set()

# The regime line's figures drift by tens of MiB from one arm to the next (the
# budget is the driver's live estimate), so a plain run would print a near
# duplicate per script. --verbose asks for it.
_BENCH_VRAM_PREFIX = "[bench] vram "
_BENCH_VERBOSE = False


def _report_bench_lines(raw: bytearray) -> None:
    """Forward the generated script's `[bench] ` lines, once per distinct message.

    `vram budget=... limit=... host_cache=...` records the regime a run actually
    measured in, which is what makes a ratio reproducible on a card small enough
    for those numbers to matter; it is printed only under `--verbose`, because it
    would otherwise repeat per arm with a slightly different live budget. Any
    other `[bench] ` line reports a knob that did not apply (--gpu-limit-mb on a
    core without `max_vram_cache_size`), so it is always forwarded. vspipe's
    stderr is otherwise swallowed on success.
    """
    for line in raw.decode(errors="replace").splitlines():
        if not line.startswith("[bench] ") or line in _BENCH_LINES_SHOWN:
            continue
        if line.startswith(_BENCH_VRAM_PREFIX) and not _BENCH_VERBOSE:
            continue
        _BENCH_LINES_SHOWN.add(line)
        print(f"  {line}", flush=True)


def _start_vspipe(cmd: list[str]) -> subprocess.Popen:
    """Start vspipe in its own process group, so the whole tree can be stopped.

    The venv's ``vspipe`` is a Python wrapper that runs the real binary in a
    child process; killing only the direct child would leave the timed run
    alive and reading the progress pipe.
    """
    kwargs = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "env": vspipe_env(),
    }
    if os.name == "nt":
        return subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP, **kwargs)
    return subprocess.Popen(cmd, start_new_session=True, **kwargs)


def _stop_vspipe(proc: subprocess.Popen, force: bool = False) -> None:
    """Stop vspipe and the binary its wrapper spawned."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass


def run_vspipe(
    vpy_path: Path,
    seconds: float,
    timeout: float = DEFAULT_TIMEOUT,
    no_download: bool = True,
    requests: int = 0,
) -> Timing | None:
    """Time one vspipe run for ``seconds`` of output and return its throughput.

    The window is vspipe's own progress reports: the first one after
    WARMUP_SECONDS and the first one at least ``seconds`` later give the frames
    completed in that span, and
    fps is frames / elapsed. Script evaluation and the cache preload happen
    before the first report and are not counted; the process is stopped once
    the window is reached, so slow and fast arms cost the same wall time.

    A run is failed (never silently accepted) when vspipe exits before the
    window fills, is killed by ``--timeout``, or prints no usable progress.

    ``no_download`` (the default) uses vspipe's ``--`` no-output target: the
    frames are still requested, but a GPU resident output is consumed as-is
    instead of through an implicit GPUDownload (vspipe's Ex output query passes
    sgfAllowGPUResident exactly when it writes no output). Pass False to write
    /dev/null and time the download as part of the chain.
    """
    try:
        proc = _start_vspipe(_vspipe_cmd(vpy_path, no_download, requests))
    except OSError as exc:
        print(f"  [vspipe failed to start: {exc}] {vpy_path.name}", file=sys.stderr)
        return None
    assert proc.stderr is not None
    fd = proc.stderr.fileno()
    reports: list[tuple[float, int]] = []
    raw = bytearray()
    rest = b""

    def read_progress() -> None:
        nonlocal rest
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                return
            if not chunk:
                return
            now = time.monotonic()
            raw.extend(chunk)
            del raw[:-16384]  # keep only the tail for error reporting
            rest += chunk
            *lines, rest = re.split(rb"[\r\n]", rest)
            for line in lines:
                match = _PROGRESS_RE.match(line)
                if match:
                    reports.append((now, int(match.group(1))))

    # A thread rather than select(): a pipe is not selectable on Windows.
    reader = threading.Thread(target=read_progress, daemon=True)
    reader.start()
    spawned = time.monotonic()
    timed_out = False
    try:
        while True:
            if time.monotonic() - spawned > timeout:
                timed_out = True
                _stop_vspipe(proc, force=True)
                break
            if _timing_from_reports(list(reports), seconds):
                break
            if proc.poll() is not None and not reader.is_alive():
                break
            time.sleep(0.01)
        if proc.poll() is None or reader.is_alive():
            _stop_vspipe(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _stop_vspipe(proc, force=True)
            proc.wait()
    finally:
        # Also runs on Ctrl-C: vspipe is in its own session, so an interrupt of
        # the harness must kill the GPU run rather than orphan it.
        if proc.poll() is None:
            _stop_vspipe(proc, force=True)
            proc.wait()
        reader.join(timeout=10)
        proc.stderr.close()

    if timed_out:
        print(f"  [vspipe timed out after {timeout:g}s] {vpy_path.name}", file=sys.stderr)
        _report_tail(raw)
        return None

    timing = _timing_from_reports(reports, seconds)
    if timing is not None:
        _report_bench_lines(raw)
        return timing

    # The clip ran out before the window filled. vspipe's own final line still
    # has an exact fps, but only a run that lasted the window is a measurement.
    text = raw.decode(errors="replace")
    match = _FPS_RE.search(text)
    if match is not None:
        frames, elapsed, fps = int(match.group(1)), float(match.group(2)), float(match.group(3))
        if elapsed >= seconds:
            return Timing(fps, frames, elapsed)
        print(
            f"  [clip ended after {elapsed:.2f}s, before the {seconds:g}s window] {vpy_path.name}",
            file=sys.stderr,
        )
        _report_tail(raw, 10)
        return None
    rc = proc.returncode
    if rc not in (None, 0):
        print(f"  [vspipe failed: exit {rc}] {vpy_path.name}", file=sys.stderr)
    elif reports:
        print(
            f"  [vspipe produced {len(reports)} progress report(s), "
            f"not a {seconds:g}s window] {vpy_path.name}",
            file=sys.stderr,
        )
    else:
        print(f"  [vspipe produced no progress] {vpy_path.name}", file=sys.stderr)
    _report_tail(raw, 10)
    return None


def bench(
    plugin: str,
    chain: str,
    clip: str,
    frames: int,
    synth_format: str | None,
    cache_frames: int | None = None,
    cache_conv: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    gpu_cache: bool = True,
    gpu_cache_mb: int | None = None,
    no_download: bool = True,
    scale: float = 1.0,
    seconds: float = DEFAULT_SECONDS,
    vs_cache_mb: int = DEFAULT_HOST_CACHE_MB,
    gpu_limit_mb: int | None = None,
    threads: int = 0,
    synth_pin: int = 64,
    requests: int = 0,
) -> Timing | None:
    vpy = make_vpy(
        clip=clip,
        extra=_plugin_loader(plugin),
        chain=chain,
        frames=frames,
        synth_format=synth_format,
        cache_frames=cache_frames,
        cache_conv=cache_conv,
        gpu_cache=gpu_cache,
        gpu_cache_mb=gpu_cache_mb,
        scale=scale,
        vs_cache_mb=vs_cache_mb,
        gpu_limit_mb=gpu_limit_mb,
        threads=threads,
        synth_pin=synth_pin,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"bench_{plugin}.vpy"
        path.write_text(vpy)
        return run_vspipe(path, seconds, timeout, no_download, requests)


def bench_aa(
    plugin: str,
    chain: str,
    clip: str,
    frames: int,
    cache_frames: int | None = None,
    eedi3_field: int = 3,
    io_format: str = AA_MASK_FORMAT,
    cache_bytes: int | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    gpu_cache: bool = True,
    download_inputs: bool = False,
    no_download: bool = True,
    upscale: bool = True,
    scale: float = 1.0,
    seconds: float = DEFAULT_SECONDS,
    vs_cache_mb: int = DEFAULT_HOST_CACHE_MB,
    gpu_limit_mb: int | None = None,
    threads: int = 0,
    requests: int = 0,
) -> Timing | None:
    """Run an EEDI3 mask benchmark (see make_aa_vpy)."""
    vpy = make_aa_vpy(
        clip=clip,
        extra=_plugin_loader(plugin),
        chain=chain,
        frames=frames,
        cache_frames=cache_frames,
        eedi3_field=eedi3_field,
        io_format=io_format,
        cache_bytes=cache_bytes,
        gpu_cache=gpu_cache,
        download_inputs=download_inputs,
        upscale=upscale,
        scale=scale,
        vs_cache_mb=vs_cache_mb,
        gpu_limit_mb=gpu_limit_mb,
        threads=threads,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"bench_{plugin}.vpy"
        path.write_text(vpy)
        return run_vspipe(path, seconds, timeout, no_download, requests)


def _stats(values: list[Timing]) -> tuple[float, float, float]:
    """(median, min, max) of the successful repeats' fps."""
    fps = [v.fps for v in values]
    return statistics.median(fps), min(fps), max(fps)


def _fmt_stats(values: list[Timing]) -> str:
    if len(values) == 1:
        return f"{values[0].fps:9.2f} fps"
    median, lo, hi = _stats(values)
    spread = 100.0 * (hi - lo) / median if median else 0.0
    return f"{median:9.2f} fps  [min {lo:8.2f} max {hi:8.2f} spread {spread:4.1f}%] n={len(values)}"


def _window_desc(values: list[Timing]) -> str:
    """The measured window behind the fps: frames counted and elapsed time."""
    frames = statistics.median(v.frames for v in values)
    seconds = statistics.median(v.seconds for v in values)
    return f"{frames:.0f} frames / {seconds:.2f}s"


# "unavailable" is wider than the nine-column fps field, so right-align it to
# the column a three-digit fps value starts in; otherwise it sits left of every
# number in the table.
_UNAVAILABLE_TAG = f"{'unavailable':>14}"


def args_desc(spec: FilterSpec, ns: argparse.Namespace) -> str:
    pairs = [f"{a.key}={_render_arg(a, getattr(ns, a.dest))}" for a in spec.args]
    return ", ".join(pairs)


def _split_arg_pairs(raw: str, flag: str) -> list[str]:
    """Split a ``--<filter>-args`` string on top-level commas.

    Commas inside ``[...]`` do not split, so a list param is written
    ``planes=[0,1]``. Unbalanced brackets are a hard error, never a silent
    truncation.
    """
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in raw:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                sys.exit(f"{flag}: unbalanced ']' in {raw!r}")
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if depth != 0:
        sys.exit(f"{flag}: unbalanced '[' in {raw!r}")
    return [p.strip() for p in parts + ["".join(cur)] if p.strip()]


def _convert_arg_value(flag: str, arg: Arg, value: str) -> Any:
    """Convert one raw ``key=value`` string to the param's declared type."""
    if value == "None":
        return None
    if arg.type is str:
        # The list syntax planes=[0,1]: the build wraps the inner text in
        # [...] itself, so the brackets come off here.
        if value.startswith("[") and value.endswith("]"):
            return value[1:-1].strip()
        return value
    try:
        return arg.type(value)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        sys.exit(f"{flag}: {arg.key}={value!r}: {exc}")


def _parse_filter_args(ns: argparse.Namespace, fname: str, spec: FilterSpec, raw: str) -> None:
    """Apply a ``--<filter>-args`` string onto the namespace (loud on misuse).

    Unknown keys, missing ``=`` and unconvertible values all abort: silently
    benchmarking defaults after a typo is the failure this replaces.
    """
    flag = f"--{fname}-args"
    by_key = {a.key: a for a in spec.args}
    for pair in _split_arg_pairs(raw, flag):
        if "=" not in pair:
            sys.exit(f"{flag}: {pair!r} is not key=value")
        key, value = (s.strip() for s in pair.split("=", 1))
        if key not in by_key:
            sys.exit(f"{flag}: unknown param {key!r} (keys: {', '.join(by_key)})")
        setattr(ns, by_key[key].dest, _convert_arg_value(flag, by_key[key], value))


def _apply_filter_args(ns: argparse.Namespace, fname: str, spec: FilterSpec) -> None:
    """Establish a filter's param defaults, then overlay its ``--args`` string.

    Defaults are (re-)established on every call so shared dests (the eedi3
    family) never leak one filter's overrides into the next run.
    """
    for a in spec.args:
        setattr(ns, a.dest, a.default)
    raw = getattr(ns, f"{fname}_args", None)
    if raw:
        _parse_filter_args(ns, fname, spec, raw)


def _synth_format_for(fmt: str, io_format: str) -> str:
    """Return the sibling of a ``vs.`` synthetic format name in the requested
    io format (GRAYS <-> GRAY16 <-> GRAYH, YUV420PS <-> YUV420P16 <-> YUV420PH,
    RGBS <-> RGB48 <-> RGBH)."""
    m = re.match(r"^(vs\.[A-Za-z0-9]+?)(S|16|H|48|PS|P16|PH)$", fmt)
    if not m:
        raise SystemExit(f"--format {io_format}: cannot map synthetic format {fmt!r}")
    base = m.group(1)
    _, _, gray, yuv, rgb = FORMAT_TYPES[io_format]
    if base.endswith("GRAY"):
        suffix = gray
    elif base.endswith("RGB"):
        suffix = rgb
    else:
        suffix = yuv
    return f"{base}{suffix}"


def _input_for_format(expr: str, io_format: str) -> str:
    """Override the depth argument of the cache-conversion expression
    (``depth(X, N)`` -> ``depth(X, <bits>, sample_type=<type>)``)."""
    return re.sub(r"depth\(([^,]+), \d+\)", lambda m: _depth_expr(m.group(1), io_format), expr)


def _input_on(expr: str, clip: str) -> str:
    """Point a filter's input expression at another clip node.

    The expression is Python source over the name ``clip`` (e.g.
    ``depth(get_y(clip), 16)``), so the substitution is whole-word: the
    replacement itself contains ``clip`` (``clip_gpu``,
    ``GPUDownload(clip=clip_gpu)``) and ``mclip``/``BlankClip`` must survive.
    """
    return re.sub(r"\bclip\b", clip, expr)


def _cache_desc(
    spec: FilterSpec, ns: argparse.Namespace, synth: str | None, cache_frames: int | None
) -> str:
    if synth is not None:
        return "cache: N/A (BlankClip)"
    if cache_frames is None:
        return "cache: N/A"
    if spec.aa:
        return f"cache: {ns.aa_cache_mb} MiB"
    return f"cache: {cache_frames} frames"


def _mode_desc(ns: argparse.Namespace) -> str:
    """The run header's mode field, naming any opt-out from the default path."""
    modes = []
    if ns.adaptive_cache:
        modes.append("--adaptive-cache")
    if not ns.gpu_cache:
        modes.append("--cpu-cache")
    if not ns.no_download:
        modes.append("--download")
    return f" | mode: {' '.join(modes)}" if modes else ""


def _run_once(
    spec: FilterSpec,
    ns: argparse.Namespace,
    plugin: str,
    chain: str,
    frames: int,
    synth: str | None,
    cache_frames: int | None,
    cache_conv: str | None,
    seconds: float,
    gpu_cache: bool = True,
    download_inputs: bool = False,
) -> Timing | None:
    """One timed vspipe run of one plugin: the repeat/interleave unit.

    ``seconds`` is this run's window, which differs between runs because the
    adaptive schedule can add longer windows to a noisy arm.
    `gpu_cache` (the default) says this arm's chain consumes device-resident
    frames, so the script has to build the GPU cache. `download_inputs` says the
    arm's filter does not accept them and so has to pay std.GPUDownload for
    them, which is what a real chain would make it pay.
    """
    if spec.aa and synth is None:
        budget = ns.aa_cache_mb * 1024 * 1024 if ns.aa_cache_mb else None
        return bench_aa(
            plugin,
            chain,
            ns.clip,
            frames,
            cache_frames,
            getattr(ns, "eedi3_field", 3),
            ns.format or AA_MASK_FORMAT,
            budget,
            ns.timeout,
            gpu_cache=gpu_cache,
            download_inputs=download_inputs,
            no_download=ns.no_download,
            upscale=spec.aa_scale == 2,
            scale=ns.scale,
            seconds=seconds,
            vs_cache_mb=ns.vs_cache_mb,
            gpu_limit_mb=ns.gpu_limit_mb,
            threads=getattr(ns, "threads", 0),
            requests=getattr(ns, "requests", 0),
        )
    return bench(
        plugin,
        chain,
        ns.clip,
        frames,
        synth,
        cache_frames,
        cache_conv,
        ns.timeout,
        gpu_cache=gpu_cache,
        gpu_cache_mb=ns.gpu_cache_mb,
        no_download=ns.no_download,
        scale=ns.scale,
        seconds=seconds,
        vs_cache_mb=ns.vs_cache_mb,
        gpu_limit_mb=ns.gpu_limit_mb,
        threads=getattr(ns, "threads", 0),
        requests=getattr(ns, "requests", 0),
    )


@dataclass
class FilterPlan:
    """Everything bench_filter computes before its timing loop (shared with A/B)."""

    input_expr: str
    frames: int
    synth: str | None
    cache_frames: int | None
    cache_conv: str | None
    clip_desc: str
    format_desc: str
    calls: dict[str, str]
    gpu_arms: list[str]
    download_arms: list[str]
    plugins: list[str]
    unavailable: list[str]


def _prepare_filter(
    fname: str, ns: argparse.Namespace, requested: list[str] | None = None
) -> FilterPlan:
    spec = FILTERS[fname]
    _apply_filter_args(ns, fname, spec)
    # --format overrides the filter's input expression (depth(X,16) -> the
    # requested io type) for BOTH the chain and the cached frames: the chain
    # must consume the same format the cache holds, or the timed region
    # re-converts behind the filter
    input_expr = _input_for_format(spec.input, ns.format) if ns.format else spec.input
    # The run is bounded by --seconds, so the script only has to be long enough
    # for vspipe not to run out of frames inside the window.
    frames = TIME_RUN_FRAMES
    synth = spec.synth_format if ns.synthetic else None
    if synth and ns.format:
        synth = _synth_format_for(synth, ns.format)
    # --cache-frames 0 and --no-cache both mean "no preload" — including for the
    # AA filters, which used to fall back to a hardcoded 400-frame preload.
    cache_frames = ns.cache_frames if (ns.cached and synth is None and ns.cache_frames) else None
    # the cache holds frames in the filter's input format (e.g. depth(clip,16))
    # so the timed region measures only filter throughput, like --synthetic.
    # The default (device-resident) path needs it even without a preload: the
    # device frames have to be uploaded in the filter's input format, not the
    # raw source's.
    cache_conv = input_expr if (cache_frames or ns.gpu_cache) else None
    # A BlankClip stays as it is: its masks would be as empty.
    if spec.prepare and synth is None:
        prepared = spec.prepare(input_expr, ns.format or "u16")
        if cache_frames:
            cache_conv = prepared
        else:  # nothing is preloaded, so it is part of the chain
            input_expr = prepared
    scale_desc = f" -> {ns.scale:g}x Point" if ns.scale > 1 else ""
    if synth:
        clip_desc = (
            f"BlankClip {round(1920 * ns.scale)}x{round(1080 * ns.scale)} "
            f"{synth.removeprefix('vs.')}"
        )
    elif spec.aa:
        # The source grade comes first, the chain's own upscale second: an
        # AA run under --scale used to time 1x while the header said nothing.
        aa_desc = "-> 2x Point" if spec.aa_scale == 2 else "+ mask"
        clip_desc = f"{str(ns.clip)}{scale_desc} {aa_desc}"
    else:
        clip_desc = f"{str(ns.clip)}{scale_desc}"
    format_desc = f" | format: {ns.format}" if ns.format else ""

    calls = spec.build(ns, input_expr, spec)
    # The default path gives every arm the device-resident frames, so the run
    # matches a chain whose upstream node is a GPU filter. Arms whose filter
    # declares vnode:gpu take them directly; a legacy CPU filter gets them
    # through std.GPUDownload and pays that transfer, which is what the real
    # chain would charge it. (An arm that would have been handed a CPU cache
    # instead is not a fair comparison -- its neighbour's input is in VRAM and it
    # would never see that.) --cpu-cache skips this whole branch, while
    # --adaptive-cache gives each arm its native residency instead: GPU arms
    # take the device frames like the default path and CPU arms read a RAM
    # cache like --cpu-cache, so neither side pays a transfer its own chain
    # would not include.
    #
    # The AA vpy is rebuilt per arm rather than substituting names: with
    # download_inputs it defines clip/mclip/sclip as downloads of the warmed
    # device frames, so the chain string stays as it is.
    gpu_arms: list[str] = []
    download_arms: list[str] = []
    if ns.adaptive_cache:
        gpu_arms = [p for p in calls if p in spec.gpu_plugins]
        if not spec.aa:
            # The CPU arms keep the chain as built (over the RAM-served
            # clip); only the GPU arms are pointed at the device frames.
            gpu_calls = spec.build(ns, _input_on(input_expr, "clip_gpu"), spec)
            for p in calls:
                if p in spec.gpu_plugins:
                    calls[p] = gpu_calls[p]
    elif ns.gpu_cache:
        gpu_arms = list(calls)
        download_arms = [p for p in calls if p not in spec.gpu_plugins]
        if not spec.aa:
            # Only the clip node changes; the chain keeps the filter's own
            # input expression. Building these on the bare `clip_gpu` instead
            # dropped it, so a --no-cache arm was handed the raw source format
            # rather than `depth(get_y(clip), N)`.
            gpu_calls = spec.build(ns, _input_on(input_expr, "clip_gpu"), spec)
            dl_calls = spec.build(
                ns, _input_on(input_expr, "core.std.GPUDownload(clip=clip_gpu)"), spec
            )
            for p in calls:
                calls[p] = gpu_calls[p] if p in spec.gpu_plugins else dl_calls[p]
    if requested is None:
        requested = ns.plugins or list(calls)
    plugins = resolve_plugins(requested, calls, spec.title)
    installed = _available_plugins()
    # Keep a plugin the core does not load in the list, so the result table can
    # show it, but never run it: one traceback per repeat is noise, not data.
    unavailable = [p for p in plugins if p not in installed]
    if not plugins:
        sys.exit(f"no valid plugins requested for --filter {fname}")
    return FilterPlan(
        input_expr=input_expr,
        frames=frames,
        synth=synth,
        cache_frames=cache_frames,
        cache_conv=cache_conv,
        clip_desc=clip_desc,
        format_desc=format_desc,
        calls=calls,
        gpu_arms=gpu_arms,
        download_arms=download_arms,
        plugins=plugins,
        unavailable=unavailable,
    )


def _run_plan_once(
    spec: FilterSpec,
    ns: argparse.Namespace,
    plan: FilterPlan,
    plugin: str,
    seconds: float,
) -> Timing | None:
    """One timed vspipe run of one plugin (the repeat/interleave unit)."""
    if plugin in plan.unavailable:
        return None
    return _run_once(
        spec,
        ns,
        plugin,
        plan.calls[plugin],
        plan.frames,
        plan.synth,
        plan.cache_frames,
        plan.cache_conv,
        seconds,
        gpu_cache=plugin in plan.gpu_arms,
        download_inputs=plugin in plan.download_arms,
    )


@dataclass(frozen=True)
class RunSchedule:
    """How one plugin's timed runs are laid out.

    ``initial`` always runs; ``escalate`` is appended only when the initial
    samples' spread exceeds ``spread_pct``, so the short default pays the long
    windows only on an arm whose own numbers disagree.
    """

    initial: tuple[float, ...]
    escalate: tuple[float, ...] = ()
    spread_pct: float = 0.0

    @property
    def longest(self) -> float:
        return max(self.initial + self.escalate)

    @property
    def adaptive(self) -> bool:
        return bool(self.escalate)


def _windows_desc(windows: tuple[float, ...]) -> str:
    """``2x3s`` for a uniform phase, ``3s+5s`` otherwise."""
    if len(set(windows)) == 1:
        return f"{len(windows)}x{windows[0]:g}s"
    return "+".join(f"{w:g}s" for w in windows)


def _schedule_desc(schedule: RunSchedule) -> str:
    if not schedule.adaptive:
        return _windows_desc(schedule.initial)
    return (
        f"{_windows_desc(schedule.initial)}, "
        f"+{_windows_desc(schedule.escalate)} above {schedule.spread_pct:g}% spread"
    )


def _make_schedule(ns: argparse.Namespace) -> RunSchedule:
    """Resolve --repeat/--seconds into the run layout.

    Either flag forces the classic fixed schedule and the other keeps its
    classic default: a pinned pair is what makes two runs directly comparable.
    """
    if ns.repeat is None and ns.seconds is None:
        return RunSchedule(
            initial=(ADAPTIVE_SECONDS,) * ADAPTIVE_REPEATS,
            escalate=(ADAPTIVE_ESCALATE_SECONDS,) * ADAPTIVE_ESCALATE_REPEATS,
            spread_pct=ns.spread,
        )
    repeats = DEFAULT_REPEAT if ns.repeat is None else ns.repeat
    seconds = DEFAULT_SECONDS if ns.seconds is None else ns.seconds
    return RunSchedule(initial=(seconds,) * repeats)


def _needs_escalation(schedule: RunSchedule, timings: list[Timing]) -> bool:
    """Whether a plugin's samples are too far apart to stand on their own."""
    if not schedule.adaptive or len(timings) < 2:
        return False
    median, lo, hi = _stats(timings)
    return bool(median) and 100.0 * (hi - lo) / median > schedule.spread_pct


def _measure_rounds(
    plugins: list[str],
    windows: tuple[float, ...],
    interleave: bool,
    phase: int,
    runs: dict[str, list[Timing]],
    run: Callable[[str, float], Timing | None],
) -> None:
    """One timed run per (plugin, window), alternating the plugin order.

    Alternating shares clock/thermal drift between the arms of a comparison;
    ``phase`` continues the alternation into the escalation phase.
    """
    for i, seconds in enumerate(windows):
        reverse = interleave and (phase + i) % 2 == 1
        for plugin in list(reversed(plugins)) if reverse else plugins:
            timing = run(plugin, seconds)
            if timing is not None:
                runs[plugin].append(timing)


def measure_arms(
    arms: list[str],
    unavailable: list[str],
    schedule: RunSchedule,
    interleave: bool,
    run_one: Callable[[str, float], Timing | None],
) -> dict[str, float]:
    """Time every arm, print its line, and return the medians of those with a timing."""
    runs: dict[str, list[Timing]] = {arm: [] for arm in arms}
    available = [arm for arm in arms if arm not in unavailable]
    _measure_rounds(available, schedule.initial, interleave, 0, runs, run_one)
    noisy = [arm for arm in available if _needs_escalation(schedule, runs[arm])]
    if noisy:
        print(
            f"  spread over {schedule.spread_pct:g}% for {', '.join(noisy)}; "
            f"adding {_windows_desc(schedule.escalate)}"
        )
        _measure_rounds(noisy, schedule.escalate, interleave, len(schedule.initial), runs, run_one)
    for arm in arms:
        if arm in unavailable:
            print(f"  {arm:10s}  {_UNAVAILABLE_TAG}")
        elif runs[arm]:
            escalated = "  [escalated]" if len(runs[arm]) > len(schedule.initial) else ""
            print(f"  {arm:10s}  {_fmt_stats(runs[arm])}  ({_window_desc(runs[arm])}){escalated}")
        else:
            print(f"  {arm:10s}  unavailable / failed")
    print()
    return {arm: statistics.median(x.fps for x in v) for arm, v in runs.items() if v}


def bench_filter(fname: str, ns: argparse.Namespace, schedule: RunSchedule) -> dict[str, float]:
    """Benchmark one filter; the median fps of every arm that produced a timing."""
    spec = FILTERS[fname]
    plan = _prepare_filter(fname, ns)
    print(
        f"{spec.title} benchmark | runs: {_schedule_desc(schedule)} | "
        f"clip: {plan.clip_desc}{plan.format_desc}"
    )
    print(f"args: {args_desc(spec, ns)}")
    if _BENCH_VERBOSE:
        # Naming each arm's input path guards against the harness itself being
        # the measurement: an arm not in gpu_plugins is handed GPUDownload(clip_gpu),
        # so it pays a per-frame D2H the in-place arms do not -- unless
        # --adaptive-cache gave it a RAM cache instead, with no transfer at all.
        in_place = sorted(p for p in plan.plugins if p in spec.gpu_plugins)
        others = sorted(p for p in plan.plugins if p not in spec.gpu_plugins)
        if ns.adaptive_cache:
            print(
                "input: "
                + (f"in-place {', '.join(in_place)}" if in_place else "in-place none")
                + " | RAM cache "
                + (", ".join(others) if others else "none")
            )
        else:
            print(
                "input: "
                + (f"in-place {', '.join(in_place)}" if in_place else "in-place none")
                + " | GPUDownload "
                + (", ".join(others) if others else "none")
            )
        print(
            f"{_cache_desc(spec, ns, plan.synth, plan.cache_frames)}{_mode_desc(ns)} | "
            f"timeout: {ns.timeout:g}s"
        )
    print()

    def run_one(plugin: str, seconds: float) -> Timing | None:
        return _run_plan_once(spec, ns, plan, plugin, seconds)

    fps = measure_arms(plan.plugins, plan.unavailable, schedule, ns.interleave, run_one)
    valid = sorted(fps.items(), key=lambda x: x[1], reverse=True)
    if len(valid) > 1:
        # The grading question is vsfeel against the fastest reference, so the
        # ratio lives on vsfeel's own line, direction named (1.530x ahead reads
        # the same way as 0.920x behind). Without vsfeel in the run there is
        # nothing to grade: fall back to ratios against the fastest.
        if "vsfeel" in dict(valid):
            ref, rfps = next((p, f) for p, f in valid if p != "vsfeel")
            targets = {"vsfeel": (rfps, ref)}
        else:
            fastest, best = valid[0]
            targets = {p: (best, fastest) for p, _ in valid if p != fastest}
        for rank, (plugin, speed) in enumerate(valid, 1):
            ratio = ""
            if plugin in targets:
                base, base_name = targets[plugin]
                ratio = f"  ({speed / base:.3f}x vs {base_name})"
            print(f"  {rank}. {plugin:10s} {speed:9.2f} fps{ratio}")
        print()
    return dict(valid)


def add_results(ns: argparse.Namespace, results: dict[str, Any]) -> dict[str, Any]:
    """Add ``results`` to the file --json names, if any, and return what it holds then.

    One file per system, which both benchmark tools write to: {"gpu", "driver", "cpu",
    "threads": [used, all], "copy": fps, "fps": {row: {format: [vsfeel, reference]}}}. tools/benchmark_page.py
    makes the docs' page from it.
    """
    path = Path(ns.json) if ns.json else None
    data = json.loads(path.read_text()) if path and path.exists() else {"fps": {}}
    for row, columns in results.pop("fps", {}).items():
        for fmt, pair in columns.items():
            old = data["fps"].get(row, {}).get(fmt, [1, 0])  # a reference may lack the format
            if all(now or not before for before, now in zip(old, pair)):  # else a run failed
                data["fps"].setdefault(row, {})[fmt] = pair
    data.update(results)
    if path and "gpu" not in data:
        probe = "import vapoursynth as vs; print(vs.core.vulkan_device_info['name'])"
        gpu = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
        cpu = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
        model = re.search(r"model name\s*: (.*)", cpu)
        data["gpu"] = gpu.stdout.strip()
        data["driver"] = ns.driver
        name = model[1] if model else platform.processor()
        name = re.sub(r"\((R|TM)\)| CPU| @.*| \d+-Core.*| w/ .*", "", name)
        data["cpu"] = name.strip()
        data["threads"] = [ns.threads, os.cpu_count()]  # rented machines often give only a part
    if path:
        # one line per row
        text = json.dumps(data, indent=1)
        text = re.sub(r"\[\s+([\d.]+),\s+([\d.]+)\s+\]", r"[\1, \2]", text)
        path.write_text(text + "\n")
    return data


def cpu_name(data: dict[str, Any]) -> str:
    return "{cpu} ({threads[0]} of {threads[1]} threads)".format(**data)


def system_note(data: dict[str, Any]) -> str:
    """What the results in ``data`` were measured on, for the line below a table."""
    if "gpu" not in data:
        return ""
    return f" Measured on {data['gpu']}, driver {data['driver']}, {cpu_name(data)}."


def readme_name(name: str, call: str, defaults: str = "") -> str:
    """``name`` with the call behind it as hover text, without ``defaults``.

    A name of vsfeel's own also links to its page.
    """
    call = re.sub(r"\(core\.std\.Trim.*\)\)", "ref", call)  # Repair's second clip
    call = re.sub(r"\[(\w+)\]", r"\1", call)  # one value for all planes
    first, *rest = re.split(r", (?=\w+=)", call.removesuffix(")"))
    shown = [arg for arg in rest if arg not in defaults.split(", ")]
    call = html.escape(f"{', '.join([first, *shown])})")  # a quote ends the hover text in the docs
    if match := re.match(r"(core\.)?vsfeel\.(\w+)", call):
        group = "filters" if match[1] else "functions"
        return f'[{name}]({DOCS_URL}{group}/{match[2].lower()}/ "{call}")'
    return f'<span title="{call}">{name}</span>'


def print_readme_table(
    head: str, names: dict[str, list[str]], fps: dict[str, dict[str, list[float]]], note: str
) -> None:
    """Print one of the README's tables: a (vsfeel, reference) fps pair per row and format."""
    rows = [row for row in names if row in fps]
    columns = [fmt for fmt in FORMAT_TYPES if any(fmt in fps[row] for row in rows)]
    printed = []
    for fmt in columns:
        cells = []
        for row in rows:
            feel, ref = fps[row].get(fmt, (0, 0))
            # 0 = the reference doesn't take this format
            ratio = f"({feel / ref:.2f}x)" if ref else ""
            cells.append((*(f"{x:.0f}" if x else "---" for x in (feel, ref)), ratio))
        a, b, c = (max(map(len, part)) for part in zip(*cells))
        printed.append([f"`{x:>{a}} / {y:<{b}} {z:>{c}}`" for x, y, z in cells])
    print(head + "".join(f" {fmt} |" for fmt in columns))
    print("|---|---|" + "---:|" * len(columns))
    for row, cells in zip(rows, zip(*printed)):
        print("| " + " | ".join([*names[row], *cells]) + " |")
    print(f"\n{note}")


def _readme_ns(ns: argparse.Namespace, fname: str) -> None:
    """Set ``ns`` up for a row of the README's filter table."""
    ns.plugins = ["vsfeel", README_ROWS[fname]]
    ns.requests = README_REQUESTS[fname]
    if fname in README_ARGS:
        setattr(ns, f"{fname}_args", README_ARGS[fname])


def print_filter_table(ns: argparse.Namespace, fps: dict[str, Any], note: str) -> None:
    """Print the README's filter table from the results in ``fps``."""
    names = {}
    for fname, reference in README_ROWS.items():
        spec, defaults = FILTERS[fname], README_DEFAULTS.get(fname, "")
        _readme_ns(ns, fname)
        _apply_filter_args(ns, fname, spec)
        calls = spec.build(ns, "clip", spec)
        # * = runs on the CPU
        shown = f"{reference}*" if reference in ON_CPU else reference
        names[spec.title] = [
            readme_name(name, calls[plugin], defaults)
            for name, plugin in ((spec.title, "vsfeel"), (shown, reference))
        ]
    print_readme_table("| Filter | Reference |", names, fps, note)


def bench_readme(ns: argparse.Namespace, schedule: RunSchedule) -> None:
    """Run README_ROWS, or the one --filter names, in every format or the one --format
    names, and print the table of these and of the results --json already has."""
    ns.adaptive_cache = True  # no arm pays a transfer, zsmooth on the CPU included
    ns.cache_frames = README_CACHE_FRAMES
    fps: dict[str, dict[str, list[float]]] = {}
    for ns.format in [ns.format] if ns.format else list(FORMAT_TYPES):
        for fname in README_ROWS if ns.filter == "all" else [ns.filter]:
            _readme_ns(ns, fname)
            got = bench_filter(fname, ns, schedule)
            pair = [round(got.get(plugin, 0.0), 1) for plugin in ns.plugins]
            fps.setdefault(FILTERS[fname].title, {})[ns.format] = pair
    data = add_results(ns, {"fps": fps})
    print_filter_table(ns, data["fps"], f"<sub>{README_NOTE}{system_note(data)}</sub>")
    kept = data["fps"]
    failed = [f"{r} ({f})" for r in fps for f in fps[r] if kept.get(r, {}).get(f) != fps[r][f]]
    if failed:
        sys.exit(f"a filter failed in: {', '.join(failed)}")


# ---------------------------------------------------------------------------
# A/B mode: same-session comparison of two builds or two env configs
# ---------------------------------------------------------------------------


@dataclass
class AbArm:
    """One side of an A/B: a display name, an optional .so, env overrides.

    ``env`` maps names to values; a None value unsets the variable (the
    scratch scripts toggled knobs with export/unset, and presence alone can
    gate a code path, so empty-string is not the same as unset).
    """

    name: str
    so: Path | None
    env: list[tuple[str, str | None]]


_ENV_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _ab_active(ns: argparse.Namespace) -> bool:
    """Whether any --ab-* flag turns the run into an A/B comparison."""
    return (
        ns.ab_so is not None
        or bool(ns.ab_a_env or ns.ab_b_env)
        or ns.ab_names is not None
        or ns.ab_rounds is not None
        or ns.ab_order is not None
    )


def _ab_rounds(ns: argparse.Namespace) -> int:
    rounds = 2 if ns.ab_rounds is None else ns.ab_rounds
    if rounds < 1:
        sys.exit(f"--ab-rounds must be >= 1, got {ns.ab_rounds}")
    return rounds


def _ab_names(ns: argparse.Namespace) -> tuple[str, str]:
    if ns.ab_names is None:
        return ("a", "b")
    parts = [p.strip() for p in ns.ab_names.split(",")]
    if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
        sys.exit("--ab-names takes two distinct non-empty names: --ab-names new,old")
    return (parts[0], parts[1])


def _parse_ab_env(spec: str, flag: str) -> list[tuple[str, str | None]]:
    """Parse ``--ab-a-env``/``--ab-b-env``: ``NAME=value`` sets, ``-NAME`` unsets.

    Commas separate items, so a value that contains one must be quoted
    (``NAME="a,b"``); the quotes are removed here.
    """
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for ch in spec:
        if quote is not None:
            if ch == quote:
                quote = None
            else:
                current.append(ch)
        elif ch in "\"'":
            quote = ch
        elif ch == ",":
            items.append("".join(current))
            current = []
        else:
            current.append(ch)
    if quote is not None:
        sys.exit(f"{flag}: unterminated quote in {spec!r}")
    items.append("".join(current))

    parsed: list[tuple[str, str | None]] = []
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        if item.startswith("-"):
            name = item[1:].strip()
            value = None
        elif "=" in item:
            name, value = (part.strip() for part in item.split("=", 1))
        else:
            sys.exit(f"{flag}: {item!r} is neither NAME=value nor -NAME")
        if not _ENV_RE.fullmatch(name):
            sys.exit(f"{flag}: invalid variable name {name!r}")
        parsed.append((name, value))
    return parsed


@contextlib.contextmanager
def _ab_env(items: list[tuple[str, str | None]]):
    """Apply an arm's env overrides, restoring the previous environment after."""
    missing = object()
    saved = {name: os.environ.get(name, missing) for name, _ in items}
    try:
        for name, value in items:
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, old in saved.items():
            if old is missing:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


def _ab_round_order(round_idx: int, order: str) -> list[int]:
    """Arm indices in measurement order for one (1-based) round.

    Straight alternation starts arm A first on odd rounds; ABBA measures
    A B B A every round, so a linear clock/thermal drift within the round
    hits both arms equally.
    """
    if order == "abba":
        return [0, 1, 1, 0]
    return [0, 1] if round_idx % 2 == 1 else [1, 0]


def _vspipe_plugin_path() -> Path | None:
    """The vsfeel library the configured vspipe actually loads.

    A/B installs the arm .so files into the benchmark interpreter's plugin
    directory; a VSPIPE pointing at another VapourSynth would load its own copy
    and both arms would time the same binary.
    """
    script = (
        "import vapoursynth as vs\n"
        "core = vs.core\n"
        "print('PLUGIN_PATH', [p.plugin_path for p in core.plugins() "
        "if p.namespace == 'vsfeel'])\n"
        "core.std.BlankClip(width=8, height=8, format=vs.GRAY8, length=1).set_output()\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe_plugin.vpy"
        path.write_text(script)
        try:
            proc = subprocess.run(
                [vspipe_binary(), "--info", str(path), "-"],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("PLUGIN_PATH "):
            try:
                paths = ast.literal_eval(line[len("PLUGIN_PATH ") :])
            except (ValueError, SyntaxError):
                return None
            if paths:
                return Path(paths[0]).resolve()
    return None


def _install_ab_so(src: Path, dst: Path) -> None:
    """Copy an arm's .so over the installed plugin, verifying the copy by sha.

    A half-copied binary must abort the run, never benchmark the wrong build.
    Windows keeps the loaded image section open for a short while after vspipe
    exits, so a plain copy right after a run can fail with a bare permission
    error; retry briefly before giving up.
    """
    last: OSError | None = None
    for _ in range(30):
        try:
            shutil.copyfile(src, dst)
            break
        except PermissionError as exc:
            last = exc
            time.sleep(0.1)
    else:
        raise last  # type: ignore[misc]
    if _sha256(src) != _sha256(dst):
        sys.exit(f"ab: copy of {src} to {dst} failed verification (sha mismatch)")


def bench_filter_ab(fname: str, ns: argparse.Namespace, schedule: RunSchedule) -> bool:
    """Interleaved A/B of two builds and/or two env configs (replaces ab_*.sh).

    Each round measures arm A then arm B (or the reverse / ABBA), swapping the
    installed .so and applying the arm's env overrides around every cell, and
    the original .so is restored afterwards even on failure. All filter flags
    compose: the cells run the same _run_plan_once path as a normal benchmark.
    Each cell adapts on its own samples, so one arm escalating and the other
    not only changes how many samples back each median.
    """
    spec = FILTERS[fname]
    rounds = _ab_rounds(ns)
    order = ns.ab_order or "alternate"
    names = _ab_names(ns)
    arms = [
        AbArm(names[0], None, _parse_ab_env(ns.ab_a_env or "", "--ab-a-env")),
        AbArm(names[1], None, _parse_ab_env(ns.ab_b_env or "", "--ab-b-env")),
    ]
    install: Path | None = None
    if ns.ab_so is not None:
        arm_sos = [Path(p).expanduser().resolve() for p in ns.ab_so]
        for p in arm_sos:
            if not p.is_file():
                sys.exit(f"--ab-so not found: {p}")
        install = ns.vsfeel_so or _default_plugin_so()
        if install is None or not install.exists():
            sys.exit(f"--ab-so: installed plugin not found: {install}")
        arms[0].so, arms[1].so = arm_sos
        loaded = _vspipe_plugin_path()
        if loaded is None:
            sys.exit(
                "ab: could not determine which plugin vspipe loads; point "
                "VSPIPE at the same VapourSynth install as the benchmark"
            )
        if loaded != install.resolve():
            sys.exit(
                f"ab: vspipe loads {loaded}, but the arms are installed into "
                f"{install}; point VSPIPE at the same VapourSynth install "
                "(or set VSFEEL_PLUGIN_DIR)"
            )

    # Swapping .so files only changes vsfeel: default to it unless the caller
    # names plugins explicitly (a reference would measure the same binary in
    # both arms, i.e. pure noise at double the cost).
    plan = _prepare_filter(fname, ns, requested=ns.plugins or ["vsfeel"])
    print(
        f"{spec.title} A/B | runs: {_schedule_desc(schedule)} | "
        f"clip: {plan.clip_desc}{plan.format_desc}"
    )
    print(f"args: {args_desc(spec, ns)}")
    print(
        f"{_cache_desc(spec, ns, plan.synth, plan.cache_frames)}{_mode_desc(ns)} | "
        f"rounds: {rounds} | order: {order} | "
        f"timeout: {ns.timeout:g}s"
    )
    for arm in arms:
        detail = []
        if arm.so is not None:
            detail.append(f"so={arm.so} (sha {_sha256(arm.so)[:12]})")
        if arm.env:
            detail.append(
                "env=" + ",".join(f"-{n}" if v is None else f"{n}={v}" for n, v in arm.env)
            )
        else:
            detail.append("env=(inherited)")
        print(f"  arm {arm.name}: " + ", ".join(detail))
    print()

    samples: dict[str, dict[str, list[Timing]]] = {
        arm.name: {p: [] for p in plan.plugins} for arm in arms
    }

    def run_one(plugin: str, seconds: float) -> Timing | None:
        return _run_plan_once(spec, ns, plan, plugin, seconds)

    original = install.read_bytes() if install is not None else None
    installed: Path | None = None
    try:
        for r in range(1, rounds + 1):
            for idx in _ab_round_order(r, order):
                arm = arms[idx]
                # install is set whenever any arm has an .so (else --ab-so was
                # absent and both arms are env-only).
                if arm.so is not None and install is not None and arm.so != installed:
                    _install_ab_so(arm.so, install)
                    installed = arm.so
                with _ab_env(arm.env):
                    for plugin in plan.plugins:
                        if plugin in plan.unavailable:
                            continue
                        cell: list[Timing] = []
                        cell_runs = {plugin: cell}
                        _measure_rounds([plugin], schedule.initial, False, 0, cell_runs, run_one)
                        escalated = _needs_escalation(schedule, cell)
                        if escalated:
                            _measure_rounds(
                                [plugin],
                                schedule.escalate,
                                False,
                                len(schedule.initial),
                                cell_runs,
                                run_one,
                            )
                        samples[arm.name][plugin].extend(cell)
                        tag = f"[ab r={r}/{rounds} {arm.name}]"
                        note = "  [escalated]" if escalated else ""
                        if cell:
                            print(f"  {tag} {plugin:10s}  {_fmt_stats(cell)}{note}")
                        else:
                            print(f"  {tag} {plugin:10s}  unavailable / failed")
    finally:
        if install is not None and original is not None:
            last: OSError | None = None
            for _ in range(30):
                try:
                    install.write_bytes(original)
                    break
                except PermissionError as exc:
                    last = exc
                    time.sleep(0.1)
            else:
                raise last  # type: ignore[misc]
            want = hashlib.sha256(original).hexdigest()
            if _sha256(install) != want:
                sys.exit(f"ab: failed to restore {install}; reinstall the plugin")
            print(f"\nab: restored {install} (sha {want[:12]})")
    print()

    a, b = arms[0].name, arms[1].name
    complete = True
    for plugin in plan.plugins:
        va, vb = samples[a][plugin], samples[b][plugin]
        for arm_name, v in ((a, va), (b, vb)):
            if plugin in plan.unavailable:
                print(f"  {plugin:10s} {arm_name:10s}  {_UNAVAILABLE_TAG}")
            elif v:
                print(f"  {plugin:10s} {arm_name:10s}  {_fmt_stats(v)}")
            else:
                print(f"  {plugin:10s} {arm_name:10s}  unavailable / failed")
        if plugin in plan.unavailable:
            complete = False
        elif not (va and vb):
            complete = False
        if va and vb:
            ma = statistics.median(x.fps for x in va)
            mb = statistics.median(x.fps for x in vb)
            print(
                f"  ab: {a} {ma:9.2f} fps vs {b} {mb:9.2f} fps "
                f"-> {b}/{a} {mb / ma:.3f}x ({(mb / ma - 1) * 100:+.2f}%)\n"
            )
    return complete and bool(plan.plugins)


# ---------------------------------------------------------------------------
# Freshness: never benchmark a stale plugin binary
# ---------------------------------------------------------------------------


def _plugin_library_name() -> str:
    """The plugin filename CMake produces on this platform."""
    if sys.platform == "darwin":
        return "libvsfeel.dylib"
    if sys.platform == "win32":
        return "vsfeel.dll"
    return "libvsfeel.so"


def _default_plugin_so() -> Path | None:
    """Installed plugin library path, discovered without importing the core."""
    spec = importlib.util.find_spec("vapoursynth")
    if spec is None or not spec.submodule_search_locations:
        return None
    pkg = Path(next(iter(spec.submodule_search_locations)))
    return pkg / "plugins" / "vsfeel" / _plugin_library_name()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_fresh(install_so: Path | None, build_so: Path | None) -> None:
    """Assert the installed .so is the current build, newer than every source.

    Encodes rule 01: a source edit after the build, or a build that was never
    copied into the plugin directory, must stop the run rather than silently
    benchmark the previous binary.
    """
    if install_so is None or not install_so.exists():
        sys.exit(f"--check-fresh: installed plugin not found: {install_so}")
    build = build_so or (REPO_ROOT / "build" / install_so.name)
    if not build.exists():
        sys.exit(f"--check-fresh: built plugin not found: {build} (build first)")
    if _sha256(build) != _sha256(install_so):
        sys.exit(
            f"--check-fresh: {install_so} differs from {build}; "
            "copy the built .so into the plugin directory"
        )
    # Every CMake input, not only the host sources: the embedded weights, the
    # SPIR-V header generator and the config template all change the binary.
    inputs = [REPO_ROOT / "CMakeLists.txt", *(REPO_ROOT / "src").rglob("*")]
    stale = [p for p in sorted(inputs) if p.is_file() and p.stat().st_mtime > build.stat().st_mtime]
    if stale:
        names = ", ".join(str(p.relative_to(REPO_ROOT)) for p in stale[:5])
        sys.exit(f"--check-fresh: sources newer than {build}: {names} (rebuild)")
    print(f"freshness: {install_so} matches {build}, newer than all sources")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_json_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        metavar="FILE",
        help="add the results of the README's rows to this file, and print the table of all "
        "it has. docs/benchmarks/ has one file per system",
    )
    parser.add_argument("--driver", default="", help="the GPU's driver, for the --json file")


def parse_args() -> argparse.Namespace:
    cache_mb = default_cache_mb()
    parser = argparse.ArgumentParser(
        description="Benchmark vsfeel filters against the reference implementations."
    )
    parser.add_argument(
        "plugins", nargs="*", help="plugins to run (default: every plugin providing the filter)"
    )
    parser.add_argument(
        "-f",
        "--filter",
        choices=[*FILTERS, "all"],
        default="all",
        help="filter to benchmark (default: all)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="pin the window each run's output loop is timed for: vspipe is "
        "stopped once its progress reports span it, and fps is the frames "
        "counted over it. Passing this or --repeat pins the classic fixed "
        "schedule on every plugin instead of the adaptive default, which runs "
        f"{ADAPTIVE_SECONDS:g}s windows (pinned default: {DEFAULT_SECONDS:g}s)",
    )
    parser.add_argument(
        "--clip",
        default=DEFAULT_CLIP,
        help="input clip path (default: clip.mkv at the repo root, which is "
        "untracked; --synthetic is used when it is absent)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="use a synthetic 1920x1080 BlankClip instead of --clip "
        "(decoder-independent, measures pure filter throughput)",
    )
    parser.add_argument(
        "--format",
        choices=tuple(FORMAT_TYPES),
        default=None,
        help="benchmark the u16, f16 or f32 input path: with --synthetic "
        "this swaps the BlankClip format, otherwise it overrides the "
        "cached-frame conversion and sample type "
        "(default: each filter's configured format)",
    )
    parser.add_argument(
        "--cache",
        dest="cached",
        action="store_true",
        default=True,
        help="default mode: decode the first --cache-frames frames of the real clip "
        "into RAM before vspipe starts timing (removes the BestSource bottleneck "
        "while keeping real content; frames loop for as long as the run needs)",
    )
    parser.add_argument(
        "--no-cache",
        dest="cached",
        action="store_false",
        help="decode live during timing instead (measures the full chain, "
        "bottlenecked by BestSource at ~630 fps)",
    )
    parser.add_argument(
        "--cache-frames",
        type=int,
        default=1000,
        help="number of leading frames to preload with --cache (default: 1000)",
    )
    parser.add_argument(
        "--cpu-cache",
        dest="gpu_cache",
        action="store_false",
        default=True,
        help="keep the cached frames in RAM instead of uploading them to the "
        "device: a GPU filter then pays the GPUUpload a CPU-fed chain would "
        "charge it, and a CPU filter skips the std.GPUDownload. Measures the "
        "chain that used to be the default",
    )
    parser.add_argument(
        "--adaptive-cache",
        action="store_true",
        default=False,
        help="give each arm its native cache instead of one per run: GPU "
        "filters get preloaded device frames like the default path while CPU "
        "filters read preloaded RAM frames like --cpu-cache, so neither arm "
        "pays a transfer its own chain would not include (conflicts with "
        "--cpu-cache)",
    )
    parser.add_argument(
        "--gpu-cache-mb",
        type=int,
        default=cache_mb,
        help="cache byte budget: VRAM for the device-resident cached frames, "
        "RAM with --cpu-cache; the cached span is capped to what fits "
        f"(default: a quarter of the card's VRAM, {cache_mb} MiB)",
    )
    parser.add_argument(
        "--vs-cache-mb",
        type=int,
        default=DEFAULT_HOST_CACHE_MB,
        help="core.max_cache_size for the timed script, in MB (default: three "
        f"quarters of RAM, capped at 48 GiB; {DEFAULT_HOST_CACHE_MB} here). "
        "This is the host pool; it also throttles the core's staging admission, "
        "so it moves GPU-filter fps even though it does not bound VRAM",
    )
    parser.add_argument(
        "--gpu-limit-mb",
        type=int,
        default=None,
        help="core.max_vram_cache_size for the timed script, in MB (>= 1; "
        "default: the core's own choice). This is the limit GPU-resident "
        "frames are cached against, and every filter's VRAM plan is derived from it",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="grade the filter at N times the source resolution (2 = 1080p -> "
        "4K, 1.5 = 1620p): the Point upscale is folded into the cached frames, so the "
        "timed region is the filter's own work at that size. Filter parameters "
        "are not scaled, so pass e.g. sigma=N*sigma to keep the same blur. "
        "The EEDI3 arms upscale luma and mask, with eedi3aa's own 2x "
        "supersample stacked on top",
    )
    parser.add_argument(
        "--download",
        dest="no_download",
        action="store_false",
        default=True,
        help="write vspipe's output to /dev/null instead of its -- no-output "
        "target, so a GPU resident output is downloaded and that transfer is "
        "timed as part of the chain (the default leaves it resident). Pair "
        "with --cpu-cache to measure the old default path",
    )
    parser.add_argument(
        "--repeat",
        "--repeats",
        dest="repeat",
        type=int,
        default=None,
        help="pin the timed runs per plugin (the median is reported with "
        "min/max/spread, and the plugin order alternates). Passing this or "
        "--seconds pins the classic fixed schedule on every plugin instead of "
        f"the adaptive default (pinned default: {DEFAULT_REPEAT}, adaptive "
        f"default: {ADAPTIVE_REPEATS})",
    )
    parser.add_argument(
        "--spread",
        type=float,
        default=ADAPTIVE_SPREAD_PCT,
        metavar="PCT",
        help="adaptive default only: give a plugin the long runs when its "
        f"short runs' spread exceeds this percent of their median "
        f"(default: {ADAPTIVE_SPREAD_PCT:g})",
    )
    parser.add_argument(
        "--no-interleave",
        dest="interleave",
        action="store_false",
        help="do not alternate the plugin order between repeats (interleaving is on by default)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"kill a vspipe run after this many seconds (default: {DEFAULT_TIMEOUT:g})",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        metavar="N",
        help="frame threads for every run; 0 picks an even count at or below "
        "the CPU limit (affinity and cgroup quota)",
    )
    parser.add_argument(
        "--ab-so",
        nargs=2,
        metavar=("A", "B"),
        type=Path,
        default=None,
        help="A/B the two plugin binaries: install A then B into the plugin "
        "directory between runs (each copy verified by sha, the original "
        "restored afterwards), interleaving the arms",
    )
    parser.add_argument(
        "--ab-a-env",
        default=None,
        metavar="SPEC",
        help="comma-separated env overrides for arm A (NAME=value sets, "
        '-NAME unsets; quote a value containing commas, e.g. NAME="a,b"; '
        "empty/missing means inherit)",
    )
    parser.add_argument(
        "--ab-b-env",
        default=None,
        metavar="SPEC",
        help="comma-separated env overrides for arm B (same syntax as --ab-a-env)",
    )
    parser.add_argument(
        "--ab-names",
        default=None,
        metavar="A,B",
        help="display names for the two arms (default: a,b)",
    )
    parser.add_argument(
        "--ab-rounds",
        type=int,
        default=None,
        help="outer A/B rounds; each round measures every arm through the run "
        "schedule (default: 2)",
    )
    parser.add_argument(
        "--ab-order",
        choices=("alternate", "abba"),
        default=None,
        help="arm order: alternate the first arm each round, or ABBA every "
        "round so a linear drift hits both arms equally (default: alternate)",
    )
    parser.add_argument(
        "--aa-cache-mb",
        type=int,
        default=cache_mb,
        help="byte budget for the EEDI3 AA Python cache, in MiB "
        f"(default: a quarter of the card's VRAM, {cache_mb} MiB); "
        "this budget is in addition "
        "to VapourSynth's own frame cache; 0 disables the cap",
    )
    parser.add_argument(
        "--check-fresh",
        action="store_true",
        help="refuse to run unless the installed .so matches the "
        "build and is newer than every source",
    )
    parser.add_argument(
        "--readme",
        action="store_true",
        help="run the rows of the README's filter table, or the one --filter "
        "names, vsfeel against one reference each, in every format or the one "
        "--format names, and print the table. Sets --cache-frames and the "
        "number of requests itself",
    )
    add_json_args(parser)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print the generated scripts' regime line "
        "(`[bench] vram budget=... limit=... host_cache=...`); quote it with "
        "any ratio, since the regime moves a filter by tens of percent on a "
        "small card (default: only warnings are forwarded)",
    )
    parser.add_argument(
        "--vsfeel-so",
        type=Path,
        default=None,
        help="path to the installed libvsfeel.so (default: discovered)",
    )
    parser.add_argument(
        "--build-so",
        type=Path,
        default=None,
        help="path to build/libvsfeel.so (default: build/<installed name>)",
    )

    # One key=value string per filter (eedi3/eedi3h/eedi3aa share a surface but
    # keep their own flag: each run applies only its own filter's string).
    for fname, spec in FILTERS.items():
        defaults = ", ".join(f"{a.key}={_render_arg(a, a.default)}" for a in spec.args)
        parser.add_argument(
            f"--{fname}-args",
            dest=f"{fname}_args",
            default=None,
            metavar="K=V,...",
            help=f"{spec.title} params as key=value,... (keys: "
            f"{', '.join(a.key for a in spec.args)}; defaults: {defaults})",
        )

    return parser.parse_args()


def main() -> None:
    global _BENCH_VERBOSE
    ns = parse_args()
    _BENCH_VERBOSE = bool(ns.verbose)
    if ns.threads < 0:
        sys.exit(f"--threads must be >= 0, got {ns.threads}")
    cpu_limit = _effective_cpu_limit()
    if ns.threads == 0:
        ns.threads = _even_threads(cpu_limit)
    if _BENCH_VERBOSE:
        print(f"threads: {ns.threads} (CPU limit {cpu_limit:g})")
    # The default clip is the dev box's file; on any other machine fall back
    # to a synthetic BlankClip instead of failing on a missing path. An
    # explicit --clip still has to exist.
    if ns.clip == DEFAULT_CLIP and not Path(ns.clip).exists() and not ns.synthetic:
        if ns.json:
            sys.exit(NO_CLIP)
        print(
            f"note: default clip {DEFAULT_CLIP!r} not found; using --synthetic BlankClip instead",
            file=sys.stderr,
        )
        ns.synthetic = True
    ns.clip = str(Path(ns.clip).expanduser().resolve())
    if not ns.synthetic and not Path(ns.clip).is_file():
        sys.exit(f"--clip not found: {ns.clip}")
    # The float guards reject non-finite values outright: a NaN slips through
    # every ``<=`` comparison (silently benchmarking 1x under --scale nan), and
    # an inf only fails later, as a window that can never fill.
    if ns.adaptive_cache and not ns.gpu_cache:
        sys.exit("--adaptive-cache conflicts with --cpu-cache: adaptive already picks per-arm")
    if ns.repeat is not None and ns.repeat < 1:
        sys.exit(f"--repeat must be >= 1, got {ns.repeat}")
    if ns.seconds is not None and (not math.isfinite(ns.seconds) or ns.seconds <= 0):
        sys.exit(f"--seconds must be finite and > 0, got {ns.seconds:g}")
    if not math.isfinite(ns.spread) or ns.spread < 0:
        sys.exit(f"--spread must be finite and >= 0, got {ns.spread:g}")
    schedule = _make_schedule(ns)
    if not math.isfinite(ns.timeout) or ns.timeout <= schedule.longest:
        sys.exit(
            f"--timeout ({ns.timeout:g}) must be finite and exceed "
            f"the longest run window ({schedule.longest:g}), or a run cannot "
            "fill it"
        )
    if not schedule.adaptive and schedule.initial[0] < 2:
        print(
            f"warning: --seconds {schedule.initial[0]:g} is short enough that the clock "
            f"ramp and run-to-run swing dominate the fps; the adaptive default uses "
            f"{ADAPTIVE_SECONDS:g}s.",
            file=sys.stderr,
        )
    if not ns.aa_cache_mb >= 0:
        sys.exit(f"--aa-cache-mb must be >= 0, got {ns.aa_cache_mb}")
    if not ns.cache_frames >= 0:
        sys.exit(f"--cache-frames must be >= 0, got {ns.cache_frames}")
    if not ns.gpu_cache_mb >= 1:
        sys.exit(f"--gpu-cache-mb must be >= 1, got {ns.gpu_cache_mb}")
    if not ns.vs_cache_mb >= 0:
        sys.exit(f"--vs-cache-mb must be >= 0, got {ns.vs_cache_mb}")
    if ns.gpu_limit_mb is not None and not ns.gpu_limit_mb >= 1:
        sys.exit(f"--gpu-limit-mb must be >= 1, got {ns.gpu_limit_mb}")
    if not math.isfinite(ns.scale) or ns.scale < 1:
        sys.exit(f"--scale must be finite and >= 1, got {ns.scale:g}")
    if ns.check_fresh:
        check_fresh(ns.vsfeel_so or _default_plugin_so(), ns.build_so)
    ab = _ab_active(ns)
    if ns.readme:
        if ab or ns.plugins or ns.filter not in ("all", *README_ROWS):
            sys.exit("--readme picks its own filters and plugins")
        bench_readme(ns, schedule)
        return
    filters = list(FILTERS) if ns.filter == "all" else [ns.filter]
    for fname in FILTERS:
        if getattr(ns, f"{fname}_args", None) and fname not in filters:
            sys.exit(f"--{fname}-args given but --filter {ns.filter} does not run {fname}")
    failed = []
    for fname in filters:
        ok = bench_filter_ab(fname, ns, schedule) if ab else bench_filter(fname, ns, schedule)
        if not ok:
            failed.append(FILTERS[fname].title)
    if failed:
        sys.exit(f"no arm produced a timing for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
