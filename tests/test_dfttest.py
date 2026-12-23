"""Unit tests for core.vsfeel.DFTTest.

The committed tests/bigbuckbunny_360p_grain.mp4 clip (real 360p content with
baked-in grain) is used as the input. The vsfeel implementation is a Vulkan port of the vszipcu
dfttest (dfttest.zig + dfttest.cu) and the vs-dfttest2 hiprtc backend
(dft_kernels.hpp + kernel.hpp); the expected behaviour is numerically
identical to the references (the FFTW codelets, window tables, zero-mean
gain and the frequency-domain filter are ported exactly; only float32
rounding order may differ by an ulp between the backends).

Tolerance policy (measured): float32 reference comparisons sit at a few ulp
(~1e-8) and use REF_TOL = 1e-6, except hard-threshold ftype=1 configs where
a pixel within an ulp of sigma can flip to/from zero — those keep a looser
bound. u16 output is compared as whole output codes (<= 1 LSB). There is no
f16 reference (vszipcl's DFTTest accepts u16/f32 only), so the half path is
graded against the f32 path on the losslessly widened clip within the half
ulp its store rounding adds (F16_TOL below). Self-consistency checks remain
exact at every depth.

Run from the repository root:  tools/test.sh tests/test_dfttest.py -q
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    WIDTH,
    HEIGHT,
    CLIP_FRAMES,
    CLIP_PATH,
    COMPARE_PRELUDE,
    assert_all_frames_finite,
    assert_changes_on_clip,
    assert_preserves_frame_props,
    assert_temporal_order_consistent,
    check_all_frames_finite,
    compare_or_skip,
    cpu_node,
    eval_parallel,
    frame_to_ndarray,
    plane as _plane,
    reference_compare,
    reference_or_skip,
    reference_spec,
    source_clip,
)

pytestmark = pytest.mark.usefixtures("clip_grays")


def _run(clip, tbsize=3, **kwargs):
    # DFTTest runs on the R80 GPU API (vnode:gpu in/out), so every test that
    # reads pixels goes through std.GPUDownload first (see conftest.cpu_node).
    return cpu_node(
        vs.core.vsfeel.DFTTest(
            clip,
            tbsize=tbsize,
            **kwargs,
        )
    )


def _ref_compare(fmt, params, frames=(0, 11, 23), planes=None):
    """Worst diff vs vszipcl over ``frames`` (subprocess; skips if absent)."""
    reference_or_skip("vszipcl", "DFTTest")
    spec = reference_spec("vszipcl", "DFTTest", fmt, frames=frames, planes=planes, kwargs=params)
    return reference_compare(spec)["maxdiff"]


# ---------------------------------------------------------------------------
# Determinism / stream count
# ---------------------------------------------------------------------------


def test_dfttest_deterministic_f32(clip_grays):
    """The f32 path has no atomics, so two runs are bit-identical."""
    a = _run(clip_grays)
    b = _run(clip_grays)
    for n in (0, 11, 23):
        assert np.array_equal(frame_to_ndarray(a.get_frame(n)), frame_to_ndarray(b.get_frame(n))), (
            f"nondeterministic output at frame {n}"
        )


def test_dfttest_preserves_frame_props(clip_grays):
    """The temporal cache must republish the source frame's properties."""
    assert_preserves_frame_props(_run, clip_grays, tbsize=3)


def test_dfttest_parallel_load_consistent_f32(clip_grays):
    """Two parallel runs must match the serial path, and each other.

    The request pattern that exposes stale descriptor bindings, fence misuse
    and command-pool reuse violations under load; the f32 path is
    deterministic, so the match is exact.
    """
    a = eval_parallel(_run, clip_grays)
    b = eval_parallel(_run, clip_grays)
    ref = _run(clip_grays)
    for n in range(clip_grays.num_frames):
        r = frame_to_ndarray(ref.get_frame(n))
        assert np.array_equal(a[n], r), f"parallel 1/serial mismatch at frame {n}"
        assert np.array_equal(b[n], r), f"parallel 2/serial mismatch at frame {n}"
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


def test_dfttest_deterministic_u16(clip_gray16):
    a = _run(clip_gray16)
    b = _run(clip_gray16)
    for n in (0, 11, 23):
        fa = _plane(a.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        fb = _plane(b.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        assert np.array_equal(fa, fb), f"nondeterministic output at frame {n}"


def test_dfttest_parallel_load_consistent_u16(clip_gray16):
    """u16 mirror of test_dfttest_parallel_load_consistent."""
    a = eval_parallel(_run, clip_gray16, dtype=np.uint16)
    b = eval_parallel(_run, clip_gray16, dtype=np.uint16)
    ref = _run(clip_gray16)
    for n in range(clip_gray16.num_frames):
        r = _plane(ref.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        assert np.array_equal(a[n], r), f"parallel 1/serial mismatch at frame {n}"
        assert np.array_equal(b[n], r), f"parallel 2/serial mismatch at frame {n}"
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


def test_dfttest_deterministic_f16(clip_grayh):
    """The half path must be bit-identical across runs, like the other depths."""
    a = _run(clip_grayh)
    b = _run(clip_grayh)
    for n in (0, 11, 23):
        fa = _plane(a.get_frame(n), 0, dtype=np.float16)
        fb = _plane(b.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(fa, fb), f"nondeterministic output at frame {n}"


def test_dfttest_parallel_load_consistent_f16(clip_grayh):
    """f16 mirror of test_dfttest_parallel_load_consistent.

    Two parallel runs must match each other and the serial path exactly: a half
    plane is still 2 bytes and the pipeline's descriptor/buffer reuse is what
    the request pattern stresses, not the sample type.
    """
    a = eval_parallel(_run, clip_grayh, dtype=np.float16)
    b = eval_parallel(_run, clip_grayh, dtype=np.float16)
    ref = _run(clip_grayh)
    for n in range(clip_grayh.num_frames):
        r = _plane(ref.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(a[n], r), f"parallel 1/serial mismatch at frame {n}"
        assert np.array_equal(b[n], r), f"parallel 2/serial mismatch at frame {n}"
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


# ---------------------------------------------------------------------------
# Pipelined-reader stress (regression)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("io_format", [None, "u16", "f16"], ids=["f32", "u16", "f16"])
def test_dfttest_vspipe_pipelined_no_hang(io_format):
    """vspipe's pipelined reader plus VapourSynth's prefetch activate frames
    11+ ahead of the in-flight frames, the request pattern that used to stall
    the queue behind an unsignaled slot semaphore. Under the R80 GPU API every
    submission's ordering comes from the core's exec pool and producer pairs,
    so this test times out if that pipelining regresses.

    Runs the real benchmark as a subprocess (synthetic BlankClip, the
    reproducer's workload) so that vspipe's reader, not a Python get_frame
    loop, drives the frame requests. Parametrized over the input depths
    (f32 default, --format u16 and --format f16).
    """
    bench = Path(__file__).resolve().parent.parent / "tools" / "benchmark.py"
    cmd = [
        sys.executable,
        str(bench),
        "--synthetic",
        "--seconds",
        "2",
        "--filter",
        "dfttest",
        "vsfeel",
    ]
    if io_format:
        cmd += ["--format", io_format]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "MANGOHUD": "0"},
        )
    except subprocess.TimeoutExpired:
        pytest.fail("benchmark run hung (queue stall / semaphore deadlock)")
    assert result.returncode == 0, (
        f"bench exited {result.returncode}:\n{result.stdout}\n{result.stderr}"
    )
    fps_line = next(
        (line for line in result.stdout.splitlines() if "vsfeel" in line and "fps" in line), None
    )
    assert fps_line, f"no vsfeel fps line:\n{result.stdout}\n{result.stderr}"


@pytest.mark.parametrize("chained", [3])
def test_dfttest_vspipe_pipelined_chained_no_hang_u16(chained, tmp_path):
    """Chained DFTTest instances streamed through vspipe must not deadlock.

    User-reported bug: chaining DFTTest instances deadlocks at 3+ ("1 or 2
    works but 3 or higher does not"). The pre-R80 frame cache signalled one
    binary semaphore per pad, so an upstream frame processed again while a
    previous processing was still in flight left the second consumer waiting
    on an already-consumed signal; RADV stalls the queue and the run hangs
    with the GPU idle. Under the R80 GPU API the filter holds no cross-frame
    state at all — every frame is padded and filtered in its own submission
    and the core's producer pairs carry the ordering — so this now guards the
    same scenario against a regression in that pipeline, and fails on a hang
    (timeout) or a non-zero exit.

    The probe line inside the chain loop is the reload trigger: wrapper
    libraries (e.g. vsdenoise's check_progressive) sample a frame of each
    intermediate node while the script evaluates, and the streaming pass
    then re-requests those frames while the probe's processing is still
    in flight, so the "processed again while in flight" condition fires at
    frame 0 rather than tens of thousands of frames in.
    """
    script = tmp_path / "chained.py"
    script.write_text(
        textwrap.dedent(f"""\
        import vapoursynth as vs
        core = vs.core
        core.max_cache_size = 1024 * 8
        clip = core.std.BlankClip(format=vs.GRAY16, width=1920, height=1080, length=200)
        for _ in range({chained}):
            clip = core.vsfeel.DFTTest(clip, sigma=7.0, tbsize=1)
            clip.get_frame(0)   # eval-time probe (see docstring)
        clip.set_output()
    """)
    )
    vspipe = shutil.which("vspipe")
    if not vspipe:
        pytest.skip("vspipe not on PATH")
    try:
        result = subprocess.run(
            [vspipe, "-p", str(script), os.devnull],
            capture_output=True,
            text=True,
            timeout=45,
            env={**os.environ, "MANGOHUD": "0"},
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            "chained DFTTest vspipe run hung (timeline slot-semaphore "
            "regression: a consumer waited on a value the pad never "
            "signalled)"
        )
    assert result.returncode == 0, (
        f"vspipe exited {result.returncode}:\n{result.stdout}\n{result.stderr}"
    )


# ---------------------------------------------------------------------------
# Frame-request order and short clips (temporal cache)
# ---------------------------------------------------------------------------


def test_dfttest_frame_request_order_matches_serial():
    """The cached temporal window must not depend on the request order.

    vspipe's scheduler re-requests in-flight frames, so a wrong or stale slot
    read shows up only when the frames arrive out of sequence.
    """
    assert_temporal_order_consistent("DFTTest", {"tbsize": 3}, tol=0.0, timeout=300)


def test_dfttest_frame_request_order_matches_serial_f16():
    """f16 mirror of the request-order oracle, on the half clip."""
    assert_temporal_order_consistent("DFTTest", {"tbsize": 3}, tol=0.0, clip="grayh", timeout=300)


@pytest.mark.parametrize("nframes", [1, 2])
def test_dfttest_short_clip_temporal_window(nframes):
    """A clip shorter than tbsize must still be order-independent."""
    assert_temporal_order_consistent(
        "DFTTest", {"tbsize": 3}, tol=0.0, nframes=nframes, timeout=300
    )


@pytest.mark.parametrize("nframes", [1, 2])
def test_dfttest_short_clip_temporal_window_f16(nframes):
    """f16 mirror of the short-clip temporal-window oracle."""
    assert_temporal_order_consistent(
        "DFTTest", {"tbsize": 3}, tol=0.0, nframes=nframes, clip="grayh", timeout=300
    )


# ---------------------------------------------------------------------------
# All frames finite (temporal boundary handling)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tbsize", [1, 3, 5, 7])
def test_dfttest_no_nan_all_frames_f32(clip_grays, tbsize):
    check_all_frames_finite(_run, clip_grays, tbsize=tbsize)


@pytest.mark.parametrize("tbsize", [1, 3, 5, 7])
def test_dfttest_no_nan_all_frames_u16(clip_gray16, tbsize):
    """u16 mirror of test_dfttest_no_nan_all_frames_f32 (temporal
    boundary handling on the integer path).

    ``isfinite(uint16)`` cannot fail, so the meaningful assertion is that the
    filter actually altered the noise input.
    """
    out = _run(clip_gray16, tbsize=tbsize)
    assert_changes_on_clip(out, clip_gray16, what="DFTTest")


@pytest.mark.parametrize("tbsize", [1, 3, 5, 7])
def test_dfttest_no_nan_all_frames_f16(clip_grayh, tbsize):
    """f16 mirror of test_dfttest_no_nan_all_frames_f32.

    ``isfinite`` is meaningful on a half plane (a half can be inf/nan), and the
    anti-vacuity check keeps an identity/blank fallback from passing.
    """
    out = _run(clip_grayh, tbsize=tbsize)
    assert_all_frames_finite(out)
    assert_changes_on_clip(out, clip_grayh, what="DFTTest f16")


# ---------------------------------------------------------------------------
# Reference comparison
# ---------------------------------------------------------------------------

# One subprocess runs every config (each entry is (kwargs, tolerance)).
# Tolerances are set from measurement: straight-line float32 math agrees
# with vszipcl to a few ulp (~1e-8), so those configs use REF_TOL. The
# hard-threshold ftype=1 configs keep a looser bound: a pixel whose power
# sits within an ulp of sigma flips between zero and non-zero, which shows
# up as isolated speckle worth up to ~sigma/255 on the normalized scale.
REF_TOL = 1e-6
REFERENCE_CASES = [
    ({}, REF_TOL),  # defaults
    ({"tbsize": 1}, REF_TOL),  # spatial only
    ({"tbsize": 5}, REF_TOL),
    ({"tbsize": 7, "sosize": 4}, REF_TOL),  # radius 3, 75% overlap
    ({"sosize": 12}, REF_TOL),  # >50% overlap
    ({"zmean": 0}, REF_TOL),  # no zero-mean
    ({"swin": 4, "sbeta": 3.0, "twin": 2, "tbeta": 4.0}, REF_TOL),  # custom windows
    ({"ftype": 2}, REF_TOL),  # multiply
    ({"ftype": 3, "pmin": 10.0, "pmax": 200.0}, REF_TOL),  # bandpass
    ({"ftype": 4, "pmin": 10.0, "pmax": 200.0}, REF_TOL),  # rnlm-like
    ({"ftype": 0, "f0beta": 0.5}, REF_TOL),  # sqrt wiener
    ({"slocation": [0.0, 2.0, 0.5, 8.0, 1.0, 12.0], "ssystem": 0}, REF_TOL),
    ({"slocation": [0.0, 2.0, 0.5, 8.0, 1.0, 12.0], "ssystem": 1}, REF_TOL),
    (
        {
            "ssx": [0.0, 4.0, 1.0, 9.0],
            "ssy": [0.0, 3.0, 1.0, 7.0],
            "sst": [0.0, 2.0, 1.0, 5.0],
            "ssystem": 1,
        },
        REF_TOL,
    ),
    ({"swin": 4, "sbeta": 3.0, "twin": 2, "tbeta": 4.0, "ftype": 1, "sigma": 4.0}, 5e-3),
    # ftype=1 (hard threshold) is boundary-sensitive (see above).
    ({"ftype": 1, "sigma": 4.0}, 5e-3),
]

_COMPARE_SCRIPT = COMPARE_PRELUDE + textwrap.dedent(f"""\
    import json
    import sys
    import vapoursynth as vs
    core = vs.core

    clip_kind = sys.argv[1]
    cases = json.loads(sys.argv[2])
    planes = json.loads(sys.argv[3])

    src = core.bs.VideoSource({CLIP_PATH!r})
    if src.num_frames > {CLIP_FRAMES}:
        # The fixtures expose CLIP_FRAMES: DFTTest's temporal window must clamp
        # at the same last frame instead of seeing the full file's neighbours.
        src = core.std.Trim(src, first=0, length={CLIP_FRAMES})
    if clip_kind == "grays":
        clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY), bits=32, fulls=True, fulld=True)
    elif clip_kind == "grays_tall":
        # 640x360 never leaves the last stripe's tail unwritten; 2192 tall
        # reaches that case for some low-overlap sosizes (block_step 9..11).
        clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY), bits=32, fulls=True, fulld=True)
        clip = core.resize.Bicubic(clip, width=640, height=2192, format=vs.GRAYS)
    elif clip_kind == "grays_wide_tall":
        # Too large for one stripe at any budget, so the ring wraps and its
        # lookback is exercised; 2192 tall alone only reaches the last-stripe
        # tail.
        clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY), bits=32, fulls=True, fulld=True)
        clip = core.resize.Bicubic(clip, width=3840, height=4320, format=vs.GRAYS)
    elif clip_kind == "gray16":
        clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY), bits=16, fulls=True, fulld=True)
    elif clip_kind == "yuv420ps":
        clip = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
    elif clip_kind == "yuv420p16":
        clip = core.resize.Bicubic(src, format=vs.YUV420P16)
    else:
        raise SystemExit("bad clip kind %r" % clip_kind)
    dt = np.float32 if clip.format.sample_type == vs.FLOAT else np.uint16

    frames = tuple(json.loads(sys.argv[4])) if len(sys.argv) > 4 else (0, 11, 23)
    relative = json.loads(sys.argv[5]) if len(sys.argv) > 5 else False

    # --- reference phase: materialise and copy before touching vsfeel ---
    ref_frames = []
    try:
        for kwargs in cases:
            ref_node = core.vszipcl.DFTTest(clip, **kwargs)
            ref_frames.append([[read_plane(ref_node.get_frame(n), p, dt)
                                for p in planes] for n in frames])
    except Exception as exc:
        print("REF unavailable: %s: %s" % (type(exc).__name__, exc), flush=True)
        raise SystemExit(2)
    # A non-finite reference sample is a broken oracle, not a vsfeel failure:
    # some configs (f0beta=0's pow(0, 0)) are undefined on both sides.
    for rframes in ref_frames:
        for n, rplanes in zip(frames, rframes):
            for p, b in zip(planes, rplanes):
                if not np.isfinite(b.astype(np.float64)).all():
                    print("REF unavailable: non-finite reference at frame %d plane %d"
                          % (n, p), flush=True)
                    raise SystemExit(2)
    print("REF ok", flush=True)

    # --- vsfeel phase ---
    results = []
    try:
        for kwargs, rframes in zip(cases, ref_frames):
            my_node = core.std.GPUDownload(
                clip=core.vsfeel.DFTTest(clip, **kwargs))
            worst = 0.0
            for n, rplanes in zip(frames, rframes):
                my_frame = my_node.get_frame(n)
                for p, b in zip(planes, rplanes):
                    a = read_plane(my_frame, p, dt)
                    if not np.isfinite(a.astype(np.float64)).all():
                        print("VSFEEL fail: non-finite at frame %d plane %d for %s"
                              % (n, p, kwargs), flush=True)
                        raise SystemExit(3)
                    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
                    if relative:
                        diff /= np.maximum(1.0, np.abs(b.astype(np.float64)))
                    worst = max(worst, float(diff.max()))
            results.append(worst)
    except SystemExit:
        raise
    except Exception as exc:
        print("VSFEEL fail: %s: %s" % (type(exc).__name__, exc), flush=True)
        raise SystemExit(3)
    print("RESULT " + json.dumps(results), flush=True)
""")


def _reference_max_diffs(
    clip_kind="grays", cases=None, planes=(0,), frames=(0, 11, 23), relative=False
) -> list[float]:
    """Run every config in a single subprocess.

    ``relative`` divides the difference by the reference where that exceeds 1.

    A missing, crashing or non-finite reference skips (via compare_or_skip); a
    vsfeel crash, exception, timeout or non-finite result fails with the
    captured tail.
    """
    if cases is None:
        cases = [kw for kw, _ in REFERENCE_CASES]
    return compare_or_skip(
        _COMPARE_SCRIPT,
        [
            clip_kind,
            json.dumps(cases),
            json.dumps(list(planes)),
            json.dumps(list(frames)),
            json.dumps(relative),
        ],
        timeout=600,
    )


def test_dfttest_matches_reference_f32(clip_grays):
    """vsfeel must closely match vszipcl across the parameter surface.

    The implementations are ported exactly, so only float32 rounding order
    may differ; the per-config tolerance covers ulp-level accumulation (and
    the few pixels that flip across a hard threshold).
    """
    reference_or_skip("vszipcl", "DFTTest")
    maxdiffs = _reference_max_diffs()
    for (kwargs, tol), maxdiff in zip(REFERENCE_CASES, maxdiffs):
        assert maxdiff < tol, f"max diff {maxdiff} vs vszipcl for {kwargs}"


# The u16 sweep mirrors the f32 REFERENCE_CASES list one-for-one.
# Measured on the noise clip: every config (incl. the hard-threshold
# ftype=1 cases) lands within one output code, so a flat <= 1 LSB bound
# covers the whole u16 surface.
GRAY16_CASES = [kwargs for kwargs, _ in REFERENCE_CASES]


def test_dfttest_matches_reference_u16(clip_gray16):
    """u16 path: at most one code level of rounding difference.

    All configs share one reference subprocess, so the sweep pays one
    plugin/device initialization instead of one per parametrized case.
    """
    reference_or_skip("vszipcl", "DFTTest")
    maxdiffs = _reference_max_diffs("gray16", GRAY16_CASES)
    for kwargs, worst in zip(GRAY16_CASES, maxdiffs):
        assert worst <= 1, f"gray16 max diff {worst} ({kwargs})"


def test_dfttest_sosize_last_stripe_tail_matches_reference():
    """The last stripe must emit every remaining padded row.

    col2im clamps i2 to the last patch row, so past the last stripe's own rows
    the tail is ready; the old bound left the final rows zero. 640x2192 exposes
    that on sosize 5/6/7.
    """
    reference_or_skip("vszipcl", "DFTTest")
    cases = [{"sosize": v, "tbsize": 1} for v in (1, 2, 3, 5, 6, 7)]
    maxdiffs = _reference_max_diffs("grays_tall", cases, frames=(0,))
    for case, maxdiff in zip(cases, maxdiffs):
        assert maxdiff < REF_TOL, f"max diff {maxdiff} vs vszipcl for {case}"


def test_dfttest_sosize_stripe_ring_lookback_matches_reference():
    """A stripe must not overwrite the patch row col2im still reads.

    3840x4320 with block_step 13/11 needs at least two stripes, and a stripe
    needs the last patch row of the one before it. The 640x360/2192 fixtures are
    a single stripe.
    """
    reference_or_skip("vszipcl", "DFTTest")
    cases = [{"sosize": v, "tbsize": 1} for v in (3, 5)]
    maxdiffs = _reference_max_diffs("grays_wide_tall", cases, frames=(0,))
    for case, maxdiff in zip(cases, maxdiffs):
        assert maxdiff < REF_TOL, f"max diff {maxdiff} vs vszipcl for {case}"


# Window indices 0..11 on both axes, sigma2, the legal sosize surface (incl.
# the two >50% overlaps and their divisor rule), every valid f0beta variant, ftype
# 2/3/4 with a non-default sigma, the per-axis ssystem=0 product, a Kaiser
# temporal window that actually reads tbeta, and sigma2 on the ftype=3 gain
# (the default ftype=0 never reads it). Batched per depth: one process per
# config would take minutes. Measured worst 3e-8 (f32), 0 in u16.
DFTEST_PARAM_SWEEP = (
    [{"swin": v} for v in range(12)]
    + [{"twin": v} for v in range(12)]
    + [{"sigma2": 2.0}, {"sigma2": 16.0}]
    # 9/10/11/13 are illegal (>50% overlap whose divisor rule fails); the rest
    # of 0..15 is the legal surface.
    + [{"sosize": v} for v in (0, 1, 2, 3, 5, 6, 7, 8, 14, 15)]
    + [{"f0beta": v} for v in (0.25, 2.0, 4.0)]  # 0.0 is rejected at creation
    + [{"ftype": t, "sigma": 4.0, "pmin": 10.0, "pmax": 200.0} for t in (2, 3, 4)]
    + [
        {
            "ssx": [0.0, 4.0, 1.0, 9.0],
            "ssy": [0.0, 3.0, 1.0, 7.0],
            "sst": [0.0, 2.0, 1.0, 5.0],
            "ssystem": 0,
        }
    ]
    + [{"swin": 4, "sbeta": 3.0, "twin": 4, "tbeta": 3.0}]
    + [{"ftype": 3, "sigma": 4.0, "sigma2": 16.0, "pmin": 10.0, "pmax": 200.0}]
)


def test_dfttest_parameter_sweep_matches_reference_f32(clip_grays):
    """Window/sigma/sosize/f0beta/ftype holes must match vszipcl.

    The ftype=3 case with sigma2=16 amplifies the picture to about 10, where one
    float step is already 1e-6, so the bound is relative above 1. sosize=15 adds
    256 blocks per sample: vszipcl's own sum is up to 7.7e-7 off the exact one
    there, ours 3.2e-7 in another order.
    """
    reference_or_skip("vszipcl", "DFTTest")
    maxdiffs = _reference_max_diffs("grays", DFTEST_PARAM_SWEEP, (0,), relative=True)
    assert len(maxdiffs) == len(DFTEST_PARAM_SWEEP)
    for kwargs, maxdiff in zip(DFTEST_PARAM_SWEEP, maxdiffs):
        tol = 2 * REF_TOL if kwargs == {"sosize": 15} else REF_TOL
        assert maxdiff < tol, f"max diff {maxdiff} vs vszipcl for {kwargs}"


def test_dfttest_parameter_sweep_matches_reference_u16(clip_gray16):
    """u16 mirror of the new parameter sweep (whole output codes)."""
    reference_or_skip("vszipcl", "DFTTest")
    maxdiffs = _reference_max_diffs("gray16", DFTEST_PARAM_SWEEP, (0,))
    for kwargs, maxdiff in zip(DFTEST_PARAM_SWEEP, maxdiffs):
        assert maxdiff <= 1, f"gray16 max diff {maxdiff} for {kwargs}"


# ---------------------------------------------------------------------------
# f16 is a storage width, not a precision
# ---------------------------------------------------------------------------
#
# Neither reference has an f16 DFTTest (vszipcl's depth_ok is integer 8..16 or
# float32), so the half path's oracle is the f32 path on the losslessly widened
# clip: a Point resize between GRAYH and GRAYS is a container change (half ->
# float is exact), so the two runs see byte-identical content and any output
# difference is what the half path added. It stages native float16_t planes and
# widens them for the f32 work, and every widening (half -> float) and the
# *255 domain scale are exact, so the only arithmetic it can add is the store's
# round-to-nearest-even plus the last-bit f32 divergence between the two
# SPIR-V modules (a half -> float widening contracted into a mixed-precision
# fma), which the half store then surfaces. This is what fails first if the
# half path ever grows half arithmetic of its own.
#
# Bound (measured on the committed noise clip, frames 0/11/23, over the whole
# REFERENCE_CASES and DFTEST_PARAM_SWEEP surface): the difference is at most
# 0.95 half ulp *relative to the f32 output's magnitude*, i.e. worst 4.64e-4 of
# max(1, peak) -- the bound below is 1e-3, about 2 half ulp. The bandpass
# filter (ftype=3) flips its multiplier between sigma and sigma2 when a
# last-bit psd lands on pmin/pmax and ftype=2's gain reaches ~5.4, so the bound
# is scaled by the output peak rather than flat. A half-arithmetic path loses
# both checks at once (measured 0.66 exact on the default config and a 1.4e-3
# ratio on ftype=2), so the exact fraction is checked too: at least F16_EXACT
# of samples are bit-identical to the f32 result rounded to half (measured
# worst 0.99991).
F16_TOL = 1e-3
F16_EXACT = 0.99


# A half clip and the f32 clip that carries the same samples (half -> float is
# exact, so a Point resize between them is a container change).
_HALF_TO_FULL = {
    vs.GRAYH: vs.GRAYS,
    vs.YUV420PH: vs.YUV420PS,
    vs.YUV444PH: vs.YUV444PS,
    vs.RGBH: vs.RGBS,
}


def _widened(clip):
    return vs.core.resize.Point(clip, format=_HALF_TO_FULL[clip.format.id])


def _f16_parity(half_clip, kwargs=None, frames=(0, 11, 23)):
    """(worst relative diff, fraction of samples bit-identical to half(f32)).

    The f16 run must reproduce the f32 run's values, rounded once to half: the
    relative difference stays inside a half ulp of the f32 result's magnitude
    and almost every sample is the rounded f32 value exactly. Both sides are
    read in their native dtype, so a half sample is compared by value.
    """
    kwargs = kwargs or {}
    a = _run(half_clip, **kwargs)
    b = _run(_widened(half_clip), **kwargs)
    worst = 0.0
    peak = 0.0
    exact = 0
    total = 0
    for n in frames:
        fa, fb = a.get_frame(n), b.get_frame(n)
        for p in range(fa.format.num_planes):
            ah = _plane(fa, p, dtype=np.float16)
            bf = _plane(fb, p, dtype=np.float32)
            assert np.isfinite(ah.astype(np.float64)).all() and np.isfinite(bf).all(), (
                f"non-finite at frame {n} plane {p}"
            )
            worst = max(worst, float(np.abs(ah.astype(np.float64) - bf.astype(np.float64)).max()))
            peak = max(peak, float(np.abs(bf).max()))
            exact += int((ah == bf.astype(np.float16)).sum())
            total += ah.size
    return worst / max(1.0, peak), exact / total


def test_dfttest_f16_is_f32_rounded(clip_grayh):
    """The half output is the f32 output rounded to half over REFERENCE_CASES."""
    for kwargs, _ in REFERENCE_CASES:
        ratio, exact = _f16_parity(clip_grayh, kwargs)
        assert ratio <= F16_TOL, f"f16 vs f32 relative diff {ratio} for {kwargs}"
        assert exact >= F16_EXACT, f"only {exact:.5f} of samples exact for {kwargs}"


def test_dfttest_parameter_sweep_f16_is_f32_rounded(clip_grayh):
    """f16 mirror of the parameter sweep (window/sigma/sosize/f0beta/ftype)."""
    for kwargs in DFTEST_PARAM_SWEEP:
        ratio, exact = _f16_parity(clip_grayh, kwargs)
        assert ratio <= F16_TOL, f"f16 vs f32 relative diff {ratio} for {kwargs}"
        assert exact >= F16_EXACT, f"only {exact:.5f} of samples exact for {kwargs}"


def test_dfttest_f16_yuv_is_f32_rounded(clip_yuv420ph):
    """Every plane of the half YUV output, subsampled chroma included."""
    ratio, exact = _f16_parity(clip_yuv420ph, {"tbsize": 1})
    assert ratio <= F16_TOL, f"YUV f16 vs f32 relative diff {ratio}"
    assert exact >= F16_EXACT, f"only {exact:.5f} of YUV samples exact"


def test_dfttest_cropped_width_f16(clip_grayh):
    """A 630-px half plane (1260-byte rows at 640 px, a different pitch and
    alignment from the fixture) must track the widened f32 path."""
    half = vs.core.std.Crop(clip_grayh, right=WIDTH - 630)
    ratio, exact = _f16_parity(half)
    assert ratio <= F16_TOL, f"cropped f16 vs f32 relative diff {ratio}"
    assert exact >= F16_EXACT, f"only {exact:.5f} of cropped samples exact"


def test_dfttest_cropped_width_yuv_f16(clip_yuv420ph):
    """Cropped half YUV: 315-sample chroma rows are 630 bytes, the odd-pitch
    2-byte case the u16 geometry tests cover."""
    half = vs.core.std.Crop(clip_yuv420ph, right=WIDTH - 630)
    ratio, exact = _f16_parity(half)
    assert ratio <= F16_TOL, f"cropped half YUV f16 vs f32 relative diff {ratio}"
    assert exact >= F16_EXACT, f"only {exact:.5f} of cropped YUV samples exact"


def test_dfttest_rejects_8bit(clip_gray8):
    """8-bit integer input is not supported (only u16 int, f16 and f32 float)."""
    with pytest.raises(vs.Error):
        vs.core.vsfeel.DFTTest(clip_gray8)


def test_dfttest_rejects_unsupported_subgroup_size(clip_grays, monkeypatch):
    """A subgroup size the device cannot provide must fail at creation.

    The fused kernel's 16-lane tiles exchange shared memory across a subgroup
    barrier, so the size in use has to be a multiple of 16; the knob forces 17,
    which no device offers (requiredSubgroupSize has to be a power of two inside
    the range the device reports). Creation, not the first frame, has to fail:
    a pipeline built on an unsupported size is invalid usage from the start.
    """
    monkeypatch.setenv("VSFEEL_DFTTEST_SGSIZE_INVALID", "1")
    with pytest.raises(vs.Error):
        vs.core.vsfeel.DFTTest(clip_grays)


def test_dfttest_env_flag_false_is_disabled(clip_grays, monkeypatch):
    """`VAR=false` must disable a flag, not enable it.

    env_flag rejected only "0", so `VSFEEL_DFTTEST_SGSIZE_INVALID=false` still
    forced the invalid subgroup size and failed creation. It must now behave
    exactly like the default, while "1" still forces the probe.
    """
    monkeypatch.delenv("VSFEEL_DFTTEST_SGSIZE_INVALID", raising=False)
    default = _run(clip_grays)
    monkeypatch.setenv("VSFEEL_DFTTEST_SGSIZE_INVALID", "false")
    disabled = _run(clip_grays)
    for n in (0, 11):
        a = frame_to_ndarray(default.get_frame(n))
        b = frame_to_ndarray(disabled.get_frame(n))
        assert np.array_equal(a, b), f"VAR=false enabled the probe at frame {n}"

    monkeypatch.setenv("VSFEEL_DFTTEST_SGSIZE_INVALID", "1")
    with pytest.raises(vs.Error):
        vs.core.vsfeel.DFTTest(clip_grays)


# ---------------------------------------------------------------------------
# Formats and plane handling
# ---------------------------------------------------------------------------


def test_dfttest_yuv_passthrough_f32(clip_grays):
    """A full YUV clip is accepted; with planes=[0] the chroma planes must be
    copied through bit-identically and the luma must match the Gray output."""
    core = vs.core
    src = source_clip()
    yuv = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
    assert yuv.format.color_family == vs.YUV

    out = _run(yuv, planes=[0])
    ref = _run(clip_grays)
    for n in (0, 11, 23):
        f = out.get_frame(n)
        d = frame_to_ndarray(f) - frame_to_ndarray(ref.get_frame(n))
        assert np.abs(d).max() < 1e-6, f"luma mismatch at frame {n}"
        s = yuv.get_frame(n)
        for plane in (1, 2):
            sh = s.height >> 1
            sw = s.width >> 1
            a = _plane(f, plane, sw, sh)
            b = _plane(s, plane, sw, sh)
            assert np.array_equal(a, b), f"chroma{plane} changed at frame {n}"


def test_dfttest_yuv_all_planes_matches_reference_f32():
    """YUV420 float32 with all planes processed must track vszipcl on every
    plane (incl. subsampled chroma)."""
    worst = _ref_compare("yuv420ps", {"tbsize": 1}, planes=(0, 1, 2))
    assert worst < REF_TOL, f"max diff {worst}"


def test_dfttest_yuv_passthrough_u16(clip_gray16):
    """u16 mirror of test_dfttest_yuv_passthrough: chroma copied through
    bit-identically, luma matches the gray16 output."""
    core = vs.core
    src = source_clip()
    yuv = core.fmtc.bitdepth(src, bits=16, fulls=True, fulld=True)
    assert yuv.format.color_family == vs.YUV

    out = _run(yuv, planes=[0])
    ref = _run(clip_gray16)

    for n in (0, 11, 23):
        d = _plane(out.get_frame(n), 0, WIDTH, HEIGHT, np.uint16).astype(np.int64) - _plane(
            ref.get_frame(n), 0, WIDTH, HEIGHT, np.uint16
        ).astype(np.int64)
        assert np.abs(d).max() == 0, f"luma mismatch at frame {n}"
        s = yuv.get_frame(n)
        for plane in (1, 2):
            sh = s.height >> 1
            sw = s.width >> 1
            a = _plane(out.get_frame(n), plane, sw, sh, np.uint16)
            b = _plane(s, plane, sw, sh, np.uint16)
            assert np.array_equal(a, b), f"chroma{plane} changed at frame {n}"


def test_dfttest_yuv_all_planes_matches_reference_u16():
    """u16 mirror of test_dfttest_yuv_all_planes_matches_reference
    (YUV420P16, whole-code comparison; measured <= 1 LSB)."""
    worst = _ref_compare("yuv420p16", {"tbsize": 1}, planes=(0, 1, 2))
    assert worst <= 1.0, f"max diff {worst}"


def test_dfttest_yuv_passthrough_f16(clip_grayh):
    """f16 mirror of test_dfttest_yuv_passthrough: chroma copied through
    bit-identically, luma matches the grayh output exactly.

    A half sample is a container value here, so a luma difference is a real
    discrepancy and the comparison is exact rather than a tolerance.
    """
    core = vs.core
    src = source_clip()
    yuv = core.resize.Point(
        core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True), format=vs.YUV420PH
    )
    assert yuv.format.color_family == vs.YUV

    out = _run(yuv, planes=[0])
    ref = _run(clip_grayh)

    for n in (0, 11, 23):
        a = _plane(out.get_frame(n), 0, dtype=np.float16)
        b = _plane(ref.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(a, b), f"luma mismatch at frame {n}"
        s = yuv.get_frame(n)
        for plane in (1, 2):
            sh = s.height >> 1
            sw = s.width >> 1
            ca = _plane(out.get_frame(n), plane, dtype=np.float16)
            cb = _plane(s, plane, sw, sh, np.float16)
            assert np.array_equal(ca, cb), f"chroma{plane} changed at frame {n}"


def test_dfttest_f16_preserves_frame_props(clip_grayh):
    """The half path must republish the source frame's properties, like the
    other depths."""
    assert_preserves_frame_props(_run, clip_grayh, tbsize=3)


def test_dfttest_planes_chroma_only_f32():
    """planes=[1,2] on YUV420 float32: the two subsampled chroma planes must
    match vszipcl (the luma is passed through untouched, pinned below)."""
    worst = _ref_compare("yuv420ps", {"tbsize": 1, "planes": [1, 2]}, planes=(1, 2))
    assert worst < REF_TOL, f"max diff {worst}"


def test_dfttest_planes_chroma_only_u16():
    """u16 mirror of test_dfttest_planes_chroma_only (whole codes)."""
    worst = _ref_compare("yuv420p16", {"tbsize": 1, "planes": [1, 2]}, planes=(1, 2))
    assert worst <= 1.0, f"max diff {worst}"


def test_dfttest_planes_chroma_only_f16(clip_yuv420ph):
    """f16 mirror of test_dfttest_planes_chroma_only.

    No f16 reference exists, so the oracle is the f32 path on the widened
    clip; the unprocessed luma is a passthrough of identical samples, so the
    whole frame is inside the same half-ulp bound.
    """
    ratio, exact = _f16_parity(clip_yuv420ph, {"tbsize": 1, "planes": [1, 2]})
    assert ratio <= F16_TOL, f"chroma-only f16 vs f32 relative diff {ratio}"
    assert exact >= F16_EXACT, f"only {exact:.5f} of chroma-only samples exact"


def test_dfttest_planes_chroma_leaves_luma_untouched(clip_grays):
    """With planes=[1,2] the unprocessed luma must be copied through
    bit-identically while both chroma planes change."""
    core = vs.core
    src = core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True)
    out = _run(src, planes=[1, 2])
    for n in (0, 11, 23):
        f = out.get_frame(n)
        s = src.get_frame(n)
        assert np.array_equal(_plane(f, 0, WIDTH, HEIGHT), _plane(s, 0, WIDTH, HEIGHT)), (
            f"luma changed at frame {n}"
        )
        for p in (1, 2):
            w, h = src.width >> 1, src.height >> 1
            assert not np.array_equal(_plane(f, p, w, h), _plane(s, p, w, h)), (
                f"chroma{p} was not filtered at frame {n}"
            )


def test_dfttest_planes_chroma_leaves_luma_untouched_f16():
    """f16 mirror of the planes=[1,2] passthrough: a half luma plane must be
    copied through bit-identically while both half chroma planes change."""
    core = vs.core
    src = source_clip()
    f32 = core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True)
    half = core.resize.Point(f32, format=vs.YUV420PH)
    out = _run(half, planes=[1, 2])
    for n in (0, 11, 23):
        f = out.get_frame(n)
        s = half.get_frame(n)
        assert np.array_equal(_plane(f, 0, dtype=np.float16), _plane(s, 0, dtype=np.float16)), (
            f"luma changed at frame {n}"
        )
        for p in (1, 2):
            assert not np.array_equal(
                _plane(f, p, dtype=np.float16), _plane(s, p, dtype=np.float16)
            ), f"chroma{p} was not filtered at frame {n}"


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_dfttest_rejects_bad_ftype(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, ftype=5)
    with pytest.raises(vs.Error):
        _run(clip_grays, ftype=-1)


def test_dfttest_rejects_bad_sbsize(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, sbsize=8)


def test_dfttest_rejects_bad_sosize(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, sosize=-1)
    with pytest.raises(vs.Error):
        _run(clip_grays, sosize=16)
    # > 50% overlap requires sbsize-sosize to divide sbsize
    with pytest.raises(vs.Error):
        _run(clip_grays, sosize=10)


def test_dfttest_rejects_even_tbsize(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, tbsize=2)


def test_dfttest_rejects_bad_tbsize(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, tbsize=0)
    with pytest.raises(vs.Error):
        _run(clip_grays, tbsize=9)


def test_dfttest_rejects_bad_windows(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, swin=12)
    with pytest.raises(vs.Error):
        _run(clip_grays, twin=-1)


def test_dfttest_rejects_bad_ssystem(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, ssystem=2)


def test_dfttest_rejects_nonfinite_sigma(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, sigma=float("nan"))
    with pytest.raises(vs.Error):
        _run(clip_grays, sigma2=float("inf"))


def test_dfttest_rejects_nonfinite_beta(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, sbeta=float("nan"))
    with pytest.raises(vs.Error):
        _run(clip_grays, tbeta=float("inf"))


@pytest.mark.parametrize(
    "kwargs",
    [{"swin": 4, "sbeta": 1e15}, {"twin": 4, "tbeta": 1e15}],
    ids=["sbeta", "tbeta"],
)
def test_dfttest_rejects_overflowing_bessel_window(clip_grays, kwargs):
    # A finite beta can still overflow the Kaiser series and produce a NaN
    # window; that used to reach fsum, whose expansion then ran off its array.
    with pytest.raises(vs.Error):
        _run(clip_grays, **kwargs)


def test_dfttest_rejects_odd_sigma_arrays(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, slocation=[0.0, 1.0, 2.0])
    with pytest.raises(vs.Error):
        _run(clip_grays, ssx=[0.0])


def test_dfttest_rejects_bad_planes(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, planes=[0, 0])
    with pytest.raises(vs.Error):
        _run(clip_grays, planes=[5])


def test_dfttest_rejects_10bit(clip_gray8):
    clip = vs.core.fmtc.bitdepth(clip_gray8, bits=10)
    with pytest.raises(vs.Error):
        _run(clip)


@pytest.mark.parametrize("curve", [[0.25, 0.0, 1.0, 16.0], [0.0, 0.0, 0.75, 16.0]])
@pytest.mark.parametrize(
    "name,ssystem",
    [("slocation", 0), ("ssx", 0), ("ssy", 0), ("sst", 0), ("slocation", 1), ("sst", 1)],
)
def test_dfttest_rejects_sigma_range_not_covered(clip_grays, name, ssystem, curve):
    """A curve missing either end of [0, 1] must be rejected.

    vszipcl also extrapolates below the first point, so it is no reference here.
    """
    with pytest.raises(vs.Error, match="cover the full"):
        _run(clip_grays, ssystem=ssystem, **{name: curve})


@pytest.mark.parametrize("sosize", [9, 10, 11, 13])
def test_rejects_illegal_high_overlap_sosize(clip_grays, sosize):
    """Overlap > 50% is only legal when sbsize-sosize divides sbsize."""
    with pytest.raises(vs.Error, match="divisor"):
        vs.core.vsfeel.DFTTest(clip_grays, tbsize=1, sosize=sosize)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ftype": 0, "f0beta": -0.5},
        {"ftype": 0, "f0beta": 0.0},
        {"ftype": 4, "pmin": 0.0, "pmax": -1.0},
        {"ftype": 4, "pmin": -1.0, "pmax": 500.0},
        {"ftype": 3, "sigma": -4.0},
        {"ftype": 3, "sigma2": -4.0},
    ],
    ids=[
        "negative-f0beta",
        "zero-f0beta",
        "negative-pmax",
        "negative-pmin",
        "negative-sigma",
        "negative-sigma2",
    ],
)
def test_rejects_invalid_gain_parameters(clip_grays, kwargs):
    """Negative f0beta, pmin/pmax or scalar sigma, and f0beta=0, produced garbage.

    vszipcl accepts them: a negative f0beta or pmin/pmax is pow/sqrt of a
    negative number (all-NaN frame), a beta of 0 leaves pow(0, 0) undefined
    (also an all-NaN frame on drivers that return NaN), and a negative scalar
    sigma sign-inverts the bins inside [pmin, pmax]. The array sigma forms
    already refuse negatives, so the scalars must too.
    """
    with pytest.raises(vs.Error, match="non-negative|greater than 0"):
        vs.core.vsfeel.DFTTest(clip_grays, tbsize=1, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ssx": [0.0, -1.0]},
        {"ssx": [0.0, float("nan")]},
        {"slocation": [0.0, float("nan")]},
        {"slocation": [0.0, -1.0]},
        {"slocation": [0.0, 1.0, 0.0, 2.0]},
        {"ssx": [0.0, 1.0, 0.0, 2.0]},
    ],
    ids=[
        "negative-ssx",
        "nan-ssx",
        "nan-slocation",
        "negative-slocation",
        "duplicate-slocation",
        "duplicate-ssx",
    ],
)
def test_rejects_non_finite_or_negative_sigma_arrays(clip_grays, kwargs):
    """NaN/negative sigmas or duplicate locations reach sqrt/eval and poison it."""
    with pytest.raises(vs.Error, match="finite|non-negative|distinct"):
        vs.core.vsfeel.DFTTest(clip_grays, tbsize=1, **kwargs)


def test_dfttest_staged_input_matches_the_in_place_path(clip_gray16, monkeypatch):
    """The staged temporal window is a byte copy; output must not move.

    Three arms: in place, the frame-keyed ring (the default when staging is on),
    and the per-frame copies the ring replaced. All three must agree exactly.
    """
    monkeypatch.setenv("VSFEEL_DFT_STAGE", "0")
    in_place = _run(clip_gray16)
    monkeypatch.setenv("VSFEEL_DFT_STAGE", "1")
    monkeypatch.setenv("VSFEEL_DFT_STAGECACHE", "0")
    per_frame = _run(clip_gray16)
    monkeypatch.setenv("VSFEEL_DFT_STAGECACHE", "1")
    ring = _run(clip_gray16)
    monkeypatch.delenv("VSFEEL_DFT_STAGE", raising=False)
    monkeypatch.delenv("VSFEEL_DFT_STAGECACHE", raising=False)
    for n in (0, 7, 23):
        a = _plane(in_place.get_frame(n), 0)
        assert np.array_equal(a, _plane(per_frame.get_frame(n), 0)), ("per-frame", n)
        assert np.array_equal(a, _plane(ring.get_frame(n), 0)), ("ring", n)
