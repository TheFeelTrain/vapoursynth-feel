"""Unit tests for core.vsfeel.NNEDI3.

The committed tests/bigbuckbunny_360p_grain.mp4 clip (real 360p content with
baked-in grain) is used as the input. The vsfeel implementation is a from-scratch Vulkan port of the
NNEDI3 predictor/prescreener math; the reference oracle is nnedi3vk (Vulkan),
which agrees BIT-EXACTLY with vszipcu's NNEDI3 (measured max diff 0 on the
noise clip, all planes, frames 0/11/23 — so matching nnedi3vk matches both).
nnedi3vk is pinned to its plain f32 kernel (``coopvec=0``): its default on a
``VK_NV_cooperative_vector`` device is a device-specific fp16 matrix path, which
rounds the network. vsfeel's own is off by default.

Agreement measured on the noise clip (see notes/NNEDI3.md):

* GRAY16 / YUV420P16, every mode tested (field 0/1/2/3, dh, planes subsets,
  nsize 0..6, nns 0..4, qual 1/2, etype 0/1, pscrn 0..4): vsfeel == nnedi3vk
  within 1 LSB (about 1 sample in 1000 rounds the other way, because the
  sums are taken in a different order), 2 at nsize=3 with nns=4 and qual=2.
* GRAYS: within 1.4e-6 at the worst sample, where each side is up to 1.1e-6 off
  an f64 evaluation; bound 2e-6.
* GRAYH: within one half step of the f32 path, which is the primary oracle.
  nnedi3vk accumulates in half and is itself up to 2e-3 off its f32 result, so
  the bound against it is F16_REFERENCE_MAX.

Self-consistency (determinism across runs, multi-stream == single) is exact.

Run from the repository root:  tools/test.sh tests/test_nnedi3.py -q
"""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    WIDTH,
    HEIGHT,
    CLIP_FRAMES,
    CLIP_PATH,
    COMPARE_PRELUDE,
    F16_STEP,
    F16_REFERENCE_MAX,
    ReferenceUnavailable,
    assert_changes_on_clip,
    assert_preserves_frame_props,
    cpu_node,
    eval_parallel,
    frame_to_ndarray,
    compare_or_skip,
    plane as _plane,
    reference_compare,
    reference_or_skip,
    reference_spec,
    run_compare_subprocess,
    source_clip,
)

pytestmark = pytest.mark.usefixtures("clip_grays")


def _run(clip, field=1, **kwargs):
    """NNEDI3 as a clip the test can read pixels from (see conftest.cpu_node).

    Under the R80 GPU API the filter takes and returns ``vnode:gpu`` frames, so
    a CPU clip is auto-uploaded by the core and the output is downloaded before
    the host reads it.
    """
    return cpu_node(
        vs.core.vsfeel.NNEDI3(
            clip,
            field=field,
            **kwargs,
        )
    )


def test_nnedi3_staged_output_matches_the_in_place_path(clip_gray16, monkeypatch):
    """The staged output is a byte copy, so it must not move a code.

    The path is reached only when a test forces it, and the commit copy is the riskiest
    operation the filter does (it publishes a whole plane from a private buffer).
    """
    monkeypatch.setenv("VSFEEL_NNEDI3_COOPVEC", "0")
    monkeypatch.setenv("VSFEEL_NNEDI3_OSTAGE", "0")
    in_place = _run(clip_gray16, field=3, nsize=0, nns=4, qual=2)
    monkeypatch.setenv("VSFEEL_NNEDI3_OSTAGE", "1")
    staged = _run(clip_gray16, field=3, nsize=0, nns=4, qual=2)
    monkeypatch.delenv("VSFEEL_NNEDI3_OSTAGE", raising=False)
    for n in (0, 7, 23):
        a, b = in_place.get_frame(n), staged.get_frame(n)
        for p in range(a.format.num_planes):
            assert np.array_equal(_plane(a, p), _plane(b, p)), (n, p)


# nnedi3vk enables its VK_NV_cooperative_vector fp16 matrix kernel by default on
# a device that has the extension. That is the reference's own fp16 arithmetic,
# not the algorithm vsfeel ports, so the oracle is pinned to its plain f32
# kernel; the argument is a no-op where the extension is absent (RADV).
_REF_KWARGS = {"coopvec": 0}


def _ref_compare(fmt, frames, params, planes=None, env=None):
    """Compare against nnedi3vk in a subprocess; skip if it is not installed.

    Returns the RESULT payload (``maxdiff`` plus the vsfeel output geometry).
    ``field`` defaults to 1 (both plugins require it). ``env`` pins a
    creation-time variant (the plugin reads its knobs when the filter is built,
    so an in-process node cannot be steered per test).
    """
    reference_or_skip("nnedi3vk", "NNEDI3")
    params = dict(params)
    params.setdefault("field", 1)
    spec = reference_spec(
        "nnedi3vk",
        "NNEDI3",
        fmt,
        frames=frames,
        planes=planes,
        kwargs=params,
        ref_kwargs=_REF_KWARGS,
    )
    merged_env = {"VSFEEL_NNEDI3_COOPVEC": "0", **(env or {})}
    return reference_compare(spec, env=merged_env)


# One subprocess for the whole GRAY16 parameter sweep: every case shares the
# reference clip and the plugin/device initialization instead of paying one
# creation per parametrized case.
_SWEEP_SCRIPT = COMPARE_PRELUDE + textwrap.dedent(f"""\
    import json
    import sys
    import vapoursynth as vs

    core = vs.core
    cases = json.loads(sys.argv[1])
    frames = json.loads(sys.argv[2])
    ref_kwargs = {_REF_KWARGS!r}
    src = core.bs.VideoSource({CLIP_PATH!r})
    if src.num_frames > {CLIP_FRAMES}:
        src = core.std.Trim(src, first=0, length={CLIP_FRAMES})
    clip = core.fmtc.bitdepth(core.std.ShufflePlanes(src, 0, vs.GRAY),
                              bits=16, fulls=True, fulld=True)

    ref_frames = []
    try:
        for case in cases:
            kwargs = dict(case)
            kwargs.setdefault("field", 1)
            kwargs.update(ref_kwargs)
            node = core.nnedi3vk.NNEDI3(clip, **kwargs)
            ref_frames.append([read_plane(node.get_frame(n), 0, np.uint16)
                               for n in frames])
    except Exception as exc:
        print("REF unavailable: %s: %s" % (type(exc).__name__, exc), flush=True)
        raise SystemExit(2)
    print("REF ok", flush=True)

    results = []
    try:
        for case, rframes in zip(cases, ref_frames):
            kwargs = dict(case)
            kwargs.setdefault("field", 1)
            node = core.std.GPUDownload(
                clip=core.vsfeel.NNEDI3(clip, **kwargs))
            worst, above, bias = 0.0, 0, 0.0
            for n, b in zip(frames, rframes, strict=True):
                a = read_plane(node.get_frame(n), 0, np.uint16)
                if not (np.isfinite(a.astype(np.float64)).all()
                        and np.isfinite(b.astype(np.float64)).all()):
                    print("VSFEEL fail: non-finite at frame %d for %s"
                          % (n, kwargs), flush=True)
                    raise SystemExit(3)
                diff = a.astype(np.float64) - b.astype(np.float64)
                worst = max(worst, float(np.abs(diff).max()))
                above += int((np.abs(diff) > 1).sum())
                bias += float(diff.mean()) / len(frames)
            results.append((worst, above, bias))
    except SystemExit:
        raise
    except Exception as exc:
        print("VSFEEL fail: %s: %s" % (type(exc).__name__, exc), flush=True)
        raise SystemExit(3)
    print("RESULT " + json.dumps(results), flush=True)
""")


def _sweep_diffs(cases, frames=(0, 11, 23), env=None) -> list[tuple[float, int, float]]:
    """Per case the worst diff against nnedi3vk, how many samples are off by more
    than 1, and the mean signed diff, in one subprocess."""
    reference_or_skip("nnedi3vk", "NNEDI3")
    return compare_or_skip(
        _SWEEP_SCRIPT,
        [json.dumps(cases), json.dumps(list(frames))],
        timeout=1200,
        env=env,
    )


# ---------------------------------------------------------------------------
# Reference agreement, GRAY16
# ---------------------------------------------------------------------------

REFERENCE_CASES_U16 = [
    {},
    {"pscrn": 1},
    {"pscrn": 3},
    {"pscrn": 4},
    {"qual": 2},
    {"etype": 1},
    {"qual": 2, "etype": 1},
    {"nsize": 0},
    {"nsize": 3},
    {"nsize": 4},
    {"nns": 0},
    {"nns": 2},
    {"nns": 4},
    {"field": 0},
    # gaps in the nsize / nns sweeps; measured 0 LSB on the noise clip
    {"nsize": 1},
    {"nsize": 2},
    {"nsize": 5},
    {"nns": 1},
    {"nns": 3},
    {"nsize": 0, "nns": 4},
    {"nsize": 5, "nns": 4},
    # this network's rounded weights keep the largest mean, which moves 4% of the
    # samples up by a code when it is dropped
    {"nsize": 5, "nns": 0, "qual": 2, "pscrn": 0},
]

# The one network whose activations reach the exp(80) clamp on this clip: a
# predictor that merges its two divisions overflows there (35,700 codes). It is
# also the worst conditioned, so the exact value of one sample, 25764.1, lies
# between ours and the reference's.
CLAMPED_NETWORK = {"nsize": 3, "nns": 4, "qual": 2}


@pytest.mark.parametrize("per_neuron", ["0", "1"])
def test_nnedi3_matches_reference_u16(clip_gray16, per_neuron):
    """The full GRAY16 sweep, batched into one reference subprocess, for both
    predictors: a device picks one of them by default."""
    *diffs, (clamped, _, _) = _sweep_diffs(
        [*REFERENCE_CASES_U16, CLAMPED_NETWORK],
        env={"VSFEEL_NNEDI3_PER_NEURON": per_neuron, "VSFEEL_NNEDI3_COOPVEC": "0"},
    )
    for kwargs, (worst, above, bias) in zip(REFERENCE_CASES_U16, diffs, strict=True):
        # pscrn=1 decides two samples of this clip by one f32 rounding step (f64
        # scores 2e-7 and 3e-7 apart), so devices may send them either way.
        ties = 2 if kwargs == {"pscrn": 1} else 0
        assert above <= ties, f"gray16: {above} samples off, max {worst} ({kwargs})"
        assert abs(bias) <= 2e-3, f"gray16: shifted by {bias} codes ({kwargs})"
    assert clamped <= 2, f"gray16 max diff {clamped} ({CLAMPED_NETWORK})"


def test_nnedi3_coopvec_rounds_the_same_network(clip_gray16, monkeypatch):
    """The predictor for tensor cores is the same network in half: at most 68
    codes off on an RTX 5060, 0.6 on average. Without a core that enables the
    extension its switch has to change nothing, which passes here too. A case per
    prescreener mode, weight layout and window shape, then the smallest networks
    that half does not hold, which keep the f32 predictor."""
    for kwargs, worst in (
        ({}, 200),
        ({"nsize": 0, "nns": 4, "qual": 2, "pscrn": 4}, 200),
        ({"nsize": 1, "nns": 0, "qual": 2, "etype": 1, "pscrn": 0}, 200),
        ({"nsize": 6, "nns": 4}, 0),
        ({"nsize": 2, "nns": 0}, 0),
    ):
        monkeypatch.setenv("VSFEEL_NNEDI3_COOPVEC", "0")
        exact = _plane(_run(clip_gray16, **kwargs).get_frame(11), 0).astype(int)
        monkeypatch.setenv("VSFEEL_NNEDI3_COOPVEC", "1")
        half = _plane(_run(clip_gray16, **kwargs).get_frame(11), 0).astype(int)
        diff = np.abs(half - exact)
        assert diff.max() <= worst and diff.mean() <= 1, kwargs


def test_nnedi3_foreign_coopvec_path():
    """On a VK_NV_cooperative_vector GPU, the default takes the second-device
    path for large networks (neurons * qual >= 256: nns=4, or nns=3 with
    qual=2), stays within the measured half-float bounds, keeps smaller
    networks on the core, and falls back cleanly when VSFEEL_NNEDI3_COOPVEC=0
    or VSFEEL_FOREIGN_DEVICE=0."""
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    plugin_path = vs.core.vsfeel.plugin_path
    script = f"""
import os, sys, numpy as np, vapoursynth as vs
sys.path.insert(0, {tests_dir!r})
from conftest import source_clip
core = vs.core
if not hasattr(core, "vsfeel"):
    core.std.LoadPlugin({plugin_path!r})
src = source_clip()
gray = src.resize.Point(format=vs.GRAY16).std.GPUUpload()
yuv = src.resize.Point(format=vs.YUV420P16).std.GPUUpload()
large = core.vsfeel.NNEDI3(gray, field=1, nsize=0, nns=4, qual=2, pscrn=4).std.GPUDownload()
n3q2 = core.vsfeel.NNEDI3(gray, field=1, nsize=0, nns=3, qual=2, pscrn=4).std.GPUDownload()
n3q1 = core.vsfeel.NNEDI3(gray, field=1, nsize=0, nns=3, qual=1, pscrn=4).std.GPUDownload()
small = core.vsfeel.NNEDI3(gray, field=1).std.GPUDownload()
based = core.vsfeel.BasedAA(gray).std.GPUDownload()
yuv_p0 = core.vsfeel.NNEDI3(yuv, field=1, nsize=0, nns=4, qual=2, pscrn=4, planes=[0]).std.GPUDownload()
yuv_p12 = core.vsfeel.NNEDI3(yuv, field=1, nsize=0, nns=4, qual=2, pscrn=4, planes=[1, 2]).std.GPUDownload()
f_large = np.asarray(large.get_frame(11)[0], dtype=np.int32)
f_n3q2 = np.asarray(n3q2.get_frame(11)[0], dtype=np.int32)
f_n3q1 = np.asarray(n3q1.get_frame(11)[0], dtype=np.int32)
f_small = np.asarray(small.get_frame(11)[0], dtype=np.int32)
f_based = np.asarray(based.get_frame(11)[0], dtype=np.int32)
f_p0 = yuv_p0.get_frame(11)
f_p12 = yuv_p12.get_frame(11)
orig_yuv = yuv.std.GPUDownload().get_frame(11)
np.testing.assert_array_equal(np.asarray(f_p0[1]), np.asarray(orig_yuv[1]))
np.testing.assert_array_equal(np.asarray(f_p12[0]), np.asarray(orig_yuv[0]))
np.savez(
    os.environ["OUT_NPZ"],
    large=f_large,
    n3q2=f_n3q2,
    n3q1=f_n3q1,
    small=f_small,
    based=f_based,
)
"""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        exact_path = os.path.join(tmp, "exact.npz")
        default_path = os.path.join(tmp, "default.npz")
        fb_path = os.path.join(tmp, "fb.npz")

        base = {k: v for k, v in os.environ.items() if k != "VSFEEL_NNEDI3_COOPVEC"}
        base["VSFEEL_DEBUG"] = "1"
        r_exact = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=base | {"VSFEEL_NNEDI3_COOPVEC": "0", "OUT_NPZ": exact_path},
        )
        assert r_exact.returncode == 0, r_exact.stderr[-2000:]
        assert " coopvec=1" not in r_exact.stderr, r_exact.stderr[-2000:]

        r_def = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=base | {"OUT_NPZ": default_path},
        )
        assert r_def.returncode == 0, r_def.stderr[-2000:]

        r_fb = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=base | {"VSFEEL_FOREIGN_DEVICE": "0", "OUT_NPZ": fb_path},
        )
        assert r_fb.returncode == 0, r_fb.stderr[-2000:]
        assert " foreign=1 " not in r_fb.stderr, r_fb.stderr[-2000:]

        exact = np.load(exact_path)
        cv = np.load(default_path)
        fb = np.load(fb_path)
        large_diff = np.abs(cv["large"] - exact["large"])
        n3q2_diff = np.abs(cv["n3q2"] - exact["n3q2"])
        n3q1_diff = np.abs(cv["n3q1"] - exact["n3q1"])
        small_diff = np.abs(cv["small"] - exact["small"])
        based_diff = np.abs(cv["based"] - exact["based"])

        if " foreign=1 coopvec=1" in r_def.stderr:
            # Large networks took the foreign tensor-core path by default and
            # stay within the measured bounds (79 u16 codes max, ~0.44 mean).
            assert 0 < large_diff.max() <= 100, f"large max={large_diff.max()}"
            assert large_diff.mean() <= 1.0, f"large mean={large_diff.mean()}"
            assert 0 < n3q2_diff.max() <= 100, f"n3q2 max={n3q2_diff.max()}"
            assert n3q2_diff.mean() <= 1.0, f"n3q2 mean={n3q2_diff.mean()}"
            assert based_diff.max() <= 200, f"based max={based_diff.max()}"
            # Smaller networks stay on the core device and match f32 exactly.
            assert "nsize=0 nns=3 qual=1 pscrn=4 foreign=0 coopvec=0" in r_def.stderr
            assert "nsize=6 nns=1 qual=1 pscrn=2 foreign=0 coopvec=0" in r_def.stderr
            assert n3q1_diff.max() == 0, f"n3q1 max={n3q1_diff.max()}"
            assert small_diff.max() == 0, f"small max={small_diff.max()}"
            # Disabling the foreign device returns exact f32 output.
            assert np.array_equal(fb["large"], exact["large"])
        elif " foreign=0 coopvec=1" in r_def.stderr:
            assert 0 < large_diff.max() <= 100
            assert large_diff.mean() <= 1.0
        else:
            assert large_diff.max() == 0
            assert n3q2_diff.max() == 0
            assert small_diff.max() == 0


def test_nnedi3_pscrn0_within_1lsb(clip_gray16):
    """pscrn=0 forces every pixel through the predictor (serial accumulation
    vs the reference's subgroup reductions): allow 1 LSB."""
    payload = _ref_compare("gray16", (0, 11), {"pscrn": 0})
    assert payload["maxdiff"] <= 1


def test_nnedi3_field_gt1_matches_reference(clip_gray16):
    for field in (2, 3):
        payload = _ref_compare("gray16", (0, 1, 24, 47), {"field": field})
        assert payload["num_frames"] == 48
        assert payload["maxdiff"] <= 1


def test_nnedi3_dh_matches_reference(clip_gray16):
    payload = _ref_compare("gray16", (0, 11, 23), {"dh": True})
    assert payload["height"] == 2 * HEIGHT
    assert payload["maxdiff"] <= 1


def _yuv420p16():
    return source_clip().resize.Point(format=vs.YUV420P16)


def test_nnedi3_yuv_matches_reference():
    yuv = _yuv420p16()
    assert yuv.format.color_family == vs.YUV
    # dh doubles the luma height; the chroma writers have to cover the whole
    # (2*h) >> subSamplingH plane, last row included.
    for kwargs in ({}, {"planes": [0]}, {"planes": [1, 2]}, {"nsize": 0}, {"dh": True}):
        payload = _ref_compare("yuv420p16", (0, 11), kwargs)
        assert payload["maxdiff"] <= 1, kwargs


# ---------------------------------------------------------------------------
# Reference agreement, float32 (bit-exact floats on configs tried)
# ---------------------------------------------------------------------------

REFERENCE_CASES_F32 = [
    {},
    {"pscrn": 0},
    {"pscrn": 1},
    {"qual": 2},
    {"etype": 1},
    {"nsize": 0},
    {"nns": 4},
    {"nsize": 0, "nns": 4},
    {"nsize": 5, "nns": 4},
    {"field": 0},
    # float-path gaps: field 2/3 and dh (u16 only before)
    {"field": 2},
    {"field": 3},
    {"dh": True},
]


@pytest.mark.parametrize(
    "clip, kwargs",
    [
        *(("grays", k) for k in REFERENCE_CASES_F32),
        # A flat window beside an edge: 0.15% under the variance below which the
        # mean is returned, so the edge must not leak into it from its neighbours.
        ("grays_dither_edge", {"nsize": 0, "nns": 4, "qual": 2}),
    ],
    ids=str,
)
def test_nnedi3_matches_reference_f32(clip_grays, clip, kwargs):
    """Two roundings of one sum: against an f64 evaluation the worst sample is
    1.1e-6 off here and 1.0e-6 off in the reference (measured 1.4e-6 apart)."""
    payload = _ref_compare(clip, (0, 11), kwargs)
    assert payload["maxdiff"] <= 2e-6, kwargs


# ---------------------------------------------------------------------------
# Reference agreement, float16
# ---------------------------------------------------------------------------
#
# Half is an io width: the kernels run the f32 arithmetic and round once on
# store. nnedi3vk's f16 kernel accumulates in half instead, so the distance to it
# is mostly its own error; the f32 path over the same samples is the tight oracle.

REFERENCE_CASES_F16 = [
    {},
    {"pscrn": 0},
    {"pscrn": 1},
    {"pscrn": 3},
    {"pscrn": 4},
    {"qual": 2},
    {"etype": 1},
    {"qual": 2, "etype": 1},
    {"nsize": 0},
    {"nsize": 3},
    {"nsize": 6},
    {"nns": 0},
    {"nns": 2},
    {"nns": 4},
    {"field": 0},
    {"field": 2},
    {"field": 3},
    {"dh": True},
]


@pytest.mark.parametrize(
    "kwargs", REFERENCE_CASES_F16, ids=[str(sorted(k.items())) for k in REFERENCE_CASES_F16]
)
def test_nnedi3_matches_reference_f16(clip_grayh, kwargs):
    """Within the reference's own f16 error plus our one half step."""
    payload = _ref_compare("grayh", (0, 11, 23), kwargs)
    assert payload["maxdiff"] <= F16_REFERENCE_MAX, kwargs


# The device-independent half of the oracle: f16 in/out against the f32 path
# on *identical* input values. The half clip is built first and the f32 clip is
# widened from it (exact), because a half clip rounded from an f32 one carries
# different samples and the window normalization amplifies that by 1/std — the
# comparison then measures the input rounding, not the arithmetic.
_F16_VS_F32_SCRIPT = (
    COMPARE_PRELUDE
    + r"""
import json
import sys

import vapoursynth as vs

core = vs.core
src = core.bs.VideoSource(sys.argv[1])
src = core.std.Trim(src, first=0, length=int(sys.argv[3]))
gray = core.std.ShufflePlanes(src, 0, vs.GRAY)
g16 = core.fmtc.bitdepth(gray, bits=16, fulls=True, fulld=True)
half = core.resize.Point(core.fmtc.bitdepth(g16, bits=32, fulls=True, fulld=True),
                         format=vs.GRAYH)
f32 = core.resize.Point(half, format=vs.GRAYS)
params = json.loads(sys.argv[2])
frames = (0, 11, 23)


def run(clip):
    node = cpu_node(core.vsfeel.NNEDI3(clip, **params))
    dt = np.float16 if clip.format.bits_per_sample == 16 else np.float32
    return {n: read_plane(node.get_frame(n), 0, dt).astype(np.float64) for n in frames}


try:
    ref = run(f32)
except Exception as exc:
    print("VSFEEL fail: f32 side: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(3)
print("REF ok", flush=True)

try:
    got = run(half)
except Exception as exc:
    print("VSFEEL fail: %s: %s" % (type(exc).__name__, exc), flush=True)
    raise SystemExit(3)

worst = max(float(np.abs(got[n] - ref[n]).max()) for n in frames)
print("RESULT " + json.dumps({"maxdiff": worst}), flush=True)
"""
)


def _f16_vs_f32(kwargs):
    """Run the vsfeel-only f16-vs-f32 oracle.

    Both sides are vsfeel, so a subprocess that cannot materialise the f32 side
    is a failure here, not a missing external reference to skip.
    """
    try:
        return run_compare_subprocess(
            _F16_VS_F32_SCRIPT,
            [CLIP_PATH, json.dumps(dict(kwargs, field=1)), str(CLIP_FRAMES)],
        )
    except ReferenceUnavailable as exc:
        raise AssertionError(f"the f32 side of the f16 oracle failed: {exc}") from exc


@pytest.mark.parametrize(
    "kwargs", [{}, {"pscrn": 0}, {"nsize": 3}, {"dh": True}], ids=lambda k: str(sorted(k.items()))
)
def test_nnedi3_f16_matches_f32_path(kwargs):
    """f16 io with f32 arithmetic is the f32 path within one half step."""
    payload = _f16_vs_f32(kwargs)
    assert payload["maxdiff"] <= F16_STEP, kwargs


def test_nnedi3_f16_field_gt1_matches_reference(clip_grayh):
    for field in (2, 3):
        payload = _ref_compare("grayh", (0, 1, 24, 47), {"field": field})
        assert payload["num_frames"] == 48
        assert payload["maxdiff"] <= F16_REFERENCE_MAX


def test_nnedi3_f16_yuv_matches_reference(clip_yuv420ps):
    yuv = vs.core.resize.Point(clip_yuv420ps, format=vs.YUV420PH)
    assert yuv.format.id == vs.YUV420PH
    # dh doubles the luma height; the chroma writers have to cover the whole
    # (2*h) >> subSamplingH plane, last row included.
    for kwargs in ({}, {"planes": [0]}, {"planes": [1, 2]}, {"nsize": 0}, {"dh": True}):
        payload = _ref_compare("yuv420ph", (0, 11), kwargs)
        assert payload["maxdiff"] <= F16_REFERENCE_MAX, kwargs


# ---------------------------------------------------------------------------
# Determinism / stream count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [16, 32])
def test_nnedi3_deterministic(clip_grays, clip_gray16, bits):
    clip = clip_gray16 if bits == 16 else clip_grays
    a = _run(clip, nsize=0)
    b = _run(clip, nsize=0)
    for n in (0, 11, 23):
        fa, fb = a.get_frame(n), b.get_frame(n)
        if bits == 16:
            d = _plane(fa, 0, WIDTH, HEIGHT).astype(np.int32) - _plane(fb, 0, WIDTH, HEIGHT).astype(
                np.int32
            )
        else:
            d = frame_to_ndarray(fa) - frame_to_ndarray(fb)
        assert np.abs(d).max() == 0, f"nondeterministic output at frame {n}"


def test_nnedi3_parallel_load_consistent(clip_gray16):
    ref = _run(clip_gray16)
    got = eval_parallel(_run, clip_gray16)
    for n in range(clip_gray16.num_frames):
        expect = _plane(ref.get_frame(n), 0)
        assert np.abs(got[n].astype(np.int32) - expect.astype(np.int32)).max() == 0, (
            f"parallel/serial mismatch at frame {n}"
        )


def test_nnedi3_f16_deterministic(clip_grayh):
    a = _run(clip_grayh, nsize=0)
    b = _run(clip_grayh, nsize=0)
    for n in (0, 11, 23):
        d = _plane(a.get_frame(n), 0).astype(np.float64) - _plane(b.get_frame(n), 0).astype(
            np.float64
        )
        assert np.abs(d).max() == 0, f"nondeterministic f16 output at frame {n}"


def test_nnedi3_f16_parallel_load_consistent(clip_grayh):
    """The packed half kernel's shared tile and subgroup reductions must not
    depend on how many frames are in flight."""
    ref = _run(clip_grayh)
    got = eval_parallel(_run, clip_grayh)
    for n in range(clip_grayh.num_frames):
        expect = _plane(ref.get_frame(n), 0)
        assert np.abs(got[n].astype(np.float64) - expect.astype(np.float64)).max() == 0, (
            f"f16 parallel/serial mismatch at frame {n}"
        )


# ---------------------------------------------------------------------------
# Frame geometry / properties
# ---------------------------------------------------------------------------


def test_nnedi3_field_gt1_doubles_frames(clip_gray16):
    out = _run(clip_gray16, field=3)
    assert out.num_frames == 2 * clip_gray16.num_frames
    assert out.fps_num * clip_gray16.fps_den == 2 * clip_gray16.fps_num * out.fps_den


def test_nnedi3_dh_doubles_height(clip_gray16):
    out = _run(clip_gray16, dh=True)
    assert out.height == 2 * clip_gray16.height
    assert out.width == clip_gray16.width


def test_nnedi3_output_props_progressive(clip_gray16):
    clip = vs.core.std.SetFrameProp(clip_gray16, prop="_Field", intval=1)
    out = _run(clip, field=3)
    props = out.get_frame(1).props
    assert props["_FieldBased"] == 0
    assert "_Field" not in props


def test_nnedi3_kept_lines_copied(clip_gray16):
    """Lines the filter keeps must equal the source field rows exactly.
    Progressive content with field=1 keeps parity 0 (even output lines)."""
    out = _run(clip_gray16, field=1)
    for n in (0, 7):
        s = _plane(clip_gray16.get_frame(n), 0, WIDTH, HEIGHT)
        o = _plane(out.get_frame(n), 0, WIDTH, HEIGHT)
        assert np.abs(o[0::2].astype(np.int32) - s[0::2].astype(np.int32)).max() == 0


def test_nnedi3_changes_noise_u16(clip_gray16):
    """The interpolated rows must actually alter the noise input.

    ``isfinite(uint16)`` cannot fail and the reference comparison skips when
    nnedi3vk is absent, so this is the invariant that fails for an identity
    implementation.
    """
    out = _run(clip_gray16, field=1)
    assert_changes_on_clip(out, clip_gray16, what="NNEDI3")


def test_nnedi3_preserves_frame_props(clip_gray16):
    """field=1 keeps the duration while tagging the output progressive."""
    assert_preserves_frame_props(_run, clip_gray16, field=1)


# --- f16 geometry / properties, mirroring the u16 and f32 cases above -------


def test_nnedi3_f16_field_gt1_doubles_frames(clip_grayh):
    out = _run(clip_grayh, field=3)
    assert out.num_frames == 2 * clip_grayh.num_frames
    assert out.fps_num * clip_grayh.fps_den == 2 * clip_grayh.fps_num * out.fps_den


def test_nnedi3_f16_dh_doubles_height(clip_grayh):
    out = _run(clip_grayh, dh=True)
    assert out.height == 2 * clip_grayh.height
    assert out.width == clip_grayh.width


def test_nnedi3_f16_output_props_progressive(clip_grayh):
    out = _run(clip_grayh, field=3)
    props = out.get_frame(1).props
    assert props["_FieldBased"] == 0
    assert "_Field" not in props


def test_nnedi3_f16_kept_lines_copied(clip_grayh):
    """Kept lines are raw plane copies in every io variant, so a half clip's
    kept rows must come back bit-identical (the packed predictor never touches
    them)."""
    out = _run(clip_grayh, field=1)
    for n in (0, 7):
        s = _plane(clip_grayh.get_frame(n), 0)
        o = _plane(out.get_frame(n), 0)
        assert np.abs(o[0::2].astype(np.float64) - s[0::2].astype(np.float64)).max() == 0


def test_nnedi3_f16_changes_noise(clip_grayh):
    out = _run(clip_grayh, field=1)
    assert_changes_on_clip(out, clip_grayh, what="NNEDI3 f16")


def test_nnedi3_f16_preserves_frame_props(clip_grayh):
    assert_preserves_frame_props(_run, clip_grayh, field=1)


def test_nnedi3_f16_accepts_half(clip_grayh):
    """A half clip keeps its own format: a u16 kernel fed half samples would
    reinterpret the bit patterns (or an f32 kernel would read two samples per
    element), so the format id is part of the contract."""
    out = _run(clip_grayh, field=1)
    assert out.format.id == clip_grayh.format.id
    assert out.format.sample_type == vs.FLOAT
    assert out.format.bits_per_sample == 16


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_nnedi3_requires_field(clip_gray16):
    """`field` is a required argument (EEDI3 does the same).

    It used to be registered as optional but read with a null error pointer,
    so omitting it took VapourSynth's VS_FATAL_ERROR path (`fprintf` +
    `std::terminate`): the process died (SIGABRT) and Python could not catch
    it. It must now raise a normal, catchable vs.Error.
    """
    with pytest.raises(vs.Error):
        vs.core.vsfeel.NNEDI3(clip_gray16)


def test_nnedi3_rejects_8bit(clip_gray8):
    with pytest.raises(vs.Error):
        _run(clip_gray8).get_frame(0)


def test_nnedi3_rejects_bad_field(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, field=4)


def test_nnedi3_rejects_dh_with_field_gt1(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, field=3, dh=True)


def test_nnedi3_rejects_bad_nsize(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, nsize=7)


def test_nnedi3_rejects_bad_nns(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, nns=5)


def test_nnedi3_rejects_bad_qual(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, qual=3)


def test_nnedi3_rejects_bad_etype(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, etype=2)


def test_nnedi3_rejects_bad_pscrn(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, pscrn=5)


def test_nnedi3_rejects_bad_planes(clip_gray16):
    with pytest.raises(vs.Error):
        _run(clip_gray16, planes=[0, 0])
    with pytest.raises(vs.Error):
        _run(clip_gray16, planes=[3])


def test_nnedi3_rejects_dh_planes_subset(clip_yuv420p16):
    """dh doubles every plane, so a skipped plane would have no interpolated
    rows. EEDI3 rejects this too; zero-filling the missing rows is not a valid
    output."""
    with pytest.raises(vs.Error, match="requires every plane"):
        _run(clip_yuv420p16, field=1, dh=1, planes=[0])


def test_nnedi3_rejects_odd_height(clip_gray16):
    odd = clip_gray16.std.Crop(bottom=1)
    with pytest.raises(vs.Error):
        _run(odd).get_frame(0)


def test_nnedi3_rejects_dh_over_int32_height():
    """dh doubles vi_out.height, an int, so it has to refuse heights past
    INT32_MAX/2 *before* the multiply (the geometry check only fires after the
    signed overflow). BlankClip builds the node without allocating the frame,
    so the guard is exercised at creation. The message is asserted because a
    wrapped height would otherwise still be rejected, with a different error.
    """
    clip = vs.core.std.BlankClip(width=1, height=1 << 30, format=vs.GRAY16, length=1)
    with pytest.raises(vs.Error, match="too tall"):
        vs.core.vsfeel.NNEDI3(clip, field=1, dh=True)


def test_nnedi3_staged_input_matches_the_in_place_path(clip_yuv420p16, monkeypatch):
    """Staging the source must not move a code."""
    monkeypatch.setenv("VSFEEL_NNEDI3_COOPVEC", "0")
    params = dict(field=3, nsize=0, nns=4, qual=2)
    arms = {}
    for name, stage in (("in_place", "0"), ("whole_plane", "1")):
        monkeypatch.setenv("VSFEEL_NNEDI3_STAGE", stage)
        arms[name] = _run(clip_yuv420p16, **params)
    monkeypatch.delenv("VSFEEL_NNEDI3_STAGE", raising=False)
    for n in (0, 7, 23):
        frames = {name: clip.get_frame(n) for name, clip in arms.items()}
        for p in range(frames["in_place"].format.num_planes):
            want = _plane(frames["in_place"], p)
            for name, frame in frames.items():
                assert np.array_equal(_plane(frame, p), want), (n, p, name)
