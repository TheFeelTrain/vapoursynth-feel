"""Unit tests for core.vsfeel.Deband.

The oracle is ``placebo.Deband``, whose libplacebo shader this filter ports
formula for formula. Two things keep the comparison from being exact, and both
are measured rather than assumed:

* The reference samples its four taps through a rasterizer: the interpolated
  position jitters slightly below the exact texel coordinate, so on a fraction of
  iterations a tap lands on a neighbouring texel. That divergence is the
  reference's, it scales with ``iterations``, and it is what the published
  per-parameter bounds below are set from.
* The reference's UNORM16 render target converts an f32 result to codes with one
  more bit of precision than the shader has (see ``unorm_tie_up`` in
  src/deband.comp). The store reproduces that exactly; the *load* cannot, because
  the exact quotient needs the residual of a product that the shader compiler
  reassociates away, so ~0.8% of the 65536 codes enter the kernel one ulp low.
  That is worth one code on the grain-only path (measured 20 of 230400 samples)
  and is bounded by the same per-parameter rows.

The reference also seeds its PRNG from libplacebo's dispatch index, which counts
*planes dispatched*, not frames: frame ``n`` gets ``(n * planes + rank) & 0xFF``
only when the frames are pulled in order from zero. Every comparison below
therefore requests consecutive frames starting at frame 0, which is also what
vspipe does.

Run from the repository root:  tools/test.sh tests/test_deband.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    CLIP_FRAMES,
    F16_STEP,
    assert_preserves_frame_props,
    cpu_node,
    eval_parallel,
    plane as _plane,
    reference_compare,
    reference_spec,
)

# (kwargs, bound on the fraction of samples that differ)
#
# Measured against placebo.Deband over frames 0-3 of the committed 640x360
# fixture (GRAY16), as the share of samples differing from the reference by any
# amount; the bound is roughly 4x the measurement, so a structural break (a wrong
# seed, tap or rounding order moves ~50-100% of samples) fails while the
# reference's own rasterizer divergence does not.
#
#   defaults          0.0063%      iterations=8   0.70%      iterations=32  0.91%
#   iterations=2      0.0209%
#   iterations=3      0.0277%
#   grain only        0.0056%  (every difference exactly 1 code)
U16_CASES = [
    ({}, 2e-3),
    ({"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}, 2e-3),
    ({"iterations": 3, "threshold": 20.0, "radius": 32.0, "grain": 8.0}, 2e-3),
    ({"iterations": 0, "threshold": 3.0, "radius": 16.0, "grain": 20.0}, 1e-3),
    ({"iterations": 8, "threshold": 50.0, "radius": 48.0, "grain": 16.0}, 3e-2),
    ({"iterations": 32, "threshold": 100.0, "radius": 64.0, "grain": 32.0}, 4e-2),
]

# Half and float are graded the same way, in fractions of the peak. Measured
# 0.0077% and 0.0005% at the defaults, 0.010% and 0.0059% at three rounds.
F16_CASES = [
    ({}, 2e-3),
    ({"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}, 2e-3),
    ({"iterations": 3, "threshold": 20.0, "radius": 32.0, "grain": 8.0}, 2e-3),
]
F32_CASES = [
    ({}, 1e-3),
    ({"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}, 1e-3),
    ({"iterations": 3, "threshold": 20.0, "radius": 32.0, "grain": 8.0}, 1e-3),
]

# Consecutive frames from zero: the reference's dispatch-index seed (module
# docstring) only lines up with the frame number when nothing is skipped.
FRAMES = (0, 1, 2)


def _run(clip, **kwargs):
    """Deband as a clip the test can read pixels from.

    Under the R80 GPU API the filter takes and returns ``vnode:gpu`` frames, so a
    CPU clip is auto-uploaded by the core and the output downloaded before the
    host reads it (see conftest.cpu_node).
    """
    return cpu_node(vs.core.vsfeel.Deband(clip, **kwargs))


def _px(node, p=0, n=0, dtype=np.uint16):
    return _plane(node.get_frame(n), p, dtype=dtype)


def _ref_planes(clip):
    """placebo's plane argument is a bit mask, vsfeel's a list."""
    return (1 << clip.format.num_planes) - 1


def _compare(clip, kwargs, bound, planes=None, kind="gray16"):
    """Fraction of samples differing from placebo.Deband, against ``bound``."""
    spec = reference_spec(
        "placebo",
        "Deband",
        kind,
        frames=FRAMES,
        kwargs=dict(kwargs),
        ref_kwargs={"planes": _ref_planes(clip)},
        planes=planes,
    )
    payload = reference_compare(spec)
    assert payload["ndiff_frac"] <= bound, f"{kwargs}: {payload}"


# ---------------------------------------------------------------------------
# Reference comparison
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs,bound", U16_CASES, ids=[f"u16-{i}" for i in range(len(U16_CASES))])
def test_agrees_with_placebo_u16(clip_gray16, kwargs, bound):
    """The u16 path reproduces placebo on the fixture's real grain."""
    _compare(clip_gray16, kwargs, bound)


@pytest.mark.parametrize("kwargs,bound", F16_CASES, ids=[f"f16-{i}" for i in range(len(F16_CASES))])
def test_agrees_with_placebo_f16(clip_grayh, kwargs, bound):
    """The half path widens exactly, computes in f32 and truncates on store."""
    _compare(clip_grayh, kwargs, bound, kind="grayh")


@pytest.mark.parametrize("kwargs,bound", F32_CASES, ids=[f"f32-{i}" for i in range(len(F32_CASES))])
def test_agrees_with_placebo_f32(clip_grays, kwargs, bound):
    """The f32 path is the reference's own float pipeline."""
    _compare(clip_grays, kwargs, bound, kind="grays")


def test_grain_only_agrees_to_one_code(clip_gray16):
    """With no rounds the output is the sample plus grain: a tight pin.

    This is the one configuration where nothing feeds back through a tap, so
    every difference from the reference must be the UNORM conversion itself,
    which is worth at most one code.
    """
    kwargs = {"iterations": 0, "grain": 20.0}
    spec = reference_spec(
        "placebo",
        "Deband",
        "gray16",
        frames=FRAMES,
        kwargs=kwargs,
        ref_kwargs={"planes": 1},
        diff_tol=0.5,
    )
    payload = reference_compare(spec)
    assert payload["maxdiff"] <= 1.0, payload


@pytest.mark.parametrize("kind,fixture", [("yuv420p16", "clip_yuv420p16")])
def test_agrees_with_placebo_color(request, kind, fixture):
    """Every plane is compared on its own lattice, subsampled chroma included."""
    clip = request.getfixturevalue(fixture)
    kwargs = {"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}
    _compare(clip, kwargs, 2e-3, kind=kind)


def test_agrees_with_placebo_rgb(clip_rgbs):
    """RGB planes are three independent full-size planes, not a joint filter."""
    kwargs = {"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}
    _compare(clip_rgbs, kwargs, 2e-3, kind="rgbs")


def test_chroma_planes_only_match_placebo(clip_yuv420p16):
    """A subset of planes is processed on its own rank and the rest copied."""
    kwargs = {"iterations": 2, "threshold": 10.0, "radius": 16.0, "grain": 4.0}
    _compare(clip_yuv420p16, kwargs, 2e-3, planes=[1, 2], kind="yuv420p16")


# ---------------------------------------------------------------------------
# Self-consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture,dtype",
    [
        ("clip_gray16", np.uint16),
        ("clip_grayh", np.float16),
        ("clip_grays", np.float32),
    ],
)
def test_zero_rounds_and_grain_is_a_copy(request, fixture, dtype):
    """iterations=0, grain=0 has nothing to blend: the plane must be untouched."""
    clip = request.getfixturevalue(fixture)
    out = _run(clip, iterations=0, threshold=0.0, radius=0.0, grain=0.0)
    for n in (0, 11):
        assert np.array_equal(_px(out, 0, n, dtype), _px(clip, 0, n, dtype)), f"{fixture} frame {n}"


def test_staged_input_matches_the_in_place_path(clip_gray16, monkeypatch):
    """The per-frame staging copy may not move a sample.

    Staging defaults on for NVIDIA and off elsewhere, so on this box the copy is
    only ever exercised when a test forces it; both arms are pinned here.
    """
    monkeypatch.setenv("VSFEEL_DEBAND_STAGE", "0")
    in_place = _run(clip_gray16, iterations=2, threshold=10.0)
    monkeypatch.setenv("VSFEEL_DEBAND_STAGE", "1")
    staged = _run(clip_gray16, iterations=2, threshold=10.0)
    monkeypatch.delenv("VSFEEL_DEBAND_STAGE", raising=False)
    for n in (0, 11):
        assert np.array_equal(_px(in_place, 0, n), _px(staged, 0, n)), f"frame {n}"


def test_unprocessed_planes_are_copied_verbatim(clip_yuv420p16):
    """Planes outside ``planes`` ride along from the source frame unchanged."""
    out = _run(clip_yuv420p16, planes=[1])
    for p in (0, 2):
        for n in (0, 7):
            assert np.array_equal(_px(out, p, n), _px(clip_yuv420p16, p, n)), f"plane {p} frame {n}"


def test_grain_moves_with_the_frame(clip_gray16):
    """The seed advances per frame, so the grain pattern is not frozen.

    The reference seeds this from its dispatch index ((frame * planes + rank) &
    0xFF); a filter that dropped the frame term would make every frame's grain
    identical, which is invisible in a single-frame comparison.
    """
    out = _run(clip_gray16, iterations=0, grain=400.0)
    a = _px(out, 0, 0).astype(np.int64)
    b = _px(out, 0, 1).astype(np.int64)
    src = _px(clip_gray16, 0, 0).astype(np.int64)
    assert not np.array_equal(a, b), "grain is identical on consecutive frames"
    # Neither frame is rescaled: grain 400 means +-0.2 of the peak either way.
    assert np.abs(a - src).max() <= 13108


def test_per_plane_parameters_are_independent(clip_yuv420p16):
    """Each plane's rounds and grain apply to that plane alone.

    The references take one value for all planes, so this is self-consistency:
    planes 0 and 2 ask for zero rounds and zero grain, which is exactly a copy,
    while plane 1 is debanded.
    """
    out = _run(
        clip_yuv420p16,
        iterations=[0, 2, 0],
        threshold=[3.0, 30.0, 3.0],
        radius=[16.0, 32.0, 16.0],
        grain=[0.0, 0.0, 0.0],
    )
    for p in (0, 2):
        assert np.array_equal(_px(out, p, 0), _px(clip_yuv420p16, p, 0)), (
            f"plane {p} should be a copy"
        )
    assert not np.array_equal(_px(out, 1, 0), _px(clip_yuv420p16, 1, 0)), "plane 1 was not debanded"


@pytest.mark.parametrize(
    "fixture,dtype",
    [
        ("clip_gray16", np.uint16),
        ("clip_grayh", np.float16),
        ("clip_grays", np.float32),
    ],
)
def test_deterministic(request, fixture, dtype):
    """Two instances produce bit-identical output."""
    clip = request.getfixturevalue(fixture)
    a, b = _run(clip), _run(clip)
    for n in (0, 11):
        assert np.array_equal(_px(a, 0, n, dtype), _px(b, 0, n, dtype)), n


@pytest.mark.parametrize(
    "fixture,dtype",
    [
        ("clip_gray16", np.uint16),
        ("clip_grayh", np.float16),
        ("clip_grays", np.float32),
    ],
)
def test_parallel_load_matches_serial(request, fixture, dtype):
    """The pipelined path (every frame in flight) matches a serial pull."""
    clip = request.getfixturevalue(fixture)
    par = eval_parallel(_run, clip, dtype=dtype)
    ref = _run(clip)
    for n in range(clip.num_frames):
        assert np.array_equal(par[n], _px(ref, 0, n, dtype)), f"frame {n}"


def test_output_is_gpu_resident(clip_gray16):
    """ffGPUOutput: the core must not insert a download for a GPU consumer."""
    node = vs.core.vsfeel.Deband(clip_gray16)
    assert node.gpu_resident


def test_preserves_frame_props(clip_gray16):
    """Frame properties survive the filter, along with the frame count."""
    assert_preserves_frame_props(_run, clip_gray16, frames=(0, 11))
    assert _run(clip_gray16).num_frames == CLIP_FRAMES


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_rejects_8bit_and_10bit(clip_gray8):
    with pytest.raises(vs.Error, match="bitdepth"):
        _run(clip_gray8)
    with pytest.raises(vs.Error, match="bitdepth"):
        _run(vs.core.fmtc.bitdepth(clip_gray8, bits=10))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"iterations": 33}, "iterations"),
        ({"iterations": -1}, "iterations"),
        ({"iterations": [1, 40, 1]}, "iterations"),
        ({"threshold": -1.0}, "threshold"),
        ({"radius": -1.0}, "radius"),
        ({"grain": -1.0}, "grain"),
        ({"threshold": float("inf")}, "threshold"),
        ({"radius": float("nan")}, "radius"),
        ({"planes": [0, 3]}, "plane index out of range"),
        ({"planes": [0, 0]}, "plane specified twice"),
    ],
)
def test_rejects_bad_arguments(clip_gray16, kwargs, match):
    with pytest.raises(vs.Error, match=match):
        vs.core.vsfeel.Deband(clip_gray16, **kwargs)


def test_accepts_a_finite_grain_of_zero(clip_gray16):
    """grain=0 is the reference's "no grain" switch, not an error."""
    out = _run(clip_gray16, iterations=1, grain=0.0)
    assert np.isfinite(_px(out, 0).astype(np.float64)).all()


def test_f16_scalar_bounds(clip_grayh):
    """The stored value stays inside the half range on real content."""
    out = _run(clip_grayh, iterations=3, threshold=100.0, radius=64.0, grain=32.0)
    got = _px(out, 0, 0, np.float16).astype(np.float64)
    assert np.isfinite(got).all()
    assert np.abs(got).max() <= F16_STEP + 1.0
