"""Unit tests for core.vsfeel.NLMeans.

The committed tests/bigbuckbunny_360p_grain.mp4 clip (real 360p content with
baked-in grain) is used as the input. The noise content makes every parameter axis observable: NLM must
actually alter it, and any misindexing of the padded window or sweep tables
shows up as a large diff against the reference implementation.

Half is a storage width in the same f32 pipeline (the window samples are half,
every weight, accumulator and LDS tile stays f32, and the finish store narrows
once), so the f16 sweeps mirror the u16/f32 ones against vszipcl's half output
with a measured half-step bound, and a device-independent oracle pins the half
path to the f32 one on byte-identical input.

Run from the repository root:  tools/test.sh tests/test_nlmeans.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    F16_STEP,
    assert_changes_on_clip,
    assert_grays,
    assert_preserves_frame_props,
    assert_temporal_order_consistent,
    cpu_node,
    eval_parallel,
    max_diff,
    plane as _plane,
    plane_to_ndarray,
    reference_compare,
    reference_or_skip,
    reference_spec,
)

pytestmark = pytest.mark.usefixtures("clip_grays")

H_PARAM = 1.2


def _run(clip, **kwargs):
    """NLMeans as a clip the test can read pixels from.

    Under the R80 GPU API the filter takes and returns ``vnode:gpu`` frames, so
    a CPU clip is auto-uploaded by the core and the output is downloaded before
    the host reads it (see conftest.cpu_node).
    """
    return cpu_node(vs.core.vsfeel.NLMeans(clip, **kwargs))


def _ref_compare(fmt, frames, params, planes=None, guide=None, crop=None):
    """Worst diff vs vszipcl over ``frames`` (subprocess; skips if absent).

    ``fmt`` is a format name understood by ``conftest.REFERENCE_SCRIPT``;
    ``guide`` describes the rclip when the case uses one.
    """
    reference_or_skip("vszipcl", "NLMeans")
    spec = reference_spec(
        "vszipcl",
        "NLMeans",
        fmt,
        frames=frames,
        planes=planes,
        kwargs=params,
        guide=guide,
        guide_kwarg="rclip",
        crop=crop,
    )
    return reference_compare(spec)["maxdiff"]


# --- basic behaviour ---------------------------------------------------------


def test_output_format_and_frames_preserved(clip_grays):
    out = _run(clip_grays, d=0)
    assert out.format.id == clip_grays.format.id
    assert (out.width, out.height) == (clip_grays.width, clip_grays.height)
    assert out.num_frames == clip_grays.num_frames


def test_nlmeans_preserves_frame_props(clip_grays):
    """NLMeans must republish the source frame's properties."""
    assert_preserves_frame_props(_run, clip_grays, d=0)


def test_denoise_changes_output_f32(clip_grays):
    src = clip_grays
    out = _run(src, d=0)
    assert np.abs(_plane(out.get_frame(5), 0) - _plane(src.get_frame(5), 0)).max() > 0.0


def test_higher_h_smooths_more_f32(clip_grays):
    src = clip_grays
    weak = _run(src, d=0, h=0.3)
    strong = _run(src, d=0, h=4.0)
    dw = np.abs(_plane(weak.get_frame(5), 0) - _plane(src.get_frame(5), 0)).max()
    ds = np.abs(_plane(strong.get_frame(5), 0) - _plane(src.get_frame(5), 0)).max()
    assert ds > dw


def test_search_radius_changes_output_f32(clip_grays):
    a1 = _run(clip_grays, d=0, a=1)
    a4 = _run(clip_grays, d=0, a=4)
    assert max_diff(a1, a4, frames=(5,)) > 0.0


def test_patch_size_changes_output_f32(clip_grays):
    s1 = _run(clip_grays, d=0, s=1)
    s3 = _run(clip_grays, d=0, s=3)
    assert max_diff(s1, s3, frames=(5,)) > 0.0


def test_wmode_changes_output_f32(clip_grays):
    w0 = _run(clip_grays, d=0, wmode=0)
    w3 = _run(clip_grays, d=0, wmode=3)
    assert max_diff(w0, w3, frames=(5,)) > 0.0


def test_wref_changes_output_f32(clip_grays):
    w1 = _run(clip_grays, d=0, wref=1.0)
    w0 = _run(clip_grays, d=0, wref=0.0)
    assert max_diff(w1, w0, frames=(5,)) > 0.0


def test_temporal_differs_from_spatial_f32(clip_grays):
    # the noise clip is independent per frame, so a temporal window must
    # produce a different result than spatial-only
    spatial = _run(clip_grays, d=0)
    temporal = _run(clip_grays, d=2)
    assert max_diff(spatial, temporal) > 0.0


# --- f16 basic behaviour -----------------------------------------------------


def test_output_format_and_frames_preserved_f16(clip_grayh):
    """Half in, half out: the format is neither widened nor reinterpreted."""
    out = _run(clip_grayh, d=0)
    assert out.format.id == clip_grayh.format.id
    assert out.format.sample_type == vs.FLOAT
    assert out.format.bits_per_sample == 16
    assert (out.width, out.height) == (clip_grayh.width, clip_grayh.height)
    assert out.num_frames == clip_grayh.num_frames


def test_nlmeans_preserves_frame_props_f16(clip_grayh):
    """The half store narrows pixels, not frame props."""
    assert_preserves_frame_props(_run, clip_grayh, d=0)


def test_denoise_changes_output_f16(clip_grayh):
    src = clip_grayh
    out = _run(src, d=0)
    d = _plane(out.get_frame(5), 0, dtype=np.float16).astype(np.float64) - _plane(
        src.get_frame(5), 0, dtype=np.float16
    ).astype(np.float64)
    assert np.abs(d).max() > 0.0


def test_higher_h_smooths_more_f16(clip_grayh):
    src = clip_grayh
    weak = _run(src, d=0, h=0.3)
    strong = _run(src, d=0, h=4.0)
    dw = np.abs(
        _plane(weak.get_frame(5), 0, dtype=np.float16).astype(np.float64)
        - _plane(src.get_frame(5), 0, dtype=np.float16).astype(np.float64)
    ).max()
    ds = np.abs(
        _plane(strong.get_frame(5), 0, dtype=np.float16).astype(np.float64)
        - _plane(src.get_frame(5), 0, dtype=np.float16).astype(np.float64)
    ).max()
    assert ds > dw


@pytest.mark.parametrize(
    "kwargs_a,kwargs_b",
    [
        ({"a": 1}, {"a": 4}),
        ({"s": 1}, {"s": 3}),
        ({"wmode": 0}, {"wmode": 3}),
        ({"wref": 1.0}, {"wref": 0.0}),
        ({"d": 0}, {"d": 2}),
    ],
    ids=["a", "s", "wmode", "wref", "d"],
)
def test_parameter_changes_output_f16(clip_grayh, kwargs_a, kwargs_b):
    """Every scalar knob must be observable on the half path too."""
    a = _run(clip_grayh, **{"d": 0, **kwargs_a})
    b = _run(clip_grayh, **{"d": 0, **kwargs_b})
    assert max_diff(a, b, frames=(5,)) > 0.0


# --- correctness vs the reference --------------------------------------------

# Parameter sweep vs vszipcl. Tolerance set from measurement: diffs come from
# f32 accumulation order in the weighted average (more taps at larger a/s
# accumulate more), landing at <= 4.4e-6 across all configs and all special
# paths (UV/RGB joint, rclip guide, cropped stride, a=64, d=16); the rest of
# the surface is <= 1e-6. The bound keeps 2.3x headroom over the worst
# measurement while still catching real misindexing (O(0.1..1) errors) and a
# return of the reduced-precision weight ring (which measured 2.1e-3 at a=64).
NLMEANS_REF_TOL = 1e-5

# Half vs vszipcl's half output: both sides run the same f32 weight/accumulator
# math and narrow once at the finish store, so the residual is the f32
# accumulation order (bounded by NLMEANS_REF_TOL) surfaced as discrete half
# steps wherever a value lands on a rounding tie. Measured over the whole f16
# surface (47 cases): one step everywhere, 4.88e-4 at |v| in [0.5, 1), except
# the RGB joint case at 9.77e-4. That is still one step, in the [1, 2) binade:
# the RGB fixture's Bicubic matrix conversion overshoots the unit peak (max
# 1.11), so its half ulp doubles. The bound keeps 2x headroom over the worst
# measurement, matching tests/test_bilateral.py's F16_TOL.
F16_TOL = 2e-3

REFERENCE_CASES = [
    {},
    {"d": 0},
    {"d": 2},
    {"d": 1, "a": 3, "s": 3, "h": 3.0, "wref": 0.4},
    {"d": 0, "wmode": 1},
    {"d": 0, "wmode": 2, "h": 2.0},
    {"d": 0, "wmode": 3},
    {"d": 0, "a": 1},
    {"d": 0, "a": 4},
    {"d": 0, "s": 1},
    {"d": 0, "s": 8},
    {"d": 0, "h": 0.3},
    {"d": 0, "h": 6.0},
    # No wref=0 entry: the reference's own weighted average is degenerate there
    # and it emits NaN (1533 samples on frame 0 at h=3.0, 53983 at h=1.2; nlm_hip
    # agrees), so there is no oracle to compare against. vsfeel's finiteness and
    # its centre-sample fallback are pinned by the wref0 tests below.
]


@pytest.mark.parametrize("kwargs", REFERENCE_CASES, ids=lambda kw: str(kw))
def test_matches_reference_f32(clip_grays, kwargs):
    worst = _ref_compare("grays", (0, 11, 23), dict(**kwargs))
    assert worst < NLMEANS_REF_TOL, f"max diff vs vszipcl {kwargs}: {worst}"


GRAY16_CASES = [
    {"d": 1},
    {"d": 2},
    {"d": 0, "wmode": 2, "h": 2.0},
    {"d": 0, "wmode": 3},
    {"d": 1, "a": 4},
]


@pytest.mark.parametrize("kwargs", GRAY16_CASES, ids=lambda kw: str(kw))
def test_matches_reference_u16(clip_gray16, kwargs):
    """Integer rounding path: both sides round nearly identical f32 results
    once, so codes differ by at most one step."""
    worst = _ref_compare("gray16", (0, 11, 23), dict(**kwargs))
    assert worst <= 1.0, f"max LSB diff vs vszipcl {kwargs}: {worst}"


# --- f16: half is a storage width in the same f32 pipeline -------------------
#
# The half variant stages the clip's own 2-byte samples (the temporal window is
# half), while every weight, accumulator and LDS tile stays f32 exactly as the
# reference's kernels keep them, and the finish store narrows once with
# OpFConvert's round-to-nearest-even (the reference's vstore_half_rte). So the
# f16 sweeps are the u16/f32 ones on the same content, compared against
# vszipcl's half output within F16_TOL, plus a device-independent oracle that
# pins the half path to the f32 one on byte-identical input.


@pytest.mark.parametrize("kwargs", REFERENCE_CASES, ids=lambda kw: str(kw))
def test_matches_reference_f16(clip_grayh, kwargs):
    """Full parameter sweep on half input vs vszipcl's half output."""
    worst = _ref_compare("grayh", (0, 11, 23), dict(**kwargs))
    assert worst <= F16_TOL, f"max diff vs vszipcl {kwargs}: {worst}"


@pytest.mark.parametrize("kwargs", GRAY16_CASES, ids=lambda kw: str(kw))
def test_matches_reference_f16_u16_cases(clip_grayh, kwargs):
    """The u16 sweep's configs on the half sibling of the same content."""
    worst = _ref_compare("grayh", (0, 11, 23), dict(**kwargs))
    assert worst <= F16_TOL, f"max diff vs vszipcl {kwargs}: {worst}"


# Second, independent implementation (KNLMeansCL's Vulkan port) on the spatial
# surface, where it agrees with vsfeel bit-for-bit at f32 and within 1 LSB at
# u16: a cross-check that the vszipcl agreement is not a shared quirk. Only d=0
# configs - knlmvk's temporal pairing differs (measured 3.7e-2 at d=2, 1.4e-1
# for d=1 a=3 s=3 h=3.0 wref=0.4) and it is that far from vszipcl too, so it is
# not an oracle for the temporal path or for wref=0 (where it is 1.4e-1 from
# vsfeel while vszipcl evaluates 0/0).
KNLMVK_CASES = [
    {"d": 0},
    {"d": 0, "a": 4},
    {"d": 0, "s": 8},
    {"d": 0, "wmode": 2, "h": 2.0},
    {"d": 0, "wmode": 3},
    {"d": 0, "h": 0.3},
]


def _knlmvk_compare(fmt, kwargs, frames=(0, 11, 23)):
    """Worst diff vs knlmvk (subprocess; skips if it is not installed)."""
    reference_or_skip("knlmvk", "KNLMeans")
    spec = reference_spec(
        "knlmvk", "KNLMeans", fmt, frames=frames, kwargs=kwargs, vsfeel_filter="NLMeans"
    )
    return reference_compare(spec)["maxdiff"]


@pytest.mark.parametrize("kwargs", KNLMVK_CASES, ids=lambda kw: str(kw))
def test_spatial_matches_knlmvk_f32(clip_grays, kwargs):
    worst = _knlmvk_compare("grays", dict(**kwargs))
    assert worst <= 1e-6, f"max diff vs knlmvk {kwargs}: {worst}"


@pytest.mark.parametrize("kwargs", KNLMVK_CASES, ids=lambda kw: str(kw))
def test_spatial_matches_knlmvk_u16(clip_gray16, kwargs):
    worst = _knlmvk_compare("gray16", dict(**kwargs))
    assert worst <= 1.0, f"max LSB diff vs knlmvk {kwargs}: {worst}"


@pytest.mark.parametrize("kwargs", KNLMVK_CASES, ids=lambda kw: str(kw))
def test_spatial_matches_knlmvk_f16(clip_grayh, kwargs):
    """knlmvk's half path is the third oracle on the spatial surface."""
    worst = _knlmvk_compare("grayh", dict(**kwargs))
    assert worst <= F16_TOL, f"max diff vs knlmvk {kwargs}: {worst}"


# Positive maxima of the three radii (a=64, s=8, d=16): the m=0..2
# sweep-table variants and run-group boundaries the a<=4 / d<=2 sweep misses.
# Every entry is at the shared NLMEANS_REF_TOL now: the f32 weight ring holds
# the whole surface at <= 4.4e-6 (measured). d=16 with s=8 and a=64 together is
# omitted: it hard-recovers the GPU.
POSITIVE_MAX_CASES = [
    # (kwargs, bound, measured)
    ({"d": 0, "a": 64}, NLMEANS_REF_TOL, 7.2e-7),
    ({"d": 0, "s": 8, "a": 64}, NLMEANS_REF_TOL, 4.2e-7),
    ({"d": 0, "a": 64, "h": 3.0}, NLMEANS_REF_TOL, 4.35e-6),
    ({"d": 0, "s": 8, "a": 64, "h": 3.0}, NLMEANS_REF_TOL, 4.10e-6),
    ({"d": 16}, NLMEANS_REF_TOL, 1.55e-6),
    ({"d": 16, "s": 8}, NLMEANS_REF_TOL, 1.43e-6),
    # d=16 together with a=64 is omitted: it hard-recovers the GPU.
]


@pytest.mark.parametrize(
    "kwargs,bound,measured", POSITIVE_MAX_CASES, ids=[str(kw) for kw, _, _ in POSITIVE_MAX_CASES]
)
def test_matches_reference_positive_maxima_f32(clip_grays, kwargs, bound, measured):
    worst = _ref_compare("grays", (0, 11, 23), dict(**kwargs))
    assert worst < bound, f"max diff vs vszipcl {kwargs}: {worst} (bound {bound}, was {measured})"


POSITIVE_MAX_U16_CASES = [
    # (kwargs, bound, measured codes)
    ({"d": 16}, 1.0, 1),
    ({"d": 16, "s": 8}, 1.0, 1),
    # d=16 with a=64 omitted for the same reason as the f32 list.
    ({"d": 0, "a": 64}, 1.0, 1),
    ({"d": 0, "s": 8, "a": 64}, 1.0, 1),
    ({"d": 0, "a": 64, "h": 3.0}, 1.0, 1),
    ({"d": 0, "s": 8, "a": 64, "h": 3.0}, 1.0, 1),
]


@pytest.mark.parametrize(
    "kwargs,bound,measured",
    POSITIVE_MAX_U16_CASES,
    ids=[str(kw) for kw, _, _ in POSITIVE_MAX_U16_CASES],
)
def test_matches_reference_positive_maxima_u16(clip_gray16, kwargs, bound, measured):
    """u16 mirror: whole output codes, every entry at the 1 LSB floor."""
    worst = _ref_compare("gray16", (0, 11, 23), dict(**kwargs))
    assert worst <= bound, (
        f"max LSB diff vs vszipcl {kwargs}: {worst} (bound {bound}, was {measured})"
    )


# f16 mirror of the positive maxima. The bound is F16_TOL, not a measured
# per-entry number: the residual is the f32 accumulation order surfaced as half
# steps, so a config that measured one step can land on a tie at two.
POSITIVE_MAX_F16_CASES = [kwargs for kwargs, _, _ in POSITIVE_MAX_CASES]


@pytest.mark.parametrize(
    "kwargs", POSITIVE_MAX_F16_CASES, ids=[str(kw) for kw in POSITIVE_MAX_F16_CASES]
)
def test_matches_reference_positive_maxima_f16(clip_grayh, kwargs):
    worst = _ref_compare("grayh", (0, 11, 23), dict(**kwargs))
    assert worst <= F16_TOL, f"max diff vs vszipcl {kwargs}: {worst}"


def test_yuv_default_denises_luma_copies_chroma_f32(clip_yuv420ps):
    src = clip_yuv420ps
    out = _run(src, d=0)
    assert max_diff(out, src, planes=(0,), frames=(5,)) > 0.0
    for p in (1, 2):
        fa = _plane(out.get_frame(5), p)
        fb = _plane(src.get_frame(5), p)
        assert np.array_equal(fa, fb), f"chroma{p} changed"


def test_yuv_default_denises_luma_copies_chroma_u16(clip_yuv420p16):
    """u16 mirror of test_yuv_default_denises_luma_copies_chroma."""
    src = clip_yuv420p16
    out = _run(src, d=0)
    assert max_diff(out, src, planes=(0,), frames=(5,)) > 0.0
    for p in (1, 2):
        fa = _plane(out.get_frame(5), p)
        fb = _plane(src.get_frame(5), p)
        assert np.array_equal(fa, fb), f"chroma{p} changed"
    worst = _ref_compare("yuv420p16", (5,), dict(d=0), planes=(0,))
    assert worst <= 1.0


def test_yuv_default_denises_luma_copies_chroma_f16(clip_yuv420ph):
    """f16 mirror: the half path must pass the chroma planes through bit-exactly
    when channels='Y' is the default."""
    src = clip_yuv420ph
    out = _run(src, d=0)
    assert max_diff(out, src, planes=(0,), frames=(5,)) > 0.0
    for p in (1, 2):
        fa = _plane(out.get_frame(5), p)
        fb = _plane(src.get_frame(5), p)
        assert np.array_equal(fa, fb), f"chroma{p} changed"
    worst = _ref_compare("yuv420ph", (5,), dict(d=0), planes=(0,))
    assert worst <= F16_TOL


def test_yuv_channels_uv_matches_reference_f32(clip_yuv420ps):
    """channels='UV' on a subsampled YUV clip: chroma denoised (subsampled
    lattice), luma passed through bit-exactly."""
    src = clip_yuv420ps
    assert src.format.subsampling_w == 1 and src.format.subsampling_h == 1

    out = _run(src, d=0, channels="UV", h=1.5)
    assert max_diff(out, src, planes=(0,), frames=(5,)) == 0.0
    assert max_diff(out, src, planes=(1, 2), frames=(5,)) > 0.0

    worst = _ref_compare("yuv420ps", (0, 11, 23), dict(d=0, channels="UV", h=1.5), planes=(1, 2))
    assert worst < NLMEANS_REF_TOL


# --- UV (chroma-only, 2-channel) sweep at every depth vs the reference -------
#
# The luma sweeps above only exercise 1 channel; the u16 'UV' path was once
# broken while every other depth/channel-count combination stayed correct, so
# the 2-channel sweep must run at EVERY depth. Parameter list mirrors
# REFERENCE_CASES. Tolerances measured on this clip with the f32 weight ring:
#   - f32: worst 2.4e-7 across the sweep (f32 accumulation order), bound
#     NLMEANS_REF_TOL as for the luma sweep.
#   - u16: worst 1 code (integer rounding + f32 order on the subsampled
#     lattice), i.e. the whole list sits at the 1 LSB floor.

UV_F32_CASES = [
    {"d": 0},
    {"d": 2},
    {"d": 1, "a": 3, "s": 3, "h": 3.0, "wref": 0.4},
    {"d": 0, "wmode": 1},
    {"d": 0, "wmode": 2, "h": 2.0},
    {"d": 0, "wmode": 3},
    {"d": 0, "a": 1},
    {"d": 0, "a": 4},
    {"d": 0, "s": 1},
    {"d": 0, "s": 8},
    {"d": 0, "h": 0.3},
    {"d": 0, "h": 6.0},
    # No wref=0 entry: at f32 vszipcl's chroma path emits non-finite pixels
    # (~16/plane/frame) and a few wild ones on the last frame, so an equality
    # comparison is not meaningful. vsfeel's finiteness is pinned below.
]

UV_U16_CASES = [
    {"d": 0},
    {"d": 2},
    {"d": 1, "a": 3, "s": 3, "h": 3.0, "wref": 0.4},
    {"d": 0, "wmode": 1},
    {"d": 0, "wmode": 2, "h": 2.0},
    {"d": 0, "wmode": 3},
    {"d": 0, "a": 1},
    {"d": 0, "a": 4},
    {"d": 0, "s": 1},
    {"d": 0, "s": 8},
    {"d": 0, "h": 0.3},
    {"d": 0, "h": 6.0},
    # No wref=0 entry, same reason as the luma sweep above (the reference emits
    # non-finite pixels there in both the f32 and the saturated-65535 u16 path).
]

UV_U16_REF_TOL = 1.0


@pytest.mark.parametrize("kwargs", UV_F32_CASES, ids=lambda kw: str(kw))
def test_uv_matches_reference_f32(clip_yuv420ps, kwargs):
    worst = _ref_compare("yuv420ps", (0, 11, 23), dict(channels="UV", **kwargs), planes=(1, 2))
    assert worst < NLMEANS_REF_TOL, f"max diff vs vszipcl {kwargs}: {worst}"


@pytest.mark.parametrize("kwargs", UV_U16_CASES, ids=lambda kw: str(kw))
def test_uv_matches_reference_u16(clip_yuv420p16, kwargs):
    worst = _ref_compare("yuv420p16", (0, 11, 23), dict(channels="UV", **kwargs), planes=(1, 2))
    assert worst <= UV_U16_REF_TOL, f"max LSB diff vs vszipcl {kwargs}: {worst}"


@pytest.mark.parametrize("kwargs", UV_F32_CASES, ids=lambda kw: str(kw))
def test_uv_matches_reference_f16(clip_yuv420ph, kwargs):
    """Half mirror of the chroma-only sweep on the subsampled lattice."""
    worst = _ref_compare("yuv420ph", (0, 11, 23), dict(channels="UV", **kwargs), planes=(1, 2))
    assert worst <= F16_TOL, f"max diff vs vszipcl {kwargs}: {worst}"


ENVELOPE_FRAMES = (0, 11, 23)


def test_wref0_low_h_is_finite_f32(clip_grays):
    """Nothing in the wref=0 envelope may produce 0/0.

    Covers both the exp() ring (wmode 0) and the truncated modes (wmode 1-3,
    whose weights are all exactly 0 for arg >= 1).
    """
    for h in (0.6, 1.0, 1.2):
        for wmode in (0, 1, 2, 3):
            out = _run(clip_grays, d=0, h=h, wmode=wmode, wref=0.0)
            for n in ENVELOPE_FRAMES:
                got = _plane(out.get_frame(n), 0)
                assert np.isfinite(got).all(), f"h={h} wmode={wmode} n={n}"


def test_wref0_low_h_is_finite_uv_f32(clip_yuv420ps):
    """Same guard on the 2-channel path."""
    out = _run(clip_yuv420ps, channels="UV", d=0, wref=0.0)
    for n in ENVELOPE_FRAMES:
        for p in (1, 2):
            assert np.isfinite(_plane(out.get_frame(n), p)).all(), f"n={n} p={p}"


def test_wref0_low_h_is_finite_f16(clip_grayh):
    """Half mirror of the wref=0 envelope (a half store of a 0/0 would be NaN
    exactly as an f32 one)."""
    for h in (0.6, 1.0, 1.2):
        for wmode in (0, 1, 2, 3):
            out = _run(clip_grayh, d=0, h=h, wmode=wmode, wref=0.0)
            for n in ENVELOPE_FRAMES:
                got = _plane(out.get_frame(n), 0, dtype=np.float16)
                assert np.isfinite(got).all(), f"h={h} wmode={wmode} n={n}"


def test_wref0_flushed_ring_returns_centre_sample(clip_grays, clip_gray16, clip_grayh):
    """A fully flushed weight ring must return the centre sample exactly.

    wref=0 with a small h drives every tap's weight below the ring's range
    (wmode 0, measured: bit-exact from h <= 0.1) or truncates every weight to
    zero (wmode 1-3), so the total weight is 0 and the finish must fall back to
    the centre sample instead of evaluating 0/0. The reference cannot bound
    this: vszipcl and nlm_hip both emit NaN in the same regime (1533 samples on
    frame 0 at h=3.0, 53983 at h=1.2), which is why the oracle here is the
    source clip.
    """
    for clip, dt in (
        (clip_grays, np.float32),
        (clip_gray16, np.uint16),
        (clip_grayh, np.float16),
    ):
        for h in (1e-4, 1e-2, 0.1):
            for wmode in (0, 1, 2, 3):
                out = _run(clip, d=0, h=h, wmode=wmode, wref=0.0)
                for n in ENVELOPE_FRAMES:
                    got = _plane(out.get_frame(n), 0, dtype=dt)
                    src = _plane(clip.get_frame(n), 0, dtype=dt)
                    assert np.array_equal(got, src), f"h={h} wmode={wmode} n={n}"


def test_yuv_channels_uv_temporal_matches_reference_f32(clip_yuv420ps):
    worst = _ref_compare("yuv420ps", (0, 11, 23), dict(d=1, channels="UV", h=1.5), planes=(1, 2))
    assert worst < NLMEANS_REF_TOL


def test_yuv444_joint_matches_reference_u16(clip_yuv444p16):
    # joint processing sums distances across three planes before rounding,
    # so the fp divergence reaches two output codes (measured); single-plane
    # paths stay within one
    worst = _ref_compare("yuv444p16", (0, 11, 23), dict(d=0, channels="YUV", h=1.0))
    assert worst <= 2.0


def test_yuv444_joint_matches_reference_f16(clip_yuv444ph):
    """Half mirror of the 3-channel joint YUV path."""
    worst = _ref_compare("yuv444ph", (0, 11, 23), dict(d=0, channels="YUV", h=1.0))
    assert worst <= F16_TOL


def test_rgb_joint_matches_reference_f32(clip_rgbs):
    worst = _ref_compare("rgbs", (0, 11, 23), dict(d=1, h=1.0))
    assert worst < NLMEANS_REF_TOL


def test_rgb_joint_matches_reference_u16(clip_rgb48):
    """u16 mirror of test_rgb_joint_matches_reference (whole codes)."""
    worst = _ref_compare("rgb48", (0, 11, 23), dict(d=1, h=1.0))
    assert worst <= 1.0


def test_rgb_joint_matches_reference_f16(clip_rgbh):
    """Half mirror of the RGB joint path (the luma-weighted RGB distance)."""
    worst = _ref_compare("rgbh", (0, 11, 23), dict(d=1, h=1.0))
    assert worst <= F16_TOL


def test_rclip_self_is_identity_f32(clip_grays):
    src = clip_grays
    plain = _run(src, d=0, h=1.5)
    withref = _run(src, d=0, h=1.5, rclip=src)
    assert max_diff(plain, withref, frames=(5,)) == 0.0


def test_rclip_self_is_identity_u16(clip_gray16):
    """u16 mirror of test_rclip_self_is_identity."""
    src = clip_gray16
    plain = _run(src, d=0, h=1.5)
    withref = _run(src, d=0, h=1.5, rclip=src)
    assert max_diff(plain, withref, frames=(5,)) == 0.0


def test_rclip_self_is_identity_f16(clip_grayh):
    """Half mirror of test_rclip_self_is_identity."""
    src = clip_grayh
    plain = _run(src, d=0, h=1.5)
    withref = _run(src, d=0, h=1.5, rclip=src)
    assert max_diff(plain, withref, frames=(5,)) == 0.0


def test_rclip_guide_matches_reference_f32(clip_grays):
    src = clip_grays
    guide = src.std.BoxBlur(hradius=5, vradius=5)
    mine = _run(src, d=0, h=1.5, rclip=guide)
    plain = _run(src, d=0, h=1.5)
    assert max_diff(mine, plain, frames=(5,)) > 0.0
    worst = _ref_compare(
        "grays",
        (0, 11, 23),
        dict(d=0, h=1.5),
        guide={"kind": "boxblur", "hradius": 5, "vradius": 5},
    )
    assert worst < NLMEANS_REF_TOL


def test_rclip_guide_matches_reference_u16(clip_gray16):
    """u16 mirror of test_rclip_guide_matches_reference (whole codes)."""
    src = clip_gray16
    guide = src.std.BoxBlur(hradius=5, vradius=5)
    mine = _run(src, d=0, h=1.5, rclip=guide)
    plain = _run(src, d=0, h=1.5)
    assert max_diff(mine, plain, frames=(5,)) > 0.0
    worst = _ref_compare(
        "gray16",
        (0, 11, 23),
        dict(d=0, h=1.5),
        guide={"kind": "boxblur", "hradius": 5, "vradius": 5},
    )
    assert worst <= 1.0


@pytest.mark.parametrize("d", [1, 2])
def test_rclip_temporal_matches_reference_early_frames(clip_grays, d):
    """Frames n < d use a shorter window (2*min(d,n)+1 layers), where the
    guide clip's slot table used to be indexed with the full-window stride
    and read past win_slots. Pre-fix diff vs vszipcl was 2.4e-2 (d=1) and
    6.7e-3 (d=2); frames n >= d matched to ~1e-6."""
    worst = _ref_compare(
        "grays",
        (0, 1, 2, 3),
        dict(d=d, h=1.5),
        guide={"kind": "boxblur", "hradius": 5, "vradius": 5},
    )
    assert worst < NLMEANS_REF_TOL, f"max diff vs vszipcl (d={d}): {worst}"


def test_rclip_guide_matches_reference_f16(clip_grayh):
    """Half mirror of the guide-clip path, on the short early window too."""
    src = clip_grayh
    guide = src.std.BoxBlur(hradius=5, vradius=5)
    mine = _run(src, d=0, h=1.5, rclip=guide)
    plain = _run(src, d=0, h=1.5)
    assert max_diff(mine, plain, frames=(5,)) > 0.0
    for d in (0, 1):
        worst = _ref_compare(
            "grayh",
            (0, 1, 2, 3) if d else (0, 11, 23),
            dict(d=d, h=1.5),
            guide={"kind": "boxblur", "hradius": 5, "vradius": 5},
        )
        assert worst <= F16_TOL, f"max diff vs vszipcl (d={d}): {worst}"


def test_stride_handling_matches_reference_f32(clip_grays):
    # a cropped frame keeps its parent's (wider) stride; the filter must
    # handle non-tight pitches identically to the reference
    assert clip_grays.std.Crop(left=27).width < clip_grays.width
    worst = _ref_compare("grays", (0, 11, 23), dict(d=1), crop={"left": 27})
    assert worst < NLMEANS_REF_TOL


def test_stride_handling_matches_reference_u16(clip_gray16):
    """u16 mirror of test_stride_handling_matches_reference (whole
    codes)."""
    assert clip_gray16.std.Crop(left=27).width < clip_gray16.width
    worst = _ref_compare("gray16", (0, 11, 23), dict(d=1), crop={"left": 27})
    assert worst <= 1.0


def test_stride_handling_matches_reference_f16(clip_grayh):
    """Half mirror: 613 half samples per cropped row is its own pitch."""
    assert clip_grayh.std.Crop(left=27).width < clip_grayh.width
    worst = _ref_compare("grayh", (0, 11, 23), dict(d=1), crop={"left": 27})
    assert worst <= F16_TOL


# --- determinism / streams ---------------------------------------------------


def test_deterministic_serial_f32(clip_grays):
    a = _run(clip_grays, d=2, h=1.5)
    b = _run(clip_grays, d=2, h=1.5)
    assert max_diff(a, b) == 0.0


def test_deterministic_serial_u16(clip_gray16):
    a = _run(clip_gray16, d=2, h=1.5)
    b = _run(clip_gray16, d=2, h=1.5)
    assert max_diff(a, b) == 0.0


def test_deterministic_serial_f16(clip_grayh):
    a = _run(clip_grayh, d=2, h=1.5)
    b = _run(clip_grayh, d=2, h=1.5)
    assert max_diff(a, b) == 0.0


def test_parallel_load_matches_serial_f32(clip_grays):
    par = eval_parallel(_run, clip_grays, d=2)
    ref = _run(clip_grays, d=2)
    for n in range(clip_grays.num_frames):
        fb = _plane(ref.get_frame(n), 0)
        assert np.abs(par[n].astype(np.float64) - fb).max() == 0.0, (
            f"parallel/serial mismatch at frame {n}"
        )


def test_parallel_load_matches_serial_u16(clip_gray16):
    par = eval_parallel(_run, clip_gray16, d=2)
    ref = _run(clip_gray16, d=2)
    for n in range(clip_gray16.num_frames):
        fb = _plane(ref.get_frame(n), 0)
        assert np.abs(par[n].astype(np.float64) - fb).max() == 0.0, (
            f"parallel/serial mismatch at frame {n}"
        )


def test_parallel_load_deterministic_f32(clip_grays):
    a = eval_parallel(_run, clip_grays, d=2)
    b = eval_parallel(_run, clip_grays, d=2)
    for n in range(clip_grays.num_frames):
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


def test_parallel_load_deterministic_u16(clip_gray16):
    a = eval_parallel(_run, clip_gray16, d=2)
    b = eval_parallel(_run, clip_gray16, d=2)
    for n in range(clip_gray16.num_frames):
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


def test_parallel_load_matches_serial_f16(clip_grayh):
    par = eval_parallel(_run, clip_grayh, d=2)
    ref = _run(clip_grayh, d=2)
    for n in range(clip_grayh.num_frames):
        fb = _plane(ref.get_frame(n), 0, dtype=np.float16)
        assert np.abs(par[n].astype(np.float64) - fb.astype(np.float64)).max() == 0.0, (
            f"parallel/serial mismatch at frame {n}"
        )


def test_parallel_load_deterministic_f16(clip_grayh):
    a = eval_parallel(_run, clip_grayh, d=2)
    b = eval_parallel(_run, clip_grayh, d=2)
    for n in range(clip_grayh.num_frames):
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


# --- frame-request order / short clips ---------------------------------------


@pytest.mark.parametrize("d", [2, 16])
def test_frame_request_order_matches_serial(d):
    """The window ring shares tiles across frames, so the request order must not
    change the pixels: six orders graded exactly against the serial run."""
    assert_temporal_order_consistent("NLMeans", {"d": d}, tol=0.0, timeout=300)


def test_frame_request_order_matches_serial_f16():
    """Half mirror: the window's own element width must not change the request
    order invariant."""
    assert_temporal_order_consistent("NLMeans", {"d": 2}, tol=0.0, clip="grayh", timeout=300)


@pytest.mark.parametrize("nframes", [1, 2])
def test_short_clip_temporal_window(nframes):
    """A clip shorter than the temporal window is order-independent too."""
    assert_temporal_order_consistent("NLMeans", {"d": 2}, tol=0.0, nframes=nframes, timeout=300)


@pytest.mark.parametrize("nframes", [1, 2])
def test_short_clip_temporal_window_f16(nframes):
    """Half mirror of the short-clip window."""
    assert_temporal_order_consistent(
        "NLMeans", {"d": 2}, tol=0.0, nframes=nframes, clip="grayh", timeout=300
    )


@pytest.mark.parametrize("radius", [0, 1, 2])
def test_no_nan_all_frames_f32(clip_grays, radius):
    out = _run(clip_grays, d=radius)
    assert_grays(out)
    for n in range(out.num_frames):
        a = _plane(out.get_frame(n), 0)
        assert np.isfinite(a).all(), f"non-finite output at frame {n}"
        assert (a >= 0.0).all() and (a <= 1.0).all(), f"out-of-range output at frame {n}"


@pytest.mark.parametrize("radius", [0, 1, 2])
def test_no_nan_all_frames_u16(clip_gray16, radius):
    """Finiteness on the integer path is trivially true (uint16), so the
    meaningful half is the anti-vacuity check: the filter must alter the
    noise rather than pass it through."""
    out = _run(clip_gray16, d=radius)
    assert out.format.id == clip_gray16.format.id
    assert_changes_on_clip(out, clip_gray16, what="NLMeans")


@pytest.mark.parametrize("radius", [0, 1, 2])
def test_no_nan_all_frames_f16(clip_grayh, radius):
    """Half output must stay finite and inside the [0, 1] sample range, and
    must not be a pass-through (the same anti-vacuity check as u16)."""
    out = _run(clip_grayh, d=radius)
    assert out.format.id == clip_grayh.format.id
    assert_changes_on_clip(out, clip_grayh, what="NLMeans f16")
    for n in range(out.num_frames):
        a = _plane(out.get_frame(n), 0, dtype=np.float16).astype(np.float64)
        assert np.isfinite(a).all(), f"non-finite output at frame {n}"
        assert (a >= 0.0).all() and (a <= 1.0).all(), f"out-of-range output at frame {n}"


# --- f16 is the f32 pipeline narrowed once -----------------------------------
#
# These are device-independent oracles: the half clip widened to GRAYS carries
# byte-identical sample values, so the half run and the f32 run differ only by
# the one OpFConvert at the finish store. A half LDS tile, half weights or a
# half accumulator (the "full fp16" experiment) would drift by many half steps
# and fail here first, where the reference comparison could hide it behind
# F16_TOL.


def test_f16_is_f32_rounded(clip_grayh):
    """Half output = the f32 pipeline's output narrowed once (<= 1/2 half step).

    Measured: exactly 2.44e-4 (half a half step at |v| in [0.5, 1)) on the
    biggest samples, i.e. the pure narrowing error.
    """
    widened = vs.core.resize.Point(clip_grayh, format=vs.GRAYS)
    half = _run(clip_grayh, d=1, h=1.5)
    full = _run(widened, d=1, h=1.5)
    for n in (0, 11, 23):
        a = _plane(half.get_frame(n), 0, dtype=np.float16).astype(np.float64)
        b = _plane(full.get_frame(n), 0, dtype=np.float32).astype(np.float64)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        worst = float(np.abs(a - b).max())
        assert worst <= F16_STEP, f"f16 vs f32 max diff {worst} at frame {n}"


def test_f16_is_f32_rounded_yuv(clip_yuv420ph):
    """YUV420PH mirror: every plane, subsampled chroma included."""
    widened = vs.core.resize.Point(clip_yuv420ph, format=vs.YUV420PS)
    half = _run(clip_yuv420ph, d=1, h=1.5)
    full = _run(widened, d=1, h=1.5)
    for n in (0, 11, 23):
        fa, fb = half.get_frame(n), full.get_frame(n)
        for p in range(fa.format.num_planes):
            a = _plane(fa, p, dtype=np.float16).astype(np.float64)
            b = _plane(fb, p, dtype=np.float32).astype(np.float64)
            worst = float(np.abs(a - b).max())
            assert worst <= F16_STEP, f"plane {p}: f16 vs f32 max diff {worst} at frame {n}"


def test_f16_is_f32_rounded_joint(clip_rgbh):
    """RGB joint mirror: the three-channel distance accumulation is f32 too.

    The bound is F16_TOL rather than F16_STEP because the RGB fixture
    overshoots the unit peak (max 1.11), where even one narrowing is half a
    step in the [1, 2) binade, 4.88e-4; a half-internal build would drift
    hundreds of half steps here, not one.
    """
    widened = vs.core.resize.Point(clip_rgbh, format=vs.RGBS)
    half = _run(clip_rgbh, d=1, h=1.0)
    full = _run(widened, d=1, h=1.0)
    for n in (0, 11, 23):
        fa, fb = half.get_frame(n), full.get_frame(n)
        for p in range(fa.format.num_planes):
            a = _plane(fa, p, dtype=np.float16).astype(np.float64)
            b = _plane(fb, p, dtype=np.float32).astype(np.float64)
            worst = float(np.abs(a - b).max())
            assert worst <= F16_TOL, f"plane {p}: f16 vs f32 max diff {worst} at frame {n}"


# --- validation errors -------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (dict(d=-1), r"must be 0\.\.16"),
        (dict(d=17), r"must be 0\.\.16"),
        (dict(a=0), r"must be 1\.\.64"),
        (dict(a=65), r"must be 1\.\.64"),
        (dict(s=-1), r"must be 0\.\.8"),
        (dict(s=9), r"must be 0\.\.8"),
        (dict(h=0), r"must be finite and > 0"),
        (dict(h=-1.0), r"must be finite and > 0"),
        (dict(h=float("inf")), r"must be finite and > 0"),
        (dict(h=float("nan")), r"must be finite and > 0"),
        (dict(wmode=-1), r"must be 0\.\.3"),
        (dict(wmode=4), r"must be 0\.\.3"),
        (dict(wref=-0.5), r"must be >= 0"),
        (dict(channels="bogus"), r"must be 'Y' with Gray"),
        (dict(channels="UV"), r"must be 'Y' with Gray"),
    ],
)
def test_validation_errors_gray(clip_grays, args, msg):
    with pytest.raises(vs.Error, match=msg):
        _run(clip_grays, **args)


def test_rejects_8bit(clip_gray8):
    with pytest.raises(vs.Error, match=r"input bitdepth must be"):
        _run(clip_gray8)


def test_rejects_half_and_integer_mismatch(clip_grayh, clip_gray16):
    """A guide clip of a different depth is rejected on the half path too."""
    with pytest.raises(vs.Error, match=r"must match the source clip"):
        _run(clip_grayh, d=0, rclip=clip_gray16)


def test_channels_yuv_requires_444(clip_yuv420ps):
    with pytest.raises(vs.Error, match=r"requires 4:4:4"):
        _run(clip_yuv420ps, channels="YUV")


def test_channels_invalid_on_yuv(clip_yuv420ps):
    with pytest.raises(vs.Error, match=r"must be 'YUV', 'Y' or 'UV' with YUV"):
        _run(clip_yuv420ps, channels="RGB")


def test_channels_invalid_on_rgb(clip_rgbs):
    with pytest.raises(vs.Error, match=r"must be 'RGB' with RGB"):
        _run(clip_rgbs, channels="Y")


def test_channels_argument_is_case_insensitive(
    clip_grays, clip_yuv420ps, clip_yuv444p16, clip_rgbs
):
    """`channels` is matched case-insensitively on every platform.

    The comparison used to call POSIX-only strcasecmp; the local helper that
    replaced it must keep the same contract (and compile on MSVC).
    """
    cases = [
        (clip_grays, "Y", "y"),
        (clip_yuv420ps, "UV", "uv"),
        (clip_yuv444p16, "YUV", "yuv"),
        (clip_rgbs, "RGB", "rgb"),
    ]
    for clip, upper, lower in cases:
        a = _run(clip, d=0, channels=upper)
        b = _run(clip, d=0, channels=lower)
        for n in (0, 11):
            fa, fb = a.get_frame(n), b.get_frame(n)
            for p in range(a.format.num_planes):
                assert np.array_equal(_plane(fa, p), _plane(fb, p)), (
                    f"{upper} and {lower} differ on plane {p} at frame {n}"
                )


def test_reject_search_window_larger_than_frame():
    core = vs.core
    src = core.std.BlankClip(None, 8, 8, vs.GRAYS, length=1, color=[0.5])
    with pytest.raises(vs.Error, match=r"research window"):
        _run(src, a=10)


def test_reject_rclip_dimension_mismatch(clip_grays):
    bad = clip_grays.std.Crop(left=16)
    with pytest.raises(vs.Error, match=r"must match the source clip"):
        _run(clip_grays, d=0, rclip=bad)


def test_reject_rclip_format_mismatch(clip_grays, clip_gray16):
    with pytest.raises(vs.Error, match=r"must match the source clip"):
        _run(clip_grays, d=0, rclip=clip_gray16)


def test_window_larger_than_old_slot_pool_runs():
    """A window larger than the removed 512 MiB slot pool must now run.

    The old design kept its own padded slot pool and rejected any config whose
    full window did not fit 512 MiB (1080p f32 YUV444 d=16 was the minimal
    case). Under the R80 GPU API the temporal frames live in the core's GPU
    frame cache and the per-frame scratch is transient, so the same *shape*
    must create and evaluate. The geometry is shrunk to keep the test cheap;
    the noise-clip d=16 case above already covers correctness.
    """
    core = vs.core
    src = core.std.BlankClip(None, 320, 240, vs.YUV444PS, length=20, color=[0.5, 0.5, 0.5])
    out = _run(src, channels="YUV", d=16)
    assert out.get_frame(16) is not None


def test_cpu_and_gpu_input_match(clip_grays):
    """The core's auto-upload of a CPU clip must match an explicit GPUUpload.

    This is the filter-level mirror of the benchmark's default arm: the same
    node fed a CPU clip (auto GPUUpload) and a resident GPU clip has to produce
    identical pixels.
    """
    cpu = _run(clip_grays, d=2)
    gpu = cpu_node(vs.core.vsfeel.NLMeans(vs.core.std.GPUUpload(clip=clip_grays), d=2))
    assert max_diff(cpu, gpu) == 0.0


def test_cpu_and_gpu_input_match_f16(clip_grayh):
    """Half mirror: a half clip auto-uploaded must match an explicit GPUUpload."""
    cpu = _run(clip_grayh, d=2)
    gpu = cpu_node(vs.core.vsfeel.NLMeans(vs.core.std.GPUUpload(clip=clip_grayh), d=2))
    for n in (0, 11, 23):
        a = _plane(cpu.get_frame(n), 0, dtype=np.float16)
        b = _plane(gpu.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(a, b), f"cpu/gpu mismatch at frame {n}"


def test_default_channels_auto_is_y_on_yuv(clip_yuv420ps):
    """The default `channels=auto` processes plane 0 on a YUV clip."""
    auto = _run(clip_yuv420ps, d=0, h=1.5)
    y = _run(clip_yuv420ps, d=0, h=1.5, channels="Y")
    for n in (0, 11):
        a = plane_to_ndarray(auto.get_frame(n), 0, np.float32)
        b = plane_to_ndarray(y.get_frame(n), 0, np.float32)
        assert np.array_equal(a, b), f"channels=auto is not Y at frame {n}"


def test_reject_rclip_shorter_than_the_requested_frame(clip_grays):
    """An rclip must cover every frame the output can request."""
    short = vs.core.std.Trim(clip_grays, length=2)
    with pytest.raises(vs.Error, match="rclip"):
        _run(clip_grays, d=0, h=1.5, rclip=short)


def test_nlmeans_staged_input_matches_the_in_place_path(clip_yuv420p16, monkeypatch):
    """The staged window is a byte copy, so the output must not move."""
    monkeypatch.setenv("VSFEEL_NLMEANS_STAGE", "0")
    in_place = _run(clip_yuv420p16, d=2, channels="UV")
    monkeypatch.setenv("VSFEEL_NLMEANS_STAGE", "1")
    staged = _run(clip_yuv420p16, d=2, channels="UV")
    monkeypatch.delenv("VSFEEL_NLMEANS_STAGE", raising=False)
    for n in (0, 7, 23):
        for p in (1, 2):
            assert np.array_equal(
                _plane(in_place.get_frame(n), p), _plane(staged.get_frame(n), p)
            ), (n, p)


def test_nlmeans_pair_tiles_match_the_scalar_path(clip_yuv420p16, clip_yuv420ph, monkeypatch):
    """Packing U,V into one element is a storage change only, so output is exact."""
    params = dict(d=2, channels="UV")
    for clip in (clip_yuv420p16, clip_yuv420ph):
        monkeypatch.setenv("VSFEEL_NLMEANS_PAIR", "0")
        scalar = _run(clip, **params)
        monkeypatch.setenv("VSFEEL_NLMEANS_PAIR", "1")
        pair = _run(clip, **params)
        for n in (0, 7, 23):
            for p in (1, 2):
                assert np.array_equal(
                    _plane(scalar.get_frame(n), p), _plane(pair.get_frame(n), p)
                ), (clip.format.name, n, p)
    monkeypatch.delenv("VSFEEL_NLMEANS_PAIR", raising=False)


def test_nlmeans_weight_preload_matches_the_scalar_reload(clip_yuv420p16, clip_rgbs, monkeypatch):
    """The phase-3 register preload is a reindexing, so output must be exact.

    It is NVIDIA-gated, so this pins the preload path on every GPU.
    """
    for clip, params in (
        (clip_yuv420p16, dict(d=2, channels="UV")),
        (clip_rgbs, dict(d=2, channels="RGB")),
    ):
        monkeypatch.setenv("VSFEEL_NLMEANS_WEIGHT_PRELOAD", "0")
        scalar = _run(clip, **params)
        monkeypatch.setenv("VSFEEL_NLMEANS_WEIGHT_PRELOAD", "1")
        preload = _run(clip, **params)
        for n in (0, 7, 23):
            for p in range(clip.format.num_planes):
                assert np.array_equal(
                    _plane(scalar.get_frame(n), p), _plane(preload.get_frame(n), p)
                ), (clip.format.name, n, p)
    monkeypatch.delenv("VSFEEL_NLMEANS_WEIGHT_PRELOAD", raising=False)


def test_nlmeans_two_thread_path_matches_the_scalar_path(
    clip_yuv420p16, clip_yuv420ph, clip_rgbs, monkeypatch
):
    """The pair-of-pixels accumulation is a reindexing only, so output is exact.

    Covers u16 luma (scalar window, one channel), u16 UV (packed window), f16 UV
    (the narrowed store) and f32 RGB (scalar window, 3-channel).
    """
    for clip, params in (
        (clip_yuv420p16, dict(d=2, channels="Y")),
        (clip_yuv420p16, dict(d=2, channels="UV")),
        (clip_yuv420ph, dict(d=2, channels="UV")),
        (clip_rgbs, dict(d=2, channels="RGB")),
    ):
        monkeypatch.setenv("VSFEEL_NLMEANS_PAIR_X2", "0")
        scalar = _run(clip, **params)
        monkeypatch.setenv("VSFEEL_NLMEANS_PAIR_X2", "1")
        pair = _run(clip, **params)
        for n in (0, 7, 23):
            for p in range(clip.format.num_planes):
                assert np.array_equal(
                    _plane(scalar.get_frame(n), p), _plane(pair.get_frame(n), p)
                ), (clip.format.name, n, p)
    monkeypatch.delenv("VSFEEL_NLMEANS_PAIR_X2", raising=False)
