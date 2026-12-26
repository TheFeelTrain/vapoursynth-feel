"""Unit tests for core.vsfeel.NLMeans.

The committed tests/bigbuckbunny_360p_grain.mp4 clip (real 360p content with
baked-in grain) is used as the input. The noise content makes every parameter
axis observable: NLM must actually alter it, and any misindexing of the search
window shows up as a large diff against the reference implementation.

Half is a storage width in the same f32 pipeline (the window samples are half,
every weight, accumulator and LDS tile stays f32, and the finish store narrows
once), so one full setting against vszipcl's half output and the f32 result
rounded once are enough for it.

Run from the repository root:  tools/test.sh tests/test_nlmeans.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    F16_STEP,
    assert_preserves_frame_props,
    assert_temporal_order_consistent,
    cpu_node,
    eval_parallel,
    max_diff,
    plane as _plane,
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


def _ref_compare(fmt, frames, params, planes=None, guide=None, crop=None, env=None):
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
    return reference_compare(spec, env=env)["maxdiff"]


# --- basic behaviour ---------------------------------------------------------


def test_nlmeans_preserves_frame_props(clip_grays):
    """NLMeans must republish the source frame's properties."""
    assert_preserves_frame_props(_run, clip_grays, d=0)


# --- correctness vs the reference --------------------------------------------

# Parameter sweep vs vszipcl. Tolerance set from measurement: diffs come from
# f32 accumulation order in the weighted average (more taps at larger a/s
# accumulate more), landing at <= 4.4e-6 across all configs and all special
# paths (UV/RGB joint, rclip guide, cropped stride, a=64, d=16); the rest of
# the surface is <= 1e-6. The bound keeps 2.3x headroom over the worst
# measurement while still catching real misindexing (O(0.1..1) errors) and
# reduced-precision weights (which measured 2.1e-3 at a=64).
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

MIXED = {"d": 1, "a": 3, "s": 3, "h": 3.0, "wref": 0.4}
GUIDE = {"guide": {"kind": "boxblur", "hradius": 5, "vradius": 5}}

# Every setting runs on f32 luma. The other formats load and store differently, and two and
# three channels sum another distance, but the search between is the same, so a few
# settings that reach all of it are enough there.
#
# No wref=0: the reference's weighted average is 0/0 there and gives NaN (1533 samples on
# frame 0 at h=3.0). The wref0 tests below have the source as their oracle.
REFERENCE_CASES = [
    ("grays", {}, {}),
    ("grays", {"d": 0}, {}),
    ("grays", {"d": 2}, {}),
    ("grays", MIXED, {}),
    ("grays", {"d": 0, "wmode": 1}, {}),
    ("grays", {"d": 0, "wmode": 2, "h": 2.0}, {}),
    ("grays", {"d": 0, "wmode": 3}, {}),
    ("grays", {"d": 0, "a": 1}, {}),
    ("grays", {"d": 0, "a": 4}, {}),
    ("grays", {"d": 0, "s": 1}, {}),
    ("grays", {"d": 0, "s": 8}, {}),
    ("grays", {"d": 0, "h": 0.3}, {}),
    ("grays", {"d": 0, "h": 6.0}, {}),
    ("gray16", {"d": 0, "wmode": 2, "h": 2.0}, {}),
    ("gray16", {"d": 0, "wmode": 3}, {}),
    ("gray16", {"d": 1, "a": 4}, {}),
    ("grayh", MIXED, {}),
    # The largest radii. d=16 and a=64 together are refused.
    ("grays", {"d": 0, "s": 8, "a": 64}, {}),
    ("grays", {"d": 16}, {}),
    ("gray16", {"d": 0, "a": 64}, {}),
    ("gray16", {"d": 16, "s": 8}, {}),
    # Two channels, on the subsampled lattice.
    ("yuv420ps", {"channels": "UV", **MIXED}, {"planes": (1, 2)}),
    ("yuv420ps", {"channels": "UV", "d": 0, "s": 8}, {"planes": (1, 2)}),
    ("yuv420ps", {"channels": "UV", "d": 0, "wmode": 3}, {"planes": (1, 2)}),
    ("yuv420p16", {"channels": "UV", "d": 2}, {"planes": (1, 2)}),
    ("yuv420p16", {"channels": "UV", **MIXED}, {"planes": (1, 2)}),
    ("yuv420ph", {"channels": "UV", **MIXED}, {"planes": (1, 2)}),
    # Three channels
    ("yuv444p16", {"channels": "YUV", "d": 0, "h": 1.0}, {}),
    ("rgbs", {"d": 1, "h": 1.0}, {}),
    ("rgb48", {"d": 1, "h": 1.0}, {}),
    ("rgbh", {"d": 1, "h": 1.0}, {}),
    # A guide, and a cropped frame, which keeps its parent's wider pitch
    ("grays", {"d": 1, "h": 1.5}, GUIDE),
    ("gray16", {"d": 0, "h": 1.5}, GUIDE),
    ("grayh", {"d": 1, "h": 1.5}, {**GUIDE, "frames": (0, 1, 2, 3)}),
    ("gray16", {"d": 1}, {"crop": {"left": 27}}),
]


def _case_id(value):
    return "-".join(f"{k}={v}" for k, v in value.items()) if isinstance(value, dict) else value


@pytest.mark.parametrize("fmt,kwargs,extra", REFERENCE_CASES, ids=_case_id)
def test_matches_reference(fmt, kwargs, extra):
    worst = _ref_compare(fmt, params=dict(kwargs), **{"frames": (0, 11, 23), **extra})
    bound = {"s": NLMEANS_REF_TOL, "h": F16_TOL}.get(fmt[-1], 1.0)
    if fmt == "yuv444p16":  # the distance sums three planes, which reaches two output codes
        bound = 2.0
    assert worst <= bound, f"max diff vs vszipcl {kwargs}: {worst}"


@pytest.mark.parametrize("d", [0, 1], ids=["rows", "parts-of-a-row"])
def test_frame_in_several_submissions_matches_reference_u16(clip_gray16, d):
    """A large search cuts the frame up, here for a GPU with one compute unit."""
    env = {"VSFEEL_LIMIT_COMPUTE_UNITS": "1"}
    assert _ref_compare("gray16", (0, 11), dict(d=d, a=64), env=env) <= 1.0


def test_yuv_default_denoises_luma_and_copies_chroma(clip_yuv420p16):
    src = clip_yuv420p16
    out = _run(src, d=0)
    assert max_diff(out, src, planes=(0,), frames=(5,)) > 0.0
    assert max_diff(out, src, planes=(1, 2), frames=(5,)) == 0.0
    assert _ref_compare("yuv420p16", (5,), dict(d=0), planes=(0,)) <= 1.0


def test_yuv_uv_copies_luma(clip_yuv420ps):
    out = _run(clip_yuv420ps, d=0, channels="UV")
    assert max_diff(out, clip_yuv420ps, planes=(0,), frames=(5,)) == 0.0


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


def test_wref0_without_weights_returns_centre_sample(clip_grays, clip_gray16, clip_grayh):
    """With every weight at zero the centre sample must come back exactly.

    wref=0 with a small h drives every tap's weight below the f32 range
    (wmode 0, measured: bit-exact from h <= 0.1) or truncates every weight to
    zero (wmode 1-3), so the total weight is 0 and the finish must fall back to
    the centre sample instead of evaluating 0/0. The reference cannot bound
    this: vszipcl emits NaN in the same regime (1533 samples on frame 0 at
    h=3.0, 53983 at h=1.2), which is why the oracle here is the source clip.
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


def test_one_channel_word_more_than_the_lanes_share_out():
    """The only settings where one lane of 32 loads one word more of the tile than the others,
    which hung RTX 50 cards."""
    worst = _ref_compare(
        "yuv444p16",
        (0, 11),
        dict(d=0, a=1, s=7, channels="YUV"),
        guide={"kind": "boxblur", "hradius": 5, "vradius": 5},
    )
    assert worst <= 1.0, worst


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


# --- determinism / streams ---------------------------------------------------


def test_parallel_load_matches_serial_u16(clip_gray16):
    par = eval_parallel(_run, clip_gray16, d=2)
    ref = _run(clip_gray16, d=2)
    for n in range(clip_gray16.num_frames):
        fb = _plane(ref.get_frame(n), 0)
        assert np.abs(par[n].astype(np.float64) - fb).max() == 0.0, (
            f"parallel/serial mismatch at frame {n}"
        )


# --- frame-request order / short clips ---------------------------------------


@pytest.mark.parametrize("nframes", [None, 1])
def test_frame_request_order_matches_serial(nframes):
    """Six orders graded exactly against the serial run, also on a clip shorter than the window."""
    assert_temporal_order_consistent("NLMeans", {"d": 2}, tol=0.0, nframes=nframes, timeout=300)


# --- f16 is the f32 pipeline narrowed once -----------------------------------


def test_f16_is_f32_rounded(clip_yuv420ph):
    """Half output = the f32 pipeline's output narrowed once, on every plane.

    The half clip widened to f32 has the same values, so the runs differ only by the store.
    Half weights or a half accumulator would drift by many steps, which the reference
    comparison could hide behind F16_TOL.
    """
    half = _run(clip_yuv420ph, d=1, h=1.5)
    full = _run(vs.core.resize.Point(clip_yuv420ph, format=vs.YUV420PS), d=1, h=1.5)
    assert max_diff(half, full) <= F16_STEP


# --- validation errors -------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (dict(d=-1), r"must be 0\.\.16"),
        (dict(d=17), r"must be 0\.\.16"),
        (dict(a=0), r"must be 1\.\.64"),
        (dict(a=65), r"must be 1\.\.64"),
        (dict(a=64, d=9), r"too large for one GPU submission; lower \"a\" or \"d\""),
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


def test_channels_yuv_requires_444(clip_yuv420ps):
    with pytest.raises(vs.Error, match=r"requires 4:4:4"):
        _run(clip_yuv420ps, channels="YUV")


def test_channels_invalid_on_yuv(clip_yuv420ps):
    with pytest.raises(vs.Error, match=r"must be 'YUV', 'Y' or 'UV' with YUV"):
        _run(clip_yuv420ps, channels="RGB")


def test_channels_invalid_on_rgb(clip_rgbs):
    with pytest.raises(vs.Error, match=r"must be 'RGB' with RGB"):
        _run(clip_rgbs, channels="Y")


def test_channels_argument_is_case_insensitive(clip_yuv420ps):
    upper, lower = (_run(clip_yuv420ps, d=0, channels=name) for name in ("UV", "uv"))
    assert max_diff(upper, lower, frames=(0,)) == 0.0


def test_reject_search_window_larger_than_frame():
    core = vs.core
    src = core.std.BlankClip(None, 8, 8, vs.GRAYS, length=1, color=[0.5])
    with pytest.raises(vs.Error, match=r"research window"):
        _run(src, a=10)


@pytest.mark.parametrize(
    ("fmt", "color", "args"),
    [
        (vs.GRAY16, [60000], dict(d=0, a=64)),
        (vs.GRAY16, [51400], dict(d=2, a=16)),
        (vs.YUV444PS, [0.3, -0.2, 0.1], dict(d=16, channels="YUV")),
    ],
)
def test_flat_area_is_unchanged(fmt, color, args):
    """However many equal samples are averaged, the sum must not drift.

    The rim is left out: like the reference, the search counts some of the
    pixels outside the picture as black.
    """
    src = vs.core.std.BlankClip(None, 160, 144, fmt, length=20, color=color)
    rim = args.get("a", 2) + 4
    got, want = _run(src, **args).get_frame(16), src.get_frame(16)
    for p in range(src.format.num_planes):
        a, b = (_plane(f, p)[rim:-rim, rim:-rim] for f in (got, want))
        assert np.array_equal(a, b), (
            f"plane {p}: up to {np.abs(a - b.astype(np.float64)).max()} off"
        )
