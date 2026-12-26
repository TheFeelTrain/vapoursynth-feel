"""Unit tests for core.vsfeel.WNNM.

The committed tests/bigbuckbunny_360p_grain.mp4 clip (real 360p content with
baked-in grain) is the input. The reference WNNM is float-only, so reference
comparisons run on f32 clips in a subprocess against the installed
``vszip.WNNM`` (the only implementation: vszipcl/vszipcu have no WNNM); the
native u16/f16 transport is graded against the same filter on the widened f32
clip, which is the chain a caller would otherwise write by hand.

The f32 port matches vszip to 2.9e-3 max on the default 640x360 GRAYS case
(0.09% of samples over 1e-5). A shrink decision that sits on the f32 rounding
boundary can flip: `block_size=4, group_size=4` is the only case here that
reaches 1.4e-2 (four samples over 1e-2), and every other case stays under
6e-3. At most 0.8% of the samples in a case sit over 1e-5. The normal ceiling
is therefore 8e-3, with a 1.5e-2 cap for that small-group flip and a 1% cap on
the fraction over 1e-5. A broken path moves far more samples (the old
group_size=33 barrier bug 97%, the win overrun 27%).

Self-consistency is separate: the scatter accumulates through buffer atomics, so
two runs differ by the float-atomic ordering floor (measured <= 3.6e-7); those
assertions use 1e-5 like BM3D's.

Run from the repository root:  tools/test.sh tests/test_wnnm.py -q
"""

import gc
import json
import os
import re
import subprocess
import sys
import weakref

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    CLIP_PATH,
    assert_preserves_frame_props,
    assert_temporal_order_consistent,
    cpu_node,
    eval_parallel,
    max_diff,
    plane,
    reference_compare,
    reference_or_skip,
    reference_spec,
    source_clip,
)

pytestmark = pytest.mark.usefixtures("clip_grays")

# The eigen step is f32, so a shrink decision flips where an eigenvalue sits
# within ~1e-5 of the threshold. Only block_size=4/group_size=4 reaches 1.4e-2
# (four samples); every other case stays under 6e-3. REF_TOL is the normal
# ceiling, FLIP_TOL the small-group outlier, and REF_NDIFF catches a broken
# path, which moves a much larger fraction of samples.
REF_TOL = 8e-3
FLIP_TOL = 1.5e-2
REF_NDIFF = 0.01
# float atomic ordering floor: measured <= 3.6e-7 between two runs.
SELF_TOL = 1e-5
# Above SELCAP=32 the matcher feeds the group serially. Measured after the
# barrier was made uniform: <= 2.1e-3 max diff and <= 0.5% of samples over 1e-5
# on the 512x264 crop (1.5e-2 / 1.9e-2 and 97% before it).
SERIAL_TOL = 5e-3
SERIAL_NDIFF = 0.01


def WNNM(*args, **kwargs):
    """WNNM as a clip the test can read pixels from (see conftest.cpu_node)."""
    return cpu_node(vs.core.vsfeel.WNNM(*args, **kwargs))


def _ref_payload(
    fmt,
    frames,
    params,
    planes=None,
    guide=None,
    crop=None,
    nframes=None,
    diff_tol=None,
    env=None,
):
    reference_or_skip("vszip", "WNNM")
    spec = reference_spec(
        "vszip",
        "WNNM",
        fmt,
        frames=frames,
        planes=planes,
        kwargs=params,
        guide=guide,
        guide_kwarg="rclip",
        crop=crop,
        diff_tol=diff_tol,
    )
    if nframes is not None:
        spec["nframes"] = int(nframes)
    return reference_compare(spec, env=env)


def _ref_compare(fmt, frames, params, planes=None, guide=None, crop=None, nframes=None, env=None):
    payload = _ref_payload(
        fmt,
        frames,
        params,
        planes=planes,
        guide=guide,
        crop=crop,
        nframes=nframes,
        diff_tol=1e-5,
        env=env,
    )
    assert payload["ndiff_frac"] <= REF_NDIFF, (
        f"{payload['ndiff_frac']:.2%} of samples differ (params {params})"
    )
    return payload["maxdiff"]


# ---------------------------------------------------------------------------
# Reference parity: spatial
# ---------------------------------------------------------------------------

# 204x120, which tiles of 2, 3, and 4 divide
SMALL = {"left": 200, "right": 236, "top": 100, "bottom": 140}

SPATIAL_CASES = [
    dict(sigma=3),
    dict(sigma=10),
    dict(sigma=3, group_size=4),
    dict(sigma=3, group_size=16, block_size=6, block_step=3),
    # an odd group pads the solver's matrices to an even stride (q16 and q32)
    dict(sigma=3, group_size=15),
    dict(sigma=3, group_size=31),
    dict(sigma=3, block_size=4, block_step=4, group_size=4),
    # bs8/step3 exercises overlapping blocks; the same group contributes to
    # several pixels of one collaboration
    dict(sigma=3, block_step=3),
    # Blocks of 2x2 or 4x4 tiles, which share their distances. That sums in another order
    # than the lane matcher, so near ties can resolve differently.
    dict(sigma=3, block_step=4),
    dict(sigma=3, block_size=16, block_step=8),
    dict(sigma=3, bm_range=2),
    # one candidate per window: every group is starved (n < group_size)
    dict(sigma=3, bm_range=0),
    dict(sigma=5, residual=True),
    dict(sigma=3, adaptive_aggregation=False),
    dict(sigma=3, block_size=16, block_step=16, group_size=16),
    # The largest block; a 64-step lattice keeps the
    # group count small enough for the CPU reference.
    dict(sigma=3, block_size=64, block_step=64, group_size=8),
    # wide patch matrix (n > m): reconWide's geometry
    dict(sigma=3, block_size=4, block_step=4, group_size=32),
]


@pytest.mark.parametrize(
    "kwargs", SPATIAL_CASES, ids=lambda kw: ",".join(f"{k}={v}" for k, v in kw.items())
)
def test_spatial_matches_vszip(clip_grays, kwargs):
    worst = _ref_compare("grays", (0, 11, 23), kwargs)
    tol = FLIP_TOL if kwargs.get("block_size") == 4 and kwargs.get("group_size") == 4 else REF_TOL
    assert worst <= tol, f"max abs diff {worst:.3e} (params {kwargs})"


@pytest.mark.parametrize(
    "sigma",
    [
        pytest.param([3, 0, 5], id="middle-plane-skipped"),
        pytest.param([0, 5], id="luma-skipped"),
        pytest.param([3, 2, 2], id="all-planes"),
    ],
)
def test_per_plane_sigma_matches_vszip(sigma):
    """sigma is per plane: 0 skips a plane (copied through), others inherit."""
    worst = _ref_compare("yuv420ps", (0, 11, 23), dict(sigma=sigma))
    assert worst <= REF_TOL, f"max abs diff {worst:.3e}"


@pytest.mark.parametrize(
    "block_size,block_step",
    [(4, 2), (6, 2), (8, 2), (6, 3), (9, 3), (12, 3), (12, 6), (12, 4), (16, 4)],
)
def test_tiled_matchers_match_vszip(block_size, block_step):
    """Each has another number of tiles in a block or a step, and a kernel of that shape.

    They add distances in another order than vszip. On 8-bit samples many blocks are equally
    similar, and that order decides which are taken; samples made from three planes tie less.
    """
    params = dict(sigma=[3, 0, 0], block_size=block_size, block_step=block_step)
    worst = _ref_compare("rgbs", (5,), params, planes=(0,), crop=SMALL)
    assert worst <= REF_TOL, f"max abs diff {worst:.3e} (params {params})"


@pytest.mark.parametrize(
    "kwargs,env",
    [
        ({}, {}),
        ({"radius": 1}, {}),
        ({"group_size": 16}, {}),
        ({"group_size": 32}, {}),
        (
            {"group_size": 32},
            {"VSFEEL_LIMIT_SUBGROUP_STAGES": "0", "VSFEEL_LIMIT_SUBGROUP_SIZE": "16"},
        ),
    ],
    ids=["group8", "group8-wide", "group16", "rows", "rows-shared"],
)
def test_without_float_atomics_matches_vszip(kwargs, env):
    """Radeons before the RX 7000 series and Intel's integrated GPUs have none, so each kernel
    that adds up the frame has a second version for them."""
    env = {"VSFEEL_LIMIT_FLOAT_ATOMICS": "0", **env}
    worst = _ref_compare("grays", (5,), {"sigma": 3, **kwargs}, crop=SMALL, env=env)
    assert worst <= REF_TOL, f"max abs diff {worst:.3e} (params {kwargs})"


def test_window_of_nvidia_matches_vszip():
    """There one subgroup searches up to 4096 samples, elsewhere 1024."""
    params = dict(sigma=3, block_size=16, block_step=16, bm_range=20)
    env = {"VSFEEL_LIMIT_VENDOR_ID": str(0x10DE)}
    assert _ref_compare("grays", (5,), params, crop=SMALL, env=env) <= REF_TOL


def test_rclip_matches_vszip(clip_grays):
    """Block matching on a blurred reference, patches from the source."""
    worst = _ref_compare(
        "grays", (0, 11, 23), dict(sigma=3), guide=dict(kind="boxblur", hradius=2, vradius=2)
    )
    assert worst <= REF_TOL, f"max abs diff {worst:.3e}"


def test_odd_geometry_matches_vszip(clip_grays):
    """Non-multiple dimensions clamp the last lattice row/column."""
    worst = _ref_compare("grays", (0, 11, 23), dict(sigma=3), crop={"left": 61, "top": 47})
    assert worst <= REF_TOL, f"max abs diff {worst:.3e}"


def test_starved_tiny_frame_matches_vszip(clip_grays):
    """13x7 with 4x4 blocks and one candidate per window: every group is starved."""
    crop = {"left": 13, "top": 7, "right": 614, "bottom": 346}
    worst = _ref_compare(
        "grays",
        (0, 11, 23),
        dict(sigma=3, block_size=4, block_step=4, group_size=8, bm_range=0),
        crop=crop,
    )
    assert worst <= REF_TOL, f"max abs diff {worst:.3e}"


@pytest.mark.parametrize("group_size", [32, 33, 64])
def test_serial_group_merge_matches_vszip(clip_grays, group_size):
    """group_size above SELCAP=32 uses the serial merge; every thread must reach
    its tile barrier, or the next tile overwrites `cand` under thread 0."""
    payload = _ref_payload(
        "grays",
        (0, 11, 23),
        dict(sigma=3, block_size=4, group_size=group_size),
        crop={"left": 64, "top": 48, "right": 64, "bottom": 48},
        diff_tol=1e-5,
    )
    assert payload["maxdiff"] <= SERIAL_TOL, (
        f"max abs diff {payload['maxdiff']:.3e} (group_size {group_size})"
    )
    assert payload["ndiff_frac"] <= SERIAL_NDIFF, (
        f"{payload['ndiff_frac']:.2%} of samples differ (group_size {group_size})"
    )


@pytest.mark.parametrize("block_size", [8, 9, 16, 32])
def test_split_residual_matches_wide_path(clip_grays, monkeypatch, block_size):
    """The split mean vector is M floats, not the fixed 64 that block_size=8
    needs; writing into the next group's Gram used to corrupt the frame."""
    params = dict(sigma=3, block_size=block_size, group_size=8, residual=True)
    split = WNNM(clip_grays, **params)
    monkeypatch.setenv("VSFEEL_WNNM_NOSPLIT", "1")
    wide = WNNM(clip_grays, **params)
    worst = max_diff(split, wide, frames=(0,))
    # block_size=9's uneven eight-lane columns flip one f32 shrink decision
    # (2.4e-3), the same split/wide spread the residual=0 path has.
    tol = 5e-3 if block_size == 9 else 1e-5
    assert worst <= tol, f"split vs wide path {worst:.3e} (block_size {block_size})"


@pytest.mark.parametrize("block_size", [8, 32])
def test_residual_large_block_matches_vszip(block_size):
    """residual with block_size above 8 must match the reference, not just the
    wide path (the old split mean overran its 64-float slot)."""
    payload = _ref_payload(
        "grays",
        (0, 11, 23),
        dict(sigma=3, block_size=block_size, group_size=8, residual=True),
        diff_tol=1e-5,
    )
    assert payload["maxdiff"] <= REF_TOL, (
        f"max abs diff {payload['maxdiff']:.3e} (block_size {block_size})"
    )
    assert payload["ndiff_frac"] <= REF_NDIFF, (
        f"{payload['ndiff_frac']:.2%} of samples differ (block_size {block_size})"
    )


@pytest.mark.parametrize("bm_range", [7, 12, 13, 20])
def test_narrow_plane_window_matches_wide_path(clip_grays, monkeypatch, bm_range):
    """On a narrow plane the window's row stride is clamped by the width but
    its staged height by the height; bm_range 13+ needs more rows than
    win[1024] and used to run past the LDS."""
    crop = dict(left=100, top=50, right=508, bottom=110)  # 32x200
    narrow = vs.core.std.Crop(clip_grays, **crop)
    params = dict(sigma=3, block_size=8, group_size=8, bm_range=bm_range)
    split = WNNM(narrow, **params)
    monkeypatch.setenv("VSFEEL_WNNM_NOSPLIT", "1")
    wide = WNNM(narrow, **params)
    worst = max_diff(split, wide, frames=(0,))
    assert worst <= 1e-5, f"split vs wide path {worst:.3e} (bm_range {bm_range})"


@pytest.mark.parametrize("bm_range", [12, 13, 20])
def test_narrow_plane_window_matches_vszip(bm_range):
    """The staged window is clamped by the width but not the height: 32x32 at
    bm_range=12, which one subgroup stages, up to 32x48 for the wider shape."""
    payload = _ref_payload(
        "grays",
        (0,),
        dict(sigma=3, block_size=8, group_size=8, bm_range=bm_range),
        crop={"left": 100, "top": 50, "right": 508, "bottom": 110},
        diff_tol=1e-5,
    )
    assert payload["maxdiff"] <= 1e-5, (
        f"max abs diff {payload['maxdiff']:.3e} (bm_range {bm_range})"
    )
    assert payload["ndiff_frac"] <= REF_NDIFF, (
        f"{payload['ndiff_frac']:.2%} of samples differ (bm_range {bm_range})"
    )


# ---------------------------------------------------------------------------
# Reference parity: temporal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("radius", "frames"),
    [(1, (0, 1, 2)), (2, (0, 2)), (2, (0, 1, 2))],
)
def test_temporal_matches_vszip(clip_grays, radius, frames):
    """The VAggregate fold, including the clipped boundaries' duplicate slabs.

    A 3-frame clip makes every frame a boundary, which is where the reference's
    slab clamp reads some (frame, slab) pairs twice.
    """
    worst = _ref_compare(
        "grays", frames, dict(sigma=3, radius=radius), nframes=3, crop={"left": 64, "top": 48}
    )
    assert worst <= REF_TOL, f"max abs diff {worst:.3e} (radius {radius})"


@pytest.mark.parametrize(
    ("params", "env"),
    [
        (dict(), {}),
        (dict(bm_range=15), {}),
        (dict(block_size=12, bm_range=15), {}),
        (dict(block_size=12, bm_range=16), {"VSFEEL_LIMIT_SHARED_MEMORY": "8192"}),
        (dict(radius=1, group_size=16), {}),
        (dict(radius=2), {}),
        (dict(radius=2), {"VSFEEL_WNNM_NOSPATIAL": "1"}),
        (dict(radius=1), {"VSFEEL_WNNM_NOSPLIT": "1"}),
        (dict(radius=1, group_size=4, ps_num=8), {}),
    ],
    ids=str,
)
def test_equal_distances_match_vszip(params, env):
    """Equal distances resolve in scan order in every matcher, and a seed list
    longer than the group is searched in full: one wrong block shows here."""
    payload = _ref_payload(
        "grays_ties",
        (0, 2),
        dict(sigma=3, **params),
        nframes=3,
        diff_tol=1e-5,
        env=env,
    )
    assert payload["maxdiff"] <= SELF_TOL, f"max abs diff {payload['maxdiff']:.3e} ({params})"


@pytest.mark.parametrize("group_size", [5, 8, 16])
def test_equal_eigenvalues_match_vszip(group_size):
    """Patches with one stray sample each have equal eigenvalues. Only the largest is
    kept, and of equal ones that of the patches the reference keeps."""
    worst = _ref_compare("grays_strays", (0, 2), dict(sigma=3, group_size=group_size), nframes=3)
    assert worst <= SELF_TOL, f"max abs diff {worst:.3e}"


def test_temporal_residual_matches_vszip(clip_grays):
    worst = _ref_compare(
        "grays",
        (1,),
        dict(sigma=3, radius=1, residual=True, block_size=6, block_step=3, group_size=16),
        nframes=3,
        crop={"left": 64, "top": 48},
    )
    assert worst <= REF_TOL, f"max abs diff {worst:.3e}"


def test_temporal_per_plane_matches_vszip():
    worst = _ref_compare(
        "yuv420ps", (1,), dict(sigma=[3, 2, 2], radius=1), nframes=3, crop={"left": 64, "top": 48}
    )
    assert worst <= REF_TOL, f"max abs diff {worst:.3e}"


# ---------------------------------------------------------------------------
# Per-plane radius
# ---------------------------------------------------------------------------
#
# The reference's radius is one value, so the oracle is the filter itself run
# one plane at a time: a plane's estimate depends only on its own pixels and
# window, which is what per-plane radius relies on. The atomic-ordering floor
# (SELF_TOL) is the only difference allowed between the two.

PER_PLANE_RADIUS_CASES = [
    pytest.param([3, 2, 3], [2, 0, 1], {}, id="mixed-spatial-temporal"),
    pytest.param([3, 3, 3], [0, 3, 2], {}, id="luma-spatial"),
    pytest.param([3, 2], [1, 2, 0], {}, id="last-plane-spatial"),
    pytest.param([3, 0, 5], [2, 3, 0], {}, id="unprocessed-plane"),
    # Spatial and temporal planes share the matcher and the wide groups' solver.
    pytest.param([3, 3, 3], [1, 0, 2], {"group_size": 16}, id="wide-group"),
]


@pytest.mark.parametrize(("sigma", "radius", "extra"), PER_PLANE_RADIUS_CASES)
def test_per_plane_radius_matches_scalar_runs(clip_yuv420ps, sigma, radius, extra):
    """Each plane must equal a single-plane run at that plane's radius."""
    src = vs.core.std.Crop(clip_yuv420ps, left=64, top=48)
    out = WNNM(src, sigma=sigma, radius=radius, **extra)
    for p in range(3):
        # A short list repeats its last entry, as sigma does.
        s = sigma[min(p, len(sigma) - 1)]
        r = radius[min(p, len(radius) - 1)]
        gray = vs.core.std.ShufflePlanes(src, p, vs.GRAY)
        ref = WNNM(gray, sigma=s, radius=r, **extra)
        for n in (0, 11, 23):
            a, b = plane(out.get_frame(n), p), plane(ref.get_frame(n), 0)
            worst = float(np.abs(a - b).max())
            assert worst < SELF_TOL, f"plane {p} (radius {r}) at frame {n}: {worst:.3e}"


def test_per_plane_radius_repeats_last_entry(clip_yuv420ps):
    """A short radius list repeats its last entry, like sigma; a scalar still
    sets the first slot and repeats from there."""
    src = vs.core.std.Crop(clip_yuv420ps, left=64, top=48)
    full = WNNM(src, sigma=[3, 2, 2], radius=[2, 2, 2])
    for kwargs in (dict(radius=[2]), dict(radius=2)):
        out = WNNM(src, sigma=[3, 2, 2], **kwargs)
        worst = max_diff(out, full, frames=(0, 11, 23))
        assert worst < SELF_TOL, f"{kwargs}: {worst:.3e}"


@pytest.mark.parametrize("env", [None, {"VSFEEL_WNNM_NOCACHE": "1"}], ids=["cache", "nocache"])
def test_per_plane_radius_request_order(env, monkeypatch):
    """The per-plane match caches (and the per-frame slots without them) must
    not depend on frame-request order."""
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    assert_temporal_order_consistent(
        "WNNM", dict(sigma=[3, 3, 3], radius=[1, 0, 2]), tol=SELF_TOL, nframes=6, clip="yuv420ps"
    )


def test_u16_per_plane_radius_matches_the_float_chain(clip_yuv420p16):
    """The conversion ring stores each plane's own window; the mixed radii must
    still match the same filter on the widened clip to a code."""
    from vstools import depth

    src = vs.core.std.Crop(clip_yuv420p16, left=64, top=48)
    params = dict(sigma=[3, 2, 2], radius=[1, 0, 2])
    manual = depth(WNNM(depth(src, 32), **params), 16)
    native = WNNM(src, **params)
    for n in (0, 7, 23):
        worst = _code_diff(native.get_frame(n), manual.get_frame(n), (0, 1, 2))
        assert worst <= 1, f"frame {n}: {worst} codes apart"


@pytest.mark.parametrize("ps_num", [33, 64])
def test_temporal_large_ps_num_matches_vszip(clip_grays, ps_num):
    """ps_num above SELCAP=32 uses the serial temporal merge, which shares the
    same required-uniform barrier."""
    payload = _ref_payload(
        "grays",
        (1,),
        dict(sigma=3, radius=1, ps_num=ps_num),
        nframes=3,
        crop={"left": 64, "top": 48},
        diff_tol=1e-5,
    )
    assert payload["maxdiff"] <= SERIAL_TOL, (
        f"max abs diff {payload['maxdiff']:.3e} (ps_num {ps_num})"
    )
    assert payload["ndiff_frac"] <= SERIAL_NDIFF, (
        f"{payload['ndiff_frac']:.2%} of samples differ (ps_num {ps_num})"
    )


# ---------------------------------------------------------------------------
# Passthrough and unprocessed planes
# ---------------------------------------------------------------------------


def test_sigma_zero_is_passthrough(clip_grays):
    """sigma below FLT_EPSILON on every plane hands the input node back."""
    out = vs.core.vsfeel.WNNM(clip_grays, sigma=0)
    a = plane(clip_grays.get_frame(3), 0)
    b = plane(cpu_node(out).get_frame(3), 0)
    assert np.array_equal(a, b), "sigma=0 must return the source pixels untouched"


def test_unprocessed_plane_is_an_exact_copy():
    src = cpu_node(vs.core.fmtc.bitdepth(source_clip(), bits=32, fulls=True, fulld=True))
    src = vs.core.std.Crop(src, left=200, top=100, right=200, bottom=100)
    out = WNNM(src, sigma=[3, 0, 5])
    for n in (0, 7):
        a, b = src.get_frame(n), out.get_frame(n)
        assert np.array_equal(plane(a, 1), plane(b, 1)), f"unprocessed plane changed at frame {n}"
        assert not np.array_equal(plane(a, 0), plane(b, 0))


# ---------------------------------------------------------------------------
# Native 16-bit transport
# ---------------------------------------------------------------------------
#
# A u16 or f16 clip is widened into the f32 working domain and narrowed on the
# way out; the oracle is the same filter on the manually widened clip. The
# widening reproduces VapourSynth's `depth` bit for bit (multiply, then
# subtract the pre-scaled neutral, in f32), which is what makes the two chains
# comparable at the code level instead of a handful of shrink decisions apart.


def _code_diff(a_frame, b_frame, planes):
    return max(
        int(np.abs(plane(a_frame, p).astype(np.int64) - plane(b_frame, p).astype(np.int64)).max())
        for p in planes
    )


@pytest.mark.parametrize("full", [False, True], ids=["limited", "full"])
def test_u16_matches_the_float_chain(clip_yuv420p16, full):
    """Native u16 is `depth(WNNM(depth(clip, 32)), 16)` to the last code."""
    from vstools import depth

    clip = clip_yuv420p16
    if full:
        clip = vs.core.std.SetFrameProp(clip, prop="_Range", intval=1)
    manual = depth(WNNM(depth(clip, 32)), 16)
    native = WNNM(clip)
    for n in (0, 7, 23):
        worst = _code_diff(native.get_frame(n), manual.get_frame(n), (0, 1, 2))
        assert worst <= 1, f"frame {n}: {worst} codes apart (full={full})"


def test_u16_unprocessed_plane_is_an_exact_copy(clip_yuv420p16):
    """A sigma-0 plane rides through without a conversion round trip."""
    out = WNNM(clip_yuv420p16, sigma=[3, 0, 5])
    for n in (0, 7):
        a, b = clip_yuv420p16.get_frame(n), out.get_frame(n)
        assert np.array_equal(plane(a, 1), plane(b, 1)), f"plane 1 changed at frame {n}"


def test_u16_rclip_matches_the_float_chain(clip_yuv420p16):
    """The reference clip gets its own conversion slots."""
    from vstools import depth

    f32 = depth(clip_yuv420p16, 32)
    manual = depth(WNNM(f32, rclip=f32), 16)
    native = WNNM(clip_yuv420p16, rclip=clip_yuv420p16)
    for n in (0, 7):
        worst = _code_diff(native.get_frame(n), manual.get_frame(n), (1, 2))
        assert worst <= 1, f"frame {n}: {worst} codes apart"


def test_f16_matches_the_float_chain(clip_yuv420ph):
    """The half output is the f32 result rounded to half, to one half ulp."""
    from vstools import depth

    manual = WNNM(depth(clip_yuv420ph, 32))
    native = WNNM(clip_yuv420ph)
    for n in (0, 7, 23):
        a, b = native.get_frame(n), manual.get_frame(n)
        for p in (0, 1, 2):
            x = plane(a, p).astype(np.float32)
            y = plane(b, p).astype(np.float16).astype(np.float32)
            worst = float(np.abs(x - y).max())
            assert worst <= 1e-3, f"frame {n} plane {p}: {worst:.3e} apart"


@pytest.mark.parametrize(
    ("kind", "tol"),
    [("yuv420p16", 1.0), ("yuv420ph", 1e-3)],
)
def test_native_depth_request_order(kind, tol):
    """The conversion ring must not care which frame asked for what first."""
    assert_temporal_order_consistent("WNNM", dict(sigma=3, radius=1), tol=tol, nframes=6, clip=kind)


_COPY_COUNT_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=64, height=48, format=vs.YUV420P16, length=1)
node = core.vsfeel.WNNM(clip, sigma=3, radius=15)
core.std.GPUDownload(node).get_frame(0)
"""


def test_u16_boundary_copies_are_deduplicated():
    """A one-frame clip's whole radius-15 window clamps to frame 0.

    Every processed plane must be converted once, not once per window position:
    the duplicate copies would write one ring slot before any tag is published.
    """
    env = {**os.environ, "MANGOHUD": "0", "VSFEEL_WNNM_DEBUG": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _COPY_COUNT_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert re.search(r"n=0: 3 conversions", proc.stderr), proc.stderr[-2000:]


def test_u16_max_radius_matches_the_float_chain(clip_yuv420p16):
    """Every window position of a short clip clamps to an existing frame."""
    from vstools import depth

    short = vs.core.std.Trim(clip_yuv420p16, length=3)
    manual = depth(WNNM(depth(short, 32), radius=15), 16)
    native = WNNM(short, radius=15)
    for n in range(3):
        worst = _code_diff(native.get_frame(n), manual.get_frame(n), (0, 1, 2))
        assert worst <= 1, f"frame {n}: {worst} codes apart"


# ---------------------------------------------------------------------------
# Self-consistency
# ---------------------------------------------------------------------------


def test_parallel_load_matches_serial(clip_grays):
    """Every frame requested at once must match the serial run."""
    serial = WNNM(clip_grays, sigma=3)
    expected = [plane(serial.get_frame(n), 0) for n in range(serial.num_frames)]
    got = eval_parallel(lambda clip, **kw: vs.core.vsfeel.WNNM(clip, **kw), clip_grays, sigma=3)
    worst = np.max([np.abs(a - b).max() for a, b in zip(expected, got)])
    assert worst < SELF_TOL, f"parallel/serial disagreement ({worst:.3e})"


def _parallel_vs_serial(clip, **kwargs):
    serial = WNNM(clip, **kwargs)
    expected = [plane(serial.get_frame(n), 0) for n in range(serial.num_frames)]
    got = eval_parallel(lambda c, **kw: vs.core.vsfeel.WNNM(c, **kw), clip, **kwargs)
    return np.max(
        [np.abs(a.astype(np.float64) - b.astype(np.float64)).max() for a, b in zip(expected, got)]
    )


@pytest.mark.parametrize(
    ("fixture", "tol"),
    [("clip_yuv420p16", 1.0), ("clip_yuv420ph", 1e-3)],
)
def test_native_depth_parallel_load_matches_serial(request, fixture, tol):
    """A 16-bit ring slot can be overwritten by a later frame; requesting every
    frame at once must still reproduce the serial run. One code / one half ulp
    is the atomic-ordering floor; a stale slot is far larger."""
    clip = request.getfixturevalue(fixture)
    worst = _parallel_vs_serial(clip, sigma=3)
    assert worst <= tol, f"parallel/serial disagreement ({worst:.3e})"


def test_native_depth_nocache_parallel_load(monkeypatch, clip_yuv420p16):
    """The temporal path without the match cache still needs the barrier."""
    monkeypatch.setenv("VSFEEL_WNNM_NOCACHE", "1")
    worst = _parallel_vs_serial(clip_yuv420p16, sigma=3, radius=1)
    assert worst <= 1.0, f"parallel/serial disagreement ({worst:.3e})"


@pytest.mark.parametrize(
    "params",
    [
        dict(),
        dict(group_size=16),
        dict(group_size=31, residual=True),
        dict(group_size=32, block_size=4),
        dict(radius=2, group_size=16, block_size=6, block_step=3),
    ],
    ids=str,
)
def test_estimate_cache_matches_nocache(clip_grays, monkeypatch, params):
    """Sums that several frames' centres added to must equal the ones a frame
    collects on its own."""
    params = dict(sigma=3, radius=1) | params
    cached = WNNM(clip_grays, **params)
    monkeypatch.setenv("VSFEEL_WNNM_NOCACHE", "1")
    plain = WNNM(clip_grays, **params)
    worst = max_diff(cached, plain, frames=(0, 1, 2))
    assert worst < SELF_TOL, f"cached vs recomputed {worst:.3e}"


@pytest.mark.parametrize(("radius", "slots"), [(1, 3), (2, 5), (3, 11)])
def test_seeks_keep_the_frames_apart(monkeypatch, radius, slots):
    """A seek gives ring slots away before their frames are finished. No patch meant
    for such a frame may reach the sums of the one that gets its slot. They only meet
    in a ring this short, or with a radius of 3."""
    # All different, so that no two frames that share a slot look the same.
    clip = vs.core.std.Splice(
        [
            vs.core.std.BlankClip(
                width=64, height=48, format=vs.GRAYS, length=1, color=0.2 + 0.015 * (n * 17 % 40)
            )
            for n in range(40)
        ]
    )
    # One block per frame, so that every group mixes the frames of its window.
    params = dict(sigma=3, radius=radius, bm_range=0, ps_range=0)
    monkeypatch.setenv("VSFEEL_WNNM_NOCACHE", "1")
    node = WNNM(clip, **params)
    expected = [plane(node.get_frame(n), 0).copy() for n in range(40)]
    monkeypatch.delenv("VSFEEL_WNNM_NOCACHE")
    monkeypatch.setenv("VSFEEL_CACHE_BUDGET", str(slots * 2 * 64 * 48 * 4))
    for stride in range(1, 14):
        for order in (range(0, 40, stride), range(39, -1, -stride)):
            del node  # it would share the budget
            node = WNNM(clip, **params)
            for n in order:
                off = np.abs(plane(node.get_frame(n), 0) - expected[n]).max()
                assert off < SELF_TOL, f"frame {n} of {order}: {off:.3e}"


def test_ring_allocation_failure_matches_nocache(clip_grays, monkeypatch):
    """A failed ring allocation must land on the one-frame ring.

    The ring is allocated before the pipelines are specialized, so the fallback
    rebuilds the layout they compile against; a later one would leave them adding
    to slots that were never allocated.
    """
    monkeypatch.setenv("VSFEEL_WNNM_NOCACHE", "1")
    plain = WNNM(clip_grays, sigma=3, radius=1)
    monkeypatch.delenv("VSFEEL_WNNM_NOCACHE")
    monkeypatch.setenv("VSFEEL_WNNM_NORING", "1")
    forced = WNNM(clip_grays, sigma=3, radius=1)
    worst = max_diff(plain, forced, frames=(0, 1, 2))
    assert worst < SELF_TOL, f"forced ring fallback vs nocache {worst:.3e}"


def test_request_order_consistent():
    params = dict(sigma=3, radius=1)
    assert_temporal_order_consistent("WNNM", params, tol=SELF_TOL, nframes=6)


def test_frame_properties_preserved(clip_grays):
    assert_preserves_frame_props(vs.core.vsfeel.WNNM, clip_grays, sigma=3)


def test_gpu_output_chains(clip_grays):
    """The output is GPU resident and feeds another GPU filter directly."""
    first = vs.core.vsfeel.WNNM(clip_grays, sigma=3)
    assert first.gpu_resident
    second = vs.core.vsfeel.WNNM(first, sigma=3)
    assert second.gpu_resident
    got = plane(cpu_node(second).get_frame(0), 0)
    assert np.isfinite(got).all()


def test_cropped_frame_stride(clip_grays):
    """A cropped clip's plane keeps the parent's wide stride; the kernel's
    plane addressing is STRIDE elements per row, so it has to be read from the
    frame, not assumed equal to the width."""
    src = vs.core.std.Crop(clip_grays, left=200, top=100, right=100, bottom=100)
    assert src.get_frame(0).get_stride(0) // 4 > src.width
    out = WNNM(src, sigma=3, block_size=8)
    got = plane(out.get_frame(0), 0)
    assert got.shape == (src.height, src.width)
    assert np.isfinite(got).all()


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

_DUMP_SCRIPT = r"""
import json
import sys

import vapoursynth as vs

core = vs.core
src = core.bs.VideoSource(sys.argv[3])
src = core.std.Crop(src, left=0, top=0, right=608, bottom=328)  # 32x32
clip = core.std.ShufflePlanes(src, 0, vs.GRAY)
clip = core.fmtc.bitdepth(clip, bits=32, fulls=True, fulld=True)
clip = core.std.Trim(clip, length=3)
if len(sys.argv) > 4:
    clip = core.std.Expr(clip, sys.argv[4])
node = core.vsfeel.WNNM(clip, **json.loads(sys.argv[1]))
out = core.std.GPUDownload(clip=node)
for n in range(int(sys.argv[2]) + 1):
    out.get_frame(n)
"""


def _dump_records(params, frame, env=None, expr=None):
    """Parse VSFEEL_WNNM_DUMP for one frame: (p, gx, gy, td) -> fields."""
    run_env = {
        **os.environ,
        "MANGOHUD": "0",
        "VSFEEL_DEBUG": "1",
        "VSFEEL_WNNM_DUMP": str(frame),
        **(env or {}),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _DUMP_SCRIPT, json.dumps(params), str(frame), CLIP_PATH]
        + ([expr] if expr else []),
        capture_output=True,
        text=True,
        env=run_env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    records = {}
    current = None
    for line in proc.stderr.splitlines():
        head = re.match(
            r"\[wnnm-dump\] p=(\d+) gx=(\d+) gy=(\d+) td=(\d+) n=(\d+) "
            r"kept=(\d+) w=(\S+) nl=(\d+)$",
            line,
        )
        if head:
            key = tuple(int(x) for x in head.groups()[:4])
            current = {
                "n": int(head.group(5)),
                "kept": int(head.group(6)),
                "w": float(head.group(7)),
                "nl": int(head.group(8)),
                "top": [],
            }
            records[key] = current
            continue
        item = re.match(r"\[wnnm-dump\]\s+j=(\d+) err=(\S+) xy=0x([0-9a-f]+) t=(\d+)$", line)
        if item and current is not None:
            current["top"].append(
                (float(item.group(2)), int(item.group(3), 16), int(item.group(4)))
            )
    return records


def _check_dump_record(rec, block_size, group_size, size=32):
    assert rec["n"] == len(rec["top"]), rec
    assert 1 <= rec["n"] <= group_size, rec
    assert rec["kept"] <= min(block_size * block_size, rec["n"]), rec
    if rec["kept"]:
        assert rec["w"] * rec["kept"] == pytest.approx(1.0), rec
    else:
        assert rec["w"] == 1.0, rec
    errors = [entry[0] for entry in rec["top"]]
    assert errors == sorted(errors), rec
    for _, xy, _ in rec["top"]:
        assert 0 <= (xy & 0xFFFF) < size and 0 <= (xy >> 16) < size, rec


def test_dump_split_spatial_matches_wide_path():
    """The spatial matcher must select what the temporal one does at radius 0, and
    the split solve what the wide groups' solver does."""
    params = dict(sigma=3, block_size=4, block_step=4, group_size=4, bm_range=2)
    split = _dump_records(params, 0)
    wide = _dump_records(params, 0, {"VSFEEL_WNNM_NOSPLIT": "1"})
    assert split
    assert set(split) == set(wide)
    assert {key[3] for key in split} == {0}
    for key, rec in split.items():
        _check_dump_record(rec, 4, 4)
        assert rec["nl"] == 0
        assert rec == wide[key], key


@pytest.mark.parametrize(
    ("params", "env"),
    [
        (dict(), {}),
        (dict(), {"VSFEEL_WNNM_NOSPATIAL": "1"}),
        (dict(block_step=4), {}),
        (dict(radius=1), {}),
        (dict(radius=1), {"VSFEEL_WNNM_NOSPATIAL": "1"}),
        # Fewer blocks than slots in a corner's window: other frames fill them.
        (dict(radius=1, bm_range=1), {}),
        (dict(radius=2, bm_range=1), {"VSFEEL_WNNM_NOSPATIAL": "1"}),
        (dict(radius=1, group_size=4, ps_num=8), {}),
        (dict(group_size=16), {}),
        (dict(group_size=16), {"VSFEEL_LIMIT_SUBGROUP_OPS": "0"}),
        (dict(radius=1, group_size=16), {}),
        (dict(radius=1, group_size=32), {}),
    ],
    ids=str,
)
def test_non_finite_samples_keep_matches_in_the_search_window(params, env):
    """Blocks full of NaN leave fewer candidates than group slots. The estimate
    reads and scatters at every slot's position, so each must still be a block
    the search could reach; the estimate is skipped, in case one is not."""
    skip = {"VSFEEL_WNNM_SKIPGROUP": "1"}
    records = _dump_records(dict(sigma=3, **params), 0, {**env, **skip}, expr="0 0 /")
    assert records
    step = params.get("block_step", 8)
    # bm_range, then ps_range per frame.
    reach = params.get("bm_range", 7) + 4 * params.get("radius", 0)
    for (_, gx, gy, _), rec in records.items():
        for _, xy, _ in rec["top"]:
            for at, block in ((xy & 0xFFFF, gx * step), (xy >> 16, gy * step)):
                assert at <= 24 and abs(at - block) <= reach, (gx, gy, hex(xy))


def test_dump_temporal_cache_matches_nocache():
    """A cached fold was not searched, so it is not dumped; the searched fold's
    record must match the no-cache run."""
    params = dict(sigma=3, radius=1, block_size=4, group_size=4, ps_num=2)
    cached = _dump_records(params, 1)
    all_folds = _dump_records(params, 1, {"VSFEEL_WNNM_NOCACHE": "1"})
    assert cached
    assert set(cached) < set(all_folds)
    assert len({key[3] for key in cached}) < 3
    for key, rec in cached.items():
        _check_dump_record(rec, 4, 4)
        assert rec["nl"] > 0
        assert rec == all_folds[key], key


# ---------------------------------------------------------------------------
# Creation-time variants
# ---------------------------------------------------------------------------

_CREATE_SCRIPT = r"""
import json
import sys

import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=640, height=360, format=vs.GRAYS, length=2)
node = core.vsfeel.WNNM(clip, **json.loads(sys.argv[1]))
core.std.GPUDownload(clip=node).get_frame(0)
"""


def _creation_stderr(args_expr, env=None):
    """Stderr of a process that creates one WNNM instance.

    The chosen kernels are invisible in the pixels (a silent fallback passes
    every correctness test), so the creation banner is where they are pinned.
    """
    run_env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1", **(env or {})}
    proc = subprocess.run(
        [sys.executable, "-c", _CREATE_SCRIPT, json.dumps(eval(args_expr))],
        capture_output=True,
        text=True,
        env=run_env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stderr


_CACHE_SCRIPT = r"""
import sys

import vapoursynth as vs

core = vs.core
core.num_threads = int(sys.argv[1])
clip = core.std.BlankClip(width=1920, height=1080, format=vs.YUV420PS, length=2)
core.vsfeel.WNNM(clip, sigma=3, radius=1, group_size=int(sys.argv[2]))
"""


@pytest.mark.parametrize(
    ("threads", "group_size", "env", "ring"),
    [
        (2, 8, {}, 7),
        (300, 16, {}, 7),
        # 23.7 MiB a frame.
        (8, 8, {"VSFEEL_CACHE_BUDGET": str(100 << 20)}, 4),
        (8, 8, {"VSFEEL_CACHE_BUDGET": str(10 << 20)}, 1),
    ],
    ids=str,
)
def test_ring_fits_its_budget_at_any_thread_count(threads, group_size, env, ring):
    """The ring holds the frames around the one that records, not one slot per
    thread, and gives up slots down to the one a frame cannot do without."""
    proc = subprocess.run(
        [sys.executable, "-c", _CACHE_SCRIPT, str(threads), str(group_size)],
        capture_output=True,
        text=True,
        env={**os.environ, "MANGOHUD": "0", "VSFEEL_WNNM_DEBUG": "1", **env},
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    match = re.search(r"; ring=(\d+) ", proc.stderr)
    assert match, proc.stderr[-2000:]
    assert int(match.group(1)) == ring, match.group(0)


_REUSE_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
core.num_threads = 32
clip = core.std.BlankClip(width=640, height=360, format=vs.GRAYS, length=200)
node = core.std.GPUDownload(core.vsfeel.WNNM(clip, sigma=3, radius=1))
for frame in node.frames(prefetch=32, close=True):
    pass
"""


def test_parallel_frames_reuse_their_neighbours_search():
    """32 threads finish their inputs in any order; recording them near each
    other is what keeps a centre in the ring for the three frames that use it."""
    proc = subprocess.run(
        [sys.executable, "-c", _REUSE_SCRIPT],
        capture_output=True,
        text=True,
        env={**os.environ, "MANGOHUD": "0", "VSFEEL_WNNM_DEBUG": "1"},
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    cached = [int(v) for v in re.findall(r"cached (\d) of 3 folds", proc.stderr)]
    assert len(cached) == 200
    # Measured on two cards: at least 1.39 as it is, at most 1.07 with the frames in random
    # order and 1.25 with the newest first.
    assert sum(cached) >= 1.3 * 200, sum(cached) / 200


_PER_BUFFER_LIMIT_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.GRAYS, length=24)
core.vsfeel.WNNM(clip, sigma=3, radius=1)
"""


def test_storage_range_shortens_the_ring():
    """maxStorageBufferRange caps the ring of temporal sums, which gives up slots
    instead of failing: 1080p luma takes 15.8 MiB a frame."""
    env = {
        **os.environ,
        "MANGOHUD": "0",
        "VSFEEL_WNNM_DEBUG": "1",
        "VSFEEL_LIMIT_STORAGE_RANGE": str(70 << 20),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _PER_BUFFER_LIMIT_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "; ring=4 ring=63.3 MiB" in proc.stderr, proc.stderr[-2000:]


@pytest.mark.parametrize(
    "knob",
    [
        {"VSFEEL_LIMIT_SUBGROUP_OPS": "0"},
        {"VSFEEL_LIMIT_SUBGROUP_SIZE": "4"},
    ],
    ids=["no-shuffle", "narrow-subgroup"],
)
def test_split_falls_back_without_eight_lane_shuffle(knob):
    """The split Gram groups lanes by subgroup ID and XOR-reduces them.

    Without shuffle, or with subgroups narrower than one eight-lane group, the
    wide groups' solver must run instead of a reduction that crosses subgroup
    boundaries. The banner's `split` field is the only place the choice shows.
    """
    assert "split=1" in _creation_stderr("dict(sigma=3)"), "split path not default"
    err = _creation_stderr("dict(sigma=3)", knob)
    assert "split=0" in err, err[-2000:]


@pytest.mark.parametrize(
    "params",
    [
        dict(group_size=8),
        dict(group_size=16, radius=1),
        dict(group_size=31, residual=True),
        dict(group_size=32, block_size=4),
    ],
    ids=str,
)
def test_shared_memory_solver_matches_vszip(params):
    """Without a 32-lane subgroup the matrix rows go through shared memory."""
    worst = _ref_compare(
        "grays", (0, 11), dict(sigma=3, **params), env={"VSFEEL_LIMIT_SUBGROUP_OPS": "0"}
    )
    assert worst <= REF_TOL, f"{params}: max diff {worst:.3e}"


def test_matcher_width_follows_a_wave64_device(clip_grays):
    """A wave64-only device runs the temporal matcher at 64 threads, same pixels.

    The matcher owns one reference block per workgroup and stages one
    candidate per lane, so a 64-lane wave wants 64 threads and TFULL=64. The
    target reports a 64-lane default subgroup size but can launch 32-lane waves,
    so it keeps the measured 32-thread shape (the knob is how the other arm is
    exercised here); its pixels must not depend on the width either, so both
    paths are compared against vszip.
    """
    assert "matcher: 32 threads" in _creation_stderr("dict(sigma=3)")
    assert "matcher: 64 threads" in _creation_stderr(
        "dict(sigma=3, group_size=32)", {"VSFEEL_WNNM_GROUP_WG": "64"}
    )
    # Blocks up to 8x8 have a matcher of their own unless it is switched off.
    forced = {"VSFEEL_WNNM_GROUP_WG": "64", "VSFEEL_WNNM_NOSPATIAL": "1"}
    # It serves temporal planes, and any plane with a group_size above 8.
    for params in (dict(sigma=3, radius=2, group_size=8), dict(sigma=3, group_size=32)):
        worst = _ref_compare("grays", (0, 11), params, env=forced)
        assert worst <= REF_TOL, f"{params} at 64 threads: max diff {worst:.3e}"


def test_overlapping_step_selects_tile_matcher():
    """Overlapping steps with at least 2x reuse use the shared-tile matcher;
    low-reuse overlapping steps keep the untiled matchers."""
    assert "pipeline wnnm tile p0" in _creation_stderr("dict(sigma=3, block_step=4)")
    assert "pipeline wnnm tile p0" in _creation_stderr("dict(sigma=3, block_size=16, block_step=8)")
    assert "pipeline wnnm group p0 matcher" in _creation_stderr("dict(sigma=3, block_step=3)")
    assert "pipeline wnnm group p0 matcher" in _creation_stderr(
        "dict(sigma=3, block_size=8, block_step=6)"
    )
    assert "pipeline wnnm spatial p0" in _creation_stderr(
        "dict(sigma=3, block_size=12, block_step=8)"
    )


def test_spatial_matcher_shape_follows_the_window():
    """Blocks above 8x8: one subgroup per block for a small window, 128 threads
    sharing a wider one, and 128 reading the plane when it does not fit in shared
    memory. Smaller blocks come here without a 32-lane subgroup."""
    radeon = {"VSFEEL_LIMIT_VENDOR_ID": str(0x1002)}
    nvidia = {"VSFEEL_LIMIT_VENDOR_ID": str(0x10DE)}
    small = {**radeon, "VSFEEL_LIMIT_SHARED_MEMORY": "8192"}
    # Neither a requested nor a native 32-lane subgroup.
    no_wave32 = {"VSFEEL_LIMIT_SUBGROUP_STAGES": "0", "VSFEEL_LIMIT_SUBGROUP_SIZE": "16"}
    for block_size, bm_range, env, shape in (
        (16, 8, radeon, "local=32x1x1 lds=4096"),
        (16, 9, radeon, "local=128x1x1 lds=5712"),
        (16, 24, nvidia, "local=32x1x1 lds=16384"),
        (16, 25, nvidia, "local=128x1x1 lds=18512"),
        (16, 60, radeon, "local=128x1x1 lds=1088"),
        (16, 20, small, "local=128x1x1 lds=1088"),
        (8, 7, no_wave32, "local=128x1x1 lds=3024"),
    ):
        err = _creation_stderr(f"dict(sigma=3, block_size={block_size}, bm_range={bm_range})", env)
        line = next(x for x in err.splitlines() if "pipeline wnnm spatial p0 subgroup" in x)
        assert shape in line, (bm_range, env, line)


def test_tiled_matcher_clamped_edges_matches_vszip():
    """636x356 leaves temp_c and temp_r 4 mod 8, exercising the clamped edge
    passes of the 16x16 tile matcher."""
    worst = _ref_compare(
        "grays",
        (0, 11),
        dict(sigma=3, block_size=16, block_step=8),
        crop=dict(left=0, top=0, right=4, bottom=4),
    )
    assert worst <= REF_TOL, f"max abs diff {worst:.3e}"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _blank():
    return vs.core.std.BlankClip(width=64, height=48, format=vs.GRAYS, length=1)


_FIRST_PIPELINE_FAILURE_SCRIPT = r"""
import vapoursynth as vs

core = vs.core
clip = core.std.BlankClip(width=64, height=48, format=vs.GRAYS, length=2)
try:
    core.vsfeel.WNNM(clip, sigma=3, block_size=16, bm_range=8)
except vs.Error as e:
    print("ERROR:", e, flush=True)
"""


def test_pipeline_failure_stops_creation_at_the_first_error():
    """A failed pipeline must release the input nodes once and return.

    A 5000 B workgroup-memory cap passes the estimate and the spatial matcher's
    window (4096 B) and makes the finish's 8192 B tile fail. The spatial pipeline
    comes after it, so a missing early return would create it, call set_error
    again and free the already-freed input nodes.
    """
    env = {
        **os.environ,
        "MANGOHUD": "0",
        "VSFEEL_DEBUG": "1",
        "VSFEEL_LIMIT_SHARED_MEMORY": "5000",
    }
    proc = subprocess.run(
        [sys.executable, "-c", _FIRST_PIPELINE_FAILURE_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "ERROR:" in proc.stdout, proc.stderr[-2000:]
    assert "finish" in proc.stdout, proc.stdout[-2000:]
    assert "wnnm spatial p0" not in proc.stderr, "creation continued past the first failure"


@pytest.mark.parametrize(
    ("fmt", "msg"),
    [
        (vs.GRAY8, "only 16 bit integer"),
        (vs.YUV420P8, "only 16 bit integer"),
        (vs.RGB24, "only 16 bit integer"),
    ],
    ids=lambda f: vs.PresetVideoFormat(f).name if isinstance(f, int) else None,
)
def test_8bit_format_rejected(fmt, msg):
    src = vs.core.std.BlankClip(width=64, height=48, format=fmt, length=1)
    with pytest.raises(vs.Error, match=msg):
        vs.core.vsfeel.WNNM(src)


@pytest.mark.parametrize(
    ("kwargs", "msg"),
    [
        (dict(block_size=0), r'"block_size" must be in \[1, 64\]'),
        (dict(block_size=65), r'"block_size" must be in \[1, 64\]'),
        (
            dict(block_size=50),
            r'"block_size" must not exceed the dimensions of any processed plane',
        ),
        (
            dict(block_size=16, group_size=64),
            r"must be <= 32",
        ),
        (
            dict(block_size=8, block_step=9),
            r'"block_step" must be positive and no larger than "block_size"',
        ),
        (dict(block_step=0), r'"block_step" must be positive and no larger than'),
        (dict(sigma=-1), r'"sigma" must be finite and non-negative'),
        (dict(group_size=0), r'"group_size" must be in \[1, 64\]'),
        (dict(group_size=65), r'"group_size" must be in \[1, 64\]'),
        (dict(group_size=256), r'"group_size" must be in \[1, 64\]'),
        (dict(bm_range=-1), r'"bm_range" must be in \[0, 4096\]'),
        (dict(bm_range=4097), r'"bm_range" must be in \[0, 4096\]'),
        (dict(bm_range=2147483647), r'"bm_range" must be in \[0, 4096\]'),
        (dict(radius=16), r'"radius" must be in \[0, 15\]'),
        (dict(radius=-1), r'"radius" must be in \[0, 15\]'),
        (dict(radius=[0, 16]), r'"radius" must be in \[0, 15\]'),
        (dict(ps_num=0), r'"ps_num" must be in \[1, 64\]'),
        (dict(ps_num=65), r'"ps_num" must be in \[1, 64\]'),
        (dict(ps_range=-1), r'"ps_range" must be in \[0, 4096\]'),
        (dict(ps_range=4097), r'"ps_range" must be in \[0, 4096\]'),
        (dict(ps_range=2147483647), r'"ps_range" must be in \[0, 4096\]'),
    ],
)
def test_validation_errors(kwargs, msg):
    with pytest.raises(vs.Error, match=msg):
        vs.core.vsfeel.WNNM(_blank(), **kwargs)


def test_positional_arguments_follow_the_documented_order(clip_grays):
    """WNNM(clip, sigma, ..., rclip): the second positional argument is sigma.

    rclip used to be second, so this call bound 3.0 to a vnode argument and
    failed; the README and the reference have always put rclip last.
    """
    node = cpu_node(vs.core.vsfeel.WNNM(clip_grays, 3.0))
    assert node.get_frame(0) is not None
    with pytest.raises(vs.Error, match="sigma"):
        vs.core.vsfeel.WNNM(clip_grays, -1.0)


def test_rejects_a_lattice_past_the_32_bit_index_range():
    """A 65535x65535 plane at block_step 1 is 65535^2 reference blocks.

    The group count is an int32 spec constant; without the guard the lattice
    wrapped negative and every region was sized from it. The geometry pass runs
    before the short stride probe, so the full 8.6 GB frame is never allocated.
    """
    src = vs.core.std.BlankClip(width=65535, height=65535, format=vs.GRAY16, length=1)
    with pytest.raises(vs.Error, match="block lattice"):
        vs.core.vsfeel.WNNM(src, block_size=1, block_step=1)


def test_rejects_conversion_ring_offsets_past_32_bits():
    """The copy kernel takes a slot's first element as a 32-bit offset.

    An 8192x4320 u16 clip at radius 15 has 62 slots per set, and the rclip's
    second set pushes the ring past 2^32 elements. Before the guard this only
    hit the VRAM budget check, and a device with room wrapped the destination.
    """
    src = vs.core.std.BlankClip(width=8192, height=4320, format=vs.GRAY16, length=1)
    ref = vs.core.std.BlankClip(width=8192, height=4320, format=vs.GRAY16, length=1)
    with pytest.raises(vs.Error, match=r"conversion ring.*32-bit"):
        vs.core.vsfeel.WNNM(src, rclip=ref, sigma=3.0, radius=15, block_size=64, block_step=64)


def test_parameter_caps_are_inclusive():
    """The list caps (64) and the search-radius cap (4096) accept their edge."""
    vs.core.vsfeel.WNNM(_blank(), block_size=4, group_size=64, ps_num=64)
    vs.core.vsfeel.WNNM(_blank(), bm_range=4096, ps_range=4096)


def test_block_size_checked_per_processed_plane():
    """YUV420PS 64x48 has 32x24 chroma: bs=32 fits luma only."""
    src = vs.core.std.BlankClip(width=64, height=48, format=vs.YUV420PS, length=1)
    with pytest.raises(vs.Error, match=r'"block_size" must not exceed the dimensions'):
        vs.core.vsfeel.WNNM(src, block_size=32)
    vs.core.vsfeel.WNNM(src, block_size=32, sigma=[3, 0])


def test_rclip_mismatch_rejected():
    a = vs.core.std.BlankClip(width=64, height=48, format=vs.GRAYS, length=1)
    b = vs.core.std.BlankClip(width=48, height=48, format=vs.GRAYS, length=1)
    with pytest.raises(vs.Error, match=r'"rclip" must be of the same format'):
        vs.core.vsfeel.WNNM(a, rclip=b)
    two = vs.core.std.BlankClip(width=64, height=48, format=vs.GRAYS, length=2)
    with pytest.raises(vs.Error, match=r'"rclip" must be of the same format'):
        vs.core.vsfeel.WNNM(a, rclip=two)
    with pytest.raises(vs.Error, match=r'"rclip" must be of the same format'):
        vs.core.vsfeel.WNNM(
            a, rclip=vs.core.std.BlankClip(width=64, height=48, format=vs.GRAY16, length=1)
        )


def test_short_clip_with_max_radius_reads_only_existing_frames(clip_grays):
    """radius=15 on a 3-frame clip must clamp every window, not read past the end."""
    short = vs.core.std.Trim(clip_grays, length=3)
    out = WNNM(short, sigma=[3.0], radius=15)
    assert out.num_frames == 3
    for n in range(3):
        a = plane(out.get_frame(n), 0, dtype=np.float32)
        assert np.isfinite(a).all(), f"non-finite frame {n}"


def test_filter_releases_its_input_nodes():
    """Freeing the filter must release the `clip` and `rclip` references.

    Both upstreams are Python filters, so a leaked node reference keeps their
    callables alive past the filter's destruction; that is what the weakrefs
    observe.
    """

    class Marker:
        def __call__(self, f, **kw):
            return f

    def wrap(clip):
        marker = Marker()
        node = vs.core.std.ModifyFrame(clip, [clip], marker)
        return node, weakref.ref(marker)

    clip, clip_ref = wrap(_blank())
    rclip, rclip_ref = wrap(_blank())
    out = vs.core.vsfeel.WNNM(clip, rclip=rclip)
    out.get_frame(0)
    del clip, rclip
    gc.collect()
    assert clip_ref() is not None and rclip_ref() is not None

    del out
    vs.core.clear_cache()
    gc.collect()
    assert clip_ref() is None, "WNNM retained its `clip` node"
    assert rclip_ref() is None, "WNNM retained its `rclip` node"
