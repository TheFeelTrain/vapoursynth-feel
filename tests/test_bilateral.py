"""Unit tests for core.vsfeel.Bilateral.

The committed tests/bigbuckbunny_360p_grain.mp4 clip (real 360p content with
baked-in grain) is used as the input: high-frequency noise on top of real
structure, edges and flat regions.

Reference comparisons run against core.vszipcl.Bilateral when that plugin is
installed: REF_TOL (1e-6 on the normalized [0, 1] scale) for float32, where
both sides compute the same math and measured diffs are float32 noise (~1e-8,
including the wide-sigma configs measured at 5.6e-9). u16 output is
compared in whole output codes (<= 1 LSB, 2 for the widest sigma), since both
sides round nearly identical f32 results once. Half input/output is a storage
width in the same f32 pipeline, so its agreement is bounded by one half ulp
(F16_TOL, measured 4.88e-4; see the note on the constant). Self-consistency
checks (determinism) remain exact at every depth.

Every reference comparison runs in a subprocess (``reference_compare``) so a
reference crash cannot take the pytest process down with it.

Run from the repository root:  tools/test.sh tests/test_bilateral.py -q
"""

import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    F16_STEP,
    assert_preserves_frame_props,
    cpu_node,
    eval_parallel,
    max_diff,
    plane_to_ndarray,
    plane as _plane,
    reference_compare,
    reference_or_skip,
    reference_spec,
)

pytestmark = pytest.mark.usefixtures("clip_grays")

SIGMA_SPATIAL = 3.0
SIGMA_COLOR = 0.05
REF_TOL = 1e-6

# Half is a storage width, not a precision: the f16 variant runs the f32
# arithmetic and narrows once at its store (round to nearest even, the
# reference's vstore_half_rte). Measured on the noise clip, every f16 config
# below lands at exactly one half step (F16_STEP) on a few tens of samples per
# frame; the two runs' f32 sums differ in their last bits, and the half store
# surfaces that as one step.
F16_TOL = F16_STEP


def _run(clip, **kwargs):
    """Bilateral as a clip the test can read pixels from (see conftest.cpu_node)."""
    return cpu_node(vs.core.vsfeel.Bilateral(clip, **kwargs))


def _compare(fmt, frames, params, guide=None):
    """Worst diff vs vszipcl over ``frames`` (subprocess; skips if absent)."""
    reference_or_skip("vszipcl", "Bilateral")
    spec = reference_spec("vszipcl", "Bilateral", fmt, frames=frames, kwargs=params, guide=guide)
    return reference_compare(spec)["maxdiff"]


_TIER_PROBE = r"""
import sys

import vapoursynth as vs

clip = vs.core.std.BlankClip(width=640, height=360, format=vs.GRAYS, length=2)
kwargs = {"sigma_spatial": float(sys.argv[1]), "sigma_color": 0.15}
if sys.argv[2] == "guide":
    kwargs["ref"] = vs.core.std.FlipVertical(clip)
vs.core.vsfeel.Bilateral(clip, **kwargs)
"""


def _bilateral_tiers(sigma_spatial, guide=False, env=None):
    """The (local, lds) of every pipeline a creation reported.

    A tier probe: the debug banner names the launch shape and the shared tile,
    which is how a test proves a forced limit reached the kernel it meant to
    cover rather than silently taking another one.
    """
    run_env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1", **(env or {})}
    proc = subprocess.run(
        [sys.executable, "-c", _TIER_PROBE, str(sigma_spatial), "guide" if guide else "none"],
        capture_output=True,
        text=True,
        timeout=600,
        env=run_env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return [
        (m.group(1), int(m.group(2)))
        for m in re.finditer(r"pipeline bilateral .* local=(\S+) lds=(\d+)", proc.stderr)
    ]


def test_bilateral_rejects_8bit(clip_gray8):
    """Only u16, f16, and f32 input is supported."""
    with pytest.raises(vs.Error):
        _run(clip_gray8)


def test_bilateral_rejects_10bit(clip_gray8):
    """Formats other than u16 integer, f16, and f32 must be rejected."""
    clip10 = vs.core.fmtc.bitdepth(clip_gray8, bits=10)
    with pytest.raises(vs.Error):
        _run(clip10)


# ---------------------------------------------------------------------------
# Reference sweeps (both bit depths, parameter grid)
# ---------------------------------------------------------------------------


def test_bilateral_staged_paths_match_the_in_place_path(clip_gray16, monkeypatch):
    """Input and output staging are byte copies, so neither may move a code.

    NVIDIA enables both by default; every other vendor reaches them only when a
    test forces them, so the read barrier and the output commit are unexercised
    there. Both arms are forced explicitly for the same reason.
    """
    params = dict(sigma_spatial=2.0, sigma_color=0.05)
    monkeypatch.setenv("VSFEEL_BILAT_STAGE", "0")
    monkeypatch.setenv("VSFEEL_BILAT_OSTAGE", "0")
    in_place = _run(clip_gray16, **params)
    for stage, ostage in (("1", "0"), ("0", "1"), ("1", "1")):
        monkeypatch.setenv("VSFEEL_BILAT_STAGE", stage)
        monkeypatch.setenv("VSFEEL_BILAT_OSTAGE", ostage)
        staged = _run(clip_gray16, **params)
        for n in (0, 7, 23):
            a, b = _plane(in_place.get_frame(n), 0), _plane(staged.get_frame(n), 0)
            assert np.array_equal(a, b), (stage, ostage, n)
    monkeypatch.delenv("VSFEEL_BILAT_STAGE", raising=False)
    monkeypatch.delenv("VSFEEL_BILAT_OSTAGE", raising=False)


def test_bilateral_pair_store_matches_the_element_store(clip_gray16, monkeypatch):
    """The two-column store packs both columns; it must not move a code.

    The pair is the only place the u16 store is hand-packed (and the only user
    of the aliased dword view of binding 1), so this is its arithmetic oracle:
    the element path writes the same two values as separate stores. Half is not
    covered: the host takes the pair for it on NVIDIA only.
    """
    params = dict(sigma_spatial=2.0, sigma_color=0.05)
    monkeypatch.setenv("VSFEEL_BILAT_PAIR_STORE", "0")
    element = _run(clip_gray16, **params)
    monkeypatch.setenv("VSFEEL_BILAT_PAIR_STORE", "1")
    pair = _run(clip_gray16, **params)
    for n in (0, 7, 23):
        a, b = _plane(element.get_frame(n), 0), _plane(pair.get_frame(n), 0)
        assert np.array_equal(a, b), n
    monkeypatch.delenv("VSFEEL_BILAT_PAIR_STORE", raising=False)


def test_bilateral_banner_names_the_store_path():
    """A plane whose pair fits must report the pair store; a stale mirror loses the win.

    Both store paths write the same pixels, so no reference comparison can catch
    a host test that disagrees with the shader's fold; the banner is the only
    place that decision is visible.
    """
    stderr = _tier_stderr()
    plan = re.search(
        r"\[bilat\] plane 0: \d+x\d+ tier=\S+ block=\d+x\d+ "
        r"cols=(\d+) lds=\d+ B pair=(\d+)",
        stderr,
    )
    assert plan, stderr[-2000:]
    cols, pair = int(plan.group(1)), int(plan.group(2))
    assert pair == (1 if cols == 2 else 0), (cols, pair)


WIDE = {"sigma_spatial": 8.0, "sigma_color": 0.15}
SOFT = {"sigma_spatial": 2.0, "sigma_color": 0.05}
MIXED = {"sigma_spatial": [2.0, 1.0, 3.0], "sigma_color": [0.05, 0.02, 0.1], "radius": [2, 1, 3]}
FLIPPED = {"kind": "flipvertical"}

# The formats differ in how a sample is loaded and stored, not in what happens between, so
# they share the settings out. The defaults are in test_defaults.py, cropped clips in
# test_geometry.py.
REFERENCE_CASES = [
    ("gray16", {"sigma_spatial": 1.0, "sigma_color": 0.02}, None),
    ("gray16", {"sigma_spatial": 4.0, "sigma_color": 0.05}, None),
    ("gray16", WIDE, None),
    ("grays", WIDE, None),
    ("grayh", {"sigma_spatial": 1.0, "sigma_color": 0.02}, None),
    # An explicit radius overrides the one from sigma_spatial.
    ("gray16", {**SOFT, "radius": 1}, None),
    # The plain gather, whose window is clipped at the border and not clamped
    ("gray16", {**SOFT, "use_shared_memory": False}, None),
    ("grayh", {**SOFT, "use_shared_memory": False}, None),
    ("grays", {**SOFT, "use_shared_memory": False}, None),
    # The shared and the plain kernel each load the guide, in every format.
    *((fmt, SOFT, FLIPPED) for fmt in ("gray16", "grayh", "grays")),
    *((fmt, {**SOFT, "use_shared_memory": False}, FLIPPED) for fmt in ("gray16", "grayh", "grays")),
    # A value per plane
    ("yuv420p16", {"sigma_spatial": [2.0, 1.0, 3.0], "radius": [2, 1, 3]}, None),
    ("yuv420ps", MIXED, None),
    ("yuv420ph", MIXED, None),
]


@pytest.mark.parametrize("fmt,kwargs,guide", REFERENCE_CASES, ids=str)
def test_bilateral_matches_reference(fmt, kwargs, guide):
    worst = _compare(fmt, (0, 11), kwargs, guide=guide)
    # Whole codes, with one more for the rounding of the widest window
    bound = {"s": REF_TOL, "h": F16_TOL}.get(fmt[-1], 2.0 if kwargs is WIDE else 1.0)
    assert worst <= bound, f"max diff {worst}"


@pytest.mark.parametrize("radius", [49, 50, 53])
def test_bilateral_wide_radius_gate_matches_reference_f32(clip_grays, radius):
    """The clipped-border tier must reproduce vszipcl's plain output exactly.

    R=50..52 is the band where vszipcl's own 16x8 tile stops fitting its 48 KiB
    budget and it drops to the plain gather, which clips the window instead of
    clamping it. Those planes run our shared kernel with `-DCLIP_BORDERS`, so
    every border pixel this compares is the clipped path's output.
    """
    worst = _compare(
        "grays",
        (0, 11),
        dict(sigma_spatial=2.0, sigma_color=0.05, radius=radius),
    )
    assert worst < REF_TOL, f"max diff {worst}"


@pytest.mark.parametrize(
    "fmt,tol,block",
    [
        ("gray16", 1.0, {}),
        ("grayh", F16_TOL, {}),
        ("gray16", 1.0, {"block_x": 8, "block_y": 16}),
        ("grayh", F16_TOL, {"block_x": 8, "block_y": 16}),
        ("grays", REF_TOL, {"block_x": 8, "block_y": 16}),
    ],
    ids=["u16", "f16", "u16-two", "f16-two", "f32-two"],
)
def test_bilateral_clipped_kernels_match_reference(fmt, tol, block):
    """The clipped-border kernel for one column, and the one for two, which takes a smaller
    block than a radius of 50 gets by itself."""
    spec = reference_spec(
        "vszipcl",
        "Bilateral",
        fmt,
        frames=(0,),
        kwargs=dict(sigma_spatial=2.0, sigma_color=0.05, radius=50),
        vsfeel_kwargs=block,
        crop={"left": 160, "right": 160, "top": 90, "bottom": 90},
    )
    assert reference_compare(spec)["maxdiff"] <= tol


_TIER_BANNER_SCRIPT = r"""
import json
import sys

import vapoursynth as vs

spec = json.loads(sys.argv[1])
core = vs.core
clip = core.std.BlankClip(width=1920, height=1080, format=vs.GRAY16, length=1)
core.vsfeel.Bilateral(clip, **spec)
"""


def _tier_stderr(**kwargs):
    """stderr of a creation run with the debug banner on."""
    env = {**os.environ, "MANGOHUD": "0", "VSFEEL_DEBUG": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _TIER_BANNER_SCRIPT, json.dumps(kwargs)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stderr


def _tier_banner(**kwargs):
    """(tier, block_x, block_y, cols, lds) from the creation banner."""
    stderr = _tier_stderr(**kwargs)
    plan = re.search(
        r"\[bilat\] plane 0: \d+x\d+ tier=(\S+) block=(\d+)x(\d+) "
        r"cols=(\d+) lds=(\d+) B",
        stderr,
    )
    assert plan, stderr[-2000:]
    return (
        plan.group(1),
        int(plan.group(2)),
        int(plan.group(3)),
        int(plan.group(4)),
        int(plan.group(5)),
    )


def _device_shared_memory():
    """The device's maxComputeSharedMemorySize, from the debug banner."""
    match = re.search(r"shared=(\d+) bytes", _tier_stderr())
    assert match, "no shared-memory limit in the device banner"
    return int(match.group(1))


def _wide_radius_plan(limit):
    """The R=51 plan on a device with `limit` bytes of LDS, or None.

    The kernel starts at the 32x16 launch tile and searches tall before wide
    (down to the 4x8 floor) for the largest shape that fits, preferring two
    tile columns. Measured: 64 KiB parts keep 32x16x1 (63,248 B), 48 KiB parts
    land on 8x8x1 (48,400 B). Encoding the pinned rule lets both classes be
    graded from one device.
    """
    for by in (16, 8):
        for bx in (32, 16, 8, 4):
            for cols in (2, 1):
                lds = (102 + bx * cols) * (102 + by) * 4  # 102 = 2 * radius 51
                if lds <= limit:
                    return ("shared+clipped", bx, by, cols, lds)
    return None


def test_bilateral_tier_pinned():
    """The tier follows the tile fit and the reference's border mode, not its budget.

    R=51 is the band where vszipcl's own 16x8 tile stops fitting its 48 KiB
    budget and it drops to the plain gather. Our one-column tile still fits a
    64 KiB device, so the plane keeps the shared kernel and takes the
    reference's *clipped* window at border groups instead of its clamped one;
    a 48 KiB device searches down to the largest fitting tile and keeps the
    same tier. R=9 is inside the reference's shared range, where both sides
    clamp (and the two-column tile fits). `use_shared_memory=0` still selects
    the plain kernel.
    """
    limit = _device_shared_memory()
    expected = _wide_radius_plan(limit)
    assert expected is not None, f"no shared tile fits {limit} B of LDS at R=51"
    assert _tier_banner(sigma_spatial=17.0, sigma_color=0.15) == expected
    assert _tier_banner(sigma_spatial=3.0, sigma_color=0.02) == (
        "shared",
        32,
        8,
        2,
        8528,
    )
    tier, _, _, _, lds = _tier_banner(sigma_spatial=17.0, sigma_color=0.15, use_shared_memory=0)
    assert tier == "plain" and lds == 0, (tier, lds)


def test_bilateral_preserves_frame_props(clip_grays):
    """Bilateral must republish the source frame's properties."""
    assert_preserves_frame_props(
        _run, clip_grays, sigma_spatial=SIGMA_SPATIAL, sigma_color=SIGMA_COLOR
    )


@pytest.mark.parametrize(
    "fmt,tol", [("yuv420ps", REF_TOL), ("yuv420p16", 1.0), ("yuv420ph", F16_TOL)]
)
def test_bilateral_x1_with_guide_matches_reference(fmt, tol):
    """The one-column shared kernel must index the guide through ref_offset.

    With a guide at radius 24, a 45056-byte cap leaves no room for luma's
    two-column tile (57344 B) but its one-column tile (40960 B) fits, while
    chroma's two-column tile still fits: both guide-reading shared forms run
    in one filter. That cap can only lower the reported limit, so the test
    runs only when the banner confirms the 32x16 one-column tile; a device
    that lands on another tier skips instead of silently grading it.
    """
    reference_or_skip("vszipcl", "Bilateral")
    env = {"VSFEEL_LIMIT_SHARED_MEMORY": "45056"}
    if ("32x16x1", 40960) not in _bilateral_tiers(8.0, guide=True, env=env):
        pytest.skip("this device's workgroup memory does not select the one-column tile")
    spec = reference_spec(
        "vszipcl",
        "Bilateral",
        fmt,
        frames=(0, 11, 23),
        kwargs=dict(sigma_spatial=[8.0, 1.0, 1.0], sigma_color=[0.15, 0.05, 0.05]),
        guide=FLIPPED,
    )
    worst = reference_compare(spec, env=env)["maxdiff"]
    assert worst <= tol, f"max diff {worst}"


def test_bilateral_small_lds_matches_reference_borders(clip_grays):
    """A 16 KiB device must keep the reference's clamped border semantics.

    At radius 24 vszipcl's 16x8 tile is 14336 B, so it stays on its shared
    kernel at the Vulkan workgroup-memory floor, while the old fixed-shape
    gate dropped the plane to the plain gather whose clipped window differs on
    the frame edge (measured 9.3e-2 max, interior exact). The shape floor
    means a shared tile always fits when the reference's does, so this is f32
    noise now. This is the regression net for the tier decision, not just for
    the pixels: plain-vs-clamped is invisible on a 64 KiB device.
    """
    spec = reference_spec(
        "vszipcl",
        "Bilateral",
        "grays",
        frames=(0, 11, 23),
        kwargs=dict(sigma_spatial=8.0, sigma_color=0.15),
    )
    worst = reference_compare(spec, env={"VSFEEL_LIMIT_SHARED_MEMORY": "16384"})["maxdiff"]
    assert worst < REF_TOL, f"max diff {worst}"


def test_bilateral_per_plane_lds_tiers_match_reference_f32(clip_grays, monkeypatch):
    """Planes of one instance may take different shared kernels.

    The shared kernel computes two output columns per thread when its wider
    tile fits, and falls back to one column otherwise; the choice is per plane.
    With radius 24 on luma and 3 on chroma at the auto 32x16 block, a 24576-byte
    limit rejects luma's two-column tile (28672 B) but not its one-column one
    (20480 B), while chroma's two-column tile (6160 B) still fits: the two tiers
    run side by side in one filter. Both must track vszipcl.
    """
    monkeypatch.setenv("VSFEEL_LIMIT_SHARED_MEMORY", "24576")
    worst = _compare(
        "yuv420ps",
        (0, 11, 23),
        dict(sigma_spatial=[8.0, 1.0, 1.0], sigma_color=[0.15, 0.05, 0.05]),
    )
    assert worst < REF_TOL, f"max diff {worst}"


def test_bilateral_f16_is_f32_rounded(clip_yuv420ph):
    """The half path is the f32 pipeline plus one store rounding, on every plane.

    Widening half to f32 is exact, so both runs have the same input. This fails first if
    the half variant ever grows other arithmetic, such as a half LDS tile, which the
    reference comparison could hide behind its tolerance.
    """
    widened = vs.core.resize.Point(clip_yuv420ph, format=vs.YUV420PS)
    half, full = (_run(clip, **SOFT) for clip in (clip_yuv420ph, widened))
    assert max_diff(half, full) <= F16_TOL


# ---------------------------------------------------------------------------
# Workgroup shape (block_x / block_y)
# ---------------------------------------------------------------------------
#
# vszipcl hardcodes 16x8 and takes no block args, so these are checked for
# exact shape-invariance instead (the kernel is a per-pixel gather, so the
# shape is a pure launch parameter); the default shape is anchored to vszipcl
# by the sweeps above.


@pytest.mark.parametrize("block_x,block_y", [(32, 8), (64, 1), (1, 64), (4, 4)])
def test_bilateral_block_shape_does_not_change_output(clip_gray16, block_x, block_y):
    kwargs = dict(sigma_spatial=3.0, sigma_color=0.05)
    default = _run(clip_gray16, **kwargs)
    shaped = _run(clip_gray16, block_x=block_x, block_y=block_y, **kwargs)
    assert max_diff(default, shaped) == 0.0


def test_bilateral_rejects_negative_block_dimensions(clip_grays):
    """A negative block dimension is an error, like block_x=0.

    It used to wrap in the unsigned device-limit comparison and silently become
    the 16x16 default, which made a typo a no-op.
    """
    kwargs = dict(sigma_spatial=3.0, sigma_color=0.05)
    for bx, by in [(-1, 8), (8, -1), (0, 8), (8, 0)]:
        with pytest.raises(vs.Error, match="must be positive"):
            _run(clip_grays, block_x=bx, block_y=by, **kwargs)


def test_bilateral_gray_reads_the_first_value_only(clip_grays):
    scalar = _run(clip_grays, sigma_spatial=2.0, sigma_color=0.05)
    array = _run(clip_grays, sigma_spatial=[2.0, 1.5, 1.0], sigma_color=[0.05, 0.03, 0.02])
    assert max_diff(scalar, array, frames=(0, 11)) == 0.0


# ---------------------------------------------------------------------------
# Per-plane processing mask (unprocessed planes share from the source)
# ---------------------------------------------------------------------------
#
# A zero sigma_spatial/sigma_color turns a plane off. On YUV that leaves the
# output allocated through newVideoFrame2 with the source chroma planes, so the
# unprocessed chroma must be passed through bit-identically while the luma is
# still filtered. No other test reaches that share path.


def test_bilateral_zero_chroma_sigma_shares_chroma(clip_yuv420p16):
    src = clip_yuv420p16
    out = _run(src, sigma_spatial=[2.0, 0.0, 0.0])
    assert max_diff(out, src, planes=(0,)) > 0.0
    assert max_diff(out, src, planes=(1, 2)) == 0.0


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_bilateral_rejects_negative_sigma(clip_grays):
    with pytest.raises(vs.Error):
        _run(clip_grays, sigma_spatial=-1.0)
    with pytest.raises(vs.Error):
        _run(clip_grays, sigma_color=-1.0)


def test_bilateral_rejects_nonpositive_radius(clip_grays):
    for bad in (0, -1):
        with pytest.raises(vs.Error):
            _run(clip_grays, radius=bad)


def test_bilateral_rejects_oversized_radius(clip_grays):
    """A radius past 32767 wraps the signed-32-bit tile and distance math; it
    must be refused at creation. Only construction happens here, so a missing
    check fails instead of dispatching a kernel that never finishes.
    """
    with pytest.raises(vs.Error):
        vs.core.vsfeel.Bilateral(clip_grays, sigma_spatial=3.0, sigma_color=0.05, radius=32768)


def test_bilateral_rejects_sigma_spatial_that_derives_oversized_radius(clip_grays):
    """The auto-derived radius (``round(3*sigma_spatial)``, capped at 1e6) must
    hit the same bound as an explicit one."""
    with pytest.raises(vs.Error):
        vs.core.vsfeel.Bilateral(clip_grays, sigma_spatial=1e6, sigma_color=0.05)


def test_bilateral_parallel_load_matches_serial(clip_grays):
    """The pipelined multi-frame request path must match sequential requests."""
    params = dict(sigma_spatial=3.0, sigma_color=0.05)
    par = eval_parallel(_run, clip_grays, dtype=np.float32, **params)
    ref = cpu_node(_run(clip_grays, **params))
    for n in range(clip_grays.num_frames):
        seq = plane_to_ndarray(ref.get_frame(n), 0, np.float32)
        assert np.array_equal(par[n], seq), f"parallel/serial mismatch at frame {n}"


# ---------------------------------------------------------------------------
# fast=1: the samples of vszip's BilateralDirect
# ---------------------------------------------------------------------------

# vszip sums the pixels in float32, vsfeel their differences from the centre
# pixel. Against float64, vszip is off by up to 2.5e-6 and vsfeel by 3e-7.
FAST_TOL = {"gray16": 1.0, "yuv420p16": 1.0, "grays": 4e-6, "grayh": F16_TOL}


@pytest.mark.parametrize(
    "fmt,params,guide",
    [
        ("gray16", {}, None),
        ("grayh", {}, None),
        ("grays", {}, None),
        ("yuv420p16", {}, None),
        ("gray16", dict(sigma_spatial=6.0, sigma_color=0.1), None),
        ("gray16", dict(radius=12), None),
        ("gray16", dict(radius=13), None),
        ("gray16", {}, "flipvertical"),
        ("grayh", {}, "flipvertical"),
        ("grays", {}, "flipvertical"),
        ("gray16", dict(use_shared_memory=0), "flipvertical"),
    ],
    ids=[
        "u16",
        "f16",
        "f32",
        "yuv420-u16",
        "wide-sigma-u16",
        "fourth-ring-unrolled-u16",
        "fourth-ring-u16",
        "guide-u16",
        "guide-f16",
        "guide-f32",
        "plain-guide-u16",
    ],
)
def test_bilateral_fast_matches_vszip(fmt, params, guide):
    """Up to radius 12 the kernel is unrolled; above, it walks the rings."""
    reference_or_skip("vszip", "BilateralDirect")
    spec = reference_spec(
        "vszip",
        "BilateralDirect",
        fmt,
        frames=(0, 11),
        kwargs=params,
        vsfeel_kwargs=dict(fast=1),
        vsfeel_filter="Bilateral",
        guide=guide and {"kind": guide},
    )
    worst = reference_compare(spec)["maxdiff"]
    assert worst <= FAST_TOL[fmt], f"max diff {worst}"


@pytest.mark.parametrize(
    "params",
    [dict(radius=2, use_shared_memory=0), dict(sigma_spatial=45.0)],
    ids=["plain", "broad"],
)
def test_bilateral_fast_repeats_the_edge(params):
    """vszip reads the whole window there. The exact plain kernel would clip it."""
    reference_or_skip("vszip", "BilateralDirect")
    spec = reference_spec(
        "vszip",
        "BilateralDirect",
        "gray16",
        frames=(0,),
        kwargs=params,
        vsfeel_kwargs=dict(fast=1),
        vsfeel_filter="Bilateral",
        crop=dict(left=288, right=288, top=156, bottom=156),
        upload=True,
    )
    worst = reference_compare(spec)["maxdiff"]
    assert worst <= 1.0, f"max diff {worst} codes"


def test_bilateral_fast_keeps_the_exact_kernel_at_radius_2():
    """vszip reads the whole window there, so there is nothing to leave out."""
    assert _tier_banner(fast=1)[0] == "fast"
    assert _tier_banner(fast=1, radius=2)[0] == "shared"
