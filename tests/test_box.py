"""Unit tests for core.vsfeel.Box.

The oracle is ``vskernels.Box`` (resize2's ``resize2.Custom`` with the box
kernel), which is also what ``vsaa.based_aa`` uses for an integer ``rfactor``.
Every depth (u16, f16, f32) and every color family are compared on the committed
bigbuckbunny_360p_grain.mp4 clip, whose grain exercises every tap window.
Downscales average their tap window; upscales are a single-tap gather (zimg's
box is one source pixel wide there) and are compared just as strictly.

Run from the repository root:  tools/test.sh tests/test_box.py -q
"""

# The optional oracles are imported through require_optional, which must run
# before the imports it guards.
# ruff: noqa: E402

import ctypes
import os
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
    plane_to_ndarray,
    plane as _plane,
    require_optional,
    transfers as _transfers,
)

require_optional("vskernels")
from vskernels import Box

# Measured agreement with resize2, per downscale ratio, on the 640x360 fixture:
#
#   u16: bit-exact whenever every tap count is a power of two, which is also
#        every fractional ratio that only ever pairs one or two source pixels.
#        Where resize2's own float32 quantisation of 1/count is inexact (the tap
#        counts 3, 5, 6, 7) a handful of codes move, never more than 2.
#   f32: within 1-2 ulp of the peak at most ratios; ratio 6 (640x360 ->
#        107x60) differs by 1-4 ulp on most samples (max 1.8e-7 on RADV,
#        2.4e-7 on NVIDIA, the two sides' divide lowering differing per device),
#        so its bound keeps headroom.
#
# (ratio, u16 bound in whole codes, f32 bound as a fraction of the peak)
RATIOS = [
    (2, 0, 0.0),
    (4, 0, 1.2e-7),
    (8, 0, 1.2e-7),
    (1.5, 0, 0.0),
    (1.25, 0, 0.0),
    (1.75, 0, 0.0),
    (1.1, 0, 0.0),
    (4 / 3, 0, 0.0),
    (3, 2, 2.4e-7),
    (2.5, 2, 2.4e-7),
    (3.5, 1, 2.4e-7),
    (5, 2, 2.4e-7),
    (6, 1, 3.0e-7),
    (20, 1, 2.4e-7),  # four rows and four groups at once
]

# The per-ratio bounds for the ratios the color sweep uses, so a color case is
# graded at its own measured ratio instead of the loosest sibling.
RATIO_REL = {ratio: rel_bound for ratio, _, rel_bound in RATIOS}
RATIO_ABS = {ratio: abs_bound for ratio, abs_bound, _ in RATIOS}

# Upscales are single-tap gathers at every depth, so they are bit-exact; the
# factors (input/output) cover integer and fractional ratios.
UPSCALE_RATIOS = [0.5, 0.25, 2 / 3, 0.75, 0.8, 4 / 7, 0.4, 2 / 7, 0.125]

# Subsampled formats need even chroma planes, so their fractional ratios are
# limited to the ones that keep the lattice legal (resize2 rejects the rest).
COLOR_CASES = [
    ("yuv420p16", 2),
    ("yuv420p16", 4),
    ("yuv422p16", 2),
    ("yuv422p16", 4),
    ("yuv420ps", 2),
    ("yuv420ps", 4),
    ("yuv422ps", 2),
    ("yuv444p16", 2),
    ("yuv444p16", 4),
    ("yuv444p16", 1.5),
    ("rgb48", 2),
    ("rgb48", 4),
    ("rgb48", 1.5),
    ("rgbs", 2),
    ("rgbs", 4),
    ("rgbs", 1.5),
]

# Half is a storage width, not a precision: the f16 path reads and writes the
# clip's own 2-byte samples, every accumulator is f32, and the column averages
# and the output are rounded to half (round-to-nearest-even, the reference's
# vstore_half_rte). Measured against resize2 on the GRAYH
# fixture over all 24 frames: bit-exact at 2, 4, 1.5, 1.25, 1.75, 1.1
# and 4/3, and one half step (4.88e-4 at the unit peak) at 3, 2.5, 3.5, 5 (our
# f32 divide can flip a half tie) and at 6, 8 (resize2's own f16 tap window
# straddles two 8-tap blocks). The ratio sweeps read frame 0;
# test_box_oracle_holds_on_every_frame re-checks every frame at ratio 2.

# (ratio, worst absolute difference)
F16_RATIOS = [
    (2, 0.0),
    (4, 0.0),
    (8, F16_STEP),
    (1.5, 0.0),
    (1.25, 0.0),
    (1.75, 0.0),
    (1.1, 0.0),
    (4 / 3, 0.0),
    (3, F16_STEP),
    (2.5, F16_STEP),
    (3.5, F16_STEP),
    (5, F16_STEP),
    (6, F16_STEP),
]

# The f16 bound for the ratios the half color sweep uses (all measured 0).
RATIO_F16 = dict(F16_RATIOS)

# Half mirrors of COLOR_CASES, on the fixtures built from their f32 siblings.
COLOR_CASES_F16 = [
    ("yuv420ph", 2),
    ("yuv420ph", 4),
    ("yuv444ph", 2),
    ("yuv444ph", 4),
    ("yuv444ph", 1.5),
    ("rgbh", 2),
    ("rgbh", 4),
    ("rgbh", 1.5),
]

# Subsampled upsamples (input/output factor), covering both integer and
# fractional ratios and the chroma planes' own tap tables.
UPSCALE_COLOR_CASES = [
    ("yuv420p16", 0.5),
    ("yuv422p16", 0.5),
    ("yuv420ps", 0.5),
    ("yuv444p16", 2 / 3),
    ("rgb48", 0.5),
    ("rgbs", 2 / 3),
]

UPSCALE_COLOR_CASES_F16 = [
    ("yuv420ph", 0.5),
    ("yuv444ph", 2 / 3),
    ("rgbh", 0.5),
]


def _px(node, p=0, n=0):
    """One u16 plane of one frame as int64.

    Widened deliberately: the u16 operands are whole integer codes and
    subtracting two uint16 arrays wraps (``0 - 1 == 65535``), which would turn a
    one-code difference into a full-scale one. The float paths use ``_pxf32``:
    reading a [0,1] float as int64 truncates it to 0 (or 1 at exactly 1.0).
    """
    return _plane(cpu_node(node).get_frame(n), p).astype(np.int64)


def _pxf32(node, p=0, n=0):
    """One float plane of one frame as float64."""
    return _plane(cpu_node(node).get_frame(n), p).astype(np.float64)


def _box(clip, width, height):
    return vs.core.vsfeel.Box(clip, width=width, height=height)


def _ref(clip, width, height):
    return Box().scale(clip, width, height, (0, 0))


def _worst(clip, width, height, planes):
    """(worst absolute, worst peak-relative) u16 difference over `planes`."""
    worst_abs = worst_rel = 0.0
    for p in planes:
        ref, out = _px(_ref(clip, width, height), p), _px(_box(clip, width, height), p)
        d = float(np.abs(ref - out).max())
        worst_abs = max(worst_abs, d)
        worst_rel = max(worst_rel, d / max(1.0, float(np.abs(ref).max())))
    return worst_abs, worst_rel


def _worst_f32(clip, width, height, planes):
    """(worst absolute, worst peak-relative) f32 difference over `planes`."""
    worst_abs = worst_rel = 0.0
    for p in planes:
        ref = _pxf32(_ref(clip, width, height), p)
        out = _pxf32(_box(clip, width, height), p)
        d = float(np.abs(ref - out).max())
        worst_abs = max(worst_abs, d)
        worst_rel = max(worst_rel, d / max(1.0, float(np.abs(ref).max())))
    return worst_abs, worst_rel


def _target(clip, ratio):
    return round(clip.width / ratio), round(clip.height / ratio)


def _pxf(node, p=0, n=0):
    """One half plane of one frame as float64, read in its native dtype."""
    return _plane(cpu_node(node).get_frame(n), p, dtype=np.float16).astype(np.float64)


def _worst_f16(clip, width, height, planes):
    """Worst absolute difference over `planes` on the half path."""
    worst = 0.0
    for p in planes:
        ref = _pxf(_ref(clip, width, height), p)
        out = _pxf(_box(clip, width, height), p)
        worst = max(worst, float(np.abs(ref - out).max()))
    return worst


# ---------------------------------------------------------------------------
# Reference comparison: u16 and f32
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ratio,abs_bound,rel_bound", RATIOS)
def test_agrees_with_resize2_u16(clip_gray16, ratio, abs_bound, rel_bound):
    """The integer path reproduces resize2's Box within the measured bound."""
    w, h = _target(clip_gray16, ratio)
    abs_d, _ = _worst(clip_gray16, w, h, [0])
    assert abs_d <= abs_bound, f"{ratio}: max|d|={abs_d} > {abs_bound}"


@pytest.mark.parametrize("ratio,abs_bound,rel_bound", RATIOS)
def test_agrees_with_resize2_float(clip_grays, ratio, abs_bound, rel_bound):
    """The float path reproduces resize2's Box to float32 rounding."""
    w, h = _target(clip_grays, ratio)
    _, rel_d = _worst_f32(clip_grays, w, h, [0])
    assert rel_d <= rel_bound, f"{ratio}: rel={rel_d} > {rel_bound}"


@pytest.mark.parametrize("fmt,ratio", COLOR_CASES)
def test_agrees_with_resize2_color(request, fmt, ratio):
    """Every plane agrees, with the subsampled planes on their own lattice."""
    clip = request.getfixturevalue(f"clip_{fmt}")
    w, h = _target(clip, ratio)
    out = _box(clip, w, h)
    assert out.format.num_planes == clip.format.num_planes
    assert (out.width, out.height) == (w, h)
    planes = list(range(clip.format.num_planes))
    if clip.format.sample_type == vs.INTEGER:
        abs_d, _ = _worst(clip, w, h, planes)
        bound = RATIO_ABS[ratio]
        assert abs_d <= bound, f"{ratio}: max|d|={abs_d} > {bound}"
    else:
        _, rel_d = _worst_f32(clip, w, h, planes)
        bound = RATIO_REL[ratio]
        assert rel_d <= bound, f"{ratio}: rel={rel_d} > {bound}"


# ---------------------------------------------------------------------------
# Reference comparison: upscales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ratio", UPSCALE_RATIOS)
def test_upscale_agrees_with_resize2_u16(clip_gray16, ratio):
    """An upscale is a single-tap gather, so it reproduces resize2 exactly."""
    w, h = _target(clip_gray16, ratio)
    abs_d, _ = _worst(clip_gray16, w, h, [0])
    assert abs_d == 0, f"{ratio}: max|d|={abs_d}"


@pytest.mark.parametrize("ratio", UPSCALE_RATIOS)
def test_upscale_agrees_with_resize2_float(clip_grays, ratio):
    """The float path is exact too: weight 1.0 needs no rounding."""
    w, h = _target(clip_grays, ratio)
    _, rel_d = _worst_f32(clip_grays, w, h, [0])
    assert rel_d == 0.0, f"{ratio}: rel={rel_d}"


@pytest.mark.parametrize("ratio", UPSCALE_RATIOS)
def test_upscale_agrees_with_resize2_f16(clip_grayh, ratio):
    """The half path stores each gathered sample unchanged."""
    w, h = _target(clip_grayh, ratio)
    worst = _worst_f16(clip_grayh, w, h, [0])
    assert worst == 0.0, f"{ratio}: max|d|={worst}"


@pytest.mark.parametrize("fmt,ratio", UPSCALE_COLOR_CASES)
def test_upscale_agrees_with_resize2_color(request, fmt, ratio):
    """Every plane is exact, including the subsampled planes on their lattice."""
    clip = request.getfixturevalue(f"clip_{fmt}")
    w, h = _target(clip, ratio)
    out = _box(clip, w, h)
    assert out.format.num_planes == clip.format.num_planes
    assert (out.width, out.height) == (w, h)
    planes = list(range(clip.format.num_planes))
    if clip.format.sample_type == vs.INTEGER:
        abs_d, _ = _worst(clip, w, h, planes)
        assert abs_d == 0, f"{ratio}: max|d|={abs_d}"
    else:
        _, rel_d = _worst_f32(clip, w, h, planes)
        assert rel_d == 0.0, f"{ratio}: rel={rel_d}"


@pytest.mark.parametrize("fmt,ratio", UPSCALE_COLOR_CASES_F16)
def test_upscale_agrees_with_resize2_color_f16(request, fmt, ratio):
    """The half color planes are exact upscale gathers too."""
    clip = request.getfixturevalue(f"clip_{fmt}")
    w, h = _target(clip, ratio)
    worst = _worst_f16(clip, w, h, list(range(clip.format.num_planes)))
    assert worst == 0.0, f"{ratio}: max|d|={worst}"


def test_mixed_axis_directions_match_resize2(clip_gray16, clip_grays, clip_grayh):
    """One axis up, the other down: the exact gather commutes with the average.

    The upscaled pass is a copy, so it does not matter on which side of the
    rounded intermediate resize2 puts it.
    """
    cases = (
        (clip_gray16, _worst, (1280, 180)),
        (clip_gray16, _worst, (320, 720)),
        (clip_grays, _worst_f32, (1280, 180)),
        (clip_grayh, _worst_f16, (320, 720)),
    )
    for clip, worst_fn, (w, h) in cases:
        worst = worst_fn(clip, w, h, [0])
        worst = worst[0] if isinstance(worst, tuple) else worst
        assert worst == 0, f"{clip.format.name} {w}x{h}: max|d|={worst}"


def test_odd_width_matches_resize2_upscale(clip_gray16):
    """613 -> {614, 920, 1226}: the boundary rule holds when growing too."""
    cropped = clip_gray16.std.Crop(right=27)
    for width in (614, 920, 1226):
        worst, _ = _worst(cropped, width, 180, [0])
        assert worst == 0, f"613->{width}: {worst} codes"


# zimg's WORD path multiplies by 14-bit integer coefficients whose row sum is
# exactly 16384 and rounds with (acc + 8192) >> 14, while this filter computes
# the exact equal-weight mean in f32. The two part wherever 1/count does not fit
# an integer coefficient, and by how much depends on the content: the 640x360
# fixture (real, band-limited) never moves more than 2 codes, while a full-range
# pseudo-random plane reaches these bounds (measured at 192x64).
HIGH_CONTRAST_BOUNDS = {2: 0, 3: 2, 2.5: 2, 5: 2, 6: 3, 7: 4}


def _pseudo_random_gray16(width=192, height=64):
    """A deterministic full-range 16-bit plane: 8830 distinct values."""
    rows = (
        (
            np.add.outer(
                np.arange(height, dtype=np.uint64) * 2654435761,
                np.arange(width, dtype=np.uint64) * 40503,
            )
            + 12345
        )
        >> 7
    ) & 0xFFFF
    rows = rows.astype(np.uint16)
    blank = vs.core.std.BlankClip(width=width, height=height, format=vs.GRAY16, color=0)

    def fill(n, f):
        out = f.copy()
        stride = out.get_stride(0)
        buf = np.ctypeslib.as_array(
            ctypes.cast(out.get_write_ptr(0), ctypes.POINTER(ctypes.c_uint8)),
            shape=(height, stride),
        )
        buf[:, : width * 2] = rows.view(np.uint8).reshape(height, width * 2)
        return out

    return blank.std.ModifyFrame(blank, fill)


@pytest.mark.parametrize("ratio", sorted(HIGH_CONTRAST_BOUNDS))
def test_u16_residual_is_the_reference_coefficient_quantization(ratio):
    """On adversarial content the u16 residual is the reference's coefficients.

    resize2 rounds each output from a 14-bit integer weighted sum, this filter
    from the exact f32 mean, so the two differ by a few codes wherever the tap
    count's reciprocal is not an integer coefficient, and by nothing at all where
    it is (the power-of-two ratios). The number is content-dependent: the
    fixture's real content stays within 2 codes, a full-range plane reaches the
    bounds below. Pinned so the residual is a known quantity rather than a
    tolerance nobody re-measures, and so a switch to an integer coefficient path
    has to update it deliberately.
    """
    clip = _pseudo_random_gray16()
    width, height = _target(clip, ratio)
    ref = _px(_ref(clip, width, height), 0)
    out = _px(_box(clip, width, height), 0)
    worst = float(np.abs(ref.astype(np.int64) - out.astype(np.int64)).max())
    assert worst <= HIGH_CONTRAST_BOUNDS[ratio], f"{ratio}: max|d|={worst}"


@pytest.mark.parametrize("width,height", [(48, 24), (288, 144), (960, 480), (48, 96)])
@pytest.mark.parametrize("fmt", ["420p16", "422p16", "440p16", "411p16", "420ph", "420ps"])
def test_chroma_siting_matches_resize2(clip_yuv444p16, fmt, width, height):
    """Subsampled chroma follows ``_ChromaLocation``, which can change per frame.

    The fixtures are all centre-sited, where the plane scales like a gray clip.
    Frame 0 has no property (resize2 assumes left). At 4x down and 5x up the
    shifted window crosses the plane's edge, on either side for top and bottom.
    """
    subsampling = {"420": (1, 1), "422": (1, 0), "440": (0, 1), "411": (2, 0)}[fmt[:3]]
    sample_type, bits, read = {
        "p16": (vs.INTEGER, 16, _px),
        "ph": (vs.FLOAT, 16, _pxf),
        "ps": (vs.FLOAT, 32, _pxf32),
    }[fmt[3:]]
    target = vs.core.query_video_format(vs.YUV, sample_type, bits, *subsampling)
    clip = clip_yuv444p16.std.CropAbs(192, 96, 200, 100)[0].resize.Bicubic(format=target.id)
    clip = vs.core.std.Splice(
        [clip.std.RemoveFrameProps("_ChromaLocation")]
        + [clip.std.SetFrameProps(_ChromaLocation=loc) for loc in range(6)]
    )
    out, ref = _box(clip, width, height), _ref(clip, width, height)
    bound = 1.2e-7 if fmt[3:] == "ps" else 0
    for n in range(clip.num_frames):
        for p in (1, 2):
            d = np.abs(read(out, p, n) - read(ref, p, n)).max()
            assert d <= bound, f"frame {n} plane {p}: max|d|={d}"


def test_rejects_unknown_chroma_location(clip_yuv420p16):
    """A value outside the six sitings is a frame error, as in resize2."""
    clip = clip_yuv420p16.std.SetFrameProps(_ChromaLocation=6)
    with pytest.raises(vs.Error, match="_ChromaLocation"):
        _box(clip, 320, 180).get_frame(0)


def test_chroma_planes_are_scaled(clip_yuv420p16):
    """A subsampled plane is averaged on its own lattice, not the luma's."""
    w, h = clip_yuv420p16.width // 2, clip_yuv420p16.height // 2
    out = cpu_node(_box(clip_yuv420p16, w, h))
    f = out.get_frame(0)
    assert (f.width, f.height) == (w, h)
    assert f.format.num_planes == 3
    # 640x360 -> 320x180 means chroma 320x180 -> 160x90
    assert _px(out, p=1).shape == (90, 160)
    assert _px(out, p=2).shape == (90, 160)


# ---------------------------------------------------------------------------
# Reference comparison: f16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ratio,bound", F16_RATIOS)
def test_agrees_with_resize2_f16(clip_grayh, ratio, bound):
    """The half path reproduces resize2's Box, bit-exact where its taps are."""
    w, h = _target(clip_grayh, ratio)
    worst = _worst_f16(clip_grayh, w, h, [0])
    assert worst <= bound, f"{ratio}: max|d|={worst} > {bound}"


@pytest.mark.parametrize("fmt,ratio", COLOR_CASES_F16)
def test_agrees_with_resize2_color_f16(request, fmt, ratio):
    """Every half plane agrees, with the subsampled planes on their own lattice."""
    clip = request.getfixturevalue(f"clip_{fmt}")
    w, h = _target(clip, ratio)
    out = _box(clip, w, h)
    assert out.format.id == clip.format.id
    assert (out.width, out.height) == (w, h)
    planes = list(range(clip.format.num_planes))
    worst = _worst_f16(clip, w, h, planes)
    bound = RATIO_F16[ratio]
    assert worst <= bound, f"{ratio}: max|d|={worst} > {bound}"


def test_box_oracle_holds_on_every_frame(clip_gray16, clip_grays, clip_grayh):
    """The oracle must hold on every frame, not only the frame-0 sweeps.

    Ratio 2 is bit-exact for every depth, so all 24 frames are compared with
    array equality; this is what backs the "all 24 frames" measurement in the
    f16 comment above.
    """
    for clip, reader in (
        (clip_gray16, _px),
        (clip_grays, _pxf32),
        (clip_grayh, _pxf),
    ):
        w, h = _target(clip, 2)
        ref = _ref(clip, w, h)
        out = _box(clip, w, h)
        for n in range(clip.num_frames):
            a = reader(ref, 0, n).astype(np.float64)
            b = reader(out, 0, n).astype(np.float64)
            assert np.array_equal(a, b), f"{clip.format.name} changed at frame {n}"


def test_f16_keeps_the_half_format(clip_grayh):
    """Half in, half out: the depth is neither widened nor reinterpreted."""
    w, h = _target(clip_grayh, 2)
    out = _box(clip_grayh, w, h)
    assert out.format.id == clip_grayh.format.id
    assert out.format.sample_type == vs.FLOAT
    assert out.format.bits_per_sample == 16


def test_chroma_planes_are_scaled_f16(clip_yuv420ph):
    """The subsampled half planes are averaged on their own lattice."""
    w, h = clip_yuv420ph.width // 2, clip_yuv420ph.height // 2
    out = cpu_node(_box(clip_yuv420ph, w, h))
    f = out.get_frame(0)
    assert (f.width, f.height) == (w, h)
    assert f.format.num_planes == 3
    assert _pxf(out, p=1).shape == (90, 160)
    assert _pxf(out, p=2).shape == (90, 160)


# ---------------------------------------------------------------------------
# Residency
# ---------------------------------------------------------------------------


def test_is_resident(clip_gray16):
    resident = vs.core.std.GPUUpload(clip=clip_gray16)
    node, transfers = _transfers(lambda: _box(resident, resident.width // 2, resident.height // 2))
    assert node.gpu_resident
    assert transfers == []


def test_is_resident_f16(clip_grayh):
    """The half path is GPU-resident too, with no inserted transfer."""
    resident = vs.core.std.GPUUpload(clip=clip_grayh)
    node, transfers = _transfers(lambda: _box(resident, resident.width // 2, resident.height // 2))
    assert node.gpu_resident
    assert transfers == []


# ---------------------------------------------------------------------------
# Self-consistency
# ---------------------------------------------------------------------------


def test_identity(clip_gray16):
    """Omitting the size, or asking for the input size, copies the plane."""
    nodes = [
        _box(clip_gray16, clip_gray16.width, clip_gray16.height),
        vs.core.vsfeel.Box(clip_gray16),
    ]
    for node in nodes:
        assert np.array_equal(_px(node), _px(clip_gray16))


def test_deterministic(clip_gray16):
    w, h = _target(clip_gray16, 2)
    a, b = _box(clip_gray16, w, h), _box(clip_gray16, w, h)
    for n in (0, 7, 23):
        assert np.array_equal(_px(a, n=n), _px(b, n=n))


def test_preserves_frame_props(clip_gray16):
    assert_preserves_frame_props(
        lambda clip, **kw: _box(clip, clip.width // 2, clip.height // 2), clip_gray16
    )


def test_identity_f16(clip_grayh):
    """The half plane copies exactly when neither axis is scaled."""
    nodes = [
        _box(clip_grayh, clip_grayh.width, clip_grayh.height),
        vs.core.vsfeel.Box(clip_grayh),
    ]
    for node in nodes:
        assert np.array_equal(_pxf(node), _pxf(clip_grayh))


def test_deterministic_f16(clip_grayh):
    w, h = _target(clip_grayh, 2)
    a, b = _box(clip_grayh, w, h), _box(clip_grayh, w, h)
    for n in (0, 7, 23):
        assert np.array_equal(_pxf(a, n=n), _pxf(b, n=n))


def test_f16_output_finite(clip_grayh):
    """Every half sample is finite and the filter is not a pixel drop."""
    w, h = _target(clip_grayh, 2)
    out = _box(clip_grayh, w, h)
    for n in range(out.num_frames):
        assert np.isfinite(_pxf(out, n=n)).all(), f"non-finite output at frame {n}"
    naive = cpu_node(vs.core.resize.Point(clip_grayh, w, h))
    assert not np.array_equal(_pxf(out), _pxf(naive))


def test_preserves_frame_props_f16(clip_grayh):
    assert_preserves_frame_props(
        lambda clip, **kw: _box(clip, clip.width // 2, clip.height // 2), clip_grayh
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_rejects_8bit(clip_gray8):
    with pytest.raises(Exception, match="bitdepth"):
        _box(clip_gray8, clip_gray8.width // 2, clip_gray8.height)


def test_rejects_non_positive(clip_grays):
    with pytest.raises(Exception, match="positive"):
        _box(clip_grays, 0, clip_grays.height)


# ---------------------------------------------------------------------------
# zimg boundary cases (odd / cropped source dimensions)
# ---------------------------------------------------------------------------
#
# resize2's tap set is decided by zimg's coordinate loop, not by a cell formula;
# at a boundary that lands exactly on a sample centre the two disagree. Odd
# source dimensions make that common (measured: 613 -> 306 and 613 -> 612), and
# the 640x360 fixtures used above never hit it.


def test_odd_width_matches_resize2_u16(clip_gray16):
    """613 -> {306,612} and 639 -> 319: one or two columns at the boundary."""
    for right, width in ((27, 306), (27, 612), (1, 319)):
        cropped = clip_gray16.std.Crop(right=right)
        worst, _ = _worst(cropped, width, 180, [0])
        # The copy's f32 divide is allowed 2.5 ULP, so a 3-tap boundary run can
        # move a code; the old cell formula moved thousands.
        assert worst <= 2, f"613->{width}: {worst} codes"


def test_odd_width_matches_resize2_f32(clip_grays):
    for right, width in ((27, 306), (27, 612), (1, 319)):
        cropped = clip_grays.std.Crop(right=right)
        _, worst = _worst_f32(cropped, width, 180, [0])
        # one float32 ulp at the unit peak (measured 1.19e-7 at 306 and 319)
        assert worst <= 1.2e-7, f"613->{width}: {worst} of peak"


def test_odd_width_matches_resize2_f16(clip_grayh):
    for right, width in ((27, 306), (27, 612), (1, 319)):
        cropped = clip_grayh.std.Crop(right=right)
        worst = _worst_f16(cropped, width, 180, [0])
        assert worst <= F16_STEP, f"613->{width}: {worst}"


def test_odd_height_matches_resize2_f32(clip_grays):
    """Rows have the same boundary rule."""
    cropped = clip_grays.std.Crop(bottom=7)  # 353 high
    _, worst = _worst_f32(cropped, 640, 176, [0])
    assert worst <= 1.2e-7, f"353->176: {worst} of peak"


def test_one_axis_omitted_matches_resize2(clip_gray16):
    """An axis that keeps its size takes the source's and passes through."""
    for kwargs, width, height in (
        ({"width": 320}, 320, clip_gray16.height),
        ({"height": 180}, clip_gray16.width, 180),
        ({"width": clip_gray16.width * 2}, clip_gray16.width * 2, clip_gray16.height),
        ({"height": clip_gray16.height * 2}, clip_gray16.width, clip_gray16.height * 2),
    ):
        out = cpu_node(vs.core.vsfeel.Box(clip_gray16, **kwargs))
        ref = _ref(clip_gray16, width, height)
        d = np.abs(_px(out, 0) - _px(ref, 0))
        assert d.max() <= 1, f"{kwargs}: {d.max()} codes"


def test_tiny_subsampled_target(clip_yuv420p16):
    """A legal small target (chroma 2x2/1x1) must match resize2 on every plane."""
    small = clip_yuv420p16.std.Crop(right=632, bottom=352)  # 8x8 luma
    for width, height in ((4, 4), (2, 2)):
        out = _box(small, width, height)
        ref = _ref(small, width, height)
        assert out.format.id == small.format.id
        for p in range(3):
            d = np.abs(_px(out, p) - _px(ref, p))
            assert d.max() <= 1, f"{width}x{height} plane {p}: {d.max()} codes"


_BAD_DIM_SCRIPT = """
import sys
import vapoursynth as vs

core = vs.core
fmt = getattr(vs, sys.argv[1])
clip = core.std.BlankClip(width=8, height=8, format=fmt, length=2)
try:
    core.vsfeel.Box(clip, width=int(sys.argv[2]), height=int(sys.argv[3]))
except vs.Error as exc:
    print("rejected: %s" % exc)
    raise SystemExit(0)
print("accepted")
raise SystemExit(1)
"""


def test_rejects_illegal_subsampled_output_dimensions():
    """An output size the format cannot store must be a vs.Error, not a crash.

    The output-stride probe frame is created at the requested size, and
    VapourSynth treats an illegal subsampled size as a fatal error (printing
    and terminating the process). This has to run in a subprocess because the
    pre-fix behaviour aborts the interpreter.
    """
    cases = (
        ("YUV420P16", 5, 4),
        ("YUV420P16", 4, 3),
        ("YUV422P16", 5, 4),
        ("YUV420PH", 5, 4),
    )
    for fmt, width, height in cases:
        proc = subprocess.run(
            [sys.executable, "-c", _BAD_DIM_SCRIPT, fmt, str(width), str(height)],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "MANGOHUD": "0"},
        )
        assert proc.returncode == 0, (
            f"{fmt} {width}x{height} did not return a normal error: "
            f"exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
        )
        assert "rejected:" in proc.stdout, proc.stdout
        assert "multiple of" in proc.stdout, proc.stdout


def test_box_parallel_load_matches_serial(clip_grays):
    """The pipelined multi-frame request path must match sequential requests."""
    par = eval_parallel(lambda c: _box(c, 320, 180), clip_grays, dtype=np.float32)
    ref = cpu_node(_box(clip_grays, 320, 180))
    for n in range(clip_grays.num_frames):
        seq = plane_to_ndarray(ref.get_frame(n), 0, np.float32)
        assert np.array_equal(par[n], seq), f"parallel/serial mismatch at frame {n}"
