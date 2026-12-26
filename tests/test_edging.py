"""Tests for EdgeCleaner, the GPU ``vsdehalo.edge_cleaner``.

Integer clips have to be identical to the reference. For floats its box blurs add
up a whole row or column, and AWarp cuts the slope of the result to 8 bits: where
that is a tie, a sample may come from strength/256 of a pixel further. So the tests
count the float samples that are off by more than rounding.

Run from the repository root:  tools/test.sh tests/test_edging.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    CLIP_FRAMES,
    assert_preserves_frame_props,
    cpu_node,
    require_optional,
    transfers,
)
from harness import HALF_TIES, assert_same, make_clip, pixels

require_optional("vsdehalo")

from vsdehalo import edge_cleaner
from vsmasktools import Kirsch, Prewitt

FLOAT_ROUNDING = 2e-6
# At most 5e-5 of the samples of a frame, measured on a Radeon 8060S, an RTX 5070 Ti,
# RTX 3060 and RTX 2080 Ti.
FLOAT_FLIPS = 2e-4

ALL = {"planes": [0, 1, 2]}
CASES = [
    *(("GRAY8", args, None) for args in ({}, {"smode": True})),
    *(("GRAY10", args, None) for args in ({}, {"smode": True, "hot": True})),
    *(("GRAY16", args, None) for args in ({}, {"hot": True}, {"smode": True})),
    *(("GRAYS", args, None) for args in ({}, {"smode": True, "hot": True})),
    # From 6 pixels on the warp reads the frame, not the tile. Both ways, and as
    # far as it goes.
    *(("GRAY16", {"strength": s, "rmode": 0}, None) for s in (-9, 60, 127, -128)),
    ("GRAYS", {"strength": 60, "rmode": 0}, None),
    # The smallest frame, and around the tile of 116x16 in 128x28.
    *(("GRAY16", {"smode": True}, s) for s in ((5, 5), (13, 40), (117, 17), (123, 23), (250, 97))),
    ("GRAY16", {"strength": 127}, (7, 6)),
    # Chroma: the luma's mask, made as small as each kind needs. None in 4:4:4.
    ("YUV420P8", ALL, None),
    ("YUV420P16", {**ALL, "smode": True}, None),
    ("YUV420P16", {"planes": [1, 2], "strength": 127}, (234, 98)),
    ("YUV422P16", ALL, (234, 98)),
    ("YUV411P8", ALL, (236, 98)),
    ("YUV440P8", ALL, (234, 98)),
    ("YUV410P8", {**ALL, "strength": 40}, (236, 100)),
    ("YUV444P16", ALL, (234, 98)),
    ("YUV420PS", {**ALL, "smode": True}, None),
    ("YUV420P16", ALL, (10, 6)),
    # RGB is full range without a property, which smode's levels depend on.
    ("RGB48", {**ALL, "smode": True}, (234, 98)),
]


def cleaned(clip, **kwargs):
    return clip.vsfeel.EdgeCleaner(**kwargs)


def assert_matches(clip, tmp_path, frames=(0, 11, 23), detector=None, **kwargs):
    actual = expected = None
    if detector is None:
        actual, expected = cleaned(clip, **kwargs), edge_cleaner(clip, **kwargs)
    else:
        mask = detector.edgemask(clip, 4 / 255)
        actual = cleaned(clip, edgemask=mask, **kwargs)
        expected = edge_cleaner(clip, edgemask=detector, **kwargs)
    assert actual.gpu_resident and actual.format.id == expected.format.id
    for n in frames:
        a, b = pixels(actual, n), pixels(expected, n)
        if clip.format.sample_type == vs.INTEGER:
            assert_same(a, b, tmp_path, f"{kwargs}, frame {n}")
            continue
        for p, (x, y) in enumerate(zip(a, b, strict=True)):
            flips = ~(np.abs(x - y) <= FLOAT_ROUNDING)
            # For these two the reference's AWarp multiplies the sample behind the plane by
            # 0. If that memory holds a NaN or infinity, they are wrong in the reference.
            flips[-2:, -1] = False
            share = np.count_nonzero(flips) / x.size
            assert share <= FLOAT_FLIPS, f"{kwargs}, frame {n}, plane {p}"


@pytest.mark.parametrize("fmt,kwargs,size", CASES, ids=str)
def test_matches_reference(fmt, kwargs, size, tmp_path):
    assert_matches(make_clip(fmt, size=size), tmp_path, **kwargs)


# One of every kind; HQDering, which shares the code, has them all. The width leaves no
# padding in a row: AWarp multiplies the sample after it by 0, which can be a NaN.
@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16", "YUV444PS"])
@pytest.mark.parametrize("mode", [0, 3, 6, 10, 12, 18, 23, 28])
def test_repair_modes(fmt, mode, tmp_path):
    clip = make_clip(fmt, size=(160, 91))
    planes = list(range(clip.format.num_planes))
    assert_matches(clip, tmp_path, (0, 11), rmode=mode, strength=40, planes=planes)


@pytest.mark.parametrize("mode", [6, 8, 16])
def test_costs_stop_at_8_bits(mode, tmp_path):
    """These modes cap a cost at the range of the samples. Bright dots get there."""
    dots = make_clip("GRAY8", size=(161, 91)).std.Lut(function=lambda x: x % 12 if x % 7 else 255)
    assert_matches(dots, tmp_path, (0, 11), rmode=mode, strength=40)


@pytest.mark.parametrize("kwargs", [{}, {"smode": True}], ids=str)
def test_floats_on_a_limit(kwargs, tmp_path):
    """With 16 levels of 8 bits many gradients are exactly 4 or 32 of 255, a limit of
    the mask. The order of its additions decides on which side a float falls."""
    levels = make_clip("GRAY8").std.Lut(function=lambda x: 40 + x % 17)
    clip = levels.resize.Point(format=vs.GRAYS, range_in_s="full")
    assert_matches(clip, tmp_path, (0, 11), **kwargs)


@pytest.mark.parametrize(
    "detector,fmt",
    [
        pytest.param(Kirsch(), "YUV420P16", id="Kirsch"),
        *(
            pytest.param(Prewitt(clamp=(2, 255)), fmt, id=f"clamp-{fmt}")
            for fmt in ("GRAY8", "GRAY16", "YUV420P16", "GRAYS")
        ),
    ],
)
def test_given_mask(detector, fmt, tmp_path):
    """Its own lower limit counts: with the clamp, samples below 4 of 255 stay."""
    clip = make_clip(fmt, size=(160, 98))  # no padding, see test_repair_modes
    planes = list(range(clip.format.num_planes))
    assert_matches(clip, tmp_path, (0, 11), detector, planes=planes)


def test_given_mask_with_smode(tmp_path):
    """The mask of the detail stays Prewitt, so its mask gives the default's picture."""
    assert_matches(make_clip("GRAY16"), tmp_path, (0, 11), Prewitt(), smode=True)


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY10", "GRAY16"])
def test_levels_follow_the_range(fmt, tmp_path):
    """Of each frame. The reference takes the first one's."""
    clip = make_clip(fmt)
    limited, full = (clip.std.SetFrameProps(_Range=r) for r in (0, 1))
    mixed = cleaned(limited[0] + full[1] + clip[2], smode=True)
    for n, one in enumerate((limited, full, clip)):
        expected = pixels(edge_cleaner(one, smode=True), n)
        assert_same(pixels(mixed, n), expected, tmp_path, f"frame {n}")


def test_half_is_rounded_float(tmp_path):
    clip = make_clip("YUV420PH")
    half = cleaned(clip, smode=True, **ALL)
    full = cleaned(vs.core.resize.Point(clip, format=vs.YUV420PS), smode=True, **ALL)
    for n in (0, 23):
        expected = [plane.astype(np.float16) for plane in pixels(full, n)]
        assert_same(pixels(half, n), expected, tmp_path, f"f16, frame {n}", **HALF_TIES)


def test_simultaneous_requests(tmp_path):
    """Frames in flight at once do not share the mask between luma and chroma."""
    clip = make_clip("YUV420P16")
    serial, node = (cpu_node(cleaned(clip, **ALL)) for _ in range(2))
    for n, future in enumerate([node.get_frame_async(n) for n in range(CLIP_FRAMES)]):
        with future.result(timeout=120) as f:
            actual = [np.asarray(plane).copy() for plane in f]
        assert_same(actual, pixels(serial, n), tmp_path, f"frame {n}")


@pytest.mark.parametrize("planes", [None, [1]], ids=str)
def test_stays_on_the_gpu_and_copies_the_rest(planes):
    clip = make_clip("YUV420P16")
    gpu = vs.core.std.GPUUpload(clip=clip)
    out, inserted = transfers(lambda: cleaned(gpu, planes=planes))
    assert out.gpu_resident and not inserted, inserted
    for p, (a, b) in enumerate(zip(pixels(out, 3), pixels(clip, 3), strict=True)):
        assert np.array_equal(a, b) == (p not in (planes or [0])), f"plane {p}"
    assert_preserves_frame_props(cleaned, clip)


@pytest.mark.parametrize(
    "fmt,size,kwargs,message",
    [
        ("GRAY16", (64, 64), {"strength": 128}, '"strength" must be'),
        ("GRAY16", (64, 64), {"strength": 124, "smode": True}, "and 123"),
        ("GRAY16", (64, 64), {"rmode": 25}, '"rmode" must be'),
        ("GRAY16", (64, 4), {}, "at least 5x5"),
        ("YUV420P16", (8, 4), {"planes": 1}, "at least"),
        ("YUV420P16", (64, 64), {"planes": [0, 3]}, "out of range"),
        ("YUV420P16", (64, 64), {"planes": 4}, "out of range"),
        ("YUV420P16", (64, 64), {"planes": [1, 1]}, "twice"),
        ("GRAY32", (64, 64), {}, "8 to 16-bit integer"),
    ],
)
def test_rejects(fmt, size, kwargs, message):
    clip = vs.core.std.BlankClip(None, *size, getattr(vs, fmt), length=1)
    with pytest.raises(vs.Error, match=message):
        cleaned(clip, **kwargs)


def test_rejects_another_mask():
    clip = vs.core.std.BlankClip(None, 64, 64, vs.GRAY16, length=2)
    for mask in (clip[0], clip.resize.Point(format=vs.GRAY8), clip.std.CropRel(2)):
        with pytest.raises(vs.Error, match="must match"):
            cleaned(clip, edgemask=mask)


@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420P16", "YUV440P8"])
def test_separated_fields(fmt, tmp_path):
    """Their chroma sits nearer to the field's own side of the frame."""
    assert_matches(make_clip(fmt).std.SeparateFields(tff=True), tmp_path, strength=30, **ALL)


def test_interlaced_chroma_is_an_error():
    """The reference resizes the mask of each field on its own."""
    clip = make_clip("YUV420P16").std.SetFrameProps(_FieldBased=2)
    pixels(cleaned(clip), 0)
    with pytest.raises(vs.Error, match="interlaced"):
        pixels(cleaned(clip, **ALL), 0)
