"""Tests for ``core.vsfeel.Hysteresis``, the GPU version of vapoursynth-hysteresis.

A mask has no rounding, so every comparison is exact. The reference carries marks from
one plane into the next, so each plane is compared with what it makes of that one alone.

Run from the repository root:  tools/test.sh tests/test_hysteresis.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import assert_preserves_frame_props, require_optional, transfers
from harness import make_clip, pixels

require_optional("vsdehalo")  # which brings the reference

core = vs.core


def still(planes, fmt, length=1):
    height, width = planes[0].shape
    blank = core.std.BlankClip(None, width, height, fmt, length=length, keep=True)

    def fill(n, f):
        f = f.copy()
        for plane, values in zip(f, planes, strict=True):
            np.asarray(plane)[:] = values
        return f

    return core.std.ModifyFrame(blank, blank, fill)


def assert_matches(seeds, marks, n=0, **kwargs):
    got = pixels(core.vsfeel.Hysteresis(seeds, marks, **kwargs), n)
    for p, plane in enumerate(got):
        want = pixels(core.hysteresis.Hysteresis(seeds, marks, planes=[p]), n)[p]
        assert np.array_equal(plane, want), (p, np.count_nonzero(plane != want))
    return got


def picture(name, width, height):
    """Lines one sample wide with gaps of one, each a single piece through all tiles."""
    marks = np.zeros((height, width), bool)
    if name == "snake":
        marks[::2] = True
        marks[1::4, -1] = marks[3::4, 0] = True
    elif name == "comb":
        marks[:, ::2] = marks[-1] = True
    elif name == "spiral":
        left, top, right, bottom = 0, 0, width - 1, height - 1
        while right - left > 3 and bottom - top > 3:
            marks[top, left:right] = marks[top:bottom, right] = True
            marks[bottom, left : right + 1] = marks[top + 2 : bottom, left] = True
            marks[top + 2, left : left + 2] = True
            left, top, right, bottom = left + 2, top + 2, right - 2, bottom - 2
    elif name == "corners":  # touch at corners only
        marks[::2, ::2] = marks[1::2, 1::2] = True
    elif name == "white":
        marks[:] = True
    else:  # around 0.41 random samples begin to hang together over the whole frame
        marks = np.random.default_rng(5).random((height, width)) < float(name)
    return marks


PICTURES = ["snake", "comb", "spiral", "corners", "white", "0.05", "0.3", "0.41"]


# The formats differ in how the marks are read, the pictures in how they hang together.
@pytest.mark.parametrize(
    "name,fmt",
    [
        *((name, vs.GRAY8) for name in PICTURES),
        *((name, fmt) for name in ("spiral", "0.41") for fmt in (vs.GRAY10, vs.GRAY16, vs.GRAYS)),
    ],
    ids=str,
)
def test_pictures_match_reference(name, fmt):
    marks = picture(name, 420, 300)
    peak = 1 if fmt == vs.GRAYS else 2 ** core.get_video_format(fmt).bits_per_sample - 1
    last = np.zeros_like(marks)
    last[tuple(np.argwhere(marks)[-1])] = True
    some = np.random.default_rng(6).random(marks.shape) < 0.002
    for seeds in (last, some, np.zeros_like(marks), ~marks):
        (got,) = assert_matches(still([seeds * peak], fmt), still([marks * peak], fmt))
        assert np.any(got) == np.any(seeds & marks)


# The passes work on 128 columns and 32 rows.
@pytest.mark.parametrize(
    "size", [(1, 1), (3, 200), (300, 2), (128, 32), (129, 33), (127, 64), (257, 97)]
)
def test_sizes_match_reference(size):
    for name in ("snake", "0.41"):
        marks = picture(name, *size)
        seeds = np.random.default_rng(7).random(marks.shape) < 0.02
        assert_matches(still([seeds], vs.GRAY8), still([marks], vs.GRAY8))


def test_every_sample_above_zero_is_set():
    """Also the smallest float, infinity, and integers above the peak. No number is not."""
    tiny = np.finfo(np.float32).smallest_subnormal
    floats = [0, -0.0, tiny, -tiny, 1e-20, 0.5, 1, 7, np.inf, -np.inf, np.nan, -np.nan, -1]
    for fmt, values in ((vs.GRAYS, floats), (vs.GRAY10, [0, 1, 1022, 1023, 1024, 65535])):
        row = np.repeat(np.array(values, np.float32 if fmt == vs.GRAYS else int), 3) * 1
        row[1::3] = row[2::3] = 0  # no two of them touch
        grid = np.zeros((9, row.size), row.dtype)
        grid[::2] = row
        white = np.full_like(grid, 1)
        (got,) = assert_matches(still([white], fmt), still([grid], fmt))
        (same,) = assert_matches(still([grid], fmt), still([grid], fmt))
        assert np.array_equal(got, same)
        with np.errstate(invalid="ignore"):
            assert np.array_equal(got != 0, grid > 0)


def test_half_floats():
    """The reference takes none, so the 32-bit result is the measure."""
    values = np.random.default_rng(8).choice(
        np.array([0, 6e-8, 0.5, 1, -1, np.nan, np.inf], np.float16), (2, 97, 131)
    )
    half, full = (
        pixels(core.vsfeel.Hysteresis(*(still([v], fmt) for v in values)), 0)[0]
        for fmt in (vs.GRAYH, vs.GRAYS)
    )
    assert half.dtype == np.float16 and np.array_equal(half, full)


@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV444P16, vs.YUV422PS, vs.RGB24])
def test_each_plane_by_itself(fmt):
    fmt = core.get_video_format(fmt)
    sizes = [(420, 300)] + [(420 >> fmt.subsampling_w, 300 >> fmt.subsampling_h)] * 2
    marks = [picture(name, *s) for name, s in zip(("0.3", "white", "snake"), sizes, strict=True)]
    seeds = [np.random.default_rng(p).random(m.shape) < 0.01 for p, m in enumerate(marks)]
    a, b = still(seeds, fmt.id), still(marks, fmt.id)
    assert_matches(a, b)
    # The others come from the first clip.
    got = pixels(core.vsfeel.Hysteresis(a, b, planes=[1]), 0)
    want = pixels(core.hysteresis.Hysteresis(a, b, planes=[1]), 0)
    assert all(np.array_equal(x, y) for x, y in zip(got, want, strict=True))
    assert np.array_equal(got[0], seeds[0]) and got[1].all()


def test_later_planes_keep_their_marks():
    """The reference gives one white plane and two black ones here."""
    white = core.std.BlankClip(None, 64, 64, vs.YUV444P8, length=1, color=[255] * 3)
    assert all(plane.all() for plane in pixels(core.vsfeel.Hysteresis(white, white), 0))


def test_shorter_second_clip_repeats_its_last_frame():
    clip = make_clip("GRAY8")
    seeds, marks = (core.std.Binarize(clip, t) for t in (150, 120))
    for n in (1, 5):
        assert_matches(seeds, marks[:3], n)


def masks(user):
    """What the functions of vs-jetpack that use the filter give it."""
    clip = make_clip("GRAY16")
    if user == "hq_dering":  # edges with their strength, and their median
        edges = core.std.Expr(core.std.Prewitt(clip), "x 15420 < 0 x ?")
        return core.std.Median(edges), edges
    if user == "HardsubLine":  # steep steps from left to right, and what was changed
        low = core.resize.Point(clip, format=vs.GRAY8)
        right = core.resize.Point(low, src_left=4)
        steps = core.std.Expr([low, right], "x y - abs 60 > 255 0 ?")
        changed = core.std.Expr([low, core.std.BoxBlur(low, 0, 5, 1, 5)], "x y - abs 25 > 255 0 ?")
        return steps, core.std.Maximum(core.std.Maximum(changed))
    small = core.resize.Bicubic(clip, 426, 240)  # descale_error_mask, two thresholds
    error = core.std.Expr([clip, core.resize.Bicubic(small, 640, 360)], "x y - abs")
    error = core.std.Maximum(core.std.Maximum(error))
    return tuple(core.std.Binarize(error, t) for t in (6000, 2000))


@pytest.mark.parametrize("user", ["hq_dering", "HardsubLine", "descale_error_mask"])
def test_masks_of_vsjetpack(user):
    seeds, marks = masks(user)
    (got,) = assert_matches(seeds, marks, 3)
    kept, all_marks = np.count_nonzero(got), np.count_nonzero(pixels(marks, 3)[0])
    assert 0 < kept < all_marks


def test_stays_on_the_gpu():
    seeds, marks = (core.std.GPUUpload(c) for c in masks("hq_dering"))
    out, inserted = transfers(lambda: core.vsfeel.Hysteresis(seeds, marks))
    assert out.gpu_resident and not inserted, inserted
    assert_preserves_frame_props(lambda c: core.vsfeel.Hysteresis(c, c), make_clip("GRAY16"))


@pytest.mark.parametrize(
    "clipa,clipb,kwargs,message",
    [
        ({}, {"width": 62}, {}, "same format and dimensions"),
        ({}, {"format": vs.YUV444P8}, {}, "same format and dimensions"),
        ({"format": vs.GRAY32}, {"format": vs.GRAY32}, {}, "8 to 16-bit"),
        ({}, {}, {"planes": [3]}, "out of range"),
        ({}, {}, {"planes": [0, 0]}, "specified twice"),
    ],
)
def test_rejects(clipa, clipb, kwargs, message):
    size = {"width": 64, "height": 64, "format": vs.YUV444P16, "length": 2}
    a, b = (core.std.BlankClip(None, **{**size, **c}) for c in (clipa, clipb))
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.Hysteresis(a, b, **kwargs)
