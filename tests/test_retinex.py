"""``core.vsfeel.Retinex`` against ``vsmasktools.retinex(fast=True)``.

Both round once at the end, so an integer sample is at most one code off. A
percentile is rounded too, to 1/65535, and where it sits on a tie the whole frame
stretches by up to two codes more. That is chance, so it may happen in one frame
of three. A frame of nothing but rounding noise (an even f32 frame) has no right
answer and is not tested.

Run from the repository root:  tools/test.sh tests/test_retinex.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import CLIP_FRAMES, F16_STEP, cpu_node, require_optional, transfers
from harness import Case, assert_same, make_clip, pixels

require_optional("vsmasktools")

from vsmasktools import retinex

# Largest difference from the last rounding alone, and with a percentile's tie.
TOL = {
    "GRAY16": (1.0, 3.0),
    "GRAYH": (2 * F16_STEP, 2 * F16_STEP),  # the step from 1.0 up
    "GRAYS": (2e-6, 5e-5),
}

CASES = [
    Case(fmt, args) for fmt in TOL for args in ({}, {"sigma": [50, 200, 350], "upper_thr": 0.005})
]
CASES += [
    Case("GRAY16", args)
    for args in (
        {"sigma": [90, 7, 500, 3]},  # unsorted, and more output rows per tile
        {"sigma": [1, 2]},  # a small image as large as the plane is a copy
        {"sigma": [1000, 2000]},  # the smallest image, 2x2
        {"lower_thr": 0.0, "upper_thr": 0.0},
        {"lower_thr": 0.1, "upper_thr": 0.15},
    )
]
# Tiles are 64x64.
CASES += [
    Case("GRAY16", {}, size=size)
    for size in ((613, 357), (129, 65), (64, 64), (17, 9), (3, 5), (1, 1))
]

rng = np.random.default_rng(3)
row, col = np.mgrid[0:180, 0:320]
dark_bars = (0.2 + col / 800 + rng.normal(0, 0.01, col.shape)) * ((row > 25) & (row < 155))
PICTURES = {
    "even": np.full(col.shape, 0.4),
    "black": np.zeros(col.shape),
    "letterbox": dark_bars.clip(0, 1),
    "text on black": 0.9 * ((row > 140) & (row < 160) & (col % 7 == 0)),
    "dark gradient": 0.06 + col / 6400 + rng.normal(0, 0.001, col.shape),
    "two codes": 0.5 + (col // 8 % 2) / 65535,
    "white noise": rng.random(col.shape),
}


def reference(clip, sigma=(25, 80, 250), lower_thr=0.001, upper_thr=0.001):
    return retinex(clip, sigma, lower_thr, upper_thr)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_matches_reference(case, tmp_path):
    clip = make_clip(case.fmt, case.size)
    actual, expected = vs.core.vsfeel.Retinex(clip, **case.args), reference(clip, **case.args)
    rounding, tie = TOL[case.fmt]
    frames = [(pixels(actual, n), pixels(expected, n)) for n in (0, 11, 23)]
    for n, (a, b) in enumerate(frames):
        assert_same(a, b, tmp_path, f"{case}, frame {n}", tie, 1.0)
    ties = sum(np.abs(a[0] - b[0].astype(np.float64)).max() > rounding for a, b in frames)
    assert ties <= 1, "a percentile is off in more than one frame"


@pytest.mark.parametrize("name", PICTURES)
def test_matches_reference_on_pictures(name, tmp_path):
    """Frames whose percentiles sit in one crowded bin, or whose range is tiny."""
    samples = np.rint(PICTURES[name] * 65535)

    def write(n, f):
        f = f.copy()
        np.asarray(f[0])[:] = samples
        return f

    blank = vs.core.std.BlankClip(None, 320, 180, vs.GRAY16, 1, keep=True)
    clip = vs.core.std.ModifyFrame(blank, blank, write)
    actual, expected = vs.core.vsfeel.Retinex(clip), reference(clip)
    assert_same(pixels(actual, 0), pixels(expected, 0), tmp_path, name, TOL["GRAY16"][1], 1.0)


def test_takes_the_luma_and_stays_on_the_gpu(tmp_path):
    """A YUV clip gives the Gray result of its luma, with the frame's properties."""
    yuv = vs.core.std.GPUUpload(clip=vs.core.std.SetFrameProps(make_clip("YUV420P16"), MyTag=7))
    out, inserted = transfers(lambda: vs.core.vsfeel.Retinex(yuv))
    assert out.gpu_resident and not inserted, inserted
    assert out.format.id == vs.GRAY16
    assert out.get_frame(3).props["MyTag"] == 7
    gray = vs.core.vsfeel.Retinex(make_clip("GRAY16"))
    assert_same(pixels(out, 3), pixels(gray, 3), tmp_path, "luma of YUV")


def test_simultaneous_requests(tmp_path):
    """Every frame has its own counters, so frames in flight cannot mix."""
    clip = make_clip("GRAY16")
    serial = [pixels(vs.core.vsfeel.Retinex(clip), n) for n in range(CLIP_FRAMES)]
    node = cpu_node(vs.core.vsfeel.Retinex(clip))
    for n, future in enumerate([node.get_frame_async(n) for n in range(CLIP_FRAMES)]):
        with future.result(timeout=120) as f:
            actual = [np.asarray(plane).copy() for plane in f]
        assert_same(actual, serial[n], tmp_path, f"frame {n}")


@pytest.mark.parametrize(
    "fmt,args,message",
    [
        ("GRAY8", {}, "bitdepth"),
        ("RGB48", {}, "bitdepth"),
        ("GRAY16", {"sigma": [0.5, 80]}, ">= 1"),
        ("GRAY16", {"sigma": [float("nan"), 80]}, ">= 1"),
        ("GRAY16", {"sigma": [50]}, "two values"),
        ("GRAY16", {"lower_thr": -0.1}, "lower_thr"),
        ("GRAY16", {"upper_thr": 1.0}, "upper_thr"),
    ],
)
def test_rejects(fmt, args, message):
    clip = vs.core.std.BlankClip(format=getattr(vs, fmt), width=64, height=64, length=1)
    with pytest.raises(vs.Error, match=message):
        vs.core.vsfeel.Retinex(clip, **args)


def test_rejects_interlaced_frames():
    """The reference resizes each field on its own."""
    clip = vs.core.std.SetFieldBased(make_clip("GRAY16"), 1)
    with pytest.raises(vs.Error, match="interlaced"):
        vs.core.vsfeel.Retinex(clip).get_frame(0)
