"""Tests for Unsharpen, the GPU ``vsrgtools.unsharpen``.

Its own blur is GaussBlur's, so the reference gets that one, through vsfeel's backend. With
a finished blurred clip the result is the reference's own, at every depth. Whole numbers
have to be identical, floats may differ in the last digit.

Run from the repository root:  tools/test.sh tests/test_unsharpen.py -q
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

require_optional("vsrgtools")

import vsfeel
from vsrgtools import box_blur, gauss_blur, unsharpen

FLOAT_ROUNDING = 5e-7


def assert_matches(actual, expected, tmp_path, label, frames=(0, 11)):
    assert actual.gpu_resident and actual.format.id == expected.format.id
    is_float = actual.format.sample_type == vs.FLOAT
    tolerance = {"tol": FLOAT_ROUNDING, "share": 1.0} if is_float else {}
    for n in frames:
        a, b = pixels(actual, n), pixels(expected, n)
        assert_same(a, b, tmp_path, f"{label}, frame {n}", **tolerance)


def feel_blur(sigma):
    return lambda clip: gauss_blur(clip, sigma, backend=vsfeel.Backend)


# One pass with each of its tiles, and two passes.
@pytest.mark.parametrize(
    "fmt,sigma",
    [
        *((fmt, sigma) for fmt in ("GRAY16", "GRAYS") for sigma in (0.5, 1.5, 4.0, 12.0, 30.0)),
        *((fmt, sigma) for fmt in ("YUV420P16", "RGBS") for sigma in (1.5, 30.0)),
    ],
)
def test_matches_reference(fmt, sigma, tmp_path):
    clip = make_clip(fmt)
    for strength in (1.0, 0.3, -2.5):
        expected = unsharpen(clip, strength, feel_blur(sigma))
        actual = clip.vsfeel.Unsharpen(strength, sigma)
        assert_matches(actual, expected, tmp_path, f"strength {strength}", (0,))


def test_defaults_match_reference(tmp_path):
    clip = make_clip("YUV420P16")
    with vsfeel.Backend():
        expected = unsharpen(clip)
    assert_matches(clip.vsfeel.Unsharpen(), expected, tmp_path, "defaults")


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY9", "YUV420P8", "YUV420P10", "RGB48", "YUV444PS"])
def test_finished_blur_matches_reference(fmt, tmp_path):
    """The original's own default is one of them."""
    clip = make_clip(fmt)
    for blur in (lambda c: gauss_blur(c, 1.5), box_blur):
        for strength in (1.0, 1.7, -0.6):
            actual = clip.vsfeel.Unsharpen(strength, blur=blur(clip))
            assert_matches(actual, unsharpen(clip, strength, blur), tmp_path, strength, (0,))
    actual = clip.vsfeel.Unsharpen(blur=gauss_blur(clip, 1.5))
    assert_matches(actual, unsharpen(clip), tmp_path, "the original's default")


@pytest.mark.parametrize(
    "bits,sigma", [(8, 1.5), (8, 12.0), (8, 30.0), (10, 1.5), (12, 30.0), (15, 1.5), (15, 12.0)]
)
def test_blur_below_16_bits(bits, sigma, tmp_path):
    """GaussBlur takes 16 bits only. The same blur of the same numbers, as floats."""
    fmt = vs.core.query_video_format(vs.GRAY, vs.INTEGER, bits).id
    clip = make_clip("GRAY16").resize.Point(format=fmt)[0]

    def copy(n, f):
        out = f[0].copy()
        np.asarray(out[0])[:] = np.rint(np.asarray(f[1][0]))
        return out

    def raw(n, f):
        out = f[0].copy()
        np.asarray(out[0])[:] = np.asarray(f[1][0])
        return out

    empty = vs.core.std.BlankClip(clip, format=vs.GRAYS)
    floats = empty.std.ModifyFrame([empty, clip], raw)
    blurred = clip.std.ModifyFrame([clip, cpu_node(floats.vsfeel.GaussBlur(sigma))], copy)
    expected = unsharpen(clip, 1.3, blurred)
    assert_matches(clip.vsfeel.Unsharpen(1.3, sigma), expected, tmp_path, bits, (0,))


def test_arguments_per_plane(tmp_path):
    clip = make_clip("YUV420P16")
    out = clip.vsfeel.Unsharpen([1, 0, -0.5], [1.5, 1.5, 0.8])
    for p, (strength, sigma) in enumerate(((1, 1.5), (0, 1.5), (-0.5, 0.8))):
        one = clip.std.ShufflePlanes(p, vs.GRAY)
        expected = unsharpen(one, strength, feel_blur(sigma))
        assert_matches(out.std.ShufflePlanes(p, vs.GRAY), expected, tmp_path, f"plane {p}", (0,))


def test_half_is_rounded_float(tmp_path):
    half = make_clip("YUV420PH")
    full = half.resize.Point(format=vs.YUV420PS)
    for args in ({}, {"sigma": 30}):
        expected = [x.astype(np.float16) for x in pixels(full.vsfeel.Unsharpen(**args), 0)]
        assert_same(
            pixels(half.vsfeel.Unsharpen(**args), 0), expected, tmp_path, "f16", **HALF_TIES
        )
    blur = half.resize.Bilinear(640, 360, src_left=1.5)
    expected = pixels(full.vsfeel.Unsharpen(blur=blur.resize.Point(format=full.format.id)), 0)
    expected = [x.astype(np.float16) for x in expected]
    assert_same(pixels(half.vsfeel.Unsharpen(blur=blur), 0), expected, tmp_path, "f16", **HALF_TIES)


def test_simultaneous_requests(tmp_path):
    """Frames in flight at once do not share the two passes' buffer."""
    clip = make_clip("YUV420P16")
    serial, node = (cpu_node(clip.vsfeel.Unsharpen(sigma=30)) for _ in range(2))
    for n, future in enumerate([node.get_frame_async(n) for n in range(CLIP_FRAMES)]):
        with future.result(timeout=120) as f:
            actual = [np.asarray(plane).copy() for plane in f]
        assert_same(actual, pixels(serial, n), tmp_path, f"frame {n}")


def test_stays_on_the_gpu_and_copies_the_rest():
    clip = make_clip("YUV420P16")
    gpu = vs.core.std.GPUUpload(clip=clip)
    blurred = gpu.vsfeel.GaussBlur(2)
    for make in (
        lambda: gpu.vsfeel.Unsharpen(planes=[0, 2]),
        lambda: gpu.vsfeel.Unsharpen(sigma=[1.5, 0, 1.5]),
        lambda: gpu.vsfeel.Unsharpen(blur=blurred, strength=[1, 0, 1]),
        lambda: gpu.vsfeel.Unsharpen(0),
    ):
        out, inserted = transfers(make)
        assert out.gpu_resident and not inserted, inserted
        same = [np.array_equal(a, b) for a, b in zip(pixels(out, 3), pixels(clip, 3), strict=True)]
        assert same in ([False, True, False], [True] * 3), same
    assert all(same), "strength 0 has to return the clip"
    assert_preserves_frame_props(lambda c: c.vsfeel.Unsharpen(), clip)
    assert_preserves_frame_props(lambda c: c.vsfeel.Unsharpen(blur=c), clip)


@pytest.mark.parametrize(
    "fmt,kwargs,message",
    [
        ("GRAY16", {"strength": float("nan")}, '"strength" must be'),
        ("GRAY16", {"sigma": -1}, '"sigma" must be'),
        ("GRAY16", {"sigma": 25}, "too large for the plane"),
        ("GRAY16", {"blur": "clip", "sigma": 1}, "does not go with"),
        ("GRAY16", {"blur": "short"}, '"blur" must match'),
        ("YUV420P16", {"planes": 3}, "out of range"),
        ("GRAY32", {}, "8 to 16-bit integer"),
    ],
    ids=str,
)
def test_rejects(fmt, kwargs, message):
    clip = vs.core.std.BlankClip(None, 64, 64, getattr(vs, fmt), length=2)
    clips = {"clip": clip, "short": clip[0]}
    args = {k: clips.get(str(v), v) for k, v in kwargs.items()}
    with pytest.raises(vs.Error, match=message):
        clip.vsfeel.Unsharpen(**args)
