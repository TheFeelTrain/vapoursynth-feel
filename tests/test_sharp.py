"""Tests for FineSharp, ContraSharp and ContraDehalo, the GPU ``fine_sharp``,
``contrasharpening`` and ``contrasharpening_dehalo`` of vsrgtools.

Integer clips have to be identical to the reference. That includes the last bit of
its curve, which akarin.Expr divides with the CPU's own estimate of a reciprocal:
FineSharp does the same on the CPU it runs on. Floats are within rounding, but for a
sample here and there where a mode of Repair has a tie.

Run from the repository root:  tools/test.sh tests/test_sharp.py -q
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

import vsrgtools
from vsrgtools import contrasharpening, contrasharpening_dehalo, fine_sharp

FLOAT_ROUNDING = 5e-6
FLOAT_FLIPS = 2e-5  # of the samples of a frame

CHROMA = {"planes": [0, 1, 2]}
FINE_CASES = [
    *((fmt, {}) for fmt in ("GRAY8", "GRAY10", "GRAY16", "GRAYS", "YUV420P16", "RGB48")),
    *((fmt, {"mode": 1}) for fmt in ("GRAY8", "GRAY16", "YUV444PS")),
    # Every strength, on its own and off. 0.3 is nothing for 8 bits.
    *(("GRAY16", {"sstr": s}) for s in (0, 0.3, 1.5, 8)),
    ("GRAY8", {"sstr": 0.3}),
    ("GRAY16", {"cstr": 0}),
    ("GRAY16", {"cstr": 1.3}),
    *((fmt, {"xstr": x}) for fmt in ("GRAY16", "GRAYS") for x in (0, 0.5, 1)),
    # The curve.
    ("GRAY16", {"lstr": 1.2, "pstr": 2, "ldmp": 0.1, "hdmp": 1}),
    ("GRAYS", {"lstr": 1.2, "pstr": 2, "ldmp": 0.1, "hdmp": 1}),
    # Terms that cancel out of the curve, and so change the reference's rounding.
    *(("GRAY16", {"sstr": 8, **off}) for off in ({"pstr": 1}, {"ldmp": 0}, {"hdmp": 0})),
    *(("GRAY10", {"pstr": 0.5, **off}) for off in ({}, {"ldmp": 0}, {"hdmp": 0})),
]


@pytest.fixture
def small_median(monkeypatch):
    """zsmooth's Median crashes on planes narrower than one of the CPU's vectors."""

    def median(clip, radius=1, *_args, planes=None, **_kwargs):
        def apply(n, f):
            out = f.copy()
            for p in range(f.format.num_planes):
                box = np.pad(np.asarray(f[p]), radius, mode="reflect")
                box = np.lib.stride_tricks.sliding_window_view(box, (2 * radius + 1,) * 2)
                np.asarray(out[p])[:] = np.median(box, axis=(2, 3))
            return out

        return clip.std.ModifyFrame(clip, apply)

    monkeypatch.setattr(vsrgtools.sharp, "median_blur", median)
    monkeypatch.setattr(vsrgtools.blur, "median_blur", median)
    monkeypatch.setattr(vsrgtools.contra, "median_blur", median)


def softened(clip):
    """What a denoiser leaves for ContraSharp to sharpen."""
    return clip.std.BoxBlur(hradius=1, hpasses=2, vradius=1, vpasses=2)


def assert_matches(actual, expected, tmp_path, label, frames=(0, 11), planes=None):
    assert actual.gpu_resident and actual.format.id == expected.format.id
    for n in frames:
        a, b = pixels(actual, n), pixels(expected, n)
        if planes is not None:
            a, b = ([side[p] for p in planes] for side in (a, b))
        if expected.format.sample_type == vs.INTEGER:
            assert_same(a, b, tmp_path, f"{label}, frame {n}")
            continue
        for x, y in zip(a, b, strict=True):
            flips = np.count_nonzero(~(np.abs(x - y) <= FLOAT_ROUNDING)) / x.size
            assert flips <= FLOAT_FLIPS, f"{label}, frame {n}: {flips:.1e} of the samples"


@pytest.mark.parametrize("fmt,kwargs", FINE_CASES, ids=str)
def test_fine_sharp(fmt, kwargs, tmp_path):
    clip = make_clip(fmt)
    out = clip.vsfeel.FineSharp(**kwargs)
    assert_matches(out, fine_sharp(clip, **kwargs), tmp_path, kwargs)


def test_default_cstr_is_scipys_spline():
    """`cstr` left out is what scipy's spline gives, over all that people use."""
    from scipy.interpolate import CubicSpline

    spline = CubicSpline(
        (0, 0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 8.0, 255.0),
        (0, 0.1, 0.6, 0.9, 1.0, 1.09, 1.15, 1.19, 1.249, 1.5),
    )
    clip = make_clip("GRAYS", size=(64, 48))
    for s in [*np.arange(1, 41) / 8, 6.3, 7.99, 8, 8.01, 20, 100, 255]:
        left_out = pixels(clip.vsfeel.FineSharp(sstr=s), 0)
        given = pixels(clip.vsfeel.FineSharp(sstr=s, cstr=float(spline(s))), 0)
        assert np.array_equal(left_out, given), s


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16", "GRAYS"])
def test_strength_follows_the_range(fmt, tmp_path):
    """Of each frame. The reference takes the first one's."""
    clip = make_clip(fmt)
    limited, full = (clip.std.SetFrameProps(_Range=r) for r in (0, 1))
    mixed = vs.core.vsfeel.FineSharp(limited[0] + full[1])
    for n, one in enumerate((limited, full)):
        assert_matches(mixed, fine_sharp(one), tmp_path, f"range {n}", (n,))


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16", "YUV444PS"])
# One mode of every kind; HQDering, which shares the code, has them all.
@pytest.mark.parametrize("mode", [0, 3, 8, 10, 14, 17, 21, 27])
def test_contra_sharp(fmt, mode, tmp_path):
    clip = make_clip(fmt)
    flt = softened(clip)
    planes = list(range(clip.format.num_planes))
    out = vs.core.vsfeel.ContraSharp(flt, clip, mode=mode, planes=planes)
    expected = contrasharpening(flt, clip, mode=mode, planes=planes)
    assert_matches(out, expected, tmp_path, mode)


def extremes(clip, seed):
    """Noise up to both ends of the range, so that Repair's costs go past them. Whole
    numbers have many samples right there. Floats do not, as those would have ties, which
    rounding decides."""
    is_float = clip.format.sample_type == vs.FLOAT
    peak = 2**clip.format.bits_per_sample - 1

    def fill(n, f):
        out, rng = f.copy(), np.random.default_rng(seed)
        for p, plane in enumerate(out):
            values = rng.random(np.shape(plane))
            if is_float:
                values -= 0.5 if p else 0
            else:
                values = np.rint((values * 1.6 - 0.3).clip(0, 1) * peak)
            np.asarray(plane)[:] = values
        return out

    return clip[0].std.ModifyFrame(clip[0], fill)


# One mode above 24 changes the code of all planes, if its own plane is selected.
@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420P16", "YUV444P16", "YUV444PS"])
@pytest.mark.parametrize(
    "mode,planes",
    [
        ([3, 1, 2], [0, 1, 2]),
        ([14, 6], [0, 1, 2]),
        ([3, 26, 28], [0, 1, 2]),
        ([8, 27, 24], [0, 1, 2]),
        ([16, 5, 28], [0, 1, 2]),
        ([8, 6, 28], [0, 1]),
        ([25, 21, 26], [1, 2]),
    ],
    ids=str,
)
def test_contra_sharp_modes_per_plane(fmt, mode, planes, tmp_path):
    clip = make_clip(fmt, size=(240, 120))
    args = {"mode": mode, "planes": planes}
    contra = vs.core.vsfeel.ContraSharp
    footage, noise = (softened(clip), clip), (extremes(clip, 1), extremes(clip, 2))
    for flt, src in (footage, noise):
        for given in ({}, {"sharp": extremes(clip, 3) * flt.num_frames}):
            expected = contrasharpening(flt, src, **args, **given)
            assert_matches(contra(flt, src, **args, **given), expected, tmp_path, mode, (0,))
    # After FineSharp's many steps the noise of floats has ties too.
    flt, src = noise if clip.format.sample_type == vs.INTEGER else footage
    expected = contrasharpening(flt, src, **args, sharp=fine_sharp)
    assert_matches(contra(flt, src, **args, fine=1), expected, tmp_path, "one pass", (0,))


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16", "YUV420P16", "GRAYS"])
def test_contra_sharp_with_fine_sharp(fmt, tmp_path):
    """In one pass, and as two filters."""
    clip = make_clip(fmt)
    flt = softened(clip)
    contra = vs.core.vsfeel.ContraSharp
    expected = contrasharpening(flt, clip, sharp=fine_sharp)
    assert_matches(contra(flt, clip, fine=True), expected, tmp_path, "one pass")
    assert_matches(contra(flt, clip, sharp=flt.vsfeel.FineSharp()), expected, tmp_path, "two")

    strong = flt.vsfeel.FineSharp(sstr=4, mode=1)
    expected = contrasharpening(flt, clip, sharp=lambda c: fine_sharp(c, sstr=4, mode=1))
    assert_matches(contra(flt, clip, sharp=strong), expected, tmp_path, "strong")


DEHALO_FORMATS = [
    *("GRAY8", "GRAY10", "GRAY16", "GRAYS", "RGB48"),
    *("YUV420P8", "YUV420P16", "YUV444P16", "YUV444PS"),
]


@pytest.mark.parametrize(
    "fmt,kwargs",
    [(fmt, {}) for fmt in DEHALO_FORMATS]
    + [(fmt, {"level": 0.5, "alpha": 1}) for fmt in ("GRAY16", "GRAYS")]
    + [(fmt, {"level": -8}) for fmt in ("GRAY8", "GRAY16", "GRAYS")],
    ids=str,
)
def test_contra_dehalo(fmt, kwargs, tmp_path):
    """On footage, and on noise with both ends of the range."""
    clip = make_clip(fmt)
    planes = list(range(clip.format.num_planes))
    for flt, src in ((softened(clip), clip), (extremes(clip, 1), extremes(clip, 2))):
        expected = contrasharpening_dehalo(flt, src, **kwargs, planes=planes)
        out = vs.core.vsfeel.ContraDehalo(flt, src, **kwargs, planes=planes)
        assert_matches(out, expected, tmp_path, kwargs, (0, flt.num_frames - 1))


# The smallest plane, and around the tiles of 116x16.
@pytest.mark.usefixtures("small_median")
@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16", "GRAYS"])
@pytest.mark.parametrize("size", [(6, 6), (7, 70), (116, 16), (117, 17), (122, 22), (233, 33)])
def test_contra_dehalo_sizes(fmt, size, tmp_path):
    clip = make_clip(fmt, size=size)
    for flt, src in ((softened(clip), clip), (extremes(clip, 1), extremes(clip, 2))):
        expected = contrasharpening_dehalo(flt, src)
        out = vs.core.vsfeel.ContraDehalo(flt, src)
        assert_matches(out, expected, tmp_path, size, (0,))


# The smallest frame, and around the tiles of 120x16 and 124x16.
@pytest.mark.usefixtures("small_median")
@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16", "GRAYS"])
@pytest.mark.parametrize("size", [(4, 4), (5, 70), (120, 16), (121, 17), (125, 33), (244, 20)])
def test_sizes(fmt, size, tmp_path):
    clip = make_clip(fmt, size=size)
    flt = clip.std.Convolution([1, 2, 1, 2, 4, 2, 1, 2, 1])
    for mode in (0, 1):
        out = flt.vsfeel.FineSharp(mode=mode, sstr=3)
        assert_matches(out, fine_sharp(flt, mode=mode, sstr=3), tmp_path, f"fine {mode}")
    contra = vs.core.vsfeel.ContraSharp
    assert_matches(contra(flt, clip), contrasharpening(flt, clip), tmp_path, "own")
    expected = contrasharpening(flt, clip, sharp=fine_sharp)
    assert_matches(contra(flt, clip, fine=True), expected, tmp_path, "one pass")


def test_half_is_rounded_float(tmp_path):
    src = make_clip("YUV420PH")
    half = (softened(src), src)
    full = [c.resize.Point(format=vs.YUV420PS) for c in half]
    contra = vs.core.vsfeel.ContraSharp
    for name, make in (
        ("fine", lambda flt, _: flt.vsfeel.FineSharp()),
        ("own", lambda flt, src: contra(flt, src, **CHROMA)),
        ("one pass", lambda flt, src: contra(flt, src, fine=True, **CHROMA)),
        ("dehalo", lambda flt, src: vs.core.vsfeel.ContraDehalo(flt, src, **CHROMA)),
    ):
        for n in (0, 23):
            expected = [plane.astype(np.float16) for plane in pixels(make(*full), n)]
            assert_same(pixels(make(*half), n), expected, tmp_path, f"{name} {n}", **HALF_TIES)


def test_simultaneous_requests(tmp_path):
    clip = make_clip("YUV420P16")
    serial, node = (cpu_node(clip.vsfeel.FineSharp()) for _ in range(2))
    for n, future in enumerate([node.get_frame_async(n) for n in range(CLIP_FRAMES)]):
        with future.result(timeout=120) as f:
            actual = [np.asarray(plane).copy() for plane in f]
        assert_same(actual, pixels(serial, n), tmp_path, f"frame {n}")


def test_stays_on_the_gpu_and_copies_the_rest():
    """The reference's fine_sharp changes the planes that are not selected."""
    clip = make_clip("YUV420P16")
    flt, src = (vs.core.std.GPUUpload(clip=c) for c in (softened(clip), clip))
    contra = vs.core.vsfeel.ContraSharp
    for make, chosen in (
        (lambda: flt.vsfeel.FineSharp(planes=[1]), [1]),
        (lambda: contra(flt, src), [0]),
        (lambda: contra(flt, src, fine=True, planes=1), [1]),
        (lambda: contra(flt, src, sharp=flt.vsfeel.FineSharp(), planes=[0, 2]), [0, 2]),
        (lambda: vs.core.vsfeel.ContraDehalo(flt, src), [0]),
        (lambda: vs.core.vsfeel.ContraDehalo(flt, src, planes=[1, 2]), [1, 2]),
    ):
        out, inserted = transfers(make)
        assert out.gpu_resident and not inserted, inserted
        for p, (a, b) in enumerate(zip(pixels(out, 3), pixels(flt, 3), strict=True)):
            assert np.array_equal(a, b) == (p not in chosen), f"plane {p}"
    assert_preserves_frame_props(lambda c: c.vsfeel.FineSharp(), clip)
    assert_preserves_frame_props(lambda c: contra(c, c), clip)


@pytest.mark.parametrize(
    "fmt,size,kwargs,message",
    [
        ("GRAY16", (64, 64), {"mode": 2}, '"mode" must be 0 or 1'),
        ("GRAY16", (64, 64), {"xstr": 1.1}, '"xstr" must be'),
        ("GRAY16", (64, 64), {"pstr": 0}, '"pstr" must be'),
        ("GRAY16", (64, 64), {"sstr": float("nan")}, '"sstr" must be'),
        ("GRAY16", (64, 3), {}, "at least 4x4"),
        ("YUV420P16", (64, 64), {"planes": [0, 3]}, "out of range"),
        ("GRAY32", (64, 64), {}, "8 to 16-bit integer"),
    ],
)
def test_fine_sharp_rejects(fmt, size, kwargs, message):
    clip = vs.core.std.BlankClip(None, *size, getattr(vs, fmt), length=1)
    with pytest.raises(vs.Error, match=message):
        clip.vsfeel.FineSharp(**kwargs)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"mode": 25}, '"mode" must be'),
        ({"mode": [29, 3]}, '"mode" must be'),
        ({"radius": 2}, '"radius" of 1'),
        ({"src": "short"}, '"src" must match'),
        ({"sharp": "short"}, '"sharp" must match'),
        ({"sharp": "clip", "fine": True}, "does not go with"),
    ],
    ids=str,
)
def test_contra_sharp_rejects(kwargs, message):
    clip = vs.core.std.BlankClip(None, 64, 64, vs.GRAY16, length=2)
    clips = {"clip": clip, "short": clip[0]}
    args = {"src": clip, **{k: clips.get(str(v), v) for k, v in kwargs.items()}}
    with pytest.raises(vs.Error, match=message):
        vs.core.vsfeel.ContraSharp(clip, **args)


@pytest.mark.parametrize(
    "size,kwargs,message",
    [
        ((64, 64), {"level": float("inf")}, '"level" and "alpha" must be'),
        ((64, 64), {"alpha": 1e39}, '"level" and "alpha" must be'),
        ((64, 5), {}, "at least 6x6"),
    ],
    ids=str,
)
def test_contra_dehalo_rejects(size, kwargs, message):
    clip = vs.core.std.BlankClip(None, *size, vs.GRAY16, length=1)
    with pytest.raises(vs.Error, match=message):
        vs.core.vsfeel.ContraDehalo(clip, clip, **kwargs)
