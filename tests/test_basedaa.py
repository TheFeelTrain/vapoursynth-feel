"""Tests for ``core.vsfeel.BasedAA``, the GPU ``vsaa.based_aa`` with NNEDI3.

The reference is ``vsaa.based_aa`` itself, with this plugin's NNEDI3, EEDI3 and fast
Bilateral, which have their own tests, and the half-pixel shift and all other steps on
the CPU. 16-bit integers have to match it exactly.

Run from the repository root:  tools/test.sh tests/test_basedaa.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import F16_STEP, assert_preserves_frame_props, cpu_node, require_optional, transfers
from harness import make_clip, pixels

for module in ("vsaa", "vsrgtools", "vskernels"):
    require_optional(module)

from vsaa import based_aa
from vskernels import Catrom
from vsrgtools import MeanMode

from vsfeel.vsaa import EEDI3, NNEDI3

core = vs.core

FORMATS = ("GRAY16", "GRAYS", "GRAYH")
# The largest difference: a float picture is rounded in fewer places (measured 2.4e-7),
# and a half one may land on the next half float.
TOLERANCE = {"GRAY16": 0, "GRAYS": 2e-6, "GRAYH": F16_STEP}


class CpuNNEDI3(NNEDI3):
    def _interpolate(self, clip, *args, **kwargs):
        return cpu_node(super()._interpolate(clip, *args, **kwargs))


class CpuEEDI3(EEDI3):
    def antialias(self, clip, *args, **kwargs):
        return cpu_node(super().antialias(clip, *args, **kwargs))


def limit(aa, enlarged, luma):
    blurred = core.vsfeel.Bilateral(aa, ref=luma, sigma_spatial=2.0, sigma_color=1 / 255, fast=1)
    return MeanMode.MEDIAN(aa, enlarged, cpu_node(blurred))


def reference(clip, postfilter=1, supersampler=True, **kwargs):
    search = {"alpha": 0.125, "beta": 0.25, "gamma": 40.0, "vthresh": (12.0, 24.0, 4.0)}
    search |= {name: kwargs.pop(name) for name in list(kwargs) if name in search}
    return based_aa(
        clip,
        supersampler=CpuNNEDI3(scaler=Catrom) if supersampler else False,
        antialiaser=CpuEEDI3(**search),
        postfilter=limit if postfilter else False,
        **kwargs,
    )


def assert_matches(clip, frames=(3,), changes=True, supersampler=True, **kwargs):
    got = core.vsfeel.BasedAA(clip, **({} if supersampler else {"supersampler": False}), **kwargs)
    want = reference(clip, supersampler=supersampler, **kwargs)
    for n in frames:
        (source,), (a,), (b,) = (pixels(node, n) for node in (clip, got, want))
        assert not changes or not np.array_equal(b, source), "the reference changes nothing"
        error = np.abs(a.astype(np.float64) - b)
        assert error.max() <= TOLERANCE[clip.format.name.upper()], (
            n,
            error.max(),
            (error > 0).sum(),
        )


@pytest.mark.parametrize("fmt", FORMATS)
def test_matches_reference(fmt):
    assert_matches(make_clip(fmt), frames=(0, 23))


@pytest.mark.parametrize("fmt", FORMATS)
def test_supersampler_false_matches_reference(fmt):
    assert_matches(make_clip(fmt), frames=(0, 23), supersampler=False)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mask_thr", [0, 1, 25, 255])
def test_mask_matches_reference(fmt, mask_thr):
    clip = make_clip(fmt)
    got = pixels(core.vsfeel.BasedAA(clip, mask_thr=mask_thr, show_mask=1), 3)
    want = pixels(based_aa(clip, mask_thr=mask_thr, show_mask=True, supersampler=Catrom), 3)
    error = np.abs(got[0].astype(np.float64) - want[0]).max()
    assert len(got) == 1 and error <= (
        0 if fmt == "GRAY16" else F16_STEP if fmt == "GRAYH" else 1e-6
    )


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("source", [0, 1])
def test_mask_has_the_references_range(fmt, source):
    clip = make_clip(fmt).std.SetFrameProps(_Range=source)
    got = core.vsfeel.BasedAA(clip, show_mask=1).get_frame(0).props["_Range"]
    assert got == based_aa(clip, show_mask=True, supersampler=Catrom).get_frame(0).props["_Range"]


ARGS = [
    {"mask_thr": 0},
    {"mask_thr": 25},
    {"mask_thr": 180},
    {"alpha": 0.4, "beta": 0.1},
    {"alpha": 0, "beta": 0},
    {"gamma": 0},
    {"gamma": 7.3, "vthresh": (30.0, 5.0, 11.0)},
    {"postfilter": 0},
]


@pytest.mark.parametrize("kwargs", ARGS, ids=str)
def test_arguments_match_reference(kwargs):
    assert_matches(make_clip("GRAY16", size=(320, 180)), **kwargs)


@pytest.mark.parametrize("kwargs", ARGS, ids=str)
def test_supersampler_false_arguments_match_reference(kwargs):
    assert_matches(make_clip("GRAY16", size=(320, 180)), supersampler=False, **kwargs)


@pytest.mark.parametrize("fmt", FORMATS)
def test_raised_from_8_bits(fmt):
    """Many costs and gradients are then equal, where a driver may not rearrange."""
    clip = make_clip("GRAY8", size=(320, 180))
    clip = core.resize.Point(clip, format=vs.GRAY16 if fmt == "GRAY16" else vs.GRAYS)
    assert_matches(core.resize.Point(clip, format=getattr(vs, fmt)), mask_thr=40)


# The passes work on 28 and 32 pixels, or 4 rows of the enlarged picture.
@pytest.mark.parametrize(
    "size", [(16, 16), (29, 33), (33, 28), (57, 21), (64, 65), (131, 71), (250, 99)]
)
def test_sizes_match_reference(size):
    assert_matches(make_clip("GRAY16", size=size), changes=min(size) > 40)


@pytest.mark.parametrize("size", [(16, 16), (30, 32), (56, 22), (64, 66), (250, 100)])
def test_supersampler_false_sizes_match_reference(size):
    assert_matches(make_clip("GRAY16", size=size), supersampler=False, changes=min(size) > 40)


@pytest.mark.parametrize("size", [(63, 64), (64, 63)])
def test_supersampler_false_needs_even_size(size):
    clip = core.std.BlankClip(None, *size, vs.GRAY16, length=2)
    with pytest.raises(vs.Error, match="width and height must be even"):
        core.vsfeel.BasedAA(clip, supersampler=False)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("field", [0, 1])
def test_separated_fields_match_reference(fmt, field):
    """The original enlarges the mask of a field with an eighth of a pixel of offset."""
    clip = core.std.SetFrameProps(make_clip(fmt, size=(320, 180)), _Field=field)
    assert_matches(clip, mask_thr=90)
    # soft, and at the corners of a pixel around what counts, where the offset decides
    assert_matches(clip, mask=dots(clip, 0.1, 1 / 12))


def dots(clip, share, height=1.0):
    """A mask of single random pixels up to ``height``."""
    values = np.random.default_rng(5).random((2, clip.height, clip.width))
    whole = clip.format.sample_type is vs.INTEGER
    data = (values[0] < share) * values[1] * height * (65535 if whole else 1)

    def put(n, f):
        out = f.copy()
        np.asarray(out[0])[:] = data
        return out

    blank = core.std.BlankClip(clip, keep=True)
    return core.std.CopyFrameProps(core.std.ModifyFrame(blank, blank, put), clip)


@pytest.mark.parametrize("share", [2e-5, 1e-4, 4e-4])
@pytest.mark.parametrize("n", [3, 11])
def test_nothing_is_left_out_beside_the_mask(share, n):
    """The enlarged picture is made only near the mask. The rest of that memory holds an
    earlier frame, here an inverted one, so a missing part would show."""
    clip = make_clip("GRAY16")
    mask = dots(clip, share)
    other = core.std.Invert(core.std.FlipVertical(clip))
    aa = core.vsfeel.BasedAA(clip, mask=mask, postfilter=0)
    (want,) = pixels(reference(clip, mask=mask, postfilter=0), n)
    assert not np.array_equal(want, pixels(clip, n)[0]), "the reference changes nothing"
    for k in range(3):
        core.vsfeel.BasedAA(other, mask_thr=0).get_frame(k).close()
        assert np.array_equal(pixels(aa, n)[0], want), k


def test_given_mask():
    """It is used as it is, also a gray one for a YUV clip."""
    clip = make_clip("YUV420P16", size=(320, 180))
    luma = core.std.ShufflePlanes(clip, 0, vs.GRAY)
    mask = dots(luma, 0.05)
    assert_matches(luma, mask=mask)
    (want,) = pixels(core.vsfeel.BasedAA(luma, mask=mask), 3)
    assert np.array_equal(pixels(core.vsfeel.BasedAA(clip, mask=mask), 3)[0], want)


@pytest.mark.parametrize("fmt", ["GRAYS", "GRAYH"])
def test_mask_beyond_0_and_1(fmt):
    """A sharp resizer leaves such values beside every edge of a mask."""
    clip = make_clip(fmt)
    white = dots(core.resize.Point(clip, 80, 45), 0.3)
    white = core.std.Expr(white, "x 0 > 1 0 ?")
    mask = core.resize.Bicubic(white, clip.width, clip.height)
    values = pixels(mask, 3)[0]
    assert values.min() < -0.05 and values.max() > 1.05
    assert_matches(clip, mask=mask)
    (got,), (source,) = pixels(core.vsfeel.BasedAA(clip, mask=mask), 3), pixels(clip, 3)
    assert np.array_equal(got[values <= 0], source[values <= 0])


def gradients(lengths):
    """A half clip with one gradient of each length: three pixels above each other whose sum
    is the length, without rounding and without a vertical part, every eight columns."""
    data = np.zeros((9, 8 * len(lengths)), np.float16)
    for i, length in enumerate(lengths):
        for outer in (length * np.linspace(0.2, 0.45, 400)).astype(np.float16):
            inner = length - 2.0 * float(outer)
            if float(np.float16(inner)) == inner:
                break
        else:
            raise AssertionError(f"no three half floats add up to {length}")
        data[3:6, 8 * i + 4] = outer, inner, outer

    def put(n, f):
        out = f.copy()
        np.asarray(out[0])[:] = data
        return out

    blank = core.std.BlankClip(None, data.shape[1], 9, vs.GRAYH, length=1, keep=True)
    return core.std.ModifyFrame(blank, blank, put)


# The first half float that counts is even at 60, 254 and 255, and odd at the others. Below
# 1.0, which is 255, they are twice as close.
@pytest.mark.parametrize("mask_thr", [1, 2, 25, 60, 128, 222, 254, 255])
def test_half_gradients_at_the_threshold(mask_thr):
    """A length is rounded to a half float before it is compared, and one halfway between
    two of them to the even one."""
    first = np.float16(mask_thr / 255)
    if first < np.float32(mask_thr / 255):
        first = np.nextafter(first, np.float16(2))
    last = float(np.nextafter(first, np.float16(0)))
    first = float(first)
    lengths = [
        last,
        last + (first - last) / 4,
        (first + last) / 2,
        first - (first - last) / 4,
        first,
    ]
    clip = gradients(lengths)
    got = pixels(core.vsfeel.BasedAA(clip, mask_thr=mask_thr, show_mask=1), 0)[0]
    want = pixels(based_aa(clip, mask_thr=mask_thr, show_mask=True, supersampler=Catrom), 0)[0]
    counted = [bool(want[4, 8 * i + 3]) for i in range(5)]
    assert not counted[1] and counted[3], "the reference rounds in another way"
    assert np.array_equal(got > 0, want > 0) and np.abs(got - want).max() <= F16_STEP


@pytest.mark.parametrize("fmt", FORMATS)
def test_without_a_mask_the_source_remains(fmt):
    clip = make_clip(fmt)
    empty = core.std.BlankClip(clip, color=0)
    for kwargs in ({"mask": empty}, {"mask": empty, "postfilter": 0}):
        (got,), (want,) = pixels(core.vsfeel.BasedAA(clip, **kwargs), 3), pixels(clip, 3)
        assert np.array_equal(got, want)


@pytest.mark.parametrize("supersampler", [True, False])
def test_request_order(supersampler):
    """Frames of a run are computed together, any other alone, always with one result."""
    clip = make_clip("GRAY16")
    opts = {} if supersampler else {"supersampler": False}
    alone = [pixels(core.vsfeel.BasedAA(clip, **opts), n)[0] for n in range(clip.num_frames)]
    assert not any(np.array_equal(a, b) for a, b in zip(alone, alone[1:], strict=False))
    run = [*range(clip.num_frames)]
    for order in (run, run[::-1], [0, 20, 3, 3, 21, 1, 12, 23, 0, 11], run[::2] + run[1::2]):
        node = cpu_node(core.vsfeel.BasedAA(clip, **opts))
        for n, future in [(n, node.get_frame_async(n)) for n in order]:
            with future.result(timeout=120) as f:
                assert np.array_equal(np.asarray(f[0]), alone[n]), n


@pytest.mark.parametrize("fmt", ["YUV420P16", "YUV444PS", "YUV420PH"])
@pytest.mark.parametrize("supersampler", [True, False])
def test_chroma_is_the_source(fmt, supersampler):
    clip = make_clip(fmt)
    opts = {} if supersampler else {"supersampler": False}
    got, source = pixels(core.vsfeel.BasedAA(clip, **opts), 3), pixels(clip, 3)
    assert not np.array_equal(got[0], source[0])
    assert all(np.array_equal(a, b) for a, b in zip(got[1:], source[1:], strict=True))


@pytest.mark.parametrize("supersampler", [True, False])
def test_stays_on_the_gpu(supersampler):
    clip = make_clip("YUV420P16")
    opts = {} if supersampler else {"supersampler": False}
    out, inserted = transfers(lambda: core.vsfeel.BasedAA(core.std.GPUUpload(clip), **opts))
    assert out.gpu_resident and not inserted, inserted
    assert_preserves_frame_props(lambda c: core.vsfeel.BasedAA(c, **opts), clip)


@pytest.mark.parametrize(
    "fmt,kwargs,message",
    [
        ("GRAY8", {}, "bitdepth must be u16"),
        ("RGBS", {}, "bitdepth must be u16"),
        ("GRAY16", {"mask_thr": 256}, '"mask_thr" must be 0 to 255'),
        ("GRAY16", {"mask_thr": -1}, '"mask_thr" must be 0 to 255'),
        ("GRAY16", {"alpha": 0.7, "beta": 0.4}, '"alpha" and "beta"'),
        ("GRAY16", {"alpha": float("nan")}, '"alpha" and "beta"'),
        ("GRAY16", {"gamma": -1}, '"gamma" must be'),
        ("GRAY16", {"gamma": float("inf")}, '"gamma" must be'),
        ("GRAY16", {"vthresh": [1, 0]}, '"vthresh" must be'),
        ("GRAY16", {"vthresh": [1, 2, 3, 4]}, '"vthresh" takes up to three'),
        ("GRAY16", {"mask": "short"}, '"mask" must have'),
        ("GRAY16", {"mask": "GRAYS"}, '"mask" must have'),
    ],
)
def test_rejects(fmt, kwargs, message):
    clip = core.std.BlankClip(None, 64, 64, getattr(vs, fmt), length=2)
    if kwargs.get("mask") == "short":
        kwargs = {"mask": clip[:1]}
    elif "mask" in kwargs:
        kwargs = {"mask": core.std.BlankClip(clip, format=getattr(vs, kwargs["mask"]))}
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.BasedAA(clip, **kwargs)


@pytest.mark.parametrize("supersampler", [True, False])
def test_interlaced_frames_are_rejected(supersampler):
    clip = core.std.SetFieldBased(make_clip("GRAY16", size=(64, 64)), 2)
    opts = {} if supersampler else {"supersampler": False}
    with pytest.raises(vs.Error, match="separate the fields"):
        core.vsfeel.BasedAA(clip, **opts).get_frame(0)
