"""Tests for ``core.vsfeel.HQDering``, the GPU ``vsdehalo.hq_dering``.

Integer clips have to match the reference exactly, 32-bit floats within rounding. The
reference takes no half floats: there the 32-bit result is the measure.

Run from the repository root:  tools/test.sh tests/test_dering.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import F16_STEP, assert_preserves_frame_props, require_optional, transfers
from harness import make_clip, pixels

require_optional("vsdehalo")

from vsdehalo import hq_dering
from vsdenoise import Prefilter

core = vs.core

ALL = [0, 1, 2]

# Measured 8e-7 on a Radeon 8060S and three NVIDIA cards.
FLOAT_TOL = 2e-6


def assert_matches(clip, frames=(0, 23), planes=(0,), **kwargs):
    fmt = clip.format
    actual = core.vsfeel.HQDering(clip, planes=planes, **kwargs)
    # The reference's hysteresis plugin carries marks from one plane into the next, so
    # every plane is compared with what the reference makes of it alone.
    alone = [hq_dering(clip, planes=[p], **kwargs) for p in range(fmt.num_planes)]
    for n in frames:
        source, got = pixels(clip, n), pixels(actual, n)
        for p in range(fmt.num_planes):
            if p not in planes:
                assert np.array_equal(got[p], source[p])
                continue
            want = pixels(alone[p], n)[p]
            assert not np.array_equal(want, source[p]), "the reference changes nothing"
            error = np.abs(got[p].astype(np.float64) - want).max()
            assert error <= (FLOAT_TOL if fmt.sample_type is vs.FLOAT else 0), (n, p, error)


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY10", "GRAY16", "GRAYS"])
def test_matches_reference(fmt):
    assert_matches(make_clip(fmt))


# The ring's shape, the threshold of the edges, then everything about the picture.
ARGS = [
    {"mrad": 0},
    {"mrad": 5, "msmooth": 2},
    {"msmooth": 7},
    {"minp": 0},
    {"minp": 2},
    {"minp": 9},
    {"incedge": True},
    {"mthr": 0},
    {"mthr": 20.3},
    {"mthr": 255},
    {"mthr": 300},
    {"contra": 0},
    {"contra": 3},
    {"contra": -1},
    {"dark_thr": 1.7, "bright_thr": 30, "elast": 7.3},
    {"dark_thr": 255, "elast": 1},
]


@pytest.mark.parametrize("kwargs", ARGS, ids=str)
def test_arguments_match_reference(kwargs):
    assert_matches(make_clip("GRAY16"), frames=(3,), **kwargs)


@pytest.mark.parametrize("kwargs", [{}, {"dark_thr": 4, "bright_thr": 4}, {"mthr": 30}], ids=str)
def test_raised_from_8_bits(kwargs):
    """Many differences then lie exactly on a limit, where a driver may not rearrange."""
    clip = core.resize.Point(make_clip("GRAY8"), format=vs.GRAY16)
    assert_matches(clip, frames=(3,), **kwargs)


# Eight bits saturate at another value than 16 in modes 6, 8 and 16.
@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16"])
@pytest.mark.parametrize("drrep", [*range(1, 25), 26, 27, 28])
def test_repair_modes_match_reference(fmt, drrep):
    assert_matches(make_clip(fmt, size=(200, 120)), frames=(3,), drrep=drrep)


# The passes work on 124 and 114 columns, 32 and 64 rows. The reference misreads
# frames less than 36 wide.
@pytest.mark.parametrize(
    "size", [(36, 33), (113, 64), (115, 65), (124, 32), (125, 97), (229, 16), (249, 130)]
)
def test_sizes_match_reference(size):
    assert_matches(make_clip("GRAY16", size=size), frames=(3,))


@pytest.mark.parametrize(
    "fmt,planes",
    [("YUV420P16", ALL), ("YUV420P8", [1]), ("YUV444PS", ALL), ("YUV420P10", [0, 2])],
)
def test_planes_match_reference(fmt, planes):
    assert_matches(make_clip(fmt), frames=(3,), planes=planes)


def test_gray_clips_for_the_luma():
    """hq_dering takes a gray ``ref`` then, but no ``smooth`` at all next to a YUV clip."""
    clip = make_clip("YUV420P16")
    luma = core.std.ShufflePlanes(clip, 0, vs.GRAY)
    args = {"ref": core.std.Median(luma)}
    got, want = (pixels(f(clip, **args), 3) for f in (core.vsfeel.HQDering, hq_dering))
    assert all(np.array_equal(a, b) for a, b in zip(got, want, strict=True))
    args["smooth"] = core.std.BoxBlur(luma)
    got, want = (
        pixels(f(c, **args), 3)[0] for f, c in ((core.vsfeel.HQDering, clip), (hq_dering, luma))
    )
    assert np.array_equal(got, want)
    with pytest.raises(vs.Error, match='"ref" must match'):
        core.vsfeel.HQDering(clip, ref=luma, planes=[0, 1])


def test_a_value_per_plane():
    """A missing one repeats the one before, and is a quarter of ``dark_thr`` for
    ``bright_thr`` only if that is left out."""
    values = {"dark_thr": [20, 3], "elast": [3, 1.5], "drrep": [13, 24]}
    for more in ({}, {"bright_thr": [1, 8, 2]}):
        assert_matches(make_clip("YUV444P16"), (3,), ALL, **values, **more)


def test_clips_as_arguments():
    clip = make_clip("GRAY16")
    clips = {
        "smooth": core.std.BoxBlur(clip),
        "ref": core.std.Median(clip),
        "ringmask": core.std.Prewitt(clip),
    }
    for name, value in clips.items():
        assert_matches(clip, frames=(3,), **{name: value})
    assert_matches(clip, frames=(3,), **clips)
    assert_matches(clip, frames=(0, 3), ringmask=clips["ringmask"][:2])


@pytest.mark.parametrize("planes", [ALL, [1]])
@pytest.mark.parametrize("fmt,location", [("YUV420P16", 0), ("YUV420P8", 2), ("YUV422PS", 1)])
def test_gray_ringmask_covers_the_chroma(fmt, location, planes):
    """One mask for all planes and frames, as std.MaskedMerge takes it."""
    clip = core.std.SetFrameProps(make_clip(fmt), _ChromaLocation=location)
    mask = core.std.Prewitt(core.std.ShufflePlanes(clip, 0, vs.GRAY))[2]
    assert_matches(clip, frames=(0, 3), planes=planes, ringmask=mask)


@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420P16"])
@pytest.mark.parametrize("modes", [[1, 26, 8], [27, 24, 16], [6, 5, 28]])
def test_repair_modes_above_24_change_the_others(fmt, modes):
    """One of them, and the reference repeats the frame's edge for every plane.

    Its costs do not stop at the end of the range then, which takes strong noise.
    """
    clip = make_clip(fmt)
    noise = still(np.random.default_rng(2).choice([0, 0.1, 0.9, 1], (360, 640)) * 65535)
    noise = core.std.ShufflePlanes([noise, *[noise.std.CropAbs(320, 180)] * 2], [0, 0, 0], vs.YUV)
    noise = core.resize.Point(noise, format=clip.format)
    peak = 2**clip.format.bits_per_sample - 1
    args = {"ringmask": core.std.BlankClip(clip, color=[peak] * 3), "planes": ALL}
    args |= {"drrep": modes, "dark_thr": 255, "bright_thr": 255}
    for source, n in ((clip, 3), (noise, 0)):
        got, want = (pixels(f(source, **args), n) for f in (core.vsfeel.HQDering, hq_dering))
        assert all(np.array_equal(a, b) for a, b in zip(got, want, strict=True))


def test_prefiltered_clip_replaces_the_prefilter():
    """The README's example."""
    clip = make_clip("YUV420P16")
    got = pixels(core.vsfeel.HQDering(clip, Prefilter.GAUSS(clip)), 3)
    want = pixels(hq_dering(clip, Prefilter.GAUSS), 3)
    assert all(np.array_equal(a, b) for a, b in zip(got, want, strict=True))


def still(values, fmt=vs.GRAY16):
    height, width = values.shape
    blank = core.std.BlankClip(None, width, height, fmt, length=1, keep=True)

    def fill(n, f):
        f = f.copy()
        for plane in f:
            np.asarray(plane)[:] = values
        return f

    return core.std.ModifyFrame(blank, blank, fill)


def spiral(width, height, seed):
    """A band whose ramped edge is one line of marks from its outer end to the middle.

    No mark on the line is a seed. With ``seed`` a block at the outer end is one.
    """
    band = np.zeros((height, width), int)
    left, top, right, bottom = 6, 6, width - 6, height - 6
    entry = left
    while right - left > 16 and bottom - top > 16:
        band[top : top + 4, entry:right] = 1
        band[top:bottom, right - 4 : right] = 1
        band[bottom - 4 : bottom, left:right] = 1
        band[top + 6 : bottom, left : left + 4] = 1
        entry, left, top, right, bottom = left, left + 6, top + 6, right - 6, bottom - 6
        band[top : top + 4, entry:left] = 1
    inner = np.lib.stride_tricks.sliding_window_view(np.pad(band, 1), (3, 3)).min((2, 3))
    values = (band + inner) * 3855
    if seed:
        values[2:8, 0:5] = 65535
        values[6:10, 5] = 3855
    else:
        values[bottom - 12 : bottom + 12, left - 6 : left + 6] = 0
    return values


@pytest.mark.parametrize("fmt", [vs.GRAY16, vs.GRAYS])
@pytest.mark.parametrize("picture", ["spiral", "no seed", "noise", "dots"])
def test_hysteresis_reaches_every_mark(picture, fmt):
    """The spiral winds through every tile many times. Noise has thousands of pieces, and
    dots leave most of them without a seed.
    """
    size = (420, 300)
    noise = np.random.default_rng(1).random(size[::-1])
    values = {
        "spiral": lambda: spiral(*size, True),
        "no seed": lambda: spiral(*size, False),
        "noise": lambda: (noise * 19660).astype(int),
        "dots": lambda: np.where(noise < 0.05, 13000, 0),
    }[picture]()
    clip = still(values / 65535 if fmt == vs.GRAYS else values, fmt)
    changed = assert_same_ring(clip, mthr=45 if picture == "dots" else 60)
    assert changed > 50000 if picture == "spiral" else changed < 126000


def assert_same_ring(clip, **kwargs):
    """The ring itself, seen by smoothing to one value without a limit."""
    peak = 1.0 if clip.format.sample_type is vs.FLOAT else 65535
    args = {"contra": 0, "drrep": 1, "dark_thr": 255, "bright_thr": 255, **kwargs}
    changed = []
    for value in (0, peak):
        args["smooth"] = core.std.BlankClip(clip, color=value)
        (got,), (want,) = (pixels(f(clip, **args), 0) for f in (core.vsfeel.HQDering, hq_dering))
        assert np.abs(got.astype(np.float64) - want).max() <= (FLOAT_TOL if peak == 1 else 0)
        changed.append(np.count_nonzero(want != pixels(clip, 0)[0]))
    return max(changed)


@pytest.mark.parametrize("picture", ["step", "levels"])
def test_float_gradients_on_the_threshold(picture):
    """Floats that were 8-bit: a difference of 20 codes is exactly the default ``mthr``.

    The order of the sums in the gradient decides about the last bit.
    """
    values = np.full((96, 128), 49)
    values[:32] = 29
    values[34] = 46
    if picture == "levels":
        steps = np.random.default_rng(3).integers(0, 6, (240, 320))
        values = np.array([10, 30, 22, 58, 46, 34])[steps]
    clip = still(values, vs.GRAY8).resize.Point(format=vs.GRAYS, range_in=1)
    assert assert_same_ring(clip) > 0


def test_float_gradients_have_no_limit():
    """Those of integers stop at 255, so there only floats have edges above it."""
    values = np.zeros((96, 128), np.float32)
    values[20:50, 30:70] = 1
    assert assert_same_ring(still(values, vs.GRAYS), mthr=700) > 0


def test_integer_gradients_on_the_threshold():
    """Every gradient around ``mthr`` for which rounding both squares goes wrong."""
    edge, single = 40000, np.float32
    x = np.repeat(np.arange(edge), 4)
    y = np.sqrt(edge**2 - x.astype(float) ** 2).astype(int) + np.tile([-1, 0, 1, 2], edge)
    x2, y2 = single(x) ** 2, single(y) ** 2
    exact = (y.astype(float) ** 2 + x2).astype(single)
    marked = [np.trunc(np.sqrt(v) + single(0.5)) >= edge for v in (exact, x2 + y2)]
    pairs = np.nonzero(marked[0] != marked[1])[0]
    assert len(pairs) > 10
    values = np.zeros((12 * len(pairs), 48), int)
    for i, (a, b) in enumerate(zip(x[pairs], y[pairs], strict=True)):
        # The gradient in the middle of the 3x3, and strong edges beside it.
        cell = values[12 * i + 4 :, 8:]
        cell[0, :3] = b // 3, b - 2 * (b // 3), b // 3
        cell[1, 0] = a
        cell[:3, 3:8] = 65535
    assert assert_same_ring(still(values), mthr=edge / 257) > 0


@pytest.mark.parametrize("limits", [(12, 3, 2), (255, 255, 2), (100, 90, 1.5), (40, 200, 7.3)])
def test_limits_round_like_the_reference(limits):
    """Every 16-bit value against three smoothed ones.

    Drivers may split an ``fma`` or divide inexactly: 1 to 24 of these were a code off.
    """
    clip = still(np.arange(65536).reshape(256, 256))
    args = dict(zip(("dark_thr", "bright_thr", "elast"), limits, strict=True))
    args |= {"ringmask": core.std.BlankClip(clip, color=65535), "contra": 0, "drrep": 1}
    for value in (0, 30000, 65535):
        args["smooth"] = core.std.BlankClip(clip, color=value)
        (got,), (want,) = (pixels(f(clip, **args), 0) for f in (core.vsfeel.HQDering, hq_dering))
        assert np.array_equal(got, want)


def test_full_range_scales_the_limits():
    assert_matches(core.std.SetFrameProps(make_clip("GRAY16"), _Range=1), frames=(3,))


@pytest.mark.parametrize(
    "fmt,value_range,limits",
    [
        # 25.5 of 255 is halfway between two codes in full range, and rounds down as a float.
        ("GRAY12", 1, (25.5, 234.5, 2)),
        ("GRAY12", 1, (201.18, 59.5, 1.3)),
        ("GRAY10", 0, (44.5, 217, 1.3)),
        # Only RGB without the property is full range.
        ("RGB48", 0, (12, 3, 1)),
        ("RGB48", None, (12, 3, 1)),
        ("RGB30", 0, (44.5, 217, 1.3)),
    ],
)
def test_limits_follow_depth_and_range(fmt, value_range, limits):
    """A ramp smoothed to one value, so that every difference meets the limits."""
    peak = 2 ** core.get_video_format(getattr(vs, fmt)).bits_per_sample - 1
    ramp = np.linspace(0, peak, 96 * 128).astype(int).reshape(96, 128)
    clip = still(ramp, getattr(vs, fmt))
    if value_range is not None:
        clip = core.std.SetFrameProps(clip, _Range=value_range)
    planes = list(range(clip.format.num_planes))
    args = dict(zip(("dark_thr", "bright_thr", "elast"), limits, strict=True))
    args |= {"smooth": core.std.BlankClip(clip, color=[peak * 2 // 5 for _ in planes])}
    args |= {"ringmask": core.std.BlankClip(clip, color=[peak for _ in planes])}
    args |= {"contra": 0, "drrep": 1, "planes": planes}
    got, want = (pixels(f(clip, **args), 0) for f in (core.vsfeel.HQDering, hq_dering))
    assert all(np.array_equal(a, b) for a, b in zip(got, want, strict=True))


def test_half_floats():
    """Computed like 32-bit floats and rounded once, at the end."""
    half, full = make_clip("GRAYH"), core.resize.Point(make_clip("GRAYH"), format=vs.GRAYS)
    (got,), (want,) = pixels(core.vsfeel.HQDering(half), 3), pixels(core.vsfeel.HQDering(full), 3)
    assert np.abs(got.astype(np.float32) - want).max() <= F16_STEP


@pytest.mark.parametrize("kwargs", [{}, {"planes": ALL}])
def test_stays_on_the_gpu(kwargs):
    clip = make_clip("YUV420P16")
    out, inserted = transfers(lambda: core.vsfeel.HQDering(core.std.GPUUpload(clip), **kwargs))
    assert out.gpu_resident and not inserted, inserted
    assert_preserves_frame_props(lambda c: core.vsfeel.HQDering(c, **kwargs), clip)


@pytest.mark.parametrize(
    "fmt,size,kwargs,message",
    [
        ("GRAY16", (64, 64), {"mrad": -1}, '"mrad" must be'),
        ("GRAY16", (64, 64), {"mrad": 9, "msmooth": 7}, '"mrad" must be'),
        ("GRAY16", (64, 64), {"msmooth": 0}, '"msmooth" 1 to 7'),
        ("GRAY16", (64, 64), {"minp": 17}, '"minp" must be'),
        ("GRAY16", (64, 64), {"drrep": 25}, '"drrep" must be'),
        (
            "GRAY16",
            (64, 64),
            {"dark_thr": 256},
            '"dark_thr" takes up to three values from 0 to 255',
        ),
        ("GRAY16", (64, 64), {"bright_thr": [1, 2, 3, 4]}, '"bright_thr" takes up to three'),
        ("GRAY16", (64, 64), {"elast": -1}, '"elast" takes up to three values from 0'),
        ("YUV420P16", (64, 64), {"planes": [0, 3]}, "out of range"),
        ("YUV420P16", (64, 64), {"planes": [1, 1]}, "specified twice"),
        ("GRAY16", (64, 64), {"contra": float("nan")}, "finite"),
        ("GRAY16", (64, 15), {}, "at least 16"),
        ("GRAY32", (64, 64), {}, "8 to 16-bit"),
        ("GRAY16", (64, 64), {"ref": "short"}, '"ref" must match'),
    ],
)
def test_rejects(fmt, size, kwargs, message):
    clip = core.std.BlankClip(None, *size, getattr(vs, fmt), length=2)
    if kwargs.get("ref"):
        kwargs = {"ref": clip[:1]}
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.HQDering(clip, **kwargs)
