"""Tests for AWarp and AWarpSharp, the GPU ``awarp.AWarp`` and ``vsrgtools.awarpsharp``.

Integer clips have to be identical to the references. For floats AWarp multiplies the
sample after a row's end by 0, which gives a NaN if that holds one. So its own picture
changes from run to run, and samples where it is NaN do not count. It also cuts the slope
of the mask to a code of 8 bits, where rounding can decide a tie. awarpsharp has more of
that: its box blurs add up a whole row or column of floats.

Run from the repository root:  tools/test.sh tests/test_awarp.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    CLIP_FRAMES,
    assert_preserves_frame_props,
    cpu_node,
    reference_or_skip,
    require_optional,
    transfers,
)
from harness import HALF_TIES, assert_same, make_clip, pixels

reference = reference_or_skip("awarp").AWarp
require_optional("vsrgtools")

from vsrgtools import awarpsharp

FLOAT_ROUNDING = 1e-6
FLOAT_FLIPS = 2e-5  # of the samples of a plane
# As for EdgeCleaner. A plane of 240x98 has 1.1 such samples on average on every GPU, but now
# and then 5, which are 2.1e-4. So this bounds the mean over the planes and frames compared.
SHARP_FLIPS = 2e-4

CASES = [
    *((fmt, {}, None) for fmt in ("GRAY8", "GRAY10", "GRAY16", "GRAYS", "RGB48")),
    # As far as it goes, both ways, and one way only.
    *(("GRAY16", {"depth_h": d}, None) for d in (127, -128, 0)),
    ("GRAY8", {"depth_h": 127, "depth_v": -40}, None),
    ("GRAY16", {"depth_v": 40}, None),
    ("GRAYS", {"depth_h": 100}, (320, 90)),
    # Each depth has its own default, and what is left out follows what is given.
    ("YUV420P16", {}, None),
    ("YUV420P16", {"depth_h": 30}, (234, 98)),
    ("YUV420P16", {"depth_h": [30, -20], "depth_v": 9}, (234, 98)),
    ("YUV422P16", {"depth_h": [5, 60, -60], "depth_v": [9, 8, 7]}, (234, 98)),
    # The mask's luma for the chroma, or its own chroma.
    *((fmt, {"depth_h": 40}, (236, 100)) for fmt in ("YUV420P8", "YUV410P8", "YUV411P8")),
    ("YUV440P8", {"depth_h": 40}, (236, 100)),
    ("YUV420PS", {"depth_h": 40}, (320, 96)),
    ("YUV420P16", {"depth_h": 40, "mask_first_plane": False}, (234, 98)),
    ("YUV444P16", {"depth_h": 40, "mask_first_plane": True}, (234, 98)),
    ("YUV420P16", {"planes": [2], "depth_h": 40}, (234, 98)),
    # The smallest frame, and around the groups of 32x16.
    *(("GRAY16", {"depth_h": 50}, s) for s in ((2, 2), (3, 5), (32, 16), (33, 17), (31, 18))),
]


def clip_and_mask(fmt, size=None):
    """Real frames and their blurred edges, each plane with its own."""
    clip = make_clip(fmt)
    mask = clip.std.Sobel().std.BoxBlur(hradius=2, hpasses=2, vradius=2, vpasses=2)
    return [c.std.CropAbs(*size) if size else c for c in (clip, mask)]


def warp(clip, mask, **kwargs):
    return vs.core.vsfeel.AWarp(clip, mask, **kwargs)


def assert_close(actual, expected, tmp_path, label, flips=FLOAT_FLIPS, frames=(0, 11), of=max):
    assert actual.gpu_resident and actual.format.id == expected.format.id
    off = []
    for n in frames:
        a, b = pixels(actual, n), pixels(expected, n)
        if actual.format.sample_type == vs.INTEGER:
            assert_same(a, b, tmp_path, f"{label}, frame {n}")
            continue
        for x, y in zip(a, b, strict=True):
            assert not np.isnan(x).any()
            off.append(np.count_nonzero(np.abs(x - y) > FLOAT_ROUNDING) / x.size)
    assert not off or of(off) <= flips, f"{label}, by frame and plane: {off}"


def assert_matches(clip, mask, tmp_path, **kwargs):
    expected = reference(clip, mask, **kwargs)
    assert_close(warp(clip, mask, **kwargs), expected, tmp_path, kwargs)


def assert_sharp_matches(clip, tmp_path, frames=(0, 11), **kwargs):
    """The original has False for no blur, and an error for 0."""
    given = kwargs | ({"blur": False} if kwargs.get("blur") == 0 else {})
    actual, expected = vs.core.vsfeel.AWarpSharp(clip, **kwargs), awarpsharp(clip, **given)
    assert_close(actual, expected, tmp_path, kwargs, SHARP_FLIPS, frames, np.mean)


def noise_clip(fmt, size, seed=1):
    """One gray frame from black to white."""
    clip = vs.core.std.BlankClip(None, *size, fmt, length=1)
    top = 1 << clip.format.bits_per_sample
    noise = np.random.default_rng(seed).integers(0, top, size[::-1], np.uint16)

    def fill(n, f):
        out = f.copy()
        np.asarray(out[0])[:] = noise
        return out

    return clip.std.ModifyFrame(clip, fill)


@pytest.mark.parametrize("fmt,kwargs,size", CASES, ids=str)
def test_matches_reference(fmt, kwargs, size, tmp_path):
    assert_matches(*clip_and_mask(fmt, size), tmp_path, **kwargs)


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16", "YUV420P16", "GRAYS"])
def test_a_clip_four_times_as_large(fmt, tmp_path):
    clip, mask = clip_and_mask(fmt, (160, 90))
    large = clip.resize.Bicubic(clip.width * 4, clip.height * 4)
    for depth in (3, 127, -60):
        assert_matches(large, mask, tmp_path, depth_h=depth)


def test_steep_masks(tmp_path):
    """Noise from black to white moves samples past every edge of the frame."""
    clip = make_clip("GRAY16", size=(150, 70))
    mask = noise_clip(vs.GRAY16, (150, 70)) * clip.num_frames
    for depth in (127, -128):
        assert_matches(clip, mask, tmp_path, depth_h=depth)


def test_half_is_rounded_float(tmp_path):
    clip, mask = clip_and_mask("YUV420PH")
    half = warp(clip, mask, depth_h=40)
    full = warp(*(c.resize.Point(format=vs.YUV420PS) for c in (clip, mask)), depth_h=40)
    for n in (0, 23):
        expected = [plane.astype(np.float16) for plane in pixels(full, n)]
        assert_same(pixels(half, n), expected, tmp_path, f"f16, frame {n}", **HALF_TIES)


def test_simultaneous_requests(tmp_path):
    """Frames in flight at once do not share the shrunk mask."""
    clip, mask = clip_and_mask("YUV420P16")
    serial, node = (cpu_node(warp(clip, mask, depth_h=40)) for _ in range(2))
    for n, future in enumerate([node.get_frame_async(n) for n in range(CLIP_FRAMES)]):
        with future.result(timeout=120) as f:
            actual = [np.asarray(plane).copy() for plane in f]
        assert_same(actual, pixels(serial, n), tmp_path, f"frame {n}")


def test_stays_on_the_gpu_and_copies_the_rest():
    clip, mask = clip_and_mask("YUV420P16")
    gpu = [vs.core.std.GPUUpload(clip=c) for c in (clip, mask)]
    out, inserted = transfers(lambda: warp(*gpu, depth_h=40, planes=[0, 2]))
    assert out.gpu_resident and not inserted, inserted
    for p, (a, b) in enumerate(zip(pixels(out, 3), pixels(clip, 3), strict=True)):
        assert np.array_equal(a, b) == (p == 1), f"plane {p}"
    assert_preserves_frame_props(lambda c: warp(c, mask), clip)


@pytest.mark.parametrize(
    "fmt,size,kwargs,message",
    [
        ("GRAY16", (64, 64), {"depth_h": 128}, '"depth_h" must be'),
        ("GRAY16", (64, 64), {"depth_v": -129}, '"depth_v" must be'),
        ("GRAY16", (64, 64), {"depth_h": [1, 2]}, "more values"),
        ("GRAY16", (64, 1), {}, "at least 2x2"),
        ("YUV420P16", (64, 64), {"planes": [0, 3]}, "out of range"),
        ("GRAY32", (64, 64), {}, "8 to 16-bit integer"),
    ],
)
def test_rejects(fmt, size, kwargs, message):
    clip = vs.core.std.BlankClip(None, *size, getattr(vs, fmt), length=1)
    with pytest.raises(vs.Error, match=message):
        warp(clip, clip, **kwargs)


def test_rejects_clips_that_do_not_fit():
    clip = vs.core.std.BlankClip(None, 64, 64, vs.YUV420P16, length=2)
    twice = vs.core.std.BlankClip(clip, 128, 128)
    for other in (clip[0], clip.resize.Point(format=vs.YUV420P8), twice):
        with pytest.raises(vs.Error, match="must match"):
            warp(other, clip)
    with pytest.raises(vs.Error, match="every plane"):
        warp(vs.core.std.BlankClip(clip, 256, 256), clip, planes=0)


@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420P16", "YUV440P8", "YUV420PS"])
def test_separated_fields(fmt, tmp_path):
    """Their chroma sits nearer to the field's own side of the frame."""
    fields = [c.std.SeparateFields(tff=True) for c in clip_and_mask(fmt)]
    assert_matches(*fields, tmp_path, depth_h=20)
    assert_sharp_matches(fields[0], tmp_path)
    # `_Field` counts before `_FieldBased`.
    marked = fields[0].std.SetFrameProps(_FieldBased=2)
    assert_matches(marked, fields[1], tmp_path, depth_h=20)


def test_interlaced_chroma_is_an_error():
    """The reference resizes the mask of each field on its own."""
    clip, mask = clip_and_mask("YUV420P16")
    clip = clip.std.SetFrameProps(_FieldBased=2)
    pixels(warp(clip, mask, planes=0), 0)
    pixels(warp(clip, mask, mask_first_plane=False), 0)
    with pytest.raises(vs.Error, match="interlaced"):
        pixels(warp(clip, mask), 0)


SHARP_CASES = [
    # No blurs, one pass of up to three each way, and more passes.
    *(("GRAY16", {"blur": b}, None) for b in (0, 1, 2, 4, 7)),
    ("GRAYS", {"blur": 5}, None),
    # 0 is no limit, and above white nothing is left to limit in whole numbers.
    *(("GRAY10", {"thresh": t}, None) for t in (0, 64.3, 300)),
    *(("GRAYS", {"thresh": t}, None) for t in (0, 20)),
    ("GRAY16", {"depth_h": 127, "depth_v": -128}, (234, 98)),
    ("RGB48", {"depth_h": [40, 0, -9], "depth_v": [9, 40, 3]}, (234, 98)),
    # The smallest frame, and around the tile of 112x14 in 128x30.
    *(("GRAY16", {"depth_h": 40}, s) for s in ((5, 5), (6, 40), (112, 14), (113, 15), (250, 43))),
    # The luma's mask for the chroma, after one pass and after more, also if the luma
    # itself stays as it is.
    *((f"YUV{ss}P8", {"depth_h": 40}, (236, 100)) for ss in (420, 422, 440, 411, 410)),
    ("YUV420P16", {"blur": 5, "depth_h": 40}, (234, 98)),
    ("YUV420P16", {"blur": 0, "planes": [1, 2]}, (234, 98)),
    ("YUV420P16", {"blur": 6, "planes": 1, "depth_h": [0, 60]}, (234, 98)),
    ("YUV420PS", {}, None),
    # 4:4:4 chroma stays as it is, unless it has a mask of its own.
    ("YUV444P16", {}, (234, 98)),
    ("YUV444P16", {"mask_first_plane": False, "depth_h": 30}, (234, 98)),
    ("YUV420P16", {"mask_first_plane": False, "depth_h": 30}, (234, 98)),
]


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY9", "GRAY12", "GRAY16", "GRAYS", "YUV420P16"])
def test_sharp_defaults_match(fmt, tmp_path):
    assert_sharp_matches(make_clip(fmt), tmp_path)


@pytest.mark.parametrize("fmt,kwargs,size", SHARP_CASES, ids=str)
def test_sharp_matches_reference(fmt, kwargs, size, tmp_path):
    assert_sharp_matches(make_clip(fmt, size=size), tmp_path, **kwargs)


@pytest.mark.parametrize("bits", [13, 14, 16])
def test_sharp_edges_of_noise(bits, tmp_path):
    """Up to 13 bits EdgeMasks adds whole squares, above that it rounds one of them. A
    few in a million samples show it."""
    fmt = vs.core.query_video_format(vs.GRAY, vs.INTEGER, bits)
    clip = noise_clip(fmt, (2000, 1100))
    assert_sharp_matches(clip, tmp_path, (0,), thresh=255, blur=0, depth_h=127)


@pytest.mark.parametrize("fmt", ["GRAY8", "GRAY16", "YUV420P16", "YUV444P16", "RGBS"])
def test_sharp_with_a_given_mask(fmt, tmp_path):
    """It is blurred, but not limited. 4:4:4 chroma takes its own, as it is."""
    clip, mask = clip_and_mask(fmt, (240, 98))
    large = clip.resize.Bicubic(clip.width * 4, clip.height * 4)
    for kwargs in ({"thresh": 1}, {"blur": 0}, {"blur": 5, "depth_h": 50}):
        assert_sharp_matches(clip, tmp_path, mask=mask, **kwargs)
        assert_sharp_matches(large, tmp_path, mask=mask, **kwargs)


@pytest.mark.parametrize("fmt,given", [("GRAY16", False), ("GRAY16", True), ("RGB48", True)])
def test_sharp_first_plane_without_yuv(fmt, given, tmp_path):
    """For RGB the first plane of a mask is blurred, the others count as they are."""
    clip, mask = clip_and_mask(fmt, (240, 98))
    kwargs = {"mask": mask} if given else {}
    assert_sharp_matches(clip, tmp_path, mask_first_plane=True, depth_h=20, **kwargs)


def test_sharp_float_edges_of_one_blur(tmp_path):
    """BoxBlur mirrors floats otherwise if it blurs them once, and not the same at
    both ends. The filter mirrors as for more blurs, so three rows and columns differ."""
    clip = make_clip("GRAYS")
    nodes = (vs.core.vsfeel.AWarpSharp(clip, blur=1), awarpsharp(clip, blur=1))
    a, b = (pixels(node, 0)[0][3:-3, 3:-3] for node in nodes)
    assert np.count_nonzero(np.abs(a - b) > FLOAT_ROUNDING) <= SHARP_FLIPS * a.size


def test_sharp_half_is_rounded_float(tmp_path):
    clip = make_clip("YUV420PH")
    half = vs.core.vsfeel.AWarpSharp(clip)
    full = vs.core.vsfeel.AWarpSharp(clip.resize.Point(format=vs.YUV420PS))
    expected = [plane.astype(np.float16) for plane in pixels(full, 0)]
    assert_same(pixels(half, 0), expected, tmp_path, "f16", **HALF_TIES)


def test_sharp_simultaneous_requests(tmp_path):
    """Frames in flight at once do not share the masks between passes."""
    clip = make_clip("YUV420P16")
    serial, node = (cpu_node(vs.core.vsfeel.AWarpSharp(clip, blur=5)) for _ in range(2))
    for n, future in enumerate([node.get_frame_async(n) for n in range(CLIP_FRAMES)]):
        with future.result(timeout=120) as f:
            actual = [np.asarray(plane).copy() for plane in f]
        assert_same(actual, pixels(serial, n), tmp_path, f"frame {n}")


def test_sharp_stays_on_the_gpu():
    gpu = vs.core.std.GPUUpload(make_clip("YUV420P16"))
    out, inserted = transfers(lambda: vs.core.vsfeel.AWarpSharp(gpu, planes=0))
    assert out.gpu_resident and not inserted, inserted
    assert_preserves_frame_props(vs.core.vsfeel.AWarpSharp, make_clip("GRAY16"))


@pytest.mark.parametrize(
    "fmt,size,kwargs,message",
    [
        ("GRAY16", (64, 64), {"blur": 31}, '"blur" must be 0 to 30'),
        ("GRAY16", (64, 64), {"blur": -1}, '"blur" must be 0 to 30'),
        ("GRAY16", (64, 64), {"thresh": -1}, '"thresh" must be'),
        ("GRAY16", (64, 64), {"thresh": float("nan")}, '"thresh" must be'),
        ("RGB48", (64, 64), {"mask_first_plane": 1}, 'needs a "mask" for RGB'),
        ("GRAY16", (4, 64), {}, "at least 5x5"),
        ("GRAY16", (64, 2), {"blur": 0}, "at least 3x3"),
        ("YUV420P16", (8, 8), {"mask_first_plane": 0}, "at least 5x5"),
    ],
)
def test_sharp_rejects(fmt, size, kwargs, message):
    clip = vs.core.std.BlankClip(None, *size, getattr(vs, fmt), length=1)
    with pytest.raises(vs.Error, match=message):
        vs.core.vsfeel.AWarpSharp(clip, **kwargs)
