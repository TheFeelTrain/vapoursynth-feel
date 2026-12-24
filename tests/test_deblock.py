"""Tests for ``core.vsfeel.DeblockQED`` and ``vsfeel.feel_deblock``.

The oracle is ``vsdenoise.deblock_qed``, with Deblock and zsmooth's DCTFilter on
the CPU. Block borders are Deblock's own output and have to be the same. Inside,
the DCT step rounds a sum that comes out slightly differently in each FFT.
"""

# The optional oracle is imported through require_optional, which must run
# before the import it guards.
# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    assert_preserves_frame_props,
    eval_parallel,
    plane,
    require_optional,
    source_clip,
    transfers as _transfers,
)

require_optional("vsdenoise")

from vsdenoise import deblock_qed

from vsfeel import feel_deblock

FLOAT_TOL = 1.5e-7


def _read(node, n=0, p=0):
    """One visible plane as float64, downloading a resident frame explicitly."""
    if node.gpu_resident:
        node = vs.core.std.GPUDownload(clip=node)
    fmt = node.format
    if fmt.sample_type is vs.FLOAT:
        dtype = np.float16 if fmt.bits_per_sample == 16 else np.float32
    else:
        dtype = np.uint16
    return plane(node.get_frame(n), p, dtype=dtype).astype(np.float64)


def _assert_same(clip, frames=(0,), **kwargs):
    ref, out = deblock_qed(clip, **kwargs), feel_deblock(clip, **kwargs)
    assert out.gpu_resident
    assert (out.width, out.height) == (clip.width, clip.height)
    is_float = clip.format.sample_type is vs.FLOAT

    for p in range(clip.format.num_planes):
        for n in frames:
            want, got = _read(ref, n, p), _read(out, n, p)
            diff = np.abs(want - got)
            assert diff.max() <= (FLOAT_TOL if is_float else 1), (p, n)
            if kwargs.get("interlaced"):  # Every row is the mean of two.
                continue
            y, x = np.indices(diff.shape)
            border = (y % 8 % 7 == 0) | (x % 8 % 7 == 0)
            assert not diff[border].any(), (p, n)
            if not is_float:
                assert np.count_nonzero(diff) <= 0.005 * diff.size, (p, n)


CASES = [
    ("default", {}),
    ("chroma-mode-1", {"chroma_mode": 1}),
    ("chroma-mode-2", {"chroma_mode": 2}),
    ("luma-only", {"planes": 0}),
    ("chroma-only", {"planes": [1, 2]}),
    ("strengths", {"quant": (20, 30), "alpha": (2, 1), "beta": (3, 4)}),
    ("strongest", {"quant": (60, 60)}),
    ("off", {"quant": (10, 10)}),
    ("no-strengths", {"quant": (None, 30), "alpha": (None, None), "beta": (4, None)}),
    ("offsets-out-of-range", {"quant": (26, 50), "alpha": (-3, 20), "beta": (30, -60)}),
    ("interlaced", {"interlaced": True}),
    ("interlaced-chroma-mode-2", {"interlaced": True, "chroma_mode": 2}),
]


def test_feel_deblock_is_resident(clip_yuv420p16):
    """The only transfer is the upload."""
    out, transfers = _transfers(lambda: feel_deblock(clip_yuv420p16))
    assert out.gpu_resident
    assert transfers == []

    out, transfers = _transfers(lambda: feel_deblock(clip_yuv420p16, interlaced=True))
    assert out.gpu_resident
    assert transfers == []


def test_feel_deblock_accepts_a_resident_clip(clip_yuv420p16):
    """A clip that is already on the GPU stays there without a round trip."""
    gpu = vs.core.std.GPUUpload(clip=clip_yuv420p16)
    out, transfers = _transfers(lambda: feel_deblock(gpu))
    assert out.gpu_resident
    assert transfers == []


@pytest.mark.parametrize("kwargs", [c[1] for c in CASES], ids=[c[0] for c in CASES])
def test_feel_deblock_matches_reference(clip_yuv420p16, kwargs):
    _assert_same(clip_yuv420p16, frames=(0, 1), **kwargs)


@pytest.mark.parametrize("kwargs", [{}, {"chroma_mode": 1}, {"interlaced": True}])
def test_feel_deblock_matches_reference_float(clip_yuv420ps, kwargs):
    _assert_same(clip_yuv420ps, **kwargs)


# Whole blocks, pictures that end inside a block of 8 or of 4, less than a block,
# and the last column of a workgroup.
@pytest.mark.parametrize("fmt", [vs.GRAY16, vs.GRAYS, vs.YUV420P16], ids=lambda f: f.name)
@pytest.mark.parametrize(
    "width,height",
    [
        (638, 358),
        (642, 362),
        (650, 352),
        (112, 112),
        (120, 122),
        (18, 10),
        (12, 20),
        (8, 8),
        (4, 4),
    ],
)
def test_feel_deblock_sizes(clip_yuv420p16, fmt, width, height):
    clip = clip_yuv420p16[0].resize.Point(
        width,
        height,
        fmt,
        src_left=(640 - width) // 2,
        src_top=(360 - height) // 2,
        src_width=width,
        src_height=height,
    )
    _assert_same(clip)


def test_feel_deblock_rejects_8bit():
    """8-bit is refused, like in every other filter."""
    clip = source_clip()
    with pytest.raises(Exception, match="input bitdepth"):
        feel_deblock(clip)
    with pytest.raises(Exception, match="input bitdepth"):
        feel_deblock(clip, interlaced=True)


@pytest.mark.parametrize("interlaced", [False, True])
def test_feel_deblock_half_float(clip_yuv420ps, interlaced):
    """Deblock has no half float on the CPU, so this compares with 32 bit.

    Rounding can move a sample over a threshold, which few may do.
    """
    half = vs.core.resize.Point(clip_yuv420ps, format=vs.YUV420PH)
    wide = vs.core.resize.Point(half, format=vs.YUV420PS)
    out = feel_deblock(half, interlaced=interlaced)
    ref = feel_deblock(wide, interlaced=interlaced)
    assert out.gpu_resident
    assert out.format == half.format

    for p in range(3):
        assert np.mean(np.abs(_read(out, 0, p) - _read(ref, 0, p)) > 2**-11) <= 0.0005, p


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"quant": 61}, "quant"),
        ({"quant": [20, -1]}, "quant"),
        ({"chroma_mode": 3}, "chroma_mode"),
        ({"planes": 1}, "plane"),
    ],
)
def test_deblock_qed_rejects(clip_gray16, kwargs, match):
    with pytest.raises(vs.Error, match=match):
        vs.core.vsfeel.DeblockQED(clip_gray16, **kwargs)


def test_feel_deblock_chroma_passthrough(clip_yuv420p16):
    """Planes outside the selection stay the source's, bit for bit."""
    out = feel_deblock(clip_yuv420p16, planes=0)
    assert out.gpu_resident
    downloaded = vs.core.std.GPUDownload(clip=out)
    for p in (1, 2):
        assert np.array_equal(
            plane(clip_yuv420p16.get_frame(0), p, dtype=np.uint16),
            plane(downloaded.get_frame(0), p, dtype=np.uint16),
        )


def test_feel_deblock_frame_props(clip_gray16):
    """Frame properties carry through to the output."""
    assert_preserves_frame_props(feel_deblock, clip_gray16)


def test_feel_deblock_parallel_matches_serial(clip_gray16):
    """Concurrent frames agree with a sequential pull (the exec ring is shared)."""
    clip = clip_gray16.std.Trim(0, 3)
    node = feel_deblock(clip)
    serial = np.stack([_read(node, n) for n in range(clip.num_frames)])
    parallel = np.asarray(eval_parallel(feel_deblock, clip), dtype=np.float64)

    assert np.array_equal(serial, parallel)


def test_feel_deblock_determinism(clip_yuv420p16):
    """Two builds of the same graph produce the same frame."""
    a = feel_deblock(clip_yuv420p16)
    b = feel_deblock(clip_yuv420p16)

    assert np.array_equal(_read(a), _read(b))
