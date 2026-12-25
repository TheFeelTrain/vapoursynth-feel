"""Tests for ``core.vsfeel.DeblockQED``, ``Deblock`` and ``DCTFilter``.

DeblockQED's oracle is ``vsdenoise.deblock_qed``, with Deblock and zsmooth's DCTFilter
on the CPU. Block borders are Deblock's own output and have to be the same. Inside,
the DCT step rounds a sum that comes out slightly differently in each FFT.

Deblock and DCTFilter are compared with HolyWu's plugins on the CPU. Deblock has to be
the same to the last bit, with either of its kernels.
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
    reference_or_skip,
    require_optional,
    source_clip,
    transfers as _transfers,
)
from harness import make_clip, pixels

require_optional("vsdenoise")

from vsdenoise import deblock_qed

deblock = vs.core.vsfeel.DeblockQED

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
    ref, out = deblock_qed(clip, **kwargs), deblock(clip, **kwargs)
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
    ("offsets-out-of-range", {"quant": (26, 50), "alpha": (-3, 20), "beta": (30, -60)}),
    ("interlaced", {"interlaced": True}),
    ("interlaced-chroma-mode-2", {"interlaced": True, "chroma_mode": 2}),
]


def test_deblock_stays_on_the_gpu(clip_yuv420p16):
    gpu = vs.core.std.GPUUpload(clip=clip_yuv420p16)
    out, transfers = _transfers(lambda: deblock(gpu))
    assert out.gpu_resident
    assert transfers == []


@pytest.mark.parametrize("kwargs", [c[1] for c in CASES], ids=[c[0] for c in CASES])
def test_deblock_matches_reference(clip_yuv420p16, kwargs):
    _assert_same(clip_yuv420p16, frames=(0, 1), **kwargs)


@pytest.mark.parametrize("kwargs", [{}, {"chroma_mode": 1}, {"interlaced": True}])
def test_deblock_matches_reference_float(clip_yuv420ps, kwargs):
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
def test_deblock_sizes(clip_yuv420p16, fmt, width, height):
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


def test_deblock_rejects_8bit():
    """8-bit is refused, like in every other filter."""
    clip = source_clip()
    with pytest.raises(Exception, match="input bitdepth"):
        deblock(clip)
    with pytest.raises(Exception, match="input bitdepth"):
        deblock(clip, interlaced=True)


@pytest.mark.parametrize("interlaced", [False, True])
def test_deblock_half_float(clip_yuv420ps, interlaced):
    """Deblock has no half float on the CPU, so this compares with 32 bit.

    Rounding can move a sample over a threshold, which few may do.
    """
    half = vs.core.resize.Point(clip_yuv420ps, format=vs.YUV420PH)
    wide = vs.core.resize.Point(half, format=vs.YUV420PS)
    out = deblock(half, interlaced=interlaced)
    ref = deblock(wide, interlaced=interlaced)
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


def test_deblock_chroma_passthrough(clip_yuv420p16):
    """Planes outside the selection stay the source's, bit for bit."""
    out = deblock(clip_yuv420p16, planes=0)
    assert out.gpu_resident
    downloaded = vs.core.std.GPUDownload(clip=out)
    for p in (1, 2):
        assert np.array_equal(
            plane(clip_yuv420p16.get_frame(0), p, dtype=np.uint16),
            plane(downloaded.get_frame(0), p, dtype=np.uint16),
        )


def test_deblock_frame_props(clip_gray16):
    """Frame properties carry through to the output."""
    assert_preserves_frame_props(deblock, clip_gray16)


def test_deblock_parallel_matches_serial(clip_gray16):
    """Concurrent frames agree with a sequential pull (the exec ring is shared)."""
    clip = clip_gray16.std.Trim(0, 3)
    node = deblock(clip)
    serial = np.stack([_read(node, n) for n in range(clip.num_frames)])
    parallel = np.asarray(eval_parallel(deblock, clip), dtype=np.float64)

    assert np.array_equal(serial, parallel)


def test_deblock_determinism(clip_yuv420p16):
    """Two builds of the same graph produce the same frame."""
    a = deblock(clip_yuv420p16)
    b = deblock(clip_yuv420p16)

    assert np.array_equal(_read(a), _read(b))


# ---------------------------------------------------------------------------
# Deblock
# ---------------------------------------------------------------------------

DEPTHS = ["GRAY8", "GRAY10", "YUV420P8", "YUV420P12", "YUV422P16", "YUV420PS", "RGB48"]


@pytest.fixture(params=[0x1002, 0x10DE], ids=["blocks", "strips"])
def kernel(request, monkeypatch):
    """Both kernels on whatever GPU this is: the vendor decides."""
    monkeypatch.setenv("VSFEEL_LIMIT_VENDOR_ID", str(request.param))


def _assert_deblock(clip, n=0, **kwargs):
    want = pixels(reference_or_skip("deblock").Deblock(clip, **kwargs), n)
    got = pixels(vs.core.vsfeel.Deblock(clip, **kwargs), n)
    for p, (a, b) in enumerate(zip(got, want, strict=True)):
        assert np.array_equal(a, b), (p, np.count_nonzero(a != b))
    return got


@pytest.mark.parametrize("fmt", DEPTHS)
def test_plain_deblock_is_identical(kernel, fmt):
    clip = make_clip(fmt)
    changed = _assert_deblock(clip)
    assert any(np.any(a != b) for a, b in zip(changed, pixels(clip, 0), strict=True))
    _assert_deblock(clip, 11, quant=60)
    _assert_deblock(clip, quant=30, aoffset=-9, boffset=40)
    _assert_deblock(clip, quant=20, aoffset=-60, boffset=60, planes=[0])


# The last column and row of a workgroup of either kernel, and pictures that end
# inside a block of 8 or of 4, or have no edge at all.
@pytest.mark.parametrize(
    "width,height",
    [(638, 358), (481, 129), (112, 112), (114, 34), (120, 122), (18, 10), (9, 5), (8, 8), (3, 2)],
)
def test_plain_deblock_sizes(kernel, width, height):
    for fmt in ("GRAY16", "GRAYS"):
        _assert_deblock(make_clip(fmt)[0].std.CropAbs(width, height), quant=40)
    if width % 2 == height % 2 == 0:
        _assert_deblock(make_clip("YUV420P16")[0].std.CropAbs(width, height), quant=40)


def test_plain_deblock_large(kernel):
    """More than one workgroup of the strips, which are 992 columns wide, and then enough
    of them for the longer form, which a GPU with up to 192 cores gets here."""
    clip = make_clip("GRAYS")[0]
    row = vs.core.std.StackHorizontal([clip, clip.std.FlipHorizontal()] * 2)
    _assert_deblock(row)
    _assert_deblock(vs.core.std.StackVertical([row, row.std.FlipVertical()] * 3))


def test_plain_deblock_half_float(kernel, clip_yuv420ps):
    """Rounding to half moves some samples over a threshold. Compared with 32 bit, that may
    be no more than in the original, which takes half floats on the GPU only."""
    half = vs.core.std.GPUUpload(vs.core.resize.Point(clip_yuv420ps, format=vs.YUV420PH))
    wide = vs.core.resize.Point(clip_yuv420ps, format=vs.YUV420PH).resize.Point(format=vs.YUV420PS)
    original = reference_or_skip("deblock").Deblock
    want = pixels(original(wide), 0)

    def moved(node):
        pairs = zip(pixels(node, 0), want, strict=True)
        return sum(np.count_nonzero(np.abs(a.astype(np.float64) - b) > 2**-11) for a, b in pairs)

    assert moved(vs.core.vsfeel.Deblock(half)) <= moved(original(half))


# ---------------------------------------------------------------------------
# DCTFilter
# ---------------------------------------------------------------------------

FACTORS = [
    [1, 1, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 0.9, 0.7, 0.4, 0.1, 0],
    [0.3, 1, 0.2, 0.8, 0, 0.6, 0.9, 0.5],
]


def _exact(planes, factors, peak):
    """The filter in double precision."""
    i = np.arange(8)
    basis = np.cos(np.pi * (i + 0.5) * i[:, None] / 8) / 2
    basis[0] /= np.sqrt(2)
    matrix = basis.T @ np.diag(factors) @ basis
    for a in planes:
        height, width = a.shape
        padded = np.pad(a.astype(np.float64), ((0, -height % 8), (0, -width % 8)), "edge")
        blocks = padded.reshape(padded.shape[0] // 8, 8, -1, 8)
        out = np.einsum("ij,ajbk,kl->aibl", matrix, blocks, matrix)
        out = out.reshape(padded.shape)[:height, :width]
        yield np.clip(np.floor(out + 0.5), 0, peak) if peak else out


def _assert_dct(clip, factors, **kwargs):
    fmt = clip.format
    peak = 0 if fmt.sample_type is vs.FLOAT else 2**fmt.bits_per_sample - 1
    theirs = pixels(reference_or_skip("dctf").DCTFilter(clip, factors, **kwargs), 0)
    got = pixels(vs.core.vsfeel.DCTFilter(clip, factors, **kwargs), 0)
    for a, b, exact in zip(got, theirs, _exact(pixels(clip, 0), factors, peak), strict=True):
        for other in (b.astype(np.float64), exact):
            diff = np.abs(a - other)
            assert diff.max() <= (1 if peak else 1e-6)
            assert not peak or np.count_nonzero(diff) <= 0.01 * diff.size


@pytest.mark.parametrize("fmt", DEPTHS)
@pytest.mark.parametrize("factors", FACTORS, ids=["qed", "lowpass", "mixed"])
def test_dctfilter_matches_reference(fmt, factors):
    _assert_dct(make_clip(fmt)[0], factors)


@pytest.mark.parametrize(
    "width,height", [(638, 358), (481, 129), (128, 16), (130, 18), (12, 20), (9, 5), (3, 2)]
)
def test_dctfilter_sizes(width, height):
    """The last column and row go on where the picture ends inside a block."""
    for fmt in ("GRAY8", "GRAY16", "GRAYS"):
        _assert_dct(make_clip(fmt)[0].std.CropAbs(width, height), FACTORS[1])


def test_dctfilter_half_float(clip_yuv420ps):
    half = vs.core.resize.Point(clip_yuv420ps, format=vs.YUV420PH)
    got = pixels(vs.core.vsfeel.DCTFilter(half, FACTORS[1]), 0)
    for a, exact in zip(got, _exact(pixels(half, 0), FACTORS[1], 0), strict=True):
        assert np.abs(a - exact).max() <= 2**-11


# ---------------------------------------------------------------------------
# Both
# ---------------------------------------------------------------------------

PLAIN = [("Deblock", {}), ("DCTFilter", {"factors": FACTORS[0]})]


@pytest.mark.parametrize("name,kwargs", PLAIN, ids=lambda v: v if isinstance(v, str) else "")
def test_plain_planes_props_and_residency(clip_yuv420p16, name, kwargs):
    fltr = getattr(vs.core.vsfeel, name)
    gpu = vs.core.std.GPUUpload(clip=clip_yuv420p16)
    out, transfers = _transfers(lambda: fltr(gpu, **kwargs))
    assert out.gpu_resident
    assert transfers == []
    source, got = pixels(clip_yuv420p16, 0), pixels(fltr(gpu, planes=1, **kwargs), 0)
    assert [np.array_equal(a, b) for a, b in zip(got, source, strict=True)] == [True, False, True]
    assert_preserves_frame_props(fltr, clip_yuv420p16, **kwargs)


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("Deblock", {"quant": 15}),
        ("Deblock", {"quant": 30, "boffset": -15}),
        ("DCTFilter", {"factors": [1] * 8}),
    ],
)
def test_plain_without_effect_returns_the_source(clip_yuv420p16, name, kwargs):
    got = pixels(getattr(vs.core.vsfeel, name)(clip_yuv420p16, **kwargs), 0)
    for a, b in zip(got, pixels(clip_yuv420p16, 0), strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "name,kwargs,match",
    [
        ("Deblock", {"quant": 61}, "quant"),
        ("Deblock", {"quant": -1}, "quant"),
        ("Deblock", {"planes": 1}, "plane"),
        ("DCTFilter", {"factors": [1] * 7}, "factors"),
        ("DCTFilter", {"factors": [1] * 7 + [1.1]}, "factors"),
        ("DCTFilter", {"factors": [1] * 7 + [float("nan")]}, "factors"),
        ("DCTFilter", {"factors": FACTORS[0], "planes": [0, 0]}, "plane"),
    ],
)
def test_plain_rejects(clip_gray16, name, kwargs, match):
    with pytest.raises(vs.Error, match=match):
        getattr(vs.core.vsfeel, name)(clip_gray16, **kwargs)
