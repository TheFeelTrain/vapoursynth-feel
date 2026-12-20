"""Tests for ``vsfeel.feel_deblock``, the GPU-resident ``vsdenoise.deblock_qed``.

The oracle is ``deblock_qed`` itself, which needs the Deblock and DCTFilter
plugins as references. Both arms run the same expressions and mask; the GPU
arm swaps in Deblock R10 and DCTFilter r4, which are within one integer code
and 1e-7 in float of the reference.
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

# The two GPU plugins are within one integer code of their CPU references and
# 1e-7 in float; the expressions and mask are identical.
INT_TOL = 1.0
FLOAT_TOL = 1e-6


def _read(node, n=0, p=0):
    """One visible plane as float64, downloading a resident frame explicitly."""
    if node.gpu_resident:
        node = vs.core.std.GPUDownload(clip=node)
    fmt = node.format
    if fmt.sample_type is vs.FLOAT:
        dtype = np.float16 if fmt.bits_per_sample == 16 else np.float32
    elif fmt.bits_per_sample == 8:
        dtype = np.uint8
    else:
        dtype = np.uint16
    return plane(node.get_frame(n), p, dtype=dtype).astype(np.float64)


def _diff(a, b, n=0, p=0):
    return np.abs(_read(a, n, p) - _read(b, n, p))


CASES = [
    ("default", {}),
    ("chroma-mode-1", {"chroma_mode": 1}),
    ("chroma-mode-2", {"chroma_mode": 2}),
    ("luma-only", {"planes": 0}),
    ("chroma-only", {"planes": [1, 2]}),
    ("strengths", {"quant": (20, 30), "alpha": (2, 1), "beta": (3, 4)}),
    ("all-planes", {"planes": [0, 1, 2]}),
]


def test_feel_deblock_is_resident(clip_yuv420p16):
    """The whole chain stays on the device, including the padded DCT."""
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


@pytest.mark.parametrize("name,kwargs", CASES, ids=[c[0] for c in CASES])
def test_feel_deblock_matches_reference(clip_yuv420p16, name, kwargs):
    """Every parameter path matches deblock_qed within one integer code."""
    ref = deblock_qed(clip_yuv420p16, **kwargs)
    out = feel_deblock(clip_yuv420p16, **kwargs)

    assert out.gpu_resident, name
    for p in range(clip_yuv420p16.format.num_planes):
        for n in (0, 1):
            assert _diff(ref, out, n, p).max() <= INT_TOL, (name, p, n)


def test_feel_deblock_matches_reference_float(clip_yuv420ps):
    """32-bit float matches within float rounding noise."""
    ref = deblock_qed(clip_yuv420ps)
    out = feel_deblock(clip_yuv420ps)

    assert out.gpu_resident
    for p in range(clip_yuv420ps.format.num_planes):
        assert _diff(ref, out, 0, p).max() <= FLOAT_TOL, p


def test_feel_deblock_matches_reference_gray(clip_gray16):
    """Gray has no chroma join, and the mask covers only its one plane."""
    ref = deblock_qed(clip_gray16)
    out = feel_deblock(clip_gray16)

    assert out.gpu_resident
    assert _diff(ref, out).max() <= INT_TOL


def test_feel_deblock_matches_reference_interlaced(clip_yuv420p16):
    """Interlaced doubles the height and Box-downscales back, on the GPU."""
    ref = deblock_qed(clip_yuv420p16, interlaced=True)
    out = feel_deblock(clip_yuv420p16, interlaced=True)

    assert out.gpu_resident
    assert (out.width, out.height) == (clip_yuv420p16.width, clip_yuv420p16.height)
    for p in range(clip_yuv420p16.format.num_planes):
        assert _diff(ref, out, 0, p).max() <= INT_TOL, p


@pytest.mark.parametrize(
    "width,height",
    [(638, 358), (642, 362), (650, 352)],
)
def test_feel_deblock_odd_dimensions(clip_yuv420p16, width, height):
    """Non-multiple-of-8 sizes still pad, DCT and crop like the reference."""
    clip = vs.core.resize.Point(clip_yuv420p16, width=width, height=height, format=vs.YUV420P16)
    ref = deblock_qed(clip)
    out = feel_deblock(clip)

    assert out.gpu_resident
    assert (out.width, out.height) == (width, height)
    for p in range(clip.format.num_planes):
        assert _diff(ref, out, 0, p).max() <= INT_TOL, p


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"chroma_mode": 1}, {"interlaced": True}],
    ids=["default", "chroma-mode-1", "interlaced"],
)
def test_feel_deblock_8bit(kwargs):
    """8-bit matches the reference; interlaced widens around the GPU Box."""
    clip = source_clip()
    ref = deblock_qed(clip, **kwargs)
    out = feel_deblock(clip, **kwargs)

    assert out.gpu_resident
    assert out.format == clip.format
    for p in range(clip.format.num_planes):
        assert _diff(ref, out, 0, p).max() <= INT_TOL, p


def test_feel_deblock_half_float(clip_yuv420ph):
    """Half float is a GPU-only depth here; it stays resident and changes pixels."""
    out = feel_deblock(clip_yuv420ph)
    downloaded = vs.core.std.GPUDownload(clip=out)
    assert out.gpu_resident
    assert out.format == clip_yuv420ph.format

    for p in range(clip_yuv420ph.format.num_planes):
        got = plane(downloaded.get_frame(0), p, dtype=np.float16)
        src = plane(clip_yuv420ph.get_frame(0), p, dtype=np.float16)
        assert np.isfinite(got.astype(np.float32)).all(), p
        assert not np.array_equal(got, src), p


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
