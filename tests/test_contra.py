"""Tests for ``vsfeel.feel_contrasharp`` and ``feel_sharp``.

Checked against ``vsrgtools`` itself. The default path (no sharp clip) matches
exactly except for a 2-pixel edge ring, where the core median repeats the edge
and zsmooth mirrors it. With a pre-sharpened clip the match is close but not
exact, because the two box blurs round differently. The limits below are the
measured gaps plus room to spare.

Run from the repository root:  tools/test.sh tests/test_contra.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import assert_preserves_frame_props, eval_parallel, plane, transfers as _transfers

from vstools import Range, get_peak_value

from vsfeel.contra import feel_contrasharp, feel_sharp
from vsrgtools import contrasharpening as ref_contrasharpening
from vsrgtools import fine_sharp as ref_fine_sharp

# Edge ring where the core median repeats the edge.
RING = 2
# Edge ring for the pre-sharpened path, which reads a wider border.
SHARP_RING = 4

DEFAULT_CASES = [
    ("mode1", {"mode": 1}),
    ("mode2", {"mode": 2}),
    ("mode3", {"mode": 3}),
    ("mode4", {"mode": 4}),
    ("mode11", {"mode": 11}),
    ("mode12", {"mode": 12}),
    ("mode13", {"mode": 13}),
    ("mode14", {"mode": 14}),
]

SHARP_CASES = [
    ("fine_sharp", {"sharp": ref_fine_sharp}),
    ("fine_sharp-mode1", {"sharp": lambda clip: ref_fine_sharp(clip, mode=1)}),
]

FINE_SHARP_CASES = [
    ("default", {}),
    ("mode1", {"mode": 1}),
    ("weak", {"sstr": 1.0}),
    ("equalise", {"cstr": 0.5}),
    ("no-xstr", {"xstr": 0.0}),
    ("nonlinear", {"lstr": 1.2, "pstr": 1.1}),
    ("damping", {"ldmp": 1.0, "hdmp": 0.05}),
    ("xstr", {"xstr": 0.4}),
]


@pytest.fixture
def denoised(clip_gray16):
    """Blurred clip that still needs sharpening."""
    return vs.core.std.BoxBlur(clip_gray16, hradius=1, hpasses=2, vradius=1, vpasses=2)


def _dtype(fmt):
    """Numpy type for one sample."""
    if fmt.sample_type == vs.FLOAT:
        return np.float16 if fmt.bits_per_sample == 16 else np.float32
    return np.uint16


def _read(node, n=0, p=0):
    """One plane as float64. Downloads from the GPU first if needed."""
    if node.gpu_resident:
        node = vs.core.std.GPUDownload(clip=node)
    return plane(node.get_frame(n), p, dtype=_dtype(node.format)).astype(np.float64)


def _diff(a, b, n=0, inset=0, p=0):
    """Difference as a fraction of the full range."""
    peak = float(get_peak_value(a, range_in=Range.FULL))
    d = np.abs(_read(a, n, p) - _read(b, n, p)) / peak
    if inset:
        d = d[inset:-inset, inset:-inset]
    return d


def test_feel_contrasharp_is_resident(clip_gray16, denoised):
    """Both paths stay on the GPU, including with fine_sharp."""
    for kwargs in ({}, {"sharp": ref_fine_sharp}):
        out, insertions = _transfers(
            lambda kwargs=kwargs: feel_contrasharp(denoised, clip_gray16, **kwargs)
        )
        assert out.gpu_resident, kwargs
        assert insertions == [], kwargs


@pytest.mark.parametrize("name,kwargs", DEFAULT_CASES, ids=[c[0] for c in DEFAULT_CASES])
def test_feel_contrasharp_matches_reference(clip_gray16, denoised, name, kwargs):
    """Each repair mode matches the reference outside the edge ring."""
    ref = ref_contrasharpening(denoised, clip_gray16, **kwargs)
    out = feel_contrasharp(denoised, clip_gray16, **kwargs)

    assert out.gpu_resident, name
    for n in (0, 11, 23):
        assert _diff(ref, out, n, RING).max() == 0.0, (name, n)
    assert _diff(ref, out).mean() <= 1e-4, name


@pytest.mark.parametrize("name,kwargs", DEFAULT_CASES[:3], ids=[c[0] for c in DEFAULT_CASES[:3]])
def test_feel_contrasharp_matches_reference_float(clip_grays, name, kwargs):
    """Float output is within rounding noise of the reference."""
    den = vs.core.std.BoxBlur(clip_grays, hradius=1, hpasses=2, vradius=1, vpasses=2)

    ref = ref_contrasharpening(den, clip_grays, **kwargs)
    out = feel_contrasharp(den, clip_grays, **kwargs)

    assert _diff(ref, out, inset=RING).max() <= 2e-7, name
    assert _diff(ref, out).mean() <= 1e-4, name


def test_feel_contrasharp_matches_reference_half(clip_grayh):
    """Half float matches the reference too."""
    den = vs.core.std.BoxBlur(clip_grayh, hradius=1, hpasses=2, vradius=1, vpasses=2)

    ref = ref_contrasharpening(den, clip_grayh)
    out = feel_contrasharp(den, clip_grayh)

    assert out.gpu_resident
    assert _diff(ref, out, inset=RING).max() == 0.0
    assert _diff(ref, out).mean() <= 1e-4


@pytest.mark.parametrize("name,kwargs", SHARP_CASES, ids=[c[0] for c in SHARP_CASES])
def test_feel_contrasharp_with_fine_sharp(clip_gray16, denoised, name, kwargs):
    """Passing ``sharp=fine_sharp`` uses the GPU copy.

    The reference function is passed in directly, which is how callers use it.
    It must stay on the GPU.
    """
    ref = ref_contrasharpening(denoised, clip_gray16, **kwargs)
    out = feel_contrasharp(denoised, clip_gray16, **kwargs)

    d = _diff(ref, out, inset=SHARP_RING)

    assert out.gpu_resident, name
    # One code of blur rounding can flip the clamp at tied pixels. Only a few
    # pixels do this, so check most pixels tightly and cap the worst case loosely.
    assert np.percentile(d, 99.9) <= 1e-4, name
    assert d.max() <= 3e-2, name
    assert _diff(ref, out).mean() <= 2e-4, name


def test_feel_contrasharp_half_with_fine_sharp(clip_grayh):
    """Half float with fine_sharp stays close, apart from a few tied pixels."""
    den = vs.core.std.BoxBlur(clip_grayh, hradius=1, hpasses=2, vradius=1, vpasses=2)

    ref = ref_contrasharpening(den, clip_grayh, sharp=ref_fine_sharp)
    out = feel_contrasharp(den, clip_grayh, sharp=ref_fine_sharp)

    assert _diff(ref, out, inset=SHARP_RING).max() <= 2e-2
    assert _diff(ref, out).mean() <= 1e-4


def test_feel_contrasharp_sharp_clip(clip_gray16, denoised):
    """A ready-made sharpened clip is used as is."""
    pre = feel_sharp(denoised)

    by_clip = feel_contrasharp(denoised, clip_gray16, sharp=pre)
    by_call = feel_contrasharp(denoised, clip_gray16, sharp=lambda clip: feel_sharp(clip))

    assert by_clip.gpu_resident
    assert np.array_equal(_read(by_clip), _read(by_call))


def test_feel_contrasharp_planes(clip_yuv420p16):
    """Luma-only mode leaves chroma alone and matches the reference."""
    ref = ref_contrasharpening(clip_yuv420p16, clip_yuv420p16)
    out = feel_contrasharp(clip_yuv420p16, clip_yuv420p16)

    assert out.gpu_resident
    assert _diff(ref, out, inset=RING).max() == 0.0
    downloaded = vs.core.std.GPUDownload(clip=out)
    for p in (1, 2):
        assert np.array_equal(
            plane(clip_yuv420p16.get_frame(0), p, dtype=np.uint16),
            plane(downloaded.get_frame(0), p, dtype=np.uint16),
        )

    chroma = feel_contrasharp(clip_yuv420p16, clip_yuv420p16, planes=[1, 2])
    chroma_ref = ref_contrasharpening(clip_yuv420p16, clip_yuv420p16, planes=[1, 2])
    for p in (1, 2):
        assert _diff(chroma_ref, chroma, p=p, inset=RING).max() == 0.0, p


@pytest.mark.parametrize("name,kwargs", FINE_SHARP_CASES, ids=[c[0] for c in FINE_SHARP_CASES])
def test_feel_sharp_matches_reference(denoised, name, kwargs):
    """Each fine_sharp setting changes the output like the reference."""
    ref = ref_fine_sharp(denoised, **kwargs)
    out = feel_sharp(denoised, **kwargs)

    assert out.gpu_resident, name
    assert _diff(ref, out, inset=4).max() <= 1e-4, name
    assert _diff(ref, out).mean() <= 1e-4, name


def test_feel_contrasharp_flat_input(clip_gray16):
    """A flat clip stays flat and produces no NaN values."""
    flat = vs.core.std.BlankClip(
        width=clip_gray16.width, height=clip_gray16.height, format=vs.GRAY16, color=1000
    )
    out = feel_contrasharp(flat, flat)

    frame = _read(out)
    assert np.isfinite(frame).all()
    assert np.array_equal(frame, np.full_like(frame, 1000.0))


def test_feel_contrasharp_validation(clip_gray16, denoised):
    """Unsupported inputs fail at creation, not per frame."""
    with pytest.raises(Exception, match="radius=1"):
        feel_contrasharp(denoised, clip_gray16, radius=2)

    with pytest.raises(Exception, match="no GPU kernel"):
        feel_contrasharp(denoised, clip_gray16, mode=5)

    eight = vs.core.std.BlankClip(width=64, height=32, format=vs.GRAY8, length=2)
    with pytest.raises(Exception, match="u16, f16 and f32"):
        feel_contrasharp(eight, eight)


def test_feel_contrasharp_frame_props(clip_gray16):
    """Frame properties carry through to the output."""
    assert_preserves_frame_props(lambda clip: feel_contrasharp(clip, clip), clip_gray16)


def test_feel_contrasharp_parallel_load(clip_gray16, denoised):
    """Frames processed together match frames processed one by one."""
    serial = _read(feel_contrasharp(denoised, clip_gray16))
    frames = eval_parallel(lambda clip, **kw: feel_contrasharp(clip, clip_gray16, **kw), denoised)

    assert np.array_equal(frames[0], serial)


def test_feel_contrasharpening_is_an_alias():
    """The v1.5.0 name keeps working until 2.0.0."""
    import vsfeel

    assert vsfeel.feel_contrasharpening is vsfeel.feel_contrasharp
