"""Unit tests for ``vsfeel.feel_contrasharpening`` and ``feel_sharp``.

The oracle is ``vsrgtools.contrasharpening`` / ``fine_sharp`` themselves. The
default (``sharp=None``) chain is exact away from a two-pixel ring: the repair
kernel matches zsmooth exactly, and what is left there is ``std.Median``
replicating at the edge where zsmooth's median mirrors. With a pre-sharpened
clip the comparison is bounded instead, because the reference's two-pass box
blur and this one-pass 3x3 mean round a window differently and the clamp's
``|limit| < |diff|`` switch turns a one-code difference into a visible one at a
handful of tied pixels. The bounds below are the measured ones with headroom.

Run from the repository root:  tools/test.sh tests/test_contra.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import assert_preserves_frame_props, eval_parallel, plane, transfers as _transfers

from vstools import Range, get_peak_value

from vsfeel.contra import feel_contrasharpening, feel_sharp
from vsrgtools import contrasharpening as ref_contrasharpening
from vsrgtools import fine_sharp as ref_fine_sharp

# The ring ``std.Median`` reaches with its replicate border.
RING = 2
# wide enough for an 8x8 pre-sharpened chain's border ring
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
    """A filtered clip close enough to the source that contra has work to do."""
    return vs.core.std.BoxBlur(clip_gray16, hradius=1, hpasses=2, vradius=1, vpasses=2)


def _dtype(fmt):
    """The numpy dtype of one sample (conftest's helper stops at 16-bit ints)."""
    if fmt.sample_type == vs.FLOAT:
        return np.float16 if fmt.bits_per_sample == 16 else np.float32
    return np.uint16


def _read(node, n=0, p=0):
    """One visible plane as float64, downloading a resident frame explicitly."""
    if node.gpu_resident:
        node = vs.core.std.GPUDownload(clip=node)
    return plane(node.get_frame(n), p, dtype=_dtype(node.format)).astype(np.float64)


def _diff(a, b, n=0, inset=0, p=0):
    """Absolute difference normalised to the format's full range."""
    peak = float(get_peak_value(a, range_in=Range.FULL))
    d = np.abs(_read(a, n, p) - _read(b, n, p)) / peak
    if inset:
        d = d[inset:-inset, inset:-inset]
    return d


def test_feel_contrasharpening_is_resident(clip_gray16, denoised):
    """Both paths stay on the device, reference sharpener included."""
    for kwargs in ({}, {"sharp": ref_fine_sharp}):
        out, insertions = _transfers(
            lambda kwargs=kwargs: feel_contrasharpening(denoised, clip_gray16, **kwargs)
        )
        assert out.gpu_resident, kwargs
        assert insertions == [], kwargs


@pytest.mark.parametrize("name,kwargs", DEFAULT_CASES, ids=[c[0] for c in DEFAULT_CASES])
def test_feel_contrasharpening_matches_reference(clip_gray16, denoised, name, kwargs):
    """Each repair mode agrees with the reference away from the median's ring."""
    ref = ref_contrasharpening(denoised, clip_gray16, **kwargs)
    out = feel_contrasharpening(denoised, clip_gray16, **kwargs)

    assert out.gpu_resident, name
    for n in (0, 11, 23):
        assert _diff(ref, out, n, RING).max() == 0.0, (name, n)
    assert _diff(ref, out).mean() <= 1e-4, name


@pytest.mark.parametrize("name,kwargs", DEFAULT_CASES[:3], ids=[c[0] for c in DEFAULT_CASES[:3]])
def test_feel_contrasharpening_matches_reference_float(clip_grays, name, kwargs):
    """The float chain is one ulp from the reference inside the ring."""
    den = vs.core.std.BoxBlur(clip_grays, hradius=1, hpasses=2, vradius=1, vpasses=2)

    ref = ref_contrasharpening(den, clip_grays, **kwargs)
    out = feel_contrasharpening(den, clip_grays, **kwargs)

    assert _diff(ref, out, inset=RING).max() <= 2e-7, name
    assert _diff(ref, out).mean() <= 1e-4, name


def test_feel_contrasharpening_matches_reference_half(clip_grayh):
    """Half is a first-class depth: its own kernel, still the reference's image."""
    den = vs.core.std.BoxBlur(clip_grayh, hradius=1, hpasses=2, vradius=1, vpasses=2)

    ref = ref_contrasharpening(den, clip_grayh)
    out = feel_contrasharpening(den, clip_grayh)

    assert out.gpu_resident
    assert _diff(ref, out, inset=RING).max() == 0.0
    assert _diff(ref, out).mean() <= 1e-4


@pytest.mark.parametrize("name,kwargs", SHARP_CASES, ids=[c[0] for c in SHARP_CASES])
def test_feel_contrasharpening_with_fine_sharp(clip_gray16, denoised, name, kwargs):
    """``sharp=fine_sharp`` is recognised and replaced by the resident chain.

    The reference function is passed as the argument, which is the idiom this
    exists for: it must neither run on the host nor come back uploaded.
    """
    ref = ref_contrasharpening(denoised, clip_gray16, **kwargs)
    out = feel_contrasharpening(denoised, clip_gray16, **kwargs)

    d = _diff(ref, out, inset=SHARP_RING)

    assert out.gpu_resident, name
    # A tie in the clamp's |limit| < |diff| switch turns the one-code box-blur
    # rounding difference into a visible one; it is a handful of pixels, so the
    # percentile is what pins the chain while the maximum stays a sanity bound.
    assert np.percentile(d, 99.9) <= 1e-4, name
    assert d.max() <= 3e-2, name
    assert _diff(ref, out).mean() <= 2e-4, name


def test_feel_contrasharpening_half_with_fine_sharp(clip_grayh):
    """Half keeps the pre-sharpened path's handful of tied clamp decisions."""
    den = vs.core.std.BoxBlur(clip_grayh, hradius=1, hpasses=2, vradius=1, vpasses=2)

    ref = ref_contrasharpening(den, clip_grayh, sharp=ref_fine_sharp)
    out = feel_contrasharpening(den, clip_grayh, sharp=ref_fine_sharp)

    assert _diff(ref, out, inset=SHARP_RING).max() <= 2e-2
    assert _diff(ref, out).mean() <= 1e-4


def test_feel_contrasharpening_sharp_clip(clip_gray16, denoised):
    """A pre-sharpened clip is used as given, with no callable involved."""
    pre = feel_sharp(denoised)

    by_clip = feel_contrasharpening(denoised, clip_gray16, sharp=pre)
    by_call = feel_contrasharpening(denoised, clip_gray16, sharp=lambda clip: feel_sharp(clip))

    assert by_clip.gpu_resident
    assert np.array_equal(_read(by_clip), _read(by_call))


def test_feel_contrasharpening_planes(clip_yuv420p16):
    """Luma-only leaves chroma alone, and the other planes are the reference's."""
    ref = ref_contrasharpening(clip_yuv420p16, clip_yuv420p16)
    out = feel_contrasharpening(clip_yuv420p16, clip_yuv420p16)

    assert out.gpu_resident
    assert _diff(ref, out, inset=RING).max() == 0.0
    downloaded = vs.core.std.GPUDownload(clip=out)
    for p in (1, 2):
        assert np.array_equal(
            plane(clip_yuv420p16.get_frame(0), p, dtype=np.uint16),
            plane(downloaded.get_frame(0), p, dtype=np.uint16),
        )

    chroma = feel_contrasharpening(clip_yuv420p16, clip_yuv420p16, planes=[1, 2])
    chroma_ref = ref_contrasharpening(clip_yuv420p16, clip_yuv420p16, planes=[1, 2])
    for p in (1, 2):
        assert _diff(chroma_ref, chroma, p=p, inset=RING).max() == 0.0, p


@pytest.mark.parametrize("name,kwargs", FINE_SHARP_CASES, ids=[c[0] for c in FINE_SHARP_CASES])
def test_feel_sharp_matches_reference(denoised, name, kwargs):
    """Every parameter of the reference sharpener moves the same way."""
    ref = ref_fine_sharp(denoised, **kwargs)
    out = feel_sharp(denoised, **kwargs)

    assert out.gpu_resident, name
    assert _diff(ref, out, inset=4).max() <= 1e-4, name
    assert _diff(ref, out).mean() <= 1e-4, name


def test_feel_contrasharpening_flat_input(clip_gray16):
    """A flat clip has nothing to sharpen, and must not produce NaN doing it."""
    flat = vs.core.std.BlankClip(
        width=clip_gray16.width, height=clip_gray16.height, format=vs.GRAY16, color=1000
    )
    out = feel_contrasharpening(flat, flat)

    frame = _read(out)
    assert np.isfinite(frame).all()
    assert np.array_equal(frame, np.full_like(frame, 1000.0))


def test_feel_contrasharpening_validation(clip_gray16, denoised):
    """Shapes with no resident path refuse at creation, not per frame."""
    with pytest.raises(Exception, match="radius=1"):
        feel_contrasharpening(denoised, clip_gray16, radius=2)

    with pytest.raises(Exception, match="no GPU kernel"):
        feel_contrasharpening(denoised, clip_gray16, mode=5)

    eight = vs.core.std.BlankClip(width=64, height=32, format=vs.GRAY8, length=2)
    with pytest.raises(Exception, match="u16, f16 and f32"):
        feel_contrasharpening(eight, eight)


def test_feel_contrasharpening_frame_props(clip_gray16):
    """The output republishes the source's frame properties."""
    assert_preserves_frame_props(lambda clip: feel_contrasharpening(clip, clip), clip_gray16)


def test_feel_contrasharpening_parallel_load(clip_gray16, denoised):
    """Concurrent frames through the exec pool agree with the serial run."""
    serial = _read(feel_contrasharpening(denoised, clip_gray16))
    frames = eval_parallel(
        lambda clip, **kw: feel_contrasharpening(clip, clip_gray16, **kw), denoised
    )

    assert np.array_equal(frames[0], serial)
