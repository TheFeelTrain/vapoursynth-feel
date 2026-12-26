"""Tests for ``core.vsfeel.DebandDetailMask``, the GPU ``vsdeband.deband_detail_mask``.

A mask sample is black or white, so there is no small error: the tests count the
samples that differ. Against the reference a few in a million flip where a blur
lands on a threshold. Against ``composed_deband_mask``, the same steps in separate
filters around the same retinex, none may.

With the default thresholds the edges cover nearly all of the detail that the
retinex finds, and a wrong retinex would go unnoticed. ``DETAIL`` raises the edge
threshold until only the detail is left.

Run from the repository root:  tools/test.sh tests/test_deband_mask.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import assert_preserves_frame_props, require_optional, transfers
from harness import make_clip, pixels

require_optional("vsdeband")

from composed_deband_mask import composed_deband_mask
from vsdeband import deband_detail_mask

DETAIL = {"brz": (0.02, 1.0)}
EDGES = {"brz": (1.0, 0.5)}
# Rounding flips up to 6e-4 of the samples of the grainy test clip at 8 bits, 3e-4
# above. A symmetric blur or another percentile flips 2.3e-3 and more.
FLIPS = 1e-3
# A driver may join a multiplication and an addition, which rounds floats another
# way, and 8 bits are blurred in floats. The closing makes several samples of one.
FLOAT_FLIPS = 1e-4

CASES = [
    ("GRAY16", {}),
    ("GRAY16", DETAIL),
    ("GRAYS", {}),
    ("GRAYS", DETAIL),
    ("GRAYH", {}),
    ("GRAYH", DETAIL),
    ("GRAY8", DETAIL),
    ("GRAY10", DETAIL),
    ("GRAY16", {**DETAIL, "pf_sigma": None}),
    ("GRAY16", {**DETAIL, "sigma": 2.5, "pf_sigma": 0.5}),
    ("GRAY16", {"brz": (0.038, 1.0), "sigma": 6}),
    ("GRAY16", {**DETAIL, "rxsigma": (100, 30)}),
    ("GRAY16", {"brz": (0.15, 0.25)}),
]


def deband_mask(clip, **kwargs):
    """No blur is a sigma of 0: a plugin cannot tell None from the default."""
    return vs.core.vsfeel.DebandDetailMask(clip, **{k: v or 0 for k, v in kwargs.items()})


def share_of_flips(clip, reference=deband_detail_mask, frames=(0, 23), **kwargs):
    actual, expected = deband_mask(clip, **kwargs), reference(clip, **kwargs)
    assert actual.gpu_resident and actual.format.id == expected.format.id
    flips = []
    for n in frames:
        (a,), (b,) = pixels(actual, n), pixels(expected, n)
        assert b.min() < b.max(), "the reference mask is empty or full"
        flips.append(np.count_nonzero(a != b) / a.size)
    return max(flips)


@pytest.mark.parametrize("fmt,kwargs", CASES, ids=str)
def test_matches_reference(fmt, kwargs):
    assert share_of_flips(make_clip(fmt), **kwargs) <= FLIPS


# The passes work on 32 rows and up to 122 columns. No half floats here: on some
# NVIDIA drivers the core truncates them, where the reference and the passes round.
COMPOSED = [
    (fmt, args, None)
    for fmt in ("GRAY8", "GRAY10", "GRAY16", "GRAYS")
    for args in ({}, DETAIL, EDGES)
]
COMPOSED += [
    ("GRAY16", {"brz": (0.02, 0.1)}, size)
    for size in ((17, 200), (113, 58), (123, 65), (227, 89), (240, 90), (320, 64))
]
COMPOSED += [
    (fmt, {**DETAIL, "sigma": sigma, "pf_sigma": pf_sigma}, (233, 141))
    for fmt in ("GRAY16", "GRAYS")
    for sigma, pf_sigma in ((0.6, None), (2.5, 0.5), (4, 3))
]


@pytest.mark.parametrize("fmt,kwargs,size", COMPOSED, ids=str)
def test_matches_the_separate_steps(fmt, kwargs, size):
    limit = FLOAT_FLIPS if fmt in ("GRAY8", "GRAYS") else 0
    clip = make_clip(fmt, size=size) if size else make_clip(fmt)
    assert share_of_flips(clip, composed_deband_mask, **kwargs) <= limit


# Modes 0 to 24 are zsmooth's, the others vs-jetpack's expressions. The host makes a table for
# each, which every format looks up in the same way.
@pytest.mark.parametrize(
    "fmt,mode",
    [
        *(("GRAY16", mode) for mode in range(29) if mode != 12),
        *((fmt, mode) for fmt in ("GRAY8", "GRAYS") for mode in (0, 4, 13, 20, 26)),
    ],
)
def test_remove_grain_modes(fmt, mode):
    """The table has the reference's result for every mode, borders included."""
    clip = make_clip(fmt, size=(161, 91))
    flips = share_of_flips(clip, composed_deband_mask, brz=(0.02, 0.1), rg_mode=mode)
    assert flips <= (FLOAT_FLIPS if fmt == "GRAYS" else 0)


@pytest.mark.parametrize(
    "fmt,kwargs",
    [("YUV420P16", {}), ("YUV420P16", {"rg_mode": [17, 0, 0]}), ("YUV420PS", {"rg_mode": 13})],
)
def test_takes_the_luma_and_stays_on_the_gpu(fmt, kwargs):
    """No step leaves the GPU, whatever the input's chroma."""
    clip = make_clip(fmt)
    yuv = vs.core.std.GPUUpload(clip=clip)
    out, inserted = transfers(lambda: deband_mask(yuv, **kwargs))
    assert out.gpu_resident and not inserted, inserted
    gray = deband_mask(vs.core.std.ShufflePlanes(clip, 0, vs.GRAY), **kwargs)
    assert np.array_equal(pixels(out, 3)[0], pixels(gray, 3)[0])
    assert_preserves_frame_props(deband_mask, clip)


@pytest.mark.parametrize(
    "fmt,kwargs,message",
    [
        ("RGB48", {}, "Gray/YUV"),
        ("GRAY16", {"sigma": 12.1}, '"sigma" must be'),
        ("GRAY16", {"sigma": 0}, '"sigma" must be'),
        ("GRAY16", {"pf_sigma": 12.1}, '"pf_sigma" must be'),
        ("GRAY16", {"sigma": 12}, "too small"),
        ("GRAY16", {"rxsigma": [50]}, '"rxsigma" must have'),
        ("GRAY16", {"rxsigma": [50, 0.5]}, '"rxsigma" must be'),
        ("GRAY16", {"brz": 0.1}, '"brz" must have'),
        ("GRAY16", {"brz": [0.1, 1.1]}, '"brz" must be'),
        ("GRAY16", {"rg_mode": 29}, '"rg_mode" must be'),
    ],
)
def test_rejects(fmt, kwargs, message):
    clip = vs.core.std.BlankClip(format=getattr(vs, fmt), width=64, height=47, length=1)
    with pytest.raises(vs.Error, match=message):
        vs.core.vsfeel.DebandDetailMask(clip, **kwargs)
