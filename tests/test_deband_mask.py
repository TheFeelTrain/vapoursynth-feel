"""Tests for ``vsfeel.feel_deband_mask``, the GPU ``vsdeband.deband_detail_mask``.

A mask sample is black or white, so there is no small error: the tests count the
samples that differ. A few in a million flip where a blur lands on a threshold.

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

from vsdeband import deband_detail_mask

from vsfeel import feel_deband_mask

DETAIL = {"brz": (0.02, 1.0)}
# Rounding flips up to 6e-4 of the samples of the grainy test clip at 8 bits, 3e-4
# above. A symmetric blur or another percentile flips 3.5e-3 and more.
FLIPS = 1e-3

CASES = [
    ("GRAY16", {}),
    ("GRAY16", DETAIL),
    ("GRAYS", {}),
    ("GRAYS", DETAIL),
    ("GRAYH", {}),
    ("GRAY8", DETAIL),
    ("GRAY10", DETAIL),
    ("GRAY16", {**DETAIL, "pf_sigma": None}),
    ("GRAY16", {**DETAIL, "sigma": 2.5, "pf_sigma": 0.5}),
    ("GRAY16", {**DETAIL, "rxsigma": (100, 30)}),
    ("GRAY16", {"brz": (0.15, 0.25)}),
]


def share_of_flips(clip, frames=(0, 23), **kwargs):
    actual, expected = feel_deband_mask(clip, **kwargs), deband_detail_mask(clip, **kwargs)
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


# One of each kind: a rank, an average, a cost, a row skipper and an expression.
@pytest.mark.parametrize("fmt", ["GRAY16", "GRAYS"])
@pytest.mark.parametrize("mode", [0, 4, 6, 13, 20, 27])
def test_remove_grain_modes(fmt, mode):
    """The table gives the reference's result for every mode, borders included."""
    clip = make_clip(fmt, size=(161, 91))
    assert share_of_flips(clip, brz=(0.2, 0.3), rg_mode=mode) <= FLIPS


def test_takes_the_luma_and_stays_on_the_gpu():
    """No step leaves the GPU, whatever the input's chroma."""
    yuv = vs.core.std.GPUUpload(clip=make_clip("YUV420P16"))
    out, inserted = transfers(lambda: feel_deband_mask(yuv))
    assert out.gpu_resident and not inserted, inserted
    gray = feel_deband_mask(make_clip("GRAY16"))
    assert np.array_equal(pixels(out, 3)[0], pixels(gray, 3)[0])
    assert_preserves_frame_props(feel_deband_mask, make_clip("GRAY16"))


def test_rejects_rgb():
    clip = vs.core.std.BlankClip(format=vs.RGB48, width=64, height=64, length=1)
    with pytest.raises(Exception, match="color family"):
        feel_deband_mask(clip)
