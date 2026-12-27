"""``core.vsfeel.GaussBlur`` against vszipcl. The kernel is the same, so u16 and f32 are exact.

Run from the repository root:  tools/test.sh tests/test_gaussblur.py -q
"""

import math

import pytest

from harness import HALF_TIES, Case, FilterTests, assert_same, make_clip, pixels

# A radius up to 80 (sigma 27; 40 on NVIDIA) takes one pass, with a wider tile
# above 32 (sigma 11), and anything wider takes two. A wide half kernel can land
# on the other side of a rounding tie.
SIGMAS = (0.5, 1.0, 1.2, 1.4, 2.0, 5.0, 11.0, 20.0, 40.0, 80.0)


class TestGaussBlur(FilterTests):
    name = "GaussBlur"
    reference = "vszipcl"
    args = {"sigma": [1.2, 40.0]}  # one pass, and two
    skip_luma = {"sigma": [0.0, 3.0]}
    half = HALF_TIES

    # Floats run the same passes: one of each kind.
    cases = [Case("GRAY16", {"sigma": s}) for s in SIGMAS]
    cases += [Case("GRAYS", {"sigma": s}) for s in (0.5, 1.4, 20.0, 40.0)]
    cases += [Case("GRAYH", {"sigma": 1.2})]
    cases += [Case("GRAYH", {"sigma": s}, **HALF_TIES) for s in (1.4, 20.0, 40.0)]
    cases += [
        Case("YUV420P16", args)
        for args in (
            {},  # the defaults, chroma following the subsampling
            {"sigma": 2.0},
            {"sigma": 20.0},
            {"sigma": [2.0, 2.0, 2.0]},  # same sigma, two plane sizes
            {"sigma": [2.0, 3.0, 4.0]},  # same chroma size, two sigmas
            {"sigma": [0.0, 2.0, 2.0]},
            {"sigma": [0.5, 1.4, 30.0]},
        )
    ]
    cases += [
        Case(fmt, args, **ties)
        for fmt, ties in (("YUV420PS", {}), ("YUV420PH", HALF_TIES))
        for args in ({}, {"sigma": [0.5, 1.4, 30.0]})
    ]
    cases += [
        Case("YUV422PS", {}),  # subsampled in one direction only
        Case("YUV444PH", {"sigma": [0.5, 1.4, 30.0]}, **HALF_TIES),
        Case("RGB48", {"sigma": 2.0}),
        Case("RGBS", {"sigma": 0.5}),
        Case("GRAYS", {"sigma": [2.0, 99.0, 0.25]}),  # Gray reads the first entry only
        Case("GRAYH", {"sigma": [2.0, 99.0, 0.25]}, **HALF_TIES),
    ]
    # Ragged sizes: the pitch is wider than the picture and the last workgroup
    # is partly outside it. 32x32 at sigma 4 is mostly mirrored edge.
    cases += [
        Case(fmt, {"sigma": sigma}, size=size, **ties)
        for fmt, ties in (("GRAY16", {}), ("GRAYS", {}), ("GRAYH", HALF_TIES))
        for sigma, size in (
            (20.0, (613, 357)),
            (40.0, (613, 357)),
            (4.0, (32, 32)),
        )
    ]
    cases += [Case("YUV420P16", {"sigma": 2.0}, size=(614, 358))]
    # A non-finite sample may not reach past its kernel window.
    cases += [
        Case(fmt, {"sigma": sigma}, poke=poke, **ties)
        for fmt, ties in (("GRAYS", {}), ("GRAYH", HALF_TIES))
        for sigma, poke in ((5.0, math.nan), (20.0, math.inf), (40.0, math.nan), (40.0, -math.inf))
    ]

    rejects = [
        ("GRAYS", {"sigma": 0.0}, "nothing to process"),
        ("GRAYS", {"sigma": -1.0}, "finite value >= 0"),
        ("GRAYS", {"sigma": 32.0}, "radius >= dimension"),
        ("GRAYH", {"sigma": 32.0}, "radius >= dimension"),
        ("GRAYS", {"sigma": 10000.0}, "radius >= dimension"),
        ("YUV420PS", {"sigma": [2.0, 16.0]}, "radius >= dimension"),  # only chroma is too small
        ("GRAY8", {}, "bitdepth"),
        ("GRAY10", {}, "bitdepth"),
    ]


@pytest.mark.parametrize("fmt", ["GRAY16", "GRAYH", "GRAYS"])
def test_weights_read_as_on_nvidia(fmt, monkeypatch, tmp_path):
    """Its GPUs read the kernel's weights in another way."""
    clip = make_clip(fmt)
    expected = pixels(clip.vsfeel.GaussBlur(5.0), 0)
    monkeypatch.setenv("VSFEEL_LIMIT_VENDOR_ID", str(0x10DE))
    assert_same(pixels(clip.vsfeel.GaussBlur(5.0), 0), expected, tmp_path, fmt)
