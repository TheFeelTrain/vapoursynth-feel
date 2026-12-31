"""Tests for ``core.vsfeel.Grainer``, the GPU version of vsdeband's Grainer, and for
``core.vsfeel.AddNoise``, which is vs-noise's ``Add``.

Gauss, Perlin, Simplex and FBM are vs-noise's sample for sample, and so is what vs-jetpack
does with the grain on whole samples. Poisson draws other numbers, so its distribution is
compared with the exact one.

Run from the repository root:  tools/test.sh tests/test_grainer.py -q
"""

# ruff: noqa: E402

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    assert_preserves_frame_props,
    reference_or_skip,
    require_optional,
    transfers,
)
from harness import make_clip, pixels

require_optional("vsdeband")

from vsdeband import GrainFactoryBicubic, Grainer
from vskernels import Bicubic

core = vs.core

REFERENCE = {
    "gauss": Grainer.GAUSS,
    "perlin": Grainer.PERLIN,
    "simplex": Grainer.SIMPLEX,
    "fbm_simplex": Grainer.FBM_SIMPLEX,
    "poisson": Grainer.POISSON,
    "placebo": Grainer.PLACEBO,
}
EXACT = ["gauss", "perlin", "simplex", "fbm_simplex"]


def original(clip, kind, **kwargs):
    """vsdeband's result for the arguments of the filter."""
    reference_or_skip("noise", "Add")
    for name in ("static", "protect_neutral_chroma", "neutral_out"):
        if name in kwargs:
            kwargs[name] = bool(kwargs[name])
    if kwargs.get("protect_edges") == 0:
        kwargs["protect_edges"] = False
    if "sharp" in kwargs:
        sharp = kwargs.pop("sharp")
        kwargs["scaler"] = (
            Bicubic(*sharp) if isinstance(sharp, list) else GrainFactoryBicubic(sharp)
        )
    if kwargs.pop("norm_brightness", 0):
        kwargs["post_process"] = Grainer.norm_brightness()
    kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in kwargs.items()}
    return REFERENCE[kind](clip, **kwargs)


def assert_matches(clip, kind, frames=(0, 5), off=0, share=0.0, **kwargs):
    """At most ``off`` codes away, and by a code in at most ``share`` of the samples."""
    kwargs = {"strength": [6, 3], **kwargs}
    if clip.format.color_family == vs.GRAY:
        kwargs["strength"] = kwargs["strength"][:1]
    got = core.vsfeel.Grainer(clip, type=kind, **kwargs)
    want = original(clip, kind, **kwargs)
    limit = 1.5e-6 if clip.format.sample_type == vs.FLOAT else 0
    for n in frames:
        for p, (a, b) in enumerate(zip(pixels(got, n), pixels(want, n), strict=True)):
            error = np.abs(a.astype(np.float64) - b)
            assert error.max() <= max(limit, off), (n, p, error.max())
            assert np.mean(error > limit) <= share, (n, p, np.mean(error > limit))
    return got


def grey(fmt, width=640, height=360, length=8):
    fmt = core.get_video_format(fmt)
    neutral = 0 if fmt.sample_type == vs.FLOAT else 1 << (fmt.bits_per_sample - 1)
    return core.std.BlankClip(
        None, width, height, fmt.id, length=length, color=[neutral] * fmt.num_planes
    )


def grain(kind, fmt=vs.GRAY16, frames=(0,), strength=4, size=(640, 360), **kwargs):
    """The grain alone, of the first plane, in codes of 8 bits."""
    clip = grey(fmt, *size, length=max(frames) + 1)
    out = core.vsfeel.Grainer(clip, strength, type=kind, protect_edges=0, **kwargs)
    unit = 255 if clip.format.sample_type == vs.FLOAT else 0.5 ** (clip.format.bits_per_sample - 8)
    start = 0 if clip.format.sample_type == vs.FLOAT else 1 << (clip.format.bits_per_sample - 1)
    return np.stack([(pixels(out, n)[0].astype(np.float64) - start) * unit for n in frames])


@pytest.mark.parametrize("kind", EXACT)
@pytest.mark.parametrize("fmt", ["GRAY8", "YUV420P8", "YUV420P10", "YUV444P16", "YUV422PS"])
def test_types_match_reference(kind, fmt):
    assert_matches(make_clip(fmt), kind)


def test_type_ints_alias_names():
    """The ints of vs-noise and AddNoise reach the same grain types."""
    clip = make_clip("YUV420P16")
    for number, kind in enumerate([*EXACT, "poisson"]):
        got = pixels(core.vsfeel.Grainer(clip, 4, type=number), 0)
        want = pixels(core.vsfeel.Grainer(clip, 4, type=kind), 0)
        assert all(np.array_equal(a, b) for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize("kind", EXACT)
def test_seeds_repeat_after_256_frames(kind):
    """Also a seed beyond 32 bits, which vs-noise cuts off, and short clips."""
    clip = grey(vs.YUV420P16, 334, 250, 300)
    assert_matches(clip, kind, frames=(3, 255, 256, 299), seed=2**40, protect_neutral_chroma=0)
    assert_matches(clip[:20], kind, frames=(19,), seed=333, protect_neutral_chroma=0)


@pytest.mark.parametrize("kind", ["gauss", "simplex"])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"static": 1},
        {"every": 3},
        {"neutral_out": 1},
        {"planes": [0]},
        {"temporal": [0.25, 2]},
        {"temporal": [1, 1]},
        {"temporal": [0, 3]},
        {"protect_edges": 0},
        {"protect_edges_blend": 1024.0},
        {"protect_neutral_chroma": 0},
        {"protect_neutral_chroma_blend": 0.0},
        {"norm_brightness": 1},
        {"norm_brightness": 1, "scale": [0.5, 0.6], "temporal": [0.3, 3]},
        {"static": 1, "scale": [0.6, 0.5], "temporal": [0.5, 2]},
    ],
    ids=lambda k: "-".join(f"{a}={b}" for a, b in k.items()),
)
def test_options_match_reference(kind, kwargs):
    assert_matches(make_clip("YUV420P16"), kind, **kwargs)


def test_correlated_gauss():
    assert_matches(make_clip("YUV420P8"), "gauss", hcorr=0.3, vcorr=0.6)
    # 9 to 15 bits keep more of a strong noise than 8 bits hold
    assert_matches(make_clip("YUV420P10"), "gauss", strength=[4000, 900], protect_edges=0)


@pytest.mark.parametrize("kind", ["perlin", "simplex", "fbm_simplex"])
def test_size(kind):
    assert_matches(make_clip("YUV420P16"), kind, size=[3.0, 1.7])


UP = [[1.02], [1.5], [2], [3.3], [2.7, 1.03], [1, 2]]
DOWN = [[0.25], [1 / 3], [0.5], [0.97], [1, 0.6], [0.7, 1.4], [0.4, 3.3]]


@pytest.mark.parametrize(
    "fmt,scale",
    [("YUV420P16", scale) for scale in UP + DOWN]
    + [(fmt, scale) for fmt in ("YUV420P8", "YUV422PS") for scale in ([2.7, 1.03], [1, 0.6])],
    ids=str,
)
def test_scale(fmt, scale):
    """Above 1, below 1, and both, where up is in two passes and takes the other axis along."""
    pair = tuple((scale * 2)[:2])
    clip = make_clip(fmt)
    for kwargs in ({}, {"sharp": 70.0}, {"temporal": [0.4, 1]}):
        got = core.vsfeel.Grainer(clip, [6, 3], scale=scale, **kwargs)
        want = original(clip, "gauss", strength=[6, 3], scale=pair, **kwargs)
        for a, b in zip(pixels(got, 3), pixels(want, 3), strict=True):
            limit = 1.5e-6 if fmt == "YUV422PS" else 0
            assert np.abs(a.astype(np.float64) - b).max() <= limit


@pytest.mark.parametrize(
    "fmt,sharp",
    [
        ("YUV420P16", [1 / 3, 1 / 3]),
        ("YUV420P16", [0, 0.75]),
        ("YUV420P16", [1, 0]),
        ("YUV420P16", [-1, 1.5]),
        ("YUV420P16", [-0.5, 0.25]),
        ("YUV420P16", [-1, 0]),
        ("YUV420P16", [0, -0.5]),
        ("YUV420P16", [-1, -1]),
        ("YUV420P16", -50.0),
        ("YUV420P8", [-1, 1.5]),
        ("YUV422PS", [-1, 1.5]),
    ],
    ids=str,
)
def test_sharp(fmt, sharp):
    """vs-jetpack's Bicubic with B and C or a sharpness, up, down, and both."""
    for scale in ([1.5, 1.5], [3.3, 3.3], [0.9, 0.9], [0.6, 0.6], [0.25, 0.25], [0.5, 2]):
        assert_matches(make_clip(fmt), "gauss", (3,), scale=scale, sharp=sharp)


@pytest.mark.parametrize("bits", [8, 10, 16])
@pytest.mark.parametrize(
    "scale", [[1.5, 1], [1, 1.7], [2, 2], [0.5, 1], [1, 0.6], [0.3, 0.3], [0.5, 3]], ids=str
)
def test_strong_grain_ends_where_the_range_does(bits, scale):
    """Scaling goes beyond the range. The dark clip leaves room to see a code too much."""
    fmt = core.query_video_format(vs.GRAY, vs.INTEGER, bits)
    clip = core.std.BlankClip(None, 256, 128, fmt.id, length=2, color=(1 << bits) // 6)
    assert_matches(clip, "simplex", (1,), strength=[600], scale=scale, protect_edges=0)


@pytest.mark.parametrize("size", [(4, 4), (8, 6), (38, 40), (1000, 34)], ids=str)
def test_scale_down_to_small_planes(size):
    """Where the layer has fewer samples than the scaler reads, and at the ends of tiles."""
    for fmt in (vs.YUV420P8, vs.YUV420P16, vs.YUV420PS):
        for scale in ([0.25, 0.25], [0.9, 0.5]):
            assert_matches(grey(fmt, *size), "gauss", (2,), scale=scale, protect_neutral_chroma=0)


@pytest.mark.parametrize("scale", [[0.3, 0.3], [0.6, 0.6], [0.65, 0.65]], ids=str)
def test_scale_down_in_tiles_that_leave_one_lane_alone(scale):
    """17, 31, and 33 samples wide. With them a loop before a barrier hung an RTX 5070 Ti and
    an RTX 5090, where one lane of 32 took one turn more than the others."""
    clip = make_clip("GRAY8")
    for kwargs in ({}, {"norm_brightness": 1}):
        assert_matches(clip, "gauss", (2,), scale=scale, temporal=[0.4, 1], **kwargs)


def test_scale_down_in_several_submissions():
    """A slow frame goes out in parts, here for a GPU with one compute unit, and the averages
    of its planes go from one part to the next."""
    code = """
from test_grainer import assert_matches, make_clip
for more in ({}, {"norm_brightness": 1}):
    assert_matches(
        make_clip("YUV420P16"), "gauss", scale=[0.25, 0.25], temporal=[0.5, 3], **more
    )
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parent,
        env={**os.environ, "VSFEEL_LIMIT_COMPUTE_UNITS": "1"},
        check=True,
        timeout=300,
    )


def test_scale_down_measures_the_noise_it_stores():
    """On a device with small buffers. The whole noise is larger, and luma without grain has
    none."""
    code = """
import pytest, vapoursynth as vs
from test_grainer import assert_matches, core, grey, make_clip
assert_matches(make_clip("GRAYS"), "gauss", (0,), scale=[0.3, 0.3])
assert_matches(grey(vs.YUV420PS, 1280, 720, 1), "gauss", (0,), strength=[0, 3], scale=[0.3, 0.3])
with pytest.raises(vs.Error, match="too small for a clip of this size"):
    core.vsfeel.Grainer(make_clip("GRAYS"), 3, scale=0.25)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parent,
        env={**os.environ, "VSFEEL_LIMIT_STORAGE_RANGE": str(14 << 20)},
        check=True,
        timeout=300,
    )


@pytest.mark.parametrize("field", [None, 0, 1])
@pytest.mark.parametrize("site", range(6))
def test_scale_follows_field_and_chroma_location(field, site):
    clip = core.std.SetFrameProps(make_clip("YUV420P16"), _ChromaLocation=site)
    if field is not None:
        clip = core.std.SetFrameProps(clip, _Field=field)
    for scale in ([1.7, 1.7], [0.6, 0.6]):
        assert_matches(clip, "gauss", frames=(2,), scale=scale)


@pytest.mark.parametrize("temporal", [[0.5, 1], [0, 2], [1, 4]], ids=str)
def test_every_frame_of_grain_is_scaled_for_its_own_field(temporal):
    """The layer has the properties of the clip, whose last frame goes on at the end."""
    clip = core.std.SeparateFields(make_clip("YUV420P16")[:5], tff=True)
    sites = [core.std.SetFrameProps(clip, _ChromaLocation=site) for site in (0, 3)]
    clip = core.std.Interleave([sites[0][::2], sites[1][1::2]])
    assert_matches(clip, "gauss", frames=(0, 1, 7, 9), scale=[2, 2], temporal=temporal)


def test_interlaced_frames():
    clip = core.std.SetFieldBased(make_clip("YUV420PS", (480, 240)), 2)
    for site in range(6):
        placed = core.std.SetFrameProps(clip, _ChromaLocation=site)
        assert_matches(placed, "gauss", (2,), luma_scaling=8.0, strength=[9, 9])
    with pytest.raises(vs.Error, match="does not support interlaced frames"):
        core.vsfeel.Grainer(clip, 4, scale=2).get_frame(0)


@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420P10", "YUV420P16"])
def test_range(fmt):
    clip = core.std.SetFrameProps(make_clip(fmt), _Range=1)
    assert_matches(clip, "gauss", scale=[2, 2])


def test_average_of_a_large_bright_frame():
    """Its sum takes more than 42 bits. White gets no grain, unless the average is wrong."""
    clip = core.std.BlankClip(None, 5120, 3456, vs.GRAYH, length=1, color=1)
    kwargs = {"type": "placebo", "protect_edges": 0, "neutral_out": 1}
    assert pixels(core.vsfeel.Grainer(clip, 20, **kwargs), 0)[0].max() > 0.005
    assert (
        np.abs(pixels(core.vsfeel.Grainer(clip, 20, luma_scaling=8, **kwargs), 0)[0]).max() < 1e-6
    )


@pytest.mark.parametrize("luma", [1, 5, 40])
def test_average_of_linear_light(luma):
    clip = core.std.BlankClip(grey(vs.GRAYS, 64, 128, 1), color=luma)
    clip = core.std.StackHorizontal([clip, core.std.BlankClip(clip, 1000, color=0.2)])
    kwargs = {"protect_edges": 0, "neutral_out": 1}
    assert_matches(clip, "gauss", (0,), luma_scaling=8.0, **kwargs)


def test_norm_brightness_close_to_a_tie():
    """The average decides how the whole frame rounds. This one is a few samples off."""
    clip = grey(vs.GRAY8, 256, 144, 500)
    assert_matches(clip, "gauss", (228,), seed=1, norm_brightness=1)


def test_own_limits():
    """The reference takes them as a pair, for all planes or a list for each end."""
    clip = make_clip("YUV420P16")
    got = pixels(core.vsfeel.Grainer(clip, 9, protect_edges=[20000, 40000, 30000, 34000]), 2)
    want = original(
        clip, "gauss", strength=9, protect_edges=([20000, 30000, 30000], [40000, 34000, 34000])
    )
    assert all(np.array_equal(a, b) for a, b in zip(got, pixels(want, 2), strict=True))


@pytest.mark.parametrize("full", [0, 1], ids=["limited", "full"])
@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV420P10, vs.YUV420P16, vs.YUV420PS])
def test_flags_and_limits(fmt, full):
    """0 and 1 in a pair are vs-jetpack's flags or limits, which it tells apart by their type.
    On luma and chroma close to the ends of both ranges."""
    info = core.get_video_format(fmt)
    whole = info.sample_type == vs.INTEGER
    unit = 1 << (info.bits_per_sample - 8) if whole else 1 / 255

    def strip(code):
        colors = [code * unit, *[(code if whole else code - 127.5) * unit] * 2]
        return core.std.BlankClip(None, 128, 128, fmt, length=1, color=colors)

    clip = core.std.StackHorizontal([strip(code) for code in (3, 19, 90, 232, 237, 252)])
    clip = core.std.SetFrameProps(clip, _Range=full)
    low, high = 12.0 * unit, 254.0 * unit
    cases = [
        ([1, 1], (True, True)),
        ([1, 0], (True, False)),
        ([0, 1], (False, True)),
        ([0, 0], (False, False)),
        ([low, 1], (low, True)),
        ([low, 0], (low, False)),
        ([0, high], (0.0, high)),
        ([1, high], (1.0, high)),
        ([1, 0, low, 0], ([16.0 * unit, low, low], False)) if whole and not full else None,
        ([-0.3, 1, -0.3, 0], (-0.3, [1.0, 0.0, 0.0])) if not whole else None,
    ]
    limit = 0 if whole else 1.5e-6
    for edges, theirs in filter(None, cases):
        for blend in (0.0, 4.0 * unit):
            kwargs = {"strength": [30, 30], "protect_neutral_chroma": 0}
            kwargs["protect_edges_blend"] = blend
            got = core.vsfeel.Grainer(clip, protect_edges=edges, **kwargs)
            want = original(clip, "gauss", protect_edges=theirs, **kwargs)
            for a, b in zip(pixels(got, 0), pixels(want, 0), strict=True):
                assert np.abs(a.astype(np.float64) - b).max() <= limit, (edges, blend)


@pytest.mark.parametrize("blend", [0.05, 0.6])
def test_blend_of_the_limits_on_float_chroma(blend):
    """vs-jetpack takes the lowest value off twice, so its limits are half the range away."""
    clip = core.std.BlankClip(None, 640, 360, vs.YUV444PS, length=2, color=[0.98, 0.47, -0.47])
    assert_matches(clip, "gauss", (0,), strength=[4, 4], protect_edges_blend=blend)


@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420P10", "YUV420P16"])
def test_planes_without_grain(fmt):
    """norm_brightness moves them too, and neutral_out keeps the clip in the ones left out."""
    clip = make_clip(fmt)
    assert_matches(clip, "gauss", strength=[3, 0], norm_brightness=1)
    assert_matches(clip, "gauss", strength=[0, 3], norm_brightness=1)
    for planes in ([0], [1, 2]):
        for kwargs in ({}, {"protect_edges": 0}, {"norm_brightness": 1}):
            assert_matches(clip, "gauss", (1,), neutral_out=1, planes=planes, **kwargs)
    kwargs = {"neutral_out": 1, "planes": [0], "luma_scaling": 8.0}
    assert_matches(clip, "gauss", (1,), off=1, share=0.01, **kwargs)
    # Nothing to do at all
    assert_matches(clip, "gauss", (1,), strength=[0, 0])


@pytest.mark.parametrize("fmt", ["GRAY16", "YUV420P8", "YUV420P16"])
def test_luma_scaling(fmt):
    """The reference dithers the luma of its mask at random."""
    assert_matches(make_clip(fmt), "gauss", off=1, share=0.01, luma_scaling=8.0)


@pytest.mark.parametrize("fmt", [vs.GRAY16, vs.YUV420P16, vs.GRAYS])
def test_luma_scaling_of_white(fmt):
    """The mask is a power of about 0 there, so the last bit of its base counts."""
    clip = grey(fmt, 64, 64, 1)
    white = 1 if fmt == vs.GRAYS else 65535
    colors = [32768] * (clip.format.num_planes - 1)
    clip = core.std.StackHorizontal(
        [core.std.BlankClip(clip, color=[luma, *colors]) for luma in (0, white)]
    ).std.SetFrameProps(_Range=1)
    kwargs = {"protect_edges": 0, "protect_neutral_chroma": 0, "neutral_out": 1}
    if clip.format.color_family == vs.GRAY:
        del kwargs["protect_neutral_chroma"]
    assert_matches(clip, "gauss", (0,), off=1, share=0.01, luma_scaling=0.5, **kwargs)


@pytest.mark.parametrize("field", [None, 0, 1])
@pytest.mark.parametrize("site", range(6))
def test_luma_mask_follows_field_and_chroma_location(field, site):
    clip = core.std.SetFrameProps(make_clip("YUV420PS"), _ChromaLocation=site)
    if field is not None:
        clip = core.std.SetFrameProps(clip, _Field=field)
    assert_matches(clip, "gauss", (2,), luma_scaling=8.0, strength=[9, 9])


def test_negative_luma_scaling():
    """Less grain in the dark, as vs-jetpack documents. There it changes nothing."""
    dark, bright = (core.std.BlankClip(make_clip("GRAY16"), color=v) for v in (16384, 49152))
    for scaling in (8.0, -8.0):
        a, b = (
            pixels(core.vsfeel.Grainer(c, 9, luma_scaling=scaling), 0)[0].std()
            for c in (dark, bright)
        )
        assert a > 1.5 * b if scaling > 0 else b > 1.5 * a


def test_perlin_stays_in_its_table():
    """The reference reads what is behind it in 2 of 512 rows, the others are the same."""
    clip = grey(vs.GRAY16, 256, 700)
    got = pixels(core.vsfeel.Grainer(clip, 6, type="perlin"), 0)[0]
    want = pixels(original(clip, "perlin", strength=6), 0)[0]
    rows = np.arange(700) // 2 % 256 != 255
    assert np.array_equal(got[rows], want[rows])
    # The pattern repeats after 256 cells, also there.
    assert np.array_equal(got[:188], got[512:])


def test_rgb():
    clip = make_clip("RGB48")
    assert_matches(clip, "gauss", strength=[6])
    assert_matches(clip, "simplex", strength=[6], static=1)
    # The reference reads behind its seeds for the other two.
    want = pixels(original(clip, "simplex", strength=6), 0)[0]
    planes = pixels(core.vsfeel.Grainer(clip, 6, type="simplex"), 0)
    assert np.array_equal(planes[0], want)
    source = pixels(clip, 0)
    r, g, b = (p.astype(int) - s for p, s in zip(planes, source, strict=True))
    assert not np.array_equal(r, g) and not np.array_equal(g, b)


def assert_poisson(got, mean, value):
    """The samples are ``value`` of a photon count with this mean."""
    counts = np.arange(int(mean + 14 * math.sqrt(mean) + 40))
    chance = np.exp(counts * math.log(mean) - mean - [math.lgamma(k + 1) for k in counts])
    values, which = np.unique(np.round(value(counts), 3), return_inverse=True)
    expected = np.bincount(which, chance) * got.size
    seen = np.zeros(len(values))
    found, times = np.unique(np.round(got, 3), return_counts=True)
    at = np.clip(np.searchsorted(values, found - 2e-3), 0, len(values) - 1)
    assert np.abs(values[at] - found).max() < 3e-3
    np.add.at(seen, at, times)
    often = expected > 8
    square = np.sum((seen[often] - expected[often]) ** 2 / expected[often])
    freedom = max(np.count_nonzero(often) - 1, 1)
    assert abs(square - freedom) < 5 * math.sqrt(2 * freedom)


@pytest.mark.parametrize("fmt", [vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAYS], ids=lambda f: f.name)
@pytest.mark.parametrize("strength", [0.3, 1, 4, 30])
def test_poisson_distribution(fmt, strength):
    """A count of 128 * strength photons, cut to codes as the reference does."""

    def value(counts):
        if fmt == vs.GRAYS:
            return counts / strength - 128
        bits = core.get_video_format(fmt).bits_per_sample
        unit = np.float32(2 ** (bits - 8))
        codes = (counts.astype(np.float32) * (unit / np.float32(strength))).astype(int)
        return np.minimum(codes, 2**bits - 1) / unit - 128.0

    assert_poisson(grain("poisson", fmt, range(4), strength).ravel(), 128.0 * strength, value)


@pytest.mark.parametrize("fmt", [vs.GRAY8, vs.GRAY16], ids=lambda f: f.name)
def test_strong_poisson_ends_at_white(fmt):
    """Before frames are blended or scaled, where a sample above white would count."""
    code = 0.5 ** (core.get_video_format(fmt).bits_per_sample - 8)
    single = grain("poisson", fmt, (2, 3, 4), 0.05, neutral_out=1)
    blended = grain("poisson", fmt, (2,), 0.05, neutral_out=1, temporal=[1, 1])
    assert np.abs(blended[0] - single.mean(axis=0)).max() < 0.51 * code
    # The reference is another one every time when frames are blended.
    clip = grey(fmt)
    kwargs = {"strength": 0.05, "scale": (2, 2), "protect_edges": False, "neutral_out": True}
    want = pixels(original(clip, "poisson", **kwargs), 2)[0] * code - 128
    got = grain("poisson", fmt, (2,), 0.05, neutral_out=1, scale=[2, 2])
    spread = want.std() * math.sqrt(2 / want.size) * 3  # scaled samples hang together
    assert abs(got.mean() - want.mean()) < 5 * spread
    assert abs(got.std() - want.std()) < 5 * spread


def test_poisson_is_independent():
    """Between neighbours, frames, planes and seeds."""
    clip = grey(vs.YUV444P16, 512, 256, 260)
    kwargs = {"type": "poisson", "protect_edges": 0, "protect_neutral_chroma": 0}
    out = core.vsfeel.Grainer(clip, 1, **kwargs)
    y, u, v = (p.astype(np.float64) for p in pixels(out, 0))
    later = [pixels(out, n)[0].astype(np.float64) for n in (1, 256)]
    other = pixels(core.vsfeel.Grainer(clip, 1, seed=0, **kwargs), 0)[0].astype(np.float64)
    pairs = [(y[:, 1:], y[:, :-1]), (y[1:], y[:-1]), (y[1:, 1:], y[:-1, :-1]), (y, u), (y, v)]
    pairs += [(u, v), (y, later[0]), (y, later[1]), (y, other)]
    for a, b in pairs:
        assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 5 / math.sqrt(a.size)
    again = pixels(core.vsfeel.Grainer(clip, 1, static=1, **kwargs), 7)[0]
    assert np.array_equal(again, pixels(core.vsfeel.Grainer(clip, 1, static=1, **kwargs), 0)[0])


def test_placebo():
    """vs-placebo renders its result, and on some cards 3% to 6% of the samples come out a code
    lower. This filter's output is the same on all of them. It rounds 8 bits, where
    vs-placebo dithers by default."""
    for strength in ([20], [20, 10]):
        assert_matches(
            make_clip("YUV420P16")[:3], "placebo", (0,), off=1, share=0.05, strength=strength
        )
    clip = make_clip("YUV420P8")[:3]
    got = pixels(core.vsfeel.Grainer(clip, 20, type="placebo"), 0)
    want = pixels(original(clip, "placebo", strength=20, dither=False), 0)
    for a, b in zip(got, want, strict=True):
        error = np.abs(a.astype(int) - b)
        assert error.max() <= 1 and np.mean(error > 0) <= 0.08


@pytest.mark.parametrize("kind", ["poisson", "placebo"])
def test_float_gets_grain_too(kind):
    """The reference leaves the memory as it was, or adds nothing."""
    whole, full, half = (grain(kind, f) for f in (vs.GRAY16, vs.GRAYS, vs.GRAYH))
    assert whole.std() > 0.1
    assert np.abs(whole - full).max() < (0.51 if kind == "poisson" else 0.01) + 0.01
    assert np.abs(full - half).max() < 0.01


@pytest.mark.parametrize("kind", REFERENCE)
def test_half_floats(kind):
    """The reference takes none, so the 32-bit result is the measure."""
    for scale in (1, 0.5, 1.7):
        half, full = (grain(kind, f, temporal=[0.3, 1], scale=scale) for f in (vs.GRAYH, vs.GRAYS))
        assert np.abs(half - full).max() < 0.02 * max(1, np.abs(full).max() / 16)


def test_stays_on_the_gpu():
    clip = core.std.GPUUpload(make_clip("YUV420P16"))
    out, inserted = transfers(lambda: core.vsfeel.Grainer(clip, 4))
    assert out.gpu_resident and not inserted, inserted
    assert_preserves_frame_props(lambda c: core.vsfeel.Grainer(c, 4), make_clip("GRAY16"))


@pytest.mark.parametrize(
    "fmt,kwargs,message",
    [
        (
            vs.GRAY16,
            {"type": "gaus"},
            'no type "gaus".*"gauss", "perlin", "simplex", "fbm_simplex"',
        ),
        (vs.GRAY16, {"type": 5}, '"type" must be 0'),
        (vs.GRAY32, {}, "8 to 16-bit"),
        (vs.GRAY16, {"strength": -1}, '"strength" must be from 0'),
        (vs.YUV420P16, {"strength": [3, 2, 1]}, "both chroma planes need the same"),
        (vs.RGB48, {"strength": [3, 2, 1]}, "same .strength. for all planes"),
        (vs.GRAY16, {"scale": 0.2}, '"scale" must be from 0.25'),
        (vs.GRAY16, {"scale": 50}, '"scale" is too large'),
        (vs.GRAY16, {"sharp": [0, 0.5, 1]}, '"sharp" takes up to 2 values'),
        (vs.GRAY16, {"sharp": [0, math.nan]}, '"sharp" must be from'),
        (vs.GRAY16, {"size": 0}, '"size" must be from'),
        (vs.GRAY16, {"temporal": [2, 1]}, "from 0 to 1"),
        (vs.GRAY16, {"temporal": [1, 16]}, '"temporal" must be from 0 to 15'),
        (vs.GRAY16, {"every": 0}, '"every" must be 1'),
        (vs.GRAY16, {"protect_edges": [1, 2, 3]}, "lowest and a highest"),
        (vs.GRAY16, {"protect_edges": 16}, "lowest and a highest"),
        (vs.GRAY16, {"protect_neutral_chroma": 1}, "YUV or RGB"),
        (vs.RGB48, {"luma_scaling": 4}, "Gray or YUV"),
        (vs.GRAY16, {"planes": [1]}, "out of range"),
    ],
)
def test_rejects(fmt, kwargs, message):
    clip = core.std.BlankClip(None, 128, 96, fmt, length=2)
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.Grainer(clip, **{"strength": 3, **kwargs})


def test_scale_rejects_more_noise_than_a_card_holds():
    clip = core.std.BlankClip(None, 16384, 16384, vs.GRAYS, length=1)
    with pytest.raises(vs.Error, match='"scale" is too small for a clip of this size'):
        core.vsfeel.Grainer(clip, 3, scale=0.25)


def assert_adds(clip, frames=(0, 5), **kwargs):
    """The same picture as from vs-noise."""
    reference_or_skip("noise", "Add")
    limit = 1.5e-6 if clip.format.sample_type == vs.FLOAT else 0
    got, want = core.vsfeel.AddNoise(clip, **kwargs), core.noise.Add(clip, **kwargs)
    for n in frames:
        for p, (a, b) in enumerate(zip(pixels(got, n), pixels(want, n), strict=True)):
            assert np.abs(a.astype(np.float64) - b).max() <= limit, (n, p)


@pytest.mark.parametrize("kind", range(4))
@pytest.mark.parametrize(
    "fmt", ["GRAY8", "YUV420P8", "YUV422P10", "YUV444P12", "YUV420P16", "YUV420PS"]
)
def test_add_noise_matches_reference(kind, fmt):
    clip = make_clip(fmt)
    assert_adds(clip, type=kind, var=30, uvar=12)
    for kwargs in ({"var": 0, "uvar": 9}, {"var": 9}, {"constant": 1}, {"every": 3, "seed": 7}):
        assert_adds(clip, (4,), type=kind, **{"uvar": 5, **kwargs})


@pytest.mark.parametrize("kind", range(4))
@pytest.mark.parametrize("bits", [8, 10, 15, 16])
def test_add_noise_ends_where_the_range_does(kind, bits):
    """Black, white, and limited range, with noise far beyond half of the range. Strong noise
    wraps around in the 8 or 16 bits that vs-noise keeps it in."""
    fmt = core.query_video_format(vs.GRAY, vs.INTEGER, bits)
    colors = [0, 16 << (bits - 8), 235 << (bits - 8), (1 << bits) - 1]
    strips = [core.std.BlankClip(None, 67, 90, fmt.id, length=2, color=c) for c in colors]
    clip = core.std.StackHorizontal(strips)
    for var in (100, 5000, 60000):
        assert_adds(clip, (1,), type=kind, var=var)


@pytest.mark.parametrize("bits", [8, 10, 16])
@pytest.mark.parametrize("var", [0.3, 1, 30, 1000])
def test_add_noise_poisson(bits, var):
    """Every sample is the mean of its own photon count, for the reference and the filter."""
    reference_or_skip("noise", "Add")
    fmt = core.query_video_format(vs.GRAY, vs.INTEGER, bits)
    unit = 1 << (bits - 8)
    peak = (1 << bits) - 1
    levels = [0, 1, unit - 1, 16 * unit, 77 * unit + unit // 3, 235 * unit, peak]
    strips = [core.std.BlankClip(None, 320, 200, fmt.id, length=2, color=c) for c in levels]
    clip = core.std.StackHorizontal(strips)

    def value(counts):
        worth = np.float32(unit) / np.float32(var)
        return np.minimum((counts.astype(np.float32) * worth).astype(int), peak)

    for add in (core.vsfeel.AddNoise, core.noise.Add):
        out = pixels(add(clip, type=4, var=var), 1)[0]
        for level, strip in zip(levels, np.hsplit(out, len(levels)), strict=True):
            if level == 0:
                assert not strip.any()
            else:
                assert_poisson(strip.ravel().astype(np.float64), level / unit * var, value)


@pytest.mark.parametrize("fmt", [vs.YUV444PH, vs.YUV444PS], ids=lambda f: f.name)
def test_add_noise_poisson_on_floats(fmt):
    """vs-noise returns the memory as it was. Here they get what 16-bit clips do, on top of
    their own value, also outside of the range: as much as black or white."""
    colors = [[0.2, -0.3, 0.1], [0.8, 0.4, 0.0], [1.5, 0.0, 0.0], [-0.1, 0.0, 0.0]]
    args = {"type": 4, "var": 20, "uvar": 5, "seed": 3}
    for color in colors:
        clip = core.std.BlankClip(None, 320, 200, fmt, length=1, color=color)
        codes = [255 * color[0], *(255 * c + 128 for c in color[1:])]
        out = pixels(core.vsfeel.AddNoise(clip, **args), 0)
        for plane, start, mean, var in zip(out, color, codes, (20, 5, 5), strict=True):
            noise = 255 * (plane.astype(np.float64) - start)
            deviation = math.sqrt(min(max(mean, 0), 255) / var)
            assert abs(noise.mean()) <= 5 * deviation / math.sqrt(noise.size) + 0.07
            assert abs(noise.std() - deviation) <= 0.02 * deviation + 0.01


def test_add_noise_poisson_is_independent():
    """Between neighbours, frames, planes and seeds, and `every` keeps the pattern."""
    clip = core.std.BlankClip(None, 512, 256, vs.YUV444P16, length=4, color=[30100, 30100, 30100])

    def noise(n=0, **kwargs):
        out = core.vsfeel.AddNoise(clip, type=4, var=2, uvar=2, **kwargs)
        return [p.astype(np.float64) for p in pixels(out, n)]

    y, u, v = noise()
    others = [u, v, noise(1)[0], noise(seed=0)[0]]
    for a, b in [(y[:, 1:], y[:, :-1]), (y[1:], y[:-1]), (u, v), *((y, x) for x in others)]:
        assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 5 / math.sqrt(a.size)
    assert np.array_equal(noise(2, every=2)[0], noise(3, every=2)[0])
    assert not np.array_equal(noise(1, every=2)[0], noise(2, every=2)[0])


def test_add_noise_arguments():
    clip = make_clip("YUV444P16", (333, 251))
    assert_adds(clip)  # the same defaults
    assert_adds(clip, var=800, uvar=3, hcorr=0.2, vcorr=0.9)
    for kind in (1, 2, 3):
        assert_adds(clip, type=kind, var=9, uvar=9, xsize=3.3, ysize=1.7)
    assert_adds(clip, (5,), var=2, scale=3, opt=1)  # neither changes anything
    rgb = make_clip("RGB48")
    assert_adds(rgb, var=20, uvar=3)
    # vs-noise reads behind its seeds for G and B, unless they are not used.
    assert_adds(rgb, type=1, var=20, constant=1)
    assert_adds(grey(vs.YUV420P16, length=300), (255, 256, 299), type=2, var=9, uvar=4)
    still = core.vsfeel.AddNoise(clip, var=0)
    assert all(map(np.array_equal, pixels(still, 1), pixels(clip, 1)))


@pytest.mark.parametrize(
    "fmt,kwargs,message",
    [
        (vs.GRAY32, {}, "8 to 16-bit"),
        (vs.GRAY16, {"type": 5}, '"type" must be 0'),
        (vs.GRAY16, {"opt": 5}, '"opt" must be 0'),
        (vs.GRAY16, {"hcorr": 1.1}, '"hcorr" must be from 0 to 1'),
        (vs.GRAY16, {"vcorr": -0.1}, '"vcorr" must be from 0 to 1'),
        (vs.GRAY16, {"type": 4, "constant": 1}, '"constant" does not work'),
        (vs.GRAY16, {"every": 0}, '"every" must be 1'),
        (vs.GRAY16, {"ysize": 0}, '"ysize" must be from'),
        (vs.GRAY16, {"var": 1e5}, '"var" must be up to'),
    ],
)
def test_add_noise_rejects(fmt, kwargs, message):
    clip = core.std.BlankClip(None, 128, 96, fmt, length=2)
    with pytest.raises(vs.Error, match="AddNoise: .*" + message):
        core.vsfeel.AddNoise(clip, **kwargs)
