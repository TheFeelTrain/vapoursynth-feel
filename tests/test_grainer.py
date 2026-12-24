"""Tests for ``core.vsfeel.Grainer``, the GPU version of vsdeband's Grainer.

Gauss, Perlin, Simplex and FBM are vs-noise's sample for sample, and so is what vs-jetpack
does with the grain on whole samples. Poisson draws other numbers, so its distribution is
compared with the exact one.

Run from the repository root:  tools/test.sh tests/test_grainer.py -q
"""

# ruff: noqa: E402

import math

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
        kwargs["scaler"] = GrainFactoryBicubic(kwargs.pop("sharp"))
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


@pytest.mark.parametrize("scale", [[1.02], [1.5], [2], [3.3], [2.7, 1.03], [1, 2]], ids=str)
@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420P16", "YUV422PS"])
def test_scale(fmt, scale):
    pair = tuple((scale * 2)[:2])
    clip = make_clip(fmt)
    for kwargs in ({}, {"sharp": 70.0}, {"temporal": [0.4, 1]}):
        got = core.vsfeel.Grainer(clip, [6, 3], scale=scale, **kwargs)
        want = original(clip, "gauss", strength=[6, 3], scale=pair, **kwargs)
        for a, b in zip(pixels(got, 3), pixels(want, 3), strict=True):
            limit = 1.5e-6 if fmt == "YUV422PS" else 0
            assert np.abs(a.astype(np.float64) - b).max() <= limit


@pytest.mark.parametrize("bits", [8, 10, 16])
@pytest.mark.parametrize("scale", [[1.5, 1], [1, 1.7], [2, 2]], ids=str)
def test_strong_grain_ends_where_the_range_does(bits, scale):
    """Scaling goes beyond the range. The dark clip leaves room to see a code too much."""
    fmt = core.query_video_format(vs.GRAY, vs.INTEGER, bits)
    clip = core.std.BlankClip(None, 256, 128, fmt.id, length=2, color=(1 << bits) // 6)
    assert_matches(clip, "simplex", (1,), strength=[600], scale=scale, protect_edges=0)


@pytest.mark.parametrize("field", [None, 0, 1])
@pytest.mark.parametrize("site", range(6))
def test_scale_follows_field_and_chroma_location(field, site):
    clip = core.std.SetFrameProps(make_clip("YUV420P16"), _ChromaLocation=site)
    if field is not None:
        clip = core.std.SetFrameProps(clip, _Field=field)
    assert_matches(clip, "gauss", frames=(2,), scale=[1.7, 1.7])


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


@pytest.mark.parametrize("fmt", [vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAYS], ids=lambda f: f.name)
@pytest.mark.parametrize("strength", [0.3, 1, 4, 30])
def test_poisson_distribution(fmt, strength):
    """A count of 128 * strength photons, cut to codes as the reference does."""
    got = grain("poisson", fmt, range(4), strength).ravel()
    mean = 128.0 * strength
    counts = np.arange(int(mean + 14 * math.sqrt(mean) + 40))
    chance = np.exp(counts * math.log(mean) - mean - [math.lgamma(k + 1) for k in counts])
    if fmt == vs.GRAYS:
        values = counts / strength - 128
    else:
        bits = core.get_video_format(fmt).bits_per_sample
        unit = np.float32(2 ** (bits - 8))
        codes = (counts.astype(np.float32) * (unit / np.float32(strength))).astype(int)
        values = np.minimum(codes, 2**bits - 1) / unit - 128.0
    values, which = np.unique(np.round(values, 3), return_inverse=True)
    expected = np.bincount(which, chance) * got.size
    seen = np.zeros(len(values))
    found, times = np.unique(np.round(got, 3), return_counts=True)
    at = np.clip(np.searchsorted(values, found - 2e-3), 0, len(values) - 1)
    assert np.abs(values[at] - found).max() < 3e-3
    np.add.at(seen, at, times)
    often = expected > 8
    square = np.sum((seen[often] - expected[often]) ** 2 / expected[often])
    freedom = np.count_nonzero(often) - 1
    assert abs(square - freedom) < 5 * math.sqrt(2 * freedom)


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
    half, full = (grain(kind, f, temporal=[0.3, 1]) for f in (vs.GRAYH, vs.GRAYS))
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
        (vs.GRAY32, {}, "8 to 16-bit"),
        (vs.GRAY16, {"strength": -1}, '"strength" must be from 0'),
        (vs.YUV420P16, {"strength": [3, 2, 1]}, "both chroma planes need the same"),
        (vs.RGB48, {"strength": [3, 2, 1]}, "same .strength. for all planes"),
        (vs.GRAY16, {"scale": 0.5}, '"scale" must be from 1'),
        (vs.GRAY16, {"scale": 50}, '"scale" is too large'),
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
