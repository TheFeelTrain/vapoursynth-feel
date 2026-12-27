"""``core.vsfeel.Repair`` against zsmooth, and against vs-jetpack for the modes it adds, and
``core.vsfeel.RemoveGrain`` against zsmooth. Every mode is exact in every format, but for the
averages of floats.

Run from the repository root:  tools/test.sh tests/test_repair.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import F16_STEP, reference_or_skip
from harness import Case, FilterTests, assert_same, make_clip, pixels

MODES = range(1, 25)
# zsmooth sums floats in an order of its compiler's choice, and rounds half after each step.
# Here a half average is rounded once, which test_half_is_rounded_float checks.
AVERAGES = {
    (kind, mode): {"tol": tol, "share": 1.0}
    for kind, tol in (("S", 1e-6), ("H", 3 * F16_STEP))
    for mode in (11, 12, 15, 16, 19, 20)
}


class TestRepair(FilterTests):
    name = "Repair"
    reference = "zsmooth"
    args = {"mode": [3, 12, 1]}
    skip_luma = {"mode": [0, 3, 12]}
    # With the same clip twice, modes 1 and 11 to 14 return their input and
    # swapped inputs go unnoticed.
    second_input = "repairclip"
    switches = ("VSFEEL_REPAIR_STAGE",)

    # test_ties_and_saturation has every mode in every format. These are about the planes.
    cases = [Case(fmt, {"mode": [3]}) for fmt in ("GRAY16", "GRAYH", "GRAYS")]
    cases += [
        Case(fmt, {"mode": modes})
        for fmt in ("YUV420P16", "YUV444PH", "RGB48", "RGBH", "RGBS")
        for modes in ([4, 13, 0], [8, 21, 24])
    ]
    cases += [Case("YUV420P16", skip_luma)]
    # Ragged sizes: the pitch is wider than the picture.
    cases += [Case("YUV420P16", {"mode": [m]}, size=(630, 358)) for m in (3, 12)]
    cases += [Case("GRAYS", {"mode": [m]}, size=(613, 357)) for m in (3, 12)]

    rejects = [
        ("GRAY16", {"mode": [25]}, "0 to 24 or 26 to 28"),
        ("YUV420P16", {"mode": [3, -1]}, "0 to 24 or 26 to 28"),
        ("GRAYS", {"mode": [29]}, "0 to 24 or 26 to 28"),
        ("GRAY8", {}, "bitdepth"),
    ]


class TestRemoveGrain(FilterTests):
    name = "RemoveGrain"
    reference = "zsmooth"
    args = {"mode": [2, 12, 20]}
    skip_luma = {"mode": [0, 5, 24]}
    half = {"tol": 1e-7, "share": 1e-3}  # RADV cuts off averages below half's full precision

    # Every mode: test_remove_grain_ties_and_saturation. 10 bits run the 16-bit kernel.
    cases = [Case(fmt, {"mode": [3]}) for fmt in ("GRAY8", "GRAY16", "GRAYH", "GRAYS")]
    cases += [Case("GRAY10", {"mode": [m]}) for m in (3, 8, 12, 16, 19, 22)]
    cases += [
        Case(fmt, {"mode": modes})
        for fmt in ("YUV420P8", "YUV420P16", "YUV444PH", "RGB24", "RGBS")
        for modes in ([4, 17, 0], [8, 6], [5, 18, 24])
    ]
    # Ragged sizes: the pitch is wider than the picture.
    cases += [
        Case(fmt, {"mode": [m]}, size=size, **AVERAGES.get((fmt[-1], m), {}))
        for fmt, size in (("GRAY8", (613, 357)), ("GRAY16", (629, 358)), ("GRAYS", (613, 357)))
        for m in (3, 9, 16)
    ]

    rejects = [
        ("GRAY16", {"mode": [25]}, '"mode" must be 0 to 24'),
        ("YUV420P16", {"mode": [3, -1]}, '"mode" must be 0 to 24'),
        ("GRAY32", {"mode": [1]}, "8 to 16-bit integer"),
    ]


class TestMedian(FilterTests):
    name = "Median"
    reference = "zsmooth"
    args = {"radius": [3, 2, 1]}
    skip_luma = {"radius": [0, 1, 3]}

    cases = [
        Case(fmt, {"radius": [r]}, size=size)
        for fmt in ("GRAY8", "GRAY10", "GRAY16", "GRAYH", "GRAYS")
        for r in (1, 2, 3)
        for size in (None, (613, 357), (614, 358), (615, 357))  # ends of the last group
    ]
    cases += [
        Case(fmt, args)
        for fmt in ("YUV420P8", "YUV420P16", "YUV444PH", "RGB24", "RGBS")
        for args in ({}, {"radius": [2, 3]}, {"radius": 3, "planes": [0, 2]})
    ]

    rejects = [
        ("GRAY16", {"radius": 4}, '"radius" must be 0 to 3'),
        ("YUV420P16", {"radius": [1, -1]}, '"radius" must be 0 to 3'),
        ("GRAY32", {}, "8 to 16-bit integer"),
    ]


def hard_clip(fmt, seed):
    """Few levels up to and past the ends of the range (ties, saturation) above plain noise."""
    clip = vs.core.std.BlankClip(format=getattr(vs, fmt), width=197, height=128, length=1)
    peak = (1 << clip.format.bits_per_sample) - 1

    def write(n, f):
        rng, out = np.random.default_rng(seed), f.copy()
        for p in range(3):
            plane = np.asarray(out[p])
            if f.format.sample_type == vs.INTEGER:
                levels = [0, 1, 2, peak // 2, peak // 2 + 1, peak - 1, peak]
                noise = rng.integers(0, peak + 1, plane.shape)
            else:
                levels, noise = np.linspace(-0.25, 1.25, 13), rng.random(plane.shape)
            plane[:] = noise
            plane[:64] = rng.choice(levels, (64, 197))
            if f.format.sample_type == vs.FLOAT and p:
                plane -= 0.5
        return out

    return vs.core.std.ModifyFrame(clip, clip, write)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fmt", ["YUV444P16", "YUV444PH", "YUV444PS"])
def test_ties_and_saturation(fmt, mode, tmp_path):
    """Equal costs go to the reference's pair, and chroma has its own limits."""
    clips = hard_clip(fmt, 1), hard_clip(fmt, 2)
    expected = reference_or_skip("zsmooth", "Repair").Repair(*clips, [mode])
    actual = vs.core.vsfeel.Repair(*clips, mode=mode)
    assert_same(pixels(actual, 0), pixels(expected, 0), tmp_path, f"{fmt}, mode {mode}")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fmt", ["YUV444P8", "YUV444P16", "YUV444PH", "YUV444PS"])
def test_remove_grain_ties_and_saturation(fmt, mode, tmp_path):
    clip = hard_clip(fmt, 1)
    expected = reference_or_skip("zsmooth", "RemoveGrain").RemoveGrain(clip, [mode])
    actual = vs.core.vsfeel.RemoveGrain(clip, mode=mode)
    bound = AVERAGES.get((fmt[-1], mode), {})
    assert_same(pixels(actual, 0), pixels(expected, 0), tmp_path, f"{fmt}, mode {mode}", **bound)


@pytest.mark.parametrize("radius", [1, 2, 3])
@pytest.mark.parametrize("fmt", ["YUV444P8", "YUV444P16", "YUV444PH", "YUV444PS"])
def test_median_of_noise(fmt, radius, tmp_path):
    """Also below 0, where the bits of half need turning around."""
    clip = hard_clip(fmt, 1)
    expected = reference_or_skip("zsmooth", "Median").Median(clip, radius)
    actual = vs.core.vsfeel.Median(clip, radius)
    assert_same(pixels(actual, 0), pixels(expected, 0), tmp_path, f"{fmt}, radius {radius}")


def test_median_of_a_tiny_plane(tmp_path):
    """Its mirrored samples are in the same few samples. zsmooth needs more than a vector."""
    clip = make_clip("GRAY16", (5, 4))
    out = pixels(vs.core.vsfeel.Median(clip, 3), 0)[0]
    padded = np.pad(pixels(clip, 0)[0], 3, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (7, 7))
    assert_same([out], [np.median(windows, axis=(2, 3)).astype(np.uint16)], tmp_path, "5x4")
    with pytest.raises(vs.Error, match="too small"):
        vs.core.vsfeel.Median(make_clip("GRAY16", (8, 3)), 3)


@pytest.mark.parametrize("mode", [26, 27, 28])
@pytest.mark.parametrize("fmt", ["YUV420P16", "YUV444P16", "YUV444PH", "YUV444PS", "RGB48"])
def test_modes_of_vs_jetpack(fmt, mode, tmp_path):
    """The real clip against itself mirrored, at a ragged size, and ties and saturation."""
    vsrgtools = pytest.importorskip("vsrgtools")
    clip = make_clip(fmt, (630, 358))
    pairs = [(clip, vs.core.std.FlipHorizontal(clip))]
    if fmt.startswith("YUV444"):
        pairs.append((hard_clip(fmt, 1), hard_clip(fmt, 2)))
    for n, clips in enumerate(pairs):
        expected = pixels(vsrgtools.repair(*clips, mode), 0)
        actual = pixels(vs.core.vsfeel.Repair(*clips, mode=mode), 0)
        assert_same(actual, expected, tmp_path, f"{fmt}, mode {mode}, pair {n}")


def test_planes_keep_their_own_edges(tmp_path):
    """26 to 28 repeat the edge sample, the others mirror around it. vs-jetpack repeats it on
    every plane when one has such a mode."""
    clip = make_clip("YUV420P16")
    clips = clip, vs.core.std.FlipHorizontal(clip)
    repair = vs.core.vsfeel.Repair
    mixed = pixels(repair(*clips, mode=[26, 3, 28]), 0)
    alone = [pixels(repair(*clips, mode=mode), 0)[p] for p, mode in enumerate((26, 3, 28))]
    assert_same(mixed, alone, tmp_path, "planes")


@pytest.mark.parametrize("fmt,size,mode", [("GRAY16", 1, 3), ("YUV420P16", 2, 12)])
def test_one_sample_planes_are_unchanged(fmt, size, mode, tmp_path):
    """zsmooth reads past a one-sample plane, so there is no reference here."""
    clip = make_clip(fmt, (size, size))
    out = vs.core.vsfeel.Repair(clip, clip, mode=mode)
    assert_same(pixels(out, 0), pixels(clip, 0), tmp_path, "one-sample plane")


def test_plane_selection(tmp_path):
    """`planes` skips like mode 0 does, and skipping every plane returns the clip."""
    clip = make_clip("YUV420P16")
    guide = vs.core.std.FlipHorizontal(clip)

    def run(**args):
        return pixels(vs.core.vsfeel.Repair(clip, guide, **args), 0)

    assert_same(run(mode=0), pixels(clip, 0), tmp_path, "mode=0")
    zsmooth = reference_or_skip("zsmooth", "Repair")
    expected = pixels(zsmooth.Repair(clip, guide, [3, 0, 0]), 0)
    assert_same(run(mode=3, planes=[0]), expected, tmp_path, "planes=[0]")


def test_same_clip_twice_when_staged(tmp_path, monkeypatch):
    """Staging copies a clip passed as both inputs once and binds that copy twice."""
    clip = make_clip("GRAY16")
    expected = reference_or_skip("zsmooth", "Repair").Repair(clip, clip, [3])
    uploaded = vs.core.std.GPUUpload(clip=clip)
    monkeypatch.setenv("VSFEEL_REPAIR_STAGE", "1")
    out = vs.core.vsfeel.Repair(uploaded, uploaded, mode=3)
    for n in (0, 7, 23):
        assert_same(pixels(out, n), pixels(expected, n), tmp_path, f"frame {n}")


def test_arguments(tmp_path):
    """Both argument names work, mode defaults to 3, and Gray reads one mode."""
    clip = make_clip("GRAY16")
    guide = vs.core.std.FlipHorizontal(clip)
    repair = vs.core.vsfeel.Repair
    expected = pixels(repair(clip, repair=guide, mode=[3]), 0)
    assert_same(pixels(repair(clip, repairclip=guide), 0), expected, tmp_path, "repairclip")
    assert_same(pixels(repair(clip, guide, mode=[3, 25]), 0), expected, tmp_path, "mode=[3, 25]")
    with pytest.raises(vs.Error, match="repairclip"):
        repair(clip)
    with pytest.raises(vs.Error, match="must match"):
        repair(clip, vs.core.std.CropAbs(guide, 64, 32))
