"""``core.vsfeel.Repair`` against zsmooth. It only picks samples, so every format is exact.

Run from the repository root:  tools/test.sh tests/test_repair.py -q
"""

import pytest
import vapoursynth as vs

from conftest import reference_or_skip
from harness import Case, FilterTests, assert_same, make_clip, pixels

MODES = (1, 2, 3, 4, 11, 12, 13, 14)


class TestRepair(FilterTests):
    name = "Repair"
    reference = "zsmooth"
    args = {"mode": [3, 12, 1]}
    skip_luma = {"mode": [0, 3, 12]}
    # With the same clip twice, modes 1 and 11 to 14 return their input and
    # swapped inputs go unnoticed.
    second_input = "repairclip"
    switches = ("VSFEEL_REPAIR_STAGE",)

    cases = [Case(fmt, {"mode": [m]}) for fmt in ("GRAY16", "GRAYH", "GRAYS") for m in MODES]
    cases += [
        Case(fmt, {"mode": modes})
        for fmt in ("YUV420P16", "YUV444PH", "RGB48", "RGBH", "RGBS")
        for modes in ([3, 12, 12], [2, 12, 1], [4, 13, 0])  # [2, 12]: one rank, two kernels
    ]
    cases += [Case("YUV420P16", skip_luma)]
    # Ragged sizes: the pitch is wider than the picture.
    cases += [Case("YUV420P16", {"mode": [m]}, size=(630, 358)) for m in (3, 12)]
    cases += [Case("GRAYS", {"mode": [m]}, size=(613, 357)) for m in (3, 12)]

    rejects = [
        ("GRAY16", {"mode": [5]}, "no GPU kernel"),
        ("YUV420P16", {"mode": [3, 5]}, "no GPU kernel"),
        ("GRAY8", {}, "bitdepth"),
    ]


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
    assert_same(pixels(repair(clip, guide, mode=[3, 5]), 0), expected, tmp_path, "mode=[3, 5]")
    with pytest.raises(vs.Error, match="repairclip"):
        repair(clip)
    with pytest.raises(vs.Error, match="must match"):
        repair(clip, vs.core.std.CropAbs(guide, 64, 32))
