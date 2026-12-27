"""Tests for ``core.vsfeel.DehaloAlpha`` and ``FineDehalo``, vsdehalo's on the GPU.

Integer clips have to match the reference but for a rounding here and there, 32-bit
floats within rounding. For half floats the 32-bit result is the measure.

Run from the repository root:  tools/test.sh tests/test_dehalo.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    F16_STEP,
    assert_preserves_frame_props,
    eval_parallel,
    require_optional,
    transfers,
)
from harness import make_clip, pixels

require_optional("vsdehalo")

from vsdehalo import dehalo_alpha, fine_dehalo
from vsmasktools import Robinson3
from vsrgtools import gauss_blur

core = vs.core

ALL = [0, 1, 2]
SMALL = (200, 130)

# The clip's colors are too soft for the default limits.
SOFT = {"thmi": [80, 10], "thma": [128, 40], "thlimi": [50, 5], "thlima": [100, 30]}

# dehalo_alpha's sensitivity is an expression in floats that divides with the CPU's
# estimate and is then rounded. In 1000 random calls that is one code at 0.04% of the
# samples at most, two codes in three of them, and 6e-7 in floats.
CODES, SHARE, FLOAT_TOL = 2, 1e-3, 2e-6


def assert_close(got, want, floats, share=SHARE):
    error = np.abs(got.astype(np.float64) - want)
    assert error.max() <= (FLOAT_TOL if floats else CODES)
    assert floats or np.mean(error > 0) <= share


def assert_matches(clip, fine, n=3, planes=(0,), **kwargs):
    ours, theirs = (
        (core.vsfeel.FineDehalo, fine_dehalo) if fine else (core.vsfeel.DehaloAlpha, dehalo_alpha)
    )
    planes = list(planes)
    source = pixels(clip, n)
    got = pixels(ours(clip, planes=planes, **kwargs), n)
    want = pixels(theirs(clip, planes=planes, **kwargs), n)
    for p in range(clip.format.num_planes):
        if p not in planes:
            assert np.array_equal(got[p], source[p])
            continue
        assert not np.array_equal(want[p], source[p]), "the reference changes nothing"
        assert_close(got[p], want[p], clip.format.sample_type is vs.FLOAT)


@pytest.fixture
def our_nnedi3(monkeypatch):
    """The reference's ``pre_ss`` with ``core.vsfeel.NNEDI3``, to compare the rest."""
    import vsaa.deinterlacers as deinterlacers

    def doubling(clip, field, dh, **kwargs):
        return core.std.GPUDownload(core.vsfeel.NNEDI3(clip, field, dh, **kwargs))

    monkeypatch.setattr(
        deinterlacers.NNEDI3, "_deinterlacer_function", property(lambda self: doubling)
    )


@pytest.mark.parametrize("fine", [False, True], ids=["alpha", "fine"])
@pytest.mark.parametrize("fmt", ["GRAY16", "GRAYS"])
def test_matches_reference(fmt, fine):
    for n in (0, 23):
        assert_matches(make_clip(fmt), fine, n)


ALPHA_ARGS = [
    {"ss": 1},
    {"ss": 1.25},
    {"ss": 1.3},
    {"ss": 2},
    {"ss": 3},
    {"ss": 4},
    {"blur": 0.3},
    {"blur": 3},
    {"blur": 7, "ss": 4},
    {"lowsens": -1, "highsens": -1},
    {"lowsens": 0, "highsens": 100},
    {"darkstr": 0.4, "brightstr": 0.7},
]
FINE_ARGS = [
    {"rx": 1},
    {"rx": 3},
    {"rx": 4, "ry": 2},
    {"rx": 2, "ry": 5},
    {"rx": 6},
    {"rx": 0, "ry": 3},
    {"rx": 5, "ry": 0},
    {"exclude": 0},
    {"thmi": 60, "thma": 100, "thlimi": 30, "thlima": 80},
    {"thma": 300},
    {"thmi": 200, "thma": 400, "thlimi": 200, "thlima": 400},
]


# Floats: the ends of what an argument does. The kernels differ in loads, stores and rounding.
@pytest.mark.parametrize(
    "kwargs,fmt",
    [(kwargs, "GRAY16") for kwargs in ALPHA_ARGS + FINE_ARGS]
    + [(kwargs, "GRAYS") for kwargs in ALPHA_ARGS[::3] + ALPHA_ARGS[-2:] + FINE_ARGS[::3]],
    ids=str,
)
def test_arguments_match_reference(kwargs, fmt):
    assert_matches(make_clip(fmt, size=SMALL), kwargs in FINE_ARGS, **kwargs)


# The passes work on 16 or 32 rows and 76 to 122 columns.
@pytest.mark.parametrize(
    "size", [(8, 8), (17, 33), (64, 65), (33, 9), (107, 32), (129, 97), (90, 110)]
)
def test_sizes_match_reference(size):
    clip = core.std.CropAbs(make_clip("GRAY16"), *size, 40, 60)
    # 110 * 1.15 is just below 126.5 as a double; the reference rounds it up.
    for kwargs in ({}, {"ss": 1.7}, {"ss": 1.15}):
        ours = pixels(core.vsfeel.DehaloAlpha(clip, **kwargs), 3)[0]
        # So small a picture takes one more code of difference easily.
        assert_close(ours, pixels(dehalo_alpha(clip, **kwargs), 3)[0], False, 0.02)


@pytest.mark.parametrize("fmt", [vs.GRAY16, vs.GRAYS])
@pytest.mark.parametrize(
    "weak,strong",
    [
        ((50, 100), (80, 128)),
        ((40, 80), (80, 130)),
        ((40, 100), (20, 128)),
        ((12, 72), (80, 128)),
        ((12, 72), (20, 128)),
    ],
)
def test_raised_from_8_bits(fmt, weak, strong):
    """In full range many edges are then exactly as strong as a limit, or as the quarter
    between two."""
    clip = core.std.SetFrameProps(make_clip("GRAY8", size=(400, 300)), _Range=1)
    clip = core.resize.Point(clip, format=fmt, range=1)
    limits = dict(zip(("thlimi", "thlima", "thmi", "thma"), weak + strong, strict=True))
    fine_dehalo(clip, **limits)
    want = pixels(fine_dehalo.masks.MAIN, 3)[0]
    got = pixels(core.vsfeel.FineDehalo(clip, show_mask=1, **limits), 3)[0]
    error = np.abs(got.astype(np.float64) - want).max()
    assert error <= (1e-5 if fmt == vs.GRAYS else 0)
    assert_matches(clip, True, **limits)


def still(values, fmt):
    blank = core.std.BlankClip(None, *values.shape[::-1], fmt, length=1, keep=True)

    def fill(n, f):
        f = f.copy()
        np.asarray(f[0])[:] = values
        return f

    return core.std.ModifyFrame(blank, blank, fill)


@pytest.mark.parametrize("fmt", [vs.GRAY16, vs.GRAYS])
@pytest.mark.parametrize(
    "limits",
    [(80, 128), (80, 130), (40, 100), (10, 11), (12.5, 77.3), (0, 255), (300, 400)],
)
def test_every_edge_rounds_like_the_reference(limits, fmt):
    """All 65536 strengths of an edge, each alone on its own spot. For floats those that
    8-bit pictures have, and the next ones to both sides."""
    if fmt == vs.GRAY16:
        strengths = np.arange(65536)
    else:
        levels = np.arange(256, dtype=np.float32) / np.float32(255)
        sums = np.add.outer(np.subtract.outer(levels[::3], levels[::7]), levels[::11]).ravel()
        levels = np.unique(np.abs(np.concatenate([levels, sums])))
        both = [np.nextafter(levels, np.float32(v)) for v in (-1, 9)]
        strengths = np.resize(np.concatenate([levels, *both]), 65536)
    values = np.zeros((4 * 256, 4 * 256), np.uint16 if fmt == vs.GRAY16 else np.float32)
    values[2::4, 2::4] = strengths.reshape(256, 256)
    edges = still(values, fmt)
    args = {"edgemask": edges, "rx": 0, "ry": 1}
    args |= dict(zip(("thmi", "thma"), limits, strict=True))
    args |= dict(zip(("thlimi", "thlima"), limits, strict=True))
    for exclude in (0, 1):
        fine_dehalo(edges, exclude=bool(exclude), **args)
        got = pixels(core.vsfeel.FineDehalo(edges, show_mask=1, exclude=exclude, **args), 0)[0]
        error = np.abs(got.astype(np.float64) - pixels(fine_dehalo.masks.MAIN, 0)[0]).max()
        assert error <= (0 if fmt == vs.GRAY16 else 1e-4)


@pytest.mark.parametrize(
    "fmt,location,field,fine",
    [
        # Each location with each field, by turns with and without the mask.
        *(("YUV420P16", n, f, (n + (f or 0)) % 2 == 1) for n in range(6) for f in (None, 0, 1)),
        *(("GRAY16", 0, field, fine) for field, fine in ((0, False), (0, True), (1, True))),
        *(("GRAYS", 0, field, fine) for field, fine in ((1, False), (0, True))),
    ],
)
def test_fields_and_chroma_sites_match_reference(fmt, location, field, fine):
    """zimg resizes the rows of a field, and chroma beside the middle, with a shift."""
    clip = core.std.SetFrameProps(make_clip(fmt, size=SMALL), _ChromaLocation=location)
    if field is not None:
        clip = core.std.SetFrameProps(clip, _Field=field)
    planes = ALL if fmt.startswith("YUV") else [0]
    # A ratio whose rows repeat within a workgroup, and one whose do not.
    for ss in (1.5, 1.65):
        assert_matches(clip, fine, planes=planes, ss=ss, **(SOFT if fine else {}))


def test_the_ratios_of_width_and_height_differ():
    """422 / 256 and 238 / 144: a group's lanes are then not those that the rows need."""
    clip = make_clip("GRAY16", size=(256, 144))
    edges = np.zeros((144, 256), np.uint16)
    edges[40:44, 141] = 65535
    args = {"edgemask": still(edges, vs.GRAY16).std.Loop(clip.num_frames), "ss": 1.65}
    assert_matches(clip, True, **args)


def test_the_lower_limit_wins():
    """Enlarged, it can end up above the other. Here it does beside three samples."""
    clip = core.std.SetFrameProps(
        core.std.CropAbs(make_clip("GRAY16"), 359, 186, 220, 32), _Field=0
    )
    assert_matches(clip, False, 0, ss=2)


@pytest.mark.parametrize("height", [79, 80])
def test_nothing_unwritten_is_read(height):
    """White 16-bit frames of twice the width leave buffers that are full of NaNs."""
    clip = make_clip("GRAYS", size=(200, height))
    white = core.std.BlankClip(None, 400, height, vs.GRAY16, length=4, color=65535)
    for name in ("DehaloAlpha", "FineDehalo"):
        for n in range(4):
            pixels(core.vsfeel.DehaloAlpha(white), n)
        assert np.isfinite(pixels(getattr(core.vsfeel, name)(clip), 3)[0]).all()


@pytest.mark.parametrize("seed", range(16))
def test_random_calls_match_reference(seed):
    rng = np.random.default_rng(seed)
    fmt = str(rng.choice(["GRAY16", "GRAYS", "YUV420P16", "YUV411P16", "YUV444PS"]))
    width, height = (int(v) * 4 for v in rng.integers(9, (100, 80)))
    clip = core.std.CropAbs(make_clip(fmt), width, height, 40, 20)
    if fmt.startswith("GRAY"):
        clip = core.std.CropAbs(make_clip(fmt), width - seed % 3, height - seed % 5, 40, 20)
    props = {"_ChromaLocation": int(rng.integers(0, 6))}
    if rng.random() < 0.6:
        props["_Field"] = int(rng.integers(0, 2))
    args = {"ss": round(rng.uniform(1.02, 4), 2), "blur": round(rng.uniform(0.3, 4), 2)}
    fine = bool(rng.random() < 0.6)
    if fine:
        args |= {"rx": int(rng.integers(1, 7)), "ry": int(rng.integers(0, 7))}
        args |= zip(("thmi", "thma"), map(int, np.sort(rng.choice(60, 2, False))), strict=True)
        args |= zip(("thlimi", "thlima"), map(int, np.sort(rng.choice(60, 2, False))), strict=True)
    planes = ALL if fmt.startswith("YUV") else [0]
    clip = core.std.SetFrameProps(clip, **props)
    ours, theirs = ("FineDehalo", fine_dehalo) if fine else ("DehaloAlpha", dehalo_alpha)
    got = pixels(getattr(core.vsfeel, ours)(clip, planes=planes, **args), 3)
    for a, b in zip(got, pixels(theirs(clip, planes=planes, **args), 3), strict=True):
        assert_close(a, b, clip.format.sample_type is vs.FLOAT)


@pytest.mark.parametrize("fmt", ["RGB48", "RGBS"])
@pytest.mark.parametrize("planes", [[0], ALL])
def test_rgb_matches_reference(fmt, planes):
    assert_matches(make_clip(fmt, size=SMALL), False, planes=planes)


@pytest.mark.parametrize("fine", [False, True], ids=["alpha", "fine"])
@pytest.mark.parametrize(
    "fmt,location,planes",
    [("YUV420P16", 0, ALL), ("YUV420P16", 1, [1, 2]), ("YUV422P16", 0, [1]), ("YUV444PS", 0, ALL)],
)
def test_planes_match_reference(fmt, location, planes, fine):
    clip = make_clip(fmt, size=SMALL)
    clip = core.std.SetFrameProps(clip, _ChromaLocation=location)
    assert_matches(clip, fine, planes=planes, **(SOFT if fine else {}))


def test_a_value_per_plane():
    values = {"blur": [1, 2, 3], "lowsens": [20, 60], "darkstr": [0, 0.5, 1], "brightstr": [1, 0.6]}
    assert_matches(make_clip("YUV444P16", size=SMALL), False, planes=ALL, **values)
    values |= {**SOFT, "exclude": [1, 0]}
    assert_matches(make_clip("YUV444P16", size=SMALL), True, planes=ALL, **values)


@pytest.mark.parametrize(
    "fmt,kwargs",
    [
        ("GRAY16", {"pre_ss": 2}),
        ("GRAY16", {"pre_ss": 4}),
        ("GRAY16", {"pre_ss": 2, "ss": 1}),
        ("GRAYS", {"pre_ss": 2, "ss": 1.25, "rx": 1}),
        ("YUV420P16", {"pre_ss": 2, "planes": ALL, **SOFT}),
        ("YUV422P16", {"pre_ss": 2, "planes": [1, 2], **SOFT}),
        ("YUV444P16", {"pre_ss": 4, "planes": [1], **SOFT}),
    ],
    ids=str,
)
def test_pre_ss_matches_reference(our_nnedi3, fmt, kwargs):
    clip = core.std.SetFrameProps(make_clip(fmt, size=SMALL), _ChromaLocation=2)
    assert_matches(clip, True, **kwargs)


@pytest.mark.parametrize("planes", [[0], ALL, [1]])
def test_pre_ss_keeps_the_source_samples(planes):
    clip = make_clip("YUV420P16", size=SMALL)
    for pre_ss in (2, 4):
        out = core.vsfeel.FineDehalo(clip, pre_ss=pre_ss, planes=planes, brightstr=0)
        for got, want in zip(pixels(out, 3), pixels(clip, 3), strict=True):
            assert np.array_equal(got, want)


@pytest.mark.parametrize("field", [0, 1])
def test_pre_ss_keeps_the_source_samples_of_fields(field):
    """NNEDI3 may not take the field from the frame then. The reference's does."""
    clip = core.std.SetFrameProps(make_clip("GRAY16", size=SMALL), _Field=field)
    source = pixels(clip, 3)[0]
    for pre_ss in (2, 4):
        mask = pixels(core.vsfeel.FineDehalo(clip, pre_ss=pre_ss, show_mask=1), 3)[0]
        got = pixels(core.vsfeel.FineDehalo(clip, pre_ss=pre_ss), 3)[0]
        assert np.array_equal(got[mask == 0], source[mask == 0])
        assert not np.array_equal(got, source)


def test_mask_matches_reference():
    clip = make_clip("YUV420P16")
    fine_dehalo(clip)
    luma = fine_dehalo.masks.MAIN
    out = core.vsfeel.FineDehalo(clip, show_mask=1)
    assert out.format.id == vs.GRAY16
    assert np.array_equal(pixels(out, 3)[0], pixels(luma, 3)[0])
    fine_dehalo(clip, planes=ALL)
    out = core.vsfeel.FineDehalo(clip, show_mask=1, planes=ALL)
    for got, want in zip(pixels(out, 3), pixels(fine_dehalo.masks.MAIN, 3), strict=True):
        assert np.array_equal(got, want)


def test_clips_as_arguments():
    """The clips that the filters make themselves give the same picture."""
    clip = make_clip("YUV420P16")
    luma = core.std.ShufflePlanes(clip, 0, vs.GRAY)
    alpha, fine = core.vsfeel.DehaloAlpha, core.vsfeel.FineDehalo
    blurred = gauss_blur(luma, 1.4)
    for got, want in (
        (alpha(clip, blurred=blurred), alpha(clip)),
        (fine(clip, edgemask=Robinson3.edgemask(luma)), fine(clip)),
        (fine(clip, dehaloed=alpha(clip)), fine(clip)),
        # Two rounds, which the reference takes as tuples.
        (
            fine(clip, dehaloed=alpha(alpha(clip, blur=1.2, brightstr=0.9), blur=1.8)),
            fine_dehalo(clip, blur=(1.2, 1.8), brightstr=(0.9, 1.0)),
        ),
    ):
        for p, (a, b) in enumerate(zip(pixels(got, 3), pixels(want, 3), strict=True)):
            assert_close(a, b, False, SHARE if p == 0 else 0)


@pytest.mark.parametrize("fmt", [vs.GRAY16, vs.GRAYS])
@pytest.mark.parametrize(
    "dots,kwargs",
    [
        (2e-3, {"rx": 0, "ry": 1}),
        (2e-3, {"rx": 0, "ry": 1, "ss": 1.03, "blur": 0.3}),
        (5e-4, {}),
        (5e-4, {"rx": 1, "ry": 0, "ss": 1}),
        (5e-5, {"rx": 6, "ss": 3.7, "blur": 5}),
    ],
    ids=str,
)
def test_nothing_is_left_out_beside_the_mask(fmt, dots, kwargs):
    """Where the mask is 0 the kernels stop early. Single dots leave most of it at 0."""
    clip = core.resize.Bicubic(make_clip("GRAY16"), 1280, 720, format=fmt)
    rng = np.random.default_rng(3)
    dots = rng.random((clip.num_frames, 720, 1280)) < dots
    peak = 65535 if fmt == vs.GRAY16 else 1

    def fill(n, f):
        f = f.copy()
        np.asarray(f[0])[:] = dots[n] * peak
        return f

    edges = core.std.ModifyFrame(core.std.BlankClip(clip), clip, fill)
    args = {"edgemask": edges, **kwargs}
    mask = core.vsfeel.FineDehalo(clip, show_mask=1, **args)
    alpha = core.vsfeel.DehaloAlpha(clip, **{k: kwargs[k] for k in kwargs if k in ("ss", "blur")})
    want = core.std.MaskedMerge(core.std.GPUUpload(clip), alpha, mask)
    got = core.vsfeel.FineDehalo(clip, **args)
    for n in range(6):
        assert np.array_equal(pixels(got, n)[0], pixels(want, n)[0])
    assert 0 < np.mean(pixels(mask, 0)[0] > 0) < 0.3


@pytest.mark.parametrize("fmt", ["GRAYH", "GRAY8"])
@pytest.mark.parametrize("name", ["DehaloAlpha", "FineDehalo"])
def test_half_floats(name, fmt):
    """Limits and mask are rounded in between. Measured 2.1 steps."""
    half = core.resize.Point(make_clip(fmt), format=vs.GRAYH)
    full = core.resize.Point(half, format=vs.GRAYS)
    (got,), (want,) = (pixels(getattr(core.vsfeel, name)(c), 3) for c in (half, full))
    assert np.abs(got.astype(np.float32) - want).max() <= 3 * F16_STEP


@pytest.mark.parametrize("kwargs", [{}, {"planes": ALL}, {"pre_ss": 2}], ids=str)
def test_stays_on_the_gpu(kwargs):
    clip = make_clip("YUV420P16")
    out, inserted = transfers(lambda: core.vsfeel.FineDehalo(core.std.GPUUpload(clip), **kwargs))
    assert out.gpu_resident and not inserted, inserted
    assert_preserves_frame_props(lambda c: core.vsfeel.FineDehalo(c, **kwargs), clip)


def test_parallel_matches_serial():
    clip = make_clip("GRAY16")
    node = core.vsfeel.FineDehalo(clip)
    parallel = eval_parallel(core.vsfeel.FineDehalo, clip)
    for n in range(clip.num_frames):
        assert np.array_equal(parallel[n], pixels(node, n)[0])


@pytest.mark.parametrize(
    "fmt,size,kwargs,message",
    [
        ("GRAY8", (64, 64), {}, "input bitdepth"),
        ("RGB48", (64, 64), {}, "Gray/YUV\\."),
        ("GRAY16", (64, 7), {}, "at least 8x8"),
        ("GRAY16", (64, 64), {"ss": 0.9}, '"ss" must be'),
        ("GRAY16", (64, 64), {"ss": 4.1}, '"ss" must be'),
        ("GRAY16", (64, 64), {"blur": 0}, '"blur" must be'),
        ("GRAY16", (64, 64), {"blur": 7.1}, 'pass "dehaloed"'),
        ("GRAY16", (64, 64), {"lowsens": -1}, '"lowsens" and "highsens"'),
        ("GRAY16", (64, 64), {"highsens": 101}, '"lowsens" and "highsens"'),
        ("GRAY16", (64, 64), {"darkstr": float("nan")}, "finite"),
        ("GRAY16", (64, 64), {"rx": 7}, '"rx" and "ry"'),
        ("GRAY16", (64, 64), {"thmi": 128}, '"thmi" must be below'),
        ("GRAY16", (64, 64), {"thlima": float("inf")}, "finite"),
        ("GRAY16", (64, 64), {"pre_ss": 3}, '"pre_ss" must be'),
        ("GRAY16", (64, 64), {"pre_ss": 2, "edgemask": "same"}, '"pre_ss" does not go'),
        ("GRAY16", (64, 64), {"edgemask": "short"}, '"edgemask" must have'),
        ("YUV420P16", (64, 64), {"planes": ALL, "dehaloed": "gray"}, '"dehaloed" must have'),
        ("YUV420P16", (64, 64), {"planes": [0, 3]}, "out of range"),
    ],
    ids=str,
)
def test_rejects(fmt, size, kwargs, message):
    clip = core.std.BlankClip(None, *size, getattr(vs, fmt), length=2)
    clips = {"same": lambda: clip, "short": lambda: clip[:1]}
    clips["gray"] = lambda: core.std.ShufflePlanes(clip, 0, vs.GRAY)
    kwargs = {k: clips[v]() if isinstance(v, str) else v for k, v in kwargs.items()}
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.FineDehalo(clip, **kwargs)


def test_rejects_fields():
    clip = core.std.SetFieldBased(make_clip("GRAY16"), 2)
    with pytest.raises(vs.Error, match="interlaced"):
        core.vsfeel.FineDehalo(clip).get_frame(0)
