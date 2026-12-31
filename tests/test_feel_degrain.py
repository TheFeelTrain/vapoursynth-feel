"""Tests for ``vsfeel.feel_degrain`` and ``feel_clamp``, the GPU ``mc_degrain`` and ``mc_clamp``, and
for the prefilter.

The whole chain, prefilter and search included, gives identical integers.

Run from the repository root:  tools/test.sh tests/test_feel_degrain.py -q
"""

# ruff: noqa: E402

from functools import partial

import numpy as np
import pytest
import vapoursynth as vs

from conftest import cpu_node, reference_or_skip, require_optional, transfers
from harness import assert_same, make_clip, pixels

require_optional("vsdenoise")
reference_or_skip("mvu", "Super")

from jetpytools import CustomValueError
from vsdenoise import MVDirection, MVToolsPreset, mc_clamp, mc_degrain
from vsdenoise import prefilter_to_full_range as reference
from vstools import UnsupportedColorFamilyError

from mv_reference import vectors_from_mvu
from vsfeel import feel_clamp, feel_degrain, prefilter_to_full_range

core = vs.core
MAIN = {"tr": 2, "blksize": 64, "refine": 3}
BAD = {"thsad": 16000, "thscd": 16000}  # keeps bad matches, whose search goes further
SEARCHES = ("analyze_args", "recalculate_args")


def blur(clip):
    return core.std.BoxBlur(clip)


def clip_of(fmt, size=None):
    """Eight frames of the test clip, then eight of its negative."""
    clip = make_clip(fmt, size)[:8]
    return core.std.SetFrameProps(core.std.Splice([clip, clip.std.Invert()]), _Range=0)


@pytest.mark.parametrize(
    "fmt,size,kwargs",
    [
        ("YUV420P16", None, {}),
        ("YUV420P16", None, MAIN),
        ("YUV420P16", (322, 182), {**MAIN, "tr": 1, "thsad": 900}),
        ("YUV444P16", (320, 180), {"tr": 3, "thsad": (600, 300), "thsad2": 150}),
        ("YUV420P8", (320, 180), {}),
        ("YUV420P10", (320, 180), {**MAIN, "tr": 1}),
        ("GRAY16", (320, 180), {"refine": 0, "blksize": 32, "limit": 1.5}),
        ("YUV420P16", (320, 180), {"prefilter": blur, "mfilter": blur, "planes": 0}),
        ("YUV420P16", (320, 180), {"thsad_recalc": 50, "thscd": (300, 40.0)}),
        ("YUV420P16", (320, 180), {"preset": MVToolsPreset.HQ_COHERENCE, "thsad": 150}),
        # Refinement with other settings than the search takes the separate filter.
        (
            "YUV420P16",
            (320, 180),
            {"preset": {"analyze_args": {"mvlambda": 100}, "recalculate_args": {"satd": True}}},
        ),
        (
            "YUV420P16",
            (320, 180),
            {**BAD, "thsad_recalc": 0, "preset": {key: {"searchparam": 5} for key in SEARCHES}},
        ),
        (
            "YUV420P16",
            (320, 180),
            {**BAD, "thsad_recalc": 0, "preset": {key: {"search": 3} for key in SEARCHES}},
        ),
        ("YUV420P16", (320, 180), {**BAD, "preset": {"analyze_args": {"search": 1}}}),
        ("YUV420P16", (320, 180), {"overlap_div": 4}),
        ("YUV420P16", (322, 182), {**MAIN, "tr": 1, "overlap_div": 4}),
        ("YUV420P16", (322, 182), {"overlap_div": 0}),
        ("YUV420P16", (320, 180), {"overlap_div": (2, 4), "refine": 0}),
        ("YUV420P16", (320, 180), {"preset": {"super_args": {"sharp": 1}}}),
        # mc_degrain takes the weights from here, but not the levels, and fills in the pad.
        (
            "YUV420P16",
            (320, 180),
            {
                "refine": 0,
                "preset": {
                    "pad": (None, 12),
                    "super_args": {"onelevel": True},
                    "analyze_args": {"levels": 1},
                    "degrain_args": {"weights": [1, 2, 1]},
                },
            },
        ),
    ],
    ids=(
        "default main main-odd tr3-444 8-bit 10-bit gray filters scene coherence recalculate range search-3 search-1 "
        "quarter quarter-main none two-overlaps sharp preset"
    ).split(),
)
def test_matches_reference(fmt, size, kwargs, tmp_path):
    clip = clip_of(fmt, size)
    actual, expected = feel_degrain(clip, **kwargs), mc_degrain(clip, **kwargs)
    assert actual.gpu_resident
    changed = False
    for n in (0, 3, 7, 8, 15):
        a, b = pixels(actual, n), pixels(expected, n)
        assert_same(a, b, tmp_path, f"{kwargs}, frame {n}")
        changed |= not np.array_equal(b[0], pixels(clip, n)[0])
    assert changed, "the reference did nothing"


def test_separate_steps_reach_as_far_as_their_own_super(tmp_path):
    """Blocks of 64 grow this frame further than those of 32 do, and a pan leads past its edge."""
    whole = make_clip("YUV420P16")
    frames = [whole.std.CropAbs(336, 208, 160 - 16 * n, 140 - 16 * n)[n] for n in range(8)]
    clip = core.std.SetFrameProps(core.std.Splice(frames), _Range=0)
    preset = {key: {"searchparam": 3} for key in SEARCHES}
    kwargs = {**BAD, "tr": 2, "blksize": 64, "refine": 1, "thsad_recalc": 0, "preset": preset}
    actual, expected = feel_degrain(clip, **kwargs), mc_degrain(clip, **kwargs)
    for n in range(8):
        assert_same(pixels(actual, n), pixels(expected, n), tmp_path, f"frame {n}")


@pytest.mark.parametrize("kwargs", [{}, MAIN], ids=["default", "main"])
def test_float_is_close(kwargs, tmp_path):
    """The last bit depends on the reference's CPU, and with it a few blocks' vectors."""
    clip = clip_of("YUV420PS")
    actual, expected = feel_degrain(clip, **kwargs), mc_degrain(clip, **kwargs)
    for n in (0, 3, 8):
        for a, b in zip(pixels(actual, n), pixels(expected, n), strict=True):
            diff = np.abs(a - b)
            assert diff.max() < 2e-3 and np.mean(diff > 5e-7) < 0.01


def ramp_of(fmt, full):
    """Every value of an integer in every plane, floats beyond both ends, and a property."""
    clip = core.std.BlankClip(None, 512, 512, getattr(vs, fmt), 1, keep=True)
    bits = clip.format.bits_per_sample

    def fill(n, f):
        f = f.copy()
        for p in range(f.format.num_planes):
            a = np.asarray(f[p])
            i = np.arange(a.size).reshape(a.shape)
            step = max((1 << bits) // a.size, 1)
            a[:] = i / a.size * 1.6 - 0.3 if a.dtype.kind == "f" else i * step % (1 << bits)
        return f

    clip = core.std.ModifyFrame(clip, clip, fill).std.SetFrameProps(MyTag=7)
    return clip if full is None else clip.std.SetFrameProps(_Range=full)


CURVES = ((), (1.0,), (0.0, 0.5), (3.5, 0.2), (18.0,), (1.0, 5), (900, 1e-3))


FORMATS = (
    "GRAY8 YUV420P8 YUV440P8 YUV422P10 YUV420P12 GRAY16 YUV420P16 YUV444P16 GRAY32 "
    "GRAYH YUV420PH GRAYS YUV444PS"
).split()


# Each range for 8 and 16 bits and floats, and one or two for the others.
@pytest.mark.parametrize(
    "fmt,full",
    [
        *((fmt, full) for fmt in ("YUV420P8", "YUV420P16", "YUV444PS") for full in (0, 1, None)),
        *((fmt, (0, 1, None)[i % 3]) for i, fmt in enumerate(FORMATS)),
        *(("YUV422P10", 1), ("GRAY32", 0), ("YUV420PH", 0)),
    ],
)
def test_prefilter_matches_reference(fmt, full, tmp_path):
    clip = ramp_of(fmt, full)
    given = core.std.GPUUpload(clip) if full else clip
    tol = {"H": 1e-3, "S": 5e-7}.get(fmt[-1], 0.0)
    for curve in CURVES:
        actual = prefilter_to_full_range(given, *curve)
        expected = reference(clip, *curve)
        assert actual.gpu_resident
        assert_same(
            pixels(actual, 0), pixels(expected, 0), tmp_path, str(curve), tol, float(tol > 0)
        )
        with cpu_node(actual).get_frame(0) as a, expected.get_frame(0) as b:
            assert dict(a.props) == dict(b.props)


@pytest.mark.parametrize("fmt", ["RGB24", "RGBS", "GRAY16", "GRAY32", "YUV420PS"])
@pytest.mark.parametrize("curve", [(), (18.1,), (-0.1,), (2.0, -1.0), (2.0, 0.0)], ids=str)
def test_prefilter_has_the_errors_of_the_reference(fmt, curve):
    clip = core.std.BlankClip(None, 64, 64, getattr(vs, fmt), 1)
    errors = []
    for function in (prefilter_to_full_range, reference):
        try:
            function(clip, *curve, func="caller")
            errors.append(None)
        except Exception as error:
            errors.append((type(error), str(error)))
    assert errors[0] == errors[1] and (errors[1] is None) == (curve == () and "RGB" not in fmt)


@pytest.mark.parametrize("fmt", ["YUV420P10", "GRAYS"])
def test_prefilter_of_a_changing_size(fmt, tmp_path):
    """As with a 720p and a 1080p clip joined; from the CPU and the GPU."""
    small = ramp_of(fmt, 0)
    clip = core.std.Splice([small, core.std.AddBorders(small, 64, 0, 32, 2)], mismatch=True)
    expected = reference(clip, 3.0)
    assert pixels(expected, 0)[0].shape != pixels(expected, 1)[0].shape
    for given in (clip, core.std.GPUUpload(clip)):
        actual = prefilter_to_full_range(given, 3.0)
        assert actual.gpu_resident
        for n in range(2):
            assert_same(pixels(actual, n), pixels(expected, n), tmp_path, f"frame {n}")
            with cpu_node(actual).get_frame(n) as a, expected.get_frame(n) as b:
                assert dict(a.props) == dict(b.props)


def test_prefilter_of_a_changing_format():
    clips = [core.std.BlankClip(None, 64, 64, fmt, 1) for fmt in (vs.GRAY8, vs.GRAY16)]
    clip = core.std.Splice(clips, mismatch=True)
    for function in (prefilter_to_full_range, reference):
        with pytest.raises(UnsupportedColorFamilyError, match="not UNDEFINED"):
            function(clip)


def test_prefilter_of_a_preset_stays_on_the_gpu(tmp_path):
    """Also with arguments, as QTGMC's preset has it."""
    clip = clip_of("YUV420P16", (320, 180))
    search = partial(reference, slope=1, func="QTGMC")
    kwargs = {"preset": {**MVToolsPreset.HQ_SAD, "search_clip": search}}
    actual, inserted = transfers(lambda: feel_degrain(core.std.GPUUpload(clip), **kwargs))
    assert actual.gpu_resident and not inserted, inserted
    a, b, other = (pixels(x, 3) for x in (actual, mc_degrain(clip, **kwargs), feel_degrain(clip)))
    assert_same(a, b, tmp_path, "slope 1")
    assert not np.array_equal(a[0], other[0]), "the curve did nothing"


@pytest.mark.parametrize("blksize,refine,most", [(8, 1, 0), (16, 2, 1)])
def test_too_many_steps(blksize, refine, most):
    """mc_degrain goes on to 4x4 blocks. The first is what blksize=8 alone asks for."""
    with pytest.raises(CustomValueError, match=f'"refine" must be at most {most}'):
        feel_degrain(make_clip("GRAY16"), blksize=blksize, refine=refine)


def test_reuses_vectors_and_stays_on_the_gpu(tmp_path):
    clip = core.std.GPUUpload(clip_of("YUV420P16", (320, 180)))
    (first, vectors), inserted = transfers(lambda: feel_degrain(clip, export_globals=True, tr=2))
    assert first.gpu_resident and vectors.gpu_resident and not inserted, inserted
    again = feel_degrain(clip, vectors, tr=2)
    assert_same(pixels(again, 3), pixels(first, 3), tmp_path, "the same vectors")
    nearest, expected = feel_degrain(clip, vectors), feel_degrain(clip)
    assert_same(pixels(nearest, 3), pixels(expected, 3), tmp_path, "tr=1 of tr=2's vectors")
    first, vectors = feel_degrain(clip, overlap_div=4, export_globals=True)
    again = feel_degrain(clip, vectors)
    assert_same(pixels(again, 3), pixels(first, 3), tmp_path, "vectors of another overlap")


def smear(clip):
    """Far outside the range of the source at edges, as a much too strong filter is."""
    return core.std.BoxBlur(clip, hradius=4, vradius=4)


@pytest.mark.parametrize(
    "fmt,search,kwargs",
    [
        ("YUV420P16", {}, {}),
        ("YUV420P16", {"tr": 3}, {"clamp": 1.5}),
        ("YUV420P16", {"tr": 3, "blksize": 32}, {"tr": 2, "clamp": (0.3, 4)}),
        ("YUV420P16", {"tr": 2, "overlap_div": 4}, {"tr": 1}),
        ("YUV444P16", {"preset": {"super_args": {"sharp": 1}}}, {"clamp": (2, 0)}),
        ("YUV420P16", {}, {"thsad": 100, "time": 50.0}),
        ("YUV420P16", {}, {"thscd": (100, 20.0)}),
        ("YUV420P16", {}, {"clamp": -3}),
        ("YUV420P8", {"tr": 2}, {"clamp": 1}),
        ("YUV420P10", {}, {"clamp": (0.125, 0.4)}),
        ("GRAY16", {"refine": 0}, {"clamp": 1}),
    ],
    ids=str,
)
def test_clamp_matches_reference(fmt, search, kwargs, tmp_path):
    """With the vectors of the same search, in both plugins. The clip has a cut after frame 7."""
    clip = clip_of(fmt, (320, 180))
    flt, vectors = smear(clip), feel_degrain(clip, export_globals=True, **search)[1]
    actual = feel_clamp(flt, clip, vectors, **kwargs)
    expected = mc_clamp(flt, clip, mc_degrain(clip, export_globals=True, **search)[1], **kwargs)
    assert actual.gpu_resident
    changed = 0.0
    for n in (0, 1, 3, 7, 8, 15):
        a, b = pixels(actual, n), pixels(expected, n)
        assert_same(a, b, tmp_path, f"{kwargs}, frame {n}")
        changed += np.mean(b[0] != pixels(flt, n)[0]) / 6
    assert 0.02 < changed < 1, "the reference did nothing"


@pytest.mark.parametrize("fmt,tol", [("YUV420PS", 1e-6), ("YUV420PH", 2e-3)])
def test_clamp_of_floats_is_close(fmt, tol, tmp_path):
    """With the reference's vectors, because a few of a float search differ. Below 0 the limits
    can cross, which only floats show: vs-jetpack makes it 0 for integers."""
    clip, full = clip_of(fmt, (320, 180)), clip_of("YUV420PS", (320, 180))
    mv = mc_degrain(full, export_globals=True, tr=2)[1]
    pairs = zip(*mv.vectors.get_vectors(MVDirection.BOTH), strict=True)
    vectors = vectors_from_mvu([v for pair in pairs for v in pair])
    for clamp in ((0.5, 2), -3):
        actual = feel_clamp(smear(clip), clip, vectors, clamp=clamp)
        expected = mc_clamp(smear(full), full, mv, clamp=clamp)
        for n in (0, 3, 8):
            a, b = ([p.astype(np.float32) for p in pixels(x, n)] for x in (actual, expected))
            assert_same(a, b, tmp_path, f"{clamp}, frame {n}", tol, 1.0)


def test_clamp_to_one_side(tmp_path):
    """Vectors of one direction, as ``Analyse`` makes them."""
    clip = clip_of("YUV420P16", (320, 180))
    mv = mc_degrain(clip, export_globals=True)[1]
    before = mv.vectors.get_vectors(MVDirection.FORWARD)[1]
    actual = feel_clamp(smear(clip), clip, vectors_from_mvu(before))
    expected = mc_clamp(smear(clip), clip, mv, direction=MVDirection.FORWARD)
    assert_same(pixels(actual, 3), pixels(expected, 3), tmp_path, "the frame before")


def test_clamp_stays_on_the_gpu():
    clip = core.std.GPUUpload(clip_of("YUV420P16", (320, 180)))
    vectors = feel_degrain(clip, export_globals=True)[1]
    actual, inserted = transfers(lambda: feel_clamp(clip, clip, vectors))
    assert actual.gpu_resident and not inserted, inserted


def test_clamp_rejects():
    clip = clip_of("YUV420P16", (320, 180))
    _, vectors = feel_degrain(clip, export_globals=True)
    _, mv = mc_degrain(clip, export_globals=True)
    for args, message in (
        ((clip, clip, mv), "vectors must come from"),
        ((clip, clip, clip), "vectors must come from"),
        ((clip, clip, vectors, 0, 2), "tr must be between 1 and 1"),
        ((clip_of("GRAY16", (320, 180)), clip, vectors), "format"),
    ):
        with pytest.raises(Exception, match=message):
            feel_clamp(*args)
