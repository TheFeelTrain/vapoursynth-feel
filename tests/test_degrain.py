"""``core.vsfeel.Super``, ``Degrain``, ``Compensate``, and the masks against MVUtensils.

They get MVUtensils' own vectors, so a wrong search cannot hide or cause an
error here. Integers must be identical. MVUtensils' floats depend on the CPU: ours are
those of its build without fused multiply-add, the others round some sums once less.

Noise is the hardest clip: its vectors point everywhere, by half pixels and into
the padding, and high thresholds keep all of them.

Run from the repository root:  tools/test.sh tests/test_degrain.py -q
"""

# ruff: noqa: E402

import numpy as np
import pytest
import vapoursynth as vs

from conftest import cpu_node, reference_or_skip, transfers
from harness import assert_same, make_clip, pixels

reference_or_skip("mvu", "Super")

from mv_reference import (
    feel_super_planes,
    mvu_super_planes,
    super_geometry,
    vectors_from_mvu,
)

core = vs.core
FLOAT_TOL = 5e-7
ALL = {"thsad": 16000, "thscd1": 16000}  # keeps every vector of a noise clip


def noise(fmt, size, frames=6):
    blank = core.std.BlankClip(None, *size, getattr(vs, fmt), frames, keep=True)

    def fill(n, f):
        f, rng = f.copy(), np.random.default_rng(n)
        top = 1 << f.format.bits_per_sample
        for p in range(f.format.num_planes):
            a = np.asarray(f[p])
            a[:] = rng.random(a.shape) if a.dtype.kind == "f" else rng.integers(0, top, a.shape)
        return f

    clip = core.std.ModifyFrame(blank, blank, fill)
    core.std.SetVideoCache(clip, mode=1, fixedsize=1, maxsize=frames)
    return clip


def cuts(fmt, size):
    """Two frames, then two of their negative, and so on."""
    clip = make_clip(fmt, size)[:8]
    return core.std.FrameEval(clip, lambda n: clip if n % 4 < 2 else clip.std.Invert())


def pan(fmt, size):
    """The test clip through a window that moves by 10 and 4 pixels per frame."""
    clip = make_clip(fmt)[:5]
    window = [clip.std.CropAbs(*size, left=10 * n, top=4 * n) for n in range(5)]
    return core.std.FrameEval(window[0], lambda n: window[n])


def blocks(blksize):
    w, h = blksize if isinstance(blksize, tuple) else (blksize, blksize)
    return {"blksize": [w, h], "overlap": [w // 2, h // 2]}


@pytest.mark.parametrize(
    "fmt,size,args",
    [
        ("YUV420P16", (330, 190), blocks(64)),
        ("YUV420P16", (200, 120), {**blocks(8), "onelevel": 1}),
        ("YUV420P16", (200, 120), {**blocks(8), "pad": [10, 32]}),
        ("YUV422P16", (202, 117), {"blksize": [16, 8], "overlap": [4, 0]}),
        ("YUV444P16", (201, 121), {**blocks(8), "pad": [7, 3]}),  # rows start in mid-word
        ("GRAY16", (201, 117), blocks(16)),
        ("GRAY16", (1, 1), blocks(8)),
        ("YUV420PS", (202, 122), {**blocks(16), "pad": 4}),
        ("YUV420P8", (330, 190), blocks(16)),
        ("YUV444P8", (201, 121), {**blocks(8), "pad": [7, 3]}),
        ("YUV422P10", (202, 117), blocks(8)),
        ("YUV420P16", (202, 122), {**blocks(8), "pel": 1, "pad": 2}),
        ("YUV420P16", (202, 122), {**blocks(8), "rfilter": 0}),
        ("YUV444P8", (201, 121), {**blocks(8), "rfilter": 2, "pad": 1}),
        ("YUV420PS", (202, 122), {**blocks(8), "rfilter": 0}),
        ("YUV420PS", (202, 122), {**blocks(8), "rfilter": 2, "pad": 2}),
        ("YUV420P16", (202, 122), {**blocks(8), "sharp": 0}),
        ("YUV444P8", (201, 121), {**blocks(8), "sharp": 1, "pad": 1}),
        ("YUV420PS", (202, 122), {**blocks(8), "sharp": 0}),
        ("YUV420PS", (202, 122), {**blocks(8), "sharp": 1}),
    ],
    ids=str,
)
def test_super_matches_reference(fmt, size, args):
    """Every plane of every level, padding included."""
    clip = noise(fmt, size, 2)
    want, got = core.mvu.Super(clip, **args), cpu_node(core.vsfeel.Super(clip, **args))
    want, got = want.get_frame(1), got.get_frame(1)
    assert super_geometry(got) == {**super_geometry(want), "Sharp": args.get("sharp", 2)}
    expected = mvu_super_planes(want)
    for level, planes in enumerate(feel_super_planes(got, expected)):
        for p, (a, b) in enumerate(zip(planes, expected[level], strict=True)):
            worst = np.abs(a.astype(np.float64) - b).max()
            assert worst <= (FLOAT_TOL if fmt.endswith("S") else 0), f"level {level}, plane {p}"


def search(clip, tr, blksize, delta=1, **args):
    grid = blocks(blksize)
    grid["overlap"] = args.pop("overlap", grid["overlap"])
    sup = core.mvu.Super(clip, **grid, **args)
    return sup, core.mvu.AnalyseMany(sup, radius=tr, delta=delta, mvlambda=100, **grid)


def compare(clip, tr, blksize, tmp_path, general=False, **args):
    made = {key: args.pop(key) for key in ("overlap", "pel", "pad", "sharp") if key in args}
    sup, vectors = search(clip, tr, blksize, **made)
    actual = core.vsfeel.Degrain(
        clip,
        vectors_from_mvu(vectors),
        super=core.vsfeel.Super(clip, **blocks(blksize) | made, onelevel=1) if general else None,
        **args,
    )
    expected = core.mvu.Degrain(clip, sup, vectors, **args)
    tol = FLOAT_TOL if clip.format.sample_type is vs.FLOAT else 0.0
    changed = False
    for n in range(clip.num_frames):  # the first and last ones have fewer references
        a, b = pixels(actual, n), pixels(expected, n)
        assert_same(a, b, tmp_path, f"frame {n}", tol, float(tol > 0))
        changed |= any(not np.array_equal(x, y) for x, y in zip(b, pixels(clip, n), strict=True))
    assert changed, "the reference did nothing"


@pytest.mark.parametrize(
    "fmt,size,tr,blksize,args",
    [
        ("YUV420P16", (200, 120), 2, 8, ALL),
        ("YUV420P16", (330, 190), 1, 16, ALL),
        ("YUV420P16", (330, 190), 2, 64, ALL),
        ("YUV420P16", (200, 120), 3, 8, {**ALL, "thsad2": 9000}),
        ("YUV420P16", (200, 120), 1, 8, {**ALL, "limit": [300.0, 999.4]}),
        ("YUV420P16", (200, 120), 2, 8, {**ALL, "thsad": [16000, 9000]}),
        ("YUV420P16", (200, 120), 1, 8, {**ALL, "planes": [2]}),
        ("YUV420P16", (200, 120), 1, 8, {**ALL, "weights": [1, 2, 1]}),
        ("YUV420P16", (200, 120), 2, 8, {**ALL, "weights": [98, 0, 49, 1677721, 3]}),
        ("YUV422P16", (202, 117), 1, 8, ALL),
        ("YUV440P16", (201, 118), 1, (16, 8), ALL),
        ("YUV444P16", (133, 101), 1, 8, ALL),
        ("GRAY16", (201, 117), 1, 32, ALL),
        ("GRAY16", (30, 10), 1, 16, ALL),  # a single row of blocks
        ("GRAY16", (6, 34), 1, 8, ALL),  # and a single column
        ("YUV420PS", (200, 120), 2, 8, ALL),
        ("YUV420PS", (202, 122), 1, 16, {**ALL, "limit": [0.01, 0.02]}),
        ("YUV420P16", (394, 262), 2, 128, ALL),
        ("YUV444P16", (260, 134), 1, (128, 64), {**ALL, "limit": 300.0}),
        ("YUV420PS", (394, 262), 1, 128, ALL),
        ("YUV420P16", (202, 122), 2, (16, 8), ALL),
        ("YUV420PS", (202, 122), 1, (32, 16), ALL),
        ("YUV420P16", (330, 190), 1, (64, 32), ALL),
        ("YUV420P8", (330, 190), 2, 16, ALL),
        ("YUV420P8", (201 * 2, 117 * 2), 1, 8, {**ALL, "limit": [3.0, 5.4]}),
        ("YUV444P8", (133, 101), 1, 8, ALL),
        ("YUV422P10", (202, 117), 1, 16, {**ALL, "limit": 20.0}),
        ("YUV420P16", (202, 122), 2, 8, {**ALL, "pel": 1, "pad": 2}),
        ("YUV444P8", (133, 101), 1, 16, {**ALL, "pel": 1}),
        ("YUV420PS", (202, 122), 1, 8, {**ALL, "pel": 1}),
    ],
    ids=str,
)
def test_degrain_matches_reference(fmt, size, tr, blksize, args, tmp_path):
    compare(noise(fmt, size), tr, blksize, tmp_path, **args)


@pytest.mark.parametrize(
    "fmt,size,tr,blksize,args",
    [
        ("YUV420P16", (202, 122), 1, 16, {**ALL, "overlap": 4}),
        ("YUV420P16", (202, 122), 2, 8, {**ALL, "overlap": 2}),  # 3 samples apart in chroma
        ("YUV420P16", (202, 122), 1, 16, {**ALL, "overlap": 0}),
        ("GRAY16", (201, 117), 1, (32, 16), {**ALL, "overlap": [5, 0]}),
        ("GRAY16", (30, 10), 1, 16, {**ALL, "overlap": 3}),
        ("GRAY16", (6, 34), 1, 8, {**ALL, "overlap": 3}),
        ("YUV420P16", (202, 122), 1, 8, {**ALL, "pad": 2, "limit": [300.0, 99.4]}),
        ("YUV444P16", (101, 61), 1, 4, ALL),
        ("YUV420P16", (202, 122), 2, (8, 4), ALL),
        ("YUV420PS", (202, 122), 1, (8, 4), {**ALL, "overlap": [2, 0]}),
        ("YUV420P16", (202, 122), 1, (16, 8), {**ALL, "overlap": [4, 2]}),
        ("YUV420P16", (394, 262), 1, 128, {**ALL, "overlap": 32}),
        ("YUV420P16", (202, 122), 2, 16, {**ALL, "sharp": 0}),
        ("YUV420P16", (202, 122), 1, 8, {**ALL, "sharp": 1, "planes": [2]}),
        ("YUV420P16", (202, 122), 1, 8, {**ALL, "pel": 1, "overlap": 2}),
        ("YUV420P8", (202, 122), 2, 16, {**ALL, "overlap": 4, "limit": 9.0}),
        ("YUV422P10", (202, 117), 1, 8, {**ALL, "sharp": 1, "thsad": [16000, 9000]}),
        ("YUV420PS", (202, 122), 2, 16, {**ALL, "overlap": 4}),
        ("YUV420PS", (202, 122), 1, 8, {**ALL, "sharp": 1, "limit": 0.02}),
    ],
    ids=str,
)
def test_general_kernel_matches_reference(fmt, size, tr, blksize, args, tmp_path):
    """What takes the references from a super clip."""
    compare(noise(fmt, size), tr, blksize, tmp_path, general=True, **args)


@pytest.mark.parametrize("fmt", ["YUV420P8", "YUV420PS"])
def test_a_super_changes_nothing(fmt, tmp_path):
    """Which kernel runs depends on the options alone."""
    clip = noise(fmt, (202, 122))
    vectors = vectors_from_mvu(search(clip, 2, 8)[1])
    sup = core.vsfeel.Super(clip, **blocks(8))
    a, b = (core.vsfeel.Degrain(clip, vectors, super=s, **ALL) for s in (None, sup))
    assert_same(pixels(a, 2), pixels(b, 2), tmp_path, "with and without a super")


@pytest.mark.parametrize("args", [{}, {"thscd1": 100, "thscd2": 20.0, "thsad": 900}], ids=str)
def test_scene_changes(args, tmp_path):
    """References behind a cut are left out, and which ones depends on both thresholds."""
    compare(cuts("YUV420P16", (320, 180)), 2, 8, tmp_path, **args)


def compare_compensate(clip, tr, blksize, tmp_path, given=None, **args):
    """MVUtensils makes a clip per direction, vsfeel a group of frames in the order of time."""
    made = {key: args.pop(key) for key in ("overlap", "pel", "pad", "sharp") if key in args}
    given = given or clip
    sup, vectors = search(clip, tr, blksize, **made)
    in_time = sorted(vectors, key=lambda v: v.get_frame(0).props["MVUtensilsAnalysisDeltaFrame"])
    sides = [core.mvu.Compensate(given, sup, v, **args) for v in in_time]
    expected = core.std.Interleave([*sides[:tr], given, *sides[tr:]])
    actual = core.vsfeel.Compensate(
        given,
        core.vsfeel.Super(clip, **blocks(blksize) | made, onelevel=1),
        vectors_from_mvu(vectors),
        **args,
    )
    assert (actual.num_frames, actual.fps) == (expected.num_frames, expected.fps)
    tol = FLOAT_TOL if clip.format.sample_type is vs.FLOAT else 0.0
    moved = 0
    for n in range(actual.num_frames):
        a, b = pixels(actual, n), pixels(expected, n)
        assert_same(a, b, tmp_path, f"frame {n}", tol, float(tol > 0))
        own = pixels(given, n // (2 * tr + 1))
        moved += any(not np.array_equal(x, y) for x, y in zip(b, own, strict=True))
    with cpu_node(actual).get_frame(1) as a, expected.get_frame(1) as b:
        assert dict(a.props) == dict(b.props)
    return moved


@pytest.mark.parametrize(
    "fmt,size,tr,blksize,args",
    [
        ("YUV420P16", (202, 122), 2, 8, ALL),
        ("YUV420P16", (202, 122), 1, 16, {**ALL, "time": 50.0}),
        ("YUV444P16", (201, 121), 1, 8, {**ALL, "time": 33.3, "pel": 1}),
        ("YUV420P16", (202, 122), 1, 16, {**ALL, "thsad": 4900}),
        ("YUV420P16", (202, 122), 1, 16, {**ALL, "overlap": 0}),
        ("YUV420P16", (202, 122), 1, (16, 8), {**ALL, "overlap": [4, 0]}),
        ("YUV422P16", (202, 117), 1, 8, {**ALL, "sharp": 1, "pad": 2}),
        ("YUV440P16", (201, 118), 1, (16, 8), {**ALL, "sharp": 0}),
        ("YUV420P16", (394, 262), 1, 128, {**ALL, "overlap": 32}),
        ("YUV444P16", (101, 61), 1, 4, ALL),
        ("GRAY16", (30, 10), 1, 16, {**ALL, "overlap": 3}),
        ("GRAY16", (6, 34), 1, 8, ALL),
        ("YUV420P8", (330, 190), 1, 64, ALL),
        ("YUV444P8", (133, 101), 1, 8, {**ALL, "overlap": 0, "time": 0.0}),
        ("YUV422P10", (202, 117), 1, 32, {**ALL, "thsad": 1 << 40}),
        ("YUV420PS", (202, 122), 1, 8, {**ALL, "time": 80.0}),
        ("YUV420PS", (202, 122), 1, 16, {**ALL, "overlap": 0}),
    ],
    ids=str,
)
def test_compensate_matches_reference(fmt, size, tr, blksize, args, tmp_path):
    # The first and the last frames miss some references and stay as they are.
    frames = 6 * 2 * tr - tr * (tr + 1)
    assert compare_compensate(noise(fmt, size), tr, blksize, tmp_path, **args) == frames


@pytest.mark.parametrize("args", [{}, {"thscd1": 100, "thscd2": 20.0, "thsad": 90}], ids=str)
def test_compensate_scene_changes(args, tmp_path):
    """A frame behind a cut is the clip's own, a block with a high SAD the super clip's."""
    clip = cuts("YUV420P16", (320, 180))
    moved = compare_compensate(clip, 1, 8, tmp_path, given=core.std.BoxBlur(clip), **args)
    assert 0 < moved < 14


@pytest.mark.parametrize("tr,delta", [(1, 1), (2, 1), (2, 2)])
def test_compensate_separate_clips(tr, delta, tmp_path):
    """With ``interleave=0`` MVUtensils' clips, in the order of its vectors, properties and all."""
    clip = noise("YUV420P16", (202, 122), 7).std.AssumeFPS(fpsnum=24000, fpsden=1001)
    clip = clip.std.SetFrameProps(_DurationNum=2002, _DurationDen=48000)
    sup, vectors = search(clip, tr, 16, delta=delta)
    expected = [core.mvu.Compensate(clip, sup, v, **ALL) for v in vectors]
    actual = core.vsfeel.Compensate(
        clip,
        core.vsfeel.Super(clip, **blocks(16)),
        vectors_from_mvu(vectors),
        interleave=0,
        **ALL,
    )
    assert len(actual) == len(expected) == 2 * tr
    for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
        assert (x.num_frames, x.fps) == (y.num_frames, y.fps) == (clip.num_frames, clip.fps)
        away = delta * (i // 2 + 1) * (1 - 2 * (i % 2))
        for n in range(clip.num_frames):
            assert_same(pixels(x, n), pixels(y, n), tmp_path, f"clip {i}, frame {n}")
            moved = not np.array_equal(pixels(x, n)[0], pixels(clip, n)[0])
            assert moved == (0 <= n + away < clip.num_frames)
            with cpu_node(x).get_frame(n) as a, y.get_frame(n) as b:
                assert dict(a.props) == dict(b.props)


def test_compensate_one_direction(tmp_path):
    """Vectors of one direction, from vsfeel's own search, give one clip either way."""
    clip = core.std.GPUUpload(make_clip("YUV420P16", (320, 180))[:6])
    sup = core.vsfeel.Super(clip, **blocks(16))
    vectors = core.vsfeel.AnalyseMany(sup, radius=2)
    (group, *apart), inserted = transfers(
        lambda: [
            core.vsfeel.Compensate(clip, sup, vectors),
            *core.vsfeel.Compensate(clip, sup, vectors, interleave=0),
        ]
    )
    assert all(x.gpu_resident for x in (group, *apart)) and not inserted, inserted
    for delta, side in zip((1, -1, 2, -2), apart, strict=True):
        one = core.vsfeel.Analyse(sup, delta=delta)
        ones = [core.vsfeel.Compensate(clip, sup, one, interleave=x) for x in (0, 1)]
        assert all((x.num_frames, x.fps) == (clip.num_frames, clip.fps) for x in ones)
        for n in range(clip.num_frames):
            for x in (ones[1], side, core.std.SelectEvery(group, 5, 2 + delta)):
                assert_same(pixels(ones[0], n), pixels(x, n), tmp_path, f"{delta}, frame {n}")


def test_compensate_half_is_rounded_float(tmp_path):
    """Blocks that do not overlap are plain copies."""
    half = make_clip("YUV420PH", (320, 180))[:3]
    full = core.resize.Point(half, format=vs.YUV420PS)
    vectors = vectors_from_mvu(search(full, 1, 8, overlap=0)[1])
    grid = {"blksize": 8, "overlap": 0}
    actual, expected = (
        pixels(core.vsfeel.Compensate(c, core.vsfeel.Super(c, **grid), vectors), 5)
        for c in (half, full)
    )
    assert_same(actual, [p.astype(np.float16) for p in expected], tmp_path, "f16")


MASKS = ("SADMask", "VectorLengthMask", "OcclusionMask")
KEEP = {"thscd1": 16320, "thscd2": 100.0}


@pytest.mark.parametrize(
    "make,fmt,size,blksize,grid,args",
    [
        (pan, "YUV420P16", (330, 190), 16, {}, KEEP),
        (
            pan,
            "YUV420P8",
            (320, 180),
            8,
            {},
            {**KEEP, "gamma": 1.4, "time": 70.0, "ml": 30.0},
        ),
        (pan, "GRAY8", (201, 117), 32, {"overlap": 0}, {**KEEP, "gamma": 0.6, "ml": 9.0}),
        (
            pan,
            "YUV420P10",
            (330, 190),
            16,
            {"overlap": 4},
            {**KEEP, "gamma": 2.3, "time": 33.0},
        ),
        (noise, "GRAY16", (200, 120), 8, {}, {**KEEP, "gamma": 0.7, "time": 0.0, "ml": 300.0}),
        (noise, "GRAY16", (200, 120), 8, {"pel": 1}, {**KEEP, "gamma": 0.0}),
        (pan, "YUV420PS", (322, 182), 16, {}, KEEP),
        (pan, "YUV420PS", (322, 182), 16, {}, {**KEEP, "gamma": 1.7, "ml": 25.0}),
        # Two of three frames next to a cut.
        (cuts, "YUV420P8", (320, 180), 16, {}, {"scval": 99.6, "ml": 20.0}),
        (cuts, "YUV420PS", (320, 180), 16, {}, {"scval": 0.25, "thscd1": 300, "thscd2": 40.0}),
    ],
    ids=lambda x: getattr(x, "__name__", str(x)),
)
def test_masks_match_reference(make, fmt, size, blksize, grid, args, tmp_path):
    """Every direction of AnalyseMany is a clip of its own."""
    clip = make(fmt, size)[:5]
    _, vectors = search(clip, 2, blksize, **grid)
    tol = FLOAT_TOL if fmt.endswith("S") else 0.0
    for name in MASKS:
        actual = getattr(core.vsfeel, name)(vectors_from_mvu(vectors), **args)
        values = set()
        for i, (mask, one) in enumerate(zip(actual, vectors, strict=True)):
            expected = getattr(core.mvu, name)(one, **args)
            assert mask.format.id == expected.format.id
            for n in range(clip.num_frames):
                a, b = pixels(mask, n), pixels(expected, n)
                assert_same(a, b, tmp_path, f"{name} {i}, frame {n}", tol, float(tol > 0))
                values.update(np.unique(b[0])[:20])
            assert dict(cpu_node(mask).get_frame(2).props) == dict(expected.get_frame(2).props)
        assert len(values) > 9 or args.get("gamma") == 0.0, "the reference did nothing"


def test_masks_of_half_are_rounded_float():
    """Within half a step: a driver may round the last sum to a half at once."""
    vectors = vectors_from_mvu(search(pan("YUV420PS", (320, 180)), 1, 16)[1])
    made = list(vectors.get_frame(1).props["FeelVectors"])
    made[20] = 16  # as of a half clip
    halves = vectors.std.SetFrameProps(FeelVectors=made)
    for name in MASKS:
        half, single = (getattr(core.vsfeel, name)(v, **KEEP)[1] for v in (halves, vectors))
        assert half.format.id == vs.GRAYH
        a, b = pixels(half, 1)[0], pixels(single, 1)[0]
        assert np.all(np.abs(a - b) <= np.spacing(a) / 2 + 1e-9), name


@pytest.mark.parametrize("args", [{}, {"thscd1": 100, "thscd2": 10.0}], ids=str)
def test_scene_detection_matches_reference(args):
    """From AnalyseMany the nearest frame to either side counts, from Analyse the only one."""
    clip = cuts("YUV420P16", (320, 180))
    _, (following, previous, _, far) = search(clip, 2, 16)
    expected = clip
    for one in (following, previous):
        expected = core.mvu.SCDetection(expected, one, **args)
    many = vectors_from_mvu([far, previous, following])

    def found(node):
        props = [f.props for f in cpu_node(node).frames()]
        return [(p.get("_SceneChangePrev"), p.get("_SceneChangeNext")) for p in props]

    for given in (clip, core.std.GPUUpload(clip)):
        actual = core.vsfeel.SCDetection(given, many, **args)
        assert actual.gpu_resident == given.gpu_resident
        assert found(actual) == found(expected)
    assert len(set(found(expected))) > 1
    one = core.vsfeel.SCDetection(clip, vectors_from_mvu([far]), **args)
    assert found(one) == found(core.mvu.SCDetection(clip, far, **args))


@pytest.mark.parametrize(
    "args,message",
    [
        ({"ml": 0.0}, "ml"),
        ({"gamma": -1.0}, "gamma"),
        ({"time": 101.0}, "time"),
        ({"scval": 256.0}, "between 0 and 255"),
        ({"thscd2": 101.0}, "thscd2"),
    ],
    ids=str,
)
def test_masks_reject(args, message):
    clip = core.std.BlankClip(format=vs.GRAY8, width=64, height=64, length=2)
    vectors = core.vsfeel.Analyse(core.vsfeel.Super(clip, **blocks(8)))
    with pytest.raises(vs.Error, match=f"SADMask: .*{message}"):
        core.vsfeel.SADMask(vectors, **args)
    with pytest.raises(vs.Error, match="SADMask: .*must come from"):
        core.vsfeel.SADMask(clip)
    with pytest.raises(vs.Error, match="SADMask: .*is not a clip that"):
        core.vsfeel.SADMask(core.std.CropAbs(vectors, 16, 2))
    with pytest.raises(vs.Error, match="SCDetection: .*as many frames"):
        core.vsfeel.SCDetection(clip, vectors[0])


def test_radius_takes_the_nearest_vectors(tmp_path):
    clip = noise("GRAY16", (200, 120))
    sup, vectors = search(clip, 3, 8)
    actual = core.vsfeel.Degrain(clip, vectors_from_mvu(vectors), radius=1, **ALL)
    expected = core.mvu.Degrain(clip, sup, vectors[:2], **ALL)
    assert_same(pixels(actual, 3), pixels(expected, 3), tmp_path, "radius=1 of 3")


def test_center(tmp_path):
    """The clip that is averaged can differ from the one its references come from."""
    clip = make_clip("YUV420P16", (320, 180))[:4]
    center = core.std.BoxBlur(clip)
    sup, vectors = search(clip, 1, 8)
    args = {"thsad": 900, "limit": 200.0}
    actual = core.vsfeel.Degrain(clip, vectors_from_mvu(vectors), center=center, **args)
    expected = core.mvu.Degrain(
        clip, sup, vectors, centersuper=core.mvu.Super(center, **blocks(8)), **args
    )
    assert_same(pixels(actual, 1), pixels(expected, 1), tmp_path, "center")


def test_half_is_rounded_float(tmp_path):
    """MVUtensils has no f16: the output is the f32 output, rounded once."""
    half = make_clip("YUV420PH", (320, 180))[:3]
    full = core.resize.Point(half, format=vs.YUV420PS)
    for made in ({}, {"overlap": 2}):  # the second one takes the general kernel
        vectors = vectors_from_mvu(search(full, 1, 8, **made)[1])
        # The samples in between are stored in the clip's format, so both read the half ones.
        sup = core.vsfeel.Super(half, **blocks(8) | made)
        actual, expected = (
            pixels(core.vsfeel.Degrain(c, vectors, super=sup.resize.Point(format=f)), 1)
            for c, f in ((half, vs.GRAYH), (full, vs.GRAYS))
        )
        assert_same(actual, [p.astype(np.float16) for p in expected], tmp_path, "f16")


def test_simultaneous_requests_on_the_gpu(tmp_path):
    clip = core.std.GPUUpload(core.std.SetFrameProps(make_clip("YUV420P16", (320, 180)), MyTag=7))
    vectors = vectors_from_mvu(search(cpu_node(clip), 2, 8)[1])
    core.std.SetVideoCache(vectors, mode=1, fixedsize=1, maxsize=clip.num_frames)
    out, inserted = transfers(lambda: core.vsfeel.Degrain(clip, vectors))
    assert out.gpu_resident and not inserted, inserted
    serial = [pixels(core.vsfeel.Degrain(clip, vectors), n) for n in range(clip.num_frames)]
    node = cpu_node(out)
    for n, future in enumerate([node.get_frame_async(n) for n in range(clip.num_frames)]):
        with future.result(timeout=120) as f:
            assert f.props["MyTag"] == 7
            assert_same([np.asarray(p).copy() for p in f], serial[n], tmp_path, f"frame {n}")

    # The clips of a mask share a pool.
    masks, inserted = transfers(lambda: core.vsfeel.OcclusionMask(vectors, **KEEP))
    assert masks[0].gpu_resident and not inserted, inserted
    down = [(i, n, cpu_node(mask)) for i, mask in enumerate(masks) for n in range(clip.num_frames)]
    serial = [pixels(mask, n) for _, n, mask in down]
    for (i, n, _), future, same in zip(
        down, [m.get_frame_async(n) for _, n, m in down], serial, strict=True
    ):
        with future.result(timeout=120) as f:
            assert_same([np.asarray(f[0]).copy()], same, tmp_path, f"mask {i}, frame {n}")


@pytest.mark.parametrize(
    "fmt,args,message",
    [
        ("GRAY32", {}, "8 to 16-bit"),
        ("RGB48", {}, "8 to 16-bit"),
        ("GRAY16", {"pel": 4}, "pel"),
        ("GRAY16", {"sharp": 3}, "sharp"),
        ("GRAY16", {"rfilter": 3}, "rfilter"),
        ("GRAY16", {"blksize": 12}, "power of two"),
        ("GRAY16", {"overlap": 6}, "overlap"),
        ("YUV420P16", {"pad": 5}, "pad"),
    ],
)
def test_super_rejects(fmt, args, message):
    clip = core.std.BlankClip(format=getattr(vs, fmt), width=64, height=64, length=1)
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.Super(clip, **{"blksize": 8, "overlap": 4, **args})


@pytest.mark.parametrize(
    "grid,args,message",
    [
        ({}, {"radius": 2}, "radius"),
        ({}, {"thsad": -1}, "thsad"),
        ({}, {"thsad2": 1 << 30}, "thsad"),
        ({}, {"thsad": [1, 2, 3]}, "one value"),
        ({}, {"limit": 0.0}, "limit"),
        ({}, {"weights": [1, 1]}, "3 values"),
        ({}, {"weights": [1, 1, -1]}, "weights"),
        ({}, {"thscd1": 16321}, "thscd1"),
        ({}, {"thscd2": 101.0}, "thscd2"),
        ({"overlap": 2}, {}, r"blksize=\[8, 8\], overlap=\[2, 2\]"),
        ({"blksize": 4, "overlap": 2}, {}, "need super="),
        ({"pad": 8}, {}, r"pad=\[8, 8\], pel=2, sharp=2, onelevel=1"),
        ({"pel": 4}, {}, "pel"),
    ],
    ids=str,
)
def test_degrain_rejects(grid, args, message):
    clip = core.std.BlankClip(format=vs.YUV420P16, width=64, height=64, length=2)
    grid = {"blksize": 8, "overlap": 4, **grid}
    sup = core.mvu.Super(clip, **grid)
    grid = {key: grid[key] for key in ("blksize", "overlap")}
    vectors = vectors_from_mvu(core.mvu.AnalyseMany(sup, **grid))
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.Degrain(clip, vectors, **args)


@pytest.mark.parametrize(
    "grid,args,message",
    [
        ({}, {"time": 101.0}, "time"),
        ({}, {"thscd2": -1.0}, "thscd2"),
        ({"pad": 32}, {}, '"super" must be made with'),
    ],
    ids=str,
)
def test_compensate_rejects(grid, args, message):
    clip = core.std.BlankClip(format=vs.YUV420P16, width=64, height=64, length=2)
    vectors = core.vsfeel.AnalyseMany(core.vsfeel.Super(clip, **blocks(8)))
    with pytest.raises(vs.Error, match=f"Compensate: .*{message}"):
        core.vsfeel.Compensate(clip, core.vsfeel.Super(clip, **blocks(8) | grid), vectors, **args)


def test_compensate_rejects_too_many_frames():
    clip = core.std.BlankClip(format=vs.GRAY16, width=64, height=64, length=(1 << 30) + 1)
    sup = core.vsfeel.Super(clip, **blocks(8))
    with pytest.raises(vs.Error, match="too long: with these vectors 3 frames"):
        core.vsfeel.Compensate(clip, sup, core.vsfeel.AnalyseMany(sup))


def test_degrain_rejects_other_clips():
    clip = core.std.BlankClip(format=vs.GRAY16, width=64, height=64, length=2)
    vectors = vectors_from_mvu(search(clip, 1, 8)[1])
    with pytest.raises(vs.Error, match="another size"):
        core.vsfeel.Degrain(core.std.CropAbs(clip, 32, 64), vectors)
    with pytest.raises(vs.Error, match="AnalyseMany"):
        core.vsfeel.Degrain(clip, clip)
    spliced = core.std.Splice([vectors, core.std.BlankClip(vectors, 640)], mismatch=True)
    with pytest.raises(vs.Error, match="constant"):
        core.vsfeel.Degrain(clip, spliced)
    with pytest.raises(vs.Error, match="center"):
        core.vsfeel.Degrain(clip, vectors, center=clip[0])
