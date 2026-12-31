"""``core.vsfeel.AnalyseMany`` and ``Recalculate`` against MVUtensils, which makes the super clips.

Run from the repository root:  tools/test.sh tests/test_motion_search.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

import mv_reference as mv
from conftest import cpu_node, reference_or_skip, transfers
from harness import make_clip

LENGTH = 6


def moving_clip(fmt, width=336, height=208):
    """A fast pan over the test clip, with a cut to its mirror image in the middle."""
    clip = make_clip(fmt)
    frames = [
        clip.std.CropAbs(width, height, 24 * n, 8 * n)[n]
        if n < LENGTH // 2
        else clip.std.FlipHorizontal().std.CropAbs(width, height, 8 * n, 16 * n)[n]
        for n in range(LENGTH)
    ]
    return vs.core.std.Splice(frames)


def assert_same_vectors(actual, expected, sad_tolerance=0.0, share=0.0):
    """Every direction of every frame: the same vectors, the same SADs, nothing where there is no reference."""
    actual, moved = cpu_node(actual), 0
    for n in range(LENGTH):
        got = mv.vectors(actual.get_frame(n))
        frames = [clip.get_frame(n) for clip in expected]
        assert list(got) == [f.props["MVUtensilsAnalysisDeltaFrame"] for f in frames]
        for (delta, a), b in zip(got.items(), map(mv.mvu_vectors, frames), strict=True):
            where = f"frame {n}, reference {delta:+}"
            assert (a is None) == (b is None), where
            if a is None:
                continue
            same = (a[0] == b[0]).all(-1)
            off = np.abs(a[1].astype(np.int64) - b[1])[same]
            allowed = sad_tolerance * b[1][same] + 2 * (sad_tolerance > 0)
            assert (off <= allowed).all(), f"{where}: a SAD is off by {off.max()}"
            moved += (~same).sum()
            assert moved <= share * same.size * len(expected) * LENGTH, (
                f"{where}: {(~same).sum()} vectors of {same.size} differ"
            )


# The block sizes have their own thread layouts, the formats their own sample
# reads. MVUtensils adds floats up in the order that suits the CPU, so f32 SADs
# differ in their last bits, and 1 vector in 10,000 with them.
@pytest.mark.parametrize(
    "fmt,blk,new,args",
    [
        ("YUV420P16", 64, 64, {"satd": 1, "thsad": 0}),
        ("YUV420P16", 64, 128, {"satd": 1, "thsad": 0}),
        ("YUV444P16", 128, 64, {"satd": 1}),
        ("YUV420P16", 64, 32, {"satd": 1}),
        ("YUV420P16", 32, 16, {"satd": 1, "smooth": 0}),
        ("YUV420P16", 16, 8, {"satd": 1, "searchparam": 1, "pnew": 0}),
        ("YUV420P16", 32, 8, {"mvlambda": 20000}),
        ("YUV420P16", 16, 8, {"satd": 1, "search": 1, "searchparam": 3}),
        ("YUV422P16", 32, 16, {"search": 3, "searchparam": 5}),
        ("YUV420P16", 16, 16, {"satd": 1, "chroma": 0}),
        ("YUV422P16", 32, 16, {}),
        ("YUV444P16", 16, 8, {"satd": 1}),
        ("GRAY16", 32, 16, {"satd": 1, "pel": 1}),
        ("YUV420P8", 16, 8, {"satd": 1, "thsad": 101}),
        ("YUV444P10", 8, 32, {"thsad": 33, "mvlambda": 77}),
        ("YUV420PS", 64, 32, {"satd": 1}),
        ("YUV420PS", 64, 128, {"satd": 1, "thsad": 0}),
        ("YUV420PS", 16, 8, {}),
    ],
)
def test_recalculate(fmt, blk, new, args):
    mvu = reference_or_skip("mvu")
    args = dict(args)
    clip, pel = moving_clip(fmt), args.pop("pel", 2)
    supers = {b: mvu.Super(clip, blksize=b, overlap=b // 2, pel=pel) for b in (blk, new)}
    old = mvu.AnalyseMany(supers[blk], radius=2, mvlambda=100)
    args |= {"blksize": new, "overlap": new // 2}
    sup = supers[max(blk, new)]
    expected = mvu.Recalculate(sup, old, **args)
    actual = vs.core.vsfeel.Recalculate(mv.super_from_mvu(sup), mv.vectors_from_mvu(old), **args)
    rounding = (2e-6, 1e-3) if fmt == "YUV420PS" else ()
    assert_same_vectors(actual, expected, *rounding)


# The super's blocks grow such a picture further than the new ones do, and vectors may lead
# as far as the super goes.
@pytest.mark.parametrize("width,height", [(336, 204), (332, 208), (330, 202), (336, 206)])
@pytest.mark.parametrize("pel", [1, 2])
def test_recalculate_with_the_first_super(width, height, pel):
    mvu = reference_or_skip("mvu")
    clip = moving_clip("YUV420P10", width, height)
    sup = mvu.Super(clip, blksize=16, overlap=8, pel=pel)
    old = mvu.AnalyseMany(sup, radius=2)
    args = {"blksize": 8, "overlap": 4}
    actual = vs.core.vsfeel.Recalculate(mv.super_from_mvu(sup), mv.vectors_from_mvu(old), **args)
    assert_same_vectors(actual, mvu.Recalculate(sup, old, **args))


# Every other block then begins at an odd sample, in the second half of a word.
@pytest.mark.parametrize(
    "fmt,blk,overlap", [("GRAY16", 16, [1, 3]), ("YUV444P16", 8, [3, 1]), ("GRAYH", 16, [1, 3])]
)
def test_odd_overlap(fmt, blk, overlap):
    mvu, vsfeel = reference_or_skip("mvu"), vs.core.vsfeel
    clip = moving_clip("GRAYS" if fmt == "GRAYH" else fmt)
    old = mvu.AnalyseMany(mvu.Super(clip, blksize=16, overlap=8), radius=2, mvlambda=100)
    sup = mvu.Super(clip, blksize=blk, overlap=overlap)
    args = {"blksize": blk, "overlap": overlap, "thsad": 0}
    ours, vectors = mv.super_from_mvu(sup), mv.vectors_from_mvu(old)
    if fmt == "GRAYH":  # MVUtensils has no f16: against f32 with the same samples
        half = ours.resize.Point(format=vs.GRAYH)
        full = half.resize.Point(format=vs.GRAYS)
        a, b = (cpu_node(vsfeel.Recalculate(c, vectors, **args)) for c in (half, full))
        for n in range(LENGTH):
            assert_equal(*(mv.vectors(c.get_frame(n)) for c in (a, b)))
    else:
        actual = vsfeel.Recalculate(ours, vectors, **args)
        assert_same_vectors(actual, mvu.Recalculate(sup, old, **args))


def flash(clip):
    """A dark and then a bright picture: blocks bad enough for the wide search."""

    def fill(n, f):
        out = f.copy()
        plane = np.asarray(out[0])
        plane //= 16
        if n == 2:
            np.subtract(65535, plane, out=plane)
        return out

    return clip.std.ModifyFrame(clip, lambda n, f: fill(n, f) if n in (1, 2) else f)


# The cut inside the clip needs more rounds than are recorded, so the serial last
# step runs in every one of these.
@pytest.mark.parametrize(
    "fmt,blk,args",
    [
        ("YUV420P16", 128, {"satd": 1, "mvlambda": 100, "refine": 4}),
        ("YUV444P16", 128, {"satd": 1, "mvlambda": 100, "pelsearch": 3}),
        ("YUV420PS", 128, {"satd": 1, "mvlambda": 100}),
        ("YUV420P16", 64, {"satd": 1, "mvlambda": 100, "refine": 3}),
        ("YUV420P16", 64, {"pel": 1, "pelsearch": 2, "satd": 1}),
        ("YUV420P16", 32, {"globalmv": 0, "plevel": 0, "delta": 2, "chroma": 0}),
        ("YUV420P16", 16, {"satd": 1, "mvlambda": 100}),
        ("YUV420P16", 16, {"meander": 0, "pnew": 0, "pzero": 200, "pglobal": 30, "lsad": 900}),
        ("YUV420P16", 16, {"levels": -1, "super_blk": 32}),
        ("YUV420P16", 16, {"levels": -2, "searchparam": 1, "pelsearch": 5, "plevel": 2}),
        ("YUV420P16", 16, {"search": 1, "satd": 1, "mvlambda": 100}),
        ("YUV420P16", 16, {"search": 1, "pel": 1, "pelsearch": 2}),
        ("YUV444P16", 8, {"search": 1, "pelsearch": 4}),
        ("YUV420P16", 16, {"search": 1, "pad": 2, "pelsearch": 3}),
        ("YUV420P16", 16, {"search": 3, "searchparam": 4, "pelsearch": 5, "badsad": 2000}),
        ("YUV420P16", 16, {"search": 3, "pad": 2, "pelsearch": 6}),
        ("YUV420P16", 64, {"search": 3, "satd": 1, "mvlambda": 100, "refine": 2}),
        ("YUV420PS", 32, {"search": 3, "pelsearch": 8}),
        ("YUV420P16", 16, {"overlap": 0, "satd": 1, "mvlambda": 100}),
        ("YUV420P16", 16, {"overlap": [4, 6], "badsad": 2000}),
        ("YUV420P16", 16, {"overlap": 0, "pad": 2}),
        ("YUV420P16", 64, {"overlap": 16, "satd": 1, "mvlambda": 100}),
        ("YUV422P10", 8, {"overlap": 2, "search": 3}),
        ("YUV444PS", 32, {"overlap": [8, 0]}),
        ("GRAY16", 16, {"overlap": [1, 3], "satd": 1}),
        ("YUV420P16", 8, {"satd": 1, "mvlambda": 100}),
        ("YUV420P16", 8, {"pel": 1, "pelsearch": 2}),
        ("YUV420P16", 8, {"satd": 1, "searchparam": 1}),
        ("YUV422P16", 8, {"satd": 1, "mvlambda": 100}),
        ("YUV440P16", 8, {"satd": 1, "mvlambda": 100}),
        ("YUV444P16", 8, {"satd": 1, "mvlambda": 100}),
        ("YUV422P16", 16, {"satd": 1, "mvlambda": 100, "refine": 1}),
        ("YUV422P16", 32, {}),
        ("YUV440P16", 64, {"satd": 1, "mvlambda": 100}),
        ("YUV444P16", 16, {}),
        ("YUV444P16", 16, {"pel": 1, "pelsearch": 2, "satd": 1}),
        ("YUV444P16", 64, {"satd": 1, "mvlambda": 100, "refine": 3}),
        ("YUV444P16", 32, {"searchparam": 3}),
        ("GRAY16", 16, {"levels": 1, "pel": 1}),
        ("YUV420P8", 16, {"lsad": 333, "badsad": 2001, "refine": 1}),
        ("YUV420P10", 64, {"satd": 1, "mvlambda": 77, "badsad": 1001}),
        ("YUV444P12", 32, {"satd": 1, "mvlambda": 100, "lsad": 1001}),
        ("GRAY14", 8, {"badsad": 1003}),
        ("YUV420PS", 64, {"satd": 1, "mvlambda": 100, "refine": 3}),
        ("YUV420PS", 16, {}),
        ("YUV420PS", 16, {"pad": 2}),
        ("YUV444PS", 32, {"satd": 1, "mvlambda": 100}),
    ],
)
def test_analyse(fmt, blk, args):
    compare_analyse(moving_clip(fmt), blk, args)


@pytest.mark.parametrize("blk,args", [(64, {}), (16, {"badsad": 2000, "badrange": 9})])
def test_wide_search(blk, args):
    compare_analyse(flash(moving_clip("YUV420P16")), blk, args)


# With blocks of 128 they pass 31 bits. Small checks have the largest ones with satd.
@pytest.mark.parametrize("satd,check", [(1, 1), (1, 4), (0, 128)])
def test_largest_sads(satd, check):
    def fill(n, f):
        f = f.copy()
        for plane in map(np.asarray, f):
            y, x = np.indices(plane.shape) // check
            plane[:] = 65535 * ((x + y + n) % 2)
        return f

    clip = vs.core.std.BlankClip(None, 400, 272, vs.YUV444P16, LENGTH, keep=True)
    clip = clip.std.ModifyFrame(clip, fill)
    compare_analyse(clip, 128, {"satd": satd, "badsad": 30000})


@pytest.mark.parametrize("fmt", ["YUV444P16", "YUV444PS"])
def test_costs_past_32_bits(fmt):
    """At vector zero the blocks have the largest SAD there is. With the penalty that is a cost
    of more than 32 bits, which must not come out small."""
    ones = np.array([1, 1, 1, -1])  # all 16 coefficients of a tile are as large as they can be
    top = 65535 if fmt.endswith("16") else 1

    def fill(n, f):
        f = f.copy()
        for p, plane in enumerate(map(np.asarray, f)):
            y, x = np.indices(plane.shape) % 4
            plane[:] = top * (((ones[y] * ones[x] > 0) if p == 0 else True) ^ (n % 2 == 1))
        return f

    clip = vs.core.std.BlankClip(None, 400, 272, getattr(vs, fmt), LENGTH, keep=True)
    compare_analyse(clip.std.ModifyFrame(clip, fill), 128, {"satd": 1})


@pytest.mark.parametrize("blk,args", [(128, {}), (64, {"pnew": 256, "badsad": 1000})])
def test_float_chroma_past_32_bits(blk, args):
    """Blocks that swap black and white have the largest chroma SAD there is in 4:4:4, and the
    half pixels at their edges are beyond 0 to 1 on top of that."""

    def fill(n, f):
        f = f.copy()
        for plane in map(np.asarray, f):
            y, x = np.indices(plane.shape) // 128
            plane[:] = (x + y + n) % 2
        return f

    clip = vs.core.std.BlankClip(None, 656, 528, vs.YUV444PS, LENGTH, keep=True)
    clip = clip.std.ModifyFrame(clip, fill)
    compare_analyse(clip, blk, {"satd": 1, "mvlambda": 100, **args})


# Coarse levels only one block wide whose padding has shrunk to nothing: there the
# bounds of a vector cross, which shows in portrait pictures first.
@pytest.mark.parametrize("blk", [32, 16, 8])
def test_portrait(blk):
    compare_analyse(moving_clip("YUV420P16", 320, 128).std.Transpose(), blk, {"pad": 2})


def compare_analyse(clip, blk, args):
    mvu = reference_or_skip("mvu")
    args = dict(args)
    refine = args.pop("refine", 0)
    super_args = {"pel": args.pop("pel", 2)}
    if "pad" in args:
        super_args["pad"] = args.pop("pad")
    own, overlap = args.pop("super_blk", blk), args.pop("overlap", blk // 2)
    sup = mvu.Super(clip, blksize=own, overlap=overlap if own == blk else own // 2, **super_args)
    args |= {"blksize": blk, "overlap": overlap}
    expected = mvu.AnalyseMany(sup, radius=2, **args)
    steps = {k: v for k, v in args.items() if k in ("satd", "mvlambda", "chroma", "pnew")}
    for b in (blk >> i for i in range(1, refine + 1)):
        # mc_degrain's super for each step is padded for that step's blocks.
        smaller = mvu.Super(clip, blksize=b, overlap=b // 2, **super_args)
        expected = mvu.Recalculate(smaller, expected, blksize=b, overlap=b // 2, **steps)
    actual = vs.core.vsfeel.AnalyseMany(mv.super_from_mvu(sup), radius=2, refine=refine, **args)
    rounding = (2e-6, 1e-3) if clip.format.sample_type == vs.FLOAT else ()
    assert_same_vectors(actual, expected, *rounding)


def assert_equal(a, b):
    """Two frames' vectors and SADs. The rest of a vector frame is never written."""
    assert list(a) == list(b)
    for x, y in zip(a.values(), b.values(), strict=True):
        assert (x is None) == (y is None)
        assert x is None or all((p == q).all() for p, q in zip(x, y, strict=True))


@pytest.mark.parametrize("blk,refine,pad", [(64, 3, 16), (16, 1, 16), (16, 0, 2)])
def test_half_equals_float(blk, refine, pad):
    """MVUtensils has no f16: samples that f16 holds exactly must give what they give as f32."""
    mvu, vsfeel = reference_or_skip("mvu"), vs.core.vsfeel
    sup = mvu.Super(moving_clip("YUV420PS"), blksize=blk, overlap=blk // 2, pad=pad)
    half = mv.super_from_mvu(sup).resize.Point(format=vs.GRAYH)
    full = half.resize.Point(format=vs.GRAYS)
    args = {"radius": 1, "refine": refine, "satd": 1, "mvlambda": 100}
    a, b = (cpu_node(vsfeel.AnalyseMany(c, **args)) for c in (half, full))
    for n in range(LENGTH):
        assert_equal(*(mv.vectors(c.get_frame(n)) for c in (a, b)))


@pytest.mark.parametrize("blk,refine", [(64, 3), (16, 1)])
def test_simultaneous_requests_on_the_gpu(blk, refine):
    """Frames in flight together share nothing, and nothing passes through the CPU."""
    core = vs.core
    clip = core.std.GPUUpload(moving_clip("YUV420P16"))
    sup = core.vsfeel.Super(clip, blksize=blk, overlap=blk // 2)

    def search():
        return core.vsfeel.AnalyseMany(sup, radius=2, refine=refine, satd=1, mvlambda=100)

    out, inserted = transfers(search)
    assert out.gpu_resident and not inserted, inserted
    alone, together = cpu_node(search()), cpu_node(out)
    alone = [mv.vectors(alone.get_frame(n)) for n in range(LENGTH)]
    order = [n % LENGTH for n in range(4 * LENGTH)]
    for n, future in zip(order, [together.get_frame_async(n) for n in order], strict=True):
        with future.result(timeout=120) as f:
            assert_equal(mv.vectors(f), alone[n])


def noise(width, height, length):
    blank = vs.core.std.BlankClip(None, width, height, vs.YUV420P16, length=length, keep=True)

    def fill(n, f):
        f, rng = f.copy(), np.random.default_rng(n)
        for p in range(3):
            plane = np.asarray(f[p])
            plane[:] = rng.integers(0, 65536, plane.shape, np.uint16)
        return f

    return blank.std.ModifyFrame(blank, fill)


# With another search range than 2, noise leaves thousands of blocks to the serial step,
# which takes them in pieces, at this size in several submissions; frames asked for at
# once must not get in between. Otherwise each row of blocks settles by itself, here 639.
@pytest.mark.parametrize(
    "width,height,args", [(1280, 640, {"searchparam": 3, "pelsearch": 1}), (2560, 160, {})]
)
def test_noise(width, height, args):
    mvu = reference_or_skip("mvu")
    sup = mvu.Super(noise(width, height, 4), blksize=8, overlap=4)
    args = {"radius": 1, "blksize": 8, "overlap": 4, "satd": 1, "mvlambda": 100} | args
    expected = mvu.AnalyseMany(sup, **args)
    actual = cpu_node(vs.core.vsfeel.AnalyseMany(mv.super_from_mvu(sup), **args))
    for n, future in enumerate([actual.get_frame_async(n) for n in range(4)]):
        with future.result(timeout=120) as f:
            got = mv.vectors(f)
        assert_equal(got, dict(zip(got, (mv.mvu_vectors(c.get_frame(n)) for c in expected))))


# Fast pans, several directions at once: their global vectors lie far apart, outside each other's
# tables. A thread that searches for another one's block must not use its own direction's. That
# mistake shows by chance; these pans had it nearly every time on a Radeon and an RTX 3060.
@pytest.mark.parametrize(
    "dx,dy,blk", [(28, 10, 8), (14, 6, 8), (40, 28, 8), (22, 14, 8), (24, 4, 16), (28, 12, 16)]
)
def test_pans(dx, dy, blk):
    width, height = 480, 270
    texture = noise(width + dx * LENGTH, height + dy * LENGTH, 1).std.BoxBlur(hradius=4, vradius=4)
    texture = texture.std.Expr("x 32768 - 4 * 32768 +")
    frames = [texture.std.CropAbs(width, height, dx * n, dy * n) for n in range(LENGTH)]
    compare_analyse(vs.core.std.Splice(frames), blk, {"satd": 1, "mvlambda": 100})


def test_directions_in_batches():
    """So many directions at this size are searched in batches of 15, 15 and 14."""
    mvu, vsfeel = reference_or_skip("mvu"), vs.core.vsfeel
    clip = make_clip("YUV420P16")
    clip = clip.resize.Bicubic(1920, 1080).std.Loop(5)[:24]
    old, new = {"blksize": 64, "overlap": 32}, {"blksize": 32, "overlap": 16}
    args = {"radius": 22, "satd": 1, "mvlambda": 100}
    supers = [mvu.Super(clip, **size) for size in (old, new)]
    expected = mvu.AnalyseMany(supers[0], **args, **old)
    expected = mvu.Recalculate(supers[1], expected, satd=1, mvlambda=100, **new)
    # The frames before and behind the clip are missing.
    expected = {n: [mv.mvu_vectors(c.get_frame(n)) for c in expected] for n in (0, 12)}
    first, second = map(mv.super_from_mvu, supers)
    for actual in (
        vsfeel.AnalyseMany(first, refine=1, **args, **old),
        vsfeel.Recalculate(
            second, vsfeel.AnalyseMany(first, **args, **old), satd=1, mvlambda=100, **new
        ),
    ):
        for n, vectors in expected.items():
            got = mv.vectors(cpu_node(actual).get_frame(n))
            assert_equal(got, dict(zip(got, vectors, strict=True)))


@pytest.mark.parametrize(
    "args,message",
    [
        ({"blksize": 4, "overlap": 2}, "blksize"),
        ({"blksize": [32, 16]}, "blksize"),
        ({"overlap": 24}, "overlap"),
        ({"overlap": 8, "refine": 1}, "half of"),
        ({"radius": 0}, "radius"),
        ({"delta": 0}, "delta"),
        ({"refine": 3}, "refine"),
        ({"refine": 32}, "refine"),
        ({"levels": 9}, "levels"),
        ({"search": 4}, "search"),
        ({"search": 1, "pelsearch": 5}, "at most 4"),
        ({"trymany": 1}, "trymany"),
        ({"searchparam": 17}, "searchparam"),
        ({"pelsearch": 0}, "pelsearch"),
        ({"badsad": 999}, "badsad"),
        ({"badrange": 65}, "badrange"),
        ({"mvlambda": -1}, "mvlambda"),
        ({"mvlambda": 1 << 30}, "mvlambda"),
        ({"lsad": 1 << 30}, "lsad"),
        ({"pnew": 257}, "pnew"),
        ({"plevel": 3}, "plevel"),
    ],
    ids=str,
)
def test_rejects(args, message):
    core = vs.core
    clip = core.std.BlankClip(format=vs.YUV420P16, width=128, height=128, length=2)
    sup = core.vsfeel.Super(clip, blksize=32, overlap=16)
    with pytest.raises(vs.Error, match=message):
        core.vsfeel.AnalyseMany(sup, **args)


def test_other_clips_are_refused():
    core = vs.core
    clip = core.std.BlankClip(format=vs.YUV420P16, width=128, height=128, length=2)
    sup = core.vsfeel.Super(clip, blksize=16, overlap=8)
    vectors = core.vsfeel.AnalyseMany(sup)
    small = core.vsfeel.Super(clip.std.CropAbs(64, 64), blksize=16, overlap=8)
    ten_bits = core.vsfeel.Super(clip.resize.Point(format=vs.YUV420P10), blksize=16, overlap=8)
    for call, message in (
        (lambda: core.vsfeel.AnalyseMany(clip), "Super"),
        (lambda: core.vsfeel.AnalyseMany(sup.std.CropAbs(sup.width, 64)), "cropped"),
        (lambda: core.vsfeel.Recalculate(sup, sup), "AnalyseMany"),
        (lambda: core.vsfeel.Recalculate(sup, vectors[0]), "equally long"),
        (lambda: core.vsfeel.Recalculate(small, vectors), "another frame size"),
        (lambda: core.vsfeel.Recalculate(ten_bits, vectors), "bit depth"),
    ):
        with pytest.raises(vs.Error, match=message):
            call()


# Such a clip reports no size or no format of its own, so nothing may be made from them.
@pytest.mark.parametrize("change", [{"format": vs.GRAYS}, {"width": 64}])
def test_changing_clips_are_refused(change):
    mvu, core = reference_or_skip("mvu"), vs.core
    sup = mvu.Super(moving_clip("YUV420P16"), blksize=32, overlap=16)
    vectors = mv.vectors_from_mvu(mvu.AnalyseMany(sup, radius=1))
    sup = mv.super_from_mvu(sup)

    def changing(clip):
        return core.std.Splice([clip, clip.std.BlankClip(**change)], mismatch=True)

    for call in (
        lambda: core.vsfeel.Analyse(changing(sup)),
        lambda: core.vsfeel.AnalyseMany(changing(sup)),
        lambda: core.vsfeel.Recalculate(changing(sup), vectors * 2),
        lambda: core.vsfeel.Recalculate(sup * 2, changing(vectors)),
    ):
        with pytest.raises(vs.Error, match="constant format and size"):
            call()


def test_a_super_that_is_too_small_is_refused():
    """Larger blocks can reach further than the super is padded; that read would leave its memory."""
    mvu, vsfeel = reference_or_skip("mvu"), vs.core.vsfeel
    sup = mvu.Super(moving_clip("YUV420P16", 200, 136), blksize=8, overlap=4)
    vectors = mv.vectors_from_mvu(mvu.AnalyseMany(sup, radius=1))
    sup, large = mv.super_from_mvu(sup), {"blksize": 64, "overlap": 32}
    for call in (
        lambda: vsfeel.Analyse(sup, **large),
        lambda: vsfeel.AnalyseMany(sup, **large),
        lambda: vsfeel.Recalculate(sup, vectors, **large),
    ):
        with pytest.raises(vs.Error, match="does not hold all"):
            call()


def test_a_grid_larger_than_the_super_is_refused():
    """Even where its padding would hold it, as MVUtensils does."""
    mvu, vsfeel = reference_or_skip("mvu"), vs.core.vsfeel
    sup = mvu.Super(moving_clip("YUV420P16", 248, 248), blksize=16, overlap=8)
    large = {"blksize": 64, "overlap": 32}
    with pytest.raises(vs.Error, match="padding"):
        mvu.AnalyseMany(sup, **large)
    sup = mv.super_from_mvu(sup)
    for search in (vsfeel.Analyse, vsfeel.AnalyseMany):
        with pytest.raises(vs.Error, match="does not hold all"):
            search(sup, **large)


@pytest.mark.parametrize("size", [(336, 208), (640, 360), (334, 206), (338, 212)])
@pytest.mark.parametrize("blk,new,overlap", [(16, 8, 2), (32, 8, 2), (16, 16, 2)])
def test_recalculate_refuses_the_grids_mvutensils_does(size, blk, new, overlap):
    """Quarter overlaps can take the new grid past the super's; at 338x212 it ends with it."""
    mvu, vsfeel = reference_or_skip("mvu"), vs.core.vsfeel
    clip = vs.core.std.BlankClip(None, *size, vs.YUV420P10, 4)
    sup = mvu.Super(clip, blksize=blk, overlap=blk // 2, pel=1)
    old = mvu.AnalyseMany(sup, radius=1)
    args = {"blksize": new, "overlap": overlap}
    ours = mv.super_from_mvu(sup), mv.vectors_from_mvu(old)
    if size == (338, 212):
        mvu.Recalculate(sup, old, **args)[0].get_frame(0)
        vsfeel.Recalculate(*ours, **args)
        return
    with pytest.raises(vs.Error, match="has no multiple"):
        mvu.Recalculate(sup, old, **args)[0].get_frame(0)
    with pytest.raises(vs.Error, match="does not hold all"):
        vsfeel.Recalculate(*ours, **args)


def test_recalculate_refuses_a_grid_one_past_the_super():
    """Odd overlaps can end one pixel past the super; MVUtensils refuses it."""
    mvu, vsfeel = reference_or_skip("mvu"), vs.core.vsfeel
    clip = vs.core.std.BlankClip(None, 632, 352, vs.GRAY16, 4)
    sup = mvu.Super(clip, blksize=16, overlap=8, pel=1)
    old = mvu.AnalyseMany(sup, radius=1)
    args = {"blksize": 8, "overlap": 3}
    ours = mv.super_from_mvu(sup), mv.vectors_from_mvu(old)
    with pytest.raises(vs.Error, match="has no multiple"):
        mvu.Recalculate(sup, old, **args)[0].get_frame(0)
    with pytest.raises(vs.Error, match="does not hold all"):
        vsfeel.Recalculate(*ours, **args)
