"""Unit tests for core.vsfeel.EEDI3AA (fused based_aa EEDI3 chain).

EEDI3AA is one plugin call that reproduces vsaa's based_aa EEDI3 path exactly::

    Merge( EEDI3H( Merge( EEDI3(clip) ) ) )

The oracle is built from the *same plugin* (``core.vsfeel.EEDI3`` +
``core.vsfeel.EEDI3H`` + ``std.Merge``), so it isolates the fusion from any
backend difference. It is the exact chain the wrapper replaces, which makes
the expected agreement bit-exact for u16.

Agreement measured on the committed noise clip (640x360, 24 frames):

* u16 (GRAY16): max diff **0** (bit-exact) across field 2/3, mdis 3/20/40,
  nrad 0..3, vcheck 0..3, custom alpha/beta/gamma/vthresh, Gray8/16/32
  mclip present/absent, aliased and non-aliased sclip, ``_FieldBased``
  progressive/TFF/BFF input, YUV420 (all planes and luma-only) and every
  tested frame.
* f32 (GRAYS): max diff **0** (bit-exact) across the same surface. The fused
  arms use `std.Merge`'s own `v1 + (v2 - v1) * 0.5` expression with the
  chain's operand order, so no merge-rounding residual remains.

Self-consistency (determinism across runs, multi-stream == single stream,
parallel load) is exact. The chain's props (N frames, input fps,
``_FieldBased=PROGRESSIVE``) are asserted against the two-call chain.

Run from the repository root:  tools/test.sh tests/test_eedi3aa.py -q
"""

import numpy as np
import pytest
import vapoursynth as vs

from conftest import (
    WIDTH,
    HEIGHT,
    assert_preserves_frame_props,
    cpu_node,
    dtype_for_bits as _dtype,
    eval_parallel,
    half_mask as _mask,
    plane as _plane,
    source_clip,
)

pytestmark = pytest.mark.usefixtures("clip_grays")

# f32 is exact after matching std.Merge's v1 + (v2-v1)*0.5 expression.
F32_TOL = 0.0

# Mask-plane formats the mclip sweep builds: u16 is GRAY16, f32 is GRAYS.
_MASK_BITS = {"gray8": 8, "gray16": 16, "grays": 32}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _aa(clip, field=3, **kwargs):
    """EEDI3AA as a clip the test can read pixels from (see conftest.cpu_node)."""
    return cpu_node(vs.core.vsfeel.EEDI3AA(clip, field=field, **kwargs))


def _oracle(clip, field=3, mclip=None, sclip=None, **kwargs):
    """The exact based_aa chain, built from the same plugin.

    Only the final node is downloaded: the intermediate EEDI3 -> Merge ->
    EEDI3H chain stays GPU resident.
    """
    kw = dict(kwargs)
    if mclip is not None:
        kw["mclip"] = mclip
    if sclip is not None:
        kw["sclip"] = sclip
    v = vs.core.vsfeel.EEDI3(clip, field=field, **kw)
    vm = vs.core.std.Merge(v[::2], v[1::2])
    h = vs.core.vsfeel.EEDI3H(vm, field=field, **kw)
    return cpu_node(vs.core.std.Merge(h[::2], h[1::2]))


def _assert_oracle(clip, dtype, frames, field=3, mclip=None, sclip=None, tol=0.0, **kwargs):
    mine = _aa(clip, field=field, mclip=mclip, sclip=sclip, **kwargs)
    ref = _oracle(clip, field=field, mclip=mclip, sclip=sclip, **kwargs)
    assert mine.width == ref.width == clip.width
    assert mine.height == ref.height == clip.height
    assert mine.num_frames == ref.num_frames == clip.num_frames
    worst = 0.0
    for n in frames:
        a = _plane(mine.get_frame(n), 0, clip.width, clip.height, dtype).astype(np.float64)
        b = _plane(ref.get_frame(n), 0, clip.width, clip.height, dtype).astype(np.float64)
        worst = max(worst, float(np.abs(a - b).max()))
    assert worst <= tol, f"oracle mismatch: {worst} > {tol}"


def _interleave2(clip):
    """based_aa's sclip: Interleave([s, s]) — 2N frames, usually one pointer."""
    return vs.core.std.Interleave([clip, clip])


def _assert_oracle_planes(clip, dtype, frames, compare_planes, tol=0.0, **kwargs):
    """Like :func:`_assert_oracle`, but over an explicit plane subset."""
    mine = _aa(clip, **kwargs)
    ref = _oracle(clip, **kwargs)
    worst = 0.0
    for n in frames:
        fm, fr = mine.get_frame(n), ref.get_frame(n)
        for p in compare_planes:
            a = _plane(fm, p, dtype=dtype).astype(np.float64)
            b = _plane(fr, p, dtype=dtype).astype(np.float64)
            worst = max(worst, float(np.abs(a - b).max()))
    assert worst <= tol, f"oracle mismatch: {worst} > {tol}"


def _interleave_distinct(clip):
    """A 2N-frame sclip whose two sub-frames do not alias."""
    return vs.core.std.Interleave([clip, clip.std.Invert()])


# ---------------------------------------------------------------------------
# exact oracle sweep (u16)
# ---------------------------------------------------------------------------

ORACLE_CASES_U16 = [
    dict(field=3, vcheck=2, mdis=5, nrad=1),
    dict(field=2, vcheck=2, mdis=5, nrad=1),
    dict(field=3, vcheck=2, mdis=20, nrad=2),
    dict(field=3, vcheck=2, mdis=20, nrad=3),
    dict(field=3, vcheck=2, mdis=40, nrad=3),
    dict(field=3, vcheck=0, mdis=5, nrad=1),
    dict(field=3, vcheck=1, mdis=5, nrad=1),
    dict(field=3, vcheck=3, mdis=5, nrad=1),
    dict(field=2, vcheck=3, mdis=20, nrad=2),
    dict(
        field=3,
        vcheck=2,
        mdis=20,
        nrad=2,
        alpha=0.5,
        beta=0.25,
        gamma=5.0,
        vthresh0=8.0,
        vthresh1=64.0,
        vthresh2=9.0,
    ),
    dict(field=3, vcheck=2, mdis=3, nrad=0, alpha=0.0, beta=0.0, gamma=0.0),
    dict(
        field=3,
        vcheck=2,
        mdis=20,
        nrad=2,
        alpha=0.125,
        beta=0.25,
        gamma=40.0,
        vthresh0=12.0,
        vthresh1=24.0,
        vthresh2=4.0,
    ),
    dict(field=3, vcheck=2, mdis=5, nrad=1, hp=1),
    dict(field=2, vcheck=2, mdis=20, nrad=2, hp=1),
]


@pytest.mark.parametrize(
    "mc",
    ["none", "gray8", "gray16", "grays"],
    ids=["mclip0", "mclip8", "mclip16", "mclip_s"],
)
@pytest.mark.parametrize(
    "kw", ORACLE_CASES_U16, ids=[f"case{i}" for i in range(len(ORACLE_CASES_U16))]
)
def test_eedi3aa_oracle_u16(clip_gray16, kw, mc):
    """u16 EEDI3AA == the two-call based_aa chain, bit-exactly."""
    clip = clip_gray16
    mclip = None if mc == "none" else _mask(clip, _MASK_BITS[mc])
    frames = [0, 11, clip.num_frames - 1]
    _assert_oracle(clip, np.uint16, frames, mclip=mclip, sclip=_interleave2(clip), **kw)


@pytest.mark.parametrize(
    "sc", ["none", "alias", "distinct"], ids=["sclip0", "sclip-alias", "sclip-distinct"]
)
@pytest.mark.parametrize("kw", ORACLE_CASES_U16[:4], ids=[f"case{i}" for i in range(4)])
def test_eedi3aa_oracle_u16_sclip_forms(clip_gray16, kw, sc):
    """The three sclip shapes: absent, based_aa's aliased Interleave([s, s]),
    and a genuinely distinct 2N-frame clip."""
    clip = clip_gray16
    sclip = {"none": None, "alias": _interleave2(clip), "distinct": _interleave_distinct(clip)}[sc]
    _assert_oracle(clip, np.uint16, [0, 11, 23], mclip=_mask(clip, 16), sclip=sclip, **kw)


ORACLE_CASES_F32 = [
    dict(field=3, vcheck=2, mdis=5, nrad=1),
    dict(field=3, vcheck=0, mdis=5, nrad=1),
    dict(field=3, vcheck=3, mdis=20, nrad=2),
    dict(field=2, vcheck=2, mdis=5, nrad=1),
    dict(field=3, vcheck=2, mdis=5, nrad=1, hp=1),
    dict(
        field=3,
        vcheck=2,
        mdis=20,
        nrad=2,
        alpha=0.5,
        beta=0.25,
        gamma=5.0,
        vthresh0=8.0,
        vthresh1=64.0,
        vthresh2=9.0,
    ),
]


@pytest.mark.parametrize(
    "sc", ["none", "alias", "distinct"], ids=["sclip0", "sclip-alias", "sclip-distinct"]
)
@pytest.mark.parametrize("mc", ["none", "gray8", "grays"], ids=["mclip0", "mclip8", "mclip_s"])
@pytest.mark.parametrize(
    "kw", ORACLE_CASES_F32, ids=[f"case{i}" for i in range(len(ORACLE_CASES_F32))]
)
def test_eedi3aa_oracle_f32(clip_grays, kw, mc, sc):
    """f32 EEDI3AA == the two-call based_aa chain, bit-exactly."""
    clip = clip_grays
    mclip = None if mc == "none" else _mask(clip, _MASK_BITS[mc])
    sclip = {"none": None, "alias": _interleave2(clip), "distinct": _interleave_distinct(clip)}[sc]
    _assert_oracle(
        clip, np.float32, [0, 11, clip.num_frames - 1], mclip=mclip, sclip=sclip, tol=F32_TOL, **kw
    )


# ---------------------------------------------------------------------------
# _FieldBased input (the vertical pass honours it; the horizontal pass must not)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fb", [0, 1, 2], ids=["prog", "tff", "bff"])
@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3aa_field_based_input(clip_grays, clip_gray16, bits, fb):
    clip = clip_gray16 if bits == 16 else clip_grays
    tagged = vs.core.std.SetFrameProps(clip, _FieldBased=fb)
    dtype = _dtype(bits)
    tol = 0.0 if bits == 16 else F32_TOL
    mclip = _mask(clip, bits)
    _assert_oracle(
        tagged,
        dtype,
        [0, 7, 23],
        mclip=mclip,
        sclip=_interleave2(clip),
        tol=tol,
        vcheck=2,
        mdis=5,
        nrad=1,
    )


# ---------------------------------------------------------------------------
# YUV420 (subsampled chroma planes + plane selection)
# ---------------------------------------------------------------------------


def _yuv(bits):
    src = source_clip()
    return vs.core.fmtc.bitdepth(src, bits=bits, fulls=True, fulld=True)


@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3aa_yuv_all_planes(bits):
    """Every plane of a YUV420 clip, chroma subsampling included."""
    clip = _yuv(bits)
    assert clip.format.num_planes == 3
    sclip = _interleave2(clip)
    mclip = vs.core.fmtc.bitdepth(
        vs.core.std.BlankClip(
            format=vs.GRAY8,
            width=clip.width,
            height=clip.height,
            length=clip.num_frames,
            color=[255],
        ),
        bits=bits,
        fulls=True,
        fulld=True,
    )
    mine = _aa(clip, sclip=sclip, mclip=mclip, vcheck=2, mdis=5, nrad=1)
    ref = _oracle(clip, sclip=sclip, mclip=mclip, vcheck=2, mdis=5, nrad=1)
    dtype = _dtype(bits)
    worst = 0.0
    for n in (0, 5, 23):
        fm = mine.get_frame(n)
        fr = ref.get_frame(n)
        for p in range(3):
            a = _plane(fm, p, dtype=dtype).astype(np.float64)
            b = _plane(fr, p, dtype=dtype).astype(np.float64)
            worst = max(worst, float(np.abs(a - b).max()))
    assert worst <= (0.0 if bits == 16 else F32_TOL), worst


@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3aa_yuv_plane0_only(bits):
    """planes=[0] leaves chroma as a passthrough of the source."""
    clip = _yuv(bits)
    sclip = _interleave2(clip)
    out = _aa(clip, planes=[0], sclip=sclip, mclip=_mask(clip, bits), vcheck=2, mdis=5, nrad=1)
    dtype = _dtype(bits)
    for n in (0, 11):
        fm = out.get_frame(n)
        fs = clip.get_frame(n)
        for p in (1, 2):
            a = _plane(fm, p, dtype=dtype)
            b = _plane(fs, p, dtype=dtype)
            assert np.array_equal(a, b), f"chroma plane {p} not passed through"


@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3aa_yuv_chroma_only(bits):
    """planes=[1] still takes the fused 50/50 merge for chroma.

    The fuse flag was read from ``planes[0]``'s config for the whole dispatch,
    so a subset omitting plane 0 wrote one unmerged horizontal sub-pass.
    """
    clip = _yuv(bits)
    _assert_oracle_planes(
        clip,
        _dtype(bits),
        [0, 5, 23],
        compare_planes=[1],
        tol=0.0 if bits == 16 else F32_TOL,
        planes=[1],
        sclip=_interleave2(clip),
        mclip=_mask(clip, bits),
        vcheck=2,
        mdis=5,
        nrad=1,
    )


# ---------------------------------------------------------------------------
# Determinism / streams / parallel load
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [16, 32], ids=["u16", "f32"])
def test_eedi3aa_deterministic(clip_grays, clip_gray16, bits):
    clip = clip_gray16 if bits == 16 else clip_grays
    kw = dict(sclip=_interleave2(clip), mclip=_mask(clip, bits), vcheck=2, mdis=5, nrad=1)
    a = _aa(clip, **kw)
    b = _aa(clip, **kw)
    dtype = _dtype(bits)
    for n in (0, 11, 23):
        fa = _plane(a.get_frame(n), 0, WIDTH, HEIGHT, dtype)
        fb = _plane(b.get_frame(n), 0, WIDTH, HEIGHT, dtype)
        if bits == 16:
            assert np.array_equal(fa, fb), f"nondeterministic output at frame {n}"
        else:
            assert np.array_equal(fa, fb), f"nondeterministic f32 output at frame {n}"


def test_eedi3aa_parallel_load_consistent(clip_gray16):
    """Two parallel runs must match the serial path and each
    other — the request pattern that exposes stale descriptor bindings, fence
    misuse and command-pool reuse violations under load."""
    clip = clip_gray16
    kw = dict(sclip=_interleave2(clip), mclip=_mask(clip, 16), vcheck=2, mdis=5, nrad=1)
    a = eval_parallel(_aa, clip, **kw)
    b = eval_parallel(_aa, clip, **kw)
    ref = _aa(clip, **kw)
    for n in range(clip.num_frames):
        r = _plane(ref.get_frame(n), 0, WIDTH, HEIGHT, np.uint16)
        assert np.array_equal(a[n], r), f"parallel 1/serial mismatch at frame {n}"
        assert np.array_equal(b[n], r), f"parallel 2/serial mismatch at frame {n}"
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


# ---------------------------------------------------------------------------
# Output geometry / props
# ---------------------------------------------------------------------------


def test_eedi3aa_single_rate_and_props(clip_gray16):
    """N in, N out at the input's fps, progressive, matching the chain."""
    clip = vs.core.std.SetFrameProp(clip_gray16, prop="_Field", intval=1)
    out = _aa(clip, sclip=_interleave2(clip), mclip=_mask(clip, 16))
    assert out.num_frames == clip.num_frames
    assert (out.fps_num, out.fps_den) == (clip.fps_num, clip.fps_den)
    assert out.width == clip.width and out.height == clip.height
    props = out.get_frame(0).props
    assert props.get("_FieldBased") == 0
    assert "_Field" not in props


def test_eedi3aa_props_match_chain(clip_gray16):
    clip = clip_gray16
    kw = dict(sclip=_interleave2(clip), mclip=_mask(clip, 16))
    mine = _aa(clip, **kw)
    ref = _oracle(clip, **kw)
    assert mine.num_frames == ref.num_frames
    assert (mine.fps_num, mine.fps_den) == (ref.fps_num, ref.fps_den)
    for n in (0, 5):
        pm = mine.get_frame(n).props
        pr = ref.get_frame(n).props
        for key in ("_FieldBased", "_DurationNum", "_DurationDen"):
            assert key in pm and key in pr, f"{key} missing at frame {n}"
            assert pm[key] == pr[key], f"{key} differs at frame {n}"


def test_eedi3aa_preserves_frame_props(clip_grays):
    """field=3 is single-rate, so every tag (duration included) is preserved."""
    assert_preserves_frame_props(_aa, clip_grays, field=3, sclip=_interleave2(clip_grays))


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", [0, 1, 4, -1])
def test_eedi3aa_rejects_bad_field(clip_gray16, field):
    with pytest.raises(vs.Error):
        _aa(clip_gray16, field=field)


def test_eedi3aa_rejects_dh(clip_gray16):
    with pytest.raises(vs.Error):
        _aa(clip_gray16, field=3, dh=1)


def test_eedi3aa_rejects_odd_width(clip_gray16):
    """An odd processed plane width leaves the last output column unwritten.

    AA's horizontal geometry truncates at ``in_w / 2`` and the compose kernel
    writes both columns only for ``k < rows``, so column ``in_w - 1`` was never
    written and kept recycled VRAM.
    """
    odd = vs.core.std.Crop(clip_gray16, right=1)
    assert odd.width % 2 == 1
    with pytest.raises(vs.Error):
        _aa(odd, field=3)


def test_eedi3aa_rejects_odd_height(clip_gray16):
    """The transposed vertical pass needs an even processed plane height."""
    odd = vs.core.std.Crop(clip_gray16, bottom=1)
    assert odd.height % 2 == 1
    with pytest.raises(vs.Error, match="must be even"):
        _aa(odd, field=3)


def test_eedi3aa_rejects_odd_chroma_width():
    """The odd axis is per processed plane: 630 luma -> 315 chroma rejects."""
    odd = vs.core.std.Crop(_yuv(16), right=10)
    with pytest.raises(vs.Error):
        _aa(odd, field=3)
    # Luma-only never touches the odd chroma plane, so it must still create.
    _aa(odd, field=3, planes=[0])


def test_eedi3aa_rejects_8bit(clip_gray8):
    with pytest.raises(vs.Error):
        _aa(clip_gray8, field=3)


def test_eedi3aa_sclip_needs_2n_frames(clip_gray16):
    """field > 1 describes the doubled output, so sclip must be 2N frames."""
    with pytest.raises(vs.Error):
        _aa(clip_gray16, field=3, sclip=clip_gray16)


def test_eedi3aa_is_pure_plugin_extension(clip_gray16):
    """The fused filter is the EEDI3 + EEDI3H + Merge chain, not a new kernel.

    The full sweep is ``test_eedi3aa_oracle_u16``; this pins the extension
    contract on the default config without the auxiliary clips.
    """
    clip = clip_gray16
    _assert_oracle(
        clip,
        np.uint16,
        [0, 11, clip.num_frames - 1],
        field=3,
        vcheck=2,
        mdis=5,
        nrad=1,
    )


# ---------------------------------------------------------------------------
# f16 (half)
# ---------------------------------------------------------------------------
#
# EEDI3AA's oracle is the two-call chain itself, and the half path reproduces
# the chain bit-exactly: the vertical sub-pass outputs are rounded to half
# where the chain's EEDI3 frames are, the horizontal sub-passes merge with the
# chain's per-half-frame rounding (see the half_rne comment in
# src/filters/eedi3/eedi3.comp), and the intermediate v is a native half plane. The f32
# oracle tolerance therefore becomes an exact assertion at f16, and the half
# mask/sclip forms are read natively.

ORACLE_CASES_F16 = ORACLE_CASES_F32


def _mask_h(clip):
    """A GrayH right-half mask (the half counterpart of _mask(clip, 32))."""
    return vs.core.resize.Point(_mask(clip, 32), format=vs.GRAYH)


@pytest.mark.parametrize(
    "sc", ["none", "alias", "distinct"], ids=["sclip0", "sclip-alias", "sclip-distinct"]
)
@pytest.mark.parametrize("mc", ["none", "gray8", "grayh"], ids=["mclip0", "mclip8", "mclip_h"])
@pytest.mark.parametrize(
    "kw", ORACLE_CASES_F16, ids=[f"case{i}" for i in range(len(ORACLE_CASES_F16))]
)
def test_eedi3aa_oracle_f16(clip_grayh, kw, mc, sc):
    """f16 EEDI3AA == the two-call based_aa chain, bit-exactly."""
    clip = clip_grayh
    mclip = None
    if mc == "gray8":
        mclip = _mask(clip, 8)
    elif mc == "grayh":
        mclip = _mask_h(clip)
    sclip = {"none": None, "alias": _interleave2(clip), "distinct": _interleave_distinct(clip)}[sc]
    _assert_oracle(clip, np.float16, [0, 11, clip.num_frames - 1], mclip=mclip, sclip=sclip, **kw)


def test_eedi3aa_f16_mclip_half_native(clip_grayh):
    """A GrayH mclip is read natively: the fused half chain with the half mask
    must equal the same chain with the mask pushed through the reference
    SetFrameProps(_Range=1) -> Point -> Gray8 conversion, bit for bit."""
    clip = clip_grayh
    kw = dict(field=3, vcheck=2, mdis=5, nrad=1)
    mh = _mask_h(clip)
    mconv = vs.core.resize.Point(vs.core.std.SetFrameProps(mh, _Range=1), format=vs.GRAY8)
    a = _aa(clip, mclip=mh, sclip=_interleave2(clip), **kw)
    b = _aa(clip, mclip=mconv, sclip=_interleave2(clip), **kw)
    for n in (0, 11):
        fa = _plane(a.get_frame(n), 0, dtype=np.float16)
        fb = _plane(b.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(fa, fb), f"native half mask != reference conversion at frame {n}"


def test_eedi3aa_f16_yuv_all_planes():
    """Every plane of a YUV420PH clip, subsampled half chroma included."""
    core = vs.core
    src = source_clip()
    clip = core.resize.Point(
        core.fmtc.bitdepth(src, bits=32, fulls=True, fulld=True), format=vs.YUV420PH
    )
    sclip = _interleave2(clip)
    mclip = core.resize.Point(_mask(clip, 32), format=vs.GRAYH)
    mine = _aa(clip, sclip=sclip, mclip=mclip, vcheck=2, mdis=5, nrad=1)
    ref = _oracle(clip, sclip=sclip, mclip=mclip, vcheck=2, mdis=5, nrad=1)
    for n in (0, 5, 23):
        fm, fr = mine.get_frame(n), ref.get_frame(n)
        for p in range(3):
            a = _plane(fm, p, dtype=np.float16)
            b = _plane(fr, p, dtype=np.float16)
            assert np.array_equal(a, b), f"plane {p} frame {n} differs"


def test_eedi3aa_f16_deterministic(clip_grayh):
    clip = clip_grayh
    kw = dict(sclip=_interleave2(clip), mclip=_mask_h(clip), vcheck=2, mdis=5, nrad=1)
    a = _aa(clip, **kw)
    b = _aa(clip, **kw)
    for n in (0, 11, 23):
        fa = _plane(a.get_frame(n), 0, dtype=np.float16)
        fb = _plane(b.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(fa, fb), f"nondeterministic output at frame {n}"


def test_eedi3aa_f16_parallel_load_consistent(clip_grayh):
    """Two parallel runs must match the serial path and each other exactly."""
    clip = clip_grayh
    kw = dict(sclip=_interleave2(clip), mclip=_mask_h(clip), vcheck=2, mdis=5, nrad=1)
    a = eval_parallel(_aa, clip, dtype=np.float16, **kw)
    b = eval_parallel(_aa, clip, dtype=np.float16, **kw)
    ref = _aa(clip, **kw)
    for n in range(clip.num_frames):
        r = _plane(ref.get_frame(n), 0, dtype=np.float16)
        assert np.array_equal(a[n], r), f"parallel 1/serial mismatch at frame {n}"
        assert np.array_equal(b[n], r), f"parallel 2/serial mismatch at frame {n}"
        assert np.array_equal(a[n], b[n]), f"nondeterministic output at frame {n}"


@pytest.mark.parametrize("fb", [0, 1, 2], ids=["prog", "tff", "bff"])
def test_eedi3aa_f16_field_based_input(clip_grayh, fb):
    """The vertical pass honours _FieldBased on a half clip too."""
    clip = vs.core.std.SetFrameProps(clip_grayh, _FieldBased=fb)
    _assert_oracle(
        clip,
        np.float16,
        [0, 7, 23],
        mclip=_mask_h(clip_grayh),
        sclip=_interleave2(clip_grayh),
        vcheck=2,
        mdis=5,
        nrad=1,
    )


def test_eedi3aa_f16_preserves_frame_props(clip_grayh):
    """field=3 keeps every tag on a half clip (the fused filter is single-rate)."""
    assert_preserves_frame_props(_aa, clip_grayh, field=3, sclip=_interleave2(clip_grayh))


def test_eedi3aa_staged_output_matches_the_direct_path(clip_gray16, clip_grayh, monkeypatch):
    """The fused chain's single output commit must not move a sample, at either width."""
    params = dict(field=3, mdis=5, nrad=1)
    for clip in (clip_gray16, clip_grayh):
        monkeypatch.setenv("VSFEEL_EEDI3_OSTAGE", "0")
        direct = _aa(clip, **params)
        monkeypatch.setenv("VSFEEL_EEDI3_OSTAGE", "1")
        staged = _aa(clip, **params)
        for n in (0, 11, 23):
            assert np.array_equal(_plane(direct.get_frame(n), 0), _plane(staged.get_frame(n), 0)), (
                clip.format.name,
                n,
            )
    monkeypatch.delenv("VSFEEL_EEDI3_OSTAGE", raising=False)


def test_eedi3aa_staged_input_matches_the_in_place_path(clip_gray16, monkeypatch):
    """The AA chain's staged clip/sclip/mask inputs are byte copies.

    The dedup binds one staged copy to several jobs, so the staged path must
    stay bit-identical to the in-place one at the largest batch.
    """
    params = dict(field=3, mdis=5, nrad=1)
    monkeypatch.setenv("VSFEEL_EEDI3_BATCH", "16")
    monkeypatch.setenv("VSFEEL_EEDI3_STAGE", "0")
    in_place = _aa(clip_gray16, **params)
    monkeypatch.setenv("VSFEEL_EEDI3_STAGE", "1")
    staged = _aa(clip_gray16, **params)
    monkeypatch.delenv("VSFEEL_EEDI3_STAGE", raising=False)
    monkeypatch.delenv("VSFEEL_EEDI3_BATCH", raising=False)
    for n in range(in_place.num_frames):  # in a row, or nothing is batched
        assert np.array_equal(_plane(in_place.get_frame(n), 0), _plane(staged.get_frame(n), 0)), n
