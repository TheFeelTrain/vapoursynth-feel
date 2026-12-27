"""MVUtensils (mvu) frames in vsfeel's super and vector layout, and back, so each motion filter can be tested alone."""

import numpy as np
import vapoursynth as vs

core = vs.core

MVU = "MVUtensils"
SUPER_FIELDS = (
    "Width",
    "Height",
    "GridW",
    "GridH",
    "BlkX",
    "BlkY",
    "OverlapX",
    "OverlapY",
    "PadX",
    "PadY",
    "Pel",
    "Levels",
    "SsW",
    "SsH",
    "Chroma",
    "Bits",
    "Sharp",
)
VECTOR_FIELDS = (
    *(*SUPER_FIELDS[:11], "NBlkX", "NBlkY", *SUPER_FIELDS[12:]),
    *("Directions", "Floats"),
)


def _pitch(samples: int, to: int = 16) -> int:
    return -(-samples // to) * to


def super_geometry(frame: vs.VideoFrame) -> dict[str, int]:
    """What a super frame of either plugin was made with; MVUtensils does not tell its "sharp"."""
    p = frame.props
    if "FeelSuper" in p:
        return dict(zip(SUPER_FIELDS, p["FeelSuper"][1:], strict=True))

    def q(name: str) -> int:
        return int(p[f"{MVU}Super{name}"])

    return dict(
        zip(
            SUPER_FIELDS,
            [
                q("RealWidth"),
                q("RealHeight"),
                q("Width"),
                q("Height"),
                q("BlkSizeX"),
                q("BlkSizeY"),
                q("OverlapX"),
                q("OverlapY"),
                q("HPad"),
                q("VPad"),
            ]
            + [q("Pel"), q("Levels"), q("XRatioUV") - 1, q("YRatioUV") - 1, q("Chroma")]
            + [min(q("BitsPerSample"), 16), 2],
            strict=True,
        )
    )


def mvu_super_planes(frame: vs.VideoFrame) -> list[list[np.ndarray]]:
    """planes[level][Y, U, V], each [half-pel plane, row, column] with the padding."""
    g, out = super_geometry(frame), []
    for level in range(g["Levels"]):
        frames = frame.props[f"{MVU}SuperLevel{level}"]
        planes = [np.asarray(f[0]) for f in (frames if isinstance(frames, list) else [frames])]
        n = g["Pel"] ** 2 if level == 0 else 1
        out.append([(p[:-1] if level == 0 else p).reshape(n, -1, p.shape[1]) for p in planes])
    return out


def feel_super_planes(
    frame: vs.VideoFrame, shapes: list[list[np.ndarray]]
) -> list[list[np.ndarray]]:
    """The same from a downloaded vsfeel super frame; shapes gives every plane's size (mvu_super_planes)."""
    flat, at, out = np.asarray(frame[0]).reshape(-1), 0, []
    for level, planes in enumerate(shapes):
        n, rows, cols = planes[0].shape
        pitch = _pitch(cols, 64 if level == 0 else 16)
        got = [flat[at : at + n * rows * pitch].reshape(n, rows, pitch)[..., :cols]]
        at += n * rows * pitch
        if len(planes) > 1:
            n, rows, cols = planes[1].shape
            pitch = _pitch(2 * cols)
            uv = flat[at : at + n * rows * pitch].reshape(n, rows, pitch)[..., : 2 * cols]
            at += n * rows * pitch
            got += [uv[..., 0::2], uv[..., 1::2]]
        out.append(got)
    return out


def super_from_mvu(sup: vs.VideoNode) -> vs.VideoNode:
    """An mvu super clip as a vsfeel one."""
    first = sup.get_frame(0)
    g, planes = super_geometry(first), mvu_super_planes(first)
    width = _pitch(planes[0][0].shape[2], 64)

    def flatten(levels: list[list[np.ndarray]]) -> np.ndarray:
        parts = []
        for level, (y, *uv) in enumerate(levels):
            parts.append(
                np.pad(
                    y,
                    (
                        (0, 0),
                        (0, 0),
                        (0, _pitch(y.shape[2], 64 if level == 0 else 16) - y.shape[2]),
                    ),
                ).reshape(-1)
            )
            if uv:
                c = np.stack(uv, -1).reshape(*uv[0].shape[:2], -1)
                parts.append(
                    np.pad(c, ((0, 0), (0, 0), (0, _pitch(c.shape[2]) - c.shape[2]))).reshape(-1)
                )
        return np.concatenate(parts)

    size = flatten(planes).size
    height = -(-(size + 16) // width)
    blank = core.std.BlankClip(
        width=width,
        height=height,
        format=vs.GRAYS if first.format.sample_type is vs.FLOAT else vs.GRAY16,
        length=sup.num_frames,
        keep=True,
    )

    def fill(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        out = f[0].copy()
        data = flatten(mvu_super_planes(f[1]))
        np.asarray(out[0]).reshape(-1)[: data.size] = data
        out.props["FeelSuper"] = [1, *g.values()]
        return out

    return core.std.GPUUpload(blank.std.ModifyFrame([blank, sup], fill))


def vectors_from_mvu(clips: list[vs.VideoNode]) -> vs.VideoNode:
    """mvu vector clips, one per direction, as one vsfeel vector clip."""

    def q(f: vs.VideoFrame, name: str) -> int:
        return int(f.props[f"{MVU}Analysis{name}"])

    f = clips[0].get_frame(0)
    nbx, nby = q(f, "NBlkX"), q(f, "NBlkY")
    chroma = q(f, "Chroma")
    head = [
        q(f, "RealWidth"),
        q(f, "RealHeight"),
        q(f, "Width"),
        q(f, "Height"),
        q(f, "BlkSizeX"),
        q(f, "BlkSizeY"),
        q(f, "OverlapX"),
        q(f, "OverlapY"),
    ]
    head += [
        q(f, "HPad"),
        q(f, "VPad"),
        q(f, "Pel"),
        nbx,
        nby,
        q(f, "XRatioUV") - 1,
        q(f, "YRatioUV") - 1,
        chroma,
        min(q(f, "BitsPerSample"), 16),
        2,
        len(clips),
        q(f, "BitsPerSample") // 32 * 32,
    ]
    deltas = [q(c.get_frame(0), "DeltaFrame") for c in clips]
    blank = core.std.BlankClip(
        width=_pitch(2 * nbx),
        height=nby * len(clips),
        format=vs.GRAY32,
        length=clips[0].num_frames,
        keep=True,
    )

    def fill(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        out, valid = f[0].copy(), []
        a = np.asarray(out[0])
        for i, v in enumerate(f[1:]):
            valid.append(int(f"{MVU}AnalysisVectors" in v.props))
            if valid[-1]:
                xy = np.array(v.props[f"{MVU}AnalysisVectors"], np.int64)
                rows = a[i * nby : (i + 1) * nby]
                rows[:, 0 : 2 * nbx : 2] = ((xy & 0xFFFF) | ((xy >> 32 & 0xFFFF) << 16)).reshape(
                    nby, nbx
                )
                rows[:, 1 : 2 * nbx : 2] = np.array(v.props[f"{MVU}AnalysisSAD"], np.int64).reshape(
                    nby, nbx
                )
        out.props["FeelVectors"] = [
            1,
            *head,
            *(x for pair in zip(deltas, valid, strict=True) for x in pair),
        ]
        return out

    return core.std.GPUUpload(blank.std.ModifyFrame([blank, *clips], fill))


def vectors(frame: vs.VideoFrame) -> dict[int, tuple[np.ndarray, np.ndarray] | None]:
    """{delta: (vectors [nby, nbx, 2], SADs [nby, nbx])} of a downloaded vsfeel vector frame, None where there is no reference."""
    p = frame.props["FeelVectors"]
    g = dict(zip(VECTOR_FIELDS, p[1:], strict=False))
    a, out = np.asarray(frame[0]), {}
    for i in range(g["Directions"]):
        delta, valid = p[1 + len(VECTOR_FIELDS) + 2 * i :][:2]
        rows = a[i * g["NBlkY"] : (i + 1) * g["NBlkY"], : 2 * g["NBlkX"]]
        xy = rows[:, 0::2]
        out[delta] = (
            (
                np.stack(
                    [
                        xy.astype(np.uint16).astype(np.int16),
                        (xy >> 16).astype(np.uint16).astype(np.int16),
                    ],
                    -1,
                ),
                rows[:, 1::2].copy(),
            )
            if valid
            else None
        )
    return out


def mvu_vectors(frame: vs.VideoFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """The same of one mvu vector clip's frame."""
    p = frame.props
    if f"{MVU}AnalysisVectors" not in p:
        return None
    shape = (p[f"{MVU}AnalysisNBlkY"], p[f"{MVU}AnalysisNBlkX"])
    xy = np.array(p[f"{MVU}AnalysisVectors"], np.int64).reshape(shape)
    return np.stack([xy.astype(np.int32), (xy >> 32).astype(np.int32)], -1).astype(
        np.int16
    ), np.array(p[f"{MVU}AnalysisSAD"], np.int64).reshape(shape).astype(np.uint32)
