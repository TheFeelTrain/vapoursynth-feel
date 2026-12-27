// SPDX-License-Identifier: GPL-3.0-or-later
//
// Ported from MVUtensils (https://github.com/myrsloik/mvutensils, version 2 of
// the GPL or later) by Fredrik Mellbin, which continues MVTools by Manao,
// A.G. Balakhnin (Fizick), dubhater and others.
//
// How a super frame and a vector frame lie in GPU memory, and the frame
// properties that describe them. Every filter that writes or reads one goes
// through these functions.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <VapourSynth4.h>

constexpr const char * kMvSuperProp = "FeelSuper";
constexpr const char * kMvVectorsProp = "FeelVectors";
constexpr int kMvVersion = 1;
constexpr int kMvMaxLevels = 16;
constexpr int kMvMaxDirections = 50;

// What a super was made from: the "FeelSuper" property, in this order.
struct MvSuperGeometry {
    int width {}, height {};  // the clip's
    int grid_w {}, grid_h {}; // grown to a whole number of blocks
    int blk_x {}, blk_y {};   // the blocks they were grown for
    int overlap_x {}, overlap_y {};
    int pad_x {}, pad_y {}; // luma; chroma has pad >> subsampling
    int pel { 1 };
    int levels { 1 };
    int ss_w {}, ss_h {}; // chroma subsampling, as shifts
    int chroma {};        // 0 for a Gray clip
    int bits { 16 };      // of the clip's integers; 16 for floats
    int sharp { 2 };      // the filter for the half pixels; 2 with pel 1

    bool operator==(const MvSuperGeometry &) const = default;
};

// One plane of a level. All of it counts samples from the start of the frame.
// Luma: sample (x, y) of half-pel plane q, x and y including the padding, is at
// offset + (q * rows + y) * pitch + x. Chroma holds U and V side by side: U is
// at offset + (q * rows + y) * pitch + 2 * x, V is the next sample.
// q = (X & 1) | (Y & 1) << 1 for position (X, Y) in half pixels; with pel 1 there is
// only q = 0, with pel 4 q = (X & 3) | (Y & 3) << 2 in quarters.
struct MvPlane {
    int64_t offset {};
    int pitch {};   // samples from one row to the next, a multiple of 16
    int rows {};    // rows of one half-pel plane, padding included
    int w {}, h {}; // pixels without the padding
    int pad_x {}, pad_y {};
};

struct MvLevel {
    MvPlane luma, chroma;
};

struct MvSuperLayout {
    std::array<MvLevel, kMvMaxLevels> level {};
    // The frame that holds it: Gray, the clip's sample type, but 16 bits for integers
    // of any depth. Its rows leave no gap (mv_frame_width), so it is one array of
    // samples.
    int frame_w {}, frame_h {};
};

// The smallest whole number of blocks that covers size.
inline int mv_grown(int size, int blk, int overlap) {
    const int step = blk - overlap;
    const int fit = step * ((size - overlap) / step) + overlap;
    return fit < size ? fit + step : size;
}

inline int mv_blocks(int grown, int blk, int overlap) {
    return (grown - overlap) / (blk - overlap);
}

// A frame width whose rows the core lays out without a gap (64-byte rows at
// 2 bytes a sample). Filters check it with vsfeel_probe_strides.
constexpr int mv_frame_width(int samples) {
    return (samples + 63) / 64 * 64;
}

inline int mv_half(int size, int ratio, int pad) {
    return pad >= ratio ? (size / ratio + 1) / 2 * ratio
                        : size / ratio / 2 * ratio;
}

// The most levels that still hold a block; level 0 is always there.
inline int mv_max_levels(const MvSuperGeometry & g) {
    int w = g.grid_w, h = g.grid_h, n = 0;
    while (w >= g.blk_x && h >= g.blk_y && n < kMvMaxLevels) {
        ++n;
        w = mv_half(w, 1 << g.ss_w, g.pad_x);
        h = mv_half(h, 1 << g.ss_h, g.pad_y);
    }
    return std::max(n, 1);
}

inline MvSuperLayout mv_super_layout(const MvSuperGeometry & g) {
    MvSuperLayout out;
    out.frame_w = mv_frame_width(g.grid_w + 2 * g.pad_x);
    int64_t at = 0;
    const auto place = [&](int w, int h, int pad_x, int pad_y, int per_pixel,
                           int planes) {
        MvPlane p { .offset = at,
                    .pitch = ((w + 2 * pad_x) * per_pixel + 15) / 16 * 16,
                    .rows = h + 2 * pad_y,
                    .w = w,
                    .h = h,
                    .pad_x = pad_x,
                    .pad_y = pad_y };
        at += int64_t { p.pitch } * p.rows * planes;
        return p;
    };
    int w = g.grid_w, h = g.grid_h;
    int cw = w >> g.ss_w, ch = h >> g.ss_h;
    const int cpx = g.pad_x >> g.ss_w, cpy = g.pad_y >> g.ss_h;
    for (int l = 0; l < g.levels; ++l) {
        const int planes = l == 0 ? g.pel * g.pel : 1;
        out.level[l].luma = place(w, h, g.pad_x, g.pad_y, 1, planes);
        if (l == 0) {
            // Level 0 luma fills whole rows of the frame.
            out.level[0].luma.pitch = out.frame_w;
            at = int64_t { out.frame_w } * out.level[0].luma.rows * planes;
        }
        if (g.chroma) {
            out.level[l].chroma = place(cw, ch, cpx, cpy, 2, planes);
        }
        w = mv_half(w, 1 << g.ss_w, g.pad_x);
        h = mv_half(h, 1 << g.ss_h, g.pad_y);
        cw = mv_half(cw, 1 << g.ss_w, cpx);
        ch = mv_half(ch, 1 << g.ss_h, cpy);
    }
    // A read of whole words may pass the last sample by up to a word.
    out.frame_h = static_cast<int>((at + 16 + out.frame_w - 1) / out.frame_w);
    return out;
}

// What a vector clip holds: the "FeelVectors" property, in this order, then
// (delta, valid) for every direction.
struct MvVectorGeometry {
    int width {}, height {};
    int grid_w {}, grid_h {};
    int blk_x {}, blk_y {};
    int overlap_x {}, overlap_y {};
    int pad_x {}, pad_y {};
    int pel { 1 };
    int nbx {}, nby {};
    int ss_w {}, ss_h {};
    int chroma {};   // whether the SADs count chroma
    int bits { 16 }; // the super's, which the SADs are made from
    int sharp { 2 }; // the super's
    int directions {};
    int floats {}; // the bits of a float clip's samples, 0 for integers

    bool operator==(const MvVectorGeometry &) const = default;
};

struct MvDirection {
    int delta {}; // the reference is frame n + delta
    int valid {}; // 0: that frame does not exist, the records are undefined
};

struct MvVectors {
    MvVectorGeometry geometry;
    std::vector<MvDirection> direction;
};

// Two uint32 per block: x | y << 16 (int16 each, in units of 1 / pel pixels),
// then the SAD. Block (bx, by) of direction i starts at
// ((i * nby + by) * frame_w + 2 * bx).
inline int mv_vector_frame_w(const MvVectorGeometry & g) {
    return (2 * g.nbx + 15) / 16 * 16;
}
inline int mv_vector_frame_h(const MvVectorGeometry & g) {
    return g.nby * g.directions;
}

// The largest sample. Floats count as 16-bit integers in SADs.
constexpr int mv_peak(int bits) {
    return (1 << bits) - 1;
}

// The factor that turns a threshold for an 8x8 luma block of 8-bit samples (thsad, thscd1)
// into the vectors' SADs.
inline double mv_sad_scale(const MvVectorGeometry & g) {
    const double chroma =
        g.chroma ? 1.0 + 2.0 / ((1 << g.ss_w) * (1 << g.ss_h)) : 1.0;
    return g.blk_x * g.blk_y / 64.0 * chroma * (mv_peak(g.bits) / 255.0);
}

// A direction with more than `blocks` blocks above `sad` is a scene change.
struct MvSceneLimits {
    uint32_t sad {}, blocks {};
};

// From "thscd1" and "thscd2". Returns what is wrong with them, or nothing.
inline std::string mv_scene_limits(const VSMap * in, const MvVectorGeometry & g,
                                   const VSAPI * vsapi,
                                   MvSceneLimits & limits) {
    int error = 0;
    int64_t thscd1 = vsapi->mapGetInt(in, "thscd1", 0, &error);
    if (error) {
        thscd1 = 400;
    }
    float thscd2 =
        static_cast<float>(vsapi->mapGetFloat(in, "thscd2", 0, &error));
    if (error) {
        thscd2 = 51.0f;
    }
    if (thscd1 < 0 || thscd1 > 8 * 8 * 255) {
        return "\"thscd1\" must be between 0 and 16320.";
    }
    if (!(thscd2 >= 0.0f && thscd2 <= 100.0f)) {
        return "\"thscd2\" must be a percentage from 0 to 100.";
    }
    limits.sad = static_cast<uint32_t>(
        std::llround(static_cast<double>(thscd1) * mv_sad_scale(g)));
    limits.blocks = static_cast<uint32_t>(static_cast<float>(
        static_cast<double>(thscd2) * g.nbx * g.nby / 100.0));
    return {};
}

namespace mv_detail {
template <typename T>
std::array<int64_t, 1 + sizeof(T) / sizeof(int)> pack(const T & g) {
    static_assert(sizeof(T) % sizeof(int) == 0);
    std::array<int64_t, 1 + sizeof(T) / sizeof(int)> v { kMvVersion };
    const int * p = reinterpret_cast<const int *>(&g);
    std::copy(p, p + sizeof(T) / sizeof(int), v.begin() + 1);
    return v;
}

template <typename T>
bool unpack(const VSMap * props, const char * name, const VSAPI * vsapi,
            T & g) {
    constexpr int n = sizeof(T) / sizeof(int);
    int err = 0;
    const int64_t * v = vsapi->mapGetIntArray(props, name, &err);
    if (err || vsapi->mapNumElements(props, name) < n + 1 ||
        v[0] != kMvVersion) {
        return false;
    }
    std::transform(v + 1, v + 1 + n, reinterpret_cast<int *>(&g),
                   [](int64_t x) { return static_cast<int>(x); });
    return true;
}
} // namespace mv_detail

inline void mv_export(VSFrame * frame, const MvSuperGeometry & g,
                      const VSAPI * vsapi) {
    const auto v = mv_detail::pack(g);
    vsapi->mapSetIntArray(vsapi->getFramePropertiesRW(frame), kMvSuperProp,
                          v.data(), static_cast<int>(v.size()));
}

inline void mv_export(VSFrame * frame, const MvVectors & m,
                      const VSAPI * vsapi) {
    const auto head = mv_detail::pack(m.geometry);
    std::vector<int64_t> v(head.begin(), head.end());
    for (const MvDirection & d : m.direction) {
        v.push_back(d.delta);
        v.push_back(d.valid);
    }
    vsapi->mapSetIntArray(vsapi->getFramePropertiesRW(frame), kMvVectorsProp,
                          v.data(), static_cast<int>(v.size()));
}

// False when the frame is not one of ours.
inline bool mv_import(const VSFrame * frame, MvSuperGeometry & g,
                      const VSAPI * vsapi) {
    return mv_detail::unpack(vsapi->getFramePropertiesRO(frame), kMvSuperProp,
                             vsapi, g) &&
           g.levels >= 1 && g.levels <= kMvMaxLevels && g.bits >= 8 &&
           g.bits <= 16;
}

inline bool mv_import(const VSFrame * frame, MvVectors & m,
                      const VSAPI * vsapi) {
    const VSMap * props = vsapi->getFramePropertiesRO(frame);
    if (!mv_detail::unpack(props, kMvVectorsProp, vsapi, m.geometry)) {
        return false;
    }
    constexpr int head = 1 + sizeof(MvVectorGeometry) / sizeof(int);
    const int n = m.geometry.directions;
    if (n < 1 || n > kMvMaxDirections || m.geometry.bits < 8 ||
        m.geometry.bits > 16 ||
        vsapi->mapNumElements(props, kMvVectorsProp) != head + 2 * n) {
        return false;
    }
    const int64_t * v = vsapi->mapGetIntArray(props, kMvVectorsProp, nullptr);
    m.direction.resize(n);
    for (int i = 0; i < n; ++i) {
        m.direction[i] = { static_cast<int>(v[head + 2 * i]),
                           static_cast<int>(v[head + 2 * i + 1]) };
    }
    return true;
}

// Frame 0's properties say how a super or vector clip was made.
template <typename T>
std::string mv_read_geometry(VSNode * node, const char * what,
                             const char * makers, T & geometry,
                             const VSAPI * vsapi) {
    const std::string name = "\"" + std::string(what) + "\"";
    char err[512] {};
    const VSFrame * frame = vsapi->getFrame(0, node, err, sizeof(err));
    if (!frame) {
        return "frame 0 of " + name + " failed: " + err;
    }
    const bool ok = mv_import(frame, geometry, vsapi);
    vsapi->freeFrame(frame);
    return ok ? std::string {}
              : name + " must come from vsfeel's " + makers + ".";
}

// Whether a clip has room for the vectors its properties speak of.
inline bool mv_vectors_fit(const VSVideoInfo & vi, const MvVectorGeometry & g) {
    return vi.format.colorFamily == cfGray &&
           vi.format.sampleType == stInteger && vi.format.bitsPerSample == 32 &&
           g.nbx >= 1 && g.nby >= 1 && g.blk_x > g.overlap_x &&
           g.blk_y > g.overlap_y && vi.width == mv_vector_frame_w(g) &&
           vi.height == mv_vector_frame_h(g);
}
