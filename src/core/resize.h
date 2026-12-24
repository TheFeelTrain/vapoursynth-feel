#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <numbers>
#include <numeric>
#include <vector>

// zimg's resizers, for the filters that scale on their own.

struct ResizeAxis {
    int size {};            // of a window
    int taps {};            // samples with weights, fewer in a small plane
    std::vector<int> begin; // of the window, per output sample; can be outside
    std::vector<int> first; // of the samples with weights
    std::vector<uint32_t> weights; // `taps` each, int32 or float

    uint32_t weight(int sample, int source) const {
        const int k = source - first[sample];
        return k >= 0 && k < taps
                   ? weights[static_cast<size_t>(sample) * taps + k]
                   : 0;
    }
};

inline double lanczos3(double x) {
    const auto sinc = [](double v) {
        return v == 0.0
                   ? 1.0
                   : std::sin(v * std::numbers::pi) / (v * std::numbers::pi);
    };
    x = std::abs(x);
    return x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}

inline double bicubic(double x, double b, double c) {
    x = std::abs(x);
    if (x < 1.0) {
        return (6 - 2 * b) / 6 + x * x *
                                     ((-18 + 12 * b + 6 * c) / 6 +
                                      x * ((12 - 9 * b - 6 * c) / 6));
    }
    if (x < 2.0) {
        return (8 * b + 24 * c) / 6 +
               x * ((-12 * b - 48 * c) / 6 +
                    x * ((6 * b + 30 * c) / 6 + x * ((-b - 6 * c) / 6)));
    }
    return 0.0;
}

inline double mitchell(double x) {
    return bicubic(x, 1.0 / 3.0, 1.0 / 3.0);
}

// The tables of zimg (https://github.com/sekrit-twc/zimg, by sekrit-twc, WTFPL): its
// compute_filter, and the weights rounded to 14 bits or to floats, with the error
// carried on to the next one.
inline ResizeAxis make_axis(const std::function<double(double)> & filter,
                            double support, int src, int dst, bool whole,
                            double shift = 0.0) {
    const double scale = static_cast<double>(dst) / src;
    const double step = std::min(scale, 1.0);
    const int size =
        std::max(static_cast<int>(std::ceil(support / step)) * 2, 1);
    std::vector<std::map<int, double>> rows(dst);
    ResizeAxis axis;
    axis.size = size;
    for (int i = 0; i < dst; ++i) {
        const double pos = (i + 0.5) / scale + shift;
        const double begin = std::floor(pos - size / 2.0 + 0.5) + 0.5;
        axis.begin.push_back(static_cast<int>(std::floor(begin)));
        double total = 0.0;
        for (int j = 0; j < size; ++j) {
            total += filter((begin + j - pos) * step);
        }
        for (int j = 0; j < size; ++j) {
            const double x = begin + j;
            const double inside = x < 0.0 ? -x : x >= src ? 2.0 * src - x : x;
            const int at =
                std::clamp(static_cast<int>(std::floor(inside)), 0, src - 1);
            rows[i][at] += filter((x - pos) * step) / total;
        }
        axis.taps = std::max(axis.taps, rows[i].rbegin()->first -
                                            rows[i].begin()->first + 1);
    }
    for (const auto & row : rows) {
        const int first = std::min(row.begin()->first, src - axis.taps);
        axis.first.push_back(first);
        std::vector<int32_t> ints;
        double error = 0.0;
        for (int k = 0; k < axis.taps; ++k) {
            const auto it = row.find(first + k);
            const double want =
                (it == row.end() ? 0.0 : it->second) * (whole ? 16384 : 1) +
                error;
            if (whole) {
                ints.push_back(static_cast<int32_t>(std::lrint(want)));
                error = want - ints.back();
            } else {
                const float v = static_cast<float>(want);
                error = want - static_cast<double>(v);
                axis.weights.push_back(std::bit_cast<uint32_t>(v));
            }
        }
        if (whole) {
            const auto most = std::ranges::max_element(
                ints, {}, [](int32_t v) { return std::abs(v); });
            *most += 16384 - std::accumulate(ints.begin(), ints.end(), 0);
            for (const int32_t v : ints) {
                axis.weights.push_back(static_cast<uint32_t>(v));
            }
        }
    }
    return axis;
}

// How far zimg moves the rows of a resize for a field (0 bottom, 1 top, or -1) and for the
// site of chroma, times 1 - 1 / ratio.
inline double vertical_shift(int field, int64_t location, int subsampling) {
    const double part = 0.5 - 1.0 / (2 << subsampling);
    const double chroma = location == 2 || location == 3   ? part
                          : location == 4 || location == 5 ? -part
                                                           : 0.0;
    return field < 0 ? chroma : (field ? 0.25 : -0.25) + chroma / 2;
}
