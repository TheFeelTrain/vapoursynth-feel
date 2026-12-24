// The tables of DebandDetailMask: vsdeband.deband_detail_mask's blurs and its
// remove_grain. Modes 1 to 24 are ported from zsmooth's src/remove_grain.zig
// (https://github.com/adworacz/zsmooth), Copyright (c) 2024 Austin Dworaczyk
// Wiltshire, modes 25 to 28 from vs-jetpack
// (https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack), Copyright (c)
// 2020 - 2025 Jaded-Encoding-Thaumaturgy. Both MIT licence.

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <vector>

#include "deband_mask.h"

int mask_blur_radius(double sigma) {
    return static_cast<int>(std::ceil(sigma * 6 + 1)) / 2;
}

// zimg gives a kernel of radius r the 2r taps from 1 - r to r, so its blur is
// not quite symmetric. A symmetric one would show in the mask.
std::vector<double> mask_blur_weights(double sigma, bool whole) {
    const int radius = mask_blur_radius(sigma);
    std::vector<double> taps;
    double sum = 0.0;
    for (int i = 1 - radius; i <= radius; ++i) {
        taps.push_back(std::exp(-(i * i) / (2 * sigma * sigma)));
        sum += taps.back();
    }
    if (!whole) {
        return taps;
    }
    // zimg rounds between the passes, so these need whole numbers. Take the set
    // up to 1023 that is closest to the real one, whatever its sum.
    std::vector<double> best;
    double least = std::numeric_limits<double>::infinity();
    for (int peak = 400; peak < 1024; ++peak) {
        std::vector<double> set;
        double total = 0.0;
        for (const double tap : taps) {
            set.push_back(std::nearbyint(tap * peak));
            total += set.back();
        }
        double error = 0.0;
        for (size_t i = 0; i < taps.size(); ++i) {
            error = std::max(error, std::abs(set[i] / total - taps[i] / sum));
        }
        if (error < least) {
            least = error;
            best = std::move(set);
        }
    }
    return best;
}

// `g` has the columns one after the other. `top` is where costs saturate.
static double remove_grain(int mode, const std::array<double, 9> & g,
                           double peak, double top, bool whole) {
    const double c = g[4];
    // The opposite pairs: two diagonals with the vertical one in between, then
    // the horizontal one.
    constexpr std::array<int, 4> kFirst { 0, 3, 6, 1 };
    constexpr std::array<int, 4> kSecond { 8, 5, 2, 7 };
    std::array<double, 4> lo {}, hi {}, sum {};
    for (int i = 0; i < 4; ++i) {
        const double a = g[kFirst[i]];
        const double b = g[kSecond[i]];
        lo[i] = std::min(a, b);
        hi[i] = std::max(a, b);
        sum[i] = a + b;
    }
    const auto mean = [&](double total, int n) {
        const int half = n / 2;
        return whole ? std::floor((total + half) / n) : total / n;
    };
    const auto limit = [&](int i) { return std::clamp(c, lo[i], hi[i]); };
    // The first of the cheapest.
    const auto cheapest = [&](std::initializer_list<int> order, auto cost) {
        return *std::ranges::min_element(order, {}, cost);
    };
    const double corners = sum[0] + sum[2];
    const double sides = sum[1] + sum[3];
    const double range[4] { hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2],
                            hi[3] - lo[3] };

    switch (mode) {
    case 1:
    case 2:
    case 3:
    case 4: {
        std::array<double, 8> a {
            g[0], g[1], g[2], g[3], g[5], g[6], g[7], g[8]
        };
        std::ranges::sort(a);
        return std::clamp(c, a[mode - 1], a[8 - mode]);
    }
    case 5:
    case 6:
    case 7:
    case 8:
    case 9:
        return limit(cheapest({ 3, 1, 2, 0 }, [&](int i) {
            const double change = std::abs(c - limit(i));
            return mode == 5   ? change
                   : mode == 6 ? std::min(change * 2 + range[i], top)
                   : mode == 7 ? change + range[i]
                   : mode == 8 ? std::min(change + range[i] * 2, top)
                               : range[i];
        }));
    case 10:
        return g[cheapest({ 5, 8, 2, 3, 6, 0, 7, 1 },
                          [&](int i) { return std::abs(c - g[i]); })];
    case 11:
    case 12:
        return mean(4 * c + 2 * sides + corners, 16);
    case 13:
    case 14:
    case 15:
    case 16: {
        const int i = cheapest({ 1, 2, 0 }, [&](int k) { return range[k]; });
        return mode < 15
                   ? mean(sum[i], 2)
                   : std::clamp(mean(2 * sum[1] + corners, 8), lo[i], hi[i]);
    }
    case 17: {
        const double l = std::ranges::max(lo);
        const double u = std::ranges::min(hi);
        return std::clamp(c, std::min(l, u), std::max(l, u));
    }
    case 18:
        return limit(cheapest({ 3, 1, 2, 0 }, [&](int i) {
            return std::max(std::abs(c - lo[i]), std::abs(c - hi[i]));
        }));
    case 19:
        return mean(sides + corners, 8);
    case 20:
        return mean(sides + corners + c, 9);
    case 21:
    case 22: {
        const double l = std::ranges::min(sum);
        return std::clamp(c,
                          whole && mode == 21 ? std::floor(l / 2) : mean(l, 2),
                          mean(std::ranges::max(sum), 2));
    }
    case 23:
    case 24: {
        double less = 0.0;
        double more = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double over = c - hi[i];
            const double under = lo[i] - c;
            const bool back = mode == 24;
            less =
                std::max(less, std::min(over, range[i] - (back ? over : 0.0)));
            more = std::max(more,
                            std::min(under, range[i] - (back ? under : 0.0)));
        }
        return c - less + more;
    }
    case 25: {
        double below = peak; // to the nearest neighbour that is not above
        double above = peak;
        for (int i = 0; i < 9; ++i) {
            if (i != 4) {
                below = g[i] > c ? below : std::min(below, c - g[i]);
                above = g[i] < c ? above : std::min(above, g[i] - c);
            }
        }
        const double up = std::min(above / 2, std::max(below - above, 0.0));
        const double down = std::min(below / 2, std::max(above - below, 0.0));
        const double v = std::min(c + up, peak) - down;
        return whole ? std::nearbyint(v) : v;
    }
    case 26:
    case 27:
    case 28: {
        // Neighbours of each other around the centre, then opposite ones.
        constexpr std::array<int, 9> ring { 0, 3, 6, 7, 8, 5, 2, 1, 0 };
        double l = 0.0;
        double u = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 8; ++i) {
            const double a = g[i == 7 && mode == 28 ? 7 : ring[i]];
            const double b = g[ring[i + 1]];
            l = std::max(l, std::min(a, b));
            u = std::min(u, std::max(a, b));
        }
        if (mode != 26) {
            l = std::max(l, std::ranges::max(lo));
            u = std::min(u, std::ranges::min(hi));
        }
        return std::clamp(c, std::min(l, u), std::max(l, u));
    }
    default:
        return c;
    }
}

// Bit 3x + y of an index is the sample in column x and row y. The first half is
// for even lines, because modes 13 to 16 only change every other line. Two float
// masks add up to 2 where both are set, and most modes make something else of
// that than of 1. For these the next nine bits say where it is.
std::vector<double> remove_grain_table(int mode, int bits, bool is_float) {
    const double peak = is_float ? 1.0 : (1 << bits) - 1;
    const double top = is_float ? 1.0 : bits > 8 ? 65535.0 : 255.0;
    const bool one = !is_float || mode <= 4 || mode == 17;
    const int cases = 1 << (one ? 9 : 18);
    std::vector<double> table;
    for (int line = 0; line < 2; ++line) {
        const bool skipped = mode >= 13 && mode <= 16 && (mode & 1) == line;
        for (int n = 0; n < cases; ++n) {
            std::array<double, 9> g {};
            for (int i = 0; i < 9; ++i) {
                g[i] = peak * ((n >> i & 1) + (n >> (i + 9) & 1));
            }
            const double v =
                skipped ? g[4] : remove_grain(mode, g, peak, top, !is_float);
            table.push_back(std::clamp(v, 0.0, peak));
        }
    }
    return table;
}
