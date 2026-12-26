#pragma once

#include <bit>
#include <cstdint>

// a * b + c with a single rounding. That is what std::fma is for, but MinGW's fmaf is
// one ulp off for about a third of all values.
//
// As a double the product of two floats is exact. Their sum with c may not be, and then
// rounding it twice goes wrong if the first rounding ends on a tie of the second. So
// the first one rounds to odd, which cannot end on a tie (Boldo and Melquiond,
// "Emulation of a FMA and Correctly Rounded Sums: Proved Algorithms Using Rounding to
// Odd").
inline float fused(float a, float b, float c) {
    const double product = static_cast<double>(a) * b;
    const double sum = product + c;
    const double part = sum - product;
    const double error = (product - (sum - part)) + (c - part);
    auto bits = std::bit_cast<int64_t>(sum);
    if ((error < 0.0 || error > 0.0) && !(bits & 1)) { // neither for NaN
        bits += (error > 0.0) == (sum > 0.0) ? 1 : -1;
    }
    return static_cast<float>(std::bit_cast<double>(bits));
}
