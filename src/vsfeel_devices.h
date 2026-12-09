#pragma once

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// The device policy table
// ---------------------------------------------------------------------------
//
// One table, first match wins. A row names a vendor (0 matches any), a
// compiler (0 matches any), a set of device spans (empty matches any device of
// the vendor), and the complete tuning profile that combination runs. Put
// specific rows before general ones: the 5060 ids sit inside the Blackwell
// span, so the 5060 row comes first and needs no carve-out. Families come
// before their vendor fallback, and the last row matches everything.
//
// A row lists no gates, a profile lists them all, and there is no overlay or
// merge. Rows whose measurements agreed point at one profile, which is how
// the table says so: Ada, Ampere and the rest of Blackwell share one, while
// the 5060 has its own. Add a family by adding a row before its fallback and
// pointing it at the closest profile, a profile when a part measures
// differently, and a gate by adding a Gates field (environment variable named
// on it), setting it in every profile, and reading it in the filter. Every
// profile sets every field: a missing initializer silently reads false.
//
// Coverage is wider than one row per architecture: a row with no spans covers
// every part of its vendor (all AMD parts on RADV run the 7900 XTX baseline),
// and a row with driver_id 0 applies to any compiler (every NVIDIA row here).
// The default is deliberately not the XTX: an unmeasured part or compiler gets
// the arm that cannot fail badly, and the AMD row names RADV because AMD ships
// a second compiler. Correctness gates are deliberately absent: a lowering
// whose rounding differs from the reference keys on the compiler, not on a
// measurement (vsfeel_is_nvidia in vsfeel.h).
//
// The exact-device cache catalogue is src/vsfeel_cache_sizes.h: hardware data,
// not measured tuning, keyed by exact PCI id.

namespace vsfeel_devices {

// VK_DRIVER_ID_MESA_RADV, named here because this header stays Vulkan-free.
inline constexpr uint32_t kDriverRadv = 3;

// The boolean gates for one measured configuration. A profile sets every
// field; there is no inheritance, so a missing initializer reads false.
struct Gates {
    // VSFEEL_STAGE / VSFEEL_<FILTER>_STAGE
    bool stage = false;
    // VSFEEL_OSTAGE / VSFEEL_<FILTER>_OSTAGE
    bool ostage = false;

    // VSFEEL_GAUSS_HORIZ_LDS
    bool gauss_horiz_lds = false;

    // VSFEEL_NLMEANS_WEIGHT_PRELOAD
    bool nlmeans_weight_preload = false;

    // VSFEEL_NNEDI3_STAGE_FIELD
    bool nnedi3_stage_field = false;

    // VSFEEL_BM3D_PATCH_LDS
    bool bm3d_patch_lds = false;
    // VSFEEL_BM3D_SPLIT_KERNEL
    bool bm3d_split_kernel = false;
    // VSFEEL_BM3D_EST_LDS
    bool bm3d_est_lds = false;
    // VSFEEL_BM3D_MATCH4
    bool bm3d_match4 = false;
};

// A named, complete tuning: the per-part numeric crossover and the gate set.
// Device rows point at these; rows share one when their measurements agreed.
struct Profile {
    // The largest kernel radius the fused GaussBlur path serves; a larger one
    // runs the two-pass kernels. Measured per part: radius 3 on a 7900 XTX,
    // radius 2 on a 2080 Ti. VSFEEL_GAUSS_THRESHOLD overrides it for a sweep.
    uint32_t gauss_large_threshold = 3;
    Gates gates {};
};

// AD10x, GA10x and GB20x except the 5060: the shared patch, the split, the LDS
// estimate and the four-row window item. Ampere measured the pair; Ada and the
// 5090 (GB202) report the same.
inline constexpr Profile kAmpereAdaBlackwell {
    .gauss_large_threshold = 3,
    .gates = {
        .stage = true,
        .ostage = true,
        .gauss_horiz_lds = true,
        .nlmeans_weight_preload = true,
        .nnedi3_stage_field = true,
        .bm3d_patch_lds = true,
        .bm3d_split_kernel = true,
        .bm3d_est_lds = true,
        .bm3d_match4 = true,
    },
};

// GB206 consumer 5060 parts: the register patch measured +7.2% on the 5060
// Laptop (237.5 -> 254.5 fps, 1080p f32, ABBA n=12), the opposite of GB202;
// the split still wins, with neither child. notes/BM3D.md.
inline constexpr Profile kBlackwell5060 {
    .gauss_large_threshold = 3,
    .gates = {
        .stage = true,
        .ostage = true,
        .gauss_horiz_lds = true,
        .nlmeans_weight_preload = true,
        .nnedi3_stage_field = true,
        .bm3d_patch_lds = false,
        .bm3d_split_kernel = true,
        .bm3d_est_lds = false,
        .bm3d_match4 = false,
    },
};

// TU10x and TU11x (GTX 16 / RTX 20) on a 2080 Ti (TU102, 1080p u16): every
// staging copy lost (Gauss -18.3% in and -27.0% out, NLMeans -5.0%, NNEDI3
// -3.5%, Bilateral -1.9%), so both staging gates are off. BM3D takes the
// register patch with the split and the LDS estimate; the fused crossover is
// radius 2. notes/BM3D.md, notes/GAUSSBLUR.md.
inline constexpr Profile kTuring {
    .gauss_large_threshold = 2,
    .gates = {
        .stage = false,
        .ostage = false,
        .gauss_horiz_lds = true,
        .nlmeans_weight_preload = true,
        .nnedi3_stage_field = true,
        .bm3d_patch_lds = false,
        .bm3d_split_kernel = true,
        .bm3d_est_lds = true,
        .bm3d_match4 = false,
    },
};

// Any unmeasured NVIDIA part: the conservative pair, the shared patch and the
// split with neither child.
inline constexpr Profile kNvidiaConservative {
    .gauss_large_threshold = 3,
    .gates = {
        .stage = true,
        .ostage = true,
        .gauss_horiz_lds = true,
        .nlmeans_weight_preload = true,
        .nnedi3_stage_field = true,
        .bm3d_patch_lds = true,
        .bm3d_split_kernel = true,
        .bm3d_est_lds = false,
        .bm3d_match4 = false,
    },
};

// AMD on RADV, the compiler every AMD measurement was taken with: the 7900
// XTX baseline, every gate off, crossover 3.
inline constexpr Profile kAmdRadv {
    .gauss_large_threshold = 3,
    .gates = {
        .stage = false,
        .ostage = false,
        .gauss_horiz_lds = false,
        .nlmeans_weight_preload = false,
        .nnedi3_stage_field = false,
        .bm3d_patch_lds = false,
        .bm3d_split_kernel = false,
        .bm3d_est_lds = false,
        .bm3d_match4 = false,
    },
};

// No row matched: an unmeasured vendor, or a part whose row names a compiler
// this machine is not running. The conservative pair is the safe arm.
inline constexpr Profile kUnmeasured {
    .gauss_large_threshold = 3,
    .gates = {
        .stage = false,
        .ostage = false,
        .gauss_horiz_lds = false,
        .nlmeans_weight_preload = false,
        .nnedi3_stage_field = false,
        .bm3d_patch_lds = true,
        .bm3d_split_kernel = true,
        .bm3d_est_lds = false,
        .bm3d_match4 = false,
    },
};

struct Range {
    uint32_t lo = 0;
    uint32_t hi = 0;
};

// A matching row: which parts it covers and the profile they run. Spans are
// inclusive; an empty list matches any device of the row's vendor.
struct Device {
    // Row name, printed in the creation banner and used in a bug report.
    const char * name = "";
    // PCI vendor id; 0 matches any vendor (only the last row uses it).
    uint32_t vendor = 0;
    // Vulkan driverID the profile was measured with; 0 matches any compiler.
    uint32_t driver_id = 0;
    // Inclusive PCI device spans; an empty list matches any device of the row's
    // vendor. Unused entries stay { 0, 0 }; device id 0 is not a real part,
    // so it cannot collide with a span. Widen the array if a family ever
    // needs more than three spans.
    Range ranges[3] {};
    // The complete configuration this row selects.
    const Profile * profile = nullptr;
};

// First match wins: specific rows before general ones, families before their
// vendor fallback, the catch-all last.
inline constexpr Device kDevices[] = {
    {
        // GB206 consumer 5060 ids, any compiler: 0x2d04/0x2d05 are the 5060
        // Ti and 5060, 0x2d19/0x2d59 the 5060 Laptop. Inside the Blackwell
        // span below, so listed first. Unmeasured GB206 RTX PRO ids keep the
        // family profile.
        .name = "RTX 5060",
        .vendor = 0x10de,
        .ranges = { { 0x2d04, 0x2d05 },
                    { 0x2d19, 0x2d19 },
                    { 0x2d59, 0x2d59 } },
        .profile = &kBlackwell5060,
    },
    {
        // GB20x (RTX 50), any compiler: the 5090 (GB202) measured the
        // Ada-like pair, and the unmeasured GB205/GB207 ids keep it.
        .name = "Blackwell",
        .vendor = 0x10de,
        .ranges = { { 0x2b00, 0x2fff } },
        .profile = &kAmpereAdaBlackwell,
    },
    {
        // AD10x (RTX 40), any compiler.
        .name = "Ada",
        .vendor = 0x10de,
        .ranges = { { 0x2600, 0x28ff } },
        .profile = &kAmpereAdaBlackwell,
    },
    {
        // GA102/103, GA104 and GA106/107, any compiler. Hopper's ids
        // (0x2321-0x2340) sit between the spans and take the vendor fallback.
        .name = "Ampere",
        .vendor = 0x10de,
        .ranges = { { 0x2200, 0x223f },
                    { 0x2480, 0x24bf },
                    { 0x2500, 0x25bf } },
        .profile = &kAmpereAdaBlackwell,
    },
    {
        // TU10x and TU11x (GTX 16 / RTX 20), any compiler.
        .name = "Turing",
        .vendor = 0x10de,
        .ranges = { { 0x1e00, 0x1fff }, { 0x2180, 0x21ff } },
        .profile = &kTuring,
    },
    {
        // Every AMD part on RADV: the XTX baseline is the only AMD
        // measurement. Another AMD compiler does not match and falls through
        // to the default.
        .name = "AMD RADV 7900 XTX baseline",
        .vendor = 0x1002,
        .driver_id = kDriverRadv,
        .profile = &kAmdRadv,
    },
    {
        // Hopper, Pascal, Maxwell, and any future arch before it has a row,
        // any compiler. Unmeasured, so the conservative profile.
        .name = "unlisted NVIDIA",
        .vendor = 0x10de,
        .profile = &kNvidiaConservative,
    },
    {
        // No row matched: an unmeasured vendor, or a part whose row names a
        // compiler this machine is not running.
        .name = "unmeasured",
        .profile = &kUnmeasured,
    },
};

namespace detail {

constexpr bool in_range(const Device & row, uint32_t device) {
    if (row.ranges[0].lo == 0 && row.ranges[0].hi == 0) {
        return true;
    }
    for (const Range & range : row.ranges) {
        if (range.lo == 0 && range.hi == 0) {
            break;
        }
        if (device >= range.lo && device <= range.hi) {
            return true;
        }
    }
    return false;
}

template <size_t N> constexpr bool profiles_present(const Device (&rows)[N]) {
    for (const Device & row : rows) {
        if (row.profile == nullptr) {
            return false;
        }
    }
    return true;
}

} // namespace detail

// The row that owns this (vendor, device, compiler): the first row whose
// vendor, compiler and spans all match.
constexpr const Device & device_for(uint32_t vendor, uint32_t device,
                                    uint32_t driver) {
    for (const Device & row : kDevices) {
        if (row.vendor != 0 && row.vendor != vendor) {
            continue;
        }
        if (row.driver_id != 0 && row.driver_id != driver) {
            continue;
        }
        if (detail::in_range(row, device)) {
            return row;
        }
    }
    return kDevices[sizeof(kDevices) / sizeof(kDevices[0]) - 1];
}

static_assert(detail::profiles_present(kDevices),
              "every device row must name a profile");
static_assert(
    kDevices[sizeof(kDevices) / sizeof(kDevices[0]) - 1].vendor == 0 &&
        kDevices[sizeof(kDevices) / sizeof(kDevices[0]) - 1].driver_id == 0 &&
        kDevices[sizeof(kDevices) / sizeof(kDevices[0]) - 1].ranges[0].lo ==
            0 &&
        kDevices[sizeof(kDevices) / sizeof(kDevices[0]) - 1].ranges[0].hi == 0,
    "the last device row must be the catch-all default");

} // namespace vsfeel_devices
