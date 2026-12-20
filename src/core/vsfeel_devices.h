#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// ---------------------------------------------------------------------------
// The device policy table
// ---------------------------------------------------------------------------
//
// One table, first match wins. A row names a vendor (0 matches any), a
// compiler (0 matches any), the device spans it covers (an empty span matches
// any device of the vendor), and the complete tuning profile that combination
// runs. Put specific rows before their general families, families before their
// vendor fallback, and the last row matches everything.
//
// A row lists no gates, a profile lists them all, and there is no overlay or
// merge. Rows whose measurements agreed point at one profile, which is how
// the table says so: Ada, Ampere and all of Blackwell share one, while Turing
// has its own. Add a family by adding a row before its fallback and
// pointing it at the closest profile, a profile when a part measures
// differently, and a gate by adding a Gates field (environment variable named
// on it), setting it in every profile, and reading it in the filter. Every
// profile sets every field: Gates carries no default member initializers, and
// the scoped -Wmissing-field-initializers below reports an omitted one at build
// time (an error under VSFEEL_WERROR), so a new gate cannot silently read
// false. The table itself is checked at build time too: every span is a real
// range, the last row is the catch-all, and the static_asserts at the bottom
// route a set of known parts exactly as measured.
//
// A filter asks vsfeel_resolve_device() (vsfeel.h) for its row's profile
// with the VSFEEL_* overrides applied, copies the values it needs at creation,
// and never reads a policy gate from the environment or tests a vendor or
// device id itself.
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
// The exact-device cache catalogue is vsfeel_cache_sizes.h: hardware data,
// not measured tuning, keyed by exact PCI id.

namespace vsfeel_devices {

// VK_DRIVER_ID_MESA_RADV, named here because this header stays Vulkan-free.
inline constexpr uint32_t kDriverRadv = 3;

// The table below is the one place a missing initializer has to be loud, and
// the build disables this warning for the Vulkan/VapourSynth designated
// initializers elsewhere, so it is re-enabled for just these declarations.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic warning "-Wmissing-field-initializers"
#endif

// The boolean gates for one measured configuration. A profile sets every
// field; there is no inheritance, so a field left out is a build-time warning
// rather than a silent false.
struct Gates {
    // VSFEEL_STAGE / VSFEEL_<FILTER>_STAGE
    bool stage;
    // VSFEEL_OSTAGE / VSFEEL_<FILTER>_OSTAGE
    bool ostage;

    // VSFEEL_GAUSS_HORIZ_LDS
    bool gauss_horiz_lds;

    // VSFEEL_NLMEANS_WEIGHT_PRELOAD
    bool nlmeans_weight_preload;

    // VSFEEL_NNEDI3_STAGE_FIELD
    bool nnedi3_stage_field;

    // VSFEEL_BM3D_PATCH_LDS
    bool bm3d_patch_lds;
    // VSFEEL_BM3D_SPLIT_KERNEL
    bool bm3d_split_kernel;
    // VSFEEL_BM3D_EST_LDS
    bool bm3d_est_lds;
    // VSFEEL_BM3D_MATCH4
    bool bm3d_match4;

    // VSFEEL_WNNM_MATCH_COH / VSFEEL_WNNM_NOCOH: the temporal matcher packs
    // four references (four 32-lane cohorts) per workgroup. +10.7% on an RTX
    // 3060, -1.6% on the 7900 XTX, so on for the NVIDIA profiles only.
    bool wnnm_match_coh;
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

// AD10x, GA10x and all GB20x including the GB206 5060: the shared patch, the
// split, the LDS estimate and the four-row window item. Ampere measured the
// pair; Ada, the 5090 (GB202) and the 5060 (GB206) report the same.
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
        .wnnm_match_coh = true,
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
        .wnnm_match_coh = true,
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
        .wnnm_match_coh = true,
    },
};

// AMD on RADV, the compiler every AMD measurement was taken with: the 7900
// XTX baseline, staging and estimate gates off, the shared patch with the
// four-row window item, crossover 3.
inline constexpr Profile kAmdRadv {
    .gauss_large_threshold = 3,
    .gates = {
        .stage = false,
        .ostage = false,
        .gauss_horiz_lds = false,
        .nlmeans_weight_preload = false,
        .nnedi3_stage_field = false,
        .bm3d_patch_lds = true,
        .bm3d_split_kernel = false,
        .bm3d_est_lds = false,
        .bm3d_match4 = true,
        .wnnm_match_coh = false,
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
        .wnnm_match_coh = false,
    },
};

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

struct Range {
    uint32_t lo = 0;
    uint32_t hi = 0;
};

// The PCI device spans of one family, named so a row can carry any number of
// them. An empty span matches any device of the row's vendor, so a vendor-wide
// row needs no range at all; device id 0 is not a real part, which is what the
// validation below relies on to catch a placeholder left in the table.
inline constexpr Range kBlackwellRanges[] = {
    { 0x2b00, 0x2fff },
};
inline constexpr Range kAdaRanges[] = {
    { 0x2600, 0x28ff },
};
inline constexpr Range kAmpereRanges[] = {
    { 0x2200, 0x223f },
    { 0x2480, 0x24bf },
    { 0x2500, 0x25bf },
};
inline constexpr Range kTuringRanges[] = {
    { 0x1e00, 0x1fff },
    { 0x2180, 0x21ff },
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
    // Inclusive PCI device spans; an empty span matches any device of the row's
    // vendor.
    std::span<const Range> ranges {};
    // The complete configuration this row selects.
    const Profile * profile = nullptr;
};

// First match wins: specific rows before general ones, families before their
// vendor fallback, the catch-all last.
inline constexpr Device kDevices[] = {
    {
        // GB20x (RTX 50), any compiler: the 5090 (GB202) measured the
        // Ada-like pair, the 5060 (GB206) measured the shared-patch item pair,
        // and the unmeasured GB205/GB207 ids keep it.
        .name = "Blackwell",
        .vendor = 0x10de,
        .ranges = kBlackwellRanges,
        .profile = &kAmpereAdaBlackwell,
    },
    {
        // AD10x (RTX 40), any compiler.
        .name = "Ada",
        .vendor = 0x10de,
        .ranges = kAdaRanges,
        .profile = &kAmpereAdaBlackwell,
    },
    {
        // GA102/103, GA104 and GA106/107, any compiler. Hopper's ids
        // (0x2321-0x2340) sit between the spans and take the vendor fallback.
        .name = "Ampere",
        .vendor = 0x10de,
        .ranges = kAmpereRanges,
        .profile = &kAmpereAdaBlackwell,
    },
    {
        // TU10x and TU11x (GTX 16 / RTX 20), any compiler.
        .name = "Turing",
        .vendor = 0x10de,
        .ranges = kTuringRanges,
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

inline constexpr size_t kDeviceRowCount =
    sizeof(kDevices) / sizeof(kDevices[0]);

namespace detail {

constexpr bool in_range(const Device & row, uint32_t device) {
    if (row.ranges.empty()) {
        return true;
    }
    for (const Range & range : row.ranges) {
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

// Every span is a real, non-empty device range: a zero bound is a placeholder
// left in the table, not a part, since PCI device ids are non-zero.
template <size_t N> constexpr bool ranges_valid(const Device (&rows)[N]) {
    for (const Device & row : rows) {
        for (const Range & range : row.ranges) {
            if (range.lo == 0 || range.lo > range.hi) {
                return false;
            }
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
    return kDevices[kDeviceRowCount - 1];
}

static_assert(detail::profiles_present(kDevices),
              "every device row must name a profile");
static_assert(detail::ranges_valid(kDevices),
              "every device span must satisfy 0 < lo <= hi");
static_assert(kDevices[kDeviceRowCount - 1].vendor == 0 &&
                  kDevices[kDeviceRowCount - 1].driver_id == 0 &&
                  kDevices[kDeviceRowCount - 1].ranges.empty(),
              "the last device row must be the catch-all default");

// The routing is what the row order encodes, so it is asserted here and every
// build is the table's regression test.
static_assert(device_for(0x10de, 0x2d04, 0).profile == &kAmpereAdaBlackwell &&
                  device_for(0x10de, 0x2d05, 0).profile ==
                      &kAmpereAdaBlackwell &&
                  device_for(0x10de, 0x2d19, 0).profile ==
                      &kAmpereAdaBlackwell &&
                  device_for(0x10de, 0x2d59, 0).profile == &kAmpereAdaBlackwell,
              "the GB206 5060 ids must take the shared Blackwell profile");
static_assert(device_for(0x10de, 0x2b85, 0).profile == &kAmpereAdaBlackwell,
              "a Blackwell part (5090) must take the shared family profile");
static_assert(device_for(0x10de, 0x2325, 0).profile == &kNvidiaConservative,
              "a Hopper id between the Ampere spans must take the vendor "
              "fallback");
static_assert(device_for(0x10de, 0x2204, 0).profile->gates.wnnm_match_coh &&
                  device_for(0x10de, 0x2684, 0).profile->gates.wnnm_match_coh &&
                  device_for(0x10de, 0x2b85, 0).profile->gates.wnnm_match_coh &&
                  device_for(0x10de, 0x1f08, 0).profile->gates.wnnm_match_coh &&
                  device_for(0x10de, 0x1401, 0).profile->gates.wnnm_match_coh &&
                  !device_for(0x1002, 0x744c, kDriverRadv)
                       .profile->gates.wnnm_match_coh &&
                  !device_for(0x1002, 0x744c, 0).profile->gates.wnnm_match_coh,
              "WNNM's cohort matcher must default on for NVIDIA and off for "
              "AMD RADV and unmeasured parts");
static_assert(device_for(0x1002, 0x744c, kDriverRadv).profile == &kAmdRadv,
              "AMD on RADV must take the 7900 XTX baseline");
static_assert(device_for(0x1002, 0x744c, 0).profile == &kUnmeasured,
              "AMD on another compiler must not inherit the RADV measurement");
static_assert(device_for(0x8086, 0x56a0, 0).profile == &kUnmeasured,
              "an unmeasured vendor must take the default profile");

// The matched row's profile, by value, with every VSFEEL_* override applied.
// Defined in vsfeel.cpp: the overrides are read through the environment helpers
// and the identity seam there, so this header stays policy data.
struct ResolvedDevice {
    // Row name, printed in the creation banner and used in a bug report.
    const char * name = "";
    // The row's complete tuning with the overrides applied.
    Profile profile {};
};

ResolvedDevice resolve_device(uint32_t vendor, uint32_t device,
                              uint32_t driver);

} // namespace vsfeel_devices
