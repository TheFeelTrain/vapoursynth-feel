#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// Per-device data: the policy table and the cache-size table
// ---------------------------------------------------------------------------
//
// This file is data. The seams that apply the test overrides and the accessors
// filters call (vsfeel_gpu_policy, vsfeel_gpu_gates, vsfeel_is_nvidia,
// vsfeel_gpu_llc_bytes) live in vsfeel.h.
//
// Policy: one complete row per measured part family. A row is matched on
// vendor, its device-id ranges, and the compiler (Vulkan driverID) its values
// were measured with; 0 matches any compiler. There is no overlay and no merge:
// a row lists every gate and threshold, so reading one row answers the whole
// question.
// kFamilies holds the ranged rows, kVendors the range-less rows that cover a
// whole vendor, and kDefault the conservative set for a part or compiler that
// no row measured. A row naming a compiler beats an any-compiler row, and the
// ranged rows of one (vendor, compiler) must not overlap; the compile-time
// checks under the policy table enforce both rules and that the vendor-wide
// gates agree within a vendor.
//
// The default is deliberately not the RX 7900 XTX: an unmeasured part or
// compiler gets the arm that cannot fail badly. AMD on RADV, the one measured
// AMD compiler, carries the XTX baseline, and another AMD compiler (Adrenalin/
// LLPC, AMDVLK) falls through to the default.
//
// Add a family by copying the closest row and changing what its measurement
// moved, and a gate by adding a field to Gates (the environment variable is
// named on it), setting it in every row, and reading it in the filter.
//
// Correctness gates are deliberately absent: a lowering whose rounding differs
// from the reference keys on the compiler, not on a measurement
// (vsfeel_is_nvidia in vsfeel.h).
//
// Cache sizes are a different kind of data: published figures, not a
// measurement, and keyed by exact PCI id rather than by family.

namespace vsfeel_devices {

// VK_DRIVER_ID_MESA_RADV, named here because this header stays Vulkan-free.
inline constexpr uint32_t kDriverRadv = 3;

// A per-row boolean default, and only that: a gate chooses between measured
// arms. A numeric value that does the same is a Policy field beside it
// (gauss_large_threshold); cache sizes are the separate table below, because
// they are published figures rather than a measurement.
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

struct Range {
    uint32_t lo = 0;
    uint32_t hi = 0;
};

struct Policy {
    // Names the row in the creation banner and in a bug report.
    const char * name = "";
    // PCI vendor id the row belongs to.
    uint32_t vendor = 0;
    // Vulkan driverID the row's values were measured with; 0 matches any. A
    // measurement taken on one compiler must not apply to a part running
    // another, which is why the AMD row names RADV; the NVIDIA rows stay at 0,
    // as the arch rules they replaced did.
    uint32_t driver_id = 0;
    // PCI device ids this row matches, inclusive and terminated by a { 0, 0 }
    // entry; only kFamilies uses them. Device id 0 is not a real part, so the
    // terminator cannot collide with a range. Widen the array if a family ever
    // needs more than three spans.
    Range ranges[3] {};
    // The largest kernel radius the fused GaussBlur path serves; a larger one
    // runs the two-pass kernels. Measured per part, so it is a row value and
    // not a constant: radius 3 on an RX 7900 XTX, radius 2 on a 2080 Ti.
    // VSFEEL_GAUSS_THRESHOLD overrides it for a sweep. Creation-time only.
    uint32_t gauss_large_threshold = 3;
    // The complete gate configuration for this part.
    Gates gates {};
};

// Ranged rows. A compiler-specific row beats an any-compiler row, so array
// order never decides a match; the spans of one (vendor, compiler) must not
// overlap.
inline constexpr Policy kFamilies[] = {
    {
        // GB20x (RTX 50). The register patch measured +7.2% here (GB206,
        // 1080p f32), the opposite of Ada; the split still wins. History:
        // notes/BM3D.md.
        .name = "Blackwell",
        .vendor = 0x10de,
        .driver_id = 0,
        .ranges = { { 0x2b00, 0x2fff } },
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
    },
    {
        // AD10x (RTX 40). Ampere measured the whole pair and Ada answers the
        // same way: shared patch, split, LDS estimate, four-row window item.
        .name = "Ada",
        .vendor = 0x10de,
        .driver_id = 0,
        .ranges = { { 0x2600, 0x28ff } },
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
    },
    {
        // GA102/103, GA104 and GA106/107. Hopper's ids (0x2321-0x2340) sit
        // between the ranges and take the vendor row.
        .name = "Ampere",
        .vendor = 0x10de,
        .driver_id = 0,
        .ranges = {
            { 0x2200, 0x223f },
            { 0x2480, 0x24bf },
            { 0x2500, 0x25bf },
        },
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
    },
    {
        // TU10x and TU11x (GTX 16 / RTX 20), measured on a 2080 Ti (TU102,
        // 1080p u16): every staging copy measured a loss (Gauss -18.3% in and
        // -27.0% out, NLMeans -5.0%, NNEDI3 -3.5%, Bilateral -1.9%), so both
        // gates are off and no longer vendor-wide. BM3D takes Ampere's pair
        // (+11.1% registers, +38.5% LDS estimate) and the fused GaussBlur
        // crossover is radius 2. notes/BM3D.md, notes/GAUSSBLUR.md.
        .name = "Turing",
        .vendor = 0x10de,
        .driver_id = 0,
        .ranges = { { 0x1e00, 0x1fff }, { 0x2180, 0x21ff } },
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
    },
};

// Range-less rows, one per vendor, tried when no ranged row matched.
inline constexpr Policy kVendors[] = {
    {
        // AMD's measurements were all taken on RADV/ACO. The values are the
        // RX 7900 XTX baseline (every gate off), and any AMD part on RADV
        // without a row runs it. Another AMD compiler does not match and gets
        // the conservative default.
        .name = "AMD RADV 7900 XTX baseline",
        .vendor = 0x1002,
        .driver_id = kDriverRadv,
        .gauss_large_threshold = 3,
        .gates = {},
    },
    {
        // Hopper, Pascal, Maxwell, and any future arch before it has a row.
        // Unmeasured, so the conservative pair.
        .name = "unlisted NVIDIA",
        .vendor = 0x10de,
        .driver_id = 0,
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
    },
};

// No row matched: an unmeasured vendor, or a part whose row names a compiler
// this machine is not running. The conservative pair is the safe arm, not a
// measurement: the shared patch and the split, neither child.
inline constexpr Policy kDefault {
    .name = "unmeasured",
    .vendor = 0,
    .driver_id = 0,
    .ranges = {},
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

namespace detail {

constexpr bool in_range(const Policy & policy, uint32_t device) {
    for (const Range & range : policy.ranges) {
        if (range.lo == 0 && range.hi == 0) {
            break;
        }
        if (device >= range.lo && device <= range.hi) {
            return true;
        }
    }
    return false;
}

// A compiler-specific row wins; an any-compiler row is only remembered, so a
// generic row earlier in the array cannot shadow a specific one.
constexpr const Policy * find_ranged(uint32_t vendor, uint32_t driver,
                                     uint32_t device) {
    const Policy * generic = nullptr;
    for (const Policy & policy : kFamilies) {
        if (policy.vendor != vendor) {
            continue;
        }
        if (policy.driver_id != 0) {
            if (policy.driver_id == driver && in_range(policy, device)) {
                return &policy;
            }
        } else if (generic == nullptr && in_range(policy, device)) {
            generic = &policy;
        }
    }
    return generic;
}

constexpr const Policy * find_vendor(uint32_t vendor, uint32_t driver) {
    const Policy * generic = nullptr;
    for (const Policy & policy : kVendors) {
        if (policy.vendor != vendor) {
            continue;
        }
        if (policy.driver_id != 0) {
            if (policy.driver_id == driver) {
                return &policy;
            }
        } else if (generic == nullptr) {
            generic = &policy;
        }
    }
    return generic;
}

} // namespace detail

// The row that owns this (vendor, device, compiler), or kDefault when no row
// measured the part or its compiler.
constexpr const Policy & policy_for(uint32_t vendor, uint32_t device,
                                    uint32_t driver) {
    if (const Policy * policy = detail::find_ranged(vendor, driver, device)) {
        return *policy;
    }
    if (const Policy * policy = detail::find_vendor(vendor, driver)) {
        return *policy;
    }
    return kDefault;
}

namespace detail {

// The gates that are vendor-wide today: measured per vendor, not per part. A
// row that needs a different value means the gate is no longer vendor-wide, so
// take it out of this list in the same edit. Turing is the reason `stage` and
// `ostage` are gone: both lose there while the other NVIDIA rows keep them.
constexpr bool same_vendor_wide(const Gates & a, const Gates & b) {
    return a.gauss_horiz_lds == b.gauss_horiz_lds &&
           a.nlmeans_weight_preload == b.nlmeans_weight_preload &&
           a.nnedi3_stage_field == b.nnedi3_stage_field &&
           a.bm3d_split_kernel == b.bm3d_split_kernel;
}

// Every pair of rows from the two tables, so a family row cannot drift from
// its vendor row either.
template <size_t N, size_t M>
constexpr bool vendor_wide_agree(const Policy (&a)[N], const Policy (&b)[M]) {
    for (const Policy & left : a) {
        for (const Policy & right : b) {
            if (left.vendor == right.vendor &&
                !same_vendor_wide(left.gates, right.gates)) {
                return false;
            }
        }
    }
    return true;
}

template <size_t N> constexpr bool ranges_disjoint(const Policy (&rows)[N]) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            const Policy & a = rows[i];
            const Policy & b = rows[j];
            if (a.vendor != b.vendor || a.driver_id != b.driver_id) {
                continue;
            }
            for (const Range & ra : a.ranges) {
                if (ra.lo == 0 && ra.hi == 0) {
                    break;
                }
                for (const Range & rb : b.ranges) {
                    if (rb.lo == 0 && rb.hi == 0) {
                        break;
                    }
                    if (ra.lo <= rb.hi && rb.lo <= ra.hi) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

template <size_t N> constexpr bool no_ranges(const Policy (&rows)[N]) {
    for (const Policy & row : rows) {
        for (const Range & range : row.ranges) {
            if (range.lo != 0 || range.hi != 0) {
                return false;
            }
        }
    }
    return true;
}

} // namespace detail

static_assert(detail::vendor_wide_agree(kFamilies, kFamilies) &&
                  detail::vendor_wide_agree(kFamilies, kVendors) &&
                  detail::vendor_wide_agree(kVendors, kVendors),
              "rows of one vendor disagree on a vendor-wide gate: fix the row, "
              "or take the gate out of detail::same_vendor_wide() if it is no "
              "longer vendor-wide");
static_assert(detail::ranges_disjoint(kFamilies),
              "two family rows claim the same device id: the spans of one "
              "(vendor, compiler) must not overlap");
static_assert(detail::no_ranges(kVendors),
              "a vendor row must not list device ranges; put it in kFamilies");

// ---------------------------------------------------------------------------
// Cache sizes
// ---------------------------------------------------------------------------
//
// A part's last-level cache size in bytes, or 0 when the PCI ids are not in
// the table. Nothing in Vulkan (up to 1.4) reports a cache size, so sizing a
// cache-resident working set keys off the part: the entries are the dies whose
// last level exceeds the 32 MiB a caller can assume, with AMD's Infinity Cache
// (reported as L3 by amdsmi: 96 MiB on a 7900 XTX, whose L2 is 6 MiB) and
// Nvidia's/Intel's L2. Published figures, not measurements; extend it by adding
// rows and keep it to parts with a vendor figure. Creation-time only.
inline uint64_t cache_bytes(uint32_t vendor_id, uint32_t device_id) {
    struct Entry {
        uint32_t vendor;
        uint32_t device;
        uint32_t mib;
    };
    static constexpr std::array<Entry, 92> kTable { {
        { 0x1002, 0x73a1, 128 }, // Navi 21
        { 0x1002, 0x73a2, 128 }, // Navi 21
        { 0x1002, 0x73a3, 128 }, // Navi 21
        { 0x1002, 0x73a5, 128 }, // Navi 21
        { 0x1002, 0x73ab, 128 }, // Navi 21
        { 0x1002, 0x73ae, 128 }, // Navi 21
        { 0x1002, 0x73af, 128 }, // Navi 21
        { 0x1002, 0x73bf, 128 }, // Navi 21
        { 0x1002, 0x73df, 96 },  // Navi 22
        { 0x1002, 0x7448, 96 },  // Navi 31
        { 0x1002, 0x7449, 96 },  // Navi 31
        { 0x1002, 0x744a, 96 },  // Navi 31
        { 0x1002, 0x744b, 96 },  // Navi 31
        { 0x1002, 0x744c, 96 },  // Navi 31
        { 0x1002, 0x745e, 96 },  // Navi 31
        { 0x1002, 0x7460, 64 },  // Navi 32
        { 0x1002, 0x7461, 64 },  // Navi 32
        { 0x1002, 0x7470, 64 },  // Navi 32
        { 0x1002, 0x747e, 64 },  // Navi 32
        { 0x1002, 0x7550, 64 },  // Navi 48
        { 0x1002, 0x7551, 64 },  // Navi 48
        { 0x10de, 0x2681, 96 },  // AD102
        { 0x10de, 0x2684, 96 },  // AD102
        { 0x10de, 0x2685, 96 },  // AD102
        { 0x10de, 0x2689, 96 },  // AD102
        { 0x10de, 0x26af, 96 },  // AD102
        { 0x10de, 0x26b1, 96 },  // AD102
        { 0x10de, 0x26b2, 96 },  // AD102
        { 0x10de, 0x26b3, 96 },  // AD102
        { 0x10de, 0x26b5, 96 },  // AD102
        { 0x10de, 0x26b7, 96 },  // AD102
        { 0x10de, 0x26b8, 96 },  // AD102
        { 0x10de, 0x26b9, 96 },  // AD102
        { 0x10de, 0x26ba, 96 },  // AD102
        { 0x10de, 0x26bb, 96 },  // AD102
        { 0x10de, 0x26f5, 96 },  // AD102
        { 0x10de, 0x2702, 64 },  // AD103
        { 0x10de, 0x2703, 64 },  // AD103
        { 0x10de, 0x2704, 64 },  // AD103
        { 0x10de, 0x2705, 64 },  // AD103
        { 0x10de, 0x2709, 64 },  // AD103
        { 0x10de, 0x2717, 64 },  // AD103
        { 0x10de, 0x2730, 64 },  // AD103
        { 0x10de, 0x2757, 64 },  // AD103
        { 0x10de, 0x2770, 64 },  // AD103
        { 0x10de, 0x2782, 48 },  // AD104
        { 0x10de, 0x2783, 48 },  // AD104
        { 0x10de, 0x2785, 48 },  // AD104
        { 0x10de, 0x2786, 48 },  // AD104
        { 0x10de, 0x2788, 48 },  // AD104
        { 0x10de, 0x27a0, 48 },  // AD104
        { 0x10de, 0x27b0, 48 },  // AD104
        { 0x10de, 0x27b1, 48 },  // AD104
        { 0x10de, 0x27b2, 48 },  // AD104
        { 0x10de, 0x27b6, 48 },  // AD104
        { 0x10de, 0x27b7, 48 },  // AD104
        { 0x10de, 0x27b8, 48 },  // AD104
        { 0x10de, 0x27ba, 48 },  // AD104
        { 0x10de, 0x27bb, 48 },  // AD104
        { 0x10de, 0x27e0, 48 },  // AD104
        { 0x10de, 0x27fa, 48 },  // AD104
        { 0x10de, 0x27fb, 48 },  // AD104
        { 0x10de, 0x2b85, 96 },  // GB202
        { 0x10de, 0x2b87, 96 },  // GB202
        { 0x10de, 0x2b8c, 96 },  // GB202
        { 0x10de, 0x2bb1, 96 },  // GB202
        { 0x10de, 0x2bb2, 96 },  // GB202
        { 0x10de, 0x2bb3, 96 },  // GB202
        { 0x10de, 0x2bb4, 96 },  // GB202
        { 0x10de, 0x2bb5, 96 },  // GB202
        { 0x10de, 0x2bb9, 96 },  // GB202
        { 0x10de, 0x2bbc, 96 },  // GB202
        { 0x10de, 0x2c02, 64 },  // GB203
        { 0x10de, 0x2c05, 64 },  // GB203
        { 0x10de, 0x2c09, 64 },  // GB203
        { 0x10de, 0x2c18, 64 },  // GB203
        { 0x10de, 0x2c19, 64 },  // GB203
        { 0x10de, 0x2c31, 64 },  // GB203
        { 0x10de, 0x2c33, 64 },  // GB203
        { 0x10de, 0x2c34, 64 },  // GB203
        { 0x10de, 0x2c38, 64 },  // GB203
        { 0x10de, 0x2c39, 64 },  // GB203
        { 0x10de, 0x2c3a, 64 },  // GB203
        { 0x10de, 0x2c58, 64 },  // GB203
        { 0x10de, 0x2c59, 64 },  // GB203
        { 0x10de, 0x2c77, 64 },  // GB203
        { 0x10de, 0x2c79, 64 },  // GB203
        { 0x10de, 0x2f04, 48 },  // GB205
        { 0x10de, 0x2f06, 48 },  // GB205
        { 0x10de, 0x2f18, 48 },  // GB205
        { 0x10de, 0x2f38, 48 },  // GB205
        { 0x10de, 0x2f58, 48 },  // GB205
    } };
    for (const Entry & entry : kTable) {
        if (entry.vendor == vendor_id && entry.device == device_id) {
            return static_cast<uint64_t>(entry.mib) << 20;
        }
    }
    return 0;
}

} // namespace vsfeel_devices
