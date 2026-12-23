#pragma once

#include <cstdint>

// Measured speed choices per GPU. A Tuning starts with what is safe on a part
// nobody has measured, and tuning_for() lists what each GPU family changes.
// Filters call vsfeel_tuning() (vsfeel.h), which also applies the VSFEEL_*
// overrides. Anything a GPU needs for correct output does not belong here.

namespace vsfeel_devices {

// VK_DRIVER_ID_MESA_RADV, named here because this header stays Vulkan-free.
inline constexpr uint32_t kDriverRadv = 3;

struct Tuning {
    // Printed in the creation banner, for bug reports.
    const char * name = "unmeasured";

    // Copy each input plane to private VRAM before reading it, and write each
    // output plane there before copying it out.
    bool stage = false;
    bool ostage = false;

    // Largest radius GaussBlur serves in one pass; above it two passes run.
    int gauss_large_threshold = 80;

    bool nlmeans_weight_preload = false;
    bool nnedi3_stage_field = false;

    bool bm3d_patch_lds = true;
    bool bm3d_split_kernel = true;
    bool bm3d_est_lds = false; // only with bm3d_split_kernel
    bool bm3d_match4 = false;

    bool wnnm_match_coh = false;
    // Largest spatial search window, in samples, that WNNM stages once per
    // 32-lane subgroup; 128 threads share a larger one.
    int wnnm_lane_window = 1024;

    // DFTTest's own copy of its source planes, which it reads once per frame.
    bool dfttest_stage = false;
};

// TU10x and TU11x: GTX 16 and RTX 20.
constexpr bool is_turing(uint32_t device) {
    return (device >= 0x1e00 && device <= 0x1fff) ||
           (device >= 0x2180 && device <= 0x21ff);
}

// GA10x, AD10x and GB20x: RTX 30, 40 and 50. Hopper (0x2321-0x2340) sits in
// the first gap and is unmeasured.
constexpr bool is_ampere_ada_blackwell(uint32_t device) {
    return (device >= 0x2200 && device <= 0x223f) ||
           (device >= 0x2480 && device <= 0x24bf) ||
           (device >= 0x2500 && device <= 0x25bf) ||
           (device >= 0x2600 && device <= 0x28ff) ||
           (device >= 0x2b00 && device <= 0x2fff);
}

// The chips of the RTX 5090 and of the RTX 5070 and 5070 Ti Laptop.
constexpr bool is_gb202_or_gb205(uint32_t device) {
    return (device >= 0x2b80 && device <= 0x2bff) ||
           (device >= 0x2f00 && device <= 0x2fff);
}

constexpr Tuning tuning_for(uint32_t vendor, uint32_t device, uint32_t driver) {
    Tuning t;
    if (vendor == 0x1002 && driver == kDriverRadv) {
        // Measured on a 7900 XTX. Another AMD driver compiles the kernels
        // differently, so it stays unmeasured.
        t.name = "AMD RADV 7900 XTX baseline";
        t.bm3d_split_kernel = false;
        t.bm3d_match4 = true;
    } else if (vendor == 0x10de) {
        // Reading a core plane in place is 1.2x-5.7x slower than a private
        // copy (RTX 5060); the cohorts are +10.7% (RTX 3060, notes/WNNM.md).
        t.name = "unlisted NVIDIA";
        t.stage = true;
        t.ostage = true;
        // Two passes overtake one near a radius of 40 (RTX 5070 Ti Laptop).
        t.gauss_large_threshold = 40;
        t.nlmeans_weight_preload = true;
        t.nnedi3_stage_field = true;
        t.wnnm_match_coh = true;
        t.dfttest_stage = true;
        if (is_turing(device)) {
            // Measured on a 2080 Ti, where every staging copy lost: GaussBlur
            // 18% in and 27% out, the others 2-5%. notes/BM3D.md and
            // notes/GAUSSBLUR.md have the rest.
            t.name = "Turing";
            t.stage = false;
            t.ostage = false;
            t.dfttest_stage = false;
            t.bm3d_patch_lds = false;
            t.bm3d_est_lds = true;
        } else if (is_ampere_ada_blackwell(device)) {
            // Measured on all three generations; one set of values since they
            // agreed (notes/BM3D.md). WNNM's window is from Blackwell only.
            t.name = "Ampere/Ada/Blackwell";
            t.bm3d_est_lds = true;
            t.bm3d_match4 = true;
            t.wnnm_lane_window = 4096;
            if (is_gb202_or_gb205(device)) {
                // Reading in place was cheaper there even for a frame fresh
                // from an upload: 5-22% on a 5090, 2-6% on a 5070 Ti Laptop.
                t.dfttest_stage = false;
            }
        }
    }
    return t;
}

// A few real parts, so a wrong id range fails the build.
static_assert(tuning_for(0x10de, 0x2b85, 0).bm3d_match4, "RTX 5090");
static_assert(tuning_for(0x10de, 0x2d05, 0).bm3d_match4, "RTX 5060");
static_assert(!tuning_for(0x10de, 0x2b85, 0).dfttest_stage &&
                  tuning_for(0x10de, 0x2d05, 0).dfttest_stage,
              "DFTTest's copy is off only where it measured as a loss");
static_assert(tuning_for(0x10de, 0x2684, 0).bm3d_match4, "RTX 4090");
static_assert(tuning_for(0x10de, 0x2204, 0).bm3d_match4, "RTX 3090");
static_assert(!tuning_for(0x10de, 0x1e07, 0).stage, "RTX 2080 Ti");
static_assert(!tuning_for(0x10de, 0x2184, 0).stage, "GTX 1660");
static_assert(tuning_for(0x10de, 0x2330, 0).stage &&
                  !tuning_for(0x10de, 0x2330, 0).bm3d_est_lds,
              "H100 takes the unlisted NVIDIA values");
static_assert(!tuning_for(0x1002, 0x744c, kDriverRadv).bm3d_split_kernel &&
                  tuning_for(0x1002, 0x744c, 0).bm3d_split_kernel,
              "RX 7900 XTX values are for RADV only");

} // namespace vsfeel_devices
