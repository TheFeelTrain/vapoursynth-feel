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
    // output plane there before copying it out. A loss on every GPU measured
    // with VapourSynth R82; VSFEEL_STAGE and VSFEEL_OSTAGE switch it on.
    bool stage = false;
    bool ostage = false;

    // Largest radius GaussBlur serves in one pass; above it two passes run.
    int gauss_large_threshold = 80;
    // Whether that pass loads each weight into a register first. A Radeon 8060S
    // loses up to 22% with it.
    bool gauss_copy_weights = false;

    // The predictor's lanes are neurons with weights of their own instead of
    // pixels: NVIDIA is slow at weights that a whole subgroup shares.
    bool nnedi3_per_neuron = false;
    // The predictor in half on the tensor cores, where the core enabled
    // VK_NV_cooperative_vector. Off because it rounds the network: in u16 it is
    // several codes off on hard edges.
    bool nnedi3_coopvec = false;

    bool bm3d_split_kernel = true;

    // Largest spatial search window, in samples, that WNNM stages once per
    // 32-lane subgroup; 128 threads share a larger one.
    int wnnm_lane_window = 1024;

    // Threads of a Deband workgroup, one per sample, and how many such blocks it
    // covers up to four rounds. A large group keeps more of its samples' taps in
    // the GPU's cache.
    uint32_t deband_x = 32;
    uint32_t deband_y = 8;
    int deband_blocks = 1;
    // The same where a thread computes two neighbours: a 16-bit clip, up to two rounds.
    uint32_t deband_pair_x = 32;
    uint32_t deband_pair_y = 8;
    // Rounds times radius from which a Deband group copies the samples it taps to
    // shared memory first, for 16-bit and for 32-bit clips. Up to 16, which is how far
    // the copy reaches, so 17 is never.
    float deband_tile = 17.0f;
    float deband_tile_f32 = 17.0f;
    // Whether Deband's other kernels declare shared memory as well, which they don't
    // use. The GPU then divides its cache in another way.
    bool deband_shared = false;

    // Whether Deblock's threads walk down strips of the picture instead of taking an
    // 8x8 block each.
    bool deblock_strips = false;
};

constexpr Tuning tuning_for(uint32_t vendor, uint32_t driver, uint32_t warps) {
    Tuning t;
    if (vendor == 0x1002 && driver == kDriverRadv) {
        // Measured on a 7900 XTX. Another AMD driver compiles the kernels
        // differently, so it stays unmeasured.
        t.name = "AMD RADV 7900 XTX baseline";
        t.bm3d_split_kernel = false;
        // 1.4x faster than 32x8 at four rounds (Radeon 8060S).
        t.deband_x = t.deband_pair_x = 16;
        t.deband_y = t.deband_pair_y = 64;
        // 1.04x at the defaults on a Radeon 8060S, 1.27x on an 860M. 16 bit loses.
        t.deband_tile_f32 = 10.0f;
    } else if (vendor == 0x10de) {
        t.name = "NVIDIA";
        // Two passes overtake one near a radius of 40 (RTX 5070 Ti Laptop).
        t.gauss_large_threshold = 40;
        t.gauss_copy_weights = true;
        t.nnedi3_per_neuron = true;
        // From Turing to Blackwell (notes/WNNM.md).
        t.wnnm_lane_window = 4096;
        // From Turing to Blackwell. 1024 threads are up to 1.8x slower.
        t.deband_x = 64;
        t.deband_blocks = 4;
        // Up to 1.4x faster than pairs on 64x8 with a radius of 64.
        t.deband_pair_x = 32;
        t.deband_pair_y = 16;
        // 1.2x at the defaults.
        t.deband_tile = 10.0f;
        if (warps == 32) { // Turing
            // 1.9x at the defaults.
            t.deband_tile = t.deband_tile_f32 = 4.0f;
            // 1.2x at four rounds. The 50 series loses up to 7% in f32.
            t.deband_shared = true;
        }
        // notes/DEBLOCK.md. A Radeon 8060S loses 11% with it.
        t.deblock_strips = true;
    }
    return t;
}

} // namespace vsfeel_devices
