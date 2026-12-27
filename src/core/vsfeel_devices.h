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

    // Most scratch memory in a batch of EEDI3, and of EEDI3H or EEDI3AA, in MiB.
    // 0 leaves it at a share of the VRAM.
    int eedi3_batch_mib = 0;
    int eedi3h_batch_mib = 0;

    // 32-lane 2-tile-per-thread Winograd F(2x2, 3x3) shader for ArtCNN:
    // halves weight loads per tile (+11% to +30% over 64-lane FP16 on NVIDIA).
    bool artcnn_wino_t2 = false;
    // 32-lane 4-tile-per-thread Winograd for F=32 (128 threads, 32 KiB shared):
    // quarters weight loads per tile (+6% over T2 on an RTX 5070,
    // +19% on a 5070 Ti Laptop).
    bool artcnn_wino_t4_f32 = false;
    // Winograd GEMM on tensor/matrix cores via VK_KHR_cooperative_matrix (16x16x16).
    // On by default on NVIDIA (Linux and Windows; old Turing drivers gated in
    // artcnn.cpp) and AMD RADV (RDNA3+ Wave64 FP16->FP32 WMMA, via the
    // foreign-device module on stock VapourSynth R81-R83). Set
    // VSFEEL_ARTCNN_COOPMAT=0 to force plain.
    bool artcnn_coopmat = false;
    // AMD RADV Wave64 cooperative-matrix Winograd kernel (16x16x16 FP16->FP32,
    // global A=U + LDS B=V). Set VSFEEL_ARTCNN_COOPMAT_AMD=0 to fall back to the
    // Wave32 cooperative-matrix kernel when VSFEEL_ARTCNN_COOPMAT=1.
    bool artcnn_coopmat_amd = false;
    // Strip height for ArtCNN C4F16: 128 fits an integrated RDNA MALL (32 MiB),
    // 384 fits a discrete Radeon's larger Infinity Cache (+19% to +30% on RX
    // 7900 XTX), 256 avoids barrier/halo overhead on NVIDIA's wider L2 (+19% at
    // 720p on RTX 5070 Ti).
    int artcnn_c4f16_strip_h = 128;
    // Strip height for ArtCNN C4F32: 0 (full frame) on discrete GPUs; 64 keeps
    // three 1080p tensors in an integrated Radeon's MALL (+38% on 8060S).
    int artcnn_c4f32_strip_h = 0;
    // Target input pixels per strip for R8F64-class models (<= 64 channels,
    // cost < 2): ~1.05M px (544 rows at 1080p) by default; ~2.09M px (full
    // 1080p frame, four 544-row strips at 2160p) on discrete Radeon and on
    // Ampere+ NVIDIA GPUs with >= 46 SMs (gated by
    // artcnn_large_strip_coopmat_only). Heavier models (such as R16F96) stay on
    // the 1920 * 544 base.
    int artcnn_large_strip_px = 1920 * 544;
    // Apply artcnn_large_strip_px only when the cooperative-matrix path is
    // active; plain Winograd stays on the 1920 * 544 base.
    bool artcnn_large_strip_coopmat_only = false;
    // Target input pixels per strip for 96-channel models (R16F96) on the
    // cooperative-matrix path: 1920 * 272 (272 rows at 1080p) by default so
    // integrated GPUs keep submissions well below driver timeouts (a 544-row
    // strip took ~363 ms on a busy Radeon 8060S, estimated to exceed 1 s on
    // smaller APUs such as 780M/860M); 1920 * 544 on discrete GPUs (NVIDIA and
    // discrete Radeon).
    int artcnn_f96_coopmat_strip_px = 1920 * 272;
    // Pre-record the internal ArtCNN Winograd chain into reusable secondary
    // command buffers on NVIDIA so per-frame recording does not hit the
    // driver's slow [vkrt] probe phase on sustained runs.
    bool artcnn_sec_cb = false;
};

constexpr Tuning tuning_for(uint32_t vendor, uint32_t driver, uint32_t warps,
                            uint32_t compute_units, bool mesh_derivatives,
                            bool discrete) {
    Tuning t;
    if (vendor == 0x1002 && driver == kDriverRadv) {
        // Measured on a 7900 XTX. Another AMD driver compiles the kernels
        // differently, so it stays unmeasured.
        t.name = "AMD RADV 7900 XTX baseline";
        // Wave64 16x16x16 FP16->FP32 WMMA (RDNA3/3.5/4); RDNA2 and older lack
        // VK_KHR_cooperative_matrix and fall back cleanly to plain Winograd.
        t.artcnn_coopmat = true;
        t.artcnn_coopmat_amd = true;
        if (discrete) {
            // Discrete Radeon (dedicated GDDR + larger Infinity Cache): C4F32
            // wins full-frame (+29% to +34% over 64-row strips on RX 7900 XTX),
            // C4F16 peaks at 384 rows (+19% to +30% over 128), and R8F64 takes
            // 1080p in one submission (four 544-row strips at 2160p; R16F96
            // keeps the smaller 1920 * 544 base). A full 1080p R8F64 frame
            // needs 1013 MiB scratch and halves when the core's reported VRAM
            // limit is below ~8 GiB (the reported limit can sit below physical
            // VRAM).
            t.artcnn_c4f16_strip_h = 384;
            t.artcnn_c4f32_strip_h = 0;
            t.artcnn_large_strip_px = 1920 * 1088;
            t.artcnn_f96_coopmat_strip_px = 1920 * 544;
        } else {
            // Three C4F32 tensors with halos fit the 8060S cache at 1080p.
            t.artcnn_c4f32_strip_h = 64;
        }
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
        if (compute_units == 128) { // RTX 4090
            // Up to 3.3x faster at 2160p (notes/EEDI3AA.md).
            t.eedi3_batch_mib = 448;
            t.eedi3h_batch_mib = 640;
        }
        // 32-lane 2-tile-per-thread Winograd (+11% to +30% over 64-lane FP16)
        // and 256-row C4F16 strips (+19% at 720p) on RTX 5070 Ti.
        t.artcnn_wino_t2 = true;
        // Only the 50 series gains from 4 tiles per thread. The others lose 2%
        // to 6%, and Turing 28%.
        t.artcnn_wino_t4_f32 = mesh_derivatives;
        t.artcnn_coopmat = true;
        t.artcnn_c4f16_strip_h = 256;
        t.artcnn_f96_coopmat_strip_px = 1920 * 544;
        // Full 1080p frame in one submission (four 544-row strips at 2160p) on
        // Ampere+ cards with >= 46 SMs on the cooperative-matrix path (measured
        // ~12.4 ms on RTX 5090, ~25.4 ms on RTX 5070 Ti; Turing and smaller
        // cards keep 544-row strips). The vram_limit / 8 guard decides whether
        // the core's reported VRAM limit fits the 1012.5 MiB (1,062 MB)
        // full-frame scratch, so in practice this applies to cards with 16 GB
        // or more (a 12 GB RTX 4070 halves to 544 rows; full-frame there gave
        // +3% for +450 MiB VRAM).
        if (warps >= 48 && compute_units >= 46) {
            t.artcnn_large_strip_px = 1920 * 1088;
            t.artcnn_large_strip_coopmat_only = true;
        }
        t.artcnn_sec_cb = true;
    }
    return t;
}

} // namespace vsfeel_devices
