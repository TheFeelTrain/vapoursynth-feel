#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <VapourSynth4.h>
#include <VSConstants4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// NNEDI3 — intra-field interpolator on the core's Vulkan device (the R80 GPU
// API: vnode:gpu in, ffGPUOutput out, one exec pool).
//
// vsfeel's own implementation of the predictor/prescreener math both GPU
// references compute (nnedi3vk and vszipcu agree bit-exactly, see
// notes/NNEDI3.md). The filter moves no pixels itself: the kernels read the
// source frame plane (directly or from a per-frame copy) at its own row pitch
// and write kept rows and interpolated rows into the output frame's planes
// (directly or through a staged copy), so the whole frame is one recorded
// command buffer whose synchronization travels as the producer pairs the exec
// pool publishes.
//
// Per plane (src/nnedi3.comp):
//   ENTRY_KEEP      kept rows straight into the output plane
//   ENTRY_PRESCREEN cubic taps + prescreener decision, compacts rejected
//                   pixel indices and maintains the indirect grid size
//   ENTRY_PREDICT   the network over the listed pixels, launched indirectly
// ---------------------------------------------------------------------------

// Window / network tables indexed by the filter arguments.
constexpr int NNEDI3_XDIM[7] { 8, 16, 32, 48, 8, 16, 32 };
constexpr int NNEDI3_YDIM[7] { 6, 6, 6, 6, 4, 4, 4 };
constexpr int NNEDI3_NNS[5] { 16, 32, 64, 128, 256 };

// Static LDS of each predict module: `shared vec4 shTile[4 * SHSTRIDE]`
// (nnedi3.comp:319) times the four subgroups of the 128-thread workgroup. The
// window is `xdim * ydim` rows per subgroup, so 288 covers every network
// (xdim 48) and 192 covers all but that one. Re-derive with
// `uv run python tools/shader_limits.py`.
constexpr uint32_t kPredictLdsPxp8 = 4 * 256 * 16; // 16 KiB
constexpr uint32_t kPredictLdsN4 = 4 * 288 * 16;   // 18 KiB
constexpr uint32_t kPredictLdsN4m = 4 * 192 * 16;  // 12 KiB
constexpr uint32_t kPredictLdsN4s = 4 * 64 * 16;   // 4 KiB
// The packed half predictor's tile is f16vec4 rows (two window elements
// each), FS rows per subgroup: 4 subgroups x SHSTRIDE=288 rows x 8 B = 9 KiB,
// which covers every network (the Vulkan shared-memory floor is 16 KiB).
constexpr uint32_t kPredictLdsF16 = 4 * 288 * 8;

// Weight blob linked into the binary (see CMakeLists.txt): the assembler's
// .incbin everywhere except Windows, which embeds the same bytes as an RCDATA
// resource because no toolchain there ships objcopy.
#if !defined(_WIN32)
extern "C" {
extern const uint8_t nnedi3_weights_bin_start[];
extern const uint8_t nnedi3_weights_bin_end[];
}
#endif

static std::span<const uint8_t> weights_blob() {
#if defined(_WIN32)
    static const std::span<const uint8_t> blob =
        []() -> std::span<const uint8_t> {
        HMODULE module = nullptr;
        // Our own module, not the host executable's: FindResourceW(nullptr, …)
        // searches the process image, which is VapourSynth, not this plugin.
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(&weights_blob),
                               &module) == 0) {
            return {};
        }
        // MAKEINTRESOURCEW(10) is RT_RCDATA in its wide form: RT_RCDATA itself
        // follows the UNICODE macro, which must not decide whether this builds.
        const HRSRC res =
            FindResourceW(module, L"NNEDI3_WEIGHTS", MAKEINTRESOURCEW(10));
        if (res == nullptr) {
            return {};
        }
        const HGLOBAL handle = LoadResource(module, res);
        if (handle == nullptr) {
            return {};
        }
        const auto * bytes = static_cast<const uint8_t *>(LockResource(handle));
        return { bytes, static_cast<size_t>(SizeofResource(module, res)) };
    }();
    return blob;
#else
    return { nnedi3_weights_bin_start, nnedi3_weights_bin_end };
#endif
}

// ---------------------------------------------------------------------------
// Weight blob parsing
//
// Layout of the f32 blob (see notes/NNEDI3.md): old prescreener, three new
// prescreeners (layer-0 stored transposed), then etype x nns x nsize model
// pairs (qual 1 + qual 2). Only the selected model is retained.
// ---------------------------------------------------------------------------

struct PsOldWeights {
    float k0[4][48] {};
    float b0[4] {};
    float k1[4][4] {};
    float b1[4] {};
    float k2[4][8] {};
    float b2[4] {};
};

struct PsNewWeights {
    float k0[4][64] {};
    float b0[4] {};
    float k1[4][4] {};
    float b1[4] {};
};

struct ModelWeights {
    int xdim {}, ydim {}, nns {};
    std::vector<float> sm1, el1, sm_b1, el_b1;
    std::vector<float> sm2, el2, sm_b2, el_b2;
};

struct WeightReader {
    const float * data {};
    size_t count {};
    size_t pos {};

    bool read(float * dst, size_t n) {
        if (pos + n > count) {
            return false;
        }
        std::memcpy(dst, data + pos, n * sizeof(float));
        pos += n;
        return true;
    }

    bool skip(size_t n) {
        if (pos + n > count) {
            return false;
        }
        pos += n;
        return true;
    }
};

static double vec_mean(const float * v, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += v[i];
    }
    return acc / static_cast<double>(n);
}

// float -> IEEE half, round to nearest even (the same conversion nnedi3vk
// uses to build its f16 weight matrix; SPIR-V's OpFConvert is the same
// rounding, so the shader's loads and this host packing agree).
static uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x7f800000u) { // inf/nan
        return static_cast<uint16_t>(sign | 0x7c00u |
                                     ((absx > 0x7f800000u) ? 0x200u : 0u));
    }
    if (absx >= 0x477ff000u) { // overflows to inf
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (absx < 0x38800000u) { // subnormal or zero
        if (absx < 0x33000001u) {
            return static_cast<uint16_t>(sign);
        }
        const int shift = 125 - static_cast<int>(absx >> 23);
        const uint32_t mant = (absx & 0x7fffffu) | 0x800000u;
        uint32_t half = mant >> (shift + 1);
        const uint32_t rem = mant & ((2u << shift) - 1);
        const uint32_t halfway = 1u << shift;
        if (rem > halfway || (rem == halfway && (half & 1u))) {
            half++;
        }
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half =
        ((absx >> 13) & 0x3ffu) | ((((absx >> 23) - 112u) & 0x1fu) << 10);
    const uint32_t rem = absx & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        half++;
    }
    return static_cast<uint16_t>(sign | half);
}

// Prescreener prep: subtract each layer-0 neuron's own mean and scale by
// 1/pixel_half, so the shader dots raw pixel values directly.
template <size_t W>
static void prescreener_prep(float (&k0)[4][W], double pixel_half) {
    for (int n = 0; n < 4; ++n) {
        const double m = vec_mean(k0[n], W);
        for (size_t k = 0; k < W; ++k) {
            k0[n][k] = static_cast<float>((k0[n][k] - m) / pixel_half);
        }
    }
}

// Model prep: project the per-neuron means and the shared mean filter out of
// the weights (one pass per qual), so the shader normalizes the window by m2
// and re-adds the window mean only in the final blend.
static void model_prep_pass(std::vector<float> & sm, std::vector<float> & el,
                            std::vector<float> & sm_b, size_t fs, size_t nns) {
    std::vector<double> sm_means(nns), el_means(nns), mean_filter(fs, 0.0);
    for (size_t p = 0; p < nns; ++p) {
        sm_means[p] = vec_mean(sm.data() + p * fs, fs);
        el_means[p] = vec_mean(el.data() + p * fs, fs);
        for (size_t k = 0; k < fs; ++k) {
            mean_filter[k] += sm[p * fs + k] - sm_means[p];
        }
    }
    for (size_t k = 0; k < fs; ++k) {
        mean_filter[k] /= static_cast<double>(nns);
    }
    const double bias_mean = vec_mean(sm_b.data(), nns);
    for (size_t p = 0; p < nns; ++p) {
        for (size_t k = 0; k < fs; ++k) {
            sm[p * fs + k] -= static_cast<float>(sm_means[p] + mean_filter[k]);
            el[p * fs + k] -= static_cast<float>(el_means[p]);
        }
        sm_b[p] -= static_cast<float>(bias_mean);
    }
}

static std::optional<std::string>
parse_weights(int nsize, int nns_sel, int etype, int pscrn, double pixel_half,
              PsOldWeights & ps_old, PsNewWeights & ps_new,
              ModelWeights & model) {
    const std::span<const uint8_t> blob = weights_blob();
    if (blob.empty()) {
        return "weight blob missing from the plugin binary";
    }
    // The blob is the raw weight array linked in as bytes; the linker aligns
    // it, so reinterpreting it as float is the point rather than a mistake.
    // cppcheck-suppress invalidPointerCast
    const auto * data = reinterpret_cast<const float *>(blob.data());
    const size_t count = blob.size() / sizeof(float);
    WeightReader r { data, count, 0 };

    for (int n = 0; n < 4; ++n) {
        if (!r.read(ps_old.k0[n], 48)) {
            return "weight blob truncated (ps_old l0)";
        }
    }
    if (!r.read(ps_old.b0, 4)) {
        return "weight blob truncated (ps_old b0)";
    }
    for (int n = 0; n < 4; ++n) {
        if (!r.read(ps_old.k1[n], 4)) {
            return "weight blob truncated (ps_old l1)";
        }
    }
    if (!r.read(ps_old.b1, 4)) {
        return "weight blob truncated (ps_old b1)";
    }
    for (int n = 0; n < 4; ++n) {
        if (!r.read(ps_old.k2[n], 8)) {
            return "weight blob truncated (ps_old l2)";
        }
    }
    if (!r.read(ps_old.b2, 4)) {
        return "weight blob truncated (ps_old b2)";
    }

    PsNewWeights all_new[3] {};
    for (int i = 0; i < 3; ++i) {
        float l0s[4 * 64] {};
        float l1s[4 * 4] {};
        if (!r.read(l0s, 4 * 64)) {
            return "weight blob truncated (ps_new l0)";
        }
        if (!r.read(all_new[i].b0, 4)) {
            return "weight blob truncated (ps_new b0)";
        }
        if (!r.read(l1s, 4 * 4)) {
            return "weight blob truncated (ps_new l1)";
        }
        if (!r.read(all_new[i].b1, 4)) {
            return "weight blob truncated (ps_new b1)";
        }
        for (int n = 0; n < 4; ++n) {
            for (int k = 0; k < 64; ++k) {
                all_new[i].k0[n][k] = l0s[(k / 8) * 32 + n * 8 + k % 8];
            }
            for (int k = 0; k < 4; ++k) {
                all_new[i].k1[n][k] = l1s[k * 4 + n];
            }
        }
    }

    bool found = false;
    for (int m = 0; m < 2; ++m) {
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 7; ++j) {
                const size_t nns = NNEDI3_NNS[i];
                const size_t fs =
                    static_cast<size_t>(NNEDI3_XDIM[j]) * NNEDI3_YDIM[j];
                if (m == etype && i == nns_sel && j == nsize) {
                    model.xdim = NNEDI3_XDIM[j];
                    model.ydim = NNEDI3_YDIM[j];
                    model.nns = static_cast<int>(nns);
                    model.sm1.resize(nns * fs);
                    model.el1.resize(nns * fs);
                    model.sm_b1.resize(nns);
                    model.el_b1.resize(nns);
                    model.sm2.resize(nns * fs);
                    model.el2.resize(nns * fs);
                    model.sm_b2.resize(nns);
                    model.el_b2.resize(nns);
                    if (!r.read(model.sm1.data(), nns * fs) ||
                        !r.read(model.el1.data(), nns * fs) ||
                        !r.read(model.sm_b1.data(), nns) ||
                        !r.read(model.el_b1.data(), nns) ||
                        !r.read(model.sm2.data(), nns * fs) ||
                        !r.read(model.el2.data(), nns * fs) ||
                        !r.read(model.sm_b2.data(), nns) ||
                        !r.read(model.el_b2.data(), nns)) {
                        return "weight blob truncated (model)";
                    }
                    found = true;
                } else {
                    if (!r.skip(4 * nns * fs + 4 * nns)) {
                        return "weight blob truncated (skip)";
                    }
                }
            }
        }
    }
    if (!found) {
        return "model not found in weight blob";
    }
    if (r.pos != r.count) {
        return "weight blob size mismatch";
    }

    if (pscrn == 1) {
        prescreener_prep(ps_old.k0, pixel_half);
    } else if (pscrn >= 2) {
        ps_new = all_new[pscrn - 2];
        prescreener_prep(ps_new.k0, pixel_half);
    }
    model_prep_pass(model.sm1, model.el1, model.sm_b1,
                    model.sm1.size() / static_cast<size_t>(model.nns),
                    model.nns);
    model_prep_pass(model.sm2, model.el2, model.sm_b2,
                    model.sm2.size() / static_cast<size_t>(model.nns),
                    model.nns);
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------

// VSFEEL_NNEDI3_TIMING record-split laps. The middle four repeat per plane;
// the teardown print is the only reader, so they are named for it.
enum Nnedi3Lap {
    kLapFills,
    kLapBind,
    kLapStageIn,
    kLapStageOut,
    kLapDispatch,
    kLapDeclare,
    kNnedi3Laps
};

struct Nnedi3Plane {
    int width {};
    int rows {}; // field rows == interpolated output rows
    uint32_t pre_grid_x {}, pre_grid_y { 1 }; // prescreen dispatch
    uint32_t pred_grid_direct_x {}, pred_grid_direct_y { 1 }; // direct predict
    uint32_t keep_grid_x {}, keep_grid_y {};
    VkPipeline
        pre_pipeline {}; // null when pscrn == 0 or the plane is skipped under dh
    VkPipeline pred_pipeline {};
    VkPipeline keep_pipeline {};
    // Regions of the per-frame scratch buffer (the rejected-pixel list and
    // the indirect dispatch struct), one pair per plane.
    VkDeviceSize ind_offset {};
    int32_t list_elem {}; // uint element offsets into the scratch
    int32_t ind_elem {};
    // Source row *indices* of one field, one list per parity, so staging can
    // copy a field instead of a plane (the byte offset is row_index * stride,
    // filled per frame). Empty under dh, where the field is the whole plane.
    std::array<std::vector<int32_t>, 2> stage_rows;
};

// VSFEEL_NNEDI3_GPUTRACE=<frame>: one warm frame stamps six points into a query
// pool, whose results the same command buffer copies into a mapped buffer. The
// host waits that submission out once to read them. The stages are head /
// staged-input / keep done / prescreen done / predict done / publish done, so a
// per-theory cost is separable instead of folded into two sums.
struct Nnedi3Probe {
    VkQueryPool query {};
    GpuBuffer buf;
    uint64_t * map {};
    std::atomic<int> armed { 0 };
};

struct Nnedi3Data {
    VSNode * node {};
    const VSVideoInfo * vi {};
    VSVideoInfo vi_out {};

    int field {};
    bool dh {};
    int qual {}, pscrn {};
    bool use_list {}; // prescreen compacts a list (pscrn > 0)
    int peak {}, elem_bytes {};
    bool half {}; // stFloat + 16 bits: a 2-byte element that is a float
    // f16 input on a device with shaderFloat16: the predictor runs the packed
    // half GEMV (see src/nnedi3.comp). VSFEEL_NNEDI3_PRED16=0 opts out.
    bool pred16 {};
    int xdim {}, ydim {}, nns {};
    bool process[3] { true, true, true };

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    // Prescreener / predictor weights: pure device-local, filled through one
    // staging upload at creation (see vsfeel_upload_table).
    GpuBuffer ps {};
    GpuBuffer pdw {};
    GpuBuffer pdb {};

    VkDeviceSize scratch_bytes { 4 };
    std::array<Nnedi3Plane, 3> planes {};
    VSGPUExecPool * pool {};

    // VSFEEL_NNEDI3_TIMING=1: per-frame host stage split. Under the API the
    // host side is only acquire/record/submit, but the split still says
    // whether the frame is host- or GPU-bound.
    bool host_timing { false };
    // Read the source plane from a private device-local copy per frame (see
    // gpu_stage_plane); off with VSFEEL_NNEDI3_STAGE=0.
    bool stage { true };
    // Stage only the field's rows instead of the whole plane; off with
    // VSFEEL_NNEDI3_STAGE_FIELD=0 (default: NVIDIA, see Nnedi3Create).
    bool stage_field { true };
    // Byte offsets of one field's rows at that plane's stride, per
    // [plane][parity]. Built once from the first frame's stride (clip-wide, so
    // it cannot change) behind a once_flag: the frame path runs on up to eight
    // threads over one instance, so rebuilding a vector lazily there would be a
    // data race. VkDeviceSize because a tall narrow plane's row offset can
    // exceed 2^31 bytes even when its pixel count cannot.
    std::array<std::array<std::vector<VkDeviceSize>, 2>, 3> stage_offsets;
    std::array<std::array<std::once_flag, 2>, 3> stage_offsets_once;
    // Publish the output plane through a private copy; off with
    // VSFEEL_NNEDI3_OSTAGE=0.
    bool ostage { true };

    std::atomic<uint64_t> ht_acquire_ns {}, ht_record_ns {}, ht_submit_ns {},
        ht_total_ns {}, ht_n {};
    // Record-split laps (see Nnedi3Lap).
    std::array<std::atomic<uint64_t>, kNnedi3Laps> ht_piece_ns {};

    bool gpu_trace { false };
    int gpu_trace_frame { 100 };
    Nnedi3Probe probe;

    ~Nnedi3Data() {
        if (host_timing && ht_n.load()) {
            const double n = static_cast<double>(ht_n.load());
            fprintf(stderr,
                    "[nnedi3-timing] frames=%.0f per-frame us: acquire=%7.1f "
                    "record=%7.1f submit=%7.1f total=%7.1f\n",
                    n, ht_acquire_ns.load() / 1000.0 / n,
                    ht_record_ns.load() / 1000.0 / n,
                    ht_submit_ns.load() / 1000.0 / n,
                    ht_total_ns.load() / 1000.0 / n);
            fprintf(stderr,
                    "[nnedi3-timing] record split us: fills=%.1f declare=%.1f "
                    "| per plane: bind=%.1f stage_in=%.1f stage_out=%.1f "
                    "dispatch=%.1f\n",
                    ht_piece_ns[kLapFills].load() / 1000.0 / n,
                    ht_piece_ns[kLapDeclare].load() / 1000.0 / n,
                    ht_piece_ns[kLapBind].load() / 1000.0 / n,
                    ht_piece_ns[kLapStageIn].load() / 1000.0 / n,
                    ht_piece_ns[kLapStageOut].load() / 1000.0 / n,
                    ht_piece_ns[kLapDispatch].load() / 1000.0 / n);
        }
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and buffers below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
            pool = nullptr;
        }
        VkDevice dev = gpu->device;
        // One pipeline per (plane, role): three planes times pre/pred/keep.
        std::vector<VkPipeline> pipes_all;
        pipes_all.reserve(planes.size() * 3);
        for (const auto & plane : planes) {
            pipes_all.push_back(plane.pre_pipeline);
            pipes_all.push_back(plane.pred_pipeline);
            pipes_all.push_back(plane.keep_pipeline);
        }
        vsfeel_destroy_pipelines(*gpu, pipes_all);
        if (pipeline_layout) {
            gpu->vk->vkDestroyPipelineLayout(dev, pipeline_layout, nullptr);
        }
        if (set_layout) {
            gpu->vk->vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
        }
        gpu_destroy_buffer(*gpu, ps);
        gpu_destroy_buffer(*gpu, pdw);
        gpu_destroy_buffer(*gpu, pdb);
        if (probe.query) {
            gpu->vk->vkDestroyQueryPool(dev, probe.query, nullptr);
        }
        gpu_destroy_buffer(*gpu, probe.buf);
    }
};

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

struct Nnedi3Spec {
    int32_t width, rows, peak, pscrn, xdim, ydim, nns, qual, use_list, dh;
    // The staged source buffer is a compact field (field row f at row f).
    int32_t field_staged;
};

static constexpr std::array<VkSpecializationMapEntry, 11> spec_entries = [] {
    std::array<VkSpecializationMapEntry, 11> e {};
    for (uint32_t i = 0; i < 11; ++i) {
        e[i] = { i, i * static_cast<uint32_t>(sizeof(int32_t)),
                 sizeof(int32_t) };
    }
    return e;
}();

// The cooperative kernels (prescreen, predict) keep subgroup-uniform control
// flow and run subgroup intrinsics, so they ask for full 32-lane subgroups;
// the kept-row writer is a plain copy and takes the driver's default width.
static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, const Nnedi3Spec & spec,
                const uint32_t * code, size_t code_size,
                VkPipelineLayout layout, uint32_t required_subgroup_size = 0,
                GpuWorkgroup workgroup = {}, bool full_subgroups = false) {

    return gpu_create_pipeline(
        gpu, code, code_size, layout, spec_entries.data(), &spec,
        static_cast<uint32_t>(spec_entries.size()), sizeof(spec), "nnedi3",
        required_subgroup_size, workgroup, full_subgroups);
}

// The indirect struct arrives through vkCmdFillBuffer, and prescreen's
// atomics feed the indirect launch: both need explicit edges, back-to-back
// commands order nothing.
static void barrier_transfer_to_compute(const GPUDevice & g,
                                        VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep {};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    g.vk->vkCmdPipelineBarrier2(cmd, &dep);
}

static void barrier_prescreen_to_predict(const GPUDevice & g,
                                         VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    VkDependencyInfo dep {};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    g.vk->vkCmdPipelineBarrier2(cmd, &dep);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

// GPU input, GPU output: the kernels read the source plane and write the
// output frame's planes, directly or through the staging helpers; the core owns
// every transfer.
static const VSFrame * VS_CC Nnedi3GetFrame(int n, int activationReason,
                                            void * instanceData,
                                            [[maybe_unused]] void ** frameData,
                                            VSFrameContext * frameCtx,
                                            VSCore * core,
                                            const VSAPI * vsapi) {

    Nnedi3Data * d = static_cast<Nnedi3Data *>(instanceData);

    const int sn = d->field > 1 ? n / 2 : n;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(sn, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const int numPlanes = d->vi->format.numPlanes;
    const VSFrame * src =
        vsfeel_get_frame(vsapi, sn, d->node, frameCtx, "NNEDI3",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }

    // Output frame: every plane is fresh when all are processed; otherwise the
    // unprocessed planes share the source's, producer pairs and all.
    // newVideoFrame2 infers residency from the shared planes. dh always
    // processes every plane (enforced at creation), so it takes the fresh path.
    bool all_process = true;
    for (int p = 0; p < numPlanes; ++p) {
        all_process &= d->process[p];
    }
    const int pl[] = { 0, 1, 2 };
    const VSFrame * fr[] = { d->process[0] ? nullptr : src,
                             d->process[1] ? nullptr : src,
                             d->process[2] ? nullptr : src };
    VSFrame * dst =
        all_process
            ? d->gpu->api->newGPUVideoFrame(&d->vi_out.format, d->vi_out.width,
                                            d->vi_out.height, src, core)
            : vsapi->newVideoFrame2(&d->vi_out.format, d->vi_out.width,
                                    d->vi_out.height, fr, pl, src, core);
    if (!dst) {
        vsfeel_trace_error("NNEDI3", n, "failed to allocate the output frame",
                           d->gpu.get());
        vsapi->setFilterError("NNEDI3: failed to allocate the output frame",
                              frameCtx);
        vsapi->freeFrame(src);
        return nullptr;
    }

    // Source field parity, mirroring the references: parity == 1 keeps the
    // bottom field. Double-rate flips parity on odd outputs; _Field /
    // _FieldBased decide it under dh / field > 1.
    const int default_parity = (d->field == 0 || d->field == 2) ? 1 : 0;
    int parity;
    {
        int err;
        const VSMap * props = vsapi->getFramePropertiesRO(src);
        if (d->dh) {
            parity = vsapi->mapGetIntSaturated(props, "_Field", 0, &err);
            if (err) {
                parity = default_parity;
            }
        } else if (d->field > 1) {
            const int field_based =
                vsapi->mapGetIntSaturated(props, "_FieldBased", 0, &err);
            if (field_based == VSC_FIELD_BOTTOM) {
                parity = 1;
            } else if (field_based == VSC_FIELD_TOP) {
                parity = 0;
            } else {
                parity = default_parity;
            }
            if (n & 1) {
                parity = !parity;
            }
        } else {
            parity = d->field == 0 ? 1 : 0;
        }
        parity = !!parity;
    }

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    char errbuf[512] {};
    auto t0 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};
    VSGPUExecContext * ctx =
        d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
            ctx = nullptr;
        }
        vsfeel_trace_error("NNEDI3", n, message, d->gpu.get());
        vsapi->setFilterError(("NNEDI3: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    auto t1 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    // The rejected-pixel list and the indirect struct: one transient buffer
    // per frame, retired by the submission (the pool's size buckets make the
    // per-frame allocation cheap). pscrn=0 needs neither.
    GpuBuffer scratch {};
    if (d->use_list) {
        if (const auto e =
                gpu_frame_buffer(*d->gpu, core, ctx, d->scratch_bytes, scratch,
                                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            !e.empty()) {
            return fail("scratch buffer: " + e);
        }
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    auto rt = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};
    auto rt_lap = [&](int which) {
        if (!d->host_timing) {
            return;
        }
        auto now = std::chrono::steady_clock::now();
        d->ht_piece_ns[which] += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - rt)
                .count());
        rt = now;
    };

    const bool gputrace = d->gpu_trace && n == d->gpu_trace_frame &&
                          d->probe.armed.exchange(1) == 0;
    int probe_plane = -1;
    for (int p = 0; p < numPlanes && probe_plane < 0; ++p) {
        if (d->process[p]) {
            probe_plane = p;
        }
    }
    if (gputrace) {
        d->gpu->vk->vkCmdResetQueryPool(cmd, d->probe.query, 0, 6);
        d->gpu->vk->vkCmdWriteTimestamp2(
            cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, d->probe.query, 0);
    }

    // Reset every processed plane's indirect struct to
    // {groupsX, groupsY, groupsZ, count} = {0, 1, 1, 0} in one transfer batch;
    // the regions are disjoint, so one barrier covers them all.
    if (d->use_list) {
        for (int p = 0; p < numPlanes; ++p) {
            if (!d->process[p]) {
                continue;
            }
            const VkDeviceSize base = d->planes[p].ind_offset;
            d->gpu->vk->vkCmdFillBuffer(cmd, scratch.buffer, base + 0, 4, 0);
            d->gpu->vk->vkCmdFillBuffer(cmd, scratch.buffer, base + 4, 8, 1);
            d->gpu->vk->vkCmdFillBuffer(cmd, scratch.buffer, base + 12, 4, 0);
        }
        barrier_transfer_to_compute(*d->gpu, cmd);
    }

    rt_lap(kLapFills); // scratch + indirect fills + their barrier

    // Plane dispatches touch disjoint buffers (and disjoint scratch regions),
    // so no barrier separates them; only the two stages of one list-mode plane
    // are ordered.
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        const auto & cfg = d->planes[p];

        VSVulkanPlaneInfo sp {};
        if (d->gpu->api->getGPUPlane(src, p, &sp)) {
            return fail("source plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        if (auto e = vsfeel_plane_range_error(sp, *d->gpu, "the source plane");
            !e.empty()) {
            return fail(e);
        }
        VSVulkanPlaneInfo dp {};
        if (d->gpu->api->getGPUPlane(dst, p, &dp)) {
            return fail("output plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        if (auto e = vsfeel_plane_range_error(dp, *d->gpu, "the output plane");
            !e.empty()) {
            return fail(e);
        }
        const int src_stride =
            static_cast<int>(vsapi->getStride(src, p) / d->elem_bytes);
        const int dst_stride =
            static_cast<int>(vsapi->getStride(dst, p) / d->elem_bytes);
        rt_lap(kLapBind); // plane fetch, range checks and strides

        // Keep, prescreen and predict all read the source field, in place or
        // from a private device-local copy; the copy is what makes those reads
        // fast where the in-place read is the tax (see gpu_stage_field).
        //
        // A one-field read only touches every second source row, so the copy
        // stages exactly the field's rows, compactly: half the bytes of a
        // whole-plane copy, with the kernels addressing field row f at row f
        // (FIELD_STAGED). Under dh the field is the plane, so that path stages
        // whole.
        VkBuffer src_buffer = sp.buffer;
        if (d->stage) {
            GpuBuffer staged {};
            std::string e;
            if (d->dh || cfg.stage_rows[parity].empty() || !d->stage_field) {
                e = gpu_stage_plane(*d->gpu, core, ctx, cmd, sp, staged);
            } else {
                // One source row per field row, straight into a compact buffer
                // of `rows` rows: the shader's FIELD_STAGED addressing then
                // reads field row f at row f. `rows` regions in one call,
                // contiguous on the destination side, and the staged buffer is
                // half a plane instead of a plane.
                const auto & idx = cfg.stage_rows[parity];
                const VkDeviceSize row_bytes =
                    static_cast<VkDeviceSize>(src_stride) * d->elem_bytes;
                auto & offs = d->stage_offsets[p][parity];
                std::call_once(d->stage_offsets_once[p][parity], [&] {
                    offs.resize(idx.size());
                    for (size_t i = 0; i < idx.size(); ++i) {
                        offs[i] = static_cast<VkDeviceSize>(idx[i]) * row_bytes;
                    }
                });
                e = gpu_stage_field(
                    *d->gpu, core, ctx, cmd, sp.buffer,
                    static_cast<VkDeviceSize>(idx.size()) * row_bytes,
                    offs.data(), static_cast<uint32_t>(offs.size()), row_bytes,
                    staged);
            }
            if (!e.empty()) {
                return fail("staged source: " + e);
            }
            src_buffer = staged.buffer;
            gpu_stage_barrier(*d->gpu, cmd);
        }
        rt_lap(kLapStageIn);

        // Keep and predict both write the output plane; into a core plane those
        // stores measured slower than into a private buffer, so stage them and
        // publish with one bulk copy (VSFEEL_NNEDI3_OSTAGE=0 opts out).
        GpuBuffer out_stage {};
        VkBuffer dst_buffer = dp.buffer;
        if (d->ostage) {
            if (auto e = gpu_out_stage_begin(*d->gpu, core, ctx, dp, out_stage);
                !e.empty()) {
                return fail("staged output: " + e);
            }
            dst_buffer = out_stage.buffer;
        }
        rt_lap(kLapStageOut);

        if (gputrace && p == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, d->probe.query, 1);
        }

        // All seven bindings re-pushed per dispatch; the scratch slots stand
        // in where this entry statically reads nothing (see src/nnedi3.comp).
        const VkBuffer buffers[7] { src_buffer,
                                    dst_buffer,
                                    d->ps.buffer,
                                    d->pdw.buffer,
                                    d->pdb.buffer,
                                    d->use_list ? scratch.buffer : src_buffer,
                                    d->use_list ? scratch.buffer : src_buffer };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 7);


        // Kept rows straight into the output plane; they overlap nothing the
        // network writes.
        {
            const int32_t push[5] { 0, src_stride, dst_stride, parity, 0 };
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.keep_pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, cfg.keep_grid_x, cfg.keep_grid_y, 1);
        }

        if (gputrace && p == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, d->probe.query, 2);
        }

        // max_grid_x rides along so the compaction can cap X and publish the Y
        // extent it folded into; clamped to INT32_MAX so the int32 push word
        // round-trips (devices may report an X limit of 2^32-1).
        const int32_t push[6] { cfg.list_elem,
                                src_stride,
                                dst_stride,
                                parity,
                                cfg.ind_elem,
                                static_cast<int32_t>(std::min<uint32_t>(
                                    d->gpu->limits.maxComputeWorkGroupCount[0],
                                    INT32_MAX)) };
        if (d->use_list) {
            // Prescreen: cubic stores into the output plane plus rejected-pixel
            // compaction into the list.
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.pre_pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, cfg.pre_grid_x, cfg.pre_grid_y, 1);
        }
        if (gputrace && p == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, d->probe.query, 3);
        }
        if (d->use_list) {
            // The predictor launches off the count prescreen accumulated.
            // (An over-launch probe measured 2026-09-05: a full-grid direct
            // launch was SLOWER -- exiting subgroups still pay the window
            // gather -- so the exact indirect grid stays.)
            barrier_prescreen_to_predict(*d->gpu, cmd);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.pred_pipeline);
            d->gpu->vk->vkCmdDispatchIndirect(cmd, scratch.buffer,
                                              cfg.ind_offset);
        } else {
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.pred_pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, cfg.pred_grid_direct_x,
                                      cfg.pred_grid_direct_y, 1);
        }
        if (gputrace && p == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, d->probe.query, 4);
        }
        // Every plane that reaches here is processed (the loop head skips the
        // rest), so the output stage always has a full plane to publish.
        if (d->ostage) {
            gpu_out_stage_commit(*d->gpu, cmd, out_stage, dp);
        }
        if (gputrace && p == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->probe.query, 5);
        }
        rt_lap(kLapDispatch); // push descriptors, dispatches, publish copy
    }

    if (gputrace) {
        d->gpu->vk->vkCmdCopyQueryPoolResults(
            cmd, d->probe.query, 0, 6, d->probe.buf.buffer, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }
    rt_lap(kLapDeclare); // reads/writes declaration
    auto t2 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    // The pool turns the source plane's producer pair into a device-side wait
    // and publishes the output planes' producers; frames stay alive until the
    // submission completes.
    d->gpu->api->gpuExecReadsFrame(ctx, src);
    for (int p = 0; p < numPlanes; ++p) {
        if (d->process[p] || d->dh) {
            d->gpu->api->gpuExecWritesPlane(ctx, dst, p);
        }
    }

    vsfeel_trace_mark("submit");
    uint64_t signaled = 0;
    const int submit_error =
        d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf));
    ctx = nullptr; // consumed either way
    if (submit_error) {
        return fail("submit failed: "s + errbuf);
    }
    auto t3 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    if (d->host_timing) {
        const auto ns = [](auto a, auto b) {
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(b - a)
                    .count());
        };
        d->ht_acquire_ns += ns(t0, t1);
        d->ht_record_ns += ns(t1, t2);
        d->ht_submit_ns += ns(t2, t3);
        d->ht_total_ns += ns(t0, t3);
        d->ht_n.fetch_add(1, std::memory_order_relaxed);
    }

    if (gputrace) {
        // One-shot probe: wait this submission out so the query results are
        // final, then read the mapped copy the command buffer made.
        char perr[256] {};
        if (d->gpu->api->gpuExecWaitValue(d->pool, signaled, perr,
                                          sizeof(perr)) == gdDrained) {
            const double period = d->gpu->limits.timestampPeriod;
            const auto us = [period](uint64_t a, uint64_t b) {
                return static_cast<double>(b - a) * period / 1000.0;
            };
            const uint64_t * ts = d->probe.map;
            fprintf(stderr,
                    "[nnedi3-gpu] n=%d stage=%.1f keep=%.1f pre=%.1f "
                    "pred=%.1f publish=%.1f total=%.1fus\n",
                    n, us(ts[0], ts[1]), us(ts[1], ts[2]), us(ts[2], ts[3]),
                    us(ts[3], ts[4]), us(ts[4], ts[5]), us(ts[0], ts[5]));
        } else {
            fprintf(stderr, "[nnedi3-gpu] probe wait failed: %s\n", perr);
        }
    }

    vsapi->freeFrame(src);

    vsfeel_mark_progressive(dst, d->field > 1, vsapi);

    return dst;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC Nnedi3Free(void * instanceData,
                             [[maybe_unused]] VSCore * core,
                             const VSAPI * vsapi) {

    Nnedi3Data * d = static_cast<Nnedi3Data *>(instanceData);

    vsapi->freeNode(d->node);

    delete d;
}

static void VS_CC Nnedi3Create(const VSMap * in, VSMap * out,
                               [[maybe_unused]] void * userData, VSCore * core,
                               const VSAPI * vsapi) {

    auto d { std::make_unique<Nnedi3Data>() };

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);
    d->vi_out = *d->vi;

    int error;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("NNEDI3", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("NNEDI3: " + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error("only constant format clips are supported");
    }

    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool depth_ok =
        (fmt.sampleType == stInteger && bits == 16) ||
        (fmt.sampleType == stFloat && (bits == 32 || bits == 16));
    if (!depth_ok || d->vi->width <= 0 || d->vi->height <= 0 ||
        (fmt.colorFamily != cfGray && fmt.colorFamily != cfYUV &&
         fmt.colorFamily != cfRGB)) {
        return set_error(
            "only 16-bit integer (u16), 16-bit float (f16) and 32-bit float "
            "(f32) Gray/YUV/RGB input supported.");
    }

    d->peak = fmt.sampleType == stInteger ? (1 << bits) - 1 : 0;
    d->elem_bytes = bits / 8;
    d->half = fmt.sampleType == stFloat && bits == 16;

    d->field =
        vsh::int64ToIntS(vsapi->mapGetIntSaturated(in, "field", 0, nullptr));
    if (d->field < 0 || d->field > 3) {
        return set_error("\"field\" must be 0, 1, 2, or 3.");
    }
    d->dh = !!vsapi->mapGetInt(in, "dh", 0, &error);
    if (d->dh && d->field > 1) {
        return set_error("\"field\" must be 0 or 1 when \"dh\" is true.");
    }

    const auto plane_mask = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
    if (std::holds_alternative<std::string>(plane_mask)) {
        return set_error(std::get<std::string>(plane_mask));
    }
    for (int i = 0; i < 3; ++i) {
        d->process[i] = (std::get<uint32_t>(plane_mask) >> i) & 1u;
    }
    if (d->dh) {
        // Every doubled output plane needs both the kept-row writer and the
        // predictor; an unprocessed plane would have no interpolated rows.
        for (int p = 0; p < fmt.numPlanes; ++p) {
            if (!d->process[p]) {
                return set_error(
                    "\"dh\" requires every plane to be processed.");
            }
        }
    }

    const int nsize =
        vsh::int64ToIntS(vsapi->mapGetIntSaturated(in, "nsize", 0, &error));
    const int nsize_v = error ? 6 : nsize;
    const int nns_sel =
        vsh::int64ToIntS(vsapi->mapGetIntSaturated(in, "nns", 0, &error));
    const int nns_v = error ? 1 : nns_sel;
    d->qual =
        vsh::int64ToIntS(vsapi->mapGetIntSaturated(in, "qual", 0, &error));
    if (error) {
        d->qual = 1;
    }
    const int etype =
        vsh::int64ToIntS(vsapi->mapGetIntSaturated(in, "etype", 0, &error));
    const int etype_v = error ? 0 : etype;
    d->pscrn =
        vsh::int64ToIntS(vsapi->mapGetIntSaturated(in, "pscrn", 0, &error));
    if (error) {
        d->pscrn = 2;
    }
    if (nsize_v < 0 || nsize_v > 6) {
        return set_error("\"nsize\" must be between 0 and 6 (inclusive).");
    }
    if (nns_v < 0 || nns_v > 4) {
        return set_error("\"nns\" must be between 0 and 4 (inclusive).");
    }
    if (d->qual < 1 || d->qual > 2) {
        return set_error("\"qual\" must be 1 or 2.");
    }
    if (etype_v < 0 || etype_v > 1) {
        return set_error("\"etype\" must be 0 or 1.");
    }
    if (d->pscrn < 0 || d->pscrn > 4) {
        return set_error("\"pscrn\" must be between 0 and 4 (inclusive).");
    }
    d->use_list = d->pscrn > 0;

    // The keep and predict writers together cover exactly 2*rows output rows
    // per plane (rows is the field height, so 2*rows is `height` when dh is
    // off and the whole doubled plane when it is on). The core sizes a
    // subsampled plane as `height >> subSamplingH`, which under dh is one row
    // taller than that whenever the input height is not a multiple of
    // 2^subSamplingH -- that last row would keep recycled memory. Only an
    // out-of-spec source can declare such a height; reject it here.
    for (int plane = 0; plane < fmt.numPlanes; ++plane) {
        // A plane the filter never dispatches on (dh off, plane unprocessed)
        // is shared from the source and needs no coverage check.
        if (!d->process[plane] && !d->dh) {
            continue;
        }
        const int sub_h = plane > 0 ? fmt.subSamplingH : 0;
        const int64_t h = d->vi->height;
        const int64_t in_h = h >> sub_h;
        if (d->dh) {
            if (((2 * h) >> sub_h) != 2 * in_h) {
                return set_error(
                    "output plane height must be even when \"dh\" is true; the "
                    "input height has to be a multiple of " +
                    std::to_string(1 << sub_h) + ".");
            }
        } else if ((in_h & 1) != 0) {
            return set_error(
                "a processed plane's height must be even when \"dh\" is "
                "false.");
        }
    }

    // device_id and num_streams are registered but never read: the core owns
    // the one device and sizes in-flight depth itself (exec pool ring).

    if (d->field > 1) {
        if (d->vi_out.numFrames > INT32_MAX / 2) {
            return set_error("resulting clip is too long.");
        }
        // numFrames == -1 is the unknown-length sentinel, not a length.
        if (d->vi_out.numFrames > 0) {
            d->vi_out.numFrames *= 2;
        }
        vsh::muldivRational(&d->vi_out.fpsNum, &d->vi_out.fpsDen, 2, 1);
    }
    if (d->dh) {
        if (d->vi_out.height > INT32_MAX / 2) {
            return set_error("resulting clip is too tall.");
        }
        d->vi_out.height *= 2;
    }

    d->host_timing = vsfeel_debug_probe("VSFEEL_NNEDI3_TIMING");

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }

    d->stage =
        env_flag_or("VSFEEL_NNEDI3_STAGE", vsfeel_stage_default(*d->gpu));
    d->ostage =
        env_flag_or("VSFEEL_NNEDI3_OSTAGE", vsfeel_ostage_default(*d->gpu));
    // The compact field halves the staged bytes but costs one copy region per
    // row: a measured NVIDIA win (270-280 -> 182-191 us at 1080p) and an RDNA3
    // loss (18 -> 228 us), so it comes from the device policy
    // (src/vsfeel_devices.h), not the OS.
    d->stage_field = env_flag_or("VSFEEL_NNEDI3_STAGE_FIELD",
                                 vsfeel_gpu_gates(*d->gpu).nnedi3_stage_field);

    // The packed half predictor computes in half, which needs the optional
    // shaderFloat16 feature; a device without it keeps the storage-only f16
    // kernels (f32 arithmetic, one half rounding on store).
    d->pred16 = d->half && d->gpu->feat_shader_float16 &&
                env_flag_default_on("VSFEEL_NNEDI3_PRED16");
    if (d->half && !d->pred16 && vsfeel_device_info_enabled()) {
        // The storage-only f16 kernels run this file's f32 arithmetic and are
        // bit-exact with the f32 path; say why the packed one is not in use.
        fprintf(stderr,
                "[nnedi3] packed half predictor off (shaderFloat16=%d)\n",
                d->gpu->feat_shader_float16);
    }

    // Weights: parse the embedded blob, prep, and pack the GPU layouts.
    PsOldWeights ps_old {};
    PsNewWeights ps_new {};
    ModelWeights model {};
    {
        const double pixel_half = fmt.sampleType == stFloat
                                      ? 0.5
                                      : static_cast<double>(d->peak) / 2.0;
        if (const auto err = parse_weights(nsize_v, nns_v, etype_v, d->pscrn,
                                           pixel_half, ps_old, ps_new, model)) {
            return set_error(*err);
        }
    }
    d->xdim = model.xdim;
    d->ydim = model.ydim;
    d->nns = model.nns;
    const size_t fs = static_cast<size_t>(d->xdim) * d->ydim;
    const size_t nns = static_cast<size_t>(d->nns);
    const size_t num_q = static_cast<size_t>(d->qual);

    // prescreener vec4 blob: transposed layer-0 + inline deeper layers
    std::vector<float> ps_blob;
    if (d->pscrn == 1) {
        ps_blob.resize(63 * 4, 0.0f);
        for (int k = 0; k < 48; ++k) {
            for (int n = 0; n < 4; ++n) {
                ps_blob[k * 4 + n] = ps_old.k0[n][k];
            }
        }
        for (int n = 0; n < 4; ++n) {
            ps_blob[48 * 4 + n] = ps_old.b0[n];
        }
        for (int n = 0; n < 4; ++n) {
            for (int k = 0; k < 4; ++k) {
                ps_blob[(49 + n) * 4 + k] = ps_old.k1[n][k];
            }
        }
        for (int n = 0; n < 4; ++n) {
            ps_blob[53 * 4 + n] = ps_old.b1[n];
        }
        for (int n = 0; n < 4; ++n) {
            for (int k = 0; k < 4; ++k) {
                ps_blob[(54 + n * 2) * 4 + k] = ps_old.k2[n][k];
                ps_blob[(55 + n * 2) * 4 + k] = ps_old.k2[n][4 + k];
            }
        }
        for (int n = 0; n < 4; ++n) {
            ps_blob[62 * 4 + n] = ps_old.b2[n];
        }
    } else if (d->pscrn >= 2) {
        ps_blob.resize(70 * 4, 0.0f);
        for (int k = 0; k < 64; ++k) {
            for (int n = 0; n < 4; ++n) {
                ps_blob[k * 4 + n] = ps_new.k0[n][k];
            }
        }
        for (int n = 0; n < 4; ++n) {
            ps_blob[64 * 4 + n] = ps_new.b0[n];
        }
        for (int n = 0; n < 4; ++n) {
            for (int k = 0; k < 4; ++k) {
                ps_blob[(65 + n) * 4 + k] = ps_new.k1[n][k];
            }
        }
        for (int n = 0; n < 4; ++n) {
            ps_blob[69 * 4 + n] = ps_new.b1[n];
        }
    } else {
        ps_blob.resize(4, 0.0f);
    }

    // predictor weights: (softmax, elliott) pairs in [q][k][p] order. The
    // packed half variant stores (sm[2k], sm[2k+1], el[2k], el[2k+1]) per
    // f16vec4 instead, i.e. two window elements per element of [q][k/2][p].
    std::vector<float> pdw_blob;
    std::vector<uint16_t> pdw16_blob;
    if (d->pred16) {
        pdw16_blob.resize(num_q * (fs / 2) * nns * 4);
        for (size_t q = 0; q < num_q; ++q) {
            const std::vector<float> & sm = q == 0 ? model.sm1 : model.sm2;
            const std::vector<float> & el = q == 0 ? model.el1 : model.el2;
            for (size_t k2 = 0; k2 < fs / 2; ++k2) {
                for (size_t p = 0; p < nns; ++p) {
                    const size_t base = ((q * (fs / 2) + k2) * nns + p) * 4;
                    pdw16_blob[base + 0] =
                        float_to_half(sm[p * fs + k2 * 2 + 0]);
                    pdw16_blob[base + 1] =
                        float_to_half(sm[p * fs + k2 * 2 + 1]);
                    pdw16_blob[base + 2] =
                        float_to_half(el[p * fs + k2 * 2 + 0]);
                    pdw16_blob[base + 3] =
                        float_to_half(el[p * fs + k2 * 2 + 1]);
                }
            }
        }
    } else {
        pdw_blob.resize(num_q * fs * nns * 2);
        for (size_t q = 0; q < num_q; ++q) {
            const std::vector<float> & sm = q == 0 ? model.sm1 : model.sm2;
            const std::vector<float> & el = q == 0 ? model.el1 : model.el2;
            for (size_t k = 0; k < fs; ++k) {
                for (size_t p = 0; p < nns; ++p) {
                    pdw_blob[((q * fs + k) * nns + p) * 2 + 0] = sm[p * fs + k];
                    pdw_blob[((q * fs + k) * nns + p) * 2 + 1] = el[p * fs + k];
                }
            }
        }
    }
    // predictor biases: (smB, elB) pairs in [q][p] order. The packed half
    // variant appends the prepped f32 weight row sums per neuron, which the
    // kernel needs to undo the window centering exactly ((x-mean)/std instead
    // of x/std), and which are only approximately zero after the half
    // rounding of the weights.
    std::vector<float> pdb_blob(num_q * (d->pred16 ? 4 : 2) * nns);
    for (size_t q = 0; q < num_q; ++q) {
        const std::vector<float> & sm = q == 0 ? model.sm1 : model.sm2;
        const std::vector<float> & el = q == 0 ? model.el1 : model.el2;
        const std::vector<float> & sm_b = q == 0 ? model.sm_b1 : model.sm_b2;
        const std::vector<float> & el_b = q == 0 ? model.el_b1 : model.el_b2;
        const size_t qbase = q * (d->pred16 ? 4 : 2) * nns;
        for (size_t p = 0; p < nns; ++p) {
            pdb_blob[qbase + p * 2 + 0] = sm_b[p];
            pdb_blob[qbase + p * 2 + 1] = el_b[p];
            if (!d->pred16) {
                continue;
            }
            double sm_sum = 0.0, el_sum = 0.0;
            for (size_t k = 0; k < fs; ++k) {
                sm_sum += sm[p * fs + k];
                el_sum += el[p * fs + k];
            }
            pdb_blob[qbase + (nns + p) * 2 + 0] = static_cast<float>(sm_sum);
            pdb_blob[qbase + (nns + p) * 2 + 1] = static_cast<float>(el_sum);
        }
    }

    // Push descriptor layout: one whole-buffer binding per shader buffer, so
    // each dispatch rebinds its own view of the planes and nothing is
    // allocated from a descriptor pool.
    {
        const auto result = gpu_push_set_layout(*d->gpu, 7);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, 6 * sizeof(int32_t));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }

    // The predictor streams the whole matrix per subgroup, so the weights go in
    // pure device-local memory: the device-local-and-host-visible type is a BAR
    // window whose shader reads measured several times slower (see
    // vsfeel_upload_table). One staging upload at creation.
    auto make_weights = [&](GpuBuffer & buf, const void * data, size_t bytes,
                            const char * what) -> std::string {
        std::string e =
            vsfeel_upload_table(*d->gpu, core, d->pool, data, bytes, buf);
        if (!e.empty()) {
            return std::string(what) + " buffer: " + e;
        }
        return {};
    };
    if (std::string e =
            make_weights(d->ps, ps_blob.data(), ps_blob.size() * sizeof(float),
                         "prescreener weights");
        !e.empty()) {
        return set_error(e);
    }
    if (d->pred16) {
        if (std::string e = make_weights(d->pdw, pdw16_blob.data(),
                                         pdw16_blob.size() * sizeof(uint16_t),
                                         "predictor weights");
            !e.empty()) {
            return set_error(e);
        }
    } else if (std::string e = make_weights(d->pdw, pdw_blob.data(),
                                            pdw_blob.size() * sizeof(float),
                                            "predictor weights");
               !e.empty()) {
        return set_error(e);
    }
    if (std::string e =
            make_weights(d->pdb, pdb_blob.data(),
                         pdb_blob.size() * sizeof(float), "predictor biases");
        !e.empty()) {
        return set_error(e);
    }

    // Shader blobs for this io depth (the entry point by role; dh is a
    // specialization constant).
    const uint32_t * pre_code = nullptr;
    size_t pre_size = 0;
    const uint32_t * pred_code = nullptr;
    size_t pred_size = 0;
    const uint32_t * pred_n4_code = nullptr;
    size_t pred_n4_size = 0;
    const uint32_t * pred_n4m_code = nullptr;
    size_t pred_n4m_size = 0;
    const uint32_t * pred_n4s_code = nullptr;
    size_t pred_n4s_size = 0;
    const uint32_t * keep_code = nullptr;
    size_t keep_size = 0;
    if (d->elem_bytes == 2 && !d->half) {
        pre_code = nnedi3_u16_prescreen_spv;
        pre_size = nnedi3_u16_prescreen_spv_size;
        pred_code = nnedi3_u16_predict_spv;
        pred_size = nnedi3_u16_predict_spv_size;
        pred_n4_code = nnedi3_u16_predict_n4_spv;
        pred_n4_size = nnedi3_u16_predict_n4_spv_size;
        pred_n4m_code = nnedi3_u16_predict_n4m_spv;
        pred_n4m_size = nnedi3_u16_predict_n4m_spv_size;
        pred_n4s_code = nnedi3_u16_predict_n4s_spv;
        pred_n4s_size = nnedi3_u16_predict_n4s_spv_size;
        keep_code = nnedi3_u16_keep_spv;
        keep_size = nnedi3_u16_keep_spv_size;
    } else if (d->half) {
        // One packed module covers every network (its f16vec4 tile is 9 KiB at
        // SHSTRIDE=288); the storage-only modules stay for a device without
        // shaderFloat16, where the f32 modules' PXP/stride selection applies.
        // Plain assignments (no ternary) keep tools/shader_limits.py able to
        // resolve which module each call site passes.
        if (d->pred16) {
            pre_code = nnedi3_f16_prescreen16_spv;
            pre_size = nnedi3_f16_prescreen16_spv_size;
            pred_code = nnedi3_f16_predict16_spv;
            pred_size = nnedi3_f16_predict16_spv_size;
        } else {
            pre_code = nnedi3_f16_prescreen_spv;
            pre_size = nnedi3_f16_prescreen_spv_size;
            pred_code = nnedi3_f16_predict_spv;
            pred_size = nnedi3_f16_predict_spv_size;
        }
        pred_n4_code = nnedi3_f16_predict_n4_spv;
        pred_n4_size = nnedi3_f16_predict_n4_spv_size;
        pred_n4m_code = nnedi3_f16_predict_n4m_spv;
        pred_n4m_size = nnedi3_f16_predict_n4m_spv_size;
        pred_n4s_code = nnedi3_f16_predict_n4s_spv;
        pred_n4s_size = nnedi3_f16_predict_n4s_spv_size;
        keep_code = nnedi3_f16_keep_spv;
        keep_size = nnedi3_f16_keep_spv_size;
    } else {
        pre_code = nnedi3_f32_prescreen_spv;
        pre_size = nnedi3_f32_prescreen_spv_size;
        pred_code = nnedi3_f32_predict_spv;
        pred_size = nnedi3_f32_predict_spv_size;
        pred_n4_code = nnedi3_f32_predict_n4_spv;
        pred_n4_size = nnedi3_f32_predict_n4_spv_size;
        pred_n4m_code = nnedi3_f32_predict_n4m_spv;
        pred_n4m_size = nnedi3_f32_predict_n4m_spv_size;
        pred_n4s_code = nnedi3_f32_predict_n4s_spv;
        pred_n4s_size = nnedi3_f32_predict_n4s_spv_size;
        keep_code = nnedi3_f32_keep_spv;
        keep_size = nnedi3_f32_keep_spv_size;
    }

    // The cooperative predictor needs one 32-lane subgroup per 4 pixels, and it
    // counts active lanes with the subgroup arithmetic intrinsics -- which
    // Vulkan does not mandate (only BASIC is). The prescreen ballots on top of
    // that; the kept-row writer uses no subgroup op at all.
    constexpr uint32_t kCoopInvocations = 128; // local_size_x of every kernel
    if (!d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) {
        return set_error(
            "device cannot run the NNEDI3 predictor kernel (it needs "
            "subgroup arithmetic operations).");
    }
    if (d->use_list &&
        !d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_BALLOT_BIT)) {
        return set_error(
            "device cannot run the NNEDI3 prescreen kernel (it needs "
            "subgroup ballot operations).");
    }
    uint32_t pred_subgroup_size = 0;
    if (!d->gpu->resolve_subgroup_size(32, kCoopInvocations,
                                       pred_subgroup_size)) {
        return set_error("device cannot run 32-lane subgroups "
                         "(required by the predictor kernel).");
    }

    // Predictor tile. One module serves the whole clip (the window and the io
    // depth are creation-time state), so it is resolved once, here, and named
    // in the banner. The measured rule stays the default: the PXP=8 module for
    // a narrow network, the 4 KiB tile for a window it covers, the 12 KiB one
    // where the device cannot hold 18 KiB, else the 18 KiB one that covers
    // every PXP=4 window. VSFEEL_NNEDI3_TILE / VSFEEL_NNEDI3_PXP force a
    // variant for a sweep; PXP is baked into the module's shared stride, so the
    // two must agree and a window the tile cannot hold is rejected here rather
    // than as a read past it.
    enum class PredictTile { kPxp8, kN4, kN4m, kN4s, kPacked };
    const int net_fs = d->xdim * d->ydim;
    const bool narrow = ((d->nns + 31) / 32 <= 2) && (net_fs <= 128);
    const uint32_t max_shared = d->gpu->limits.maxComputeSharedMemorySize;
    const auto tile_name = [](PredictTile t) {
        switch (t) {
        case PredictTile::kPxp8:
            return "pxp8";
        case PredictTile::kN4:
            return "n4";
        case PredictTile::kN4m:
            return "n4m";
        case PredictTile::kN4s:
            return "n4s";
        default:
            return "packed";
        }
    };
    const auto tile_lds = [](PredictTile t) {
        switch (t) {
        case PredictTile::kPxp8:
            return kPredictLdsPxp8;
        case PredictTile::kN4:
            return kPredictLdsN4;
        case PredictTile::kN4m:
            return kPredictLdsN4m;
        case PredictTile::kN4s:
            return kPredictLdsN4s;
        default:
            return kPredictLdsF16;
        }
    };
    // A PXP=4 row is one vec4, so `4 * SHSTRIDE` holds 4 subgroups of SHSTRIDE
    // rows each; the packed module's f16vec4 tile covers every network.
    const auto tile_window = [](PredictTile t) {
        switch (t) {
        case PredictTile::kN4s:
            return 64;
        case PredictTile::kN4m:
            return 192;
        default:
            return 288;
        }
    };
    const auto default_tile = [&] {
        if (net_fs <= 64) {
            return PredictTile::kN4s;
        }
        if (net_fs <= 192 && max_shared < kPredictLdsN4) {
            return PredictTile::kN4m;
        }
        return PredictTile::kN4;
    };
    const char * const tile_env = env_str("VSFEEL_NNEDI3_TILE");
    const int pxp_env = env_int("VSFEEL_NNEDI3_PXP", 0);
    if (pxp_env != 0 && pxp_env != 4 && pxp_env != 8) {
        return set_error(
            "\"VSFEEL_NNEDI3_PXP\" must be 4 or 8; leave it unset for auto.");
    }
    const auto tile_auto = [&]() {
        if (d->pred16) {
            return PredictTile::kPacked;
        }
        if (pxp_env == 8) {
            return PredictTile::kPxp8;
        }
        if (pxp_env == 0 && narrow) {
            return PredictTile::kPxp8;
        }
        return default_tile();
    };
    PredictTile pick = tile_auto();
    if (tile_env != nullptr && std::strcmp(tile_env, "auto") != 0) {
        if (std::strcmp(tile_env, "packed") == 0) {
            pick = PredictTile::kPacked;
        } else if (std::strcmp(tile_env, "pxp8") == 0) {
            pick = PredictTile::kPxp8;
        } else if (std::strcmp(tile_env, "n4") == 0) {
            pick = PredictTile::kN4;
        } else if (std::strcmp(tile_env, "n4m") == 0) {
            pick = PredictTile::kN4m;
        } else if (std::strcmp(tile_env, "n4s") == 0) {
            pick = PredictTile::kN4s;
        } else {
            return set_error(
                "\"VSFEEL_NNEDI3_TILE\" must be auto, packed, pxp8, n4, n4m "
                "or n4s.");
        }
    }
    if (pick == PredictTile::kPacked && !d->pred16) {
        return set_error(
            "\"VSFEEL_NNEDI3_TILE=packed\" needs an f16 clip and the "
            "shaderFloat16 feature.");
    }
    if (pick != PredictTile::kPacked && d->pred16) {
        return set_error(
            "the packed half predictor is one module at 4 pixels per subgroup; "
            "use a u16 or f32 clip to sweep \"VSFEEL_NNEDI3_TILE\".");
    }
    if (pick == PredictTile::kPxp8 && pxp_env == 4) {
        return set_error(
            "\"VSFEEL_NNEDI3_TILE=pxp8\" runs the PXP=8 module; drop "
            "\"VSFEEL_NNEDI3_PXP=4\" or the tile.");
    }
    if (pick != PredictTile::kPxp8 && pick != PredictTile::kPacked &&
        pxp_env == 8) {
        return set_error("\"" + std::string(tile_name(pick)) +
                         "\" is a PXP=4 module; drop \"VSFEEL_NNEDI3_PXP=8\" "
                         "or the tile.");
    }
    if (pick == PredictTile::kPxp8 && !narrow) {
        return set_error("the PXP=8 predictor needs at most two 32-neuron "
                         "network blocks and a window of at most 128 pixels; "
                         "this network is nns=" +
                         std::to_string(d->nns) + " over " +
                         std::to_string(net_fs) + " pixels.");
    }
    if (pick != PredictTile::kPxp8 && pick != PredictTile::kPacked &&
        net_fs > tile_window(pick)) {
        return set_error("\"" + std::string(tile_name(pick)) +
                         "\" holds a window of at most " +
                         std::to_string(tile_window(pick)) +
                         " pixels; this network is " + std::to_string(net_fs) +
                         ".");
    }
    const uint32_t pred_lds = tile_lds(pick);
    if (pred_lds > max_shared) {
        return set_error(
            "the " + std::string(tile_name(pick)) + " predictor tile needs " +
            std::to_string(pred_lds) +
            " bytes of workgroup memory, more than this device's " +
            std::to_string(max_shared) + ".");
    }
    const uint32_t * pred_sel_code = pred_code;
    size_t pred_sel_size = pred_size;
    if (pick == PredictTile::kN4) {
        pred_sel_code = pred_n4_code;
        pred_sel_size = pred_n4_size;
    } else if (pick == PredictTile::kN4m) {
        pred_sel_code = pred_n4m_code;
        pred_sel_size = pred_n4m_size;
    } else if (pick == PredictTile::kN4s) {
        pred_sel_code = pred_n4s_code;
        pred_sel_size = pred_n4s_size;
    }
    if (vsfeel_device_info_enabled()) {
        // One line per created filter naming the predictor that will run: a
        // feature- or env-selected variant is invisible in the pixels, so this
        // is what a test pins it by.
        fprintf(stderr, "[nnedi3] io=%s predictor=%s tile=%s lds=%u B\n",
                d->half ? "f16" : (d->elem_bytes == 2 ? "u16" : "f32"),
                d->pred16 ? "f16-packed" : (d->half ? "f16-storage" : "f32"),
                tile_name(pick), pred_lds);
    }

    // Per-plane geometry, grids and pipelines, deduplicated across identical
    // planes. The predictor module is the one resolved above for every plane.
    const uint32_t max_grid_x = d->gpu->limits.maxComputeWorkGroupCount[0];
    const uint32_t max_grid_y = d->gpu->limits.maxComputeWorkGroupCount[1];

    // A dispatch may not exceed the device's per-dimension workgroup count
    // (Vulkan guarantees only 65535, and this box reports exactly that in Y), so
    // a 1D grid wider than X is folded into Y -- every kernel here linearizes
    // the workgroup id as ID.y * NumWorkGroups.x + ID.x. Y carries the same
    // limit, hence the error.
    auto fold_grid = [&](uint64_t groups, const char * what, uint32_t & gx_out,
                         uint32_t & gy_out) -> std::optional<std::string> {
        std::string message;
        if (!vsfeel_fold_grid(d->gpu->limits, groups, what, gx_out, gy_out,
                              message)) {
            return message;
        }
        return std::nullopt;
    };
    struct Key {
        int w, rows, pscrn, xdim, ydim, nns, qual;
    };
    std::array<Key, 3> keys {};
    std::array<VkPipeline, 3> pre_pipes {};
    std::array<VkPipeline, 3> pred_pipes {};
    std::array<VkPipeline, 3> keep_pipes {};
    int n_keys = 0;
    VkDeviceSize list_run = 0;

    for (int plane = 0; plane < fmt.numPlanes; ++plane) {
        // Geometry follows the INPUT clip (d->vi), not the output: rows is
        // the field height (input rows in dh mode, half otherwise). dh
        // requires every plane to be processed, so there is no skipped-plane
        // keep writer any more.
        if (!d->process[plane]) {
            continue;
        }
        auto & cfg = d->planes[plane];
        const int in_w =
            plane == 0 ? d->vi->width : d->vi->width >> fmt.subSamplingW;
        const int in_h =
            plane == 0 ? d->vi->height : d->vi->height >> fmt.subSamplingH;
        cfg.width = in_w;
        cfg.rows = d->dh ? in_h : in_h / 2;
        if (static_cast<int64_t>(cfg.width) * cfg.rows >= (int64_t(1) << 31) ||
            cfg.rows < 1 || cfg.width < 1) {
            return set_error("plane geometry out of range.");
        }

        // Which source rows a one-field read touches, per parity. The byte
        // offsets need the stride, which is not known until a frame arrives, so
        // this holds the row indices and the frame path multiplies by the
        // stride; dh stages whole and leaves both lists empty.
        if (!d->dh) {
            for (int par = 0; par < 2; ++par) {
                auto & rows = cfg.stage_rows[par];
                rows.resize(static_cast<size_t>(cfg.rows));
                for (int f = 0; f < cfg.rows; ++f) {
                    rows[static_cast<size_t>(f)] = 2 * f + par;
                }
            }
        }

        // prescreen: one thread per pixel group (P=1 old, P=4 new), one
        // group of 128 threads. The shader groups pixels per ROW as
        // ceil(width/P), so the grid must cover rows*ceil(width/P)
        // threads -- never ceil(width*rows/P), which leaves the tail of
        // every non-divisible row unwritten. Only the list path dispatches
        // it, so only that path has to fit the device's group count.
        if (d->use_list) {
            const uint32_t pps = d->pscrn == 1 ? 1 : 4;
            const uint32_t groups_per_row =
                (static_cast<uint32_t>(cfg.width) + pps - 1) / pps;
            if (auto e = fold_grid(
                    (static_cast<uint32_t>(cfg.rows) * groups_per_row + 127) /
                        128,
                    "prescreen", cfg.pre_grid_x, cfg.pre_grid_y)) {
                return set_error(*e);
            }
        }
        // cooperative direct grid (pscrn==0): 4 subgroups x PXP pixels per
        // 128-thread workgroup, with the selected module's PXP (the packed half
        // predictor is PXP=4).
        const uint32_t ppg =
            static_cast<uint32_t>(pick == PredictTile::kPxp8 ? 4 * 8 : 4 * 4);
        if (auto e = fold_grid((static_cast<uint32_t>(cfg.width) *
                                    static_cast<uint32_t>(cfg.rows) +
                                ppg - 1) /
                                   ppg,
                               "direct predictor", cfg.pred_grid_direct_x,
                               cfg.pred_grid_direct_y)) {
            return set_error(*e);
        }

        // Scratch regions: the list holds one uint per field pixel, then this
        // plane's 16-byte indirect struct.
        const VkDeviceSize list_offset = align32(list_run);
        list_run = align32(list_offset + static_cast<VkDeviceSize>(cfg.width) *
                                             cfg.rows * sizeof(uint32_t));
        cfg.ind_offset = align32(list_run);
        list_run = align32(cfg.ind_offset + 16);
        cfg.list_elem = static_cast<int32_t>(list_offset / 4);
        cfg.ind_elem = static_cast<int32_t>(cfg.ind_offset / 4);

        // The kept-row writer's grid is linearized over x and y, and each
        // 256-thread workgroup covers 1024 samples (four per thread), so a 4K
        // double-rate plane stays under the 65535-group x limit.
        {
            const int64_t total = static_cast<int64_t>(cfg.rows) * cfg.width;
            const int64_t per_group = 256 * 4;
            const int64_t gx = std::clamp<int64_t>(
                (total + per_group - 1) / per_group, 1, max_grid_x);
            cfg.keep_grid_x = static_cast<uint32_t>(gx);
            cfg.keep_grid_y = static_cast<uint32_t>(std::clamp<int64_t>(
                (total + per_group * gx - 1) / (per_group * gx), 1,
                max_grid_y));
        }

        int ki = 0;
        for (; ki < n_keys; ++ki) {
            if (keys[ki].w == cfg.width && keys[ki].rows == cfg.rows &&
                keys[ki].pscrn == d->pscrn && keys[ki].xdim == d->xdim &&
                keys[ki].ydim == d->ydim && keys[ki].nns == d->nns &&
                keys[ki].qual == d->qual) {
                break;
            }
        }
        if (ki == n_keys) {
            const Nnedi3Spec spec { cfg.width,
                                    cfg.rows,
                                    d->peak,
                                    d->pscrn,
                                    d->xdim,
                                    d->ydim,
                                    d->nns,
                                    d->qual,
                                    d->use_list ? 1 : 0,
                                    d->dh ? 1 : 0,
                                    (d->stage && d->stage_field && !d->dh)
                                        ? 1
                                        : 0 };
            // Each handle lands in d->planes the moment it is created: a later
            // create for this key (keep is the 256-invocation one) can still
            // fail, and the destructor walks only d->planes, so a handle left
            // in a local staging array would leak.
            if (d->process[plane]) {
                if (d->use_list) {
                    const auto result =
                        create_pipeline(*d->gpu, spec, pre_code, pre_size,
                                        d->pipeline_layout, pred_subgroup_size,
                                        GpuWorkgroup { .x = kCoopInvocations },
                                        /*full_subgroups=*/true);
                    if (std::holds_alternative<std::string>(result)) {
                        return set_error(std::get<std::string>(result));
                    }
                    pre_pipes[n_keys] = std::get<VkPipeline>(result);
                    cfg.pre_pipeline = pre_pipes[n_keys];
                }
                {
                    const auto result = create_pipeline(
                        *d->gpu, spec, pred_sel_code, pred_sel_size,
                        d->pipeline_layout, pred_subgroup_size,
                        GpuWorkgroup { .x = kCoopInvocations,
                                       .shared_bytes = pred_lds },
                        /*full_subgroups=*/true);
                    if (std::holds_alternative<std::string>(result)) {
                        return set_error(std::get<std::string>(result));
                    }
                    pred_pipes[n_keys] = std::get<VkPipeline>(result);
                    cfg.pred_pipeline = pred_pipes[n_keys];
                }
            }
            {
                const auto result = create_pipeline(
                    *d->gpu, spec, keep_code, keep_size, d->pipeline_layout, 0,
                    GpuWorkgroup { .x = 256 });
                if (std::holds_alternative<std::string>(result)) {
                    return set_error(std::get<std::string>(result));
                }
                keep_pipes[n_keys] = std::get<VkPipeline>(result);
                cfg.keep_pipeline = keep_pipes[n_keys];
            }
            keys[n_keys] = { cfg.width, cfg.rows, d->pscrn, d->xdim,
                             d->ydim,   d->nns,   d->qual };
            ++n_keys;
        } else {
            // A key already built by an earlier plane: share its handles.
            cfg.pre_pipeline = pre_pipes[ki];
            cfg.pred_pipeline = pred_pipes[ki];
            cfg.keep_pipeline = keep_pipes[ki];
        }
    }
    d->scratch_bytes = d->use_list ? std::max<VkDeviceSize>(list_run, 16) : 4;
    if (d->scratch_bytes > d->gpu->limits.maxStorageBufferRange) {
        return set_error(
            "the per-frame scratch (" + std::to_string(d->scratch_bytes) +
            " bytes) exceeds this device's maxStorageBufferRange (" +
            std::to_string(d->gpu->limits.maxStorageBufferRange) +
            " bytes); lower the frame size");
    }
    // The range is one buffer; the allowance is what the pool may keep in
    // flight, so an eighth of it is this filter's share (the same fraction
    // WNNM and EEDI3 use). A device that reports no allowance skips the check.
    if (const VkDeviceSize vram = vsfeel_vram_limit(*d->gpu, core);
        vram > 0 && d->scratch_bytes > vram / 8) {
        return set_error(
            "the per-frame scratch (" + std::to_string(d->scratch_bytes) +
            " bytes) exceeds an eighth of the device's VRAM allowance (" +
            std::to_string(vram / 8) +
            " bytes); lower the frame size or raise the allowance");
    }

    // The output plane is `2 * rows` tall either way (dh doubles the input
    // height instead of the field), and it is the larger of the two scratch
    // allocations. One no buffer can hold has to fail on the constructor, not
    // on every get_frame; the scratch checks above come first so their
    // messages keep naming the buffer that is actually the budget's problem.
    for (int plane = 0; plane < fmt.numPlanes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }
        const auto & cfg = d->planes[plane];
        const int64_t out_bytes =
            static_cast<int64_t>(cfg.width) * 2 * cfg.rows * d->elem_bytes;
        if (out_bytes >
            static_cast<int64_t>(d->gpu->limits.maxStorageBufferRange)) {
            return set_error(
                "plane " + std::to_string(plane) + "'s output (" +
                std::to_string(cfg.width) + "x" + std::to_string(2 * cfg.rows) +
                ", " + std::to_string(out_bytes) +
                " bytes) exceeds this device's maxStorageBufferRange (" +
                std::to_string(d->gpu->limits.maxStorageBufferRange) +
                " bytes); lower the frame size");
        }
    }

    // GPU-timing probe: only when the queue family can timestamp at all, since
    // a timestamp write where timestampValidBits is 0 can hang the engine.
    // VSFEEL_NNEDI3_GPUTRACE=<frame>; the former _TSTAMP spelling still works.
    d->gpu_trace_frame = env_str("VSFEEL_NNEDI3_GPUTRACE")
                             ? env_int("VSFEEL_NNEDI3_GPUTRACE", 100)
                             : env_int("VSFEEL_NNEDI3_TSTAMP", 100);
    d->gpu_trace = vsfeel_debug_probe_alias("VSFEEL_NNEDI3_GPUTRACE",
                                            "VSFEEL_NNEDI3_TSTAMP") &&
                   vsfeel_probe_timestamps(*d->gpu, "NNEDI3");
    if (d->gpu_trace) {
        VkQueryPoolCreateInfo qp_info {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 6
        };
        if (d->gpu->vk->vkCreateQueryPool(d->gpu->device, &qp_info, nullptr,
                                          &d->probe.query) != VK_SUCCESS) {
            d->probe.query = VK_NULL_HANDLE;
            d->gpu_trace = false;
        }
    }
    if (d->gpu_trace) {
        auto e =
            gpu_make_buffer(*d->gpu, core, 6 * sizeof(uint64_t), d->probe.buf,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            0, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!e.empty() || d->probe.buf.mapped == nullptr) {
            d->gpu_trace = false;
        } else {
            d->probe.map = static_cast<uint64_t *>(d->probe.buf.mapped);
        }
    }

    VSFilterDependency deps[1] = {
        { d->node, d->field > 1 ? rpGeneral : rpStrictSpatial }
    };

    Nnedi3Data * data = d.release();

    // ffGPUOutput: the frames this filter returns live in VRAM and carry their
    // own producer pairs, so the core never downloads them for a consumer that
    // does not need host pixels.
    VSNode * result = vsapi->createVideoFilterEx2(
        "NNEDI3", &data->vi_out, Nnedi3GetFrame, Nnedi3Free, fmParallel,
        ffGPUOutput, deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("NNEDI3", -1, "filter creation failed",
                           data->gpu.get());
        Nnedi3Free(data, core, vsapi);
        vsapi->mapSetError(out, "NNEDI3: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_nnedi3(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    // Under the R80 GPU API every input and the output are GPU resident: the
    // core inserts the upload for a CPU clip and a GPUDownload for a CPU
    // consumer, so the filter itself never moves a frame.
    vspapi->registerFunction("NNEDI3",
                             "clip:vnode:gpu;"
                             "field:int;"
                             "dh:int:opt;"
                             "planes:int[]:opt;"
                             "nsize:int:opt;"
                             "nns:int:opt;"
                             "qual:int:opt;"
                             "etype:int:opt;"
                             "pscrn:int:opt;"
                             "device_id:int:opt;"
                             "num_streams:int:opt;",
                             "clip:vnode:gpu;", Nnedi3Create, nullptr, plugin);
}
