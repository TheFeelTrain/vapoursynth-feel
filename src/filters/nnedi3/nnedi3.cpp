#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numbers>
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

#include "foreign_device.h"
#include "vsfeel.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// NNEDI3 — intra-field interpolator on the core's Vulkan device (the R80 GPU
// API: vnode:gpu in, ffGPUOutput out, one exec pool).
//
// vsfeel's own implementation of the predictor/prescreener math both GPU
// references compute (nnedi3vk and vszipcu agree bit-exactly, see
// notes/NNEDI3.md). nnedi3_weights.bin is the one of tritical's filter in
// dubhater's port (https://github.com/dubhater/vapoursynth-nnedi3, Copyright (C)
// 2010-2011 Kevin Stone, GPL-2.0-or-later). Parts of this file are from nnedi3vk
// (https://github.com/HolyWu/VapourSynth-nnedi3vk, Copyright (C) 2026 Holy Wu,
// GPL-3.0-or-later) and vapoursynth-zipcu
// (https://github.com/dnjulek/vapoursynth-zipcu, Copyright (c) 2026 Julek, MIT
// licence). The filter moves no pixels itself: the kernels read the
// source frame plane (directly or from a per-frame copy) at its own row pitch
// and write kept rows and interpolated rows into the output frame's planes
// (directly or through a staged copy), so the whole frame is one recorded
// command buffer whose synchronization travels as the producer pairs the exec
// pool publishes.
//
// Per plane (nnedi3.comp):
//   ENTRY_PRESCREEN kept rows, cubic taps + prescreener decision; lists the
//                   groups of four with a rejected pixel and maintains the
//                   indirect grid size
//   ENTRY_PREDICT   the network over the listed groups, launched indirectly
// ---------------------------------------------------------------------------

// Window / network tables indexed by the filter arguments.
constexpr int NNEDI3_XDIM[7] { 8, 16, 32, 48, 8, 16, 32 };
constexpr int NNEDI3_YDIM[7] { 6, 6, 6, 6, 4, 4, 4 };
constexpr int NNEDI3_NNS[5] { 16, 32, 64, 128, 256 };

constexpr uint32_t kPrescreenInvocations = 64;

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
// Tensor cores (COOPVEC in the shader)
// ---------------------------------------------------------------------------

// The command that lays a matrix out for the tensor cores, or null where the
// core's device cannot run that predictor. Vulkan returns null for a command
// whose extension the device was created without, so this asks what the core
// enabled, not what the GPU could do.
static PFN_vkConvertCooperativeVectorMatrixNV
coopvec_convert(const GPUDevice & gpu, VSCore * core) {
    char err[256] {};
    VSVulkanCoreHandles handles {};
    if (gpu.api->getVulkanHandles(core, &handles, err, sizeof(err))) {
        return nullptr;
    }
    const auto device_proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        handles.getInstanceProcAddr(handles.instance, "vkGetDeviceProcAddr"));
    const auto convert =
        reinterpret_cast<PFN_vkConvertCooperativeVectorMatrixNV>(
            device_proc(gpu.device, "vkConvertCooperativeVectorMatrixNV"));
    if (convert == nullptr) {
        return nullptr;
    }
    VkPhysicalDeviceCooperativeVectorFeaturesNV coopvec {};
    coopvec.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
    VkPhysicalDeviceVulkan12Features f12 {};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.pNext = &coopvec;
    VkPhysicalDeviceFeatures2 features {};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &f12;
    gpu.vk->vkGetPhysicalDeviceFeatures2(handles.physicalDevice, &features);
    return coopvec.cooperativeVector && f12.shaderFloat16 ? convert : nullptr;
}

// The network as products of up to 64 sums: the softmax weights of half as many
// neurons, then their elliott weights, in half and in the driver's own layout,
// and at the end their biases in f32. Returns the bytes per product, 0 on
// failure.
static size_t coopvec_weights(PFN_vkConvertCooperativeVectorMatrixNV convert,
                              VkDevice device, const ModelWeights & model,
                              int qual, std::vector<float> & out) {
    const size_t nns = model.nns;
    const size_t fs = static_cast<size_t>(model.xdim) * model.ydim;
    const size_t sums = std::min<size_t>(2 * nns, 64);
    const size_t half = sums / 2;

    std::vector<float> rows(sums * fs);
    VkConvertCooperativeVectorMatrixInfoNV matrix {};
    matrix.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
    matrix.srcSize = rows.size() * sizeof(float);
    matrix.srcComponentType = VK_COMPONENT_TYPE_FLOAT32_KHR;
    matrix.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
    matrix.numRows = static_cast<uint32_t>(sums);
    matrix.numColumns = static_cast<uint32_t>(fs);
    matrix.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
    matrix.srcStride = fs * sizeof(float);
    matrix.dstLayout =
        VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
    size_t matrix_bytes = 0;
    matrix.pDstSize = &matrix_bytes;
    if (convert(device, &matrix) != VK_SUCCESS) {
        return 0;
    }
    // A product starts at a multiple of 64 bytes.
    const size_t bias_bytes = sums * sizeof(float);
    const size_t stride = (matrix_bytes + bias_bytes + 63) / 64 * 64;
    out.assign(qual * nns / half * stride / sizeof(float), 0.0f);
    auto * to = reinterpret_cast<std::byte *>(out.data());
    matrix.srcData.hostAddress = rows.data();
    for (int q = 0; q < qual; ++q) {
        const auto & sm = q == 0 ? model.sm1 : model.sm2;
        const auto & el = q == 0 ? model.el1 : model.el2;
        const auto & sm_b = q == 0 ? model.sm_b1 : model.sm_b2;
        const auto & el_b = q == 0 ? model.el_b1 : model.el_b2;
        for (size_t p = 0; p < nns; p += half, to += stride) {
            // The softmax side counts in powers of two.
            const auto log2e = [](float v) {
                return static_cast<float>(v * std::numbers::log2e);
            };
            std::transform(&sm[p * fs], &sm[p * fs] + half * fs, rows.data(),
                           log2e);
            std::copy_n(&el[p * fs], half * fs, &rows[half * fs]);
            matrix.dstData.hostAddress = to;
            if (convert(device, &matrix) != VK_SUCCESS) {
                return 0;
            }
            auto * bias = reinterpret_cast<float *>(to + stride - bias_bytes);
            std::transform(&sm_b[p], &sm_b[p] + half, bias, log2e);
            std::copy_n(&el_b[p], half, bias + half);
        }
    }
    return stride;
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
    VkPipeline pre_pipeline {};
    // The second is for short lists and may be null.
    std::array<VkPipeline, 2> pred_pipelines {};
    int32_t list_elem {}; // the rejected-group list, uint offset into scratch
};

// VSFEEL_NNEDI3_GPUTRACE=<frame>: one warm frame stamps five points into a query
// pool, whose results the same command buffer copies into a mapped buffer. The
// host waits that submission out once to read them. The stages are head /
// staged-input / prescreen done / predict done / publish done, so a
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
    int xdim {}, ydim {}, nns {};
    bool process[3] { true, true, true };
    bool all_process { true };

    std::shared_ptr<GPUDevice> gpu;
    std::unique_ptr<ForeignSession> foreign;
    const GPUDevice * exec_gpu {};
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    GpuPipelines pipelines;
    // The prescreener's weights with the predictor's biases (uniform), and the
    // predictor's weights (storage): pure device-local buffers, filled through
    // one staging upload at creation (see vsfeel_upload_table).
    GpuBuffer tables {};
    GpuBuffer weights {};
    static constexpr int kForeignInflight = 4;
    ForeignBuffer f_tables {};
    ForeignBuffer f_weights {};
    std::array<ForeignBuffer, kForeignInflight> f_scratch {};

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
        bool safe_to_destroy = true;
        if (foreign) {
            safe_to_destroy = vsGPUDrainSafeToDestroy(foreign->wait_idle());
        } else if (pool) {
            // The pool drains every submission it made before it returns, so
            // the pipelines, layouts and buffers below are safe to destroy
            // afterwards.
            gpu->api->freeGPUExecPool(pool);
            pool = nullptr;
        }
        const GPUDevice * g = exec_gpu ? exec_gpu : gpu.get();
        if (safe_to_destroy) {
            VkDevice dev = g->device;
            pipelines.destroy(*g);
            if (pipeline_layout) {
                g->vk->vkDestroyPipelineLayout(dev, pipeline_layout, nullptr);
            }
            if (set_layout) {
                g->vk->vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
            }
            if (foreign) {
                for (ForeignBuffer & b : f_scratch) {
                    foreign->destroy_buffer(b);
                }
                foreign->destroy_buffer(f_tables);
                foreign->destroy_buffer(f_weights);
            } else {
                gpu_destroy_buffer(*gpu, tables);
                gpu_destroy_buffer(*gpu, weights);
                if (probe.query) {
                    gpu->vk->vkDestroyQueryPool(gpu->device, probe.query,
                                                nullptr);
                }
                gpu_destroy_buffer(*gpu, probe.buf);
            }
        }
        foreign.reset();
        exec_gpu = nullptr;
    }
};

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

struct Nnedi3Spec {
    int32_t width, rows, peak, pscrn, xdim, ydim, nns, qual, dh;
    uint32_t lanes;
    int32_t pinned;
    uint32_t invocations;
    int32_t step, slices;
    uint32_t workgroup_groups;
    uint32_t short_list, short_workgroup_groups;
    int32_t is_short;
};

static constexpr std::array<VkSpecializationMapEntry, 18> spec_entries = [] {
    std::array<VkSpecializationMapEntry, 18> e {};
    for (uint32_t i = 0; i < 18; ++i) {
        e[i] = { i, i * static_cast<uint32_t>(sizeof(int32_t)),
                 sizeof(int32_t) };
    }
    return e;
}();

static void add_pipeline(GpuPipelines & pipelines, VkPipeline & handle,
                         const Nnedi3Spec & spec, const uint32_t * code,
                         size_t code_size, VkPipelineLayout layout,
                         GpuWorkgroup workgroup,
                         uint32_t required_subgroup_size = 0) {

    pipelines.add(handle, code, code_size, layout, spec_entries.data(), &spec,
                  static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                  "nnedi3", required_subgroup_size, workgroup,
                  required_subgroup_size != 0);
}

// The indirect struct arrives through vkCmdUpdateBuffer, and prescreen's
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

static void nnedi3_push_slices(const GPUDevice & g, VkCommandBuffer cmd,
                               VkPipelineLayout layout,
                               const ForeignBufferSlice * slices,
                               uint32_t count) {
    VkDescriptorBufferInfo infos[4] {};
    VkWriteDescriptorSet writes[4] {};
    for (uint32_t i = 0; i < count; ++i) {
        infos[i] = { slices[i].buffer, slices[i].offset, slices[i].range };
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    g.vk->vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                                 count, writes);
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
        if (d->foreign && !d->all_process) {
            vsapi->requestFrameFilter(sn, d->node, frameCtx);
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const int numPlanes = std::min(d->vi->format.numPlanes, 3);

    auto compute_parity = [&](const VSFrame * prop_src) {
        const int default_parity = (d->field == 0 || d->field == 2) ? 1 : 0;
        int err = 0;
        int p = default_parity;
        const VSMap * props = vsapi->getFramePropertiesRO(prop_src);
        if (d->dh) {
            p = vsapi->mapGetIntSaturated(props, "_Field", 0, &err);
            if (err) {
                p = default_parity;
            }
        } else if (d->field > 1) {
            const int field_based =
                vsapi->mapGetIntSaturated(props, "_FieldBased", 0, &err);
            if (field_based == VSC_FIELD_BOTTOM) {
                p = 1;
            } else if (field_based == VSC_FIELD_TOP) {
                p = 0;
            } else {
                p = default_parity;
            }
            if (n & 1) {
                p = !p;
            }
        } else {
            p = d->field == 0 ? 1 : 0;
        }
        return !!p;
    };

    if (d->foreign) {
        vsfeel_trace_frame_begin();
        char err[512] {};
        const VSFrame * orig = nullptr;
        if (!d->all_process) {
            orig = vsfeel_get_frame(vsapi, sn, d->node, frameCtx, "NNEDI3",
                                    "the source frame could not be fetched",
                                    d->gpu.get());
            if (!orig) {
                return nullptr;
            }
        }
        const VSFrame * src = d->gpu->api->getExportableFrameFilter(
            sn, d->node, frameCtx, err, sizeof(err));
        if (!src) {
            if (orig) {
                vsapi->freeFrame(orig);
            }
            const std::string msg = "getExportableFrameFilter failed: "s + err;
            vsfeel_trace_error("NNEDI3", n, msg, d->gpu.get());
            vsapi->setFilterError(("NNEDI3: " + msg).c_str(), frameCtx);
            return nullptr;
        }
        const VSFrame * prop_src = orig ? orig : src;
        const int parity = compute_parity(prop_src);

        ForeignPlaneRef src_refs[3] {};
        int proc_planes[3] {};
        int src_strides[3] {};
        int dst_strides[3] {};
        int proc_count = 0;
        for (int p = 0; p < numPlanes; ++p) {
            if (!d->process[p]) {
                continue;
            }
            src_refs[proc_count] = { src, p };
            proc_planes[proc_count] = p;
            src_strides[proc_count] =
                static_cast<int>(vsapi->getStride(src, p) / d->elem_bytes);
            ++proc_count;
        }

        VSFrame * dst = nullptr;
        const auto prepare_fn = [&](ForeignPlaneRef * dst_refs, int & dst_count,
                                    int & num_chunks) -> std::string {
            const int pl[] = { 0, 1, 2 };
            const VSFrame * fr[] = { d->process[0] ? nullptr : orig,
                                     d->process[1] ? nullptr : orig,
                                     d->process[2] ? nullptr : orig };
            dst = d->all_process
                      ? d->gpu->api->newGPUVideoFrame(
                            &d->vi_out.format, d->vi_out.width,
                            d->vi_out.height, prop_src, core)
                      : vsapi->newVideoFrame2(&d->vi_out.format,
                                              d->vi_out.width, d->vi_out.height,
                                              fr, pl, prop_src, core);
            if (!dst) {
                return "failed to allocate the output frame";
            }
            for (int i = 0; i < proc_count; ++i) {
                const int p = proc_planes[i];
                dst_refs[i] = { dst, p };
                dst_strides[i] =
                    static_cast<int>(vsapi->getStride(dst, p) / d->elem_bytes);
            }
            dst_count = proc_count;
            num_chunks = 1;
            return {};
        };

        const auto record_fn = [&](VkCommandBuffer cmd,
                                   [[maybe_unused]] int chunk_idx,
                                   const ForeignBufferSlice * src_slices,
                                   const ForeignBufferSlice * dst_slices) {
            const GPUDevice & g = *d->exec_gpu;
            const ForeignBuffer & scratch =
                d->f_scratch[static_cast<size_t>(d->foreign->current_slot())];
            if (d->use_list) {
                static constexpr std::array<uint32_t, 3 * 8> reset = [] {
                    std::array<uint32_t, 3 * 8> r {};
                    for (size_t i = 0; i < r.size(); i += 4) {
                        r[i + 1] = r[i + 2] = 1;
                    }
                    return r;
                }();
                g.vk->vkCmdUpdateBuffer(cmd, scratch.buffer, 0, sizeof(reset),
                                        reset.data());
                barrier_transfer_to_compute(g, cmd);
            }
            gpu_push_uniform_blocks(g, cmd, d->pipeline_layout, 4,
                                    d->f_tables.buffer, VK_WHOLE_SIZE, 1);

            const int32_t max_gx = static_cast<int32_t>(std::min<uint32_t>(
                g.limits.maxComputeWorkGroupCount[0], INT32_MAX));
            const ForeignBufferSlice scratch_slice { scratch.buffer, 0,
                                                     VK_WHOLE_SIZE };
            const ForeignBufferSlice weights_slice { d->f_weights.buffer, 0,
                                                     VK_WHOLE_SIZE };

            auto bind_plane = [&](int i) {
                const int p = proc_planes[i];
                const auto & cfg = d->planes[p];
                const ForeignBufferSlice slices[4] {
                    src_slices[i], dst_slices[i],
                    d->use_list ? scratch_slice : src_slices[i], weights_slice
                };
                nnedi3_push_slices(g, cmd, d->pipeline_layout, slices, 4);
                const std::array<int32_t, 6> push {
                    cfg.list_elem, src_strides[i], dst_strides[i],
                    parity,        p * 8,          max_gx
                };
                gpu_push_constants(g, cmd, d->pipeline_layout, push.data(),
                                   sizeof(push));
            };

            for (int i = 0; i < proc_count; ++i) {
                const int p = proc_planes[i];
                bind_plane(i);
                g.vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        d->planes[p].pre_pipeline);
                g.vk->vkCmdDispatch(cmd, d->planes[p].pre_grid_x,
                                    d->planes[p].pre_grid_y, 1);
            }
            if (d->use_list) {
                barrier_prescreen_to_predict(g, cmd);
            }
            for (int i = 0; i < proc_count; ++i) {
                const int p = proc_planes[i];
                const auto & cfg = d->planes[p];
                bind_plane(i);
                for (size_t k = 0; k < cfg.pred_pipelines.size(); ++k) {
                    if (!cfg.pred_pipelines[k]) {
                        continue;
                    }
                    g.vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            cfg.pred_pipelines[k]);
                    if (d->use_list) {
                        g.vk->vkCmdDispatchIndirect(
                            cmd, scratch.buffer,
                            (static_cast<VkDeviceSize>(p) * 2 + k) * 16);
                    } else {
                        g.vk->vkCmdDispatch(cmd, cfg.pred_grid_direct_x,
                                            cfg.pred_grid_direct_y, 1);
                    }
                }
            }
        };

        if (auto e = d->foreign->run_frame(core, src_refs, proc_count,
                                           prepare_fn, record_fn);
            !e.empty()) {
            vsapi->freeFrame(src);
            if (orig) {
                vsapi->freeFrame(orig);
            }
            if (dst) {
                vsapi->freeFrame(dst);
            }
            vsfeel_trace_error("NNEDI3", n, e, d->gpu.get());
            vsapi->setFilterError(("NNEDI3: " + e).c_str(), frameCtx);
            return nullptr;
        }
        vsapi->freeFrame(src);
        if (orig) {
            vsapi->freeFrame(orig);
        }
        vsfeel_mark_progressive(dst, d->field > 1, vsapi);
        return dst;
    }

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
    const int pl[] = { 0, 1, 2 };
    const VSFrame * fr[] = { d->process[0] ? nullptr : src,
                             d->process[1] ? nullptr : src,
                             d->process[2] ? nullptr : src };
    VSFrame * dst =
        d->all_process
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

    const int parity = compute_parity(src);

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
        d->gpu->vk->vkCmdResetQueryPool(cmd, d->probe.query, 0, 5);
        d->gpu->vk->vkCmdWriteTimestamp2(
            cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, d->probe.query, 0);
    }

    // Every plane's two indirect structs, {groupsX, groupsY, groupsZ} with the
    // count behind the first, sit at the head of the scratch, so one update
    // resets them all.
    if (d->use_list) {
        static constexpr std::array<uint32_t, 3 * 8> reset = [] {
            std::array<uint32_t, 3 * 8> r {};
            for (size_t i = 0; i < r.size(); i += 4) {
                r[i + 1] = r[i + 2] = 1;
            }
            return r;
        }();
        d->gpu->vk->vkCmdUpdateBuffer(cmd, scratch.buffer, 0, sizeof(reset),
                                      reset.data());
        barrier_transfer_to_compute(*d->gpu, cmd);
    }

    rt_lap(kLapFills); // scratch + indirect reset + its barrier

    gpu_push_uniform_blocks(*d->gpu, cmd, d->pipeline_layout, 4,
                            d->tables.buffer, VK_WHOLE_SIZE, 1);

    // Plane dispatches touch disjoint buffers (and disjoint scratch regions),
    // so the planes run side by side: all prescreens, one barrier, all
    // predictors.
    struct Bound {
        VkBuffer src {}, dst {};
        std::array<int32_t, 6> push {};
        VSVulkanPlaneInfo out {};
        GpuBuffer out_stage {};
    };
    std::array<Bound, 3> bound {};
    const auto bind = [&](const Bound & b) {
        // The scratch slot has a stand-in where pscrn=0 reads nothing.
        const VkBuffer buffers[4] { b.src, b.dst,
                                    d->use_list ? scratch.buffer : b.src,
                                    d->weights.buffer };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 4);
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, b.push.data(),
                           sizeof(b.push));
    };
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

        // Both kernels read the source in place or from a private device-local
        // copy (see gpu_stage_plane).
        VkBuffer src_buffer = sp.buffer;
        if (d->stage) {
            GpuBuffer staged {};
            if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, sp, staged);
                !e.empty()) {
                return fail("staged source: " + e);
            }
            src_buffer = staged.buffer;
            gpu_stage_barrier(*d->gpu, cmd);
        }
        rt_lap(kLapStageIn);

        // Both kernels write the output plane; into a core plane those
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

        // max_grid_x rides along so the compaction can cap X and publish the Y
        // extent it folded into; clamped to INT32_MAX so the int32 push word
        // round-trips (devices may report an X limit of 2^32-1).
        bound[p] = {
            src_buffer,
            dst_buffer,
            { cfg.list_elem, src_stride, dst_stride, parity, p * 8,
              static_cast<int32_t>(std::min<uint32_t>(
                  d->gpu->limits.maxComputeWorkGroupCount[0], INT32_MAX)) },
            dp,
            out_stage
        };
        bind(bound[p]);
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      cfg.pre_pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, cfg.pre_grid_x, cfg.pre_grid_y, 1);
        if (gputrace && p == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, d->probe.query, 2);
        }
        rt_lap(kLapDispatch); // push descriptors, dispatches
    }
    if (d->use_list) {
        // The predictors launch off the counts prescreen accumulated, and at
        // most one per plane has work. (An over-launch probe measured
        // 2026-09-05: a full-grid direct launch was SLOWER -- exiting subgroups
        // still pay the window gather -- so the exact indirect grid stays.)
        barrier_prescreen_to_predict(*d->gpu, cmd);
    }
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        const auto & cfg = d->planes[p];
        bind(bound[p]);
        for (size_t i = 0; i < cfg.pred_pipelines.size(); ++i) {
            if (!cfg.pred_pipelines[i]) {
                continue;
            }
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.pred_pipelines[i]);
            if (d->use_list) {
                d->gpu->vk->vkCmdDispatchIndirect(
                    cmd, scratch.buffer,
                    (static_cast<VkDeviceSize>(p) * 2 + i) * 16);
            } else {
                d->gpu->vk->vkCmdDispatch(cmd, cfg.pred_grid_direct_x,
                                          cfg.pred_grid_direct_y, 1);
            }
        }
        if (gputrace && p == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, d->probe.query, 3);
        }
        // Every plane that reaches here is processed (the loop head skips the
        // rest), so the output stage always has a full plane to publish.
        if (d->ostage) {
            gpu_out_stage_commit(*d->gpu, cmd, bound[p].out_stage,
                                 bound[p].out);
        }
        if (gputrace && p == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->probe.query, 4);
        }
        rt_lap(kLapDispatch); // the same, and the publish copy
    }

    if (gputrace) {
        d->gpu->vk->vkCmdCopyQueryPoolResults(
            cmd, d->probe.query, 0, 5, d->probe.buf.buffer, 0, sizeof(uint64_t),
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
                    "[nnedi3-gpu] n=%d stage=%.1f pre=%.1f pred=%.1f "
                    "publish=%.1f total=%.1fus\n",
                    n, us(ts[0], ts[1]), us(ts[1], ts[2]), us(ts[2], ts[3]),
                    us(ts[3], ts[4]), us(ts[0], ts[4]));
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
    d->all_process = true;
    for (int i = 0; i < 3; ++i) {
        d->process[i] = (std::get<uint32_t>(plane_mask) >> i) & 1u;
        if (i < fmt.numPlanes) {
            d->all_process &= d->process[i];
        }
    }
    if (d->dh) {
        // An unprocessed plane would have no interpolated rows.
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

    // The two kernels together cover exactly 2*rows output rows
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
        d->exec_gpu = d->gpu.get();
    }

    d->stage =
        env_flag_or("VSFEEL_NNEDI3_STAGE", vsfeel_stage_default(*d->gpu));
    d->ostage =
        env_flag_or("VSFEEL_NNEDI3_OSTAGE", vsfeel_ostage_default(*d->gpu));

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

    // Prescreener weights as vec4s: transposed layer-0 + inline deeper layers;
    // the predictor's biases follow from vec4 70 on, its weights' sums from 326.
    std::vector<float> ps_blob((70 + 2 * 256) * 4);
    const auto put = [&](int at, const float * from) {
        std::copy_n(from, 4, &ps_blob[at * 4]);
    };
    const auto put_first = [&](const auto & k0, int taps) {
        for (int i = 0; i < taps * 4; ++i) {
            ps_blob[i] = k0[i % 4][i / 4];
        }
    };
    if (d->pscrn == 1) {
        put_first(ps_old.k0, 48);
        put(48, ps_old.b0);
        put(53, ps_old.b1);
        put(62, ps_old.b2);
        for (int n = 0; n < 4; ++n) {
            put(49 + n, ps_old.k1[n]);
            put(54 + n * 2, ps_old.k2[n]);
            put(55 + n * 2, ps_old.k2[n] + 4);
        }
    } else if (d->pscrn >= 2) {
        put_first(ps_new.k0, 64);
        put(64, ps_new.b0);
        put(69, ps_new.b1);
        for (int n = 0; n < 4; ++n) {
            put(65 + n, ps_new.k1[n]);
        }
    }

    // Whether a lane of the predictor is a few neurons or a group of pixels (see
    // the shader). The first works on subgroups of 32 that shuffle.
    uint32_t lanes = d->gpu->subgroup_size;
    uint32_t invocations = 256;
    uint32_t pred_subgroup_size = 0;
    d->gpu->resolve_subgroup_size(32, 128, pred_subgroup_size);
    const bool per_neuron =
        vsfeel_tuning(*d->gpu).nnedi3_per_neuron && pred_subgroup_size == 32 &&
        d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
    // On tensor cores a lane is a pixel. Half does not hold the larger networks: in
    // u16 single pixels would be up to 4000 codes off, where these stay below 150.
    // Vulkan guarantees vectors of 128.
    const bool want_coopvec = vsfeel_tuning(*d->gpu).nnedi3_coopvec &&
                              fs <= 128 && fs * nns < 128 * 256;
    PFN_vkConvertCooperativeVectorMatrixNV coopvec =
        want_coopvec ? coopvec_convert(*d->gpu, core) : nullptr;
    // On stock VapourSynth the extension lives on a second VkDevice whose
    // per-frame handover (~60-100 us) eats the gain on small networks. From
    // nns * qual >= 256 (nns=3 with qual=2, or nns=4) every window wins on
    // typical 1080p footage (1.7-4.5% network pixels).
    static constexpr size_t kForeignCoopVecMinWork = 256;
    if (!coopvec && want_coopvec && nns * num_q >= kForeignCoopVecMinWork) {
        std::string foreign_reason;
        auto fdev = ForeignDevice::acquire(core, *d->gpu, kForeignCoopVec,
                                           foreign_reason);
        if (fdev) {
            auto cv = fdev->proc<PFN_vkConvertCooperativeVectorMatrixNV>(
                "vkConvertCooperativeVectorMatrixNV");
            if (cv != nullptr) {
                d->foreign = ForeignSession::create(
                    std::move(fdev), core, *d->gpu,
                    Nnedi3Data::kForeignInflight, foreign_reason);
                if (d->foreign) {
                    d->exec_gpu = &d->foreign->gpu();
                    coopvec = cv;
                    d->stage = false;
                    d->ostage = false;
                }
            }
        }
        if (!d->foreign && vsfeel_debug_enabled()) {
            fprintf(stderr,
                    "[vsfeel] NNEDI3: foreign device unavailable (%s); "
                    "falling back to core device\n",
                    foreign_reason.empty() ? "missing coopvec entry point"
                                           : foreign_reason.c_str());
        }
    }
    // Neurons a lane takes at once, or pairs of them.
    size_t step = 2;
    // How many subgroups share a group's neurons: enough that no invocation of a
    // large network runs for long, few enough that a small one is not all window
    // reads.
    size_t slices = 1;
    // A list of up to this many groups takes as long as one invocation, so it
    // gets as many subgroups as fit: about the work that keeps a large GPU busy
    // for that time. 0 where that is no more than `slices`.
    uint32_t short_list = 0;
    size_t short_slices = 1;
    uint32_t short_invocations = invocations;
    if (coopvec) {
        invocations = 128;
    } else if (per_neuron) {
        lanes = 32;
        invocations = 128;
        step = nns >= 64 ? 2 : 1;
    } else {
        const size_t macs = num_q * nns * fs * 8;
        const auto fits = [&](size_t n, uint32_t limit) {
            return n * lanes <= limit && 4 * n <= nns;
        };
        while (macs > 24576 * slices && fits(slices * 2, invocations)) {
            slices *= 2;
        }
        // A workgroup has to fit one compute unit, so a larger one leaves fewer
        // registers: RADV spills with eight 64-lane subgroups.
        const uint32_t short_max =
            std::min({ lanes > 32 ? 256u : 512u,
                       d->gpu->limits.maxComputeWorkGroupInvocations,
                       d->gpu->limits.maxComputeSharedMemorySize /
                           (32 * static_cast<uint32_t>(num_q)) });
        short_slices = slices;
        while (fits(short_slices * 2, short_max)) {
            short_slices *= 2;
        }
        if (short_slices > slices) {
            short_list = static_cast<uint32_t>((size_t { 1 } << 29) / macs);
            short_invocations = std::max(
                invocations, static_cast<uint32_t>(short_slices) * lanes);
        }
        // The teams are cut from the invocation index where the size cannot be
        // pinned (0 here).
        d->gpu->resolve_subgroup_size(lanes, short_invocations,
                                      pred_subgroup_size);
    }
    const uint32_t workgroup_groups =
        coopvec      ? invocations / 4
        : per_neuron ? invocations / 8
                     : invocations / static_cast<uint32_t>(slices);
    const uint32_t short_workgroup_groups =
        short_invocations / static_cast<uint32_t>(short_slices);
    const auto shared_bytes = [&](uint32_t size) {
        return static_cast<uint32_t>(
            coopvec      ? 0
            : per_neuron ? workgroup_groups * (fs / 4 * 7 + 8 * d->ydim + 9) * 4
                         : size * 32 * num_q);
    };

    // Per neuron the weights go in transformed: those of a run of four taps, a
    // cubic, at the points of the shader's transform, over each one's factor.
    static constexpr std::array<std::array<double, 2>, 7> points { {
        { 0.0, -1.0 },
        { 0.5, 32.0 / 45.0 },
        { -0.5, 32.0 / 45.0 },
        { 1.0, -2.0 / 9.0 },
        { -1.0, -2.0 / 9.0 },
        { 2.0, 1.0 / 90.0 },
        { -2.0, 1.0 / 90.0 },
    } };
    const size_t cells = fs / 4;
    // Neurons of one pass, whose weights lie together where a lane has its own.
    const size_t wide = 32 * step;
    const size_t loads = step * cells * 7 / 2;
    std::vector<float> pdw_blob(per_neuron
                                    ? num_q * std::max(nns, wide) * cells * 14
                                    : num_q * nns * fs * 2);
    for (size_t q = 0; q < num_q && !coopvec; ++q) {
        const std::vector<float> * const tab[2] {
            q == 0 ? &model.sm1 : &model.sm2, q == 0 ? &model.el1 : &model.el2
        };
        const std::vector<float> * const bias[2] {
            q == 0 ? &model.sm_b1 : &model.sm_b2,
            q == 0 ? &model.el_b1 : &model.el_b2
        };
        for (size_t p = 0; p < nns; ++p) {
            const size_t pair = q * nns / 2 + p / 2;
            for (size_t i = 0; i < 2; ++i) {
                const size_t half = p % 2 * 2 + i;
                const float * const w = tab[i]->data() + p * fs;
                double sum = 0.0;
                for (size_t k = 0; k < fs; ++k) {
                    sum += w[k];
                }
                // [q][pair][k], (softmax, elliott) of two neurons per vec4.
                for (size_t k = 0; k < fs && !per_neuron; ++k) {
                    pdw_blob[(pair * fs + k) * 4 + half] = w[k];
                }
                // [q][pass][load][lane], a load being two cells of point 0 or one
                // of +a and -a for one neuron.
                const size_t first =
                    ((q * std::max<size_t>(nns / wide, 1) + p / wide) * loads +
                     p % wide / 32) *
                        32 +
                    p % 32;
                for (size_t t = 0; t < points.size() && per_neuron; ++t) {
                    for (size_t c = 0; c < cells; ++c) {
                        const auto [x, factor] = points[t];
                        const float * run = w + c * 4;
                        const size_t load =
                            t == 0 ? c / 2
                                   : cells / 2 + (t - 1) / 2 * cells + c;
                        const size_t part = t == 0 ? c % 2 : (t - 1) % 2;
                        pdw_blob[(first + load * step * 32) * 4 + part * 2 +
                                 i] =
                            static_cast<float>(
                                factor *
                                (run[0] +
                                 x * (run[1] + x * (run[2] + x * run[3]))));
                    }
                }
                // The softmax side (i == 0) counts in powers of two.
                ps_blob[(70 + pair) * 4 + half] = static_cast<float>(
                    (*bias[i])[p] * (i == 0 ? std::numbers::log2e : 1.0));
                ps_blob[(326 + pair) * 4 + half] = static_cast<float>(sum);
            }
        }
    }

    if (coopvec) {
        step = coopvec_weights(coopvec, d->exec_gpu->device, model, d->qual,
                               pdw_blob);
        if (step == 0) {
            return set_error("the driver could not convert the weights.");
        }
    }

    // Push descriptor layout: one whole-buffer binding per shader buffer, so
    // each dispatch rebinds its own view of the planes and nothing is
    // allocated from a descriptor pool.
    {
        // Source plane, output plane, scratch, weights, and the uniform table.
        const uint32_t counts[5] { 1, 1, 1, 1, 1 };
        const auto result = gpu_push_set_layout(*d->exec_gpu, counts, 5,
                                                /*uniform_from=*/4);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    if (!d->foreign) {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }

    // Every subgroup streams the matrix, so the weights go in pure
    // device-local memory: the device-local-and-host-visible type is a BAR
    // window whose shader reads measured several times slower (see
    // vsfeel_upload_table). One staging upload at creation.
    if (d->foreign) {
        if (std::string e = d->foreign->upload_table(
                core, ps_blob.data(), ps_blob.size() * sizeof(float),
                d->f_tables, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            !e.empty()) {
            return set_error("prescreener weights buffer: " + e);
        }
        if (std::string e = d->foreign->upload_table(
                core, pdw_blob.data(), pdw_blob.size() * sizeof(float),
                d->f_weights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            !e.empty()) {
            return set_error("predictor weights buffer: " + e);
        }
    } else {
        auto make_weights = [&](GpuBuffer & buf, const void * data,
                                size_t bytes, VkBufferUsageFlags usage,
                                const char * what) -> std::string {
            std::string e = vsfeel_upload_table(*d->gpu, core, d->pool, data,
                                                bytes, buf, usage);
            if (!e.empty()) {
                return std::string(what) + " buffer: " + e;
            }
            return {};
        };
        if (std::string e = make_weights(
                d->tables, ps_blob.data(), ps_blob.size() * sizeof(float),
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "prescreener weights");
            !e.empty()) {
            return set_error(e);
        }
        if (std::string e = make_weights(
                d->weights, pdw_blob.data(), pdw_blob.size() * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "predictor weights");
            !e.empty()) {
            return set_error(e);
        }
    }

    {
        const auto result = gpu_pipeline_layout(*d->exec_gpu, d->set_layout,
                                                6 * sizeof(int32_t));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // Shader blobs for this io depth.
    const uint32_t * pre_code {};
    const uint32_t * pred_code {};
    size_t pre_size {}, pred_size {};
    if (d->half) {
        pre_code = nnedi3_f16_prescreen_spv;
        pre_size = nnedi3_f16_prescreen_spv_size;
        if (coopvec) {
            pred_code = nnedi3_f16_predict_coopvec_spv;
            pred_size = nnedi3_f16_predict_coopvec_spv_size;
        } else if (per_neuron) {
            pred_code = nnedi3_f16_predict_per_neuron_spv;
            pred_size = nnedi3_f16_predict_per_neuron_spv_size;
        } else {
            pred_code = nnedi3_f16_predict_spv;
            pred_size = nnedi3_f16_predict_spv_size;
        }
    } else if (d->elem_bytes == 2) {
        pre_code = nnedi3_u16_prescreen_spv;
        pre_size = nnedi3_u16_prescreen_spv_size;
        if (coopvec) {
            pred_code = nnedi3_u16_predict_coopvec_spv;
            pred_size = nnedi3_u16_predict_coopvec_spv_size;
        } else if (per_neuron) {
            pred_code = nnedi3_u16_predict_per_neuron_spv;
            pred_size = nnedi3_u16_predict_per_neuron_spv_size;
        } else {
            pred_code = nnedi3_u16_predict_spv;
            pred_size = nnedi3_u16_predict_spv_size;
        }
    } else {
        pre_code = nnedi3_f32_prescreen_spv;
        pre_size = nnedi3_f32_prescreen_spv_size;
        if (coopvec) {
            pred_code = nnedi3_f32_predict_coopvec_spv;
            pred_size = nnedi3_f32_predict_coopvec_spv_size;
        } else if (per_neuron) {
            pred_code = nnedi3_f32_predict_per_neuron_spv;
            pred_size = nnedi3_f32_predict_per_neuron_spv_size;
        } else {
            pred_code = nnedi3_f32_predict_spv;
            pred_size = nnedi3_f32_predict_spv_size;
        }
    }

    // The prescreen compacts with subgroup arithmetic and ballots, which Vulkan
    // does not mandate (only BASIC is).
    if (!d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                  VK_SUBGROUP_FEATURE_BALLOT_BIT)) {
        return set_error(
            "device cannot run the NNEDI3 prescreen kernel (it needs "
            "subgroup arithmetic and ballot operations).");
    }
    // Per-plane geometry, grids and pipelines, deduplicated across identical
    // planes.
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
    VkDeviceSize list_run = 3 * 32; // the indirect structs come first

    for (int plane = 0; plane < fmt.numPlanes; ++plane) {
        // Geometry follows the INPUT clip (d->vi), not the output: rows is
        // the field height (input rows in dh mode, half otherwise).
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
        // A list word holds the group's index above four mask bits.
        const int64_t groups =
            (static_cast<int64_t>(cfg.width) + 3) / 4 * cfg.rows;
        if (groups >= (int64_t(1) << 28) || cfg.rows < 1 || cfg.width < 1) {
            return set_error("plane geometry out of range.");
        }

        // One prescreen invocation covers TILE_ROWS groups on top of each other.
        // Both kernels count in groups of four pixels, ceil(width/4) per row --
        // never ceil(width*rows/4), which leaves the tail of every
        // non-divisible row unwritten.
        const auto groups_of = [](uint64_t n, uint64_t size) {
            return (n + size - 1) / size;
        };
        if (auto e = fold_grid(
                groups_of(groups_of(cfg.width, 4) *
                              groups_of(cfg.rows, d->pscrn == 1 ? 1 : 4),
                          kPrescreenInvocations),
                "prescreen", cfg.pre_grid_x, cfg.pre_grid_y)) {
            return set_error(*e);
        }
        // Without a list the plane's size decides, once and for all.
        const bool direct_short = !d->use_list && groups <= short_list;
        if (auto e = fold_grid(groups_of(groups, direct_short
                                                     ? short_workgroup_groups
                                                     : workgroup_groups),
                               "direct predictor", cfg.pred_grid_direct_x,
                               cfg.pred_grid_direct_y)) {
            return set_error(*e);
        }

        // The list holds one uint per group.
        list_run = align32(list_run);
        cfg.list_elem = static_cast<int32_t>(list_run / 4);
        list_run += static_cast<VkDeviceSize>(groups) * sizeof(uint32_t);

        Nnedi3Spec spec { cfg.width,
                          cfg.rows,
                          d->peak,
                          d->pscrn,
                          d->xdim,
                          d->ydim,
                          d->nns,
                          d->qual,
                          d->dh ? 1 : 0,
                          lanes,
                          pred_subgroup_size != 0 ? 1 : 0,
                          invocations,
                          static_cast<int32_t>(step),
                          static_cast<int32_t>(slices),
                          workgroup_groups,
                          d->use_list ? short_list : 0,
                          short_workgroup_groups,
                          0 };
        add_pipeline(d->pipelines, cfg.pre_pipeline, spec, pre_code, pre_size,
                     d->pipeline_layout,
                     GpuWorkgroup { .x = kPrescreenInvocations });
        for (size_t i = 0; i < (spec.short_list != 0 ? 2 : 1); ++i) {
            if (i == 1 || direct_short) {
                spec.invocations = short_invocations;
                spec.slices = static_cast<int32_t>(short_slices);
                spec.is_short = static_cast<int32_t>(i);
            }
            add_pipeline(
                d->pipelines, cfg.pred_pipelines[i], spec, pred_code, pred_size,
                d->pipeline_layout,
                GpuWorkgroup { .x = spec.invocations,
                               .shared_bytes = shared_bytes(spec.invocations) },
                pred_subgroup_size);
        }
    }
    if (auto e = d->pipelines.compile(*d->exec_gpu); !e.empty()) {
        return set_error(e);
    }
    d->scratch_bytes = d->use_list ? list_run : 4;
    if (d->scratch_bytes > d->exec_gpu->limits.maxStorageBufferRange) {
        return set_error(
            "the per-frame scratch (" + std::to_string(d->scratch_bytes) +
            " bytes) exceeds this device's maxStorageBufferRange (" +
            std::to_string(d->exec_gpu->limits.maxStorageBufferRange) +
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
    if (d->foreign && d->use_list) {
        for (int i = 0; i < Nnedi3Data::kForeignInflight; ++i) {
            if (auto e = d->foreign->make_buffer(
                    core, d->scratch_bytes,
                    d->f_scratch[static_cast<size_t>(i)],
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
                !e.empty()) {
                return set_error("foreign scratch buffer: " + e);
            }
        }
    }
    if (vsfeel_debug_enabled()) {
        fprintf(stderr,
                "[vsfeel] NNEDI3 %dx%d field=%d dh=%d nsize=%d nns=%d qual=%d "
                "pscrn=%d foreign=%d coopvec=%d\n",
                d->vi->width, d->vi->height, d->field, d->dh ? 1 : 0, nsize_v,
                nns_v, d->qual, d->pscrn, d->foreign ? 1 : 0, coopvec ? 1 : 0);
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
    d->gpu_trace = !d->foreign &&
                   vsfeel_debug_probe_alias("VSFEEL_NNEDI3_GPUTRACE",
                                            "VSFEEL_NNEDI3_TSTAMP") &&
                   vsfeel_probe_timestamps(*d->gpu, "NNEDI3");
    if (d->gpu_trace) {
        VkQueryPoolCreateInfo qp_info {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 5
        };
        if (d->gpu->vk->vkCreateQueryPool(d->gpu->device, &qp_info, nullptr,
                                          &d->probe.query) != VK_SUCCESS) {
            d->probe.query = VK_NULL_HANDLE;
            d->gpu_trace = false;
        }
    }
    if (d->gpu_trace) {
        auto e =
            gpu_make_buffer(*d->gpu, core, 5 * sizeof(uint64_t), d->probe.buf,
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
                             "pscrn:int:opt;",
                             "clip:vnode:gpu;", Nnedi3Create, nullptr, plugin);
}
