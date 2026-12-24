#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <numbers>
#include <string>
#include <variant>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// Bilateral is a pure per-pixel gather over the frame's own planes. It takes
// `vnode:gpu` and returns `vnode:gpu` with ffGPUOutput: the kernels read and
// write the core's GPU frame planes directly, or through per-frame staging
// buffers (gpu_stage_plane/gpu_out_stage), and the core owns every transfer.
// One pipeline per plane and one exec pool is all of it.

// Largest radius whose tile math (2*radius + block) and squared-distance term
// (2*radius^2) stay inside signed 32-bit int; past this the kernel indexes out
// of LDS or loops over the whole plane.
constexpr int kMaxRadius = 32767;

struct BilateralPlaneConfig {
    int width {}; // visible pixels
    int height {};
    // Launch shape. The shared tier may shrink a defaulted axis to fit the
    // device's workgroup memory; a pinned axis is never changed.
    int block_x {};
    int block_y {};
    int cols {}; // output columns per thread (2 for the two-column shared tile)
    bool shared {};
    bool clip {}; // shared kernel that clips its window at the border
    bool fast {}; // the kernel that reads about half of the window
    // Two columns in one store (the shared two-column kernel only). False means
    // the kernel's stores stay element-wise, so the output copy still pays.
    bool pair_store {};
    // Publish this plane through a private copy (per plane: a coalesced store
    // does not need one).
    bool ostage {};
    VkPipeline pipeline {};
    uint32_t grid_x {};
    uint32_t grid_y {};
};

struct BilateralData {
    VSNode * node {};
    VSNode * ref_node {}; // optional guide clip
    const VSVideoInfo * vi {};

    int bits {}, elem_bytes {};
    // half input: the elements are 2 bytes like u16 but they are a float
    // format, so the storage type and the store rounding differ
    bool half {};
    bool process[3] { true, true, true };

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<BilateralPlaneConfig, 3> planes {};
    VSGPUExecPool * pool {};

    // VSFEEL_BILAT_TIMING=1: per-frame host stage split. Under the API the host
    // side is only acquire/record/submit, but the split still says whether the
    // frame is host- or GPU-bound, which no kernel timing can.
    bool host_timing { false };
    // Read the input planes from a private device-local copy per frame (see
    // gpu_stage_plane); off with VSFEEL_BILAT_STAGE=0.
    bool stage { true };
    // Publish the output plane through a private copy; off with
    // VSFEEL_BILAT_OSTAGE=0.
    bool ostage { true };
    std::atomic<uint64_t> ht_acquire_ns {}, ht_record_ns {}, ht_submit_ns {},
        ht_total_ns {}, ht_n {};

    ~BilateralData() {
        if (host_timing && ht_n.load()) {
            const double n = static_cast<double>(ht_n.load());
            fprintf(stderr,
                    "[bilat-timing] frames=%.0f per-frame us: acquire=%7.1f "
                    "record=%7.1f submit=%7.1f total=%7.1f\n",
                    n, ht_acquire_ns.load() / 1000.0 / n,
                    ht_record_ns.load() / 1000.0 / n,
                    ht_submit_ns.load() / 1000.0 / n,
                    ht_total_ns.load() / 1000.0 / n);
        }
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines and layouts below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
            pool = nullptr;
        }
        std::vector<VkPipeline> destroyed;
        destroyed.reserve(planes.size());
        for (const auto & plane : planes) {
            destroyed.push_back(plane.pipeline);
        }
        vsfeel_destroy_pipelines(*gpu, destroyed);
        if (pipeline_layout) {
            gpu->vk->vkDestroyPipelineLayout(gpu->device, pipeline_layout,
                                             nullptr);
        }
        if (set_layout) {
            gpu->vk->vkDestroyDescriptorSetLayout(gpu->device, set_layout,
                                                  nullptr);
        }
    }
};

// ---------------------------------------------------------------------------
// Shader specialization constants
// ---------------------------------------------------------------------------

struct BilateralSpecData {
    int32_t width;
    int32_t height;
    int32_t stride;
    float sigma_spatial_scaled;
    float sigma_color_scaled;
    int32_t radius;
    int32_t has_ref;
    int32_t tile_x;
    int32_t tile_y;
    int32_t shared_floats;
    int32_t block_x;
    int32_t block_y;
    int32_t pair_store;
    int32_t cols;
    std::array<int32_t, 4> rings;
};

static constexpr std::array<VkSpecializationMapEntry, 13> shared_entries { {
    { 0, 0, sizeof(int32_t) },
    { 1, 4, sizeof(int32_t) },
    { 2, 8, sizeof(int32_t) },
    { 3, 12, sizeof(float) },
    { 4, 16, sizeof(float) },
    { 5, 20, sizeof(int32_t) },
    { 6, 24, sizeof(int32_t) },
    { 7, 28, sizeof(int32_t) },
    { 8, 32, sizeof(int32_t) },
    { 9, 36, sizeof(int32_t) },
    { 10, 40, sizeof(int32_t) },
    { 11, 44, sizeof(int32_t) },
    { 12, 48, sizeof(int32_t) },
} };

static constexpr std::array<VkSpecializationMapEntry, 9> plain_entries { {
    { 0, 0, sizeof(int32_t) },
    { 1, 4, sizeof(int32_t) },
    { 2, 8, sizeof(int32_t) },
    { 3, 12, sizeof(float) },
    { 4, 16, sizeof(float) },
    { 5, 20, sizeof(int32_t) },
    { 6, 24, sizeof(int32_t) },
    { 10, 40, sizeof(int32_t) },
    { 11, 44, sizeof(int32_t) },
} };

static constexpr std::array<VkSpecializationMapEntry, 17> fast_entries { {
    { 0, 0, sizeof(int32_t) },
    { 1, 4, sizeof(int32_t) },
    { 2, 8, sizeof(int32_t) },
    { 3, 12, sizeof(float) },
    { 4, 16, sizeof(float) },
    { 5, 20, sizeof(int32_t) },
    { 6, 24, sizeof(int32_t) },
    { 7, 28, sizeof(int32_t) },
    { 8, 32, sizeof(int32_t) },
    { 9, 36, sizeof(int32_t) },
    { 10, 40, sizeof(int32_t) },
    { 11, 44, sizeof(int32_t) },
    { 12, 52, sizeof(int32_t) },
    { 13, 56, sizeof(int32_t) },
    { 14, 60, sizeof(int32_t) },
    { 15, 64, sizeof(int32_t) },
    { 16, 68, sizeof(int32_t) },
} };

// The rings of fast=1 as squared distances (see bilateral_fast.comp), by the
// rule of vszip's BilateralDirect. All zero where that reads the whole window:
// up to radius 2, and above 128 unless the spatial weight has run out by then.
static std::array<int32_t, 4> bilateral_fast_rings(float sigma, float scaled,
                                                   int radius) {
    constexpr int kMaxRing = 128;
    // a sample whose spatial weight is below 2^-24 is left out
    const int limit = static_cast<int>(std::min(-24.0f / scaled, 1e9f));
    if (radius <= 2 || (radius > kMaxRing && limit > kMaxRing * kMaxRing)) {
        return {};
    }
    const int edge = std::min(radius, kMaxRing);
    const int reach = std::min(edge * edge, limit);
    const auto ring = [&](float sigmas) {
        return static_cast<int>(
            std::roundf(std::min(sigmas * sigma, float { kMaxRing })));
    };
    const int r0 = std::max(ring(2.0f), 3);
    const int r1 = std::max(ring(2.75f), r0 + 2);
    const int r2 = std::max(ring(3.25f), r1 + 2);
    return { std::min(r0 * r0, reach), std::min(r1 * r1, reach),
             std::min(r2 * r2, reach), reach };
}

static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & dev, bool use_shared, bool fast,
                const BilateralSpecData & spec, const uint32_t * code,
                size_t code_size, VkPipelineLayout layout) {

    const VkSpecializationMapEntry * entries;
    uint32_t entry_count;
    if (fast) {
        entries = fast_entries.data();
        entry_count = static_cast<uint32_t>(std::size(fast_entries));
    } else if (use_shared) {
        entries = shared_entries.data();
        entry_count = static_cast<uint32_t>(std::size(shared_entries));
    } else {
        entries = plain_entries.data();
        entry_count = static_cast<uint32_t>(std::size(plain_entries));
    }
    // `buf[SHARED_FLOATS]` is the spec constant below, so the shared kernel's
    // static LDS is exactly this many floats; the plain kernel declares none.
    const GpuWorkgroup workgroup {
        .x = static_cast<uint32_t>(spec.block_x),
        .y = static_cast<uint32_t>(spec.block_y),
        .shared_bytes = use_shared ? static_cast<uint32_t>(spec.shared_floats *
                                                           sizeof(float))
                                   : 0u
    };
    return gpu_create_pipeline(dev, code, code_size, layout, entries, &spec,
                               entry_count, sizeof(spec), "bilateral", 0,
                               workgroup);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static void bilateral_process_mask(const BilateralData & d, int numPlanes,
                                   bool & any_process, bool & all_process) {
    any_process = false;
    all_process = true;
    for (int p = 0; p < numPlanes; ++p) {
        any_process |= d.process[p];
        all_process &= d.process[p];
    }
}

// GPU input: the kernels read the source (and guide) planes and write the output
// frame's planes, directly or through the staging helpers. The core owns every
// transfer.
static const VSFrame * bilateral_gpu_frame(BilateralData * d, int n,
                                           VSFrameContext * frameCtx,
                                           VSCore * core, const VSAPI * vsapi) {

    const int numPlanes = d->vi->format.numPlanes;
    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "Bilateral",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }
    const VSFrame * ref =
        d->ref_node
            ? vsfeel_get_frame(vsapi, n, d->ref_node, frameCtx, "Bilateral",
                               "the guide frame could not be fetched",
                               d->gpu.get())
            : nullptr;
    if (d->ref_node && !ref) {
        vsapi->freeFrame(src);
        return nullptr;
    }

    bool any_process = false, all_process = true;
    bilateral_process_mask(*d, numPlanes, any_process, all_process);

    // Unprocessed planes ride along from the source frame, keeping their own
    // producer pairs; everything processed is written by this submission.
    // newVideoFrame2 infers residency from the plane sources, so a frame with no
    // source plane at all has to come from newGPUVideoFrame.
    const int pl[] = { 0, 1, 2 };
    const VSFrame * fr[] = { d->process[0] ? nullptr : src,
                             d->process[1] ? nullptr : src,
                             d->process[2] ? nullptr : src };
    VSFrame * dst =
        all_process
            ? d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                            d->vi->height, src, core)
            : vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height,
                                    fr, pl, src, core);
    if (!dst) {
        vsfeel_trace_error("Bilateral", n,
                           "failed to allocate the output frame", d->gpu.get());
        vsapi->setFilterError("Bilateral: failed to allocate the output frame",
                              frameCtx);
        if (ref) {
            vsapi->freeFrame(ref);
        }
        vsapi->freeFrame(src);
        return nullptr;
    }

    // Nothing to run: every plane shares from the source, so the frame is
    // already complete and an empty submission would only cost a round trip.
    if (!any_process) {
        if (ref) {
            vsapi->freeFrame(ref);
        }
        vsapi->freeFrame(src);
        return dst;
    }

    auto t0 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};
    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");

    char errbuf[512] {};
    VSGPUExecContext * ctx =
        d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
            ctx = nullptr;
        }
        vsfeel_trace_error("Bilateral", n, message, d->gpu.get());
        vsapi->setFilterError(("Bilateral: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        if (ref) {
            vsapi->freeFrame(ref);
        }
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    auto t1 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    // Each plane is a disjoint dispatch, so no barrier is needed; the input
    // read and the output write are direct or staged (see gpu_stage_plane).
    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        VSVulkanPlaneInfo src_plane {};
        if (d->gpu->api->getGPUPlane(src, p, &src_plane)) {
            return fail("source plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        VSVulkanPlaneInfo dst_plane {};
        if (d->gpu->api->getGPUPlane(dst, p, &dst_plane)) {
            return fail("output plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        VSVulkanPlaneInfo ref_plane {};
        bool has_ref_plane = false;
        VkBuffer ref_buffer = src_plane.buffer;
        if (d->ref_node) {
            if (d->gpu->api->getGPUPlane(ref, p, &ref_plane)) {
                return fail("guide plane " + std::to_string(p) +
                            " is not GPU resident");
            }
            ref_buffer = ref_plane.buffer;
            has_ref_plane = true;
        }

        const auto & cfg = d->planes[p];
        // Publish the output through a private copy only where the kernel's
        // stores are not coalesced (per plane; an explicit VSFEEL_BILAT_OSTAGE
        // overrides).
        GpuBuffer out_stage {};
        VkBuffer dst_buffer = dst_plane.buffer;
        if (cfg.ostage) {
            if (auto e = gpu_out_stage_begin(*d->gpu, core, ctx, dst_plane,
                                             out_stage);
                !e.empty()) {
                return fail("staged output: " + e);
            }
            dst_buffer = out_stage.buffer;
        }
        // Read the input (and guide) from a private device-local copy when the
        // filter's staging switch is on: a core plane is not always cheap to
        // read in place (see gpu_stage_plane).
        VkBuffer src_buffer = src_plane.buffer;
        VkBuffer guide_buffer = ref_buffer;
        if (d->stage) {
            GpuBuffer staged_src {};
            if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, src_plane,
                                         staged_src);
                !e.empty()) {
                return fail("staged source: " + e);
            }
            src_buffer = staged_src.buffer;
            guide_buffer = staged_src.buffer;
            if (has_ref_plane && ref_buffer != src_plane.buffer) {
                GpuBuffer staged_ref {};
                if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, ref_plane,
                                             staged_ref);
                    !e.empty()) {
                    return fail("staged guide: " + e);
                }
                guide_buffer = staged_ref.buffer;
            }
            gpu_stage_barrier(*d->gpu, cmd);
        }
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      cfg.pipeline);
        // binding 2 is the guide; without one the source stands in for it and
        // the shader's HAS_REF==0 path never reads it
        const VkBuffer buffers[3] { src_buffer, dst_buffer, guide_buffer };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 3);
        d->gpu->vk->vkCmdDispatch(cmd, cfg.grid_x, cfg.grid_y, 1);
        if (cfg.ostage) {
            gpu_out_stage_commit(*d->gpu, cmd, out_stage, dst_plane);
        }
    }
    auto t2 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    d->gpu->api->gpuExecReadsFrame(ctx, src);
    if (d->ref_node) {
        d->gpu->api->gpuExecReadsFrame(ctx, ref);
    }
    for (int p = 0; p < numPlanes; ++p) {
        if (d->process[p]) {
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

    if (ref) {
        vsapi->freeFrame(ref);
    }
    vsapi->freeFrame(src);
    return dst;
}

static const VSFrame * VS_CC
BilateralGetFrame(int n, int activationReason, void * instanceData,
                  [[maybe_unused]] void ** frameData, VSFrameContext * frameCtx,
                  VSCore * core, const VSAPI * vsapi) {

    BilateralData * d = static_cast<BilateralData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        if (d->ref_node) {
            vsapi->requestFrameFilter(n, d->ref_node, frameCtx);
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    return bilateral_gpu_frame(d, n, frameCtx, core, vsapi);
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC BilateralFree(void * instanceData,
                                [[maybe_unused]] VSCore * core,
                                const VSAPI * vsapi) {

    BilateralData * d = static_cast<BilateralData *>(instanceData);

    if (d->ref_node) {
        vsapi->freeNode(d->ref_node);
    }
    vsapi->freeNode(d->node);

    delete d;
}

static void VS_CC BilateralCreate(const VSMap * in, VSMap * out,
                                  [[maybe_unused]] void * userData,
                                  VSCore * core, const VSAPI * vsapi) {

    auto d { std::make_unique<BilateralData>() };

    // Opt-in host-path probe: the default path records no clocks.
    d->host_timing = vsfeel_debug_probe("VSFEEL_BILAT_TIMING");

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    d->ref_node = vsapi->mapGetNode(in, "ref", 0, &error);
    const bool has_ref = d->ref_node != nullptr;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("Bilateral", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("Bilateral: " + error_message).c_str());
        if (has_ref) {
            vsapi->freeNode(d->ref_node);
        }
        vsapi->freeNode(d->node);
    };

    if (auto [bps, sample] =
            std::pair { d->vi->format.bitsPerSample, d->vi->format.sampleType };
        !vsh::isConstantVideoFormat(d->vi) ||
        (sample == stInteger && bps != 16) ||
        (sample == stFloat && bps != 32 && bps != 16)) {
        return set_error(
            "input bitdepth must be u16 (16-bit integer), f16 or f32 (16/32-bit float).");
    }

    d->bits = d->vi->format.bitsPerSample;
    d->half = d->vi->format.sampleType == stFloat && d->bits == 16;
    d->elem_bytes = d->bits / 8;

    if (has_ref) {
        const auto * const ref_vi = vsapi->getVideoInfo(d->ref_node);
        if (!vsh::isSameVideoInfo(d->vi, ref_vi) ||
            d->vi->numFrames != ref_vi->numFrames) {
            return set_error(
                "\"ref\" must match \"clip\" in format, dimensions and "
                "frame count.");
        }
    }

    std::array<float, 3> sigma_spatial {};
    for (int i = 0; i < std::ssize(sigma_spatial); ++i) {
        sigma_spatial[i] = static_cast<float>(
            vsapi->mapGetFloat(in, "sigma_spatial", i, &error));

        if (error) {
            if (i == 0) {
                sigma_spatial[i] = 3.0f;
            } else if (i == 1) {
                auto subH = d->vi->format.subSamplingH;
                auto subW = d->vi->format.subSamplingW;
                sigma_spatial[i] = static_cast<float>(
                    sigma_spatial[0] / std::sqrt((1 << subH) * (1 << subW)));
            } else {
                sigma_spatial[i] = sigma_spatial[i - 1];
            }
        } else if (!std::isfinite(sigma_spatial[i]) || sigma_spatial[i] < 0.f) {
            return set_error(
                "\"sigma_spatial\" must be finite and non-negative.");
        }

        if (sigma_spatial[i] < FLT_EPSILON) {
            d->process[i] = false;
        }
    }

    std::array<float, 3> sigma_spatial_scaled {};
    for (int i = 0; i < std::ssize(sigma_spatial); ++i) {
        sigma_spatial_scaled[i] =
            (-0.5f / (sigma_spatial[i] * sigma_spatial[i])) *
            std::numbers::log2e_v<float>;
    }

    std::array<float, 3> sigma_color {};
    for (int i = 0; i < std::ssize(sigma_color); ++i) {
        sigma_color[i] = static_cast<float>(
            vsapi->mapGetFloat(in, "sigma_color", i, &error));

        if (error) {
            if (i == 0) {
                sigma_color[i] = 0.02f;
            } else {
                sigma_color[i] = sigma_color[i - 1];
            }
        } else if (!std::isfinite(sigma_color[i]) || sigma_color[i] < 0.f) {
            return set_error(
                "\"sigma_color\" must be finite and non-negative.");
        }
    }

    std::array<float, 3> sigma_color_scaled {};
    for (int i = 0; i < std::ssize(sigma_color); ++i) {
        if (sigma_color[i] < FLT_EPSILON) {
            d->process[i] = false;
        } else {
            sigma_color_scaled[i] =
                (-0.5f / (sigma_color[i] * sigma_color[i])) *
                std::numbers::log2e_v<float>;
        }
    }

    std::array<int, 3> radius {};
    for (int i = 0; i < std::ssize(radius); ++i) {
        radius[i] = vsh::int64ToIntS(vsapi->mapGetInt(in, "radius", i, &error));

        if (error) {
            // clamp before the cast: a huge finite sigma would otherwise make
            // the float-to-int conversion undefined (the reference clamps too)
            radius[i] = std::max(
                1, static_cast<int>(std::min(
                       std::roundf(sigma_spatial[i] * 3.f), 1000000.f)));
        } else if (radius[i] <= 0) {
            return set_error("\"radius\" must be positive.");
        }

        // Bound the *final* radius: the explicit branch reaches INT_MAX, and
        // the derived one above reaches 1e6, both of which wrap the tile math
        // that sizes LDS later in this function.
        if (radius[i] > kMaxRadius) {
            return set_error(
                "\"radius\" (explicit or derived from \"sigma_spatial\") "
                "must be at most " +
                std::to_string(kMaxRadius) + ".");
        }
    }

    // fast=1 leaves samples out; a plane keeps the exact kernel where the rule
    // it follows would read all of them (see the tier loop for the exception).
    const bool fast = !!vsapi->mapGetInt(in, "fast", 0, &error);
    std::array<std::array<int32_t, 4>, 3> rings {};
    for (int i = 0; i < std::ssize(rings); ++i) {
        if (fast && d->process[i]) {
            rings[i] = bilateral_fast_rings(sigma_spatial[i],
                                            sigma_spatial_scaled[i], radius[i]);
            while (rings[i][3] > 0 && radius[i] * radius[i] > rings[i][3]) {
                --radius[i];
            }
        }
    }

    bool use_shared_memory =
        !!vsapi->mapGetInt(in, "use_shared_memory", 0, &error);
    if (error) {
        use_shared_memory = true;
    }

    int block_x = vsh::int64ToIntS(vsapi->mapGetInt(in, "block_x", 0, &error));
    const bool block_x_default = !!error;
    int block_y = vsh::int64ToIntS(vsapi->mapGetInt(in, "block_y", 0, &error));
    const bool block_y_default = !!error;
    if (block_x_default || block_y_default) {
        // Auto-tuned workgroup shape from the benchmark matrix (RX 7900 XTX,
        // ns=4 real-clip GRAY16 medians): tall blocks hide the exp-pipeline
        // latency of large windows (R=24: 16x16 = 343 fps vs 16x8 = 228),
        // while wide blocks are marginally better for small windows
        // (R=9: 32x8 = 1742 vs 16x16 = 1705; R=3: 2449 vs 2412). Re-swept with
        // the two-column shared kernel at R=9: 32x8 still wins (16x16 ties
        // within +0.7%, 16x8 -2.9%, 32x4 -4.7%).
        const int max_radius = std::max({ radius[0], radius[1], radius[2] });
        if (block_x_default) {
            block_x = 32;
        }
        if (block_y_default) {
            block_y = (max_radius > 12) ? 16 : 8;
        }
    }
    // An explicit non-positive dimension cannot be launched. It used to fall
    // through the unsigned limit comparison and silently become the default;
    // reject it like block_x=0, so a typo is an error rather than a no-op.
    if ((!block_x_default && block_x <= 0) ||
        (!block_y_default && block_y <= 0)) {
        return set_error("\"block_x\"/\"block_y\" must be positive.");
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }

    d->stage = env_flag_or("VSFEEL_BILAT_STAGE", vsfeel_stage_default(*d->gpu));
    d->ostage =
        env_flag_or("VSFEEL_BILAT_OSTAGE", vsfeel_ostage_default(*d->gpu));
    // An explicit VSFEEL_BILAT_OSTAGE (or the shared VSFEEL_OSTAGE /
    // VSFEEL_STAGE) still wins per plane; otherwise a plane whose stores are
    // coalesced writes the plane directly (see the tier loop).
    const bool ostage_forced = vsfeel_ostage_forced("VSFEEL_BILAT_OSTAGE");

    {
        const VkPhysicalDeviceLimits & limits = d->gpu->limits;

        // Preserve every dimension the device can accept: clamp each axis to
        // its own limit, then halve the larger axis until the invocation
        // budget fits. Replacing both with 16x16 used to discard a valid
        // explicit dimension (4x16 became 16x8 on a device whose Y limit is 8).
        block_x = static_cast<int>(std::min<uint32_t>(
            static_cast<uint32_t>(block_x), limits.maxComputeWorkGroupSize[0]));
        block_y = static_cast<int>(std::min<uint32_t>(
            static_cast<uint32_t>(block_y), limits.maxComputeWorkGroupSize[1]));
        const auto over_budget = [&] {
            return static_cast<uint64_t>(block_x) *
                       static_cast<uint64_t>(block_y) >
                   limits.maxComputeWorkGroupInvocations;
        };
        while (over_budget() && block_x > 1 && block_y > 1) {
            if (block_x >= block_y) {
                block_x /= 2;
            } else {
                block_y /= 2;
            }
        }
        while (over_budget() && block_x > 1) {
            block_x /= 2;
        }
        while (over_budget() && block_y > 1) {
            block_y /= 2;
        }

        if (block_x <= 0 || block_y <= 0 || over_budget()) {
            return set_error(
                "invalid \"block_x\"/\"block_y\" for this device.");
        }
    }

    // Push descriptors: each dispatch rebinds its own view of the planes, so
    // nothing is allocated from a pool and nothing survives the command buffer.
    {
        const auto result = gpu_push_set_layout(*d->gpu, 3);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result = gpu_pipeline_layout(*d->gpu, d->set_layout, 0);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // The plane geometry has to be the one the core's GPU frames carry, because
    // kernel addressing is STRIDE elements per row (see vsfeel_probe_strides).
    int plane_stride[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, d->vi->format, d->vi->width,
                                      d->elem_bytes, plane_stride);
        !e.empty()) {
        return set_error(e);
    }

    int width = d->vi->width;
    int height = d->vi->height;
    int ssw = d->vi->format.subSamplingW;
    int ssh = d->vi->format.subSamplingH;

    struct PipelineKey {
        int width;
        int height;
        int stride;
        float ss;
        float sc;
        int radius;
        int block_x;
        int block_y;
        int cols;
        bool shared;
        bool clip;
        bool pair_store;
        std::array<int32_t, 4> rings;

        bool operator==(const PipelineKey & other) const noexcept {
            return width == other.width && height == other.height &&
                   stride == other.stride && ss == other.ss && sc == other.sc &&
                   radius == other.radius && block_x == other.block_x &&
                   block_y == other.block_y && cols == other.cols &&
                   shared == other.shared && clip == other.clip &&
                   pair_store == other.pair_store && rings == other.rings;
        }
    };
    std::array<PipelineKey, 3> pipeline_keys {};
    std::array<bool, 3> pipeline_valid {};

    std::array<BilateralPlaneConfig, 3> & planes = d->planes;

    for (int plane = 0; plane < d->vi->format.numPlanes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }

        const int plane_width { plane == 0 ? width : width >> ssw };
        const int plane_height { plane == 0 ? height : height >> ssh };
        const int stride = plane_stride[plane];
        if (auto e = vsfeel_plane_range_error(
                static_cast<VkDeviceSize>(stride), plane_height, d->elem_bytes,
                *d->gpu, ("plane " + std::to_string(plane)).c_str());
            !e.empty()) {
            return set_error(e);
        }

        // The kernel addresses a plane through signed 32-bit element offsets;
        // reject a plane whose last element would not fit rather than letting it
        // wrap and write outside the buffer.
        const int64_t last =
            static_cast<int64_t>(plane_height - 1) * stride + plane_width - 1;
        if (last > INT32_MAX) {
            return set_error("plane " + std::to_string(plane) +
                             " is too large: " + std::to_string(plane_width) +
                             "x" + std::to_string(plane_height) +
                             " at stride " + std::to_string(stride) +
                             " overflows the kernel's 32-bit addressing");
        }

        pipeline_keys[plane] = { plane_width,
                                 plane_height,
                                 stride,
                                 sigma_spatial_scaled[plane],
                                 sigma_color_scaled[plane],
                                 radius[plane] };
        pipeline_keys[plane].rings = rings[plane];
        pipeline_valid[plane] = true;
    }

    const uint32_t max_grid_x = d->gpu->limits.maxComputeWorkGroupCount[0];
    const uint32_t max_grid_y = d->gpu->limits.maxComputeWorkGroupCount[1];

    // The shared kernel clamps its tile at the frame border while the plain
    // gather clips its window, so the two differ on edge pixels. vszipcl uses
    // its shared kernel while its own 16x8 tile fits min(48 KiB, device LDS),
    // and a plane it filters that way must run one of ours too. The
    // two-column tile at the 4x8 floor is strictly smaller than that reference
    // tile at every radius, so a fitting shape exists whenever the reference is
    // shared, unless a pinned axis rules one out.
    constexpr int kMinSharedBlockX = 4;
    constexpr int kMinSharedBlockY = 8;
    // fast=1 clamps at the border with or without a tile, so it only takes one
    // that enough threads share: a group below 16x16 is slower than none.
    constexpr int kMinFastBlockX = 16;

    for (int plane = 0; plane < d->vi->format.numPlanes; ++plane) {
        if (!pipeline_valid[plane]) {
            continue;
        }

        auto & cfg = planes[plane];
        auto & key = pipeline_keys[plane];

        cfg.width = key.width;
        cfg.height = key.height;

        // the shared kernel keeps the source tile plus the guide tile (if any);
        // the output goes straight to dst[] — there is no output tile. The tile
        // is f32 at every io depth.
        const auto tile_bytes = [&](int bx, int by, int cols) {
            const int64_t tile_x = 2 * static_cast<int64_t>(key.radius) +
                                   static_cast<int64_t>(bx) * cols;
            const int64_t tile_y = 2 * static_cast<int64_t>(key.radius) + by;
            return static_cast<size_t>(1 + has_ref) *
                   static_cast<size_t>(tile_x) * static_cast<size_t>(tile_y) *
                   sizeof(float);
        };
        // vszipcl chooses its tiled kernel from its 16x8 tile and a
        // min(48 KiB, device LDS) budget; match that decision first. It has to
        // win even when our own tile would fit: R=50..52 would otherwise take
        // the shared kernel here while the reference has already gone plain,
        // and their border handling differs.
        const uint64_t ref_tile = static_cast<uint64_t>(1 + has_ref) *
                                  static_cast<uint64_t>(2 * key.radius + 8) *
                                  static_cast<uint64_t>(2 * key.radius + 16) *
                                  sizeof(float);
        const uint64_t ref_budget = std::min<uint64_t>(
            48 * 1024, d->gpu->limits.maxComputeSharedMemorySize);
        const bool ref_shared = use_shared_memory && ref_tile < ref_budget;

        // Search down from the launch shape for a shared tile that fits: tall
        // first (the default at large radii), then wide (the small-radius
        // default). Only an axis the caller left at its default may shrink.
        const uint32_t max_lds = d->gpu->limits.maxComputeSharedMemorySize;
        cfg.block_x = block_x;
        cfg.block_y = block_y;
        cfg.cols = 1;
        cfg.shared = false;
        cfg.clip = false;
        // The exact kernel clips its window at the border here, where vszip
        // repeats the edge. So fast=1 reads the whole window with its own
        // kernel, as a first ring that reaches into the corners.
        if (fast && !ref_shared && key.rings[0] == 0) {
            key.rings[0] = 2 * key.radius * key.radius;
        }
        cfg.fast = key.rings[0] > 0;
        // A plane the reference filters plain still has an interior that matches
        // our tile; only its border groups differ (it clips the window, we
        // clamp). The clipped variant takes the reference's window there, so the
        // tier follows our own LDS fit instead of the reference's budget.
        if (use_shared_memory) {
            cfg.clip = !ref_shared && !cfg.fast;
            const int x_floor =
                block_x_default ? std::min(block_x, cfg.fast ? kMinFastBlockX
                                                             : kMinSharedBlockX)
                                : block_x;
            const int y_floor = block_y_default && !cfg.fast
                                    ? std::min(block_y, kMinSharedBlockY)
                                    : block_y;
            for (int by = block_y; by >= y_floor && !cfg.shared; by /= 2) {
                for (int bx = block_x; bx >= x_floor; bx /= 2) {
                    const int cols = tile_bytes(bx, by, 2) <= max_lds   ? 2
                                     : tile_bytes(bx, by, 1) <= max_lds ? 1
                                                                        : 0;
                    if (cols != 0) {
                        cfg.block_x = bx;
                        cfg.block_y = by;
                        cfg.cols = cols;
                        cfg.shared = true;
                        break;
                    }
                }
            }
        }

        key.block_x = cfg.block_x;
        key.block_y = cfg.block_y;
        key.cols = cfg.cols;
        key.shared = cfg.shared;
        key.clip = cfg.clip;

        // Two outputs per store, provided the pair stays inside the row: the
        // kernel folds the same test on STRIDE/WIDTH, so the host can decide
        // the output path from it without a second source of truth. Half's
        // default is NVIDIA-only: its pair packs with OpPackHalf2x16, which
        // RADV rounds toward zero where the scalar store's OpFConvert rounds to
        // nearest even, so output would sit up to one half step off vszipcl.
        // u16 packs the scalar expression and f32 is exact.
        const bool pair_fits = cfg.shared && cfg.cols == 2 && !cfg.fast &&
                               (key.stride % 2 == 0) &&
                               (key.width % 2 == 0 || key.stride > key.width);
        const bool pair_default = !d->half || vsfeel_is_nvidia(*d->gpu);
        cfg.pair_store =
            pair_fits && env_flag_or("VSFEEL_BILAT_PAIR_STORE", pair_default);
        // Outside an explicit VSFEEL_BILAT_OSTAGE the coalesced store decides:
        // it measured as fast as the private copy, so the copy only costs VRAM.
        cfg.ostage = ostage_forced || (d->ostage && !cfg.pair_store);
        key.pair_store = cfg.pair_store;

        const int group_x = cfg.block_x * cfg.cols;

        // A 2D grid, so an over-wide plane cannot be folded into Y the way the
        // 1D kernels do: refuse it instead of dispatching a clamped grid that
        // would leave everything past the limit unwritten.
        const int64_t grid_x = (cfg.width - 1) / group_x + 1;
        const int64_t grid_y = (cfg.height - 1) / cfg.block_y + 1;
        if (grid_x > static_cast<int64_t>(max_grid_x) ||
            grid_y > static_cast<int64_t>(max_grid_y)) {
            return set_error(
                "plane " + std::to_string(plane) + " (" +
                std::to_string(cfg.width) + "x" + std::to_string(cfg.height) +
                ") needs a " + std::to_string(grid_x) + "x" +
                std::to_string(grid_y) +
                " workgroup grid, more than this device can dispatch (" +
                std::to_string(max_grid_x) + "x" + std::to_string(max_grid_y) +
                ").");
        }
        cfg.grid_x = static_cast<uint32_t>(grid_x);
        cfg.grid_y = static_cast<uint32_t>(grid_y);
    }

    if (vsfeel_device_info_enabled()) {
        // The tier is chosen per plane from the tile fit and the reference's
        // border mode, so it is invisible in the output unless a border pixel
        // is read; the banner is what a test and a device probe pin it by.
        for (int plane = 0; plane < d->vi->format.numPlanes; ++plane) {
            if (!pipeline_valid[plane]) {
                continue;
            }
            const auto & cfg = planes[plane];
            const int plane_radius = pipeline_keys[plane].radius;
            const char * tier = cfg.fast ? cfg.shared ? "fast" : "fast+plain"
                                : !cfg.shared ? "plain"
                                : cfg.clip    ? "shared+clipped"
                                              : "shared";
            const size_t lds =
                cfg.shared
                    ? static_cast<size_t>(1 + has_ref) *
                          static_cast<size_t>(2 * plane_radius +
                                              cfg.block_x * cfg.cols) *
                          static_cast<size_t>(2 * plane_radius + cfg.block_y) *
                          sizeof(float)
                    : 0;
            fprintf(stderr,
                    "[bilat] plane %d: %dx%d tier=%s block=%dx%d "
                    "cols=%d lds=%zu B pair=%d ostage=%d\n",
                    plane, cfg.width, cfg.height, tier, cfg.block_x,
                    cfg.block_y, cfg.cols, lds, cfg.pair_store ? 1 : 0,
                    cfg.ostage ? 1 : 0);
        }
    }

    const uint32_t * c2_code = nullptr;
    size_t c2_size = 0;
    const uint32_t * x1_code = nullptr;
    size_t x1_size = 0;
    const uint32_t * clip_c2_code = nullptr;
    size_t clip_c2_size = 0;
    const uint32_t * clip_x1_code = nullptr;
    size_t clip_x1_size = 0;
    const uint32_t * plain_code = nullptr;
    size_t plain_size = 0;
    const uint32_t * fast_code = nullptr;
    size_t fast_size = 0;
    switch (d->bits) {
    case 16:
        if (d->half) {
            c2_code = bilateral_shared_f16_spv;
            c2_size = bilateral_shared_f16_spv_size;
            x1_code = bilateral_shared_f16_x1_spv;
            x1_size = bilateral_shared_f16_x1_spv_size;
            clip_c2_code = bilateral_shared_f16_clip_spv;
            clip_c2_size = bilateral_shared_f16_clip_spv_size;
            clip_x1_code = bilateral_shared_f16_clip_x1_spv;
            clip_x1_size = bilateral_shared_f16_clip_x1_spv_size;
            plain_code = bilateral_plain_f16_spv;
            plain_size = bilateral_plain_f16_spv_size;
            fast_code = bilateral_fast_f16_spv;
            fast_size = bilateral_fast_f16_spv_size;
        } else {
            c2_code = bilateral_shared_u16_spv;
            c2_size = bilateral_shared_u16_spv_size;
            x1_code = bilateral_shared_u16_x1_spv;
            x1_size = bilateral_shared_u16_x1_spv_size;
            clip_c2_code = bilateral_shared_u16_clip_spv;
            clip_c2_size = bilateral_shared_u16_clip_spv_size;
            clip_x1_code = bilateral_shared_u16_clip_x1_spv;
            clip_x1_size = bilateral_shared_u16_clip_x1_spv_size;
            plain_code = bilateral_plain_u16_spv;
            plain_size = bilateral_plain_u16_spv_size;
            fast_code = bilateral_fast_u16_spv;
            fast_size = bilateral_fast_u16_spv_size;
        }
        break;
    case 32:
        c2_code = bilateral_shared_f32_spv;
        c2_size = bilateral_shared_f32_spv_size;
        x1_code = bilateral_shared_f32_x1_spv;
        x1_size = bilateral_shared_f32_x1_spv_size;
        clip_c2_code = bilateral_shared_f32_clip_spv;
        clip_c2_size = bilateral_shared_f32_clip_spv_size;
        clip_x1_code = bilateral_shared_f32_clip_x1_spv;
        clip_x1_size = bilateral_shared_f32_clip_x1_spv_size;
        plain_code = bilateral_plain_f32_spv;
        plain_size = bilateral_plain_f32_spv_size;
        fast_code = bilateral_fast_f32_spv;
        fast_size = bilateral_fast_f32_spv_size;
        break;
    default:
        return set_error("unsupported io type.");
    }

    for (int plane = 0; plane < d->vi->format.numPlanes; ++plane) {
        if (!pipeline_valid[plane]) {
            continue;
        }

        auto & cfg = planes[plane];
        const auto & key = pipeline_keys[plane];

        // reuse an existing pipeline for identical plane configurations
        bool found = false;
        for (int other = 0; other < plane; ++other) {
            if (pipeline_valid[other] && pipeline_keys[other] == key) {
                cfg.pipeline = planes[other].pipeline;
                found = true;
                break;
            }
        }
        if (found) {
            continue;
        }

        const int group_x = cfg.block_x * cfg.cols;
        const int tile_x = 2 * key.radius + group_x;
        const int tile_y = 2 * key.radius + cfg.block_y;
        const size_t shared_bytes =
            static_cast<size_t>(1 + has_ref) * tile_x * tile_y * sizeof(float);

        BilateralSpecData spec { .width = key.width,
                                 .height = key.height,
                                 .stride = key.stride,
                                 .sigma_spatial_scaled = key.ss,
                                 .sigma_color_scaled = key.sc,
                                 .radius = key.radius,
                                 .has_ref = has_ref,
                                 .tile_x = tile_x,
                                 .tile_y = tile_y,
                                 .shared_floats = static_cast<int32_t>(
                                     shared_bytes / sizeof(float)),
                                 .block_x = cfg.block_x,
                                 .block_y = cfg.block_y,
                                 .pair_store = cfg.pair_store ? 1 : 0,
                                 .cols = cfg.cols,
                                 .rings = key.rings };
        if (cfg.fast && !cfg.shared) {
            spec.tile_x = 0;
            spec.shared_floats = 1;
        }

        const bool use_c2 = cfg.shared && cfg.cols == 2;
        const uint32_t * code = plain_code;
        size_t code_size = plain_size;
        if (cfg.fast) {
            code = fast_code;
            code_size = fast_size;
        } else if (cfg.shared && cfg.clip) {
            code = use_c2 ? clip_c2_code : clip_x1_code;
            code_size = use_c2 ? clip_c2_size : clip_x1_size;
        } else if (cfg.shared) {
            code = use_c2 ? c2_code : x1_code;
            code_size = use_c2 ? c2_size : x1_size;
        }
        const auto result =
            create_pipeline(*d->gpu, cfg.shared, cfg.fast, spec, code,
                            code_size, d->pipeline_layout);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        cfg.pipeline = std::get<VkPipeline>(result);
    }

    {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }

    BilateralData * data = d.release();

    // A spatial filter, so the strict-spatial request pattern is the honest
    // declaration for both inputs.
    VSFilterDependency deps[2] = { { data->node, rpStrictSpatial },
                                   { data->ref_node, rpStrictSpatial } };

    // ffGPUOutput: the frames this filter returns live in VRAM and carry their
    // own producer pairs, so the core never downloads them for a consumer that
    // does not need host pixels.
    VSNode * result = vsapi->createVideoFilterEx2(
        "Bilateral", data->vi, BilateralGetFrame, BilateralFree, fmParallel,
        ffGPUOutput, deps, data->ref_node ? 2 : 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("Bilateral", -1, "filter creation failed",
                           data->gpu.get());
        BilateralFree(data, core, vsapi);
        vsapi->mapSetError(out, "Bilateral: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_bilateral(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Bilateral",
                             "clip:vnode:gpu;"
                             "sigma_spatial:float[]:opt;"
                             "sigma_color:float[]:opt;"
                             "radius:int[]:opt;"
                             "use_shared_memory:int:opt;"
                             "ref:vnode:gpu:opt;"
                             "block_x:int:opt;"
                             "block_y:int:opt;"
                             "fast:int:opt;",
                             "clip:vnode:gpu;", BilateralCreate, nullptr,
                             plugin);
}
