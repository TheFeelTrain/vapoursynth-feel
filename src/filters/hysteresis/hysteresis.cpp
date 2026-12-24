#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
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
// Three passes in one submission; hysteresis.comp and pieces.glsl describe them.

constexpr uint32_t kBindings = 5;
constexpr int kLanes = 128; // columns of a tile
constexpr int kRows = 32;   // of a tile, bits of a word
constexpr int kRuns = 16;   // of marks in a word, at most

enum HysteresisKernel { kMark, kJoin, kWrite, kKernels };

struct HysteresisSpec {
    int32_t width, height;
    uint32_t last, set; // the bits of the largest sample and of a kept one

    bool operator==(const HysteresisSpec &) const = default;
};

struct HysteresisPush {
    int32_t seed_stride, mark_stride, dst_stride;
};

struct HysteresisPlane {
    bool process {};
    HysteresisSpec spec {};
    uint32_t grid_x {}, grid_y {};
    VkDeviceSize word_bytes {}, root_bytes {}; // per-frame scratch
    std::array<VkPipeline, kKernels> pipelines {};
};

struct HysteresisData {
    std::array<VSNode *, 2> nodes {}; // the seeds and the marks
    const VSVideoInfo * vi {};

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<HysteresisPlane, 3> planes {};
    std::vector<VkPipeline> pipelines;
    VSGPUExecPool * pool {};

    ~HysteresisData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and buffers below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
        }
        vsfeel_destroy_pipelines(*gpu, pipelines);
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
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * VS_CC HysteresisGetFrame(
    int n, int activationReason, void * instanceData,
    [[maybe_unused]] void ** frameData, VSFrameContext * frameCtx,
    VSCore * core, const VSAPI * vsapi) {

    const HysteresisData * d =
        static_cast<const HysteresisData *>(instanceData);

    if (activationReason == arInitial) {
        for (VSNode * node : d->nodes) {
            vsapi->requestFrameFilter(n, node, frameCtx);
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    std::array<const VSFrame *, 2> in {};
    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    const auto free_inputs = [&] {
        for (const VSFrame * frame : in) {
            vsapi->freeFrame(frame);
        }
    };
    const auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error("Hysteresis", n, message, d->gpu.get());
        vsapi->setFilterError(("Hysteresis: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        free_inputs();
        return nullptr;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        in[i] = vsfeel_get_frame(vsapi, n, d->nodes[i], frameCtx, "Hysteresis",
                                 "an input frame could not be fetched",
                                 d->gpu.get());
        if (!in[i]) {
            free_inputs();
            return nullptr;
        }
    }

    // An unprocessed plane is shared from the first clip.
    const VSFrame * src = in[0];
    const VSVideoFormat & fmt = d->vi->format;
    const std::array<int, 3> numbers { 0, 1, 2 };
    std::array<const VSFrame *, 3> copied {};
    for (int p = 0; p < fmt.numPlanes; ++p) {
        copied[p] = d->planes[p].process ? nullptr : src;
    }
    dst = std::ranges::none_of(copied, [](auto * f) { return f != nullptr; })
              ? d->gpu->api->newGPUVideoFrame(&fmt, d->vi->width, d->vi->height,
                                              src, core)
              : vsapi->newVideoFrame2(&fmt, d->vi->width, d->vi->height,
                                      copied.data(), numbers.data(), src, core);

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    char errbuf[512] {};
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    std::array<std::array<VkBuffer, kBindings>, 3> buffers {};
    std::array<HysteresisPush, 3> push {};
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const HysteresisPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        std::array<VSVulkanPlaneInfo, 3> frames {};
        std::array<int32_t, 3> strides {};
        const std::array<const VSFrame *, 3> all { in[0], in[1], dst };
        for (size_t i = 0; i < all.size(); ++i) {
            if (d->gpu->api->getGPUPlane(all[i], p, &frames[i])) {
                return fail("a frame is not GPU resident");
            }
            strides[i] = static_cast<int32_t>(vsapi->getStride(all[i], p) /
                                              fmt.bytesPerSample);
        }
        GpuBuffer words {};
        GpuBuffer roots {};
        for (const auto & [buffer, bytes] :
             { std::pair { &words, plane.word_bytes },
               { &roots, plane.root_bytes } }) {
            if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, bytes, *buffer);
                !e.empty()) {
                return fail("scratch buffer: " + e);
            }
        }
        buffers[p] = { frames[0].buffer, frames[2].buffer, words.buffer,
                       roots.buffer, frames[1].buffer };
        push[p] = { .seed_stride = strides[0],
                    .mark_stride = strides[1],
                    .dst_stride = strides[2] };
    }

    for (int k = 0; k < kKernels; ++k) {
        for (int p = 0; p < fmt.numPlanes; ++p) {
            const HysteresisPlane & plane = d->planes[p];
            if (!plane.process) {
                continue;
            }
            gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout,
                             buffers[p].data(), kBindings);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push[p],
                               sizeof(push[p]));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          plane.pipelines[k]);
            d->gpu->vk->vkCmdDispatch(cmd, plane.grid_x, plane.grid_y, 1);
        }
        if (k != kWrite) {
            gpu_barrier(*d->gpu, cmd);
        }
    }

    for (const VSFrame * frame : in) {
        d->gpu->api->gpuExecReadsFrame(ctx, frame);
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (d->planes[p].process) {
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
    free_inputs();
    return dst;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC HysteresisFree(void * instanceData,
                                 [[maybe_unused]] VSCore * core,
                                 const VSAPI * vsapi) {
    HysteresisData * d = static_cast<HysteresisData *>(instanceData);
    for (VSNode * node : d->nodes) {
        vsapi->freeNode(node);
    }
    delete d;
}

static void VS_CC HysteresisCreate(const VSMap * in, VSMap * out,
                                   [[maybe_unused]] void * userData,
                                   VSCore * core, const VSAPI * vsapi) {

    auto d { std::make_unique<HysteresisData>() };
    d->nodes = { vsapi->mapGetNode(in, "clipa", 0, nullptr),
                 vsapi->mapGetNode(in, "clipb", 0, nullptr) };
    d->vi = vsapi->getVideoInfo(d->nodes[0]);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("Hysteresis", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("Hysteresis: " + error_message).c_str());
        for (VSNode * node : d->nodes) {
            vsapi->freeNode(node);
        }
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error(
            "input must have a constant format and positive dimensions.");
    }
    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool whole = fmt.sampleType == stInteger;
    if (bits > 16 && (whole || bits != 32)) {
        return set_error("input bitdepth must be 8 to 16-bit integer, f16 or "
                         "f32 (16/32-bit float).");
    }
    if (!vsh::isSameVideoInfo(d->vi, vsapi->getVideoInfo(d->nodes[1]))) {
        return set_error(
            "both clips must have the same format and dimensions.");
    }
    uint32_t selected = 0;
    {
        const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
        if (std::holds_alternative<std::string>(parsed)) {
            return set_error(std::get<std::string>(parsed));
        }
        selected = std::get<uint32_t>(parsed);
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    int strides[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      fmt.bytesPerSample, strides);
        !e.empty()) {
        return set_error(e);
    }

    for (int p = 0; p < fmt.numPlanes; ++p) {
        HysteresisPlane & plane = d->planes[p];
        plane.process = (selected >> p & 1) != 0;
        if (!plane.process) {
            continue;
        }
        const int w = d->vi->width >> (p > 0 ? fmt.subSamplingW : 0);
        const int h = d->vi->height >> (p > 0 ? fmt.subSamplingH : 0);
        plane.spec = { .width = w,
                       .height = h,
                       .last = whole        ? UINT32_MAX
                               : bits == 16 ? 0x7C00
                                            : 0x7F800000,
                       .set = whole        ? (1U << bits) - 1
                              : bits == 16 ? 0x3C00
                                           : 0x3F800000 };
        plane.grid_x = static_cast<uint32_t>((w + kLanes - 1) / kLanes);
        plane.grid_y = static_cast<uint32_t>((h + kRows - 1) / kRows);
        const VkDeviceSize words = static_cast<VkDeviceSize>(w) * plane.grid_y;
        plane.word_bytes = words * 8;
        plane.root_bytes = (words * kRuns + 1) * 4;
        for (const std::string & e :
             { vsfeel_plane_range_error(strides[p > 0 ? 1 : 0], h,
                                        fmt.bytesPerSample, *d->gpu, "a plane"),
               vsfeel_frame_scratch_error(plane.root_bytes, *d->gpu,
                                          "the scratch") }) {
            if (!e.empty()) {
                return set_error(e);
            }
        }
        const auto & limits = d->gpu->limits.maxComputeWorkGroupCount;
        if (plane.grid_x > limits[0] || plane.grid_y > limits[1]) {
            return set_error("needs a " + std::to_string(plane.grid_x) + "x" +
                             std::to_string(plane.grid_y) +
                             " workgroup grid, more than this device can "
                             "dispatch (" +
                             std::to_string(limits[0]) + "x" +
                             std::to_string(limits[1]) + ").");
        }
    }

    {
        const auto result = gpu_push_set_layout(*d->gpu, kBindings);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(HysteresisPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    struct Kernel {
        const uint32_t * code {};
        size_t size {};
        GpuWorkgroup workgroup {};
    };
    constexpr GpuWorkgroup plain { .x = kLanes };
    constexpr GpuWorkgroup mark { .x = kLanes, .shared_bytes = 8708 };
    const std::array<std::array<Kernel, 2>, 3> plane_kernels {
        std::array<Kernel, 2> {
            { { hysteresis_8_mark_spv, hysteresis_8_mark_spv_size, mark },
              { hysteresis_8_write_spv, hysteresis_8_write_spv_size,
                plain } } },
        std::array<Kernel, 2> {
            { { hysteresis_16_mark_spv, hysteresis_16_mark_spv_size, mark },
              { hysteresis_16_write_spv, hysteresis_16_write_spv_size,
                plain } } },
        std::array<Kernel, 2> {
            { { hysteresis_32_mark_spv, hysteresis_32_mark_spv_size, mark },
              { hysteresis_32_write_spv, hysteresis_32_write_spv_size,
                plain } } }
    };
    const auto & own = plane_kernels[fmt.bytesPerSample / 2];
    const std::array<Kernel, kKernels> kernels {
        { own[0],
          { hysteresis_join_spv, hysteresis_join_spv_size, plain },
          own[1] }
    };
    std::array<VkSpecializationMapEntry, sizeof(HysteresisSpec) / 4> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        HysteresisPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        // Planes of the same size share their kernels.
        auto * const same = std::ranges::find_if(
            d->planes.begin(), d->planes.begin() + p, [&](const auto & other) {
                return other.process && other.spec == plane.spec;
            });
        if (same != d->planes.begin() + p) {
            plane.pipelines = same->pipelines;
            continue;
        }
        for (int k = 0; k < kKernels; ++k) {
            const Kernel & kernel = kernels[k];
            const auto result = gpu_create_pipeline(
                *d->gpu, kernel.code, kernel.size, d->pipeline_layout,
                entries.data(), &plane.spec,
                static_cast<uint32_t>(entries.size()), sizeof(plane.spec),
                "hysteresis", 0, kernel.workgroup);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            plane.pipelines[k] = std::get<VkPipeline>(result);
            d->pipelines.push_back(plane.pipelines[k]);
        }
    }

    {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }
    HysteresisData * data = d.release();
    // The last frame of a shorter second clip is repeated, as in the original.
    const std::array<VSFilterDependency, 2> deps {
        { { data->nodes[0], rpStrictSpatial },
          { data->nodes[1],
            vsapi->getVideoInfo(data->nodes[1])->numFrames < data->vi->numFrames
                ? rpFrameReuseLastOnly
                : rpStrictSpatial } }
    };
    VSNode * result = vsapi->createVideoFilterEx2(
        "Hysteresis", data->vi, HysteresisGetFrame, HysteresisFree, fmParallel,
        ffGPUOutput, deps.data(), static_cast<int>(deps.size()), data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("Hysteresis", -1, "filter creation failed",
                           data->gpu.get());
        HysteresisFree(data, core, vsapi);
        vsapi->mapSetError(out, "Hysteresis: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_hysteresis(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Hysteresis",
                             "clipa:vnode:gpu;"
                             "clipb:vnode:gpu;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", HysteresisCreate, nullptr,
                             plugin);
}
