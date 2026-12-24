// DeblockQED: vsdenoise.deblock_qed, see deblock.comp.
//
// The strength tables are Deblock's
// (https://github.com/HolyWu/VapourSynth-Deblock) by HolyWu, Copyright (c) 2004
// Manao, 2006 Alexander Balakhnin aka Fizick; GPL-2.0-or-later.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------

constexpr int kQuantMax = 60;

constexpr std::array<uint8_t, kQuantMax + 1> kAlphas {
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   4,   4,   5,   6,   7,   8,   9,   10,  12,  13,
    15,  17,  20,  22,  25,  28,  32,  36,  40,  45,  50,  56,  63,
    71,  80,  90,  101, 113, 127, 144, 162, 182, 203, 226, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255
};
constexpr std::array<uint8_t, kQuantMax + 1> kBetas {
    0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
    2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  6,  6,  7,  7,  8,  8,
    9,  9,  10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16,
    17, 17, 18, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27
};
constexpr std::array<uint8_t, kQuantMax + 1> kLimits {
    0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 0, 0,
    1, 1, 1, 1, 1,  1,  1,  1,  1,  1,  2,  2,  2,  2,  3,  3,  3,  4,  4, 5, 5,
    6, 7, 8, 8, 10, 11, 12, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35
};

struct DeblockPush {
    int32_t width, height;
    int32_t src_stride, dst_stride;
    int32_t edge_width, edge_height;
};

struct DeblockPlane {
    DeblockPush push {};
    uint32_t grid_x {}, grid_y {};
    VkPipeline pipeline {}; // null: the plane stays as it is
};

struct DeblockData {
    VSNode * node {};
    const VSVideoInfo * vi {};
    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<VkPipeline, 3> pipelines {}; // mixed, normal, strong
    std::array<DeblockPlane, 3> planes {};
    VSGPUExecPool * pool {};

    ~DeblockData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines and layouts below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
        }
        vsfeel_destroy_pipelines(*gpu, pipelines.data(), pipelines.size());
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

static const VSFrame * VS_CC DeblockGetFrame(int n, int activationReason,
                                             void * instanceData,
                                             [[maybe_unused]] void ** frameData,
                                             VSFrameContext * frameCtx,
                                             VSCore * core,
                                             const VSAPI * vsapi) {

    const DeblockData * d = static_cast<const DeblockData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "DeblockQED",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }
    // A plane that stays as it is comes from the source frame.
    constexpr int planes[3] { 0, 1, 2 };
    const VSFrame * frames[3] {};
    bool shares = false;
    for (int p = 0; p < d->vi->format.numPlanes; ++p) {
        if (!d->planes[p].pipeline) {
            frames[p] = src;
            shares = true;
        }
    }
    VSFrame * dst =
        shares ? vsapi->newVideoFrame2(&d->vi->format, d->vi->width,
                                       d->vi->height, frames, planes, src, core)
               : d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                               d->vi->height, src, core);

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");

    char errbuf[512] {};
    VSGPUExecContext * ctx = nullptr;
    auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error("DeblockQED", n, message, d->gpu.get());
        vsapi->setFilterError(("DeblockQED: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    // The planes share no buffer, so they need no barrier.
    for (int p = 0; p < d->vi->format.numPlanes; ++p) {
        const DeblockPlane & plane = d->planes[p];
        if (!plane.pipeline) {
            continue;
        }
        VSVulkanPlaneInfo sp {};
        VSVulkanPlaneInfo dp {};
        if (d->gpu->api->getGPUPlane(src, p, &sp) ||
            d->gpu->api->getGPUPlane(dst, p, &dp)) {
            return fail("a frame is not GPU resident");
        }
        const VkBuffer buffers[2] { sp.buffer, dp.buffer };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 2);
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &plane.push,
                           sizeof(plane.push));
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      plane.pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, plane.grid_x, plane.grid_y, 1);
        d->gpu->api->gpuExecWritesPlane(ctx, dst, p);
    }
    d->gpu->api->gpuExecReadsFrame(ctx, src);

    vsfeel_trace_mark("submit");
    uint64_t signaled = 0;
    const int submit_error =
        d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf));
    ctx = nullptr; // consumed either way
    if (submit_error) {
        return fail("submit failed: "s + errbuf);
    }

    vsapi->freeFrame(src);
    return dst;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC DeblockFree(void * instanceData,
                              [[maybe_unused]] VSCore * core,
                              const VSAPI * vsapi) {

    DeblockData * d = static_cast<DeblockData *>(instanceData);

    vsapi->freeNode(d->node);

    delete d;
}

static void VS_CC DeblockCreate(const VSMap * in, VSMap * out,
                                [[maybe_unused]] void * userData, VSCore * core,
                                const VSAPI * vsapi) {

    auto d { std::make_unique<DeblockData>() };

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("DeblockQED", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("DeblockQED: " + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error(
            "input must have a constant format and positive dimensions.");
    }
    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool is_float = fmt.sampleType == stFloat;
    if (!(bits == 16 || (is_float && bits == 32))) {
        return set_error(
            "input bitdepth must be u16 (16-bit integer), f16 or f32 (16/32-bit float), Gray/YUV/RGB.");
    }

    int error = 0;
    const int chroma_mode =
        vsapi->mapGetIntSaturated(in, "chroma_mode", 0, &error);
    if (chroma_mode < 0 || chroma_mode > 2) {
        return set_error("\"chroma_mode\" must be 0, 1 or 2.");
    }
    // The kernel reads a field as a picture with every row twice.
    const bool field = !!vsapi->mapGetInt(in, "interlaced", 0, &error);

    // Mode, per strength alpha, beta and limit, the step of the limit, field.
    const auto threshold = [&](int value) {
        return is_float ? static_cast<float>(value) / 255.0f
                        : static_cast<float>(value << (bits - 8));
    };
    std::array<float, 9> spec {};
    for (int i = 0; i < 2; ++i) {
        const auto get = [&](const char * name, int fallback) {
            const int value = vsapi->mapGetIntSaturated(in, name, i, &error);
            return error ? fallback : value;
        };
        const int quant = get("quant", i == 0 ? 24 : 26);
        if (quant < 0 || quant > kQuantMax) {
            return set_error("\"quant\" must be 0.." +
                             std::to_string(kQuantMax) + ".");
        }
        const auto index = [&](int offset) {
            return quant + std::clamp(offset, -quant, kQuantMax - quant);
        };
        const int a = index(get("alpha", 1));
        const int b = index(get("beta", 2));
        spec[1 + 3 * i] = threshold(kAlphas[a]);
        spec[2 + 3 * i] = threshold(kBetas[b]);
        spec[3 + 3 * i] = threshold(kLimits[a]);
    }
    spec[7] = threshold(1);
    spec[8] = std::bit_cast<float>(static_cast<int>(field));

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
    {
        const auto result = gpu_push_set_layout(*d->gpu, 2);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(DeblockPush));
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
    constexpr GpuWorkgroup whole { .x = 16, .y = 16, .shared_bytes = 30720 };
    constexpr GpuWorkgroup small { .x = 16, .y = 8, .shared_bytes = 30720 };
    const std::array<Kernel, 3> kernels {
        { { deblock_u16_spv, deblock_u16_spv_size, whole },
          { deblock_f16_spv, deblock_f16_spv_size, whole },
          { deblock_f32_spv, deblock_f32_spv_size, small } }
    };
    const Kernel & kernel = kernels[!is_float ? 0 : bits == 16 ? 1 : 2];

    int strides[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width, bits / 8,
                                      strides);
        !e.empty()) {
        return set_error(e);
    }

    std::array<VkSpecializationMapEntry, spec.size()> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int ss_w = p > 0 ? fmt.subSamplingW : 0;
        const int ss_h = p > 0 ? fmt.subSamplingH : 0;
        const int w = d->vi->width >> ss_w;
        const int rows = d->vi->height >> ss_h;
        const int h = rows << field;
        // Whole 4x4 blocks of the clip padded to a multiple of 8.
        const int edge_width =
            (std::min(w, ((d->vi->width + 7) / 8 * 8 >> ss_w) & ~3) + 3) & ~3;
        const int edge_height =
            (std::min(h,
                      (((d->vi->height << field) + 7) / 8 * 8 >> ss_h) & ~3) +
             3) &
            ~3;
        if (!(selected >> p & 1) || edge_width == 0 || edge_height == 0) {
            continue;
        }
        if (auto e = vsfeel_plane_range_error(strides[p], rows, bits / 8,
                                              *d->gpu, "a plane");
            !e.empty()) {
            return set_error(e);
        }
        DeblockPlane & plane = d->planes[p];
        plane.push = { .width = w,
                       .height = h,
                       .src_stride = strides[p],
                       .dst_stride = strides[p],
                       .edge_width = edge_width,
                       .edge_height = edge_height };
        // The outer 8x8 blocks of a group only help the others.
        const int own_w = 8 * (static_cast<int>(kernel.workgroup.x) - 2);
        const int own_h = 8 * (static_cast<int>(kernel.workgroup.y) - 2);
        plane.grid_x = static_cast<uint32_t>((w + own_w - 1) / own_w);
        plane.grid_y = static_cast<uint32_t>((h + own_h - 1) / own_h);
        const auto & max_grid = d->gpu->limits.maxComputeWorkGroupCount;
        if (plane.grid_x > max_grid[0] || plane.grid_y > max_grid[1]) {
            return set_error("needs a " + std::to_string(plane.grid_x) + "x" +
                             std::to_string(plane.grid_y) +
                             " workgroup grid, more than this device can "
                             "dispatch (" +
                             std::to_string(max_grid[0]) + "x" +
                             std::to_string(max_grid[1]) + ").");
        }
        const int mode = p > 0 ? chroma_mode : 0;
        if (!d->pipelines[mode]) {
            spec[0] = std::bit_cast<float>(mode);
            const auto result = gpu_create_pipeline(
                *d->gpu, kernel.code, kernel.size, d->pipeline_layout,
                entries.data(), spec.data(),
                static_cast<uint32_t>(entries.size()), sizeof(spec), "deblock",
                0, kernel.workgroup);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            d->pipelines[mode] = std::get<VkPipeline>(result);
        }
        plane.pipeline = d->pipelines[mode];
    }

    {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }

    DeblockData * data = d.release();
    VSFilterDependency deps[1] = { { data->node, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        "DeblockQED", data->vi, DeblockGetFrame, DeblockFree, fmParallel,
        ffGPUOutput, deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("DeblockQED", -1, "filter creation failed",
                           data->gpu.get());
        DeblockFree(data, core, vsapi);
        vsapi->mapSetError(out, "DeblockQED: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_deblock(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("DeblockQED",
                             "clip:vnode:gpu;"
                             "quant:int[]:opt;"
                             "alpha:int[]:opt;"
                             "beta:int[]:opt;"
                             "chroma_mode:int:opt;"
                             "interlaced:int:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", DeblockCreate, nullptr, plugin);
}
