// DeblockQED, vsdenoise.deblock_qed, and the two plugins it is made of: Deblock and
// DCTFilter. See deblock.comp, deblock_strips.comp and dctfilter.comp.
//
// The strength tables are Deblock's
// (https://github.com/HolyWu/VapourSynth-Deblock) by HolyWu, Copyright (c) 2004
// Manao, 2006 Alexander Balakhnin aka Fizick; GPL-2.0-or-later.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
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

struct DctPush {
    DeblockPush plane;
    std::array<float, 10> even, odd; // see dctfilter.comp
};
static_assert(sizeof(DctPush) <= 128, "what every device takes");

// A module, the group it runs in, and the samples that a group writes.
struct DeblockKernel {
    const uint32_t * code {};
    size_t size {};
    GpuWorkgroup workgroup {};
    int own_w {}, own_h {};
};

struct DeblockPlane {
    DctPush push {}; // the other two only take its first member
    uint32_t grid_x {}, grid_y {};
    VkPipeline pipeline {}; // null: the plane stays as it is
};

struct DeblockData {
    const char * name {};
    const char * family = "deblock"; // of the kernels, for the pipeline cache
    VSNode * node {};
    const VSVideoInfo * vi {};
    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<VkPipeline, 3> pipelines {}; // DeblockQED: mixed, normal, strong
    uint32_t push_bytes = sizeof(DeblockPush);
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
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, d->name,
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
        vsfeel_trace_error(d->name, n, message, d->gpu.get());
        vsapi->setFilterError((d->name + ": "s + message).c_str(), frameCtx);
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
                           d->push_bytes);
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

// The bits of a specialization constant, whatever its type.
static float spec_int(int value) {
    return std::bit_cast<float>(value);
}

// 0: u8, 1: whole numbers of 9 to 16 bits, 2: f16, 3: f32
static int io_index(const VSVideoFormat & fmt) {
    return fmt.sampleType == stFloat ? (fmt.bitsPerSample == 16 ? 2 : 3)
                                     : fmt.bitsPerSample > 8;
}

// A value of 8 bits on the scale of the clip.
static float from_8bit(const VSVideoFormat & fmt, int value) {
    return fmt.sampleType == stFloat
               ? static_cast<float>(value) / 255.0f
               : static_cast<float>(value << (fmt.bitsPerSample - 8));
}

static float peak_of(const VSVideoFormat & fmt) {
    return fmt.sampleType == stFloat
               ? 1.0f
               : static_cast<float>((1 << fmt.bitsPerSample) - 1);
}

// Alpha, beta and the limit for one strength.
static std::array<float, 3> strength(const VSVideoFormat & fmt, int quant,
                                     int a_offset, int b_offset) {
    const auto index = [&](int offset) {
        return quant + std::clamp(offset, -quant, kQuantMax - quant);
    };
    const int a = index(a_offset);
    const int b = index(b_offset);
    return { from_8bit(fmt, kAlphas[a]), from_8bit(fmt, kBetas[b]),
             from_8bit(fmt, kLimits[a]) };
}

// The clip and what every filter here asks of it. Returns an error or nothing.
static std::string open_clip(DeblockData & d, const VSMap * in, bool any_depth,
                             VSCore * core, const VSAPI * vsapi) {
    d.node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d.vi = vsapi->getVideoInfo(d.node);
    if (!vsh::isConstantVideoFormat(d.vi)) {
        return "input must have a constant format and positive dimensions.";
    }
    const auto & fmt = d.vi->format;
    const int bits = fmt.bitsPerSample;
    if (fmt.sampleType == stFloat ? bits != 16 && bits != 32
                                  : bits != 16 && (!any_depth || bits > 16)) {
        return any_depth
                   ? "input bitdepth must be 8 to 16-bit integer, f16 or f32 "
                     "(16/32-bit float), Gray/YUV/RGB."
                   : "input bitdepth must be u16 (16-bit integer), f16 or f32 "
                     "(16/32-bit float), Gray/YUV/RGB.";
    }
    auto result = get_gpu_device(core, vsapi);
    if (std::holds_alternative<std::string>(result)) {
        return std::get<std::string>(result);
    }
    d.gpu = std::get<std::shared_ptr<GPUDevice>>(std::move(result));
    return {};
}

// Everything from the layouts to the exec pool. `spec` are the kernel's constants
// from 0 on; the first one is set to the plane's entry in `modes`, if there are any.
static std::string prepare(DeblockData & d, const DeblockKernel & kernel,
                           std::vector<float> spec, uint32_t selected,
                           const int * modes, bool field, VSCore * core,
                           const VSAPI * vsapi) {
    {
        const auto result = gpu_push_set_layout(*d.gpu, 2);
        if (std::holds_alternative<std::string>(result)) {
            return std::get<std::string>(result);
        }
        d.set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d.gpu, d.set_layout, d.push_bytes);
        if (std::holds_alternative<std::string>(result)) {
            return std::get<std::string>(result);
        }
        d.pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    const auto & fmt = d.vi->format;
    int strides[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d.vi->width,
                                      fmt.bytesPerSample, strides);
        !e.empty()) {
        return e;
    }

    std::vector<VkSpecializationMapEntry> entries(spec.size());
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int ss_w = p > 0 ? fmt.subSamplingW : 0;
        const int ss_h = p > 0 ? fmt.subSamplingH : 0;
        const int w = d.vi->width >> ss_w;
        const int rows = d.vi->height >> ss_h;
        const int h = rows << static_cast<int>(field);
        // Whole 4x4 blocks of the clip padded to a multiple of 8.
        const auto edges = [](int size, int clip, int ss) {
            return (std::min(size, ((clip + 7) / 8 * 8 >> ss) & ~3) + 3) & ~3;
        };
        const int edge_width = edges(w, d.vi->width, ss_w);
        const int edge_height =
            edges(h, d.vi->height << static_cast<int>(field), ss_h);
        // Without an edge there is nothing to do, but for DCTFilter.
        const bool idle = (edge_width == 0 || edge_height == 0) &&
                          d.push_bytes == sizeof(DeblockPush);
        if (!(selected >> p & 1) || idle) {
            continue;
        }
        if (auto e = vsfeel_plane_range_error(
                strides[p], rows, fmt.bytesPerSample, *d.gpu, "a plane");
            !e.empty()) {
            return e;
        }
        DeblockPlane & plane = d.planes[p];
        plane.push.plane = { .width = w,
                             .height = h,
                             .src_stride = strides[p],
                             .dst_stride = strides[p],
                             .edge_width = edge_width,
                             .edge_height = edge_height };
        plane.grid_x =
            static_cast<uint32_t>((w + kernel.own_w - 1) / kernel.own_w);
        plane.grid_y =
            static_cast<uint32_t>((h + kernel.own_h - 1) / kernel.own_h);
        const auto & max_grid = d.gpu->limits.maxComputeWorkGroupCount;
        if (plane.grid_x > max_grid[0] || plane.grid_y > max_grid[1]) {
            return "needs a " + std::to_string(plane.grid_x) + "x" +
                   std::to_string(plane.grid_y) +
                   " workgroup grid, more than this device can "
                   "dispatch (" +
                   std::to_string(max_grid[0]) + "x" +
                   std::to_string(max_grid[1]) + ").";
        }
        const int mode = modes ? modes[p] : 0;
        if (!d.pipelines[mode]) {
            if (modes) {
                spec[0] = spec_int(mode);
            }
            const auto result = gpu_create_pipeline(
                *d.gpu, kernel.code, kernel.size, d.pipeline_layout,
                entries.data(), spec.data(),
                static_cast<uint32_t>(entries.size()), 4 * spec.size(),
                d.family, 0, kernel.workgroup);
            if (std::holds_alternative<std::string>(result)) {
                return std::get<std::string>(result);
            }
            d.pipelines[mode] = std::get<VkPipeline>(result);
        }
        plane.pipeline = d.pipelines[mode];
    }

    char err[512] {};
    d.pool = d.gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
    if (d.pool == nullptr) {
        return "createGPUExecPool failed: "s + err;
    }
    return {};
}

static void create_node(std::unique_ptr<DeblockData> d, VSMap * out,
                        VSCore * core, const VSAPI * vsapi) {
    const char * name = d->name;
    DeblockData * data = d.release();
    VSFilterDependency deps[1] = { { data->node, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        name, data->vi, DeblockGetFrame, DeblockFree, fmParallel, ffGPUOutput,
        deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error(name, -1, "filter creation failed", data->gpu.get());
        DeblockFree(data, core, vsapi);
        vsapi->mapSetError(out, (name + ": filter creation failed"s).c_str());
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// Runs `setup`, which returns an error or nothing, and makes the node. If `setup`
// leaves no kernel to run, the clip itself comes out.
template <typename Setup>
static void create(const char * name, VSMap * out, VSCore * core,
                   const VSAPI * vsapi, const Setup & setup) {
    auto d { std::make_unique<DeblockData>() };
    d->name = name;
    if (const std::string e = setup(*d); !e.empty()) {
        vsfeel_trace_error(name, -1, e, d->gpu.get());
        vsapi->mapSetError(out, (name + ": "s + e).c_str());
        vsapi->freeNode(d->node);
    } else if (!d->pool) {
        vsapi->mapConsumeNode(out, "clip", d->node, maAppend);
    } else {
        create_node(std::move(d), out, core, vsapi);
    }
}

// Deblock's kernel, which also makes DeblockQED.
static DeblockKernel block_kernel(int io) {
    constexpr GpuWorkgroup square { .x = 16, .y = 16, .shared_bytes = 30720 };
    constexpr GpuWorkgroup flat { .x = 16, .y = 8, .shared_bytes = 30720 };
    // The outer 8x8 blocks of a group only help the others.
    const std::array<DeblockKernel, 4> kernels {
        { { deblock_u8_spv, deblock_u8_spv_size, square, 112, 112 },
          { deblock_u16_spv, deblock_u16_spv_size, square, 112, 112 },
          { deblock_f16_spv, deblock_f16_spv_size, square, 112, 112 },
          { deblock_f32_spv, deblock_f32_spv_size, flat, 112, 48 } }
    };
    return kernels[io];
}

static DeblockKernel strip_kernel(int io, int rows) {
    constexpr GpuWorkgroup strip { .x = 128, .shared_bytes = 12288 };
    constexpr GpuWorkgroup wide_strip { .x = 128, .shared_bytes = 24576 };
    // Four threads only help the others.
    const std::array<DeblockKernel, 4> kernels { {
        { deblock_strips_u8_spv, deblock_strips_u8_spv_size, strip },
        { deblock_strips_u16_spv, deblock_strips_u16_spv_size, strip },
        { deblock_strips_f16_spv, deblock_strips_f16_spv_size, strip },
        { deblock_strips_f32_spv, deblock_strips_f32_spv_size, wide_strip },
    } };
    DeblockKernel kernel = kernels[io];
    kernel.own_w = 992;
    kernel.own_h = 4 * rows;
    return kernel;
}

static void VS_CC DeblockQEDCreate(const VSMap * in, VSMap * out,
                                   [[maybe_unused]] void * userData,
                                   VSCore * core, const VSAPI * vsapi) {

    create("DeblockQED", out, core, vsapi, [&](DeblockData & d) -> std::string {
        if (auto e = open_clip(d, in, false, core, vsapi); !e.empty()) {
            return e;
        }
        const auto & fmt = d.vi->format;
        int error = 0;
        const int chroma_mode =
            vsapi->mapGetIntSaturated(in, "chroma_mode", 0, &error);
        if (chroma_mode < 0 || chroma_mode > 2) {
            return "\"chroma_mode\" must be 0, 1 or 2.";
        }
        // The kernel reads a field as a picture with every row twice.
        const bool field = !!vsapi->mapGetInt(in, "interlaced", 0, &error);

        // Mode, per strength alpha, beta and limit, the step of the limit, field,
        // the highest sample.
        std::vector<float> spec { 0.0f };
        for (int i = 0; i < 2; ++i) {
            const auto get = [&](const char * name, int fallback) {
                const int value =
                    vsapi->mapGetIntSaturated(in, name, i, &error);
                return error ? fallback : value;
            };
            const int quant = get("quant", i == 0 ? 24 : 26);
            if (quant < 0 || quant > kQuantMax) {
                return "\"quant\" must be 0.." + std::to_string(kQuantMax) +
                       ".";
            }
            const auto s =
                strength(fmt, quant, get("alpha", 1), get("beta", 2));
            spec.insert(spec.end(), s.begin(), s.end());
        }
        spec.insert(spec.end(),
                    { from_8bit(fmt, 1), spec_int(static_cast<int>(field)),
                      peak_of(fmt) });

        const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
        if (std::holds_alternative<std::string>(parsed)) {
            return std::get<std::string>(parsed);
        }
        const int modes[3] { 0, chroma_mode, chroma_mode };
        return prepare(d, block_kernel(io_index(fmt)), std::move(spec),
                       std::get<uint32_t>(parsed), modes, field, core, vsapi);
    });
}

static void VS_CC DeblockCreate(const VSMap * in, VSMap * out,
                                [[maybe_unused]] void * userData, VSCore * core,
                                const VSAPI * vsapi) {

    create("Deblock", out, core, vsapi, [&](DeblockData & d) -> std::string {
        if (auto e = open_clip(d, in, true, core, vsapi); !e.empty()) {
            return e;
        }
        const auto & fmt = d.vi->format;
        int error = 0;
        const auto get = [&](const char * name, int fallback) {
            const int value = vsapi->mapGetIntSaturated(in, name, 0, &error);
            return error ? fallback : value;
        };
        const int quant = get("quant", 25);
        if (quant < 0 || quant > kQuantMax) {
            return "\"quant\" must be 0.." + std::to_string(kQuantMax) + ".";
        }
        const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
        if (std::holds_alternative<std::string>(parsed)) {
            return std::get<std::string>(parsed);
        }
        const auto [alpha, beta, limit] =
            strength(fmt, quant, get("aoffset", 0), get("boffset", 0));
        if (alpha == 0.0f || beta == 0.0f) {
            return {}; // no step is below these
        }
        const float step = from_8bit(fmt, 1);
        const uint32_t planes = std::get<uint32_t>(parsed);
        if (vsfeel_tuning(*d.gpu).deblock_strips) {
            // Long strips do less twice, but in small pictures there are too few
            // of them for a large GPU.
            const int64_t strips =
                (d.vi->width + 991) / 992 * ((d.vi->height + 31) / 32);
            const bool few =
                strips * fmt.bytesPerSample < 4 * d.gpu->compute_units;
            const int rows = few ? 4 : 8;
            return prepare(
                d, strip_kernel(io_index(fmt), rows),
                { alpha, beta, limit, step, peak_of(fmt), spec_int(rows) },
                planes, nullptr, false, core, vsapi);
        }
        return prepare(d, block_kernel(io_index(fmt)),
                       { spec_int(1), alpha, beta, limit, alpha, beta, limit,
                         step, spec_int(0), peak_of(fmt) },
                       planes, nullptr, false, core, vsapi);
    });
}

static void VS_CC DCTFilterCreate(const VSMap * in, VSMap * out,
                                  [[maybe_unused]] void * userData,
                                  VSCore * core, const VSAPI * vsapi) {

    create("DCTFilter", out, core, vsapi, [&](DeblockData & d) -> std::string {
        if (auto e = open_clip(d, in, true, core, vsapi); !e.empty()) {
            return e;
        }
        const auto & fmt = d.vi->format;
        if (vsapi->mapNumElements(in, "factors") != 8) {
            return "\"factors\" must have 8 numbers.";
        }
        const double * factors =
            vsapi->mapGetFloatArray(in, "factors", nullptr);
        if (!std::all_of(factors, factors + 8,
                         [](double f) { return f >= 0.0 && f <= 1.0; })) {
            return "\"factors\" must be 0.0..1.0.";
        }
        const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
        if (std::holds_alternative<std::string>(parsed)) {
            return std::get<std::string>(parsed);
        }
        if (std::all_of(factors, factors + 8,
                        [](double f) { return f == 1.0; })) {
            return {};
        }

        // Per direction, the DCT, the factors and the DCT back are the sum of each
        // cosine's outer product with itself, times its factor.
        const auto cosine = [](int frequency, int i) {
            return std::sqrt((frequency == 0 ? 1.0 : 2.0) / 8.0) *
                   std::cos(std::numbers::pi * (i + 0.5) * frequency / 8.0);
        };
        DctPush push {};
        for (int i = 0, at = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j, ++at) {
                double sum[2] {};
                for (int f = 0; f < 8; ++f) {
                    sum[f & 1] += factors[f] * cosine(f, i) * cosine(f, j);
                }
                push.even[at] = static_cast<float>(sum[0]);
                push.odd[at] = static_cast<float>(sum[1]);
            }
        }
        d.planes.fill({ .push = push });
        d.push_bytes = sizeof(DctPush);
        d.family = "dctfilter";

        constexpr GpuWorkgroup shared { .x = 128, .shared_bytes = 8192 };
        constexpr GpuWorkgroup alone { .x = 128 };
        const std::array<DeblockKernel, 4> kernels {
            { { dctfilter_u8_spv, dctfilter_u8_spv_size, alone, 1024, 8 },
              { dctfilter_u16_spv, dctfilter_u16_spv_size, shared, 256, 8 },
              { dctfilter_f16_spv, dctfilter_f16_spv_size, shared, 256, 8 },
              { dctfilter_f32_spv, dctfilter_f32_spv_size, shared, 256, 8 } }
        };
        return prepare(d, kernels[io_index(fmt)], { peak_of(fmt) },
                       std::get<uint32_t>(parsed), nullptr, false, core, vsapi);
    });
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
                             "clip:vnode:gpu;", DeblockQEDCreate, nullptr,
                             plugin);
    vspapi->registerFunction("Deblock",
                             "clip:vnode:gpu;"
                             "quant:int:opt;"
                             "aoffset:int:opt;"
                             "boffset:int:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", DeblockCreate, nullptr, plugin);
    vspapi->registerFunction("DCTFilter",
                             "clip:vnode:gpu;"
                             "factors:float[];"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", DCTFilterCreate, nullptr,
                             plugin);
}
