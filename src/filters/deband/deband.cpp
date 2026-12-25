#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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
// Deband ports libplacebo's pl_shader_deband exactly as vs-placebo applies it:
// one dispatch per processed plane, one thread per sample or two, every constant a
// push constant except the round count and whether grain runs, which are
// specialization constants like the workgroup's shape (the reference bakes both into
// its generated GLSL, and a compile-time trip count is what lets the loop stay
// unrolled).
//
// A plane's round count, grain switch and tile are per-plane, so the kernel set is
// deduplicated over the three rather than built per plane.

// For a device that cannot run the workgroup of its GPU's tuning: the 256
// invocations Vulkan 1.4 guarantees.
constexpr GpuWorkgroup kSmallGroup { .x = 32, .y = 8 };

// With the shared tile of deband.comp a group covers 32x32 samples: four blocks of
// 16x8 threads with two samples each.
constexpr GpuWorkgroup kTileGroup { .x = 16, .y = 8 };
constexpr int kTileSamples = 64 * 64;
constexpr float kTileReach = 16.0F;

// vszipcl and vszipcu refuse more rounds than this; vsfeel follows them.
constexpr int kMaxIterations = 32;

struct DebandPlane {
    int w {}, h {};
    uint32_t grid_x {}, grid_y {};
    int iterations {};
    bool grain_on {};
    int blocks {}; // BLOCKS in deband.comp
    int pair {};   // PAIR in deband.comp
    bool tile {};  // TILE in deband.comp
    GpuWorkgroup group {};
    float threshold {}, radius {}, grain {};
    VkPipeline pipeline {};
};

struct DebandData {
    VSNode * node {};
    const VSVideoInfo * vi {};
    VSVideoInfo out_vi {}; // same format and geometry: Deband is spatial
    int bits {}, elem_bytes {};
    bool half {}; // stFloat + 16 bits: a 2-byte element whose sample is a float

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<DebandPlane, 3> planes {};
    std::array<bool, 3> process {};
    std::array<int, 3> rank {}; // this plane's index among the selected ones
    // Selected planes, copied ones included: the reference dispatches one per
    // selected plane, and its PRNG is seeded with that dispatch count.
    int num_planes {};
    // Per-frame input copies, on by default where reading a core plane measured
    // slower than reading a private one (see vsfeel_stage_default).
    bool stage {};
    VSGPUExecPool * pool {};
    std::vector<VkPipeline> pipelines;

    ~DebandData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and buffers below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
            pool = nullptr;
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

// 36 bytes, all 4-byte fields: the shader's push block, field for field.
struct DebandPush {
    int32_t width;
    int32_t height;
    int32_t src_stride;
    int32_t dst_stride;
    uint32_t zseed;
    float threshold;
    float radius;
    float grain;
    // The rounded 1/65535 the u16 load multiplies by (the grain-off and 8+ round
    // pipelines add the rest of the quotient).
    float unorm_rcp;
};
static_assert(sizeof(DebandPush) == 36u,
              "the Deband push block must stay 36 bytes");

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

struct DebandSpec {
    int32_t iterations;
    int32_t grain_on;
    int32_t blocks;
    uint32_t group_x, group_y;
    int32_t pair;
    int32_t tile;
};

static constexpr std::array<VkSpecializationMapEntry, 7> spec_entries { {
    { 0, 0, sizeof(int32_t) },
    { 1, 4, sizeof(int32_t) },
    { 2, 8, sizeof(int32_t) },
    { 3, 12, sizeof(uint32_t) },
    { 4, 16, sizeof(uint32_t) },
    { 5, 20, sizeof(int32_t) },
    { 6, 24, sizeof(int32_t) },
} };

static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size,
                const DebandSpec & spec, uint32_t shared_bytes) {

    const GpuWorkgroup workgroup { .x = spec.group_x,
                                   .y = spec.group_y,
                                   .shared_bytes = shared_bytes };
    return gpu_create_pipeline(gpu, code, code_size, layout,
                               spec_entries.data(), &spec,
                               static_cast<uint32_t>(spec_entries.size()),
                               sizeof(spec), "deband", 0, workgroup);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * deband_gpu_frame(DebandData * d, int n,
                                        VSFrameContext * frameCtx,
                                        VSCore * core, const VSAPI * vsapi) {

    const int numPlanes = d->vi->format.numPlanes;
    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "Deband",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }

    // An unprocessed plane is shared from the source frame, which the core
    // does (keeping that plane's own producer pair) instead of this filter
    // paying a full-plane dispatch for it; newVideoFrame2 is what lets it. A
    // frame with every plane processed has no source plane to share from.
    bool all_process = true;
    bool any_process = false;
    for (int p = 0; p < numPlanes; ++p) {
        all_process &= d->process[p];
        any_process |= d->process[p];
    }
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
        vsfeel_trace_error("Deband", n, "failed to allocate the output frame",
                           d->gpu.get());
        vsapi->setFilterError("Deband: failed to allocate the output frame",
                              frameCtx);
        vsapi->freeFrame(src);
        return nullptr;
    }
    if (!any_process) {
        // Every plane is the sample, so the shared frame is the whole result.
        vsapi->freeFrame(src);
        return dst;
    }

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
        vsfeel_trace_error("Deband", n, message, d->gpu.get());
        vsapi->setFilterError(("Deband: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);

    std::array<VSVulkanPlaneInfo, 3> sp {};
    std::array<VSVulkanPlaneInfo, 3> dp {};
    std::array<int, 3> src_strides {};
    std::array<int, 3> dst_strides {};
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        if (d->gpu->api->getGPUPlane(src, p, &sp[p])) {
            return fail("source plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        if (d->gpu->api->getGPUPlane(dst, p, &dp[p])) {
            return fail("output plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        // A frame's pitch is the core's to choose, so both sides are read from
        // the live frames and checked where the kernel will use them.
        src_strides[p] =
            static_cast<int>(vsapi->getStride(src, p) / d->elem_bytes);
        dst_strides[p] =
            static_cast<int>(vsapi->getStride(dst, p) / d->elem_bytes);
        const std::string plane_name = "plane " + std::to_string(p);
        if (auto e =
                vsfeel_plane_range_error(sp[p], *d->gpu, plane_name.c_str());
            !e.empty()) {
            return fail(e);
        }
        if (auto e =
                vsfeel_plane_range_error(dp[p], *d->gpu, plane_name.c_str());
            !e.empty()) {
            return fail(e);
        }
        const DebandPlane & cfg = d->planes[p];
        const int64_t last_src =
            static_cast<int64_t>(cfg.h - 1) * src_strides[p] + cfg.w - 1;
        const int64_t last_dst =
            static_cast<int64_t>(cfg.h - 1) * dst_strides[p] + cfg.w - 1;
        if (last_src > INT32_MAX || last_dst > INT32_MAX) {
            return fail(plane_name +
                        " is too large for the kernel's 32-bit addressing");
        }
    }

    // One copy per processed plane, then one barrier for all of them.
    std::array<GpuBuffer, 3> staged {};
    std::array<VkBuffer, 3> src_buffer {};
    for (int p = 0; p < numPlanes; ++p) {
        src_buffer[p] = sp[p].buffer;
    }
    if (d->stage) {
        for (int p = 0; p < numPlanes; ++p) {
            if (!d->process[p]) {
                continue;
            }
            if (auto e =
                    gpu_stage_plane(*d->gpu, core, ctx, cmd, sp[p], staged[p]);
                !e.empty()) {
                return fail("staging for plane " + std::to_string(p) + ": " +
                            e);
            }
            src_buffer[p] = staged[p].buffer;
        }
        gpu_stage_barrier(*d->gpu, cmd);
    }

    // The plane dispatches read and write disjoint buffers, so no barrier is
    // needed between them.
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        const DebandPlane & cfg = d->planes[p];
        const VkBuffer buffers[2] { src_buffer[p], dp[p].buffer };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 2);

        // The reference seeds its PRNG with libplacebo's dispatch index, which
        // advances once per selected plane: (frame * planes + rank) & 0xFF. A
        // plane this filter copies keeps its slot, so the others match.
        const uint64_t index = static_cast<uint64_t>(static_cast<uint32_t>(n)) *
                                   static_cast<uint64_t>(d->num_planes) +
                               static_cast<uint64_t>(d->rank[p]);
        const DebandPush push {
            .width = cfg.w,
            .height = cfg.h,
            .src_stride = src_strides[p],
            .dst_stride = dst_strides[p],
            .zseed = static_cast<uint32_t>(index & 0xFFu),
            .threshold = cfg.threshold,
            .radius = cfg.radius,
            .grain = cfg.grain,
            .unorm_rcp = 1.0f / 65535.0f,
        };
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                           sizeof(push));
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      cfg.pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, cfg.grid_x, cfg.grid_y, 1);
    }

    d->gpu->api->gpuExecReadsFrame(ctx, src);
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

    vsapi->freeFrame(src);
    return dst;
}

static const VSFrame * VS_CC DebandGetFrame(int n, int activationReason,
                                            void * instanceData,
                                            [[maybe_unused]] void ** frameData,
                                            VSFrameContext * frameCtx,
                                            VSCore * core,
                                            const VSAPI * vsapi) {

    DebandData * d = static_cast<DebandData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    return deband_gpu_frame(d, n, frameCtx, core, vsapi);
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC DebandFree(void * instanceData,
                             [[maybe_unused]] VSCore * core,
                             [[maybe_unused]] const VSAPI * vsapi) {

    DebandData * d = static_cast<DebandData *>(instanceData);

    vsapi->freeNode(d->node);

    delete d;
}

static void VS_CC DebandCreate(const VSMap * in, VSMap * out,
                               [[maybe_unused]] void * userData, VSCore * core,
                               const VSAPI * vsapi) {

    auto d { std::make_unique<DebandData>() };

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("Deband", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("Deband: " + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    if (!vsh::isConstantVideoFormat(d->vi) || d->vi->width <= 0 ||
        d->vi->height <= 0) {
        return set_error(
            "input must have a constant format and positive dimensions.");
    }

    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool depth_ok =
        (fmt.sampleType == stFloat && (bits == 16 || bits == 32)) ||
        (fmt.sampleType == stInteger && bits == 16);
    if (!depth_ok || (fmt.colorFamily != cfGray && fmt.colorFamily != cfYUV &&
                      fmt.colorFamily != cfRGB)) {
        return set_error(
            "input bitdepth must be u16 (16-bit integer), f16 or f32 (16/32-bit float), Gray/YUV/RGB.");
    }

    d->bits = bits;
    d->elem_bytes = bits / 8;
    d->half = fmt.sampleType == stFloat && bits == 16;
    d->out_vi = *d->vi;

    // Per-plane parameters, the vszipcu surface: an absent entry repeats the
    // previous one and the first defaults to the reference's value.
    std::array<int, 3> iterations {};
    std::array<float, 3> threshold {};
    std::array<float, 3> radius {};
    std::array<float, 3> grain {};
    // Only the planes the clip has: an entry past numPlanes is never read, so
    // it must not fail creation either.
    for (int i = 0; i < fmt.numPlanes; ++i) {
        iterations[i] =
            vsh::int64ToIntS(vsapi->mapGetInt(in, "iterations", i, &error));
        if (error) {
            iterations[i] = i > 0 ? iterations[i - 1] : 1;
        }
        threshold[i] =
            static_cast<float>(vsapi->mapGetFloat(in, "threshold", i, &error));
        if (error) {
            threshold[i] = i > 0 ? threshold[i - 1] : 3.0f;
        }
        radius[i] =
            static_cast<float>(vsapi->mapGetFloat(in, "radius", i, &error));
        if (error) {
            radius[i] = i > 0 ? radius[i - 1] : 16.0f;
        }
        grain[i] =
            static_cast<float>(vsapi->mapGetFloat(in, "grain", i, &error));
        if (error) {
            grain[i] = i > 0 ? grain[i - 1] : 4.0f;
        }

        if (iterations[i] < 0 || iterations[i] > kMaxIterations) {
            return set_error("\"iterations\" must be 0.." +
                             std::to_string(kMaxIterations) + ".");
        }
        // A non-finite radius would make the kernel's float-to-int offsets
        // undefined, so every scalar is checked before it reaches the shader.
        const std::array<std::pair<const char *, float>, 3> scalars { {
            { "threshold", threshold[i] },
            { "radius", radius[i] },
            { "grain", grain[i] },
        } };
        for (const auto & [name, value] : scalars) {
            if (!std::isfinite(value) || value < 0.0f) {
                return set_error(std::string("\"") + name +
                                 "\" must be finite and non-negative.");
            }
        }
    }

    std::array<bool, 3> sel { false, false, false };
    {
        const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
        if (std::holds_alternative<std::string>(parsed)) {
            return set_error(std::get<std::string>(parsed));
        }
        const uint32_t mask = std::get<uint32_t>(parsed);
        for (int p = 0; p < fmt.numPlanes; ++p) {
            sel[p] = (mask & (uint32_t { 1 } << p)) != 0;
        }
    }

    d->num_planes = 0;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!sel[p]) {
            continue;
        }
        DebandPlane & cfg = d->planes[p];
        cfg.iterations = iterations[p];
        cfg.grain_on = grain[p] > 0.0f;
        // The reference divides both by 1000 on the host, in f32.
        cfg.threshold = threshold[p] / 1000.0f;
        cfg.radius = radius[p];
        cfg.grain = grain[p] / 1000.0f;

        // The rank is the plane's slot in the reference's dispatch order, so it
        // is assigned even where this filter copies the plane instead.
        d->rank[p] = d->num_planes;
        ++d->num_planes;

        // Two configurations compute the sample itself: no rounds with no
        // grain, and no radius with no grain (all four taps land on the centre,
        // so the average is the sample exactly). Sharing the source plane costs
        // no dispatch and no plane copy.
        if (!cfg.grain_on && (cfg.iterations == 0 || cfg.radius == 0.0f)) {
            continue;
        }
        d->process[p] = true;
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    d->stage =
        env_flag_or("VSFEEL_DEBAND_STAGE", vsfeel_stage_default(*d->gpu));

    const auto tuning = vsfeel_tuning(*d->gpu);

    // Geometry. The row pitch is the core's to choose, so it is read from the
    // live frames at dispatch time (see deband_gpu_frame); what stays here is
    // the plane's shape and the grid it needs.
    const int subW = fmt.subSamplingW;
    const int subH = fmt.subSamplingH;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        DebandPlane & cfg = d->planes[p];
        cfg.w = p == 0 ? d->vi->width : d->vi->width >> subW;
        cfg.h = p == 0 ? d->vi->height : d->vi->height >> subH;
        // The kernel's tap coordinate is px + 0.5 + off with |off| <= radius *
        // rounds, converted straight to int (no per-tap float clamp). A tap is
        // only ever useful within the frame, so bound the reach to keep that
        // sum inside int range; the int clamp supplies the edge clamp.
        const double reach = static_cast<double>(cfg.radius) * kMaxIterations;
        const double reach_limit =
            2147483520.0 - std::max(cfg.w, cfg.h) - 256.0;
        if (reach > reach_limit) {
            return set_error(
                "plane " + std::to_string(p) +
                ": \"radius\" is too large for the kernel's 32-bit "
                "addressing.");
        }
        const float furthest = static_cast<float>(cfg.iterations) * cfg.radius;
        cfg.tile = furthest <= kTileReach &&
                   furthest >= (d->elem_bytes == 2 ? tuning.deband_tile
                                                   : tuning.deband_tile_f32);
        // Two neighbours per thread are faster up to two rounds. With more they lose
        // at a large radius.
        cfg.pair =
            cfg.tile || (d->elem_bytes == 2 && cfg.iterations <= 2) ? 2 : 1;
        cfg.group = cfg.tile        ? kTileGroup
                    : cfg.pair == 2 ? GpuWorkgroup { .x = tuning.deband_pair_x,
                                                     .y = tuning.deband_pair_y }
                                    : GpuWorkgroup { .x = tuning.deband_x,
                                                     .y = tuning.deband_y };
        if (!cfg.tile &&
            !gpu_pipeline_error(*d->gpu, "deband", 0, cfg.group, false)
                 .empty()) {
            cfg.group = kSmallGroup;
        }
        const int64_t columns = static_cast<int64_t>(cfg.group.x) * cfg.pair;
        const int64_t gx = (cfg.w + columns - 1) / columns;
        // With more rounds the taps of several blocks no longer fit the cache.
        cfg.blocks = cfg.tile              ? 4
                     : cfg.iterations <= 4 ? std::max(1, tuning.deband_blocks)
                                           : 1;
        const int64_t rows = static_cast<int64_t>(cfg.group.y) * cfg.blocks;
        const int64_t gy = (cfg.h + rows - 1) / rows;
        if (gx > d->gpu->limits.maxComputeWorkGroupCount[0] ||
            gy > d->gpu->limits.maxComputeWorkGroupCount[1]) {
            return set_error(
                "plane " + std::to_string(p) + " needs a " +
                std::to_string(gx) + "x" + std::to_string(gy) +
                " workgroup grid, more than this device can dispatch (" +
                std::to_string(d->gpu->limits.maxComputeWorkGroupCount[0]) +
                "x" +
                std::to_string(d->gpu->limits.maxComputeWorkGroupCount[1]) +
                ")");
        }
        cfg.grid_x = static_cast<uint32_t>(gx);
        cfg.grid_y = static_cast<uint32_t>(gy);
    }

    // Two storage buffers per dispatch: this plane in, this plane out.
    {
        const auto result = gpu_push_set_layout(*d->gpu, 2);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(DebandPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        DebandPlane & cfg = d->planes[p];
        // A plane whose round count, grain switch and tile match an already built
        // kernel shares it: the other compile-time values follow from these.
        for (int q = 0; q < p; ++q) {
            if (!d->process[q]) {
                continue;
            }
            if (d->planes[q].iterations == cfg.iterations &&
                d->planes[q].grain_on == cfg.grain_on &&
                d->planes[q].tile == cfg.tile) {
                cfg.pipeline = d->planes[q].pipeline;
                break;
            }
        }
        if (cfg.pipeline) {
            continue;
        }
        // Two modules per element type; plain assignments rather than a ternary,
        // because tools/shader_limits.py resolves a module from the symbols assigned
        // to the variable the creation helper is passed.
        const bool shared = cfg.tile || tuning.deband_shared;
        const uint32_t * code = nullptr;
        size_t code_size = 0;
        if (d->half) {
            code = deband_f16_spv;
            code_size = deband_f16_spv_size;
            if (shared) {
                code = deband_shared_f16_spv;
                code_size = deband_shared_f16_spv_size;
            }
        } else if (d->bits == 16) {
            code = deband_u16_spv;
            code_size = deband_u16_spv_size;
            if (shared) {
                code = deband_shared_u16_spv;
                code_size = deband_shared_u16_spv_size;
            }
        } else {
            code = deband_f32_spv;
            code_size = deband_f32_spv_size;
            if (shared) {
                code = deband_shared_f32_spv;
                code_size = deband_shared_f32_spv_size;
            }
        }
        const DebandSpec spec { .iterations = cfg.iterations,
                                .grain_on = cfg.grain_on ? 1 : 0,
                                .blocks = cfg.blocks,
                                .group_x = cfg.group.x,
                                .group_y = cfg.group.y,
                                .pair = cfg.pair,
                                .tile = cfg.tile ? kTileSamples : 1 };
        const auto result = create_pipeline(
            *d->gpu, d->pipeline_layout, code, code_size, spec,
            cfg.tile ? static_cast<uint32_t>(kTileSamples * d->elem_bytes) : 0);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        cfg.pipeline = std::get<VkPipeline>(result);
        d->pipelines.push_back(cfg.pipeline);
    }

    if (vsfeel_device_info_enabled()) {
        // The kernel choice is invisible in the pixels (a wrong one still
        // copies), so the banner is where a test pins it.
        fprintf(stderr, "[deband] depth=%s planes=%d kernels=%zu\n",
                d->half ? "f16" : (d->bits == 16 ? "u16" : "f32"),
                d->num_planes, d->pipelines.size());
        for (int p = 0; p < fmt.numPlanes; ++p) {
            if (!d->process[p]) {
                continue;
            }
            const DebandPlane & cfg = d->planes[p];
            fprintf(stderr,
                    "[deband]   plane %d rank %d %dx%d iterations=%d grain=%d"
                    " threshold=%.6g radius=%.6g grain_value=%.6g tile=%d\n",
                    p, d->rank[p], cfg.w, cfg.h, cfg.iterations,
                    cfg.grain_on ? 1 : 0, cfg.threshold, cfg.radius, cfg.grain,
                    cfg.tile ? 1 : 0);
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

    DebandData * data = d.release();

    // A spatial filter, so the strict-spatial request pattern is the honest
    // declaration. ffGPUOutput: the frames live in VRAM and carry their own
    // producer pairs, so the core never downloads them for a consumer that does
    // not need host pixels.
    VSFilterDependency deps[1] = { { data->node, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        "Deband", &data->out_vi, DebandGetFrame, DebandFree, fmParallel,
        ffGPUOutput, deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("Deband", -1, "filter creation failed",
                           data->gpu.get());
        DebandFree(data, core, vsapi);
        vsapi->mapSetError(out, "Deband: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_deband(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Deband",
                             "clip:vnode:gpu;"
                             "iterations:int[]:opt;"
                             "threshold:float[]:opt;"
                             "radius:float[]:opt;"
                             "grain:float[]:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", DebandCreate, nullptr, plugin);
}
