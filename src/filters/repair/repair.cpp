#include <algorithm>
#include <array>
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
// Repair ports zsmooth's square order-statistic modes: every output sample is
// one of the clip's or the reference's own samples (an order statistic of the
// reference's 3x3 neighbourhood, used to clamp the clip), so no arithmetic runs
// on the pixels and no store can round. One dispatch per processed plane, one
// sample per thread. The only per-plane compile-time choice is the rank, and
// that folds out of a specialization constant, so three planes cost at most
// three pipelines over two modules (with and without the centre cell).

// One sample per thread, 32x8 = the 256-invocation floor Vulkan 1.4 guarantees.
constexpr int kBlkX = 32;
constexpr int kBlkY = 8;

// The modes with a kernel: the square order statistics. zsmooth's four-pair
// clipping modes (5-9, 15-24) and its closest-pixel mode (10) are not ported.
static bool mode_supported(int mode) {
    return (mode >= 1 && mode <= 4) || (mode >= 11 && mode <= 14);
}

static bool mode_uses_centre(int mode) {
    return mode >= 1 && mode <= 4;
}

static int mode_rank(int mode) {
    return mode <= 4 ? mode - 1 : mode - 11;
}

struct RepairPlane {
    int w {}, h {};
    uint32_t grid_x {}, grid_y {};
    bool centre {}; // sort the centre cell with the neighbourhood
    int rank {};
    VkPipeline pipeline {};
};

struct RepairData {
    VSNode * node {};
    VSNode * ref_node {};
    const VSVideoInfo * vi {};
    VSVideoInfo out_vi {}; // same format and geometry: Repair is spatial
    int bits {}, elem_bytes {};
    bool half {}; // stFloat + 16 bits: a 2-byte element whose sample is a float

    std::shared_ptr<GPUDevice> gpu;
    // Per-frame input copies, on by default where reading a core plane measured
    // slower than reading a private one (see vsfeel_stage_default).
    bool stage {};
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<RepairPlane, 3> planes {};
    std::array<bool, 3> process {};
    int num_planes {};
    VSGPUExecPool * pool {};
    std::vector<VkPipeline> pipelines;

    ~RepairData() {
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

// 20 bytes, all 4-byte fields: the shader's push block, field for field.
struct RepairPush {
    int32_t width;
    int32_t height;
    int32_t clip_stride;
    int32_t ref_stride;
    int32_t dst_stride;
};
static_assert(sizeof(RepairPush) == 20u,
              "the Repair push block must stay 20 bytes");

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

struct RepairSpec {
    int32_t rank;
};

static constexpr std::array<VkSpecializationMapEntry, 1> spec_entries { {
    { 0, 0, sizeof(int32_t) },
} };

static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size,
                const RepairSpec & spec) {

    const GpuWorkgroup workgroup { .x = kBlkX, .y = kBlkY, .shared_bytes = 0 };
    return gpu_create_pipeline(gpu, code, code_size, layout,
                               spec_entries.data(), &spec,
                               static_cast<uint32_t>(spec_entries.size()),
                               sizeof(spec), "repair", 0, workgroup);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * repair_gpu_frame(RepairData * d, int n,
                                        VSFrameContext * frameCtx,
                                        VSCore * core, const VSAPI * vsapi) {

    const int numPlanes = d->vi->format.numPlanes;
    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "Repair",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }
    const VSFrame * ref =
        vsfeel_get_frame(vsapi, n, d->ref_node, frameCtx, "Repair",
                         "the repair frame could not be fetched", d->gpu.get());
    if (!ref) {
        vsapi->freeFrame(src);
        return nullptr;
    }

    if (d->num_planes == 0) {
        // No plane is processed, so the source frame is the whole result and
        // no frame allocation or submission is needed.
        vsapi->freeFrame(ref);
        return src;
    }

    // An unprocessed plane is shared from the source frame, which the core
    // does (keeping that plane's own producer pair) instead of this filter
    // paying a full-plane dispatch for it.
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
            ? d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                            d->vi->height, src, core)
            : vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height,
                                    fr, pl, src, core);
    if (!dst) {
        vsfeel_trace_error("Repair", n, "failed to allocate the output frame",
                           d->gpu.get());
        vsapi->setFilterError("Repair: failed to allocate the output frame",
                              frameCtx);
        vsapi->freeFrame(ref);
        vsapi->freeFrame(src);
        return nullptr;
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
        vsfeel_trace_error("Repair", n, message, d->gpu.get());
        vsapi->setFilterError(("Repair: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(ref);
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);

    // Resolve every plane up front, so all the staging copies are recorded
    // before one barrier and the dispatches follow in a second pass.
    std::array<VSVulkanPlaneInfo, 3> sp {};
    std::array<VSVulkanPlaneInfo, 3> rp {};
    std::array<VSVulkanPlaneInfo, 3> dp {};
    std::array<int, 3> src_stride {};
    std::array<int, 3> ref_stride {};
    std::array<int, 3> dst_stride {};
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        if (d->gpu->api->getGPUPlane(src, p, &sp[p])) {
            return fail("source plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        if (d->gpu->api->getGPUPlane(ref, p, &rp[p])) {
            return fail("repair plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        if (d->gpu->api->getGPUPlane(dst, p, &dp[p])) {
            return fail("output plane " + std::to_string(p) +
                        " is not GPU resident");
        }

        // The push block takes the live frames' own pitches: the probe at
        // creation read the same allocator rule, but a frame's pitch is the
        // core's to choose.
        src_stride[p] =
            static_cast<int>(vsapi->getStride(src, p) / d->elem_bytes);
        ref_stride[p] =
            static_cast<int>(vsapi->getStride(ref, p) / d->elem_bytes);
        dst_stride[p] =
            static_cast<int>(vsapi->getStride(dst, p) / d->elem_bytes);
    }

    // Read the inputs from a private device-local copy when the filter's
    // staging switch is on (see gpu_stage_plane). `Repair(clip, clip)` reads
    // the same plane twice, so it is copied once and bound twice.
    std::array<GpuBuffer, 3> staged_src {};
    std::array<GpuBuffer, 3> staged_ref {};
    std::array<VkBuffer, 3> src_buf {};
    std::array<VkBuffer, 3> ref_buf {};
    for (int p = 0; p < numPlanes; ++p) {
        src_buf[p] = sp[p].buffer;
        ref_buf[p] = rp[p].buffer;
    }
    if (d->stage) {
        for (int p = 0; p < numPlanes; ++p) {
            if (!d->process[p]) {
                continue;
            }
            if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, sp[p],
                                         staged_src[p]);
                !e.empty()) {
                return fail("staged clip plane " + std::to_string(p) + ": " +
                            e);
            }
            src_buf[p] = staged_src[p].buffer;
            if (rp[p].buffer == sp[p].buffer) {
                ref_buf[p] = src_buf[p];
                continue;
            }
            if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, rp[p],
                                         staged_ref[p]);
                !e.empty()) {
                return fail("staged repair plane " + std::to_string(p) + ": " +
                            e);
            }
            ref_buf[p] = staged_ref[p].buffer;
        }
        gpu_stage_barrier(*d->gpu, cmd);
    }

    // The plane dispatches read and write disjoint buffers, so no barrier is
    // needed between them.
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        const RepairPlane & cfg = d->planes[p];
        const RepairPush push {
            .width = cfg.w,
            .height = cfg.h,
            .clip_stride = src_stride[p],
            .ref_stride = ref_stride[p],
            .dst_stride = dst_stride[p],
        };

        const VkBuffer buffers[3] { src_buf[p], ref_buf[p], dp[p].buffer };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 3);
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                           sizeof(push));
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      cfg.pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, cfg.grid_x, cfg.grid_y, 1);
    }

    d->gpu->api->gpuExecReadsFrame(ctx, src);
    d->gpu->api->gpuExecReadsFrame(ctx, ref);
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

    vsapi->freeFrame(ref);
    vsapi->freeFrame(src);
    return dst;
}

static const VSFrame * VS_CC RepairGetFrame(int n, int activationReason,
                                            void * instanceData,
                                            [[maybe_unused]] void ** frameData,
                                            VSFrameContext * frameCtx,
                                            VSCore * core,
                                            const VSAPI * vsapi) {

    RepairData * d = static_cast<RepairData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        vsapi->requestFrameFilter(n, d->ref_node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    return repair_gpu_frame(d, n, frameCtx, core, vsapi);
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC RepairFree(void * instanceData,
                             [[maybe_unused]] VSCore * core,
                             [[maybe_unused]] const VSAPI * vsapi) {

    RepairData * d = static_cast<RepairData *>(instanceData);

    vsapi->freeNode(d->ref_node);
    vsapi->freeNode(d->node);

    delete d;
}

static void VS_CC RepairCreate(const VSMap * in, VSMap * out,
                               [[maybe_unused]] void * userData, VSCore * core,
                               const VSAPI * vsapi) {

    auto d { std::make_unique<RepairData>() };

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("Repair", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("Repair: " + error_message).c_str());
        if (d->ref_node) {
            vsapi->freeNode(d->ref_node);
        }
        vsapi->freeNode(d->node);
    };

    // zsmooth calls this argument `repairclip` and rgvs calls it `repair`;
    // accept both spellings so a script ported either way keeps working.
    d->ref_node = vsapi->mapGetNode(in, "repair", 0, &error);
    if (!d->ref_node) {
        d->ref_node = vsapi->mapGetNode(in, "repairclip", 0, &error);
    }
    if (!d->ref_node) {
        return set_error("\"repair\" (or \"repairclip\") is required.");
    }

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

    const auto * ref_vi = vsapi->getVideoInfo(d->ref_node);
    if (!vsh::isSameVideoInfo(d->vi, ref_vi) ||
        d->vi->numFrames != ref_vi->numFrames) {
        return set_error(
            "\"repair\" must match \"clip\" in format, dimensions and "
            "frame count.");
    }

    d->bits = bits;
    d->elem_bytes = bits / 8;
    d->half = fmt.sampleType == stFloat && bits == 16;
    d->out_vi = *d->vi;

    // Per-plane modes, the vszip surface: an absent entry repeats the previous
    // one and the first defaults to the reference's own default. Only the
    // planes the clip has are read, so an entry past them is never validated
    // and cannot fail creation (Deband's arrays behave the same way).
    std::array<int, 3> modes {};
    for (int i = 0; i < fmt.numPlanes; ++i) {
        modes[i] = vsh::int64ToIntS(vsapi->mapGetInt(in, "mode", i, &error));
        if (error) {
            modes[i] = i > 0 ? modes[i - 1] : 3;
        }
        if (modes[i] != 0 && !mode_supported(modes[i])) {
            return set_error(
                "mode " + std::to_string(modes[i]) +
                " has no GPU kernel; the square order statistics (1-4, 11-14) "
                "do.");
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

    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!sel[p] || modes[p] == 0) {
            continue;
        }
        d->process[p] = true;
        ++d->num_planes;
        RepairPlane & cfg = d->planes[p];
        cfg.centre = mode_uses_centre(modes[p]);
        cfg.rank = mode_rank(modes[p]);
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    d->stage =
        env_flag_or("VSFEEL_REPAIR_STAGE", vsfeel_stage_default(*d->gpu));

    // Geometry and the core's row pitch. The output has the input's format and
    // dimensions, so one probe serves both sides.
    const int subW = fmt.subSamplingW;
    const int subH = fmt.subSamplingH;
    int strides[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      d->elem_bytes, strides);
        !e.empty()) {
        return set_error(e);
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        RepairPlane & cfg = d->planes[p];
        cfg.w = p == 0 ? d->vi->width : d->vi->width >> subW;
        cfg.h = p == 0 ? d->vi->height : d->vi->height >> subH;
        const int stride = p == 0 ? strides[0] : strides[1];
        if (auto e = vsfeel_plane_range_error(
                static_cast<VkDeviceSize>(stride), cfg.h, d->elem_bytes,
                *d->gpu, ("plane " + std::to_string(p)).c_str());
            !e.empty()) {
            return set_error(e);
        }
        const int64_t last =
            static_cast<int64_t>(cfg.h - 1) * stride + cfg.w - 1;
        if (last > INT32_MAX) {
            return set_error(
                "plane " + std::to_string(p) +
                " is too large for the kernel's 32-bit addressing");
        }
        const int64_t gx = (static_cast<int64_t>(cfg.w) + kBlkX - 1) / kBlkX;
        const int64_t gy = (static_cast<int64_t>(cfg.h) + kBlkY - 1) / kBlkY;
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

    // Three storage buffers per dispatch: clip in, repair in, this plane out.
    {
        const auto result = gpu_push_set_layout(*d->gpu, 3);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(RepairPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // Two modules per element type: the neighbourhood with and without its
    // centre cell. Plain assignments rather than a ternary, because
    // tools/shader_limits.py resolves a module from the symbols assigned to the
    // variable the creation helper is passed.
    const uint32_t * code_centre = nullptr;
    size_t code_centre_size = 0;
    const uint32_t * code_ring = nullptr;
    size_t code_ring_size = 0;
    if (d->half) {
        code_centre = repair_f16_spv;
        code_centre_size = repair_f16_spv_size;
        code_ring = repair_f16_nocenter_spv;
        code_ring_size = repair_f16_nocenter_spv_size;
    } else if (d->bits == 16) {
        code_centre = repair_u16_spv;
        code_centre_size = repair_u16_spv_size;
        code_ring = repair_u16_nocenter_spv;
        code_ring_size = repair_u16_nocenter_spv_size;
    } else {
        code_centre = repair_f32_spv;
        code_centre_size = repair_f32_spv_size;
        code_ring = repair_f32_nocenter_spv;
        code_ring_size = repair_f32_nocenter_spv_size;
    }

    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        RepairPlane & cfg = d->planes[p];
        // A plane whose (rank, centre) matches an already built kernel shares
        // it: those are the only per-plane compile-time values.
        for (int q = 0; q < p; ++q) {
            if (!d->process[q]) {
                continue;
            }
            if (d->planes[q].centre == cfg.centre &&
                d->planes[q].rank == cfg.rank) {
                cfg.pipeline = d->planes[q].pipeline;
                break;
            }
        }
        if (cfg.pipeline) {
            continue;
        }
        const uint32_t * code = cfg.centre ? code_centre : code_ring;
        const size_t code_size = cfg.centre ? code_centre_size : code_ring_size;
        const RepairSpec spec { .rank = cfg.rank };
        const auto result =
            create_pipeline(*d->gpu, d->pipeline_layout, code, code_size, spec);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        cfg.pipeline = std::get<VkPipeline>(result);
        d->pipelines.push_back(cfg.pipeline);
    }

    if (vsfeel_device_info_enabled()) {
        fprintf(stderr, "[repair] depth=%s planes=%d kernels=%zu\n",
                d->half ? "f16" : (d->bits == 16 ? "u16" : "f32"),
                d->num_planes, d->pipelines.size());
        for (int p = 0; p < fmt.numPlanes; ++p) {
            if (!d->process[p]) {
                continue;
            }
            const RepairPlane & cfg = d->planes[p];
            fprintf(stderr, "[repair]   plane %d %dx%d centre=%d rank=%d\n", p,
                    cfg.w, cfg.h, cfg.centre ? 1 : 0, cfg.rank);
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

    RepairData * data = d.release();

    // A spatial filter, so the strict-spatial request pattern is the honest
    // declaration. ffGPUOutput: the frames live in VRAM and carry their own
    // producer pairs, so the core never downloads them for a consumer that does
    // not need host pixels.
    VSFilterDependency deps[2] = { { data->node, rpStrictSpatial },
                                   { data->ref_node, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        "Repair", &data->out_vi, RepairGetFrame, RepairFree, fmParallel,
        ffGPUOutput, deps, 2, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("Repair", -1, "filter creation failed",
                           data->gpu.get());
        RepairFree(data, core, vsapi);
        vsapi->mapSetError(out, "Repair: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_repair(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Repair",
                             "clip:vnode:gpu;"
                             "repair:vnode:gpu:opt;"
                             "mode:int[]:opt;"
                             "planes:int[]:opt;"
                             "device_id:int:opt;"
                             "num_streams:int:opt;"
                             "repairclip:vnode:gpu:opt;",
                             "clip:vnode:gpu;", RepairCreate, nullptr, plugin);
}
