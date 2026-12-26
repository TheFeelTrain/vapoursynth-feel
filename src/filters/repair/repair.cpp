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
// Repair has all of zsmooth's modes, and vs-jetpack's 26 to 28. RemoveGrain is
// Repair of a clip with itself, with other modes, and so is Median with a radius
// of 1. The larger ones have kernels of their own. One dispatch per processed
// plane, a group of neighbouring samples per thread. The mode and the plane's
// size are specialization constants of one module, so three planes cost at most
// three pipelines.

constexpr int kBlkX = 16;
constexpr int kBlkY = 8;
constexpr int kGroupBytes =
    16; // what one thread filters: 8 samples, 4 of f32, or 16 of u8

constexpr int kMedian = 100; // plus a radius: a mode of Median's own kernels
constexpr int kMedianColumns = 4; // and what a thread of theirs filters
constexpr int kMedianRows = 2;

struct RepairSpec {
    int32_t mode;
    int32_t width;
    int32_t height;
    VkBool32 chroma; // float samples from -0.5 to 0.5

    bool operator==(const RepairSpec &) const = default;
};

struct RepairPlane {
    RepairSpec spec {};
    uint32_t grid_x {}, grid_y {};
    VkPipeline pipeline {};
};

struct RepairData {
    const char * name {}; // Repair, RemoveGrain, or Median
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

// The shader's push block, field for field.
struct RepairPush {
    int32_t clip_stride;
    int32_t ref_stride;
    int32_t dst_stride;
};

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

static constexpr std::array<VkSpecializationMapEntry, 4> spec_entries { {
    { 0, 0, sizeof(int32_t) },
    { 1, 4, sizeof(int32_t) },
    { 2, 8, sizeof(int32_t) },
    { 3, 12, sizeof(VkBool32) },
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
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, d->name,
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }
    const VSFrame * ref =
        vsfeel_get_frame(vsapi, n, d->ref_node, frameCtx, d->name,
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
        vsfeel_trace_error(d->name, n, "failed to allocate the output frame",
                           d->gpu.get());
        vsapi->setFilterError(
            (d->name + ": failed to allocate the output frame"s).c_str(),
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
        vsfeel_trace_error(d->name, n, message, d->gpu.get());
        vsapi->setFilterError((d->name + ": "s + message).c_str(), frameCtx);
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

static void create(const VSMap * in, VSMap * out, const char * name,
                   VSCore * core, const VSAPI * vsapi) {

    auto d { std::make_unique<RepairData>() };
    d->name = name;
    const bool median = name == "Median"s;
    const bool remove_grain = name == "RemoveGrain"s || median;

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error(d->name, -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, (d->name + ": "s + error_message).c_str());
        if (d->ref_node) {
            vsapi->freeNode(d->ref_node);
        }
        vsapi->freeNode(d->node);
    };

    // zsmooth calls this argument `repairclip` and rgvs calls it `repair`;
    // accept both spellings so a script ported either way keeps working.
    d->ref_node = remove_grain ? vsapi->addNodeRef(d->node)
                               : vsapi->mapGetNode(in, "repair", 0, &error);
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
        (fmt.sampleType == stInteger &&
         (bits == 16 || (remove_grain && bits <= 16)));
    if (!depth_ok || (fmt.colorFamily != cfGray && fmt.colorFamily != cfYUV &&
                      fmt.colorFamily != cfRGB)) {
        return set_error(
            "input bitdepth must be "s +
            (remove_grain ? "8 to 16-bit integer" : "u16 (16-bit integer)") +
            ", f16 or f32 (16/32-bit float), Gray/YUV/RGB.");
    }

    const auto * ref_vi = vsapi->getVideoInfo(d->ref_node);
    if (!vsh::isSameVideoInfo(d->vi, ref_vi) ||
        d->vi->numFrames != ref_vi->numFrames) {
        return set_error(
            "\"repair\" must match \"clip\" in format, dimensions and "
            "frame count.");
    }

    d->bits = bits;
    d->elem_bytes = fmt.bytesPerSample;
    d->half = fmt.sampleType == stFloat && bits == 16;
    d->out_vi = *d->vi;

    // Per-plane modes, the vszip surface: an absent entry repeats the previous
    // one and the first defaults to 3 (zsmooth has no default). Only the
    // planes the clip has are read, so an entry past them is never validated
    // and cannot fail creation (Deband's arrays behave the same way).
    std::array<int, 3> modes {};
    for (int i = 0; i < fmt.numPlanes; ++i) {
        modes[i] = vsh::int64ToIntS(
            vsapi->mapGetInt(in, median ? "radius" : "mode", i, &error));
        if (error) {
            modes[i] = i > 0 ? modes[i - 1] : median ? 1 : 3;
        }
        if (median && (modes[i] < 0 || modes[i] > 3)) {
            return set_error("\"radius\" must be 0 to 3.");
        }
        if (modes[i] < 0 || modes[i] == 25 ||
            modes[i] > (remove_grain ? 24 : 28)) {
            return set_error(remove_grain
                                 ? "\"mode\" must be 0 to 24."
                                 : "\"mode\" must be 0 to 24 or 26 to 28.");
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
        d->planes[p].spec = {
            .mode = !median         ? modes[p]
                    : modes[p] == 1 ? 4 // RemoveGrain's median
                                    : kMedian + modes[p],
            .width = p == 0 ? d->vi->width : d->vi->width >> fmt.subSamplingW,
            .height =
                p == 0 ? d->vi->height : d->vi->height >> fmt.subSamplingH,
            .chroma =
                fmt.sampleType == stFloat && fmt.colorFamily == cfYUV && p > 0,
        };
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
        const int w = cfg.spec.width;
        const int h = cfg.spec.height;
        const int stride = p == 0 ? strides[0] : strides[1];
        const int radius = cfg.spec.mode - kMedian; // of Median's own kernels
        if (radius >= std::min(w, h)) {
            return set_error("plane " + std::to_string(p) +
                             " is too small for this \"radius\".");
        }
        if (auto e = vsfeel_plane_range_error(
                static_cast<VkDeviceSize>(stride), h, d->elem_bytes, *d->gpu,
                ("plane " + std::to_string(p)).c_str());
            !e.empty()) {
            return set_error(e);
        }
        const int64_t last = static_cast<int64_t>(h - 1) * stride + w - 1;
        if (last > INT32_MAX) {
            return set_error(
                "plane " + std::to_string(p) +
                " is too large for the kernel's 32-bit addressing");
        }
        const int64_t span =
            kBlkX * (radius > 0 ? kMedianColumns : kGroupBytes / d->elem_bytes);
        const int64_t rows = kBlkY * (radius > 0 ? kMedianRows : 1);
        const int64_t gx = (w + span - 1) / span;
        const int64_t gy = (h + rows - 1) / rows;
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

    // Plain assignments rather than a ternary, because tools/shader_limits.py
    // resolves a module from the symbols assigned to the variable the creation
    // helper is passed.
    const uint32_t * code = nullptr;
    size_t code_size = 0;
    if (remove_grain && d->elem_bytes == 1) {
        code = repair_u8_grain_spv;
        code_size = repair_u8_grain_spv_size;
    } else if (remove_grain && d->half) {
        code = repair_f16_grain_spv;
        code_size = repair_f16_grain_spv_size;
    } else if (remove_grain && d->elem_bytes == 2) {
        code = repair_u16_grain_spv;
        code_size = repair_u16_grain_spv_size;
    } else if (remove_grain) {
        code = repair_f32_grain_spv;
        code_size = repair_f32_grain_spv_size;
    } else if (d->half) {
        code = repair_f16_spv;
        code_size = repair_f16_spv_size;
    } else if (d->bits == 16) {
        code = repair_u16_spv;
        code_size = repair_u16_spv_size;
    } else {
        code = repair_f32_spv;
        code_size = repair_f32_spv_size;
    }
    struct Kernel {
        const uint32_t * code;
        size_t size;
    };
    // By sample type and radius
    const std::array<std::array<Kernel, 2>, 4> medians { {
        { { { repair_u8_median2_spv, repair_u8_median2_spv_size },
            { repair_u8_median3_spv, repair_u8_median3_spv_size } } },
        { { { repair_u16_median2_spv, repair_u16_median2_spv_size },
            { repair_u16_median3_spv, repair_u16_median3_spv_size } } },
        { { { repair_f16_median2_spv, repair_f16_median2_spv_size },
            { repair_f16_median3_spv, repair_f16_median3_spv_size } } },
        { { { repair_f32_median2_spv, repair_f32_median2_spv_size },
            { repair_f32_median3_spv, repair_f32_median3_spv_size } } },
    } };
    const int type = d->elem_bytes == 1 ? 0 : d->half ? 2 : bits <= 16 ? 1 : 3;

    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        RepairPlane & cfg = d->planes[p];
        // Planes that agree in every compile-time value share a kernel.
        for (int q = 0; q < p; ++q) {
            if (d->process[q] && d->planes[q].spec == cfg.spec) {
                cfg.pipeline = d->planes[q].pipeline;
                break;
            }
        }
        if (cfg.pipeline) {
            continue;
        }
        const Kernel kernel = cfg.spec.mode > kMedian
                                  ? medians[type][cfg.spec.mode - kMedian - 2]
                                  : Kernel { code, code_size };
        const auto result = create_pipeline(*d->gpu, d->pipeline_layout,
                                            kernel.code, kernel.size, cfg.spec);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        cfg.pipeline = std::get<VkPipeline>(result);
        d->pipelines.push_back(cfg.pipeline);
    }

    if (vsfeel_device_info_enabled()) {
        fprintf(stderr, "[%s] depth=%s%d planes=%d kernels=%zu\n", d->name,
                fmt.sampleType == stFloat ? "f" : "u", d->bits, d->num_planes,
                d->pipelines.size());
        for (int p = 0; p < fmt.numPlanes; ++p) {
            if (!d->process[p]) {
                continue;
            }
            const RepairSpec & spec = d->planes[p].spec;
            fprintf(stderr, "[%s]   plane %d %dx%d mode=%d\n", d->name, p,
                    spec.width, spec.height, spec.mode);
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
    // One clip for both inputs counts once: the core caches the frames of a node
    // that has two consumers.
    VSFilterDependency deps[2] = { { data->node, rpStrictSpatial },
                                   { data->ref_node, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        data->name, &data->out_vi, RepairGetFrame, RepairFree, fmParallel,
        ffGPUOutput, deps, data->ref_node == data->node ? 1 : 2, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error(data->name, -1, "filter creation failed",
                           data->gpu.get());
        vsapi->mapSetError(out,
                           (data->name + ": filter creation failed"s).c_str());
        RepairFree(data, core, vsapi);
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

static void VS_CC RepairCreate(const VSMap * in, VSMap * out,
                               [[maybe_unused]] void * userData, VSCore * core,
                               const VSAPI * vsapi) {
    create(in, out, "Repair", core, vsapi);
}

static void VS_CC RemoveGrainCreate(const VSMap * in, VSMap * out,
                                    [[maybe_unused]] void * userData,
                                    VSCore * core, const VSAPI * vsapi) {
    create(in, out, "RemoveGrain", core, vsapi);
}

static void VS_CC MedianCreate(const VSMap * in, VSMap * out,
                               [[maybe_unused]] void * userData, VSCore * core,
                               const VSAPI * vsapi) {
    create(in, out, "Median", core, vsapi);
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
                             "repairclip:vnode:gpu:opt;",
                             "clip:vnode:gpu;", RepairCreate, nullptr, plugin);
    vspapi->registerFunction("RemoveGrain",
                             "clip:vnode:gpu;"
                             "mode:int[];"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", RemoveGrainCreate, nullptr,
                             plugin);
    vspapi->registerFunction("Median",
                             "clip:vnode:gpu;"
                             "radius:int[]:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", MedianCreate, nullptr, plugin);
}
