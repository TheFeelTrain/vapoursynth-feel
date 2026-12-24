#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
// vsdehalo.edge_cleaner with every step in one dispatch per plane. edging.comp
// has the steps, the host scales their constants. Only subsampled chroma needs
// more: AWarp takes the luma's mask for it, so the luma's dispatch writes that to
// a scratch buffer and another one shrinks it.

constexpr uint32_t kLanes = 128;
constexpr int kTileX = 116; // what a group gives of its 128x28 samples
constexpr int kTileY = 16;
constexpr uint32_t kBindings = 5;

// How a pass gets the mask of the warp, WARP in edging.comp.
enum EdgingWarp : int32_t { kOwn, kWrite, kWriteOnly, kRead, kNone };

struct EdgingSpec {
    int32_t width {}, height {}, stride {};
    int32_t bits {};
    float peak {};
    VkBool32 chroma {};
    int32_t mode {};
    float depth_h {}, depth_v {};
    VkBool32 near {};
    float limit {}, low {}, high {}, high2 {};
    VkBool32 hot {}, smode {};
    float level_low {}, level_scale {};
    VkBool32 edges {};
    int32_t warp {}, warp_base {};
    int32_t shrink_h { 1 }, shrink_v { 1 };
};

struct EdgingPass {
    VkPipeline pipeline {}; // none: nothing to do
    uint32_t grid_x {}, grid_y {};
};

struct EdgingData {
    std::array<VSNode *, 2> nodes {}; // the clip and its edge mask, if given
    const VSVideoInfo * vi {};
    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::vector<VkPipeline> pipelines;
    std::array<EdgingPass, 3> planes {};
    EdgingPass shrink {};
    std::array<bool, 3> process {};     // the others are copied
    VkDeviceSize warp_bytes {};         // per-frame scratch, for chroma only
    std::array<GpuBuffer, 2> levels {}; // for limited and for full range
    VSGPUExecPool * pool {};

    ~EdgingData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so what
        // follows is safe to destroy afterwards.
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
        for (GpuBuffer & table : levels) {
            gpu_destroy_buffer(*gpu, table);
        }
    }
};

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * VS_CC EdgingGetFrame(int n, int activationReason,
                                            void * instanceData,
                                            [[maybe_unused]] void ** frameData,
                                            VSFrameContext * frameCtx,
                                            VSCore * core,
                                            const VSAPI * vsapi) {

    const EdgingData * d = static_cast<const EdgingData *>(instanceData);

    if (activationReason == arInitial) {
        for (VSNode * node : d->nodes) {
            if (node) {
                vsapi->requestFrameFilter(n, node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const auto & fmt = d->vi->format;
    std::array<const VSFrame *, 2> in {};
    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    const auto free_inputs = [&]() {
        for (const VSFrame * frame : in) {
            vsapi->freeFrame(frame);
        }
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (!d->nodes[i]) {
            continue;
        }
        in[i] = vsfeel_get_frame(vsapi, n, d->nodes[i], frameCtx, "EdgeCleaner",
                                 "a source frame could not be fetched",
                                 d->gpu.get());
        if (!in[i]) {
            free_inputs();
            return nullptr;
        }
    }
    const VSFrame * src = in[0];

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");

    char errbuf[512] {};
    auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error("EdgeCleaner", n, message, d->gpu.get());
        vsapi->setFilterError(("EdgeCleaner: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        free_inputs();
        return nullptr;
    };

    const float phase = vsfeel_chroma_phase(src, vsapi);
    if (d->shrink.pipeline && fmt.subSamplingH > 0 && phase < 0.0f) {
        return fail(
            "the chroma of interlaced frames is not supported, separate "
            "the fields first.");
    }

    int error = 0;
    const int64_t range =
        vsapi->mapGetInt(vsapi->getFramePropertiesRO(src), "_Range", 0, &error);
    const bool full = error ? fmt.colorFamily == cfRGB : range != 0;
    const VkBuffer levels = d->levels[full ? 1 : 0].buffer;

    constexpr std::array indices { 0, 1, 2 };
    std::array<const VSFrame *, 3> copied {};
    bool any_copied = false;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        copied[p] = d->process[p] ? nullptr : src;
        any_copied |= !d->process[p];
    }
    dst = any_copied
              ? vsapi->newVideoFrame2(&fmt, d->vi->width, d->vi->height,
                                      copied.data(), indices.data(), src, core)
              : d->gpu->api->newGPUVideoFrame(&fmt, d->vi->width, d->vi->height,
                                              src, core);
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    GpuBuffer warp {};
    if (d->warp_bytes > 0) {
        if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, d->warp_bytes, warp);
            !e.empty()) {
            return fail("scratch buffer: " + e);
        }
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    const auto dispatch = [&](const EdgingPass & pass) {
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pass.pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, pass.grid_x, pass.grid_y, 1);
    };
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!d->planes[p].pipeline) {
            continue;
        }
        std::array<VkBuffer, 3> planes {}; // the inputs, then the output
        for (size_t i = 0; i < planes.size(); ++i) {
            const VSFrame * frame = i < in.size() ? in[i] : dst;
            VSVulkanPlaneInfo info {};
            if (frame && d->gpu->api->getGPUPlane(frame, p, &info)) {
                return fail("a frame is not GPU resident");
            }
            // A pass does not touch what it has no use for, but every binding
            // needs a buffer.
            planes[i] = frame ? info.buffer : planes[0];
        }
        const VkBuffer buffers[kBindings] {
            planes[0], planes[2], warp.buffer ? warp.buffer : planes[0],
            planes[1], levels ? levels : planes[0]
        };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, kBindings);
        dispatch(d->planes[p]);
        if (d->process[p]) {
            d->gpu->api->gpuExecWritesPlane(ctx, dst, p);
        }
        if (p == 0 && d->shrink.pipeline) {
            gpu_barrier(*d->gpu, cmd);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &phase,
                               sizeof(phase));
            dispatch(d->shrink);
            gpu_barrier(*d->gpu, cmd);
        }
    }
    for (const VSFrame * frame : in) {
        if (frame) {
            d->gpu->api->gpuExecReadsFrame(ctx, frame);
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

static void VS_CC EdgingFree(void * instanceData,
                             [[maybe_unused]] VSCore * core,
                             const VSAPI * vsapi) {
    EdgingData * d = static_cast<EdgingData *>(instanceData);
    for (VSNode * node : d->nodes) {
        vsapi->freeNode(node);
    }
    delete d;
}

// vstools.scale_value of a limited range value for 8 bits, to `bits` or a float.
static float level_at(int value, int bits, bool full) {
    const double v = (value - 16) / 219.0;
    if (bits == 0) {
        return static_cast<float>(v);
    }
    return static_cast<float>(full ? std::nearbyint(v * ((1 << bits) - 1))
                                   : value << (bits - 8));
}

// std.Levels for whole numbers, with a gamma of 0.35: its own table.
static std::vector<uint32_t> level_table(int bits, bool full) {
    const float peak = static_cast<float>((1 << bits) - 1);
    const float low = level_at(40, bits, full);
    const float high = level_at(168, bits, full);
    std::vector<uint32_t> table(size_t { 1 } << bits);
    for (size_t i = 0; i < table.size(); ++i) {
        const float v =
            std::max(std::min(static_cast<float>(i), high) - low, 0.0f);
        const float level = std::pow(v / (high - low), 1.0f / 0.35f) * peak;
        // NOLINTNEXTLINE(bugprone-incorrect-roundings): as std.Levels rounds.
        table[i] = static_cast<uint32_t>(std::min(level, peak) + 0.5f);
    }
    return table;
}

static void VS_CC EdgingCreate(const VSMap * in, VSMap * out,
                               [[maybe_unused]] void * userData, VSCore * core,
                               const VSAPI * vsapi) {

    auto d { std::make_unique<EdgingData>() };
    int error = 0;
    constexpr std::array names { "clip", "edgemask" };
    for (size_t i = 0; i < names.size(); ++i) {
        d->nodes[i] = vsapi->mapGetNode(in, names[i], 0, &error);
    }
    d->vi = vsapi->getVideoInfo(d->nodes[0]);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("EdgeCleaner", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("EdgeCleaner: " + error_message).c_str());
        for (VSNode * node : d->nodes) {
            vsapi->freeNode(node);
        }
    };

    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool is_float = fmt.sampleType == stFloat;
    if (!vsh::isConstantVideoFormat(d->vi) || (!is_float && bits > 16)) {
        return set_error(
            "the clip must have a constant format and size, with 8 "
            "to 16-bit integer or 16 or 32-bit float samples.");
    }
    const auto get = [&](const char * name, int otherwise) {
        const int v = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? otherwise : v;
    };
    const int mode = get("rmode", 17);
    const bool hot = get("hot", 0) != 0;
    const bool smode = get("smode", 0) != 0;
    const int strongest = smode ? 123 : 127;
    int strength = get("strength", 5);
    if (strength < -128 || strength > strongest) {
        return set_error("\"strength\" must be between -128 and " +
                         std::to_string(strongest) + ".");
    }
    strength += smode ? 4 : 0;
    if (mode < 0 || mode == 25 || mode > 28) {
        return set_error("\"rmode\" must be 0 to 24 or 26 to 28.");
    }
    if (d->nodes[1]) {
        const VSVideoInfo * vi = vsapi->getVideoInfo(d->nodes[1]);
        if (!vsh::isSameVideoInfo(vi, d->vi) ||
            vi->numFrames != d->vi->numFrames) {
            return set_error("\"edgemask\" must match \"clip\" in format, size "
                             "and frame count.");
        }
    }
    const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
    if (std::holds_alternative<std::string>(parsed)) {
        return set_error(std::get<std::string>(parsed));
    }
    const uint32_t chosen = vsapi->mapNumElements(in, "planes") > 0
                                ? std::get<uint32_t>(parsed)
                                : 1;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        d->process[p] = (chosen >> p & 1) != 0;
    }
    // Whether chroma needs the luma's mask.
    const bool shared = (fmt.subSamplingW > 0 || fmt.subSamplingH > 0) &&
                        (d->process[1] || d->process[2]);
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int w = d->vi->width >> (p > 0 ? fmt.subSamplingW : 0);
        const int h = d->vi->height >> (p > 0 ? fmt.subSamplingH : 0);
        // The blurs need this much, mirrored once.
        const int least = p > 0 && fmt.colorFamily == cfYUV ? 3 : 5;
        if ((d->process[p] || (p == 0 && shared)) && std::min(w, h) < least) {
            return set_error("a plane has to be at least " +
                             std::to_string(least) + "x" +
                             std::to_string(least) + ".");
        }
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
    {
        const auto result = gpu_push_set_layout(*d->gpu, kBindings);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(float));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    const int64_t luma = static_cast<int64_t>(d->vi->width) * d->vi->height;
    if (shared) {
        const int64_t chroma = luma >> fmt.subSamplingW >> fmt.subSamplingH;
        d->warp_bytes = static_cast<VkDeviceSize>(luma + chroma) * 4;
        if (auto e = vsfeel_frame_scratch_error(d->warp_bytes, *d->gpu,
                                                "the scratch");
            !e.empty()) {
            return set_error(e);
        }
    }

    const double peak = is_float ? 1.0 : (1 << bits) - 1;
    // vstools.scale_mask of a value for 8 bits, which rounds halves to even.
    const auto scaled = [&](double v) {
        v *= peak / 255.0;
        return static_cast<float>(is_float ? v : std::nearbyint(v));
    };
    const EdgingSpec common {
        .bits = is_float ? 8 : bits,
        .peak = static_cast<float>(peak),
        .mode = mode,
        .limit = scaled(127.5),
        .low = scaled(4),
        .high = scaled(32),
        .high2 = scaled(16),
        .hot = hot,
        .smode = smode,
        .level_low = level_at(40, 0, false),
        .level_scale =
            1.0f / (level_at(168, 0, false) - level_at(40, 0, false)),
        .edges = d->nodes[1] != nullptr,
    };
    std::array<VkSpecializationMapEntry, sizeof(EdgingSpec) / 4> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    const auto create = [&](const uint32_t * code, size_t size,
                            const GpuWorkgroup & workgroup,
                            const EdgingSpec & spec, EdgingPass & pass,
                            int tile_x, int tile_y) -> std::string {
        const int w = spec.width / spec.shrink_h;
        const int h = spec.height / spec.shrink_v;
        pass.grid_x = static_cast<uint32_t>((w + tile_x - 1) / tile_x);
        pass.grid_y = static_cast<uint32_t>((h + tile_y - 1) / tile_y);
        const auto & most = d->gpu->limits.maxComputeWorkGroupCount;
        if (pass.grid_x > most[0] || pass.grid_y > most[1]) {
            return "needs a " + std::to_string(pass.grid_x) + "x" +
                   std::to_string(pass.grid_y) +
                   " workgroup grid, more than this device can dispatch (" +
                   std::to_string(most[0]) + "x" + std::to_string(most[1]) +
                   "); reduce the frame size.";
        }
        const auto result = gpu_create_pipeline(
            *d->gpu, code, size, d->pipeline_layout, entries.data(), &spec,
            static_cast<uint32_t>(entries.size()), sizeof(spec), "edging", 0,
            workgroup);
        if (std::holds_alternative<std::string>(result)) {
            return std::get<std::string>(result);
        }
        pass.pipeline = std::get<VkPipeline>(result);
        d->pipelines.push_back(pass.pipeline);
        return {};
    };

    const int io = is_float ? (bits == 16 ? 2 : 3) : bits > 8;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!d->process[p] && !(p == 0 && shared)) {
            continue;
        }
        const bool chroma = p > 0 && fmt.colorFamily == cfYUV;
        const int ssw = chroma ? fmt.subSamplingW : 0;
        const int ssh = chroma ? fmt.subSamplingH : 0;
        const int w = d->vi->width >> ssw;
        const int h = d->vi->height >> ssh;
        if (auto e = vsfeel_plane_range_error(strides[p], h, fmt.bytesPerSample,
                                              *d->gpu, "a plane");
            !e.empty()) {
            return set_error(e);
        }
        if (p == 2 && d->planes[1].pipeline) {
            d->planes[2] = d->planes[1];
            break;
        }

        EdgingSpec spec = common;
        spec.width = w;
        spec.height = h;
        spec.stride = strides[p];
        spec.chroma = is_float && chroma;
        if (chroma) {
            spec.warp = shared ? kRead : kNone;
            spec.warp_base = static_cast<int32_t>(luma);
        } else if (shared) {
            spec.warp = d->process[0] ? kWrite : kWriteOnly;
        }
        // AWarp shifts by depth / 512 of a 16-bit mask's fall, in 1/128 pixel.
        // It cuts a float's mask to 8 bits.
        const int unit = 1 << (16 - spec.bits);
        const int depth_h = (strength >> ssw) * unit;
        const int depth_v = (strength >> ssh) * unit;
        spec.depth_h = static_cast<float>(depth_h) / 512.0f;
        spec.depth_v = static_cast<float>(depth_v) / 512.0f;
        // The furthest shift. Two box blurs over 5 samples leave at most 9/25 of
        // the limit between two samples that are 2 apart, 16/25 if they are 4
        // apart, as in a mask of half the size, and their rounding at most 4.
        const int apart = std::max(ssw, ssh);
        const double fall = (is_float ? 127.5 : spec.limit) *
                                (apart == 0   ? 9
                                 : apart == 1 ? 16
                                              : 25) /
                                25.0 +
                            5.0;
        spec.near =
            fall * std::max(std::abs(depth_h), std::abs(depth_v)) / 512.0 <
            127.0;

        // Plain assignments, as tools/shader_limits.py resolves a module from
        // the symbols assigned to the variable the creation helper is passed.
        const uint32_t * code = edging_u8_spv;
        size_t size = edging_u8_spv_size;
        if (io == 1) {
            code = edging_u16_spv;
            size = edging_u16_spv_size;
        } else if (io == 2) {
            code = edging_f16_spv;
            size = edging_f16_spv_size;
        } else if (io == 3) {
            code = edging_f32_spv;
            size = edging_f32_spv_size;
        }
        const GpuWorkgroup workgroup { .x = kLanes, .shared_bytes = 14352 };
        if (auto e = create(code, size, workgroup, spec, d->planes[p], kTileX,
                            kTileY);
            !e.empty()) {
            return set_error(e);
        }
    }
    if (shared) {
        EdgingSpec spec = common;
        spec.width = d->vi->width;
        spec.height = d->vi->height;
        spec.warp_base = static_cast<int32_t>(luma);
        spec.shrink_h = 1 << fmt.subSamplingW;
        spec.shrink_v = 1 << fmt.subSamplingH;
        const uint32_t * shrink_code = edging_shrink_spv;
        size_t shrink_size = edging_shrink_spv_size;
        if (is_float) {
            shrink_code = edging_shrink_float_spv;
            shrink_size = edging_shrink_float_spv_size;
        }
        const GpuWorkgroup shrink_group { .x = 16, .y = 8 };
        if (auto e = create(shrink_code, shrink_size, shrink_group, spec,
                            d->shrink, 16, 8);
            !e.empty()) {
            return set_error(e);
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
    if (smode && !is_float) {
        for (size_t full = 0; full < d->levels.size(); ++full) {
            const auto table = level_table(bits, full != 0);
            if (auto e =
                    vsfeel_upload_table(*d->gpu, core, d->pool, table.data(),
                                        table.size() * 4, d->levels[full]);
                !e.empty()) {
                return set_error("the table of levels: " + e);
            }
        }
    }

    EdgingData * data = d.release();
    std::array<VSFilterDependency, 2> deps {};
    int count = 0;
    for (VSNode * node : data->nodes) {
        if (node) {
            deps[count++] = { node, rpStrictSpatial };
        }
    }
    VSNode * result = vsapi->createVideoFilterEx2(
        "EdgeCleaner", data->vi, EdgingGetFrame, EdgingFree, fmParallel,
        ffGPUOutput, deps.data(), count, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("EdgeCleaner", -1, "filter creation failed",
                           data->gpu.get());
        EdgingFree(data, core, vsapi);
        vsapi->mapSetError(out, "EdgeCleaner: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_edging(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("EdgeCleaner",
                             "clip:vnode:gpu;"
                             "strength:int:opt;"
                             "rmode:int:opt;"
                             "hot:int:opt;"
                             "smode:int:opt;"
                             "edgemask:vnode:gpu:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", EdgingCreate, nullptr, plugin);
}
