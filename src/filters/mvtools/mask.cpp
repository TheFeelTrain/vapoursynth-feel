// SPDX-License-Identifier: GPL-3.0-or-later
//
// Ported from MVUtensils (https://github.com/myrsloik/mvutensils, version 2 of
// the GPL or later) by Fredrik Mellbin, which continues MVTools by Manao,
// A.G. Balakhnin (Fizick), dubhater and others.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <VapourSynth4.h>
#include <VSConstants4.h>
#include <VSHelper4.h>

#include "mv_layout.h"
#include "spirv_binaries.h"
#include "vsfeel.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// mask.comp describes the passes. SCDetection only runs the first one, which counts the
// changed blocks into a frame of two numbers. The core downloads that, and a second
// filter sets the properties on the CPU, wherever the clip itself is.

// As in mask.comp, and into kNames.
enum Kind : int { kLength, kSad, kOcclusion, kCount };
constexpr const char * kNames[] { "VectorLengthMask", "SADMask",
                                  "OcclusionMask", "SCDetection" };

// Stands for the changed blocks of a direction whose reference does not exist.
constexpr uint32_t kNoReference = 1u << 31;

struct MaskSpec {
    int32_t nbx, nby, records, kind;
    uint32_t scd_sad, scd_blocks;
    int32_t time_x, time_y, sad_shift, bits;
    float norm_x, norm_y, gamma;
    int32_t width, height, stride, step_x, step_y, centre_x, centre_y;
    float half_x, half_y;
    uint32_t scval;
};

struct MaskPush {
    int32_t dir, slot, later;
};

// What the clips of all directions share.
struct MaskData {
    Kind kind {};
    const VSAPI * vsapi {};
    VSNode * vectors {};
    VSVideoInfo vi {};
    MvVectors first; // of frame 0, which every other frame must match

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    GpuPipelines pipelines;
    VkPipeline blocks {}, resize {};
    GpuBuffer table {};
    VSGPUExecPool * pool {};

    ~MaskData() {
        vsapi->freeNode(vectors);
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and buffers below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
        }
        pipelines.destroy(*gpu);
        if (pipeline_layout) {
            gpu->vk->vkDestroyPipelineLayout(gpu->device, pipeline_layout,
                                             nullptr);
        }
        if (set_layout) {
            gpu->vk->vkDestroyDescriptorSetLayout(gpu->device, set_layout,
                                                  nullptr);
        }
        gpu_destroy_buffer(*gpu, table);
    }
};

struct MaskClip {
    std::shared_ptr<const MaskData> data;
    std::vector<int> dirs; // one, or for SCDetection the nearest to either side
};

struct SceneData {
    VSNode * node {};
    VSNode * counts {};
    std::vector<const char *> props; // set from the counts, in their order
    uint32_t limit {};
};

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

// What MVUtensils makes of n before it cuts the fraction off, in its types: n is a squared
// length in steps of the vectors, a SAD, or by how much two vectors overlap.
static double mask_value(Kind kind, uint32_t n, float norm, float gamma,
                         int pel, int peak) {
    if (kind == kLength) {
        const double square = static_cast<double>(n) / (pel * pel);
        return peak * std::pow(square * static_cast<double>(norm),
                               static_cast<double>(gamma / 2));
    }
    if (kind == kOcclusion && gamma == 1.0f) {
        return static_cast<float>(peak) * static_cast<float>(n) * norm;
    }
    const float x = static_cast<float>(n) * norm;
    return static_cast<float>(
        peak * std::pow(static_cast<double>(x), static_cast<double>(gamma)));
}

// For every code from 1 to the peak the first n that reaches it, UINT32_MAX if none does.
static void add_codes(std::vector<uint32_t> & table, Kind kind, float norm,
                      float gamma, int pel, int peak) {
    const auto below = [&](uint64_t n, int code) {
        return !(mask_value(kind, static_cast<uint32_t>(n), norm, gamma, pel,
                            peak) >= code);
    };
    uint64_t low = 0;
    for (int code = 1; code <= peak; ++code) {
        uint64_t high = low;
        for (uint64_t step = 1; high < UINT32_MAX && below(high, code);
             step *= 2) {
            low = high + 1;
            high += step;
        }
        high = std::min<uint64_t>(high, UINT32_MAX);
        while (low < high) {
            const uint64_t mid = (low + high) / 2;
            (below(mid, code) ? low : high) = mid + below(mid, code);
        }
        table.push_back(static_cast<uint32_t>(low));
    }
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * mask_gpu_frame(const MaskClip * clip, int n,
                                      VSFrameContext * frameCtx, VSCore * core,
                                      const VSAPI * vsapi) {

    const MaskData * d = clip->data.get();
    const char * name = kNames[d->kind];
    const VSFrame * vectors = vsapi->getFrameFilter(n, d->vectors, frameCtx);
    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    const auto fail = [&](const std::string & message) {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error(name, n, message, d->gpu.get());
        vsapi->setFilterError((name + ": "s + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(vectors);
        return nullptr;
    };

    if (!vectors) {
        return fail("a vector frame could not be fetched");
    }
    MvVectors mv;
    if (!mv_import(vectors, mv, vsapi) || !(mv.geometry == d->first.geometry)) {
        return fail("a vector frame was made with other arguments than the "
                    "clip's first one.");
    }
    for (int dir : clip->dirs) {
        if (mv.direction[dir].delta != d->first.direction[dir].delta) {
            return fail("a vector frame has other directions than the clip's "
                        "first one.");
        }
    }
    dst = d->gpu->api->newGPUVideoFrame(&d->vi.format, d->vi.width,
                                        d->vi.height, nullptr, core);
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    if (d->kind != kCount) {
        vsapi->mapSetInt(vsapi->getFramePropertiesRW(dst), "_Range",
                         VSC_RANGE_FULL, maReplace);
    }

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    char errbuf[512] {};
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    VSVulkanPlaneInfo from {};
    VSVulkanPlaneInfo to {};
    if (d->gpu->api->getGPUPlane(vectors, 0, &from) ||
        d->gpu->api->getGPUPlane(dst, 0, &to)) {
        return fail("a frame is not GPU resident");
    }
    const MvVectorGeometry & g = d->first.geometry;
    const VkDeviceSize slots = clip->dirs.size();
    GpuBuffer values {};
    if (d->kind == kCount) {
        values.buffer = to.buffer;
    } else if (auto e = gpu_frame_buffer(
                   *d->gpu, core, ctx,
                   4 * (slots + static_cast<VkDeviceSize>(g.nbx) * g.nby),
                   values, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
               !e.empty()) {
        return fail("scratch buffer: " + e);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    for (size_t i = 0; i < slots; ++i) {
        d->gpu->vk->vkCmdFillBuffer(
            cmd, values.buffer, 4 * i, 4,
            mv.direction[clip->dirs[i]].valid ? 0 : kNoReference);
    }
    d->gpu->vk->vkCmdFillBuffer(cmd, values.buffer, 4 * slots, VK_WHOLE_SIZE,
                                0);
    gpu_queue_barrier(*d->gpu, cmd);
    const VkBuffer buffers[4] { from.buffer, values.buffer, d->table.buffer,
                                to.buffer };
    gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 4);
    const auto dispatch = [&](VkPipeline pipeline, int x, int y) {
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, static_cast<uint32_t>((x + 7) / 8),
                                  static_cast<uint32_t>((y + 7) / 8), 1);
    };
    for (size_t i = 0; i < slots; ++i) {
        const int dir = clip->dirs[i];
        const MaskPush push { dir, static_cast<int32_t>(i),
                              mv.direction[dir].delta > 0 };
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                           sizeof(push));
        if (mv.direction[dir].valid) {
            dispatch(d->blocks, g.nbx, g.nby);
        }
    }
    if (d->resize) {
        gpu_barrier(*d->gpu, cmd);
        dispatch(d->resize, (d->vi.width + 3) / 4, d->vi.height);
    }
    d->gpu->api->gpuExecReadsFrame(ctx, vectors);
    d->gpu->api->gpuExecWritesPlane(ctx, dst, 0);

    vsfeel_trace_mark("submit");
    uint64_t signaled = 0;
    const int submit_error =
        d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf));
    ctx = nullptr; // consumed either way
    if (submit_error) {
        return fail("submit failed: "s + errbuf);
    }
    vsapi->freeFrame(vectors);
    return dst;
}

static const VSFrame * VS_CC MaskGetFrame(int n, int activationReason,
                                          void * instanceData,
                                          [[maybe_unused]] void ** frameData,
                                          VSFrameContext * frameCtx,
                                          VSCore * core, const VSAPI * vsapi) {

    const MaskClip * clip = static_cast<const MaskClip *>(instanceData);
    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, clip->data->vectors, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }
    return mask_gpu_frame(clip, n, frameCtx, core, vsapi);
}

static const VSFrame * VS_CC SceneGetFrame(int n, int activationReason,
                                           void * instanceData,
                                           [[maybe_unused]] void ** frameData,
                                           VSFrameContext * frameCtx,
                                           VSCore * core, const VSAPI * vsapi) {

    const SceneData * d = static_cast<const SceneData *>(instanceData);
    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        vsapi->requestFrameFilter(n, d->counts, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }
    const VSFrame * src = vsapi->getFrameFilter(n, d->node, frameCtx);
    const VSFrame * counts = vsapi->getFrameFilter(n, d->counts, frameCtx);
    VSFrame * dst = vsapi->copyFrame(src, core);
    const uint32_t * changed =
        reinterpret_cast<const uint32_t *>(vsapi->getReadPtr(counts, 0));
    for (size_t i = 0; i < d->props.size(); ++i) {
        vsapi->mapSetInt(vsapi->getFramePropertiesRW(dst), d->props[i],
                         changed[i] > d->limit, maReplace);
    }
    vsapi->freeFrame(counts);
    vsapi->freeFrame(src);
    return dst;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC MaskFree(void * instanceData, [[maybe_unused]] VSCore * core,
                           [[maybe_unused]] const VSAPI * vsapi) {
    delete static_cast<MaskClip *>(instanceData);
}

static void VS_CC SceneFree(void * instanceData, [[maybe_unused]] VSCore * core,
                            const VSAPI * vsapi) {
    SceneData * d = static_cast<SceneData *>(instanceData);
    vsapi->freeNode(d->node);
    vsapi->freeNode(d->counts);
    delete d;
}

// The arguments of a mask, for the kernels and into the table.
static std::string read_mask_arguments(const VSMap * in, const VSAPI * vsapi,
                                       Kind kind, const MvVectorGeometry & g,
                                       MaskSpec & spec,
                                       std::vector<uint32_t> & table) {
    const auto number = [&](const char * name, double fallback) {
        int error = 0;
        const double v = vsapi->mapGetFloat(in, name, 0, &error);
        return error ? fallback : v;
    };
    const float ml = vsh::doubleToFloatS(number("ml", 100.0));
    const float gamma = vsh::doubleToFloatS(number("gamma", 1.0));
    const double time = number("time", 100.0);
    const float scval = vsh::doubleToFloatS(number("scval", 0.0));
    if (!std::isfinite(gamma) || gamma < 0.0f) {
        return "\"gamma\" must be finite and not negative.";
    }
    if (!std::isfinite(ml) || ml <= 0.0f) {
        return "\"ml\" must be finite and greater than 0.";
    }
    if (!(time >= 0.0 && time <= 100.0)) {
        return "\"time\" must be a percentage from 0 to 100.";
    }
    const int peak = g.floats ? 1 : mv_peak(g.bits);
    const float code = scval + 0.5f; // its fraction is cut off
    if (!g.floats && !(code > -1.0f && code < static_cast<float>(peak + 1))) {
        return "\"scval\" must be between 0 and " + std::to_string(peak) + ".";
    }

    spec.bits = g.floats ? 0 : g.bits;
    spec.scval =
        g.floats ? std::bit_cast<uint32_t>(scval) : static_cast<uint32_t>(code);
    const int step_x = g.blk_x - g.overlap_x;
    const int step_y = g.blk_y - g.overlap_y;
    // A SAD belongs to the block the motion has reached by then, seen from its end.
    const int time256 = static_cast<int>(time * 256 / 100);
    const int part = (kind == kSad ? 256 - time256 : time256) * 16;
    spec.time_x = part / (step_x * g.pel);
    spec.time_y = part / (step_y * g.pel);
    spec.sad_shift = g.bits - 8;
    const float norm = 1.0f / ml;
    spec.gamma = gamma;
    if (kind == kLength) {
        spec.norm_x = norm * norm;
    } else if (kind == kSad) {
        spec.norm_x = 4.0f * norm / static_cast<float>(g.blk_x * g.blk_y);
    } else {
        spec.norm_x = 80.0f * norm / static_cast<float>(step_x * g.pel);
        spec.norm_y = 80.0f * norm / static_cast<float>(step_y * g.pel);
    }
    if (!g.floats) {
        table.clear();
        add_codes(table, kind, spec.norm_x, gamma, g.pel, peak);
        if (kind == kOcclusion) {
            add_codes(table, kind, spec.norm_y, gamma, g.pel, peak);
        }
    } else if (kind == kLength) {
        spec.norm_x /= static_cast<float>(g.pel * g.pel);
        spec.gamma /= 2;
    }
    return {};
}

static void VS_CC MaskCreate(const VSMap * in, VSMap * out, void * userData,
                             VSCore * core, const VSAPI * vsapi) {

    auto d { std::make_shared<MaskData>() };
    d->kind = *static_cast<const Kind *>(userData);
    const char * name = kNames[d->kind];
    d->vsapi = vsapi;
    d->vectors = vsapi->mapGetNode(in, "vectors", 0, nullptr);
    auto scene { std::make_unique<SceneData>() };
    int error = 0;
    scene->node = vsapi->mapGetNode(in, "clip", 0, &error);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error(name, -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, (name + ": "s + error_message).c_str());
        vsapi->freeNode(scene->node);
        vsapi->freeNode(scene->counts);
    };

    const VSVideoInfo * vectors_vi = vsapi->getVideoInfo(d->vectors);
    if (!vsh::isConstantVideoFormat(vectors_vi)) {
        return set_error("\"vectors\" must have a constant format and size.");
    }
    if (scene->node &&
        vectors_vi->numFrames < vsapi->getVideoInfo(scene->node)->numFrames) {
        return set_error("\"vectors\" must have at least as many frames as the "
                         "clip.");
    }
    constexpr const char * makers = "Analyse, AnalyseMany, or Recalculate";
    if (auto e =
            mv_read_geometry(d->vectors, "vectors", makers, d->first, vsapi);
        !e.empty()) {
        return set_error(e);
    }
    const MvVectorGeometry & g = d->first.geometry;
    if (!mv_vectors_fit(*vectors_vi, g)) {
        return set_error("\"vectors\" is not a clip that vsfeel's "s + makers +
                         " made.");
    }

    // Every direction makes a clip of its own; for scene changes the nearest frames count.
    std::vector<std::vector<int>> clips;
    if (d->kind == kCount) {
        clips.emplace_back();
        for (const bool later : { false, true }) {
            int nearest = -1;
            for (int i = 0; i < g.directions; ++i) {
                const int delta = d->first.direction[i].delta;
                if (delta != 0 && (delta > 0) == later &&
                    (nearest < 0 ||
                     std::abs(delta) <
                         std::abs(d->first.direction[nearest].delta))) {
                    nearest = i;
                }
            }
            if (nearest >= 0) {
                clips[0].push_back(nearest);
                scene->props.push_back(later ? "_SceneChangeNext"
                                             : "_SceneChangePrev");
            }
        }
    } else {
        for (int i = 0; i < g.directions; ++i) {
            clips.push_back({ i });
        }
    }

    MvSceneLimits limits;
    if (auto e = mv_scene_limits(in, g, vsapi, limits); !e.empty()) {
        return set_error(e);
    }
    scene->limit = limits.blocks;
    MaskSpec spec {
        .nbx = g.nbx,
        .nby = g.nby,
        .kind = d->kind,
        .scd_sad = limits.sad,
        .scd_blocks = limits.blocks,
        .width = g.width,
        .height = g.height,
        .step_x = g.blk_x - g.overlap_x,
        .step_y = g.blk_y - g.overlap_y,
        .centre_x = g.blk_x / 2,
        .centre_y = g.blk_y / 2,
    };
    spec.half_x = 0.5f / static_cast<float>(spec.step_x);
    spec.half_y = 0.5f / static_cast<float>(spec.step_y);
    std::vector<uint32_t> table { 0 };
    d->vi = *vectors_vi;
    if (d->kind == kCount) {
        d->vi.width = 2;
        d->vi.height = 1;
    } else {
        if (auto e = read_mask_arguments(in, vsapi, d->kind, g, spec, table);
            !e.empty()) {
            return set_error(e);
        }
        d->vi.width = g.width;
        d->vi.height = g.height;
        vsapi->queryVideoFormat(&d->vi.format, cfGray,
                                g.floats ? stFloat : stInteger,
                                g.floats ? g.floats : g.bits, 0, 0, core);
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    if (!d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) {
        return set_error("this device has no subgroup arithmetic.");
    }
    int records[3] {};
    int stride[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, vectors_vi->format,
                                      vectors_vi->width, 8, records);
        !e.empty()) {
        return set_error(e);
    }
    if (auto e = vsfeel_probe_strides(vsapi, core, d->vi.format, d->vi.width,
                                      d->vi.format.bytesPerSample, stride);
        !e.empty()) {
        return set_error(e);
    }
    spec.records = records[0];
    spec.stride = stride[0];

    {
        const auto result = gpu_push_set_layout(*d->gpu, 4);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(MaskPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }
    std::array<VkSpecializationMapEntry, sizeof(spec) / 4> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    const auto add = [&](const uint32_t * code, size_t size,
                         VkPipeline & pipeline) {
        d->pipelines.add(pipeline, code, size, d->pipeline_layout,
                         entries.data(), &spec,
                         static_cast<uint32_t>(entries.size()), sizeof(spec),
                         name, 0, GpuWorkgroup { .x = 8, .y = 8 });
    };
    add(mask_blocks_spv, mask_blocks_spv_size, d->blocks);
    if (d->kind != kCount) {
        if (g.floats == 32) {
            add(mask_f32_spv, mask_f32_spv_size, d->resize);
        } else if (g.floats) {
            add(mask_f16_spv, mask_f16_spv_size, d->resize);
        } else if (g.bits == 8) {
            add(mask_u8_spv, mask_u8_spv_size, d->resize);
        } else {
            add(mask_u16_spv, mask_u16_spv_size, d->resize);
        }
    }
    if (auto e = d->pipelines.compile(*d->gpu); !e.empty()) {
        return set_error(e);
    }
    {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }
    if (auto e = vsfeel_upload_table(*d->gpu, core, d->pool, table.data(),
                                     table.size() * 4, d->table);
        !e.empty()) {
        return set_error("tables: " + e);
    }

    const VSFilterDependency deps[1] = { { d->vectors, rpStrictSpatial } };
    std::vector<VSNode *> nodes;
    for (std::vector<int> & dirs : clips) {
        auto * clip = new MaskClip { d, std::move(dirs) };
        nodes.push_back(vsapi->createVideoFilterEx2(
            name, &d->vi, MaskGetFrame, MaskFree, fmParallel, ffGPUOutput, deps,
            1, clip, core));
        if (nodes.back() == nullptr) {
            // The core returns nullptr without running the free callback when the
            // node constructor throws, so release the instance through it here.
            MaskFree(clip, core, vsapi);
            nodes.pop_back();
            for (VSNode * node : nodes) {
                vsapi->freeNode(node);
            }
            return set_error("filter creation failed");
        }
    }
    if (d->kind != kCount) {
        for (VSNode * node : nodes) {
            vsapi->mapConsumeNode(out, "clip", node, maAppend);
        }
        return;
    }

    VSMap * args = vsapi->createMap();
    vsapi->mapConsumeNode(args, "clip", nodes[0], maReplace);
    VSMap * counts = vsapi->invoke(
        vsapi->getPluginByID(VSH_STD_PLUGIN_ID, core), "GPUDownload", args);
    vsapi->freeMap(args);
    const char * failed = vsapi->mapGetError(counts);
    const std::string message = failed ? failed : "";
    if (!failed) {
        scene->counts = vsapi->mapGetNode(counts, "clip", 0, nullptr);
    }
    vsapi->freeMap(counts);
    if (failed) {
        return set_error(message);
    }
    SceneData * data = scene.release();
    const VSFilterDependency both[2] = { { data->node, rpStrictSpatial },
                                         { data->counts, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        name, vsapi->getVideoInfo(data->node), SceneGetFrame, SceneFree,
        fmParallel,
        vsapi->getNodeResidency(data->node) == nrGPU ? ffGPUOutput : 0, both, 2,
        data, core);
    if (result == nullptr) {
        SceneFree(data, core, vsapi);
        vsapi->mapSetError(out, (name + ": filter creation failed"s).c_str());
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_motion_masks(const VSPLUGINAPI * vspapi,
                                  VSPlugin * plugin) {
    static Kind kinds[] { kLength, kSad, kOcclusion, kCount };
    for (const Kind kind : { kLength, kSad, kOcclusion }) {
        vspapi->registerFunction(kNames[kind],
                                 "vectors:vnode:gpu;"
                                 "ml:float:opt;"
                                 "gamma:float:opt;"
                                 "time:float:opt;"
                                 "scval:float:opt;"
                                 "thscd1:int:opt;"
                                 "thscd2:float:opt;",
                                 "clip:vnode[]:gpu;", MaskCreate, &kinds[kind],
                                 plugin);
    }
    vspapi->registerFunction(kNames[kCount],
                             "clip:vnode:all;"
                             "vectors:vnode:gpu;"
                             "thscd1:int:opt;"
                             "thscd2:float:opt;",
                             "clip:vnode:all;", MaskCreate, &kinds[kCount],
                             plugin);
}
