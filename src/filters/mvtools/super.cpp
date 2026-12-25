// SPDX-License-Identifier: GPL-3.0-or-later
//
// Ported from MVUtensils (https://github.com/myrsloik/mvutensils, version 2 of
// the GPL or later) by Fredrik Mellbin, which continues MVTools by Manao,
// A.G. Balakhnin (Fizick), dubhater and others.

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

#include "mv_layout.h"
#include "spirv_binaries.h"
#include "vsfeel.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// The planes a motion search reads, in one frame laid out by mv_layout.h: the
// padded picture, its three half-pel planes and the coarser levels. degrain.comp
// has the two kernels.

struct SuperSpec {
    int32_t width, height, stride;                       // of the clip's plane
    int32_t offset, pitch, rows, padded_w, pad_x, pad_y; // MvPlane of level 0
    int32_t parts;
    int32_t peak;
    VkBool32 half_pel_planes;
    int32_t rfilter;
    int32_t sharp;
};

struct SuperPush {
    uint32_t from[4]; // addresses of the clip's planes
    int32_t src_at, src_pitch, dst_at, dst_pitch;
    int32_t w, h, pad_x, pad_y;
};

struct SuperStep {
    VkPipeline pipeline {};
    int first {}; // plane of the clip, for level 0
    SuperPush push {};
    uint32_t grid_x {}, grid_y {};
};

struct SuperData {
    VSNode * node {};
    const VSVideoInfo * vi {};
    VSVideoInfo out_vi {};
    MvSuperGeometry geometry;

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    GpuPipelines pipelines;
    // By level; the steps of one level do not depend on each other.
    std::vector<std::vector<SuperStep>> levels;
    VSGPUExecPool * pool {};

    ~SuperData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines and layouts below are safe to destroy afterwards.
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
    }
};

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static VkDeviceAddress plane_address(const GPUDevice & gpu, VkBuffer buffer) {
    VkBufferDeviceAddressInfo info {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return gpu.vk->vkGetBufferDeviceAddress(gpu.device, &info);
}

static const VSFrame * VS_CC SuperGetFrame(int n, int activationReason,
                                           void * instanceData,
                                           [[maybe_unused]] void ** frameData,
                                           VSFrameContext * frameCtx,
                                           VSCore * core, const VSAPI * vsapi) {

    const SuperData * d = static_cast<const SuperData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "Super",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }
    VSFrame * dst = d->gpu->api->newGPUVideoFrame(
        &d->out_vi.format, d->out_vi.width, d->out_vi.height, src, core);

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    char errbuf[512] {};
    VSGPUExecContext * ctx = nullptr;
    const auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error("Super", n, message, d->gpu.get());
        vsapi->setFilterError(("Super: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    mv_export(dst, d->geometry, vsapi);
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    VSVulkanPlaneInfo dp {};
    std::array<VkDeviceAddress, 3> from {};
    bool resident = !d->gpu->api->getGPUPlane(dst, 0, &dp);
    for (int p = 0; p < d->vi->format.numPlanes; ++p) {
        VSVulkanPlaneInfo sp {};
        resident = resident && !d->gpu->api->getGPUPlane(src, p, &sp);
        if (resident) {
            from[p] = plane_address(*d->gpu, sp.buffer);
        }
    }
    if (!resident) {
        return fail("a frame is not GPU resident");
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, &dp.buffer, 1);
    for (size_t level = 0; level < d->levels.size(); ++level) {
        if (level > 0) {
            gpu_barrier(*d->gpu, cmd);
        }
        for (const SuperStep & step : d->levels[level]) {
            SuperPush push = step.push;
            if (level == 0) {
                for (int i = 0; i < 2; ++i) {
                    const VkDeviceAddress at =
                        from[std::min(step.first + i, 2)];
                    push.from[2 * i] = static_cast<uint32_t>(at);
                    push.from[2 * i + 1] = static_cast<uint32_t>(at >> 32);
                }
            }
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          step.pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, step.grid_x, step.grid_y, 1);
        }
    }

    d->gpu->api->gpuExecReadsFrame(ctx, src);
    d->gpu->api->gpuExecWritesPlane(ctx, dst, 0);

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

static void VS_CC SuperFree(void * instanceData, [[maybe_unused]] VSCore * core,
                            const VSAPI * vsapi) {
    SuperData * d = static_cast<SuperData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

static void VS_CC SuperCreate(const VSMap * in, VSMap * out,
                              [[maybe_unused]] void * userData, VSCore * core,
                              const VSAPI * vsapi) {

    auto d { std::make_unique<SuperData>() };
    int error = 0;
    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("Super", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("Super: " + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error(
            "input must have a constant format and positive dimensions.");
    }
    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool is_float = fmt.sampleType == stFloat;
    if ((is_float ? bits != 16 && bits != 32 : bits > 16) ||
        (fmt.colorFamily != cfGray && fmt.colorFamily != cfYUV) ||
        fmt.subSamplingW > 1 || fmt.subSamplingH > 1) {
        return set_error("input must be 8 to 16-bit integer, f16 or f32 "
                         "(16/32-bit float), Gray, 4:2:0, 4:2:2, 4:4:0 or "
                         "4:4:4.");
    }

    // One value for both directions, or a horizontal and a vertical one.
    std::string wrong;
    const auto pair = [&](const char * name, int fallback) {
        std::array<int, 2> v { fallback, fallback };
        const int count = vsapi->mapNumElements(in, name);
        if (count > 2) {
            wrong = "\""s + name + "\" takes one or two values.";
        }
        for (int i = 0; i < 2 && count > 0; ++i) {
            v[i] = vsapi->mapGetIntSaturated(in, name, std::min(i, count - 1),
                                             nullptr);
        }
        return v;
    };
    const auto blk = pair("blksize", 8);
    const auto overlap = pair("overlap", 4);
    const auto pad = pair("pad", 16);
    if (!wrong.empty()) {
        return set_error(wrong);
    }
    const auto scalar = [&](const char * name, int fallback) {
        const int v = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? fallback : v;
    };
    const int pel = scalar("pel", 2);
    if (pel != 1 && pel != 2) {
        return set_error("only \"pel\" 1 and 2 are supported so far.");
    }
    const int sharp = scalar("sharp", 2);
    const int rfilter = scalar("rfilter", 1);
    if (std::min(sharp, rfilter) < 0 || std::max(sharp, rfilter) > 2) {
        return set_error("\"sharp\" and \"rfilter\" must be 0, 1 or 2.");
    }
    for (int i = 0; i < 2; ++i) {
        const int ss = i == 0 ? fmt.subSamplingW : fmt.subSamplingH;
        if (blk[i] < 4 || blk[i] > 128 || (blk[i] & (blk[i] - 1)) != 0) {
            return set_error(
                "\"blksize\" must be a power of two from 4 to 128.");
        }
        if (overlap[i] < 0 || overlap[i] > blk[i] / 2 ||
            overlap[i] % (1 << ss) != 0) {
            return set_error("\"overlap\" must be from 0 to half of "
                             "\"blksize\" and divisible by the chroma "
                             "subsampling.");
        }
        if (pad[i] <= 0 || pad[i] > 1024 || pad[i] % (1 << ss) != 0) {
            return set_error("\"pad\" must be from 1 to 1024 and divisible by "
                             "the chroma subsampling.");
        }
    }

    MvSuperGeometry & g = d->geometry;
    g = { .width = d->vi->width,
          .height = d->vi->height,
          .grid_w = mv_grown(d->vi->width, blk[0], overlap[0]),
          .grid_h = mv_grown(d->vi->height, blk[1], overlap[1]),
          .blk_x = blk[0],
          .blk_y = blk[1],
          .overlap_x = overlap[0],
          .overlap_y = overlap[1],
          .pad_x = pad[0],
          .pad_y = pad[1],
          .pel = pel,
          .levels = 1,
          .ss_w = fmt.subSamplingW,
          .ss_h = fmt.subSamplingH,
          .chroma = fmt.colorFamily != cfGray,
          .bits = is_float ? 16 : bits,
          .sharp = pel == 1 ? 2 : sharp };
    if (!scalar("onelevel", 0)) {
        g.levels = mv_max_levels(g);
    }
    const MvSuperLayout layout = mv_super_layout(g);
    d->out_vi = *d->vi;
    vsapi->queryVideoFormat(&d->out_vi.format, cfGray, fmt.sampleType,
                            is_float ? bits : 16, 0, 0, core);
    d->out_vi.width = layout.frame_w;
    d->out_vi.height = layout.frame_h;

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    int stride[3] {};
    int frame_stride[3] {};
    for (const auto & [format, width, strides] :
         { std::tuple { &fmt, d->vi->width, stride },
           { &d->out_vi.format, layout.frame_w, frame_stride } }) {
        if (auto e = vsfeel_probe_strides(vsapi, core, *format, width,
                                          format->bytesPerSample, strides);
            !e.empty()) {
            return set_error(e);
        }
    }
    if (frame_stride[0] != layout.frame_w) {
        return set_error("the core left a gap between the frame's rows.");
    }
    if (auto e = vsfeel_plane_range_error(layout.frame_w, layout.frame_h,
                                          d->out_vi.format.bytesPerSample,
                                          *d->gpu, "the super frame");
        !e.empty()) {
        return set_error(e);
    }

    {
        const auto result = gpu_push_set_layout(*d->gpu, 1);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(SuperPush));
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
    constexpr GpuWorkgroup block { .x = 8, .y = 8 };
    // Per sample type: the half-pel planes of luma and chroma, a coarser level.
    const std::array<std::array<Kernel, 3>, 4> kernels {
        std::array<Kernel, 3> {
            { { super_u16_luma_spv, super_u16_luma_spv_size, block },
              { super_u16_chroma_spv, super_u16_chroma_spv_size, block },
              { super_u16_level_spv, super_u16_level_spv_size, block } } },
        std::array<Kernel, 3> {
            { { super_f16_luma_spv, super_f16_luma_spv_size, block },
              { super_f16_chroma_spv, super_f16_chroma_spv_size, block },
              { super_f16_level_spv, super_f16_level_spv_size, block } } },
        std::array<Kernel, 3> {
            { { super_f32_luma_spv, super_f32_luma_spv_size, block },
              { super_f32_chroma_spv, super_f32_chroma_spv_size, block },
              { super_f32_level_spv, super_f32_level_spv_size, block } } },
        std::array<Kernel, 3> {
            { { super_u8_luma_spv, super_u8_luma_spv_size, block },
              { super_u8_chroma_spv, super_u8_chroma_spv_size, block },
              { super_u16_level_spv, super_u16_level_spv_size, block } } }
    };
    const auto & io_kernels = kernels[is_float ? bits / 16 : bits == 8 ? 3 : 0];
    std::array<VkSpecializationMapEntry, sizeof(SuperSpec) / 4> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    const auto add = [&](VkPipeline & pipeline, const Kernel & kernel,
                         const SuperSpec & spec) {
        d->pipelines.add(pipeline, kernel.code, kernel.size, d->pipeline_layout,
                         entries.data(), &spec,
                         static_cast<uint32_t>(entries.size()), sizeof(spec),
                         "super", 0, kernel.workgroup);
    };
    const auto groups = [](int samples, int per_lane) {
        return static_cast<uint32_t>((samples + 8 * per_lane - 1) /
                                     (8 * per_lane));
    };

    d->levels.resize(g.levels);
    for (int c = 0; c <= g.chroma; ++c) {
        const int parts = c + 1; // U and V lie side by side
        for (int l = 0; l < g.levels; ++l) {
            const MvPlane & p =
                c ? layout.level[l].chroma : layout.level[l].luma;
            const int padded_w = p.w + 2 * p.pad_x;
            // Room for both, as the pipelines' places must not move.
            d->levels[l].reserve(2);
            SuperStep & step = d->levels[l].emplace_back();
            step.first = c;
            if (l == 0) {
                add(step.pipeline, io_kernels[c],
                    { .width = d->vi->width >> (c ? g.ss_w : 0),
                      .height = d->vi->height >> (c ? g.ss_h : 0),
                      .stride = stride[c],
                      .offset = static_cast<int32_t>(p.offset),
                      .pitch = p.pitch,
                      .rows = p.rows,
                      .padded_w = padded_w,
                      .pad_x = p.pad_x,
                      .pad_y = p.pad_y,
                      .parts = parts,
                      .peak = mv_peak(g.bits),
                      .half_pel_planes = pel == 2,
                      .sharp = g.sharp });
                step.grid_x = groups(padded_w, 4 / parts);
                step.grid_y = groups(p.rows, 4);
            } else {
                add(step.pipeline, io_kernels[2],
                    { .parts = parts, .rfilter = rfilter });
                const MvPlane & q =
                    c ? layout.level[l - 1].chroma : layout.level[l - 1].luma;
                // To the first sample inside the padding.
                step.push = { .src_at = static_cast<int32_t>(q.offset) +
                                        q.pad_y * q.pitch + q.pad_x * parts,
                              .src_pitch = q.pitch,
                              .dst_at = static_cast<int32_t>(p.offset),
                              .dst_pitch = p.pitch,
                              .w = p.w,
                              .h = p.h,
                              .pad_x = p.pad_x,
                              .pad_y = p.pad_y };
                step.grid_x = groups(padded_w, 1);
                step.grid_y = groups(p.rows, 1);
            }
            const auto & most = d->gpu->limits.maxComputeWorkGroupCount;
            if (step.grid_x > most[0] || step.grid_y > most[1]) {
                return set_error("the frame is too large for this device.");
            }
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

    SuperData * data = d.release();
    const VSFilterDependency deps[1] = { { data->node, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        "Super", &data->out_vi, SuperGetFrame, SuperFree, fmParallel,
        ffGPUOutput, deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("Super", -1, "filter creation failed",
                           data->gpu.get());
        SuperFree(data, core, vsapi);
        vsapi->mapSetError(out, "Super: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_super(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Super",
                             "clip:vnode:gpu;"
                             "blksize:int[];"
                             "overlap:int[];"
                             "pad:int[]:opt;"
                             "pel:int:opt;"
                             "sharp:int:opt;"
                             "rfilter:int:opt;"
                             "onelevel:int:opt;",
                             "clip:vnode:gpu;", SuperCreate, nullptr, plugin);
}
