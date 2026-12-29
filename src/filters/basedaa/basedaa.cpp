#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "frame_batches.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// vsaa.based_aa with NNEDI3 as the supersampler, in one submission after NNEDI3's
// two. basedaa.comp describes the passes.

constexpr uint32_t kBuffers = 9;
constexpr int kReach = 20; // EEDI3's mdis, in the kernels as well
constexpr int kNrad = 2;
constexpr int kVcheck = 2;
// EEDI3's row kernel: a group is a subgroup of 32 lanes with 7 for each of 4 rows.
constexpr int kLanes = 32;
constexpr int kRows = 4;
constexpr int kTile = 16; // of the last pass, which has two columns per lane

// PC in push.glsl.
struct BasedPush {
    int32_t src_stride, dst_stride, raw_stride, mask_stride;
    int32_t big_base, turned_base, out_base, mask_base;
    int32_t search_v, search_h, found_v, found_h;
    uint32_t edge;
    int32_t near_above, near_below;
};

// PC in eedi3.comp.
struct BasedSearchPush {
    int32_t column_step, dst_base, pbt_base, dmap_base, bmask_base, sclip_base;
    int32_t found_base, field, rows;
    float alpha, beta, gamma, rw, vth0r, vth1r, vth2r, vth2;
    int32_t raw_base, rempty_base, dst_stride, src_stride, sclip_stride;
    int32_t src_first, src_step, out_base, order, comp_fuse, sclip_step,
        hp_base;
};
static_assert(sizeof(BasedSearchPush) == 116);

// The kernels, in the order in which they run. EEDI3's have a pipeline per direction.
enum BasedPass {
    kEdge,
    kSearch,
    kShift,
    kRowV,
    kRowH,
    kCheckV,
    kCheckH,
    kLast
};
constexpr int kPasses = 8;

struct BasedData {
    VSNode * node {};
    VSNode * big {}; // NNEDI3's picture, turned
    VSNode * mask {};
    VSVideoInfo vi {};
    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<VkPipeline, kPasses> passes {};
    GpuPipelines pipelines;
    int bytes {};
    bool show_mask {};
    int scale { 2 }; // 2 with the NNEDI3 upscale, 1 for supersampler=False
    uint32_t edge {};
    BasedSearchPush search {}; // the values that are the same in every pass
    std::array<VkDeviceSize, 5> scratch {}; // bytes of a frame's buffers
    FrameBatches batches;
    VSGPUExecPool * pool {};

    ~BasedData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so
        // everything below is safe to destroy afterwards.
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

static uint32_t groups(int size, int per_group) {
    return static_cast<uint32_t>((size + per_group - 1) / per_group);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

// What one frame of a batch reads and writes.
struct BasedJob {
    std::array<const VSFrame *, 3> inputs {}; // clip, NNEDI3's picture, mask
    std::array<VkBuffer, 3> planes {};
    VSFrame * dst {};
    VkBuffer out {};
    BasedPush push {};
    // `pictures` has the 2x picture upright and turned, what the horizontal pass
    // changed, and the mask unless it was given. EEDI3's tables hold its steps, the
    // values and the directions.
    GpuBuffer pictures {}, words {}, steps {}, values {}, dirs {};
};

// The sizes of a frame's scratch, in elements of its buffers.
struct BasedSizes {
    int32_t big, words_v, words_h, steps_v, steps_h;

    explicit BasedSizes(const VSVideoInfo & vi, int scale) {
        const int32_t w = scale * vi.width, h = scale * vi.height;
        const int32_t row = (w + 31) / 32, column = (h + 31) / 32;
        big = w * h;
        words_v = h * row;
        words_h = w * column;
        // a field's: a word per 8 columns and pair of directions
        steps_v = 4 * row * (kReach + 1) * (h / 2);
        steps_h = 4 * column * (kReach + 1) * (w / 2);
    }

    std::array<VkDeviceSize, 5> bytes(int element, int value,
                                      VkDeviceSize mask) const {
        const VkDeviceSize pixels = big;
        return { (3 * pixels + mask) * element,
                 VkDeviceSize { 8 } * (words_v + words_h),
                 VkDeviceSize { 8 } * std::max(steps_v, steps_h),
                 pixels * value, pixels };
    }
};

static const VSFrame * VS_CC BasedGetFrame(int n, int activationReason,
                                           void * instanceData,
                                           void ** frameData,
                                           VSFrameContext * frameCtx,
                                           VSCore * core, const VSAPI * vsapi) {

    BasedData * d = static_cast<BasedData *>(instanceData);
    const std::array<VSNode *, 3> nodes { d->node, d->big, d->mask };
    // Kept in frameData, four pointers the core gives each request.
    std::array<int, 2> range { n, n };
    auto & [first, last] = range;

    if (activationReason == arInitial) {
        int ahead = n;
        if (VSFrame * hit = d->batches.plan(n, first, last, ahead, vsapi)) {
            return hit;
        }
        std::memcpy(static_cast<void *>(frameData), &range, sizeof(range));
        for (int k = first; k <= ahead; ++k) {
            for (VSNode * node : nodes) {
                if (node) {
                    vsapi->requestFrameFilter(k, node, frameCtx);
                }
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        d->batches.forget_run(n);
        return nullptr;
    }
    std::memcpy(&range, static_cast<void *>(frameData), sizeof(range));
    if (VSFrame * hit = d->batches.take_or_claim(n, first, last)) {
        return hit;
    }

    std::vector<BasedJob> jobs(last - first + 1);
    VSGPUExecContext * ctx = nullptr;
    char errbuf[512] {};
    const auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        for (const BasedJob & job : jobs) {
            for (const VSFrame * frame : job.inputs) {
                vsapi->freeFrame(frame);
            }
            vsapi->freeFrame(job.dst);
        }
        d->batches.release_claim(first, last);
        vsfeel_trace_error("BasedAA", n, message, d->gpu.get());
        vsapi->setFilterError(("BasedAA: " + message).c_str(), frameCtx);
        return nullptr;
    };

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    const int w = d->vi.width, h = d->vi.height;
    const int scale_w = d->scale * w, scale_h = d->scale * h;
    const BasedSizes sizes(d->vi, d->scale);
    for (int k = first; k <= last; ++k) {
        BasedJob & job = jobs[k - first];
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (!nodes[i]) {
                continue;
            }
            job.inputs[i] = vsapi->getFrameFilter(k, nodes[i], frameCtx);
            if (!job.inputs[i]) {
                return fail("a source frame could not be fetched");
            }
        }
        const VSFrame * src = job.inputs[0];
        // The chroma planes come from the source frame.
        constexpr int plane_ids[3] { 0, 1, 2 };
        const VSFrame * frames[3] { nullptr, src, src };
        job.dst =
            d->vi.format.numPlanes > 1
                ? vsapi->newVideoFrame2(&d->vi.format, w, h, frames, plane_ids,
                                        src, core)
                : d->gpu->api->newGPUVideoFrame(&d->vi.format, w, h, src, core);
        if (!job.dst) {
            return fail("failed to allocate the output frame");
        }

        int error = 0;
        const auto property = [&](const VSFrame * frame, const char * name) {
            const int64_t value = vsapi->mapGetInt(
                vsapi->getFramePropertiesRO(frame), name, 0, &error);
            return error ? -1 : value;
        };
        const VSFrame * mask_from = job.inputs[2] ? job.inputs[2] : src;
        if (property(src, "_FieldBased") > 0 ||
            property(mask_from, "_FieldBased") > 0) {
            return fail("interlaced frames are not supported, separate the "
                        "fields first.");
        }
        // zimg enlarges a separated field with an eighth of a pixel of offset.
        // Only the mask has that: NNEDI3 takes the property off its picture.
        const int64_t parity = property(mask_from, "_Field");

        const auto plane = [&](const VSFrame * frame, VkBuffer & buffer,
                               int32_t & stride) {
            VSVulkanPlaneInfo info {};
            if (d->gpu->api->getGPUPlane(frame, 0, &info)) {
                return false;
            }
            buffer = info.buffer;
            stride =
                static_cast<int32_t>(vsapi->getStride(frame, 0) / d->bytes);
            return true;
        };
        BasedPush & push = job.push;
        if (!plane(src, job.planes[0], push.src_stride) ||
            !plane(job.dst, job.out, push.dst_stride) ||
            (d->big && !plane(job.inputs[1], job.planes[1], push.raw_stride)) ||
            (d->mask &&
             !plane(job.inputs[2], job.planes[2], push.mask_stride))) {
            return fail("a frame is not GPU resident");
        }
        if (!d->big) {
            push.raw_stride = push.src_stride;
        }
        push.turned_base = sizes.big;
        push.out_base = 2 * sizes.big;
        if (!d->mask) {
            push.mask_base = d->show_mask ? 0 : 3 * sizes.big;
            push.mask_stride = d->show_mask ? push.dst_stride : w;
        }
        push.search_h = sizes.words_v;
        push.found_v = push.search_h + sizes.words_h;
        push.found_h = push.found_v + sizes.words_v;
        push.edge = d->edge;
        push.near_above = parity == 0 ? 10 : parity == 1 ? 14 : 12;
        push.near_below = parity == 0 ? 14 : parity == 1 ? 10 : 12;
        if (d->show_mask) {
            // As the reference's: its mask is full range, but in half floats it
            // keeps the source's property.
            if (d->vi.format.sampleType == stInteger || d->bytes == 4) {
                vsapi->mapSetInt(vsapi->getFramePropertiesRW(job.dst), "_Range",
                                 VSC_RANGE_FULL, maReplace);
            }
            continue;
        }
        const std::array<GpuBuffer *, 5> buffers { &job.pictures, &job.words,
                                                   &job.steps, &job.values,
                                                   &job.dirs };
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, d->scratch[i],
                                          *buffers[i]);
                !e.empty()) {
                return fail("scratch buffer: " + e);
            }
        }
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    const auto run = [&](int pass, const std::array<VkBuffer, kBuffers> & bound,
                         const auto & push, uint32_t x, uint32_t y) {
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, bound.data(),
                         kBuffers);
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      d->passes[pass]);
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                           sizeof(push));
        d->gpu->vk->vkCmdDispatch(cmd, x, y, 1);
    };
    const auto own = [&](const BasedJob & job, VkBuffer from, VkBuffer to) {
        const VkBuffer mask = d->mask ? job.planes[2] : job.pictures.buffer;
        std::array<VkBuffer, kBuffers> bound {};
        bound.fill(from);
        bound[1] = to;
        if (!d->show_mask) {
            bound[2] = job.words.buffer;
            bound[3] = job.words.buffer;
            bound[4] = mask;
        }
        return bound;
    };
    // EEDI3's row kernel or its check, for both fields next to each other. The one
    // that is 1 comes first in the reference's average of the two.
    const auto fields = [&](const BasedJob & job, int pass, bool turned,
                            uint32_t per_group) {
        const BasedPush & base = job.push;
        const int width = turned ? scale_h : scale_w;
        const int rows = (turned ? scale_w : scale_h) / 2;
        const std::array<VkBuffer, kBuffers> bound {
            job.pictures.buffer, job.values.buffer,   job.steps.buffer,
            job.dirs.buffer,     job.words.buffer,    job.pictures.buffer,
            job.words.buffer,    job.pictures.buffer, job.words.buffer
        };
        for (int second = 0; second < 2; ++second) {
            const int field = 1 - second;
            const int word = field * rows * ((width + 31) / 32);
            BasedSearchPush p = d->search;
            p.field = field;
            p.order = 1 + second;
            p.rows = rows;
            p.src_first = 1 - field;
            p.src_step = 2;
            p.dst_base = field * rows * width;
            p.dmap_base = field * rows * width;
            p.pbt_base = field * (turned ? sizes.steps_h : sizes.steps_v);
            p.bmask_base = (turned ? base.search_h : base.search_v) + word;
            p.found_base = (turned ? base.found_h : base.found_v) + word;
            p.raw_base = turned ? base.turned_base : base.big_base;
            p.src_stride = width;
            p.sclip_base = base.big_base;
            p.sclip_stride = turned ? 1 : width;
            p.sclip_step = turned ? scale_w : 1;
            p.out_base = turned ? base.out_base : base.turned_base;
            p.dst_stride = turned ? width : 1;
            p.column_step = turned ? 1 : scale_h;
            run(pass, bound, p, 1, (rows + per_group - 1) / per_group);
        }
    };

    // Every pass for all frames, then a barrier: that is what lets them overlap.
    if (!d->mask) {
        for (const BasedJob & job : jobs) {
            const VkBuffer to = d->show_mask ? job.out : job.pictures.buffer;
            run(kEdge, own(job, job.planes[0], to), job.push, groups(w, 28),
                groups(h, 28));
        }
    }
    if (!d->show_mask) {
        if (!d->mask) {
            gpu_barrier(*d->gpu, cmd);
        }
        for (const BasedJob & job : jobs) {
            run(kSearch,
                own(job, d->mask ? job.planes[2] : job.pictures.buffer,
                    job.pictures.buffer),
                job.push, groups(w, 32), groups(h, 32));
        }
        gpu_barrier(*d->gpu, cmd);
        for (const BasedJob & job : jobs) {
            run(kShift,
                own(job, d->big ? job.planes[1] : job.planes[0],
                    job.pictures.buffer),
                job.push, groups(scale_w, 32), groups(scale_h, 32));
        }
        gpu_barrier(*d->gpu, cmd, true);
        for (const bool turned : { false, true }) {
            for (const BasedJob & job : jobs) {
                fields(job, turned ? kRowH : kRowV, turned, kRows);
            }
            gpu_barrier(*d->gpu, cmd);
            for (const BasedJob & job : jobs) {
                fields(job, turned ? kCheckH : kCheckV, turned, 1);
            }
            gpu_barrier(*d->gpu, cmd, true);
        }
        for (const BasedJob & job : jobs) {
            auto bound = own(job, job.planes[0], job.out);
            bound[2] = job.pictures.buffer;
            run(kLast, bound, job.push, groups(w, 2 * kTile), groups(h, kTile));
        }
    }

    std::vector<std::pair<int, VSFrame *>> produced;
    for (BasedJob & job : jobs) {
        for (const VSFrame * frame : job.inputs) {
            if (frame) {
                d->gpu->api->gpuExecReadsFrame(ctx, frame);
            }
        }
        d->gpu->api->gpuExecWritesPlane(ctx, job.dst, 0);
    }
    vsfeel_trace_mark("submit");
    uint64_t signaled = 0;
    const int submit_error =
        d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf));
    ctx = nullptr; // consumed either way
    if (submit_error) {
        return fail("submit failed: "s + errbuf);
    }
    for (BasedJob & job : jobs) {
        for (const VSFrame * frame : job.inputs) {
            vsapi->freeFrame(frame);
        }
        produced.emplace_back(first + static_cast<int>(produced.size()),
                              job.dst);
    }
    // The batch holds frame `n`, and publishing takes it under the same lock.
    return d->batches.publish(n, first, last, produced, vsapi);
}

static void VS_CC BasedFree(void * instanceData, [[maybe_unused]] VSCore * core,
                            const VSAPI * vsapi) {

    BasedData * d = static_cast<BasedData *>(instanceData);
    for (VSNode * node : { d->node, d->big, d->mask }) {
        vsapi->freeNode(node);
    }
    d->batches.free_frames(vsapi);
    delete d;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

struct BasedKernel {
    const uint32_t * code {};
    size_t size {};
    GpuWorkgroup workgroup {};
};

// Specialization constants: every id with its value.
struct BasedSpec {
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> values;

    BasedSpec & add(uint32_t id, int32_t value) {
        entries.push_back({ id, static_cast<uint32_t>(4 * values.size()), 4 });
        values.push_back(static_cast<uint32_t>(value));
        return *this;
    }
    BasedSpec & add(uint32_t id, float value) {
        return add(id, std::bit_cast<int32_t>(value));
    }
};

static void VS_CC BasedCreate(const VSMap * in, VSMap * out,
                              [[maybe_unused]] void * userData, VSCore * core,
                              const VSAPI * vsapi) {

    auto d { std::make_unique<BasedData>() };
    int error = 0;
    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->mask = vsapi->mapGetNode(in, "mask", 0, &error);
    d->vi = *vsapi->getVideoInfo(d->node);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("BasedAA", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("BasedAA: " + error_message).c_str());
        for (VSNode * node : { d->node, d->big, d->mask }) {
            vsapi->freeNode(node);
        }
    };

    if (!vsh::isConstantVideoFormat(&d->vi)) {
        return set_error(
            "input must have a constant format and positive dimensions.");
    }
    const VSVideoFormat fmt = d->vi.format;
    const int bits = fmt.bitsPerSample;
    const bool whole = fmt.sampleType == stInteger;
    if (!(bits == 16 || (!whole && bits == 32)) ||
        (fmt.colorFamily != cfGray && fmt.colorFamily != cfYUV)) {
        return set_error("input bitdepth must be u16 (16-bit integer), f16 or "
                         "f32 (16/32-bit float), Gray/YUV.");
    }
    d->bytes = bits / 8;
    const int w = d->vi.width, h = d->vi.height;

    VSVideoFormat gray {};
    vsapi->queryVideoFormat(&gray, cfGray, fmt.sampleType, bits, 0, 0, core);
    if (d->mask) {
        const VSVideoInfo * vi = vsapi->getVideoInfo(d->mask);
        if (vi->width != w || vi->height != h ||
            vi->numFrames != d->vi.numFrames ||
            !(vsh::isSameVideoFormat(&vi->format, &fmt) ||
              vsh::isSameVideoFormat(&vi->format, &gray))) {
            return set_error("\"mask\" must have the bit depth, dimensions and "
                             "length of \"clip\".");
        }
    }

    const auto get_int = [&](const char * name, int fallback) {
        const int value = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? fallback : value;
    };
    const auto get_float = [&](const char * name, double fallback) {
        const double value = vsapi->mapGetFloat(in, name, 0, &error);
        return error ? fallback : value;
    };
    const int mask_thr = get_int("mask_thr", 60);
    if (mask_thr < 0 || mask_thr > 255) {
        return set_error("\"mask_thr\" must be 0 to 255.");
    }
    // The least square of a gradient that is not below the threshold once its length
    // is rounded to the format.
    if (whole) {
        // (257 t - 0.5)^2 lies between two whole numbers.
        const uint64_t code = static_cast<uint64_t>(mask_thr) * 257;
        d->edge = static_cast<uint32_t>(code == 0 ? 0 : code * code - code + 1);
    } else if (mask_thr > 0) {
        float limit = static_cast<float>(mask_thr / 255.0);
        if (bits == 16) {
            // A length rounds to the first half float that counts from halfway
            // between it and the one below, and halfway itself goes to the even one.
            const float step = std::exp2(std::floor(std::log2(limit)) - 10.0f);
            const float first = std::ceil(limit / step) * step;
            const float gap =
                std::exp2(std::ceil(std::log2(first)) - 1.0f - 10.0f);
            limit = first - 0.5f * gap;
            if (std::fmod(first / gap, 2.0f) != 0.0f) {
                limit = std::nextafter(limit, 1.0f);
            }
        }
        d->edge = std::bit_cast<uint32_t>(vsfeel_least_square(limit, false));
    }
    d->show_mask = get_int("show_mask", 0) != 0 && !d->mask;
    const int postfilter = get_int("postfilter", 1) != 0;
    d->scale = get_int("supersampler", 1) != 0 ? 2 : 1;
    if (!d->show_mask && d->scale == 1 && ((w & 1) || (h & 1))) {
        return set_error("\"clip\" width and height must be even when "
                         "\"supersampler\" is false.");
    }

    const double alpha = get_float("alpha", 0.125);
    const double beta = get_float("beta", 0.25);
    const double gamma = get_float("gamma", 40.0);
    std::array<double, 3> vthresh { 12.0, 24.0, 4.0 };
    const int given = vsapi->mapNumElements(in, "vthresh");
    if (given > 3) {
        return set_error("\"vthresh\" takes up to three values.");
    }
    for (int i = 0; i < given; ++i) {
        vthresh[i] = vsapi->mapGetFloat(in, "vthresh", i, nullptr);
    }
    if (!(alpha >= 0.0 && beta >= 0.0 && alpha + beta <= 1.0)) {
        return set_error("\"alpha\" and \"beta\" must not be negative, nor "
                         "above 1 together.");
    }
    if (!(gamma >= 0.0 && std::isfinite(gamma))) {
        return set_error("\"gamma\" must be finite and not negative.");
    }
    if (!std::ranges::all_of(
            vthresh, [](double v) { return v > 0.0 && std::isfinite(v); })) {
        return set_error("\"vthresh\" must be finite and above 0.");
    }
    {
        // As EEDI3 scales them.
        const float a = static_cast<float>(alpha);
        const float b = static_cast<float>(beta);
        const float scale = whole ? 256.0f : 1.0f / 255.0f;
        const auto scaled = [&](double v) {
            return whole ? static_cast<float>(v) * scale
                         : static_cast<float>(v) / 255.0f;
        };
        d->search.rw = 1.0f - a - b;
        d->search.alpha = a / 3.0f;
        d->search.beta = scaled(b);
        d->search.gamma = std::min(scaled(gamma), 1e37f);
        d->search.vth0r = 1.0f / scaled(vthresh[0]);
        d->search.vth1r = 1.0f / scaled(vthresh[1]);
        d->search.vth2 = static_cast<float>(vthresh[2]);
        d->search.vth2r = 1.0f / d->search.vth2;
    }

    // NNEDI3 doubles the height, then the width of the turned picture.
    if (!d->show_mask && d->scale == 2) {
        const auto call = [&](const char * plugin, const char * function,
                              const std::function<void(VSMap *)> & fill) {
            VSMap * args = vsapi->createMap();
            vsapi->mapSetNode(args,
                              function == "ShufflePlanes"s ? "clips" : "clip",
                              d->big ? d->big : d->node, maReplace);
            fill(args);
            VSMap * ret = vsapi->invoke(vsapi->getPluginByID(plugin, core),
                                        function, args);
            vsapi->freeMap(args);
            vsapi->freeNode(d->big);
            d->big = nullptr;
            std::string message;
            if (const char * text = vsapi->mapGetError(ret)) {
                message = text;
            } else {
                d->big = vsapi->mapGetNode(ret, "clip", 0, nullptr);
            }
            vsapi->freeMap(ret);
            return message;
        };
        std::string message;
        if (fmt.numPlanes > 1) {
            message = call(VSH_STD_PLUGIN_ID, "ShufflePlanes", [&](VSMap * a) {
                vsapi->mapSetInt(a, "planes", 0, maReplace);
                vsapi->mapSetInt(a, "colorfamily", cfGray, maReplace);
            });
        }
        for (int turn = 0; turn < 2 && message.empty(); ++turn) {
            message = call("com.thefeeltrain.vsfeel", "NNEDI3", [&](VSMap * a) {
                for (const auto & [name, value] : { std::pair { "field", 1 },
                                                    { "dh", 1 },
                                                    { "nsize", 0 },
                                                    { "nns", 4 },
                                                    { "qual", 2 },
                                                    { "etype", 0 },
                                                    { "pscrn", 4 } }) {
                    vsapi->mapSetInt(a, name, value, maReplace);
                }
            });
            if (turn == 0 && message.empty()) {
                message = call(VSH_STD_PLUGIN_ID, "Transpose", [](VSMap *) {});
            }
        }
        if (!message.empty()) {
            return set_error(message);
        }
    } else if (d->show_mask) {
        d->vi.format = gray;
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    uint32_t pinned = 0; // lanes to request, 0 where the device always has 32
    {
        // What EEDI3 asks for: its row kernel uses the number of a lane in subgroups
        // of 32, which trade path costs.
        if (!d->show_mask &&
            (!d->gpu->has_subgroup_ops(
                 VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                 VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) ||
             !d->gpu->resolve_subgroup_size(kLanes, kLanes, pinned))) {
            return set_error(
                "device cannot run EEDI3's row kernel (needs 32-lane "
                "subgroups with arithmetic and shuffle-relative "
                "operations).");
        }
        // The shift has the most groups across, the check one for each line.
        const auto & limits = d->gpu->limits.maxComputeWorkGroupCount;
        const uint32_t columns = groups(d->scale * w, 32);
        const uint32_t lines = static_cast<uint32_t>(std::max(w, h));
        if (columns > limits[0] || lines > limits[1]) {
            return set_error("needs a " + std::to_string(columns) + "x" +
                             std::to_string(lines) +
                             " workgroup grid, more than this device can "
                             "dispatch (" +
                             std::to_string(limits[0]) + "x" +
                             std::to_string(limits[1]) + ").");
        }
    }
    {
        std::array<uint32_t, kBuffers> counts {};
        counts.fill(1);
        const auto result = gpu_push_set_layout(
            *d->gpu, counts.data(), static_cast<uint32_t>(counts.size()));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result = gpu_pipeline_layout(*d->gpu, d->set_layout,
                                                sizeof(BasedSearchPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // bilateral_fast.comp at sigma_spatial=2 and sigma_color=1/255: a radius of 6, every
    // sample up to a distance of 4 and every second one up to 6.
    constexpr int kRadius = 6;
    constexpr int kTileX = 2 * kRadius + 2 * kTile;
    constexpr int kTileY = 2 * kRadius + kTile;
    constexpr GpuWorkgroup edge { .x = 128,
                                  .shared_bytes = 4 * (34 * 34 + 32) };
    constexpr GpuWorkgroup shift { .x = 128,
                                   .shared_bytes = 4 * (36 * 32 + 1) };
    constexpr GpuWorkgroup search { .x = 128,
                                    .shared_bytes = 4 * (54 * 54 + 512) };
    constexpr GpuWorkgroup search1 { .x = 128,
                                     .shared_bytes = 4 * (2 * 32 * 4) };
    constexpr GpuWorkgroup shift1 { .x = 128 };
    constexpr GpuWorkgroup row { .x = kLanes, .shared_bytes = 4 * 973 };
    constexpr GpuWorkgroup vcheck { .x = kLanes };
    // Both clips in one tile. This is a specialization constant as well.
    const uint32_t floats = 2 * kTileX * kTileY;
    const GpuWorkgroup last { .x = kTile,
                              .y = kTile,
                              .shared_bytes = 4 * (floats + 1) };
    const std::array<BasedKernel, 27> kernels { {
        { basedaa_u16_edge_spv, basedaa_u16_edge_spv_size, edge },
        { basedaa_u16_shift_spv, basedaa_u16_shift_spv_size, shift },
        { basedaa_u16_search_spv, basedaa_u16_search_spv_size, search },
        { basedaa_u16_row_spv, basedaa_u16_row_spv_size, row },
        { basedaa_u16_vcheck_spv, basedaa_u16_vcheck_spv_size, vcheck },
        { basedaa_u16_last_spv, basedaa_u16_last_spv_size, last },
        { basedaa_u16_shift1_spv, basedaa_u16_shift1_spv_size, shift1 },
        { basedaa_u16_search1_spv, basedaa_u16_search1_spv_size, search1 },
        { basedaa_u16_last1_spv, basedaa_u16_last1_spv_size, last },
        { basedaa_f16_edge_spv, basedaa_f16_edge_spv_size, edge },
        { basedaa_f16_shift_spv, basedaa_f16_shift_spv_size, shift },
        { basedaa_f16_search_spv, basedaa_f16_search_spv_size, search },
        { basedaa_f16_row_spv, basedaa_f16_row_spv_size, row },
        { basedaa_f16_vcheck_spv, basedaa_f16_vcheck_spv_size, vcheck },
        { basedaa_f16_last_spv, basedaa_f16_last_spv_size, last },
        { basedaa_f16_shift1_spv, basedaa_f16_shift1_spv_size, shift1 },
        { basedaa_f16_search1_spv, basedaa_f16_search1_spv_size, search1 },
        { basedaa_f16_last1_spv, basedaa_f16_last1_spv_size, last },
        { basedaa_f32_edge_spv, basedaa_f32_edge_spv_size, edge },
        { basedaa_f32_shift_spv, basedaa_f32_shift_spv_size, shift },
        { basedaa_f32_search_spv, basedaa_f32_search_spv_size, search },
        { basedaa_f32_row_spv, basedaa_f32_row_spv_size, row },
        { basedaa_f32_vcheck_spv, basedaa_f32_vcheck_spv_size, vcheck },
        { basedaa_f32_last_spv, basedaa_f32_last_spv_size, last },
        { basedaa_f32_shift1_spv, basedaa_f32_shift1_spv_size, shift1 },
        { basedaa_f32_search1_spv, basedaa_f32_search1_spv_size, search1 },
        { basedaa_f32_last1_spv, basedaa_f32_last1_spv_size, last },
    } };
    const BasedKernel * kernel = kernels.data() + (whole        ? 0
                                                   : bits == 16 ? 9
                                                                : 18);
    const auto add = [&](int pass, int which, const BasedSpec & spec,
                         uint32_t subgroup = 0) {
        d->pipelines.add(
            d->passes[pass], kernel[which].code, kernel[which].size,
            d->pipeline_layout, spec.entries.data(), spec.values.data(),
            static_cast<uint32_t>(spec.entries.size()), 4 * spec.values.size(),
            "basedaa", subgroup, kernel[which].workgroup);
    };

    BasedSpec size;
    size.add(0, w).add(1, h);
    if (!d->mask) {
        add(kEdge, 0, size);
    }
    if (!d->show_mask) {
        add(kShift, d->scale == 2 ? 1 : 6, size);
        add(kSearch, d->scale == 2 ? 2 : 7, size);
        for (const bool turned : { false, true }) {
            // The ids of eedi3.comp: WIDTH, NRAD, MDIS, HAS_MCLIP, HAS_SCLIP,
            // VCHECK_MODE and the lanes of both kernels.
            BasedSpec spec;
            spec.add(0, turned ? d->scale * h : d->scale * w)
                .add(1, kNrad)
                .add(2, kReach)
                .add(3, 1)
                .add(4, 1)
                .add(5, kVcheck)
                .add(6, kLanes)
                .add(7, kLanes);
            add(turned ? kRowH : kRowV, 3, spec, pinned);
            add(turned ? kCheckH : kCheckV, 4, spec);
        }
        constexpr float kLog2e = std::numbers::log2e_v<float>;
        const float color = static_cast<float>(1.0 / 255.0);
        BasedSpec end;
        end.add(0, w)
            .add(1, h)
            .add(2, w)
            .add(3, (-0.5f / (2.0f * 2.0f)) * kLog2e)
            .add(4, (-0.5f / (color * color)) * kLog2e)
            .add(5, kRadius)
            .add(6, 1)
            .add(7, kTileX)
            .add(8, kTileY)
            .add(9, static_cast<int32_t>(floats))
            .add(10, kTile)
            .add(11, kTile)
            .add(12, 2)
            .add(13, 16)
            .add(14, 36)
            .add(15, 36)
            .add(16, 36)
            .add(20, postfilter);
        add(kLast, d->scale == 2 ? 5 : 8, end);
    }
    if (auto e = d->pipelines.compile(*d->gpu); !e.empty()) {
        return set_error(e);
    }

    // EEDI3's searches take as long as their longest row, however many frames share
    // them. So a submission has as many as a twelfth of the VRAM limit holds, as with
    // EEDI3 itself.
    d->batches.size = 1;
    d->batches.last_frame = d->vi.numFrames - 1;
    if (!d->show_mask) {
        d->scratch = BasedSizes(d->vi, d->scale)
                         .bytes(d->bytes, whole ? 2 : 4,
                                d->mask ? 0 : static_cast<VkDeviceSize>(w) * h);
        VkDeviceSize all = 0;
        for (const VkDeviceSize bytes : d->scratch) {
            all += bytes;
            if (auto e = vsfeel_frame_scratch_error(bytes, *d->gpu,
                                                    "the per-frame scratch");
                !e.empty()) {
                return set_error(e);
            }
        }
        const VkDeviceSize limit = vsfeel_vram_limit(*d->gpu, core) / 12;
        d->batches.size = std::clamp(
            env_int("VSFEEL_BASEDAA_BATCH",
                    static_cast<int>(std::min<VkDeviceSize>(limit / all, 16))),
            1, 16);
    }

    {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }

    BasedData * data = d.release();
    std::vector<VSFilterDependency> deps;
    for (VSNode * node : { data->node, data->big, data->mask }) {
        if (node) {
            deps.push_back(
                { node, data->batches.size > 1 ? rpGeneral : rpStrictSpatial });
        }
    }
    VSNode * result = vsapi->createVideoFilterEx2(
        "BasedAA", &data->vi, BasedGetFrame, BasedFree, fmParallel, ffGPUOutput,
        deps.data(), static_cast<int>(deps.size()), data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("BasedAA", -1, "filter creation failed",
                           data->gpu.get());
        BasedFree(data, core, vsapi);
        vsapi->mapSetError(out, "BasedAA: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_basedaa(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("BasedAA",
                             "clip:vnode:gpu;"
                             "mask:vnode:gpu:opt;"
                             "mask_thr:int:opt;"
                             "alpha:float:opt;"
                             "beta:float:opt;"
                             "gamma:float:opt;"
                             "vthresh:float[]:opt;"
                             "postfilter:int:opt;"
                             "show_mask:int:opt;"
                             "supersampler:int:opt;",
                             "clip:vnode:gpu;", BasedCreate, nullptr, plugin);
}
