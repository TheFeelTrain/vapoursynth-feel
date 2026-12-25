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
#include <memory>
#include <numbers>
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
// degrain.comp describes the passes. The host decides which references exist
// and tabulates everything MVUtensils computes in double precision.

struct DegrainSpec {
    int32_t nbx, nby, records, dirs, sets;
    uint32_t scd_sad, scd_blocks;
    int32_t width, height, stride, step_x, step_y, ss_x, ss_y;
    int32_t plane, planes, set, window;
    VkBool32 limited;
    uint32_t limit;
    int32_t peak;
    int32_t unit; // of the vectors, in half pixels
    int32_t window_step;
    // The general kernel's.
    int32_t overlap_x, overlap_y, pel_shift;
    int32_t offset, pitch, rows, padded_w, pad_x, pad_y; // MvPlane of level 0
};

// Words of HeadBuf before the addresses, see degrain.comp.
constexpr int kAddress = kMvMaxDirections;

struct DegrainData {
    VSNode * node {};
    VSNode * vectors {};
    VSNode * centre {}; // the clip itself, unless given
    VSNode *
        super {}; // only for the general kernel, which takes references from it
    MvSuperGeometry super_geometry;
    const VSVideoInfo * vi {};
    // Of frame 0, which every other frame must match, up to the radius.
    MvVectors first;

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    GpuPipelines pipelines;
    VkPipeline count {}, weigh {};
    std::array<VkPipeline, 2> render {}; // luma, chroma
    std::array<std::array<uint32_t, 2>, 2> grid {};
    std::array<bool, 3> process {};
    VkDeviceSize weight_bytes {};
    GpuBuffer table {};
    VSGPUExecPool * pool {};

    ~DegrainData() {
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

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

static int sad_weight(int64_t threshold, int64_t sad) {
    if (sad >= threshold) {
        return 0;
    }
    const double r = static_cast<double>(sad) / static_cast<double>(threshold);
    return static_cast<int>(256.0 * (1.0 - r * r) / (1.0 + r * r));
}

// The threshold, then for every weight from 1 to 256 the first SAD below it.
static void add_thresholds(std::vector<uint32_t> & table, int64_t threshold) {
    table.push_back(static_cast<uint32_t>(threshold));
    for (int weight = 1; weight <= 256; ++weight) {
        int64_t low = 0;
        int64_t high = threshold;
        while (low < high) {
            const int64_t mid = (low + high) / 2;
            if (sad_weight(threshold, mid) >= weight) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        table.push_back(static_cast<uint32_t>(low));
    }
}

// A block's window in one direction, a raised cosine: its rise over the first
// `half`, the overlap, then its fall over the next one, `apart` further on.
static void add_window(std::vector<uint32_t> & table, int half, int apart) {
    const size_t at = table.size();
    table.resize(at + 2 * static_cast<size_t>(apart));
    for (int i = 0; i < half; ++i) {
        const float c = std::cos(std::numbers::pi_v<float> *
                                 (static_cast<float>(i - half) + 0.5f) /
                                 static_cast<float>(half * 2));
        table[at + i] = std::bit_cast<uint32_t>(c * c);
        table[at + apart + half - 1 - i] = table[at + i];
    }
}

// thsad at distance 1, thsad2 at the largest, a raised cosine in between.
static int64_t distance_threshold(int64_t near, int64_t far, int distance,
                                  int radius) {
    if (distance <= 1 || radius <= 1) {
        return near;
    }
    const double x = (distance - 1) * std::numbers::pi / (radius - 1);
    const double part = (1.0 - std::cos(x)) * 0.5;
    return static_cast<int64_t>(
        std::floor(static_cast<double>(near) +
                   part * static_cast<double>(far - near) + 0.5));
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static bool frame_exists(const DegrainData * d, int n) {
    return n >= 0 && n < d->vi->numFrames;
}

static const VSFrame * degrain_gpu_frame(const DegrainData * d, int n,
                                         VSFrameContext * frameCtx,
                                         VSCore * core, const VSAPI * vsapi) {

    const int planes = d->vi->format.numPlanes;
    const int dirs = static_cast<int>(d->first.direction.size());
    // The references by direction, then the centre, the vectors, the clip.
    std::vector<const VSFrame *> frames(static_cast<size_t>(dirs) + 3);
    const VSFrame *& centre = frames[dirs];
    const VSFrame *& vectors = frames[dirs + 1];
    const VSFrame *& src = frames[dirs + 2];
    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    const auto done = [&](const VSFrame * result) {
        for (const VSFrame * frame : frames) {
            vsapi->freeFrame(frame);
        }
        return result;
    };
    const auto fail = [&](const std::string & message) {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error("Degrain", n, message, d->gpu.get());
        vsapi->setFilterError(("Degrain: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        return done(nullptr);
    };

    src = vsapi->getFrameFilter(n, d->node, frameCtx);
    vectors = vsapi->getFrameFilter(n, d->vectors, frameCtx);
    centre = vsapi->getFrameFilter(n, d->centre, frameCtx);
    if (!src || !vectors || !centre) {
        return fail("an input frame could not be fetched");
    }
    MvVectors mv;
    if (!mv_import(vectors, mv, vsapi) || !(mv.geometry == d->first.geometry)) {
        return fail("a vector frame was made with other arguments than the "
                    "clip's first one.");
    }
    for (int i = 0; i < dirs; ++i) {
        if (mv.direction[i].delta != d->first.direction[i].delta) {
            return fail("a vector frame has other directions than the clip's "
                        "first one.");
        }
        const int from = n + mv.direction[i].delta;
        if (mv.direction[i].valid && frame_exists(d, from)) {
            frames[i] = vsapi->getFrameFilter(
                from, d->super ? d->super : d->node, frameCtx);
            if (!frames[i]) {
                return fail("a reference frame could not be fetched");
            }
            MvSuperGeometry g;
            if (d->super && (!mv_import(frames[i], g, vsapi) ||
                             !(g == d->super_geometry))) {
                return fail("a super frame was made with other arguments than "
                            "the clip's first one.");
            }
        }
    }

    const int pl[] = { 0, 1, 2 };
    const VSFrame * fr[] = { d->process[0] ? nullptr : src,
                             d->process[1] ? nullptr : src,
                             d->process[2] ? nullptr : src };
    dst = std::ranges::count(d->process, false) == 0
              ? d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                              d->vi->height, src, core)
              : vsapi->newVideoFrame2(&d->vi->format, d->vi->width,
                                      d->vi->height, fr, pl, src, core);
    if (!dst) {
        return fail("failed to allocate the output frame");
    }

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    char errbuf[512] {};
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    std::array<uint32_t, kAddress + 2 * 3 * (kMvMaxDirections + 2)> head {};
    std::string missing;
    const auto put = [&](const VSFrame * frame, int row, int p) {
        VSVulkanPlaneInfo info {};
        if (d->gpu->api->getGPUPlane(frame, p, &info)) {
            missing = "a frame is not GPU resident";
            return;
        }
        VkBufferDeviceAddressInfo ask {};
        ask.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        ask.buffer = info.buffer;
        const VkDeviceAddress at =
            d->gpu->vk->vkGetBufferDeviceAddress(d->gpu->device, &ask);
        head[kAddress + 2 * (3 * row + p)] = static_cast<uint32_t>(at);
        head[kAddress + 2 * (3 * row + p) + 1] =
            static_cast<uint32_t>(at >> 32);
    };
    for (int p = 0; p < planes; ++p) {
        for (int i = 0; i <= dirs; ++i) {
            if (frames[i] && (p == 0 || i == dirs || !d->super)) {
                put(frames[i], i, p);
            }
        }
        if (d->process[p]) {
            put(dst, dirs + 1, p);
        }
    }
    VSVulkanPlaneInfo vp {};
    if (!missing.empty() || d->gpu->api->getGPUPlane(vectors, 0, &vp)) {
        return fail("a frame is not GPU resident");
    }

    const VkDeviceSize head_bytes =
        4 * (kAddress + 2 * 3 * (static_cast<VkDeviceSize>(dirs) + 2));
    GpuBuffer head_buffer {};
    GpuBuffer weights {};
    if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, head_bytes, head_buffer,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        !e.empty()) {
        return fail("scratch buffer: " + e);
    }
    if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, d->weight_bytes, weights);
        !e.empty()) {
        return fail("scratch buffer: " + e);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    d->gpu->vk->vkCmdUpdateBuffer(cmd, head_buffer.buffer, 0, head_bytes,
                                  head.data());
    gpu_queue_barrier(*d->gpu, cmd);
    const VkBuffer buffers[6] { vp.buffer,          head_buffer.buffer,
                                weights.buffer,     d->table.buffer,
                                head_buffer.buffer, d->table.buffer };
    gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 6);
    const auto dispatch = [&](VkPipeline pipeline, uint32_t x, uint32_t y) {
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, x, y, 1);
    };
    const uint32_t nbx = static_cast<uint32_t>(d->first.geometry.nbx);
    const uint32_t nby = static_cast<uint32_t>(d->first.geometry.nby);
    const uint32_t groups = (nbx * nby + 63) / 64;
    const uint32_t row =
        std::min(groups, d->gpu->limits.maxComputeWorkGroupCount[0]);
    dispatch(d->count, row, (groups + row - 1) / row);
    gpu_barrier(*d->gpu, cmd);
    dispatch(d->weigh, (nbx + 7) / 8, (nby + 7) / 8);
    gpu_barrier(*d->gpu, cmd);
    for (int c = 0; c < 2; ++c) {
        if (d->render[c]) {
            dispatch(d->render[c], d->grid[c][0], d->grid[c][1]);
        }
    }

    // The clip can also be the centre or a reference: a frame is named once.
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto end = frames.begin() + static_cast<ptrdiff_t>(i);
        if (frames[i] && std::find(frames.begin(), end, frames[i]) == end) {
            d->gpu->api->gpuExecReadsFrame(ctx, frames[i]);
        }
    }
    for (int p = 0; p < planes; ++p) {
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
    return done(dst);
}

static const VSFrame * VS_CC DegrainGetFrame(int n, int activationReason,
                                             void * instanceData,
                                             [[maybe_unused]] void ** frameData,
                                             VSFrameContext * frameCtx,
                                             VSCore * core,
                                             const VSAPI * vsapi) {

    const DegrainData * d = static_cast<const DegrainData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->vectors, frameCtx);
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        vsapi->requestFrameFilter(n, d->centre, frameCtx);
        for (const MvDirection & dir : d->first.direction) {
            if (frame_exists(d, n + dir.delta)) {
                vsapi->requestFrameFilter(
                    n + dir.delta, d->super ? d->super : d->node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }
    return degrain_gpu_frame(d, n, frameCtx, core, vsapi);
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC DegrainFree(void * instanceData,
                              [[maybe_unused]] VSCore * core,
                              const VSAPI * vsapi) {
    DegrainData * d = static_cast<DegrainData *>(instanceData);
    vsapi->freeNode(d->node);
    vsapi->freeNode(d->vectors);
    vsapi->freeNode(d->centre);
    vsapi->freeNode(d->super);
    delete d;
}

// Whether "super" holds the clip's references for these vectors.
static std::string open_super(DegrainData * d, const VSAPI * vsapi) {
    const VSVideoInfo * vi = vsapi->getVideoInfo(d->super);
    const VSVideoFormat & fmt = d->vi->format;
    char err[256] {};
    const VSFrame * frame = vsapi->getFrame(0, d->super, err, sizeof(err));
    if (!frame) {
        return "the first super frame failed: "s + err;
    }
    MvSuperGeometry & s = d->super_geometry;
    const bool ours = mv_import(frame, s, vsapi);
    vsapi->freeFrame(frame);
    const MvVectorGeometry & g = d->first.geometry;
    if (!ours || !vsh::isConstantVideoFormat(vi) ||
        vi->format.sampleType != fmt.sampleType ||
        vi->format.bytesPerSample != std::max(fmt.bytesPerSample, 2) ||
        s.bits != (fmt.sampleType == stFloat ? 16 : fmt.bitsPerSample) ||
        s.width != g.width || s.height != g.height ||
        s.chroma != (fmt.numPlanes == 3) || s.ss_w != fmt.subSamplingW ||
        s.ss_h != fmt.subSamplingH || vi->numFrames < d->vi->numFrames) {
        return "\"super\" must be what vsfeel.Super makes of the clip.";
    }
    if (s.pel != g.pel || s.pad_x != g.pad_x || s.pad_y != g.pad_y ||
        s.grid_w < g.grid_w || s.grid_h < g.grid_h) {
        return "\"super\" must be made with the \"pel\", \"pad\", \"blksize\", and "
               "\"overlap\" of the vectors.";
    }
    const MvSuperLayout layout = mv_super_layout(s);
    if (vi->width != layout.frame_w || vi->height != layout.frame_h) {
        return "\"super\" was resized or cropped.";
    }
    return {};
}

static void VS_CC DegrainCreate(const VSMap * in, VSMap * out,
                                [[maybe_unused]] void * userData, VSCore * core,
                                const VSAPI * vsapi) {

    auto d { std::make_unique<DegrainData>() };
    int error = 0;
    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vectors = vsapi->mapGetNode(in, "vectors", 0, nullptr);
    d->centre = vsapi->mapGetNode(in, "center", 0, &error);
    if (error) {
        d->centre = vsapi->addNodeRef(d->node);
    }
    d->super = vsapi->mapGetNode(in, "super", 0, &error);
    d->vi = vsapi->getVideoInfo(d->node);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("Degrain", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("Degrain: " + error_message).c_str());
        vsapi->freeNode(d->node);
        vsapi->freeNode(d->vectors);
        vsapi->freeNode(d->centre);
        vsapi->freeNode(d->super);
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
    const VSVideoInfo * centre_vi = vsapi->getVideoInfo(d->centre);
    if (!vsh::isSameVideoInfo(centre_vi, d->vi) ||
        centre_vi->numFrames < d->vi->numFrames) {
        return set_error("\"center\" must have the clip's format and size, and "
                         "at least as many frames.");
    }
    if (!vsh::isConstantVideoFormat(vsapi->getVideoInfo(d->vectors))) {
        return set_error("\"vectors\" must have a constant format and size.");
    }
    if (vsapi->getVideoInfo(d->vectors)->numFrames < d->vi->numFrames) {
        return set_error("\"vectors\" must have at least as many frames as the "
                         "clip.");
    }

    {
        char err[256] {};
        const VSFrame * frame =
            vsapi->getFrame(0, d->vectors, err, sizeof(err));
        if (!frame) {
            return set_error("the first vector frame failed: "s + err);
        }
        const bool ours = mv_import(frame, d->first, vsapi);
        vsapi->freeFrame(frame);
        if (!ours) {
            return set_error("\"vectors\" must come from vsfeel.AnalyseMany or "
                             "vsfeel.Recalculate.");
        }
    }
    const MvVectorGeometry & g = d->first.geometry;
    const int planes = fmt.numPlanes;
    int radius = vsapi->mapGetIntSaturated(in, "radius", 0, &error);
    if (error) {
        radius = g.directions / 2;
    }
    const int dirs = 2 * radius;
    if (radius < 1 || dirs > g.directions) {
        return set_error("\"radius\" must be from 1 to " +
                         std::to_string(g.directions / 2) +
                         ", the radius of \"vectors\".");
    }
    d->first.direction.resize(static_cast<size_t>(dirs));
    if (g.width != d->vi->width || g.height != d->vi->height ||
        (g.chroma &&
         (g.ss_w != fmt.subSamplingW || g.ss_h != fmt.subSamplingH))) {
        return set_error("\"vectors\" were made from a clip of another size or "
                         "subsampling.");
    }
    if (g.pel != 1 && g.pel != 2) {
        return set_error(
            "only vectors made with \"pel\" 1 or 2 are supported so "
            "far.");
    }
    if (std::min(g.blk_x, g.blk_y) < 4 || std::max(g.blk_x, g.blk_y) > 128 ||
        std::min(g.overlap_x, g.overlap_y) < 0 || g.overlap_x * 2 > g.blk_x ||
        g.overlap_y * 2 > g.blk_y) {
        return set_error(
            "only vectors of blocks from 4 to 128 that overlap by at "
            "most half are supported so far.");
    }
    if (d->super) {
        if (auto e = open_super(d.get(), vsapi); !e.empty()) {
            return set_error(e);
        }
    }
    // The fast kernels make the half pixels themselves, with sharp 2, and need cells of
    // half a block. With less padding MVUtensils' own rules for its outermost rows show.
    if ((d->super ? d->super_geometry.sharp : g.sharp) == 2 &&
        g.overlap_x * 2 == g.blk_x && g.overlap_y * 2 == g.blk_y &&
        std::min(g.blk_x, g.blk_y) >= 8 &&
        (g.pel == 1 || (g.pad_x >> fmt.subSamplingW >= 5 &&
                        g.pad_y >> fmt.subSamplingH >= 5))) {
        vsapi->freeNode(d->super);
        d->super = nullptr;
    } else if (!d->super) {
        const auto two = [](int x, int y) {
            return "[" + std::to_string(x) + ", " + std::to_string(y) + "]";
        };
        return set_error(
            "these vectors need super=core.vsfeel.Super(clip, blksize=" +
            two(g.blk_x, g.blk_y) + ", overlap=" +
            two(g.overlap_x, g.overlap_y) + ", pad=" + two(g.pad_x, g.pad_y) +
            ", pel=" + std::to_string(g.pel) +
            ", sharp=" + std::to_string(g.sharp) + ", onelevel=1).");
    }
    for (int i = 0; i < dirs; ++i) {
        const int delta = d->first.direction[i].delta;
        const int before = i < 2 ? 0 : d->first.direction[i - 2].delta;
        if (delta == 0 ||
            (i % 2 == 1 && delta != -d->first.direction[i - 1].delta) ||
            std::abs(delta) <= std::abs(before)) {
            return set_error("\"vectors\" must hold pairs of opposite "
                             "directions, the nearest first.");
        }
    }

    // A value for luma and one for chroma, which defaults to luma's.
    const auto pair = [&](const char * name, auto fallback, auto read) {
        std::array<decltype(fallback), 2> v { fallback, fallback };
        const int count = vsapi->mapNumElements(in, name);
        if (count > 0) {
            v[0] = v[1] = read(name, 0);
        }
        if (count > 1) {
            v[1] = read(name, 1);
        }
        return v;
    };
    const auto read_int = [&](const char * name, int i) {
        return vsapi->mapGetInt(in, name, i, nullptr);
    };
    for (const char * name : { "thsad", "thsad2", "limit" }) {
        if (vsapi->mapNumElements(in, name) > 2) {
            return set_error("\""s + name +
                             "\" takes one value for luma and one for chroma.");
        }
    }
    const auto thsad = pair("thsad", int64_t { 400 }, read_int);
    const auto thsad2 = vsapi->mapNumElements(in, "thsad2") > 0
                            ? pair("thsad2", int64_t { 400 }, read_int)
                            : thsad;
    const double scale = mv_sad_scale(g);
    std::array<std::array<int64_t, 2>, 2> scaled {};
    for (int c = 0; c < 2; ++c) {
        for (int far = 0; far < 2; ++far) {
            const double v =
                static_cast<double>(far ? thsad2[c] : thsad[c]) * scale + .5;
            if (v < 0.0 || v >= INT32_MAX) {
                return set_error(
                    "\"thsad\" and \"thsad2\" must be between 0 and " +
                    std::to_string(
                        static_cast<int64_t>((INT32_MAX - 1) / scale)) +
                    " for these blocks.");
            }
            scaled[c][far] = static_cast<int64_t>(v);
        }
    }

    // Given from the furthest later frame over the centre to the furthest earlier
    // one, as MVUtensils has it; the tables of degrain.comp start with them.
    std::vector<uint32_t> table(static_cast<size_t>(dirs) + 1, 1);
    if (const int count = vsapi->mapNumElements(in, "weights"); count >= 0) {
        // The weighted sum stays below 2^31.
        const int64_t largest = (INT32_MAX - 1) / (256 * (dirs + 1));
        if (count != dirs + 1) {
            return set_error("\"weights\" must have " +
                             std::to_string(dirs + 1) +
                             " values for this radius.");
        }
        for (int i = 0; i < count; ++i) {
            const int64_t weight = vsapi->mapGetInt(in, "weights", i, nullptr);
            if (weight < 0 || weight > largest) {
                return set_error("\"weights\" must be between 0 and " +
                                 std::to_string(largest) + ".");
            }
            const int distance = std::abs(i - radius);
            table[distance == 0 ? dirs : 2 * distance - (i < radius ? 2 : 1)] =
                static_cast<uint32_t>(weight);
        }
    }

    int64_t thscd1 = vsapi->mapGetInt(in, "thscd1", 0, &error);
    if (error) {
        thscd1 = 400;
    }
    float thscd2 =
        static_cast<float>(vsapi->mapGetFloat(in, "thscd2", 0, &error));
    if (error) {
        thscd2 = 51.0f;
    }
    if (thscd1 < 0 || thscd1 > 8 * 8 * 255) {
        return set_error("\"thscd1\" must be between 0 and 16320.");
    }
    if (!(thscd2 >= 0.0f && thscd2 <= 100.0f)) {
        return set_error("\"thscd2\" must be a percentage from 0 to 100.");
    }

    const auto limit = pair("limit", std::numeric_limits<double>::infinity(),
                            [&](const char * name, int i) {
                                return vsapi->mapGetFloat(in, name, i, nullptr);
                            });
    for (int c = 0; c < 2; ++c) {
        if (std::isfinite(limit[c]) && limit[c] <= 0.0) {
            return set_error("\"limit\" must be positive.");
        }
    }

    {
        const auto result = vsfeel_parse_planes(in, vsapi, planes);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        for (int p = 0; p < 3; ++p) {
            // A Gray clip's missing planes count as processed.
            d->process[p] =
                p >= planes || (std::get<uint32_t>(result) >> p & 1);
        }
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

    int stride[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      fmt.bytesPerSample, stride);
        !e.empty()) {
        return set_error(e);
    }
    int records = 0;
    if (auto e = vsfeel_probe_strides(
            vsapi, core, vsapi->getVideoInfo(d->vectors)->format,
            vsapi->getVideoInfo(d->vectors)->width, 8, &records);
        !e.empty()) {
        return set_error(e);
    }

    const int sets = scaled[0] == scaled[1] ? 1 : 2;
    for (int c = 0; c < sets; ++c) {
        for (int distance = 1; distance <= radius; ++distance) {
            add_thresholds(table, distance_threshold(scaled[c][0], scaled[c][1],
                                                     distance, radius));
        }
    }

    {
        const auto result = gpu_push_set_layout(*d->gpu, 6);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result = gpu_pipeline_layout(*d->gpu, d->set_layout, 0);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    DegrainSpec spec {
        .nbx = g.nbx,
        .nby = g.nby,
        .records = records,
        .dirs = dirs,
        .sets = sets,
        .scd_sad = static_cast<uint32_t>(
            std::llround(static_cast<double>(thscd1) * scale)),
        .scd_blocks = static_cast<uint32_t>(static_cast<float>(
            static_cast<double>(thscd2) * g.nbx * g.nby / 100.0)),
        .peak = is_float ? 65535 : mv_peak(bits),
        .unit = 2 / g.pel,
        .pel_shift = g.pel / 2,
    };
    std::array<VkSpecializationMapEntry, sizeof(spec) / 4> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    struct Kernel {
        const uint32_t * code {};
        size_t size {};
        GpuWorkgroup workgroup {};
    };
    constexpr GpuWorkgroup line { .x = 64 };
    constexpr GpuWorkgroup block { .x = 8, .y = 8 };
    const auto add = [&](const Kernel & kernel, VkPipeline & pipeline) {
        d->pipelines.add(pipeline, kernel.code, kernel.size, d->pipeline_layout,
                         entries.data(), &spec,
                         static_cast<uint32_t>(entries.size()), sizeof(spec),
                         "degrain", 0, kernel.workgroup);
    };
    const std::array<Kernel, 2> block_kernels {
        { { degrain_count_spv, degrain_count_spv_size, line },
          { degrain_weight_spv, degrain_weight_spv_size, block } }
    };
    add(block_kernels[0], d->count);
    add(block_kernels[1], d->weigh);

    // 4x4 tiles, 2x2 tiles, the general one.
    const std::array<std::array<Kernel, 3>, 4> render_kernels {
        std::array<Kernel, 3> {
            { { degrain_u16_4x4_spv, degrain_u16_4x4_spv_size, block },
              { degrain_u16_2x2_spv, degrain_u16_2x2_spv_size, block },
              { degrain_u16_general_spv, degrain_u16_general_spv_size,
                block } } },
        std::array<Kernel, 3> {
            { { degrain_f16_4x4_spv, degrain_f16_4x4_spv_size, block },
              { degrain_f16_2x2_spv, degrain_f16_2x2_spv_size, block },
              { degrain_f16_general_spv, degrain_f16_general_spv_size,
                block } } },
        std::array<Kernel, 3> {
            { { degrain_f32_4x4_spv, degrain_f32_4x4_spv_size, block },
              { degrain_f32_2x2_spv, degrain_f32_2x2_spv_size, block },
              { degrain_f32_general_spv, degrain_f32_general_spv_size,
                block } } },
        std::array<Kernel, 3> {
            { { degrain_u8_4x4_spv, degrain_u8_4x4_spv_size, block },
              { degrain_u8_2x2_spv, degrain_u8_2x2_spv_size, block },
              { degrain_u8_general_spv, degrain_u8_general_spv_size, block } } }
    };
    const auto & io_kernels = render_kernels[is_float    ? bits / 16
                                             : bits == 8 ? 3
                                                         : 0];
    for (int c = 0; c < (planes == 3 ? 2 : 1); ++c) {
        if (!d->process[c] && !(c && d->process[2])) {
            continue;
        }
        const int ss_x = c ? fmt.subSamplingW : 0;
        const int ss_y = c ? fmt.subSamplingH : 0;
        spec.width = d->vi->width >> ss_x;
        spec.height = d->vi->height >> ss_y;
        spec.stride = stride[c];
        spec.step_x = (g.blk_x - g.overlap_x) >> ss_x;
        spec.step_y = (g.blk_y - g.overlap_y) >> ss_y;
        spec.overlap_x = g.overlap_x >> ss_x;
        spec.overlap_y = g.overlap_y >> ss_y;
        spec.ss_x = ss_x;
        spec.ss_y = ss_y;
        // U and V in one go, or one of them.
        spec.plane = c && !d->process[1] ? 2 : c;
        spec.planes = c && d->process[1] && d->process[2] ? 2 : 1;
        spec.set = c ? sets - 1 : 0;
        table.resize((table.size() + 3) / 4 * 4); // whole vectors
        spec.window = static_cast<int32_t>(table.size());
        spec.window_step = std::max({ 32, spec.overlap_x, spec.overlap_y });
        add_window(table, spec.overlap_x, spec.window_step);
        add_window(table, spec.overlap_y, spec.window_step);
        const double peak = is_float ? HUGE_VAL : spec.peak;
        spec.limited = limit[c] < peak;
        if (spec.limited) {
            const float value = static_cast<float>(limit[c]);
            spec.limit = is_float ? std::bit_cast<uint32_t>(value)
                                  : static_cast<uint32_t>(std::lround(value));
        }
        const int tile = std::min(spec.step_x, spec.step_y) < 4 ? 2 : 4;
        // What a lane writes: a tile, or four samples side by side.
        const std::array<int, 2> lane { d->super ? 4 : tile,
                                        d->super ? 1 : tile };
        d->grid[c] = { static_cast<uint32_t>((spec.width + 8 * lane[0] - 1) /
                                             (8 * lane[0])),
                       static_cast<uint32_t>((spec.height + 8 * lane[1] - 1) /
                                             (8 * lane[1])) };
        if (d->super) {
            const MvLevel level = mv_super_layout(d->super_geometry).level[0];
            const MvPlane & p = c ? level.chroma : level.luma;
            spec.offset = static_cast<int32_t>(p.offset);
            spec.pitch = p.pitch;
            spec.rows = p.rows;
            spec.padded_w = p.w + 2 * p.pad_x;
            spec.pad_x = p.pad_x;
            spec.pad_y = p.pad_y;
        }
        add(io_kernels[d->super ? 2 : tile == 4 ? 0 : 1], d->render[c]);
    }
    if (auto e = d->pipelines.compile(*d->gpu); !e.empty()) {
        return set_error(e);
    }

    d->weight_bytes =
        4 * static_cast<VkDeviceSize>(g.nbx) * g.nby * sets * ((dirs + 3) / 4);
    if (auto e = vsfeel_frame_scratch_error(d->weight_bytes, *d->gpu,
                                            "the block weights");
        !e.empty()) {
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

    DegrainData * data = d.release();
    const VSFilterDependency deps[4] = {
        { data->node, data->super ? rpStrictSpatial : rpGeneral },
        { data->vectors, rpStrictSpatial },
        { data->centre, rpStrictSpatial },
        { data->super, rpGeneral }
    };
    VSNode * result = vsapi->createVideoFilterEx2(
        "Degrain", data->vi, DegrainGetFrame, DegrainFree, fmParallel,
        ffGPUOutput, deps, data->super ? 4 : 3, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("Degrain", -1, "filter creation failed",
                           data->gpu.get());
        DegrainFree(data, core, vsapi);
        vsapi->mapSetError(out, "Degrain: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_degrain(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Degrain",
                             "clip:vnode:gpu;"
                             "vectors:vnode:gpu;"
                             "radius:int:opt;"
                             "thsad:int[]:opt;"
                             "thsad2:int[]:opt;"
                             "planes:int[]:opt;"
                             "limit:float[]:opt;"
                             "weights:int[]:opt;"
                             "thscd1:int:opt;"
                             "thscd2:float:opt;"
                             "center:vnode:gpu:opt;"
                             "super:vnode:gpu:opt;",
                             "clip:vnode:gpu;", DegrainCreate, nullptr, plugin);
}
