#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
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
// Box runs on the R80 GPU API: `vnode:gpu` in, `ffGPUOutput` out, so the core
// owns every transfer and the filter writes the output frame's planes in
// place. Two dispatches per plane (vertical into a scratch, horizontal out of
// it) with the scratch in the frame's own sample type, because that rounding
// is what makes the result match resize2. Either axis may grow or shrink; an
// upscaled axis is a single-tap table, so those passes are exact gathers.

// The workgroup shape is chosen at creation (see BoxCreate): 64x4 where the
// device allows 256 invocations and a 64-wide workgroup, else 16x8, the Vulkan
// 128-invocation floor shape. Both are compiled variants; 32x8 was measured and
// is noise, 64x4 is +1-2%.
constexpr int kBlkXFallback = 16;
constexpr int kBlkXFull = 64;

// (first source tap, tap count) for one output position. See the shader header
// and notes/BOX.md for why this is a table and not a formula. A shifted chroma
// window can start before the plane or end past it; the shader mirrors those.
struct BoxTaps {
    int32_t first {};
    int32_t count {};
};

// Which side of its luma group a chroma sample sits on, per axis: 0 is left or
// top, 1 the centre, 2 the bottom. Indexed by `_ChromaLocation`.
struct BoxSiting {
    int x {}, y {};
};
constexpr std::array<BoxSiting, 6> kBoxSitings { {
    { 0, 1 }, // left
    { 1, 1 }, // center
    { 0, 0 }, // top left
    { 1, 0 }, // top
    { 0, 2 }, // bottom left
    { 1, 2 }, // bottom
} };

struct BoxPlaneConfig {
    int src_w {}, dst_w {}, dst_h {};
    int src_stride {}, dst_stride {};
    VkPipeline v_pipeline {}, h_pipeline {};
    uint32_t v_grid_x {}, v_grid_y {}, h_grid_x {}, h_grid_y {};
    // This plane's tables, one per siting (all the same one on an axis that is
    // not subsampled).
    std::array<uint32_t, 2> x_tap_base {};
    std::array<uint32_t, 3> y_tap_base {};
    uint32_t mid_elem {}; // element offset of this plane's scratch
    // Which passes this plane runs. A pass is skipped only when its axis is
    // unchanged *and* the other one does the work: an identity plane still
    // needs one of them as a copy, and the vertical is the cheaper one when it
    // can write the destination plane directly.
    bool run_vert {};
    bool run_horiz {};
};

struct BoxData {
    VSNode * node {};
    const VSVideoInfo * vi {}; // input geometry
    VSVideoInfo out_vi {};     // output geometry (same format)

    int bits {}, elem_bytes {};
    int blk_x { kBlkXFallback }; // chosen workgroup shape, see BoxCreate
    int blk_y { 8 };
    bool half {}; // stFloat + 16 bits: a 2-byte element whose sample is a float
    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<BoxPlaneConfig, 3> planes {};

    VkDeviceSize mid_total {}; // bytes of per-frame two-pass scratch
    GpuBuffer taps {};         // per plane: x tables then y tables
    VSGPUExecPool * pool {};

    ~BoxData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and buffers below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
            pool = nullptr;
        }
        std::vector<VkPipeline> destroyed;
        destroyed.reserve(planes.size() * 2);
        for (const auto & plane : planes) {
            destroyed.push_back(plane.v_pipeline);
            destroyed.push_back(plane.h_pipeline);
        }
        vsfeel_destroy_pipelines(*gpu, destroyed);
        if (pipeline_layout) {
            gpu->vk->vkDestroyPipelineLayout(gpu->device, pipeline_layout,
                                             nullptr);
        }
        if (set_layout) {
            gpu->vk->vkDestroyDescriptorSetLayout(gpu->device, set_layout,
                                                  nullptr);
        }
        gpu_destroy_buffer(*gpu, taps);
    }
};

// ---------------------------------------------------------------------------
// Tap table
// ---------------------------------------------------------------------------

// resize2 is zimg's resizer with the box kernel. A box kernel is not an area
// average: zimg samples the kernel at half-integer source positions around
// `pos = (i + 0.5) / scale`, so at a fractional downscale the tap count
// alternates and an output pixel can average one, two or three source pixels.
// The set of samples that land inside the kernel is decided by zimg's own
// coordinate arithmetic; reproducing that loop, expression for expression, is
// what makes the boundary cases agree. A closed-form "pixel centres in the
// output cell" formula disagrees with it whenever the cell edge lands exactly
// on a sample centre (613 -> 306 and 613 -> 612 are the measured examples).
//
// At an upscale the kernel stays one source pixel wide (`step` is clamped to
// 1), so exactly one sample centre lands inside it and every output is a
// single tap: resize2's Box upscale is nearest-neighbour with zimg's tie
// rule. The same loop produces that case, which is why one table serves both
// directions.
//
// `siting` is where the plane's samples sit relative to the centre of their
// luma group, in this plane's pixels. zimg keeps them there on both sides of
// the scale, which moves the window by `siting - siting / scale`.
//
// Included taps all have weight 1 and are contiguous, so the table can stay the
// shader's `(first, count)` pair. A shifted window can cross one edge of the
// plane, where zimg mirrors it and the edge samples count twice: those taps stay
// out of range here and the shader mirrors them. `ok` goes false on an empty
// window, which is a creation error rather than a silently wrong average.
static double round_halfup(double x) noexcept {
    // zimg's rounding, including the epsilon that preserves
    // round(x - 1) == round(x) - 1 on the pixel grid.
    return x < 0.0 ? std::floor(x + 0.5) : std::floor(x + 0.49999999999999994);
}

static std::vector<BoxTaps> box_taps(int src, int dst, double siting,
                                     bool & ok) {
    std::vector<BoxTaps> out(static_cast<size_t>(dst));
    const double scale = static_cast<double>(dst) / static_cast<double>(src);
    const double shift = siting - siting / scale;
    const double step = std::min(scale, 1.0);
    const double support = 1.0 / step;
    const unsigned filter_size =
        std::max(static_cast<unsigned>(std::ceil(support)) * 2U, 1U);

    for (int i = 0; i < dst; ++i) {
        const double pos = (static_cast<double>(i) + 0.5) / scale + shift;
        const double begin =
            round_halfup(pos - static_cast<double>(filter_size) / 2.0) + 0.5;
        int first = 0;
        int count = 0;
        for (unsigned j = 0; j < filter_size; ++j) {
            const double xpos = begin + static_cast<double>(j);
            const double w = (xpos - pos) * step;
            if (w < -0.5 || w >= 0.5) {
                continue; // outside the box kernel
            }
            if (count == 0) {
                first = static_cast<int>(std::floor(xpos));
            }
            ++count;
        }
        if (count == 0) {
            ok = false;
        }
        out[static_cast<size_t>(i)] = { first, count };
    }
    return out;
}

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

struct BoxSpecData {
    int32_t src_w;
    int32_t dst_w;
    int32_t dst_h;
    int32_t src_stride;
    int32_t dst_stride;
    int32_t mirror; // source extent on the pass's axis, 0 if no window crosses
};

static constexpr std::array<VkSpecializationMapEntry, 6> spec_entries { {
    { 0, 0, sizeof(int32_t) },
    { 1, 4, sizeof(int32_t) },
    { 2, 8, sizeof(int32_t) },
    { 3, 12, sizeof(int32_t) },
    { 4, 16, sizeof(int32_t) },
    { 5, 20, sizeof(int32_t) },
} };

static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size,
                const BoxSpecData & spec, int blk_x, int blk_y) {

    const GpuWorkgroup workgroup { .x = static_cast<uint32_t>(blk_x),
                                   .y = static_cast<uint32_t>(blk_y),
                                   .shared_bytes = 0 };
    return gpu_create_pipeline(gpu, code, code_size, layout,
                               spec_entries.data(), &spec,
                               static_cast<uint32_t>(spec_entries.size()),
                               sizeof(spec), "box", 0, workgroup);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * box_gpu_frame(BoxData * d, int n,
                                     VSFrameContext * frameCtx, VSCore * core,
                                     const VSAPI * vsapi) {

    const int numPlanes = d->out_vi.format.numPlanes;
    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "Box",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }

    VSFrame * dst = d->gpu->api->newGPUVideoFrame(
        &d->out_vi.format, d->out_vi.width, d->out_vi.height, src, core);
    if (!dst) {
        vsfeel_trace_error("Box", n, "failed to allocate the output frame",
                           d->gpu.get());
        vsapi->setFilterError("Box: failed to allocate the output frame",
                              frameCtx);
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
        vsfeel_trace_error("Box", n, message, d->gpu.get());
        vsapi->setFilterError(("Box: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    // Like resize2: a missing or negative property means left.
    BoxSiting siting = kBoxSitings[0];
    if (d->vi->format.subSamplingW > 0 || d->vi->format.subSamplingH > 0) {
        int err = 0;
        const int64_t loc = vsapi->mapGetInt(vsapi->getFramePropertiesRO(src),
                                             "_ChromaLocation", 0, &err);
        if (!err && loc >= static_cast<int64_t>(kBoxSitings.size())) {
            return fail("bad _ChromaLocation value: " + std::to_string(loc));
        }
        if (!err && loc >= 0) {
            siting = kBoxSitings[static_cast<size_t>(loc)];
        }
    }

    // One transient scratch per frame, retired by the submission.
    GpuBuffer mid {};
    if (d->mid_total > 0) {
        if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, d->mid_total, mid);
            !e.empty()) {
            return fail("scratch buffer: " + e);
        }
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);

    // The plane dispatches touch disjoint buffers and disjoint scratch regions,
    // so only the two passes of one plane are ordered. A phase-major form (every
    // vertical, one barrier, every horizontal) measured exactly neutral; the
    // per-frame cost here is not the barrier count.
    for (int p = 0; p < numPlanes; ++p) {
        const auto & cfg = d->planes[p];

        VSVulkanPlaneInfo sp {};
        if (d->gpu->api->getGPUPlane(src, p, &sp)) {
            return fail("source plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        VSVulkanPlaneInfo dp {};
        if (d->gpu->api->getGPUPlane(dst, p, &dp)) {
            return fail("output plane " + std::to_string(p) +
                        " is not GPU resident");
        }

        // Without a horizontal pass the vertical one writes the destination
        // plane through this binding; without a vertical pass the horizontal
        // one reads the source. Both running is the only case that needs the
        // scratch.
        const VkBuffer mid_buffer = !cfg.run_horiz  ? dp.buffer
                                    : !cfg.run_vert ? sp.buffer
                                                    : mid.buffer;
        const VkBuffer buffers[4] { sp.buffer, dp.buffer, mid_buffer,
                                    d->taps.buffer };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 4);

        if (cfg.run_vert) {
            const int32_t push[4] { 0, 0, static_cast<int32_t>(cfg.mid_elem),
                                    static_cast<int32_t>(
                                        cfg.y_tap_base[siting.y]) };
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.v_pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, cfg.v_grid_x, cfg.v_grid_y, 1);
            if (cfg.run_horiz) {
                gpu_barrier(*d->gpu, cmd); // the horizontal pass reads this
            }
        }

        if (cfg.run_horiz) {
            const int32_t push[4] { 0, 0, static_cast<int32_t>(cfg.mid_elem),
                                    static_cast<int32_t>(
                                        cfg.x_tap_base[siting.x]) };
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.h_pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, cfg.h_grid_x, cfg.h_grid_y, 1);
        }
    }

    d->gpu->api->gpuExecReadsFrame(ctx, src);
    for (int p = 0; p < numPlanes; ++p) {
        d->gpu->api->gpuExecWritesPlane(ctx, dst, p);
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

static const VSFrame * VS_CC BoxGetFrame(int n, int activationReason,
                                         void * instanceData,
                                         [[maybe_unused]] void ** frameData,
                                         VSFrameContext * frameCtx,
                                         VSCore * core, const VSAPI * vsapi) {

    BoxData * d = static_cast<BoxData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    return box_gpu_frame(d, n, frameCtx, core, vsapi);
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC BoxFree(void * instanceData, [[maybe_unused]] VSCore * core,
                          [[maybe_unused]] const VSAPI * vsapi) {

    BoxData * d = static_cast<BoxData *>(instanceData);

    vsapi->freeNode(d->node);

    delete d;
}

static void VS_CC BoxCreate(const VSMap * in, VSMap * out,
                            [[maybe_unused]] void * userData, VSCore * core,
                            const VSAPI * vsapi) {

    auto d { std::make_unique<BoxData>() };

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("Box", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("Box: " + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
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

    const int dst_w = vsapi->mapGetIntSaturated(in, "width", 0, &error);
    const int dst_w_set = !error;
    const int dst_h = vsapi->mapGetIntSaturated(in, "height", 0, &error);
    const int dst_h_set = !error;

    const int out_w = dst_w_set ? dst_w : d->vi->width;
    const int out_h = dst_h_set ? dst_h : d->vi->height;
    if (out_w <= 0 || out_h <= 0) {
        return set_error("\"width\" and \"height\" must be positive.");
    }
    // A subsampled format's frame dimensions must be multiples of its
    // subsampling factors. The output-stride probe frame below is allocated at
    // this size, and VapourSynth treats an illegal size as a fatal error
    // (printing and terminating the process), so the check has to happen here
    // as a normal vs.Error.
    const int subW = fmt.subSamplingW;
    const int subH = fmt.subSamplingH;
    if (subW > 0 && out_w % (1 << subW) != 0) {
        return set_error("\"width\" must be a multiple of " +
                         std::to_string(1 << subW) +
                         " for this subsampled format.");
    }
    if (subH > 0 && out_h % (1 << subH) != 0) {
        return set_error("\"height\" must be a multiple of " +
                         std::to_string(1 << subH) +
                         " for this subsampled format.");
    }

    d->out_vi = *d->vi;
    d->out_vi.width = out_w;
    d->out_vi.height = out_h;

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }

    // Per-plane geometry and tap tables: a subsampled plane is filtered on its
    // own lattice. The luma ratio happens to equal a legal chroma plane's, but
    // only because frame dimensions are multiples of the subsampling factor;
    // a table per plane keeps the kernel independent of that. The siting is a
    // frame property, so a subsampled axis gets one table per possible value and
    // the frame path picks.
    struct BoxPlaneGeom {
        int src_w {}, src_h {}, dst_w {}, dst_h {};
        int sub_w {}, sub_h {};
    };
    std::array<BoxPlaneGeom, 3> geom {};
    int64_t tap_total = 0;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        geom[p] = { .src_w = p == 0 ? d->vi->width : d->vi->width >> subW,
                    .src_h = p == 0 ? d->vi->height : d->vi->height >> subH,
                    .dst_w = p == 0 ? out_w : out_w >> subW,
                    .dst_h = p == 0 ? out_h : out_h >> subH,
                    .sub_w = p == 0 ? 0 : subW,
                    .sub_h = p == 0 ? 0 : subH };
        // The stride probe below allocates a frame at the output size, and the
        // tables are one entry per output position. Reject an output the device
        // cannot store before either allocation exists; width * height is a
        // lower bound on the plane's bytes, since the stride is at least the
        // width.
        if (auto e = vsfeel_plane_range_error(
                static_cast<VkDeviceSize>(geom[p].dst_w), geom[p].dst_h,
                d->elem_bytes, *d->gpu,
                ("output plane " + std::to_string(p)).c_str());
            !e.empty()) {
            return set_error(e);
        }
        tap_total +=
            static_cast<int64_t>(geom[p].dst_w) * (geom[p].sub_w > 0 ? 2 : 1) +
            static_cast<int64_t>(geom[p].dst_h) * (geom[p].sub_h > 0 ? 3 : 1);
    }

    // Tap buffer: every plane's tables concatenated, host visible so
    // creation fills it directly and the kernels read it every dispatch. Size
    // it before building the tables so a device that cannot hold them fails
    // before the host-side work starts.
    {
        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(tap_total) * sizeof(BoxTaps);
        auto e = gpu_make_buffer(*d->gpu, core,
                                 std::max<VkDeviceSize>(bytes, 8), d->taps,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!e.empty()) {
            return set_error("tap buffer: " + e);
        }
        if (d->taps.mapped == nullptr) {
            return set_error("tap buffer is not host visible");
        }
    }

    if (tap_total > INT32_MAX) {
        return set_error(
            "the tap tables are too large for the kernel's 32-bit addressing");
    }
    bool taps_ok = true;
    std::array<int32_t, 3> x_mirror {}, y_mirror {};
    {
        auto * map = static_cast<BoxTaps *>(d->taps.mapped);
        uint32_t base = 0;
        // Fills one axis of one plane; returns the source extent when a window
        // crosses the edge, which is what makes its pass compile the mirror in.
        const auto fill = [&](int src, int dst, int sub, auto & bases) {
            const double offset = 0.5 - 0.5 / static_cast<double>(1 << sub);
            const std::array<double, 3> sitings { offset, 0.0, -offset };
            int32_t mirror = 0;
            for (size_t i = 0; i < bases.size(); ++i) {
                if (sub == 0 && i > 0) {
                    bases[i] = bases[0];
                    continue;
                }
                const auto table = box_taps(src, dst, sitings[i], taps_ok);
                for (const BoxTaps & t : table) {
                    if (t.first < 0 || t.first + t.count > src) {
                        mirror = src;
                    }
                }
                std::memcpy(map + base, table.data(),
                            table.size() * sizeof(BoxTaps));
                bases[i] = base;
                base += static_cast<uint32_t>(table.size());
            }
            return mirror;
        };
        for (int p = 0; p < fmt.numPlanes; ++p) {
            x_mirror[p] = fill(geom[p].src_w, geom[p].dst_w, geom[p].sub_w,
                               d->planes[p].x_tap_base);
            y_mirror[p] = fill(geom[p].src_h, geom[p].dst_h, geom[p].sub_h,
                               d->planes[p].y_tap_base);
        }
        if (!taps_ok) {
            return set_error(
                "could not express the box tap window as one equal-weight run");
        }
        // The buffer may have landed in the host-visible VRAM BAR, whose
        // mapping is write-combining: the first submission must not read a
        // tail the CPU store buffer has not drained yet.
        store_fence();
    }

    // The kernel addresses both planes through signed 32-bit element offsets
    // and needs the core's row pitch, which is the CPU frame's (see
    // vsfeel_probe_strides).
    int src_stride[3] {}, dst_stride[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      d->elem_bytes, src_stride);
        !e.empty()) {
        return set_error(e);
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int h = p == 0 ? d->vi->height : d->vi->height >> subH;
        if (auto e = vsfeel_plane_range_error(
                static_cast<VkDeviceSize>(src_stride[p]), h, d->elem_bytes,
                *d->gpu, ("input plane " + std::to_string(p)).c_str());
            !e.empty()) {
            return set_error(e);
        }
    }
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, out_w, d->elem_bytes,
                                      dst_stride);
        !e.empty()) {
        return set_error(e);
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int h = p == 0 ? out_h : out_h >> subH;
        if (auto e = vsfeel_plane_range_error(
                static_cast<VkDeviceSize>(dst_stride[p]), h, d->elem_bytes,
                *d->gpu, ("output plane " + std::to_string(p)).c_str());
            !e.empty()) {
            return set_error(e);
        }
    }

    // Push descriptor layout: one whole-buffer binding per shader buffer, so
    // each dispatch rebinds its own view of the planes and nothing is
    // allocated from a descriptor pool.
    {
        const auto result = gpu_push_set_layout(*d->gpu, 4);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, 4 * sizeof(int32_t));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // Workgroup shape. One output row per warp keeps the vertical pass' tap
    // count from diverging across a warp, and a 64-wide row is one full sector
    // per warp; 16x8 is the shape the 128-invocation floor allows.
    // VSFEEL_BOX_BLK_X forces one for a sweep and refuses a width the device
    // cannot launch rather than failing in gpu_create_pipeline.
    const auto shape_ok = [&](int x, int y) {
        return d->gpu->limits.maxComputeWorkGroupSize[0] >=
                   static_cast<uint32_t>(x) &&
               d->gpu->limits.maxComputeWorkGroupSize[1] >=
                   static_cast<uint32_t>(y) &&
               d->gpu->limits.maxComputeWorkGroupInvocations >=
                   static_cast<uint32_t>(x * y);
    };
    int blk_x = shape_ok(kBlkXFull, 4) ? kBlkXFull : kBlkXFallback;
    if (const int forced = env_int("VSFEEL_BOX_BLK_X", 0); forced != 0) {
        if (forced != kBlkXFallback && forced != kBlkXFull) {
            return set_error("\"VSFEEL_BOX_BLK_X\" must be 16 or 64.");
        }
        const int forced_y = forced == kBlkXFull ? 4 : 8;
        if (!shape_ok(forced, forced_y)) {
            return set_error(
                "this device cannot launch a " + std::to_string(forced) + "x" +
                std::to_string(forced_y) + " workgroup (" +
                std::to_string(d->gpu->limits.maxComputeWorkGroupInvocations) +
                " invocations, " +
                std::to_string(d->gpu->limits.maxComputeWorkGroupSize[0]) +
                "x" +
                std::to_string(d->gpu->limits.maxComputeWorkGroupSize[1]) +
                " workgroup); \"VSFEEL_BOX_BLK_X\" must be 16 here.");
        }
        blk_x = forced;
    }
    d->blk_x = blk_x;
    d->blk_y = blk_x == kBlkXFull ? 4 : 8;
    if (vsfeel_device_info_enabled()) {
        // The shape is invisible in the pixels, so the banner is where a test
        // (and a device probe) pins it.
        fprintf(stderr, "[box] shape=%dx%d\n", d->blk_x, d->blk_y);
    }

    const uint32_t * vert_code = nullptr;
    size_t vert_size = 0;
    const uint32_t * horiz_code = nullptr;
    size_t horiz_size = 0;
    // Plain assignments rather than ternaries: the shader-limits gate resolves
    // a module from the symbols assigned to the variable a helper call passes,
    // and it cannot follow a ternary. The workgroup's x stays "dependent" there
    // (it is a runtime choice, like the other filters' block sizes), while y and
    // the LDS bound are still compared.
    const bool full = d->blk_x == kBlkXFull;
    if (d->half) {
        if (full) {
            vert_code = box_f16_vert_w64_spv;
            vert_size = box_f16_vert_w64_spv_size;
            horiz_code = box_f16_horiz_w64_spv;
            horiz_size = box_f16_horiz_w64_spv_size;
        } else {
            vert_code = box_f16_vert_spv;
            vert_size = box_f16_vert_spv_size;
            horiz_code = box_f16_horiz_spv;
            horiz_size = box_f16_horiz_spv_size;
        }
    } else if (d->bits == 16) {
        if (full) {
            vert_code = box_u16_vert_w64_spv;
            vert_size = box_u16_vert_w64_spv_size;
            horiz_code = box_u16_horiz_w64_spv;
            horiz_size = box_u16_horiz_w64_spv_size;
        } else {
            vert_code = box_u16_vert_spv;
            vert_size = box_u16_vert_spv_size;
            horiz_code = box_u16_horiz_spv;
            horiz_size = box_u16_horiz_spv_size;
        }
    } else {
        if (full) {
            vert_code = box_f32_vert_w64_spv;
            vert_size = box_f32_vert_w64_spv_size;
            horiz_code = box_f32_horiz_w64_spv;
            horiz_size = box_f32_horiz_w64_spv_size;
        } else {
            vert_code = box_f32_vert_spv;
            vert_size = box_f32_vert_spv_size;
            horiz_code = box_f32_horiz_spv;
            horiz_size = box_f32_horiz_spv_size;
        }
    }

    const uint32_t max_grid_x = d->gpu->limits.maxComputeWorkGroupCount[0];
    const uint32_t max_grid_y = d->gpu->limits.maxComputeWorkGroupCount[1];

    auto & planes = d->planes;
    VkDeviceSize mid_total = 0;

    for (int plane = 0; plane < fmt.numPlanes; ++plane) {
        BoxPlaneConfig & cfg = planes[plane];

        const int plane_src_w = geom[plane].src_w;
        const int plane_src_h = geom[plane].src_h;
        const int plane_dst_w = geom[plane].dst_w;
        const int plane_dst_h = geom[plane].dst_h;

        cfg.src_w = plane_src_w;
        cfg.dst_w = plane_dst_w;
        cfg.dst_h = plane_dst_h;
        cfg.src_stride = src_stride[plane];
        cfg.dst_stride = dst_stride[plane];
        // With the width unchanged the vertical pass' output cell is the
        // destination cell: the same pitch, and store_mid/store_dst are the
        // same rounding for every io type, so it can write dst directly instead
        // of the scratch a horizontal copy would read back. That makes the
        // vertical the copy pass for an identity plane; only a width-changing
        // one can skip it, and its horizontal pass reads the source instead.
        const bool width_same =
            plane_dst_w == plane_src_w && cfg.src_stride == cfg.dst_stride;
        cfg.run_vert = plane_dst_h != plane_src_h || width_same;
        cfg.run_horiz = !width_same;

        // The kernel addresses the plane through signed 32-bit element
        // offsets; reject a plane whose last element would not fit rather than
        // letting it wrap and read outside the buffer.
        const int64_t last =
            static_cast<int64_t>(plane_src_h - 1) * cfg.src_stride +
            plane_src_w - 1;
        const int64_t last_dst =
            static_cast<int64_t>(plane_dst_h - 1) * cfg.dst_stride +
            plane_dst_w - 1;
        if (last > INT32_MAX || last_dst > INT32_MAX) {
            return set_error(
                "plane " + std::to_string(plane) +
                " is too large for the kernel's 32-bit addressing");
        }

        // The scratch is SRC_W wide (so the horizontal pass reads contiguous
        // taps) and DST_H tall, at the source plane's pitch; a plane that skips
        // either pass writes or reads a real plane and needs none.
        if (cfg.run_vert && cfg.run_horiz) {
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(plane_dst_h) *
                                       cfg.src_stride * d->elem_bytes;
            const VkDeviceSize off = align32(mid_total);
            const int64_t last_mid =
                static_cast<int64_t>(off / d->elem_bytes) +
                static_cast<int64_t>(plane_dst_h) * cfg.src_stride;
            if (last_mid > INT32_MAX) {
                return set_error(
                    "plane " + std::to_string(plane) +
                    " scratch overflows the kernel's 32-bit addressing");
            }
            cfg.mid_elem = static_cast<uint32_t>(off / d->elem_bytes);
            mid_total = align32(off + bytes);
        }

        // 64-bit: a width/height near INT32_MAX would otherwise overflow the
        // additions before the quotient widens, and a wrapped grid could pass
        // the `over` test and be dispatched.
        const int64_t v_x = (plane_src_w + d->blk_x - 1) / d->blk_x;
        const int64_t v_y = (plane_dst_h + d->blk_y - 1) / d->blk_y;
        const int64_t h_x = (plane_dst_w + d->blk_x - 1) / d->blk_x;
        const int64_t h_y = (plane_dst_h + d->blk_y - 1) / d->blk_y;
        // A 2D grid cannot fold an over-wide plane into Y: refuse it instead
        // of dispatching a clamped grid that leaves pixels unwritten.
        const auto over = [&](int64_t gx, int64_t gy,
                              const char * what) -> std::optional<std::string> {
            if (gx <= max_grid_x && gy <= max_grid_y) {
                return std::nullopt;
            }
            return "plane " + std::to_string(plane) + "'s " + what +
                   " needs a " + std::to_string(gx) + "x" + std::to_string(gy) +
                   " workgroup grid, more than this device can dispatch (" +
                   std::to_string(max_grid_x) + "x" +
                   std::to_string(max_grid_y) + ")";
        };
        if (cfg.run_horiz) {
            if (auto e = over(h_x, h_y, "horizontal pass")) {
                return set_error(*e);
            }
        }
        if (cfg.run_vert) {
            if (auto e = over(v_x, v_y, "vertical pass")) {
                return set_error(*e);
            }
        }
        cfg.v_grid_x = static_cast<uint32_t>(v_x);
        cfg.v_grid_y = static_cast<uint32_t>(v_y);
        cfg.h_grid_x = static_cast<uint32_t>(h_x);
        cfg.h_grid_y = static_cast<uint32_t>(h_y);

        BoxSpecData spec { .src_w = cfg.src_w,
                           .dst_w = cfg.dst_w,
                           .dst_h = cfg.dst_h,
                           .src_stride = cfg.src_stride,
                           .dst_stride = cfg.dst_stride,
                           .mirror = y_mirror[plane] };

        if (cfg.run_vert) {
            const auto result =
                create_pipeline(*d->gpu, d->pipeline_layout, vert_code,
                                vert_size, spec, d->blk_x, d->blk_y);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            cfg.v_pipeline = std::get<VkPipeline>(result);
        }
        if (cfg.run_horiz) {
            spec.mirror = x_mirror[plane];
            const auto result =
                create_pipeline(*d->gpu, d->pipeline_layout, horiz_code,
                                horiz_size, spec, d->blk_x, d->blk_y);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            cfg.h_pipeline = std::get<VkPipeline>(result);
        }
    }
    d->mid_total = mid_total;
    // The packed two-pass scratch is allocated per frame; a pure horizontal
    // scale leaves it zero. A device that cannot bind it must fail at creation.
    if (mid_total > 0) {
        if (auto e = vsfeel_frame_scratch_error(mid_total, *d->gpu,
                                                "the two-pass scratch");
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

    BoxData * data = d.release();

    // A spatial filter, so the strict-spatial request pattern is the honest
    // declaration.
    VSFilterDependency deps[1] = { { data->node, rpStrictSpatial } };

    // ffGPUOutput: the frames this filter returns live in VRAM and carry their
    // own producer pairs, so the core never downloads them for a consumer that
    // does not need host pixels.
    VSNode * result = vsapi->createVideoFilterEx2(
        "Box", &data->out_vi, BoxGetFrame, BoxFree, fmParallel, ffGPUOutput,
        deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("Box", -1, "filter creation failed",
                           data->gpu.get());
        BoxFree(data, core, vsapi);
        vsapi->mapSetError(out, "Box: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_box(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Box",
                             "clip:vnode:gpu;"
                             "width:int:opt;"
                             "height:int:opt;"
                             "device_id:int:opt;"
                             "num_streams:int:opt;",
                             "clip:vnode:gpu;", BoxCreate, nullptr, plugin);
}
