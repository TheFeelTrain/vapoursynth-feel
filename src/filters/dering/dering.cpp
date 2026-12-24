#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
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
// vsdehalo.hq_dering in one submission; dering.comp describes the passes. With
// a ring mask from the user only FILTER runs.

constexpr uint32_t kBindings = 7;
constexpr int kLanes = 128;
constexpr int kJoinLanes = 64;
constexpr int kMaskColumns = kLanes - 4;
constexpr int kRows = 32;       // of a word
constexpr int kFilterWords = 2; // that a group of FILTER is high
constexpr int kRuns = 16;       // of marks in 32 rows, at most
constexpr int kReach = 7;       // of the filter, in samples
constexpr int kMaxReach = 15;   // of the ring
constexpr int kMaxInflate = 7;  // its counts have to fit in a byte
constexpr int kMaxShrink = 16;  // twice the steps

enum DeringInput { kClip, kSmooth, kRing, kRef, kInputs };
enum DeringKernel { kMask, kJoin, kFilter, kKernels };

struct DeringSpec {
    int32_t width, height, mode;
    VkBool32 chroma; // float samples from -0.5 to 0.5
    int32_t bits;
    VkBool32 smooth, ring, ref;
    float gain, edge;
    int32_t expand, inflate;
    VkBool32 soft;
    int32_t shrink;
    VkBool32 inside, expression;

    bool operator==(const DeringSpec &) const = default;
};

struct DeringPush {
    int32_t src_stride, dst_stride, smooth_stride, ring_stride, ref_stride;
    std::array<float, 3> dark, bright;
};

struct DeringPlane {
    bool process {};
    DeringSpec spec {};
    float dark {}, bright {}; // of 255
    float elast {};
    std::array<uint32_t, kKernels> grid_x {}, grid_y {};
    VkDeviceSize word_bytes {}, root_bytes {}; // per-frame scratch
    std::array<VkPipeline, kKernels> pipelines {};
};

struct DeringData {
    std::array<VSNode *, kInputs> nodes {};
    const VSVideoInfo * vi {};

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<DeringPlane, 3> planes {};
    std::vector<VkPipeline> pipelines;
    VSGPUExecPool * pool {};

    ~DeringData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and buffers below are safe to destroy afterwards.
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
    }
};

// The least square of a gradient whose length, as EdgeMasks stores it, reaches
// `threshold`. So the kernel needs no root and no rounding of its own. A length
// rounds up to `limit` from halfway between it and the float before it.
static float least_square(float threshold, bool whole) {
    const float limit = whole ? std::ceil(threshold) - 0.5f : threshold;
    const double halfway =
        (static_cast<double>(std::nextafter(limit, 0.0f)) + limit) / 2.0;
    const double square = halfway * halfway;
    const float nearest = static_cast<float>(square);
    return std::max(
        nearest < square ? std::nextafter(nearest, FLT_MAX) : nearest, FLT_MIN);
}

// LimitFilter's two limits in the clip's scale, and 1 over their difference. It
// scales a threshold in single precision, by a factor that it works out first, and
// rounds it to a whole code. At 8 bits it takes it as it is.
static std::array<float, 3> limits(float threshold, float elast,
                                   const VSVideoFormat & fmt, bool full) {
    float low = threshold;
    if (fmt.sampleType == stFloat) {
        low *= 1.0f / 255.0f;
    } else if (fmt.bitsPerSample > 8) {
        const float peak = static_cast<float>((1 << fmt.bitsPerSample) - 1);
        const float factor =
            full ? peak / 255.0f
                 : static_cast<float>(1 << (fmt.bitsPerSample - 8));
        low = std::min(std::round(low * factor), peak);
    }
    const float high = low * elast;
    return { low, high, high > low ? 1.0f / (high - low) : 0.0f };
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

// The frame's _Range property. A missing one is full on RGB, else limited.
static bool full_range(const VSFrame * frame, const VSVideoFormat & fmt,
                       const VSAPI * vsapi) {
    int error = 0;
    const VSMap * props = vsapi->getFramePropertiesRO(frame);
    const int64_t range = vsapi->mapGetInt(props, "_Range", 0, &error);
    return error ? fmt.colorFamily == cfRGB : range != 0;
}

static const VSFrame * VS_CC DeringGetFrame(int n, int activationReason,
                                            void * instanceData,
                                            [[maybe_unused]] void ** frameData,
                                            VSFrameContext * frameCtx,
                                            VSCore * core,
                                            const VSAPI * vsapi) {

    const DeringData * d = static_cast<const DeringData *>(instanceData);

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

    std::array<const VSFrame *, kInputs> in {};
    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    const auto free_inputs = [&] {
        for (const VSFrame * frame : in) {
            vsapi->freeFrame(frame);
        }
    };
    const auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error("HQDering", n, message, d->gpu.get());
        vsapi->setFilterError(("HQDering: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        free_inputs();
        return nullptr;
    };
    for (int i = 0; i < kInputs; ++i) {
        if (!d->nodes[i]) {
            continue;
        }
        in[i] = vsfeel_get_frame(vsapi, n, d->nodes[i], frameCtx, "HQDering",
                                 "an input frame could not be fetched",
                                 d->gpu.get());
        if (!in[i]) {
            free_inputs();
            return nullptr;
        }
    }

    // An unprocessed plane is shared from the source frame.
    const VSFrame * src = in[kClip];
    const bool full = full_range(src, d->vi->format, vsapi);
    const int planes = d->vi->format.numPlanes;
    const std::array<int, 3> numbers { 0, 1, 2 };
    std::array<const VSFrame *, 3> copied {};
    for (int p = 0; p < planes; ++p) {
        copied[p] = d->planes[p].process ? nullptr : src;
    }
    dst =
        std::ranges::none_of(copied, [](auto * f) { return f != nullptr; })
            ? d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                            d->vi->height, src, core)
            : vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height,
                                    copied.data(), numbers.data(), src, core);

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    char errbuf[512] {};
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    std::array<std::array<VkBuffer, kBindings>, 3> buffers {};
    std::array<DeringPush, 3> push {};
    for (int p = 0; p < planes; ++p) {
        const DeringPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        const auto stride = [&](const VSFrame * frame, int q) {
            return static_cast<int32_t>(vsapi->getStride(frame, q) /
                                        d->vi->format.bytesPerSample);
        };
        std::array<VkBuffer, kInputs> inputs {};
        std::array<int32_t, kInputs> strides {};
        for (int i = 0; i < kInputs; ++i) {
            const VSFrame * frame = in[i] ? in[i] : src;
            const int q =
                std::min(p, vsapi->getVideoFrameFormat(frame)->numPlanes - 1);
            VSVulkanPlaneInfo info {};
            if (d->gpu->api->getGPUPlane(frame, q, &info)) {
                return fail("an input frame is not GPU resident");
            }
            inputs[i] = info.buffer;
            strides[i] = stride(frame, q);
        }
        VSVulkanPlaneInfo out {};
        if (d->gpu->api->getGPUPlane(dst, p, &out)) {
            return fail("the output frame is not GPU resident");
        }
        GpuBuffer words {};
        GpuBuffer roots {};
        for (const auto & [buffer, bytes] :
             { std::pair { &words, plane.word_bytes },
               { &roots, plane.root_bytes } }) {
            if (d->nodes[kRing]) {
                break;
            }
            if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, bytes, *buffer);
                !e.empty()) {
                return fail("scratch buffer: " + e);
            }
        }
        // Without the first passes, FILTER has no use for their buffers.
        const bool own = words.buffer != VK_NULL_HANDLE;
        buffers[p] = { inputs[kClip],
                       out.buffer,
                       own ? words.buffer : inputs[kClip],
                       own ? roots.buffer : inputs[kClip],
                       inputs[kSmooth],
                       inputs[kRing],
                       inputs[kRef] };
        push[p] = {
            .src_stride = strides[kClip],
            .dst_stride = stride(dst, p),
            .smooth_stride = strides[kSmooth],
            .ring_stride = strides[kRing],
            .ref_stride = strides[kRef],
            .dark = limits(plane.dark, plane.elast, d->vi->format, full),
            .bright = limits(plane.bright, plane.elast, d->vi->format, full)
        };
    }

    for (int k = d->nodes[kRing] ? kFilter : kMask; k < kKernels; ++k) {
        for (int p = 0; p < planes; ++p) {
            const DeringPlane & plane = d->planes[p];
            if (!plane.process) {
                continue;
            }
            gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout,
                             buffers[p].data(), kBindings);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push[p],
                               sizeof(push[p]));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          plane.pipelines[k]);
            d->gpu->vk->vkCmdDispatch(cmd, plane.grid_x[k], plane.grid_y[k], 1);
        }
        if (k != kFilter) {
            gpu_barrier(*d->gpu, cmd);
        }
    }

    for (const VSFrame * frame : in) {
        if (frame) {
            d->gpu->api->gpuExecReadsFrame(ctx, frame);
        }
    }
    for (int p = 0; p < planes; ++p) {
        if (d->planes[p].process) {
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
    free_inputs();
    return dst;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC DeringFree(void * instanceData,
                             [[maybe_unused]] VSCore * core,
                             const VSAPI * vsapi) {
    DeringData * d = static_cast<DeringData *>(instanceData);
    for (VSNode * node : d->nodes) {
        vsapi->freeNode(node);
    }
    delete d;
}

// std.MaskedMerge fits a gray mask to the chroma, by the chroma location of the
// frame. White merged into black with it is that mask. This runs on the CPU: its
// GPU version rounds up to one code differently. Replaces `mask`, or returns an
// error.
static std::string fit_mask_to_chroma(VSNode *& mask, VSNode * clip,
                                      VSCore * core, const VSAPI * vsapi) {
    const VSVideoInfo & vi = *vsapi->getVideoInfo(clip);
    const VSVideoFormat & fmt = vi.format;
    std::string error;
    VSMap * args = vsapi->createMap();
    const auto call = [&](const char * function) -> VSNode * {
        if (!error.empty()) {
            return nullptr;
        }
        VSMap * result = vsapi->invoke(
            vsapi->getPluginByID(VSH_STD_PLUGIN_ID, core), function, args);
        vsapi->clearMap(args);
        if (const char * message = vsapi->mapGetError(result)) {
            error = message;
        }
        int missing = 0;
        VSNode * node = vsapi->mapGetNode(result, "clip", 0, &missing);
        vsapi->freeMap(result);
        return node;
    };
    const auto give = [&](const char * key, VSNode * node) {
        if (node) {
            vsapi->mapConsumeNode(args, key, node, maReplace);
        }
    };
    const auto blank = [&](double value) {
        vsapi->mapSetInt(args, "width", vi.width, maReplace);
        vsapi->mapSetInt(args, "height", vi.height, maReplace);
        vsapi->mapSetInt(args, "format",
                         vsapi->queryVideoFormatID(
                             fmt.colorFamily, fmt.sampleType, fmt.bitsPerSample,
                             fmt.subSamplingW, fmt.subSamplingH, core),
                         maReplace);
        vsapi->mapSetInt(args, "length", vi.numFrames, maReplace);
        vsapi->mapSetInt(args, "keep", 1, maReplace);
        for (int p = 0; p < fmt.numPlanes; ++p) {
            vsapi->mapSetFloat(args, "color", value, maAppend);
        }
        give("clip", call("BlankClip"));
        vsapi->mapSetNode(args, "prop_src", clip, maReplace);
        vsapi->mapSetData(args, "props", "_ChromaLocation", -1, dtUtf8,
                          maReplace);
        return call("CopyFrameProps");
    };
    VSNode * black = blank(0.0);
    VSNode * white =
        blank(fmt.sampleType == stInteger ? (1 << fmt.bitsPerSample) - 1 : 1.0);
    give("clip", mask);
    mask = call("GPUDownload");
    give("clipa", black);
    give("clipb", white);
    give("mask", mask);
    mask = call("MaskedMerge");
    give("clip", mask);
    mask = call("GPUUpload");
    vsapi->freeMap(args);
    return error;
}

static void VS_CC DeringCreate(const VSMap * in, VSMap * out,
                               [[maybe_unused]] void * userData, VSCore * core,
                               const VSAPI * vsapi) {

    auto d { std::make_unique<DeringData>() };
    constexpr std::array<const char *, kInputs> names { "clip", "smooth",
                                                        "ringmask", "ref" };
    int error = 0;
    for (int i = 0; i < kInputs; ++i) {
        d->nodes[i] = vsapi->mapGetNode(in, names[i], 0, &error);
    }
    d->vi = vsapi->getVideoInfo(d->nodes[kClip]);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("HQDering", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("HQDering: " + error_message).c_str());
        for (VSNode * node : d->nodes) {
            vsapi->freeNode(node);
        }
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error(
            "input must have a constant format and positive dimensions.");
    }
    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool whole = fmt.sampleType == stInteger;
    if (bits > 16 && (whole || bits != 32)) {
        return set_error("input bitdepth must be 8 to 16-bit integer, f16 or "
                         "f32 (16/32-bit float).");
    }
    uint32_t selected = 1; // the luma
    if (vsapi->mapNumElements(in, "planes") > 0) {
        const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
        if (std::holds_alternative<std::string>(parsed)) {
            return set_error(std::get<std::string>(parsed));
        }
        selected = std::get<uint32_t>(parsed);
    }

    for (int i = kSmooth; i < kInputs; ++i) {
        if (!d->nodes[i]) {
            continue;
        }
        const VSVideoInfo * vi = vsapi->getVideoInfo(d->nodes[i]);
        // As in std.MaskedMerge, a gray mask counts for all planes, and the last
        // frame of a shorter one is repeated.
        const bool gray = vi->format.colorFamily == cfGray &&
                          vi->format.sampleType == fmt.sampleType &&
                          vi->format.bitsPerSample == bits &&
                          (i == kRing || selected == 1);
        if (vi->width != d->vi->width || vi->height != d->vi->height ||
            (!gray && !vsh::isSameVideoFormat(&vi->format, &fmt)) ||
            (i != kRing && vi->numFrames != d->vi->numFrames)) {
            return set_error("\""s + names[i] +
                             "\" must match \"clip\" in format, dimensions and "
                             "frame count.");
        }
    }

    const auto get_int = [&](const char * name, int fallback) {
        const int v = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? fallback : v;
    };
    // Up to three values from 0 to `most`. An absent one repeats the one before.
    std::string list_error;
    const auto get_list = [&](const char * name, std::array<double, 3> v,
                              double most) {
        const int count = vsapi->mapNumElements(in, name);
        for (int i = 0; i < 3 && count > 0; ++i) {
            v[i] = vsapi->mapGetFloat(in, name, std::min(i, count - 1), &error);
        }
        if (count > 3 || !std::ranges::all_of(v, [most](double x) {
                return x >= 0.0 && x <= most;
            })) {
            list_error = "\""s + name +
                         "\" takes up to three values from 0 to " +
                         std::to_string(static_cast<int>(most)) + ".";
        }
        return v;
    };
    const int expand = get_int("mrad", 1);
    const int inflate = get_int("msmooth", 1);
    const int shrink = get_int("minp", 1);
    const bool inside = get_int("incedge", 0) != 0;
    if (expand < 0 || inflate < 1 || inflate > kMaxInflate ||
        expand + inflate > kMaxReach) {
        return set_error("\"mrad\" must be 0 or more, \"msmooth\" 1 to " +
                         std::to_string(kMaxInflate) + ", and both together " +
                         std::to_string(kMaxReach) + " at most.");
    }
    if (shrink < 0 || shrink > kMaxShrink) {
        return set_error("\"minp\" must be between 0 and " +
                         std::to_string(kMaxShrink) + ".");
    }

    const std::array dark = get_list("dark_thr", { 12.0, 12.0, 12.0 }, 255.0);
    const std::array bright = get_list(
        "bright_thr", { dark[0] / 4.0, dark[1] / 4.0, dark[2] / 4.0 }, 255.0);
    const std::array elast = get_list("elast", { 2.0, 2.0, 2.0 }, 65535.0);
    if (!list_error.empty()) {
        return set_error(list_error);
    }
    const auto get_float = [&](const char * name, double fallback) {
        const double v = vsapi->mapGetFloat(in, name, 0, &error);
        return error ? fallback : v;
    };
    const double mthr = get_float("mthr", 60.0);
    const float contra = static_cast<float>(get_float("contra", 1.4));
    if (!std::isfinite(mthr) || !std::isfinite(contra)) {
        return set_error("\"mthr\" and \"contra\" must be finite.");
    }
    // The weakest edge that counts, on the scale of the mask. No edge at all is 0.
    double edge = std::max(mthr * (1.0 / 255.0), 0.0);
    if (whole) {
        const double peak = (1 << bits) - 1;
        edge = std::clamp(std::nearbyint(edge * peak), 1.0, peak);
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    if (d->nodes[kRing] && fmt.subSamplingW + fmt.subSamplingH > 0 &&
        selected > 1 &&
        vsapi->getVideoInfo(d->nodes[kRing])->format.numPlanes == 1) {
        if (auto e = fit_mask_to_chroma(d->nodes[kRing], d->nodes[kClip], core,
                                        vsapi);
            !e.empty()) {
            return set_error(e);
        }
    }
    int strides[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      fmt.bytesPerSample, strides);
        !e.empty()) {
        return set_error(e);
    }

    // One mode above zsmooth's, and vs-jetpack uses expressions for all planes.
    std::array<int, 3> modes { 24 };
    bool expression = false;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int mode = vsapi->mapGetIntSaturated(in, "drrep", p, &error);
        modes[p] = error ? modes[std::max(p - 1, 0)] : mode;
        d->planes[p].process = (selected >> p & 1) != 0;
        if (!d->planes[p].process) {
            continue;
        }
        if (modes[p] < 0 || modes[p] > 28 || modes[p] == 25) {
            return set_error("\"drrep\" must be 0 to 24 or 26 to 28.");
        }
        expression |= modes[p] > 24;
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        DeringPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        const int w = d->vi->width >> (p > 0 ? fmt.subSamplingW : 0);
        const int h = d->vi->height >> (p > 0 ? fmt.subSamplingH : 0);
        if (std::min(w, h) < kMaxReach + 1) {
            return set_error("a plane needs at least " +
                             std::to_string(kMaxReach + 1) +
                             " samples each way.");
        }
        plane.spec = {
            .width = w,
            .height = h,
            .mode = modes[p],
            .chroma = !whole && fmt.colorFamily == cfYUV && p > 0,
            .bits = bits,
            .smooth = d->nodes[kSmooth] != nullptr,
            .ring = d->nodes[kRing] != nullptr,
            .ref = d->nodes[kRef] != nullptr,
            // Expr multiplies its two constants first.
            .gain = 2.49f * contra,
            .edge = least_square(static_cast<float>(edge), whole),
            .expand = expand,
            .inflate = inflate,
            .soft = shrink % 2 != 0,
            .shrink = (shrink + 1) / 2,
            .inside = inside,
            .expression = expression,
        };
        plane.dark = static_cast<float>(dark[p]);
        plane.bright = static_cast<float>(bright[p]);
        plane.elast = static_cast<float>(elast[p]);
        const int outer = expand + inflate;
        const int inner = plane.spec.shrink + shrink % 2;
        const int halo = std::max({ kReach, outer, inner });
        const auto groups = [w](int columns) {
            return static_cast<uint32_t>((w + columns - 1) / columns);
        };
        plane.grid_x = { groups(kMaskColumns), groups(kJoinLanes),
                         groups(kLanes - 2 * halo) };
        const uint32_t words = static_cast<uint32_t>((h + kRows - 1) / kRows);
        plane.grid_y = { words, words,
                         (words + kFilterWords - 1) / kFilterWords };
        const VkDeviceSize count = static_cast<VkDeviceSize>(w) * words;
        plane.word_bytes = count * 8;
        plane.root_bytes = (count * kRuns + 1) * 4;
        for (const std::string & e :
             { vsfeel_plane_range_error(strides[p > 0 ? 1 : 0], h,
                                        fmt.bytesPerSample, *d->gpu, "a plane"),
               vsfeel_frame_scratch_error(plane.root_bytes, *d->gpu,
                                          "the scratch") }) {
            if (!e.empty()) {
                return set_error(e);
            }
        }
        const auto & limits = d->gpu->limits.maxComputeWorkGroupCount;
        const uint32_t columns = std::ranges::max(plane.grid_x);
        if (columns > limits[0] || words > limits[1]) {
            return set_error("needs a " + std::to_string(columns) + "x" +
                             std::to_string(words) +
                             " workgroup grid, more than this device can "
                             "dispatch (" +
                             std::to_string(limits[0]) + "x" +
                             std::to_string(limits[1]) + ").");
        }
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
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(DeringPush));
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
    constexpr GpuWorkgroup join { .x = kJoinLanes };
    constexpr GpuWorkgroup mask { .x = kLanes, .shared_bytes = 18444 };
    constexpr GpuWorkgroup float_mask { .x = kLanes, .shared_bytes = 27668 };
    constexpr GpuWorkgroup filter { .x = kLanes, .shared_bytes = 26824 };
    const std::array<std::array<Kernel, 2>, 4> plane_kernels {
        std::array<Kernel, 2> {
            { { dering_u8_mask_spv, dering_u8_mask_spv_size, mask },
              { dering_u8_filter_spv, dering_u8_filter_spv_size, filter } } },
        std::array<Kernel, 2> {
            { { dering_u16_mask_spv, dering_u16_mask_spv_size, mask },
              { dering_u16_filter_spv, dering_u16_filter_spv_size, filter } } },
        std::array<Kernel, 2> {
            { { dering_f16_mask_spv, dering_f16_mask_spv_size, float_mask },
              { dering_f16_filter_spv, dering_f16_filter_spv_size, filter } } },
        std::array<Kernel, 2> {
            { { dering_f32_mask_spv, dering_f32_mask_spv_size, float_mask },
              { dering_f32_filter_spv, dering_f32_filter_spv_size, filter } } }
    };
    const auto & own = plane_kernels[bits == 8    ? 0
                                     : whole      ? 1
                                     : bits == 16 ? 2
                                                  : 3];
    const std::array<Kernel, kKernels> kernels {
        { own[0], { dering_join_spv, dering_join_spv_size, join }, own[1] }
    };
    std::array<VkSpecializationMapEntry, sizeof(DeringSpec) / 4> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        DeringPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        // Planes that agree in every compile-time value share their kernels.
        auto * const same = std::ranges::find_if(
            d->planes.begin(), d->planes.begin() + p, [&](const auto & other) {
                return other.process && other.spec == plane.spec;
            });
        if (same != d->planes.begin() + p) {
            plane.pipelines = same->pipelines;
            continue;
        }
        for (int k = d->nodes[kRing] ? kFilter : kMask; k < kKernels; ++k) {
            const Kernel & kernel = kernels[k];
            const auto result = gpu_create_pipeline(
                *d->gpu, kernel.code, kernel.size, d->pipeline_layout,
                entries.data(), &plane.spec,
                static_cast<uint32_t>(entries.size()), sizeof(plane.spec),
                "dering", 0, kernel.workgroup);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            plane.pipelines[k] = std::get<VkPipeline>(result);
            d->pipelines.push_back(plane.pipelines[k]);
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
    DeringData * data = d.release();
    std::vector<VSFilterDependency> deps;
    for (VSNode * node : data->nodes) {
        if (node) {
            const bool repeats =
                vsapi->getVideoInfo(node)->numFrames < data->vi->numFrames;
            deps.push_back(
                { node, repeats ? rpFrameReuseLastOnly : rpStrictSpatial });
        }
    }
    VSNode * result = vsapi->createVideoFilterEx2(
        "HQDering", data->vi, DeringGetFrame, DeringFree, fmParallel,
        ffGPUOutput, deps.data(), static_cast<int>(deps.size()), data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("HQDering", -1, "filter creation failed",
                           data->gpu.get());
        DeringFree(data, core, vsapi);
        vsapi->mapSetError(out, "HQDering: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_dering(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("HQDering",
                             "clip:vnode:gpu;"
                             "smooth:vnode:gpu:opt;"
                             "ringmask:vnode:gpu:opt;"
                             "mrad:int:opt;"
                             "msmooth:int:opt;"
                             "minp:int:opt;"
                             "mthr:float:opt;"
                             "incedge:int:opt;"
                             "contra:float:opt;"
                             "drrep:int[]:opt;"
                             "ref:vnode:gpu:opt;"
                             "dark_thr:float[]:opt;"
                             "bright_thr:float[]:opt;"
                             "elast:float[]:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", DeringCreate, nullptr, plugin);
}
