#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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
// AWarp warps a clip by a mask in one dispatch per plane, AWarpSharp makes the mask in
// the same one, see awarp.comp. More are needed if the mask's luma counts for
// subsampled chroma, as another one has to make it as small as that, and for more
// than three blurs. Masks between dispatches are in a scratch buffer.

constexpr uint32_t kBindings = 4;
constexpr int kMostBlurs = 3; // in a pass, each way
constexpr int kBlurLimit = 30;

struct AWarpSpec {
    int32_t width {}, height {}, stride {}, src_stride {};
    int32_t zoom { 1 };
    float depth_h {}, depth_v {};
    VkBool32 shared {};
    int32_t bits {};
    int32_t shrink_h { 1 }, shrink_v { 1 };
    int32_t from {}, to {};
    VkBool32 edges {};
    float limit {};
    int32_t across {}, down {};
    VkBool32 warps { VK_TRUE }, keeps {};
};

struct AWarpPass {
    VkPipeline pipeline {};
    uint32_t grid_x {}, grid_y {};
    int plane {};      // that it makes, or one of that size
    int mask_plane {}; // that it reads, of the mask or of the clip without one
    bool warps {}, reads_scratch {}, writes_scratch {};
};

struct AWarpData {
    const char * name {};
    std::array<VSNode *, 2> nodes {}; // the clip and the mask, if there is one
    const VSVideoInfo * vi {};        // of the output, and so of the mask
    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::vector<VkPipeline> pipelines;
    std::vector<AWarpPass> passes;  // in their order
    bool shrinks {};                // the mask vertically
    std::array<bool, 3> process {}; // the others are copied
    VkDeviceSize scratch_bytes {};  // per frame
    VSGPUExecPool * pool {};

    ~AWarpData() {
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
    }
};

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * VS_CC AWarpGetFrame(int n, int activationReason,
                                           void * instanceData,
                                           [[maybe_unused]] void ** frameData,
                                           VSFrameContext * frameCtx,
                                           VSCore * core, const VSAPI * vsapi) {

    const AWarpData * d = static_cast<const AWarpData *>(instanceData);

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
        in[i] = vsfeel_get_frame(vsapi, n, d->nodes[i], frameCtx, d->name,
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
        vsfeel_trace_error(d->name, n, message, d->gpu.get());
        vsapi->setFilterError((d->name + ": "s + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        free_inputs();
        return nullptr;
    };

    const float phase = vsfeel_chroma_phase(src, vsapi);
    if (d->shrinks && phase < 0.0f) {
        return fail(
            "the chroma of interlaced frames is not supported, separate "
            "the fields first.");
    }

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
    GpuBuffer scratch {};
    if (d->scratch_bytes > 0) {
        if (auto e =
                gpu_frame_buffer(*d->gpu, core, ctx, d->scratch_bytes, scratch);
            !e.empty()) {
            return fail("scratch buffer: " + e);
        }
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &phase, sizeof(phase));
    const VSFrame * mask = in[1] ? in[1] : src;
    bool written = false, read = false; // the scratch, since the last barrier
    for (const AWarpPass & pass : d->passes) {
        if ((pass.reads_scratch && written) ||
            (pass.writes_scratch && (written || read))) {
            gpu_barrier(*d->gpu, cmd);
            written = read = false;
        }
        written |= pass.writes_scratch;
        read |= pass.reads_scratch;

        const std::array<std::pair<const VSFrame *, int>, 3> planes {
            { { src, pass.plane },
              { dst, pass.plane },
              { mask, pass.mask_plane } }
        };
        VkBuffer buffers[kBindings] {};
        for (size_t i = 0; i < planes.size(); ++i) {
            VSVulkanPlaneInfo info {};
            if (d->gpu->api->getGPUPlane(planes[i].first, planes[i].second,
                                         &info)) {
                return fail("a frame is not GPU resident");
            }
            buffers[i] = info.buffer;
        }
        // Every binding needs a buffer, also where a pass has no use for it.
        buffers[3] = scratch.buffer ? scratch.buffer : buffers[2];
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, kBindings);
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pass.pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, pass.grid_x, pass.grid_y, 1);
        if (pass.warps) {
            d->gpu->api->gpuExecWritesPlane(ctx, dst, pass.plane);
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

static void VS_CC AWarpFree(void * instanceData, [[maybe_unused]] VSCore * core,
                            const VSAPI * vsapi) {
    AWarpData * d = static_cast<AWarpData *>(instanceData);
    for (VSNode * node : d->nodes) {
        vsapi->freeNode(node);
    }
    delete d;
}

// AWarp's two depths of every plane, each with its own default. Returns an error.
static std::string read_depths(const VSMap * in, const VSVideoFormat & fmt,
                               const VSAPI * vsapi,
                               std::array<std::array<int, 3>, 2> & depths) {
    constexpr std::array names { "depth_h", "depth_v" };
    const std::array subsampling { fmt.subSamplingW, fmt.subSamplingH };
    std::array<int, 2> given {};
    for (size_t i = 0; i < names.size(); ++i) {
        given[i] = std::max(vsapi->mapNumElements(in, names[i]), 0);
        if (given[i] > fmt.numPlanes) {
            return "\""s + names[i] +
                   "\" has more values than the clip has planes.";
        }
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        for (size_t i = 0; i < names.size(); ++i) {
            auto & depth = depths[i];
            if (p < given[i]) {
                depth[p] = vsapi->mapGetIntSaturated(in, names[i], p, nullptr);
            } else if (i == 1 && p < given[0]) {
                depth[p] = depths[0][p];
            } else {
                depth[p] = p == 0   ? 3
                           : p == 1 ? depth[0] >> subsampling[i]
                                    : depth[1];
            }
            if (depth[p] < -128 || depth[p] > 127) {
                return "\""s + names[i] + "\" must be between -128 and 127.";
            }
        }
    }
    return {};
}

// Creates passes and appends them to the filter's.
struct AWarpBuilder {
    AWarpData & d;
    std::array<VkSpecializationMapEntry, sizeof(AWarpSpec) / 4> entries {};

    explicit AWarpBuilder(AWarpData & data) : d(data) {
        for (uint32_t i = 0; i < entries.size(); ++i) {
            entries[i] = { i, 4 * i, 4 };
        }
    }

    std::string create(const uint32_t * code, size_t size,
                       const GpuWorkgroup & workgroup, const AWarpSpec & spec,
                       AWarpPass pass, int tile_x, int tile_y) {
        const int w = spec.width / spec.shrink_h;
        const int h = spec.height / spec.shrink_v;
        pass.grid_x = static_cast<uint32_t>((w + tile_x - 1) / tile_x);
        pass.grid_y = static_cast<uint32_t>((h + tile_y - 1) / tile_y);
        const auto & most = d.gpu->limits.maxComputeWorkGroupCount;
        if (pass.grid_x > most[0] || pass.grid_y > most[1]) {
            return "needs a " + std::to_string(pass.grid_x) + "x" +
                   std::to_string(pass.grid_y) +
                   " workgroup grid, more than this device can dispatch (" +
                   std::to_string(most[0]) + "x" + std::to_string(most[1]) +
                   "); reduce the frame size.";
        }
        const auto result = gpu_create_pipeline(
            *d.gpu, code, size, d.pipeline_layout, entries.data(), &spec,
            static_cast<uint32_t>(entries.size()), sizeof(spec), "awarp", 0,
            workgroup);
        if (std::holds_alternative<std::string>(result)) {
            return std::get<std::string>(result);
        }
        pass.pipeline = std::get<VkPipeline>(result);
        pass.warps = spec.warps != 0;
        d.pipelines.push_back(pass.pipeline);
        d.passes.push_back(pass);
        return {};
    }

    // The entry points of awarp.comp for the clip's samples. These are plain
    // assignments, as tools/shader_limits.py resolves a module from the symbols
    // assigned to the variable the creation helper is passed.
    [[nodiscard]] int io() const {
        const auto & fmt = d.vi->format;
        return fmt.sampleType == stFloat ? (fmt.bitsPerSample == 16 ? 2 : 3)
                                         : fmt.bitsPerSample > 8;
    }

    std::string warp(const AWarpSpec & spec, AWarpPass pass) {
        const uint32_t * code = awarp_u8_spv;
        size_t size = awarp_u8_spv_size;
        if (io() == 1) {
            code = awarp_u16_spv;
            size = awarp_u16_spv_size;
        } else if (io() == 2) {
            code = awarp_f16_spv;
            size = awarp_f16_spv_size;
        } else if (io() == 3) {
            code = awarp_f32_spv;
            size = awarp_f32_spv_size;
        }
        const GpuWorkgroup workgroup { .x = 16, .y = 8 };
        pass.reads_scratch = spec.shared != 0;
        return create(code, size, workgroup, spec, pass, 16, 16);
    }

    std::string shrink(AWarpSpec spec, AWarpPass pass) {
        const uint32_t * shrink_code = awarp_shrink_u8_spv;
        size_t shrink_size = awarp_shrink_u8_spv_size;
        if (io() == 1) {
            shrink_code = awarp_shrink_u16_spv;
            shrink_size = awarp_shrink_u16_spv_size;
        } else if (io() == 2) {
            shrink_code = awarp_shrink_f16_spv;
            shrink_size = awarp_shrink_f16_spv_size;
        } else if (io() == 3) {
            shrink_code = awarp_shrink_f32_spv;
            shrink_size = awarp_shrink_f32_spv_size;
        }
        const GpuWorkgroup shrink_group { .x = 16, .y = 8 };
        spec.warps = VK_FALSE;
        pass.reads_scratch = spec.shared != 0;
        pass.writes_scratch = true;
        return create(shrink_code, shrink_size, shrink_group, spec, pass, 16,
                      8);
    }

    std::string sharp(const AWarpSpec & spec, AWarpPass pass) {
        const uint32_t * sharp_code = awarp_sharp_u8_spv;
        size_t sharp_size = awarp_sharp_u8_spv_size;
        if (io() == 1) {
            sharp_code = awarp_sharp_u16_spv;
            sharp_size = awarp_sharp_u16_spv_size;
        } else if (io() == 2) {
            sharp_code = awarp_sharp_f16_spv;
            sharp_size = awarp_sharp_f16_spv_size;
        } else if (io() == 3) {
            sharp_code = awarp_sharp_f32_spv;
            sharp_size = awarp_sharp_f32_spv_size;
        }
        const GpuWorkgroup sharp_group { .x = 128, .shared_bytes = 15376 };
        pass.reads_scratch = spec.shared != 0;
        pass.writes_scratch = spec.keeps != 0;
        return create(sharp_code, sharp_size, sharp_group, spec, pass, 112, 14);
    }
};

// What makes the mask of a plane from its edges, or blurs a given one.
struct AWarpMask {
    bool edges {}; // of the clip, else the mask is given
    float limit {};
    int blurs {};
};

// The passes that make the mask of a plane, in the last of which it is warped, or kept
// at the start of the scratch, or both. `spec` is what that one gets, `spare` another
// place in the scratch.
static std::string sharp_passes(AWarpBuilder & build, AWarpSpec spec,
                                const AWarpPass & pass, const AWarpMask & mask,
                                int spare) {
    const bool warps = spec.warps, keeps = spec.keeps;
    int across = mask.blurs, down = mask.blurs;
    spec.edges = mask.edges;
    spec.limit = mask.limit;
    // The passes write there and to `spare` in turns. They are an odd number, so the
    // last one does not write to what it reads.
    spec.to = 0;
    for (bool last = false; !last;) {
        spec.across = std::min(across, kMostBlurs);
        across -= spec.across;
        spec.down = across == 0 ? std::min(down, kMostBlurs) : 0;
        down -= spec.down;
        last = across == 0 && down == 0;
        spec.warps = last && warps;
        spec.keeps = !last || keeps;
        if (auto e = build.sharp(spec, pass); !e.empty()) {
            return e;
        }
        spec.edges = VK_FALSE;
        spec.shared = VK_TRUE;
        spec.from = spec.to;
        spec.to = spare - spec.to;
    }
    return {};
}

static void VS_CC AWarpCreate(const VSMap * in, VSMap * out, void * userData,
                              VSCore * core, const VSAPI * vsapi) {

    const bool sharpens = userData != nullptr;
    auto d { std::make_unique<AWarpData>() };
    d->name = sharpens ? "AWarpSharp" : "AWarp";
    int error = 0;
    d->nodes = { vsapi->mapGetNode(in, "clip", 0, nullptr),
                 vsapi->mapGetNode(in, "mask", 0, &error) };
    const VSVideoInfo * clip = vsapi->getVideoInfo(d->nodes[0]);
    d->vi = d->nodes[1] ? vsapi->getVideoInfo(d->nodes[1]) : clip;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error(d->name, -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, (d->name + ": "s + error_message).c_str());
        for (VSNode * node : d->nodes) {
            vsapi->freeNode(node);
        }
    };

    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool is_float = fmt.sampleType == stFloat;
    if (!vsh::isConstantVideoFormat(d->vi) || (!is_float && bits > 16)) {
        return set_error(
            "the clips must have a constant format and size, with 8 "
            "to 16-bit integer or 16 or 32-bit float samples.");
    }
    const bool zoomed = clip->width == int64_t { 4 } * d->vi->width &&
                        clip->height == int64_t { 4 } * d->vi->height;
    if (!vsh::isSameVideoFormat(&fmt, &clip->format) ||
        clip->numFrames != d->vi->numFrames ||
        (!zoomed &&
         (clip->width != d->vi->width || clip->height != d->vi->height))) {
        return set_error("\"clip\" and \"mask\" must match in format, frame "
                         "count and size, or \"clip\" must be four times as "
                         "wide and high.");
    }
    std::array<std::array<int, 3>, 2> depths {};
    if (auto e = read_depths(in, fmt, vsapi, depths); !e.empty()) {
        return set_error(e);
    }
    const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
    if (std::holds_alternative<std::string>(parsed)) {
        return set_error(std::get<std::string>(parsed));
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        d->process[p] = (std::get<uint32_t>(parsed) >> p & 1) != 0;
        if (zoomed && !d->process[p]) {
            return set_error("\"planes\" must have every plane if \"clip\" is "
                             "larger than \"mask\".");
        }
    }

    const double peak = is_float ? 1.0 : (1 << bits) - 1;
    AWarpMask mask { .edges = !d->nodes[1] };
    if (sharpens) {
        const int blurs = vsapi->mapGetIntSaturated(in, "blur", 0, &error);
        mask.blurs = error ? 3 : blurs;
        if (mask.blurs < 0 || mask.blurs > kBlurLimit) {
            return set_error("\"blur\" must be 0 to " +
                             std::to_string(kBlurLimit) + ".");
        }
        const double given = vsapi->mapGetFloat(in, "thresh", 0, &error);
        const double thresh = error ? 127.5 : given;
        if (!(thresh >= 0.0 && thresh <= std::numeric_limits<float>::max())) {
            return set_error("\"thresh\" must be 0 or more.");
        }
        // vstools.scale_mask, which rounds halves to even. 0 is no limit.
        const double scaled = is_float
                                  ? thresh * (peak / 255.0)
                                  : std::nearbyint(thresh * (peak / 255.0));
        mask.limit = static_cast<float>(
            scaled == 0.0
                ? (is_float ? std::numeric_limits<float>::max() : peak)
                : std::min(scaled, is_float ? scaled : peak));
    }
    const int64_t first = vsapi->mapGetInt(in, "mask_first_plane", 0, &error);
    const bool by_luma = error ? fmt.colorFamily == cfYUV : first != 0;
    if (sharpens && mask.edges && by_luma && fmt.colorFamily == cfRGB) {
        return set_error(
            "\"mask_first_plane\" needs a \"mask\" for RGB clips.");
    }
    // Whether the mask's luma has to shrink for the chroma. In 4:4:4 it does not
    // count for that, whatever `mask_first_plane` says.
    const bool subsampled = fmt.subSamplingW > 0 || fmt.subSamplingH > 0;
    const bool shared =
        by_luma && subsampled && (d->process[1] || d->process[2]);
    d->shrinks = shared && fmt.subSamplingH > 0;
    const auto makes_mask = [&](int p) {
        return sharpens && (mask.edges || mask.blurs > 0) &&
               (p == 0 || !by_luma);
    };
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int w = d->vi->width >> (p > 0 ? fmt.subSamplingW : 0);
        const int h = d->vi->height >> (p > 0 ? fmt.subSamplingH : 0);
        const int least = !makes_mask(p) ? 2 : mask.blurs > 0 ? 5 : 3;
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
    int strides[3] {}, src_strides[3] {};
    for (const auto & [width, into] :
         { std::pair { d->vi->width, strides },
           std::pair { clip->width, src_strides } }) {
        if (auto e = vsfeel_probe_strides(vsapi, core, fmt, width,
                                          fmt.bytesPerSample, into);
            !e.empty()) {
            return set_error(e);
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
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(float));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // The scratch: the luma's mask, a place of the same size for more blurs than a
    // pass has, and the mask for the chroma.
    const int64_t luma = static_cast<int64_t>(d->vi->width) * d->vi->height;
    const bool more = sharpens && mask.blurs > kMostBlurs;
    const bool kept = shared && makes_mask(0);
    const int64_t small_at = more ? 2 * luma : kept ? luma : 0;
    d->scratch_bytes =
        static_cast<VkDeviceSize>(
            small_at +
            (shared ? luma >> fmt.subSamplingW >> fmt.subSamplingH : 0)) *
        4;
    if (d->scratch_bytes > 0) {
        if (auto e = vsfeel_frame_scratch_error(d->scratch_bytes, *d->gpu,
                                                "the scratch");
            !e.empty()) {
            return set_error(e);
        }
    }

    AWarpBuilder build(*d);
    // AWarp shifts by depth / 512 of a 16-bit mask's fall, in 1/128 pixel. It cuts a
    // float's mask to 8 bits.
    const float unit =
        static_cast<float>(1 << (16 - (is_float ? 8 : bits))) / 512.0f;
    bool shrunk = false;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const bool for_chroma = p == 0 && kept;
        if (!d->process[p] && !for_chroma) {
            continue;
        }
        const int ssw = p > 0 ? fmt.subSamplingW : 0;
        const int ssh = p > 0 ? fmt.subSamplingH : 0;
        if (auto e = vsfeel_plane_range_error(
                src_strides[p], clip->height >> ssh, fmt.bytesPerSample,
                *d->gpu, "a plane");
            !e.empty()) {
            return set_error(e);
        }
        AWarpSpec spec {
            .width = d->vi->width >> ssw,
            .height = d->vi->height >> ssh,
            .stride = strides[p],
            .src_stride = src_strides[p],
            .zoom = zoomed ? 4 : 1,
            .depth_h = static_cast<float>(depths[0][p]) * unit,
            .depth_v = static_cast<float>(depths[1][p]) * unit,
            .bits = is_float ? 8 : bits,
        };
        const AWarpPass pass { .plane = p, .mask_plane = p };
        if (makes_mask(p)) {
            spec.warps = d->process[p];
            spec.keeps = for_chroma;
            if (auto e = sharp_passes(build, spec, pass, mask,
                                      static_cast<int>(luma));
                !e.empty()) {
                return set_error(e);
            }
            continue;
        }
        if (p > 0 && shared) {
            if (!shrunk) {
                shrunk = true;
                if (auto e = vsfeel_plane_range_error(strides[0], d->vi->height,
                                                      fmt.bytesPerSample,
                                                      *d->gpu, "the mask");
                    !e.empty()) {
                    return set_error(e);
                }
                const AWarpSpec luma_spec {
                    .width = d->vi->width,
                    .height = d->vi->height,
                    .stride = strides[0],
                    .shared = kept,
                    .bits = spec.bits,
                    .shrink_h = 1 << ssw,
                    .shrink_v = 1 << ssh,
                    .to = static_cast<int32_t>(small_at),
                };
                const AWarpPass luma_pass { .plane = p, .mask_plane = 0 };
                if (auto e = build.shrink(luma_spec, luma_pass); !e.empty()) {
                    return set_error(e);
                }
            }
            spec.shared = VK_TRUE;
            spec.from = static_cast<int32_t>(small_at);
        } else if (sharpens && mask.edges) {
            // vs-jetpack leaves the mask of these planes empty.
            spec.depth_h = spec.depth_v = 0.0f;
        }
        if (auto e = build.warp(spec, pass); !e.empty()) {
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

    AWarpData * data = d.release();
    const std::array<VSFilterDependency, 2> deps {
        { { data->nodes[0], rpStrictSpatial },
          { data->nodes[1], rpStrictSpatial } }
    };
    VSNode * result = vsapi->createVideoFilterEx2(
        data->name, data->vi, AWarpGetFrame, AWarpFree, fmParallel, ffGPUOutput,
        deps.data(), data->nodes[1] ? 2 : 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        const std::string message = data->name + ": filter creation failed"s;
        vsfeel_trace_error(data->name, -1, "filter creation failed",
                           data->gpu.get());
        AWarpFree(data, core, vsapi);
        vsapi->mapSetError(out, message.c_str());
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_awarp(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    static bool sharpens = true; // its address says which filter to create
    vspapi->registerFunction("AWarp",
                             "clip:vnode:gpu;"
                             "mask:vnode:gpu;"
                             "depth_h:int[]:opt;"
                             "depth_v:int[]:opt;"
                             "mask_first_plane:int:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", AWarpCreate, nullptr, plugin);
    vspapi->registerFunction("AWarpSharp",
                             "clip:vnode:gpu;"
                             "mask:vnode:gpu:opt;"
                             "thresh:float:opt;"
                             "blur:int:opt;"
                             "depth_h:int[]:opt;"
                             "depth_v:int[]:opt;"
                             "mask_first_plane:int:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", AWarpCreate, &sharpens, plugin);
}
