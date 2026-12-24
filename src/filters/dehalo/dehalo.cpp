#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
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
// vsdehalo.dehalo_alpha and vsdehalo.fine_dehalo, in one submission.
// dehalo.comp describes the passes; the host builds zimg's filter tables.

constexpr int kLanes = 128;
constexpr int kMaxReach = 6;
// Wider blurs run out of registers and take up to 23 s to compile.
constexpr double kMaxSigma = 7.0;
constexpr double kMaxScale = 4.0;
// How far from a sample CLAMP may read, see `masked` in dehalo.comp.
constexpr int kReachAlong = 8;
constexpr int kReachAcross = 10;
// AlongBuf in dehalo.comp.
constexpr int kAlongWeights = 4096;
constexpr uint32_t kBuffers = 8; // the uniform buffer follows

struct DehaloSpec {
    int32_t turned, radius, uses_sens, blurred;
    int32_t rx, ry, exclude, edges;
    int32_t ss_p, ss_q, up, up_limits, down;
    int32_t step, shift, cols, fine, dehaloed;
    std::array<int32_t, kMaxReach + 1> reach;
    int32_t wide, readers;

    auto operator<=>(const DehaloSpec &) const = default;
};

struct DehaloPush {
    int32_t width, height;
    int32_t src_stride, dst_stride, clip_stride;
    int32_t column, row;
    int32_t out_width, out_height;
    int32_t across, across_up;
    float low, high;
    float dark, bright;
    float strong_scale, strong;
    int32_t ramp, ramp_from, ramp_size;
    float light;
    float least;
};

// Rows of workgroups with the same weights along a column.
struct DehaloRun {
    int32_t row {};
    uint32_t groups {};
    VkDeviceSize weights {}; // where they are in the uniform buffer
};

// CLAMP for rows that zimg moves by `shift`, see `vertical_shift`.
struct DehaloSite {
    double shift {};
    DehaloSpec spec {};
    std::vector<DehaloRun> runs;
};

struct DehaloPlane {
    bool process {};
    DehaloPush push {};
    int32_t halo_across {}; // HALO's table
    // CLAMP's, for chroma left of the middle and in the middle: `across`, `across_up`.
    std::array<std::array<int32_t, 2>, 2> across {};
    std::array<VkPipeline, 2> pipelines {}; // HALO, MASK
    std::array<uint32_t, 3> grid_x {};
    uint32_t mask_groups {};
    std::vector<DehaloRun> halo;
    std::vector<DehaloSite> sites; // the first is without a shift
    VkDeviceSize samples {};       // of a plane in between
};

struct DehaloKernel {
    const uint32_t * code {};
    size_t size {};
    GpuWorkgroup workgroup {};
};

struct DehaloData {
    VSNode * node {};
    VSNode * big {}; // supersampled and turned, or null
    // Given clips, or null: what HALO, MASK and CLAMP read in place of their own.
    std::array<VSNode *, 3> given {};
    VSVideoInfo vi {};
    const char * name {};
    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<DehaloKernel, 3> kernels {}; // HALO, MASK, CLAMP
    std::mutex lock;                        // of the pipelines
    std::map<std::pair<int, DehaloSpec>, VkPipeline> pipelines;
    std::array<DehaloPlane, 3> planes {};
    GpuBuffer table {};
    GpuBuffer along {};
    int bytes {};
    bool halo {}, mask {};
    int rows {}; // per workgroup
    VSGPUExecPool * pool {};

    // Compiled when it is first asked for: few clips need CLAMP for shifted rows.
    std::variant<VkPipeline, std::string> pipeline(int pass,
                                                   const DehaloSpec & spec) {
        const std::lock_guard guard(lock);
        const auto found = pipelines.find({ pass, spec });
        if (found != pipelines.end()) {
            return found->second;
        }
        std::array<VkSpecializationMapEntry, sizeof(DehaloSpec) / 4> entries {};
        for (uint32_t i = 0; i < entries.size(); ++i) {
            entries[i] = { i, 4 * i, 4 };
        }
        const DehaloKernel & kernel = kernels[pass];
        auto result = gpu_create_pipeline(
            *gpu, kernel.code, kernel.size, pipeline_layout, entries.data(),
            &spec, static_cast<uint32_t>(entries.size()), sizeof(spec),
            "dehalo", 0, kernel.workgroup);
        if (std::holds_alternative<VkPipeline>(result)) {
            pipelines[{ pass, spec }] = std::get<VkPipeline>(result);
        }
        return result;
    }

    ~DehaloData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so
        // everything below is safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
        }
        gpu_destroy_buffer(*gpu, table);
        gpu_destroy_buffer(*gpu, along);
        for (auto & [key, pipeline] : pipelines) {
            vsfeel_destroy_pipelines(*gpu, &pipeline, 1);
        }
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
// zimg's resizers
// ---------------------------------------------------------------------------

struct DehaloAxis {
    int size {};            // of a window
    int taps {};            // samples with weights, fewer in a small plane
    std::vector<int> begin; // of the window, per output sample; can be outside
    std::vector<int> first; // of the samples with weights
    std::vector<uint32_t> weights; // `taps` each, int32 or float

    uint32_t weight(int sample, int source) const {
        const int k = source - first[sample];
        return k >= 0 && k < taps
                   ? weights[static_cast<size_t>(sample) * taps + k]
                   : 0;
    }
};

static double lanczos3(double x) {
    const auto sinc = [](double v) {
        return v == 0.0
                   ? 1.0
                   : std::sin(v * std::numbers::pi) / (v * std::numbers::pi);
    };
    x = std::abs(x);
    return x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}

static double mitchell(double x) {
    constexpr double b = 1.0 / 3.0;
    constexpr double c = 1.0 / 3.0;
    x = std::abs(x);
    if (x < 1.0) {
        return (6 - 2 * b) / 6 + x * x *
                                     ((-18 + 12 * b + 6 * c) / 6 +
                                      x * ((12 - 9 * b - 6 * c) / 6));
    }
    if (x < 2.0) {
        return (8 * b + 24 * c) / 6 +
               x * ((-12 * b - 48 * c) / 6 +
                    x * ((6 * b + 30 * c) / 6 + x * ((-b - 6 * c) / 6)));
    }
    return 0.0;
}

// The tables of zimg (https://github.com/sekrit-twc/zimg, by sekrit-twc, WTFPL): its
// compute_filter, and the weights rounded to 14 bits or to floats, with the error
// carried on to the next one.
static DehaloAxis make_axis(const std::function<double(double)> & filter,
                            double support, int src, int dst, bool whole,
                            double shift = 0.0) {
    const double scale = static_cast<double>(dst) / src;
    const double step = std::min(scale, 1.0);
    const int size =
        std::max(static_cast<int>(std::ceil(support / step)) * 2, 1);
    std::vector<std::map<int, double>> rows(dst);
    DehaloAxis axis;
    axis.size = size;
    for (int i = 0; i < dst; ++i) {
        const double pos = (i + 0.5) / scale + shift;
        const double begin = std::floor(pos - size / 2.0 + 0.5) + 0.5;
        axis.begin.push_back(static_cast<int>(std::floor(begin)));
        double total = 0.0;
        for (int j = 0; j < size; ++j) {
            total += filter((begin + j - pos) * step);
        }
        for (int j = 0; j < size; ++j) {
            const double x = begin + j;
            const double inside = x < 0.0 ? -x : x >= src ? 2.0 * src - x : x;
            const int at =
                std::clamp(static_cast<int>(std::floor(inside)), 0, src - 1);
            rows[i][at] += filter((x - pos) * step) / total;
        }
        axis.taps = std::max(axis.taps, rows[i].rbegin()->first -
                                            rows[i].begin()->first + 1);
    }
    for (const auto & row : rows) {
        const int first = std::min(row.begin()->first, src - axis.taps);
        axis.first.push_back(first);
        std::vector<int32_t> ints;
        double error = 0.0;
        for (int k = 0; k < axis.taps; ++k) {
            const auto it = row.find(first + k);
            const double want =
                (it == row.end() ? 0.0 : it->second) * (whole ? 16384 : 1) +
                error;
            if (whole) {
                ints.push_back(static_cast<int32_t>(std::lrint(want)));
                error = want - ints.back();
            } else {
                const float v = static_cast<float>(want);
                error = want - static_cast<double>(v);
                axis.weights.push_back(std::bit_cast<uint32_t>(v));
            }
        }
        if (whole) {
            const auto most = std::ranges::max_element(
                ints, {}, [](int32_t v) { return std::abs(v); });
            *most += 16384 - std::accumulate(ints.begin(), ints.end(), 0);
            for (const int32_t v : ints) {
                axis.weights.push_back(static_cast<uint32_t>(v));
            }
        }
    }
    return axis;
}

// How far zimg moves the rows of a resize for a field (0 bottom, 1 top, or -1) and for the
// site of chroma, times 1 - 1 / ratio.
static double vertical_shift(int field, int64_t location, int subsampling) {
    const double part = 0.5 - 1.0 / (2 << subsampling);
    const double chroma = location == 2 || location == 3   ? part
                          : location == 4 || location == 5 ? -part
                                                           : 0.0;
    return field < 0 ? chroma : (field ? 0.25 : -0.25) + chroma / 2;
}

// vs-jetpack's ramp for an edge, step by step as LLVM computes its expression.
struct DehaloRamp {
    float scale {}, offset {}, peak {};

    DehaloRamp(float low, float high, float full) : peak { full } {
        const float part = 1.0f / (high - low);
        scale = part * peak;
        offset = -low * part;
        offset *= peak;
    }

    float operator()(float edge) const {
        return std::clamp(std::fma(edge, scale, offset), 0.0f, peak);
    }
};

static void push_uniform(const GPUDevice & g, VkCommandBuffer cmd,
                         VkPipelineLayout layout, VkBuffer buffer,
                         VkDeviceSize offset) {
    const VkDescriptorBufferInfo info { buffer, offset, 4 * kAlongWeights };
    VkWriteDescriptorSet write {};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstBinding = kBuffers;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &info;
    g.vk->vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                                 1, &write);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * VS_CC DehaloGetFrame(int n, int activationReason,
                                            void * instanceData,
                                            [[maybe_unused]] void ** frameData,
                                            VSFrameContext * frameCtx,
                                            VSCore * core,
                                            const VSAPI * vsapi) {

    DehaloData * d = static_cast<DehaloData *>(instanceData);
    const std::array<VSNode *, 5> nodes { d->node, d->big, d->given[0],
                                          d->given[1], d->given[2] };

    if (activationReason == arInitial) {
        for (VSNode * node : nodes) {
            if (node) {
                vsapi->requestFrameFilter(n, node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    std::array<const VSFrame *, 5> inputs {};
    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    int error = 0;
    char errbuf[512] {};
    const auto free_inputs = [&] {
        for (const VSFrame * frame : inputs) {
            if (frame) {
                vsapi->freeFrame(frame);
            }
        }
    };
    const auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error(d->name, n, message, d->gpu.get());
        vsapi->setFilterError((d->name + ": "s + message).c_str(), frameCtx);
        if (dst) {
            vsapi->freeFrame(dst);
        }
        free_inputs();
        return nullptr;
    };
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i]) {
            inputs[i] = vsfeel_get_frame(vsapi, n, nodes[i], frameCtx, d->name,
                                         "a source frame could not be fetched",
                                         d->gpu.get());
            if (!inputs[i]) {
                free_inputs();
                return nullptr;
            }
        }
    }
    const VSFrame * src = inputs[0];
    const VSFrame * work = inputs[1] ? inputs[1] : src;

    // A plane that stays as it is comes from the source frame.
    constexpr int plane_ids[3] { 0, 1, 2 };
    const VSFrame * frames[3] {};
    bool shares = false;
    for (int p = 0; p < d->vi.format.numPlanes; ++p) {
        if (!d->planes[p].process) {
            frames[p] = src;
            shares = true;
        }
    }
    dst = shares
              ? vsapi->newVideoFrame2(&d->vi.format, d->vi.width, d->vi.height,
                                      frames, plane_ids, src, core)
              : d->gpu->api->newGPUVideoFrame(&d->vi.format, d->vi.width,
                                              d->vi.height, src, core);

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    const VSMap * props = vsapi->getFramePropertiesRO(src);
    if (vsapi->mapGetInt(props, "_FieldBased", 0, &error) > 0) {
        return fail("interlaced frames are not supported, separate the fields "
                    "first.");
    }
    const int64_t location =
        vsapi->mapGetInt(props, "_ChromaLocation", 0, &error);
    const bool centred = location % 2 != 0;
    int field = vsapi->mapGetInt(props, "_Field", 0, &error) != 0;
    if (error || d->big) { // NNEDI3 makes whole pictures of fields
        field = -1;
    }
    std::array<const DehaloSite *, 3> sites {};
    std::array<VkPipeline, 3> clamps {};
    for (int p = 0; p < d->vi.format.numPlanes; ++p) {
        if (!d->planes[p].process) {
            continue;
        }
        const auto & all = d->planes[p].sites;
        const double shift = vertical_shift(
            field, location, p > 0 ? d->vi.format.subSamplingH : 0);
        const auto found = std::ranges::find(all, shift, &DehaloSite::shift);
        sites[p] = found == all.end() ? &all.front() : &*found;
        const auto pipeline = d->pipeline(2, sites[p]->spec);
        if (std::holds_alternative<std::string>(pipeline)) {
            return fail(std::get<std::string>(pipeline));
        }
        clamps[p] = std::get<VkPipeline>(pipeline);
    }
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);

    std::array<std::array<VkBuffer, kBuffers>, 3> bound {};
    std::array<std::array<VkBuffer, 3>, 3> given {};
    const auto dispatch = [&](int plane, int pass,
                              const std::vector<DehaloRun> & runs) {
        const DehaloPlane & p = d->planes[plane];
        auto buffers = bound[plane];
        if (given[plane][pass]) {
            buffers[1] = given[plane][pass];
        }
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers.data(),
                         kBuffers);
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pass == 2 ? clamps[plane]
                                                : p.pipelines[pass]);
        for (const DehaloRun & run : runs) {
            push_uniform(*d->gpu, cmd, d->pipeline_layout, d->along.buffer,
                         run.weights);
            DehaloPush push = p.push;
            push.row = run.row;
            push.across = pass == 0 ? p.halo_across : p.across[centred][0];
            push.across_up = p.across[centred][1];
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                               sizeof(push));
            d->gpu->vk->vkCmdDispatch(cmd, p.grid_x[pass], run.groups, 1);
        }
    };

    for (int p = 0; p < d->vi.format.numPlanes; ++p) {
        const DehaloPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        VSVulkanPlaneInfo sp {};
        VSVulkanPlaneInfo dp {};
        bool resident = d->gpu->api->getGPUPlane(work, p, &sp) == 0 &&
                        d->gpu->api->getGPUPlane(dst, p, &dp) == 0;
        for (int i = 0; i < 3; ++i) {
            if (inputs[2 + i]) {
                VSVulkanPlaneInfo info {};
                resident = resident && d->gpu->api->getGPUPlane(inputs[2 + i],
                                                                p, &info) == 0;
                given[p][i] = info.buffer;
            }
        }
        if (!resident) {
            return fail("a frame is not GPU resident");
        }
        GpuBuffer picture {};
        GpuBuffer limits {};
        GpuBuffer mask {};
        GpuBuffer map {};
        const VkDeviceSize bytes = plane.samples * d->bytes;
        for (const auto & [buffer, size] :
             { std::pair { &picture, d->halo && !d->big ? bytes : 0 },
               { &limits, d->halo ? 2 * bytes : 0 },
               { &mask, d->mask ? bytes : 0 },
               { &map, d->mask ? VkDeviceSize { 4 } * plane.grid_x[1] *
                                     plane.mask_groups
                               : 0 } }) {
            if (size == 0) {
                continue;
            }
            if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, size, *buffer);
                !e.empty()) {
                return fail("scratch buffer: " + e);
            }
        }
        const auto or_source = [&](const GpuBuffer & buffer) {
            return buffer.buffer ? buffer.buffer : sp.buffer;
        };
        bound[p] = { sp.buffer,         sp.buffer,       or_source(picture),
                     or_source(limits), or_source(mask), d->table.buffer,
                     dp.buffer,         or_source(map) };
        if (d->mask) {
            dispatch(p, 1, { { .groups = plane.mask_groups } });
        }
    }
    gpu_barrier(*d->gpu, cmd);
    for (int p = 0; p < d->vi.format.numPlanes; ++p) {
        if (d->halo && d->planes[p].process) {
            dispatch(p, 0, d->planes[p].halo);
        }
    }
    gpu_barrier(*d->gpu, cmd);
    for (int p = 0; p < d->vi.format.numPlanes; ++p) {
        if (d->planes[p].process) {
            dispatch(p, 2, sites[p]->runs);
            d->gpu->api->gpuExecWritesPlane(ctx, dst, p);
        }
    }
    for (const VSFrame * frame : inputs) {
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

static void VS_CC DehaloFree(void * instanceData,
                             [[maybe_unused]] VSCore * core,
                             const VSAPI * vsapi) {

    DehaloData * d = static_cast<DehaloData *>(instanceData);
    for (VSNode * node :
         { d->node, d->big, d->given[0], d->given[1], d->given[2] }) {
        vsapi->freeNode(node);
    }
    delete d;
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

// The macros of the same names in dehalo.comp.
static int down_div(int a, int b) {
    return (a + 64 * b) / b - 64;
}

struct DehaloRows {
    const DehaloSpec & s;

    int up(int j) const {
        return down_div((2 * j + 1) * s.ss_p + (1 + s.wide - s.up) * s.ss_q,
                        2 * s.ss_q);
    }
    int limits(int j) const {
        return down_div((2 * j + 1) * s.ss_p +
                            (1 + s.wide - s.up_limits) * s.ss_q,
                        2 * s.ss_q);
    }
    int down(int r) const {
        return down_div((2 * r + 1) * s.ss_q + (1 + s.wide - s.down) * s.ss_p,
                        2 * s.ss_p) -
               s.wide;
    }
};

// Weight blocks of the rows of workgroups, each kept once.
struct DehaloBlocks {
    bool whole {};
    std::vector<uint32_t> data;

    bool same(const std::vector<uint32_t> & block, size_t at) const {
        for (size_t i = 0; i < block.size(); ++i) {
            const uint32_t a = block[i];
            const uint32_t b = data[at + i];
            // Floats differ in the last bit between rows of the same phase.
            if (a != b &&
                (whole || std::abs(std::bit_cast<float>(a) -
                                   std::bit_cast<float>(b)) > 0x1p-22f)) {
                return false;
            }
        }
        return true;
    }

    void add(std::vector<DehaloRun> & runs, std::vector<uint32_t> block,
             int row) {
        block.resize(kAlongWeights);
        size_t at = 0;
        while (at < data.size() && !same(block, at)) {
            at += kAlongWeights;
        }
        if (at == data.size()) {
            data.insert(data.end(), block.begin(), block.end());
        }
        if (runs.empty() || runs.back().weights != 4 * at) {
            runs.push_back({ .row = row, .weights = 4 * at });
        }
        ++runs.back().groups;
    }
};

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC DehaloCreate(const VSMap * in, VSMap * out, void * userData,
                               VSCore * core, const VSAPI * vsapi) {

    auto d { std::make_unique<DehaloData>() };
    const bool fine = userData != nullptr;
    d->name = fine ? "FineDehalo" : "DehaloAlpha";

    int error = 0;
    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = *vsapi->getVideoInfo(d->node);
    if (fine) {
        d->given[1] = vsapi->mapGetNode(in, "edgemask", 0, &error);
        d->given[2] = vsapi->mapGetNode(in, "dehaloed", 0, &error);
    } else {
        d->given[0] = vsapi->mapGetNode(in, "blurred", 0, &error);
    }

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error(d->name, -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, (d->name + ": "s + error_message).c_str());
        for (VSNode * node :
             { d->node, d->big, d->given[0], d->given[1], d->given[2] }) {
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
        (fine && fmt.colorFamily == cfRGB)) {
        return set_error("input bitdepth must be u16 (16-bit integer), f16 or "
                         "f32 (16/32-bit float), Gray/YUV"s +
                         (fine ? "." : "/RGB."));
    }
    d->bytes = bits / 8;
    d->rows = bits == 32 ? 16 : 32;

    uint32_t selected = 1;
    if (vsapi->mapNumElements(in, "planes") > 0) {
        const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
        if (std::holds_alternative<std::string>(parsed)) {
            return set_error(std::get<std::string>(parsed));
        }
        selected = std::get<uint32_t>(parsed);
    }

    constexpr const char * given_names[] { "blurred", "edgemask", "dehaloed" };
    for (int i = 0; i < 3; ++i) {
        if (!d->given[i]) {
            continue;
        }
        const VSVideoInfo * vi = vsapi->getVideoInfo(d->given[i]);
        VSVideoFormat gray {};
        vsapi->queryVideoFormat(&gray, cfGray, fmt.sampleType, bits, 0, 0,
                                core);
        if (vi->width != d->vi.width || vi->height != d->vi.height ||
            vi->numFrames != d->vi.numFrames ||
            !(vsh::isSameVideoFormat(&vi->format, &fmt) ||
              (selected == 1 && vsh::isSameVideoFormat(&vi->format, &gray)))) {
            return set_error("\""s + given_names[i] +
                             "\" must have the format, dimensions and length "
                             "of \"clip\".");
        }
    }

    const auto get_int = [&](const char * name, int fallback) {
        const int value = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? fallback : value;
    };
    // The last value counts for the planes after it, too.
    const auto get_float = [&](const char * name, int plane, double fallback) {
        const int count = vsapi->mapNumElements(in, name);
        return count > 0 ? vsapi->mapGetFloat(
                               in, name, std::min(plane, count - 1), nullptr)
                         : fallback;
    };

    const int show_mask = fine ? get_int("show_mask", 0) : 0;
    const int pre_ss = fine ? get_int("pre_ss", 1) : 1;
    if (pre_ss != 1 && pre_ss != 2 && pre_ss != 4) {
        return set_error("\"pre_ss\" must be 1, 2 or 4.");
    }
    if (pre_ss > 1 && (d->given[1] || d->given[2])) {
        return set_error("\"pre_ss\" does not go together with \"edgemask\" "
                         "or \"dehaloed\".");
    }
    const double ss = get_float("ss", 0, 1.5);
    if (!(ss >= 1.0 && ss <= kMaxScale)) {
        return set_error("\"ss\" must be 1 to 4.");
    }
    d->mask = fine;
    d->halo = !show_mask && !d->given[2];

    // Per plane: what the kernels are specialized for and their thresholds.
    std::array<DehaloSpec, 3> specs {};
    std::array<double, 3> sigmas {};
    std::vector<uint32_t> table(1); // never empty
    const float peak = whole ? 65535.0f : 1.0f;
    const auto code = [&](double value) { // from the scale of 8 bits
        return static_cast<float>(whole ? std::rint(value * 257.0)
                                        : value / 255.0);
    };
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!(selected >> p & 1)) {
            continue;
        }
        d->planes[p].process = true;
        DehaloSpec & s = specs[p];
        DehaloPush & push = d->planes[p].push;
        s.turned = pre_ss > 1;
        s.step = pre_ss;
        // Where NNEDI3 leaves the samples of the clip.
        s.shift = pre_ss > 1 ? pre_ss / 2 - (selected != 1) : 0;
        s.fine = show_mask ? 2 : fine;
        s.dehaloed = !show_mask && d->given[2];

        s.blurred = d->given[0] != nullptr;
        sigmas[p] = get_float("blur", p, 1.4);
        if (!(sigmas[p] > 0.0 && sigmas[p] <= kMaxSigma)) {
            return set_error("\"blur\" must be above 0 and at most 7, use "
                             "\"blurred\" for a wider one.");
        }
        // vsrgtools' radius for a sigma.
        s.radius =
            s.blurred
                ? 1
                : std::max(static_cast<int>(std::ceil(sigmas[p] * 6 + 1)) / 2,
                           1);
        const double low = get_float("lowsens", p, 50.0);
        const double high = get_float("highsens", p, 50.0);
        s.uses_sens = !(low == -1.0 && high == -1.0);
        if (s.uses_sens &&
            !(low >= 0.0 && low <= 100.0 && high >= 0.0 && high <= 100.0)) {
            return set_error("\"lowsens\" and \"highsens\" must be 0 to 100, "
                             "or both -1.");
        }
        push.low = code(low);
        push.high = static_cast<float>(high / 100.0);
        push.dark = static_cast<float>(get_float("darkstr", p, 0.0));
        push.bright = static_cast<float>(get_float("brightstr", p, 1.0));
        if (!std::isfinite(push.dark) || !std::isfinite(push.bright)) {
            return set_error("\"darkstr\" and \"brightstr\" must be finite.");
        }
        push.least = !whole && p > 0 && fmt.colorFamily == cfYUV ? -0.5f : 0.0f;
        s.reach.fill(-1);
        if (!fine) {
            continue;
        }

        s.rx = get_int("rx", 2);
        s.ry = get_int("ry", s.rx);
        if (std::min(s.rx, s.ry) < 0 || std::max(s.rx, s.ry) > kMaxReach) {
            return set_error("\"rx\" and \"ry\" must be 0 to 6.");
        }
        const int excludes = vsapi->mapNumElements(in, "exclude");
        s.exclude = excludes <= 0 ||
                    vsapi->mapGetInt(in, "exclude", std::min(p, excludes - 1),
                                     nullptr) != 0;
        s.edges = d->given[1] != nullptr;
        const float thmi = code(get_float("thmi", p, 80.0));
        const float thma = code(get_float("thma", p, 128.0));
        const float thlimi = code(get_float("thlimi", p, 50.0));
        const float thlima = code(get_float("thlima", p, 100.0));
        if (!(0.0f <= thmi && thmi < thma && thma <= code(255.0)) ||
            !(0.0f <= thlimi && thlimi < thlima && thlima <= code(255.0))) {
            return set_error(
                "\"thmi\" must be below \"thma\", \"thlimi\" below "
                "\"thlima\", and all four 0 to 255.");
        }
        const DehaloRamp strong(thmi, thma, peak);
        const DehaloRamp weak(thlimi, thlima, peak);
        push.strong_scale = strong.scale;
        push.strong = strong.offset;
        // The weakest edge for which the ramp from thlimi to thlima reaches a quarter.
        push.light = thlimi + 0.25f * (thlima - thlimi);
        if (whole) {
            push.light = thlimi;
            while (std::rint(weak(push.light)) < 16384.0f) {
                push.light += 1.0f;
            }
            // Rounding makes the ramp of strong edges depend on every step, so all its
            // values are in the table. Below `ramp_from` it is 0.
            std::vector<uint32_t> values;
            for (int e = 0; e <= 65535; ++e) {
                const auto v = static_cast<uint32_t>(
                    std::rint(strong(static_cast<float>(e))));
                if (v == 0) {
                    push.ramp_from = e;
                    values.clear();
                }
                values.push_back(v);
                if (v == 65535) {
                    break;
                }
            }
            push.ramp = static_cast<int32_t>(table.size());
            push.ramp_size = static_cast<int32_t>(values.size());
            values.push_back(65535);
            for (size_t i = 0; i + 1 < values.size(); i += 2) {
                table.push_back(values[i] | values[i + 1] << 16);
            }
        } else {
            while (weak(std::nextafter(push.light, -1.0f)) >= 0.25f) {
                push.light = std::nextafter(push.light, -1.0f);
            }
            while (weak(push.light) < 0.25f) {
                push.light = std::nextafter(push.light, 2.0f);
            }
        }
        // vsmasktools grows an ellipse as squares and diamonds in turn.
        s.reach[0] = 0;
        for (int x = s.rx, y = s.ry; x > 0 || y > 0; --x, --y) {
            const auto old = s.reach;
            const bool square = x > 0 && y > 0 && x % 3 == 1;
            for (int k = 0; k <= kMaxReach; ++k) {
                const int beside =
                    x > 0 ? std::max(old[std::abs(k - 1)],
                                     k < kMaxReach ? old[k + 1] : -1)
                          : -1;
                const int above = y > 0 && old[k] >= 0 ? old[k] + 1 : old[k];
                s.reach[k] = std::max(above, square && beside >= 0 ? beside + 1
                                                                   : beside);
            }
        }
    }
    if (show_mask && selected == 1) {
        vsapi->queryVideoFormat(&d->vi.format, cfGray, fmt.sampleType, bits, 0,
                                0, core);
    }

    // pre_ss: NNEDI3 doubles the height, then the width of the turned picture. The
    // kernels read it turned.
    if (pre_ss > 1) {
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
        // NNEDI3 would take the field from the frames, not from the argument.
        std::string message =
            call(VSH_STD_PLUGIN_ID, "RemoveFrameProps", [&](VSMap * a) {
                vsapi->mapSetData(a, "props", "_Field", -1, dtUtf8, maReplace);
            });
        if (message.empty() && selected == 1 && fmt.numPlanes > 1) {
            message = call(VSH_STD_PLUGIN_ID, "ShufflePlanes", [&](VSMap * a) {
                vsapi->mapSetInt(a, "planes", 0, maReplace);
                vsapi->mapSetInt(a, "colorfamily", cfGray, maReplace);
            });
        }
        for (int turn = 0; turn < 2; ++turn) {
            for (int size = 1; size < pre_ss && message.empty(); size *= 2) {
                message =
                    call("com.thefeeltrain.vsfeel", "NNEDI3", [&](VSMap * a) {
                        const int field = (selected != 1) != (size > 1);
                        for (const auto & [name, value] :
                             { std::pair { "field", field },
                               { "dh", 1 },
                               { "nsize", 0 },
                               { "nns", 4 },
                               { "qual", 2 },
                               { "etype", 0 },
                               { "pscrn", 4 } }) {
                            vsapi->mapSetInt(a, name, value, maReplace);
                        }
                    });
            }
            if (turn == 0 && message.empty()) {
                message = call(VSH_STD_PLUGIN_ID, "Transpose", [](VSMap *) {});
            }
        }
        if (!message.empty()) {
            return set_error("\"pre_ss\": " + message);
        }
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    {
        std::array<uint32_t, kBuffers + 1> counts {};
        counts.fill(1);
        const auto result =
            gpu_push_set_layout(*d->gpu, counts.data(),
                                static_cast<uint32_t>(counts.size()), kBuffers);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(DehaloPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    const std::array<DehaloKernel, 9> all_kernels { {
        { dehalo_u16_halo_spv,
          dehalo_u16_halo_spv_size,
          { .x = kLanes, .shared_bytes = 9348 } },
        { dehalo_u16_mask_spv,
          dehalo_u16_mask_spv_size,
          { .x = kLanes, .shared_bytes = 9732 } },
        { dehalo_u16_clamp_spv,
          dehalo_u16_clamp_spv_size,
          { .x = kLanes, .shared_bytes = 8708 } },
        { dehalo_f16_halo_spv,
          dehalo_f16_halo_spv_size,
          { .x = kLanes, .shared_bytes = 9348 } },
        { dehalo_f16_mask_spv,
          dehalo_f16_mask_spv_size,
          { .x = kLanes, .shared_bytes = 9732 } },
        { dehalo_f16_clamp_spv,
          dehalo_f16_clamp_spv_size,
          { .x = kLanes, .shared_bytes = 8708 } },
        { dehalo_f32_halo_spv,
          dehalo_f32_halo_spv_size,
          { .x = kLanes, .shared_bytes = 10372 } },
        { dehalo_f32_mask_spv,
          dehalo_f32_mask_spv_size,
          { .x = kLanes, .shared_bytes = 10244 } },
        { dehalo_f32_clamp_spv,
          dehalo_f32_clamp_spv_size,
          { .x = kLanes, .shared_bytes = 8708 } },
    } };
    std::copy_n(&all_kernels[whole        ? 0
                             : bits == 16 ? 3
                                          : 6],
                3, d->kernels.begin());

    int src_strides[3] {};
    int strides[3] {};
    std::string stride_error = vsfeel_probe_strides(
        vsapi, core, d->vi.format, d->vi.width, d->bytes, strides);
    const VSVideoInfo * big = d->big ? vsapi->getVideoInfo(d->big) : nullptr;
    if (big && stride_error.empty()) {
        stride_error = vsfeel_probe_strides(vsapi, core, big->format,
                                            big->width, d->bytes, src_strides);
    }
    if (!stride_error.empty()) {
        return set_error(stride_error);
    }

    // ---- tables -----------------------------------------------------------------
    DehaloBlocks blocks { .whole = whole };
    for (int p = 0; p < fmt.numPlanes; ++p) {
        DehaloPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        DehaloSpec & s = specs[p];
        DehaloPush & push = plane.push;
        const int ss_w = p > 0 ? fmt.subSamplingW : 0;
        const int ss_h = p > 0 ? fmt.subSamplingH : 0;
        push.out_width = d->vi.width >> ss_w;
        push.out_height = d->vi.height >> ss_h;
        const int w = push.width = push.out_width * pre_ss;
        const int h = push.height = push.out_height * pre_ss;
        if (std::min(w, h) < 8) {
            return set_error("a processed plane must be at least 8x8.");
        }
        push.dst_stride = strides[p];
        push.clip_stride = strides[p];
        push.src_stride = big ? src_strides[p] : strides[p];
        push.column = (h + 31) & ~31;
        plane.samples = static_cast<VkDeviceSize>(w) * push.column;
        if (4 * plane.samples > INT32_MAX) {
            return set_error("a plane is too large.");
        }
        if (auto e = vsfeel_plane_range_error(push.src_stride, big ? w : h,
                                              d->bytes, *d->gpu, "a plane");
            !e.empty()) {
            return set_error(e);
        }
        const int group_rows = (h + d->rows - 1) / d->rows;
        const auto offset = [&] { return static_cast<int32_t>(table.size()); };

        if (d->halo && !s.blurred) {
            const double sigma = sigmas[p];
            const auto gauss = [&](double x) {
                return std::exp(-x * x / (2.0 * sigma * sigma));
            };
            const DehaloAxis x_axis = make_axis(gauss, s.radius, w, w, whole);
            const DehaloAxis y_axis = make_axis(gauss, s.radius, h, h, whole);
            const int taps = 2 * s.radius;
            plane.halo_across = offset();
            for (int x = 0; x < w; ++x) {
                for (int k = 0; k < taps; ++k) {
                    table.push_back(x_axis.weight(x, x + k + 1 - s.radius));
                }
            }
            for (int g = 0; g < group_rows; ++g) {
                std::vector<uint32_t> block;
                for (int r = -2; r < d->rows + 2; ++r) {
                    const int y = g * d->rows + r;
                    for (int k = 0; k < taps; ++k) {
                        block.push_back(
                            y >= 0 && y < h
                                ? y_axis.weight(y, y + k + 1 - s.radius)
                                : 0);
                    }
                }
                blocks.add(plane.halo, std::move(block), g * d->rows);
            }
        } else if (d->halo) {
            for (int g = 0; g < group_rows; ++g) {
                blocks.add(plane.halo, {}, g * d->rows);
            }
        }

        // vstools.mod_x for the supersampled size, with its 1e-6 for products such as
        // 810 * 1.15, which come out just below the half.
        const auto larger = [&](int size, int shift) {
            const int mod = selected == 1 ? 0 : shift;
            return static_cast<int>(
                       std::floor(size * pre_ss * ss / (1 << mod) + 1e-6 + 0.5))
                       << mod >>
                   (p > 0 ? shift : 0);
        };
        const int large_w = larger(d->vi.width, fmt.subSamplingW);
        const int large_h = larger(d->vi.height, fmt.subSamplingH);
        s.ss_p = s.ss_q = 1;
        s.cols = kLanes;
        if (d->halo && (large_w != w || large_h != h)) {
            const auto resizer = [&](bool cubic, int from, int to,
                                     double site) {
                const bool same = from == to;
                return make_axis(cubic && !same ? mitchell : lanczos3,
                                 cubic && !same ? 2.0 : 3.0, from, to, whole,
                                 site * (1.0 - static_cast<double>(from) / to));
            };
            struct Resize {
                DehaloAxis up, limits, down;
            };
            const auto resize = [&](int from, int to, double site) {
                return Resize { resizer(false, from, to, site),
                                resizer(true, from, to, site),
                                resizer(false, to, from, site) };
            };
            // Chroma is left of the middle or in it.
            std::vector<Resize> across;
            if (ss_w > 0) {
                across.push_back(resize(w, large_w, 0.5 - 1.0 / (2 << ss_w)));
            }
            across.push_back(resize(w, large_w, 0.0));
            const int divisor = std::gcd(h, large_h);
            s.ss_p = h / divisor;
            s.ss_q = large_h / divisor;

            // The rows, for every shift that a frame can ask for.
            plane.sites.push_back({});
            for (int field = -1; field <= (big ? -1 : 1); ++field) {
                for (const int location : { 0, 2, 4 }) {
                    const double shift = vertical_shift(field, location, ss_h);
                    if (std::ranges::find(plane.sites, shift,
                                          &DehaloSite::shift) ==
                        plane.sites.end()) {
                        plane.sites.push_back({ .shift = shift });
                    }
                }
            }
            bool covered = true;
            int down_size = 0;
            for (DehaloSite & site : plane.sites) {
                const Resize along = resize(h, large_h, site.shift);
                site.spec = s;
                DehaloSpec & own = site.spec;
                own.wide = site.shift != 0.0 || d->rows % s.ss_p != 0;
                own.up = 6 + own.wide;
                own.up_limits =
                    std::max(across[0].limits.size, along.limits.size) +
                    own.wide;
                own.down =
                    std::max(across[0].down.size, along.down.size) + own.wide;
                down_size = own.down + 1 - own.wide;

                const DehaloRows at { own };
                const int count = d->rows / s.step;
                const int large_from = at.down(s.shift);
                const int large_rows =
                    at.down(d->rows - s.step + s.shift) + own.down - large_from;
                covered = covered && at.up(large_from) >= -kReachAlong &&
                          at.up(large_from + large_rows - 1) + own.up <=
                              d->rows + kReachAlong;
                const auto add = [&](std::vector<uint32_t> & block,
                                     const DehaloAxis & axis, int sample,
                                     int size, int first, int taps, int src) {
                    // In floats a filter's zeros can have the rounding error of the
                    // weight before them.
                    const auto none = [&](uint32_t v) {
                        return whole ? v == 0
                                     : std::abs(std::bit_cast<float>(v)) <
                                           0x1p-24f;
                    };
                    if (sample < 0 || sample >= size) {
                        block.resize(block.size() + taps);
                        return;
                    }
                    for (int k = 0; k < taps; ++k) {
                        block.push_back(axis.weight(sample, first + k));
                    }
                    for (int k = 0; k < axis.taps; ++k) {
                        const int source = axis.first[sample] + k;
                        covered = covered && source >= 0 && source < src &&
                                  ((source >= first && source < first + taps) ||
                                   none(axis.weight(sample, source)));
                    }
                };
                for (int g = 0; g < group_rows; ++g) {
                    const int y0 = g * d->rows;
                    // The first large row at or after y0 less the shift, in 16ths.
                    const int64_t part = 16 * int64_t { s.ss_p };
                    const int64_t place =
                        16 * int64_t { y0 } * s.ss_q -
                        std::llrint(16 * site.shift) * (s.ss_q - s.ss_p);
                    const int base = static_cast<int>(
                        (place + (place > 0 ? part - 1 : 0)) / part);
                    std::vector<uint32_t> block;
                    for (int j = large_from; j < large_from + large_rows; ++j) {
                        add(block, along.up, base + j, large_h, y0 + at.up(j),
                            own.up, h);
                        add(block, along.limits, base + j, large_h,
                            y0 + at.limits(j), own.up_limits, h);
                    }
                    for (int i = 0; i < count; ++i) {
                        const int row = i * s.step + s.shift;
                        add(block, along.down, y0 + row, h, base + at.down(row),
                            own.down, large_h);
                    }
                    covered = covered && block.size() <= kAlongWeights;
                    blocks.add(site.runs, std::move(block), y0);
                }
            }

            const auto weights = [&](const DehaloAxis & axis, int sample,
                                     int taps) {
                for (int k = 0; k < taps; ++k) {
                    table.push_back(
                        axis.weight(sample, axis.begin[sample] + k));
                }
            };
            for (size_t i = 0; i < across.size(); ++i) {
                const Resize & x_axis = across[i];
                const auto first_of = [&](int x) {
                    return x_axis.down.begin[x * s.step + s.shift];
                };
                const int up_size = 7;
                const int up = offset();
                int reader = 0;
                for (int x = 0; x < large_w; ++x) {
                    while (reader < push.out_width - 1 &&
                           first_of(reader) + down_size <= x) {
                        ++reader;
                    }
                    int last = reader;
                    while (last < push.out_width && first_of(last) <= x) {
                        ++last;
                    }
                    s.readers = std::max(s.readers, last - reader);
                    table.push_back(static_cast<uint32_t>(reader));
                    table.push_back(static_cast<uint32_t>(x_axis.up.begin[x]));
                    table.push_back(
                        static_cast<uint32_t>(x_axis.limits.begin[x]));
                    weights(x_axis.up, x, up_size);
                    weights(x_axis.limits, x,
                            plane.sites[0].spec.up_limits + 1 -
                                plane.sites[0].spec.wide);
                }
                plane.across[i] = { offset(), up };
                for (int x = 0; x < push.out_width; ++x) {
                    const int sample = x * s.step + s.shift;
                    table.push_back(static_cast<uint32_t>(first_of(x)));
                    weights(x_axis.down, sample, down_size);
                    const int from = std::max(first_of(x), 0);
                    const int to =
                        std::min(first_of(x) + down_size, large_w) - 1;
                    covered = covered &&
                              x_axis.up.begin[from] >= sample - kReachAcross &&
                              x_axis.up.begin[to] + up_size - 1 <=
                                  sample + kReachAcross;
                }
                // As many columns as a group has all steps for.
                const auto fits = [&](int cols) {
                    for (int x = 0; x < push.out_width; x += cols) {
                        const int last = std::min(x + cols, push.out_width) - 1;
                        if (first_of(last) + down_size - first_of(x) > kLanes) {
                            return false;
                        }
                    }
                    return true;
                };
                while (!fits(s.cols)) {
                    --s.cols;
                }
            }
            if (across.size() == 1) {
                plane.across[1] = plane.across[0];
            }
            for (DehaloSite & site : plane.sites) {
                site.spec.cols = s.cols;
                site.spec.readers = s.readers;
            }
            if (!covered) {
                return set_error("this \"ss\" is not supported for these "
                                 "dimensions.");
            }
        } else {
            plane.sites.push_back({ .spec = s });
            for (int g = 0; g < group_rows; ++g) {
                blocks.add(plane.sites[0].runs, {}, g * d->rows);
            }
        }

        const auto groups = [](int size, int per_group) {
            return static_cast<uint32_t>((size + per_group - 1) / per_group);
        };
        plane.mask_groups = static_cast<uint32_t>(group_rows);
        plane.grid_x = { groups(w, kLanes - 2 * s.radius - 3),
                         groups(w, kLanes - 2 * (3 + 2 * s.rx)),
                         groups(push.out_width, s.cols) };
        const auto & max_grid = d->gpu->limits.maxComputeWorkGroupCount;
        const uint32_t grid_x = std::ranges::max(plane.grid_x);
        if (grid_x > max_grid[0] || plane.mask_groups > max_grid[1]) {
            return set_error("needs a " + std::to_string(grid_x) + "x" +
                             std::to_string(plane.mask_groups) +
                             " workgroup grid, more than this device can "
                             "dispatch (" +
                             std::to_string(max_grid[0]) + "x" +
                             std::to_string(max_grid[1]) + ").");
        }

        for (int pass = 0; pass < 3; ++pass) {
            if ((pass == 0 && !d->halo) || (pass == 1 && !d->mask)) {
                continue;
            }
            const auto result =
                d->pipeline(pass, pass == 2 ? plane.sites[0].spec : s);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            if (pass < 2) {
                plane.pipelines[pass] = std::get<VkPipeline>(result);
            }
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
    auto upload_error = vsfeel_upload_table(
        *d->gpu, core, d->pool, table.data(), table.size() * 4, d->table);
    if (upload_error.empty()) {
        upload_error = vsfeel_upload_table(
            *d->gpu, core, d->pool, blocks.data.data(), blocks.data.size() * 4,
            d->along, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    }
    if (!upload_error.empty()) {
        return set_error("filter tables: " + upload_error);
    }

    DehaloData * data = d.release();
    std::vector<VSFilterDependency> deps;
    for (VSNode * node : { data->node, data->big, data->given[0],
                           data->given[1], data->given[2] }) {
        if (node) {
            deps.push_back({ node, rpStrictSpatial });
        }
    }
    VSNode * result = vsapi->createVideoFilterEx2(
        data->name, &data->vi, DehaloGetFrame, DehaloFree, fmParallel,
        ffGPUOutput, deps.data(), static_cast<int>(deps.size()), data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        const std::string message = data->name + ": filter creation failed"s;
        vsfeel_trace_error(data->name, -1, "filter creation failed",
                           data->gpu.get());
        DehaloFree(data, core, vsapi);
        vsapi->mapSetError(out, message.c_str());
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_dehalo(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    const std::string alpha = "clip:vnode:gpu;"
                              "blur:float[]:opt;"
                              "lowsens:float[]:opt;"
                              "highsens:float[]:opt;"
                              "ss:float:opt;"
                              "darkstr:float[]:opt;"
                              "brightstr:float[]:opt;";
    vspapi->registerFunction("DehaloAlpha",
                             (alpha + "planes:int[]:opt;"
                                      "blurred:vnode:gpu:opt;")
                                 .c_str(),
                             "clip:vnode:gpu;", DehaloCreate, nullptr, plugin);
    static bool fine = true;
    vspapi->registerFunction("FineDehalo",
                             (alpha + "rx:int:opt;"
                                      "ry:int:opt;"
                                      "thmi:float[]:opt;"
                                      "thma:float[]:opt;"
                                      "thlimi:float[]:opt;"
                                      "thlima:float[]:opt;"
                                      "exclude:int[]:opt;"
                                      "pre_ss:int:opt;"
                                      "planes:int[]:opt;"
                                      "edgemask:vnode:gpu:opt;"
                                      "dehaloed:vnode:gpu:opt;"
                                      "show_mask:int:opt;")
                                 .c_str(),
                             "clip:vnode:gpu;", DehaloCreate, &fine, plugin);
}
