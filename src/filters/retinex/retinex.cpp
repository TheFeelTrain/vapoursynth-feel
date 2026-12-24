#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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
// vsmasktools.retinex(fast=True) on the luma plane, in one submission.
// retinex.comp describes the passes; the host only builds zimg's filter tables
// and lays out the scratch.

// The tile of the passes that visit every sample, see TILE_LOCAL.
constexpr int kTile = 64;
// StatBuf in retinex.comp: 12 words, then the coarse and the fine counters.
constexpr VkDeviceSize kStatBytes = 4 * (12 + 2048 + 2 * 640);

struct RetinexSpec {
    int32_t width, height, src_stride, dst_stride;
    int32_t blurs, taps, columns, rows_base, part_base, parts;
    uint32_t rank_lo, rank_hi;
    int32_t slots, down_table;
};

struct RetinexPush {
    int32_t in_base, in_tap, in_line;
    int32_t out_base, out_step, out_line;
    int32_t outputs, lines;
    int32_t table, taps;
    int32_t fine;
};

// One axis of one blur on its way through the small image.
struct RetinexStep {
    RetinexPush push {};
    uint32_t grid_x {}, grid_y {};
};

enum RetinexKernel {
    kStat,
    kCoarse,
    kFine,
    kApply,
    kFold,
    kSmall,
    kRows,
    kReduce,
    kSelect,
    kKernels
};

struct RetinexData {
    VSNode * node {};
    const VSVideoInfo * vi {};
    VSVideoInfo out_vi {}; // the luma plane as Gray

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<VkPipeline, kKernels> pipelines {};
    uint32_t grid_x {}, grid_y {};
    // Per blur: the downscale's rows, its columns, the upscaled rows.
    std::array<std::vector<RetinexStep>, 3> steps;
    VkDeviceSize work_bytes {}; // per-frame scratch
    GpuBuffer table {};
    VSGPUExecPool * pool {};

    ~RetinexData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and buffers below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
        }
        vsfeel_destroy_pipelines(*gpu, pipelines.data(), pipelines.size());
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
// zimg's filters
// ---------------------------------------------------------------------------

static double bilinear(double x) {
    return std::max(1.0 - std::abs(x), 0.0);
}

// vsrgtools' gauss_blur(_fast=True) upscales with this sigma and radius.
static double gauss(double x) {
    return std::exp(-x * x / (2.0 * 0.9 * 0.9));
}
constexpr double kGaussRadius = 3.0;

struct RetinexAxis {
    int taps {};
    std::vector<int> first;
    std::vector<float> weights; // taps per output position
};

// zimg's compute_filter: weights at the sample centres around the output
// position, normalised, with taps beyond an edge added to their mirror image.
// An axis that keeps its size is copied.
static RetinexAxis make_axis(int src, int dst, double (*kernel)(double),
                             double radius) {
    const double scale = static_cast<double>(dst) / src;
    const double step = std::min(scale, 1.0);
    radius = src == dst ? 0.0 : radius;
    const int size =
        std::max(static_cast<int>(std::ceil(radius / step)) * 2, 1);
    std::vector<std::vector<double>> rows(dst);
    RetinexAxis axis;
    axis.first.resize(dst);
    for (int i = 0; i < dst; ++i) {
        const double pos = (i + 0.5) / scale;
        const double low = pos - size / 2.0;
        // Rounds half up, but keeps round(x - 1) == round(x) - 1.
        const double begin =
            std::floor(low + (low < 0.0 ? 0.5 : 0.49999999999999994)) + 0.5;
        double total = 0.0;
        for (int j = 0; j < size; ++j) {
            total += kernel((begin + j - pos) * step);
        }
        const auto index = [&](int j) {
            const double x = begin + j;
            const double mirrored = x < 0.0 ? -x : x >= src ? 2.0 * src - x : x;
            return std::clamp(static_cast<int>(std::floor(mirrored)), 0,
                              src - 1);
        };
        int first = src;
        int last = 0;
        for (int j = 0; j < size; ++j) {
            first = std::min(first, index(j));
            last = std::max(last, index(j));
        }
        axis.first[i] = first;
        rows[i].resize(last - first + 1);
        for (int j = 0; j < size; ++j) {
            rows[i][index(j) - first] +=
                kernel((begin + j - pos) * step) / total;
        }
        axis.taps = std::max(axis.taps, last - first + 1);
    }
    axis.weights.resize(static_cast<size_t>(dst) * axis.taps);
    for (int i = 0; i < dst; ++i) {
        // Every row reads `taps` samples, so one near the end starts earlier.
        const int first = std::min(axis.first[i], src - axis.taps);
        std::copy(rows[i].begin(), rows[i].end(),
                  axis.weights.begin() + static_cast<ptrdiff_t>(i) * axis.taps +
                      (axis.first[i] - first));
        axis.first[i] = first;
    }
    return axis;
}

// Appends an axis as `rows` records of `taps` weights; returns where it starts.
static int32_t add_table(std::vector<uint32_t> & table,
                         const RetinexAxis & axis, int rows, int taps) {
    const size_t base = table.size();
    table.resize(base + static_cast<size_t>(rows) * (taps + 1));
    for (size_t i = 0; i < axis.first.size(); ++i) {
        uint32_t * row = table.data() + base + i * (taps + 1);
        row[0] = static_cast<uint32_t>(axis.first[i]);
        std::memcpy(row + 1, axis.weights.data() + i * axis.taps,
                    axis.taps * sizeof(float));
    }
    return static_cast<int32_t>(base);
}

// gauss_blur's size for the small image: about size / sigma, but even. Python
// rounds halves to even, as nearbyint does.
static int small_size(int size, double sigma) {
    return 2 * static_cast<int>(std::nearbyint(
                   std::max(std::nearbyint(size / sigma), 2.0) / 2.0));
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * VS_CC RetinexGetFrame(int n, int activationReason,
                                             void * instanceData,
                                             [[maybe_unused]] void ** frameData,
                                             VSFrameContext * frameCtx,
                                             VSCore * core,
                                             const VSAPI * vsapi) {

    const RetinexData * d = static_cast<const RetinexData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "Retinex",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }
    VSFrame * dst = d->gpu->api->newGPUVideoFrame(
        &d->out_vi.format, d->out_vi.width, d->out_vi.height, src, core);

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");

    int error = 0;
    char errbuf[512] {};
    VSGPUExecContext * ctx = nullptr;
    auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error("Retinex", n, message, d->gpu.get());
        vsapi->setFilterError(("Retinex: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    if (vsapi->mapGetInt(vsapi->getFramePropertiesRO(src), "_FieldBased", 0,
                         &error) > 0) {
        return fail("interlaced frames are not supported, separate the fields "
                    "first.");
    }
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    VSVulkanPlaneInfo sp {};
    VSVulkanPlaneInfo dp {};
    if (d->gpu->api->getGPUPlane(src, 0, &sp) ||
        d->gpu->api->getGPUPlane(dst, 0, &dp)) {
        return fail("a frame is not GPU resident");
    }
    GpuBuffer work {};
    GpuBuffer stat {};
    for (const auto & [buffer, bytes] :
         { std::pair { &work, d->work_bytes }, { &stat, kStatBytes } }) {
        if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, bytes, *buffer);
            !e.empty()) {
            return fail("scratch buffer: " + e);
        }
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    const VkBuffer buffers[6] { sp.buffer,       dp.buffer,   work.buffer,
                                d->table.buffer, stat.buffer, d->table.buffer };
    gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 6);

    const auto dispatch = [&](RetinexKernel kernel, uint32_t x, uint32_t y,
                              const RetinexPush & push = {}) {
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                           sizeof(push));
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      d->pipelines[kernel]);
        d->gpu->vk->vkCmdDispatch(cmd, x, y, 1);
    };
    const auto resample = [&](RetinexKernel kernel, int stage) {
        for (const RetinexStep & s : d->steps[stage]) {
            dispatch(kernel, s.grid_x, s.grid_y, s.push);
        }
    };

    dispatch(kStat, d->grid_x, d->grid_y);
    gpu_barrier(*d->gpu, cmd);
    dispatch(kReduce, 1, 1);
    resample(kFold, 0);
    gpu_barrier(*d->gpu, cmd);
    resample(kSmall, 1);
    gpu_barrier(*d->gpu, cmd);
    resample(kRows, 2);
    gpu_barrier(*d->gpu, cmd);
    dispatch(kCoarse, d->grid_x, d->grid_y);
    gpu_barrier(*d->gpu, cmd);
    dispatch(kSelect, 1, 1);
    gpu_barrier(*d->gpu, cmd);
    dispatch(kFine, d->grid_x, d->grid_y);
    gpu_barrier(*d->gpu, cmd);
    dispatch(kSelect, 1, 1, { .fine = 1 });
    gpu_barrier(*d->gpu, cmd);
    dispatch(kApply, d->grid_x, d->grid_y);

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

static void VS_CC RetinexFree(void * instanceData,
                              [[maybe_unused]] VSCore * core,
                              const VSAPI * vsapi) {
    RetinexData * d = static_cast<RetinexData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

static void VS_CC RetinexCreate(const VSMap * in, VSMap * out,
                                [[maybe_unused]] void * userData, VSCore * core,
                                const VSAPI * vsapi) {

    auto d { std::make_unique<RetinexData>() };

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("Retinex", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("Retinex: " + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error(
            "input must have a constant format and positive dimensions.");
    }
    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool is_float = fmt.sampleType == stFloat;
    if (!(bits == 16 || (is_float && bits == 32)) ||
        (fmt.colorFamily != cfGray && fmt.colorFamily != cfYUV)) {
        return set_error(
            "input bitdepth must be u16 (16-bit integer), f16 or f32 (16/32-bit float), Gray/YUV.");
    }
    const int w = d->vi->width;
    const int h = d->vi->height;
    d->out_vi = *d->vi;
    vsapi->queryVideoFormat(&d->out_vi.format, cfGray, fmt.sampleType, bits, 0,
                            0, core);

    int error = 0;
    std::vector<double> sigma { 25.0, 80.0, 250.0 };
    if (const int count = vsapi->mapNumElements(in, "sigma"); count > 0) {
        sigma.resize(count);
        for (int i = 0; i < count; ++i) {
            sigma[i] = vsapi->mapGetFloat(in, "sigma", i, nullptr);
            if (!std::isfinite(sigma[i]) || sigma[i] < 1.0) {
                return set_error("\"sigma\" must be a finite value >= 1.");
            }
        }
    }
    if (sigma.size() < 2) {
        return set_error("\"sigma\" must have two values or more.");
    }
    // The reference takes the plane's mean in place of the widest blur.
    std::ranges::sort(sigma);
    sigma.pop_back();

    // vszip.PlaneMinMax's rule: skip this many samples, take the next one.
    std::array<uint32_t, 2> skip {};
    for (int i = 0; i < 2; ++i) {
        const char * name = i == 0 ? "lower_thr" : "upper_thr";
        float thr = static_cast<float>(vsapi->mapGetFloat(in, name, 0, &error));
        if (error) {
            thr = 0.001f;
        }
        if (!(thr >= 0.0f && thr < 1.0f)) {
            return set_error("\""s + name +
                             "\" must be 0 or more and below 1.");
        }
        skip[i] = static_cast<uint32_t>(static_cast<double>(w) * h *
                                        static_cast<double>(thr));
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

    int src_stride[3] {};
    int dst_stride[3] {};
    for (const auto & [format, strides] :
         { std::pair { &fmt, src_stride },
           { &d->out_vi.format, dst_stride } }) {
        if (auto e = vsfeel_probe_strides(vsapi, core, *format, w, bits / 8,
                                          strides);
            !e.empty()) {
            return set_error(e);
        }
        if (auto e = vsfeel_plane_range_error(strides[0], h, bits / 8, *d->gpu,
                                              "the plane");
            !e.empty()) {
            return set_error(e);
        }
    }

    d->grid_x = (w + kTile - 1) / kTile;
    d->grid_y = (h + kTile - 1) / kTile;

    struct Blur {
        int w {}, h {}, column {};
        RetinexAxis down_y, up_x;
        std::vector<uint32_t> first; // per row of tiles, its first output row
    };
    const int blurs = static_cast<int>(sigma.size());
    std::vector<Blur> blur(sigma.size());
    int taps = 1;
    int slots = 0; // the most output rows of one blur a tile adds to
    for (int i = 0; i < blurs; ++i) {
        Blur & b = blur[i];
        b.w = small_size(w, sigma[i]);
        b.h = small_size(h, sigma[i]);
        b.up_x = make_axis(b.w, w, gauss, kGaussRadius);
        b.down_y = make_axis(h, b.h, bilinear, 1.0);
        taps = std::max(taps, b.up_x.taps);
        for (uint32_t tile = 0; tile < d->grid_y; ++tile) {
            const int top = static_cast<int>(tile) * kTile;
            int first = b.h;
            int last = 0;
            for (int row = 0; row < b.h; ++row) {
                if (b.down_y.first[row] < top + kTile &&
                    b.down_y.first[row] + b.down_y.taps > top) {
                    first = std::min(first, row);
                    last = row;
                }
            }
            b.first.push_back(static_cast<uint32_t>(first));
            slots = std::max(slots, last - first + 1);
        }
    }
    int columns = 0;
    int64_t images = 0;
    int64_t down_rows = 0;
    for (Blur & b : blur) {
        b.column = columns;
        // The upscale reads `taps` columns: a narrower image is padded with
        // columns whose table has no weights.
        columns += std::max(b.w, taps);
        images += static_cast<int64_t>(std::max(b.w, taps)) * b.h;
        down_rows += b.h;
    }

    slots = (slots + 3) / 4 * 4; // the shader handles four at once

    // Scratch, in this order: what every tile adds to the downscaled rows, the
    // rows, the small images, all images side by side with their rows upscaled,
    // the statistics of every tile.
    const int all_slots = blurs * slots;
    const int64_t parts = static_cast<int64_t>(d->grid_x) * d->grid_y;
    int64_t row_base = static_cast<int64_t>(d->grid_y) * all_slots * w;
    int64_t image_base = row_base + down_rows * w;
    const int64_t up_base = image_base + images;
    const int64_t part_base = up_base + static_cast<int64_t>(columns) * h;
    d->work_bytes = static_cast<VkDeviceSize>(part_base + 3 * parts) * 4;
    if (auto e =
            vsfeel_frame_scratch_error(d->work_bytes, *d->gpu, "the scratch");
        !e.empty()) {
        return set_error(e);
    }

    // Tables: two words per blur (see TableBuf), the weights of every source
    // row in the slots of its tile, then the filters.
    const size_t down_table = (2 * sigma.size() + 3) / 4 * 4;
    std::vector<uint32_t> table(down_table +
                                static_cast<size_t>(h) * all_slots);
    for (int i = 0; i < blurs; ++i) {
        const Blur & b = blur[i];
        const int bw = std::max(b.w, taps);
        for (int row = 0; row < b.h; ++row) {
            for (int t = 0; t < b.down_y.taps; ++t) {
                const int y = b.down_y.first[row] + t;
                const int slot =
                    i * slots + row - static_cast<int>(b.first[y / kTile]);
                std::memcpy(
                    &table[down_table + static_cast<size_t>(y) * all_slots +
                           slot],
                    &b.down_y
                         .weights[static_cast<size_t>(row) * b.down_y.taps + t],
                    sizeof(float));
            }
        }
        const RetinexAxis down_x = make_axis(w, b.w, bilinear, 1.0);
        const RetinexAxis up_y = make_axis(b.h, h, gauss, kGaussRadius);
        const auto add_step = [&](int stage, const RetinexPush & push, int x,
                                  int y) {
            d->steps[stage].push_back({ .push = push,
                                        .grid_x = static_cast<uint32_t>(x),
                                        .grid_y = static_cast<uint32_t>(y) });
        };
        const int32_t first_table = static_cast<int32_t>(table.size());
        table.insert(table.end(), b.first.begin(), b.first.end());
        add_step(0,
                 { .in_base = i * slots * w,
                   .in_tap = all_slots * w,
                   .out_base = static_cast<int32_t>(row_base),
                   .outputs = b.h,
                   .lines = slots,
                   .table = first_table,
                   .taps = static_cast<int32_t>(d->grid_y) },
                 (w + 63) / 64, (b.h + 3) / 4);
        add_step(1,
                 { .in_base = static_cast<int32_t>(row_base),
                   .in_line = w,
                   .out_base = static_cast<int32_t>(image_base),
                   .out_line = bw,
                   .table = add_table(table, down_x, bw, down_x.taps),
                   .taps = down_x.taps },
                 bw, b.h);
        add_step(2,
                 { .in_base = static_cast<int32_t>(image_base),
                   .in_tap = bw,
                   .in_line = 1,
                   .out_base = static_cast<int32_t>(up_base) + b.column,
                   .out_step = columns,
                   .out_line = 1,
                   .outputs = h,
                   .lines = bw,
                   .table = add_table(table, up_y, h, up_y.taps),
                   .taps = up_y.taps },
                 (bw + 15) / 16, (h + 15) / 16);
        row_base += static_cast<int64_t>(b.h) * w;
        image_base += static_cast<int64_t>(bw) * b.h;
        table[2 * i] = static_cast<uint32_t>(b.column);
        table[2 * i + 1] =
            static_cast<uint32_t>(add_table(table, b.up_x, w, taps));
    }

    {
        const auto result = gpu_push_set_layout(*d->gpu, 6);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(RetinexPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    const auto & max_grid = d->gpu->limits.maxComputeWorkGroupCount;
    std::vector<RetinexStep> grids { { .grid_x = d->grid_x,
                                       .grid_y = d->grid_y } };
    for (const auto & stage : d->steps) {
        grids.insert(grids.end(), stage.begin(), stage.end());
    }
    for (const RetinexStep & s : grids) {
        if (s.grid_x > max_grid[0] || s.grid_y > max_grid[1]) {
            return set_error("needs a " + std::to_string(s.grid_x) + "x" +
                             std::to_string(s.grid_y) +
                             " workgroup grid, more than this device can "
                             "dispatch (" +
                             std::to_string(max_grid[0]) + "x" +
                             std::to_string(max_grid[1]) +
                             "); reduce the frame size or raise \"sigma\".");
        }
    }

    const uint32_t total = static_cast<uint32_t>(w) * static_cast<uint32_t>(h);
    const RetinexSpec spec {
        .width = w,
        .height = h,
        .src_stride = src_stride[0],
        .dst_stride = dst_stride[0],
        .blurs = blurs,
        .taps = taps,
        .columns = columns,
        .rows_base = static_cast<int32_t>(up_base),
        .part_base = static_cast<int32_t>(part_base),
        .parts = static_cast<int32_t>(parts),
        .rank_lo = skip[0],
        .rank_hi = total - 1 - skip[1],
        .slots = all_slots / 4,
        .down_table = static_cast<int32_t>(down_table / 4),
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
    constexpr GpuWorkgroup tile_stat { .x = 64, .y = 4, .shared_bytes = 4096 };
    constexpr GpuWorkgroup tile_coarse { .x = 64,
                                         .y = 4,
                                         .shared_bytes = 8200 };
    constexpr GpuWorkgroup tile_fine { .x = 64, .y = 4, .shared_bytes = 5120 };
    constexpr GpuWorkgroup tile_apply { .x = 64, .y = 4 };
    constexpr GpuWorkgroup line { .x = 64, .shared_bytes = 256 };
    constexpr GpuWorkgroup block { .x = 16, .y = 16 };
    constexpr GpuWorkgroup reduce { .x = 256, .shared_bytes = 3072 };
    constexpr GpuWorkgroup select { .x = 256, .shared_bytes = 2048 };
    // In the order of RetinexKernel: these per element type, then the others.
    const std::array<std::array<Kernel, 4>, 3> plane_kernels {
        std::array<Kernel, 4> {
            { { retinex_u16_stat_spv, retinex_u16_stat_spv_size, tile_stat },
              { retinex_u16_coarse_spv, retinex_u16_coarse_spv_size,
                tile_coarse },
              { retinex_u16_fine_spv, retinex_u16_fine_spv_size, tile_fine },
              { retinex_u16_apply_spv, retinex_u16_apply_spv_size,
                tile_apply } } },
        std::array<Kernel, 4> {
            { { retinex_f16_stat_spv, retinex_f16_stat_spv_size, tile_stat },
              { retinex_f16_coarse_spv, retinex_f16_coarse_spv_size,
                tile_coarse },
              { retinex_f16_fine_spv, retinex_f16_fine_spv_size, tile_fine },
              { retinex_f16_apply_spv, retinex_f16_apply_spv_size,
                tile_apply } } },
        std::array<Kernel, 4> {
            { { retinex_f32_stat_spv, retinex_f32_stat_spv_size, tile_stat },
              { retinex_f32_coarse_spv, retinex_f32_coarse_spv_size,
                tile_coarse },
              { retinex_f32_fine_spv, retinex_f32_fine_spv_size, tile_fine },
              { retinex_f32_apply_spv, retinex_f32_apply_spv_size,
                tile_apply } } }
    };
    const std::array<Kernel, 5> work_kernels {
        { { retinex_fold_spv, retinex_fold_spv_size, tile_apply },
          { retinex_small_spv, retinex_small_spv_size, line },
          { retinex_rows_spv, retinex_rows_spv_size, block },
          { retinex_reduce_spv, retinex_reduce_spv_size, reduce },
          { retinex_select_spv, retinex_select_spv_size, select } }
    };
    const auto & io_kernels = plane_kernels[!is_float ? 0 : bits == 16 ? 1 : 2];
    for (size_t k = 0; k < kKernels; ++k) {
        const Kernel & kernel = k < io_kernels.size()
                                    ? io_kernels[k]
                                    : work_kernels[k - io_kernels.size()];
        const auto result = gpu_create_pipeline(
            *d->gpu, kernel.code, kernel.size, d->pipeline_layout,
            entries.data(), &spec, static_cast<uint32_t>(entries.size()),
            sizeof(spec), "retinex", 0, kernel.workgroup);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipelines[k] = std::get<VkPipeline>(result);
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
        return set_error("filter tables: " + e);
    }

    RetinexData * data = d.release();
    VSFilterDependency deps[1] = { { data->node, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        "Retinex", &data->out_vi, RetinexGetFrame, RetinexFree, fmParallel,
        ffGPUOutput, deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("Retinex", -1, "filter creation failed",
                           data->gpu.get());
        RetinexFree(data, core, vsapi);
        vsapi->mapSetError(out, "Retinex: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_retinex(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Retinex",
                             "clip:vnode:gpu;"
                             "sigma:float[]:opt;"
                             "lower_thr:float:opt;"
                             "upper_thr:float:opt;",
                             "clip:vnode:gpu;", RetinexCreate, nullptr, plugin);
}
