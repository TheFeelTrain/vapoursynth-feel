#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numbers>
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
// GaussBlur runs on the R80 GPU API: `vnode:gpu` in, `ffGPUOutput` out, so the
// core owns every transfer (std.GPUUpload/GPUDownload) and the filter reads and
// writes the core's frame planes directly, or through per-frame staging buffers
// on NVIDIA. What it owns is its pipelines, the constant kernel-weights buffer
// and one exec pool -- no per-stream resources, no fences, no queue cap.

// Launch shapes, mirrored from gaussblur.comp: the vertical pass blurs 16 rows
// of a 64-column strip, the other two kernels spread a tile over 256 lanes.
constexpr int LANES = 256;
constexpr int V_LANES = 64;
constexpr int V_ROWS = 16;
// Workgroup memory a tile should take at most.
constexpr int TILE_BYTES = 32768;

// VSFEEL_GAUSS_GPUTRACE=<first frame> (default 100) with
// VSFEEL_GAUSS_GPUTRACE_RANGE=<count> (default 40): each traced frame's
// dispatches are stamped inside its command buffer and the stage times are
// reported as p25/median/p75 at destruction. It is the attribution the
// end-to-end number cannot give (which pass, and how the time splits between
// them), and the only reading available to a filter whose own compute is
// smaller than the shortest useful run.
constexpr uint32_t GAUSS_TS_MAX = 16;
constexpr uint32_t GAUSS_TS_RESERVED = 1;
constexpr int GAUSS_TS_SLOTS = 6; // 3 planes x 2 passes

struct GaussPlaneConfig {
    int width {}; // visible pixels
    int height {};
    int stride {};            // the core's plane pitch in elements
    int ksize {};             // kernel taps
    int radius {};            // ksize / 2
    bool single {};           // one pass, or vertical and horizontal apart
    VkPipeline pipeline {};   // the single pass, or the vertical one
    VkPipeline h_pipeline {}; // the horizontal pass
    uint32_t grid_x {}, grid_y {};
    uint32_t h_grid_x {}, h_grid_y {};
    VkDeviceSize tmp_elem {}; // float offset of this plane's two-pass scratch
    uint32_t wt_base {};      // vec4 offset into the weights buffer
};

struct GaussData {
    VSNode * node {};
    const VSVideoInfo * vi {};

    int bits {}, elem_bytes {};
    // half input: the plane elements are 2 bytes (the two-pass scratch stays
    // f32, as the references' internal buffer is)
    bool half {};
    bool process[3] { true, true, true };

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    std::array<GaussPlaneConfig, 3> planes {};

    // All processed planes' kernels concatenated, each padded to whole vec4s.
    GpuBuffer wt {};
    // Float scratch of the two-pass path (large planes only): one transient
    // buffer per frame, handed to the recording context.
    VkDeviceSize tmp_total {};
    VSGPUExecPool * pool {};

    // VSFEEL_GAUSS_TIMING=1: per-frame host stage split. Under the API the host
    // side is only acquire/record/submit, but the split still says whether the
    // frame is host- or GPU-bound, which no kernel timing can.
    bool host_timing { false };
    // Read the input from a private device-local copy per frame (see
    // gpu_stage_plane); off with VSFEEL_GAUSS_STAGE=0.
    bool stage { true };
    // Write the result into filter-owned memory and bulk-copy it into the output
    // plane. The stores are coalesced, so this is only for A/B runs
    // (VSFEEL_GAUSS_OSTAGE=1).
    bool ostage { false };
    std::atomic<uint64_t> ht_acquire_ns {}, ht_record_ns {}, ht_submit_ns {},
        ht_total_ns {}, ht_n {};

    // VSFEEL_GAUSS_GPUTRACE=<first frame>/<range>: per-dispatch GPU timestamps
    // accumulated over the traced frames and printed at destruction. Gated on
    // the queue family's timestamp bits.
    bool gputrace { false };
    uint32_t gputrace_first { 100 };
    uint32_t gputrace_range { 40 };
    VkQueryPool ts_query {};
    GpuBuffer ts_buf {};
    uint64_t * ts_map {};
    // One query pool and one readback buffer are shared by every traced frame,
    // and VapourSynth records frames concurrently: without this lock a later
    // frame's copy overwrites an earlier frame's results mid-read (measured as
    // impossible sub-microsecond stage times). A traced frame holds it from its
    // first stamp until its stamps have been read, which also serializes the
    // submissions the numbers are supposed to describe.
    std::mutex ts_lock;
    std::array<std::vector<double>, GAUSS_TS_SLOTS> ts_stage_us;
    std::vector<double> ts_cb_us;

    ~GaussData() {
        if (!ts_cb_us.empty()) {
            const auto print = [](const char * what, std::vector<double> v) {
                std::sort(v.begin(), v.end());
                // A per-dispatch timestamp pair occasionally reads back as an
                // impossible sub-microsecond delta (1-2 samples in ~30, RADV),
                // so the median, not the minimum, is the estimate to quote.
                fprintf(
                    stderr,
                    "[gauss-gpu] %-8s p25=%7.1f med=%7.1f p75=%7.1f n=%zu\n",
                    what, v[v.size() / 4], v[v.size() / 2], v[v.size() * 3 / 4],
                    v.size());
            };
            static const char * pass_name[2] { "k0", "k1" };
            for (int slot = 0; slot < GAUSS_TS_SLOTS; ++slot) {
                if (ts_stage_us[slot].empty()) {
                    continue;
                }
                char what[16];
                std::snprintf(what, sizeof(what), "p%d %s", slot / 2,
                              pass_name[slot % 2]);
                print(what, ts_stage_us[slot]);
            }
            print("cb", ts_cb_us);
        }

        if (host_timing && ht_n.load()) {
            const double n = static_cast<double>(ht_n.load());
            fprintf(stderr,
                    "[gauss-timing] frames=%.0f per-frame us: acquire=%7.1f "
                    "record=%7.1f submit=%7.1f total=%7.1f\n",
                    n, ht_acquire_ns.load() / 1000.0 / n,
                    ht_record_ns.load() / 1000.0 / n,
                    ht_submit_ns.load() / 1000.0 / n,
                    ht_total_ns.load() / 1000.0 / n);
        }
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and weights below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
            pool = nullptr;
        }
        if (ts_query) {
            gpu->vk->vkDestroyQueryPool(gpu->device, ts_query, nullptr);
        }
        gpu_destroy_buffer(*gpu, ts_buf);
        std::vector<VkPipeline> destroyed;
        destroyed.reserve(planes.size() * 2);
        for (const auto & plane : planes) {
            destroyed.push_back(plane.pipeline);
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
        gpu_destroy_buffer(*gpu, wt);
    }
};

// ---------------------------------------------------------------------------
// Gaussian kernel (matches the reference getGaussKernel bit-for-bit)
// ---------------------------------------------------------------------------

// The reference builds the half-kernel in f64 but coerces `sigma` to f32 for
// the two scale factors (`1/(sqrt(2*pi)*sigma)` and `2*sigma*sigma`), so the
// float32 rounding of those factors is reproduced here.
static std::vector<float> get_gauss_kernel(float sigma) {
    int taps = static_cast<int>(std::ceil(sigma * 6.0f + 1.0f));
    if (taps % 2 == 0) {
        taps += 1;
    }

    const int half_taps = taps / 2;
    const float factor =
        1.0f / (static_cast<float>(std::sqrt(2.0 * std::numbers::pi)) * sigma);

    std::vector<double> kernel;
    kernel.reserve(half_taps);
    for (int x = 0; x < half_taps; ++x) {
        const double xd = static_cast<double>(x);
        const float denom = (2.0f * sigma) * sigma;
        const double value = static_cast<double>(factor) *
                             std::exp(-(xd * xd) / static_cast<double>(denom));
        kernel.push_back(value);
    }

    const double first_value = kernel[0];
    for (size_t i = 1; i < kernel.size(); ++i) {
        kernel[i] *= 1.0 / first_value;
    }
    kernel[0] = 1.0;

    std::vector<double> full_kernel;
    full_kernel.reserve(taps);
    for (int i = static_cast<int>(kernel.size()) - 1; i >= 0; --i) {
        full_kernel.push_back(kernel[i]);
    }
    full_kernel.insert(full_kernel.end(), kernel.begin() + 1, kernel.end());

    double sum = 0.0;
    for (double v : full_kernel) {
        sum += v;
    }

    std::vector<float> out;
    out.reserve(full_kernel.size());
    for (double f : full_kernel) {
        out.push_back(static_cast<float>(f / sum));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

// How the single and the horizontal pass cut a plane: `rows` high, and `lanes`
// times `cols` wide without the borders. vec4s is a tile row with them.
struct GaussTile {
    int rows, lanes, cols, vec4s;

    GaussTile(int rows_, int lanes_, int cols_, int radius)
        : rows(rows_), lanes(lanes_), cols(cols_),
          vec4s((lanes_ * cols_ + 2 * radius + 3) / 4) {}

    int width() const {
        return lanes * cols;
    }
    int bytes() const {
        return rows * vec4s * 16;
    }
};

// A tile fills its memory: tall while the borders are narrow, wide once they
// are not. Four outputs per lane store whole cache lines, twelve share more of
// the taps. The width divides the plane evenly, so no tile is mostly outside.
static GaussTile single_pass_tile(int width, int radius) {
    const int columns = radius <= 32 ? 256 : 512;
    const int cols = radius <= 32 ? 4 : 12;
    const int64_t widest = (columns - 2 * radius) / cols * cols;
    const int64_t across = (width + widest - 1) / widest;
    const int lanes =
        static_cast<int>((width + across * cols - 1) / (across * cols));
    return { TILE_BYTES / 4 / columns, lanes, cols, radius };
}

// Eight rows, fewer where the borders need the room. The widest kernels leave
// lanes idle as well.
static GaussTile horizontal_tile(int radius, int limit) {
    GaussTile tile(8, LANES / 8, 12, radius);
    while (tile.rows > 1 && tile.bytes() > std::min(limit, TILE_BYTES)) {
        tile = { tile.rows / 2, tile.lanes * 2, 12, radius };
    }
    while (tile.lanes > 1 && tile.bytes() > limit) {
        tile = { 1, tile.lanes / 2, 12, radius };
    }
    return tile;
}

struct GaussSpecData {
    int32_t width;
    int32_t height;
    int32_t stride;
    int32_t ksize;
    int32_t tile_rows;
    int32_t tile_lanes;
    int32_t tile_cols;
    int32_t tile_vec4s;
};

static constexpr std::array<VkSpecializationMapEntry, 8> spec_entries { {
    { 0, 0, sizeof(int32_t) },
    { 1, 4, sizeof(int32_t) },
    { 2, 8, sizeof(int32_t) },
    { 3, 12, sizeof(int32_t) },
    { 4, 16, sizeof(int32_t) },
    { 5, 20, sizeof(int32_t) },
    { 6, 24, sizeof(int32_t) },
    { 7, 28, sizeof(int32_t) },
} };

static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size,
                const GaussSpecData & spec, int lanes, int tile_bytes) {

    const GpuWorkgroup workgroup { .x = static_cast<uint32_t>(lanes),
                                   .y = 1,
                                   .shared_bytes =
                                       static_cast<uint32_t>(tile_bytes) };
    return gpu_create_pipeline(gpu, code, code_size, layout,
                               spec_entries.data(), &spec,
                               static_cast<uint32_t>(spec_entries.size()),
                               sizeof(spec), "gaussblur", 0, workgroup);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

// GPU input: the kernels read the source planes and write the output frame's
// planes, directly or through the staging helpers. The core owns every transfer.
static const VSFrame * gauss_gpu_frame(GaussData * d, int n,
                                       VSFrameContext * frameCtx, VSCore * core,
                                       const VSAPI * vsapi) {

    const int numPlanes = d->vi->format.numPlanes;
    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "GaussBlur",
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }

    // Creation guarantees at least one processed plane; unprocessed ones ride
    // along from the source frame, keeping their own producer pairs.
    // newVideoFrame2 infers residency from the plane sources, so a frame with no
    // source plane at all has to come from newGPUVideoFrame.
    bool all_process = true;
    for (int p = 0; p < numPlanes; ++p) {
        all_process &= d->process[p];
    }
    const int pl[] = { 0, 1, 2 };
    const VSFrame * fr[] = { d->process[0] ? nullptr : src,
                             d->process[1] ? nullptr : src,
                             d->process[2] ? nullptr : src };
    VSFrame * dst =
        all_process
            ? d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                            d->vi->height, src, core)
            : vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height,
                                    fr, pl, src, core);
    if (!dst) {
        vsfeel_trace_error("GaussBlur", n,
                           "failed to allocate the output frame", d->gpu.get());
        vsapi->setFilterError("GaussBlur: failed to allocate the output frame",
                              frameCtx);
        vsapi->freeFrame(src);
        return nullptr;
    }

    auto t0 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};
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
        vsfeel_trace_error("GaussBlur", n, message, d->gpu.get());
        vsapi->setFilterError(("GaussBlur: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(src);
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    auto t1 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    // Two-pass scratch: one transient float buffer per frame, retired by the
    // submission (the pool's size buckets make per-frame allocation cheap).
    // The single pass never reads it.
    GpuBuffer tmp {};
    if (d->tmp_total > 0) {
        if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, d->tmp_total, tmp);
            !e.empty()) {
            return fail("temp buffer: " + e);
        }
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);

    // Traced frames stamp their dispatches inside this command buffer and are
    // drained before the stamps are read; the lock also keeps a concurrent
    // frame off the shared query pool and readback buffer, without which a
    // later frame's copy lands mid-read. A deep pipeline still interleaves the
    // other in-flight frames into a traced frame's span, so treat the stage
    // times as attribution and the benchmark as the verdict.
    const bool gputrace =
        d->gputrace && n >= static_cast<int>(d->gputrace_first) &&
        n < static_cast<int>(d->gputrace_first + d->gputrace_range);
    uint32_t ts_used = 0;
    int ts_plane[GAUSS_TS_MAX] {};
    int ts_pass[GAUSS_TS_MAX] {};
    std::unique_lock<std::mutex> ts_guard;
    if (gputrace) {
        ts_guard = std::unique_lock<std::mutex>(d->ts_lock);
        d->gpu->vk->vkCmdResetQueryPool(cmd, d->ts_query, 0, GAUSS_TS_MAX);
        d->gpu->vk->vkCmdWriteTimestamp2(
            cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, d->ts_query, 0);
        ts_used = GAUSS_TS_RESERVED;
    }
    const auto stamp = [&](int plane, int pass) {
        if (!gputrace || ts_used >= GAUSS_TS_MAX) {
            return;
        }
        ts_plane[ts_used] = plane;
        ts_pass[ts_used] = pass;
        d->gpu->vk->vkCmdWriteTimestamp2(
            cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, d->ts_query, ts_used);
        ++ts_used;
    };

    std::array<VSVulkanPlaneInfo, 3> planes_out {};
    std::array<VkBuffer, 3> src_buffer {}, dst_buffer {};
    std::array<GpuBuffer, 3> out_stage {};
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
        VSVulkanPlaneInfo sp {};
        if (d->gpu->api->getGPUPlane(src, p, &sp)) {
            return fail("source plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        if (d->gpu->api->getGPUPlane(dst, p, &planes_out[p])) {
            return fail("output plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        src_buffer[p] = sp.buffer;
        dst_buffer[p] = planes_out[p].buffer;
        if (d->stage) {
            GpuBuffer staged {};
            if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, sp, staged);
                !e.empty()) {
                return fail("staged source: " + e);
            }
            src_buffer[p] = staged.buffer;
        }
        if (d->ostage) {
            if (auto e = gpu_out_stage_begin(*d->gpu, core, ctx, planes_out[p],
                                             out_stage[p]);
                !e.empty()) {
                return fail("staged output: " + e);
            }
            dst_buffer[p] = out_stage[p].buffer;
        }
    }
    if (d->stage) {
        gpu_stage_barrier(*d->gpu, cmd);
    }

    const auto dispatch = [&](int p, int pass, VkPipeline pipeline,
                              uint32_t grid_x, uint32_t grid_y) {
        const auto & cfg = d->planes[p];
        // Without a two-pass plane there is no scratch to bind, so the source
        // stands in where no shader reads it.
        const VkBuffer bound[4] { d->wt.buffer, src_buffer[p], dst_buffer[p],
                                  d->tmp_total > 0 ? tmp.buffer
                                                   : src_buffer[p] };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, bound, 4);
        const int32_t push[2] { static_cast<int32_t>(cfg.tmp_elem),
                                static_cast<int32_t>(cfg.wt_base) };
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, push,
                           sizeof(push));
        stamp(p, pass);
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, grid_x, grid_y, 1);
        stamp(p, pass);
    };
    // The planes touch disjoint buffers and disjoint parts of the scratch, so
    // one barrier between the passes orders all of them.
    for (int p = 0; p < numPlanes; ++p) {
        const auto & cfg = d->planes[p];
        if (d->process[p]) {
            dispatch(p, 0, cfg.pipeline, cfg.grid_x, cfg.grid_y);
        }
    }
    if (d->tmp_total > 0) {
        gpu_barrier(*d->gpu, cmd);
        for (int p = 0; p < numPlanes; ++p) {
            const auto & cfg = d->planes[p];
            if (d->process[p] && !cfg.single) {
                dispatch(p, 1, cfg.h_pipeline, cfg.h_grid_x, cfg.h_grid_y);
            }
        }
    }
    for (int p = 0; p < numPlanes; ++p) {
        if (d->ostage && d->process[p]) {
            gpu_out_stage_commit(*d->gpu, cmd, out_stage[p], planes_out[p]);
        }
    }
    if (gputrace) {
        d->gpu->vk->vkCmdCopyQueryPoolResults(
            cmd, d->ts_query, 0, ts_used, d->ts_buf.buffer, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }
    auto t2 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    d->gpu->api->gpuExecReadsFrame(ctx, src);
    for (int p = 0; p < numPlanes; ++p) {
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
    auto t3 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    if (d->host_timing) {
        const auto ns = [](auto a, auto b) {
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(b - a)
                    .count());
        };
        d->ht_acquire_ns += ns(t0, t1);
        d->ht_record_ns += ns(t1, t2);
        d->ht_submit_ns += ns(t2, t3);
        d->ht_total_ns += ns(t0, t3);
        d->ht_n.fetch_add(1, std::memory_order_relaxed);
    }

    if (gputrace) {
        char perr[256] {};
        if (d->gpu->api->gpuExecWaitValue(d->pool, signaled, perr,
                                          sizeof(perr)) == gdDrained) {
            const double period = d->gpu->limits.timestampPeriod;
            const auto us = [period](uint64_t a, uint64_t b) {
                return static_cast<double>(b - a) * period / 1000.0;
            };
            const uint64_t * ts = d->ts_map;
            for (uint32_t s = GAUSS_TS_RESERVED; s + 1 < ts_used; s += 2) {
                const int slot = ts_plane[s] * 2 + ts_pass[s];
                if (slot >= 0 && slot < GAUSS_TS_SLOTS) {
                    d->ts_stage_us[slot].push_back(us(ts[s], ts[s + 1]));
                }
            }
            d->ts_cb_us.push_back(us(ts[0], ts[ts_used - 1]));
        } else {
            fprintf(stderr, "[gauss-gpu] probe wait failed: %s\n", perr);
        }
    }

    vsapi->freeFrame(src);
    return dst;
}

static const VSFrame * VS_CC GaussGetFrame(int n, int activationReason,
                                           void * instanceData,
                                           [[maybe_unused]] void ** frameData,
                                           VSFrameContext * frameCtx,
                                           VSCore * core, const VSAPI * vsapi) {

    GaussData * d = static_cast<GaussData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    return gauss_gpu_frame(d, n, frameCtx, core, vsapi);
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC GaussFree(void * instanceData, [[maybe_unused]] VSCore * core,
                            const VSAPI * vsapi) {

    GaussData * d = static_cast<GaussData *>(instanceData);

    vsapi->freeNode(d->node);

    delete d;
}

static void VS_CC GaussCreate(const VSMap * in, VSMap * out,
                              [[maybe_unused]] void * userData, VSCore * core,
                              const VSAPI * vsapi) {

    auto d { std::make_unique<GaussData>() };

    d->host_timing = vsfeel_debug_probe("VSFEEL_GAUSS_TIMING");

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("GaussBlur", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("GaussBlur: " + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool depth_ok =
        (fmt.sampleType == stFloat && (bits == 32 || bits == 16)) ||
        (fmt.sampleType == stInteger && bits == 16);
    if (!vsh::isConstantVideoFormat(d->vi) || !depth_ok || d->vi->width <= 0 ||
        d->vi->height <= 0 ||
        (fmt.colorFamily != cfGray && fmt.colorFamily != cfYUV &&
         fmt.colorFamily != cfRGB)) {
        return set_error(
            "input bitdepth must be u16 (16-bit integer), f16 or f32 (16/32-bit float), Gray/YUV/RGB.");
    }

    d->bits = bits;
    d->half = fmt.sampleType == stFloat && bits == 16;
    d->elem_bytes = bits / 8;

    // sigma defaults: plane 0 = 0.5; chroma = sigma[0]/sqrt((1<<subW)*(1<<subH))
    // (computed in double, then narrowed); plane 2 = plane 1
    const int subW = fmt.subSamplingW;
    const int subH = fmt.subSamplingH;
    std::array<float, 3> sigma {};
    for (int i = 0; i < std::ssize(sigma); ++i) {
        sigma[i] =
            static_cast<float>(vsapi->mapGetFloat(in, "sigma", i, &error));
        if (error) {
            if (i == 0) {
                sigma[i] = 0.5f;
            } else if (i == 1) {
                const double sub_factor =
                    std::sqrt(static_cast<double>((1 << subH) * (1 << subW)));
                sigma[i] = static_cast<float>(static_cast<double>(sigma[0]) /
                                              sub_factor);
            } else {
                sigma[i] = sigma[i - 1];
            }
        } else if (!std::isfinite(sigma[i]) || sigma[i] < 0.0f) {
            return set_error("\"sigma\" must be a finite value >= 0.");
        }
    }

    bool any_process = false;
    for (int i = 0; i < std::ssize(sigma); ++i) {
        d->process[i] = i < fmt.numPlanes && sigma[i] >= FLT_EPSILON;
        any_process |= d->process[i];
    }
    if (!any_process) {
        return set_error(
            "all planes have \"sigma\" < FLT_EPSILON (nothing to process).");
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }

    // This part's tuning, with the shared VSFEEL_* overrides applied; each
    // knob below is this filter's own switch layered on top.
    const vsfeel_devices::Tuning tuning = vsfeel_tuning(*d->gpu);

    d->stage = env_flag_or("VSFEEL_GAUSS_STAGE", tuning.stage);
    d->ostage = vsfeel_ostage_forced("VSFEEL_GAUSS_OSTAGE");

    // The plane geometry has to be the one the core's GPU frames carry, because
    // kernel addressing is STRIDE elements per row (see vsfeel_probe_strides).
    int plane_stride[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      d->elem_bytes, plane_stride);
        !e.empty()) {
        return set_error(e);
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int h = p == 0 ? d->vi->height : d->vi->height >> subH;
        if (auto e = vsfeel_plane_range_error(
                static_cast<VkDeviceSize>(plane_stride[p]), h, d->elem_bytes,
                *d->gpu, ("plane " + std::to_string(p)).c_str());
            !e.empty()) {
            return set_error(e);
        }
    }

    // Per-plane configuration, with deduplication for identical planes
    struct ConfigKey {
        int w, h, stride;
        float sigma;

        bool operator==(const ConfigKey & other) const noexcept {
            return w == other.w && h == other.h && stride == other.stride &&
                   sigma == other.sigma;
        }
    };

    std::vector<ConfigKey> keys;
    std::vector<float> weights;
    std::vector<int> cfg_radius, cfg_wt_base;
    std::array<ConfigKey, 3> plane_keys {};
    std::array<bool, 3> plane_valid {};
    std::array<int, 3> plane_cfg {};

    for (int plane = 0; plane < fmt.numPlanes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }

        const int plane_width =
            (plane == 0) ? d->vi->width : d->vi->width >> subW;
        const int plane_height =
            (plane == 0) ? d->vi->height : d->vi->height >> subH;
        const int stride = plane_stride[plane];

        // The kernel addresses the plane through signed 32-bit element
        // offsets; reject a plane whose last element would not fit rather than
        // letting it wrap and read outside the buffer.
        const int64_t last =
            static_cast<int64_t>(plane_height - 1) * stride + plane_width - 1;
        if (last > INT32_MAX) {
            return set_error("plane " + std::to_string(plane) +
                             " is too large: " + std::to_string(plane_width) +
                             "x" + std::to_string(plane_height) +
                             " at stride " + std::to_string(stride) +
                             " overflows the kernel's 32-bit addressing");
        }

        const ConfigKey key { plane_width, plane_height, stride, sigma[plane] };

        int ci = 0;
        for (; ci < std::ssize(keys); ++ci) {
            if (keys[ci] == key) {
                break;
            }
        }
        if (ci == std::ssize(keys)) {
            if (key.sigma > static_cast<float>(std::min(key.w, key.h))) {
                return set_error(
                    "\"sigma\" is too large for the plane (radius >= "
                    "dimension).");
            }
            auto kernel = get_gauss_kernel(key.sigma);
            const int radius = static_cast<int>(kernel.size()) / 2;
            if (radius > key.w - 1 || radius > key.h - 1) {
                return set_error(
                    "\"sigma\" is too large for the plane (radius >= "
                    "dimension).");
            }
            keys.push_back(key);
            cfg_radius.push_back(radius);
            cfg_wt_base.push_back(static_cast<int>(weights.size() / 4));
            weights.insert(weights.end(), kernel.begin(), kernel.end());
            weights.resize((weights.size() + 3) / 4 * 4);
        }
        plane_keys[plane] = key;
        plane_valid[plane] = true;
        plane_cfg[plane] = ci;
    }

    // One pass up to the part's crossover, where its tile fits the device.
    const int lds_limit = static_cast<int>(std::min<uint32_t>(
        d->gpu->limits.maxComputeSharedMemorySize, INT32_MAX));
    const int large_threshold =
        std::clamp(tuning.gauss_large_threshold, 0, 128);
    std::array<bool, 3> cfg_single {};
    for (size_t ci = 0; ci < keys.size(); ++ci) {
        cfg_single[ci] =
            cfg_radius[ci] <= large_threshold &&
            single_pass_tile(keys[ci].w, cfg_radius[ci]).bytes() <= lds_limit;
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
            gpu_pipeline_layout(*d->gpu, d->set_layout, 2 * sizeof(int32_t));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }
    if (auto e = vsfeel_upload_table(*d->gpu, core, d->pool, weights.data(),
                                     weights.size() * sizeof(float), d->wt);
        !e.empty()) {
        return set_error("weights buffer: " + e);
    }

    // Shader blobs, selected by bit depth (the entry point by code path).
    const uint32_t * gauss_code = nullptr;
    size_t gauss_size = 0;
    const uint32_t * vert_code = nullptr;
    size_t vert_size = 0;
    const uint32_t * horiz_code = nullptr;
    size_t horiz_size = 0;
    switch (d->bits) {
    case 16:
        if (d->half) {
            gauss_code = gaussblur_f16_gauss_spv;
            gauss_size = gaussblur_f16_gauss_spv_size;
            vert_code = gaussblur_f16_vert_spv;
            vert_size = gaussblur_f16_vert_spv_size;
            horiz_code = gaussblur_f16_horiz_spv;
            horiz_size = gaussblur_f16_horiz_spv_size;
        } else {
            gauss_code = gaussblur_u16_gauss_spv;
            gauss_size = gaussblur_u16_gauss_spv_size;
            vert_code = gaussblur_u16_vert_spv;
            vert_size = gaussblur_u16_vert_spv_size;
            horiz_code = gaussblur_u16_horiz_spv;
            horiz_size = gaussblur_u16_horiz_spv_size;
        }
        break;
    default:
        gauss_code = gaussblur_f32_gauss_spv;
        gauss_size = gaussblur_f32_gauss_spv_size;
        vert_code = gaussblur_f32_vert_spv;
        vert_size = gaussblur_f32_vert_spv_size;
        horiz_code = gaussblur_f32_horiz_spv;
        horiz_size = gaussblur_f32_horiz_spv_size;
        break;
    }

    const uint32_t max_grid_x = d->gpu->limits.maxComputeWorkGroupCount[0];
    const uint32_t max_grid_y = d->gpu->limits.maxComputeWorkGroupCount[1];

    // Per-plane pipelines, grids and scratch layout. A plane identical to an
    // earlier one reuses its pipelines and offsets outright.
    auto & planes = d->planes;
    VkDeviceSize tmp_total = 0;

    for (int plane = 0; plane < fmt.numPlanes; ++plane) {
        if (!plane_valid[plane]) {
            continue;
        }
        const int ci = plane_cfg[plane];
        GaussPlaneConfig & cfg = planes[plane];

        // Two-pass scratch region, assigned per plane even when the pipelines
        // are reused: identical planes' dispatches are unordered within one
        // command buffer, so sharing one region would race (WAR between the
        // reused plane's horizontal pass and this one's vertical pass).
        VkDeviceSize plane_tmp_elem = 0;
        if (!cfg_single[ci]) {
            const auto & pkey = plane_keys[plane];
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(pkey.h) * pkey.stride * sizeof(float);
            const VkDeviceSize off = align32(tmp_total);
            const int64_t last_tmp = static_cast<int64_t>(off / 4) +
                                     static_cast<int64_t>(pkey.h) * pkey.stride;
            if (last_tmp > INT32_MAX) {
                return set_error(
                    "plane " + std::to_string(plane) +
                    " two-pass scratch overflows the kernel's 32-bit "
                    "addressing.");
            }
            plane_tmp_elem = off / 4;
            tmp_total = align32(off + bytes);
        }

        bool found = false;
        for (int other = 0; other < plane; ++other) {
            if (plane_valid[other] && plane_cfg[other] == ci) {
                cfg = planes[other];
                cfg.tmp_elem = plane_tmp_elem;
                found = true;
                break;
            }
        }
        if (found) {
            continue;
        }

        const auto & key = plane_keys[plane];
        const int radius = cfg_radius[ci];

        cfg.width = key.w;
        cfg.height = key.h;
        cfg.stride = key.stride;
        cfg.ksize = 2 * radius + 1;
        cfg.radius = radius;
        cfg.single = cfg_single[ci];
        cfg.tmp_elem = plane_tmp_elem;
        cfg.wt_base = static_cast<uint32_t>(cfg_wt_base[ci]);
        // 64-bit: a width/height near INT32_MAX would otherwise overflow the
        // additions before the quotient widens, and a wrapped grid could pass
        // the `over` test and be dispatched.
        const int64_t w = cfg.width;
        const int64_t h = cfg.height;
        const GaussTile tile = cfg.single ? single_pass_tile(cfg.width, radius)
                                          : horizontal_tile(radius, lds_limit);
        const int64_t tiles_x = (w + tile.width() - 1) / tile.width();
        const int64_t tiles_y = (h + tile.rows - 1) / tile.rows;
        const int64_t v_x = (w + V_LANES - 1) / V_LANES;
        const int64_t v_y = (h + V_ROWS - 1) / V_ROWS;
        // A 2D grid cannot fold an over-wide plane into Y the way the 1D
        // kernels do: refuse it instead of dispatching a clamped grid that
        // leaves everything past the limit unwritten. Only the chosen path's
        // grids matter -- the other path's taller grid may exceed a limit the
        // shape in use does not.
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
        const GaussSpecData spec { .width = cfg.width,
                                   .height = cfg.height,
                                   .stride = cfg.stride,
                                   .ksize = cfg.ksize,
                                   .tile_rows = tile.rows,
                                   .tile_lanes = tile.lanes,
                                   .tile_cols = tile.cols,
                                   .tile_vec4s = tile.vec4s };
        if (cfg.single) {
            if (auto e = over(tiles_x, tiles_y, "single pass")) {
                return set_error(*e);
            }
            const auto result =
                create_pipeline(*d->gpu, d->pipeline_layout, gauss_code,
                                gauss_size, spec, LANES, tile.bytes());
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            cfg.pipeline = std::get<VkPipeline>(result);
            cfg.grid_x = static_cast<uint32_t>(tiles_x);
            cfg.grid_y = static_cast<uint32_t>(tiles_y);
            continue;
        }
        if (auto e = over(v_x, v_y, "vertical pass")) {
            return set_error(*e);
        }
        if (auto e = over(tiles_x, tiles_y, "horizontal pass")) {
            return set_error(*e);
        }
        const auto vert =
            create_pipeline(*d->gpu, d->pipeline_layout, vert_code, vert_size,
                            spec, V_LANES, 0);
        if (std::holds_alternative<std::string>(vert)) {
            return set_error(std::get<std::string>(vert));
        }
        cfg.pipeline = std::get<VkPipeline>(vert);
        cfg.grid_x = static_cast<uint32_t>(v_x);
        cfg.grid_y = static_cast<uint32_t>(v_y);
        const auto horiz =
            create_pipeline(*d->gpu, d->pipeline_layout, horiz_code, horiz_size,
                            spec, LANES, tile.bytes());
        if (std::holds_alternative<std::string>(horiz)) {
            return set_error(std::get<std::string>(horiz));
        }
        cfg.h_pipeline = std::get<VkPipeline>(horiz);
        cfg.h_grid_x = static_cast<uint32_t>(tiles_x);
        cfg.h_grid_y = static_cast<uint32_t>(tiles_y);
    }
    d->tmp_total = tmp_total;
    // The two-pass scratch is one buffer, allocated per frame; the single
    // pass leaves it zero. A device that cannot bind it must fail at creation.
    if (tmp_total > 0) {
        if (auto e = vsfeel_frame_scratch_error(tmp_total, *d->gpu,
                                                "the two-pass scratch");
            !e.empty()) {
            return set_error(e);
        }
    }

    d->gputrace = vsfeel_debug_probe("VSFEEL_GAUSS_GPUTRACE") &&
                  vsfeel_probe_timestamps(*d->gpu, "GaussBlur");
    if (d->gputrace) {
        d->gputrace_first =
            static_cast<uint32_t>(env_int("VSFEEL_GAUSS_GPUTRACE", 100));
        d->gputrace_range = static_cast<uint32_t>(
            std::max(1, env_int("VSFEEL_GAUSS_GPUTRACE_RANGE", 40)));
        const VkQueryPoolCreateInfo qp_info {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = GAUSS_TS_MAX
        };
        if (d->gpu->vk->vkCreateQueryPool(d->gpu->device, &qp_info, nullptr,
                                          &d->ts_query) != VK_SUCCESS) {
            d->ts_query = VK_NULL_HANDLE;
            d->gputrace = false;
        }
    }
    if (d->gputrace) {
        auto e = gpu_make_buffer(*d->gpu, core, GAUSS_TS_MAX * sizeof(uint64_t),
                                 d->ts_buf,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 0, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!e.empty() || d->ts_buf.mapped == nullptr) {
            d->gputrace = false;
        } else {
            d->ts_map = static_cast<uint64_t *>(d->ts_buf.mapped);
        }
    }

    GaussData * data = d.release();

    // A spatial filter, so the strict-spatial request pattern is the honest
    // declaration.
    VSFilterDependency deps[1] = { { data->node, rpStrictSpatial } };

    // ffGPUOutput: the frames this filter returns live in VRAM and carry their
    // own producer pairs, so the core never downloads them for a consumer that
    // does not need host pixels.
    VSNode * result = vsapi->createVideoFilterEx2(
        "GaussBlur", data->vi, GaussGetFrame, GaussFree, fmParallel,
        ffGPUOutput, deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("GaussBlur", -1, "filter creation failed",
                           data->gpu.get());
        GaussFree(data, core, vsapi);
        vsapi->mapSetError(out, "GaussBlur: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_gaussblur(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    // num_streams is ignored; drop it when vs-jetpack (3.0.0) stops passing it.
    vspapi->registerFunction("GaussBlur",
                             "clip:vnode:gpu;"
                             "sigma:float[]:opt;"
                             "num_streams:int:opt;",
                             "clip:vnode:gpu;", GaussCreate, nullptr, plugin);
}
