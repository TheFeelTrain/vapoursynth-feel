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

// Work-group / code-path constants. The fused small path and the two large-path
// passes each get their own block shape: a warp must stay within one source row
// in the vertical pass (32x4) and within as few cache lines as possible in the
// horizontal pass (16x8). The two-pass outputs-per-thread are separate for the
// same reason. Mechanisms are in notes/GAUSSBLUR.md.
// The fused block is single-sourced with the shader's -D values. 64x2 is the
// measured winner and 32x4 is noise: its Phase-1 halo is (BLK_X + 2*RAD)/BLK_X,
// so at the measured threshold (radius 3) 64 is 1.09x against 16x8's 1.19x.
#ifndef VSFEEL_GAUSS_BLK_X
#define VSFEEL_GAUSS_BLK_X 64
#endif
#ifndef VSFEEL_GAUSS_BLK_Y
#define VSFEEL_GAUSS_BLK_Y 2
#endif
constexpr int BLK_X = VSFEEL_GAUSS_BLK_X;
constexpr int BLK_Y = VSFEEL_GAUSS_BLK_Y;
constexpr int V_BLK_X = 32;
constexpr int V_BLK_Y = 4;
constexpr int H_BLK_X = 16;
constexpr int H_BLK_Y = 8;
// Output rows per thread, small path. VSFEEL_GAUSS_VRT comes from the same
// CMake value as the fused shader's -DVRT, so the launch math cannot drift.
#ifndef VSFEEL_GAUSS_VRT
#define VSFEEL_GAUSS_VRT 3
#endif
constexpr int VRT = VSFEEL_GAUSS_VRT;
constexpr int LARGE_R_V = 16; // vertical outputs per thread
constexpr int LARGE_R_H = 8;  // horizontal outputs per thread
// The default crossover: radius <= this takes the fused small path. Measured,
// not derived: the RX 7900 XTX A/B against the two-pass kernels puts it between
// radius 3 (sigma 1.2: fused 32 051 vs 27 435 fps) and radius 4 (sigma 1.4:
// fused 26 875 vs 30 969), so 4 and up run two-pass. The old 32 was never
// measured at the switch and put sigma 2-10 on the slower path by up to 65%.
// A profile may carry its own crossover (Turing measured 2); this constant is
// the value the unmeasured profile carries.
constexpr int LARGE_THRESHOLD = 3;
static_assert(vsfeel_devices::kUnmeasured.gauss_large_threshold ==
                  LARGE_THRESHOLD,
              "the unmeasured profile must carry the compile-time crossover");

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
    int stride {}; // the core's plane pitch in elements
    int ksize {};  // kernel taps
    int radius {}; // ksize / 2
    bool small {}; // fused small path vs two-pass large path
    // The horizontal pass' 16-byte stores need a 16-byte-aligned group start,
    // which the row pitch decides; false means its stores stay scalar.
    bool vector_store {};
    VkPipeline pipeline {};   // small path (gauss entry)
    VkPipeline v_pipeline {}; // large path vertical pass
    VkPipeline h_pipeline {}; // large path horizontal pass
    uint32_t grid_x {}, grid_y {};
    uint32_t v_grid_x {}, v_grid_y {};
    uint32_t h_grid_x {}, h_grid_y {};
    VkDeviceSize tmp_elem {}; // float offset of this plane's two-pass scratch
    uint32_t wt_base {};      // float offset into the weights buffer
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

    // All processed planes' kernels concatenated, host visible so creation
    // fills it with one memcpy; the kernels read it every dispatch.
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
    // plane (see the frame path); off with VSFEEL_GAUSS_OSTAGE=0. Once the
    // horizontal pass writes 16-byte groups it is only a VRAM cost, so this is
    // the vendor default unless an explicit value was set.
    bool ostage { true };
    bool ostage_forced { false };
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
        destroyed.reserve(planes.size() * 3);
        for (const auto & plane : planes) {
            destroyed.push_back(plane.pipeline);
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

struct GaussSpecData {
    int32_t width;
    int32_t height;
    int32_t stride;
    int32_t ksize;
    int32_t radius;
    int32_t horiz_lds; // 1: stage the horizontal pass' span in workgroup memory
    int32_t horiz_twords; // HORIZ_TWORDS: the tile's float count, 1 when off
    int32_t vec_store; // VEC_STORE: 1 takes the horizontal pass' vector store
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

// The horizontal pass' staging tile, mirroring HORIZ_TSPAN / HORIZ_TSTRIDE in
// gaussblur.comp: H_BLK_Y rows of the block's input span, skewed by c + c/4
// and rounded up to an odd stride so a warp's second tile row lands on the
// banks the first one left free. The size the driver allocates comes from the
// module itself, so this only feeds the creation-time LDS check -- but keep
// both expressions identical or the check stops describing the kernel.
constexpr int h_tile_stride(int ksize) {
    const int span = H_BLK_X * LARGE_R_H + ksize - 1;
    return (span + (span >> 2)) | 1;
}

constexpr size_t h_tile_bytes(int ksize) {
    return static_cast<size_t>(H_BLK_Y) * h_tile_stride(ksize) * sizeof(float);
}

static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size,
                const GaussSpecData & spec, int blk_x, int blk_y,
                size_t tile_bytes) {

    // The fused small path declares the `vblur` tile and the staged horizontal
    // pass its `htile`; the caller computes both for this config. The vertical
    // pass declares none.
    const GpuWorkgroup workgroup { .x = static_cast<uint32_t>(blk_x),
                                   .y = static_cast<uint32_t>(blk_y),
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
    // The fused small path never reads it.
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

    // The plane dispatches touch disjoint buffers (and disjoint scratch
    // regions), so no barrier is needed between them; only the two passes of
    // one plane's large path are ordered.
    for (int p = 0; p < numPlanes; ++p) {
        if (!d->process[p]) {
            continue;
        }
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

        // Binding 4 is the 16-byte view of the destination (the horizontal
        // pass' vector stores). Without a two-pass plane there is no scratch to
        // bind, so the source stands in where no shader reads it.
        VkBuffer src_buffer = sp.buffer;
        if (d->stage) {
            GpuBuffer staged {};
            if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, sp, staged);
                !e.empty()) {
                return fail("staged source: " + e);
            }
            src_buffer = staged.buffer;
            gpu_stage_barrier(*d->gpu, cmd);
        }
        const VkBuffer buffers[5] { d->wt.buffer, src_buffer, dp.buffer,
                                    d->tmp_total > 0 ? tmp.buffer : src_buffer,
                                    dp.buffer };
        // Write the result into filter-owned memory and hand it to the plane
        // with one bulk copy only where the kernel's stores are not coalesced:
        // element stores into a core frame plane measured 9x slower than into a
        // private buffer on an RTX 5060 (1080p16). The fused path's threads
        // write stride-1 columns and the horizontal pass writes 16-byte groups,
        // so for both the copy is only a pass over the plane. An explicit
        // VSFEEL_GAUSS_OSTAGE still forces it, which the staged-path test and
        // any A/B of the copy need.
        VkBuffer dst_buffer = dp.buffer;
        GpuBuffer out_stage {};
        const bool staged_out =
            d->ostage && (d->ostage_forced || !(cfg.small || cfg.vector_store));
        if (staged_out) {
            if (auto e = gpu_out_stage_begin(*d->gpu, core, ctx, dp, out_stage);
                !e.empty()) {
                return fail("staged output: " + e);
            }
            dst_buffer = out_stage.buffer;
        }
        const VkBuffer bound[5] { buffers[0], buffers[1], dst_buffer,
                                  buffers[3], dst_buffer };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, bound, 5);

        // Element offsets into the bound buffers: src and dst are whole plane
        // buffers now, so both bases are 0; only the scratch region and the
        // weights offset carry values.
        const int32_t push[4] { 0, 0, static_cast<int32_t>(cfg.tmp_elem),
                                static_cast<int32_t>(cfg.wt_base) };
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, push,
                           sizeof(push));

        if (cfg.small) {
            stamp(p, 0);
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, cfg.grid_x, cfg.grid_y, 1);
            stamp(p, 0);
        } else {
            stamp(p, 0);
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.v_pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, cfg.v_grid_x, cfg.v_grid_y, 1);
            stamp(p, 0);

            // the horizontal pass reads the vertical pass' writes
            gpu_barrier(*d->gpu, cmd);

            stamp(p, 1);
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          cfg.h_pipeline);
            d->gpu->vk->vkCmdDispatch(cmd, cfg.h_grid_x, cfg.h_grid_y, 1);
            stamp(p, 1);
        }
        if (staged_out) {
            gpu_out_stage_commit(*d->gpu, cmd, out_stage, dp);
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

    // device_id and num_streams are registered but never read: the core owns
    // the one device and sizes in-flight depth itself (exec pool ring).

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
    const vsfeel_devices::ResolvedDevice device =
        vsfeel_resolve_device(*d->gpu);

    d->stage = env_flag_or("VSFEEL_GAUSS_STAGE", device.profile.gates.stage);
    d->ostage = env_flag_or("VSFEEL_GAUSS_OSTAGE", device.profile.gates.ostage);
    d->ostage_forced = vsfeel_ostage_forced("VSFEEL_GAUSS_OSTAGE");
    // Stage the horizontal pass' input span in workgroup memory; the untiled
    // kernel is the A/B arm (VSFEEL_GAUSS_HORIZ_LDS=0) and the fallback for a
    // plane whose tile the device's LDS cannot hold. The tile is an address
    // win on an RTX 5060 (+10.4% with output staging) and 7-8% slower on an
    // RX 7900 XTX, so it comes from the device policy
    // (src/core/vsfeel_devices.h).
    const bool horiz_lds = device.profile.gates.gauss_horiz_lds;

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
    std::vector<std::vector<float>> weights;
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
            const int ksize = static_cast<int>(kernel.size());
            const int radius = ksize / 2;
            if (radius > key.w - 1 || radius > key.h - 1) {
                return set_error(
                    "\"sigma\" is too large for the plane (radius >= "
                    "dimension).");
            }
            keys.push_back(key);
            weights.push_back(std::move(kernel));
        }
        plane_keys[plane] = key;
        plane_valid[plane] = true;
        plane_cfg[plane] = ci;
    }

    const int n_cfg = static_cast<int>(keys.size());

    // Code path per config: the fused small path for radius <= the part's
    // crossover, which its row carries (LARGE_THRESHOLD unless measured
    // otherwise). Its tile is `vblur[VRT*BLK_Y][BLK_X + 2*RAD]` = 1 680 B at
    // the compile-time value, far under the 16 KiB of workgroup memory Vulkan
    // guarantees. The static_assert keeps that claim true; a row carrying a
    // larger radius is bounded by the device's limit at pipeline creation.
    static_assert(
        VRT * BLK_Y * (BLK_X + 2 * LARGE_THRESHOLD) *
                static_cast<int>(sizeof(float)) <=
            16384,
        "the fused small path must fit the guaranteed workgroup memory");
    // The crossover is what decides fused vs two-pass for every radius at or
    // below it. The profile carries the measured value and the resolver has
    // already applied VSFEEL_GAUSS_THRESHOLD; the clamp is the fused tile's
    // own bound, which the device check below then confirms.
    const int large_threshold = std::clamp(
        static_cast<int>(device.profile.gauss_large_threshold), 0, 64);
    std::array<bool, 3> cfg_small {};
    for (int ci = 0; ci < n_cfg; ++ci) {
        cfg_small[ci] =
            static_cast<int>(weights[ci].size()) / 2 <= large_threshold;
    }

    // Push descriptor layout: one whole-buffer binding per shader buffer, so
    // each dispatch rebinds its own view of the planes and nothing is
    // allocated from a descriptor pool.
    {
        const auto result = gpu_push_set_layout(*d->gpu, 5);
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

    // Weights buffer: all configs' kernels concatenated.
    {
        VkDeviceSize wt_bytes = 0;
        for (const auto & w : weights) {
            wt_bytes += static_cast<VkDeviceSize>(w.size()) * sizeof(float);
        }
        wt_bytes = std::max<VkDeviceSize>(wt_bytes, 4);

        auto e = gpu_make_buffer(*d->gpu, core, wt_bytes, d->wt,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!e.empty()) {
            return set_error("weights buffer: " + e);
        }
        if (d->wt.mapped == nullptr) {
            return set_error("weights buffer is not host visible");
        }
        auto * map = static_cast<float *>(d->wt.mapped);
        uint32_t wt_base = 0;
        for (int ci = 0; ci < n_cfg; ++ci) {
            std::memcpy(map + wt_base, weights[ci].data(),
                        weights[ci].size() * sizeof(float));
            wt_base += static_cast<uint32_t>(weights[ci].size());
        }
        // The buffer may have landed in the host-visible VRAM BAR, whose
        // mapping is write-combining: the first submission must not read a
        // tail the CPU store buffer has not drained yet.
        store_fence();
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
    uint32_t wt_running = 0;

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
        if (!cfg_small[ci]) {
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
        const int ksize = static_cast<int>(weights[ci].size());
        const int radius = ksize / 2;

        cfg.width = key.w;
        cfg.height = key.h;
        cfg.stride = key.stride;
        cfg.ksize = ksize;
        cfg.radius = radius;
        cfg.small = cfg_small[ci];
        cfg.tmp_elem = plane_tmp_elem;
        // mirrors the horizontal shader's (STRIDE & 7) == 0 fold: with it the
        // pass writes coalesced 16-byte groups straight into the plane. Half
        // is the exception off NVIDIA: its 16-byte store packs with
        // OpPackHalf2x16, which RADV rounds toward zero where the scalar
        // store's OpFConvert rounds to nearest even, so the output moves by up
        // to one half step against vszipcl. u16 and f32 pack identically.
        cfg.vector_store = !cfg.small && (cfg.stride & 7) == 0 &&
                           (!d->half || vsfeel_is_nvidia(*d->gpu));

        // 64-bit: a width/height near INT32_MAX would otherwise overflow the
        // additions before the quotient widens, and a wrapped grid could pass
        // the `over` test and be dispatched.
        const int64_t w = cfg.width;
        const int64_t h = cfg.height;
        const int64_t small_x = (w + BLK_X - 1) / BLK_X;
        const int64_t small_y = (h + VRT * BLK_Y - 1) / (VRT * BLK_Y);
        const int64_t v_x = (w + V_BLK_X - 1) / V_BLK_X;
        const int64_t v_y =
            ((h + LARGE_R_V - 1) / LARGE_R_V + V_BLK_Y - 1) / V_BLK_Y;
        const int64_t h_x =
            ((w + LARGE_R_H - 1) / LARGE_R_H + H_BLK_X - 1) / H_BLK_X;
        const int64_t h_y = (h + H_BLK_Y - 1) / H_BLK_Y;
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
        if (cfg.small) {
            if (auto e = over(small_x, small_y, "fused pass")) {
                return set_error(*e);
            }
        } else {
            if (auto e = over(v_x, v_y, "vertical pass")) {
                return set_error(*e);
            }
            if (auto e = over(h_x, h_y, "horizontal pass")) {
                return set_error(*e);
            }
        }
        cfg.grid_x = static_cast<uint32_t>(small_x);
        cfg.grid_y = static_cast<uint32_t>(small_y);
        cfg.v_grid_x = static_cast<uint32_t>(v_x);
        cfg.v_grid_y = static_cast<uint32_t>(v_y);
        cfg.h_grid_x = static_cast<uint32_t>(h_x);
        cfg.h_grid_y = static_cast<uint32_t>(h_y);

        cfg.wt_base = wt_running;
        wt_running += static_cast<uint32_t>(weights[ci].size());

        // The staged horizontal pass runs only where its tile fits, so a very
        // wide kernel keeps the untiled one instead of failing creation.
        const size_t h_tile = h_tile_bytes(cfg.ksize);
        const bool h_lds = horiz_lds && cfg.ksize > LARGE_R_H &&
                           h_tile <= d->gpu->limits.maxComputeSharedMemorySize;
        const GaussSpecData spec {
            .width = cfg.width,
            .height = cfg.height,
            .stride = cfg.stride,
            .ksize = cfg.ksize,
            .radius = cfg.radius,
            .horiz_lds = h_lds ? 1 : 0,
            .horiz_twords =
                h_lds ? static_cast<int32_t>(H_BLK_Y * h_tile_stride(cfg.ksize))
                      : 1,
            .vec_store = cfg.vector_store ? 1 : 0
        };

        if (cfg.small) {
            const size_t tile_bytes = static_cast<size_t>(VRT) * BLK_Y *
                                      (BLK_X + 2 * radius) * sizeof(float);
            const auto result =
                create_pipeline(*d->gpu, d->pipeline_layout, gauss_code,
                                gauss_size, spec, BLK_X, BLK_Y, tile_bytes);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            cfg.pipeline = std::get<VkPipeline>(result);
        } else {
            {
                const auto result =
                    create_pipeline(*d->gpu, d->pipeline_layout, vert_code,
                                    vert_size, spec, V_BLK_X, V_BLK_Y, 0);
                if (std::holds_alternative<std::string>(result)) {
                    return set_error(std::get<std::string>(result));
                }
                cfg.v_pipeline = std::get<VkPipeline>(result);
            }
            {
                const auto result = create_pipeline(
                    *d->gpu, d->pipeline_layout, horiz_code, horiz_size, spec,
                    H_BLK_X, H_BLK_Y, h_lds ? h_tile : 0);
                if (std::holds_alternative<std::string>(result)) {
                    return set_error(std::get<std::string>(result));
                }
                cfg.h_pipeline = std::get<VkPipeline>(result);
            }
        }
    }
    d->tmp_total = tmp_total;
    // The two-pass scratch is one buffer, allocated per frame; the fused path
    // leaves it zero. A device that cannot bind it must fail at creation.
    if (tmp_total > 0) {
        if (auto e = vsfeel_frame_scratch_error(tmp_total, *d->gpu,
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
    vspapi->registerFunction("GaussBlur",
                             "clip:vnode:gpu;"
                             "sigma:float[]:opt;"
                             "device_id:int:opt;"
                             "num_streams:int:opt;",
                             "clip:vnode:gpu;", GaussCreate, nullptr, plugin);
}
