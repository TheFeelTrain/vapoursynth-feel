#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#if !defined(_WIN32)
#include <strings.h> // strcasecmp
#endif

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

namespace {

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// NLMeans reads the core's GPU resident source (and guide) frame planes
// directly or from per-frame copies on NVIDIA, and writes the output frame's
// planes in place: `vnode:gpu` in,
// `vnode:gpu` out with ffGPUOutput. There is no tile pool, no host upload, no
// download and no custom queue/fence: the core caches the temporal window's
// frames in VRAM and the exec pool carries synchronization as producer pairs.
//
// The sweep still needs to index an arbitrary temporal layer, and each layer is
// a separate VkBuffer. A small host-visible table (binding 0) is filled per
// frame with the device address of every (clip, channel, layer) plane, and a
// compose pass copies those planes once into one zero-padded device-local
// window (binding 1) so the sweep kernels use 32-bit offsets into a single
// buffer instead of 64-bit buffer-reference addressing on every load.

struct NLMeansSpecData {
    int32_t width;
    int32_t height;
    int32_t stride;
    int32_t pstride;
    int32_t ph;
    int32_t pad;
    int32_t s;
    int32_t d;
    int32_t ref;
    int32_t channels;
    int32_t wmode;
    float wref;
    float h2_inv_norm;
    int32_t guide_off;
    // Zero the compose pad stores; see PAD_ZERO in nlmeans.comp for why this is
    // a spec constant rather than a literal.
    float pad_zero;
    // Phase 3's row mapping: 1 preloads the hsum window in registers, 0
    // re-loads it per output row. The preload is a measured NVIDIA win and an
    // RDNA3 loss, so the host picks it (VSFEEL_NLMEANS_WEIGHT_PRELOAD).
    int32_t weight_preload;
    // Window ring depth (a power of two); one slot per layer when the ring did
    // not fit, which makes layer -> slot the identity.
    int32_t slots;
};

static constexpr std::array<VkSpecializationMapEntry, 17> spec_entries { {
    { 0, 0, sizeof(int32_t) },
    { 1, 4, sizeof(int32_t) },
    { 2, 8, sizeof(int32_t) },
    { 3, 12, sizeof(int32_t) },
    { 4, 16, sizeof(int32_t) },
    { 5, 20, sizeof(int32_t) },
    { 6, 24, sizeof(int32_t) },
    { 7, 28, sizeof(int32_t) },
    { 8, 32, sizeof(int32_t) },
    { 9, 36, sizeof(int32_t) },
    { 10, 40, sizeof(int32_t) },
    { 11, 44, sizeof(float) },
    { 12, 48, sizeof(float) },
    { 13, 52, sizeof(int32_t) },
    { 14, 56, sizeof(float) },
    { 15, 60, sizeof(int32_t) },
    { 16, 64, sizeof(int32_t) },
} };

// Workgroup tile geometry of the weight kernel (must match nlmeans.comp). A
// workgroup covers BLK_X x (VRT_RESULT*BLK_Y) output pixels, and its weight tile
// is VRT_RESULT*BLK_Y + 2s rows of a BLK_X + 2s wide distance array plus the
// BLK_X wide row sums: 20,480 B at s=8, inside the 32 KiB vsfeel designs for.
constexpr int BLK_X = 32;
constexpr int BLK_Y = 8;
constexpr int VRT_RESULT = 6;

// GPU-trace timestamp pool size: slot 0 is the frame start, then three stamps
// per weight+acc round (weight start, weight end, accumulation end).
constexpr uint32_t NLMEANS_TS_MAX = 130;
constexpr uint32_t NLMEANS_TS_RESERVED = 1;
constexpr uint32_t NLMEANS_TS_PER_ROUND = 3;

// One sweep-table variant per reachable temporal boundary count m=min(d, n).
struct Variant {
    uint32_t w_base {};
    uint32_t q_base {};
    uint32_t q_cnt {};
    std::vector<uint32_t> w_boff;
};

struct NLMeansData {
    VSNode * node {};
    VSNode * ref_node {}; // optional guide clip
    const VSVideoInfo * vi {};

    // u4a element width. f32 keeps the weights bit-comparable with the
    // reference; the shader's WeightBuf must match.
    static constexpr int64_t kWeightBytes = sizeof(float);

    int bits {}, elem_bytes {};
    // half input: the elements are 2 bytes like u16 but they are a float
    // format, so the storage type and the finish store's rounding differ
    bool half {};
    bool has_ref {};

    int ref_mode {}; // 0 luma, 1 chroma, 2 yuv, 3 rgb
    int channels {}; // processed channel count (1/2/3)
    int plane0 {};   // first processed VS plane
    bool process[3] { true, true, true };

    int d {}, a {}, s {}, wmode {};
    float h_param {}, wref_param {};

    int width {},
        height {}; // processed lattice dims (chroma-subsampled for UV)
    int stride {}; // plane stride in elements
    int64_t npix {};
    int pad {};     // padded-window margin (= a)
    int pstride {}; // padded tile pitch
    int ph {};      // padded tile height
    int64_t tile_elems {};
    int clips {};     // 1, or 2 with rclip
    int guide_off {}; // window tile offset of the guide half
    // Sweep entries per weight+acc round. One round's live set -- the weight
    // ring, the accumulators and the window -- is sized to stay inside the
    // GPU's last-level cache (see the sizing block in create()).
    uint32_t batch { 1 };
    int64_t ring_target { 96LL << 20 }; // per-round live-set target
    int64_t ring_bytes {};              // actual u4a ring bytes per frame
    int slots {};                       // u4a ring slots = (1 or 2) * batch

    // create()-time q-sweep tables (stride-8 rows), shared by all recordings
    std::vector<int> wq_host;
    std::vector<int> aq_host;
    std::vector<Variant> variants;

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    VkPipeline compose_pipeline {};
    VkPipeline weight_pipeline {};
    VkPipeline acc_pipeline {};
    GpuBuffer tables_wq {};
    GpuBuffer tables_aq {};

    // Zero-padded temporal window, persistent: `win_slots` tiles per (clip,
    // channel) in a ring keyed by frame number. A frame composes only the
    // layers whose slot does not already hold their frame, so consecutive
    // frames reuse the 2*NLM_D of 2*NLM_D+1 layers they share.
    GpuBuffer window {};
    int win_slots {};
    bool win_cache { true };
    // [clip][slot] -> frame number, or INT_MIN. Published only after a good
    // submit, like the staged-source tags.
    std::array<std::vector<int>, 2> win_tag {};
    std::mutex win_lock;

    // VSFEEL_NLMEANS_TIMING=1: per-frame host stage split (acquire/record/
    // submit). The host side is only those three under the API, but the split
    // still says whether the frame is host- or GPU-bound.
    bool host_timing { false };
    // Read the temporal window's planes from private device-local copies (see
    // gpu_stage_plane); off with VSFEEL_NLMEANS_STAGE=0.
    bool stage { true };
    // Interleaved U/V pair tiles for the chroma path; off with
    // VSFEEL_NLMEANS_PAIR=0.
    bool pair { false };
    bool pair_x2 { false }; // two pixels per thread in the accumulation kernel
    // Phase 3's register-preload mapping; off with
    // VSFEEL_NLMEANS_WEIGHT_PRELOAD=0 (default: NVIDIA).
    bool weight_preload { false };
    std::atomic<uint64_t> ht_acquire_ns {}, ht_record_ns {}, ht_submit_ns {},
        ht_total_ns {}, ht_n {};

    // VSFEEL_NLMEANS_GPUTRACE=1: one-shot per-batch GPU timestamps.
    bool gputrace { false };
    uint32_t gputrace_frame { 100 };
    VkQueryPool ts_query {};
    GpuBuffer ts_buf {};
    uint64_t * ts_map {};
    std::atomic<uint32_t> ts_armed {};

    ~NLMeansData() {
        if (host_timing && ht_n.load()) {
            const double n = static_cast<double>(ht_n.load());
            fprintf(stderr,
                    "[nlmeans-timing] frames=%.0f per-frame us: acquire=%7.1f "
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
        // pipelines, layouts and tables below are safe to destroy afterwards.
        if (pool_owned) {
            gpu->api->freeGPUExecPool(pool_owned);
            pool_owned = nullptr;
        }
        VkDevice dev = gpu->device;
        if (ts_query) {
            gpu->vk->vkDestroyQueryPool(dev, ts_query, nullptr);
        }
        gpu_destroy_buffer(*gpu, ts_buf);
        gpu_destroy_buffer(*gpu, tables_wq);
        gpu_destroy_buffer(*gpu, tables_aq);
        gpu_destroy_buffer(*gpu, window);
        if (acc_pipeline) {
            gpu->vk->vkDestroyPipeline(dev, acc_pipeline, nullptr);
        }
        if (weight_pipeline) {
            gpu->vk->vkDestroyPipeline(dev, weight_pipeline, nullptr);
        }
        if (compose_pipeline) {
            gpu->vk->vkDestroyPipeline(dev, compose_pipeline, nullptr);
        }
        if (pipeline_layout) {
            gpu->vk->vkDestroyPipelineLayout(dev, pipeline_layout, nullptr);
        }
        if (set_layout) {
            gpu->vk->vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
        }
    }

    // Set once the pool exists; declared here so the destructor can drain it.
    VSGPUExecPool * pool_owned {};
};

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size,
                const NLMeansSpecData & spec, bool weight_pass) {

    // Explicit wave32, same knob the legacy build used (measured neutral here).
    // No kernel here uses a subgroup intrinsic, so this is a launch-shape
    // choice, not a requirement: take the default when 32 is not on offer.
    //
    // LDS: only ENTRY_WEIGHT declares the two tiles,
    // `dist[VRT_RESULT*BY + 2*NLM_S][DIST_WP]` and `hsum[...][BX]`
    // (nlmeans.comp), sized here for BX=32, BY=8, VRT_RESULT and a search
    // radius of NLM_S = spec.s. DIST_WP pads the dist row to 16 bytes for the
    // vec4 box-sum loads.
    const uint32_t rows =
        VRT_RESULT * BLK_Y + 2 * static_cast<uint32_t>(spec.s);
    const uint32_t dist_w =
        static_cast<uint32_t>(BLK_X) + 2 * static_cast<uint32_t>(spec.s);
    const uint32_t dist_wp = (dist_w + 3u) & ~3u;
    const GpuWorkgroup workgroup {
        .x = static_cast<uint32_t>(BLK_X),
        .y = static_cast<uint32_t>(BLK_Y),
        .shared_bytes = weight_pass ? (rows * dist_wp + rows * BLK_X) * 4u : 0u
    };
    const uint32_t subgroup_size =
        gpu.has_subgroup_size(32, workgroup.invocations()) ? 32 : 0;
    return gpu_create_pipeline(
        gpu, code, code_size, layout, spec_entries.data(), &spec,
        static_cast<uint32_t>(spec_entries.size()), sizeof(spec), "nlmeans",
        subgroup_size, workgroup);
}

// Device address of a frame plane buffer, for the per-frame address table.
static VkDeviceAddress plane_address(const GPUDevice & gpu, VkBuffer buffer) {
    VkBufferDeviceAddressInfo info {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return gpu.vk->vkGetBufferDeviceAddress(gpu.device, &info);
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * nlmeans_gpu_frame(NLMeansData * d, int n,
                                         VSFrameContext * frameCtx,
                                         VSCore * core, const VSAPI * vsapi) {

    const int C = d->channels;
    const int L = 2 * d->d + 1;
    const int plane0 = d->plane0;
    const int numPlanes = d->vi->format.numPlanes;
    const int nf = d->vi->numFrames;

    // frames[l] is the frame at clamp(n - d + l, 0, nf-1). The sweep variant
    // only ever reads layers [d-m, d+m], so the clamped ends are never touched
    // by a kernel; carrying them keeps the table full and the indexing simple.
    std::vector<const VSFrame *> frames(L);
    std::vector<const VSFrame *> rframes(d->has_ref ? L : 0);
    for (int l = 0; l < L; ++l) {
        const int idx = std::clamp(n - d->d + l, 0, nf - 1);
        frames[l] = vsfeel_get_frame(
            vsapi, idx, d->node, frameCtx, "NLMeans",
            "a temporal source frame could not be fetched", d->gpu.get());
        if (!frames[l]) {
            for (int u = 0; u <= l; ++u) {
                vsapi->freeFrame(frames[u]);
                if (d->has_ref) {
                    vsapi->freeFrame(rframes[u]);
                }
            }
            return nullptr;
        }
        if (d->has_ref) {
            rframes[l] = vsfeel_get_frame(
                vsapi, idx, d->ref_node, frameCtx, "NLMeans",
                "a temporal reference frame could not be fetched",
                d->gpu.get());
            if (!rframes[l]) {
                for (int u = 0; u <= l; ++u) {
                    vsapi->freeFrame(frames[u]);
                    vsapi->freeFrame(rframes[u]);
                }
                return nullptr;
            }
        }
    }
    const VSFrame * center = frames[d->d];

    bool all_process = true;
    for (int p = 0; p < numPlanes; ++p) {
        all_process &= d->process[p];
    }

    auto cleanup_frames = [&] {
        for (int l = 0; l < L; ++l) {
            vsapi->freeFrame(frames[l]);
            if (d->has_ref) {
                vsapi->freeFrame(rframes[l]);
            }
        }
    };

    // Unprocessed planes ride along from the center frame, keeping their own
    // producer pairs; everything processed is written by this submission.
    // newVideoFrame2 infers residency from the plane sources, so a frame with no
    // source plane at all has to come from newGPUVideoFrame.
    const int pl[] = { 0, 1, 2 };
    const VSFrame * fr[] = { d->process[0] ? nullptr : center,
                             d->process[1] ? nullptr : center,
                             d->process[2] ? nullptr : center };
    VSFrame * dst =
        all_process
            ? d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                            d->vi->height, center, core)
            : vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height,
                                    fr, pl, center, core);
    if (!dst) {
        vsfeel_trace_error("NLMeans", n, "failed to allocate the output frame",
                           d->gpu.get());
        vsapi->setFilterError("NLMeans: failed to allocate the output frame",
                              frameCtx);
        cleanup_frames();
        return nullptr;
    }

    auto t0 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};
    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");

    char errbuf[512] {};
    VSGPUExecContext * ctx =
        d->gpu->api->gpuExecAcquire(d->pool_owned, errbuf, sizeof(errbuf));
    auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
            ctx = nullptr;
        }
        vsfeel_trace_error("NLMeans", n, message, d->gpu.get());
        vsapi->setFilterError(("NLMeans: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        cleanup_frames();
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    auto t1 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);

    const bool gputrace = d->gputrace &&
                          n == static_cast<int>(d->gputrace_frame) &&
                          d->ts_armed.exchange(1) == 0;
    uint32_t ts_used = 0;
    if (gputrace) {
        d->gpu->vk->vkCmdResetQueryPool(cmd, d->ts_query, 0, NLMEANS_TS_MAX);
        d->gpu->vk->vkCmdWriteTimestamp2(
            cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, d->ts_query, 0);
        ts_used = NLMEANS_TS_RESERVED;
    }

    // Per-frame scratch, handed to the context and recycled when the
    // submission retires. The weight ring dominates and is sized for the
    // 128 MiB ring budget below.
    GpuBuffer u4a {}, u2 {}, u5 {};
    if (auto e = gpu_frame_buffer(*d->gpu, core, ctx,
                                  static_cast<VkDeviceSize>(d->npix) *
                                      d->slots * NLMeansData::kWeightBytes,
                                  u4a);
        !e.empty()) {
        return fail("weight ring: " + e);
    }
    if (auto e = gpu_frame_buffer(
            *d->gpu, core, ctx,
            static_cast<VkDeviceSize>(d->npix) * (C + 1) * sizeof(float), u2);
        !e.empty()) {
        return fail("accumulator buffer: " + e);
    }
    if (auto e = gpu_frame_buffer(
            *d->gpu, core, ctx,
            static_cast<VkDeviceSize>(d->npix) * sizeof(float), u5);
        !e.empty()) {
        return fail("max-weight buffer: " + e);
    }

    // The zero-padded temporal window the sweep reads: it is persistent, a ring
    // of win_slots tiles per (clip, channel) keyed by frame number, so the
    // compose pass only writes the layers this frame does not share with the
    // frames still in the ring. `win_base` is the slot layer 0 lives in.
    const int win_mask_bits = d->win_slots - 1;
    const int win_base = d->win_cache ? ((n - d->d) & win_mask_bits) : 0;
    uint64_t win_mask[2] { 0, 0 };
    // Slots this frame's compose writes, published to the tags after a good
    // submit (a failed one must not claim bytes nobody wrote).
    struct WinWrite {
        int clip, slot, frame;
    };
    std::array<WinWrite, 2 * 34> win_writes {};
    int win_write_count = 0;
    std::unique_lock<std::mutex> win_guard(d->win_lock, std::defer_lock);
    if (d->win_cache) {
        // The ring's tiles are written by earlier submissions and read here, so
        // this frame starts behind their stores; holding the lock to the submit
        // is what makes record order the submission order the ring needs. Only
        // the compute stage is involved (the ring is written by the compose
        // dispatch, never by a copy), so a compute barrier is the whole
        // dependency.
        win_guard.lock();
        {
            // Buffer-scoped: only the window ring crosses submissions here, so
            // the dependency does not have to flush every other buffer's
            // caches the way a whole-queue barrier does.
            VkBufferMemoryBarrier2 bb {};
            bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            bb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bb.buffer = d->window.buffer;
            bb.offset = 0;
            bb.size = VK_WHOLE_SIZE;
            VkDependencyInfo dep {};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.bufferMemoryBarrierCount = 1;
            dep.pBufferMemoryBarriers = &bb;
            d->gpu->vk->vkCmdPipelineBarrier2(cmd, &dep);
        }
        for (int clip = 0; clip < d->clips; ++clip) {
            for (int l = 0; l < L; ++l) {
                const int f = std::clamp(n - d->d + l, 0, nf - 1);
                const int slot = (win_base + l) & win_mask_bits;
                if (d->win_tag[clip][slot] == f) {
                    continue;
                }
                win_mask[clip] |= uint64_t(1) << l;
                if (win_write_count < static_cast<int>(win_writes.size())) {
                    win_writes[win_write_count++] = { clip, slot, f };
                }
            }
        }
    } else {
        win_mask[0] = win_mask[1] =
            L >= 64 ? ~uint64_t(0) : ((uint64_t(1) << L) - 1);
    }

    // Address table: [0, C*L) source planes, [C*L, 2*C*L) guide planes.
    GpuBuffer addr {};
    if (auto e = gpu_make_buffer(*d->gpu, core,
                                 static_cast<VkDeviceSize>(2) * C * L *
                                     sizeof(VkDeviceAddress),
                                 addr,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        !e.empty()) {
        return fail("address table: " + e);
    }
    d->gpu->api->gpuExecUsesBuffer(ctx, addr.handle);
    auto * table = static_cast<VkDeviceAddress *>(addr.mapped);
    if (table == nullptr) {
        return fail("address table is not host visible");
    }
    // The compose pass is the only reader of these planes, and a private
    // device-local copy is what makes those reads fast here (see
    // gpu_stage_plane). Each staged plane keeps its own buffer alive for the
    // submission through the exec context.
    std::vector<GpuBuffer> staged;
    bool any_staged = false;
    for (int c = 0; c < C; ++c) {
        for (int l = 0; l < L; ++l) {
            VSVulkanPlaneInfo sp {};
            if (d->gpu->api->getGPUPlane(frames[l], plane0 + c, &sp)) {
                return fail("source plane " + std::to_string(plane0 + c) +
                            " is not GPU resident");
            }
            if (d->stage) {
                staged.emplace_back();
                if (auto e = gpu_stage_plane(
                        *d->gpu, core, ctx, cmd, sp, staged.back(),
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
                    !e.empty()) {
                    return fail("staged source: " + e);
                }
                table[c * L + l] = plane_address(*d->gpu, staged.back().buffer);
                any_staged = true;
            } else {
                table[c * L + l] = plane_address(*d->gpu, sp.buffer);
            }
            if (d->has_ref) {
                VSVulkanPlaneInfo gp {};
                if (d->gpu->api->getGPUPlane(rframes[l], plane0 + c, &gp)) {
                    return fail("guide plane " + std::to_string(plane0 + c) +
                                " is not GPU resident");
                }
                if (d->stage) {
                    staged.emplace_back();
                    if (auto e = gpu_stage_plane(
                            *d->gpu, core, ctx, cmd, gp, staged.back(),
                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
                        !e.empty()) {
                        return fail("staged guide: " + e);
                    }
                    table[C * L + c * L + l] =
                        plane_address(*d->gpu, staged.back().buffer);
                } else {
                    table[C * L + c * L + l] =
                        plane_address(*d->gpu, gp.buffer);
                }
            } else {
                table[C * L + c * L + l] = table[c * L + l];
            }
        }
    }
    if (any_staged) {
        gpu_stage_barrier(*d->gpu, cmd);
    }
    // The table may have landed in the host-visible VRAM BAR, whose mapping is
    // write-combined: without this the GPU can read a stale pointer, or a
    // half-written one, before the CPU store buffer drains.
    store_fence();

    VkBuffer dst_buf[3] {};
    for (int c = 0; c < C; ++c) {
        VSVulkanPlaneInfo dp {};
        if (d->gpu->api->getGPUPlane(dst, plane0 + c, &dp)) {
            return fail("output plane " + std::to_string(plane0 + c) +
                        " is not GPU resident");
        }
        dst_buf[c] = dp.buffer;
    }
    for (int c = C; c < 3; ++c) {
        // C is the validated channel count (1..3), so this only fills the
        // unused tail; the analyzer cannot see that bound.
        // NOLINTNEXTLINE(clang-analyzer-security.ArrayBound)
        dst_buf[c] = dst_buf[0];
    }

    const VkBuffer buffers[10] { addr.buffer,         d->window.buffer,
                                 dst_buf[0],          dst_buf[1],
                                 dst_buf[2],          d->tables_wq.buffer,
                                 d->tables_aq.buffer, u4a.buffer,
                                 u2.buffer,           u5.buffer };
    gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 10);

    // Compose: copy every (clip, channel, layer) plane into its padded tile.
    // The sweep then reads one buffer with 32-bit offsets.
    vsfeel_trace_mark("compose");
    {
        const uint32_t cgx =
            static_cast<uint32_t>((d->pstride + BLK_X - 1) / BLK_X);
        const uint32_t cgy = static_cast<uint32_t>((d->ph + BLK_Y - 1) / BLK_Y);
        // The workgroups of the layers already resident in the ring return at
        // once; what is left is the layers this frame newly needs.
        if (win_mask[0] != 0 || win_mask[1] != 0) {
            const int32_t c_push[5] {
                static_cast<int32_t>(static_cast<uint32_t>(win_mask[0])),
                static_cast<int32_t>(static_cast<uint32_t>(win_mask[0] >> 32)),
                static_cast<int32_t>(static_cast<uint32_t>(win_mask[1])),
                static_cast<int32_t>(static_cast<uint32_t>(win_mask[1] >> 32)),
                static_cast<int32_t>(win_base)
            };
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          d->compose_pipeline);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, c_push,
                               sizeof(c_push));
            d->gpu->vk->vkCmdDispatch(
                cmd, cgx, cgy,
                static_cast<uint32_t>(d->clips) *
                    static_cast<uint32_t>(d->pair ? L : C * L));
            gpu_barrier(*d->gpu, cmd);
        }
    }

    const uint32_t gx = static_cast<uint32_t>((d->width + BLK_X - 1) / BLK_X);
    // The two-pixel accumulation kernel halves the x extent of its dispatch.
    const uint32_t gx_acc = static_cast<uint32_t>(
        ((d->pair_x2 ? d->width / 2 : d->width) + BLK_X - 1) / BLK_X);
    const uint32_t gy_w = static_cast<uint32_t>(
        (d->height + VRT_RESULT * BLK_Y - 1) / (VRT_RESULT * BLK_Y));
    const uint32_t gy = static_cast<uint32_t>((d->height + BLK_Y - 1) / BLK_Y);

    const Variant & v = d->variants[std::min(d->d, n)];

    // Interleaved weight/accumulation rounds: a round's weights overwrite the
    // shared u4a slot ring, so its accumulation MUST complete (barrier) before
    // the next round's weights launch. Rounds pack many sweep entries each.
    uint32_t q0 = 0;
    size_t bi = 0;
    while (q0 < v.q_cnt) {
        const uint32_t nb = std::min<uint32_t>(d->batch, v.q_cnt - q0);
        const uint32_t p0 = v.w_boff[bi];
        const uint32_t p1 = v.w_boff[bi + 1];

        if (gputrace && ts_used < NLMEANS_TS_MAX) {
            // COMPUTE_SHADER, not TOP_OF_PIPE: gpu_barrier only names the
            // compute stage, so a top-of-pipe stamp is free to be taken before
            // the previous round's accumulation retires.
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, d->ts_query,
                ts_used++);
        }
        {
            const int32_t w_push[5] { static_cast<int32_t>(v.w_base + p0), 0, 0,
                                      0, static_cast<int32_t>(win_base) };
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          d->weight_pipeline);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, w_push,
                               sizeof(w_push));
            d->gpu->vk->vkCmdDispatch(cmd, gx, gy_w, p1 - p0);
        }
        gpu_barrier(*d->gpu, cmd);
        if (gputrace && ts_used < NLMEANS_TS_MAX) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->ts_query,
                ts_used++);
        }

        {
            const int32_t a_push[5] { static_cast<int32_t>(v.q_base + q0),
                                      static_cast<int32_t>(nb), bi == 0 ? 1 : 0,
                                      q0 + nb >= v.q_cnt ? 1 : 0,
                                      static_cast<int32_t>(win_base) };
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          d->acc_pipeline);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, a_push,
                               sizeof(a_push));
            d->gpu->vk->vkCmdDispatch(cmd, gx_acc, gy, 1);
        }
        gpu_barrier(*d->gpu, cmd);
        if (gputrace && ts_used < NLMEANS_TS_MAX) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->ts_query,
                ts_used++);
        }

        q0 += nb;
        ++bi;
    }
    if (gputrace) {
        d->gpu->vk->vkCmdCopyQueryPoolResults(
            cmd, d->ts_query, 0, ts_used, d->ts_buf.buffer, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }
    auto t2 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    // The pool turns the source planes' producer pairs into device-side waits
    // and publishes the output's producers; frames stay alive until the
    // submission completes. Clamped layers map several entries to one frame, so
    // identical frames are declared once.
    for (int l = 0; l < L; ++l) {
        bool dup = false;
        for (int u = 0; u < l; ++u) {
            dup |= frames[u] == frames[l];
        }
        if (!dup) {
            d->gpu->api->gpuExecReadsFrame(ctx, frames[l]);
        }
        if (d->has_ref) {
            dup = false;
            for (int u = 0; u < l; ++u) {
                dup |= rframes[u] == rframes[l];
            }
            if (!dup) {
                d->gpu->api->gpuExecReadsFrame(ctx, rframes[l]);
            }
        }
    }
    for (int c = 0; c < C; ++c) {
        d->gpu->api->gpuExecWritesPlane(ctx, dst, plane0 + c);
    }

    vsfeel_trace_mark("submit");
    uint64_t signaled = 0;
    const int submit_error =
        d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf));
    ctx = nullptr; // consumed either way
    if (submit_error) {
        return fail("submit failed: "s + errbuf);
    }
    // Publish the window slots only now: a failed submit must not claim tiles
    // nobody wrote. From here the queue owns their contents.
    for (int i = 0; i < win_write_count; ++i) {
        const WinWrite & w = win_writes[i];
        d->win_tag[w.clip][w.slot] = w.frame;
    }
    if (win_guard.owns_lock()) {
        win_guard.unlock();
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
        if (d->gpu->api->gpuExecWaitValue(d->pool_owned, signaled, perr,
                                          sizeof(perr)) == gdDrained) {
            const double period = d->gpu->limits.timestampPeriod;
            const auto us = [period](uint64_t a, uint64_t b) {
                return static_cast<double>(b - a) * period / 1000.0;
            };
            const uint64_t * ts = d->ts_map;
            double sum_w = 0.0, sum_a = 0.0, sum_gap = 0.0;
            double first_w = 0.0, first_a = 0.0, first_gap = 0.0;
            uint32_t nw = 0;
            uint64_t prev = ts[0];
            for (uint32_t s = NLMEANS_TS_RESERVED;
                 s + NLMEANS_TS_PER_ROUND - 1 < ts_used;
                 s += NLMEANS_TS_PER_ROUND) {
                const double gap = us(prev, ts[s]);
                const double w = us(ts[s], ts[s + 1]);
                const double a = us(ts[s + 1], ts[s + 2]);
                if (s == NLMEANS_TS_RESERVED) {
                    first_gap = gap;
                    first_w = w;
                    first_a = a;
                } else {
                    sum_gap += gap;
                    sum_w += w;
                    sum_a += a;
                    ++nw;
                }
                prev = ts[s + 2];
            }
            const uint32_t rounds =
                (ts_used - NLMEANS_TS_RESERVED) / NLMEANS_TS_PER_ROUND;
            fprintf(
                stderr,
                "[nlmeans-gpu] n=%d batches=%u total=%.1fus first gap=%.1f w=%.1f a=%.1f "
                "rest_avg gap=%.1f w=%.1f a=%.1f\n",
                n, rounds, us(ts[0], prev), first_gap, first_w, first_a,
                nw ? sum_gap / nw : 0.0, nw ? sum_w / nw : 0.0,
                nw ? sum_a / nw : 0.0);
        } else {
            fprintf(stderr, "[nlmeans-gpu] probe wait failed: %s\n", perr);
        }
    }

    cleanup_frames();
    return dst;
}

static const VSFrame * VS_CC NLMeansGetFrame(int n, int activationReason,
                                             void * instanceData,
                                             [[maybe_unused]] void ** frameData,
                                             VSFrameContext * frameCtx,
                                             VSCore * core,
                                             const VSAPI * vsapi) {

    NLMeansData * d = static_cast<NLMeansData *>(instanceData);

    if (activationReason == arInitial) {
        const int L = 2 * d->d + 1;
        for (int l = 0; l < L; ++l) {
            const int idx = std::clamp(n - d->d + l, 0, d->vi->numFrames - 1);
            vsapi->requestFrameFilter(idx, d->node, frameCtx);
            if (d->has_ref) {
                vsapi->requestFrameFilter(idx, d->ref_node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    return nlmeans_gpu_frame(d, n, frameCtx, core, vsapi);
}

static void VS_CC NLMeansFree(void * instanceData,
                              [[maybe_unused]] VSCore * core,
                              const VSAPI * vsapi) {

    NLMeansData * d = static_cast<NLMeansData *>(instanceData);
    if (d->ref_node) {
        vsapi->freeNode(d->ref_node);
    }
    vsapi->freeNode(d->node);
    delete d;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

// Case-insensitive compare for the `channels` argument. strcasecmp is
// POSIX-only and _stricmp is its Windows spelling; keeping both behind this
// name keeps the platform difference out of the call sites.
static bool iequals(const char * x, const char * y) {
#if defined(_WIN32)
    return _stricmp(x, y) == 0;
#else
    return strcasecmp(x, y) == 0;
#endif
}

static void VS_CC NLMeansCreate(const VSMap * in, VSMap * out,
                                [[maybe_unused]] void * userData, VSCore * core,
                                const VSAPI * vsapi) {

    auto d { std::make_unique<NLMeansData>() };

    d->host_timing = vsfeel_debug_probe("VSFEEL_NLMEANS_TIMING");

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("NLMeans", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("NLMeans: " + error_message).c_str());
        vsapi->freeNode(d->node);
        if (d->ref_node) {
            vsapi->freeNode(d->ref_node);
        }
    };

    d->ref_node = vsapi->mapGetNode(in, "rclip", 0, &error);
    d->has_ref = d->ref_node != nullptr;
    if (d->has_ref) {
        const VSVideoInfo * rvi = vsapi->getVideoInfo(d->ref_node);
        if (!vsh::isSameVideoInfo(rvi, d->vi) ||
            rvi->numFrames != d->vi->numFrames || rvi->width != d->vi->width ||
            rvi->height != d->vi->height) {
            return set_error("\"rclip\" must match the source clip's format, "
                             "dimensions and frame count.");
        }
    }

    const auto & fmt = d->vi->format;
    if (!vsh::isConstantVideoFormat(d->vi) ||
        (fmt.sampleType == stInteger && fmt.bitsPerSample != 16) ||
        (fmt.sampleType == stFloat && fmt.bitsPerSample != 32 &&
         fmt.bitsPerSample != 16)) {
        return set_error(
            "input bitdepth must be u16 (16-bit integer), f16 or f32 (16/32-bit float).");
    }
    d->bits = fmt.bitsPerSample;
    d->half = fmt.sampleType == stFloat && d->bits == 16;
    d->elem_bytes = fmt.bytesPerSample;

    if (d->vi->numFrames <= 0) {
        return set_error("clip frame count must be known and positive.");
    }

    if (d->vi->width <= 0 || d->vi->height <= 0) {
        return set_error("clip must have constant dimensions.");
    }
    if (d->vi->width > 8192 || d->vi->height > 8192) {
        return set_error("8192x8192 is the highest supported resolution.");
    }

    enum { REF_LUMA = 0, REF_CHROMA = 1, REF_YUV = 2, REF_RGB = 3 };

    int dd = vsh::int64ToIntS(vsapi->mapGetInt(in, "d", 0, &error));
    if (error) {
        dd = 1;
    }
    if (dd < 0 || dd > 16) {
        return set_error("\"d\" must be 0..16.");
    }

    int aa = vsh::int64ToIntS(vsapi->mapGetInt(in, "a", 0, &error));
    if (error) {
        aa = 2;
    }
    if (aa < 1 || aa > 64) {
        return set_error("\"a\" must be 1..64.");
    }

    int ss = vsh::int64ToIntS(vsapi->mapGetInt(in, "s", 0, &error));
    if (error) {
        ss = 4;
    }
    if (ss < 0 || ss > 8) {
        return set_error("\"s\" must be 0..8.");
    }

    d->h_param = static_cast<float>(vsapi->mapGetFloat(in, "h", 0, &error));
    if (error) {
        d->h_param = 1.2f;
    }
    // +Inf would make h2_inv_norm 0 and the filter an unweighted box mean; the
    // reference rejects every non-finite h.
    if (!std::isfinite(d->h_param) || d->h_param <= 0.0f) {
        return set_error("\"h\" must be finite and > 0.");
    }

    d->wmode = vsh::int64ToIntS(vsapi->mapGetInt(in, "wmode", 0, &error));
    if (error) {
        d->wmode = 0;
    }
    if (d->wmode < 0 || d->wmode > 3) {
        return set_error("\"wmode\" must be 0..3.");
    }

    d->wref_param =
        static_cast<float>(vsapi->mapGetFloat(in, "wref", 0, &error));
    if (error) {
        d->wref_param = 1.0f;
    }
    if (!std::isfinite(d->wref_param) || d->wref_param < 0.0f) {
        return set_error("\"wref\" must be >= 0.");
    }

    // device_id and num_streams are registered but never read: the core owns
    // the one device and sizes in-flight depth itself (exec pool ring).

    const char * chstr = vsapi->mapGetData(in, "channels", 0, &error);
    if (error || !chstr) {
        chstr = "auto";
    }

    switch (fmt.colorFamily) {
    case cfGray:
        if (!(iequals(chstr, "Y") || iequals(chstr, "auto"))) {
            return set_error("\"channels\" must be 'Y' with Gray.");
        }
        d->ref_mode = REF_LUMA;
        d->channels = 1;
        d->plane0 = 0;
        break;
    case cfYUV:
        if (iequals(chstr, "YUV")) {
            if (fmt.subSamplingW != 0 || fmt.subSamplingH != 0) {
                return set_error("\"channels\"='YUV' requires 4:4:4.");
            }
            d->ref_mode = REF_YUV;
            d->channels = 3;
            d->plane0 = 0;
        } else if (iequals(chstr, "Y") || iequals(chstr, "auto")) {
            d->ref_mode = REF_LUMA;
            d->channels = 1;
            d->plane0 = 0;
        } else if (iequals(chstr, "UV")) {
            d->ref_mode = REF_CHROMA;
            d->channels = 2;
            d->plane0 = 1;
        } else {
            return set_error("\"channels\" must be 'YUV', 'Y' or 'UV' with "
                             "YUV.");
        }
        break;
    case cfRGB:
        if (!(iequals(chstr, "RGB") || iequals(chstr, "auto"))) {
            return set_error("\"channels\" must be 'RGB' with RGB.");
        }
        d->ref_mode = REF_RGB;
        d->channels = 3;
        d->plane0 = 0;
        break;
    default:
        return set_error("unsupported color family.");
    }

    const int ssw = fmt.subSamplingW;
    const int ssh = fmt.subSamplingH;
    d->width = (d->ref_mode == REF_CHROMA) ? d->vi->width >> ssw : d->vi->width;
    d->height =
        (d->ref_mode == REF_CHROMA) ? d->vi->height >> ssh : d->vi->height;

    if (2 * aa + 1 > d->width || 2 * aa + 1 > d->height) {
        return set_error("\"a\" is too large: the research window (2*a+1) is "
                         "larger than the frame.");
    }

    d->d = dd;
    d->a = aa;
    d->s = ss;

    for (int p = 0; p < 3; ++p) {
        d->process[p] = p >= d->plane0 && p < d->plane0 + d->channels;
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }

    d->stage =
        env_flag_or("VSFEEL_NLMEANS_STAGE", vsfeel_stage_default(*d->gpu));
    // Phase 3's register preload is a measured NVIDIA win and an RDNA3 loss,
    // so it comes from the device policy (src/vsfeel_devices.h), not the OS.
    d->weight_preload =
        env_flag_or("VSFEEL_NLMEANS_WEIGHT_PRELOAD",
                    vsfeel_gpu_gates(*d->gpu).nlmeans_weight_preload);
    // The pair tile packs the two chroma channels into one 32-bit element, so
    // it exists only on the UV path and only for the 16-bit io widths.
    // Measured flat on the RX 7900 XTX (+0.4%, inside the arm spread) and
    // +8.7% on the RTX 5060, so it ships for every vendor with an opt-out.
    d->pair = d->bits == 16 && d->ref_mode == REF_CHROMA && d->channels == 2 &&
              env_flag_or("VSFEEL_NLMEANS_PAIR", true);
    // Persistent window ring: a frame composes only the temporal layers whose
    // slot does not already hold its frame. VSFEEL_NLMEANS_WINCACHE=0 composes
    // the whole window every frame (the A/B arm, and the pre-ring behaviour).
    d->win_cache = env_flag_or("VSFEEL_NLMEANS_WINCACHE", true);

    // The plane geometry has to be the one the core's GPU frames carry, because
    // kernel addressing is STRIDE elements per row (see vsfeel_probe_strides).
    int plane_stride[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      d->elem_bytes, plane_stride);
        !e.empty()) {
        return set_error(e);
    }
    d->stride = plane_stride[d->plane0];
    d->npix = static_cast<int64_t>(d->stride) * d->height;
    // The pair kernel owns both pixels of a pair in one thread and reads
    // vec2/vec4-aligned spans, so the lattice, plane pitch and u4a layer
    // stride must be even (the latter is npix, also the sc-load alignment).
    d->pair_x2 = d->width % 2 == 0 && d->stride % 2 == 0 && d->npix % 2 == 0 &&
                 env_flag_or("VSFEEL_NLMEANS_PAIR_X2", true);
    // UV processes plane 1; the label must name the plane actually checked.
    const std::string plane_what = "plane " + std::to_string(d->plane0);
    if (auto e = vsfeel_plane_range_error(static_cast<VkDeviceSize>(d->stride),
                                          d->height, d->elem_bytes, *d->gpu,
                                          plane_what.c_str());
        !e.empty()) {
        return set_error(e);
    }

    // Zero-padded temporal window geometry. PAD = a makes every OOB candidate
    // read land in the zero margin, which is the reference's zero border.
    d->pad = d->a;
    d->pstride = (d->width + 2 * d->pad + 7) & ~7;
    d->ph = d->height + 2 * d->pad;
    d->tile_elems = static_cast<int64_t>(d->pstride) * d->ph;
    d->clips = d->has_ref ? 2 : 1;
    // The window is a ring of frame slots: a layer's tile is at
    // (clip*C + channel)*win_slots + slot, and the guide half starts one band
    // of slots later. Slots are a power of two so layer -> slot is an AND, and
    // the ring spans the widest in-flight window: 2d+1 layers plus the frames
    // the exec pool keeps queued (its depth, the bound the staged rings use).
    {
        VSCoreInfo info {};
        vsapi->getCoreInfo(core, &info);
        const int depth = std::clamp(info.numThreads, 2, 8);
        const int want = d->win_cache ? (2 * dd + 1) + depth - 1 : (2 * dd + 1);
        d->win_slots = 1;
        while (d->win_slots < want) {
            d->win_slots <<= 1;
        }
        if (d->win_slots > 64) {
            return set_error("\"d\" needs more window slots than the ring "
                             "supports; lower it.");
        }
    }
    // Pair tiles halve the tile count (both channels in one), so the guide
    // half starts one tile run later.
    d->guide_off =
        d->has_ref ? (d->pair ? d->win_slots : d->channels * d->win_slots) : 0;

    // Sweep entries per weight+acc round, sized so one round's live set fits the
    // GPU's last-level cache. That set is the f32 weight ring (one slot per
    // field, two for a temporal offset because the accumulation reads the
    // temporal mirror back at a shifted pixel), the interleaved accumulators and
    // the window. Both kernels then touch a round of weights that stays in L2
    // instead of streaming it through DRAM; the 128 MiB f32 ring this replaces
    // put every round past the card's 96 MiB Infinity Cache, which cost ~15% on
    // luma and ~12% on chroma (jpbd 1080p, d=2). The trade is the extra rounds:
    // their accumulator traffic grows as 1/batch and is bounded here.
    {
        const int64_t ring_slots_per_entry = (dd == 0) ? 1 : 2;
        const int64_t acc_bytes = d->npix * (d->channels + 2) * sizeof(float);
        const int64_t window_bytes = d->clips * d->channels * (2 * dd + 1) *
                                     d->tile_elems * d->elem_bytes;
        const int64_t ring_bytes_per_entry =
            ring_slots_per_entry * d->npix * NLMeansData::kWeightBytes;
        // The tuned 96 MiB is the 7900 XTX's last-level cache. A part with a
        // table entry plans min(tuned, cache); an unknown part used to get the
        // 32 MiB floor, which cannot fit even one round's live set (acc +
        // window + ring is ~62 MiB at 1080p d=2) and so degenerated to batch 1
        // (62 rounds, ~3x the accumulator re-traffic). Unknown parts now get
        // the tuned plan (Y +15.5%, UV +2.0% on an RTX 5060 at 1080p16 d=2; the
        // plateau runs 128-224 MiB). VSFEEL_NLMEANS_RING_TARGET overrides the
        // target in MiB, and the VRAM clamp still applies.
        int64_t target;
        if (const VkDeviceSize llc =
                vsfeel_gpu_llc_bytes(d->gpu->vendor_id, d->gpu->device_id);
            llc != 0) {
            target = std::min<int64_t>(d->ring_target, llc);
        } else {
            target = d->ring_target;
        }
        if (const int mib = env_int("VSFEEL_NLMEANS_RING_TARGET", 0); mib > 0) {
            target = static_cast<int64_t>(mib) << 20;
        }
        if (const VkDeviceSize budget = vsfeel_vram_limit(*d->gpu, core);
            budget > 0) {
            target =
                std::min<int64_t>(target, static_cast<int64_t>(budget / 16));
        }
        d->ring_target = target;
        // Clamp against the sweep's own entry count (each round carries whole
        // entries) and against the device's Z group-count limit: the weight
        // dispatch's Z is the round's row count, one row per field, two rows per
        // temporal entry. Vulkan guarantees at least 65535 there.
        const int64_t spt_side = 2LL * aa + 1;
        const int64_t entries = ((2LL * dd + 1) * spt_side * spt_side - 1) / 2;
        const int64_t rows_per_entry = (dd == 0) ? 1 : 2;
        const int64_t z_limit = std::max<int64_t>(
            static_cast<int64_t>(d->gpu->limits.maxComputeWorkGroupCount[2]) /
                rows_per_entry,
            1);
        int64_t batch = (target - acc_bytes - window_bytes) /
                        std::max<int64_t>(ring_bytes_per_entry, 1);
        const int batch_env = env_int("VSFEEL_NLMEANS_PACK", 0);
        if (batch_env > 0) {
            batch = batch_env;
        }
        batch = std::clamp<int64_t>(
            batch, 1,
            std::min<int64_t>(16384, std::min<int64_t>(z_limit, entries)));
        d->batch = static_cast<uint32_t>(batch);
        d->ring_bytes = batch * ring_bytes_per_entry;
        // One round is the smallest plan there is, so a device that cannot host
        // it fails at creation rather than on every frame. The allowance is the
        // per-frame memory rule (an eighth of the VRAM), not the cache target:
        // the 4K f32 d=2 window alone is 159 MiB.
        const int64_t live = d->ring_bytes + acc_bytes + window_bytes;
        if (const VkDeviceSize allowance = vsfeel_vram_limit(*d->gpu, core);
            allowance > 0 && live > static_cast<int64_t>(allowance / 8)) {
            const double mib = 1024.0 * 1024.0;
            char msg[420];
            snprintf(msg, sizeof(msg),
                     "one weight+acc round needs %.1f MiB (ring %.1f + "
                     "accumulators %.1f + window %.1f), more than an eighth of "
                     "the %.1f MiB VRAM allowance; lower \"d\", \"a\" or the "
                     "frame size",
                     static_cast<double>(live) / mib,
                     static_cast<double>(d->ring_bytes) / mib,
                     static_cast<double>(acc_bytes) / mib,
                     static_cast<double>(window_bytes) / mib,
                     static_cast<double>(allowance) / mib);
            return set_error(msg);
        }
    }
    d->slots = ((dd == 0) ? 1 : 2) * static_cast<int>(d->batch);

    // Every per-frame buffer's size is fixed by now. Reject one the device's
    // storage range cannot bind here, not on every get_frame; the frame-time
    // allocation keeps the same check as a backstop.
    {
        const struct {
            int64_t bytes;
            const char * what;
        } buffers[] = {
            { d->ring_bytes, "weight ring" },
            { d->npix * (d->channels + 1) * static_cast<int64_t>(sizeof(float)),
              "accumulator buffer" },
            { d->npix * static_cast<int64_t>(sizeof(float)),
              "max-weight buffer" },
            // The ring's whole allocation: one persistent buffer that has to
            // fit one descriptor's range.
            { d->clips * static_cast<int64_t>(d->channels) * d->win_slots *
                  d->tile_elems * d->elem_bytes,
              "temporal window" },
            { 2 * static_cast<int64_t>(d->channels) * (2 * dd + 1) *
                  static_cast<int64_t>(sizeof(VkDeviceAddress)),
              "address table" },
        };
        for (const auto & b : buffers) {
            if (auto e = vsfeel_frame_scratch_error(
                    static_cast<VkDeviceSize>(b.bytes), *d->gpu, b.what);
                !e.empty()) {
                return set_error(e);
            }
        }
    }

    // int32 addressing bound of the device-side layouts (the reference falls
    // back to 64-bit indices here; we reject instead)
    {
        const int64_t window_elems =
            d->clips * d->channels * d->win_slots * d->tile_elems;
        const int64_t idx_max = std::max(
            { d->npix * static_cast<int64_t>(d->slots),
              d->npix * static_cast<int64_t>(d->channels), window_elems });
        if (idx_max >= (INT64_C(1) << 31)) {
            return set_error("resolution/temporal radius combination exceeds "
                             "the addressable range.");
        }
    }

    // The window ring is persistent, so it is allocated once here rather than
    // per frame. A device that cannot host it loses the cache but keeps
    // working: the ring shrinks to one slot per layer and every frame composes
    // the whole window, which is what the filter did before the cache.
    {
        // A packed pair tile holds both channels in a 4-byte element, so its
        // band is channels*elem_bytes per sample; the scalar layout has one
        // elem_bytes-wide band per channel either way.
        const int64_t band = d->channels;
        for (;;) {
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(d->clips) *
                                       band * d->win_slots * d->tile_elems *
                                       d->elem_bytes;
            const std::string e =
                gpu_make_buffer(*d->gpu, core, bytes, d->window,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (e.empty()) {
                break;
            }
            if (!d->win_cache) {
                return set_error("temporal window: " + e);
            }
            if (vsfeel_debug_enabled()) {
                fprintf(stderr,
                        "[nlmeans] no window ring (%s): composing every layer "
                        "each frame\n",
                        e.c_str());
            }
            d->win_cache = false;
            d->win_slots = 1;
            while (d->win_slots < 2 * dd + 1) {
                d->win_slots <<= 1;
            }
            d->guide_off = d->has_ref ? (d->pair ? d->win_slots
                                                 : d->channels * d->win_slots)
                                      : 0;
        }
        d->win_tag[0].assign(static_cast<size_t>(d->win_slots), INT_MIN);
        d->win_tag[1].assign(static_cast<size_t>(d->win_slots), INT_MIN);
    }

    // Run-merged sweep tables, equivalent to the reference q-batched sweep:
    // for each reachable boundary count m the half-space of displacements
    // (exploiting weight(p,p+q)==weight(p,p-q)) in k/j/i order, cut into rounds
    // of `batch` entries (the u4a slot ring covers one whole round).
    {
        const int64_t spt_side = 2LL * aa + 1;
        const int64_t spt_area = spt_side * spt_side;
        d->variants.resize(dd + 1);
        const uint32_t batch = d->batch;
        for (int mm = 0; mm <= dd; ++mm) {
            Variant & v = d->variants[mm];
            v.w_base = static_cast<uint32_t>(d->wq_host.size() / 8);
            v.q_base = static_cast<uint32_t>(d->aq_host.size() / 8);
            uint32_t q_idx = 0;
            for (int kk = -mm; kk <= 0; ++kk) {
                for (int j = -aa; j <= aa; ++j) {
                    for (int i = -aa; i <= aa; ++i) {
                        if (static_cast<int64_t>(kk) * spt_area +
                                static_cast<int64_t>(j) * spt_side + i <
                            0) {
                            const uint32_t b_local = q_idx % batch;
                            if (b_local == 0) {
                                v.w_boff.push_back(static_cast<uint32_t>(
                                    d->wq_host.size() / 8 - v.w_base));
                            }
                            const int slot_c =
                                (dd == 0) ? static_cast<int>(b_local)
                                          : 2 * static_cast<int>(b_local);
                            const int slot_m = (kk != 0) ? slot_c + 1 : slot_c;
                            const int wrow_c[8] {
                                dd, i, j, kk, slot_c, 0, 0, 0
                            };
                            d->wq_host.insert(d->wq_host.end(),
                                              std::begin(wrow_c),
                                              std::end(wrow_c));
                            if (kk != 0) {
                                const int wrow_m[8] { dd - kk, i, j, kk,
                                                      slot_m,  0, 0, 0 };
                                d->wq_host.insert(d->wq_host.end(),
                                                  std::begin(wrow_m),
                                                  std::end(wrow_m));
                            }
                            const int arow[8] { i,      j, kk, slot_c,
                                                slot_m, 0, 0,  0 };
                            d->aq_host.insert(d->aq_host.end(),
                                              std::begin(arow), std::end(arow));
                            ++q_idx;
                        }
                    }
                }
            }
            v.w_boff.push_back(
                static_cast<uint32_t>(d->wq_host.size() / 8 - v.w_base));
            v.q_cnt = q_idx;
        }
    }

    d->gputrace = vsfeel_debug_probe("VSFEEL_NLMEANS_GPUTRACE") &&
                  vsfeel_probe_timestamps(*d->gpu, "NLMeans");
    if (d->gputrace) {
        d->gputrace_frame =
            static_cast<uint32_t>(env_int("VSFEEL_NLMEANS_GPUTRACE", 100));
        VkQueryPoolCreateInfo qp_info {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = NLMEANS_TS_MAX
        };
        if (d->gpu->vk->vkCreateQueryPool(d->gpu->device, &qp_info, nullptr,
                                          &d->ts_query) != VK_SUCCESS) {
            d->ts_query = VK_NULL_HANDLE;
            d->gputrace = false;
        }
    }
    if (d->gputrace) {
        auto e = gpu_make_buffer(*d->gpu, core,
                                 NLMEANS_TS_MAX * sizeof(uint64_t), d->ts_buf,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 0, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!e.empty() || d->ts_buf.mapped == nullptr) {
            d->gputrace = false;
        } else {
            d->ts_map = static_cast<uint64_t *>(d->ts_buf.mapped);
        }
    }

    // H2_INV_NORM = 255^2 / (3*h*h*(2*s+1)^2), evaluated left-to-right like
    // the reference macro expansion
    const float nlm_norm = 255.0f * 255.0f;
    const float s_size = static_cast<float>((2 * ss + 1) * (2 * ss + 1));
    float denom = 3.0f * d->h_param;
    denom *= d->h_param;
    denom *= s_size;
    const NLMeansSpecData spec { .width = d->width,
                                 .height = d->height,
                                 .stride = d->stride,
                                 .pstride = d->pstride,
                                 .ph = d->ph,
                                 .pad = d->pad,
                                 .s = d->s,
                                 .d = d->d,
                                 .ref = d->ref_mode,
                                 .channels = d->channels,
                                 .wmode = d->wmode,
                                 .wref = d->wref_param,
                                 .h2_inv_norm = nlm_norm / denom,
                                 .guide_off = d->guide_off,
                                 .pad_zero = 0.0f,
                                 .weight_preload = d->weight_preload ? 1 : 0,
                                 .slots = d->win_slots };

    {
        const auto result = gpu_push_set_layout(*d->gpu, 10);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, 5 * sizeof(int32_t));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // The sweep tables hold one variant per reachable boundary count m, so their
    // size grows as d^2*a^2 and has nothing to do with the frame or the device:
    // a=64, d=16 is 216 MiB (142 wq + 73 aq) while only one variant is ever
    // read. Budget them before the upload.
    {
        const VkDeviceSize wq_bytes =
            static_cast<VkDeviceSize>(d->wq_host.size()) * sizeof(int32_t);
        const VkDeviceSize aq_bytes =
            static_cast<VkDeviceSize>(d->aq_host.size()) * sizeof(int32_t);
        const VkDeviceSize tables = wq_bytes + aq_bytes;
        VkDeviceSize table_budget = 64 * 1024 * 1024;
        if (const VkDeviceSize allowance = vsfeel_vram_limit(*d->gpu, core);
            allowance > 0) {
            table_budget = std::min(table_budget, allowance / 32);
        }
        if (tables > table_budget) {
            const double mib = 1024.0 * 1024.0;
            char msg[420];
            snprintf(msg, sizeof(msg),
                     "the sweep tables need %.1f MiB (wq %.1f + aq %.1f) at "
                     "\"a\"=%d, \"d\"=%d, more than their %.1f MiB budget (a "
                     "thirty-second of the VRAM allowance, capped at 64 MiB); "
                     "lower \"a\" or \"d\"",
                     static_cast<double>(tables) / mib,
                     static_cast<double>(wq_bytes) / mib,
                     static_cast<double>(aq_bytes) / mib, d->a, d->d,
                     static_cast<double>(table_budget) / mib);
            return set_error(msg);
        }
    }

    // Sweep tables in two small buffers, host visible and coherent so a plain
    // memcpy lands; the device-local preference puts them in VRAM when the
    // device has a ReBAR window, and in system RAM otherwise.
    {
        const VkDeviceSize wq_bytes =
            static_cast<VkDeviceSize>(d->wq_host.size()) * sizeof(int32_t);
        auto e = gpu_make_buffer(*d->gpu, core, wq_bytes, d->tables_wq,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!e.empty()) {
            return set_error("wq table: " + e);
        }
        if (d->tables_wq.mapped == nullptr) {
            return set_error("wq table is not host visible");
        }
        memcpy(d->tables_wq.mapped, d->wq_host.data(), wq_bytes);

        const VkDeviceSize aq_bytes =
            static_cast<VkDeviceSize>(d->aq_host.size()) * sizeof(int32_t);
        e = gpu_make_buffer(*d->gpu, core, aq_bytes, d->tables_aq,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!e.empty()) {
            return set_error("aq table: " + e);
        }
        if (d->tables_aq.mapped == nullptr) {
            return set_error("aq table is not host visible");
        }
        memcpy(d->tables_aq.mapped, d->aq_host.data(), aq_bytes);
        // Same write-combining caveat as the per-frame address table: these
        // tables may live in the host-visible VRAM BAR, and the first
        // submission must not read a tail that has not drained yet.
        store_fence();
    }

    {
        const uint32_t * compose_code = nullptr;
        const uint32_t * weight_code = nullptr;
        const uint32_t * acc_code = nullptr;
        size_t compose_size = 0, weight_size = 0, acc_size = 0;
        const bool px2 = d->pair_x2;
        if (d->bits == 16) {
            if (d->half && d->pair) {
                compose_code = nlmeans_f16_pair_compose_spv;
                compose_size = nlmeans_f16_pair_compose_spv_size;
                weight_code = nlmeans_f16_pair_weight_spv;
                weight_size = nlmeans_f16_pair_weight_spv_size;
                acc_code = px2 ? nlmeans_f16_pair_px2_acc_spv
                               : nlmeans_f16_pair_acc_spv;
                acc_size = px2 ? nlmeans_f16_pair_px2_acc_spv_size
                               : nlmeans_f16_pair_acc_spv_size;
            } else if (d->half) {
                compose_code = nlmeans_f16_compose_spv;
                compose_size = nlmeans_f16_compose_spv_size;
                weight_code = nlmeans_f16_weight_spv;
                weight_size = nlmeans_f16_weight_spv_size;
                acc_code = px2 ? nlmeans_f16_px2_acc_spv : nlmeans_f16_acc_spv;
                acc_size = px2 ? nlmeans_f16_px2_acc_spv_size
                               : nlmeans_f16_acc_spv_size;
            } else if (d->pair) {
                compose_code = nlmeans_u16_pair_compose_spv;
                compose_size = nlmeans_u16_pair_compose_spv_size;
                weight_code = nlmeans_u16_pair_weight_spv;
                weight_size = nlmeans_u16_pair_weight_spv_size;
                acc_code = px2 ? nlmeans_u16_pair_px2_acc_spv
                               : nlmeans_u16_pair_acc_spv;
                acc_size = px2 ? nlmeans_u16_pair_px2_acc_spv_size
                               : nlmeans_u16_pair_acc_spv_size;
            } else {
                compose_code = nlmeans_u16_compose_spv;
                compose_size = nlmeans_u16_compose_spv_size;
                weight_code = nlmeans_u16_weight_spv;
                weight_size = nlmeans_u16_weight_spv_size;
                acc_code = px2 ? nlmeans_u16_px2_acc_spv : nlmeans_u16_acc_spv;
                acc_size = px2 ? nlmeans_u16_px2_acc_spv_size
                               : nlmeans_u16_acc_spv_size;
            }
        } else {
            compose_code = nlmeans_f32_compose_spv;
            compose_size = nlmeans_f32_compose_spv_size;
            weight_code = nlmeans_f32_weight_spv;
            weight_size = nlmeans_f32_weight_spv_size;
            acc_code = px2 ? nlmeans_f32_px2_acc_spv : nlmeans_f32_acc_spv;
            acc_size =
                px2 ? nlmeans_f32_px2_acc_spv_size : nlmeans_f32_acc_spv_size;
        }
        {
            const auto result =
                create_pipeline(*d->gpu, d->pipeline_layout, compose_code,
                                compose_size, spec, false);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            d->compose_pipeline = std::get<VkPipeline>(result);
        }
        {
            const auto result =
                create_pipeline(*d->gpu, d->pipeline_layout, weight_code,
                                weight_size, spec, true);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            d->weight_pipeline = std::get<VkPipeline>(result);
        }
        {
            const auto result = create_pipeline(
                *d->gpu, d->pipeline_layout, acc_code, acc_size, spec, false);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            d->acc_pipeline = std::get<VkPipeline>(result);
        }
    }

    {
        char err[512] {};
        d->pool_owned =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool_owned == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }

    if (vsfeel_debug_flag("VSFEEL_NLMEANS_VRAM")) {
        const double mib = 1024.0 * 1024.0;
        const double ring_mib = static_cast<double>(d->ring_bytes) / mib;
        // The window is persistent now: the banner reports its allocation
        // (win_slots tiles per (clip, channel)) and, separately, the bytes of
        // it one frame actually reads, which is what the L2 plan sizes against.
        const double window_mib = static_cast<double>(d->clips) * d->channels *
                                  d->win_slots * d->tile_elems * d->elem_bytes /
                                  mib;
        const double window_live_mib = static_cast<double>(d->clips) *
                                       d->channels * (2 * d->d + 1) *
                                       d->tile_elems * d->elem_bytes / mib;
        const double per_frame = ring_mib + window_live_mib +
                                 static_cast<double>(d->npix) *
                                     (d->channels + 2) * sizeof(float) / mib;
        const double llc_mib = static_cast<double>(vsfeel_gpu_llc_bytes(
                                   d->gpu->vendor_id, d->gpu->device_id)) /
                               mib;
        const double u2_mib = static_cast<double>(d->npix) * (d->channels + 1) *
                              sizeof(float) / mib;
        const double u5_mib =
            static_cast<double>(d->npix) * sizeof(float) / mib;
        const double addr_mib = static_cast<double>(2) * d->channels *
                                (2 * d->d + 1) * sizeof(VkDeviceAddress) / mib;
        const double wq_mib =
            static_cast<double>(d->wq_host.size()) * sizeof(int32_t) / mib;
        const double aq_mib =
            static_cast<double>(d->aq_host.size()) * sizeof(int32_t) / mib;
        fprintf(stderr,
                "[nlmeans] %.1f MiB per in-flight frame (ring %.1f MiB of "
                "%.1f MiB target, %d slots, batch %u; window %.1f MiB of %.1f "
                "MiB resident, %d of %d slots, %dx%d tiles; u2 %.1f MiB, u5 "
                "%.1f MiB, addr %.1f MiB, tables %.1f MiB = wq %.1f + aq %.1f; "
                "cache %.1f MiB)\n",
                per_frame, ring_mib, static_cast<double>(d->ring_target) / mib,
                d->slots, d->batch, window_live_mib, window_mib, 2 * d->d + 1,
                d->win_slots, d->pstride, d->ph, u2_mib, u5_mib, addr_mib,
                wq_mib + aq_mib, wq_mib, aq_mib, llc_mib);
    }

    NLMeansData * data = d.release();

    // A temporal filter requests frames outside n, which the strict-spatial
    // policy does not permit; only d = 0 is purely spatial.
    const VSRequestPattern policy = data->d > 0 ? rpGeneral : rpStrictSpatial;
    VSFilterDependency deps[2] = { { data->node, policy },
                                   { data->ref_node, policy } };

    // ffGPUOutput: the frames this filter returns live in VRAM and carry their
    // own producer pairs, so the core never downloads them for a consumer that
    // does not need host pixels.
    VSNode * result = vsapi->createVideoFilterEx2(
        "NLMeans", data->vi, NLMeansGetFrame, NLMeansFree, fmParallel,
        ffGPUOutput, deps, data->has_ref ? 2 : 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("NLMeans", -1, "filter creation failed",
                           data->gpu.get());
        NLMeansFree(data, core, vsapi);
        vsapi->mapSetError(out, "NLMeans: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

} // namespace

void vsfeel_register_nlmeans(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("NLMeans",
                             "clip:vnode:gpu;"
                             "d:int:opt;"
                             "a:int:opt;"
                             "s:int:opt;"
                             "h:float:opt;"
                             "wmode:int:opt;"
                             "wref:float:opt;"
                             "channels:data:opt;"
                             "rclip:vnode:gpu:opt;"
                             "device_id:int:opt;"
                             "num_streams:int:opt;",
                             "clip:vnode:gpu;", NLMeansCreate, nullptr, plugin);
}
