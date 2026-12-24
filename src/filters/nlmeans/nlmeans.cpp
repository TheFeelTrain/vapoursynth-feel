#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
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
// NLMeans reads the core's GPU resident source (and guide) planes and writes the
// output frame's planes in place: `vnode:gpu` in, `vnode:gpu` out with
// ffGPUOutput. One dispatch does the whole frame (see nlmeans.comp), or a run of
// its tiles where the search is so large that a driver could take the frame for a
// hang. Nothing persists between frames and no scratch is allocated.

struct NLMeansSpecData {
    int32_t width;
    int32_t height;
    int32_t stride;
    int32_t d;
    int32_t a;
    int32_t s;
    int32_t channels;
    int32_t rgb;
    int32_t wmode;
    float wref;
    float norm;
    int32_t clips;  // 2 with a guide clip
    int32_t tile_w; // output pixels per workgroup
    int32_t tile_h;
    int32_t reach; // offsets per staged tile: 2*reach+1 squared
    int32_t share; // one distance field for q and -q, at d=0 only
    int32_t cut;   // the frame goes out in parts
};

struct NLMeansPush {
    int32_t first[2]; // first tile of the part
    int32_t layers;   // temporal reach of the frame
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
    { 9, 36, sizeof(float) },
    { 10, 40, sizeof(float) },
    { 11, 44, sizeof(int32_t) },
    { 12, 48, sizeof(int32_t) },
    { 13, 52, sizeof(int32_t) },
    { 14, 56, sizeof(int32_t) },
    { 15, 60, sizeof(int32_t) },
    { 16, 64, sizeof(int32_t) },
} };

// The workgroup of nlmeans.comp: THREADS, HN and VN there.
constexpr int THREADS = 128;
constexpr int ROW_COLUMNS = 16;
constexpr int COLUMN_ROWS = 8;

struct Tile {
    int w {}, h {}; // output pixels
    int reach {};
    bool share {};
    int shared_bytes {};
};

// The largest tile whose passes fit THREADS and whose shared memory fits
// `limit`. The sizes repeat the macros at the top of nlmeans.comp.
static Tile nlmeans_tile(int d, int a, int s, int channels, int clips,
                         int per_word, int limit) {
    // One field for q and -q costs every field of the tile a margin of `a`. It
    // gains 7-14% at d=0 a=2, nothing from a=4 on, and loses up to a third with
    // other frames in the search, whose fields cannot be shared.
    for (const bool share : { d == 0 && a <= 3, false }) {
        const int margin = share ? a : 0;
        for (const int segments : { 2, 1 }) {
            const int w = segments * ROW_COLUMNS - 2 * margin;
            const int rows = THREADS / segments - margin - 2 * s;
            const int bands = std::min(rows / COLUMN_ROWS, THREADS / w);
            for (int h = bands * COLUMN_ROWS; h >= 2 * COLUMN_ROWS;
                 h -= COLUMN_ROWS) {
                for (int reach = std::min(a, 8); reach >= (share ? a : 1);
                     --reach) {
                    const int sums = (w + 2 * margin) * (h + margin + 2 * s);
                    const int far_w =
                        (w + 2 * margin + 2 * s + 2 * reach + 1) / per_word + 1;
                    const int far_h = h + margin + 2 * s + 2 * reach;
                    const int bytes =
                        4 * (sums + clips * channels * far_w * far_h);
                    if (bytes <= limit) {
                        return { w, h, reach, share, bytes };
                    }
                }
            }
        }
    }
    return {};
}

struct NLMeansData {
    VSNode * node {};
    VSNode * ref_node {}; // optional guide clip
    const VSVideoInfo * vi {};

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
    Tile tile;
    int grid_x {}, grid_y {}; // tiles in the frame
    int step_x {}, step_y {}; // tiles in one submission, see NLMeansCreate

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    VkPipeline pipeline {};

    // VSFEEL_NLMEANS_TIMING=1: per-frame host stage split (acquire/record/
    // submit). The host side is only those three under the API, but the split
    // still says whether the frame is host- or GPU-bound.
    bool host_timing { false };
    std::atomic<uint64_t> ht_acquire_ns {}, ht_record_ns {}, ht_submit_ns {},
        ht_total_ns {}, ht_n {};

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
        // pipeline and layouts below are safe to destroy afterwards.
        if (pool_owned) {
            gpu->api->freeGPUExecPool(pool_owned);
            pool_owned = nullptr;
        }
        VkDevice dev = gpu->device;
        if (pipeline) {
            gpu->vk->vkDestroyPipeline(dev, pipeline, nullptr);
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

static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size,
                const NLMeansSpecData & spec, int shared_bytes) {

    const GpuWorkgroup workgroup { .x = THREADS,
                                   .shared_bytes =
                                       static_cast<uint32_t>(shared_bytes) };
    return gpu_create_pipeline(gpu, code, code_size, layout,
                               spec_entries.data(), &spec,
                               static_cast<uint32_t>(spec_entries.size()),
                               sizeof(spec), "nlmeans", 0, workgroup);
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

// Records and submits the tiles from (x, y) on, as many as one submission takes.
// Returns what went wrong, or nothing.
static std::string nlmeans_submit(NLMeansData * d, int n, int x, int y,
                                  const std::vector<const VSFrame *> & frames,
                                  const std::vector<const VSFrame *> & rframes,
                                  VSFrame * dst, VSCore * core) {

    const int C = d->channels;
    const int L = 2 * d->d + 1;
    const int plane0 = d->plane0;

    auto t0 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};
    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");

    char errbuf[512] {};
    VSGPUExecContext * ctx =
        d->gpu->api->gpuExecAcquire(d->pool_owned, errbuf, sizeof(errbuf));
    if (!ctx) {
        return "could not acquire a recording context: "s + errbuf;
    }
    auto fail = [&](const std::string & message) {
        d->gpu->api->gpuExecAbandon(ctx);
        return message;
    };
    auto t1 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);

    // The kernel finds every plane through a table of addresses: the source's
    // channel by channel, layer by layer, then the guide's, then the outputs.
    const int clips = d->has_ref ? 2 : 1;
    GpuBuffer table {};
    if (auto e = gpu_make_buffer(*d->gpu, core,
                                 static_cast<VkDeviceSize>(C) *
                                     (clips * L + 1) * sizeof(VkDeviceAddress),
                                 table,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        !e.empty()) {
        return fail("address table: " + e);
    }
    d->gpu->api->gpuExecUsesBuffer(ctx, table.handle);
    auto * address = static_cast<VkDeviceAddress *>(table.mapped);
    if (address == nullptr) {
        return fail("address table is not host visible");
    }
    for (int clip = 0; clip < clips; ++clip) {
        const auto & from = clip ? rframes : frames;
        for (int c = 0; c < C; ++c) {
            for (int l = 0; l < L; ++l, ++address) {
                if (l > 0 && from[l] == from[l - 1]) {
                    *address = address[-1]; // clamped at an end of the clip
                    continue;
                }
                VSVulkanPlaneInfo info {};
                if (d->gpu->api->getGPUPlane(from[l], plane0 + c, &info)) {
                    return fail((clip ? "guide plane " : "source plane ") +
                                std::to_string(plane0 + c) +
                                " is not GPU resident");
                }
                *address = plane_address(*d->gpu, info.buffer);
            }
        }
    }
    for (int c = 0; c < C; ++c, ++address) {
        VSVulkanPlaneInfo info {};
        if (d->gpu->api->getGPUPlane(dst, plane0 + c, &info)) {
            return fail("output plane " + std::to_string(plane0 + c) +
                        " is not GPU resident");
        }
        *address = plane_address(*d->gpu, info.buffer);
    }
    // The table may sit in write-combined memory, where the GPU could otherwise
    // read it before the CPU's stores have drained.
    store_fence();
    gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, &table.buffer, 1);
    d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  d->pipeline);
    // The first frames search only the layers that exist before them, on both
    // sides, like the reference.
    const NLMeansPush push { .first = { x, y }, .layers = std::min(d->d, n) };
    gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push, sizeof(push));
    d->gpu->vk->vkCmdDispatch(
        cmd, static_cast<uint32_t>(std::min(d->step_x, d->grid_x - x)),
        static_cast<uint32_t>(std::min(d->step_y, d->grid_y - y)), 1);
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
    if (submit_error) { // the context is consumed either way
        return "submit failed: "s + errbuf;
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
    }
    return {};
}

static const VSFrame * nlmeans_gpu_frame(NLMeansData * d, int n,
                                         VSFrameContext * frameCtx,
                                         VSCore * core, const VSAPI * vsapi) {

    const int L = 2 * d->d + 1;
    const int numPlanes = d->vi->format.numPlanes;
    const int nf = d->vi->numFrames;

    // frames[l] is the frame at clamp(n - d + l, 0, nf-1). The kernel only reads
    // layers [d-m, d+m], m = min(d, n), so it never sees the frames clamped at
    // the start; carrying them keeps the table full and the indexing simple.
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
    // producer pairs; the kernel writes every processed plane.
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

    for (int y = 0; y < d->grid_y; y += d->step_y) {
        for (int x = 0; x < d->grid_x; x += d->step_x) {
            const auto e =
                nlmeans_submit(d, n, x, y, frames, rframes, dst, core);
            if (!e.empty()) {
                vsfeel_trace_error("NLMeans", n, e, d->gpu.get());
                vsapi->setFilterError(("NLMeans: " + e).c_str(), frameCtx);
                vsapi->freeFrame(dst);
                cleanup_frames();
                return nullptr;
            }
        }
    }
    if (d->host_timing) {
        d->ht_n.fetch_add(1, std::memory_order_relaxed);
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

    // A frame goes out in tiles (see step_x), and one tile takes a small GPU too
    // long if the search is larger than this. The bound is 2^21 rows of the tables
    // the search once needed: at a=64 every d above 8.
    const int64_t window = (2LL * aa + 1) * (2 * aa + 1);
    if ((dd + 1) * (window - 1) + 3 * window * dd * (dd + 1) / 2 > 1 << 21) {
        return set_error("a search of " +
                         std::to_string((2 * dd + 1) * window) +
                         " positions per pixel is too large for one GPU "
                         "submission; lower \"a\" or \"d\".");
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

    // The plane geometry has to be the one the core's GPU frames carry, because
    // kernel addressing is STRIDE elements per row (see vsfeel_probe_strides).
    int plane_stride[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      d->elem_bytes, plane_stride);
        !e.empty()) {
        return set_error(e);
    }
    d->stride = plane_stride[d->plane0];
    // UV processes plane 1; the label must name the plane actually checked.
    const std::string plane_what = "plane " + std::to_string(d->plane0);
    if (auto e = vsfeel_plane_range_error(static_cast<VkDeviceSize>(d->stride),
                                          d->height, d->elem_bytes, *d->gpu,
                                          plane_what.c_str());
        !e.empty()) {
        return set_error(e);
    }

    // 32 KiB is what vsfeel designs for, not what this device may offer.
    d->tile = nlmeans_tile(
        dd, aa, ss, d->channels, d->has_ref ? 2 : 1, d->bits == 32 ? 1 : 2,
        static_cast<int>(std::min<uint32_t>(
            d->gpu->limits.maxComputeSharedMemorySize, 32 * 1024)));
    if (d->tile.w == 0) {
        return set_error("\"a\" and \"s\" need more workgroup memory than this "
                         "device has.");
    }
    d->grid_x = (d->width - 1) / d->tile.w + 1;
    d->grid_y = (d->height - 1) / d->tile.h + 1;
    // A driver resets a GPU that spends seconds on one submission, so a large
    // search goes out some rows of tiles at a time, or parts of a row. Each compute
    // unit gets 2^29 samples of the search, or one tile if that is more. That
    // takes a Radeon 860M 0.1 to 0.25 s, and 0.7 s where a tile is that large.
    const int64_t per_tile = window * (2 * dd + 1) * d->channels *
                             (d->has_ref ? 2 : 1) * d->tile.w * d->tile.h;
    const int64_t tiles =
        d->gpu->compute_units * (((int64_t { 1 } << 29) - 1) / per_tile + 1);
    // Even shares of n that are no larger than most.
    const auto share = [](int n, int64_t most) {
        const int64_t parts = (n - 1) / most + 1;
        return static_cast<int>((n - 1) / parts + 1);
    };
    d->step_x = share(d->grid_x, tiles);
    d->step_y = share(d->grid_y, std::max<int64_t>(tiles / d->grid_x, 1));

    // The reference scales a patch's distance by 255^2 / (3*h*h*(2*s+1)^2) and
    // each channel by 3 (Y), 1.5 (UV) or 1. The kernel differences u16 in code
    // units and evaluates exp as exp2, so those factors fold in here.
    const double size = (2 * ss + 1) * (2 * ss + 1);
    double norm = 255.0 * 255.0 / (3.0 * d->h_param * d->h_param * size);
    norm *= d->ref_mode == REF_LUMA     ? 3.0
            : d->ref_mode == REF_CHROMA ? 1.5
                                        : 1.0;
    if (fmt.sampleType == stInteger) {
        norm /= 65535.0 * 65535.0;
    }
    // An infinite factor would turn a distance of zero into NaN.
    norm = std::min(norm, static_cast<double>(FLT_MAX) / 2);
    if (d->wmode == 0) {
        norm *= -1.4426950408889634; // -log2(e)
    }
    const NLMeansSpecData spec { .width = d->width,
                                 .height = d->height,
                                 .stride = d->stride,
                                 .d = d->d,
                                 .a = d->a,
                                 .s = d->s,
                                 .channels = d->channels,
                                 .rgb = d->ref_mode == REF_RGB,
                                 .wmode = d->wmode,
                                 .wref = d->wref_param,
                                 .norm = static_cast<float>(norm),
                                 .clips = d->has_ref ? 2 : 1,
                                 .tile_w = d->tile.w,
                                 .tile_h = d->tile.h,
                                 .reach = d->tile.reach,
                                 .share = d->tile.share,
                                 .cut = d->step_x < d->grid_x ||
                                        d->step_y < d->grid_y };

    {
        const auto result = gpu_push_set_layout(*d->gpu, 1);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(NLMeansPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    {
        const uint32_t * code = nlmeans_u16_spv;
        size_t code_size = nlmeans_u16_spv_size;
        if (d->bits == 32) {
            code = nlmeans_f32_spv;
            code_size = nlmeans_f32_spv_size;
        } else if (d->half) {
            code = nlmeans_f16_spv;
            code_size = nlmeans_f16_spv_size;
        }
        const auto result =
            create_pipeline(*d->gpu, d->pipeline_layout, code, code_size, spec,
                            d->tile.shared_bytes);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline = std::get<VkPipeline>(result);
    }

    {
        char err[512] {};
        d->pool_owned =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool_owned == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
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
                             "rclip:vnode:gpu:opt;",
                             "clip:vnode:gpu;", NLMeansCreate, nullptr, plugin);
}
