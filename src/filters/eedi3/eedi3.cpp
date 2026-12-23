#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <VapourSynth4.h>
#include <VSConstants4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// EEDI3 - full-pel edge-directed line interpolation on the core's Vulkan device
// (the R80 GPU API: vnode:gpu inputs, ffGPUOutput, one exec pool).
//
// Family-A semantics: reproduces HolyWu's eedi3m (the CPU ground truth) and
// agrees with eedi3vk2 (same family, GPU). EEDI3, EEDI3H (native
// transposed-plane, no std.Transpose nodes) and EEDI3AA (fused based_aa chain)
// share every kernel, geometry and pipeline.
//
// Everything the filter once did on the host is gone: the input planes are read
// straight out of the core's GPU frames at their own row pitch, the mask
// predicate and its copyMask dilation are GPU kernels, and every kernel writes
// into the output frame's own memory. One command buffer per output frame,
// submitted through the exec pool that also carries the frames' producer pairs.
//
// Kernels per plane (entry points in eedi3.comp):
//   ENTRY_MASKDILATE mask predicate + copyMask dilation -> packed u32 rows
//   ENTRY_MASKPACK   horizontal only: transpose the predicate bit matrix
//   ENTRY_XPOSE      horizontal only: kept columns -> packed R'/B'
//   ENTRY_PAD        mirror-pad builder
//   ENTRY_ROW        one workgroup per interp row; DP + backtrack + interpolate
//   ENTRY_VCHECK     serial (or parallel) interp-row vcheck
//   ENTRY_VCOPY      fully-masked rows copied in parallel
//   ENTRY_BLIT       vertical output: interp + kept rows into the frame plane
//   ENTRY_COMPOSE    horizontal output assembly (+ EEDI3AA's fused 50/50 merge)
//   ENTRY_ASSEMBLEV  EEDI3AA vertical merge into the intermediate frame v
// ---------------------------------------------------------------------------

constexpr int MARGIN_H = 12;
constexpr int MARGIN_V = 4;
constexpr int MAX_PLANES = 3;
// One 32-lane subgroup per interp row (see the row kernel).
constexpr int SGSIZE = 32;
// Backtrack tile width; must match BT_TILE in eedi3.comp (row kernel LDS).
constexpr int BT_TILE = 32;

// Compile-time max plane width for the shared-memory (LDS) vcheck variant. The
// single source is EEDI3_MAXW in variants.cmake, which passes -DMAXW to the
// vcheck_lds shader rule and -DEEDI3_MAXW_LDS here; wider planes fall back to
// the global-read vcheck.
#ifndef EEDI3_MAXW_LDS
#define EEDI3_MAXW_LDS 4096
#endif
static constexpr int MAXW_LDS = EEDI3_MAXW_LDS;

// Pad element size: native u16 for u16 input (halves the pad traffic vs
// float), float for f32. u16 values are exact in float so all downstream
// cost/interp math is bit-identical to a float pad.
static int pad_elem_bytes(int bits) {
    return (bits == 16) ? 2 : 4;
}

// Push constant layout; must match the PC block in eedi3.comp exactly.
struct Eedi3PushConstants {
    int32_t pad_base;
    int32_t dst_base;
    int32_t pbt_base;
    int32_t dmap_base;
    int32_t bmask_base;
    int32_t sclip_base;
    int32_t cint_base;
    int32_t vout_base;
    int32_t pad_height;
    int32_t field;
    int32_t rows;
    float alpha;
    float beta;
    float gamma;
    float rw;
    float vth0r;
    float vth1r;
    float vth2r;
    float vth2;
    int32_t raw_base;
    int32_t rempty_base;
    int32_t dst_stride;
    int32_t src_stride;
    int32_t sclip_stride;
    int32_t src_first;
    int32_t src_step;
    int32_t out_base;
    int32_t vout2_base;
    int32_t comp_fuse;
    int32_t pad_src_pitched;
    int32_t hp_base; // half-pel rows (b8) element base
};
// 31 words fit the guaranteed 128 B of push constants (maxPushConstantsSize is
// 256 on the reference device, but a conformant device may report 128).
static_assert(sizeof(Eedi3PushConstants) == 31 * sizeof(int32_t),
              "push constants size");

// Row/vcheck specialization block (constant ids 0-5 and the two local sizes,
// plus 8 = HPF and 9-10 = the mask kernels' log2 plane subsampling).
struct Eedi3RowSpec {
    int32_t width;
    int32_t nrad;
    int32_t mdis;
    int32_t has_mclip;
    int32_t has_sclip;
    int32_t vcheck;
    int32_t lsz_row;
    int32_t lsz_vcheck;
    int32_t hpf;
    int32_t sub_w;
    int32_t sub_h;
};

static constexpr std::array<VkSpecializationMapEntry, 11> row_entries { {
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
} };

struct Eedi3Pipelines {
    VkPipeline row {};
    VkPipeline vcheck {};
    VkPipeline pad {};
    VkPipeline vcopy {};
    VkPipeline blit {};
    VkPipeline xpose {};
    VkPipeline compose {};
    VkPipeline maskpack {};
    VkPipeline maskdilate_raw {};
    VkPipeline maskdilate_tr {};
    VkPipeline assemble {};
    VkPipeline hpfill {};
    bool vcheck_lds {};
    bool vcheck_para {};
};

// Per-geometry plane description: kernel dims, region offsets into the per
// frame scratch buffer, and the pipelines that run it.
struct Eedi3PlaneConfig {
    int width {}; // kernel plane width (row kernel's WIDTH)
    int out_w {}; // output (frame order) plane dims
    int out_h {};
    int rows {};             // interp rows == height / 2
    int pad_stride {};       // pad elements per padded row
    int pad_height {};       // padded rows == height + 2*MARGIN_V
    int tpitch {};           // 2*mdis + 1
    Eedi3Pipelines pipes {}; // shared per geometry (see width_pipes)

    // Grids of the four 1D element-wise dispatches, folded into X/Y (see
    // vsfeel_fold_grid): pad, vcopy, the AA assemble merge and the blit.
    uint32_t pad_grid_x {}, pad_grid_y { 1 };
    uint32_t vcopy_grid_x {}, vcopy_grid_y { 1 };
    uint32_t asm_grid_x {}, asm_grid_y { 1 };
    uint32_t blit_grid_x {}, blit_grid_y { 1 };

    // region offsets (bytes into the per-frame scratch buffer) and sizes
    VkDeviceSize pad_off {}, pad_bytes {};
    VkDeviceSize dst_off {}, dst_bytes {};
    VkDeviceSize dst2_off {}, dst2_bytes {};
    VkDeviceSize pbt_off {}, pbt_bytes {};
    VkDeviceSize dmap_off {}, dmap_bytes {};
    VkDeviceSize cint_off {}, cint_bytes {};
    VkDeviceSize vout_off {}, vout_bytes {};
    VkDeviceSize vout2_off {}, vout2_bytes {};
    VkDeviceSize rempty_off {}, rempty_bytes {};
    VkDeviceSize bits_off {}, bits_bytes {};
    VkDeviceSize pred_off {}, pred_bytes {};
    VkDeviceSize rt_off {}, rt_bytes {};
    VkDeviceSize rtS_off {}, rtS_bytes {};
    VkDeviceSize o0_off {}, o0_bytes {};
    VkDeviceSize v_off {}, v_bytes {};
    VkDeviceSize hp_off {}, hp_bytes {}; // hp only (half-pel rows)
};

// Fills the 1D dispatch grids of `c` (pad / vcopy / assemble / blit), folding
// each element count into X and Y because a dispatch may not exceed the device's
// per-dimension workgroup count -- they reach ~130k workgroups at 8K. Returns an
// error naming the kernel when even the folded grid cannot fit. Every plane
// config needs this, including the AA pass's transposed `aplanes`.
static std::optional<std::string> eedi3_fill_grids(const GPUDevice & gpu,
                                                   Eedi3PlaneConfig & c) {
    auto fold_1d = [&](uint64_t elems, const char * what, uint32_t & gx,
                       uint32_t & gy) -> std::optional<std::string> {
        std::string message;
        if (!vsfeel_fold_grid(gpu.limits, (elems + 255) / 256, what, gx, gy,
                              message)) {
            return message;
        }
        return std::nullopt;
    };
    const uint64_t rows_x_width = static_cast<uint64_t>(c.rows) * c.width;
    if (auto e = fold_1d(static_cast<uint64_t>(c.pad_stride) * c.pad_height,
                         "eedi3's pad", c.pad_grid_x, c.pad_grid_y)) {
        return e;
    }
    if (auto e = fold_1d(rows_x_width, "eedi3's vcopy", c.vcopy_grid_x,
                         c.vcopy_grid_y)) {
        return e;
    }
    if (auto e = fold_1d(2 * rows_x_width, "eedi3's assemble", c.asm_grid_x,
                         c.asm_grid_y)) {
        return e;
    }
    if (auto e = fold_1d(2 * rows_x_width, "eedi3's blit", c.blit_grid_x,
                         c.blit_grid_y)) {
        return e;
    }
    return std::nullopt;
}

// What a recorded pass does after the row kernel + vcheck.
enum class PassTail {
    kBlit,      // vertical: write interp + kept rows into the output plane
    kCompose,   // horizontal: assemble the frame-order plane
    kAssembleV, // EEDI3AA vertical merge into the intermediate frame v
    kNone,      // EEDI3AA's first vertical sub-pass
};

// Everything a recorded pass needs to address: the pass's source planes, the
// mask/sclip planes, the output frame planes and the shared scratch buffer.
struct Eedi3PassInputs {
    VkBuffer src[MAX_PLANES] {};     // source for xpose/pad/blit
    int src_base[MAX_PLANES] {};     // element base into src[]
    int src_stride[MAX_PLANES] {};   // source row pitch, io elements
    VkBuffer mask {};                // single Gray mask plane
    int mask_stride {};              // mask row pitch, mask elements
    VkBuffer sclip[MAX_PLANES] {};   // sclip planes (vertical xpose/vcheck)
    int sclip_stride[MAX_PLANES] {}; // sclip row pitch, io elements
    VkBuffer out[MAX_PLANES] {};     // output frame planes
    int out_stride[MAX_PLANES] {};   // output row pitch, io elements
    VSVulkanPlaneInfo out_info[MAX_PLANES] {}; // the core plane behind out[]
    VkBuffer scratch {};                       // per-frame scratch buffer
};

// One playback position: its newest request and which of the frames before it
// were requested.
struct Eedi3Run {
    int head {};          // newest frame requested
    int from { INT_MAX }; // first frame served in batches, once sequential
    uint32_t seen {};     // bit i: frame head - i was requested
    uint64_t used {};     // request counter at the last match, 0 = free slot
};

struct Eedi3Data {
    VSNode * node {};
    VSNode * sclip_node {};
    VSNode * mclip_node {};
    const VSVideoInfo * vi {};

    VSCore * core {};
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    VSGPUExecPool * pool {};

    // shader blobs for this bit depth
    const uint32_t * row_code {};
    size_t row_size {};
    const uint32_t * vcheck_code {};
    size_t vcheck_size {};
    const uint32_t * vcheck_lds_code {};
    size_t vcheck_lds_size {};
    const uint32_t * pad_code {};
    size_t pad_size {};
    const uint32_t * vcopy_code {};
    size_t vcopy_size {};
    const uint32_t * blit_code {};
    size_t blit_size {};
    const uint32_t * xpose_code {};
    size_t xpose_size {};
    const uint32_t * compose_code {};
    size_t compose_size {};
    const uint32_t * assemble_code {};
    size_t assemble_size {};
    const uint32_t * hpfill_code {};
    size_t hpfill_size {};

    VkDeviceSize scratch_bytes { 1 };

    // VSFEEL_EEDI3_TIMING=1: per-frame host stage split. The prerequisite for
    // any transfer/allocation change -- kernel time alone says nothing about
    // whether the frame is GPU- or host-bound. Every stage is clocked after the
    // previous blocking call so a wait never leaks into the next stage.
    std::atomic<uint64_t> ht_acquire_ns {}, ht_alloc_ns {}, ht_record_ns {},
        ht_submit_ns {}, ht_total_ns {}, ht_n {}, ht_fence_ns {};
    // VSFEEL_EEDI3_GPUTRACE=1: timestamp the phases of one submission at a time
    // (the readback waits that submission out, so the probe serializes the
    // pipeline by design -- never benchmark with it on).
    VkQueryPool qt_pool {};
    std::atomic<uint64_t> qt_n {};

    // one pipeline set per distinct plane geometry (like eedi3vk2); pipelines
    // for the same geometry are shared by all planes. HORIZ is a spec constant
    // (the vcheck's sclip layout), so it is part of the key.
    struct WidthKey {
        int width, rows, tpitch, pad_stride, pad_height;
        bool horiz;
        int sub_w, sub_h;
        bool operator==(const WidthKey & o) const {
            return width == o.width && rows == o.rows && tpitch == o.tpitch &&
                   pad_stride == o.pad_stride && pad_height == o.pad_height &&
                   horiz == o.horiz && sub_w == o.sub_w && sub_h == o.sub_h;
        }
    };

    std::shared_ptr<GPUDevice> gpu;
    std::vector<std::pair<WidthKey, Eedi3Pipelines>> width_pipes {};

    std::vector<std::pair<int, VSFrame *>>
        cache; // computed frames awaiting a caller
    std::vector<std::pair<int, int>> claims; // ranges being recorded
    std::array<Eedi3Run, 4> runs {};         // recent playback positions
    uint64_t requests {};

    // mask kernels, indexed by mask format (0 = 8 bit, 1 = 16, 2 = 32, 3 = f16)
    std::array<const uint32_t *, 4> maskpack_code {};
    std::array<size_t, 4> maskpack_size {};
    std::array<const uint32_t *, 4> maskdilate_raw_code {};
    std::array<size_t, 4> maskdilate_raw_size {};
    std::array<const uint32_t *, 4> maskdilate_tr_code {};
    std::array<size_t, 4> maskdilate_tr_size {};

    std::mutex cache_lock;
    std::mutex qt_lock;
    // vcheck d2p source. Levels trade accuracy for work: 1 = the un-vchecked
    // dst row, 2..6 = +an increasing number of Jacobi steps. The shipped
    // default reproduces the serial walk exactly on the whole tested surface;
    // VSFEEL_EEDI3_VPARA=0 restores the serial walk; VSFEEL_EEDI3_VCLDS=1
    // selects the shared-memory ping-pong walk instead.
    static constexpr int VCHECK_PARA_LEVELS = 6;
    std::array<const uint32_t *, VCHECK_PARA_LEVELS> vcheck_para_code {};
    std::array<size_t, VCHECK_PARA_LEVELS> vcheck_para_size {};
    std::condition_variable cache_cv;
    static constexpr int QT_STAMPS = 17;
    std::atomic<uint64_t> qt_ns[QT_STAMPS] {};

    std::array<Eedi3PlaneConfig, MAX_PLANES> aplanes {};
    std::array<Eedi3PlaneConfig, MAX_PLANES> planes {};

    int bits {}, elem_bytes {};
    // Element size of the arithmetic scratch (dst/cint/vout) and of the
    // half-pel rows: u16 keeps its native 2 bytes, f16/f32 use 4.
    int scratch_elem {}, hp_elem {};
    int field {}, nrad { 2 }, mdis { 20 }, vcheck { 2 };
    int vcheck_para { VCHECK_PARA_LEVELS };
    // Native mask handling: Gray16 integer and Gray32 float masks are read
    // straight from the GPU plane (no conversion node); other depths keep the
    // reference SetFrameProps(_Range=1) + resize.Point -> Gray8 path.
    int mclip_bits { 8 };

    float alpha { 0.2f }, beta { 0.25f }, gamma { 20.0f };
    float vthresh2 { 4.0f };
    float rw {}, rcp_vth0 {}, rcp_vth1 {}, rcp_vth2 {};

    // Output-frame batching (see the batching section above).
    int batch_size { 4 };
    int max_out { -1 }; // last valid output frame index, -1 if unknown

    // f16: a 2-byte io element like u16, but the sample is a float. The pad,
    // the transposed copies and EEDI3AA's intermediate planes stay native half
    // (halving those bytes); dst/cint/vout stay float so the arithmetic is
    // bit-identical to the f32 path and only the final io store rounds.
    bool half {};
    bool dh {};
    // hp: eedi3vk2's half-pel search (the DP walks half-pel directions, TPITCH
    // doubles and the s0 cost comes from the hpfill precompute).
    bool hp {};
    bool horiz { false }; // run the whole pipeline on the transposed plane
    bool aa { false };    // fused based_aa vertical-then-horizontal chain
    bool mclip_half { false };
    bool have_lds {};
    // VSFEEL_EEDI3_TRACE only.
    bool trace { false };
    bool host_timing { false };
    // Read the clip (and mask) from private device-local copies per frame (see
    // gpu_stage_plane); off with VSFEEL_EEDI3_STAGE=0.
    bool stage { true };
    // Publish the output through a private copy; off with
    // VSFEEL_EEDI3_OSTAGE=0.
    bool ostage { true };
    // VSFEEL_EEDI3_SKIP diagnostics: omit a kernel from the recording so its
    // GPU cost can be read off an end-to-end A/B.
    bool skip_mask { false }, skip_pad { false }, skip_row { false },
        skip_vcheck { false }, skip_tail { false };
    // VSFEEL_EEDI3_SYNC=1: wait the submission out and report its wall time. It
    // serializes the pipeline, so it measures one frame's GPU time alone.
    bool sync_wait { false };
    bool gpu_time { false };
    bool process[MAX_PLANES] { true, true, true };

    ~Eedi3Data();
};

Eedi3Data::~Eedi3Data() {
    if (host_timing && ht_n.load()) {
        const double n = static_cast<double>(ht_n.load());
        fprintf(
            stderr,
            "[eedi3-timing] frames=%.0f per-frame us: acquire=%7.1f alloc=%7.1f "
            "record=%7.1f submit=%7.1f wait=%7.1f total=%7.1f\n",
            n, ht_acquire_ns.load() / 1000.0 / n,
            ht_alloc_ns.load() / 1000.0 / n, ht_record_ns.load() / 1000.0 / n,
            ht_submit_ns.load() / 1000.0 / n, ht_fence_ns.load() / 1000.0 / n,
            ht_total_ns.load() / 1000.0 / n);
    }
    if (!gpu) {
        return;
    }
    // The pool owns every scratch buffer and drains its submissions first, so
    // the pipelines and layouts below are safe to destroy once it is gone.
    if (pool) {
        gpu->api->freeGPUExecPool(pool);
        pool = nullptr;
    }
    if (qt_pool) {
        if (qt_n.load()) {
            const double n = static_cast<double>(qt_n.load());
            fprintf(stderr, "[eedi3-gputime] batches=%.0f per-batch us:", n);
            for (int i = 0; i + 1 < QT_STAMPS; ++i) {
                fprintf(stderr, " s%d=%7.1f", i, qt_ns[i].load() / 1000.0 / n);
            }
            fprintf(stderr, "\n");
        }
        gpu->vk->vkDestroyQueryPool(gpu->device, qt_pool, nullptr);
        qt_pool = nullptr;
    }
    const GPUDevice & g = *gpu;
    std::vector<VkPipeline> pipes;
    pipes.reserve(width_pipes.size() * 12);
    for (const auto & [key, p] : width_pipes) {
        pipes.insert(pipes.end(),
                     { p.row, p.vcheck, p.pad, p.vcopy, p.blit, p.xpose,
                       p.compose, p.maskpack, p.maskdilate_raw, p.maskdilate_tr,
                       p.assemble, p.hpfill });
    }
    vsfeel_destroy_pipelines(g, pipes);
    if (pipeline_layout) {
        g.vk->vkDestroyPipelineLayout(g.device, pipeline_layout, nullptr);
    }
    if (set_layout) {
        g.vk->vkDestroyDescriptorSetLayout(g.device, set_layout, nullptr);
    }
}

// ---------------------------------------------------------------------------
// Recording helpers
// ---------------------------------------------------------------------------

// GPU phase timing (VSFEEL_EEDI3_GPUTRACE). Stamps sit inside the submission's
// own command buffer and the readback waits that submission out, so the probe
// serializes the pipeline -- it is a diagnostic, never a benchmark config.
static void eedi3_qt_stamp(const Eedi3Data & d, VkCommandBuffer cmd,
                           const int idx) {
    if (!d.gpu_time || !d.qt_pool) {
        return;
    }
    d.gpu->vk->vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    d.qt_pool, static_cast<uint32_t>(idx));
}

static void eedi3_qt_report(Eedi3Data & d, const int used) {
    if (!d.gpu_time || !d.qt_pool || used < 2 || used > Eedi3Data::QT_STAMPS) {
        return;
    }
    uint64_t ts[Eedi3Data::QT_STAMPS] {};
    const VkResult r = d.gpu->vk->vkGetQueryPoolResults(
        d.gpu->device, d.qt_pool, 0, static_cast<uint32_t>(used),
        sizeof(uint64_t) * static_cast<size_t>(used), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) {
        return;
    }
    const double period = static_cast<double>(d.gpu->limits.timestampPeriod);
    for (int i = 0; i + 1 < used; ++i) {
        if (ts[i + 1] >= ts[i]) {
            d.qt_ns[i] += static_cast<uint64_t>(
                static_cast<double>(ts[i + 1] - ts[i]) * period);
        }
    }
    d.qt_n += 1;
}

// Holds the probe's serialization for one submission and releases it however
// the frame path exits.
struct Eedi3QtGuard {
    Eedi3Data * d {};
    bool active {};
    ~Eedi3QtGuard() {
        if (active) {
            d->qt_lock.unlock();
        }
    }
};

static void pc_push(const Eedi3Data & d, VkCommandBuffer cmd,
                    const Eedi3PushConstants & pc) {
    gpu_push_constants(*d.gpu, cmd, d.pipeline_layout, &pc, sizeof(pc));
}

static void bind_pipe(const Eedi3Data & d, VkCommandBuffer cmd,
                      VkPipeline pipe) {
    d.gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
}

static void bind_bufs(const Eedi3Data & d, VkCommandBuffer cmd,
                      std::initializer_list<VkBuffer> bufs) {
    std::array<VkBuffer, GPU_MAX_BINDINGS> arr {};
    uint32_t n = 0;
    for (VkBuffer b : bufs) {
        if (n >= GPU_MAX_BINDINGS) {
            break;
        }
        arr[n++] = b;
    }
    gpu_push_buffers(*d.gpu, cmd, d.pipeline_layout, arr.data(), n);
}

static void dispatch(const Eedi3Data & d, VkCommandBuffer cmd, int x, int y = 1,
                     int z = 1) {
    // Every Vulkan entry point goes through the core's loaded table: nothing
    // links or initializes the loader on this path.
    d.gpu->vk->vkCmdDispatch(cmd, static_cast<uint32_t>(x),
                             static_cast<uint32_t>(y),
                             static_cast<uint32_t>(z));
}

// Host-stage accumulation for VSFEEL_EEDI3_TIMING (see the member comment).
static void eedi3_add_timing(Eedi3Data & d, uint64_t signaled,
                             std::chrono::steady_clock::time_point t0,
                             std::chrono::steady_clock::time_point t1,
                             std::chrono::steady_clock::time_point t2,
                             std::chrono::steady_clock::time_point t3,
                             std::chrono::steady_clock::time_point t4) {
    if (!d.host_timing) {
        return;
    }
    const auto ns = [](auto a, auto b) {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(b - a)
                .count());
    };
    d.ht_acquire_ns += ns(t0, t1);
    d.ht_alloc_ns += ns(t1, t2);
    d.ht_record_ns += ns(t2, t3);
    d.ht_submit_ns += ns(t3, t4);
    d.ht_total_ns += ns(t0, t4);
    d.ht_n += 1;
    if (d.sync_wait) {
        char werr[256] {};
        const auto w0 = std::chrono::steady_clock::now();
        d.gpu->api->gpuExecWaitValue(d.pool, signaled, werr, sizeof(werr));
        d.ht_fence_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - w0)
                .count());
    }
}

// One EEDI3 sub-pass: mask prep -> (horizontal transpose) -> pad build -> row
// kernel -> vcheck, plus the tail.
//
// Recording is split into phases because Vulkan orders storage accesses only
// where a barrier says so, and a barrier's second scope is everything after it
// in the command buffer. Running one whole frame per barrier therefore
// serializes frames; instead a batch runs *all* of its pad builders, then all
// of its row kernels with no barrier between them, and so on. That is what
// lets several frames' latency-bound row kernels share the one compute queue
// the core exposes (a single frame's `rows` workgroups cannot fill the GPU).
// hp's half-pel precompute gets its own phase between the pad builders (which
// it reads) and the row kernels (which read it).
enum class PassPhase { kPrep, kHp, kRow, kVcheck, kTail };

// One frame's inputs for one sub-pass.
struct Eedi3Job {
    const Eedi3PlaneConfig * planes {};
    Eedi3PassInputs in {};
    int field {};
    bool horiz {}, second {};
    PassTail tail { PassTail::kNone };
};

// Per-submission staged-copy dedup. Several jobs in one submission can stage
// the same plane (field doubling halves sn across a pair, and the AA chain
// stages the same source planes for both sub-passes); the copy is made once
// and the staged handle is bound everywhere. Keyed on the plane's buffer
// handle; the copies live in `staged` until the submission completes. Sized
// for the worst case (batch 8 x 7 staged planes per job); overflow degrades
// to a re-copy, never to a wrong binding.
struct StageDedup {
    std::array<std::pair<VkBuffer, VkBuffer>, 64> lut {};
    size_t n {};

    VkBuffer find(VkBuffer key) const {
        for (size_t i = 0; i < n && i < lut.size(); ++i) {
            if (lut[i].first == key) {
                return lut[i].second;
            }
        }
        return VK_NULL_HANDLE;
    }

    void insert(VkBuffer key, VkBuffer value) {
        if (n < lut.size()) {
            lut[n] = { key, value };
            ++n;
        }
    }
};

// One plane's staged output, retained for the submission by the exec context.
struct Eedi3OutStage {
    GpuBuffer buf;
    VSVulkanPlaneInfo plane {};
};

static void record_pass(const Eedi3Data & d, VkCommandBuffer cmd,
                        const Eedi3Job * jobs, const int njobs,
                        const PassPhase phase) {

    const int32_t elem = d.elem_bytes;
    const int32_t pad_elem = pad_elem_bytes(d.bits);
    // The arithmetic scratch (dst/cint/vout) and the half-pel rows keep f32 for
    // half input; only the pad/transposed copies/intermediate planes are half.
    const int32_t scratch = d.scratch_elem;
    const int32_t hp_elem = d.hp_elem;
    const int numPlanes = d.vi->format.numPlanes;
    // EEDI3AA vertical merge fusion is all-or-nothing across every vertical
    // job and every processed plane: the kAssembleV tail reads the vout
    // regions of all of them, so if any plane cannot fuse (its vcheck is not
    // the para form), no plane may fuse and the assembler runs as before.
    // The scan covers every job in this frame, so the kVcheck and kTail
    // decisions in one record_pass call decide identically; the two call
    // sites of the AA vertical groups also see the same jobs array, the same
    // d.process and the same (global, i.e. job-independent) pipe selection,
    // so they decide identically across calls as well. The shader's asm
    // path is only valid on the para vcheck: setting vout2_base on the
    // serial/LDS forms would corrupt their vout rows, and the host guard is
    // what keeps amode != 0 unreachable there.
    const bool fuse_av_all = [&] {
        if (!d.aa || d.dh || d.skip_vcheck || d.vcheck <= 0) {
            return false;
        }
        for (int jj = 0; jj < njobs; ++jj) {
            const Eedi3Job & j2 = jobs[jj];
            if (j2.horiz) {
                continue;
            }
            for (int p = 0; p < numPlanes; ++p) {
                if (d.process[p] && !j2.planes[p].pipes.vcheck_para) {
                    return false;
                }
            }
        }
        return true;
    }();

    for (int job = 0; job < njobs; ++job) {
        const Eedi3Job & jb = jobs[job];
        const Eedi3PlaneConfig * planes = jb.planes;
        const Eedi3PassInputs & in = jb.in;
        const int field = jb.field;
        const bool horiz = jb.horiz;
        const bool second = jb.second;
        const PassTail tail = jb.tail;
        // The kept parity of a horizontal pass's columns: the row kernel's
        // interp rows are the source columns of parity `field`, so the
        // transposed kept columns are `1 - field`. Under dh every source column
        // is kept.
        const int32_t kept_first = d.dh ? 0 : (1 - field);
        const int32_t kept_step = d.dh ? 1 : 2;

        if (phase == PassPhase::kPrep) {
            // Mask preparation: the row kernel reads packed dilated predicate
            // bits. Vertically the mask plane's interp-parity rows are dilated
            // along x; horizontally its interp-parity columns are first
            // transposed into the predicate bit matrix (ENTRY_MASKPACK) and
            // then dilated along y, which is the same matrix transposed.
            if (d.mclip_node && !d.skip_mask) {
                const int32_t mfirst = d.dh ? 0 : field;
                const int32_t mstep = d.dh ? 1 : 2;
                for (int plane = 0; plane < numPlanes; ++plane) {
                    if (!d.process[plane]) {
                        continue;
                    }
                    const auto & cfg = planes[plane];
                    const auto & pipes = cfg.pipes;
                    Eedi3PushConstants pc {};
                    if (horiz) {
                        bind_pipe(d, cmd, pipes.maskpack);
                        bind_bufs(d, cmd, { in.mask, in.scratch });
                        pc.raw_base = static_cast<int32_t>(cfg.pred_off / 4);
                        pc.src_stride = in.mask_stride;
                        pc.rows = cfg.rows;
                        pc.src_first = mfirst;
                        pc.src_step = mstep;
                        pc_push(d, cmd, pc);
                        const int mask_w = cfg.rows * mstep;
                        dispatch(d, cmd, (mask_w + 31) / 32,
                                 (cfg.width + 31) / 32);
                        gpu_barrier(*d.gpu, cmd);

                        bind_pipe(d, cmd, pipes.maskdilate_tr);
                        bind_bufs(d, cmd, { in.scratch, in.scratch });
                        Eedi3PushConstants dpc {};
                        dpc.raw_base = static_cast<int32_t>(cfg.pred_off / 4);
                        dpc.bmask_base = static_cast<int32_t>(cfg.bits_off / 4);
                        dpc.rows = cfg.rows;
                        pc_push(d, cmd, dpc);
                    } else {
                        bind_pipe(d, cmd, pipes.maskdilate_raw);
                        bind_bufs(d, cmd, { in.mask, in.scratch });
                        pc.raw_base = 0;
                        pc.src_stride = in.mask_stride;
                        pc.rows = cfg.rows;
                        pc.src_first = mfirst;
                        pc.src_step = mstep;
                        pc.bmask_base = static_cast<int32_t>(cfg.bits_off / 4);
                        pc_push(d, cmd, pc);
                    }
                    dispatch(d, cmd, cfg.rows);
                    gpu_barrier(*d.gpu, cmd);
                }
            }

            // Horizontal passes: transpose the kept source columns into R' (and
            // the sclip's interp columns into B') so the pad builder and vcheck
            // see their usual packed layout.
            if (horiz) {
                for (int plane = 0; plane < numPlanes; ++plane) {
                    if (!d.process[plane]) {
                        continue;
                    }
                    const auto & cfg = planes[plane];
                    bind_pipe(d, cmd, cfg.pipes.xpose);
                    bind_bufs(d, cmd, { in.src[plane], in.scratch });
                    Eedi3PushConstants pc {};
                    pc.raw_base = in.src_base[plane];
                    pc.src_stride = in.src_stride[plane];
                    pc.pad_base = static_cast<int32_t>(cfg.rt_off / pad_elem);
                    pc.rows = cfg.rows;
                    pc.src_first = kept_first;
                    pc.src_step = kept_step;
                    pc_push(d, cmd, pc);
                    dispatch(d, cmd, (cfg.rows + 15) / 16,
                             (cfg.width + 15) / 16);

                    if (d.vcheck > 0 && d.sclip_node) {
                        bind_pipe(d, cmd, cfg.pipes.xpose);
                        bind_bufs(d, cmd, { in.sclip[plane], in.scratch });
                        Eedi3PushConstants spc {};
                        spc.raw_base = 0;
                        spc.src_stride = in.sclip_stride[plane];
                        spc.pad_base = static_cast<int32_t>(cfg.rtS_off / elem);
                        spc.rows = cfg.rows;
                        // The output doubles the transposed width under dh, so
                        // the sclip's interp columns are field+2k even there.
                        spc.src_first = field;
                        spc.src_step = 2;
                        pc_push(d, cmd, spc);
                        dispatch(d, cmd, (cfg.rows + 15) / 16,
                                 (cfg.width + 15) / 16);
                    }
                    gpu_barrier(*d.gpu, cmd);
                }
            }

            // Mirror-pad builder: one thread per padded element.
            if (d.skip_pad) {
                continue;
            }
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d.process[plane]) {
                    continue;
                }
                const auto & cfg = planes[plane];
                bind_pipe(d, cmd, cfg.pipes.pad);
                // Horizontally the pad builder reads the packed R' in the
                // scratch buffer; vertically it reads the source frame plane.
                bind_bufs(d, cmd,
                          { horiz ? in.scratch : in.src[plane], in.scratch });
                Eedi3PushConstants pc {};
                pc.raw_base = horiz
                                  ? static_cast<int32_t>(cfg.rt_off / pad_elem)
                                  : in.src_base[plane];
                pc.src_stride = horiz ? 0 : in.src_stride[plane];
                pc.src_first = kept_first;
                pc.src_step = kept_step;
                pc.pad_base = static_cast<int32_t>(cfg.pad_off / pad_elem);
                pc.pad_height = cfg.pad_height;
                pc.field = field;
                pc.rows = cfg.rows;
                pc.pad_src_pitched = horiz ? 0 : 1;
                pc_push(d, cmd, pc);
                dispatch(d, cmd, cfg.pad_grid_x, cfg.pad_grid_y);
            }
        }

        // The per-plane push constant block the row and vcheck kernels share.
        auto row_pc = [&](const Eedi3PlaneConfig & cfg, const int plane) {
            Eedi3PushConstants pc {};
            pc.pad_base = static_cast<int32_t>(cfg.pad_off / pad_elem);
            pc.hp_base = static_cast<int32_t>(cfg.hp_off / hp_elem);
            pc.dst_base = static_cast<int32_t>(
                (second ? cfg.dst2_off : cfg.dst_off) / scratch);
            pc.pbt_base = static_cast<int32_t>(cfg.pbt_off);
            pc.dmap_base = static_cast<int32_t>(cfg.dmap_off);
            pc.bmask_base = static_cast<int32_t>(cfg.bits_off / 4);
            pc.sclip_base =
                horiz ? static_cast<int32_t>(cfg.rtS_off / elem) : 0;
            pc.sclip_stride = horiz ? 0 : in.sclip_stride[plane];
            pc.cint_base = static_cast<int32_t>(cfg.cint_off / scratch);
            pc.vout_base = static_cast<int32_t>(
                (second ? cfg.vout2_off : cfg.vout_off) / scratch);
            pc.pad_height = cfg.pad_height;
            pc.field = field;
            pc.rows = cfg.rows;
            pc.alpha = d.alpha;
            pc.beta = d.beta;
            pc.gamma = d.gamma;
            pc.rw = d.rw;
            pc.vth0r = d.rcp_vth0;
            pc.vth1r = d.rcp_vth1;
            pc.vth2r = d.rcp_vth2;
            pc.vth2 = d.vthresh2;
            pc.rempty_base = static_cast<int32_t>(cfg.rempty_off);
            // The vcheck's sclip source layout: the packed transposed B' in the
            // scratch buffer (horizontal) or the sclip frame plane (vertical).
            pc.pad_src_pitched = horiz ? 1 : 0;
            return pc;
        };

        if (phase == PassPhase::kHp) {
            // hp only: precompute the half-pel rows of every written pad row,
            // one workgroup per row. ENTRY_PAD wrote the pad in the previous
            // phase, ENTRY_ROW reads these rows in the next one.
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d.process[plane]) {
                    continue;
                }
                const auto & cfg = planes[plane];
                Eedi3PushConstants pc {};
                pc.pad_base = static_cast<int32_t>(cfg.pad_off / pad_elem);
                pc.field = field;
                pc.rows = cfg.rows;
                pc.hp_base = static_cast<int32_t>(cfg.hp_off / hp_elem);
                bind_pipe(d, cmd, cfg.pipes.hpfill);
                // b0 is the pad, b8 the half-pel rows; the rest of the layout
                // is unread by this kernel.
                bind_bufs(d, cmd,
                          { in.scratch, in.scratch, in.scratch, in.scratch,
                            in.scratch, in.scratch, in.scratch, in.scratch,
                            in.scratch });
                pc_push(d, cmd, pc);
                // Rows written: MARGIN_V + field - 3 step 2, rows + 3 of them.
                dispatch(d, cmd, cfg.rows + 3);
            }
        }

        if (phase == PassPhase::kRow && !d.skip_row) {
            // Row kernel: one workgroup per interp row. Recorded with no
            // barrier between jobs so the batch's rows all share the queue.
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d.process[plane]) {
                    continue;
                }
                const auto & cfg = planes[plane];
                const VkBuffer sclip_buf =
                    (horiz || !in.sclip[plane]) ? in.scratch : in.sclip[plane];
                bind_pipe(d, cmd, cfg.pipes.row);
                bind_bufs(d, cmd,
                          { in.scratch, in.scratch, in.scratch, in.scratch,
                            in.scratch, sclip_buf, in.scratch, in.scratch,
                            in.scratch });
                pc_push(d, cmd, row_pc(cfg, plane));
                dispatch(d, cmd, 1, cfg.rows);
            }
        }

        if (phase == PassPhase::kVcheck && d.vcheck > 0 && !d.skip_vcheck) {
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d.process[plane]) {
                    continue;
                }
                const auto & cfg = planes[plane];
                const VkBuffer sclip_buf =
                    (horiz || !in.sclip[plane]) ? in.scratch : in.sclip[plane];
                Eedi3PushConstants pc = row_pc(cfg, plane);
                // EEDI3AA vertical: fuse the assemblev merge into the vcheck
                // (para form only). Each sub-pass's vcheck then writes exactly
                // the v rows of its parity, the vout stores go dead, and the
                // kAssembleV tail is skipped wholesale.
                const bool fuse_av = fuse_av_all && !horiz;
                if (fuse_av) {
                    pc.out_base = static_cast<int32_t>(cfg.v_off / elem);
                    pc.vout2_base = second ? 2 : 1;
                    pc.raw_base = in.src_base[plane];
                    pc.src_stride = in.src_stride[plane];
                }
                // Fully-masked rows are copied in parallel so the serial walk
                // only visits non-empty rows (the LDS and parallel forms carry
                // every row and need no copy pass).
                if (d.mclip_node && !cfg.pipes.vcheck_lds &&
                    !cfg.pipes.vcheck_para) {
                    bind_pipe(d, cmd, cfg.pipes.vcopy);
                    bind_bufs(d, cmd,
                              { in.scratch, in.scratch, in.scratch, in.scratch,
                                in.scratch, sclip_buf, in.scratch,
                                in.scratch });
                    pc_push(d, cmd, pc);
                    dispatch(d, cmd, cfg.vcopy_grid_x, cfg.vcopy_grid_y);
                    gpu_barrier(*d.gpu, cmd);
                }
                bind_pipe(d, cmd, cfg.pipes.vcheck);
                bind_bufs(d, cmd,
                          { in.scratch, in.scratch, in.scratch, in.scratch,
                            in.scratch, sclip_buf, in.scratch, in.scratch,
                            in.scratch, in.scratch, in.src[plane] });
                pc_push(d, cmd, pc);
                dispatch(d, cmd, 1, cfg.pipes.vcheck_para ? cfg.rows : 1);
            }
        }

        if (phase != PassPhase::kTail || tail == PassTail::kNone ||
            d.skip_tail) {
            continue;
        }

        if (tail == PassTail::kAssembleV) {
            // EEDI3AA vertical merge: v[y] = (src[y] + vout_{y&1}[y>>1] + 1) >> 1.
            // When the merge is fused into every plane's vcheck the v rows are
            // already complete and the assembler would read vout regions that
            // are never written (asm mode skips the vout stores).
            if (fuse_av_all) {
                continue;
            }
            // Recorded with the SECOND sub-pass's parity, so the assembler's
            // `pc.field` (which vout region belongs to which parity) is its
            // complement.
            const int32_t first_field = 1 - field;
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d.process[plane]) {
                    continue;
                }
                const auto & cfg = planes[plane];
                Eedi3PushConstants pc {};
                pc.raw_base = in.src_base[plane];
                pc.src_stride = in.src_stride[plane];
                pc.vout_base = static_cast<int32_t>(cfg.vout_off / scratch);
                pc.vout2_base = static_cast<int32_t>(cfg.vout2_off / scratch);
                pc.out_base = static_cast<int32_t>(cfg.v_off / elem);
                pc.field = first_field;
                pc.rows = cfg.rows;
                bind_pipe(d, cmd, cfg.pipes.assemble);
                bind_bufs(
                    d, cmd,
                    { in.src[plane], in.scratch, in.scratch, in.scratch });
                pc_push(d, cmd, pc);
                dispatch(d, cmd, cfg.asm_grid_x, cfg.asm_grid_y);
            }
            continue;
        }

        if (tail == PassTail::kCompose) {
            // EEDI3H / EEDI3AA horizontal output assembly. EEDI3AA's fused form
            // parks the first sub-pass's O_0 in the device-local o0 region and
            // the second merges against it straight into the output frame.
            // The interp source lives on its own binding, so the fused merge
            // works with or without a vcheck.
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d.process[plane]) {
                    continue;
                }
                const auto & cfg = planes[plane];
                // Per plane: an unprocessed plane's regions are never placed, so
                // a planes subset omitting plane 0 must not drop the merge for
                // the others.
                const bool pfuse = d.aa && cfg.o0_bytes > 0;
                Eedi3PushConstants pc {};
                pc.pad_base = static_cast<int32_t>(cfg.rt_off / elem);
                pc.vout_base = static_cast<int32_t>(
                    (second ? cfg.vout2_off : cfg.vout_off) / scratch);
                pc.dst_base = static_cast<int32_t>(
                    (second ? cfg.dst2_off : cfg.dst_off) / scratch);
                pc.out_base =
                    pfuse ? static_cast<int32_t>(cfg.o0_off / elem) : 0;
                pc.dst_stride = in.out_stride[plane];
                pc.field = field;
                pc.rows = cfg.rows;
                pc.comp_fuse = pfuse ? (second ? 2 : 1) : 0;
                bind_pipe(d, cmd, cfg.pipes.compose);
                bind_bufs(
                    d, cmd,
                    { in.scratch, in.scratch, in.out[plane], in.scratch });
                pc_push(d, cmd, pc);
                dispatch(d, cmd, (cfg.rows + 15) / 16, (cfg.width + 15) / 16);
            }
            continue;
        }

        // kBlit: every output row is either an interp row or a kept source row.
        for (int plane = 0; plane < numPlanes; ++plane) {
            if (!d.process[plane]) {
                continue;
            }
            const auto & cfg = planes[plane];
            Eedi3PushConstants pc {};
            pc.vout_base = static_cast<int32_t>(cfg.vout_off / scratch);
            pc.dst_base = static_cast<int32_t>(cfg.dst_off / scratch);
            pc.raw_base = in.src_base[plane];
            pc.src_stride = in.src_stride[plane];
            pc.dst_stride = in.out_stride[plane];
            pc.field = field;
            pc.rows = cfg.rows;
            pc.src_step = kept_step;
            bind_pipe(d, cmd, cfg.pipes.blit);
            bind_bufs(d, cmd, { in.scratch, in.src[plane], in.out[plane] });
            pc_push(d, cmd, pc);
            dispatch(d, cmd, cfg.blit_grid_x, cfg.blit_grid_y);
        }
    }
}

// ---------------------------------------------------------------------------
// Output-frame batching
// ---------------------------------------------------------------------------
//
// The core exposes ONE compute queue, and a single EEDI3 frame launches only
// `rows` workgroups of a latency-bound row kernel -- nowhere near enough to
// fill the GPU. The pre-R80 filter ran up to eight streams on eight Vulkan
// queues, whose submissions overlapped; with one queue that overlap has to
// come from inside a submission, so a submission now carries a batch of output
// frames recorded phase by phase (see record_pass). Measured on a 1080p
// GRAY16 blank at field=3, mdis=20: 2.25 ms/frame with one frame per
// submission, 1.45 at two, 1.10 at four -- against 1.01 for the old
// eight-queue build.
//
// A lone request must not pay for a batch, nor make every filter above compute
// one, so arInitial decides the range: a frame is served alone until its
// playback position (Eedi3Run) proves sequential, then with its whole aligned
// block. The first request of a block to become ready records it and the others
// take their frame from the cache. What keeps this right in any request order:
//
//  - A range always contains the requested frame, and the request asked for
//    every input of the range, so any request can finish without the others.
//  - Claims never overlap each other or the cache: a claim is cut to the free
//    frames around its own under the lock that registers it.
//  - A thread waits only on a claim, whose owner already holds all its inputs
//    and never waits here itself, so the wait always ends.
//  - The cache owns its frames until a caller takes one. Leftovers go when
//    their run is forgotten, past three batches' worth, or with the filter.

static bool eedi3_cache_has(const Eedi3Data * d, const int n) {
    for (const auto & e : d->cache) {
        if (e.first == n) {
            return true;
        }
    }
    return false;
}

static bool eedi3_claimed(const Eedi3Data * d, const int n) {
    for (const auto & c : d->claims) {
        if (n >= c.first && n <= c.second) {
            return true;
        }
    }
    return false;
}

static VSFrame * eedi3_take(Eedi3Data * d, const int n) {
    for (auto it = d->cache.begin(); it != d->cache.end(); ++it) {
        if (it->first == n) {
            VSFrame * frame = it->second;
            d->cache.erase(it);
            return frame;
        }
    }
    return nullptr;
}

// arInitial: return frame `n` if a batch already computed it, else set the
// range [first, last] this request may compute. It asks for the inputs of
// [first, ahead]: a slow filter above needs the next batch requested early.
static VSFrame * eedi3_plan(Eedi3Data * d, const int n, int & first, int & last,
                            int & ahead, const VSAPI * vsapi) {
    first = last = ahead = n;
    if (d->batch_size == 1 || d->max_out < 0) {
        return nullptr; // unknown length: never request past the end
    }
    std::vector<VSFrame *> stale;
    VSFrame * hit = nullptr;
    {
        std::lock_guard guard(d->cache_lock);
        hit = eedi3_take(d, n);

        // Requests in flight arrive slightly out of order, so a run accepts a
        // small step ahead of its newest frame and latecomers just behind it.
        // A longer step is a cut: the block must not ask for what it skips.
        constexpr int kBehind = 16;
        Eedi3Run * const runs = d->runs.data();
        Eedi3Run * const end = runs + d->runs.size();
        Eedi3Run * run = std::find_if(runs, end, [&](const Eedi3Run & r) {
            return r.used && n - r.head <= d->batch_size &&
                   r.head - n <= kBehind;
        });
        if (run == end) {
            run = std::min_element(runs, end,
                                   [](const Eedi3Run & a, const Eedi3Run & b) {
                                       return a.used < b.used;
                                   });
            // Nobody is playing there any more: drop what its batches left.
            std::erase_if(d->cache, [&](const auto & e) {
                const bool drop =
                    e.first >= run->from && e.first < run->head + d->batch_size;
                if (drop) {
                    stale.push_back(e.second);
                }
                return drop;
            });
            *run = { .head = n };
        }
        run->used = ++d->requests;
        if (n > run->head) {
            run->seen <<= n - run->head;
            run->head = n;
        }
        const uint32_t bit = 1u << (run->head - n);
        const bool repeat = run->seen & bit;
        run->seen |= bit;

        // A repeated frame was served before, so it is alone again. From there
        // on every frame has one block, whichever request comes first.
        if (n >= run->from && !repeat) {
            const int block = n / d->batch_size * d->batch_size;
            first = std::max(run->from, block);
            last = std::min(block + d->batch_size - 1, d->max_out);
            ahead = std::min(n + d->batch_size - 1, d->max_out);
        }
        // Six of the last eight frames: more than a lone seek through a
        // frame-doubling or a five-frame temporal filter asks for.
        if (run->from == INT_MAX && std::popcount(run->seen & 0xFF) >= 6) {
            run->from = run->head + 1;
        }
    }
    for (VSFrame * f : stale) {
        vsapi->freeFrame(f);
    }
    return hit;
}

// arError: an input of this request's range failed. Serve the frames around it
// alone, so that only the ones that need the bad input fail.
static void eedi3_forget_run(Eedi3Data * d, const int n) {
    std::lock_guard guard(d->cache_lock);
    for (Eedi3Run & r : d->runs) {
        if (n >= r.from && n <= r.head) {
            r.from = INT_MAX;
            r.seen = 0;
        }
    }
}

// arAllFramesReady: take frame `n` if it is there, else claim it with the free
// frames around it in [first, last]. One lock covers both, so a frame another
// batch published cannot be evicted between "it is cached" and "take it". NULL
// means the caller owns the claim, which `first` and `last` now hold.
static VSFrame * eedi3_take_or_claim(Eedi3Data * d, const int n, int & first,
                                     int & last) {
    std::unique_lock lock(d->cache_lock);
    d->cache_cv.wait(
        lock, [&] { return eedi3_cache_has(d, n) || !eedi3_claimed(d, n); });
    if (VSFrame * frame = eedi3_take(d, n)) {
        return frame;
    }
    auto grow = [&](const int limit, const int step) {
        int f = n;
        while (f != limit && !eedi3_cache_has(d, f + step) &&
               !eedi3_claimed(d, f + step)) {
            f += step;
        }
        return f;
    };
    first = grow(first, -1);
    last = grow(last, 1);
    d->claims.emplace_back(first, last);
    return nullptr;
}

static void eedi3_release_claim(Eedi3Data * d, const int first,
                                const int last) {
    std::lock_guard guard(d->cache_lock);
    for (auto it = d->claims.begin(); it != d->claims.end(); ++it) {
        if (it->first == first && it->second == last) {
            d->claims.erase(it);
            break;
        }
    }
    d->cache_cv.notify_all();
}

// Publish freshly computed frames, hand frame `n` back to the caller and
// drop the claim. The take happens under the same lock as the publish, so a
// sibling batch publishing (and evicting) concurrently cannot take it first.
// The oldest entries are evicted past three batches' worth; their frames are
// freed outside the lock.
static VSFrame *
eedi3_publish(Eedi3Data * d, const int n, const int first, const int last,
              std::vector<std::pair<int, VSFrame *>> & produced,
              const VSAPI * vsapi) {
    std::vector<VSFrame *> victims;
    VSFrame * mine = nullptr;
    {
        std::lock_guard guard(d->cache_lock);
        for (auto & p : produced) {
            d->cache.push_back(p);
        }
        produced.clear();
        const size_t cap = static_cast<size_t>(d->batch_size) * 3;
        while (d->cache.size() > cap) {
            victims.push_back(d->cache.front().second);
            d->cache.erase(d->cache.begin());
        }
        mine = eedi3_take(d, n);
    }
    eedi3_release_claim(d, first, last);
    for (VSFrame * v : victims) {
        vsapi->freeFrame(v);
    }
    return mine;
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

// Everything that must happen on every exit path after the exec context is
// held: abandon the recording (or not, once submitted), free the frames and
// the output frame, and report the error.
struct Eedi3FrameGuard {
    const Eedi3Data & d;
    VSGPUExecContext * ctx {};
    bool submitted { false };
    int frame {};
};

static const char * eedi3_filter_name(const Eedi3Data & d) {
    return d.aa ? "EEDI3AA" : (d.horiz ? "EEDI3H" : "EEDI3");
}

static const VSFrame * eedi3_error(Eedi3FrameGuard & guard,
                                   VSFrameContext * frameCtx,
                                   const VSAPI * vsapi, VSFrame * dst,
                                   const char * what,
                                   const std::string & message) {
    if (guard.ctx && !guard.submitted) {
        guard.d.gpu->api->gpuExecAbandon(guard.ctx);
    }
    vsfeel_trace_error(eedi3_filter_name(guard.d), guard.frame, message,
                       guard.d.gpu.get());
    vsapi->setFilterError((std::string(what) + ": " + message).c_str(),
                          frameCtx);
    if (dst) {
        vsapi->freeFrame(dst);
    }
    return nullptr;
}

// Fill the shared mask/sclip planes once (they are the same for every pass).
static bool fill_mask_sclip(const Eedi3Data & d, const VSAPI * vsapi,
                            const VSFrame * scp, const VSFrame * mcp,
                            VkBuffer sclip[MAX_PLANES],
                            int sclip_stride[MAX_PLANES], VkBuffer & mask,
                            int & mask_stride, std::string & err) {
    const int numPlanes = d.vi->format.numPlanes;
    for (int plane = 0; plane < numPlanes; ++plane) {
        sclip[plane] = VK_NULL_HANDLE;
        sclip_stride[plane] = 0;
        if (scp && d.vcheck > 0 && d.process[plane]) {
            VSVulkanPlaneInfo pi {};
            if (d.gpu->api->getGPUPlane(scp, plane, &pi)) {
                err = "sclip plane " + std::to_string(plane) +
                      " is not GPU resident";
                return false;
            }
            if (auto e =
                    vsfeel_plane_range_error(pi, *d.gpu, "the sclip plane");
                !e.empty()) {
                err = e;
                return false;
            }
            sclip[plane] = pi.buffer;
            sclip_stride[plane] =
                static_cast<int>(vsapi->getStride(scp, plane) / d.elem_bytes);
        }
    }
    mask = VK_NULL_HANDLE;
    mask_stride = 0;
    if (mcp) {
        VSVulkanPlaneInfo pi {};
        if (d.gpu->api->getGPUPlane(mcp, 0, &pi)) {
            err = "mclip is not GPU resident";
            return false;
        }
        if (auto e = vsfeel_plane_range_error(pi, *d.gpu, "the mask plane");
            !e.empty()) {
            err = e;
            return false;
        }
        mask = pi.buffer;
        mask_stride =
            static_cast<int>(vsapi->getStride(mcp, 0) / (d.mclip_bits / 8));
    }
    return true;
}

static bool fill_out_planes(const Eedi3Data & d, const VSAPI * vsapi,
                            const VSFrame * dst, VkBuffer out[MAX_PLANES],
                            int out_stride[MAX_PLANES],
                            VSVulkanPlaneInfo out_info[MAX_PLANES],
                            std::string & err) {
    const int numPlanes = d.vi->format.numPlanes;
    for (int plane = 0; plane < numPlanes; ++plane) {
        out[plane] = VK_NULL_HANDLE;
        out_stride[plane] = 0;
        out_info[plane] = {};
        if (!d.process[plane]) {
            continue;
        }
        VSVulkanPlaneInfo pi {};
        if (d.gpu->api->getGPUPlane(dst, plane, &pi)) {
            err = "the output plane " + std::to_string(plane) +
                  " is not GPU resident";
            return false;
        }
        if (auto e = vsfeel_plane_range_error(pi, *d.gpu, "the output plane");
            !e.empty()) {
            err = e;
            return false;
        }
        out[plane] = pi.buffer;
        out_stride[plane] =
            static_cast<int>(vsapi->getStride(dst, plane) / d.elem_bytes);
        out_info[plane] = pi;
    }
    return true;
}

// Clip/mask input frame index for one output frame (sclip describes the output,
// so it is indexed by the output frame directly).
static inline int eedi3_clip_index(const Eedi3Data & d, const int n) {
    return (d.field > 1 && !d.aa) ? n / 2 : n;
}

static const VSFrame * VS_CC Eedi3GetFrame(int n, int activationReason,
                                           void * instanceData,
                                           void ** frameData,
                                           VSFrameContext * frameCtx,
                                           VSCore * core, const VSAPI * vsapi) {

    Eedi3Data * d = static_cast<Eedi3Data *>(instanceData);
    // Kept in frameData (four pointers the core gives each request) between the
    // two calls, so nothing has to be freed on an error.
    std::array<int, 2> range {};
    int first = n, last = n;

    if (activationReason == arInitial) {
        int ahead = n;
        if (VSFrame * hit = eedi3_plan(d, n, first, last, ahead, vsapi)) {
            return hit;
        }
        range = { first, last };
        std::memcpy(static_cast<void *>(frameData), &range, sizeof(range));
        for (int j = first; j <= ahead; ++j) {
            const int sn = eedi3_clip_index(*d, j);
            vsapi->requestFrameFilter(sn, d->node, frameCtx);
            if (d->vcheck > 0 && d->sclip_node) {
                vsapi->requestFrameFilter(j, d->sclip_node, frameCtx);
            }
            if (d->mclip_node) {
                vsapi->requestFrameFilter(sn, d->mclip_node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        eedi3_forget_run(d, n);
        return nullptr;
    }

    std::memcpy(&range, static_cast<void *>(frameData), sizeof(range));
    first = range[0];
    last = range[1];
    if (VSFrame * hit = eedi3_take_or_claim(d, n, first, last)) {
        return hit;
    }

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("frames");

    const int numPlanes = d->vi->format.numPlanes;
    const int out_height =
        (d->dh && !d->horiz) ? d->vi->height * 2 : d->vi->height;
    const int out_width = (d->dh && d->horiz) ? d->vi->width * 2 : d->vi->width;

    // Processed planes are freshly allocated; unprocessed ones may share the
    // source plane data when the dims match (not under dh, which doubles one
    // axis). newVideoFrame2/newGPUVideoFrame propagate GPU residency.
    bool all_processed = true;
    for (int plane = 0; plane < numPlanes; ++plane) {
        all_processed = all_processed && d->process[plane];
    }

    char errbuf[512] {};
    const bool timing = d->host_timing;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto t0 = timing ? now() : std::chrono::steady_clock::time_point {};
    VSGPUExecContext * ctx =
        d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    Eedi3FrameGuard guard { *d, ctx, false, n };
    std::vector<const VSFrame *> inputs;
    std::vector<std::pair<int, VSFrame *>> produced;
    std::vector<Eedi3Job> jobs;
    // Output-plane staging for each job, parallel to jobs (see gpu_out_stage).
    std::vector<std::array<Eedi3OutStage, MAX_PLANES>> out_stages;
    // Private device-local copies of every plane this submission reads (see
    // gpu_stage_plane); the handles stay in the exec context's retention.
    std::vector<GpuBuffer> staged;
    bool any_staged = false;
    StageDedup dedup;
    auto fail = [&](const std::string & message) -> const VSFrame * {
        for (auto & p : produced) {
            vsapi->freeFrame(p.second);
        }
        for (const VSFrame * f : inputs) {
            vsapi->freeFrame(f);
        }
        eedi3_release_claim(d, first, last);
        return eedi3_error(guard, frameCtx, vsapi, nullptr,
                           eedi3_filter_name(*d), message);
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    Eedi3QtGuard qt {};
    if (d->gpu_time && d->qt_pool) {
        d->qt_lock.lock();
        qt.d = d;
        qt.active = true;
        d->gpu->vk->vkCmdResetQueryPool(cmd, d->qt_pool, 0,
                                        Eedi3Data::QT_STAMPS);
        eedi3_qt_stamp(*d, cmd, 0);
    }
    const auto t1 = timing ? now() : std::chrono::steady_clock::time_point {};

    for (int j = first; j <= last; ++j) {
        const int sn = eedi3_clip_index(*d, j);
        // The context and batch claim are held here, so a missing frame must
        // leave through fail() to abandon/release them.
        const VSFrame * src = vsapi->getFrameFilter(sn, d->node, frameCtx);
        if (!src) {
            return fail("the source frame could not be fetched");
        }
        inputs.push_back(src);
        const bool need_scp = d->vcheck > 0 && d->sclip_node;
        const VSFrame * scp =
            need_scp ? vsapi->getFrameFilter(j, d->sclip_node, frameCtx)
                     : nullptr;
        if (need_scp && !scp) {
            return fail("the sclip frame could not be fetched");
        }
        if (scp) {
            inputs.push_back(scp);
        }
        const VSFrame * mcp =
            d->mclip_node ? vsapi->getFrameFilter(sn, d->mclip_node, frameCtx)
                          : nullptr;
        if (d->mclip_node && !mcp) {
            return fail("the mclip frame could not be fetched");
        }
        if (mcp) {
            inputs.push_back(mcp);
        }

        const int pl[] = { 0, 1, 2 };
        const VSFrame * fr[] = { (!d->dh && !d->process[0]) ? src : nullptr,
                                 (!d->dh && !d->process[1]) ? src : nullptr,
                                 (!d->dh && !d->process[2]) ? src : nullptr };
        VSFrame * dst =
            all_processed
                ? d->gpu->api->newGPUVideoFrame(&d->vi->format, out_width,
                                                out_height, src, core)
                : vsapi->newVideoFrame2(&d->vi->format, out_width, out_height,
                                        fr, pl, src, core);
        if (!dst) {
            return fail("failed to allocate an output frame");
        }

        int fb_err = 0;
        const int fieldBased = vsapi->mapGetIntSaturated(
            vsapi->getFramePropertiesRO(src), "_FieldBased", 0, &fb_err);
        int field = d->field & 1;
        if (fieldBased == VSC_FIELD_BOTTOM) {
            field = 0;
        } else if (fieldBased == VSC_FIELD_TOP) {
            field = 1;
        }
        if (d->field > 1) {
            field = (j & 1) ^ field;
        }

        GpuBuffer scratch;
        if (const std::string e =
                gpu_make_buffer(*d->gpu, core, d->scratch_bytes, scratch,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            !e.empty()) {
            vsapi->freeFrame(dst);
            return fail("scratch allocation failed: " + e);
        }
        d->gpu->api->gpuExecUsesBuffer(ctx, scratch.handle);

        Eedi3Job job {};
        job.planes = d->planes.data();
        job.field = field;
        job.horiz = d->horiz;
        job.second = false;
        job.tail = d->horiz ? PassTail::kCompose : PassTail::kBlit;
        Eedi3PassInputs & in = job.in;
        in.scratch = scratch.buffer;
        std::string err;
        if (!fill_mask_sclip(*d, vsapi, scp, mcp, in.sclip, in.sclip_stride,
                             in.mask, in.mask_stride, err)) {
            vsapi->freeFrame(dst);
            return fail(err);
        }
        // The row and tail kernels read the sclip and mask planes; AA stages
        // them and most of its gain comes from it, so the plain filter does too.
        if (d->stage) {
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (in.sclip[plane] == VK_NULL_HANDLE) {
                    continue;
                }
                VSVulkanPlaneInfo pi {};
                if (d->gpu->api->getGPUPlane(scp, plane, &pi)) {
                    vsapi->freeFrame(dst);
                    return fail("sclip plane " + std::to_string(plane) +
                                " is not GPU resident");
                }
                if (const VkBuffer dup = dedup.find(pi.buffer)) {
                    in.sclip[plane] = dup;
                } else {
                    staged.emplace_back();
                    if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, pi,
                                                 staged.back());
                        !e.empty()) {
                        vsapi->freeFrame(dst);
                        return fail("staged sclip: " + e);
                    }
                    in.sclip[plane] = staged.back().buffer;
                    dedup.insert(pi.buffer, in.sclip[plane]);
                    any_staged = true;
                }
            }
            if (in.mask != VK_NULL_HANDLE) {
                VSVulkanPlaneInfo pi {};
                if (d->gpu->api->getGPUPlane(mcp, 0, &pi)) {
                    vsapi->freeFrame(dst);
                    return fail("mclip is not GPU resident");
                }
                if (const VkBuffer dup = dedup.find(pi.buffer)) {
                    in.mask = dup;
                } else {
                    staged.emplace_back();
                    if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, pi,
                                                 staged.back());
                        !e.empty()) {
                        vsapi->freeFrame(dst);
                        return fail("staged mclip: " + e);
                    }
                    in.mask = staged.back().buffer;
                    dedup.insert(pi.buffer, in.mask);
                    any_staged = true;
                }
            }
        }
        if (!fill_out_planes(*d, vsapi, dst, in.out, in.out_stride, in.out_info,
                             err)) {
            vsapi->freeFrame(dst);
            return fail(err);
        }
        out_stages.emplace_back();
        if (d->ostage) {
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d->process[plane]) {
                    continue;
                }
                auto & st = out_stages.back()[plane];
                if (auto e = gpu_out_stage_begin(*d->gpu, core, ctx,
                                                 in.out_info[plane], st.buf);
                    !e.empty()) {
                    vsapi->freeFrame(dst);
                    return fail("staged output: " + e);
                }
                st.plane = in.out_info[plane];
                in.out[plane] = st.buf.buffer;
            }
        }
        for (int plane = 0; plane < numPlanes; ++plane) {
            if (!d->process[plane]) {
                continue;
            }
            VSVulkanPlaneInfo pi {};
            if (d->gpu->api->getGPUPlane(src, plane, &pi)) {
                vsapi->freeFrame(dst);
                return fail("clip plane " + std::to_string(plane) +
                            " is not GPU resident");
            }
            if (auto e =
                    vsfeel_plane_range_error(pi, *d->gpu, "the source plane");
                !e.empty()) {
                vsapi->freeFrame(dst);
                return fail(e);
            }
            in.src[plane] = pi.buffer;
            in.src_base[plane] = 0;
            in.src_stride[plane] =
                static_cast<int>(vsapi->getStride(src, plane) / d->elem_bytes);
            if (d->stage) {
                if (const VkBuffer dup = dedup.find(pi.buffer)) {
                    in.src[plane] = dup;
                } else {
                    staged.emplace_back();
                    if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, pi,
                                                 staged.back());
                        !e.empty()) {
                        vsapi->freeFrame(dst);
                        return fail("staged source: " + e);
                    }
                    in.src[plane] = staged.back().buffer;
                    dedup.insert(pi.buffer, in.src[plane]);
                    any_staged = true;
                }
            }
        }
        jobs.push_back(job);
        produced.emplace_back(j, dst);
    }

    if (any_staged) {
        gpu_stage_barrier(*d->gpu, cmd);
    }

    const auto t2 = timing ? now() : std::chrono::steady_clock::time_point {};
    vsfeel_trace_mark("record");
    const int njobs = static_cast<int>(jobs.size());
    record_pass(*d, cmd, jobs.data(), njobs, PassPhase::kPrep);
    gpu_barrier(*d->gpu, cmd);
    eedi3_qt_stamp(*d, cmd, 1);
    if (d->hp) {
        record_pass(*d, cmd, jobs.data(), njobs, PassPhase::kHp);
        gpu_barrier(*d->gpu, cmd);
    }
    eedi3_qt_stamp(*d, cmd, 2);
    record_pass(*d, cmd, jobs.data(), njobs, PassPhase::kRow);
    gpu_barrier(*d->gpu, cmd);
    eedi3_qt_stamp(*d, cmd, 3);
    record_pass(*d, cmd, jobs.data(), njobs, PassPhase::kVcheck);
    gpu_barrier(*d->gpu, cmd);
    eedi3_qt_stamp(*d, cmd, 4);
    record_pass(*d, cmd, jobs.data(), njobs, PassPhase::kTail);
    for (auto & job_stages : out_stages) {
        for (auto & st : job_stages) {
            if (st.buf.buffer) {
                gpu_out_stage_commit(*d->gpu, cmd, st.buf, st.plane);
            }
        }
    }
    eedi3_qt_stamp(*d, cmd, 5);
    vsfeel_trace_mark("submit");
    const auto t3 = timing ? now() : std::chrono::steady_clock::time_point {};

    for (const VSFrame * f : inputs) {
        d->gpu->api->gpuExecReadsFrame(ctx, f);
    }
    for (auto & p : produced) {
        for (int plane = 0; plane < numPlanes; ++plane) {
            if (d->process[plane]) {
                d->gpu->api->gpuExecWritesPlane(ctx, p.second, plane);
            }
        }
    }

    uint64_t signaled = 0;
    errbuf[0] = '\0';
    if (d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf))) {
        guard.ctx = nullptr; // consumed either way
        return fail("submit failed: "s + errbuf);
    }
    guard.submitted = true;
    if (qt.active) {
        char werr[256] {};
        d->gpu->api->gpuExecWaitValue(d->pool, signaled, werr, sizeof(werr));
        eedi3_qt_report(*d, 6);
        d->qt_lock.unlock();
        qt.active = false;
    }
    eedi3_add_timing(*d, signaled, t0, t1, t2, t3, now());

    for (const VSFrame * f : inputs) {
        vsapi->freeFrame(f);
    }

    for (auto & p : produced) {
        vsfeel_mark_progressive(p.second, d->field > 1, vsapi);
    }
    if (VSFrame * out = eedi3_publish(d, n, first, last, produced, vsapi)) {
        return out;
    }
    // publish takes `n` under the cache lock, so this cannot happen; if it
    // ever does, say so rather than returning null with no filter error.
    return fail(
        "the batch's own frame was evicted before it could be returned");
}

// EEDI3AA: the whole based_aa EEDI3 chain in one submission. The vertical
// stage runs the transposed-parity source twice and merges into the
// intermediate frame v in VRAM; the horizontal stage then runs twice on v, with
// the second compose merging the two planes straight into the output frame.
// Fill a scratch range and make it visible to the compute stage.
static void eedi3_fill_scratch(const Eedi3Data & d, VkCommandBuffer cmd,
                               VkBuffer buf, VkDeviceSize off,
                               VkDeviceSize bytes, uint32_t pattern) {
    VkDeviceSize size = bytes & ~static_cast<VkDeviceSize>(3);
    if (!size) {
        return;
    }
    d.gpu->vk->vkCmdFillBuffer(cmd, buf, off, size, pattern);
    VkMemoryBarrier2 mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep {};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    d.gpu->vk->vkCmdPipelineBarrier2(cmd, &dep);
}

// Diagnostic: fill the scratch, or one named region of it, with a caller-chosen
// pattern (VSFEEL_EEDI3_POISON=<hex>[:<region>]). Two runs then differ exactly
// on pixels that depend on unwritten scratch. Changes output by design.
static void eedi3_poison_scratch(const Eedi3Data & d, VkCommandBuffer cmd,
                                 VkBuffer buf, uint32_t pattern,
                                 const std::string & only) {
    struct Region {
        const char * name;
        VkDeviceSize Eedi3PlaneConfig::* off;
        VkDeviceSize Eedi3PlaneConfig::* bytes;
    };
    static const Region regions[] {
        { "pad", &Eedi3PlaneConfig::pad_off, &Eedi3PlaneConfig::pad_bytes },
        { "dst", &Eedi3PlaneConfig::dst_off, &Eedi3PlaneConfig::dst_bytes },
        { "dst2", &Eedi3PlaneConfig::dst2_off, &Eedi3PlaneConfig::dst2_bytes },
        { "pbt", &Eedi3PlaneConfig::pbt_off, &Eedi3PlaneConfig::pbt_bytes },
        { "dmap", &Eedi3PlaneConfig::dmap_off, &Eedi3PlaneConfig::dmap_bytes },
        { "rempty", &Eedi3PlaneConfig::rempty_off,
          &Eedi3PlaneConfig::rempty_bytes },
        { "cint", &Eedi3PlaneConfig::cint_off, &Eedi3PlaneConfig::cint_bytes },
        { "vout", &Eedi3PlaneConfig::vout_off, &Eedi3PlaneConfig::vout_bytes },
        { "vout2", &Eedi3PlaneConfig::vout2_off,
          &Eedi3PlaneConfig::vout2_bytes },
        { "bits", &Eedi3PlaneConfig::bits_off, &Eedi3PlaneConfig::bits_bytes },
        { "pred", &Eedi3PlaneConfig::pred_off, &Eedi3PlaneConfig::pred_bytes },
        { "rt", &Eedi3PlaneConfig::rt_off, &Eedi3PlaneConfig::rt_bytes },
        { "rtS", &Eedi3PlaneConfig::rtS_off, &Eedi3PlaneConfig::rtS_bytes },
        { "o0", &Eedi3PlaneConfig::o0_off, &Eedi3PlaneConfig::o0_bytes },
        { "v", &Eedi3PlaneConfig::v_off, &Eedi3PlaneConfig::v_bytes },
    };
    if (only.empty()) {
        eedi3_fill_scratch(d, cmd, buf, 0, d.scratch_bytes, pattern);
        return;
    }
    for (const Eedi3PlaneConfig * cfg : { d.planes.data(), d.aplanes.data() }) {
        for (int plane = 0; plane < d.vi->format.numPlanes; ++plane) {
            for (const Region & r : regions) {
                if (only == r.name) {
                    eedi3_fill_scratch(d, cmd, buf, cfg[plane].*(r.off),
                                       cfg[plane].*(r.bytes), pattern);
                }
            }
        }
    }
}

static const VSFrame * VS_CC Eedi3AaGetFrame(
    int n, int activationReason, void * instanceData, void ** frameData,
    VSFrameContext * frameCtx, VSCore * core, const VSAPI * vsapi) {

    Eedi3Data * d = static_cast<Eedi3Data *>(instanceData);
    // Kept in frameData (four pointers the core gives each request) between the
    // two calls, so nothing has to be freed on an error.
    std::array<int, 2> range {};
    int first = n, last = n;

    if (activationReason == arInitial) {
        int ahead = n;
        if (VSFrame * hit = eedi3_plan(d, n, first, last, ahead, vsapi)) {
            return hit;
        }
        range = { first, last };
        std::memcpy(static_cast<void *>(frameData), &range, sizeof(range));
        for (int j = first; j <= ahead; ++j) {
            vsapi->requestFrameFilter(j, d->node, frameCtx);
            if (d->vcheck > 0 && d->sclip_node) {
                vsapi->requestFrameFilter(2 * j, d->sclip_node, frameCtx);
                vsapi->requestFrameFilter(2 * j + 1, d->sclip_node, frameCtx);
            }
            if (d->mclip_node) {
                vsapi->requestFrameFilter(j, d->mclip_node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        eedi3_forget_run(d, n);
        return nullptr;
    }

    std::memcpy(&range, static_cast<void *>(frameData), sizeof(range));
    first = range[0];
    last = range[1];
    if (VSFrame * hit = eedi3_take_or_claim(d, n, first, last)) {
        return hit;
    }

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("frames");

    const int numPlanes = d->vi->format.numPlanes;
    bool all_processed = true;
    for (int plane = 0; plane < numPlanes; ++plane) {
        all_processed = all_processed && d->process[plane];
    }

    char errbuf[512] {};
    const bool timing = d->host_timing;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto t0 = timing ? now() : std::chrono::steady_clock::time_point {};
    VSGPUExecContext * ctx =
        d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    Eedi3FrameGuard guard { *d, ctx, false, n };
    std::vector<const VSFrame *> inputs;
    std::vector<std::pair<int, VSFrame *>> produced;
    // jobs[sub-pass][frame]: vertical fv0, vertical fv1, horizontal fh0, fh1.
    std::array<std::vector<Eedi3Job>, 4> jobs;
    std::vector<std::array<Eedi3OutStage, MAX_PLANES>> out_stages;
    std::vector<GpuBuffer> staged;
    bool any_staged = false;
    StageDedup dedup;
    auto fail = [&](const std::string & message) -> const VSFrame * {
        for (auto & p : produced) {
            vsapi->freeFrame(p.second);
        }
        for (const VSFrame * f : inputs) {
            vsapi->freeFrame(f);
        }
        eedi3_release_claim(d, first, last);
        return eedi3_error(guard, frameCtx, vsapi, nullptr,
                           eedi3_filter_name(*d), message);
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    Eedi3QtGuard qt {};
    if (d->gpu_time && d->qt_pool) {
        d->qt_lock.lock();
        qt.d = d;
        qt.active = true;
        d->gpu->vk->vkCmdResetQueryPool(cmd, d->qt_pool, 0,
                                        Eedi3Data::QT_STAMPS);
        eedi3_qt_stamp(*d, cmd, 0);
    }
    const auto t1 = timing ? now() : std::chrono::steady_clock::time_point {};

    for (int j = first; j <= last; ++j) {
        // The context and batch claim are held here, so a missing frame must
        // leave through fail() to abandon/release them.
        const VSFrame * src = vsapi->getFrameFilter(j, d->node, frameCtx);
        if (!src) {
            return fail("the source frame could not be fetched");
        }
        inputs.push_back(src);
        const bool need_scp = d->vcheck > 0 && d->sclip_node;
        const VSFrame * scp0 =
            need_scp ? vsapi->getFrameFilter(2 * j, d->sclip_node, frameCtx)
                     : nullptr;
        if (need_scp && !scp0) {
            return fail("the sclip frame could not be fetched");
        }
        if (scp0) {
            inputs.push_back(scp0);
        }
        const VSFrame * scp1 =
            need_scp ? vsapi->getFrameFilter(2 * j + 1, d->sclip_node, frameCtx)
                     : nullptr;
        if (need_scp && !scp1) {
            return fail("the sclip frame could not be fetched");
        }
        if (scp1) {
            inputs.push_back(scp1);
        }
        const VSFrame * mcp =
            d->mclip_node ? vsapi->getFrameFilter(j, d->mclip_node, frameCtx)
                          : nullptr;
        if (d->mclip_node && !mcp) {
            return fail("the mclip frame could not be fetched");
        }
        if (mcp) {
            inputs.push_back(mcp);
        }

        const int pl[] = { 0, 1, 2 };
        const VSFrame * fr[] = { !d->process[0] ? src : nullptr,
                                 !d->process[1] ? src : nullptr,
                                 !d->process[2] ? src : nullptr };
        VSFrame * dst =
            all_processed
                ? d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                                d->vi->height, src, core)
                : vsapi->newVideoFrame2(&d->vi->format, d->vi->width,
                                        d->vi->height, fr, pl, src, core);
        if (!dst) {
            return fail("failed to allocate an output frame");
        }

        // The doubled stream's n=2k takes the input's _FieldBased (or field&1),
        // n=2k+1 its complement. The horizontal pass runs on v, an EEDI3 output
        // frame, which is always progressive, so it takes field&1 unmodified.
        int base = d->field & 1;
        int fb_err = 0;
        const int fieldBased = vsapi->mapGetIntSaturated(
            vsapi->getFramePropertiesRO(src), "_FieldBased", 0, &fb_err);
        if (fieldBased == VSC_FIELD_BOTTOM) {
            base = 0;
        } else if (fieldBased == VSC_FIELD_TOP) {
            base = 1;
        }
        const int fv0 = base, fv1 = 1 - base;
        const int fh0 = d->field & 1, fh1 = 1 - fh0;

        GpuBuffer scratch;
        // TRANSFER_DST: the scratch is filled (cleared) below.
        if (const std::string e =
                gpu_make_buffer(*d->gpu, core, d->scratch_bytes, scratch,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            !e.empty()) {
            vsapi->freeFrame(dst);
            return fail("scratch allocation failed: " + e);
        }
        d->gpu->api->gpuExecUsesBuffer(ctx, scratch.handle);

        // Recycled pool memory: clear it so a pass reading a region it never
        // wrote gets 0, the benign value for every flag in it, rather than
        // another submission's contents. VSFEEL_EEDI3_NOCLEAR=1 skips this.
        if (!env_flag("VSFEEL_EEDI3_NOCLEAR")) {
            eedi3_fill_scratch(*d, cmd, scratch.buffer, 0, d->scratch_bytes, 0);
        }
        {
            const char * poison = env_str("VSFEEL_EEDI3_POISON");
            if (poison) {
                const char * colon = std::strchr(poison, ':');
                const std::string spec(
                    poison, colon ? static_cast<size_t>(colon - poison)
                                  : std::strlen(poison));
                eedi3_poison_scratch(
                    *d, cmd, scratch.buffer,
                    static_cast<uint32_t>(
                        std::strtoul(spec.c_str(), nullptr, 0)),
                    colon ? std::string(colon + 1) : std::string());
            }
        }

        VkBuffer mask {};
        int mask_stride = 0;
        if (mcp) {
            VSVulkanPlaneInfo pi {};
            if (d->gpu->api->getGPUPlane(mcp, 0, &pi)) {
                vsapi->freeFrame(dst);
                return fail("mclip is not GPU resident");
            }
            mask = pi.buffer;
            mask_stride = static_cast<int>(vsapi->getStride(mcp, 0) /
                                           (d->mclip_bits / 8));
            if (d->stage) {
                if (const VkBuffer dup = dedup.find(pi.buffer)) {
                    mask = dup;
                } else {
                    staged.emplace_back();
                    if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, pi,
                                                 staged.back());
                        !e.empty()) {
                        vsapi->freeFrame(dst);
                        return fail("staged mclip: " + e);
                    }
                    mask = staged.back().buffer;
                    dedup.insert(pi.buffer, mask);
                    any_staged = true;
                }
            }
        }
        std::string sclip_err = "sclip is not GPU resident";
        auto sclip_planes = [&](const VSFrame * scf, VkBuffer * out,
                                int * strides) {
            for (int plane = 0; plane < numPlanes; ++plane) {
                out[plane] = VK_NULL_HANDLE;
                strides[plane] = 0;
                if (!scf || !d->process[plane]) {
                    continue;
                }
                VSVulkanPlaneInfo pi {};
                if (d->gpu->api->getGPUPlane(scf, plane, &pi)) {
                    return false;
                }
                out[plane] = pi.buffer;
                if (d->stage) {
                    if (const VkBuffer dup = dedup.find(pi.buffer)) {
                        out[plane] = dup;
                    } else {
                        staged.emplace_back();
                        if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd,
                                                     pi, staged.back());
                            !e.empty()) {
                            sclip_err = "staged sclip: " + e;
                            return false;
                        }
                        out[plane] = staged.back().buffer;
                        dedup.insert(pi.buffer, out[plane]);
                        any_staged = true;
                    }
                }
                strides[plane] = static_cast<int>(vsapi->getStride(scf, plane) /
                                                  d->elem_bytes);
            }
            return true;
        };
        VkBuffer sc0[MAX_PLANES] {}, sc1[MAX_PLANES] {};
        int sc0s[MAX_PLANES] {}, sc1s[MAX_PLANES] {};
        if (!sclip_planes(scp0, sc0, sc0s) || !sclip_planes(scp1, sc1, sc1s)) {
            vsapi->freeFrame(dst);
            return fail(sclip_err);
        }

        std::string err;
        Eedi3Job v0 {}, v1 {}, h0 {}, h1 {};
        v0.planes = d->planes.data();
        v0.field = fv0;
        v0.tail = PassTail::kNone;
        v1.planes = d->planes.data();
        v1.field = fv1;
        v1.second = true;
        v1.tail = PassTail::kAssembleV;
        h0.planes = d->aplanes.data();
        h0.field = fh0;
        h0.horiz = true;
        h0.tail = PassTail::kCompose;
        h1.planes = d->aplanes.data();
        h1.field = fh1;
        h1.horiz = true;
        h1.second = true;
        h1.tail = PassTail::kCompose;

        for (auto * job : { &v0, &v1, &h0, &h1 }) {
            Eedi3PassInputs & in = job->in;
            in.scratch = scratch.buffer;
            in.mask = mask;
            in.mask_stride = mask_stride;
            for (int plane = 0; plane < numPlanes; ++plane) {
                in.out[plane] = VK_NULL_HANDLE;
                in.out_stride[plane] = 0;
            }
            const bool horiz = job->horiz;
            const VkBuffer * sc = job->second ? sc1 : sc0;
            const int * scs = job->second ? sc1s : sc0s;
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d->process[plane]) {
                    continue;
                }
                in.sclip[plane] = sc[plane];
                in.sclip_stride[plane] = scs[plane];
            }
            if (horiz) {
                for (int plane = 0; plane < numPlanes; ++plane) {
                    if (!d->process[plane]) {
                        continue;
                    }
                    in.src[plane] = scratch.buffer;
                    in.src_base[plane] = static_cast<int>(
                        d->planes[plane].v_off / d->elem_bytes);
                    in.src_stride[plane] = d->planes[plane].out_w;
                    in.out[plane] = VK_NULL_HANDLE;
                    in.out_stride[plane] = 0;
                }
            } else {
                for (int plane = 0; plane < numPlanes; ++plane) {
                    if (!d->process[plane]) {
                        continue;
                    }
                    VSVulkanPlaneInfo pi {};
                    if (d->gpu->api->getGPUPlane(src, plane, &pi)) {
                        vsapi->freeFrame(dst);
                        return fail("clip plane " + std::to_string(plane) +
                                    " is not GPU resident");
                    }
                    if (auto e = vsfeel_plane_range_error(pi, *d->gpu,
                                                          "the source plane");
                        !e.empty()) {
                        vsapi->freeFrame(dst);
                        return fail(e);
                    }
                    in.src[plane] = pi.buffer;
                    in.src_base[plane] = 0;
                    in.src_stride[plane] = static_cast<int>(
                        vsapi->getStride(src, plane) / d->elem_bytes);
                    if (d->stage) {
                        if (const VkBuffer dup = dedup.find(pi.buffer)) {
                            in.src[plane] = dup;
                        } else {
                            staged.emplace_back();
                            if (auto e = gpu_stage_plane(
                                    *d->gpu, core, ctx, cmd, pi, staged.back());
                                !e.empty()) {
                                vsapi->freeFrame(dst);
                                return fail("staged source: " + e);
                            }
                            in.src[plane] = staged.back().buffer;
                            dedup.insert(pi.buffer, in.src[plane]);
                            any_staged = true;
                        }
                    }
                }
            }
        }
        // Output planes (used by the horizontal compose tail).
        if (!fill_out_planes(*d, vsapi, dst, h0.in.out, h0.in.out_stride,
                             h0.in.out_info, err) ||
            !fill_out_planes(*d, vsapi, dst, h1.in.out, h1.in.out_stride,
                             h1.in.out_info, err)) {
            vsapi->freeFrame(dst);
            return fail(err);
        }
        out_stages.emplace_back();
        if (d->ostage) {
            for (int plane = 0; plane < numPlanes; ++plane) {
                if (!d->process[plane]) {
                    continue;
                }
                auto & st = out_stages.back()[plane];
                if (auto e = gpu_out_stage_begin(*d->gpu, core, ctx,
                                                 h1.in.out_info[plane], st.buf);
                    !e.empty()) {
                    vsapi->freeFrame(dst);
                    return fail("staged output: " + e);
                }
                st.plane = h1.in.out_info[plane];
                h0.in.out[plane] = st.buf.buffer;
                h1.in.out[plane] = st.buf.buffer;
            }
        }

        jobs[0].push_back(v0);
        jobs[1].push_back(v1);
        jobs[2].push_back(h0);
        jobs[3].push_back(h1);
        produced.emplace_back(j, dst);
    }
    if (any_staged) {
        gpu_stage_barrier(*d->gpu, cmd);
    }

    const auto t2 = timing ? now() : std::chrono::steady_clock::time_point {};
    vsfeel_trace_mark("record");
    // One sub-pass group at a time: a frame's later stages read what its earlier
    // ones wrote, so the groups stay ordered, but within a group every frame's
    // dispatch runs back to back with no barrier between them.
    for (int sub = 0; sub < 4; ++sub) {
        auto & J = jobs[sub];
        if (J.empty()) {
            continue;
        }
        const int nj = static_cast<int>(J.size());
        int stamp = sub * 4 + 1;
        record_pass(*d, cmd, J.data(), nj, PassPhase::kPrep);
        gpu_barrier(*d->gpu, cmd);
        eedi3_qt_stamp(*d, cmd, stamp++);
        if (d->hp) {
            record_pass(*d, cmd, J.data(), nj, PassPhase::kHp);
            gpu_barrier(*d->gpu, cmd);
        }
        record_pass(*d, cmd, J.data(), nj, PassPhase::kRow);
        gpu_barrier(*d->gpu, cmd);
        eedi3_qt_stamp(*d, cmd, stamp++);
        record_pass(*d, cmd, J.data(), nj, PassPhase::kVcheck);
        gpu_barrier(*d->gpu, cmd);
        eedi3_qt_stamp(*d, cmd, stamp++);
        record_pass(*d, cmd, J.data(), nj, PassPhase::kTail);
        if (sub < 3) {
            gpu_barrier(*d->gpu, cmd);
        }
        eedi3_qt_stamp(*d, cmd, stamp);
    }
    for (auto & frame_stages : out_stages) {
        for (auto & st : frame_stages) {
            if (st.buf.buffer) {
                gpu_out_stage_commit(*d->gpu, cmd, st.buf, st.plane);
            }
        }
    }
    vsfeel_trace_mark("submit");
    const auto t3 = timing ? now() : std::chrono::steady_clock::time_point {};

    for (const VSFrame * f : inputs) {
        d->gpu->api->gpuExecReadsFrame(ctx, f);
    }
    for (auto & p : produced) {
        for (int plane = 0; plane < numPlanes; ++plane) {
            if (d->process[plane]) {
                d->gpu->api->gpuExecWritesPlane(ctx, p.second, plane);
            }
        }
    }

    uint64_t signaled = 0;
    errbuf[0] = '\0';
    if (d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf))) {
        guard.ctx = nullptr;
        return fail("submit failed: "s + errbuf);
    }
    guard.submitted = true;
    if (qt.active) {
        char werr[256] {};
        d->gpu->api->gpuExecWaitValue(d->pool, signaled, werr, sizeof(werr));
        eedi3_qt_report(*d, 17);
        d->qt_lock.unlock();
        qt.active = false;
    }
    eedi3_add_timing(*d, signaled, t0, t1, t2, t3, now());

    for (const VSFrame * f : inputs) {
        vsapi->freeFrame(f);
    }
    for (auto & p : produced) {
        vsfeel_mark_progressive(p.second, false, vsapi);
    }
    if (VSFrame * out = eedi3_publish(d, n, first, last, produced, vsapi)) {
        return out;
    }
    // publish takes `n` under the cache lock, so this cannot happen; if it
    // ever does, say so rather than returning null with no filter error.
    return fail(
        "the batch's own frame was evicted before it could be returned");
}

static void VS_CC Eedi3Free(void * instanceData, [[maybe_unused]] VSCore * core,
                            const VSAPI * vsapi) {
    Eedi3Data * d = static_cast<Eedi3Data *>(instanceData);
    vsapi->freeNode(d->node);
    vsapi->freeNode(d->sclip_node);
    vsapi->freeNode(d->mclip_node);
    // The batch cache owns every frame no caller has taken yet.
    for (auto & entry : d->cache) {
        vsapi->freeFrame(entry.second);
    }
    d->cache.clear();
    delete d;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void vsfeel_eedi3_create(const VSMap * in, VSMap * out,
                                [[maybe_unused]] void * userData, VSCore * core,
                                const VSAPI * vsapi, bool horiz, bool aa) {

    auto d { std::make_unique<Eedi3Data>() };
    int err = 0;
    d->horiz = horiz;
    d->aa = aa;
    d->core = core;
    const char * filter_name = eedi3_filter_name(*d);

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    d->sclip_node = vsapi->mapGetNode(in, "sclip", 0, &err);
    bool has_sclip = d->sclip_node != nullptr;
    err = 0;
    d->mclip_node = vsapi->mapGetNode(in, "mclip", 0, &err);
    bool has_mclip = d->mclip_node != nullptr;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error(filter_name, -1, error_message, d->gpu.get());
        vsapi->mapSetError(
            out, (std::string(filter_name) + ": " + error_message).c_str());
        vsapi->freeNode(d->node);
        if (has_sclip) {
            vsapi->freeNode(d->sclip_node);
        }
        if (has_mclip) {
            vsapi->freeNode(d->mclip_node);
        }
    };

    if (auto [bps, sample] =
            std::pair { d->vi->format.bitsPerSample, d->vi->format.sampleType };
        !vsh::isConstantVideoFormat(d->vi) ||
        (sample == stInteger && bps != 16) ||
        (sample == stFloat && bps != 16 && bps != 32)) {
        return set_error("input bitdepth must be u16 (16-bit integer), f16 or "
                         "f32 (16/32-bit float).");
    }

    d->bits = d->vi->format.bitsPerSample;
    d->half = d->vi->format.sampleType == stFloat && d->bits == 16;
    d->elem_bytes = d->bits / 8;
    d->scratch_elem = d->half ? 4 : d->elem_bytes;
    d->hp_elem = d->half ? 4 : d->elem_bytes;

    d->field =
        vsh::int64ToIntS(vsapi->mapGetIntSaturated(in, "field", 0, nullptr));
    d->dh = !!vsapi->mapGetInt(in, "dh", 0, &err);
    err = 0;

    const auto plane_mask =
        vsfeel_parse_planes(in, vsapi, d->vi->format.numPlanes);
    if (std::holds_alternative<std::string>(plane_mask)) {
        return set_error(std::get<std::string>(plane_mask));
    }
    for (int i = 0; i < MAX_PLANES; ++i) {
        d->process[i] = (std::get<uint32_t>(plane_mask) >> i) & 1u;
    }

    // dh's output keeps an unprocessed plane only by pointing newVideoFrame2 at
    // the source frame, which makes the whole output a CPU frame; the GPU frame
    // path needs every plane, so a planes subset under dh cannot be honoured.
    if (d->dh) {
        for (int plane = 0; plane < d->vi->format.numPlanes; ++plane) {
            if (!d->process[plane]) {
                return set_error(
                    "\"dh\" requires every plane to be processed.");
            }
        }
    }

    auto get_float = [&](const char * key, float def) {
        err = 0;
        const float v = vsapi->mapGetFloatSaturated(in, key, 0, &err);
        return err ? def : v;
    };
    auto get_int = [&](const char * key, int def) {
        err = 0;
        const int v =
            vsh::int64ToIntS(vsapi->mapGetIntSaturated(in, key, 0, &err));
        return err ? def : v;
    };

    d->alpha = get_float("alpha", 0.2f);
    d->beta = get_float("beta", 0.25f);
    d->gamma = get_float("gamma", 20.0f);
    d->nrad = get_int("nrad", 2);
    d->mdis = get_int("mdis", 20);
    d->vcheck = get_int("vcheck", 2);
    d->hp = get_int("hp", 0) != 0;
    float vthresh0 = get_float("vthresh0", 32.0f);
    float vthresh1 = get_float("vthresh1", 64.0f);
    d->vthresh2 = get_float("vthresh2", 4.0f);

    // NaN passes every range comparison below (they are all false), and
    // mapGetFloatSaturated is a plain cast, so reject non-finite values first.
    if (!std::isfinite(d->alpha) || !std::isfinite(d->beta) ||
        !std::isfinite(d->gamma) || !std::isfinite(vthresh0) ||
        !std::isfinite(vthresh1) || !std::isfinite(d->vthresh2)) {
        return set_error("\"alpha\", \"beta\", \"gamma\", \"vthresh0\", "
                         "\"vthresh1\" and \"vthresh2\" must be finite.");
    }

    if (d->field < 0 || d->field > 3) {
        return set_error("\"field\" must be 0, 1, 2, or 3.");
    }
    if (d->aa) {
        if (d->field < 2) {
            return set_error("\"field\" must be 2 or 3 for EEDI3AA.");
        }
        if (d->dh) {
            return set_error("\"dh\" is not supported by EEDI3AA.");
        }
    }
    if (!d->dh) {
        for (int plane = 0; plane < d->vi->format.numPlanes; ++plane) {
            if (!d->process[plane]) {
                continue;
            }
            const int pw =
                d->vi->width >> (plane > 0 ? d->vi->format.subSamplingW : 0);
            const int ph =
                d->vi->height >> (plane > 0 ? d->vi->format.subSamplingH : 0);
            // EEDI3AA runs the horizontal geometry internally too (a.rows =
            // in_w / 2), so both axes must be even even though d->horiz is
            // false; the single-axis filters keep checking their own axis.
            if ((d->horiz || d->aa) && (pw & 1)) {
                return set_error(
                    "a processed plane's width must be even when \"dh\" is "
                    "false.");
            }
            if ((!d->horiz || d->aa) && (ph & 1)) {
                return set_error(
                    "a processed plane's height must be even when \"dh\" is "
                    "false.");
            }
        }
    }
    if (d->dh && d->field > 1) {
        return set_error("\"field\" must be 0 or 1 when \"dh\" is true.");
    }
    if (d->alpha < 0.0f || d->alpha > 1.0f) {
        return set_error("\"alpha\" must be between 0.0 and 1.0 (inclusive).");
    }
    if (d->beta < 0.0f || d->beta > 1.0f) {
        return set_error("\"beta\" must be between 0.0 and 1.0 (inclusive).");
    }
    if (d->alpha + d->beta > 1.0f) {
        return set_error(
            "\"alpha\" + \"beta\" must be between 0.0 and 1.0 (inclusive).");
    }
    if (d->gamma < 0.0f) {
        return set_error("\"gamma\" must be greater than or equal to 0.0.");
    }
    if (d->nrad < 0 || d->nrad > 3) {
        return set_error("\"nrad\" must be between 0 and 3 (inclusive).");
    }
    if (d->mdis < 1 || d->mdis > 40) {
        return set_error("\"mdis\" must be between 1 and 40 (inclusive).");
    }
    if (d->vcheck < 0 || d->vcheck > 3) {
        return set_error("\"vcheck\" must be 0, 1, 2, or 3.");
    }
    if (d->vcheck > 0 &&
        (vthresh0 <= 0.0f || vthresh1 <= 0.0f || d->vthresh2 <= 0.0f)) {
        return set_error("\"vthresh0\", \"vthresh1\" and \"vthresh2\" must be "
                         "greater than 0.0.");
    }

    // mclip must be a single Gray plane (vszip CPU semantic). Gray16 integer and
    // Gray32 float masks are consumed natively by the GPU predicate; other
    // depths keep the reference SetFrameProps(_Range=1) + resize.Point -> Gray8
    // conversion, which the core then uploads like any other CPU clip.
    if (d->mclip_node) {
        const auto * const mvi = vsapi->getVideoInfo(d->mclip_node);
        if (mvi->format.colorFamily != cfGray) {
            return set_error("\"mclip\" must be Gray.");
        }
        if (mvi->width != d->vi->width || mvi->height != d->vi->height) {
            return set_error("\"mclip\" dimensions do not match \"clip\".");
        }
        if (mvi->numFrames != d->vi->numFrames) {
            return set_error("\"mclip\" frame count does not match \"clip\".");
        }

        if (mvi->format.bitsPerSample == 16 &&
            mvi->format.sampleType == stInteger) {
            d->mclip_bits = 16;
        } else if (mvi->format.bitsPerSample == 32 &&
                   mvi->format.sampleType == stFloat) {
            d->mclip_bits = 32;
        } else if (mvi->format.bitsPerSample == 16 &&
                   mvi->format.sampleType == stFloat) {
            // A half mask is a float mask: the same nonzero predicate as f32.
            d->mclip_bits = 16;
            d->mclip_half = true;
        } else if (mvi->format.bitsPerSample != 8 ||
                   mvi->format.sampleType != stInteger) {
            VSMap * args = vsapi->createMap();
            vsapi->mapConsumeNode(args, "clip", d->mclip_node, maReplace);
            d->mclip_node = nullptr; // ownership moved into args

            vsapi->mapSetInt(args, "_Range", 1, maReplace);
            VSMap * ret =
                vsapi->invoke(vsapi->getPluginByID(VSH_STD_PLUGIN_ID, core),
                              "SetFrameProps", args);
            if (vsapi->mapGetError(ret)) {
                vsfeel_trace_error(filter_name, -1, vsapi->mapGetError(ret),
                                   d->gpu.get());
                vsapi->mapSetError(out, vsapi->mapGetError(ret));
                vsapi->freeMap(args);
                vsapi->freeMap(ret);
                vsapi->freeNode(d->node);
                if (d->sclip_node) {
                    vsapi->freeNode(d->sclip_node);
                }
                return;
            }
            vsapi->clearMap(args);
            vsapi->mapConsumeNode(args, "clip",
                                  vsapi->mapGetNode(ret, "clip", 0, nullptr),
                                  maReplace);
            vsapi->freeMap(ret);

            vsapi->mapSetInt(
                args, "format",
                vsapi->queryVideoFormatID(cfGray, stInteger, 8, 0, 0, core),
                maReplace);
            ret =
                vsapi->invoke(vsapi->getPluginByID(VSH_RESIZE_PLUGIN_ID, core),
                              "Point", args);
            vsapi->freeMap(args);
            if (vsapi->mapGetError(ret)) {
                vsfeel_trace_error(filter_name, -1, vsapi->mapGetError(ret),
                                   d->gpu.get());
                vsapi->mapSetError(out, vsapi->mapGetError(ret));
                vsapi->freeMap(ret);
                vsapi->freeNode(d->node);
                if (d->sclip_node) {
                    vsapi->freeNode(d->sclip_node);
                }
                return;
            }
            d->mclip_node = vsapi->mapGetNode(ret, "clip", 0, nullptr);
            vsapi->freeMap(ret);
            d->mclip_bits = 8;
        }
    }

    // sclip only validated when vcheck > 0 (eedi3m semantics). Under field > 1
    // the output doubles the frame count and under dh it doubles one axis, so
    // the sclip describes the OUTPUT.
    if (d->vcheck > 0 && d->sclip_node) {
        const auto * const svi = vsapi->getVideoInfo(d->sclip_node);
        VSVideoInfo out_vi = *d->vi;
        if (d->field > 1) {
            if (d->vi->numFrames > INT32_MAX / 2) {
                return set_error("resulting clip is too long.");
            }
            if (d->vi->numFrames > 0) {
                out_vi.numFrames *= 2;
            }
        }
        if (d->dh) {
            if (d->horiz) {
                out_vi.width *= 2;
            } else {
                out_vi.height *= 2;
            }
        }
        if (!vsh::isSameVideoInfo(svi, &out_vi)) {
            return set_error("\"sclip\" format and dimensions do not match "
                             "\"clip\".");
        }
        if (svi->numFrames != out_vi.numFrames) {
            return set_error("\"sclip\" frame count does not match \"clip\".");
        }
    }

    // VSFEEL_EEDI3_SKIP: comma-separated kernel names to leave out of the
    // recording (mask, pad, row, vcheck, tail), for attributing GPU cost. It
    // changes the output by design, so it is a diagnostics-only knob and never
    // a substitute for a real opt-out.
    if (const char * sk = vsfeel_debug_probe("VSFEEL_EEDI3_SKIP")
                              ? env_str("VSFEEL_EEDI3_SKIP")
                              : nullptr) {
        const std::string s(sk);
        size_t pos = 0;
        while (pos <= s.size()) {
            const size_t comma = s.find(',', pos);
            const std::string name =
                s.substr(pos, comma == std::string::npos ? std::string::npos
                                                         : comma - pos);
            if (name == "mask") {
                d->skip_mask = true;
            } else if (name == "pad") {
                d->skip_pad = true;
            } else if (name == "row") {
                d->skip_row = true;
            } else if (name == "vcheck") {
                d->skip_vcheck = true;
            } else if (name == "tail") {
                d->skip_tail = true;
            } else if (name.empty()) {
                // trailing/duplicate comma
            } else if (vsfeel_debug_enabled()) {
                fprintf(stderr, "[eedi3] unknown VSFEEL_EEDI3_SKIP name '%s'\n",
                        name.c_str());
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1;
        }
    }

    if (const char * vp = env_str("VSFEEL_EEDI3_VPARA")) {
        // The range check below is the validation; a malformed value falls to 0.
        // NOLINTNEXTLINE(bugprone-unchecked-string-to-number-conversion)
        const int v = atoi(vp);
        d->vcheck_para = (v >= 0 && v <= Eedi3Data::VCHECK_PARA_LEVELS) ? v : 0;
    }
    d->gpu_time = vsfeel_debug_probe_alias("VSFEEL_EEDI3_GPUTRACE",
                                           "VSFEEL_EEDI3_GPUTIME");
    const bool want_lds = env_flag("VSFEEL_EEDI3_VCLDS");
    d->trace = vsfeel_debug_flag("VSFEEL_EEDI3_TRACE");
    d->host_timing = vsfeel_debug_probe("VSFEEL_EEDI3_TIMING");
    d->sync_wait = vsfeel_debug_probe("VSFEEL_EEDI3_SYNC");
    d->host_timing = d->host_timing || d->sync_wait;

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }

    d->stage = env_flag_or("VSFEEL_EEDI3_STAGE", vsfeel_stage_default(*d->gpu));
    // EEDI3H's horizontal passes read a transpose scratch, so the only plane it
    // stages is the source the vertical passes read; it measured -2%, so the
    // default leaves it in place and the env can still force it on.
    if (horiz && !aa && !std::getenv("VSFEEL_EEDI3_STAGE") &&
        !std::getenv("VSFEEL_STAGE")) {
        d->stage = false;
    }
    // The compose tail (EEDI3H, EEDI3AA) wins from a staged write; the vertical
    // BLIT is flat, so it stays direct unless the env forces it. Both share the
    // same knob so one A/B can cover the family.
    d->ostage = env_flag_or("VSFEEL_EEDI3_OSTAGE",
                            vsfeel_ostage_default(*d->gpu) && (horiz || aa));

    {
        // b0 pad, b1 dst, b2 pbt, b3 dmap, b4 bmask, b5 sclip, b6 cint,
        // b7 vout, b8 hp, b9 asmv (EEDI3AA fused vertical merge), b10 the
        // source plane the merge reads.
        const auto layout = gpu_push_set_layout(*d->gpu, 11);
        if (std::holds_alternative<std::string>(layout)) {
            return set_error(std::get<std::string>(layout));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(layout);
        const auto pl = gpu_pipeline_layout(*d->gpu, d->set_layout,
                                            sizeof(Eedi3PushConstants));
        if (std::holds_alternative<std::string>(pl)) {
            return set_error(std::get<std::string>(pl));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(pl);
    }
    {
        char errbuf[512] {};
        d->pool = d->gpu->api->createGPUExecPool(core, vqCompute, errbuf,
                                                 sizeof(errbuf));
        if (!d->pool) {
            return set_error("createGPUExecPool failed: "s + errbuf);
        }
    }

    // VSFEEL_EEDI3_GPUTRACE: a timestamp write on a queue family reporting zero
    // valid bits is invalid usage (and on a lenient driver can hang the
    // engine), so the probe is gated on the core's own answer.
    if (d->gpu_time) {
        if (!vsfeel_probe_timestamps(*d->gpu, filter_name)) {
            d->gpu_time = false;
        } else {
            VkQueryPoolCreateInfo qi {};
            qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = static_cast<uint32_t>(Eedi3Data::QT_STAMPS);
            if (d->gpu->vk->vkCreateQueryPool(d->gpu->device, &qi, nullptr,
                                              &d->qt_pool) != VK_SUCCESS) {
                d->qt_pool = nullptr;
                d->gpu_time = false;
            }
        }
    }

    // eedi3m scaling, with cost3 always on (GPU family semantics):
    //   remainingWeight = 1 - alpha - beta; alpha /= 3
    //   int:   beta/gamma/vthresh0/vthresh1 *= 2^(bits-8)
    //   float: beta/gamma/vthresh0/vthresh1 /= 255
    //   vthresh2 is never scaled; alpha is never /255.
    d->rw = 1.0f - d->alpha - d->beta;
    d->alpha /= 3.0f;
    if (d->vi->format.sampleType == stInteger) {
        const int scale = 1 << (d->bits - 8);
        d->beta *= static_cast<float>(scale);
        d->gamma *= static_cast<float>(scale);
        vthresh0 *= static_cast<float>(scale);
        vthresh1 *= static_cast<float>(scale);
    } else {
        d->beta /= 255.0f;
        d->gamma /= 255.0f;
        vthresh0 /= 255.0f;
        vthresh1 /= 255.0f;
    }
    d->rcp_vth0 = 1.0f / vthresh0;
    d->rcp_vth1 = 1.0f / vthresh1;
    d->rcp_vth2 = 1.0f / d->vthresh2;
    // hp halves the relax's direction penalty (the reference's scaledGamma):
    // one half-pel step is half a full-pel one.
    if (d->hp) {
        d->gamma *= 0.5f;
    }

    const auto & lim = d->gpu->limits;
    const int max_invoc = static_cast<int>(lim.maxComputeWorkGroupInvocations);
    const int max_x = static_cast<int>(lim.maxComputeWorkGroupSize[0]);
    const int lsz_vcheck = std::min({ 1024, max_invoc, max_x });
    // The row kernel addresses gl_SubgroupInvocationID as a lane index (K
    // columns per lane of a 32-lane row), so it needs exactly 32-lane
    // subgroups, and its backtrack/interpolate stage moves data between lanes
    // with shuffle and shuffle-relative, neither of which Vulkan mandates.
    if (!d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                  VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT)) {
        return set_error("device cannot run the EEDI3 row kernel (it needs "
                         "subgroup shuffle and shuffle-relative operations).");
    }
    uint32_t row_subgroup_size = 0;
    if (!d->gpu->resolve_subgroup_size(SGSIZE, SGSIZE, row_subgroup_size)) {
        return set_error(
            "device cannot run the EEDI3 row kernel (needs 32-lane "
            "subgroups, natively or via subgroup size control).");
    }

    // Shader blobs for this io depth. f16 is 16 bits too, so the half set is
    // selected by the sample type, not by `bits`.
    switch (d->half ? 0 : d->bits) {
    case 16:
        d->row_code = eedi3_u16_row_spv;
        d->row_size = eedi3_u16_row_spv_size;
        d->vcheck_code = eedi3_u16_vcheck_spv;
        d->vcheck_size = eedi3_u16_vcheck_spv_size;
        d->vcheck_lds_code = eedi3_u16_vcheck_lds_spv;
        d->vcheck_lds_size = eedi3_u16_vcheck_lds_spv_size;
        d->vcheck_para_code = {
            eedi3_u16_vcheck_para_spv,    eedi3_u16_vcheck_para_j1_spv,
            eedi3_u16_vcheck_para_j2_spv, eedi3_u16_vcheck_para_j3_spv,
            eedi3_u16_vcheck_para_j4_spv, eedi3_u16_vcheck_para_j5_spv
        };
        d->vcheck_para_size = { eedi3_u16_vcheck_para_spv_size,
                                eedi3_u16_vcheck_para_j1_spv_size,
                                eedi3_u16_vcheck_para_j2_spv_size,
                                eedi3_u16_vcheck_para_j3_spv_size,
                                eedi3_u16_vcheck_para_j4_spv_size,
                                eedi3_u16_vcheck_para_j5_spv_size };
        d->pad_code = eedi3_u16_pad_spv;
        d->pad_size = eedi3_u16_pad_spv_size;
        d->vcopy_code = eedi3_u16_vcopy_spv;
        d->vcopy_size = eedi3_u16_vcopy_spv_size;
        d->blit_code = eedi3_u16_blit_spv;
        d->blit_size = eedi3_u16_blit_spv_size;
        d->xpose_code = eedi3_u16_xpose_spv;
        d->xpose_size = eedi3_u16_xpose_spv_size;
        d->compose_code = eedi3_u16_compose_spv;
        d->compose_size = eedi3_u16_compose_spv_size;
        d->assemble_code = eedi3_u16_assemblev_spv;
        d->assemble_size = eedi3_u16_assemblev_spv_size;
        d->hpfill_code = eedi3_u16_hpfill_spv;
        d->hpfill_size = eedi3_u16_hpfill_spv_size;
        break;
    case 32:
        d->row_code = eedi3_f32_row_spv;
        d->row_size = eedi3_f32_row_spv_size;
        d->vcheck_code = eedi3_f32_vcheck_spv;
        d->vcheck_size = eedi3_f32_vcheck_spv_size;
        d->vcheck_lds_code = eedi3_f32_vcheck_lds_spv;
        d->vcheck_lds_size = eedi3_f32_vcheck_lds_spv_size;
        d->vcheck_para_code = {
            eedi3_f32_vcheck_para_spv,    eedi3_f32_vcheck_para_j1_spv,
            eedi3_f32_vcheck_para_j2_spv, eedi3_f32_vcheck_para_j3_spv,
            eedi3_f32_vcheck_para_j4_spv, eedi3_f32_vcheck_para_j5_spv
        };
        d->vcheck_para_size = { eedi3_f32_vcheck_para_spv_size,
                                eedi3_f32_vcheck_para_j1_spv_size,
                                eedi3_f32_vcheck_para_j2_spv_size,
                                eedi3_f32_vcheck_para_j3_spv_size,
                                eedi3_f32_vcheck_para_j4_spv_size,
                                eedi3_f32_vcheck_para_j5_spv_size };
        d->pad_code = eedi3_f32_pad_spv;
        d->pad_size = eedi3_f32_pad_spv_size;
        d->vcopy_code = eedi3_f32_vcopy_spv;
        d->vcopy_size = eedi3_f32_vcopy_spv_size;
        d->blit_code = eedi3_f32_blit_spv;
        d->blit_size = eedi3_f32_blit_spv_size;
        d->xpose_code = eedi3_f32_xpose_spv;
        d->xpose_size = eedi3_f32_xpose_spv_size;
        d->compose_code = eedi3_f32_compose_spv;
        d->compose_size = eedi3_f32_compose_spv_size;
        d->assemble_code = eedi3_f32_assemblev_spv;
        d->assemble_size = eedi3_f32_assemblev_spv_size;
        d->hpfill_code = eedi3_f32_hpfill_spv;
        d->hpfill_size = eedi3_f32_hpfill_spv_size;
        break;
    case 0: // half: stFloat + 16 bits
        d->row_code = eedi3_f16_row_spv;
        d->row_size = eedi3_f16_row_spv_size;
        d->vcheck_code = eedi3_f16_vcheck_spv;
        d->vcheck_size = eedi3_f16_vcheck_spv_size;
        d->vcheck_lds_code = eedi3_f16_vcheck_lds_spv;
        d->vcheck_lds_size = eedi3_f16_vcheck_lds_spv_size;
        d->vcheck_para_code = {
            eedi3_f16_vcheck_para_spv,    eedi3_f16_vcheck_para_j1_spv,
            eedi3_f16_vcheck_para_j2_spv, eedi3_f16_vcheck_para_j3_spv,
            eedi3_f16_vcheck_para_j4_spv, eedi3_f16_vcheck_para_j5_spv
        };
        d->vcheck_para_size = { eedi3_f16_vcheck_para_spv_size,
                                eedi3_f16_vcheck_para_j1_spv_size,
                                eedi3_f16_vcheck_para_j2_spv_size,
                                eedi3_f16_vcheck_para_j3_spv_size,
                                eedi3_f16_vcheck_para_j4_spv_size,
                                eedi3_f16_vcheck_para_j5_spv_size };
        d->pad_code = eedi3_f16_pad_spv;
        d->pad_size = eedi3_f16_pad_spv_size;
        d->vcopy_code = eedi3_f16_vcopy_spv;
        d->vcopy_size = eedi3_f16_vcopy_spv_size;
        d->blit_code = eedi3_f16_blit_spv;
        d->blit_size = eedi3_f16_blit_spv_size;
        d->xpose_code = eedi3_f16_xpose_spv;
        d->xpose_size = eedi3_f16_xpose_spv_size;
        d->compose_code = eedi3_f16_compose_spv;
        d->compose_size = eedi3_f16_compose_spv_size;
        d->assemble_code = eedi3_f16_assemblev_spv;
        d->assemble_size = eedi3_f16_assemblev_spv_size;
        d->hpfill_code = eedi3_f16_hpfill_spv;
        d->hpfill_size = eedi3_f16_hpfill_spv_size;
        break;
    default:
        return set_error("unsupported io type.");
    }
    d->maskpack_code = { eedi3_maskpack_8_spv, eedi3_maskpack_16_spv,
                         eedi3_maskpack_32_spv, eedi3_maskpack_f16_spv };
    d->maskpack_size = { eedi3_maskpack_8_spv_size, eedi3_maskpack_16_spv_size,
                         eedi3_maskpack_32_spv_size,
                         eedi3_maskpack_f16_spv_size };
    d->maskdilate_raw_code = { eedi3_maskdilate_8_raw_spv,
                               eedi3_maskdilate_16_raw_spv,
                               eedi3_maskdilate_32_raw_spv,
                               eedi3_maskdilate_f16_raw_spv };
    d->maskdilate_raw_size = { eedi3_maskdilate_8_raw_spv_size,
                               eedi3_maskdilate_16_raw_spv_size,
                               eedi3_maskdilate_32_raw_spv_size,
                               eedi3_maskdilate_f16_raw_spv_size };
    d->maskdilate_tr_code = { eedi3_maskdilate_8_tr_spv,
                              eedi3_maskdilate_16_tr_spv,
                              eedi3_maskdilate_32_tr_spv,
                              eedi3_maskdilate_f16_tr_spv };
    d->maskdilate_tr_size = { eedi3_maskdilate_8_tr_spv_size,
                              eedi3_maskdilate_16_tr_spv_size,
                              eedi3_maskdilate_32_tr_spv_size,
                              eedi3_maskdilate_f16_tr_spv_size };
    d->have_lds = d->vcheck > 0 && d->vcheck_lds_code &&
                  d->gpu->limits.maxComputeSharedMemorySize >=
                      2 * MAXW_LDS * sizeof(float);

    const int numPlanes = d->vi->format.numPlanes;
    const int subW = d->vi->format.subSamplingW;
    const int subH = d->vi->format.subSamplingH;

    // Output video info: field > 1 doubles the frame rate (not for the fused
    // EEDI3AA, which consumes the doubled stream internally), dh doubles the
    // interpolated axis (height vertically, width horizontally).
    VSVideoInfo out_video = *d->vi;
    if (d->field > 1 && !d->aa) {
        if (d->vi->numFrames > INT32_MAX / 2) {
            return set_error("resulting clip is too long.");
        }
        if (d->vi->numFrames > 0) {
            out_video.numFrames *= 2;
        }
        vsh::muldivRational(&out_video.fpsNum, &out_video.fpsDen, 2, 1);
    }
    if (d->dh) {
        if (d->horiz) {
            out_video.width *= 2;
        } else {
            out_video.height *= 2;
        }
    }

    // Last valid output frame index for the batch range (unknown length means
    // -1, and then a batch is always one frame: requesting past the end fails).
    d->max_out = (out_video.numFrames > 0) ? out_video.numFrames - 1 : -1;

    // pbt column stride (must match TPITCH in the shader): hp doubles the
    // direction set, so its columns are 4*mdis+1 bytes wide.
    const int tpitch = 2 * d->mdis * (d->hp ? 2 : 1) + 1;
    const int pad_elem = pad_elem_bytes(d->bits);
    const int elem = d->elem_bytes;
    const int scratch_elem = d->scratch_elem;

    // EEDI3AA's horizontal geometry (the transpose of the vertical one) is
    // computed up front so the shared regions can be sized for the larger.
    if (d->aa) {
        for (int plane = 0; plane < numPlanes; ++plane) {
            if (!d->process[plane]) {
                continue;
            }
            const int in_w = (plane == 0) ? d->vi->width : d->vi->width >> subW;
            const int in_h =
                (plane == 0) ? d->vi->height : d->vi->height >> subH;
            auto & a = d->aplanes[plane];
            a.width = in_h;
            a.rows = in_w / 2;
            a.out_w = in_w;
            a.out_h = in_h;
            a.tpitch = tpitch;
            a.pad_stride = (a.width + MARGIN_H * 2 + 15) & ~15;
            a.pad_height = in_w + MARGIN_V * 2;
            if (auto e = eedi3_fill_grids(*d->gpu, a)) {
                return set_error(*e);
            }
        }
    }
    for (int plane = 0; plane < numPlanes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }
        auto & cfg = d->planes[plane];
        const int in_w = (plane == 0) ? d->vi->width : d->vi->width >> subW;
        const int in_h = (plane == 0) ? d->vi->height : d->vi->height >> subH;
        const int kw = d->horiz ? in_h : in_w;
        const int kh =
            d->horiz ? (d->dh ? 2 * in_w : in_w) : (d->dh ? 2 * in_h : in_h);
        cfg.width = kw;
        cfg.rows = kh / 2;
        cfg.out_w = d->horiz ? kh : kw;
        cfg.out_h = d->horiz ? kw : kh;
        cfg.tpitch = tpitch;
        cfg.pad_stride = (kw + MARGIN_H * 2 + 15) & ~15;
        cfg.pad_height = kh + MARGIN_V * 2;

        if (auto e = eedi3_fill_grids(*d->gpu, cfg)) {
            return set_error(*e);
        }
    }

    // Region layout. The vertical and horizontal geometries of an AA instance
    // run in separate passes, so every region they share is placed once at the
    // larger of the two sizes.
    VkDeviceSize total = 0;
    auto place = [&](VkDeviceSize bytes) {
        const VkDeviceSize off = align32(total);
        total = align32(off + bytes);
        return off;
    };
    auto sz_io = [&](const Eedi3PlaneConfig & c) {
        return static_cast<VkDeviceSize>(c.rows) * c.width * elem;
    };
    // The vcheck's direction map is one int8 per column per interp row, not an
    // io element.
    auto sz_dmap = [&](const Eedi3PlaneConfig & c) {
        return static_cast<VkDeviceSize>(c.rows) * c.width;
    };
    // dst/cint/vout: f32 for half input, native u16/f32 otherwise.
    auto sz_scratch = [&](const Eedi3PlaneConfig & c) {
        return static_cast<VkDeviceSize>(c.rows) * c.width * scratch_elem;
    };
    auto sz_pbt = [&](const Eedi3PlaneConfig & c) {
        // Must match the shader's pbt layout: with two directions per lane
        // (tpitch 33..64) the deltas pack to a nibble each, one byte per lane
        // pair -- 16 bytes per column -- and everything else stays int8. hp's
        // deltas span +-2, so its columns are always the full TPITCH.
        const VkDeviceSize stride = (!d->hp && c.tpitch > 32 && c.tpitch <= 64)
                                        ? 16
                                        : static_cast<VkDeviceSize>(c.tpitch);
        return static_cast<VkDeviceSize>(c.rows) * c.width * stride;
    };
    auto sz_pad = [&](const Eedi3PlaneConfig & c) {
        return static_cast<VkDeviceSize>(c.pad_stride) * c.pad_height *
               pad_elem;
    };
    auto sz_hp = [&](const Eedi3PlaneConfig & c) {
        // One half-pel element per written column and kept-parity pad row:
        // rows + 3 of them, starting at pad row MARGIN_V + field - 3. u16
        // keeps the native type; f16/f32 keep float so hp stays exact.
        return d->hp ? static_cast<VkDeviceSize>(c.width) * (c.rows + 3) *
                           d->hp_elem
                     : 0;
    };
    auto sz_bits = [&](const Eedi3PlaneConfig & c) {
        return static_cast<VkDeviceSize>((c.width + 31) / 32) * c.rows * 4;
    };
    auto sz_rt = [&](const Eedi3PlaneConfig & c) {
        return static_cast<VkDeviceSize>(c.rows) * c.width * pad_elem;
    };
    auto shared = [&](VkDeviceSize va, VkDeviceSize ha, VkDeviceSize & voff,
                      VkDeviceSize & vlen, VkDeviceSize & hoff,
                      VkDeviceSize & hlen) {
        const VkDeviceSize bytes = std::max(va, ha);
        const VkDeviceSize off = place(bytes);
        voff = off;
        vlen = bytes;
        hoff = off;
        hlen = bytes;
    };

    for (int plane = 0; plane < numPlanes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }
        auto & V = d->planes[plane];
        auto & H = d->aa ? d->aplanes[plane] : d->planes[plane];
        // H aliases V in the single-geometry filters: EEDI3 has only the
        // vertical layout and EEDI3H only the horizontal one, already sized by
        // V. Only an AA instance has a distinct transposed geometry.
        const bool horiz_geom = d->horiz || d->aa;
        // EEDI3AA with no vcheck writes the row kernel's interp value straight
        // into vout, so a placed dst/dst2 band would be orphaned.
        const bool aa_novcheck = d->aa && d->vcheck == 0;
        const bool has_io = true;
        shared(sz_pad(V), sz_pad(H), V.pad_off, V.pad_bytes, H.pad_off,
               H.pad_bytes);
        shared(sz_hp(V), sz_hp(H), V.hp_off, V.hp_bytes, H.hp_off, H.hp_bytes);
        shared(aa_novcheck ? 0 : sz_scratch(V), aa_novcheck ? 0 : sz_scratch(H),
               V.dst_off, V.dst_bytes, H.dst_off, H.dst_bytes);
        shared((d->aa && !aa_novcheck) ? sz_scratch(V) : 0,
               (d->aa && !aa_novcheck) ? sz_scratch(H) : 0, V.dst2_off,
               V.dst2_bytes, H.dst2_off, H.dst2_bytes);
        shared(sz_pbt(V), sz_pbt(H), V.pbt_off, V.pbt_bytes, H.pbt_off,
               H.pbt_bytes);
        // The vcheck's direction map; no other kernel reads it.
        shared(d->vcheck > 0 ? sz_dmap(V) : 0, d->vcheck > 0 ? sz_dmap(H) : 0,
               V.dmap_off, V.dmap_bytes, H.dmap_off, H.dmap_bytes);
        shared((d->vcheck > 0 && !d->sclip_node) ? sz_scratch(V) : 0,
               (d->vcheck > 0 && !d->sclip_node) ? sz_scratch(H) : 0,
               V.cint_off, V.cint_bytes, H.cint_off, H.cint_bytes);
        shared((d->vcheck > 0 || d->aa) ? sz_scratch(V) : 0,
               (d->vcheck > 0 || d->aa) ? sz_scratch(H) : 0, V.vout_off,
               V.vout_bytes, H.vout_off, H.vout_bytes);
        shared(d->aa ? sz_scratch(V) : 0, d->aa ? sz_scratch(H) : 0,
               V.vout2_off, V.vout2_bytes, H.vout2_off, H.vout2_bytes);
        shared(static_cast<VkDeviceSize>(V.rows),
               static_cast<VkDeviceSize>(H.rows), V.rempty_off, V.rempty_bytes,
               H.rempty_off, H.rempty_bytes);
        shared(d->mclip_node ? sz_bits(V) : 0, d->mclip_node ? sz_bits(H) : 0,
               V.bits_off, V.bits_bytes, H.bits_off, H.bits_bytes);
        shared(0, (horiz_geom && d->mclip_node) ? sz_bits(H) : 0, V.pred_off,
               V.pred_bytes, H.pred_off, H.pred_bytes);
        shared(0, horiz_geom ? sz_rt(H) : 0, V.rt_off, V.rt_bytes, H.rt_off,
               H.rt_bytes);
        shared(0, (horiz_geom && d->vcheck > 0 && d->sclip_node) ? sz_io(H) : 0,
               V.rtS_off, V.rtS_bytes, H.rtS_off, H.rtS_bytes);
        const VkDeviceSize plane_io =
            static_cast<VkDeviceSize>(V.out_w) * V.out_h * elem;
        // Without a vcheck the row kernel's dst IS the interp value, so point
        // the assembler's vout/vout2 regions at it (bit-exact: the elements are
        // the same, only the name differs).
        if (aa_novcheck) {
            V.dst_off = V.vout_off;
            V.dst_bytes = V.vout_bytes;
            V.dst2_off = V.vout2_off;
            V.dst2_bytes = V.vout2_bytes;
            H.dst_off = H.vout_off;
            H.dst_bytes = H.vout_bytes;
            H.dst2_off = H.vout2_off;
            H.dst2_bytes = H.vout2_bytes;
        }
        shared(d->aa ? plane_io : 0, d->aa ? plane_io : 0, V.o0_off, V.o0_bytes,
               H.o0_off, H.o0_bytes);
        shared(d->aa ? plane_io : 0, d->aa ? plane_io : 0, V.v_off, V.v_bytes,
               H.v_off, H.v_bytes);
        (void)has_io;
    }
    d->scratch_bytes = std::max(total, VkDeviceSize(4));

    // Every region base is narrowed to an int32 push constant and the kernels
    // index with int, so bounding the total bounds every base+index pair.
    if (d->scratch_bytes > static_cast<VkDeviceSize>(INT32_MAX)) {
        return set_error("the per-frame scratch (" +
                         std::to_string(d->scratch_bytes >> 20) +
                         " MiB) exceeds the 2 GiB int32 "
                         "addressing limit; lower \"mdis\" or the frame size.");
    }
    // The scratch is one buffer allocated per frame; a device whose storage
    // range cannot bind it must fail here, not on every get_frame.
    if (auto e = vsfeel_frame_scratch_error(d->scratch_bytes, *d->gpu,
                                            "the per-frame scratch");
        !e.empty()) {
        return set_error(e);
    }

    if (d->trace) {
        VSVulkanCoreInfo info {};
        char verr[256] {};
        if (d->gpu->api->getVulkanCoreInfo(core, &info, verr, sizeof(verr)) ==
            0) {
            fprintf(stderr,
                    "[eedi3] vram allocated=%.0f budget=%.0f limit=%.0f MiB\n",
                    static_cast<double>(info.allocated) / (1024.0 * 1024.0),
                    static_cast<double>(info.budget) / (1024.0 * 1024.0),
                    static_cast<double>(info.limit) / (1024.0 * 1024.0));
        }
        for (int plane = 0; plane < numPlanes; ++plane) {
            if (!d->process[plane]) {
                continue;
            }
            const auto & c = d->planes[plane];
            fprintf(
                stderr,
                "[eedi3] plane %d w=%d rows=%d scratch=%.1f MiB pbt=%.1f MiB "
                "pad=%.1f MiB\n",
                plane, c.width, c.rows,
                static_cast<double>(d->scratch_bytes) / (1024.0 * 1024.0),
                static_cast<double>(c.pbt_bytes) / (1024.0 * 1024.0),
                static_cast<double>(c.pad_bytes) / (1024.0 * 1024.0));
        }
    }

    // Batch size. A submission's frames overlap only inside it (one compute
    // queue), so a bigger batch overlaps more until the knee. The knee is at
    // or beyond the clamp of eight on every geometry re-swept on this build,
    // 1080p and 2160p, both filters, u16 and f32 (B=8 beats B=2..6 by 6% at
    // 1080p f32, 15% over B=4 at 2160p, 46% over the planned B=2 at 2160p and
    // 12% for EEDI3AA at 2x2160p), so the plan is "as many frames as the cap
    // holds". The old byte targets (256 MiB, 768 for EEDI3AA) planned 2-6
    // frames at those same geometries; they encoded the 2026-10 knee and are
    // stale, which the notes keep as history.
    {
        // A twelfth of the VRAM limit: a conservative third of the core's own
        // in-flight budget, which caps the bytes submitted-but-unfinished work
        // retains at a quarter of that limit across all pools. The core exposes
        // neither that cap nor the pool's context ring (two to eight
        // recordings, sized from its worker count), so the plan keeps a margin
        // rather than spending the budget.
        constexpr int64_t kCapDivisor = 12;
        constexpr int kMaxBatch = 8;
        const VkDeviceSize budget = vsfeel_vram_limit(*d->gpu, core);
        VkDeviceSize cap = budget > 0 ? budget / kCapDivisor : ~VkDeviceSize(0);
        // The sweep knob is the cap, not the result: a workload that wants to
        // know what a smaller device would plan changes only this.
        const int scratch_mib = env_int("VSFEEL_EEDI3_SCRATCH_MB", 0);
        if (scratch_mib > 0) {
            cap = std::min(cap, VkDeviceSize(scratch_mib) << 20);
        }
        // One frame always runs: when the cap cannot host two, the batch is one
        // rather than the budget giving way.
        const VkDeviceSize per_frame =
            std::max<VkDeviceSize>(d->scratch_bytes, 1);
        int auto_batch = static_cast<int>(
            std::min<VkDeviceSize>(cap / per_frame, VkDeviceSize(kMaxBatch)));
        auto_batch = std::max(auto_batch, 1);
        d->batch_size =
            std::clamp(env_int("VSFEEL_EEDI3_BATCH", auto_batch), 1, kMaxBatch);
        if (d->trace) {
            fprintf(stderr,
                    "[eedi3] batch cap=%.1f MiB (%s) scratch=%.1f MiB "
                    "batch=%d\n",
                    static_cast<double>(cap) / (1024.0 * 1024.0),
                    scratch_mib > 0 ? "knob" : "vram/12",
                    static_cast<double>(d->scratch_bytes) / (1024.0 * 1024.0),
                    d->batch_size);
        }
    }

    // Pipelines, one set per distinct geometry.
    const bool mclip_on = d->mclip_node != nullptr;
    const bool sclip_on = d->vcheck > 0 && d->sclip_node != nullptr;
    // Mask kernel index: 0 = 8-bit, 1 = 16-bit integer, 2 = f32, 3 = f16. A
    // half mask is 16 bits like u16 but selects the half blob.
    const int fmt =
        d->mclip_half
            ? 3
            : ((d->mclip_bits == 16) ? 1 : (d->mclip_bits == 32 ? 2 : 0));
    const bool para_ok = d->vcheck > 0 && d->vcheck_para >= 1 &&
                         d->vcheck_para <= Eedi3Data::VCHECK_PARA_LEVELS &&
                         d->vcheck_para_code[d->vcheck_para - 1] != nullptr;

    auto get_pipes =
        [&](const Eedi3Data::WidthKey & key,
            Eedi3Pipelines & result) -> std::optional<std::string> {
        for (auto & [k, p] : d->width_pipes) {
            if (k == key) {
                result = p;
                return std::nullopt;
            }
        }
        Eedi3RowSpec spec { key.width,        d->nrad,          d->mdis,
                            mclip_on ? 1 : 0, sclip_on ? 1 : 0, d->vcheck,
                            SGSIZE,           lsz_vcheck,       d->hp ? 2 : 1,
                            key.sub_w,        key.sub_h };
        if (d->trace) {
            fprintf(stderr,
                    "[eedi3] spec w=%d nrad=%d mdis=%d mclip=%d sclip=%d "
                    "vcheck=%d lszr=%d lszv=%d horiz=%d hp=%d batch=%d "
                    "skip=%d%d%d%d%d\n",
                    spec.width, spec.nrad, spec.mdis, spec.has_mclip,
                    spec.has_sclip, spec.vcheck, spec.lsz_row, spec.lsz_vcheck,
                    key.horiz ? 1 : 0, spec.hpf, d->batch_size, d->skip_mask,
                    d->skip_pad, d->skip_row, d->skip_vcheck, d->skip_tail);
        }
        auto add =
            [&](const uint32_t * code, size_t size, const char * tag,
                uint32_t subgroup, VkPipeline * dst,
                GpuWorkgroup workgroup = {}) -> std::optional<std::string> {
            if (!code) {
                return std::nullopt;
            }
            auto r = gpu_create_pipeline(
                *d->gpu, code, size, d->pipeline_layout, row_entries.data(),
                &spec, static_cast<uint32_t>(row_entries.size()), sizeof(spec),
                tag, subgroup, workgroup);
            if (std::holds_alternative<std::string>(r)) {
                return std::get<std::string>(r);
            }
            *dst = std::get<VkPipeline>(r);
            return std::nullopt;
        };
        // The set is owned from the first create: an early error return then
        // leaves every handle already created to the destructor, which walks
        // width_pipes, instead of leaking the partial set.
        d->width_pipes.emplace_back(key, Eedi3Pipelines {});
        Eedi3Pipelines & p = d->width_pipes.back().second;
        // Row kernel LDS: tileF[BT_TILE] + rowXmin + the packed mask words
        // `bmaskSh[(WIDTH + 31) / 32]`, at this plane's width.
        const uint32_t row_shared =
            4 + BT_TILE + 4 * ((static_cast<uint32_t>(spec.width) + 31) / 32);
        if (auto e =
                add(d->row_code, d->row_size, "eedi3-row", row_subgroup_size,
                    &p.row,
                    GpuWorkgroup { .x = SGSIZE, .shared_bytes = row_shared })) {
            return e;
        }
        p.vcheck_para = para_ok;
        p.vcheck_lds =
            !p.vcheck_para && want_lds && d->have_lds && key.width <= MAXW_LDS;
        if (d->vcheck > 0) {
            const uint32_t * vc_code =
                p.vcheck_para
                    ? d->vcheck_para_code[d->vcheck_para - 1]
                    : (p.vcheck_lds ? d->vcheck_lds_code : d->vcheck_code);
            const size_t vc_size =
                p.vcheck_para
                    ? d->vcheck_para_size[d->vcheck_para - 1]
                    : (p.vcheck_lds ? d->vcheck_lds_size : d->vcheck_size);
            // tlineSh[2][MAXW] is the LDS variant's whole footprint.
            if (auto e = add(vc_code, vc_size, "eedi3-vcheck", 0, &p.vcheck,
                             GpuWorkgroup {
                                 .x = static_cast<uint32_t>(lsz_vcheck),
                                 .shared_bytes =
                                     p.vcheck_lds ? 2 * MAXW_LDS * 4u : 0u })) {
                return e;
            }
            if (mclip_on && !p.vcheck_lds && !p.vcheck_para) {
                if (auto e = add(d->vcopy_code, d->vcopy_size, "eedi3-vcopy", 0,
                                 &p.vcopy, GpuWorkgroup { .x = 256 })) {
                    return e;
                }
            }
        }
        if (auto e = add(d->pad_code, d->pad_size, "eedi3-pad", 0, &p.pad,
                         GpuWorkgroup { .x = 256 })) {
            return e;
        }
        if (d->hp) {
            if (auto e = add(d->hpfill_code, d->hpfill_size, "eedi3-hpfill", 0,
                             &p.hpfill, GpuWorkgroup { .x = 256 })) {
                return e;
            }
        }
        // Only the kernels this key's variant dispatches, gated on the key's
        // `horiz` (not d->horiz): EEDI3AA has horiz == false yet needs
        // xpose/compose for its transposed keys, and neither EEDI3AA nor
        // EEDI3H ever dispatches blit.
        if (!d->aa && !key.horiz) {
            if (auto e = add(d->blit_code, d->blit_size, "eedi3-blit", 0,
                             &p.blit, GpuWorkgroup { .x = 256 })) {
                return e;
            }
        }
        if (key.horiz) {
            if (auto e = add(
                    d->xpose_code, d->xpose_size, "eedi3-xpose", 0, &p.xpose,
                    GpuWorkgroup {
                        .x = 16, .y = 16, .shared_bytes = 16 * 17 * 4 })) {
                return e;
            }
            if (auto e = add(
                    d->compose_code, d->compose_size, "eedi3-compose", 0,
                    &p.compose,
                    GpuWorkgroup {
                        .x = 16, .y = 16, .shared_bytes = 2 * 16 * 17 * 4 })) {
                return e;
            }
        } else if (d->aa) {
            if (auto e =
                    add(d->assemble_code, d->assemble_size, "eedi3-assemblev",
                        0, &p.assemble, GpuWorkgroup { .x = 256 })) {
                return e;
            }
        }
        if (mclip_on) {
            // row_words[]: the row's predicate words and two on either side.
            const GpuWorkgroup dilate_group {
                .x = 64,
                .shared_bytes =
                    4 * ((static_cast<uint32_t>(spec.width) + 31) / 32 + 4)
            };
            if (key.horiz) {
                if (auto e =
                        add(d->maskpack_code[fmt], d->maskpack_size[fmt],
                            "eedi3-maskpack", 0, &p.maskpack,
                            GpuWorkgroup { .x = 32, .shared_bytes = 32 * 4 })) {
                    return e;
                }
                if (auto e =
                        add(d->maskdilate_tr_code[fmt],
                            d->maskdilate_tr_size[fmt], "eedi3-maskdilate-tr",
                            0, &p.maskdilate_tr, dilate_group)) {
                    return e;
                }
            } else if (auto e =
                           add(d->maskdilate_raw_code[fmt],
                               d->maskdilate_raw_size[fmt], "eedi3-maskdilate",
                               0, &p.maskdilate_raw, dilate_group)) {
                return e;
            }
        }
        result = p;
        return std::nullopt;
    };

    for (int plane = 0; plane < numPlanes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }
        const int sub_w = plane > 0 ? d->vi->format.subSamplingW : 0;
        const int sub_h = plane > 0 ? d->vi->format.subSamplingH : 0;
        auto & cfg = d->planes[plane];
        Eedi3Data::WidthKey key { cfg.width,      cfg.rows,       cfg.tpitch,
                                  cfg.pad_stride, cfg.pad_height, d->horiz,
                                  sub_w,          sub_h };
        if (auto e = get_pipes(key, cfg.pipes)) {
            return set_error(*e);
        }
        if (d->aa) {
            auto & a = d->aplanes[plane];
            Eedi3Data::WidthKey akey { a.width,      a.rows,       a.tpitch,
                                       a.pad_stride, a.pad_height, true,
                                       sub_w,        sub_h };
            if (auto e = get_pipes(akey, a.pipes)) {
                return set_error(*e);
            }
        }
    }

    std::vector<VSFilterDependency> deps;
    // What each dependency is actually asked for. A batch requests `last > n`
    // from all three, and AA additionally reads sclip at 2*j and 2*j+1, so its
    // sclip is general even when the batch is one frame. Only an unbatched,
    // non-AA instance reads nothing past its own frame.
    const bool batched = d->batch_size > 1;
    const bool general = (d->field > 1 && !d->aa) || batched;
    const bool sclip_general = general || d->aa;
    deps.push_back({ d->node, general ? rpGeneral : rpStrictSpatial });
    if (d->vcheck > 0 && d->sclip_node) {
        deps.push_back(
            { d->sclip_node, sclip_general ? rpGeneral : rpStrictSpatial });
    }
    if (d->mclip_node) {
        deps.push_back(
            { d->mclip_node, general ? rpGeneral : rpStrictSpatial });
    }

    Eedi3Data * data = d.release();
    // ffGPUOutput: the frames this filter returns live in VRAM and carry their
    // own producer pairs, so the core never downloads them for a consumer that
    // does not need host pixels.
    VSNode * result = vsapi->createVideoFilterEx2(
        filter_name, &out_video, aa ? Eedi3AaGetFrame : Eedi3GetFrame,
        Eedi3Free, fmParallel, ffGPUOutput, deps.data(),
        static_cast<int>(deps.size()), data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error(filter_name, -1, "filter creation failed",
                           data->gpu.get());
        Eedi3Free(data, core, vsapi);
        vsapi->mapSetError(
            out,
            (std::string(filter_name) + ": filter creation failed").c_str());
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

static void VS_CC Eedi3Create(const VSMap * in, VSMap * out, void * userData,
                              VSCore * core, const VSAPI * vsapi) {
    vsfeel_eedi3_create(in, out, userData, core, vsapi, false, false);
}

static void VS_CC Eedi3HCreate(const VSMap * in, VSMap * out, void * userData,
                               VSCore * core, const VSAPI * vsapi) {
    vsfeel_eedi3_create(in, out, userData, core, vsapi, true, false);
}

static void VS_CC Eedi3AaCreate(const VSMap * in, VSMap * out, void * userData,
                                VSCore * core, const VSAPI * vsapi) {
    vsfeel_eedi3_create(in, out, userData, core, vsapi, false, true);
}

void vsfeel_register_eedi3(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    // Under the R80 GPU API every input and the output are GPU resident: the
    // core inserts the upload for a CPU clip and a GPUDownload for a CPU
    // consumer, so the filter itself never moves a frame.
    const char * eedi3_args = "clip:vnode:gpu;"
                              "field:int;"
                              "dh:int:opt;"
                              "planes:int[]:opt;"
                              "alpha:float:opt;"
                              "beta:float:opt;"
                              "gamma:float:opt;"
                              "nrad:int:opt;"
                              "mdis:int:opt;"
                              "hp:int:opt;"
                              "vcheck:int:opt;"
                              "vthresh0:float:opt;"
                              "vthresh1:float:opt;"
                              "vthresh2:float:opt;"
                              "sclip:vnode:gpu:opt;"
                              "mclip:vnode:gpu:opt;";
    vspapi->registerFunction("EEDI3", eedi3_args, "clip:vnode:gpu;",
                             Eedi3Create, nullptr, plugin);
    vspapi->registerFunction("EEDI3H", eedi3_args, "clip:vnode:gpu;",
                             Eedi3HCreate, nullptr, plugin);
    vspapi->registerFunction("EEDI3AA", eedi3_args, "clip:vnode:gpu;",
                             Eedi3AaCreate, nullptr, plugin);
}
