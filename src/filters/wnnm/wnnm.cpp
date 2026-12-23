#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <bit>
#include <chrono>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

namespace {

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// WNNM needs f32 f32 input, like the reference (its sigma is in 0..1 units and
// the whole pipeline is float). The R80 API gives the kernel the source planes
// as device addresses: every temporal layer is a separate VkBuffer, and the
// temporal mode reaches 4*radius+1 of them, more than the 32 push descriptors
// a dispatch may bind, so the layers travel as a host-written address table.
//
// One workgroup owns one reference block of the step lattice (wnnm.comp).
// The per-frame scratch is the (num, den) accumulator, the group patch matrix,
// and (temporal) the per-group search-location list.

constexpr int kMaxRadius = 15;
constexpr int kMaxList = 64; // group_size cap (KMAXL in wnnm.comp)
// group_size above this keeps the fused solver: the split estimate's eigen step
// holds q = min(bs^2, group_size) <= 8 in registers.
constexpr int kSplitEstimateGroups = 8;
// ps_num sizes the fused matcher's list arrays (KMAXL in wnnm.comp), so it
// stops where they do; the reference allows 256.
constexpr int kMaxPsNum = 64;
// Search-radius cap: the window is clamped to the plane anyway, and this keeps
// 2*range+1 and the search rectangle well inside int.
constexpr int kMaxRange = 4096;
constexpr int kWorkgroup = 128;
// Fused group kernel threads where a subgroup is 32 lanes: one warp per
// reference block, the measured configuration. A 64-lane device runs 64 (see
// the width selection in create()); the split estimate has its own 128/256
// thread kernels.
constexpr int kGroupThreads = 32;
// Floats of split-estimate scratch per group: the Gram matrix (64), the
// per-pixel mean (M floats when residual strips it, otherwise the reserved
// 64) and the aggregation weight (1), rounded to 8. Must match MAT_WEIGHT in
// wnnm.comp.
static int split_stride(int m, bool residual) {
    const int mean = residual ? m : 64;
    return (64 + mean + 1 + 7) & ~7;
}

static int round_up_pow2(int v) {
    int p = 1;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

struct WnnmSpec {
    int32_t width;
    int32_t height;
    int32_t stride;
    int32_t bs;
    int32_t step;
    int32_t gs;
    int32_t bm_range;
    int32_t radius;
    int32_t ps_num;
    int32_t ps_range;
    int32_t gx;
    int32_t ng;
    int32_t residual;
    int32_t adaptive;
    int32_t locs_cap;
    int32_t addr_base;
    float sigma;
    int32_t acc_base;
    int32_t pmat_base;
    int32_t trace;
    int32_t tr_base;
    int32_t pmat_stride;
    int32_t locs_base;
    int32_t dist_base;
    int32_t match_base;
    int32_t ring;
    int32_t cache;
    int32_t est_base;
};

static constexpr std::array<VkSpecializationMapEntry, 28> spec_entries { {
    { 0, offsetof(WnnmSpec, width), sizeof(int32_t) },
    { 1, offsetof(WnnmSpec, height), sizeof(int32_t) },
    { 2, offsetof(WnnmSpec, stride), sizeof(int32_t) },
    { 3, offsetof(WnnmSpec, bs), sizeof(int32_t) },
    { 4, offsetof(WnnmSpec, step), sizeof(int32_t) },
    { 5, offsetof(WnnmSpec, gs), sizeof(int32_t) },
    { 6, offsetof(WnnmSpec, bm_range), sizeof(int32_t) },
    { 7, offsetof(WnnmSpec, radius), sizeof(int32_t) },
    { 8, offsetof(WnnmSpec, ps_num), sizeof(int32_t) },
    { 9, offsetof(WnnmSpec, ps_range), sizeof(int32_t) },
    { 10, offsetof(WnnmSpec, gx), sizeof(int32_t) },
    { 11, offsetof(WnnmSpec, ng), sizeof(int32_t) },
    { 12, offsetof(WnnmSpec, residual), sizeof(int32_t) },
    { 13, offsetof(WnnmSpec, adaptive), sizeof(int32_t) },
    { 14, offsetof(WnnmSpec, locs_cap), sizeof(int32_t) },
    { 15, offsetof(WnnmSpec, addr_base), sizeof(int32_t) },
    { 16, offsetof(WnnmSpec, sigma), sizeof(float) },
    { 17, offsetof(WnnmSpec, acc_base), sizeof(int32_t) },
    { 18, offsetof(WnnmSpec, pmat_base), sizeof(int32_t) },
    { 19, offsetof(WnnmSpec, trace), sizeof(int32_t) },
    { 20, offsetof(WnnmSpec, tr_base), sizeof(int32_t) },
    { 21, offsetof(WnnmSpec, pmat_stride), sizeof(int32_t) },
    { 22, offsetof(WnnmSpec, locs_base), sizeof(int32_t) },
    { 23, offsetof(WnnmSpec, dist_base), sizeof(int32_t) },
    { 24, offsetof(WnnmSpec, match_base), sizeof(int32_t) },
    { 25, offsetof(WnnmSpec, ring), sizeof(int32_t) },
    { 26, offsetof(WnnmSpec, cache), sizeof(int32_t) },
    { 27, offsetof(WnnmSpec, est_base), sizeof(int32_t) },
} };

struct WnnmPlane {
    struct TilePass {
        int32_t ox {};
        int32_t oy {};
        int32_t cols {};
        int32_t rows {};
        int32_t gx_base {};
        int32_t gy_base {};
        uint32_t grid_x {};
        uint32_t grid_y {};
    };

    bool process {};
    int width {};
    int height {};
    int stride {};
    int64_t npix {};
    int gx {};
    int gy {};
    int ng {};
    // Per-plane temporal window, like sigma: `folds` centre frames and `wl`
    // address-table entries (4*radius+1). A plane's kernels only ever see its
    // own window, so a smaller radius simply means a shorter table.
    int radius {};
    int folds { 1 };
    int wl { 1 };
    int addr_base {};
    float sigma {}; // split by 255, as the reference's sigma / 255.0f

    VkPipeline group_pipe {};
    // The per-centre matcher, when the match phase is its own kernel and the
    // estimate is not the split one: a group too wide for Gram/Solve/Apply keeps
    // the fused estimate but reads the selection a cached matcher published.
    VkPipeline match_pipe {};
    VkPipeline gram_pipe {};
    VkPipeline solve_pipe {};
    VkPipeline apply_pipe {};
    VkPipeline finish_pipe {};
    VkPipeline dist_pipe {};
    VkPipeline select_pipe {};
    VkPipeline spatial_pipe {};
    VkPipeline tile_pipe {};

    int64_t acc_base {};
    int64_t pmat_base {};
    int64_t locs_base {};
    int64_t trace_base {};
    int64_t dist_base {};
    int64_t match_base {};
    int64_t est_base {};
    int64_t acc_elems {};
    int64_t pmat_elems {};
    int64_t locs_elems {};
    int64_t dist_elems {};
    int64_t match_elems {};
    // The match records live in the persistent per-centre ring (temporal split
    // path with the cache on) or in the frame's own match buffer.
    bool match_ring {};
    // Spatial split matcher runs as one fused subgroup kernel instead of the
    // distance buffer plus selection dispatch.
    bool spatial_fused {};
    // Overlapping spatial split matcher shares 4x4 tile distances across the
    // references that contain them (8x8 blocks at step 4).
    bool spatial_tiled {};
    // The temporal match kernel packs four references (four 32-lane cohorts)
    // per workgroup instead of one per workgroup.
    bool match_coh {};

    uint32_t grid_x {};
    uint32_t grid_y {};
    std::array<TilePass, 4> tile_passes {};
    int tile_pass_count {};
    uint32_t finish_x {};
    uint32_t finish_y {};
};

// VSFEEL_WNNM_GPUTRACE=<frame>: one-shot per-kernel GPU timings on that frame.
// Only created when the compute queue family can timestamp at all (writing one
// where timestampValidBits is 0 can hang the engine).
struct WnnmGpuProbe {
    VkQueryPool query {};
    GpuBuffer buf;
    uint64_t * map {};
    std::atomic<int> armed { 0 };
};

// The probe slots: a start stamp and one per recorded phase (the matcher, the
// wide group's record estimate, Gram, solve, apply, finish).
constexpr int kProbeSlots = 7;

struct GPUWNNM {
    VSNode * node {};
    VSNode * ref_node {};
    const VSVideoInfo * vi {};

    int bs { 8 }, step { 8 }, gs { 8 }, bm_range { 7 };
    // Per-plane temporal radius (like sigma): the frame requests the widest
    // plane's window, and `max_folds` is the most any plane has.
    int max_radius {};
    int max_folds { 1 };
    int ps_num { 2 }, ps_range { 4 }, q {};
    int planes {};
    std::array<WnnmPlane, 3> plane;

    int64_t acc_bytes {}, pmat_bytes {}, locs_bytes {};
    int64_t dist_bytes {}, match_bytes {};
    int addr_elems {}; // address-table entries over all planes
    // Per-centre match cache: at radius > 0 one centre's search feeds 2r+1
    // output frames, so its selection and record are computed once and held in
    // a ring of RING slots keyed by centre frame. Off (one set of per-frame
    // slots per fold) when the ring would not fit the scratch budget.
    int ring { 1 };
    GpuBuffer ring_buf;
    int64_t ring_bytes {};
    // Per-centre estimate cache: the solved 8x8 M and its aggregation weight,
    // keyed by the same ring slot as the match record. Only the split,
    // non-residual, cached path uses it.
    GpuBuffer est_ring;
    int64_t est_bytes {};
    std::mutex cache_lock;
    // Capacity each optional cache was planned against, released with the
    // instance.
    CacheClaim cache_claim {};
    CacheClaim est_claim {};
    CacheClaim src_claim {};
    // Per plane: the centre frame each ring slot holds, or INT_MIN.
    std::array<std::vector<int>, 3> ring_tag;
    int dist_stride_max {};
    // Native 16-bit transport: a 2-byte clip's planes are widened into a
    // persistent f32 ring by the copy kernel and every kernel reads the ring
    // instead of the frame planes. `io` is 0 for f32, 1 for f16 and 2 for u16.
    // The ring is keyed by frame number (its depth is set in create); the
    // queue's execution order makes a slot reusable as soon as this frame's
    // copies are recorded after the previous frame's reads.
    int io {};
    int elem_bytes { 4 };
    GpuBuffer src_ring;
    int64_t src_ring_bytes {};
    int src_slots {};
    int src_sets {};
    VkDeviceSize src_off[2][3] {}; // element offset of (set, plane) slot 0
    uint32_t src_grid_x[3] {}, src_grid_y[3] {};
    std::vector<int> src_tag; // [set][plane][slot] -> frame, or INT_MIN
    VkPipeline copy_pipe {};
    // Group/matcher workgroup width, from the device's subgroup size: 32 or 64.
    // The selection tile is one candidate per lane, so TFULL follows it.
    uint32_t group_wg { 32 };

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    VSGPUExecPool * pool {};

    std::atomic<uint64_t> ht_acquire_ns {}, ht_record_ns {}, ht_submit_ns {},
        ht_n {};
    // VSFEEL_WNNM_DUMP=<frame>: dump {n, kept, weight, centre} per group.
    int dump_frame { -1 };
    int64_t trace_elems {};
    int gpu_trace_frame { 100 };
    WnnmGpuProbe probe;

    // Every flag is packed here, after the pointers and atomics, so the struct
    // does not pay a padding run before each one.
    bool residual {}, adaptive {};
    bool est_cache {};
    // The match phase is its own kernel: the fused group kernel's matcher half
    // (MATCH_ONLY) for a temporal plane, or distance + selection for a spatial
    // one. A group too wide for the split estimate keeps the fused solver and
    // takes the MATCH_ONLY kernel alone.
    bool split_match {};
    // The split Gram/Solve/Apply estimate replaces the fused group kernel
    // (group_size <= 8 and the subgroup shuffle it needs are available).
    bool split_est {};
    // Per-centre match cache enabled (the ring fit the scratch budget).
    bool cache {};
    bool skip_group {}; // ablation: record the match phase without the estimate
    bool skip_match {}; // ablation: the estimate without the match phase
    bool skip_gram {};  // ablation: the estimate without its Gram dispatch
    bool skip_solve {}; // ablation: the estimate without its eigen dispatch
    bool skip_apply {}; // ablation: the estimate without its scatter
    bool host_timing {};
    // Frame-path debug prints, read once at creation (a getenv per frame is
    // not acceptable on a hot path); mirrors host_timing.
    bool debug {};
    // Read the window's planes from private device-local copies (see
    // gpu_stage_plane); off with VSFEEL_WNNM_STAGE=0.
    bool stage { true };
    // The f32 window's planes land in a persistent slot ring, re-copied only
    // for frames not already resident; VSFEEL_WNNM_STAGECACHE=0 forces the
    // per-frame staging this replaces.
    bool stage_ring {};
    bool gpu_trace {}; // VSFEEL_WNNM_GPUTRACE=<frame>

    ~GPUWNNM() {
        if (host_timing && ht_n.load()) {
            const double n = static_cast<double>(ht_n.load());
            fprintf(stderr,
                    "[wnnm-timing] frames=%.0f per-frame us: acquire=%7.1f "
                    "record=%7.1f submit=%7.1f\n",
                    n, ht_acquire_ns.load() / 1000.0 / n,
                    ht_record_ns.load() / 1000.0 / n,
                    ht_submit_ns.load() / 1000.0 / n);
        }
        if (!gpu) {
            return;
        }
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
            pool = nullptr;
        }
        VkDevice dev = gpu->device;
        gpu_destroy_buffer(*gpu, ring_buf);
        gpu_destroy_buffer(*gpu, est_ring);
        gpu_destroy_buffer(*gpu, src_ring);
        std::vector<VkPipeline> pipes { copy_pipe };
        pipes.reserve(1 + plane.size() * 10);
        for (const auto & p : plane) {
            pipes.push_back(p.group_pipe);
            pipes.push_back(p.match_pipe);
            pipes.push_back(p.gram_pipe);
            pipes.push_back(p.solve_pipe);
            pipes.push_back(p.apply_pipe);
            pipes.push_back(p.finish_pipe);
            pipes.push_back(p.dist_pipe);
            pipes.push_back(p.select_pipe);
            pipes.push_back(p.spatial_pipe);
            pipes.push_back(p.tile_pipe);
        }
        vsfeel_destroy_pipelines(*gpu, pipes);
        if (probe.query) {
            gpu->vk->vkDestroyQueryPool(dev, probe.query, nullptr);
        }
        gpu_destroy_buffer(*gpu, probe.buf);
        if (pipeline_layout) {
            gpu->vk->vkDestroyPipelineLayout(dev, pipeline_layout, nullptr);
        }
        if (set_layout) {
            gpu->vk->vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
        }
    }
};

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

// Finish aggregation tile, matching FIN_TILE_W/H in wnnm.comp: 16x8 pixels
// per workgroup, 128 threads. The finish variant is compiled per block-size
// class (-DBSMAX) so the common 8x8 block does not pay a 64x64 block's shared
// window; the class is picked from block_size here and in the shader variant.
constexpr int kFinishTileW = 16;
constexpr int kFinishTileH = 8;
static_assert(kFinishTileW * kFinishTileH == kWorkgroup);

static int finish_bsmax(int bs) {
    return bs <= 8 ? 8 : bs <= 16 ? 16 : bs <= 32 ? 32 : 64;
}

static uint32_t finish_shared_bytes(int bsmax) {
    const uint32_t span_w = uint32_t(kFinishTileW + bsmax - 1);
    const uint32_t span_h = uint32_t(kFinishTileH + bsmax - 1);
    return (span_w * span_h + uint32_t(kFinishTileW) * span_h) *
           uint32_t(sizeof(float));
}

// Which pipeline a plane's per-group dispatch uses: the fused kernel (matching
// inline), the same kernel reading the selection a cached matcher published
// (NOMATCH), or the matcher half alone (MATCH_ONLY).
enum class GroupKind { fused, record, match_only };

struct Blob {
    const uint32_t * code;
    size_t size;
};

struct WnnmAux {
    Blob finish {};
    Blob dist {};
    Blob select {};
    Blob spatial {};
    Blob copy {};
};

static Blob pick_finish(int io, int bsmax) {
    const int c = bsmax <= 8 ? 0 : bsmax <= 16 ? 1 : bsmax <= 32 ? 2 : 3;
    static constexpr Blob f32[4] {
        { wnnm_finish8_spv, sizeof(wnnm_finish8_spv) },
        { wnnm_finish16_spv, sizeof(wnnm_finish16_spv) },
        { wnnm_finish32_spv, sizeof(wnnm_finish32_spv) },
        { wnnm_finish64_spv, sizeof(wnnm_finish64_spv) },
    };
    static constexpr Blob u16[4] {
        { wnnm_finish8_u16_spv, sizeof(wnnm_finish8_u16_spv) },
        { wnnm_finish16_u16_spv, sizeof(wnnm_finish16_u16_spv) },
        { wnnm_finish32_u16_spv, sizeof(wnnm_finish32_u16_spv) },
        { wnnm_finish64_u16_spv, sizeof(wnnm_finish64_u16_spv) },
    };
    static constexpr Blob f16[4] {
        { wnnm_finish8_f16_spv, sizeof(wnnm_finish8_f16_spv) },
        { wnnm_finish16_f16_spv, sizeof(wnnm_finish16_f16_spv) },
        { wnnm_finish32_f16_spv, sizeof(wnnm_finish32_f16_spv) },
        { wnnm_finish64_f16_spv, sizeof(wnnm_finish64_f16_spv) },
    };
    return io == 2 ? u16[c] : io == 1 ? f16[c] : f32[c];
}

// The group kernel: `fused` matches inline, `record` reads what a cached
// matcher published, `match_only` is that matcher (whose module needs no eigen
// workspace, so one q8 pair serves every group size).
static Blob pick_group(int qmax, bool hw_atomics, GroupKind kind, bool wg64) {
    if (kind == GroupKind::match_only) {
        return wg64 ? Blob { wnnm_group_q8_mo64_spv,
                             sizeof(wnnm_group_q8_mo64_spv) }
                    : Blob { wnnm_group_q8_mo_spv,
                             sizeof(wnnm_group_q8_mo_spv) };
    }
    // Index a table ordered fused/record, hardware/CAS atomics, 32/64 threads.
    const size_t i = size_t(kind == GroupKind::record ? 4 : 0) +
                     size_t(hw_atomics ? 0 : 2) + size_t(wg64 ? 1 : 0);
    if (qmax <= 8) {
        static constexpr Blob t[8] {
            { wnnm_group_q8_wg32_spv, sizeof(wnnm_group_q8_wg32_spv) },
            { wnnm_group_q8_wg64_spv, sizeof(wnnm_group_q8_wg64_spv) },
            { wnnm_group_q8_wg32_cas_spv, sizeof(wnnm_group_q8_wg32_cas_spv) },
            { wnnm_group_q8_wg64_cas_spv, sizeof(wnnm_group_q8_wg64_cas_spv) },
            { wnnm_group_q8_wg32_nm_spv, sizeof(wnnm_group_q8_wg32_nm_spv) },
            { wnnm_group_q8_wg64_nm_spv, sizeof(wnnm_group_q8_wg64_nm_spv) },
            { wnnm_group_q8_wg32_nm_cas_spv,
              sizeof(wnnm_group_q8_wg32_nm_cas_spv) },
            { wnnm_group_q8_wg64_nm_cas_spv,
              sizeof(wnnm_group_q8_wg64_nm_cas_spv) },
        };
        return t[i];
    }
    if (qmax <= 16) {
        static constexpr Blob t[8] {
            { wnnm_group_q16_wg32_spv, sizeof(wnnm_group_q16_wg32_spv) },
            { wnnm_group_q16_wg64_spv, sizeof(wnnm_group_q16_wg64_spv) },
            { wnnm_group_q16_wg32_cas_spv,
              sizeof(wnnm_group_q16_wg32_cas_spv) },
            { wnnm_group_q16_wg64_cas_spv,
              sizeof(wnnm_group_q16_wg64_cas_spv) },
            { wnnm_group_q16_wg32_nm_spv, sizeof(wnnm_group_q16_wg32_nm_spv) },
            { wnnm_group_q16_wg64_nm_spv, sizeof(wnnm_group_q16_wg64_nm_spv) },
            { wnnm_group_q16_wg32_nm_cas_spv,
              sizeof(wnnm_group_q16_wg32_nm_cas_spv) },
            { wnnm_group_q16_wg64_nm_cas_spv,
              sizeof(wnnm_group_q16_wg64_nm_cas_spv) },
        };
        return t[i];
    }
    static constexpr Blob t[8] {
        { wnnm_group_q32_wg32_spv, sizeof(wnnm_group_q32_wg32_spv) },
        { wnnm_group_q32_wg64_spv, sizeof(wnnm_group_q32_wg64_spv) },
        { wnnm_group_q32_wg32_cas_spv, sizeof(wnnm_group_q32_wg32_cas_spv) },
        { wnnm_group_q32_wg64_cas_spv, sizeof(wnnm_group_q32_wg64_cas_spv) },
        { wnnm_group_q32_wg32_nm_spv, sizeof(wnnm_group_q32_wg32_nm_spv) },
        { wnnm_group_q32_wg64_nm_spv, sizeof(wnnm_group_q32_wg64_nm_spv) },
        { wnnm_group_q32_wg32_nm_cas_spv,
          sizeof(wnnm_group_q32_wg32_nm_cas_spv) },
        { wnnm_group_q32_wg64_nm_cas_spv,
          sizeof(wnnm_group_q32_wg64_nm_cas_spv) },
    };
    return t[i];
}

static WnnmAux pick_aux(int io, int bs) {
    WnnmAux v;
    v.finish = pick_finish(io, finish_bsmax(bs));
    v.dist = { wnnm_dist_spv, sizeof(wnnm_dist_spv) };
    v.select = { wnnm_select_spv, sizeof(wnnm_select_spv) };
    v.spatial = { wnnm_spatial_spv, sizeof(wnnm_spatial_spv) };
    // The finish store and the conversion copy are the only depth-specific
    // kernels: everything between them runs on f32.
    if (io == 2) {
        v.copy = { wnnm_copy_u16_spv, sizeof(wnnm_copy_u16_spv) };
    } else if (io == 1) {
        v.copy = { wnnm_copy_f16_spv, sizeof(wnnm_copy_f16_spv) };
    }
    return v;
}

#define WNNM_TILE_BLOB(g, r, s)                                                \
    { wnnm_tile_g##g##_r##r##_s##s##_spv,                                      \
      sizeof(wnnm_tile_g##g##_r##r##_s##s##_spv) }

static Blob pick_tile(int g, int r, int s) {
    if (g == 2) {
        if (r == 2 && s == 1) {
            return WNNM_TILE_BLOB(2, 2, 1);
        }
        if (r == 3 && s == 1) {
            return WNNM_TILE_BLOB(2, 3, 1);
        }
        if (r == 4 && s == 1) {
            return WNNM_TILE_BLOB(2, 4, 1);
        }
        if (r == 4 && s == 2) {
            return WNNM_TILE_BLOB(2, 4, 2);
        }
    } else if (g == 3) {
        if (r == 2 && s == 1) {
            return WNNM_TILE_BLOB(3, 2, 1);
        }
        if (r == 3 && s == 1) {
            return WNNM_TILE_BLOB(3, 3, 1);
        }
        if (r == 4 && s == 1) {
            return WNNM_TILE_BLOB(3, 4, 1);
        }
        if (r == 4 && s == 2) {
            return WNNM_TILE_BLOB(3, 4, 2);
        }
    } else if (g == 4) {
        if (r == 2 && s == 1) {
            return WNNM_TILE_BLOB(4, 2, 1);
        }
        if (r == 3 && s == 1) {
            return WNNM_TILE_BLOB(4, 3, 1);
        }
        if (r == 4 && s == 1) {
            return WNNM_TILE_BLOB(4, 4, 1);
        }
        if (r == 4 && s == 2) {
            return WNNM_TILE_BLOB(4, 4, 2);
        }
    }
    return { nullptr, 0 };
}

// Push constants every WNNM kernel shares: the temporal fold for the matcher
// and the estimate, and the native output-code mapping for the finish.
struct WnnmPush {
    int32_t pn;
    int32_t frames;
    int32_t fold;
    float out_scale;
    float out_bias;
    // Bits of the folds whose M/weight are already in the estimate ring; Gram
    // and Solve skip them and Apply reads the cached M.
    uint32_t cached;
    int32_t tile_ox;
    int32_t tile_oy;
    int32_t tile_cols;
    int32_t tile_rows;
    int32_t tile_gx_base;
    int32_t tile_gy_base;
};

// One plane conversion the frame needs in its source ring: the native plane's
// buffer, the ring slot, and the frame the slot will hold.
struct WnnmCopy {
    VkBuffer src {};
    VkDeviceSize dst_off {}; // element offset into the ring
    uint32_t count {};
    uint32_t grid_x {};
    uint32_t grid_y {};
    float scale {};
    float bias {};
    int set {};
    int plane {};
    int slot {};
    int frame {};
};

// A native code to f32 and back. The copy kernel widens with
// `f = (code - offset) * gain`, which the finish kernel inverts as
// `code = f / gain + offset`. Full range spans the whole code range; the
// limited range is 219/224 of it, with luma's 4096 and chroma's 32768 offsets.
// RGB is always full range. These are the numbers VapourSynth's `depth` uses,
// so a native u16 clip and a float conversion of it carry the same values.
struct WnnmRange {
    float gain;
    float offset;
};

static WnnmRange wnnm_range(const VSVideoFormat & format, int plane,
                            bool full) {
    if (format.colorFamily == cfRGB) {
        return { 1.0f / 65535.0f, 0.0f };
    }
    const bool chroma = format.colorFamily == cfYUV && plane > 0;
    if (chroma) {
        return { full ? 1.0f / 65535.0f : 1.0f / 57344.0f, 32768.0f };
    }
    return { full ? 1.0f / 65535.0f : 1.0f / 56064.0f, full ? 0.0f : 4096.0f };
}

// The frame's _Range property: a missing one is limited on GRAY/YUV (zimg's
// default), and RGB is always full.
static bool wnnm_full_range(const VSFrame * frame, const VSVideoFormat & format,
                            const VSAPI * vsapi) {
    if (format.colorFamily == cfRGB) {
        return true;
    }
    int error = 0;
    const VSMap * props = vsapi->getFramePropertiesRO(frame);
    const int64_t range = vsapi->mapGetInt(props, "_Range", 0, &error);
    return error ? false : range != 0;
}

// Static LDS of the group kernel. The fused variant carries the qmax eigen
// workspace and KMAXL-wide matcher lists; the split temporal matcher
// (MATCH_ONLY) returns before the estimate, so the compiler drops the eigen
// arrays and the top lists shrink to GS; the record-reading estimate (NOMATCH)
// drops the matcher's tile, lists and staged block instead. All three keep the
// top lists, and the two that match include the packed centre block (BS*BS
// floats). Checked against the built modules at bs=8: q8/q16/q32 static
// 3336/5736/15144 plus BS²*4 (256), q8 MATCH_ONLY 1780 plus 256, and the
// record-reading q8/q16/q32 952/3352/12760.
// tools/shader_limits.py cannot attribute these variants (their code pointer
// comes from the runtime variant table), so that table reports them unchecked.
static constexpr uint32_t group_shared_bytes(int qmax, int bs, int gs,
                                             bool match_only, uint32_t tf,
                                             bool record = false) {
    const uint32_t q2 = uint32_t(qmax) * uint32_t(qmax);
    // top_{e,xy,t}[TOPCAP], top_n. A record-reading arm has no distances to
    // report, so its error list is unused and the compiler drops it.
    const uint32_t topcap = (match_only || record) ? uint32_t(gs) : 64u;
    const uint32_t lists = record ? 2u : 3u;
    uint32_t bytes = topcap * lists * 4u + 4u;
    if (!record) {
        // cand[TFULL], tile_{e,xy}[TFULL], merg_{e,xy}[SELCAP], tile_n.
        bytes += tf * 4u + 2u * tf * 4u + 2u * 32u * 4u + 4u;
        // fr_{e,xy}[KMAXL], fr_n, loc_n, ctr_xy[KMAXL], ctr_n, seed_order.
        bytes += 2u * 64u * 4u + 2u * 4u + 64u * 4u + 4u + 64u * 4u;
    }
    if (!match_only) {
        // weight, kept, gm/vt/mm[QMAX^2], shr/eig[QMAX], jcs[QMAX+2], jflag.
        bytes += 8u + 3u * q2 * 4u + 2u * uint32_t(qmax) * 4u +
                 (uint32_t(qmax) + 2u) * 4u + 4u;
    }
    // refblk[BS*BS]: only the arms that compare against the centre block.
    return record ? bytes : bytes + uint32_t(bs) * uint32_t(bs) * 4u;
}

// The built modules' numbers, for the formula above to stay honest.
static_assert(group_shared_bytes(8, 8, 8, false, 32) == 3592);
static_assert(group_shared_bytes(8, 8, 8, true, 32) == 2036);
static_assert(group_shared_bytes(16, 8, 8, false, 32) == 5992);
static_assert(group_shared_bytes(32, 8, 8, false, 32) == 15400);
// One candidate per lane at 64 threads: cand and the tile arrays grow by 32.
static_assert(group_shared_bytes(8, 8, 8, false, 64) == 3592 + 3 * 32 * 4);
static_assert(group_shared_bytes(8, 8, 8, true, 64) == 2036 + 3 * 32 * 4);
static_assert(group_shared_bytes(32, 8, 8, false, 64) == 15400 + 3 * 32 * 4);
static_assert(group_shared_bytes(8, 8, 8, false, 32, true) == 952);
static_assert(group_shared_bytes(16, 8, 8, false, 32, true) == 3352);
static_assert(group_shared_bytes(32, 8, 8, false, 32, true) == 12760);

// The fused spatial matcher's staged window, matching WIN_W/WIN_H in wnnm.comp.
static void spatial_window(int bs, int bm, int width, int height, int & ww,
                           int & wh) {
    const int temp_c = width - bs;
    const int temp_r = height - bs;
    ww = std::min(2 * bm + bs, temp_c + bs);
    wh = std::min(2 * bm + 1, temp_r + 1) + bs - 1;
}

// The tiled matcher needs a tile side G that divides both the block and the
// step, a block of R tiles per side (2..4) and a step of S tiles per side.
static bool tile_shape(int bs, int step, int & g, int & r, int & s,
                       int & refs) {
    for (int d = 4; d >= 2; --d) {
        if (bs % d != 0 || step % d != 0) {
            continue;
        }
        const int rr = bs / d;
        const int ss = step / d;
        if (rr < 2 || rr > 4 || ss < 1 || rr < 2 * ss) {
            continue;
        }
        g = d;
        r = rr;
        s = ss;
        refs = (16 - r) / s + 1;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static VkDeviceAddress plane_address(const GPUDevice & gpu, VkBuffer buffer) {
    VkBufferDeviceAddressInfo info {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return gpu.vk->vkGetBufferDeviceAddress(gpu.device, &info);
}

// A whole-queue barrier: the cache ring and the 16-bit source ring are both
// written by earlier frames, so this frame's copies and dispatches start behind
// everything already submitted on the compute queue (the same cross-submission
// handoff the BM3D ring relies on).
static void record_queue_barrier(const GPUDevice & gpu, VkCommandBuffer cmd) {
    gpu_queue_barrier(gpu, cmd);
}

// Zero the accumulator regions and make the writes visible to the dispatches.
static void record_acc_clear(const GPUDevice & gpu, VkCommandBuffer cmd,
                             VkBuffer acc, VkDeviceSize bytes) {
    if (bytes == 0) {
        return;
    }
    gpu.vk->vkCmdFillBuffer(cmd, acc, 0, bytes, 0);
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
    gpu.vk->vkCmdPipelineBarrier2(cmd, &dep);
}

static const VSFrame * wnnm_frame(GPUWNNM * d, int n, VSFrameContext * frameCtx,
                                  VSCore * core, const VSAPI * vsapi) {

    const int layers = d->max_radius == 0 ? 1 : 4 * d->max_radius + 1;
    const int first = d->max_radius == 0 ? n : n - 2 * d->max_radius;
    const int nf = d->vi->numFrames;

    std::vector<const VSFrame *> frames(layers);
    std::vector<const VSFrame *> rframes(layers);
    for (int l = 0; l < layers; ++l) {
        const int f = std::clamp(first + l, 0, nf - 1);
        frames[l] = vsfeel_get_frame(
            vsapi, f, d->node, frameCtx, "WNNM",
            "a temporal source frame could not be fetched", d->gpu.get());
        if (!frames[l]) {
            for (int u = 0; u <= l; ++u) {
                vsapi->freeFrame(frames[u]);
                if (d->ref_node && u < l) {
                    vsapi->freeFrame(rframes[u]);
                }
            }
            return nullptr;
        }
        if (d->ref_node) {
            rframes[l] = vsfeel_get_frame(
                vsapi, f, d->ref_node, frameCtx, "WNNM",
                "a temporal reference frame could not be fetched",
                d->gpu.get());
            if (!rframes[l]) {
                for (int u = 0; u <= l; ++u) {
                    vsapi->freeFrame(frames[u]);
                    vsapi->freeFrame(rframes[u]);
                }
                return nullptr;
            }
        } else {
            rframes[l] = frames[l];
        }
    }
    const VSFrame * center = frames[layers / 2];

    auto cleanup = [&] {
        for (int l = 0; l < layers; ++l) {
            vsapi->freeFrame(frames[l]);
            if (d->ref_node) {
                vsapi->freeFrame(rframes[l]);
            }
        }
    };

    const int pl[3] = { 0, 1, 2 };
    const VSFrame * fr[3] = { d->plane[0].process ? nullptr : center,
                              d->plane[1].process ? nullptr : center,
                              d->plane[2].process ? nullptr : center };
    bool all = true;
    for (int p = 0; p < d->planes; ++p) {
        all = all && d->plane[p].process;
    }
    VSFrame * dst =
        all ? d->gpu->api->newGPUVideoFrame(&d->vi->format, d->vi->width,
                                            d->vi->height, center, core)
            : vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height,
                                    fr, pl, center, core);
    if (!dst) {
        vsfeel_trace_error("WNNM", n, "failed to allocate the output frame",
                           d->gpu.get());
        vsapi->setFilterError("WNNM: failed to allocate the output frame",
                              frameCtx);
        cleanup();
        return nullptr;
    }

    const auto t0 = d->host_timing ? std::chrono::steady_clock::now()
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
        vsfeel_trace_error("WNNM", n, message, d->gpu.get());
        vsapi->setFilterError(("WNNM: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        cleanup();
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    const auto t1 = d->host_timing ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point {};

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    const bool gputrace = d->gpu_trace && n == d->gpu_trace_frame &&
                          d->probe.armed.exchange(1) == 0;
    int probe_slot = 0;
    auto probe_ts = [&] {
        if (gputrace) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->probe.query,
                probe_slot++);
        }
    };
    if (gputrace) {
        d->gpu->vk->vkCmdResetQueryPool(cmd, d->probe.query, 0, kProbeSlots);
        d->gpu->vk->vkCmdWriteTimestamp2(cmd,
                                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                                         d->probe.query, probe_slot++);
    }

    GpuBuffer acc_buf {}, pmat_buf {}, locs_buf {}, addr_buf {}, tr_buf {},
        dist_buf {}, match_buf {};
    // The cache's ring and the 16-bit source ring are written by earlier
    // submissions and read here, so every frame on either path starts behind
    // everything already queued (the BM3D ring uses the same handoff). Holding
    // the lock from here to the submit is what makes record order the
    // submission order the ring needs; without it a later frame can enqueue
    // its copy before the frame whose slot it overwrites.
    std::unique_lock<std::mutex> submit_guard(d->cache_lock, std::defer_lock);
    if (d->cache || d->stage_ring || d->elem_bytes == 2) {
        submit_guard.lock();
    }
    // The f32 source ring is a pure copy cache: under pressure, hand its buffer
    // to this recording (the pool destroys it once the submission completes)
    // and let the per-frame staging path take over. Holding the lock across
    // record-to-submit orders this after every submission that still reads it.
    if (d->stage_ring && vsfeel_cache_poll(d->src_claim, *d->gpu, core) <
                             VkDeviceSize(d->src_ring_bytes)) {
        if (d->src_ring.handle) {
            d->gpu->api->gpuExecUsesBuffer(ctx, d->src_ring.handle);
            d->src_ring = {};
        }
        d->stage_ring = false;
        d->src_slots = 0;
        d->src_ring_bytes = 0;
        vsfeel_cache_resize(d->src_claim, 0);
        if (d->debug) {
            fprintf(stderr,
                    "[wnnm] source slot ring retired under memory pressure\n");
        }
    }
    const bool f32_ring = d->stage_ring;
    const bool src_ring_active = d->elem_bytes == 2 || f32_ring;
    // Folds this frame has to search, per plane: a cached centre is one an
    // earlier frame already computed, and a seek throws the whole ring away.
    // The tags are per plane because each plane keeps its own record, and a
    // plane with a smaller radius looks up only its own centres.
    std::array<std::vector<int>, 3> todo;
    std::array<uint32_t, 3> cached_mask {};
    if (d->cache) {
        for (int p = 0; p < 3; ++p) {
            const WnnmPlane & dpl = d->plane[p];
            if (!dpl.process || dpl.radius == 0) {
                continue;
            }
            for (int i = 0; i < dpl.folds; ++i) {
                const int cm = std::clamp(n - dpl.radius + i, 0, nf - 1);
                if (d->ring_tag[p][cm & (d->ring - 1)] == cm) {
                    // Its record and solved M are published together.
                    if (d->est_cache) {
                        cached_mask[p] |= 1u << i;
                    }
                    continue;
                }
                bool dup = false;
                for (int t : todo[p]) {
                    dup =
                        dup || std::clamp(n - dpl.radius + t, 0, nf - 1) == cm;
                }
                if (!dup) {
                    todo[p].push_back(i);
                }
            }
            if (d->debug) {
                fprintf(
                    stderr, "[wnnm] n=%d p=%d cached %d of %d folds, todo:", n,
                    p, dpl.folds - static_cast<int>(todo[p].size()), dpl.folds);
                for (int t : todo[p]) {
                    fprintf(stderr, " %d", t);
                }
                fprintf(stderr, "\n");
            }
        }
    }
    // The dump pipelines carry TRACE=1 for every frame, so the trace buffer has
    // to be bound on every frame (dumping to a dummy would scribble on the
    // accumulator); only the selected frame's contents are printed.
    const bool tracing = d->dump_frame >= 0 && d->trace_elems > 0;
    const bool dumping = tracing && d->dump_frame == n;
    if (d->acc_bytes) {
        if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, d->acc_bytes, acc_buf,
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            !e.empty()) {
            return fail("accumulator: " + e);
        }
    }
    if (d->pmat_bytes) {
        if (auto e =
                gpu_frame_buffer(*d->gpu, core, ctx, d->pmat_bytes, pmat_buf);
            !e.empty()) {
            return fail("patch scratch: " + e);
        }
    }
    if (d->locs_bytes) {
        if (auto e =
                gpu_frame_buffer(*d->gpu, core, ctx, d->locs_bytes, locs_buf);
            !e.empty()) {
            return fail("location scratch: " + e);
        }
    }
    if (d->dist_bytes) {
        if (auto e =
                gpu_frame_buffer(*d->gpu, core, ctx, d->dist_bytes, dist_buf);
            !e.empty()) {
            return fail("distance scratch: " + e);
        }
    }
    if (d->match_bytes) {
        if (auto e =
                gpu_frame_buffer(*d->gpu, core, ctx, d->match_bytes, match_buf);
            !e.empty()) {
            return fail("match scratch: " + e);
        }
    }
    // Address table: [plane][ref/src][layer], 64-bit device addresses, each
    // plane's own 4*radius+1-entry window.
    if (auto e = gpu_make_buffer(
            *d->gpu, core,
            VkDeviceSize(d->addr_elems) * sizeof(VkDeviceAddress), addr_buf,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        !e.empty()) {
        return fail("address table: " + e);
    }
    d->gpu->api->gpuExecUsesBuffer(ctx, addr_buf.handle);
    bool staged_any = false;
    if (tracing) {
        if (auto e = gpu_make_buffer(
                *d->gpu, core, VkDeviceSize(d->trace_elems) * sizeof(uint32_t),
                tr_buf,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            !e.empty()) {
            return fail("trace buffer: " + e);
        }
        d->gpu->api->gpuExecUsesBuffer(ctx, tr_buf.handle);
    }
    auto * table = static_cast<VkDeviceAddress *>(addr_buf.mapped);
    if (table == nullptr) {
        return fail("address table is not host visible");
    }
    // Native 16-bit transport: the ring holds the widened window, and the
    // copies are queued here (the tags only move after a successful submit).
    std::vector<WnnmCopy> copies;
    const int src_set = d->ref_node ? 1 : 0;
    // ring_base feeds the table for both ring paths.
    const VkDeviceAddress ring_base =
        src_ring_active ? plane_address(*d->gpu, d->src_ring.buffer) : 0;
    const auto queue_copy = [&](int set, int p, int f,
                                const VSFrame * src_frame) {
        const int slot = f % d->src_slots;
        const size_t tag =
            (size_t(set) * 3 + size_t(p)) * size_t(d->src_slots) + size_t(slot);
        if (d->src_tag[tag] == f) {
            return true;
        }
        // At a clip boundary several window positions clamp to the same frame,
        // and the slot is keyed by frame: a second copy would be a duplicate
        // write to the same ring slot before any tag is published.
        for (const WnnmCopy & q : copies) {
            if (q.set == set && q.plane == p && q.frame == f) {
                return true;
            }
        }
        VSVulkanPlaneInfo sp {};
        if (d->gpu->api->getGPUPlane(src_frame, p, &sp)) {
            return false;
        }
        const WnnmRange r = wnnm_range(
            d->vi->format, p, wnnm_full_range(src_frame, d->vi->format, vsapi));
        WnnmCopy c {};
        c.src = sp.buffer;
        c.dst_off = d->src_off[set][p] +
                    VkDeviceSize(slot) * VkDeviceSize(d->plane[p].npix);
        c.count = static_cast<uint32_t>(d->plane[p].npix);
        c.grid_x = d->src_grid_x[p];
        c.grid_y = d->src_grid_y[p];
        c.scale = r.gain;
        c.bias = r.offset * r.gain; // the copy subtracts the pre-scaled offset
        c.set = set;
        c.plane = p;
        c.slot = slot;
        c.frame = f;
        copies.push_back(c);
        return true;
    };
    // The f32 path's ring holds verbatim float copies (no widening kernel):
    // same slot map and tag discipline, one plain copy per miss.
    const auto queue_copy_f32 = [&](int set, int p, int f,
                                    const VSFrame * src_frame) {
        const int slot = f % d->src_slots;
        const size_t tag =
            (size_t(set) * 3 + size_t(p)) * size_t(d->src_slots) + size_t(slot);
        if (d->src_tag[tag] == f) {
            return true;
        }
        for (const WnnmCopy & q : copies) {
            if (q.set == set && q.plane == p && q.frame == f) {
                return true;
            }
        }
        VSVulkanPlaneInfo sp {};
        if (d->gpu->api->getGPUPlane(src_frame, p, &sp)) {
            return false;
        }
        WnnmCopy c {};
        c.src = sp.buffer;
        c.dst_off = d->src_off[set][p] +
                    VkDeviceSize(slot) * VkDeviceSize(d->plane[p].npix);
        c.count = static_cast<uint32_t>(d->plane[p].npix);
        c.grid_x = 0;
        c.grid_y = 0;
        c.scale = 1.0f;
        c.bias = 0.0f;
        c.set = set;
        c.plane = p;
        c.slot = slot;
        c.frame = f;
        copies.push_back(c);
        return true;
    };
    for (int p = 0; p < 3; ++p) {
        const WnnmPlane & dpl = d->plane[p];
        const int base = dpl.addr_base;
        if (!dpl.process) {
            // Never read by a kernel; keep the table fully written anyway.
            for (int l = 0; l < 2 * dpl.wl; ++l) {
                table[base + l] = 0;
            }
            continue;
        }
        // This plane's own window, n-2r..n+2r; the frame vector starts at the
        // widest plane's window, and every frame this plane needs is in it.
        const int pfirst = n - 2 * dpl.radius;
        for (int l = 0; l < dpl.wl; ++l) {
            const int f = std::clamp(pfirst + l, 0, nf - 1);
            const int gi = f - first;
            if (f32_ring) {
                const VkDeviceSize slot =
                    VkDeviceSize(f % d->src_slots) * VkDeviceSize(dpl.npix);
                const VkDeviceAddress at =
                    ring_base + (d->src_off[src_set][p] + slot) * 4;
                table[base + l] = at;
                table[base + dpl.wl + l] = at;
                if (d->ref_node) {
                    table[base + l] = ring_base + (d->src_off[0][p] + slot) * 4;
                    if (!queue_copy_f32(0, p, f, rframes[gi])) {
                        return fail("reference plane " + std::to_string(p) +
                                    " is not GPU resident");
                    }
                }
                if (!queue_copy_f32(src_set, p, f, frames[gi])) {
                    return fail("source plane " + std::to_string(p) +
                                " is not GPU resident");
                }
                continue;
            }
            if (d->elem_bytes == 2) {
                const VkDeviceSize slot =
                    VkDeviceSize(f % d->src_slots) * VkDeviceSize(dpl.npix);
                const VkDeviceAddress at =
                    ring_base + (d->src_off[src_set][p] + slot) * 4;
                table[base + l] = at;
                table[base + dpl.wl + l] = at;
                if (d->ref_node) {
                    table[base + l] = ring_base + (d->src_off[0][p] + slot) * 4;
                    if (!queue_copy(0, p, f, rframes[gi])) {
                        return fail("reference plane " + std::to_string(p) +
                                    " is not GPU resident");
                    }
                }
                if (!queue_copy(src_set, p, f, frames[gi])) {
                    return fail("source plane " + std::to_string(p) +
                                " is not GPU resident");
                }
                continue;
            }
            VSVulkanPlaneInfo sp {};
            if (d->gpu->api->getGPUPlane(rframes[gi], p, &sp)) {
                return fail("reference plane " + std::to_string(p) +
                            " is not GPU resident");
            }
            VSVulkanPlaneInfo pp {};
            if (d->gpu->api->getGPUPlane(frames[gi], p, &pp)) {
                return fail("source plane " + std::to_string(p) +
                            " is not GPU resident");
            }
            // The matcher and the estimate read these planes several times per
            // frame; a private device-local copy is what makes that fast here
            // (see gpu_stage_plane). Without a guide clip the reference
            // frame is the source frame, so one copy serves both slots.
            if (d->stage) {
                GpuBuffer s_ref {};
                const VkBufferUsageFlags addr =
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, sp, s_ref,
                                             addr);
                    !e.empty()) {
                    return fail("staged reference: " + e);
                }
                VkBuffer src_copy = s_ref.buffer;
                GpuBuffer s_src {};
                if (pp.buffer != sp.buffer) {
                    if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, pp,
                                                 s_src, addr);
                        !e.empty()) {
                        return fail("staged source: " + e);
                    }
                    src_copy = s_src.buffer;
                }
                table[base + l] = plane_address(*d->gpu, s_ref.buffer);
                table[base + dpl.wl + l] = plane_address(*d->gpu, src_copy);
                staged_any = true;
                continue;
            }
            table[base + l] = plane_address(*d->gpu, sp.buffer);
            table[base + dpl.wl + l] = plane_address(*d->gpu, pp.buffer);
        }
    }
    // A 2-byte window's clamped positions collapse to one conversion each; the
    // count is the dedup's only observable.
    if (d->elem_bytes == 2 && d->debug) {
        fprintf(stderr, "[wnnm] n=%d: %zu conversions\n", n, copies.size());
    }
    // The table may land in the host-visible VRAM BAR, whose mapping is
    // write-combined: the first submission must not read a tail that has not
    // drained yet.
    store_fence();

    VkBuffer dst_plane[3] {};
    for (int p = 0; p < 3; ++p) {
        if (!d->plane[p].process) {
            continue;
        }
        VSVulkanPlaneInfo dp {};
        if (d->gpu->api->getGPUPlane(dst, p, &dp)) {
            return fail("output plane " + std::to_string(p) +
                        " is not GPU resident");
        }
        if (auto e = vsfeel_plane_range_error(dp, *d->gpu, "the output plane");
            !e.empty()) {
            return fail(e);
        }
        dst_plane[p] = dp.buffer;
    }

    VkBuffer dummy = acc_buf.buffer ? acc_buf.buffer : addr_buf.buffer;
    if (staged_any) {
        gpu_stage_barrier(*d->gpu, cmd);
    }
    // The cache's records and a 2-byte source ring slot are both read across
    // frames: a later frame may overwrite either while an earlier submission
    // still reads it, so this frame starts behind everything already queued.
    if (d->cache || src_ring_active) {
        record_queue_barrier(*d->gpu, cmd);
    }
    record_acc_clear(*d->gpu, cmd, acc_buf.buffer, d->acc_bytes);

    // Widen the window's 2-byte planes into the ring; the f32 path copies its
    // window planes verbatim into its own slots. The matcher and the estimate
    // read these slots, so they start behind the barrier below.
    if (!copies.empty()) {
        if (d->elem_bytes == 4) {
            // Plain byte copies into the slots; the dst offset is an element
            // offset into the f32 ring, times 4 for bytes.
            for (const WnnmCopy & c : copies) {
                VkBufferCopy2 region {};
                region.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
                region.srcOffset = 0;
                region.dstOffset = c.dst_off * 4;
                region.size = static_cast<VkDeviceSize>(c.count) * 4;
                VkCopyBufferInfo2 info {};
                info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2;
                info.srcBuffer = c.src;
                info.dstBuffer = d->src_ring.buffer;
                info.regionCount = 1;
                info.pRegions = &region;
                d->gpu->vk->vkCmdCopyBuffer2(cmd, &info);
            }
            // The slots were written by the copy engine; the compute kernels
            // that read them need a COPY->COMPUTE barrier, not a compute one.
            gpu_stage_barrier(*d->gpu, cmd);
        } else {
            // Stage every source plane first, then one copy->compute barrier,
            // then the widening dispatches: the dispatches read the staged copies.
            std::vector<GpuBuffer> staged(copies.size());
            if (d->stage) {
                for (size_t i = 0; i < copies.size(); ++i) {
                    const WnnmCopy & c = copies[i];
                    if (auto e = gpu_stage_range(
                            *d->gpu, core, ctx, cmd, c.src,
                            VkDeviceSize(c.count) * VkDeviceSize(d->elem_bytes),
                            staged[i]);
                        !e.empty()) {
                        return fail("staged source: " + e);
                    }
                }
                gpu_stage_barrier(*d->gpu, cmd);
            }
            for (size_t i = 0; i < copies.size(); ++i) {
                const WnnmCopy & c = copies[i];
                const VkBuffer copy_src = d->stage ? staged[i].buffer : c.src;
                const VkBuffer bufs[2] { copy_src, d->src_ring.buffer };
                gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, bufs, 2);
                d->gpu->vk->vkCmdBindPipeline(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->copy_pipe);
                struct {
                    uint32_t off;
                    uint32_t count;
                    float scale;
                    float bias;
                } push { static_cast<uint32_t>(c.dst_off), c.count, c.scale,
                         c.bias };
                gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                                   sizeof(push));
                d->gpu->vk->vkCmdDispatch(cmd, c.grid_x, c.grid_y, 1);
            }
            gpu_barrier(*d->gpu, cmd);
        }
    }

    vsfeel_trace_mark("dispatch");
    // Phase-major rather than plane-major: every per-plane region (accumulator,
    // patch scratch, ring slots, address table) is disjoint, so the planes'
    // dispatches inside one phase are independent and the GPU can run them
    // together. That is what the eigen step needs: it is one thread per group,
    // so one plane's dispatch leaves most of the CU idle, and the other plane's
    // work fills it without a barrier in between. A barrier is only needed
    // between phases, where the next phase reads what the previous wrote.
    //
    // A plane's records live either in the persistent ring (temporal, cached)
    // or in this frame's match buffer, so every bind takes that plane's view.
    const auto match_view = [&](const WnnmPlane & pln) {
        const VkBuffer view =
            pln.match_ring ? d->ring_buf.buffer : match_buf.buffer;
        return view ? view : dummy;
    };
    const auto bind_match = [&](VkBuffer matches) {
        const VkBuffer buffers[9] { addr_buf.buffer,
                                    dummy,
                                    dummy,
                                    dummy,
                                    dummy,
                                    tr_buf.buffer ? tr_buf.buffer : dummy,
                                    dist_buf.buffer ? dist_buf.buffer : dummy,
                                    matches,
                                    d->est_ring.buffer ? d->est_ring.buffer
                                                       : dummy };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 9);
    };
    const auto bind_estimate = [&](VkBuffer dst_buf, VkBuffer matches) {
        const VkBuffer buffers[9] { addr_buf.buffer,
                                    acc_buf.buffer,
                                    locs_buf.buffer ? locs_buf.buffer : dummy,
                                    pmat_buf.buffer ? pmat_buf.buffer : dummy,
                                    dst_buf,
                                    tr_buf.buffer ? tr_buf.buffer : dummy,
                                    dist_buf.buffer ? dist_buf.buffer : dummy,
                                    matches,
                                    d->est_ring.buffer ? d->est_ring.buffer
                                                       : dummy };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 9);
    };
    const bool split_dist = d->split_est && !d->skip_match;

    // Spatial split match: the fused subgroup or tiled kernel for an eligible
    // plane, or the old distance kernel (whose selection reads the distances
    // back). All publish into the plane's match records; the barrier below
    // orders them before the estimate.
    if (split_dist) {
        bool any = false;
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pln = d->plane[p];
            if (!pln.process || pln.radius > 0) {
                continue;
            }
            bind_match(match_view(pln));
            if (pln.spatial_tiled) {
                d->gpu->vk->vkCmdBindPipeline(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pln.tile_pipe);
                for (int tp = 0; tp < pln.tile_pass_count; ++tp) {
                    const WnnmPlane::TilePass & pass = pln.tile_passes[tp];
                    const WnnmPush tpc { n,
                                         d->vi->numFrames,
                                         0,
                                         0.0f,
                                         0.0f,
                                         0u,
                                         pass.ox,
                                         pass.oy,
                                         pass.cols,
                                         pass.rows,
                                         pass.gx_base,
                                         pass.gy_base };
                    gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &tpc,
                                       sizeof(tpc));
                    d->gpu->vk->vkCmdDispatch(cmd, pass.grid_x, pass.grid_y, 1);
                }
            } else {
                d->gpu->vk->vkCmdBindPipeline(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                    pln.spatial_fused ? pln.spatial_pipe : pln.dist_pipe);
                d->gpu->vk->vkCmdDispatch(cmd, pln.grid_x, pln.grid_y, 1);
            }
            any = true;
        }
        if (any) {
            gpu_barrier(*d->gpu, cmd);
        }
        bool any_select = false;
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pln = d->plane[p];
            if (!pln.process || pln.radius > 0 || pln.spatial_fused ||
                pln.spatial_tiled) {
                continue;
            }
            bind_match(match_view(pln));
            const uint32_t sel_groups =
                (static_cast<uint32_t>(pln.ng) + kWorkgroup - 1) / kWorkgroup;
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pln.select_pipe);
            d->gpu->vk->vkCmdDispatch(cmd, sel_groups, 1, 1);
            any_select = true;
        }
        if (any_select) {
            gpu_barrier(*d->gpu, cmd);
        }
    }
    // Matcher: the temporal split's one dispatch per missing centre, the fused
    // kernel that also estimates and scatters, or (a group too wide for the
    // split solver) the matcher alone, whose records the fused estimate below
    // reads instead of searching each centre again.
    if (!d->skip_group) {
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pln = d->plane[p];
            if (!pln.process) {
                continue;
            }
            bind_estimate(dst_plane[p], match_view(pln));
            const bool temporal_match = d->split_match && pln.radius > 0;
            if (temporal_match && !d->skip_match) {
                // The predictive search is inherently serial and publishes one
                // selection per centre; with the cache on only the folds whose
                // centre is not in the ring run. Each fold has its own locs
                // region and match slot, so the dispatches are recorded
                // back-to-back and the single barrier below covers them all.
                const WnnmPush pc_all { n, d->vi->numFrames, 0, 0, 0 };
                for (int fold : todo[p]) {
                    const WnnmPush one { n, d->vi->numFrames, fold, 0.0f,
                                         0.0f };
                    gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &one,
                                       sizeof(one));
                    d->gpu->vk->vkCmdBindPipeline(
                        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pln.match_pipe);
                    d->gpu->vk->vkCmdDispatch(cmd, pln.grid_x, pln.grid_y, 1);
                }
                if (!d->cache) {
                    gpu_push_constants(*d->gpu, cmd, d->pipeline_layout,
                                       &pc_all, sizeof(pc_all));
                    d->gpu->vk->vkCmdBindPipeline(
                        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pln.match_pipe);
                    d->gpu->vk->vkCmdDispatch(cmd, pln.grid_x, pln.grid_y, 1);
                }
            } else if (!d->split_est && !temporal_match) {
                // A spatial plane keeps the whole pipeline in the fused kernel;
                // a split one ran its distance and selection kernels above. A
                // skipped temporal match runs neither (the estimate reads stale
                // records, which is what that ablation asks for).
                d->gpu->vk->vkCmdBindPipeline(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pln.group_pipe);
                const WnnmPush fold { n, d->vi->numFrames, 0, 0, 0 };
                gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &fold,
                                   sizeof(fold));
                d->gpu->vk->vkCmdDispatch(cmd, pln.grid_x, pln.grid_y, 1);
            }
        }
        gpu_barrier(*d->gpu, cmd);
    }
    probe_ts();
    // A group too wide for the split solver reads the records the matcher above
    // published and estimates every fold in one dispatch per plane. A spatial
    // plane was matched and estimated by the fused kernel already.
    if (d->split_match && !d->split_est && !d->skip_group) {
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pln = d->plane[p];
            if (!pln.process || pln.radius == 0) {
                continue;
            }
            bind_estimate(dst_plane[p], match_view(pln));
            const WnnmPush fold { n, d->vi->numFrames, 0, 0, 0 };
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &fold,
                               sizeof(fold));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pln.group_pipe);
            d->gpu->vk->vkCmdDispatch(cmd, pln.grid_x, pln.grid_y, 1);
        }
        gpu_barrier(*d->gpu, cmd);
    }
    probe_ts();

    // Gram matrix, eigen step and weighted scatter: one kernel each, over every
    // (lattice point, fold) slot of the plane. Each phase is dispatched for all
    // planes before the barrier, so the two planes' kernels overlap.
    const bool estimate = d->split_est && !d->skip_group;
    if (estimate && !d->skip_gram) {
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pln = d->plane[p];
            if (!pln.process) {
                continue;
            }
            // The three estimate kernels key their slots by fold, so they need
            // the output frame, the clip length and this plane's cached folds;
            // the matcher above left its own values behind.
            const WnnmPush pc { n, d->vi->numFrames, 0, 0, 0, cached_mask[p] };
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                               sizeof(pc));
            bind_estimate(dst_plane[p], match_view(pln));
            const uint32_t lanes =
                (static_cast<uint32_t>(pln.ng) * uint32_t(pln.folds) + 15) / 16;
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pln.gram_pipe);
            d->gpu->vk->vkCmdDispatch(cmd, lanes, 1, 1);
        }
        gpu_barrier(*d->gpu, cmd);
    }
    probe_ts();
    if (estimate && !d->skip_solve) {
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pln = d->plane[p];
            if (!pln.process) {
                continue;
            }
            const WnnmPush pc { n, d->vi->numFrames, 0, 0, 0, cached_mask[p] };
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                               sizeof(pc));
            bind_estimate(dst_plane[p], match_view(pln));
            const uint32_t slots =
                static_cast<uint32_t>(pln.ng) * uint32_t(pln.folds);
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pln.solve_pipe);
            d->gpu->vk->vkCmdDispatch(cmd, (slots + 255) / 256, 1, 1);
        }
        gpu_barrier(*d->gpu, cmd);
    }
    probe_ts();
    if (estimate && !d->skip_apply) {
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pln = d->plane[p];
            if (!pln.process) {
                continue;
            }
            const WnnmPush pc { n, d->vi->numFrames, 0, 0, 0, cached_mask[p] };
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                               sizeof(pc));
            bind_estimate(dst_plane[p], match_view(pln));
            const uint32_t lanes =
                (static_cast<uint32_t>(pln.ng) * uint32_t(pln.folds) + 15) / 16;
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pln.apply_pipe);
            d->gpu->vk->vkCmdDispatch(cmd, lanes, 1, 1);
        }
        gpu_barrier(*d->gpu, cmd);
    }
    probe_ts();
    // Normalize: the scatter's atomics have to be visible, so this phase starts
    // behind the barrier above.
    for (int p = 0; p < 3; ++p) {
        WnnmPlane & pln = d->plane[p];
        if (!pln.process) {
            continue;
        }
        bind_estimate(dst_plane[p], match_view(pln));
        // A native store inverts the copy's widening, per plane and per frame
        // (the range is a frame property).
        const WnnmRange range = wnnm_range(
            d->vi->format, p, wnnm_full_range(center, d->vi->format, vsapi));
        const WnnmPush out { n, d->vi->numFrames, 0,
                             d->io == 2 ? 1.0f / range.gain : 0.0f,
                             d->io == 2 ? range.offset : 0.0f };
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &out, sizeof(out));
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pln.finish_pipe);
        d->gpu->vk->vkCmdDispatch(cmd, pln.finish_x, pln.finish_y, 1);
    }
    gpu_barrier(*d->gpu, cmd);
    probe_ts();
    if (gputrace) {
        gpu_barrier(*d->gpu, cmd);
        d->gpu->vk->vkCmdCopyQueryPoolResults(
            cmd, d->probe.query, 0, kProbeSlots, d->probe.buf.buffer, 0,
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    }
    const auto t2 = d->host_timing ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point {};

    for (int l = 0; l < layers; ++l) {
        bool dup = false;
        for (int u = 0; u < l; ++u) {
            dup |= frames[u] == frames[l];
        }
        if (!dup) {
            d->gpu->api->gpuExecReadsFrame(ctx, frames[l]);
        }
        if (d->ref_node) {
            dup = false;
            for (int u = 0; u < l; ++u) {
                dup |= rframes[u] == rframes[l];
            }
            if (!dup) {
                d->gpu->api->gpuExecReadsFrame(ctx, rframes[l]);
            }
        }
    }
    for (int p = 0; p < 3; ++p) {
        if (d->plane[p].process) {
            d->gpu->api->gpuExecWritesPlane(ctx, dst, p);
        }
    }

    vsfeel_trace_mark("submit");
    uint64_t signaled = 0;
    const int submit_error =
        d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf));
    ctx = nullptr;
    if (submit_error) {
        return fail("submit failed: "s + errbuf);
    }
    // The centres this frame searched are now submitted, so a later frame that
    // consumes them may record against the ring.
    if (d->cache) {
        for (int p = 0; p < 3; ++p) {
            for (int f : todo[p]) {
                const int cm =
                    std::clamp(n - d->plane[p].radius + f, 0, nf - 1);
                d->ring_tag[p][cm & (d->ring - 1)] = cm;
            }
        }
    }
    for (const WnnmCopy & c : copies) {
        d->src_tag[(size_t(c.set) * 3 + size_t(c.plane)) *
                       size_t(d->src_slots) +
                   size_t(c.slot)] = c.frame;
    }
    const auto t3 = d->host_timing ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point {};

    if (gputrace) {
        char perr[256] {};
        if (d->gpu->api->gpuExecWaitValue(d->pool, signaled, perr,
                                          sizeof(perr)) == gdDrained) {
            const double period = d->gpu->limits.timestampPeriod;
            const uint64_t * ts = d->probe.map;
            const auto us = [period](uint64_t a, uint64_t b) {
                return static_cast<double>(b - a) * period / 1000.0;
            };
            fprintf(stderr,
                    "[wnnm-gpu] n=%d total=%.1fus period=%.3f raw=%llu %llu\n",
                    n, us(ts[0], ts[probe_slot - 1]), period,
                    (unsigned long long)ts[0],
                    (unsigned long long)ts[probe_slot - 1]);
            // One stamp pair per phase, so each line covers every plane the
            // phase dispatched.
            // A wide group's record estimate takes the split solver's first
            // estimate slot; the phases the other path does not run are empty.
            const char * names[6] {
                "match",
                d->split_est ? "" : "estimate",
                d->split_est ? "gram" : "",
                d->split_est ? "solve" : "",
                d->split_est ? "apply" : "",
                "finish",
            };
            for (int k = 1; k < probe_slot; ++k) {
                if (!names[k - 1][0]) {
                    continue;
                }
                fprintf(stderr, "[wnnm-gpu]   %s=%.1fus\n", names[k - 1],
                        us(ts[k - 1], ts[k]));
            }
        } else {
            fprintf(stderr, "[wnnm-gpu] probe wait failed: %s\n", perr);
        }
    }

    if (dumping) {
        char perr[256] {};
        if (d->gpu->api->gpuExecWaitValue(d->pool, signaled, perr,
                                          sizeof(perr)) == gdDrained) {
            const uint32_t * tr = static_cast<const uint32_t *>(tr_buf.mapped);
            for (int p = 0; p < 3; ++p) {
                const WnnmPlane & dpl = d->plane[p];
                if (!dpl.process) {
                    continue;
                }
                // Cached folds were not searched this frame: their trace record
                // was never written, so print only the folds the matcher ran.
                std::vector<int> dump_folds;
                if (d->cache && dpl.radius > 0) {
                    dump_folds = todo[p];
                } else {
                    for (int i = 0; i < dpl.folds; ++i) {
                        dump_folds.push_back(i);
                    }
                }
                for (int gg = 0; gg < dpl.ng; ++gg) {
                    for (int td : dump_folds) {
                        const uint32_t * e =
                            tr + dpl.trace_base +
                            (int64_t(gg) * dpl.folds + td) * 28;
                        fprintf(stderr,
                                "[wnnm-dump] p=%d gx=%d gy=%d td=%d n=%u "
                                "kept=%u w=%.9g nl=%u\n",
                                p, gg % dpl.gx, gg / dpl.gx, td, e[0], e[1],
                                std::bit_cast<float>(e[2]), e[3]);
                        for (int j = 0; j < 8 && j < int(e[0]); ++j) {
                            fprintf(
                                stderr,
                                "[wnnm-dump]   j=%d err=%.9g xy=0x%x t=%u\n", j,
                                std::bit_cast<float>(e[4 + j * 3]),
                                e[5 + j * 3], e[6 + j * 3]);
                        }
                    }
                }
            }
        } else {
            fprintf(stderr, "[wnnm-dump] wait failed: %s\n", perr);
        }
    }

    if (d->host_timing) {
        const auto ns = [](auto a, auto b) {
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(b - a)
                    .count());
        };
        d->ht_acquire_ns += ns(t0, t1);
        d->ht_record_ns += ns(t1, t2);
        d->ht_submit_ns += ns(t2, t3);
        d->ht_n.fetch_add(1, std::memory_order_relaxed);
    }

    cleanup();
    return dst;
}

static const VSFrame * VS_CC WNNMGetFrame(int n, int activationReason,
                                          void * instanceData,
                                          [[maybe_unused]] void ** frameData,
                                          VSFrameContext * frameCtx,
                                          VSCore * core, const VSAPI * vsapi) {

    GPUWNNM * d = static_cast<GPUWNNM *>(instanceData);

    if (activationReason == arInitial) {
        const int layers = d->max_radius == 0 ? 1 : 4 * d->max_radius + 1;
        const int first = d->max_radius == 0 ? n : n - 2 * d->max_radius;
        for (int l = 0; l < layers; ++l) {
            const int f = std::clamp(first + l, 0, d->vi->numFrames - 1);
            vsapi->requestFrameFilter(f, d->node, frameCtx);
            if (d->ref_node) {
                vsapi->requestFrameFilter(f, d->ref_node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }
    return wnnm_frame(d, n, frameCtx, core, vsapi);
}

static void VS_CC WNNMFree(void * instanceData, [[maybe_unused]] VSCore * core,
                           const VSAPI * vsapi) {
    GPUWNNM * d = static_cast<GPUWNNM *>(instanceData);
    // Both were acquired by mapGetNode, which took a reference of its own.
    vsapi->freeNode(d->node);
    if (d->ref_node) {
        vsapi->freeNode(d->ref_node);
    }
    delete d;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC WNNMCreate(const VSMap * in, VSMap * out,
                             [[maybe_unused]] void * userData, VSCore * core,
                             const VSAPI * vsapi) {

    auto d { std::make_unique<GPUWNNM>() };

    d->host_timing = vsfeel_debug_probe("VSFEEL_WNNM_TIMING");
    d->debug = vsfeel_debug_flag_alias("VSFEEL_WNNM_DEBUG", "VSFEEL_WNNM");
    d->skip_group = env_flag("VSFEEL_WNNM_SKIPGROUP");
    d->skip_match = env_flag("VSFEEL_WNNM_SKIPMATCH");
    d->skip_gram = env_flag("VSFEEL_WNNM_NOGRAM");
    d->skip_solve = env_flag("VSFEEL_WNNM_NOSOLVE");
    d->skip_apply = env_flag("VSFEEL_WNNM_NOAPPLY");
    d->dump_frame = env_int("VSFEEL_WNNM_DUMP", -1);

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    auto set_error = [&](const std::string & message) {
        vsfeel_trace_error("WNNM", -1, message, d->gpu.get());
        vsapi->mapSetError(out, ("WNNM: " + message).c_str());
        // Clear the pointers so a later error path cannot free them again.
        vsapi->freeNode(d->node);
        d->node = nullptr;
        if (d->ref_node) {
            vsapi->freeNode(d->ref_node);
            d->ref_node = nullptr;
        }
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error("only constant format clips are supported.");
    }
    if (d->vi->format.sampleType == stFloat &&
        d->vi->format.bitsPerSample == 32) {
        d->io = 0;
        d->elem_bytes = 4;
    } else if (d->vi->format.sampleType == stFloat &&
               d->vi->format.bitsPerSample == 16) {
        d->io = 1;
        d->elem_bytes = 2;
    } else if (d->vi->format.sampleType == stInteger &&
               d->vi->format.bitsPerSample == 16) {
        d->io = 2;
        d->elem_bytes = 2;
    } else {
        return set_error("only 16 bit integer (u16), 16 bit float (f16) or "
                         "32 bit float (f32) input supported.");
    }
    if (d->vi->width <= 0 || d->vi->height <= 0) {
        return set_error("clip must have constant dimensions.");
    }
    if (d->vi->numFrames <= 0) {
        return set_error("clip frame count must be known and positive.");
    }
    if (d->vi->width > 65535 || d->vi->height > 65535) {
        return set_error("clip dimensions must not exceed 65535x65535.");
    }

    int bs = vsh::int64ToIntS(vsapi->mapGetInt(in, "block_size", 0, &error));
    if (error) {
        bs = 8;
    }
    if (bs < 1 || bs > 64) {
        return set_error("\"block_size\" must be in [1, 64].");
    }
    int step = vsh::int64ToIntS(vsapi->mapGetInt(in, "block_step", 0, &error));
    if (error) {
        step = bs;
    }
    if (step < 1 || step > bs) {
        return set_error("\"block_step\" must be positive and no larger than "
                         "\"block_size\".");
    }
    int gs = vsh::int64ToIntS(vsapi->mapGetInt(in, "group_size", 0, &error));
    if (error) {
        gs = 8;
    }
    if (gs < 1 || gs > kMaxList) {
        return set_error("\"group_size\" must be in [1, " +
                         std::to_string(kMaxList) + "].");
    }
    const int m = bs * bs;
    if (std::min(m, gs) > 32) {
        // The LDS eigen workspace is sized by -DQMAX (8/16/32); the reference
        // caps this product at 64.
        return set_error("min(\"block_size\"^2, \"group_size\") must be <= 32 "
                         "on this GPU implementation.");
    }
    d->bs = bs;
    d->step = step;
    d->gs = gs;
    d->q = std::min(m, gs);

    int bm = vsh::int64ToIntS(vsapi->mapGetInt(in, "bm_range", 0, &error));
    if (error) {
        bm = 7;
    }
    if (bm < 0 || bm > kMaxRange) {
        return set_error("\"bm_range\" must be in [0, " +
                         std::to_string(kMaxRange) + "].");
    }
    d->bm_range = bm;

    // Per-plane temporal radius, exactly like sigma: a missing entry repeats
    // the previous one and the first defaults to 0 (spatial only).
    std::array<int, 3> radius {};
    for (int i = 0; i < 3; ++i) {
        radius[i] = vsh::int64ToIntS(vsapi->mapGetInt(in, "radius", i, &error));
        if (error) {
            radius[i] = (i == 0) ? 0 : radius[i - 1];
        } else if (radius[i] < 0 || radius[i] > kMaxRadius) {
            return set_error("\"radius\" must be in [0, " +
                             std::to_string(kMaxRadius) + "].");
        }
    }

    int ps_num = vsh::int64ToIntS(vsapi->mapGetInt(in, "ps_num", 0, &error));
    if (error) {
        ps_num = 2;
    }
    if (ps_num < 1 || ps_num > kMaxPsNum) {
        return set_error("\"ps_num\" must be in [1, " +
                         std::to_string(kMaxPsNum) + "].");
    }
    d->ps_num = ps_num;

    int ps_range =
        vsh::int64ToIntS(vsapi->mapGetInt(in, "ps_range", 0, &error));
    if (error) {
        ps_range = 4;
    }
    if (ps_range < 0 || ps_range > kMaxRange) {
        return set_error("\"ps_range\" must be in [0, " +
                         std::to_string(kMaxRange) + "].");
    }
    d->ps_range = ps_range;

    d->residual = vsapi->mapGetInt(in, "residual", 0, &error) != 0;
    d->adaptive = vsapi->mapGetInt(in, "adaptive_aggregation", 0, &error) != 0;
    if (error) {
        d->adaptive = true;
    }

    // Per-plane sigma, exactly as the reference: a missing entry repeats the
    // previous one and the first defaults to 3; a plane below FLT_EPSILON is
    // not processed and rides along from the centre frame.
    std::array<float, 3> sigma {};
    for (int i = 0; i < 3; ++i) {
        sigma[i] =
            static_cast<float>(vsapi->mapGetFloat(in, "sigma", i, &error));
        if (error) {
            sigma[i] = (i == 0) ? 3.0f : sigma[i - 1];
        } else if (!std::isfinite(sigma[i]) || sigma[i] < 0.0f) {
            return set_error("\"sigma\" must be finite and non-negative.");
        }
    }

    d->ref_node = vsapi->mapGetNode(in, "rclip", 0, &error);
    if (d->ref_node) {
        const VSVideoInfo * rvi = vsapi->getVideoInfo(d->ref_node);
        if (!vsh::isSameVideoInfo(rvi, d->vi) ||
            rvi->numFrames != d->vi->numFrames) {
            return set_error("\"rclip\" must be of the same format, dimensions "
                             "and number of frames as \"clip\".");
        }
    }

    const int num_planes = d->vi->format.numPlanes;
    d->planes = num_planes;
    bool any = false;
    for (int p = 0; p < 3; ++p) {
        d->plane[p].process = p < num_planes && sigma[p] >= FLT_EPSILON;
        any = any || d->plane[p].process;
        d->plane[p].sigma = sigma[p] / 255.0f;
        // Every plane carries its radius, processed or not: the address table
        // is written for all three. The frame's window is the widest processed
        // plane's.
        d->plane[p].radius = radius[p];
        d->plane[p].folds = 2 * radius[p] + 1;
        d->plane[p].wl = 4 * radius[p] + 1;
        if (d->plane[p].process) {
            d->max_radius = std::max(d->max_radius, radius[p]);
        }
    }
    d->max_folds = 2 * d->max_radius + 1;
    if (!any) {
        if (d->ref_node) {
            vsapi->freeNode(d->ref_node);
            d->ref_node = nullptr;
        }
        vsapi->mapConsumeNode(out, "clip", d->node, maReplace);
        return;
    }

    const auto dev_result = get_gpu_device(core, vsapi);
    if (std::holds_alternative<std::string>(dev_result)) {
        return set_error(std::get<std::string>(dev_result));
    }
    d->gpu = std::get<std::shared_ptr<GPUDevice>>(dev_result);

    d->stage = env_flag_or("VSFEEL_WNNM_STAGE", vsfeel_stage_default(*d->gpu));
    d->stage_ring = d->elem_bytes == 4 && d->stage &&
                    env_flag_or("VSFEEL_WNNM_STAGECACHE", true);

    const int qmax = d->q <= 8 ? 8 : (d->q <= 16 ? 16 : 32);
    // The split estimate runs any radius; only a group too wide for its
    // register-resident kernels keeps the fused solver.
    // The split Gram groups its lanes by subgroup ID and reduces them with XOR
    // shuffles, so it needs shuffle support and at least one group's worth of
    // lanes in a subgroup. The fused kernel and the record-reading estimate use
    // neither, so such a device takes the fused path instead of a reduction
    // that would cross subgroup boundaries.
    const bool nosplit = env_flag("VSFEEL_WNNM_NOSPLIT");
    const bool shuffle_ok =
        d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
        d->gpu->subgroup_size >= 8;
    d->split_est = d->gs <= kSplitEstimateGroups && !nosplit && shuffle_ok;
    if (!shuffle_ok && d->gs <= kSplitEstimateGroups && !nosplit &&
        vsfeel_debug_flag_alias("VSFEEL_WNNM_DEBUG", "VSFEEL_WNNM")) {
        fprintf(stderr,
                "[wnnm] no 8-lane subgroup shuffle: using the fused kernel\n");
    }
    // A wider group keeps the fused solver but still splits its matcher off
    // when it searches temporally: the per-centre record is what lets adjacent
    // output frames share one centre's search.
    d->split_match =
        !nosplit && shuffle_ok &&
        (d->split_est || (d->gs > kSplitEstimateGroups && d->max_radius > 0));
    // The fused spatial matcher resolves the lanes of a 32-lane subgroup with
    // shuffles, so it needs shuffle support and a 32-lane wave.
    bool spatial_ok = false;
    uint32_t spatial_subgroup_size = 0;
    if (d->split_est && !env_flag("VSFEEL_WNNM_NOSPATIAL") &&
        d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) {
        spatial_ok =
            d->gpu->resolve_subgroup_size(32, 32, spatial_subgroup_size);
    }
    // Four 32-lane cohorts per 128-thread workgroup: the match kernels run
    // several references per workgroup so a 32-thread single-subgroup shape
    // does not cap occupancy. Needs basic subgroup ops (barriers) and shuffles,
    // and the device row's gate: +10.7% on an RTX 3060, -1.6% on the 7900 XTX.
    bool coh_ok = false;
    uint32_t coh_subgroup_size = 0;
    if (vsfeel_resolve_device(*d->gpu).profile.gates.wnnm_match_coh &&
        !env_flag("VSFEEL_WNNM_NOCOH") &&
        d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_BASIC_BIT |
                                 VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) {
        coh_ok = d->gpu->resolve_subgroup_size(32, 128, coh_subgroup_size);
    }

    // Matcher workgroup width. The group kernel owns one reference block per
    // workgroup and stages one candidate per lane in its selection tile, so a
    // wave64-only device fills a wave at 64 threads (TFULL=64). A device that
    // can launch 32-lane waves keeps the measured 32-thread shape even when it
    // reports 64 as its default subgroup size: RADV does, and both the fused and
    // the temporal matcher are ~1% slower at 64 threads on the target, which is
    // what a 32-lane wave predicts. VSFEEL_WNNM_GROUP_WG forces one for an A/B
    // or to exercise the other arm.
    const bool can_narrow =
        d->gpu->subgroup_size_control && d->gpu->min_subgroup_size <= 32;
    d->group_wg = (d->gpu->subgroup_size >= 64 && !can_narrow) ? 64u : 32u;
    if (const int forced = env_int("VSFEEL_WNNM_GROUP_WG", 0); forced > 0) {
        if (forced != 32 && forced != 64) {
            return set_error("\"VSFEEL_WNNM_GROUP_WG\" must be 32 or 64.");
        }
        d->group_wg = static_cast<uint32_t>(forced);
    }
    if (vsfeel_device_info_enabled()) {
        fprintf(stderr,
                "[wnnm] matcher: %u threads (%u-lane subgroups), cohorts=%d\n",
                d->group_wg, d->gpu->subgroup_size, coh_ok ? 1 : 0);
    }

    // Geometry and per-plane scratch. The kernel's group lattice is the
    // reference's `min(_x, temp_c)` walk. The layout runs again when the
    // centre cache's ring has to shrink to its budget.
    // The ring is persistent, not per-frame scratch, and spans the request
    // depth rather than 2r+1 slots, so it gets a budget of its own: 160 MiB
    // fits the depth-sized ring at 1080p luma and 4K chroma (the old 2r+1 ring
    // held under 20 MiB there). A device's maxStorageBufferRange is also a
    // hard cap on the ring buffer, and the same eighth of the VRAM allowance
    // that bounds the per-frame scratch bounds this one, or a small device
    // plans a cache that competes with the core's frame cache.
    constexpr int64_t kCacheBudget = INT64_C(160) << 20;
    const int64_t vram = static_cast<int64_t>(vsfeel_vram_limit(*d->gpu, core));
    int64_t cache_budget = std::min<int64_t>(
        kCacheBudget,
        std::min<int64_t>(
            static_cast<int64_t>(d->gpu->limits.maxStorageBufferRange),
            vram > 0 ? vram / 8 : kCacheBudget));
    d->cache =
        d->split_match && d->max_radius > 0 && !env_flag("VSFEEL_WNNM_NOCACHE");
    // The ring is optional, so it claims capacity from the graph: a smaller
    // grant halves it below, or drops the cache entirely.
    if (d->cache) {
        d->cache_claim =
            vsfeel_cache_claim(*d->gpu, core, VkDeviceSize(cache_budget));
        cache_budget = static_cast<int64_t>(std::min<VkDeviceSize>(
            VkDeviceSize(cache_budget), d->cache_claim.granted));
    }
    // A centre's record is only published when its own frame is submitted, so
    // the ring has to span the frames the core keeps in flight: a smaller ring
    // evicts a tag before the neighbouring frame that would hit it reads it,
    // and every frame re-searches all folds (0.95 of 3 cached instead of 2 at
    // the default request depth of 32, ~3x the matcher's time). There is no
    // literal slot cap: a core with more threads gets the ring its request
    // depth asks for, and the budget above decides whether it fits.
    int depth = 2 * d->max_folds;
    {
        VSCoreInfo info {};
        vsapi->getCoreInfo(core, &info);
        depth += std::max(0, info.numThreads);
    }
    d->ring = d->cache ? round_up_pow2(depth) : d->max_folds;
    if (const int cap = env_int("VSFEEL_WNNM_RING", 0); cap > 0 && d->cache) {
        // Debug knob: force the request-spanning ring smaller so the cache
        // budget's trade-offs can be swept on this device.
        const int floor_ring = round_up_pow2(2 * d->max_folds);
        const int r = std::min(d->ring, round_up_pow2(cap));
        if (r < floor_ring) {
            d->cache = false;
            d->ring = d->max_folds;
        } else {
            d->ring = r;
        }
    }
    // The split estimate's per-group stride: the mean vector is M floats once
    // residual strips it (the fused path's M*(gs+1) layout is unchanged).
    const int sstride = split_stride(m, d->residual);
    auto layout = [&] {
        int64_t acc_off = 0, pmat_off = 0, locs_off = 0, dist_off = 0;
        // Match records are split by the buffer they live in: the persistent
        // per-centre ring, or the frame's own buffer.
        int64_t ring_match_off = 0, frame_match_off = 0, addr_off = 0;
        // Geometry first: a plane whose lattice the kernels cannot index must
        // fail before the stride probe allocates anything for it.
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pl = d->plane[p];
            if (!pl.process) {
                continue;
            }
            const int ssw = p == 0 ? 0 : d->vi->format.subSamplingW;
            const int ssh = p == 0 ? 0 : d->vi->format.subSamplingH;
            pl.width = p == 0 ? d->vi->width : d->vi->width >> ssw;
            pl.height = p == 0 ? d->vi->height : d->vi->height >> ssh;
            if (d->bs > pl.width || d->bs > pl.height) {
                return std::string(
                    "\"block_size\" must not exceed the dimensions "
                    "of any processed plane.");
            }
            const int temp_c = pl.width - d->bs;
            const int temp_r = pl.height - d->bs;
            pl.gx = temp_c / d->step + 1 + (temp_c % d->step != 0 ? 1 : 0);
            pl.gy = temp_r / d->step + 1 + (temp_r % d->step != 0 ? 1 : 0);
            // The group count is an int32 spec constant, so a lattice past it
            // would wrap negative and size every region from that count.
            const int64_t ng64 = int64_t(pl.gx) * int64_t(pl.gy);
            if (ng64 > INT32_MAX) {
                return std::string("plane ") + std::to_string(p) +
                       "'s block lattice (" + std::to_string(pl.gx) + "x" +
                       std::to_string(pl.gy) + " = " + std::to_string(ng64) +
                       " blocks) exceeds the 32-bit kernel index range; "
                       "increase \"block_step\" or reduce the frame size.";
            }
            pl.ng = static_cast<int>(ng64);
            pl.spatial_tiled = false;
            pl.spatial_fused = false;
            pl.tile_pass_count = 0;
            if (d->split_est && pl.radius == 0 &&
                !env_flag("VSFEEL_WNNM_NOSPATIAL")) {
                int tile_g = 0, tile_r = 0, tile_s = 0, tile_refs = 0;
                if (tile_shape(d->bs, d->step, tile_g, tile_r, tile_s,
                               tile_refs) &&
                    temp_c % tile_g == 0 && temp_r % tile_g == 0 &&
                    d->gpu->limits.maxComputeWorkGroupInvocations >= 256 &&
                    d->gpu->limits.maxComputeWorkGroupSize[0] >= 256 &&
                    d->gpu->limits.maxComputeSharedMemorySize >=
                        2u * 16u * 17u * sizeof(float)) {
                    const int nx_lat = temp_c / d->step + 1;
                    const int ny_lat = temp_r / d->step + 1;
                    const bool clamp_x = temp_c % d->step != 0;
                    const bool clamp_y = temp_r % d->step != 0;
                    std::array<WnnmPlane::TilePass, 4> passes {};
                    int npass = 0;
                    bool fits = true;
                    const auto add_pass = [&](int ox, int oy, int cols,
                                              int rows, int gxb, int gyb) {
                        if (!fits) {
                            return;
                        }
                        const uint64_t gx =
                            (uint64_t(cols) + tile_refs - 1) / tile_refs;
                        const uint64_t gy =
                            (uint64_t(rows) + tile_refs - 1) / tile_refs;
                        if (gx > d->gpu->limits.maxComputeWorkGroupCount[0] ||
                            gy > d->gpu->limits.maxComputeWorkGroupCount[1]) {
                            fits = false;
                            return;
                        }
                        passes[npass++] =
                            WnnmPlane::TilePass { ox,
                                                  oy,
                                                  cols,
                                                  rows,
                                                  gxb,
                                                  gyb,
                                                  static_cast<uint32_t>(gx),
                                                  static_cast<uint32_t>(gy) };
                    };
                    add_pass(0, 0, nx_lat, ny_lat, 0, 0);
                    if (clamp_x) {
                        add_pass(temp_c, 0, 1, ny_lat, pl.gx - 1, 0);
                    }
                    if (clamp_y) {
                        add_pass(0, temp_r, nx_lat, 1, 0, pl.gy - 1);
                    }
                    if (clamp_x && clamp_y) {
                        add_pass(temp_c, temp_r, 1, 1, pl.gx - 1, pl.gy - 1);
                    }
                    if (fits) {
                        pl.tile_passes = passes;
                        pl.tile_pass_count = npass;
                        pl.spatial_tiled = true;
                    }
                }
            }
            if (d->split_est && pl.radius == 0 && spatial_ok &&
                !pl.spatial_tiled) {
                int sp_ww = 0;
                int sp_wh = 0;
                spatial_window(d->bs, d->bm_range, pl.width, pl.height, sp_ww,
                               sp_wh);
                const uint64_t sp_elems = uint64_t(sp_ww) * uint64_t(sp_wh);
                // Same 1024-float staging cap as the old distance kernel; the
                // exact LDS footprint is checked against the device too.
                pl.spatial_fused =
                    sp_elems <= 1024 &&
                    sp_elems * sizeof(float) <=
                        d->gpu->limits.maxComputeSharedMemorySize;
            }
            // Only the lane selection is packed; keep in step with lane_sel.
            pl.match_coh = coh_ok && d->split_match && pl.radius > 0 &&
                           d->gs <= 8 && d->ps_num <= d->gs;
            // The select/Gram/solve/apply dispatches are 1D and index only X,
            // so their workgroup count has no Y fold and must be checked here.
            if (d->split_est && !d->skip_group) {
                const uint64_t max_x =
                    d->gpu->limits.maxComputeWorkGroupCount[0];
                const uint64_t slots = uint64_t(pl.ng) * uint64_t(pl.folds);
                const auto check_grid = [&](uint64_t grid,
                                            const char * what) -> std::string {
                    if (grid <= max_x) {
                        return {};
                    }
                    return "plane " + std::to_string(p) + "'s " + what +
                           " grid needs " + std::to_string(grid) +
                           " workgroups, more than this device can dispatch (" +
                           std::to_string(max_x) +
                           "); increase block_step or reduce the frame size";
                };
                if (pl.radius == 0) {
                    if (auto e = check_grid((uint64_t(pl.ng) + kWorkgroup - 1) /
                                                kWorkgroup,
                                            "WNNM select");
                        !e.empty()) {
                        return e;
                    }
                }
                if (!d->skip_gram) {
                    if (auto e = check_grid((slots + 15) / 16, "WNNM Gram");
                        !e.empty()) {
                        return e;
                    }
                }
                if (!d->skip_solve) {
                    if (auto e = check_grid((slots + 255) / 256, "WNNM solve");
                        !e.empty()) {
                        return e;
                    }
                }
                if (!d->skip_apply) {
                    if (auto e = check_grid((slots + 15) / 16, "WNNM apply");
                        !e.empty()) {
                        return e;
                    }
                }
            }
            if (pl.radius == 0) {
                const int stride = std::min(2 * d->bm_range + 1, temp_r + 1) *
                                   std::min(2 * d->bm_range + 1, temp_c + 1);
                d->dist_stride_max = std::max(d->dist_stride_max, stride);
            }
        }
        // One short probe frame serves every processed plane; only its
        // strides are read (samples, not bytes: the kernels index an f32
        // plane).
        int plane_strides[3] {};
        if (auto e =
                vsfeel_probe_strides(vsapi, core, d->vi->format, d->vi->width,
                                     d->elem_bytes, plane_strides);
            !e.empty()) {
            return e;
        }
        for (int p = 0; p < 3; ++p) {
            WnnmPlane & pl = d->plane[p];
            // The address table is per plane: its own 4*radius+1-entry window,
            // refs then sources. Unprocessed planes keep their entries too, so
            // the table is fully written.
            pl.addr_base = static_cast<int>(addr_off);
            addr_off += 2 * pl.wl;
            if (!pl.process) {
                continue;
            }
            const int temp_c = pl.width - d->bs;
            const int temp_r = pl.height - d->bs;
            pl.stride = plane_strides[p];
            pl.npix = int64_t(pl.stride) * pl.height;
            pl.finish_x =
                uint32_t((pl.width + kFinishTileW - 1) / kFinishTileW);
            pl.finish_y =
                uint32_t((pl.height + kFinishTileH - 1) / kFinishTileH);

            pl.acc_elems = int64_t(2) * pl.width * pl.height;
            pl.pmat_elems = d->split_est
                                ? int64_t(pl.ng) * pl.folds * sstride
                                : int64_t(pl.ng) * m *
                                      (int64_t(d->gs) + (d->residual ? 1 : 0));
            if (pl.radius > 0) {
                const int area = std::min(2 * d->bm_range + 1, temp_r + 1) *
                                 std::min(2 * d->bm_range + 1, temp_c + 1);
                const int centers = std::min(d->ps_num, area);
                const int rect = std::min(2 * d->ps_range + 1, temp_c + 1) *
                                 std::min(2 * d->ps_range + 1, temp_r + 1);
                // The split temporal matcher gives each fold its own location
                // region so its per-centre dispatches can overlap; the fused
                // kernel loops folds in one dispatch and shares the region.
                const int locs_folds = d->split_match ? pl.folds : 1;
                pl.locs_elems =
                    int64_t(pl.ng) * locs_folds *
                    std::min<int64_t>(int64_t(centers) * rect,
                                      int64_t(temp_c + 1) * (temp_r + 1));
            } else {
                // The spatial path never reads the temporal search-location
                // list; bind a dummy rather than allocating it.
                pl.locs_elems = 0;
            }
            // Bases are element offsets (the kernels index float/uint arrays), kept
            // 32-byte aligned so every plane region starts on a cache-line boundary.
            // The distance array exists only for the spatial split matcher;
            // the temporal matcher compares against the anchor block directly,
            // so its 7 MB per plane would be allocated and never read.
            pl.dist_elems = d->split_est && pl.radius == 0 &&
                                    !pl.spatial_fused && !pl.spatial_tiled
                                ? int64_t(pl.ng) * d->dist_stride_max
                                : 0;
            // A temporal plane with the cache on reads and writes the
            // persistent ring; a spatial plane (or any plane when the cache is
            // off) keeps its records in this frame's buffer.
            pl.match_ring = d->cache && d->split_match && pl.radius > 0;
            pl.match_elems =
                int64_t(pl.ng) *
                int64_t(pl.match_ring ? d->ring
                                      : (d->split_match ? pl.folds : 1)) *
                (1 + 2 * d->gs);
            pl.acc_base = acc_off;
            pl.pmat_base = pmat_off;
            pl.locs_base = locs_off;
            pl.dist_base = dist_off;
            if (pl.match_ring) {
                pl.match_base = ring_match_off;
                ring_match_off += (pl.match_elems + 7) & ~int64_t(7);
            } else {
                pl.match_base = frame_match_off;
                frame_match_off += (pl.match_elems + 7) & ~int64_t(7);
            }
            acc_off += (pl.acc_elems + 7) & ~int64_t(7);
            pmat_off += (pl.pmat_elems + 7) & ~int64_t(7);
            locs_off += (pl.locs_elems + 7) & ~int64_t(7);
            dist_off += (pl.dist_elems + 7) & ~int64_t(7);
        }
        d->addr_elems = static_cast<int>(addr_off);
        d->acc_bytes = acc_off * sizeof(float);
        d->pmat_bytes = pmat_off * sizeof(float);
        d->locs_bytes = locs_off * sizeof(uint32_t);
        if (d->split_match) {
            d->dist_bytes = dist_off * sizeof(float);
            // A cached ring is persistent, not per-frame scratch.
            d->ring_bytes =
                d->cache ? ring_match_off * int64_t(sizeof(uint32_t)) : 0;
            d->match_bytes = frame_match_off * int64_t(sizeof(uint32_t));
        }
        // The kernels address these regions with signed 32-bit indices, so
        // every region (and its base) has to stay below 2^31 elements.
        constexpr int64_t kIndexMax = INT64_C(1) << 31;
        if (acc_off >= kIndexMax || pmat_off >= kIndexMax ||
            locs_off >= kIndexMax) {
            return std::string("the scratch layout exceeds the 2^31-element "
                               "index range; lower \"block_size\", "
                               "\"group_size\" or \"radius\".");
        }
        return std::string();
    };
    if (auto e = layout(); !e.empty()) {
        return set_error(e);
    }
    if (d->cache && d->ring_bytes > cache_budget) {
        // Records over budget: halve the ring while it still spans more than
        // one centre's folds. A smaller ring keeps the hits it can, which beats
        // dropping to per-frame slots; below the fold count there is no reuse
        // left to keep and the cache goes away entirely. Settled before the
        // source ring below is claimed, so the shrink hands room to it.
        const int floor_ring = round_up_pow2(2 * d->max_folds);
        while (d->ring > floor_ring && d->ring_bytes > cache_budget) {
            d->ring /= 2;
            if (auto e = layout(); !e.empty()) {
                return set_error(e);
            }
        }
        if (d->ring_bytes > cache_budget) {
            d->cache = false;
            d->ring = d->max_folds;
            if (auto e = layout(); !e.empty()) {
                return set_error(e);
            }
        }
        if (d->cache) {
            vsfeel_cache_shrink(d->cache_claim, VkDeviceSize(std::max<int64_t>(
                                                    d->ring_bytes, 0)));
        } else {
            d->cache_claim = CacheClaim {};
        }
    } else if (d->cache) {
        // Claimed the budget cap, sized smaller: hand the difference back so
        // the source and estimate rings claimed below see it.
        vsfeel_cache_shrink(d->cache_claim,
                            VkDeviceSize(std::max<int64_t>(d->ring_bytes, 0)));
    }
    // Native 16-bit transport: widen the window's planes into a persistent f32
    // ring, because the matcher and the estimate each read a source sample more
    // than once and a typed load would put the conversion in their inner loops.
    // A slot is keyed by frame number; the 16-bit ring takes one per window frame
    // plus one, the f32 staged path one per frame value its in-flight windows can
    // reach. A slot can be reused while an earlier frame's kernels still read it,
    // which the per-frame queue barrier (WNNMGetFrame) orders. The ring is sized
    // before anything is allocated so an addressing overflow costs no memory.
    if (d->elem_bytes == 2 || d->stage_ring) {
        const int layers = 4 * d->max_radius + 1;
        // The f32 staged path's slots have to span the frames the core keeps in
        // flight: k consecutive windows cover layers + k - 1 frame values, and a
        // ring shorter than that evicts a tag before the frame that would hit it
        // reads it, so that frame re-copies a slice it just had. k is the exec
        // pool's own depth (clamp(threads, 2, 8)); the fifo request order vspipe
        // produces is what makes "consecutive" hold. The 16-bit widening ring is
        // mandatory and stays at the two-frame floor: growing it on every vendor
        // was never measured and it is the larger resident cost.
        int slots = layers + 1;
        if (d->stage_ring && d->max_radius > 0) {
            VSCoreInfo info {};
            vsapi->getCoreInfo(core, &info);
            slots = layers + std::clamp(info.numThreads, 2, 8) - 1;
            VkDeviceSize per_slot = 0;
            for (int st = 0; st < (d->ref_node ? 2 : 1); ++st) {
                for (const WnnmPlane & pl : d->plane) {
                    if (pl.process) {
                        per_slot += VkDeviceSize(pl.npix);
                    }
                }
            }
            // One buffer holds the whole ring, so the extra slots are only kept
            // while the ring fits the addressable size and its VRAM share;
            // below the floor there is nothing left to trade.
            const VkDeviceSize cap =
                std::min<VkDeviceSize>(d->gpu->limits.maxStorageBufferRange,
                                       vram > 0 ? vram / 4 : VK_WHOLE_SIZE);
            while (slots > layers + 1 &&
                   VkDeviceSize(slots) * per_slot * sizeof(float) > cap) {
                --slots;
            }
        }
        d->src_slots = slots;
        d->src_sets = d->ref_node ? 2 : 1;
        VkDeviceSize elems = 0;
        for (int st = 0; st < d->src_sets; ++st) {
            for (int p = 0; p < 3; ++p) {
                const WnnmPlane & pl = d->plane[p];
                if (!pl.process) {
                    continue;
                }
                d->src_off[st][p] = elems;
                // The 16-bit copy kernel takes a slot's first element as a
                // 32-bit offset; its region runs to the next plane's first
                // slot. The f32 path copies bytes directly and has no such
                // limit.
                if (d->elem_bytes == 2) {
                    const VkDeviceSize end =
                        elems +
                        VkDeviceSize(d->src_slots) * VkDeviceSize(pl.npix);
                    if (end > VkDeviceSize(UINT32_MAX) + 1) {
                        return set_error(
                            "the 16 bit conversion ring's plane " +
                            std::to_string(p) + " region ends at element " +
                            std::to_string(end) +
                            ", past the copy kernel's 32-bit addressing; use a "
                            "float clip or a smaller radius");
                    }
                }
                elems += VkDeviceSize(d->src_slots) * VkDeviceSize(pl.npix);
            }
        }
        d->src_ring_bytes = int64_t(elems) * int64_t(sizeof(float));
        // The f32 ring is an optimization over the per-frame staging path, and
        // both feed the kernels the same bytes, so a ring that does not fit a
        // single descriptor's range or its share of the allowance drops to
        // staging instead of failing creation. The 16-bit widening ring is the
        // only way to read a 2-byte plane, so it keeps its error.
        if (d->stage_ring) {
            d->src_claim = vsfeel_cache_claim(*d->gpu, core,
                                              VkDeviceSize(d->src_ring_bytes));
        }
        if (d->stage_ring &&
            (VkDeviceSize(d->src_ring_bytes) >
                 d->gpu->limits.maxStorageBufferRange ||
             (vram > 0 && d->src_ring_bytes > vram / 4) ||
             d->src_claim.granted < VkDeviceSize(d->src_ring_bytes))) {
            if (vsfeel_debug_flag_alias("VSFEEL_WNNM_DEBUG", "VSFEEL_WNNM")) {
                fprintf(stderr,
                        "[wnnm] source slot ring (%.1f MiB) does not fit: "
                        "staging each frame instead\n",
                        double(d->src_ring_bytes) / 1048576.0);
            }
            d->stage_ring = false;
            d->src_slots = 0;
            d->src_ring_bytes = 0;
            d->src_claim = CacheClaim {};
        }
    }
    if (d->cache) {
        // Allocated before any pipeline is specialized: the ring size and the
        // cached layout are baked into their spec constants, so a fallback to
        // per-frame slots has to settle the layout first.
        std::string e;
        if (env_flag("VSFEEL_WNNM_NORING")) {
            // Fault injection: exercise the allocation-failure fallback.
            e = "a forced match-ring allocation failure";
        } else {
            e = gpu_make_buffer(*d->gpu, core, VkDeviceSize(d->ring_bytes),
                                d->ring_buf,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        if (!e.empty()) {
            // The ring is an optimization: no room for it means per-frame
            // slots, which is also what the layout has to be rebuilt for.
            d->cache = false;
            d->ring = d->max_folds;
            if (auto e2 = layout(); !e2.empty()) {
                return set_error(e2);
            }
        } else {
            for (auto & tag : d->ring_tag) {
                tag.assign(static_cast<size_t>(d->ring), INT_MIN);
            }
        }
    }
    if (!d->cache) {
        // No ring to hold the capacity it was planned for.
        d->cache_claim = CacheClaim {};
    }
    // Per-centre solved-M cache: the match ring already knows which centres
    // are published, so the estimate cache uses the same slot and depth. It is
    // a persistent buffer with its own budget; when it does not fit, Gram and
    // Solve run for every fold exactly as before. At most 512 MiB, and never
    // more than the core's allowance covers (limit/8, the fraction the
    // per-frame scratch is held to): 1080p with three processed planes needs
    // ~404 MiB at a 32-slot ring, and dropping the cache there cost 16.1%. A
    // fixed floor would plan that much on a device whose whole allowance is
    // smaller, so the allowance is the only lower bound.
    constexpr int64_t kEstimateBudget = INT64_C(512) << 20;
    int64_t est_budget =
        vram > 0 ? std::min(kEstimateBudget, vram / 8) : kEstimateBudget;
    if (const int cap = env_int("VSFEEL_WNNM_ESTBUDGET", 0); cap > 0) {
        // Debug knob: the budget is what decides whether the M cache exists at
        // all, so it has to be sweepable on this device.
        est_budget = int64_t(cap) << 20;
    }
    d->est_cache = d->split_est && d->cache && !d->residual &&
                   !env_flag("VSFEEL_WNNM_NOEST");
    d->est_bytes = 0;
    // Optional like the centre ring, and claimed before it is sized: a smaller
    // grant turns it off below rather than shrinking its slots.
    if (d->est_cache) {
        d->est_claim =
            vsfeel_cache_claim(*d->gpu, core, VkDeviceSize(est_budget));
        est_budget = static_cast<int64_t>(std::min<VkDeviceSize>(
            VkDeviceSize(est_budget), d->est_claim.granted));
    }
    if (d->est_cache) {
        int64_t elems = 0;
        for (auto & p : d->plane) {
            // A spatial plane has no centre to cache its M for.
            if (!p.process || p.radius == 0) {
                continue;
            }
            p.est_base = elems;
            elems += int64_t(d->ring) * int64_t(p.ng) * 68;
        }
        if (elems > est_budget / 4) {
            d->est_cache = false;
        } else {
            d->est_bytes = elems * 4;
            if (auto e = gpu_make_buffer(
                    *d->gpu, core, VkDeviceSize(d->est_bytes), d->est_ring,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                !e.empty()) {
                d->est_cache = false;
                d->est_bytes = 0;
            }
        }
        if (!d->est_cache) {
            d->est_claim = CacheClaim {};
        } else {
            // Claimed the budget cap, sized smaller: hand the difference back.
            // No later claim needs it, but the next filter in the graph does.
            vsfeel_cache_shrink(
                d->est_claim, VkDeviceSize(std::max<int64_t>(d->est_bytes, 0)));
        }
    }
    if (d->dump_frame >= 0) {
        int64_t tr = 0;
        for (auto & p : d->plane) {
            if (p.process) {
                p.trace_base = tr;
                tr += int64_t(p.ng) * p.folds * 28;
            }
        }
        d->trace_elems = tr;
        constexpr int64_t kIndexMax = INT64_C(1) << 31;
        if (d->trace_elems >= kIndexMax) {
            return set_error("the trace layout exceeds the 2^31-element index "
                             "range; lower block_size/group_size or radius");
        }
    }

    // Per-frame scratch budget: the core's allowance has to hold the in-flight
    // frames' scratch as well as their pixels. maxStorageBufferRange is a cap
    // on one descriptor's range, and every scratch region is its own buffer,
    // so only the largest one is measured against it.
    const int64_t per_frame = d->acc_bytes + d->pmat_bytes + d->locs_bytes +
                              d->dist_bytes + d->match_bytes;
    {
        if (vram > 0 && per_frame > vram / 8) {
            return set_error(
                "per-frame scratch (" + std::to_string(per_frame) +
                " bytes) exceeds one eighth of the VRAM allowance; "
                "lower block_size/group_size or radius");
        }
        const int64_t largest =
            std::max({ d->acc_bytes, d->pmat_bytes, d->locs_bytes,
                       d->dist_bytes, d->match_bytes });
        if (largest >
            static_cast<int64_t>(d->gpu->limits.maxStorageBufferRange)) {
            return set_error("the largest per-frame scratch buffer (" +
                             std::to_string(largest) +
                             " bytes) exceeds this device's "
                             "maxStorageBufferRange");
        }
    }

    // Allocate the persistent slot rings sized above.
    if (d->elem_bytes == 2 || d->stage_ring) {
        const VkDeviceSize limit = vsfeel_vram_limit(*d->gpu, core);
        if (d->elem_bytes == 2 && limit > 0 &&
            d->src_ring_bytes > int64_t(limit / 4)) {
            return set_error("the 16 bit conversion ring (" +
                             std::to_string(d->src_ring_bytes >> 20) +
                             " MiB) exceeds a quarter of the VRAM allowance; "
                             "use a smaller radius");
        }
        // The kernels read the ring through the address table, so the buffer
        // needs a device address; the f32 path also copies into it verbatim.
        std::string e;
        if (d->stage_ring && env_flag("VSFEEL_WNNM_NOSRCRING")) {
            // Fault injection: exercise the allocation-failure fallback.
            e = "a forced source ring allocation failure";
        } else {
            e = gpu_make_buffer(
                *d->gpu, core, VkDeviceSize(d->src_ring_bytes), d->src_ring,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                    (d->elem_bytes == 4 ? VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                        : 0));
        }
        if (!e.empty() && d->elem_bytes == 2) {
            return set_error("conversion ring: " + e);
        }
        // The f32 ring is an optimization: no room for it means the per-frame
        // staging path, which needs no persistent buffer at all.
        if (!e.empty()) {
            if (vsfeel_debug_flag_alias("VSFEEL_WNNM_DEBUG", "VSFEEL_WNNM")) {
                fprintf(stderr,
                        "[wnnm] no source slot ring (%s): staging "
                        "each frame instead\n",
                        e.c_str());
            }
            d->stage_ring = false;
            d->src_slots = 0;
            d->src_ring_bytes = 0;
            d->src_claim = CacheClaim {};
        }
        d->src_tag.assign(size_t(d->src_sets) * 3 * size_t(d->src_slots),
                          INT_MIN);
        for (int p = 0; p < 3; ++p) {
            const WnnmPlane & pl = d->plane[p];
            if (!pl.process) {
                continue;
            }
            std::string err;
            const uint64_t groups = (uint64_t(pl.npix) + 255) / 256;
            if (!vsfeel_fold_grid(d->gpu->limits, groups, "WNNM conversion",
                                  d->src_grid_x[p], d->src_grid_y[p], err)) {
                return set_error(err);
            }
        }
    }

    // Grid folds.
    for (int p = 0; p < 3; ++p) {
        WnnmPlane & pl = d->plane[p];
        if (!pl.process) {
            continue;
        }
        std::string err;
        const int groups = pl.match_coh ? (pl.ng + 3) / 4 : pl.ng;
        if (!vsfeel_fold_grid(d->gpu->limits, groups, "WNNM group grid",
                              pl.grid_x, pl.grid_y, err)) {
            return set_error(err);
        }
    }

    // Pipelines: one group + one finish per processed plane (the geometry is
    // baked into specialization constants).
    {
        const auto result = gpu_push_set_layout(*d->gpu, 9);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(WnnmPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // The conversion copy is depth-specific and geometry-free: one pipeline
    // serves every plane, with the range and the slot in its push constants.
    if (d->elem_bytes == 2) {
        const uint32_t * copy_code =
            d->io == 2 ? wnnm_copy_u16_spv : wnnm_copy_f16_spv;
        const size_t copy_size =
            d->io == 2 ? sizeof(wnnm_copy_u16_spv) : sizeof(wnnm_copy_f16_spv);
        const GpuWorkgroup wg { .x = 256, .shared_bytes = 0 };
        auto r = gpu_create_pipeline(*d->gpu, copy_code, copy_size,
                                     d->pipeline_layout, nullptr, nullptr, 0, 0,
                                     "wnnm copy", 0, wg);
        if (std::holds_alternative<std::string>(r)) {
            return set_error(std::get<std::string>(r));
        }
        d->copy_pipe = std::get<VkPipeline>(r);
    }

    const bool hw_atomics = d->gpu->feat_atomic_float32_add;
    if (!hw_atomics &&
        vsfeel_debug_flag_alias("VSFEEL_WNNM_DEBUG", "VSFEEL_WNNM")) {
        fprintf(stderr, "[wnnm] no buffer float atomics: using the CAS "
                        "accumulator\n");
    }
    for (int p = 0; p < 3; ++p) {
        WnnmPlane & pl = d->plane[p];
        if (!pl.process) {
            continue;
        }
        const bool temporal = pl.radius > 0;
        const bool wg64 = d->group_wg == 64;
        const WnnmAux aux = pick_aux(d->io, d->bs);
        const int locs_folds = d->split_match ? pl.folds : 1;
        WnnmSpec spec {};
        spec.width = pl.width;
        spec.height = pl.height;
        spec.stride = pl.stride;
        spec.bs = d->bs;
        spec.step = d->step;
        spec.gs = d->gs;
        spec.bm_range = d->bm_range;
        spec.radius = pl.radius;
        spec.ps_num = d->ps_num;
        spec.ps_range = d->ps_range;
        spec.gx = pl.gx;
        spec.ng = pl.ng;
        spec.residual = d->residual ? 1 : 0;
        spec.adaptive = d->adaptive ? 1 : 0;
        spec.locs_cap = temporal
                            ? static_cast<int32_t>(
                                  pl.locs_elems / (int64_t(pl.ng) * locs_folds))
                            : 1;
        spec.addr_base = pl.addr_base;
        spec.sigma = pl.sigma;
        spec.acc_base = static_cast<int32_t>(pl.acc_base);
        spec.pmat_base = static_cast<int32_t>(pl.pmat_base);
        spec.trace = d->dump_frame >= 0 ? 1 : 0;
        spec.tr_base = static_cast<int32_t>(pl.trace_base);
        spec.pmat_stride =
            d->split_est
                ? int32_t(sstride)
                : static_cast<int32_t>(
                      int64_t(m) * (int64_t(d->gs) + (d->residual ? 1 : 0)));
        spec.locs_base = static_cast<int32_t>(pl.locs_base);
        spec.dist_base = static_cast<int32_t>(pl.dist_base);
        spec.match_base = static_cast<int32_t>(pl.match_base);
        // The record cache and its ring are a temporal plane's: a spatial
        // plane's record is this frame's own.
        spec.ring = d->cache ? d->ring : 1;
        spec.cache = pl.match_ring ? 1 : 0;
        spec.est_base =
            d->est_cache && temporal ? static_cast<int32_t>(pl.est_base) : -1;

        if (vsfeel_debug_flag_alias("VSFEEL_WNNM_DEBUG", "VSFEEL_WNNM")) {
            fprintf(stderr,
                    "[wnnm] plane %d: %dx%d stride=%d ng=%d grid=%ux%u "
                    "acc_base=%lld pmat_base=%lld addr_base=%d locs=%lld "
                    "pmat_stride=%d\n",
                    p, spec.width, spec.height, spec.stride, spec.ng, pl.grid_x,
                    pl.grid_y, static_cast<long long>(spec.acc_base),
                    static_cast<long long>(spec.pmat_base), spec.addr_base,
                    static_cast<long long>(pl.locs_elems), spec.pmat_stride);
        }
        auto add = [&](const std::string & tag, const uint32_t * code,
                       size_t bytes, const GpuWorkgroup & wg) -> VkPipeline {
            auto r = gpu_create_pipeline(
                *d->gpu, code, bytes, d->pipeline_layout, spec_entries.data(),
                &spec, static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                tag.c_str(), 0, wg);
            if (std::holds_alternative<std::string>(r)) {
                set_error(std::get<std::string>(r));
                return VK_NULL_HANDLE;
            }
            return std::get<VkPipeline>(r);
        };
        const std::string tag = "wnnm group p" + std::to_string(p);
        // A record-reading arm keeps the top list at the group size and drops
        // the matcher's tile, lists and staged reference block; the matcher
        // keeps the top list at the group size and drops the eigen workspace.
        const auto group_wg = [&](GroupKind kind) {
            return GpuWorkgroup { .x = d->group_wg,
                                  .shared_bytes = group_shared_bytes(
                                      qmax, d->bs, d->gs,
                                      kind == GroupKind::match_only,
                                      d->group_wg, kind == GroupKind::record) };
        };
        if (temporal && d->split_match) {
            // The temporal matcher is the fused kernel up to the point where it
            // publishes its selection.
            if (pl.match_coh) {
                const Blob matcher { wnnm_group_q8_mo4_spv,
                                     sizeof(wnnm_group_q8_mo4_spv) };
                const GpuWorkgroup cw {
                    .x = 128,
                    .shared_bytes =
                        4u * group_shared_bytes(qmax, d->bs, d->gs, true, 32)
                };
                auto r = gpu_create_pipeline(
                    *d->gpu, matcher.code, matcher.size, d->pipeline_layout,
                    spec_entries.data(), &spec,
                    static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                    (tag + " matcher").c_str(), coh_subgroup_size, cw);
                if (std::holds_alternative<std::string>(r)) {
                    return set_error(std::get<std::string>(r));
                }
                pl.match_pipe = std::get<VkPipeline>(r);
            } else {
                const Blob matcher =
                    pick_group(qmax, hw_atomics, GroupKind::match_only, wg64);
                pl.match_pipe =
                    add(tag + " matcher", matcher.code, matcher.size,
                        group_wg(GroupKind::match_only));
            }
            if (!pl.match_pipe) {
                return;
            }
        }
        if (d->split_est) {
            // The split estimate replaces the fused group kernel: the Gram and
            // the scatter are eight-lane per group, the eigen step one thread
            // per group (and needs no workgroup memory at all).
            const GpuWorkgroup lanes { .x = 128, .shared_bytes = 0 };
            const GpuWorkgroup one { .x = 256, .shared_bytes = 0 };
            pl.gram_pipe =
                add(tag + " gram", wnnm_gram_spv, sizeof(wnnm_gram_spv), lanes);
            if (!pl.gram_pipe) {
                return;
            }
            pl.solve_pipe = add(tag + " solve", wnnm_solve_spv,
                                sizeof(wnnm_solve_spv), one);
            if (!pl.solve_pipe) {
                return;
            }
            pl.apply_pipe = hw_atomics ? add(tag + " apply", wnnm_apply_spv,
                                             sizeof(wnnm_apply_spv), lanes)
                                       : add(tag + " apply", wnnm_apply_cas_spv,
                                             sizeof(wnnm_apply_cas_spv), lanes);
            if (!pl.apply_pipe) {
                return;
            }
        } else {
            // The fused estimate, or the same kernel reading the records the
            // matcher above published (a group too wide for the split solver).
            // Its LDS footprint is a function of qmax, bs and the estimate path;
            // gpu_create_pipeline checks it against the device.
            const GroupKind kind =
                pl.match_pipe ? GroupKind::record : GroupKind::fused;
            const Blob g = pick_group(qmax, hw_atomics, kind, wg64);
            pl.group_pipe = add(tag, g.code, g.size, group_wg(kind));
            if (!pl.group_pipe) {
                return;
            }
        }
        {
            // The finish tile's halo is BS-1 wide, so the shared weight window
            // grows with the block class; the blobs and this number come from
            // the same finish_bsmax().
            const GpuWorkgroup wg { .x = kWorkgroup,
                                    .shared_bytes = finish_shared_bytes(
                                        finish_bsmax(d->bs)) };
            auto r = gpu_create_pipeline(
                *d->gpu, aux.finish.code, aux.finish.size, d->pipeline_layout,
                spec_entries.data(), &spec,
                static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                ("wnnm finish p" + std::to_string(p)).c_str(), 0, wg);
            if (std::holds_alternative<std::string>(r)) {
                return set_error(std::get<std::string>(r));
            }
            pl.finish_pipe = std::get<VkPipeline>(r);
        }
        if (d->split_est && pl.radius == 0 && !d->skip_match) {
            if (pl.spatial_tiled) {
                int tile_g = 0, tile_r = 0, tile_s = 0, tile_refs = 0;
                if (!tile_shape(d->bs, d->step, tile_g, tile_r, tile_s,
                                tile_refs)) {
                    return set_error("internal: tiled matcher shape vanished");
                }
                const Blob tile = pick_tile(tile_g, tile_r, tile_s);
                if (tile.code == nullptr) {
                    return set_error("internal: tiled matcher variant missing");
                }
                const GpuWorkgroup wg { .x = 256,
                                        .shared_bytes = uint32_t(
                                            2 * 16 * 17 * sizeof(float)) };
                auto r = gpu_create_pipeline(
                    *d->gpu, tile.code, tile.size, d->pipeline_layout,
                    spec_entries.data(), &spec,
                    static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                    ("wnnm tile p" + std::to_string(p)).c_str(), 0, wg);
                if (std::holds_alternative<std::string>(r)) {
                    return set_error(std::get<std::string>(r));
                }
                pl.tile_pipe = std::get<VkPipeline>(r);
            } else if (pl.spatial_fused) {
                int sp_ww = 0;
                int sp_wh = 0;
                spatial_window(d->bs, d->bm_range, pl.width, pl.height, sp_ww,
                               sp_wh);
                const GpuWorkgroup wg { .x = 32,
                                        .shared_bytes = static_cast<uint32_t>(
                                            sp_ww * sp_wh * sizeof(float)) };
                auto r = gpu_create_pipeline(
                    *d->gpu, aux.spatial.code, aux.spatial.size,
                    d->pipeline_layout, spec_entries.data(), &spec,
                    static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                    ("wnnm spatial p" + std::to_string(p)).c_str(),
                    spatial_subgroup_size, wg);
                if (std::holds_alternative<std::string>(r)) {
                    return set_error(std::get<std::string>(r));
                }
                pl.spatial_pipe = std::get<VkPipeline>(r);
            } else {
                // The distance kernel stages its search window: 1024 floats
                // for any window up to 32x32 (see WIN_MAX in wnnm.comp).
                const GpuWorkgroup wg { .x = kWorkgroup, .shared_bytes = 4096 };
                auto r = gpu_create_pipeline(
                    *d->gpu, aux.dist.code, aux.dist.size, d->pipeline_layout,
                    spec_entries.data(), &spec,
                    static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                    ("wnnm dist p" + std::to_string(p)).c_str(), 0, wg);
                if (std::holds_alternative<std::string>(r)) {
                    return set_error(std::get<std::string>(r));
                }
                pl.dist_pipe = std::get<VkPipeline>(r);
                auto r2 = gpu_create_pipeline(
                    *d->gpu, aux.select.code, aux.select.size,
                    d->pipeline_layout, spec_entries.data(), &spec,
                    static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                    ("wnnm select p" + std::to_string(p)).c_str(), 0, wg);
                if (std::holds_alternative<std::string>(r2)) {
                    return set_error(std::get<std::string>(r2));
                }
                pl.select_pipe = std::get<VkPipeline>(r2);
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

    d->gpu_trace_frame = env_int("VSFEEL_WNNM_GPUTRACE", 100);
    d->gpu_trace = vsfeel_debug_probe("VSFEEL_WNNM_GPUTRACE") &&
                   vsfeel_probe_timestamps(*d->gpu, "WNNM");
    if (d->gpu_trace) {
        VkQueryPoolCreateInfo qp_info {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = kProbeSlots
        };
        if (d->gpu->vk->vkCreateQueryPool(d->gpu->device, &qp_info, nullptr,
                                          &d->probe.query) != VK_SUCCESS) {
            d->probe.query = VK_NULL_HANDLE;
            d->gpu_trace = false;
        }
    }
    if (d->gpu_trace) {
        auto e = gpu_make_buffer(*d->gpu, core,
                                 VkDeviceSize(kProbeSlots) * sizeof(uint64_t),
                                 d->probe.buf,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 0, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!e.empty() || d->probe.buf.mapped == nullptr) {
            d->gpu_trace = false;
        } else {
            d->probe.map = static_cast<uint64_t *>(d->probe.buf.mapped);
        }
    }

    if (vsfeel_debug_flag_alias("VSFEEL_WNNM_DEBUG", "VSFEEL_WNNM")) {
        const char * io = d->io == 2 ? "u16" : (d->io == 1 ? "f16" : "f32");
        fprintf(
            stderr,
            "[wnnm] io=%s bs=%d step=%d gs=%d bm=%d radius=%d,%d,%d "
            "ps=%d/%d qmax=%d split=%d solver=%d; per frame acc=%.1f MiB pmat=%.1f "
            "MiB locs=%.1f MiB; cache=%d ring=%d ring=%.1f MiB; est=%d "
            "est=%.1f MiB; src ring=%.1f MiB\n",
            io, d->bs, d->step, d->gs, d->bm_range, d->plane[0].radius,
            d->plane[1].radius, d->plane[2].radius, d->ps_num, d->ps_range,
            qmax, d->split_match ? 1 : 0, d->split_est ? 1 : 0,
            double(d->acc_bytes) / 1048576.0, double(d->pmat_bytes) / 1048576.0,
            double(d->locs_bytes) / 1048576.0, d->cache ? 1 : 0, d->ring,
            double(d->ring_bytes) / 1048576.0, d->est_cache ? 1 : 0,
            double(d->est_bytes) / 1048576.0,
            double(d->src_ring_bytes) / 1048576.0);
    }

    GPUWNNM * data = d.release();
    const VSRequestPattern policy =
        data->max_radius > 0 ? rpGeneral : rpStrictSpatial;
    VSFilterDependency deps[2] = { { data->node, policy },
                                   { data->ref_node, policy } };
    VSNode * result = vsapi->createVideoFilterEx2(
        "WNNM", data->vi, WNNMGetFrame, WNNMFree, fmParallel, ffGPUOutput, deps,
        data->ref_node ? 2 : 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("WNNM", -1, "filter creation failed",
                           data->gpu.get());
        WNNMFree(data, core, vsapi);
        vsapi->mapSetError(out, "WNNM: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

} // namespace

void vsfeel_register_wnnm(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    // rclip is the last documented argument, matching the reference and README;
    // device_id/num_streams are the ignored compatibility pair every filter
    // carries.
    vspapi->registerFunction("WNNM",
                             "clip:vnode:gpu;"
                             "sigma:float[]:opt;"
                             "block_size:int:opt;"
                             "block_step:int:opt;"
                             "group_size:int:opt;"
                             "bm_range:int:opt;"
                             "radius:int[]:opt;"
                             "ps_num:int:opt;"
                             "ps_range:int:opt;"
                             "residual:int:opt;"
                             "adaptive_aggregation:int:opt;"
                             "rclip:vnode:gpu:opt;"
                             "device_id:int:opt;"
                             "num_streams:int:opt;",
                             "clip:vnode:gpu;", WNNMCreate, nullptr, plugin);
}
