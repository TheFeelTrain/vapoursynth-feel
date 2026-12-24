#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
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
#include <list>
#include <memory>
#include <string>
#include <tuple>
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
// A frame is three passes: match every block of the step lattice, estimate its
// group and add the patches to the weighted sums of the frames they belong to,
// then divide. At radius > 0 the sums live in a ring that outlasts the frame.

constexpr int kMaxRadius = 15;
constexpr int kMaxList = 64; // group_size cap (KMAXL in wnnm.comp)
// The largest group_size wnnm_group.comp solves in registers; above it ENTRY_ROWS
// gives every matrix row a thread.
constexpr int kSplitEstimateGroups = 16;
// ps_num sizes the temporal matcher's list arrays (KMAXL in wnnm.comp), so it
// stops where they do; the reference allows 256.
constexpr int kMaxPsNum = 64;
// Search-radius cap: the window is clamped to the plane anyway, and this keeps
// 2*range+1 and the search rectangle well inside int.
constexpr int kMaxRange = 4096;
constexpr int kWorkgroup = 128;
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
    int32_t trace;
    int32_t tr_base;
    int32_t ring;
};

static constexpr std::array<VkSpecializationMapEntry, 21> spec_entries { {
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
    { 19, offsetof(WnnmSpec, trace), sizeof(int32_t) },
    { 20, offsetof(WnnmSpec, tr_base), sizeof(int32_t) },
    { 24, offsetof(WnnmSpec, ring), sizeof(int32_t) },
} };

// The spatial matcher's shapes: one 32-lane subgroup per reference block,
// 128 threads sharing its staged window, or 128 threads reading the plane, for
// a window too wide for shared memory.
enum class SpatialKind { subgroup, wide, far };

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

    // The matcher of a temporal plane, or of any plane the spatial and tiled
    // kernels do not take.
    VkPipeline match_pipe {};
    // The estimate and scatter: wnnm_group.comp, or ENTRY_ROWS for a wide group.
    VkPipeline group_pipe {};
    // Lanes of wnnm_group.comp's 128 that own a group together.
    int share { 8 };
    VkPipeline finish_pipe {};
    VkPipeline spatial_pipe {};
    VkPipeline tile_pipe {};

    // The plane's weighted sums and weights: `acc_elems` per output frame, from
    // `acc_base` in the frame's scratch, or in the persistent ring of a temporal
    // plane.
    int64_t acc_base {};
    int64_t acc_elems {};
    int64_t trace_base {};
    // Per searched centre: its match records and its search locations.
    int64_t match_elems {};
    int64_t locs_elems {};
    // The frame whose sums each ring slot holds, or INT_MIN, and the centres
    // already added to them: bit i is centre frame - radius + i.
    struct Slot {
        int frame { INT_MIN };
        uint32_t added {};
    };
    std::vector<Slot> slots;
    // Which spatial kernel an untiled plane matches with.
    SpatialKind spatial {};
    // Overlapping spatial split matcher shares 4x4 tile distances across the
    // references that contain them (8x8 blocks at step 4).
    bool spatial_tiled {};
    // Blocks up to 8x8 and groups up to 16 match with wnnm_match.comp.
    bool match_cols {};
    // An older matcher with shared memory and at most 64 threads a group, which
    // must not start beside another kernel.
    bool match_alone {};

    uint32_t grid_x {};
    uint32_t grid_y {};
    std::array<TilePass, 4> tile_passes {};
    int tile_pass_count {};
    uint32_t finish_x {};
    uint32_t finish_y {};
};

// The lock from record to submit, handed to the waiting frame nearest to the last
// one: neighbours that record in a row find each other's centres in a small ring.
// Only a frame whose inputs are ready waits, so a missing one holds up nobody.
class FrameTurn {
    struct Waiter {
        int n {};
        uint64_t due {};
        std::condition_variable ready {};
        bool go {};
    };
    // Newer frames that may overtake a waiting one before it goes first, so two
    // readers at different places in the clip both advance.
    static constexpr uint64_t kPatience = 8;
    std::mutex lock_;
    std::list<Waiter> waiting_;
    uint64_t turns_ {};
    int last_ {};
    bool busy_ {};

  public:
    void take(int n) {
        std::unique_lock<std::mutex> l(lock_);
        if (busy_) {
            const auto self = waiting_.emplace(
                waiting_.end(), n, turns_ + waiting_.size() + kPatience);
            self->ready.wait(l, [&] { return self->go; });
            waiting_.erase(self);
        }
        busy_ = true;
        last_ = n;
    }
    void give() {
        const std::lock_guard<std::mutex> l(lock_);
        ++turns_;
        const auto rank = [this](const Waiter & w) {
            return std::tuple(turns_ <= w.due, std::abs(w.n - last_), w.n);
        };
        const auto next =
            std::min_element(waiting_.begin(), waiting_.end(),
                             [&](const Waiter & a, const Waiter & b) {
                                 return rank(a) < rank(b);
                             });
        if (next == waiting_.end()) {
            busy_ = false;
            return;
        }
        next->go = true;
        next->ready.notify_one();
    }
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

// The probe slots: a start stamp and one per phase (match, estimate, finish).
constexpr int kProbeSlots = 4;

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

    int64_t acc_bytes {}, locs_bytes {}, match_bytes {};
    int addr_elems {}; // address-table entries over all planes
    // At radius > 0 a centre's group feeds 2r+1 output frames. It is searched and
    // solved once, and its patches go straight into the sums of all of them, so
    // those live in a persistent ring of `ring` frames instead of the scratch.
    int ring { 1 };
    GpuBuffer ring_buf;
    int64_t ring_bytes {};
    // The frame recorded last: sums are started for the frames ahead of it.
    int last_n { -1 };
    FrameTurn turn;
    // Whether frames share the temporal sums or the source ring.
    bool takes_turns {};
    // Capacity each optional cache was planned against, released with the
    // instance.
    CacheClaim cache_claim {};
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
    // The estimate is wnnm_group.comp (group_size <= 16, and the subgroup shuffle
    // it needs is available), not the kernel for wider groups.
    bool split_est {};
    bool skip_group {}; // ablation: record the match phase without the estimate
    bool skip_match {}; // ablation: the estimate without the match phase
    bool host_timing {};
    // Frame-path debug prints, read once at creation (a getenv per frame is
    // not acceptable on a hot path); mirrors host_timing.
    bool debug {};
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
        gpu_destroy_buffer(*gpu, src_ring);
        std::vector<VkPipeline> pipes { copy_pipe };
        pipes.reserve(1 + plane.size() * 10);
        for (const auto & p : plane) {
            pipes.push_back(p.match_pipe);
            pipes.push_back(p.group_pipe);
            pipes.push_back(p.finish_pipe);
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

// The finish kernel's tile (FIN_ROWS in wnnm.comp): a thread per column of block
// origins, block_size - 1 more of them than pixels, and 16 rows.
constexpr int kFinishRows = 16;

struct Blob {
    const uint32_t * code;
    size_t size;
};

static Blob pick_finish(int io) {
    return io == 2   ? Blob { wnnm_finish_u16_spv, sizeof(wnnm_finish_u16_spv) }
           : io == 1 ? Blob { wnnm_finish_f16_spv, sizeof(wnnm_finish_f16_spv) }
                     : Blob { wnnm_finish_spv, sizeof(wnnm_finish_spv) };
}

static Blob pick_spatial(SpatialKind kind) {
    switch (kind) {
    case SpatialKind::wide:
        return { wnnm_spatial_wide_spv, sizeof(wnnm_spatial_wide_spv) };
    case SpatialKind::far:
        return { wnnm_spatial_far_spv, sizeof(wnnm_spatial_far_spv) };
    default:
        return { wnnm_spatial_spv, sizeof(wnnm_spatial_spv) };
    }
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
    // The estimate: bit t is set when the frame at t in the centre's window takes
    // its patches. The finish: the element offset of the frame's sums.
    uint32_t dests;
    // Element offsets of the searched centre's match records and locations.
    int32_t record;
    int32_t locs;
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

// Static LDS of the temporal matcher at `tf` threads, for gpu_create_pipeline to
// check against the device. tools/shader_limits.py cannot attribute it.
static constexpr uint32_t matcher_shared_bytes(int bs, int gs, uint32_t tf) {
    // top_{e,xy,t}[GS], top_n; cand[TFULL], tile_{e,xy}[TFULL],
    // merg_{e,xy}[SELCAP], tile_n; fr_{e,xy}[KMAXL], fr_n, loc_n,
    // ctr_xy[KMAXL], ctr_n, seed_order[KMAXL]; refblk[BS*BS].
    return (uint32_t(gs) * 3u + 1u + tf * 3u + 32u * 2u + 1u + 64u * 4u + 3u +
            uint32_t(bs) * uint32_t(bs)) *
           4u;
}

// The built modules' numbers, for the formula above to stay honest.
static_assert(matcher_shared_bytes(8, 8, 32) == 2036);
static_assert(matcher_shared_bytes(8, 8, 64) == 2036 + 3 * 32 * 4);

// The row solver's parked[] (rows padded to even, squared), plus its boxes where
// the rows talk through shared memory.
static constexpr uint32_t rows_shared_bytes(int rows, bool subgroup) {
    const uint32_t rk = uint32_t(rows + (rows & 1));
    return (rk * rk + (subgroup ? 0u : 32u * 32u + 2u * 32u)) * 4u;
}

// The 128-thread spatial matchers' part_{e,i}[128] and sel_{e,i}[8].
constexpr uint32_t kSpatialListBytes = (128u + 8u) * 2u * 4u;

// The spatial matcher's staged window, matching WIN_W/WIN_H in wnnm.comp.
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

// A whole-queue barrier: the temporal sums and the source rings are shared with
// earlier frames, so what touches them starts behind everything already submitted
// on the compute queue (the same cross-submission handoff the BM3D ring relies
// on).
static void record_queue_barrier(const GPUDevice & gpu, VkCommandBuffer cmd) {
    gpu_queue_barrier(gpu, cmd);
}

// One centre a frame has to search and estimate for a plane.
struct WnnmWork {
    int plane {};
    int fold {};
    uint32_t dests {};
    int32_t record {};
    int32_t locs {};
};

// The centres plane `pl` still lacks for frame n, and the frames each one is added
// to: n itself, and the frames ahead in reading order, which start their sums
// here. `slots` is the plane's state after this frame, `fresh` the slots to clear
// before it and `ahead` those the next frame in order would have to clear.
static void wnnm_plan(const WnnmPlane & pl, int p, int n, int nf, int ring,
                      bool forward, std::vector<WnnmPlane::Slot> & slots,
                      std::vector<int> & fresh, std::vector<int> & ahead,
                      std::vector<WnnmWork> & work) {
    const int r = pl.radius;
    const auto start = [&](int f, std::vector<int> & cleared) {
        if (slots[f % ring].frame != f) {
            slots[f % ring] = { f, 0 };
            cleared.push_back(f % ring);
        }
    };
    const auto lacks = [&](int i) {
        const int c = n - r + i;
        return c >= 0 && c < nf && !(slots[n % ring].added & (1u << i));
    };
    // Every slot gets its frame before any centre is added: a frame ahead may take
    // the slot of one behind, which then must get no more patches.
    start(n, fresh);
    for (int i = 0; i <= 2 * r; ++i) {
        for (int k = 1; lacks(i) && k <= (forward ? i : 2 * r - i); ++k) {
            const int f = forward ? n + k : n - k;
            if (f >= 0 && f < nf && k < ring) {
                start(f, fresh);
            }
        }
    }
    if (const int f = n + 2 * r + 1; forward && f < nf && f - n < ring) {
        start(f, ahead);
    }
    for (int i = 0; i <= 2 * r; ++i) {
        if (!lacks(i)) {
            continue;
        }
        WnnmWork w { .plane = p, .fold = i };
        for (int t = 0; t <= 2 * r; ++t) {
            const int f = n - 2 * r + i + t;
            if (f < 0) {
                continue;
            }
            WnnmPlane::Slot & slot = slots[f % ring];
            const uint32_t bit = 1u << (2 * r - t);
            if (slot.frame == f && !(slot.added & bit)) {
                slot.added |= bit;
                w.dests |= 1u << t;
            }
        }
        work.push_back(w);
    }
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

    // The temporal sums and the source rings are shared between submissions.
    // Holding the turn from here to the submit is what makes record order the
    // submission order they need; without it a later frame can enqueue its copy
    // before the frame whose slot it overwrites.
    struct Turn {
        FrameTurn * turn {};
        ~Turn() {
            if (turn) {
                turn->give();
            }
        }
    } turn;
    if (d->takes_turns) {
        d->turn.take(n);
        turn.turn = &d->turn;
    }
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

    GpuBuffer acc_buf {}, locs_buf {}, addr_buf {}, tr_buf {}, match_buf {};
    const bool widened = d->elem_bytes == 2;
    // What this frame has to search and estimate. The ring's state moves on only
    // once the frame is submitted.
    std::vector<WnnmWork> work;
    std::array<std::vector<WnnmPlane::Slot>, 3> slots;
    std::array<std::vector<int>, 3> fresh, ahead;
    VkDeviceSize match_bytes = 0, locs_bytes = 0;
    for (int p = 0; p < 3; ++p) {
        const WnnmPlane & dpl = d->plane[p];
        if (!dpl.process) {
            continue;
        }
        const size_t before = work.size();
        if (dpl.radius == 0) {
            work.push_back({ .plane = p, .dests = 1u });
        } else {
            slots[p] = dpl.slots;
            wnnm_plan(dpl, p, n, nf, d->ring, n > d->last_n, slots[p], fresh[p],
                      ahead[p], work);
        }
        for (size_t i = before; i < work.size(); ++i) {
            work[i].record = static_cast<int32_t>(match_bytes / 4);
            work[i].locs = static_cast<int32_t>(locs_bytes / 4);
            match_bytes += VkDeviceSize(dpl.match_elems) * 4;
            locs_bytes += VkDeviceSize(dpl.locs_elems) * 4;
        }
        if (d->debug && dpl.radius > 0) {
            fprintf(stderr, "[wnnm] n=%d p=%d cached %d of %d folds\n", n, p,
                    dpl.folds - static_cast<int>(work.size() - before),
                    dpl.folds);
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
    if (locs_bytes) {
        if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, locs_bytes, locs_buf);
            !e.empty()) {
            return fail("location scratch: " + e);
        }
    }
    if (match_bytes) {
        if (auto e =
                gpu_frame_buffer(*d->gpu, core, ctx, match_bytes, match_buf);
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
    const VkDeviceAddress ring_base =
        widened ? plane_address(*d->gpu, d->src_ring.buffer) : 0;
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
            if (widened) {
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
            table[base + l] = plane_address(*d->gpu, sp.buffer);
            table[base + dpl.wl + l] = plane_address(*d->gpu, pp.buffer);
        }
    }
    // A 2-byte window's clamped positions collapse to one conversion each; the
    // count is the dedup's only observable.
    if (widened && d->debug) {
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

    // The source ring is shared with other frames: this one may overwrite what an
    // earlier submission still reads, so it starts behind everything queued. So do
    // the older matchers with 32 or 64 threads: NVIDIA's 620 driver runs those up
    // to 2.8x slower beside another kernel (gpu_barrier). Otherwise the matching
    // runs beside the end of the previous frame.
    bool alone = widened;
    for (const WnnmPlane & pln : d->plane) {
        alone = alone || (pln.process && pln.match_alone);
    }
    if (alone) {
        record_queue_barrier(*d->gpu, cmd);
    }
    if (d->acc_bytes) {
        d->gpu->vk->vkCmdFillBuffer(cmd, acc_buf.buffer, 0, d->acc_bytes, 0);
    }
    const auto clear_sums = [&](const std::array<std::vector<int>, 3> & which) {
        bool any = false;
        for (int p = 0; p < 3; ++p) {
            const VkDeviceSize bytes = VkDeviceSize(d->plane[p].acc_elems) * 4;
            for (const int slot : which[p]) {
                d->gpu->vk->vkCmdFillBuffer(
                    cmd, d->ring_buf.buffer,
                    VkDeviceSize(d->plane[p].acc_base) * 4 + bytes * slot,
                    bytes, 0);
                any = true;
            }
        }
        return any;
    };

    // Widen the window's 2-byte planes into the ring, which the matcher and the
    // estimate read.
    if (!copies.empty()) {
        for (const WnnmCopy & c : copies) {
            const VkBuffer bufs[2] { c.src, d->src_ring.buffer };
            gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, bufs, 2);
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          d->copy_pipe);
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
        gpu_barrier(*d->gpu, cmd, alone);
    }

    vsfeel_trace_mark("dispatch");
    // Phase-major rather than plane-major: every per-plane region (sums, match
    // records, address table) is disjoint, so the planes' dispatches inside one
    // phase can run together. A barrier is only needed between phases, where the
    // next one reads what the previous wrote.
    const auto bind = [&](const WnnmPlane & pln, VkBuffer dst_buf) {
        const VkBuffer sums =
            pln.radius > 0 ? d->ring_buf.buffer : acc_buf.buffer;
        const VkBuffer buffers[6] {
            addr_buf.buffer,
            sums,
            locs_buf.buffer ? locs_buf.buffer : sums,
            dst_buf,
            tr_buf.buffer ? tr_buf.buffer : sums,
            match_buf.buffer ? match_buf.buffer : sums,
        };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 6);
    };
    // Match every centre this frame is the first to need. Each has its own records
    // and locations, so one barrier covers all the dispatches of a phase.
    if (!work.empty() && !d->skip_match) {
        for (const WnnmWork & w : work) {
            const WnnmPlane & pln = d->plane[w.plane];
            bind(pln, dst_plane[w.plane]);
            WnnmPush push { .pn = n,
                            .frames = nf,
                            .fold = w.fold,
                            .record = w.record,
                            .locs = w.locs };
            if (pln.spatial_tiled) {
                d->gpu->vk->vkCmdBindPipeline(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pln.tile_pipe);
                for (int tp = 0; tp < pln.tile_pass_count; ++tp) {
                    const WnnmPlane::TilePass & pass = pln.tile_passes[tp];
                    push.tile_ox = pass.ox;
                    push.tile_oy = pass.oy;
                    push.tile_cols = pass.cols;
                    push.tile_rows = pass.rows;
                    push.tile_gx_base = pass.gx_base;
                    push.tile_gy_base = pass.gy_base;
                    gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                                       sizeof(push));
                    d->gpu->vk->vkCmdDispatch(cmd, pass.grid_x, pass.grid_y, 1);
                }
                continue;
            }
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pln.match_pipe ? pln.match_pipe
                                                         : pln.spatial_pipe);
            d->gpu->vk->vkCmdDispatch(cmd, pln.grid_x, pln.grid_y, 1);
        }
    }
    // The estimate reads the matches and adds to sums that were just cleared or
    // that earlier frames may still use: wait for all of it.
    record_queue_barrier(*d->gpu, cmd);
    if (clear_sums(fresh)) {
        record_queue_barrier(*d->gpu, cmd);
    }
    probe_ts();
    // Estimate their groups and add the patches to the frames they belong to.
    if (!work.empty() && !d->skip_group) {
        for (const WnnmWork & w : work) {
            const WnnmPlane & pln = d->plane[w.plane];
            bind(pln, dst_plane[w.plane]);
            const WnnmPush push { .pn = n,
                                  .frames = nf,
                                  .fold = w.fold,
                                  .dests = w.dests,
                                  .record = w.record };
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                               sizeof(push));
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pln.group_pipe);
            if (d->split_est) {
                d->gpu->vk->vkCmdDispatch(
                    cmd, (uint32_t(pln.ng) * uint32_t(pln.share) + 127) / 128,
                    1, 1);
            } else {
                d->gpu->vk->vkCmdDispatch(cmd, pln.grid_x, pln.grid_y, 1);
            }
        }
        // Covers the clear below too: a patch that lands nowhere still adds zero
        // to some slot, which may be the one being cleared.
        record_queue_barrier(*d->gpu, cmd);
    }
    probe_ts();
    // Normalize: the scatter's atomics have to be visible, so this phase starts
    // behind the barrier above.
    for (int p = 0; p < 3; ++p) {
        WnnmPlane & pln = d->plane[p];
        if (!pln.process) {
            continue;
        }
        bind(pln, dst_plane[p]);
        // A native store inverts the copy's widening, per plane and per frame
        // (the range is a frame property).
        const WnnmRange range = wnnm_range(
            d->vi->format, p, wnnm_full_range(center, d->vi->format, vsapi));
        const int slot = pln.radius > 0 ? n % d->ring : 0;
        const WnnmPush out {
            .pn = n,
            .frames = nf,
            .out_scale = d->io == 2 ? 1.0f / range.gain : 0.0f,
            .out_bias = d->io == 2 ? range.offset : 0.0f,
            .dests = static_cast<uint32_t>(pln.acc_base + slot * pln.acc_elems),
        };
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &out, sizeof(out));
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pln.finish_pipe);
        d->gpu->vk->vkCmdDispatch(cmd, pln.finish_x, pln.finish_y, 1);
    }
    // The sums the next frame in reading order will start; it waits for this frame
    // before it adds to them.
    clear_sums(ahead);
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
    // The centres are now submitted, so a later frame may count on their patches.
    for (int p = 0; p < 3; ++p) {
        if (d->plane[p].process && d->plane[p].radius > 0) {
            d->plane[p].slots = std::move(slots[p]);
        }
    }
    // Only frames with a temporal plane hold the turn that guards it.
    if (d->max_radius > 0) {
        d->last_n = n;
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
            const char * names[3] { "match", "estimate", "finish" };
            for (int k = 1; k < probe_slot; ++k) {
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
                // Only the folds this frame searched have a trace record.
                std::vector<int> dump_folds;
                for (const WnnmWork & w : work) {
                    if (w.plane == p) {
                        dump_folds.push_back(w.fold);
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
        // ENTRY_ROWS gives each matrix row one of its 32 threads; the reference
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

    // wnnm_group.comp shares a group's pixels among the eight lanes of a cluster,
    // so it needs shuffles and at least one cluster in a subgroup. Without them,
    // and above 16 patches, a group takes the temporal matcher and the kernel for
    // wider groups at any radius.
    d->split_est = d->gs <= kSplitEstimateGroups &&
                   !env_flag("VSFEEL_WNNM_NOSPLIT") &&
                   d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
                   d->gpu->subgroup_size >= 8;
    // Any subgroup of eight lanes or more works; AMD pairs instructions only in
    // one of 32.
    uint32_t group_subgroup_size = 0;
    if (!d->gpu->resolve_subgroup_size(32, 128, group_subgroup_size)) {
        group_subgroup_size = 0;
    }
    // The spatial matcher resolves the lanes of a 32-lane subgroup with
    // shuffles, so it needs shuffle support and a 32-lane wave.
    bool spatial_ok = false;
    uint32_t spatial_subgroup_size = 0;
    // The matchers that keep a list per lane hold eight.
    const bool short_list = d->split_est && d->gs <= 8;
    if (short_list && !env_flag("VSFEEL_WNNM_NOSPATIAL") &&
        d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) {
        spatial_ok =
            d->gpu->resolve_subgroup_size(32, 32, spatial_subgroup_size);
    }
    // The column matcher works in two 16-lane halves of one 32-lane subgroup.
    uint32_t cols_subgroup_size = 0;
    const bool cols_ok =
        !env_flag("VSFEEL_WNNM_NOSPATIAL") &&
        d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                 VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                                 VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
        d->gpu->resolve_subgroup_size(32, 128, cols_subgroup_size);

    // Matcher workgroup width. The temporal matcher owns one block per
    // workgroup and stages one candidate per lane in its selection tile, so a
    // wave64-only device fills a wave at 64 threads (TFULL=64). A device that
    // can launch 32-lane waves keeps the measured 32-thread shape even when it
    // reports 64 as its default subgroup size: RADV does, and it is ~1% slower
    // at 64 threads on the target, which is what a 32-lane wave predicts.
    // VSFEEL_WNNM_GROUP_WG forces one for an A/B or to exercise the other arm.
    const bool can_narrow =
        d->gpu->subgroup_size_control && d->gpu->min_subgroup_size <= 32;
    d->group_wg = (d->gpu->subgroup_size >= 64 && !can_narrow) ? 64u : 32u;
    if (const int forced = env_int("VSFEEL_WNNM_GROUP_WG", 0); forced > 0) {
        if (forced != 32 && forced != 64) {
            return set_error("\"VSFEEL_WNNM_GROUP_WG\" must be 32 or 64.");
        }
        d->group_wg = static_cast<uint32_t>(forced);
    }
    // The estimate for wider groups gives each thread a matrix row, and the rows
    // exchange values in registers where one subgroup holds all 32.
    uint32_t rows_subgroup_size = 0;
    const bool rows_subgroup =
        d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                 VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
        d->gpu->resolve_subgroup_size(32, 32, rows_subgroup_size);
    if (vsfeel_device_info_enabled()) {
        fprintf(stderr, "[wnnm] matcher: %u threads (%u-lane subgroups)\n",
                d->group_wg, d->gpu->subgroup_size);
    }

    // Geometry and per-plane scratch. The kernel's group lattice is the
    // reference's `min(_x, temp_c)` walk. The layout runs again when the ring of
    // temporal sums has to shrink.
    const int64_t vram = static_cast<int64_t>(vsfeel_vram_limit(*d->gpu, core));
    // A searched centre feeds the frames up to 2r ahead. The four behind keep
    // their sums while neighbours record out of order. One is enough to run, at
    // the cost of repeating every search.
    d->ring = d->max_radius > 0 && !env_flag("VSFEEL_WNNM_NOCACHE")
                  ? d->max_folds + 4
                  : 1;
    auto layout = [&] {
        int64_t acc_off = 0, ring_off = 0, locs_off = 0, match_off = 0;
        int64_t addr_off = 0;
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
            pl.spatial = SpatialKind::subgroup;
            pl.tile_pass_count = 0;
            if (short_list && pl.radius == 0 &&
                !env_flag("VSFEEL_WNNM_NOSPATIAL")) {
                int tile_g = 0, tile_r = 0, tile_s = 0, tile_refs = 0;
                if (tile_shape(d->bs, d->step, tile_g, tile_r, tile_s,
                               tile_refs) &&
                    temp_c % tile_g == 0 && temp_r % tile_g == 0 &&
                    d->gpu->limits.maxComputeWorkGroupInvocations >= 256 &&
                    d->gpu->limits.maxComputeWorkGroupSize[0] >= 256 &&
                    d->gpu->limits.maxComputeSharedMemorySize >=
                        16u * 16u * 16u * sizeof(float)) {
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
            pl.match_cols = d->split_est && cols_ok && !pl.spatial_tiled &&
                            d->bs <= 8 && d->ps_num <= std::min(d->gs, 8) &&
                            std::bit_width(uint32_t(pl.width)) +
                                    std::bit_width(uint32_t(pl.height)) +
                                    std::bit_width(uint32_t(2 * pl.radius)) <=
                                32;
            if (short_list && pl.radius == 0 && !pl.spatial_tiled) {
                int sp_ww = 0;
                int sp_wh = 0;
                spatial_window(d->bs, d->bm_range, pl.width, pl.height, sp_ww,
                               sp_wh);
                const uint64_t sp_elems = uint64_t(sp_ww) * uint64_t(sp_wh);
                const uint32_t shared =
                    d->gpu->limits.maxComputeSharedMemorySize;
                const uint64_t lane_window =
                    uint64_t(vsfeel_tuning(*d->gpu).wnnm_lane_window);
                // One subgroup per block wins while its window is small. A
                // staged window pays until it no longer fits or a small block
                // reads it too few times (measured on a Radeon 8060S).
                if (spatial_ok && sp_elems <= lane_window &&
                    sp_elems * sizeof(float) <= shared) {
                    pl.spatial = SpatialKind::subgroup;
                } else if (sp_elems <= 128u * uint64_t(m) &&
                           sp_elems * sizeof(float) + kSpatialListBytes <=
                               shared) {
                    pl.spatial = SpatialKind::wide;
                } else {
                    pl.spatial = SpatialKind::far;
                }
            }
            pl.match_alone = !pl.match_cols && !pl.spatial_tiled &&
                             (pl.radius > 0 || !short_list ||
                              pl.spatial == SpatialKind::subgroup);
            // Eight lanes a group keep the patches of fewer groups in flight, which
            // the caches need when they are large or come from several frames. Four
            // solve many small groups faster.
            pl.share = d->gs > 8 || pl.radius > 0 || d->bs > 8 ? 8 : 4;
            // wnnm_group.comp's dispatch is 1D, so its workgroup count has no Y
            // fold and must be checked here.
            if (d->split_est && !d->skip_group) {
                const uint64_t max_x =
                    d->gpu->limits.maxComputeWorkGroupCount[0];
                const uint64_t grid = (uint64_t(pl.ng) * pl.share + 127) / 128;
                if (grid > max_x) {
                    return "plane " + std::to_string(p) +
                           "'s WNNM estimate grid needs " +
                           std::to_string(grid) +
                           " workgroups, more than this device can dispatch (" +
                           std::to_string(max_x) +
                           "); increase block_step or reduce the frame size";
                }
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
            const int across = kWorkgroup - d->bs + 1;
            pl.finish_x = uint32_t((pl.width + across - 1) / across);
            pl.finish_y = uint32_t((pl.height + kFinishRows - 1) / kFinishRows);

            pl.acc_elems = int64_t(2) * pl.width * pl.height;
            if (pl.radius > 0 && !pl.match_cols) {
                const int area = std::min(2 * d->bm_range + 1, temp_r + 1) *
                                 std::min(2 * d->bm_range + 1, temp_c + 1);
                const int centers = std::min(d->ps_num, area);
                const int rect = std::min(2 * d->ps_range + 1, temp_c + 1) *
                                 std::min(2 * d->ps_range + 1, temp_r + 1);
                pl.locs_elems =
                    int64_t(pl.ng) *
                    std::min<int64_t>(int64_t(centers) * rect,
                                      int64_t(temp_c + 1) * (temp_r + 1));
            } else {
                // Only the older temporal matcher lists its search locations.
                pl.locs_elems = 0;
            }
            // Element offsets, kept 32-byte aligned so that every region starts
            // on a cache line.
            const auto align = [](int64_t v) { return (v + 7) & ~int64_t(7); };
            pl.acc_elems = align(pl.acc_elems);
            pl.match_elems = align(int64_t(pl.ng) * (1 + 2 * d->gs));
            pl.locs_elems = align(pl.locs_elems);
            if (pl.radius > 0) {
                pl.acc_base = ring_off;
                ring_off += pl.acc_elems * d->ring;
            } else {
                pl.acc_base = acc_off;
                acc_off += pl.acc_elems;
            }
            // A frame searches every fold when none of its neighbours ran.
            locs_off += pl.locs_elems * pl.folds;
            match_off += pl.match_elems * pl.folds;
        }
        d->addr_elems = static_cast<int>(addr_off);
        d->acc_bytes = acc_off * int64_t(sizeof(float));
        d->ring_bytes = ring_off * int64_t(sizeof(float));
        d->locs_bytes = locs_off * int64_t(sizeof(uint32_t));
        d->match_bytes = match_off * int64_t(sizeof(uint32_t));
        // The kernels address these regions with signed 32-bit indices, so
        // every region (and its base) has to stay below 2^31 elements.
        constexpr int64_t kIndexMax = INT64_C(1) << 31;
        if (acc_off >= kIndexMax || locs_off >= kIndexMax ||
            match_off >= kIndexMax) {
            return std::string("the scratch layout exceeds the 2^31-element "
                               "index range; lower \"block_size\", "
                               "\"group_size\" or \"radius\".");
        }
        return std::string();
    };
    if (auto e = layout(); !e.empty()) {
        return set_error(e);
    }
    if (d->max_radius > 0) {
        // The ring is optional past its first slot: it claims capacity from the
        // graph and gives up slots until it fits the grant, one descriptor and
        // the kernels' 32-bit indices.
        d->cache_claim =
            vsfeel_cache_claim(*d->gpu, core, VkDeviceSize(d->ring_bytes));
        const int64_t most = std::min<int64_t>(
            d->cache_claim.granted,
            std::min<int64_t>(
                static_cast<int64_t>(d->gpu->limits.maxStorageBufferRange),
                vram > 0 ? vram / 4 : (INT64_C(1) << 33) - 1));
        while (d->ring > 1 && d->ring_bytes > most) {
            --d->ring;
            if (auto e = layout(); !e.empty()) {
                return set_error(e);
            }
        }
        vsfeel_cache_shrink(d->cache_claim, VkDeviceSize(d->ring_bytes));
    }
    // Native 16-bit transport: widen the window's planes into a persistent f32
    // ring, because the matcher and the estimate each read a source sample more
    // than once and a typed load would put the conversion in their inner loops.
    // A slot is keyed by frame number, one per window frame plus one. It can be
    // reused while an earlier frame's kernels still read it, which the per-frame
    // queue barrier orders. The ring is sized before anything is allocated so an
    // addressing overflow costs no memory.
    if (d->elem_bytes == 2) {
        d->src_slots = 4 * d->max_radius + 2;
        d->src_sets = d->ref_node ? 2 : 1;
        VkDeviceSize elems = 0;
        for (int st = 0; st < d->src_sets; ++st) {
            for (int p = 0; p < 3; ++p) {
                const WnnmPlane & pl = d->plane[p];
                if (!pl.process) {
                    continue;
                }
                d->src_off[st][p] = elems;
                // The copy kernel takes a slot's first element as a 32-bit offset;
                // its region runs to the next plane's first slot.
                const VkDeviceSize end =
                    elems + VkDeviceSize(d->src_slots) * VkDeviceSize(pl.npix);
                if (end > VkDeviceSize(UINT32_MAX) + 1) {
                    return set_error(
                        "the 16 bit conversion ring's plane " +
                        std::to_string(p) + " region ends at element " +
                        std::to_string(end) +
                        ", past the copy kernel's 32-bit addressing; use a "
                        "float clip or a smaller radius");
                }
                elems += VkDeviceSize(d->src_slots) * VkDeviceSize(pl.npix);
            }
        }
        d->src_ring_bytes = int64_t(elems) * int64_t(sizeof(float));
    }
    if (d->max_radius > 0) {
        // Allocated before any pipeline is specialized: its length is baked into
        // their constants. A failed allocation leaves the shortest ring.
        auto e = env_flag("VSFEEL_WNNM_NORING")
                     ? "a forced ring allocation failure"s
                     : gpu_make_buffer(*d->gpu, core,
                                       VkDeviceSize(d->ring_bytes), d->ring_buf,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!e.empty()) {
            d->ring = 1;
            if (auto e2 = layout(); !e2.empty()) {
                return set_error(e2);
            }
            vsfeel_cache_shrink(d->cache_claim, VkDeviceSize(d->ring_bytes));
            e = gpu_make_buffer(*d->gpu, core, VkDeviceSize(d->ring_bytes),
                                d->ring_buf,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        }
        if (!e.empty()) {
            return set_error("temporal sums: " + e);
        }
        for (auto & pl : d->plane) {
            pl.slots.assign(static_cast<size_t>(d->ring), {});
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
    const int64_t per_frame = d->acc_bytes + d->locs_bytes + d->match_bytes;
    {
        if (vram > 0 && per_frame > vram / 8) {
            return set_error(
                "per-frame scratch (" + std::to_string(per_frame) +
                " bytes) exceeds one eighth of the VRAM allowance; "
                "lower block_size/group_size or radius");
        }
        const int64_t largest = std::max(
            { d->acc_bytes, d->ring_bytes, d->locs_bytes, d->match_bytes });
        if (largest >
            static_cast<int64_t>(d->gpu->limits.maxStorageBufferRange)) {
            return set_error("the largest per-frame scratch buffer (" +
                             std::to_string(largest) +
                             " bytes) exceeds this device's "
                             "maxStorageBufferRange");
        }
    }

    // Allocate the conversion ring sized above.
    if (d->elem_bytes == 2) {
        const VkDeviceSize limit = vsfeel_vram_limit(*d->gpu, core);
        if (limit > 0 && d->src_ring_bytes > int64_t(limit / 4)) {
            return set_error("the 16 bit conversion ring (" +
                             std::to_string(d->src_ring_bytes >> 20) +
                             " MiB) exceeds a quarter of the VRAM allowance; "
                             "use a smaller radius");
        }
        // The kernels read the ring through the address table, so the buffer needs
        // a device address.
        if (auto e = gpu_make_buffer(
                *d->gpu, core, VkDeviceSize(d->src_ring_bytes), d->src_ring,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
            !e.empty()) {
            return set_error("conversion ring: " + e);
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
        const int groups = pl.match_cols ? (pl.ng + 3) / 4 : pl.ng;
        if (!vsfeel_fold_grid(d->gpu->limits, groups, "WNNM group grid",
                              pl.grid_x, pl.grid_y, err)) {
            return set_error(err);
        }
    }

    // Pipelines: one set per processed plane (the geometry is baked into
    // specialization constants).
    {
        const auto result = gpu_push_set_layout(*d->gpu, 6);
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
        const Blob finish = pick_finish(d->io);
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
        spec.locs_cap =
            temporal ? static_cast<int32_t>(pl.locs_elems / int64_t(pl.ng)) : 1;
        spec.addr_base = pl.addr_base;
        spec.sigma = pl.sigma;
        spec.acc_base = static_cast<int32_t>(pl.acc_base);
        spec.trace = d->dump_frame >= 0 ? 1 : 0;
        spec.tr_base = static_cast<int32_t>(pl.trace_base);
        spec.ring = d->ring;

        if (vsfeel_debug_flag_alias("VSFEEL_WNNM_DEBUG", "VSFEEL_WNNM")) {
            fprintf(stderr,
                    "[wnnm] plane %d: %dx%d stride=%d ng=%d grid=%ux%u "
                    "acc_base=%lld addr_base=%d locs=%lld\n",
                    p, spec.width, spec.height, spec.stride, spec.ng, pl.grid_x,
                    pl.grid_y, static_cast<long long>(spec.acc_base),
                    spec.addr_base, static_cast<long long>(pl.locs_elems));
        }
        auto add = [&](const std::string & tag, const uint32_t * code,
                       size_t bytes, const GpuWorkgroup & wg,
                       uint32_t subgroup = 0, bool full = false) -> VkPipeline {
            auto r = gpu_create_pipeline(
                *d->gpu, code, bytes, d->pipeline_layout, spec_entries.data(),
                &spec, static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                tag.c_str(), subgroup, wg, full);
            if (std::holds_alternative<std::string>(r)) {
                set_error(std::get<std::string>(r));
                return VK_NULL_HANDLE;
            }
            return std::get<VkPipeline>(r);
        };
        const std::string tag = "wnnm group p" + std::to_string(p);
        if (temporal || !short_list || pl.match_cols) {
            const uint32_t threads = pl.match_cols ? 128 : d->group_wg;
            const Blob matcher =
                pl.match_cols && d->gs <= 8
                    ? Blob { wnnm_match8_spv, sizeof(wnnm_match8_spv) }
                : pl.match_cols
                    ? Blob { wnnm_match16_spv, sizeof(wnnm_match16_spv) }
                : threads == 64
                    ? Blob { wnnm_match_wg64_spv, sizeof(wnnm_match_wg64_spv) }
                    : Blob { wnnm_match_wg32_spv, sizeof(wnnm_match_wg32_spv) };
            pl.match_pipe = add(
                tag + " matcher", matcher.code, matcher.size,
                GpuWorkgroup { .x = threads,
                               .shared_bytes =
                                   pl.match_cols ? 0u
                                                 : matcher_shared_bytes(
                                                       d->bs, d->gs, threads) },
                pl.match_cols ? cols_subgroup_size : 0);
            if (!pl.match_pipe) {
                return;
            }
        }
        if (d->split_est) {
#define WNNM_GROUP_BLOB(name)                                                  \
    (hw_atomics ? Blob { name##_spv, sizeof(name##_spv) }                      \
                : Blob { name##_cas_spv, sizeof(name##_cas_spv) })
            const Blob group = d->gs > 8 ? WNNM_GROUP_BLOB(wnnm_group16)
                               : pl.share == 8
                                   ? WNNM_GROUP_BLOB(wnnm_group8_wide)
                                   : WNNM_GROUP_BLOB(wnnm_group8);
#undef WNNM_GROUP_BLOB
            pl.group_pipe =
                add(tag + " estimate", group.code, group.size,
                    GpuWorkgroup { .x = 128, .shared_bytes = 0 },
                    group_subgroup_size, d->gpu->compute_full_subgroups);
        } else {
            const Blob rows =
                rows_subgroup
                    ? (hw_atomics
                           ? Blob { wnnm_rows_spv, sizeof(wnnm_rows_spv) }
                           : Blob { wnnm_rows_cas_spv,
                                    sizeof(wnnm_rows_cas_spv) })
                    : (hw_atomics ? Blob { wnnm_rows_shared_spv,
                                           sizeof(wnnm_rows_shared_spv) }
                                  : Blob { wnnm_rows_shared_cas_spv,
                                           sizeof(wnnm_rows_shared_cas_spv) });
            pl.group_pipe =
                add(tag + (rows_subgroup ? " rows" : " rows (shared memory)"),
                    rows.code, rows.size,
                    GpuWorkgroup { .x = 32,
                                   .shared_bytes =
                                       rows_shared_bytes(d->q, rows_subgroup) },
                    rows_subgroup ? rows_subgroup_size : 0,
                    rows_subgroup && d->gpu->compute_full_subgroups);
        }
        if (!pl.group_pipe) {
            return;
        }
        {
            const GpuWorkgroup wg { .x = kWorkgroup,
                                    .shared_bytes = kFinishRows * kWorkgroup *
                                                    uint32_t(sizeof(float)) };
            auto r = gpu_create_pipeline(
                *d->gpu, finish.code, finish.size, d->pipeline_layout,
                spec_entries.data(), &spec,
                static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                ("wnnm finish p" + std::to_string(p)).c_str(), 0, wg);
            if (std::holds_alternative<std::string>(r)) {
                return set_error(std::get<std::string>(r));
            }
            pl.finish_pipe = std::get<VkPipeline>(r);
        }
        if (short_list && pl.radius == 0 && !d->skip_match && !pl.match_cols) {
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
                                            16 * 16 * 16 * sizeof(float)) };
                auto r = gpu_create_pipeline(
                    *d->gpu, tile.code, tile.size, d->pipeline_layout,
                    spec_entries.data(), &spec,
                    static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                    ("wnnm tile p" + std::to_string(p)).c_str(), 0, wg);
                if (std::holds_alternative<std::string>(r)) {
                    return set_error(std::get<std::string>(r));
                }
                pl.tile_pipe = std::get<VkPipeline>(r);
            } else {
                int sp_ww = 0;
                int sp_wh = 0;
                spatial_window(d->bs, d->bm_range, pl.width, pl.height, sp_ww,
                               sp_wh);
                const Blob spatial = pick_spatial(pl.spatial);
                // The 128-thread shapes take any subgroup of eight lanes or
                // more, which the estimate already asked for.
                const bool one = pl.spatial == SpatialKind::subgroup;
                const int staged =
                    pl.spatial == SpatialKind::far ? 0 : sp_ww * sp_wh;
                const GpuWorkgroup wg {
                    .x = one ? 32u : 128u,
                    .shared_bytes = uint32_t(staged) * uint32_t(sizeof(float)) +
                                    (one ? 0u : kSpatialListBytes)
                };
                auto r = gpu_create_pipeline(
                    *d->gpu, spatial.code, spatial.size, d->pipeline_layout,
                    spec_entries.data(), &spec,
                    static_cast<uint32_t>(spec_entries.size()), sizeof(spec),
                    ("wnnm spatial p" + std::to_string(p)).c_str(),
                    one ? spatial_subgroup_size : 0, wg,
                    !one && d->gpu->compute_full_subgroups);
                if (std::holds_alternative<std::string>(r)) {
                    return set_error(std::get<std::string>(r));
                }
                pl.spatial_pipe = std::get<VkPipeline>(r);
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
        fprintf(stderr,
                "[wnnm] io=%s bs=%d step=%d gs=%d bm=%d radius=%d,%d,%d "
                "ps=%d/%d split=%d; per frame acc=%.1f MiB match=%.1f MiB "
                "locs=%.1f MiB; ring=%d ring=%.1f MiB; src ring=%.1f MiB\n",
                io, d->bs, d->step, d->gs, d->bm_range, d->plane[0].radius,
                d->plane[1].radius, d->plane[2].radius, d->ps_num, d->ps_range,
                d->split_est ? 1 : 0, double(d->acc_bytes) / 1048576.0,
                double(d->match_bytes) / 1048576.0,
                double(d->locs_bytes) / 1048576.0, d->ring,
                double(d->ring_bytes) / 1048576.0,
                double(d->src_ring_bytes) / 1048576.0);
    }

    d->takes_turns = d->max_radius > 0 || d->elem_bytes == 2;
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
                             "rclip:vnode:gpu:opt;",
                             "clip:vnode:gpu;", WNNMCreate, nullptr, plugin);
}
