// SPDX-License-Identifier: GPL-3.0-or-later
//
// Motion search: Analyse, AnalyseMany and Recalculate. Ported from MVUtensils
// (https://github.com/myrsloik/mvutensils, version 2 of the GPL or later) by
// Fredrik Mellbin, which continues MVTools by Manao, A.G. Balakhnin (Fizick),
// dubhater and others.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "mv_layout.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------

constexpr int kHeads = 1024; // HEADS in the shader
constexpr int kThreads = 64; // THREADS in the shader
// The shader's specialization constants, field for field.
struct SearchSpec {
    int32_t blk;
    int32_t step_x, step_y;
    int32_t pad_x, pad_y;
    int32_t chroma;
    int32_t ss_w, ss_h;
    int32_t satd;
    int32_t pnew, pzero, pglobal;
    int32_t meander;
    int32_t smooth;
    int32_t rows;
    int32_t remember;
    int32_t together;
    int32_t threads; // a group's, ENTRY_SETTLE's and ENTRY_ROWS'
    int32_t widest;  // blocks in a row of ENTRY_ROWS'
    int32_t search;
};

// SearchSpec's `together`.
enum { kNoneTogether, kHalfPel, kTwoRings, kStepByStep };

// "search", as MVUtensils numbers them.
enum { kExhaustive = 1, kHexagons, kUneven };

// The shader's uniform block: a level, or a grid of Recalculate's.
struct alignas(256) GridInfo {
    int32_t nbx, nby;
    int32_t vec_at, vec_pitch;
    int32_t width, height;
    int32_t reach_x, reach_y;
    int32_t pel_shift;
    int32_t luma_at, luma_pitch, luma_rows;
    int32_t chroma_at, chroma_pitch, chroma_rows;
    int32_t lambda;
    int32_t range;
    uint32_t thsad;
    int32_t old_at, old_pitch, old_nbx, old_nby;
    int32_t old_blk, old_step_x, old_step_y;
    int32_t coarse, top;
    int32_t lsad;
    uint32_t badsad;
    int32_t badrange;
    int32_t bins;
};
static_assert(sizeof(GridInfo) == 256); // the largest offset alignment there is

struct SearchPush {
    int32_t directions;
    int32_t round;
    int32_t from, to;
    int32_t from_at, to_at;
    int32_t finish;
    int32_t per_group;
    int32_t turns;
    int32_t progress, steps;
    int32_t blocks;
    int32_t rows, row_groups, row_table, stagger;
    uint32_t samples;
};

struct ListHead {
    uint32_t groups[3];
    uint32_t count;
};

// The shader's Block.
constexpr VkDeviceSize kBlockBytes = 24 * sizeof(uint32_t);
constexpr int kSeen = 32; // SEEN, 4 words each
// analyse_small.comp's RECORD if PACKED, and MARGIN, in words, and a thread's turns in a
// round.
constexpr int kWindowWords = 103;
constexpr int kWindowMargin = 64;
constexpr int kTurns = 32;
// The blocks its groups start with, more in a first round that has enough of them for
// this many groups.
constexpr int kFewBlocks = 8;
constexpr int kGroups = 1024;
// The turns over which they start on the finest level. Coarser ones have too few blocks to
// wait for.
constexpr int kStagger = 4;
// A group's threads for large blocks, which take long to measure, and at blocks of 16 for all
// levels but the finest: they have few blocks, and after a cut most vectors to measure.
constexpr int kMostThreads = 128;
// ENTRY_ROWS: its WIDEST, a row's turns in a round, its rounds, and those of
// ENTRY_SETTLE before them.
constexpr int kWidest = 1024;
constexpr int kRowTurns = 4096;
constexpr int kRowRounds = 2;
constexpr int kListRounds = 2;

// What the caller chose, in the caller's units.
struct SearchArgs {
    int64_t mvlambda { 1000 };
    int64_t lsad { 400 };
    int64_t badsad { 10000 };
    int64_t thsad { 200 };
    int pnew { 25 }, pzero { 25 }, pglobal {};
    int plevel { 1 };
    int search { kHexagons };
    int searchparam { 2 }, pelsearch { 2 };
    int badrange { 24 };
    bool globalmv { true };
    bool meander { true };
    bool smooth { true };
    bool satd {};
};

// A grid's vectors: where they lie in the buffer that holds them, in blocks.
struct Grid {
    int nbx {}, nby {};
    int at {}, pitch {};
    int blk {};
    int step_x {}, step_y {};
};

struct LevelPlan {
    Grid grid;
    int info {}; // its GridInfo
    uint32_t predict_groups {}, search_groups {};
    int rounds {};
    int first_blocks {}; // in a group of the first round
    int stagger { 1 };   // the turns over which they start
    int first_head {};   // one for every step after the first round
    int row_rounds {};   // the last of them, analyse_small.comp's ENTRY_ROWS
    int work { 1 };     // see plan_levels(): how much longer a turn takes there
    int turns {};       // a thread's in a round, analyse_small.comp's
    int pieces { 1 };   // of ENTRY_FINISH, enough for any picture
    int piece_steps {}; // of each
    // See kMostCost: a round over blocks, one over rows, a piece, a pass over all pixels.
    double round_cost {}, row_cost {}, piece_cost {}, area_cost {};
    bool small {}; // analyse_small.comp's
};

// The levels share their kernels, but the finest has its own search.
struct LevelKernels {
    VkPipeline predict {}, global {};
    VkPipeline search {}, search_coarse {};
    VkPipeline finish {};
    VkPipeline window {}, settle {}, rows {};
    VkPipeline settle_coarse {}, rows_coarse {}; // of all levels but the finest
};

// One Recalculate: the vectors of one grid carried to another.
struct RecalcPlan {
    Grid grid;
    int info {};
    VkPipeline check {}, refine {};
    uint32_t groups_x {}, groups_y {};
    int head {};
};

// The buffers of one frame.
enum Scratch {
    kLists,
    kState,
    kMotion,
    kBins,
    kSeenVectors,
    kVectors,
    kScratchCount
};

struct SearchData {
    const char * name {};
    VSNode * super {};
    VSNode * vectors {}; // Recalculate's
    VSVideoInfo vi {};   // the vector clip's
    int num_frames {};

    int sample_type {}; // u16, f16, f32
    MvSuperGeometry super_geometry;
    uint32_t super_samples {};     // in a frame
    MvVectors in;                  // Recalculate: the vector clip's first frame
    MvVectors out;                 // `valid` is each frame's own
    std::vector<LevelPlan> levels; // the finest first
    LevelKernels kernels;
    std::vector<RecalcPlan> refine; // after them
    std::vector<GridInfo> infos; // a batch's, and again for every further one
    GpuBuffer info_table {};
    std::vector<ListHead> heads; // as every frame begins
    int list_blocks {};          // the second list starts here
    std::array<VkDeviceSize, kScratchCount> scratch_bytes {};
    // Every frame of the instance works in these, made by the first one. A barrier
    // waits for the whole queue, so frames could not have overlapped anyway.
    std::mutex scratch_lock;
    std::mutex frame_lock; // see search_frame()
    double most_cost {};   // of a batch, see kMostCost
    // A frame's directions are searched this many at a time, see kMostArea.
    int batch {}, batches {};
    std::array<GpuBuffer, kScratchCount> scratch {};

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    GpuPipelines pipelines;
    VSGPUExecPool * pool {};

    ~SearchData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines and layouts below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
        }
        gpu_destroy_buffer(*gpu, info_table);
        for (GpuBuffer & b : scratch) {
            gpu_destroy_buffer(*gpu, b);
        }
        pipelines.destroy(*gpu);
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
// Planning
// ---------------------------------------------------------------------------

// The vectors of a super with this block size.
static MvVectorGeometry vector_geometry(const MvSuperGeometry & s, int blk_x,
                                        int blk_y, int overlap_x, int overlap_y,
                                        bool chroma, int directions) {
    MvVectorGeometry g {};
    g.width = s.width;
    g.height = s.height;
    g.grid_w = mv_grown(s.width, blk_x, overlap_x);
    g.grid_h = mv_grown(s.height, blk_y, overlap_y);
    g.blk_x = blk_x;
    g.blk_y = blk_y;
    g.overlap_x = overlap_x;
    g.overlap_y = overlap_y;
    g.pad_x = s.pad_x;
    g.pad_y = s.pad_y;
    g.pel = s.pel;
    g.nbx = mv_blocks(g.grid_w, blk_x, overlap_x);
    g.nby = mv_blocks(g.grid_h, blk_y, overlap_y);
    g.ss_w = s.ss_w;
    g.ss_h = s.ss_h;
    g.chroma = chroma && s.chroma;
    g.bits = s.bits;
    g.sharp = s.sharp;
    g.directions = directions;
    return g;
}

// MVUtensils' scaling, and its rounding: thresholds are for an 8x8 block of 8-bit samples.
static int64_t depth_scale(int64_t value, int bits) {
    return std::llround(static_cast<double>(value) * mv_peak(bits) / 255.0);
}

static int64_t block_scale(int64_t value, const MvVectorGeometry & to) {
    return depth_scale(value, to.bits) * (to.blk_x * to.blk_y) / 64;
}

static int64_t lambda_scale(int64_t mvlambda, const MvVectorGeometry & to) {
    return depth_scale(mvlambda * (to.blk_x * to.blk_y) / 64, to.bits);
}

static Grid grid_of(const MvVectorGeometry & g) {
    return { .nbx = g.nbx,
             .nby = g.nby,
             .pitch = mv_vector_frame_w(g) / 2,
             .blk = g.blk_x,
             .step_x = g.blk_x - g.overlap_x,
             .step_y = g.blk_y - g.overlap_y };
}

// How many of a group's threads one block gets. A thread has up to four 4x4 tiles, one
// below the other, which keeps the sums cheap, or with blocks of 128 four times as many.
struct Layout {
    int cols {}, rows {};

    explicit Layout(int blk)
        : cols(blk / 4), rows(std::min({ 4, blk / 4, kThreads / cols })) {}
    // As many tiles per thread as there can be, where there are blocks enough.
    static Layout tall(int blk, int least_lanes = 1) {
        Layout l(blk);
        l.rows = std::min(std::max({ blk / 16, least_lanes / l.cols, 1 }),
                          kThreads / l.cols);
        return l;
    }
    int lanes() const {
        return cols * rows;
    }
    int blocks() const {
        return kThreads / lanes();
    }
};

static SearchSpec search_spec(const SearchData * d, const Grid & grid,
                              const Layout & layout, const SearchArgs & args) {
    const MvSuperGeometry & s = d->super_geometry;
    return { .blk = grid.blk,
             .step_x = grid.step_x,
             .step_y = grid.step_y,
             .pad_x = s.pad_x,
             .pad_y = s.pad_y,
             .chroma = d->out.geometry.chroma,
             .ss_w = s.ss_w,
             .ss_h = s.ss_h,
             .satd = args.satd,
             .pnew = args.pnew,
             .pzero = args.pzero,
             .pglobal = args.globalmv ? args.pglobal : args.pzero,
             .meander = args.meander,
             .smooth = args.smooth,
             .rows = layout.rows,
             .remember = layout.lanes() >= kSeen,
             .search = args.search };
}

// A grid on a level whose planes measure width x height; the vectors it starts
// from are `old`'s.
static GridInfo grid_info(const SearchData * d, int level, int width,
                          int height, const Grid & grid, const Grid & old) {
    const MvSuperGeometry & s = d->super_geometry;
    const MvLevel planes = mv_super_layout(s).level[level];
    return {
        .nbx = grid.nbx,
        .nby = grid.nby,
        .vec_at = grid.at,
        .vec_pitch = grid.pitch,
        .width = width,
        .height = height,
        .reach_x = s.pad_x >> level,
        .reach_y = s.pad_y >> level,
        .pel_shift = level == 0 && s.pel == 2,
        .luma_at = static_cast<int32_t>(planes.luma.offset),
        .luma_pitch = planes.luma.pitch,
        .luma_rows = planes.luma.rows,
        .chroma_at = static_cast<int32_t>(planes.chroma.offset),
        .chroma_pitch = planes.chroma.pitch,
        .chroma_rows = planes.chroma.rows,
        .old_at = old.at,
        .old_pitch = old.pitch,
        .old_nbx = old.nbx,
        .old_nby = old.nby,
        .old_blk = old.blk,
        .old_step_x = old.step_x,
        .old_step_y = old.step_y,
        .coarse = level > 0,
    };
}

// One axis of a level: the search's grid and bounds, and the planes it reads.
struct Axis {
    int blocks {}, step {};
    int size {}, reach {};
    int luma {}, luma_pad {};
    int chroma {}, chroma_pad {}; // 0 without chroma
    int ss {};
};

// Whether every block, and all that its outermost vectors lead to, lies inside the
// planes with their padding. The sums are the shader's: place(), bounds(), inside()
// and chroma_at(). What lies between those vectors is inside then, too.
static bool fits(const Axis & a, int blk, int pel_shift) {
    const auto holds = [](int at, int count, int size, int pad) {
        return at >= 0 && at + count <= size + 2 * pad;
    };
    for (int p = 0; p < a.blocks * a.step; p += a.step) {
        const int lo = -((p + a.reach) << pel_shift);
        const int most = ((a.size - p - blk + a.reach) << pel_shift) - 1;
        for (const int v : { 0, std::min(lo, most), most }) {
            const int half = (v + (v < 0 ? a.ss : 0)) >> a.ss;
            const int luma = a.luma_pad + p + (v >> pel_shift);
            const int chroma = ((a.luma_pad + p) >> a.ss) + (half >> pel_shift);
            if (!holds(luma, blk, a.luma, a.luma_pad) ||
                (a.chroma > 0 &&
                 !holds(chroma, blk >> a.ss, a.chroma, a.chroma_pad))) {
                return false;
            }
        }
    }
    return true;
}

constexpr const char * kSuperTooSmall =
    "\"super\" does not hold all that blocks of this size need; make it with the "
    "same \"blksize\" and \"overlap\".";

// A super holds what blocks of its own size need, and often that of others, too.
static std::string reach_error(const SearchData * d, int level,
                               const GridInfo & g, const Grid & grid) {
    const MvSuperGeometry & s = d->super_geometry;
    const auto [luma, chroma] = mv_super_layout(s).level[level];
    const bool colour = d->out.geometry.chroma != 0;
    const Axis x { .blocks = grid.nbx,
                   .step = grid.step_x,
                   .size = g.width,
                   .reach = g.reach_x,
                   .luma = luma.w,
                   .luma_pad = luma.pad_x,
                   .chroma = colour ? chroma.w : 0,
                   .chroma_pad = chroma.pad_x,
                   .ss = s.ss_w };
    const Axis y { .blocks = grid.nby,
                   .step = grid.step_y,
                   .size = g.height,
                   .reach = g.reach_y,
                   .luma = luma.h,
                   .luma_pad = luma.pad_y,
                   .chroma = colour ? chroma.h : 0,
                   .chroma_pad = chroma.pad_y,
                   .ss = s.ss_h };
    if (fits(x, grid.blk, g.pel_shift) && fits(y, grid.blk, g.pel_shift)) {
        return {};
    }
    return kSuperTooSmall;
}

struct Module {
    const uint32_t * code {};
    size_t size {};
};

// One kernel's modules, by sample type: u16, f16, f32.
struct Kernel {
    std::array<Module, 3> module {};
    GpuWorkgroup workgroup;
    uint32_t subgroup {}; // the size it runs best with, where there is a choice
};

// Shared memory with the most blocks per group, 16 of 8x8: 8 candidates' parts per
// thread, five arrays of candidates, near_centre and a Note per block, then
// next_block.
constexpr GpuWorkgroup kSearchGroup {
    .x = kThreads,
    .shared_bytes = (8 * kThreads + (5 * 8 + 25 + 7) * 16 + 1) * 4
};

static const Kernel kCheck {
    { { { motion_u16_check_spv, motion_u16_check_spv_size },
        { motion_f16_check_spv, motion_f16_check_spv_size },
        { motion_f32_check_spv, motion_f32_check_spv_size } } },
    kSearchGroup
};
static const Kernel kPredict {
    { { { motion_u16_predict_spv, motion_u16_predict_spv_size },
        { motion_f16_predict_spv, motion_f16_predict_spv_size },
        { motion_f32_predict_spv, motion_f32_predict_spv_size } } },
    { .x = kThreads }
};
static const Kernel kGlobal {
    { { { motion_u16_global_spv, motion_u16_global_spv_size },
        { motion_f16_global_spv, motion_f16_global_spv_size },
        { motion_f32_global_spv, motion_f32_global_spv_size } } },
    { .x = kThreads, .shared_bytes = 19 * 4 }
};
static const Kernel kSearch {
    { { { motion_u16_search_spv, motion_u16_search_spv_size },
        { motion_f16_search_spv, motion_f16_search_spv_size },
        { motion_f32_search_spv, motion_f32_search_spv_size } } },
    kSearchGroup
};
static const Kernel kWindow {
    { { { motion_u16_window_spv, motion_u16_window_spv_size },
        { motion_f16_window_spv, motion_f16_window_spv_size },
        { motion_f32_window_spv, motion_f32_window_spv_size } } },
    { .x = kThreads, .shared_bytes = 13056 }
};
static const Kernel kSettle {
    { { { motion_u16_settle_spv, motion_u16_settle_spv_size },
        { motion_f16_settle_spv, motion_f16_settle_spv_size },
        { motion_f32_settle_spv, motion_f32_settle_spv_size } } },
    { .x = kThreads, .shared_bytes = 6680 },
    32
};
static const Kernel kSettleCoarse {
    { { { motion_u16_settle_coarse_spv, motion_u16_settle_coarse_spv_size },
        { motion_f16_settle_coarse_spv, motion_f16_settle_coarse_spv_size },
        { motion_f32_settle_coarse_spv, motion_f32_settle_coarse_spv_size } } },
    { .x = kThreads, .shared_bytes = 15264 },
    32
};
static const Kernel kRows {
    { { { motion_u16_rows_spv, motion_u16_rows_spv_size },
        { motion_f16_rows_spv, motion_f16_rows_spv_size },
        { motion_f32_rows_spv, motion_f32_rows_spv_size } } },
    { .x = 32, .shared_bytes = 27604 },
    32
};
static const Kernel kFinish {
    { { { motion_u16_finish_spv, motion_u16_finish_spv_size },
        { motion_f16_finish_spv, motion_f16_finish_spv_size },
        { motion_f32_finish_spv, motion_f32_finish_spv_size } } },
    kSearchGroup
};
static const Kernel kRefine {
    { { { motion_u16_refine_spv, motion_u16_refine_spv_size },
        { motion_f16_refine_spv, motion_f16_refine_spv_size },
        { motion_f32_refine_spv, motion_f32_refine_spv_size } } },
    kSearchGroup
};

// `out` must not move until all are compiled.
static void add_pipeline(SearchData * d, const Kernel & kernel,
                         const SearchSpec & spec, VkPipeline & out) {
    constexpr uint32_t n = sizeof(SearchSpec) / sizeof(int32_t);
    std::array<VkSpecializationMapEntry, n> entries {};
    for (uint32_t i = 0; i < n; ++i) {
        entries[i] = { i, i * uint32_t { sizeof(int32_t) }, sizeof(int32_t) };
    }
    const Module & module = kernel.module[d->sample_type];
    GpuWorkgroup workgroup = kernel.workgroup;
    if (&kernel == &kRows || &kernel == &kSettle || &kernel == &kSettleCoarse) {
        workgroup.x = static_cast<uint32_t>(spec.threads);
    }
    d->pipelines.add(out, module.code, module.size, d->pipeline_layout,
                     entries.data(), &spec, n, sizeof(spec), "motion",
                     d->gpu->has_subgroup_size(kernel.subgroup, workgroup.x)
                         ? kernel.subgroup
                         : 0,
                     workgroup);
}

// Reserves room for a grid's vectors in the scratch buffer.
static void place_vectors(SearchData * d, Grid & grid, int directions) {
    grid.at = static_cast<int>(d->scratch_bytes[kVectors] / 8);
    d->scratch_bytes[kVectors] +=
        VkDeviceSize { 8 } * grid.pitch * grid.nby * directions;
}

static std::string plan_recalculate(SearchData * d, const Grid & old,
                                    const MvVectorGeometry & to, bool last,
                                    const SearchArgs & args) {
    RecalcPlan step { .grid = grid_of(to),
                      .info = static_cast<int>(d->infos.size()),
                      .head = static_cast<int>(d->heads.size()) };
    d->heads.resize(d->heads.size() + to.directions, { { 0, 1, 1 }, 0 });
    if (!last) {
        place_vectors(d, step.grid, to.directions);
    }
    // MVUtensils' Recalculate reaches as far as its super, whose blocks may
    // have grown the picture further than the new ones. Analyse's "refine"
    // uses each step's grid, as mc_degrain gives each step its own super.
    const bool own = d->name == "Recalculate"s;
    const MvSuperGeometry & s = d->super_geometry;
    // MVUtensils refuses it too, even where the padding would hold the last
    // blocks.
    if (to.grid_w > s.grid_w || to.grid_h > s.grid_h) {
        return kSuperTooSmall;
    }
    GridInfo info = grid_info(d, 0, own ? s.grid_w : to.grid_w,
                              own ? s.grid_h : to.grid_h, step.grid, old);
    if (auto e = reach_error(d, 0, info, step.grid); !e.empty()) {
        return e;
    }
    int64_t thsad = block_scale(args.thsad, to);
    if (to.chroma) {
        thsad += thsad / ((1 << to.ss_w) * (1 << to.ss_h)) * 2;
    }
    const int64_t lambda = lambda_scale(args.mvlambda, to) / (to.pel * to.pel);
    if (lambda > INT32_MAX) {
        return "\"mvlambda\" is too large for this block size.";
    }
    info.lambda = static_cast<int32_t>(lambda);
    info.range = args.pelsearch;
    // No block has a SAD this large.
    info.thsad = static_cast<uint32_t>(std::min<int64_t>(thsad, UINT32_MAX));
    d->infos.push_back(info);

    const Layout layout = Layout::tall(to.blk_x, 4); // a thread per direction
    const int per_group = layout.blocks();
    const int64_t blocks = int64_t { to.nbx } * to.nby * to.directions;
    step.groups_x = (to.nbx + per_group - 1) / per_group;
    step.groups_y = to.nby;
    d->scratch_bytes[kLists] =
        std::max<VkDeviceSize>(d->scratch_bytes[kLists], 4 * blocks);

    d->refine.push_back(step);
    RecalcPlan & plan = d->refine.back();
    SearchSpec spec = search_spec(d, step.grid, layout, args);
    add_pipeline(d, kCheck, spec, plan.check);
    spec.together = to.pel == 2 ? kHalfPel : kNoneTogether;
    spec.rows = Layout::tall(to.blk_x).rows;
    add_pipeline(d, kRefine, spec, plan.refine);
    d->most_cost += d->levels.empty() ? 0.0 : d->levels[0].area_cost;
    return {};
}

// Whether analyse_small.comp can do it. It keeps its windows inside the luma plane;
// with less padding a coarse chroma plane can be a pixel short of half of that.
static bool is_small(const MvVectorGeometry & g) {
    return g.pad_x >= 4 && g.pad_y >= 4;
}

// Its cells of half a block, as in the shader.
static std::array<int, 2> cells(const Grid & g) {
    const bool half = g.step_x * 2 == g.blk && g.step_y * 2 == g.blk;
    return half ? std::array { g.nbx + 1, g.nby + 1 }
                : std::array { 2 * g.nbx, 2 * g.nby };
}

// Whether one batch's dispatches and buffers fit the device. An Analyse batch
// works its lists off one head for all directions; a Recalculate step has a
// list per direction. A batch that fails can go in fewer directions; the caller
// retries.
static std::string batch_error(const SearchData * d) {
    const auto & most = d->gpu->limits.maxComputeWorkGroupCount;
    const int directions = d->batch;
    const auto groups_fit = [&](int64_t blocks, uint64_t x, uint64_t y,
                                uint64_t z) -> std::string {
        if (x <= most[0] && y <= most[1] && z <= most[2]) {
            return {};
        }
        return std::to_string(blocks) +
               " blocks per frame are more than this device can dispatch; use "
               "a larger \"blksize\".";
    };
    for (const LevelPlan & plan : d->levels) {
        const Grid & grid = plan.grid;
        const int64_t blocks = int64_t { grid.nbx } * grid.nby * directions;
        if (auto e = groups_fit(blocks, plan.predict_groups, 1, 1);
            !e.empty()) {
            return e;
        }
        if (auto e = groups_fit(blocks, plan.search_groups, 1, 1); !e.empty()) {
            return e;
        }
        if (plan.small) {
            const int in_group = grid.blk > 64 ? 1 : grid.blk > 8 ? 4 : 16;
            const auto [wide, high] = cells(grid);
            if (auto e = groups_fit(blocks, (wide - 1) / in_group + 1, high,
                                    directions);
                !e.empty()) {
                return e;
            }
        }
        const int per_group =
            plan.small ? kFewBlocks : Layout(grid.blk).blocks();
        if (auto e =
                groups_fit(blocks, (blocks + per_group - 1) / per_group, 1, 1);
            !e.empty()) {
            return e;
        }
        if (plan.row_rounds > 0) {
            if (auto e =
                    groups_fit(blocks, int64_t { grid.nby } * directions, 1, 1);
                !e.empty()) {
                return e;
            }
        }
        if (auto e = groups_fit(blocks, directions, 1, 1); !e.empty()) {
            return e;
        }
    }
    for (const RecalcPlan & plan : d->refine) {
        const Grid & grid = plan.grid;
        const int64_t blocks = int64_t { grid.nbx } * grid.nby * directions;
        if (auto e = groups_fit(blocks, plan.groups_x, plan.groups_y,
                                (directions + 3) / 4);
            !e.empty()) {
            return e;
        }
        const int per_group = Layout::tall(grid.blk).blocks();
        const int64_t list_blocks = int64_t { grid.nbx } * grid.nby;
        if (auto e = groups_fit(
                blocks, (list_blocks + per_group - 1) / per_group, 1, 1);
            !e.empty()) {
            return e;
        }
    }
    if (d->heads.size() > kHeads) {
        return "too many levels.";
    }
    for (int i = 0; i < kScratchCount; ++i) {
        VkDeviceSize bytes = d->scratch_bytes[i];
        if (i == kLists) {
            bytes += kHeads * sizeof(ListHead);
        }
        if (auto e =
                vsfeel_frame_scratch_error(bytes, *d->gpu, "a scratch buffer");
            !e.empty()) {
            return e;
        }
    }
    return {};
}

// Rounds over lists where no rows follow. A change travels along the scan and down, one
// block per round, or up to kTurns with analyse_small.comp. This many rounds settle all
// but a few blocks of real footage; with strong noise the serial last step has more to do.
static int rounds_for(const Grid & grid, bool small, int directions) {
    return small ? std::min(4 + grid.nbx * grid.nby * directions / 6000, 10)
                 : std::min(3 + (grid.nbx + grid.nby) / 6, 100);
}

// A driver resets a GPU whose submission runs for some seconds, and grain or noise can
// leave ENTRY_FINISH every block. So it stops after piece_steps(), about 0.1 s on an RTX
// 3060 or a Radeon 8060S, which is what all costs count in, and a frame that could pass
// kMostCost goes in several submissions.
constexpr int kPieceSteps = 20000;
constexpr double kMostCost = 5.0;
constexpr double kAtOnce = 1000.0; // blocks a round works on
// Samples times directions that one pass, analyse_small.comp's rounds and its rows settle
// in that time, with noise that leaves most blocks to the rows.
constexpr double kAreaPerCost = 5e8;
constexpr double kRoundAreaPerCost = 3.5e7;
constexpr double kRowAreaPerCost = 1.1e7;
// Blocks of 8 are four times as many as those of 16.
static double more_blocks(int blk) {
    return blk < 16 ? 4.0 : 1.0;
}
// What a frame searches at once, so that no dispatch comes near kMostCost.
constexpr double kMostArea = 4 * kRowAreaPerCost;

// With blocks of 64 a step takes the Radeon more than twice as long as with 16, and with
// twice the chroma or more every card longer.
static int piece_steps(const MvVectorGeometry & to) {
    const int steps = to.blk_x > 64   ? kPieceSteps / 8
                      : to.blk_x > 32 ? kPieceSteps / 2
                                      : kPieceSteps;
    return to.chroma && to.ss_w + to.ss_h < 2 ? steps * 3 / 5 : steps;
}

// How many steps a cross and a grid of hexagons take, with the hexagon behind them.
static int cross_steps(int range) {
    return 2 * ((range + 7) / 8) + 2 * std::max(range / 4, 1) + range / 2 + 3;
}

// How many a block's search has at most, without the wide one.
static double search_steps(const GridInfo & g, int search) {
    return g.coarse            ? g.range * (g.range + 1) / 2.0
           : search == kUneven ? cross_steps(g.range)
                               : 1.0 + std::max(g.range / 2, 1) * (g.range > 1);
}

// How many ENTRY_FINISH takes for a level at most: for every block a look, the starting
// points and the search, and the wide search of the very bad ones. The n-th of those has a
// SAD of (15 + n) / 16 times badsad at least, which bounds their number.
static double finish_steps(const GridInfo & g, const MvVectorGeometry & to,
                           int search, bool floats) {
    const double blocks = double { 1 } * g.nbx * g.nby;
    const double luma = to.blk_x * to.blk_y;
    const double chroma = to.chroma ? 2 * luma / (1 << (to.ss_w + to.ss_h)) : 0;
    const double most =
        floats ? 0x1p31 : mv_peak(to.bits) * (2 * luma + chroma);
    const double bad = std::min(blocks, 16 * most / g.badsad + 1);
    return blocks * (2 + search_steps(g, search)) + blocks / 256 + 2 +
           bad * cross_steps(g.badrange);
}

static std::string plan_levels(SearchData * d, const MvVectorGeometry & to,
                               int levels, bool last, const SearchArgs & args) {
    const int directions = to.directions;
    const MvSuperLayout super = mv_super_layout(d->super_geometry);
    d->levels.resize(levels);
    for (int l = 0; l < levels; ++l) {
        Grid & grid = d->levels[l].grid;
        grid = grid_of(to);
        grid.nbx = ((to.grid_w >> l) - to.overlap_x) / grid.step_x;
        grid.nby = ((to.grid_h >> l) - to.overlap_y) / grid.step_y;
        grid.pitch = l == 0 ? grid.pitch : grid.nbx;
        if (l > 0 || !last) {
            place_vectors(d, grid, directions);
        }
    }
    const int64_t blocks = int64_t { to.nbx } * to.nby * directions;
    const Layout layout(to.blk_x);
    d->list_blocks = static_cast<int>(blocks);
    // Two lists, then ENTRY_ROWS' table of rows.
    d->scratch_bytes[kLists] = 4 * 2 * blocks;
    if (is_small(to)) {
        d->scratch_bytes[kLists] += 4 * 3 * int64_t { to.nby } * directions;
    }
    d->scratch_bytes[kState] = kBlockBytes * blocks;
    const bool small = is_small(to);
    if (small) {
        const auto [wide, high] = cells(grid_of(to));
        const int chroma = (to.ss_w ? 6 : 10) * (to.ss_h ? 6 : 10) + 2;
        const int words =
            kWindowWords + (d->sample_type == 0 && to.blk_x <= 16 ? 0 : chroma);
        d->scratch_bytes[kSeenVectors] =
            sizeof(uint32_t) *
            (int64_t { words } * wide * high * directions + 2 * kWindowMargin);
    } else if (layout.lanes() >= kSeen) {
        d->scratch_bytes[kSeenVectors] =
            VkDeviceSize { kSeen } * 4 * sizeof(uint32_t) * blocks;
    }
    d->scratch_bytes[kMotion] = VkDeviceSize { 8 } * directions * (1 + levels);

    // A component of a coarse vector spans at most twice the padded picture.
    int bins = 64;
    for (int l = 1; l < levels; ++l) {
        const MvPlane & p = super.level[l].luma;
        while (bins <
               2 * (std::max(p.w, p.h) + 2 * std::max(p.pad_x, p.pad_y))) {
            bins *= 2;
        }
    }
    d->scratch_bytes[kBins] = VkDeviceSize { 4 } * 4 * bins * directions;

    const int64_t lsad = block_scale(args.lsad, to);
    const int64_t lambda = lambda_scale(args.mvlambda, to);
    if (lsad >= 1 << 30) {
        return "\"lsad\" is too large for this block size.";
    }
    for (int l = levels; l-- > 0;) {
        LevelPlan & level = d->levels[l];
        const MvPlane & plane = super.level[l].luma;
        const bool top = l == levels - 1;
        GridInfo info = grid_info(d, l, plane.w, plane.h, level.grid,
                                  top ? Grid {} : d->levels[l + 1].grid);
        if (auto e = reach_error(d, l, info, level.grid); !e.empty()) {
            return e;
        }
        const int up = args.plevel * l;
        if (lambda > INT32_MAX >> up) {
            return "\"mvlambda\" is too large for this block size.";
        }
        info.lambda = static_cast<int32_t>(l == 0 ? lambda / (to.pel * to.pel)
                                                  : lambda << up);
        info.range = l == 0 ? args.pelsearch : args.searchparam;
        info.coarse = l > 0 || args.search == kExhaustive;
        info.top = top;
        info.lsad = static_cast<int32_t>(lsad);
        info.badsad = static_cast<uint32_t>(
            std::min<int64_t>(block_scale(args.badsad, to), UINT32_MAX));
        info.badrange = args.badrange << info.pel_shift;
        info.bins = bins;
        level.info = static_cast<int>(d->infos.size());
        d->infos.push_back(info);

        const int64_t n =
            int64_t { level.grid.nbx } * level.grid.nby * directions;
        // Few to a group on a small level: what one has to measure, the others cannot
        // help with, and after a cut that is a lot.
        level.first_blocks = small ? static_cast<int>(std::clamp<int64_t>(
                                         n / kGroups, kFewBlocks, kThreads))
                                   : layout.blocks();
        const int per_group = level.first_blocks;
        level.predict_groups =
            static_cast<uint32_t>((n + kThreads - 1) / kThreads);
        level.search_groups =
            static_cast<uint32_t>((n + per_group - 1) / per_group);
        level.small = small;
        level.stagger = small && l == 0 ? kStagger : 1;
        // The top level's vectors depend on SADs, too, which rows do not watch.
        const bool rows = small && !top && level.grid.nbx <= kWidest;
        // A search with more steps than rings or hexagons of 2 gets fewer turns in a
        // round and more rounds.
        level.work =
            static_cast<int>(std::ceil(search_steps(info, args.search) / 3));
        // But enough that all blocks have begun after the first round.
        level.turns =
            small ? std::max(kTurns / level.work, 2 * level.stagger) : 0;
        level.row_rounds = rows ? kRowRounds * level.work : 0;
        level.rounds = rows ? kListRounds + level.row_rounds
                            : rounds_for(level.grid, small, directions);
        const double steps =
            finish_steps(info, to, args.search, d->sample_type != 0);
        level.piece_steps = piece_steps(to);
        const double most = level.piece_steps;
        level.pieces = static_cast<int>(std::ceil(steps / most));
        level.piece_cost = std::min(steps / most, 1.0);
        level.round_cost =
            n * (1 + search_steps(info, args.search)) / (kAtOnce * most);
        const double area = double { 1 } * plane.w * plane.h * directions;
        level.area_cost = area / kAreaPerCost;
        level.row_cost = more_blocks(to.blk_x) * area / kRowAreaPerCost;
        if (small) {
            const double longer =
                std::max(1.0 * level.turns * level.work / kTurns, 1.0);
            level.round_cost = std::max(level.work > 1 ? level.round_cost : 0.0,
                                        longer * more_blocks(to.blk_x) * area /
                                            kRoundAreaPerCost);
        }
        d->most_cost += level.area_cost + level.rounds * level.round_cost +
                        level.row_rounds * level.row_cost +
                        level.pieces * level.piece_cost;
        level.first_head = static_cast<int>(d->heads.size());
        d->heads.resize(d->heads.size() + level.rounds, { { 0, 1, 1 }, 0 });
    }

    SearchSpec spec = search_spec(d, d->levels[0].grid, layout, args);
    LevelKernels & k = d->kernels;
    struct Wanted {
        const Kernel & kernel;
        VkPipeline & pipeline;
        int32_t together {};
        int32_t threads { kThreads };
    };
    std::vector<Wanted> wanted { { kPredict, k.predict },
                                 { kFinish, k.finish } };
    if (small) {
        wanted.push_back({ kWindow, k.window });
        const bool large = to.blk_x > 16;
        const int row = std::clamp(2 * to.blk_x, 32, kMostThreads);
        // Shorter ways exist for rings and hexagons with a range of 2.
        const int32_t steps =
            args.pelsearch == 2 && args.search <= kHexagons ? 0 : kStepByStep;
        const int32_t coarse = args.searchparam == 2 ? 0 : kStepByStep;
        const bool rings = !steps && args.search == kExhaustive;
        wanted.push_back({ rings ? kSettleCoarse : kSettle, k.settle, steps,
                           large ? kMostThreads : kThreads });
        wanted.push_back({ kRows, k.rows, steps, row });
        if (levels > 1) {
            wanted.push_back({ coarse ? kSettle : kSettleCoarse,
                               k.settle_coarse, coarse, kMostThreads });
            // From blocks of 32 up the finest level's, which are compiled once.
            wanted.push_back(
                { kRows, k.rows_coarse, coarse, large ? row : kMostThreads });
        }
    } else {
        wanted.push_back(
            { kSearch, k.search, to.pel == 2 ? kHalfPel : kNoneTogether });
        if (levels > 1) {
            wanted.push_back(
                { kSearch, k.search_coarse,
                  args.searchparam == 2 ? kTwoRings : kNoneTogether });
        }
    }
    if (args.globalmv && levels > 1) {
        wanted.push_back({ kGlobal, k.global });
    }
    for (const auto & [kernel, pipeline, together, threads] : wanted) {
        spec.together = together;
        spec.threads = threads;
        // Only there: a clip of another width then finds the others in the cache.
        spec.widest = &kernel == &kRows ? std::min(to.nbx, kWidest) : 0;
        add_pipeline(d, kernel, spec, pipeline);
    }
    return {};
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

// So a node nobody renders is free.
static std::string make_scratch(SearchData * d, VSCore * core) {
    std::lock_guard<std::mutex> guard(d->scratch_lock);
    for (int i = 0; i < kScratchCount; ++i) {
        if (d->scratch_bytes[i] == 0 || d->scratch[i].handle) {
            continue;
        }
        if (auto e = gpu_make_buffer(*d->gpu, core, d->scratch_bytes[i],
                                     d->scratch[i],
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            !e.empty()) {
            return "scratch buffer: " + e;
        }
    }
    return {};
}

// A frame first fills parts of the scratch buffers with transfer commands: once the
// frame before is done with them, and before its own kernels.
static void transfer_barrier(const GPUDevice & g, VkCommandBuffer cmd,
                             bool before) {
    constexpr VkPipelineStageFlags2 kernels =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    constexpr VkAccessFlags2 writes = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkMemoryBarrier2 mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = before ? kernels | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
                             : VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = before ? writes : VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask =
        before ? kernels | VK_PIPELINE_STAGE_2_TRANSFER_BIT : kernels;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | writes |
                       (before ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0);
    VkDependencyInfo dep {};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    g.vk->vkCmdPipelineBarrier2(cmd, &dep);
}

// Records one frame's kernels. `from` holds Recalculate's old vectors, `to` is the
// output.
struct Recorder {
    const SearchData * d {};
    VkCommandBuffer cmd {};
    VkBuffer frames {}, from {}, to {};
    // Ends the submission and begins another, with a new `cmd` and `frames`. False when
    // that failed.
    std::function<bool(Recorder &)> next {};
    double cost {}; // of this submission so far
    int batch {};   // the one it belongs to
    std::array<VkBuffer, 2> bound {};
    int bound_info {};

    // To be called after a barrier and before a step that can take this long.
    bool make_room(double more) {
        if (cost > 0 && cost + more > kMostCost) {
            if (!next(*this)) {
                return false;
            }
            cost = 0;
            bind(bound_info, bound[0], bound[1]);
        }
        cost += more;
        return true;
    }

    void bind(int info, VkBuffer old, VkBuffer vectors) {
        bound_info = info;
        bound = { old, vectors };
        const auto or_any = [&](VkBuffer b) { return b ? b : frames; };
        const VkBuffer buffers[8] { frames,
                                    or_any(old),
                                    vectors,
                                    d->scratch[kLists].buffer,
                                    or_any(d->scratch[kState].buffer),
                                    or_any(d->scratch[kMotion].buffer),
                                    or_any(d->scratch[kBins].buffer),
                                    or_any(d->scratch[kSeenVectors].buffer) };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 8);
        const size_t of_batch = d->infos.size() / d->batches;
        gpu_push_uniform_blocks(*d->gpu, cmd, d->pipeline_layout, 8,
                                d->info_table.buffer, sizeof(GridInfo), 1,
                                (batch * of_batch + info) * sizeof(GridInfo));
    }

    // The batch's.
    int first_direction() const {
        return batch * d->batch;
    }
    int directions() const {
        return std::min(d->batch,
                        d->out.geometry.directions - first_direction());
    }

    void use(VkPipeline pipeline, SearchPush push) const {
        push.samples = d->super_samples;
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push,
                           sizeof(push));
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pipeline);
    }

    void run(VkPipeline pipeline, const SearchPush & push, uint32_t x,
             uint32_t y = 1, uint32_t z = 1) const {
        use(pipeline, push);
        d->gpu->vk->vkCmdDispatch(cmd, x, y, z);
    }

    // As many groups as the kernels before put blocks on the list.
    void run_listed(VkPipeline pipeline, const SearchPush & push,
                    int head) const {
        use(pipeline, push);
        d->gpu->vk->vkCmdDispatchIndirect(cmd, d->scratch[kLists].buffer,
                                          head * sizeof(ListHead));
    }

    // `listed`: whether a dispatch after it takes its size from a list, which waits longer.
    void barrier(bool listed = true) const {
        gpu_barrier(*d->gpu, cmd, listed);
    }

    void prepare() const {
        transfer_barrier(*d->gpu, cmd, true);
        d->gpu->vk->vkCmdUpdateBuffer(cmd, d->scratch[kLists].buffer, 0,
                                      d->heads.size() * sizeof(ListHead),
                                      d->heads.data());
        for (const Scratch s : { kMotion, kBins }) {
            if (d->scratch[s].buffer) {
                d->gpu->vk->vkCmdFillBuffer(cmd, d->scratch[s].buffer, 0,
                                            VK_WHOLE_SIZE, 0);
            }
        }
        transfer_barrier(*d->gpu, cmd, false);
    }

    bool level(const LevelPlan & plan, bool last) {
        const int directions = this->directions();
        SearchPush push { .directions = directions,
                          .finish = plan.first_head + plan.rounds - 1,
                          .turns = plan.turns,
                          .progress = static_cast<int32_t>(
                              directions * (1 + (&plan - d->levels.data()))),
                          .steps = plan.piece_steps };
        // What the last round over lists leaves goes to the rows or, without them, to
        // the serial step.
        const int lists = plan.rounds - plan.row_rounds;
        push.rows = plan.first_head + lists - 1;
        push.row_groups =
            plan.row_rounds > 0 ? plan.grid.nby * directions : directions;
        push.row_table = 2 * d->list_blocks;
        const LevelKernels & kernels = d->kernels;
        const bool finest = &plan == &d->levels[0];
        const VkPipeline search =
            plan.small ? (finest ? kernels.settle : kernels.settle_coarse)
                       : (finest ? kernels.search : kernels.search_coarse);
        const VkPipeline rows = finest ? kernels.rows : kernels.rows_coarse;
        bind(plan.info, d->scratch[kVectors].buffer,
             last ? to : d->scratch[kVectors].buffer);
        if (!make_room(plan.area_cost)) {
            return false;
        }
        if (kernels.global && !d->infos[plan.info].top) {
            run(kernels.global, push, directions);
        }
        run(kernels.predict, push, plan.predict_groups);
        barrier(false);
        if (plan.small) {
            // Four cells to a group, 16 of the smallest, or one of the largest.
            const int in_group = plan.grid.blk > 64  ? 1
                                 : plan.grid.blk > 8 ? 4
                                                     : 16;
            const auto [wide, high] = cells(plan.grid);
            run(kernels.window, push, (wide - 1) / in_group + 1, high,
                directions);
            barrier(false);
        }
        const int per_group =
            plan.small ? kFewBlocks : Layout(plan.grid.blk).blocks();
        for (int k = 0; k < plan.rounds; ++k) {
            push.round = k;
            push.from = plan.first_head + k - 1;
            push.to = plan.first_head + k;
            push.from_at = k % 2 * d->list_blocks;
            push.to_at = (k + 1) % 2 * d->list_blocks;
            push.per_group = k + 1 < lists ? per_group : 0;
            if (!make_room(k < lists ? plan.round_cost : plan.row_cost)) {
                return false;
            }
            push.blocks = k == 0 ? plan.first_blocks : per_group;
            push.stagger = plan.stagger;
            if (k == 0) {
                run(search, push, plan.search_groups);
            } else if (k < lists) {
                run_listed(search, push, push.from);
            } else {
                push.turns = kRowTurns / plan.work;
                run_listed(rows, push, push.from);
            }
            barrier();
        }
        // All go by one count: a piece that finds nothing left ends at once.
        for (int i = 0; i < plan.pieces; ++i) {
            if (i > 0) {
                barrier(false);
            }
            if (!make_room(plan.piece_cost)) {
                return false;
            }
            run_listed(kernels.finish, push, push.finish);
        }
        return true;
    }

    bool recalculate(const RecalcPlan & plan, bool first, bool last) {
        SearchPush push { .directions = directions(),
                          .to = plan.head,
                          .per_group = Layout::tall(plan.grid.blk).blocks() };
        bind(plan.info, first && from ? from : d->scratch[kVectors].buffer,
             last ? to : d->scratch[kVectors].buffer);
        if (!make_room(d->levels.empty() ? 0.0 : d->levels[0].area_cost)) {
            return false;
        }
        run(plan.check, push, plan.groups_x, plan.groups_y,
            (push.directions + 3) / 4);
        barrier();
        for (int i = 0; i < push.directions; ++i) {
            push.from = plan.head + i;
            push.from_at = i * plan.grid.nbx * plan.grid.nby;
            run_listed(plan.refine, push, push.from);
        }
        return true;
    }

    bool frame() {
        for (batch = 0; batch < d->batches; ++batch) {
            if ((batch > 0 && !next(*this)) || !search()) {
                return false;
            }
        }
        return true;
    }

    // A batch of directions.
    bool search() {
        cost = 0;
        prepare();
        for (size_t l = d->levels.size(); l-- > 0;) {
            if (!level(d->levels[l], l == 0 && d->refine.empty())) {
                return false;
            }
            if (l > 0 || !d->refine.empty()) {
                barrier(false);
            }
        }
        for (size_t i = 0; i < d->refine.size(); ++i) {
            const bool last = i + 1 == d->refine.size();
            if (!recalculate(d->refine[i], i == 0, last)) {
                return false;
            }
            if (!last) {
                barrier(false);
            }
        }
        return true;
    }
};

static const VSFrame * search_frame(SearchData * d, int n,
                                    VSFrameContext * frameCtx, VSCore * core,
                                    const VSAPI * vsapi) {
    std::vector<const VSFrame *> held;
    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    const auto release = [&] {
        for (const VSFrame * f : held) {
            vsapi->freeFrame(f);
        }
    };
    const auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error(d->name, n, message, d->gpu.get());
        vsapi->setFilterError((d->name + ": "s + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        release();
        return nullptr;
    };
    const auto fetch = [&](int f, VSNode * node) {
        const VSFrame * frame = vsapi->getFrameFilter(f, node, frameCtx);
        if (frame) {
            held.push_back(frame);
        }
        return frame;
    };
    const auto fetch_super = [&](int f, std::string & error) {
        const VSFrame * frame = fetch(f, d->super);
        MvSuperGeometry g;
        if (!frame) {
            error = "a super frame could not be fetched";
        } else if (!mv_import(frame, g, vsapi) || !(g == d->super_geometry)) {
            error = "super frame " + std::to_string(f) +
                    " was made with other arguments than the first";
        }
        return frame;
    };

    MvVectors made = d->out;
    const VSFrame * old = nullptr;
    if (d->vectors) {
        MvVectors in;
        old = fetch(n, d->vectors);
        if (!old) {
            return fail("a vector frame could not be fetched");
        }
        if (!mv_import(old, in, vsapi) || !(in.geometry == d->in.geometry)) {
            return fail("vector frame " + std::to_string(n) +
                        " was made with other arguments than the first");
        }
        made.direction = in.direction;
    }
    std::string error;
    const VSFrame * centre = fetch_super(n, error);
    if (!error.empty()) {
        return fail(error);
    }

    // The reference of a direction without one is the centre: its vectors are
    // never read, and no kernel has to know.
    std::vector<const VSFrame *> supers { centre };
    for (MvDirection & dir : made.direction) {
        const int f = n + dir.delta;
        dir.valid = dir.valid && f >= 0 && f < d->num_frames;
        supers.push_back(dir.valid ? fetch_super(f, error) : centre);
        if (!error.empty()) {
            return fail(error);
        }
    }

    dst = d->gpu->api->newGPUVideoFrame(&d->vi.format, d->vi.width,
                                        d->vi.height, centre, core);
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    vsapi->mapDeleteKey(vsapi->getFramePropertiesRW(dst), kMvSuperProp);
    mv_export(dst, made, vsapi);

    if (auto e = make_scratch(d, core); !e.empty()) {
        return fail(e);
    }
    VSVulkanPlaneInfo from {}, to {};
    if ((old && d->gpu->api->getGPUPlane(old, 0, &from)) ||
        d->gpu->api->getGPUPlane(dst, 0, &to)) {
        return fail("a vector frame is not GPU resident");
    }
    std::vector<VkDeviceAddress>
        addresses; // the centre's, then the references'
    for (const VSFrame * f : supers) {
        VSVulkanPlaneInfo info {};
        if (d->gpu->api->getGPUPlane(f, 0, &info)) {
            return fail("a super frame is not GPU resident");
        }
        addresses.push_back(plane_address(*d->gpu, info.buffer));
    }

    // A submission's recording begins, with an address table of its own.
    char errbuf[512] {};
    const auto begin = [&](Recorder & r) -> std::string {
        vsfeel_trace_mark("acquire");
        ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
        if (!ctx) {
            return "could not acquire a recording context: "s + errbuf;
        }
        vsfeel_trace_mark("record");
        GpuBuffer table {};
        if (auto e = gpu_make_buffer(
                *d->gpu, core, (1 + d->batch) * sizeof(VkDeviceAddress), table,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            !e.empty()) {
            return "address table: " + e;
        }
        d->gpu->api->gpuExecUsesBuffer(ctx, table.handle);
        if (table.mapped == nullptr) {
            return "address table is not host visible";
        }
        auto * frames = static_cast<VkDeviceAddress *>(table.mapped);
        frames[0] = addresses[0];
        std::copy_n(addresses.begin() + 1 + r.first_direction(), r.directions(),
                    frames + 1);
        store_fence();
        r.cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
        r.frames = table.buffer;
        return {};
    };
    const auto submit = [&]() -> std::string {
        for (const VSFrame * f : held) {
            d->gpu->api->gpuExecReadsFrame(ctx, f);
        }
        d->gpu->api->gpuExecWritesPlane(ctx, dst, 0);
        vsfeel_trace_mark("submit");
        uint64_t signaled = 0;
        const int submit_error =
            d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf));
        ctx = nullptr; // consumed either way
        return submit_error ? "submit failed: "s + errbuf : ""s;
    };
    // No other frame may get between the submissions of one: they share the scratch
    // buffers. A thread waits for its turn before it takes a recording context.
    std::unique_lock<std::mutex> turn(d->frame_lock, std::defer_lock);
    if (d->batches > 1 || d->most_cost > kMostCost) {
        turn.lock();
    }
    vsfeel_trace_frame_begin();
    Recorder recorder { .d = d, .from = from.buffer, .to = to.buffer };
    recorder.next = [&](Recorder & r) {
        error = submit();
        error = error.empty() ? begin(r) : error;
        return error.empty();
    };
    error = begin(recorder);
    if (!error.empty() || !recorder.frame()) {
        return fail(error);
    }
    error = submit();
    if (!error.empty()) {
        return fail(error);
    }
    release();
    return dst;
}

static const VSFrame * VS_CC SearchGetFrame(int n, int activationReason,
                                            void * instanceData,
                                            [[maybe_unused]] void ** frameData,
                                            VSFrameContext * frameCtx,
                                            VSCore * core,
                                            const VSAPI * vsapi) {

    SearchData * d = static_cast<SearchData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->super, frameCtx);
        if (d->vectors) {
            vsapi->requestFrameFilter(n, d->vectors, frameCtx);
        }
        for (const MvDirection & dir : d->out.direction) {
            const int f = n + dir.delta;
            if (f >= 0 && f < d->num_frames) {
                vsapi->requestFrameFilter(f, d->super, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }
    return search_frame(d, n, frameCtx, core, vsapi);
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC SearchFree(void * instanceData,
                             [[maybe_unused]] VSCore * core,
                             const VSAPI * vsapi) {

    SearchData * d = static_cast<SearchData *>(instanceData);

    vsapi->freeNode(d->super);
    vsapi->freeNode(d->vectors);

    delete d;
}

// Reads a pair argument whose second value repeats the first.
static std::array<int, 2> int_pair(const VSMap * in, const VSAPI * vsapi,
                                   const char * name, int fallback_x,
                                   int fallback_y) {
    int error = 0;
    const int x = vsapi->mapGetIntSaturated(in, name, 0, &error);
    if (error) {
        return { fallback_x, fallback_y };
    }
    const int y = vsapi->mapGetIntSaturated(in, name, 1, &error);
    return { x, error ? x : y };
}

static std::string block_error(int blk_x, int blk_y, int overlap_x,
                               int overlap_y, const MvSuperGeometry & s) {
    if (blk_x != blk_y || (blk_x != 8 && blk_x != 16 && blk_x != 32 &&
                           blk_x != 64 && blk_x != 128)) {
        return "\"blksize\" must be 8, 16, 32, 64 or 128.";
    }
    for (const auto & [overlap, ss] :
         { std::pair(overlap_x, s.ss_w), std::pair(overlap_y, s.ss_h) }) {
        if (overlap < 0 || overlap > blk_x / 2 || overlap % (1 << ss) != 0) {
            return "\"overlap\" must be between 0 and half of \"blksize\", "
                   "and a multiple of the chroma subsampling.";
        }
    }
    return {};
}

static std::string read_arguments(const VSMap * in, const VSAPI * vsapi,
                                  int pel, SearchArgs & args) {
    const auto number = [&](const char * name, int fallback) {
        int error = 0;
        const int v = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? fallback : v;
    };
    args.thsad = number("thsad", 200);
    args.mvlambda = number("mvlambda", 1000);
    args.lsad = number("lsad", 400);
    args.badsad = number("badsad", 10000);
    for (const auto & [name, value] :
         { std::pair("thsad", args.thsad), std::pair("mvlambda", args.mvlambda),
           std::pair("lsad", args.lsad) }) {
        if (value < 0) {
            return "\""s + name + "\" must not be negative.";
        }
    }
    args.pnew = number("pnew", 25);
    args.pzero = number("pzero", args.pnew);
    args.pglobal = number("pglobal", 0);
    for (const auto & [name, value] :
         { std::pair("pnew", args.pnew), std::pair("pzero", args.pzero),
           std::pair("pglobal", args.pglobal) }) {
        if (value < 0 || value > 256) {
            return "\""s + name + "\" must be between 0 and 256.";
        }
    }
    args.plevel = number("plevel", 1);
    if (args.plevel < 0 || args.plevel > 2) {
        return "\"plevel\" must be between 0 and 2.";
    }
    args.searchparam = std::max(number("searchparam", 2), 1);
    args.pelsearch = number("pelsearch", pel);
    if (args.pelsearch < 1) {
        return "\"pelsearch\" must be positive.";
    }
    args.badrange = number("badrange", 24);
    args.globalmv = number("globalmv", 1) != 0;
    args.meander = number("meander", 1) != 0;
    args.smooth = number("smooth", 1) != 0;
    args.satd = number("satd", 0) != 0;

    // What MVUtensils has and this port does not. The upper limits keep one
    // frame's work short enough for a GPU.
    args.search = number("search", kHexagons);
    if (args.search < kExhaustive || args.search > kUneven ||
        number("trymany", 0) != 0) {
        return "only \"search\" 1 to 3 and \"trymany\"=0 are available so far.";
    }
    if (args.searchparam > 16 || args.pelsearch > 16) {
        return "\"searchparam\" and \"pelsearch\" must be at most 16.";
    }
    if (args.badsad < 1000 || args.badrange < 0 || args.badrange > 64) {
        return "\"badsad\" must be at least 1000 and \"badrange\" between 0 "
               "and 64.";
    }
    return {};
}

// The kernels address both clips by what their properties say, so those have to fit.
static std::string super_error(const VSVideoInfo & vi,
                               const MvSuperGeometry & s) {
    const bool type_ok =
        vi.format.colorFamily == cfGray &&
        (vi.format.sampleType == stFloat
             ? vi.format.bitsPerSample == 16 || vi.format.bitsPerSample == 32
             : vi.format.bitsPerSample == 16);
    const bool sane = s.width > 0 && s.height > 0 && s.grid_w >= s.width &&
                      s.grid_h >= s.height && s.pad_x >= 0 && s.pad_y >= 0 &&
                      s.blk_x > 0 && s.blk_y > 0 && s.overlap_x >= 0 &&
                      s.overlap_y >= 0;
    if (!type_ok || !sane) {
        return "\"super\" is not a clip that vsfeel's Super made.";
    }
    if (s.ss_w < 0 || s.ss_w > 1 || s.ss_h < 0 || s.ss_h > 1 ||
        (s.pel != 1 && s.pel != 2)) {
        return "only 4:2:0, 4:2:2, 4:4:0, 4:4:4 and Gray with \"pel\" 1 or 2 are "
               "available.";
    }
    // Every plane, padding included, in the vectors' units.
    if (std::max(int64_t { s.grid_w } + 2 * int64_t { s.pad_x },
                 int64_t { s.grid_h } + 2 * int64_t { s.pad_y }) *
            s.pel >
        INT16_MAX) {
        return "the frame is too large for 16-bit vectors.";
    }
    const MvSuperLayout layout = mv_super_layout(s);
    if (vi.width != layout.frame_w || vi.height != layout.frame_h) {
        return "\"super\" was resized or cropped.";
    }
    return {};
}

static std::string vectors_error(const VSVideoInfo & vi,
                                 const MvVectorGeometry & g,
                                 const MvSuperGeometry & s) {
    if (g.width != s.width || g.height != s.height || g.pel != s.pel ||
        g.bits != s.bits) {
        return "\"vectors\" were made for another frame size, \"pel\" or bit "
               "depth than \"super\".";
    }
    if (g.blk_x != g.blk_y || !mv_vectors_fit(vi, g)) {
        return "\"vectors\" is not a clip that vsfeel's Analyse, AnalyseMany or "
               "Recalculate made.";
    }
    return {};
}

static std::string vector_range_error(const VSAPI * vsapi, VSCore * core,
                                      const VSVideoFormat & format, int width,
                                      int height, const GPUDevice & gpu) {
    int stride[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, format, width,
                                      format.bytesPerSample, stride);
        !e.empty()) {
        return e;
    }
    return vsfeel_plane_range_error(stride[0], height, format.bytesPerSample,
                                    gpu, "the vector frame");
}

// Analyse and AnalyseMany search from nothing, Recalculate starts from the
// vectors of another grid.
static void VS_CC SearchCreate(const VSMap * in, VSMap * out, void * userData,
                               VSCore * core, const VSAPI * vsapi) {

    auto d { std::make_unique<SearchData>() };
    d->name = static_cast<const char *>(userData);
    const bool recalculate = d->name == "Recalculate"s;
    d->super = vsapi->mapGetNode(in, "super", 0, nullptr);
    if (recalculate) {
        d->vectors = vsapi->mapGetNode(in, "vectors", 0, nullptr);
    }

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error(d->name, -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, (d->name + ": "s + error_message).c_str());
        vsapi->freeNode(d->super);
        vsapi->freeNode(d->vectors);
    };
    const auto number = [&](const char * name, int fallback) {
        int error = 0;
        const int v = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? fallback : v;
    };

    // Before anything is made from their sizes: a clip spliced from several sizes or
    // formats reports none.
    const VSVideoInfo * super_vi = vsapi->getVideoInfo(d->super);
    const VSVideoInfo * vectors_vi =
        recalculate ? vsapi->getVideoInfo(d->vectors) : super_vi;
    if (!vsh::isConstantVideoFormat(super_vi) ||
        !vsh::isConstantVideoFormat(vectors_vi)) {
        return set_error("the input must have a constant format and size.");
    }
    d->num_frames = super_vi->numFrames;
    d->sample_type = super_vi->format.sampleType == stInteger ? 0
                     : super_vi->format.bitsPerSample == 16   ? 1
                                                              : 2;
    if (auto e = mv_read_geometry(d->super, "super", "Super", d->super_geometry,
                                  vsapi);
        !e.empty()) {
        return set_error(e);
    }
    const MvSuperGeometry & s = d->super_geometry;
    if (auto e = super_error(*super_vi, s); !e.empty()) {
        return set_error(e);
    }
    d->super_samples =
        static_cast<uint32_t>(super_vi->width) * super_vi->height;

    int radius = 1;
    if (recalculate) {
        if (vectors_vi->numFrames != d->num_frames) {
            return set_error("\"super\" and \"vectors\" must be equally long.");
        }
        if (auto e = mv_read_geometry(d->vectors, "vectors",
                                      "Analyse, AnalyseMany or Recalculate",
                                      d->in, vsapi);
            !e.empty()) {
            return set_error(e);
        }
        if (auto e = vectors_error(*vectors_vi, d->in.geometry, s);
            !e.empty()) {
            return set_error(e);
        }
        d->out.direction = d->in.direction;
    } else {
        const bool many = d->name == "AnalyseMany"s;
        radius = many ? number("radius", 1) : 1;
        const int delta = number("delta", 1);
        if (radius < 1 || radius > kMvMaxDirections / 2 ||
            (many ? delta < 1 : delta == 0)) {
            return set_error("\"radius\" must be between 1 and " +
                             std::to_string(kMvMaxDirections / 2) +
                             ", and \"delta\" not 0; AnalyseMany's must be "
                             "positive.");
        }
        for (int64_t r = 1; r <= radius; ++r) {
            if (std::abs(r * delta) > INT32_MAX / 2) {
                return set_error("\"delta\" is too large.");
            }
            d->out.direction.push_back({ static_cast<int>(r * delta), 1 });
            if (many) {
                d->out.direction.push_back({ static_cast<int>(-r * delta), 1 });
            }
        }
    }

    SearchArgs args;
    if (auto e = read_arguments(in, vsapi, s.pel, args); !e.empty()) {
        return set_error(e);
    }
    const auto blk = int_pair(in, vsapi, "blksize", s.blk_x, s.blk_y);
    const auto overlap =
        int_pair(in, vsapi, "overlap", s.overlap_x, s.overlap_y);
    if (auto e = block_error(blk[0], blk[1], overlap[0], overlap[1], s);
        !e.empty()) {
        return set_error(e);
    }
    const int refine = recalculate ? 0 : number("refine", 0);
    if (refine < 0 || blk[0] >> std::min(refine, 8) < 8) {
        return set_error("\"refine\" must not be negative, and the last step's "
                         "blocks not smaller than 8.");
    }
    // Otherwise the smaller blocks can need more than this super holds.
    if (refine > 0 && (overlap[0] * 2 != blk[0] || overlap[1] * 2 != blk[1])) {
        return set_error("\"refine\" needs an \"overlap\" of half of "
                         "\"blksize\"; use Recalculate with others.");
    }
    const int directions = static_cast<int>(d->out.direction.size());
    const auto geometry = [&](int step) {
        MvVectorGeometry g = vector_geometry(
            s, blk[0] >> step, blk[1] >> step, overlap[0] >> step,
            overlap[1] >> step, number("chroma", 1) != 0, directions);
        g.floats = d->sample_type * 16;
        return g;
    };
    d->out.geometry = geometry(refine);
    const auto device = get_gpu_device(core, vsapi);
    if (std::holds_alternative<std::string>(device)) {
        return set_error(std::get<std::string>(device));
    }
    d->gpu = std::get<std::shared_ptr<GPUDevice>>(device);

    {
        VSVideoFormat vector_format {};
        vsapi->getVideoFormatByID(&vector_format, pfGray32, core);
        if (auto e = vector_range_error(
                vsapi, core, vector_format, mv_vector_frame_w(d->out.geometry),
                mv_vector_frame_h(d->out.geometry), *d->gpu);
            !e.empty()) {
            return set_error(e);
        }
        if (recalculate) {
            if (auto e = vector_range_error(vsapi, core, vectors_vi->format,
                                            vectors_vi->width,
                                            vectors_vi->height, *d->gpu);
                !e.empty()) {
                return set_error(e);
            }
        }
    }

    {
        // The buffers, then the grid's uniform block.
        constexpr std::array<uint32_t, 9> counts { 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        const auto result = gpu_push_set_layout(*d->gpu, counts.data(), 9, 8);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(SearchPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // A batch is planned like a frame with fewer directions.
    const MvVectorGeometry & whole = d->out.geometry;
    const double area =
        more_blocks(recalculate ? 16 : blk[0]) * whole.grid_w * whole.grid_h;
    d->batches = static_cast<int>(
        std::ceil(directions / std::max(std::floor(kMostArea / area), 1.0)));
    d->batch = (directions + d->batches - 1) / d->batches;
    const auto of_batch = [&](int step) {
        MvVectorGeometry g = geometry(step);
        g.directions = d->batch;
        return g;
    };
    d->refine.reserve(std::max(refine, 1)); // see add_pipeline()
    args.pelsearch = recalculate ? args.searchparam : args.pelsearch;
    // Every vector around: with noise a frame would take seconds.
    if (args.search == kExhaustive && args.pelsearch > 4) {
        return set_error("with \"search\"=1, \""s +
                         (recalculate ? "searchparam" : "pelsearch") +
                         "\" must be at most 4.");
    }
    int levels = 0;
    if (!recalculate) {
        const MvVectorGeometry finest = of_batch(0);
        if (finest.grid_w > s.grid_w || finest.grid_h > s.grid_h) {
            return set_error(kSuperTooSmall);
        }
        int most = 0;
        while (finest.grid_w >> most >= blk[0] &&
               finest.grid_h >> most >= blk[1]) {
            ++most;
        }
        // Not positive: all that hold a block but that many, or what the super has.
        const int wanted = number("levels", 0);
        levels = wanted > 0 ? wanted : std::min(most + wanted, s.levels);
        if (levels < 1 || levels > std::min(most, s.levels)) {
            return set_error("\"levels\" must leave 1 to " +
                             std::to_string(std::min(most, s.levels)) +
                             " levels for this frame, block size and super.");
        }
    }
    const auto clear_plan = [&] {
        d->pipelines = GpuPipelines {};
        d->levels.clear();
        d->refine.clear();
        d->infos.clear();
        d->heads.clear();
        d->kernels = LevelKernels {};
        d->scratch_bytes.fill(0);
        d->most_cost = 0;
        d->list_blocks = 0;
    };
    const SearchArgs base_args = args;
    for (;;) {
        clear_plan();
        args = base_args;
        if (recalculate) {
            if (auto e = plan_recalculate(d.get(), grid_of(d->in.geometry),
                                          of_batch(0), true, args);
                !e.empty()) {
                return set_error(e);
            }
        } else {
            if (auto e = plan_levels(d.get(), of_batch(0), levels, refine == 0,
                                     args);
                !e.empty()) {
                return set_error(e);
            }
            Grid old = d->levels[0].grid;
            args.pelsearch = 2;
            args.search = kHexagons;
            for (int i = 1; i <= refine; ++i) {
                if (auto e = plan_recalculate(d.get(), old, of_batch(i),
                                              i == refine, args);
                    !e.empty()) {
                    return set_error(e);
                }
                old = d->refine.back().grid;
            }
        }
        std::string e = batch_error(d.get());
        if (e.empty()) {
            break;
        }
        if (d->batch == 1) {
            return set_error(e);
        }
        const int next = d->batch - 1;
        d->batches = (directions + next - 1) / next;
        d->batch = (directions + d->batches - 1) / d->batches;
    }
    if (auto e = d->pipelines.compile(*d->gpu); !e.empty()) {
        return set_error(e);
    }
    // The further batches' vectors lie behind the first one's, in the output and in a
    // Recalculate's input; everything else they share.
    const size_t infos = d->infos.size();
    const int last = refine > 0    ? d->refine.back().info
                     : recalculate ? 0
                                   : d->levels[0].info;
    for (int b = 1; b < d->batches; ++b) {
        for (size_t i = 0; i < infos; ++i) {
            GridInfo info = d->infos[i];
            if (static_cast<int>(i) == last) {
                info.vec_at += b * d->batch * info.nby * info.vec_pitch;
            }
            if (recalculate) {
                info.old_at += b * d->batch * info.old_nby * info.old_pitch;
            }
            d->infos.push_back(info);
        }
    }
    if (d->heads.size() > kHeads) {
        return set_error("too many levels.");
    }
    d->scratch_bytes[kLists] += kHeads * sizeof(ListHead);
    for (const VkDeviceSize bytes : d->scratch_bytes) {
        if (auto e =
                vsfeel_frame_scratch_error(bytes, *d->gpu, "a scratch buffer");
            !e.empty()) {
            return set_error(e);
        }
    }

    d->vi = *super_vi;
    vsapi->getVideoFormatByID(&d->vi.format, pfGray32, core);
    d->vi.width = mv_vector_frame_w(d->out.geometry);
    d->vi.height = mv_vector_frame_h(d->out.geometry);

    char err[512] {};
    d->pool = d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
    if (d->pool == nullptr) {
        return set_error("createGPUExecPool failed: "s + err);
    }
    if (auto e = vsfeel_upload_table(*d->gpu, core, d->pool, d->infos.data(),
                                     d->infos.size() * sizeof(GridInfo),
                                     d->info_table,
                                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        !e.empty()) {
        return set_error("grid table: " + e);
    }

    SearchData * data = d.release();
    const VSFilterDependency deps[2] = { { data->super, rpGeneral },
                                         { data->vectors, rpStrictSpatial } };
    VSNode * result = vsapi->createVideoFilterEx2(
        data->name, &data->vi, SearchGetFrame, SearchFree, fmParallel,
        ffGPUOutput, deps, recalculate ? 2 : 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        const std::string message = data->name + ": filter creation failed"s;
        SearchFree(data, core, vsapi);
        vsapi->mapSetError(out, message.c_str());
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_motion(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    const std::string analyse = "super:vnode:gpu;"
                                "blksize:int[]:opt;"
                                "levels:int:opt;"
                                "search:int:opt;"
                                "searchparam:int:opt;"
                                "pelsearch:int:opt;"
                                "mvlambda:int:opt;"
                                "chroma:int:opt;"
                                "delta:int:opt;"
                                "lsad:int:opt;"
                                "plevel:int:opt;"
                                "globalmv:int:opt;"
                                "pnew:int:opt;"
                                "pzero:int:opt;"
                                "pglobal:int:opt;"
                                "overlap:int[]:opt;"
                                "badsad:int:opt;"
                                "badrange:int:opt;"
                                "meander:int:opt;"
                                "trymany:int:opt;"
                                "satd:int:opt;"
                                "refine:int:opt;"
                                "thsad:int:opt;";
    static char names[3][12] { "Analyse", "AnalyseMany", "Recalculate" };
    vspapi->registerFunction(names[0], analyse.c_str(), "clip:vnode:gpu;",
                             SearchCreate, names[0], plugin);
    vspapi->registerFunction(names[1], (analyse + "radius:int:opt;").c_str(),
                             "clip:vnode:gpu;", SearchCreate, names[1], plugin);
    vspapi->registerFunction(names[2],
                             "super:vnode:gpu;"
                             "vectors:vnode:gpu;"
                             "thsad:int:opt;"
                             "smooth:int:opt;"
                             "blksize:int[]:opt;"
                             "search:int:opt;"
                             "searchparam:int:opt;"
                             "mvlambda:int:opt;"
                             "chroma:int:opt;"
                             "pnew:int:opt;"
                             "overlap:int[]:opt;"
                             "meander:int:opt;"
                             "satd:int:opt;",
                             "clip:vnode:gpu;", SearchCreate, names[2], plugin);
}
