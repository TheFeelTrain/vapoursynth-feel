#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "fused.h"
#include "resize.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// vsdeband's Grainer; grainer.comp describes the passes. Everything random that
// has to be drawn in turn is drawn here, once: all frames share one table.

constexpr uint32_t kBindings = 7;
constexpr int kLaneColumns = 32;
constexpr int kLaneRows = 8;
constexpr int kAverageColumns = 64;
constexpr int kAverageRows = 32;
constexpr int kTile = 39;  // of the scaling pass, each way
constexpr int kTaps = 6;   // of a scaling table's entry, without shrinking
constexpr int kSteps = 4;  // of scaling
constexpr int kNoAxis = 2; // for a step
constexpr int kMaxRadius = 15;
constexpr int kSites = 9; // scaling tables down, see GrainerPlane
constexpr int kSitesPerWord = 6;
constexpr int kMaxSeeds = 256;
constexpr double kMaxStrength = 65535.0;
constexpr double kMinSize = 0.01;
// 24 weights per sample, which is what grainer.comp has room for
constexpr double kMinScale = 0.25;
// Samples in the shared memory of a pass that shrinks
constexpr int kTileSamples = 7844;
// Samples of grain in one submission, for each compute unit. fbm_simplex takes a Radeon
// 8060S about 0.1 s for them, and drivers reset a GPU after 2 s.
constexpr int64_t kMostSamples = 1 << 24;

enum GrainType {
    kSource = -2, // the plane of the clip, for neutral_out
    kNone,
    kGauss,
    kPerlin,
    kSimplex,
    kFbm,
    kPoisson,
    kPlacebo,
    kTypes
};
constexpr std::array<const char *, kTypes> kTypeNames {
    "gauss", "perlin", "simplex", "fbm_simplex", "poisson", "placebo"
};

// Where grain has to end on one side: at the end of the clip's range, at that of the full
// one, or at a value of the user's.
enum GrainLimit { kLimitRange, kLimitFull, kLimitOwn };

// Tells vs-jetpack's flags from limits, which arrive as the same numbers: 0 and 1 are flags
// as a pair, and as the high one alone where it makes no sense as a limit.
static std::array<GrainLimit, 2> limit_kinds(double low, double high,
                                             bool float_chroma) {
    const auto flag = [](double v) { return v == 0.0 || v == 1.0; };
    const auto kind = [](double v) {
        return v == 0.0 ? kLimitFull : kLimitRange;
    };
    if (flag(low) && flag(high)) {
        return { kind(low), kind(high) };
    }
    const bool grey = float_chroma && high == 0.0 && low < 0.0;
    return { kLimitOwn, flag(high) && !grey ? kind(high) : kLimitOwn };
}

struct GrainerSpec {
    int32_t width {}, height {}, bits {}, type {};
    float strength {};
    VkBool32 fixed {};
    int32_t every {}, seeds {}, seed_at {}, data_at {}, x_at {}, y_at {},
        stride {};
    VkBool32 wide {};
    int32_t count {};
    std::array<uint32_t, 3> key {};
    int32_t planes {}, rank {};
    std::array<int32_t, kSteps> axes { kNoAxis, kNoAxis, kNoAxis, kNoAxis };
    int32_t radius {};
    float weight {};
    VkBool32 chroma {};
    int32_t edges {};
    float edge_scale {};
    int32_t colors {};
    VkBool32 luma {};
    float luma_scaling {};
    int32_t subsampled_x {}, subsampled_y {};
    VkBool32 sums {}, level {}, alone {};
    int32_t plane {};
    VkBool32 bright { VK_TRUE };
    float part {}; // of a frame in the average over time
    int32_t mask_at {};
    // For the pass that shrinks, see `fit_tile`.
    int32_t tile { kTile };
    std::array<int32_t, kSteps> taps {};
    std::array<int32_t, 2> sides {};
    int32_t second_at {}, total_at {};
};

struct GrainerPush {
    int32_t src_stride, dst_stride, luma_stride, chroma_stride, frame;
    float low, high, color_scale;
    int32_t flags;
    std::array<int32_t, kSteps> axis_at, axis_length;
    int32_t luma_width, luma_height;
    float site_x, site_y;
    std::array<uint32_t, 6> sites;
    int32_t first_row;
};

struct GrainerPlane {
    bool process {};
    GrainerSpec spec {};
    std::array<GrainLimit, 2> limit_kinds {}; // low and high
    std::array<float, 2> limits {};           // for kLimitOwn
    // Places and lengths of the scaling tables. Behind each other are those for the places
    // where samples can sit: across, on the left or centred; down, centred, at the top or
    // at the bottom, for whole frames, bottom fields and top fields.
    std::array<int32_t, kSteps> axis_at {}, axis_length {};
    uint32_t grid_x {}, grid_y {};
    int64_t row_samples {}; // of grain for a row of tiles, if the pass shrinks
    VkPipeline sums {}, last {};
};

struct GrainerData {
    const char * name {}; // Grainer or AddNoise
    VSNode * node {};
    const VSVideoInfo * vi {};
    std::array<GrainerPlane, 3> planes {};
    // Of the frames of grain that belong to frame 0, the first one, and how many follow
    int first_frame {}, more_frames {};
    bool scaled {};
    float color_slope { -1.0f };

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    VkPipeline average {};
    GpuPipelines pipelines;
    GpuBuffer table {};
    VSGPUExecPool * pool {};

    ~GrainerData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so the
        // pipelines, layouts and buffers below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
        }
        gpu_destroy_buffer(*gpu, table);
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
// vs-noise's random numbers
// ---------------------------------------------------------------------------
//
// From vs-noise (https://github.com/wwww-wwww/vs-noise) by w, GPL-3.0-or-later, a
// fork of HolyWu's VapourSynth version of AddGrain. The order of the draws and of the
// float operations is what makes the grain the same.

static uint64_t next_random(uint64_t & state) {
    state = 1664525ULL * state + 1013904223ULL;
    return state;
}

// From 0 up to 1.
static float next_uniform(uint64_t & state) {
    const auto low = static_cast<uint32_t>(next_random(state));
    return std::bit_cast<float>(0x3F800000U | (low & 0x007FFFFFU)) - 1.0f;
}

// With this check the compiler leaves out the call for negative numbers, which would
// need the C library that it builds with.
static float root(float v) {
    return v > 0.0f ? std::sqrt(v) : 0.0f;
}

struct GaussRandom {
    uint64_t state {};
    bool has_kept {};
    float kept {}; // they come in pairs

    float next(float variance) {
        if (variance == 0.0f) {
            return 0.0f;
        }
        float v = kept;
        if (!has_kept) {
            float a = 0.0f;
            float b = 0.0f;
            float square = 0.0f;
            do {
                a = 2.0f * next_uniform(state) - 1.0f;
                b = 2.0f * next_uniform(state) - 1.0f;
                square = a * a + b * b;
            } while (square >= 1.0f || square == 0.0f);
            const float factor = root(-2.0f * std::log(square) / square);
            kept = a * factor;
            v = b * factor;
        }
        has_kept = !has_kept;
        return v * root(variance);
    }
};

struct NoisePlan {
    int width {}, height {}; // of a plane of the layer
    float variance {};
    int stride {}, rows {};

    int64_t size() const {
        return static_cast<int64_t>(stride) * rows;
    }
};

// PCG, and a shuffle with it.
static void shuffle(std::array<uint8_t, 256> & table, uint64_t state) {
    const auto next = [&state] {
        const uint64_t old = state;
        state = old * 6364136223846793005ULL + 0xDA3E39CB94B95BDBULL;
        const uint32_t mixed = static_cast<uint32_t>((old >> 18) ^ old) >> 27;
        return std::rotr(mixed, static_cast<int>(old >> 59));
    };
    for (uint32_t i = 256; i > 1; --i) {
        uint32_t drawn = next();
        while (drawn - drawn % i > UINT32_MAX - i + 1) {
            drawn = next();
        }
        std::swap(table[i - 1], table[drawn % i]);
    }
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

// Columns for drawing a Poisson number with one random number: a column is as
// likely as any other, and split between its own value and another one's.
struct AliasColumn {
    uint32_t limit;
    int own, other;
};

static std::vector<AliasColumn> poisson_columns(double mean) {
    // Everything that is not less likely than 2^-60 of the most likely number
    const int middle = static_cast<int>(mean);
    std::vector<double> up { 1.0 };
    std::vector<double> down;
    for (int k = middle + 1; up.back() > 1e-18; ++k) {
        up.push_back(up.back() * mean / k);
    }
    for (int k = middle; k > 0; --k) {
        const double p = (down.empty() ? 1.0 : down.back()) * k / mean;
        if (p < 1e-18) {
            break;
        }
        down.push_back(p);
    }
    const int lowest = middle - static_cast<int>(down.size());
    std::vector<double> share(down.rbegin(), down.rend());
    share.insert(share.end(), up.begin(), up.end());
    const auto count = static_cast<int>(share.size());
    const double total = std::accumulate(share.begin(), share.end(), 0.0);
    std::vector<int> small;
    std::vector<int> large;
    for (int i = 0; i < count; ++i) {
        share[i] *= count / total;
        (share[i] < 1.0 ? small : large).push_back(i);
    }
    std::vector<AliasColumn> columns(count);
    for (int i = 0; i < count; ++i) {
        columns[i] = { UINT32_MAX, lowest + i, lowest + i };
    }
    while (!small.empty() && !large.empty()) {
        const int i = small.back();
        const int from = large.back();
        small.pop_back();
        columns[i].limit =
            static_cast<uint32_t>(std::min(share[i] * 0x1p32, 0x1p32 - 1.0));
        columns[i].other = lowest + from;
        share[from] -= 1.0 - share[i];
        if (share[from] < 1.0) {
            large.pop_back();
            small.push_back(from);
        }
    }
    return columns;
}

// Alias tables of photon counts for AddNoise's poisson, see `poisson` in noise.glsl. In
// front are the place and the number of columns of each.
static void add_photon_tables(std::vector<uint32_t> & table, double variance,
                              int bits) {
    size_t entry = table.size();
    table.resize(entry + 2 * 512);
    for (int i = 0; i < 512; ++i, entry += 2) {
        const bool upper = i < 256;
        if (!upper && i % (1 << (16 - bits)) != 0) {
            continue; // the clip has no such values
        }
        const auto columns =
            poisson_columns(upper ? i * variance : (i - 256) * variance / 256);
        table[entry] = static_cast<uint32_t>(table.size());
        table[entry + 1] = static_cast<uint32_t>(columns.size());
        for (const AliasColumn & column : columns) {
            table.insert(table.end(),
                         { column.limit, static_cast<uint32_t>(column.own),
                           static_cast<uint32_t>(column.other) });
        }
    }
}

// The largest tile whose part of the layer fits into shared memory, before and after
// each step. Step i makes `to[i]` samples of `from[i]`. Returns the samples of the
// layer for a tile. One of a single sample always fits.
static int fit_tile(GrainerSpec & spec, const std::array<int, kSteps> & from,
                    const std::array<int, kSteps> & to) {
    for (spec.tile = kTile;; --spec.tile) {
        std::array<int, 2> size { spec.tile, spec.tile };
        std::array<int, 2> rows {};
        spec.sides = {};
        // The steps alternate between two parts and begin in the first one.
        auto part = static_cast<size_t>(
            std::ranges::count_if(spec.axes,
                                  [](int a) { return a != kNoAxis; }) %
            2);
        for (int step = kSteps; step >= 0; --step) {
            if (step < kSteps) {
                const int axis = spec.axes[step];
                if (axis == kNoAxis) {
                    continue;
                }
                // One more, as the place of the first sample is rounded.
                size[axis] =
                    static_cast<int>(static_cast<int64_t>(size[axis] - 1) *
                                     from[step] / to[step]) +
                    1 + spec.taps[step];
                part ^= 1;
            }
            spec.sides[part] = std::max(spec.sides[part], size[0]);
            rows[part] = std::max(rows[part], size[1]);
        }
        spec.second_at = spec.sides[0] * rows[0];
        spec.total_at = spec.second_at + spec.sides[1] * rows[1];
        const int sums = spec.radius > 0 ? 2 * spec.tile * spec.tile : 0;
        if (spec.total_at + sums <= kTileSamples) {
            return size[0] * size[1];
        }
    }
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static int get_property(const VSFrame * frame, const char * name, int fallback,
                        const VSAPI * vsapi) {
    int error = 0;
    const int v = vsapi->mapGetIntSaturated(vsapi->getFramePropertiesRO(frame),
                                            name, 0, &error);
    return error ? fallback : v;
}

// Where the samples of a frame sit, for resize.
struct FrameSite {
    int location {};  // left, center, and both at the top and at the bottom
    int field { -1 }; // 0 bottom, 1 top
    bool interlaced {};

    FrameSite(const VSFrame * frame, const VSAPI * vsapi)
        : location { std::clamp(
              get_property(frame, "_ChromaLocation", 0, vsapi), 0, 5) },
          field { std::clamp(get_property(frame, "_Field", -1, vsapi), -1, 1) },
          interlaced { get_property(frame, "_FieldBased", 0, vsapi) > 0 } {}

    bool left() const {
        return location % 2 == 0;
    }
    int height() const {
        return location / 2;
    }
};

static void VS_CC GrainerReleaseSums(void * object) {
    delete static_cast<std::shared_ptr<VSGPUBuffer> *>(object);
}

static const VSFrame * VS_CC GrainerGetFrame(int n, int activationReason,
                                             void * instanceData,
                                             [[maybe_unused]] void ** frameData,
                                             VSFrameContext * frameCtx,
                                             VSCore * core,
                                             const VSAPI * vsapi) {

    const GrainerData * d = static_cast<const GrainerData *>(instanceData);

    // The layer has the properties of the clip, and resize follows them: every frame of
    // grain that is scaled needs those of its own frame. The last one goes on at the end.
    const auto frame_of = [&](int k) {
        return d->scaled ? std::min(n + d->first_frame + k,
                                    std::max(d->vi->numFrames - 1, n))
                         : n;
    };
    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        for (int k = 0; k <= d->more_frames; ++k) {
            if (frame_of(k) > (k > 0 ? frame_of(k - 1) : n)) {
                vsapi->requestFrameFilter(frame_of(k), d->node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    std::shared_ptr<VSGPUBuffer> sums; // every submission of the frame holds it
    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, d->name,
                         "the source frame could not be fetched", d->gpu.get());
    if (!src) {
        return nullptr;
    }
    const auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error(d->name, n, message, d->gpu.get());
        vsapi->setFilterError((d->name + ": "s + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        vsapi->freeFrame(src);
        return nullptr;
    };

    // An unprocessed plane is shared from the source frame.
    const VSVideoFormat & fmt = d->vi->format;
    const std::array<int, 3> numbers { 0, 1, 2 };
    std::array<const VSFrame *, 3> copied {};
    for (int p = 0; p < fmt.numPlanes; ++p) {
        copied[p] = d->planes[p].process ? nullptr : src;
    }
    dst = std::ranges::none_of(copied, [](auto * f) { return f != nullptr; })
              ? d->gpu->api->newGPUVideoFrame(&fmt, d->vi->width, d->vi->height,
                                              src, core)
              : vsapi->newVideoFrame2(&fmt, d->vi->width, d->vi->height,
                                      copied.data(), numbers.data(), src, core);
    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    char errbuf[512] {};
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    const bool whole = fmt.sampleType == stInteger;
    const bool rgb = fmt.colorFamily == cfRGB;
    const bool full = get_property(src, "_Range", rgb ? 1 : 0, vsapi) != 0;
    const FrameSite site { src, vsapi };
    std::array<std::array<uint32_t, 6>, 2>
        sites {}; // for the luma and the chroma
    for (int k = 0; d->scaled && k <= d->more_frames; ++k) {
        const VSFrame * other =
            vsapi->getFrameFilter(frame_of(k), d->node, frameCtx);
        if (!other) {
            return fail("a frame of the clip could not be fetched");
        }
        const FrameSite own { other, vsapi };
        vsapi->freeFrame(other);
        if (own.interlaced) {
            return fail(
                "\"scale\" does not support interlaced frames, separate "
                "the fields first.");
        }
        const auto shift = static_cast<uint32_t>(k % kSitesPerWord * 5);
        for (int chroma = 0; chroma < 2; ++chroma) {
            const int down = 3 * (own.field + 1) + (chroma ? own.height() : 0);
            sites[chroma][k / kSitesPerWord] |=
                static_cast<uint32_t>(down << 1 | (own.left() ? 0 : 1))
                << shift;
        }
    }
    std::array<VSVulkanPlaneInfo, 3> in {};
    std::array<int32_t, 3> strides {};
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (d->gpu->api->getGPUPlane(src, p, &in[p])) {
            return fail("the source frame is not GPU resident");
        }
        strides[p] =
            static_cast<int32_t>(vsapi->getStride(src, p) / fmt.bytesPerSample);
    }
    const bool needs_sums =
        d->average || std::ranges::any_of(d->planes, [](const auto & plane) {
            return plane.sums != VK_NULL_HANDLE;
        });
    GpuBuffer sums_buffer {};
    if (needs_sums) {
        if (auto e = gpu_make_buffer(*d->gpu, core, 48, sums_buffer,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            !e.empty()) {
            return fail("scratch buffer: " + e);
        }
        sums = { sums_buffer.handle, d->gpu->api->destroyGPUBuffer };
        d->gpu->vk->vkCmdFillBuffer(cmd, sums_buffer.buffer, 0, VK_WHOLE_SIZE,
                                    0);
        VkMemoryBarrier2 cleared {};
        cleared.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        cleared.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        cleared.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        cleared.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        cleared.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dependency {};
        dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &cleared;
        d->gpu->vk->vkCmdPipelineBarrier2(cmd, &dependency);
    }

    std::array<std::array<VkBuffer, kBindings>, 3> buffers {};
    std::array<GrainerPush, 3> push {};
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const GrainerPlane & plane = d->planes[p];
        VSVulkanPlaneInfo out { .buffer = in[p].buffer };
        if (plane.process && d->gpu->api->getGPUPlane(dst, p, &out)) {
            return fail("the output frame is not GPU resident");
        }
        const bool colors = fmt.numPlanes == 3;
        buffers[p] = { in[p].buffer,
                       out.buffer,
                       d->table.buffer,
                       in[0].buffer,
                       in[colors ? 1 : 0].buffer,
                       in[colors ? 2 : 0].buffer,
                       needs_sums ? sums_buffer.buffer : in[p].buffer };
        // vstools' range of a plane
        const bool chroma = plane.spec.chroma != 0;
        const float peak = static_cast<float>((1 << plane.spec.bits) - 1);
        const float step = static_cast<float>(1 << (plane.spec.bits - 8));
        const std::array<float, 2> ends =
            whole ? std::array { 0.0f, peak }
                  : std::array { chroma ? -0.5f : 0.0f, chroma ? 0.5f : 1.0f };
        std::array<float, 2> limits = ends;
        if (whole && !full) {
            limits = { 16 * step, (chroma ? 240 : 235) * step };
        }
        for (size_t side = 0; side < 2; ++side) {
            if (plane.limit_kinds[side] == kLimitFull) {
                limits[side] = ends[side];
            } else if (plane.limit_kinds[side] == kLimitOwn) {
                limits[side] = plane.limits[side];
            }
        }
        float slope = d->color_slope;
        if (slope < 0.0f) { // 2 of 8 bits
            slope = whole ? full ? std::round(2 * peak / 255.0f) : 2 * step
                          : 2.0f / (full ? 255.0f : 219.0f);
        }
        const float columns = static_cast<float>(1 << plane.spec.subsampled_x);
        const float rows = static_cast<float>(1 << plane.spec.subsampled_y);
        // From the middle of a chroma sample. A field has every other row, a quarter of
        // a row up or down.
        const float height = static_cast<float>(site.height() == 0   ? 0
                                                : site.height() == 1 ? -1
                                                                     : 1) *
                             (rows - 1.0f) / 2;
        const float field = site.interlaced || site.field == 1 ? -0.25f
                            : site.field == 0                  ? 0.25f
                                                               : 0.0f;
        push[p] = {
            .src_stride = strides[p],
            .dst_stride = plane.process
                              ? static_cast<int32_t>(vsapi->getStride(dst, p) /
                                                     fmt.bytesPerSample)
                              : 0,
            .luma_stride = strides[0],
            .chroma_stride = strides[colors ? 1 : 0],
            .frame = n + d->first_frame,
            .low = limits[0],
            .high = limits[1],
            .color_scale = slope > 0.0f ? 1.0f / slope : 0.0f,
            .flags = (full ? 1 : 0) | (site.interlaced ? 2 : 0),
            .axis_at = plane.axis_at,
            .axis_length = plane.axis_length,
            .luma_width = d->vi->width,
            .luma_height = d->vi->height,
            .site_x = site.left() ? 0.5f : columns / 2,
            .site_y = rows / 2 + height / (site.interlaced ? 2.0f : 1.0f) +
                      field * (rows - 1.0f),
            .sites = sites[chroma ? 1 : 0],
            .first_row = 0,
        };
    }

    const auto dispatch = [&](VkPipeline pipeline, int p, uint32_t x,
                              uint32_t y) {
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers[p].data(),
                         kBindings);
        gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &push[p],
                           sizeof(push[p]));
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, x, y, 1);
    };
    // Ends the recording. Returns what went wrong, or nothing.
    const auto submit = [&]() -> std::string {
        d->gpu->api->gpuExecReadsFrame(ctx, src);
        for (int p = 0; p < fmt.numPlanes; ++p) {
            if (d->planes[p].process) {
                d->gpu->api->gpuExecWritesPlane(ctx, dst, p);
            }
        }
        if (sums) {
            d->gpu->api->gpuExecRetain(ctx, GrainerReleaseSums,
                                       new std::shared_ptr<VSGPUBuffer>(sums),
                                       0);
        }
        vsfeel_trace_mark("submit");
        uint64_t signaled = 0;
        const int error =
            d->gpu->api->gpuExecSubmit(ctx, &signaled, errbuf, sizeof(errbuf));
        ctx = nullptr; // consumed either way
        return error ? "submit failed: "s + errbuf : "";
    };
    // A pass that shrinks can take seconds, so it goes out some rows of tiles at a time.
    const int64_t most = kMostSamples * d->gpu->compute_units;
    int64_t recorded = 0;
    const auto run = [&](VkPipeline pipeline, int p) -> std::string {
        const GrainerPlane & plane = d->planes[p];
        for (uint32_t y = 0, rows = 0; y < plane.grid_y; y += rows) {
            rows = plane.grid_y - y;
            if (plane.row_samples > 0) {
                if (recorded > 0 && recorded + plane.row_samples > most) {
                    if (auto e = submit(); !e.empty()) {
                        return e;
                    }
                    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf,
                                                      sizeof(errbuf));
                    if (!ctx) {
                        return "could not acquire a recording context: "s +
                               errbuf;
                    }
                    cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
                    recorded = 0;
                }
                rows = static_cast<uint32_t>(std::clamp<int64_t>(
                    (most - recorded) / plane.row_samples, 1, rows));
                recorded += rows * plane.row_samples;
            }
            push[p].first_row = static_cast<int32_t>(y);
            dispatch(pipeline, p, plane.grid_x, rows);
        }
        return {};
    };
    if (d->average) {
        dispatch(d->average, 0,
                 static_cast<uint32_t>((d->vi->width + kAverageColumns - 1) /
                                       kAverageColumns),
                 static_cast<uint32_t>((d->vi->height + kAverageRows - 1) /
                                       kAverageRows));
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const GrainerPlane & plane = d->planes[p];
        if (plane.process && plane.sums) {
            if (auto e = run(plane.sums, p); !e.empty()) {
                return fail(e);
            }
        }
    }
    if (needs_sums) {
        gpu_barrier(*d->gpu, cmd);
    }
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const GrainerPlane & plane = d->planes[p];
        if (plane.process) {
            if (auto e = run(plane.last, p); !e.empty()) {
                return fail(e);
            }
        }
    }
    if (auto e = submit(); !e.empty()) {
        return fail(e);
    }
    vsapi->freeFrame(src);
    return dst;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC GrainerFree(void * instanceData,
                              [[maybe_unused]] VSCore * core,
                              const VSAPI * vsapi) {
    GrainerData * d = static_cast<GrainerData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

// Grainer, or with `add_noise` AddNoise, whose arguments `in` has as Grainer's.
static void create(const VSMap * in, VSMap * out, bool add_noise, VSCore * core,
                   const VSAPI * vsapi) {

    auto d { std::make_unique<GrainerData>() };
    d->name = add_noise ? "AddNoise" : "Grainer";
    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error(d->name, -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, (d->name + ": "s + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error(
            "input must have a constant format and positive dimensions.");
    }
    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool whole = fmt.sampleType == stInteger;
    if (whole ? bits > 16 : bits > 32) {
        return set_error("input bitdepth must be 8 to 16-bit integer, f16 or "
                         "f32 (16/32-bit float).");
    }

    std::string problem;
    const auto get_floats = [&](const char * name, int most, double low,
                                double high) {
        std::vector<double> v;
        const int count = std::max(vsapi->mapNumElements(in, name), 0);
        if (count > most) {
            problem = "\""s + name + "\" takes up to " + std::to_string(most) +
                      " values.";
        }
        for (int i = 0; i < std::min(count, most); ++i) {
            v.push_back(vsapi->mapGetFloat(in, name, i, nullptr));
            if (!(v.back() >= low && v.back() <= high)) {
                std::array<char, 80> range {};
                std::snprintf(range.data(), range.size(),
                              "must be from %g to %g.", low, high);
                problem = "\""s + name + "\" " + range.data();
            }
        }
        return v;
    };
    const auto get_float = [&](const char * name, double fallback, double low,
                               double high) {
        const auto v = get_floats(name, 1, low, high);
        return v.empty() ? fallback : v[0];
    };
    const auto get_int = [&](const char * name, int fallback) {
        int error = 0;
        const int v = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? fallback : v;
    };
    constexpr double huge = 1e6;
    auto strength = get_floats("strength", 3, 0.0, kMaxStrength);
    auto size = get_floats("size", 2, kMinSize, huge);
    auto scale = get_floats("scale", 2, kMinScale, huge);
    const auto temporal = get_floats("temporal", 2, 0.0, kMaxRadius);
    const auto edges = get_floats("protect_edges", 6, -huge, huge);
    const double edge_slope = get_float("protect_edges_blend", 0.0, 0.0, huge);
    const double color_slope =
        get_float("protect_neutral_chroma_blend", -1.0, 0.0, huge);
    const bool has_luma = vsapi->mapNumElements(in, "luma_scaling") > 0;
    const double luma_scaling = get_float("luma_scaling", 0.0, -huge, huge);
    const auto sharp = get_floats("sharp", 2, -huge, huge);
    const bool has_sharp = !sharp.empty();
    double b = 0.0;
    double c = 0.0;
    if (sharp.size() == 1) { // GrainFactory's
        b = sharp[0] / -50.0 + 1.0;
        c = (1.0 - b) / 2.0;
    } else if (has_sharp) {
        b = sharp[0];
        c = sharp[1];
    }
    const float across = static_cast<float>(get_float("hcorr", 0.0, 0.0, 1.0));
    const float along = static_cast<float>(get_float("vcorr", 0.0, 0.0, 1.0));
    const bool fixed = get_int("static", 0) != 0;
    const int every = get_int("every", 1);
    const bool alone = get_int("neutral_out", 0) != 0;
    const bool level = get_int("norm_brightness", 0) != 0;
    if (!problem.empty()) {
        return set_error(problem);
    }
    if (every < 1) {
        return set_error("\"every\" must be 1 or more.");
    }
    int type = kGauss;
    if (vsapi->mapNumElements(in, "type") > 0) {
        const std::string name = vsapi->mapGetData(in, "type", 0, nullptr);
        const auto parsed =
            std::from_chars(name.data(), name.data() + name.size(), type);
        if (parsed.ec == std::errc {} &&
            parsed.ptr == name.data() + name.size()) {
            if (type < kGauss || type > kPoisson) {
                return set_error("\"type\" must be 0, 1, 2, 3, or 4.");
            }
        } else {
            const auto * const at = std::ranges::find(kTypeNames, name);
            type = static_cast<int>(at - kTypeNames.begin());
            if (type == kTypes) {
                std::string names;
                for (const char * known : kTypeNames) {
                    names += (names.empty() ? "" : ", ") + "\""s + known + "\"";
                }
                return set_error("there is no type \"" + name +
                                 "\". Take one of " + names + ".");
            }
        }
    }
    uint32_t selected = 0;
    {
        const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
        if (std::holds_alternative<std::string>(parsed)) {
            return set_error(std::get<std::string>(parsed));
        }
        selected = std::get<uint32_t>(parsed);
    }

    const bool yuv = fmt.colorFamily == cfYUV;
    const bool rgb = fmt.colorFamily == cfRGB;
    while (strength.size() < 3) {
        strength.push_back(strength.back());
    }
    for (int p = 0; p < 3; ++p) {
        if ((selected >> p & 1) == 0) {
            strength[p] = 0.0;
        }
    }
    if (type != kPlacebo) {
        // One value for the chroma, and one for all of RGB
        const double most = std::ranges::max(strength);
        for (int p = 0; p < fmt.numPlanes; ++p) {
            const double same = rgb      ? most
                                : p == 0 ? strength[0]
                                         : std::max(strength[1], strength[2]);
            if ((selected >> p & 1) != 0 && strength[p] != same) {
                return set_error(rgb ? "RGB needs the same \"strength\" for "
                                       "all planes with this \"type\"."
                                     : "both chroma planes need the same "
                                       "\"strength\" with this \"type\".");
            }
        }
    }
    for (auto * v : { &size, &scale }) {
        if (v->empty()) {
            v->push_back(v == &size ? 2.0 : 1.0);
        }
        if (v->size() == 1) {
            v->push_back(v->front());
        }
    }
    const double weight = temporal.empty() ? 0.0 : temporal[0];
    const int reach = temporal.empty()      ? 0
                      : temporal.size() > 1 ? static_cast<int>(temporal[1])
                                            : 1;
    if (weight > 1.0) {
        return set_error("the weight in \"temporal\" must be from 0 to 1.");
    }
    if (edges.size() == 1 ? edges[0] != 0.0 && edges[0] != 1.0
                          : edges.size() % 2 != 0) {
        return set_error("\"protect_edges\" takes 0, 1, or a lowest and a "
                         "highest value for each plane.");
    }
    // As in vs-jetpack, two flags of 0 turn it off, and one of them does not.
    const bool protects =
        edges.empty() ||
        std::ranges::any_of(edges, [](double v) { return v != 0.0; });
    d->color_slope = static_cast<float>(color_slope);
    const bool protects_colors =
        get_int("protect_neutral_chroma", yuv ? 1 : 0) != 0;
    if (protects_colors && fmt.colorFamily == cfGray) {
        return set_error("\"protect_neutral_chroma\" needs a YUV or RGB clip.");
    }
    if (has_luma && rgb) {
        return set_error("\"luma_scaling\" needs a Gray or YUV clip.");
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    int strides[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d->vi->width,
                                      fmt.bytesPerSample, strides);
        !e.empty()) {
        return set_error(e);
    }

    // The sizes of the layer, before each call of resize and after the last one
    const auto rounded = [](double v, int step) {
        return static_cast<int>(std::floor(v / step + 0.5 + 1e-6)) * step;
    };
    const int even_x = 1 << fmt.subSamplingW;
    const int even_y = 1 << fmt.subSamplingH;
    std::vector<std::array<int, 2>> sizes {
        { rounded(d->vi->width / scale[0], even_x),
          rounded(d->vi->height / scale[1], even_y) }
    };
    d->scaled = sizes[0] != std::array { d->vi->width, d->vi->height };
    const bool shrinks =
        sizes[0][0] > d->vi->width || sizes[0][1] > d->vi->height;
    if (d->scaled) {
        // LanczosTwoPasses
        if (!has_sharp && (d->vi->width > 1.5 * sizes[0][0] ||
                           d->vi->height > 1.5 * sizes[0][1])) {
            sizes.push_back(
                { rounded((d->vi->width + sizes[0][0]) / 2.0, even_x),
                  rounded((d->vi->height + sizes[0][1]) / 2.0, even_y) });
        }
        sizes.push_back({ d->vi->width, d->vi->height });
        if ((sizes[0][0] < d->vi->width &&
             (sizes[0][0] >> fmt.subSamplingW) < kTaps) ||
            (sizes[0][1] < d->vi->height &&
             (sizes[0][1] >> fmt.subSamplingH) < kTaps)) {
            return set_error("\"scale\" is too large for this clip.");
        }
    }

    // vs-noise's setup. A stored seed picks the grain of a frame.
    const int64_t frames = static_cast<int64_t>(d->vi->numFrames) + 2 * reach;
    const int seeds = static_cast<int>(std::min<int64_t>(frames, kMaxSeeds));
    const int noises = yuv ? 2 : 1;
    std::array<NoisePlan, 2> noise {};
    for (int p = 0; p < noises; ++p) {
        NoisePlan & plan = noise[p];
        plan.width = sizes[0][0] >> (p > 0 ? fmt.subSamplingW : 0);
        plan.height = sizes[0][1] >> (p > 0 ? fmt.subSamplingH : 0);
        plan.variance =
            static_cast<float>(rgb      ? std::ranges::max(strength)
                               : p == 0 ? strength[0]
                                        : std::max(strength[1], strength[2]));
        plan.stride = (plan.width + 63) & ~63;
        plan.rows = plan.height * (fixed ? 1 : 2);
        if (p == 1) {
            plan.rows += (32 + plan.stride - 1) / plan.stride;
        }
    }
    const int user_seed = get_int("seed", -1);
    auto state = static_cast<uint64_t>(static_cast<int64_t>(user_seed));
    std::array<std::vector<uint64_t>, 2> stored;
    for (int p = 0; p < noises; ++p) {
        for (int i = 0; i < seeds; ++i) {
            stored[p].push_back(next_random(state));
        }
    }
    if (rgb) { // vs-noise reads behind its seeds here
        uint64_t more = state;
        for (int i = 0; i < seeds; ++i) {
            stored[1].push_back(next_random(more));
        }
    }

    std::vector<uint32_t> table;
    const auto place = [&table] { return static_cast<int32_t>(table.size()); };
    const int32_t mask_at = place();
    if (has_luma && whole) {
        // AdaptiveGrainMask's curve for each brightness, see `share_at` in grainer.comp
        for (int i = 0; i < 256; ++i) {
            const float l = static_cast<float>(i) / 255.0f;
            const float v = luma_scaling >= 0.0 ? l : 1.0f - l;
            float curve = fused(v, 18.188f, -45.47f);
            for (const float next : { 36.624f, -9.466f, 1.124f }) {
                curve = fused(v, curve, next);
            }
            table.push_back(std::bit_cast<uint32_t>(
                std::clamp(1.0f - v * curve, 0.0f, 1.0f)));
        }
    }
    const float unit =
        whole ? static_cast<float>(1 << (bits - 8)) : 1.0f / 255.0f;
    // Frames of static grain can only differ by how they are scaled.
    const int radius = weight == 0.0 || (fixed && !d->scaled) ? 0 : reach;
    d->first_frame = radius == 0 ? reach : 0;
    d->more_frames = 2 * radius;
    std::array<int32_t, 2> photons_at { -1, -1 };

    for (int p = 0; p < fmt.numPlanes; ++p) {
        GrainerPlane & plane = d->planes[p];
        const bool chosen = (selected >> p & 1) != 0;
        const bool grained = strength[p] > 0.0;
        // With neutral_out, vs-jetpack leaves the clip in the other planes, unless
        // nothing protects the edges or the mask for the luma makes them grey.
        const bool kept = !chosen && alone && protects && !has_luma;
        GrainerSpec & spec = plane.spec;
        // Its average of neutral grey is off by half a code, so norm_brightness moves
        // also a plane without grain.
        spec.level = level && (chosen || !has_luma);
        plane.process = grained || (chosen ? alone || (level && whole)
                                           : alone && (!kept || level));
        spec.width = d->vi->width >> (p > 0 ? fmt.subSamplingW : 0);
        spec.height = d->vi->height >> (p > 0 ? fmt.subSamplingH : 0);
        spec.bits = whole ? bits : 16;
        spec.type = grained ? type : kept ? kSource : kNone;
        spec.fixed = fixed;
        spec.every = every;
        spec.seeds = seeds;
        spec.count = 1;
        spec.chroma = yuv && p > 0;
        spec.alone = alone;
        spec.plane = p;
        spec.colors = !protects_colors ? 0 : rgb ? 2 : p > 0 && chosen ? 1 : 0;
        spec.luma = has_luma && chosen;
        spec.mask_at = mask_at;
        spec.luma_scaling = static_cast<float>(std::abs(luma_scaling));
        spec.bright = luma_scaling >= 0.0;
        spec.subsampled_x = p > 0 ? fmt.subSamplingW : 0;
        spec.subsampled_y = p > 0 ? fmt.subSamplingH : 0;
        if (!grained) {
            continue;
        }
        const NoisePlan & plan = noise[yuv && p > 0 ? 1 : 0];
        spec.strength = plan.variance * unit;
        spec.radius = radius;
        spec.part = 1.0f / static_cast<float>(2 * radius + 1);
        spec.weight = static_cast<float>(
            !whole ? weight
            : weight == 1.0
                ? 32768.0
                : std::min(
                      std::floor(static_cast<float>(weight) * 32768.0f + 0.5f),
                      32767.0f));
        spec.edges = !protects ? 0 : edge_slope > 0.0 ? 2 : 1;
        spec.edge_scale =
            edge_slope > 0.0 ? 1.0f / static_cast<float>(edge_slope) : 0.0f;
        if (edges.size() > 1) {
            const size_t at = std::min<size_t>(2 * p, edges.size() - 2);
            const double low = edges[at];
            const double high = edges[at + 1];
            plane.limits = { static_cast<float>(low),
                             static_cast<float>(high) };
            plane.limit_kinds =
                limit_kinds(low, high, !whole && spec.chroma != 0);
            if (low == 0.0 && high == 0.0) {
                spec.edges = 0;
            }
        }

        if (type == kPoisson && add_noise) {
            // Planes of the same strength share their tables.
            int32_t & at = photons_at[yuv && p > 0 ? 1 : 0];
            if (at < 0) {
                at = place();
                add_photon_tables(table, plan.variance, spec.bits);
            }
            spec.data_at = at;
            spec.strength = (whole ? unit : 256.0f) / plan.variance;
        } else if (type == kPoisson) {
            // The grain is what a photon count makes of neutral grey.
            const double photon = 1.0 / plan.variance;
            const float step = unit / plan.variance;
            const int neutral = 1 << (spec.bits - 1);
            const auto columns = poisson_columns(
                whole ? static_cast<double>(static_cast<float>(neutral) / step)
                      : 128.0 / photon);
            spec.data_at = place();
            spec.count = static_cast<int32_t>(columns.size());
            const auto value = [&](int photons) {
                if (!whole) {
                    return std::bit_cast<uint32_t>(
                        static_cast<float>((photons * photon - 128.0) / 255.0));
                }
                // What a sample can hold, as vs-noise writes it on neutral grey
                const float v = std::min(static_cast<float>(photons) * step,
                                         static_cast<float>(2 * neutral - 1));
                return static_cast<uint32_t>(static_cast<int32_t>(v) - neutral);
            };
            for (const AliasColumn & column : columns) {
                table.insert(table.end(), { column.limit, value(column.own),
                                            value(column.other) });
            }
        }
        if (type == kPoisson) {
            uint64_t key =
                static_cast<uint64_t>(static_cast<uint32_t>(user_seed)) * 3 +
                static_cast<uint64_t>(p);
            for (uint32_t & word : spec.key) { // splitmix64
                key += 0x9E3779B97F4A7C15ULL;
                uint64_t v = key;
                v = (v ^ v >> 30) * 0xBF58476D1CE4E5B9ULL;
                v = (v ^ v >> 27) * 0x94D049BB133111EBULL;
                word = static_cast<uint32_t>((v ^ v >> 31) >> 32);
            }
        }
        if (type == kPlacebo) {
            // Planes of the same strength belong to one call of placebo.Deband.
            spec.strength = static_cast<float>(strength[p]) / 1000.0f;
            if (whole) {
                spec.strength = std::min(
                    spec.strength, static_cast<float>(1 << (bits - 1)) /
                                       static_cast<float>((1 << bits) - 1));
            }
            for (int q = 0; q < fmt.numPlanes; ++q) {
                const bool together = strength[q] == strength[p];
                spec.planes += together ? 1 : 0;
                spec.rank += together && q < p ? 1 : 0;
            }
        }
        if (d->scaled) {
            const auto filter = [&](double x) {
                return has_sharp ? bicubic(x, b, c) : lanczos3(x);
            };
            std::array<int, kSteps> before {};
            std::array<int, kSteps> after {};
            for (size_t call = 0; call + 1 < sizes.size(); ++call) {
                std::array<std::array<int, 2>, 2> plane_sizes {};
                for (int i = 0; i < 2; ++i) {
                    plane_sizes[i] = { sizes[call + i][0] >> spec.subsampled_x,
                                       sizes[call + i][1] >>
                                           spec.subsampled_y };
                }
                const auto & [from, to] = plane_sizes;
                const double wider = static_cast<double>(to[0]) / from[0];
                const double higher = static_cast<double>(to[1]) / from[1];
                // zimg's estimate of what is cheaper first
                const bool down_first =
                    std::max(wider, 1.0) * 2.0 +
                        wider * std::max(higher, 1.0) >=
                    std::max(higher, 1.0) + higher * std::max(wider, 1.0) * 2.0;
                int step = static_cast<int>(2 * call);
                for (const int axis :
                     { down_first ? 1 : 0, down_first ? 0 : 1 }) {
                    if (from[axis] == to[axis]) {
                        continue;
                    }
                    const int subsampling =
                        axis == 0 ? spec.subsampled_x : spec.subsampled_y;
                    const int length = to[axis];
                    const double part =
                        1.0 - static_cast<double>(from[axis]) / length;
                    const double support = has_sharp ? 2.0 : 3.0;
                    int taps = kTaps;
                    if (shrinks) {
                        taps = std::min(make_axis(filter, support, from[axis],
                                                  length, whole)
                                            .size,
                                        from[axis]);
                    }
                    before[step] = from[axis];
                    after[step] = length;
                    spec.axes[step] = axis;
                    spec.taps[step] = taps;
                    plane.axis_at[step] = place();
                    plane.axis_length[step] = length * (taps + 1);
                    for (int s = 0; s < (axis == 0 ? 2 : kSites); ++s) {
                        // Left of the middle or in it, and see GrainerPlane.
                        const double shift =
                            axis == 1 ? vertical_shift(s / 3 - 1, s % 3 * 2,
                                                       subsampling)
                            : s == 0  ? 0.5 - 1.0 / (2 << subsampling)
                                      : 0.0;
                        const ResizeAxis sampled =
                            make_axis(filter, support, from[axis], length,
                                      whole, shift * part);
                        for (int i = 0; i < length; ++i) {
                            const int first =
                                std::min(sampled.first[i], from[axis] - taps);
                            table.push_back(static_cast<uint32_t>(first));
                            for (int k = 0; k < taps; ++k) {
                                table.push_back(sampled.weight(i, first + k));
                            }
                        }
                    }
                    ++step;
                }
            }
            if (shrinks) {
                plane.row_samples = static_cast<int64_t>(2 * spec.radius + 1) *
                                    fit_tile(spec, before, after);
            }
        }
        if (type == kPerlin || type == kSimplex || type == kFbm) {
            spec.x_at = place();
            for (int x = 0; x < plan.width; ++x) {
                table.push_back(std::bit_cast<uint32_t>(
                    static_cast<float>(x) / static_cast<float>(size[0])));
            }
            spec.y_at = place();
            for (int y = 0; y < plan.height; ++y) {
                table.push_back(std::bit_cast<uint32_t>(
                    static_cast<float>(y) / static_cast<float>(size[1])));
            }
        }
    }

    if (type == kPerlin || type == kSimplex || type == kFbm) {
        // Each plane goes on with the table that the one before it shuffled.
        for (int p = 0; p < fmt.numPlanes; ++p) {
            d->planes[p].spec.seed_at = place() + 64 * p * (fixed ? 1 : seeds);
        }
        const int count = fixed ? 1 : seeds;
        const int32_t start = place();
        table.resize(table.size() +
                     static_cast<size_t>(64) * count * fmt.numPlanes);
        for (int i = 0; i < count; ++i) {
            std::array<uint8_t, 256> order {};
            std::iota(order.begin(), order.end(), uint8_t { 0 });
            for (int p = 0; p < fmt.numPlanes; ++p) {
                shuffle(order,
                        fixed ? next_random(state) : stored[p > 0 ? 1 : 0][i]);
                for (int k = 0; k < 256; ++k) {
                    table[static_cast<size_t>(start) + 64 * (p * count + i) +
                          k / 4] |= static_cast<uint32_t>(order[k])
                                    << (8 * (k % 4));
                }
            }
        }
    }
    if (type == kGauss) {
        // 8 bits hold the noise of 8 and 16-bit clips, as vs-noise cuts it off.
        const bool wide = whole && bits != 8 && bits != 16;
        const int per_word = !whole ? 1 : wide ? 2 : 4;
        const auto too_large =
            "\"scale\" is too small for a clip of this size."s;
        GaussRandom random { .state = state };
        std::vector<float> above(noise[0].stride);
        std::array<int32_t, 2> data_at {};
        for (int p = 0; p < noises; ++p) {
            const NoisePlan & plan = noise[p];
            if (plan.variance == 0.0f) {
                continue; // and nothing is drawn
            }
            if (shrinks && plan.size() > INT32_MAX) {
                return set_error(too_large);
            }
            // vs-noise's offsets are bytes, but it draws them for samples.
            std::array<std::vector<int>, 2> offsets; // of a plane, and of V
            for (int i = 0; i < (fixed ? 1 : seeds); ++i) {
                for (int v = 0; v <= p; ++v) {
                    int bytes = fixed ? 32 * v : 0;
                    if (!fixed) {
                        uint64_t seed = stored[p][i] ^ (v ? stored[0][i] : 0);
                        bytes = static_cast<int>(
                                    next_uniform(seed) *
                                    static_cast<float>(plan.size()) / 2.0f) &
                                ~7;
                    }
                    offsets[v].push_back(bytes /
                                         (whole ? fmt.bytesPerSample : 4));
                }
            }
            int64_t needed = 0;
            for (int q = 0; q < fmt.numPlanes; ++q) {
                if ((yuv && q > 0 ? 1 : 0) != p) {
                    continue;
                }
                const auto & own = offsets[yuv && q == 2 ? 1 : 0];
                d->planes[q].spec.seed_at = place();
                table.insert(table.end(), own.begin(), own.end());
                needed = std::max<int64_t>(
                    needed,
                    std::ranges::max(own) +
                        static_cast<int64_t>(plan.stride) * plan.height);
            }
            data_at[p] = place();
            needed = std::min(needed, plan.size());
            const size_t words =
                table.size() +
                static_cast<size_t>((needed + per_word - 1) / per_word);
            if (shrinks && words * 4 > d->gpu->limits.maxStorageBufferRange) {
                return set_error(too_large);
            }
            table.resize(words);
            for (int x = 0; x < plan.stride; ++x) {
                above[x] = random.next(plan.variance);
            }
            // The next table goes on where the last draw of this one was.
            const int rows = p + 1 < noises
                                 ? plan.rows
                                 : static_cast<int>((needed + plan.stride - 1) /
                                                    plan.stride);
            for (int64_t y = 0; y < rows; ++y) {
                float left = random.next(plan.variance);
                for (int x = 0; x < plan.stride; ++x) {
                    float v = random.next(plan.variance);
                    v = left * across + v * (1.0f - across);
                    left = v;
                    v = above[x] * along + v * (1.0f - along);
                    above[x] = v;
                    const int64_t i = y * plan.stride + x;
                    if (i >= needed) {
                        continue; // but the draws count
                    }
                    uint32_t & word =
                        table[static_cast<size_t>(data_at[p] + i / per_word)];
                    if (!whole) {
                        word = std::bit_cast<uint32_t>(v * unit);
                        continue;
                    }
                    const int value =
                        static_cast<int>(std::round(v) * (wide ? unit : 1.0f));
                    word |= (static_cast<uint32_t>(value) &
                             (wide ? 0xFFFFU : 0xFFU))
                            << (32 / per_word * (i % per_word));
                }
            }
        }
        for (int p = 0; p < fmt.numPlanes; ++p) {
            GrainerSpec & spec = d->planes[p].spec;
            spec.wide = wide;
            spec.data_at = data_at[yuv && p > 0 ? 1 : 0];
            spec.stride = noise[yuv && p > 0 ? 1 : 0].stride;
        }
    }

    for (int p = 0; p < fmt.numPlanes; ++p) {
        GrainerPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        const bool tiled = plane.spec.axes[0] != kNoAxis;
        const auto groups = [](int samples, int each) {
            return static_cast<uint32_t>((samples + each - 1) / each);
        };
        plane.grid_x =
            groups(plane.spec.width, tiled ? plane.spec.tile : kLaneColumns);
        plane.grid_y =
            groups(plane.spec.height, tiled ? plane.spec.tile : kLaneRows);
        plane.row_samples *= plane.grid_x;
        if (auto e = vsfeel_plane_range_error(
                strides[p > 0 ? 1 : 0], plane.spec.height, fmt.bytesPerSample,
                *d->gpu, "a plane");
            !e.empty()) {
            return set_error(e);
        }
        const auto & limits = d->gpu->limits.maxComputeWorkGroupCount;
        if (plane.grid_x > limits[0] || plane.grid_y > limits[1]) {
            return set_error("needs a " + std::to_string(plane.grid_x) + "x" +
                             std::to_string(plane.grid_y) +
                             " workgroup grid, more than this device can "
                             "dispatch (" +
                             std::to_string(limits[0]) + "x" +
                             std::to_string(limits[1]) + ").");
        }
    }

    {
        const auto result = gpu_push_set_layout(*d->gpu, kBindings);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result =
            gpu_pipeline_layout(*d->gpu, d->set_layout, sizeof(GrainerPush));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    struct Kernel {
        const uint32_t * code {};
        size_t size {};
        GpuWorkgroup workgroup {};
    };
    constexpr GpuWorkgroup plain { .x = kLaneColumns,
                                   .y = kLaneRows,
                                   .shared_bytes = 8 };
    constexpr GpuWorkgroup average { .x = kAverageColumns, .shared_bytes = 8 };
    constexpr GpuWorkgroup tiles { .x = 256, .shared_bytes = 31384 };
    const std::array<std::array<Kernel, 5>, 4> all_kernels {
        std::array<Kernel, 5> {
            { { grainer_u8_spv, grainer_u8_spv_size, plain },
              { grainer_u8_scaled_spv, grainer_u8_scaled_spv_size, tiles },
              { grainer_u8_average_spv, grainer_u8_average_spv_size, average },
              { grainer_u8_add_spv, grainer_u8_add_spv_size, plain },
              { grainer_u8_shrunk_spv, grainer_u8_shrunk_spv_size, tiles } } },
        std::array<Kernel, 5> {
            { { grainer_u16_spv, grainer_u16_spv_size, plain },
              { grainer_u16_scaled_spv, grainer_u16_scaled_spv_size, tiles },
              { grainer_u16_average_spv, grainer_u16_average_spv_size,
                average },
              { grainer_u16_add_spv, grainer_u16_add_spv_size, plain },
              { grainer_u16_shrunk_spv, grainer_u16_shrunk_spv_size,
                tiles } } },
        std::array<Kernel, 5> {
            { { grainer_f16_spv, grainer_f16_spv_size, plain },
              { grainer_f16_scaled_spv, grainer_f16_scaled_spv_size, tiles },
              { grainer_f16_average_spv, grainer_f16_average_spv_size,
                average },
              { grainer_f16_add_spv, grainer_f16_add_spv_size, plain },
              { grainer_f16_shrunk_spv, grainer_f16_shrunk_spv_size,
                tiles } } },
        std::array<Kernel, 5> {
            { { grainer_f32_spv, grainer_f32_spv_size, plain },
              { grainer_f32_scaled_spv, grainer_f32_scaled_spv_size, tiles },
              { grainer_f32_average_spv, grainer_f32_average_spv_size,
                average },
              { grainer_f32_add_spv, grainer_f32_add_spv_size, plain },
              { grainer_f32_shrunk_spv, grainer_f32_shrunk_spv_size, tiles } } }
    };
    const auto & kernels = all_kernels[bits == 8    ? 0
                                       : whole      ? 1
                                       : bits == 16 ? 2
                                                    : 3];
    std::array<VkSpecializationMapEntry, sizeof(GrainerSpec) / 4> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    const auto add = [&](const Kernel & kernel, const GrainerSpec & spec,
                         VkPipeline & pipeline) {
        d->pipelines.add(pipeline, kernel.code, kernel.size, d->pipeline_layout,
                         entries.data(), &spec,
                         static_cast<uint32_t>(entries.size()), sizeof(spec),
                         "grainer", 0, kernel.workgroup);
    };
    for (int p = 0; p < fmt.numPlanes; ++p) {
        GrainerPlane & plane = d->planes[p];
        if (!plane.process) {
            continue;
        }
        const bool tiled = plane.spec.axes[0] != kNoAxis;
        const Kernel & kernel = kernels[add_noise          ? 3
                                        : tiled && shrinks ? 4
                                        : tiled            ? 1
                                                           : 0];
        add(kernel, plane.spec, plane.last);
        if (plane.spec.level) {
            GrainerSpec sums = plane.spec;
            sums.sums = VK_TRUE;
            add(kernel, sums, plane.sums);
        }
    }
    if (has_luma) {
        add(kernels[2], d->planes[0].spec, d->average);
    }
    if (auto e = d->pipelines.compile(*d->gpu); !e.empty()) {
        return set_error(e);
    }

    {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }
    }
    if (table.empty()) {
        table.push_back(0); // placebo needs none, but the binding does
    }
    if (auto e = vsfeel_upload_table(*d->gpu, core, d->pool, table.data(),
                                     table.size() * 4, d->table);
        !e.empty()) {
        return set_error("the table of the grain: " + e);
    }
    GrainerData * data = d.release();
    const VSFilterDependency dependency {
        data->node, data->scaled && data->first_frame + data->more_frames > 0
                        ? rpGeneral
                        : rpStrictSpatial
    };
    VSNode * result = vsapi->createVideoFilterEx2(
        data->name, data->vi, GrainerGetFrame, GrainerFree, fmParallel,
        ffGPUOutput, &dependency, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error(data->name, -1, "filter creation failed",
                           data->gpu.get());
        vsapi->mapSetError(out,
                           (data->name + ": filter creation failed"s).c_str());
        GrainerFree(data, core, vsapi);
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

static void VS_CC GrainerCreate(const VSMap * in, VSMap * out,
                                [[maybe_unused]] void * userData, VSCore * core,
                                const VSAPI * vsapi) {
    create(in, out, false, core, vsapi);
}

// vs-noise's Add: Grainer with everything off that comes after the noise.
static void VS_CC AddNoiseCreate(const VSMap * in, VSMap * out,
                                 [[maybe_unused]] void * userData,
                                 VSCore * core, const VSAPI * vsapi) {
    const auto get_float = [&](const char * name, double fallback) {
        int error = 0;
        const double v = vsapi->mapGetFloat(in, name, 0, &error);
        return error ? fallback : v;
    };
    const auto get_int = [&](const char * name, int fallback) {
        int error = 0;
        const int v = vsapi->mapGetIntSaturated(in, name, 0, &error);
        return error ? fallback : v;
    };
    VSNode * clip = vsapi->mapGetNode(in, "clip", 0, nullptr);
    const VSVideoFormat & fmt = vsapi->getVideoInfo(clip)->format;
    const double var = std::max(get_float("var", 1.0), 0.0);
    const double uvar =
        fmt.colorFamily == cfYUV ? std::max(get_float("uvar", 0.0), 0.0) : var;
    const int type = get_int("type", kGauss);
    const bool constant = get_int("constant", 0) != 0;
    const int opt = get_int("opt", 0);

    std::string problem;
    if (type < kGauss || type > kPoisson) {
        problem = "\"type\" must be 0, 1, 2, 3, or 4.";
    } else if (opt < 0 || opt > 4) {
        problem = "\"opt\" must be 0, 1, 2, 3, or 4.";
    } else if (type == kPoisson && constant) {
        problem = "\"constant\" does not work with type 4.";
    }
    for (const char * name : { "var", "uvar" }) {
        if (get_float(name, 0.0) > kMaxStrength) {
            problem = "\""s + name + "\" must be up to 65535.";
        }
    }
    for (const char * name : { "xsize", "ysize" }) {
        const double v = get_float(name, 2.0);
        if (!(v >= kMinSize && v <= 1e6)) {
            problem = "\""s + name + "\" must be from 0.01 to 1e+06.";
        }
    }
    if (!problem.empty()) {
        vsfeel_trace_error("AddNoise", -1, problem, nullptr);
        vsapi->mapSetError(out, ("AddNoise: " + problem).c_str());
        vsapi->freeNode(clip);
        return;
    }
    if (var == 0.0 && uvar == 0.0) {
        vsapi->mapConsumeNode(out, "clip", clip, maAppend);
        return;
    }

    VSMap * args = vsapi->createMap();
    vsapi->mapConsumeNode(args, "clip", clip, maAppend);
    for (const double v : { var, uvar, uvar }) {
        vsapi->mapSetFloat(args, "strength", v, maAppend);
    }
    for (const char * name : { "xsize", "ysize" }) {
        vsapi->mapSetFloat(args, "size", get_float(name, 2.0), maAppend);
    }
    for (const char * name : { "hcorr", "vcorr" }) {
        vsapi->mapSetFloat(args, name, get_float(name, 0.0), maAppend);
    }
    vsapi->mapSetData(args, "type", kTypeNames[type], -1, dtUtf8, maAppend);
    vsapi->mapSetInt(args, "seed", get_int("seed", -1), maAppend);
    vsapi->mapSetInt(args, "every", get_int("every", 1), maAppend);
    vsapi->mapSetInt(args, "static", constant, maAppend);
    vsapi->mapSetFloat(args, "protect_edges", 0.0, maAppend);
    vsapi->mapSetInt(args, "protect_neutral_chroma", 0, maAppend);
    create(args, out, true, core, vsapi);
    vsapi->freeMap(args);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_grainer(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    vspapi->registerFunction("Grainer",
                             "clip:vnode:gpu;"
                             "strength:float[];"
                             "type:data:opt;"
                             "static:int:opt;"
                             "size:float[]:opt;"
                             "seed:int:opt;"
                             "scale:float[]:opt;"
                             "sharp:float[]:opt;"
                             "temporal:float[]:opt;"
                             "protect_edges:float[]:opt;"
                             "protect_edges_blend:float:opt;"
                             "protect_neutral_chroma:int:opt;"
                             "protect_neutral_chroma_blend:float:opt;"
                             "luma_scaling:float:opt;"
                             "planes:int[]:opt;"
                             "neutral_out:int:opt;"
                             "norm_brightness:int:opt;"
                             "hcorr:float:opt;"
                             "vcorr:float:opt;"
                             "every:int:opt;",
                             "clip:vnode:gpu;", GrainerCreate, nullptr, plugin);
    vspapi->registerFunction("AddNoise",
                             "clip:vnode:gpu;"
                             "var:float:opt;"
                             "uvar:float:opt;"
                             "type:int:opt;"
                             "hcorr:float:opt;"
                             "vcorr:float:opt;"
                             "xsize:float:opt;"
                             "ysize:float:opt;"
                             "scale:float:opt;"
                             "seed:int:opt;"
                             "constant:int:opt;"
                             "every:int:opt;"
                             "opt:int:opt;",
                             "clip:vnode:gpu;", AddNoiseCreate, nullptr,
                             plugin);
}
