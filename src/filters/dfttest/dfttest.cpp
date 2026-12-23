#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
// DFTTest — Vulkan port of the vszipcu dfttest (dfttest.zig + dfttest.cu)
// and the vs-dfttest2 hiprtc backend (dft_kernels.hpp + kernel.hpp).
//
// Pipeline per processed plane:
//   pad:     reflect-pad each of the (2*radius+1) GPU source frame planes into
//            a device-local buffer (one dispatch per temporal slice)
//   fused:   per 16x16 block, im2col + window, 3D DFT, frequency filter,
//            inverse DFT, writes the center temporal slice to a float buffer
//   col2im:  overlap-adds the windowed blocks straight into the output plane
// ---------------------------------------------------------------------------

constexpr int BS = 16; // spatial block size (sbsize, fixed)

// ---------------------------------------------------------------------------
// Host-side window / sigma table math (ported from vszipcu dfttest.zig)
// ---------------------------------------------------------------------------

static double besselI0(double p_in) {
    const double p = p_in / 2.0;
    double n = 1.0;
    double t = 1.0;
    double d = 1.0;
    int k = 1;
    while (true) {
        n *= p;
        d *= static_cast<double>(k);
        const double v = n / d;
        t += v * v;
        k += 1;
        if (k >= 15 || v <= 1e-8) {
            break;
        }
    }
    return t;
}

static double getWindowValue(double location, int size, int mode, double beta) {
    const double size_f = static_cast<double>(size);
    const double temp = std::numbers::pi * location / size_f;
    switch (mode) {
    case 0:
        return 0.5 * (1.0 - std::cos(2.0 * temp));
    case 1:
        return 0.53836 - 0.46164 * std::cos(2.0 * temp);
    case 2:
        return 0.42 - 0.5 * std::cos(2.0 * temp) + 0.08 * std::cos(4.0 * temp);
    case 3:
        return 0.35875 - 0.48829 * std::cos(2.0 * temp) +
               0.14128 * std::cos(4.0 * temp) - 0.01168 * std::cos(6.0 * temp);
    case 4: {
        const double v = 2.0 * location / size_f - 1.0;
        return besselI0(std::numbers::pi * beta * std::sqrt(1.0 - v * v)) /
               besselI0(std::numbers::pi * beta);
    }
    case 5:
        return 0.27105140069342415 -
               0.433297939234486060 * std::cos(2.0 * temp) +
               0.218122999543110620 * std::cos(4.0 * temp) -
               0.065925446388030898 * std::cos(6.0 * temp) +
               0.010811742098372268 * std::cos(8.0 * temp) -
               7.7658482522509342e-4 * std::cos(10.0 * temp) +
               1.3887217350903198e-5 * std::cos(12.0 * temp);
    case 6:
        return 0.2810639 - 0.5208972 * std::cos(2.0 * temp) +
               0.1980399 * std::cos(4.0 * temp);
    case 7:
        return 1.0;
    case 8:
        return 1.0 - 2.0 * std::abs(location - size_f / 2.0) / size_f;
    case 9:
        return 0.62 - 0.48 * (location / size_f - 0.5) -
               0.38 * std::cos(2.0 * temp);
    case 10:
        return 0.355768 - 0.487396 * std::cos(2.0 * temp) +
               0.144232 * std::cos(4.0 * temp) -
               0.012604 * std::cos(6.0 * temp);
    case 11:
        return 0.3635819 - 0.4891775 * std::cos(2.0 * temp) +
               0.1365995 * std::cos(4.0 * temp) -
               0.0106411 * std::cos(6.0 * temp);
    default:
        return 0.0;
    }
}

// normalizeWindow with a fixed 16-entry buffer (window must be 16 wide)
static void normalizeWindow(double * window, int size, int step) {
    double nw[16] {};
    for (int q = 0; q < size; ++q) {
        for (int h = q; h >= 0; h -= step) {
            nw[q] += window[h] * window[h];
        }
        for (int h = q + step; h < size; h += step) {
            nw[q] += window[h] * window[h];
        }
    }
    for (int q = 0; q < size; ++q) {
        window[q] = window[q] / std::sqrt(nw[q]);
    }
}

static std::vector<double> getWindow(int radius, int block_step, int swin,
                                     double sbeta, int twin, double tbeta) {

    const int tw = 2 * radius + 1;

    double temporal[7] {};
    for (int i = 0; i < tw; ++i) {
        temporal[i] =
            getWindowValue(static_cast<double>(i) + 0.5, tw, twin, tbeta);
    }

    double spatial[16] {};
    for (int i = 0; i < 16; ++i) {
        spatial[i] =
            getWindowValue(static_cast<double>(i) + 0.5, BS, swin, sbeta);
    }
    normalizeWindow(spatial, BS, block_step);

    std::vector<double> window(static_cast<size_t>(tw) * 256);
    const double div =
        std::sqrt(static_cast<double>(tw)) * static_cast<double>(BS);
    size_t idx = 0;
    for (int t = 0; t < tw; ++t) {
        for (int s1 = 0; s1 < 16; ++s1) {
            for (int s2 = 0; s2 < 16; ++s2) {
                window[idx] = (temporal[t] * spatial[s1] * spatial[s2]) / div;
                idx += 1;
            }
        }
    }
    return window;
}

// Shewchuk exact sum (the reference uses this for the wscale, plain `+=`
// differs by a ulp).
static double fsum(const double * values, size_t n) {
    double partials[64] {};
    size_t n_partials = 0;
    for (size_t item = 0; item < n; ++item) {
        // NaN/Inf inputs make every `lo != 0.0` test true, so the expansion
        // grows one entry per item and would run off the array.
        if (n_partials + 1 >= 64) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double x = values[item];
        size_t i = 0;
        for (size_t j = 0; j < n_partials; ++j) {
            double y = partials[j];
            if (std::abs(x) < std::abs(y)) {
                std::swap(x, y);
            }
            const double hi = x + y;
            const double lo = y - (hi - x);
            if (lo != 0.0) {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        partials[i] = x;
        n_partials = i + 1;
    }
    if (n_partials == 0) {
        return 0.0;
    }
    double hi = partials[n_partials - 1];
    double lo = 0.0;
    size_t k = n_partials - 1;
    while (k > 0) {
        const double x = hi;
        const double y = partials[k - 1];
        k -= 1;
        hi = x + y;
        const double yr = hi - x;
        lo = y - yr;
        if (lo != 0.0) {
            break;
        }
    }
    if (k > 0 && ((lo < 0.0 && partials[k - 1] < 0.0) ||
                  (lo > 0.0 && partials[k - 1] > 0.0))) {
        const double y2 = lo * 2.0;
        const double x2 = hi + y2;
        if (y2 == x2 - hi) {
            hi = x2;
        }
    }
    return hi;
}

struct Complex {
    double re, im;
};

static void dftReal(Complex * dst, size_t dst_stride, const double * src,
                    size_t src_stride, int n) {
    const int out_num = n / 2 + 1;
    for (int i = 0; i < out_num; ++i) {
        Complex sum {};
        for (int j = 0; j < n; ++j) {
            const double imag = static_cast<double>(-2 * i * j) *
                                std::numbers::pi / static_cast<double>(n);
            const double s = src[static_cast<size_t>(j) * src_stride];
            sum.re += s * std::cos(imag);
            sum.im += s * std::sin(imag);
        }
        dst[static_cast<size_t>(i) * dst_stride] = sum;
    }
}

static void dftCplx(Complex * dst, const Complex * src, int n, size_t stride) {
    Complex out[16] {};
    for (int i = 0; i < n; ++i) {
        Complex sum {};
        for (int j = 0; j < n; ++j) {
            const double imag = static_cast<double>(-2 * i * j) *
                                std::numbers::pi / static_cast<double>(n);
            const double wre = std::cos(imag);
            const double wim = std::sin(imag);
            const Complex & s = src[static_cast<size_t>(j) * stride];
            sum.re += s.re * wre - s.im * wim;
            sum.im += s.re * wim + s.im * wre;
        }
        out[i] = sum;
    }
    for (int i = 0; i < n; ++i) {
        dst[static_cast<size_t>(i) * stride] = out[i];
    }
}

// 3D real DFT of the (tw x 16 x 16) window; returns tw*16*9 complex pairs.
static std::vector<double> rdftTables(int radius,
                                      const std::vector<double> & input) {
    const size_t tw = 2 * static_cast<size_t>(radius) + 1;
    const size_t cols = 9;
    const size_t csize = tw * 16 * cols;

    std::vector<Complex> output(csize);
    std::vector<Complex> output2(csize);

    if (radius == 0) {
        for (size_t i = 0; i < 16; ++i) {
            dftReal(output.data() + i * cols, 1, input.data() + i * 16, 1, BS);
        }
        for (size_t i = 0; i < cols; ++i) {
            dftCplx(output2.data() + i, output.data() + i, BS, cols);
        }
        std::vector<double> ret(csize * 2);
        for (size_t i = 0; i < csize; ++i) {
            ret[i * 2] = output2[i].re;
            ret[i * 2 + 1] = output2[i].im;
        }
        return ret;
    }

    for (size_t i = 0; i < tw * 16; ++i) {
        dftReal(output.data() + i * cols, 1, input.data() + i * 16, 1, BS);
    }
    for (size_t i = 0; i < tw; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            dftCplx(output2.data() + i * 16 * cols + j,
                    output.data() + i * 16 * cols + j, BS, cols);
        }
    }
    for (size_t i = 0; i < 16 * cols; ++i) {
        dftCplx(output.data() + i, output2.data() + i, static_cast<int>(tw),
                16 * cols);
    }
    std::vector<double> ret(csize * 2);
    for (size_t i = 0; i < csize; ++i) {
        ret[i * 2] = output[i].re;
        ret[i * 2 + 1] = output[i].im;
    }
    return ret;
}

enum class Norm { identity, sqrt, cbrt };

static double applyNorm(Norm n, double x) {
    switch (n) {
    case Norm::identity:
        return x;
    case Norm::sqrt:
        return std::sqrt(x);
    case Norm::cbrt:
        return std::pow(x, 1.0 / 3.0);
    }
    return x;
}

struct SigmaFunc {
    std::vector<double> locs;
    std::vector<double> sigmas;
    double constant = 0.0;

    static SigmaFunc initConst(Norm n, double sigma) {
        SigmaFunc f;
        f.constant = applyNorm(n, sigma);
        return f;
    }

    static SigmaFunc initPacks(const double * data, size_t count, Norm n) {
        SigmaFunc f;
        const size_t cnt = count / 2;
        f.locs.resize(cnt);
        f.sigmas.resize(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            f.locs[i] = data[i * 2];
            f.sigmas[i] = data[i * 2 + 1];
        }
        // insertion sort by loc (matches the reference)
        for (size_t i = 1; i < cnt; ++i) {
            const double kl = f.locs[i];
            const double ks = f.sigmas[i];
            size_t j = i;
            while (j > 0 && f.locs[j - 1] > kl) {
                f.locs[j] = f.locs[j - 1];
                f.sigmas[j] = f.sigmas[j - 1];
                j -= 1;
            }
            f.locs[j] = kl;
            f.sigmas[j] = ks;
        }
        for (double & s : f.sigmas) {
            s = applyNorm(n, s);
        }
        return f;
    }

    std::optional<double> eval(double x) const {
        if (locs.empty()) {
            return constant;
        }
        // Extrapolating a rising curve below its first point gives a negative
        // sigma, which amplifies weak bins without limit.
        if (x < locs[0]) {
            return std::nullopt;
        }
        for (size_t i = 0; i + 1 < locs.size(); ++i) {
            if (x <= locs[i + 1]) {
                const double w = (x - locs[i]) / (locs[i + 1] - locs[i]);
                return (1.0 - w) * sigmas[i] + w * sigmas[i + 1];
            }
        }
        return std::nullopt;
    }
};

static double getLocation(int position, int length) {
    if (length == 1) {
        return 0.0;
    }
    const int half = length / 2;
    if (position > half) {
        return static_cast<double>(length - position) /
               static_cast<double>(half);
    }
    return static_cast<double>(position) / static_cast<double>(half);
}

static std::optional<double> getSigma(int position, int length,
                                      const SigmaFunc & func) {
    if (length == 1) {
        return 1.0;
    }
    return func.eval(getLocation(position, length));
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

static int calcPadSize(int size, int block_step) {
    const int rem = size % BS;
    return size + (rem != 0 ? BS - rem : 0) +
           std::max(BS - block_step, block_step) * 2;
}

static int calcPadNum(int size, int block_step) {
    return (calcPadSize(size, block_step) - BS) / block_step + 1;
}

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// DFTTest runs on the R80 GPU API: the input clip is GPU resident, the filter
// reads the core's frame planes and writes a GPU output frame, and the core
// owns every transfer (std.GPUUpload/GPUDownload). Per output frame a single
// recording pads each of the tw temporal source planes into a device-local
// buffer, runs the fused im2col+3D-DFT+filter+inverse kernel, then overlap-adds
// (col2im) straight into the output frame plane. There is no host copy, no
// frame cache and no filter-owned semaphore: one exec pool, one submission.

struct DftPlaneConfig {
    int width {}; // frame plane pixels
    int height {};
    int pw {}; // padded dims
    int ph {};
    int hn {};        // block grid columns
    int vn {};        // block grid rows
    int patches {};   // patches (see BlockPatch) per row
    int row_first {}; // patch rows that reach a visible sample: [first, last)
    int row_last {};
    int stripe_rows {};            // patch rows fused/col2im process per pass
    int spatial_rows {};           // patch rows the spatial buffer allocates
    VkDeviceSize slice_bytes {};   // one padded slice, in strips 4 wide
    VkDeviceSize spatial_bytes {}; // spatial_rows of overlap-added patches
};

// The patch of neighbouring blocks one fused workgroup transforms, adds up and
// stores, in samples. Matches PATCH_X and PATCH_Y in the shader.
struct BlockPatch {
    static constexpr int x = 4, y = 2;
    int step {};
    constexpr int width() const {
        return (x - 1) * step + BS;
    }
    constexpr int height() const {
        return (y - 1) * step + BS;
    }
    // Rows from one patch to the next, and how many patch rows above it still
    // reach a patch's first row.
    constexpr int pitch() const {
        return y * step;
    }
    constexpr int lookback() const {
        return (height() - 1) / pitch();
    }
    constexpr VkDeviceSize bytes() const {
        return static_cast<VkDeviceSize>((width() + 3) / 4) * height() * 4 *
               sizeof(float);
    }
};

// The handoff between fused and col2im is the filter's largest traffic: a full
// 1080p frame of patches is 37 MB, written and read once. Processing the frame
// in stripes of patch rows, with the handoff in a ring of kSpatialRowBudget
// bytes, keeps both the write and the read in the last-level cache. 24 MiB is
// within 2% of the best on parts with 32, 48 and 96 MiB; 40 costs up to 25% on
// the first. VSFEEL_DFTTEST_L2_TARGET overrides it.
constexpr VkDeviceSize kSpatialRowBudget = 24 * 1024 * 1024;

static void dft_plan_spatial(DftPlaneConfig & cfg, const BlockPatch & patch,
                             VkDeviceSize target) {
    const int lookback = patch.lookback();
    const VkDeviceSize bytes_per_row = cfg.patches * patch.bytes();
    // The fewest stripes whose rows, plus the rows carried over from the stripe
    // before, fit the budget; then the smallest ring that holds them.
    const int rows = cfg.row_last - cfg.row_first;
    const int budget_rows =
        static_cast<int>(std::min<VkDeviceSize>(target / bytes_per_row, rows));
    const int max_stripe = std::max(1, budget_rows - lookback);
    const int stripes =
        budget_rows >= rows ? 1 : (rows + max_stripe - 1) / max_stripe;
    cfg.stripe_rows = (rows + stripes - 1) / stripes;
    cfg.spatial_rows = std::min(cfg.stripe_rows + lookback, rows);
    cfg.spatial_bytes = cfg.spatial_rows * bytes_per_row;
}

// Workgroup shapes, as the shader declares them. A pad or col2im invocation
// handles four samples side by side.
constexpr GpuWorkgroup kPadGroup { .x = 8, .y = 16 };
constexpr GpuWorkgroup kPlaneGroup { .x = 32, .y = 8 };

static uint32_t group_count(int size, uint32_t group) {
    return (static_cast<uint32_t>(size) + group - 1) / group;
}

// A 2D dispatch cannot fold an over-wide grid into Y, so reject it at creation
// instead of dispatching a clamped grid that leaves the tail unwritten.
static std::optional<std::string>
dft_grid_error(const DftPlaneConfig & cfg, int plane, const BlockPatch & patch,
               const VkPhysicalDeviceLimits & lim) {
    const int64_t max_x = lim.maxComputeWorkGroupCount[0];
    const int64_t max_y = lim.maxComputeWorkGroupCount[1];
    const auto over = [&](int64_t gx, int64_t gy,
                          const char * what) -> std::optional<std::string> {
        if (gx <= max_x && gy <= max_y) {
            return std::nullopt;
        }
        return "plane " + std::to_string(plane) + "'s " + what + " needs a " +
               std::to_string(gx) + "x" + std::to_string(gy) +
               " workgroup grid, more than this device can dispatch (" +
               std::to_string(max_x) + "x" + std::to_string(max_y) + ")";
    };

    if (auto e = over(group_count(cfg.pw, kPadGroup.x * 4),
                      group_count(cfg.ph, kPadGroup.y), "pad pass")) {
        return e;
    }
    if (auto e = over(cfg.patches, cfg.stripe_rows, "fused pass")) {
        return e;
    }

    const int y_first = (cfg.ph - cfg.height) / 2;
    const int y_last = y_first + cfg.height - 1;
    for (int row_base = cfg.row_first; row_base < cfg.row_last;
         row_base += cfg.stripe_rows) {
        const int row_end = std::min(row_base + cfg.stripe_rows, cfg.row_last);
        const int y_begin = std::max(y_first, row_base * patch.pitch());
        // Same bound the recording uses: the last stripe owns every remaining
        // row because col2im clamps its window to vn-1.
        const int y_end = (row_end == cfg.row_last)
                              ? y_last
                              : std::min(y_last, row_end * patch.pitch() - 1);
        if (y_end < y_begin) {
            continue;
        }
        if (auto e = over(group_count(cfg.pw, kPlaneGroup.x * 4),
                          group_count(y_end - y_begin + 1, kPlaneGroup.y),
                          "col2im pass")) {
            return e;
        }
    }
    return std::nullopt;
}

// The push constants narrow every pitch to int32, and the creation-time
// padded-plane bound does not cover (height-1)*stride, so the frame path bounds
// the pitches it actually reads and writes (source pitches are not probed at
// creation at all).
static bool dft_offsets_fit(const DftPlaneConfig & cfg, int stride) {
    return static_cast<int64_t>(cfg.height - 1) * stride + cfg.width - 1 <=
           INT32_MAX;
}

// Every offset pushed to the shader is int32. The window/sigma tables share
// one `wt` buffer and are addressed by the `*_base` fields; the plane buffers
// are bound whole, so their indices start at 0.
struct DftPushConstants {
    int32_t width;
    int32_t height;
    int32_t src_stride;
    int32_t dst_stride;
    int32_t ring_rows;
    int32_t ring_base;
    int32_t row_base;
    int32_t y_begin;
    int32_t y_end;
    float sigma;
    float sigma2;
    float pmin;
    float pmax;
    float beta;
};

// GPU-timing probe (VSFEEL_DFTTEST_GPUTRACE=<frame>, default 100 under
// VSFEEL_DEBUG=2): one warm frame stamps the head, pad, fused and col2im
// boundaries of the first processed plane into a query pool, whose results the
// same command buffer copies into a mapped buffer. The host waits the
// submission out once to read them.
struct DftGpuProbe {
    VkQueryPool query {};
    GpuBuffer buf;
    uint64_t * map {};
    std::atomic<int> armed { 0 };
};

struct DftData {
    VSNode * node {};
    const VSVideoInfo * vi {};

    int bits {}, elem_bytes {};
    // half input: a 2-byte element like u16, but the sample is a float. The
    // padded plane stages native half and the wideners are exact, so the f32
    // working path is fed the same values the f32 input path would carry and
    // only the final store rounds.
    bool half {};
    bool process[3] { false, false, false };

    int radius {}, block_step {}, tw {};
    // Bytes the stripe ring may occupy (VSFEEL_DFTTEST_L2_TARGET).
    VkDeviceSize spatial_target {};
    bool zmean {};
    float sigma_scalar {}; // scaled by wscale when ftype < 2
    float sigma2 {};
    float pmin {};
    float pmax {};
    float beta {}; // f0beta (unscaled)

    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    VkPipeline pad_pipeline {};
    VkPipeline col2im_pipeline {};
    VkPipeline fused_pipeline {};

    // shared constant buffer: window, then window_freq, then the sigma array
    GpuBuffer wt;

    std::array<DftPlaneConfig, 3> planes {};
    VSGPUExecPool * pool {};

    // VSFEEL_DFTTEST_GPUTRACE=<frame>: one-shot GPU kernel timings on a warm
    // frame. Only created when the compute queue family can timestamp at all
    // (writing one where timestampValidBits is 0 can hang the engine).
    bool gpu_trace { false };
    int gpu_trace_frame { 100 };
    DftGpuProbe probe;

    // VSFEEL_DFTTEST_TIMING=1: per-frame host stage split. The host side is
    // only acquire/record/submit now, but the split still says whether a frame
    // is host- or GPU-bound, which no kernel timing can.
    bool host_timing { false };
    // Read the temporal source planes from private device-local copies (see
    // gpu_stage_plane); off with VSFEEL_DFT_STAGE=0.
    bool stage { true };
    // Scratch shared by every frame of the instance (see dft_make_scratch).
    GpuBuffer spatial;
    std::array<GpuBuffer, 7> padded {};
    // Persistent ring of padded source slices: the temporal window overlaps the
    // previous frame's by tw-1 slices, so slots keyed by frame number mean a
    // frame pads one slice instead of tw. Correctness rests on the barrier behind
    // every fused pass plus the tags only being published after a successful
    // submit.
    std::mutex scratch_lock;
    std::array<std::vector<GpuBuffer>, 3> src_ring {}; // [plane][slot]
    std::array<std::vector<int>, 3>
        src_tag {}; // [plane][slot] -> frame, or INT_MIN
    int src_slots {};
    bool src_ring_on {};
    // Capacity the padded-source ring was planned against, released with the
    // instance.
    CacheClaim src_claim {};
    // The last submission, up to which frames may still read the ring.
    uint64_t src_ring_value {};
    // Bytes the ring holds: what its claim was planned against, and what a
    // pressure shrink is measured against.
    VkDeviceSize src_ring_total {};
    std::atomic<uint64_t> ht_acquire_ns {}, ht_record_ns {}, ht_submit_ns {},
        ht_total_ns {}, ht_n {};

    ~DftData() {
        if (host_timing && ht_n.load()) {
            const double n = static_cast<double>(ht_n.load());
            fprintf(stderr,
                    "[dfttest-timing] frames=%.0f per-frame us: acquire=%7.1f "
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
        // pipelines and layouts below are safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
            pool = nullptr;
        }
        VkDevice dev = gpu->device;
        if (pad_pipeline) {
            gpu->vk->vkDestroyPipeline(dev, pad_pipeline, nullptr);
        }
        if (col2im_pipeline) {
            gpu->vk->vkDestroyPipeline(dev, col2im_pipeline, nullptr);
        }
        if (fused_pipeline) {
            gpu->vk->vkDestroyPipeline(dev, fused_pipeline, nullptr);
        }
        if (pipeline_layout) {
            gpu->vk->vkDestroyPipelineLayout(dev, pipeline_layout, nullptr);
        }
        if (set_layout) {
            gpu->vk->vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
        }
        gpu_destroy_buffer(*gpu, wt);
        gpu_destroy_buffer(*gpu, spatial);
        for (auto & slice : padded) {
            gpu_destroy_buffer(*gpu, slice);
        }
        for (auto & plane_ring : src_ring) {
            for (auto & slot : plane_ring) {
                gpu_destroy_buffer(*gpu, slot);
            }
        }
        if (probe.query) {
            gpu->vk->vkDestroyQueryPool(dev, probe.query, nullptr);
        }
        gpu_destroy_buffer(*gpu, probe.buf);
    }
};

// ---------------------------------------------------------------------------
// Pipeline creation
// ---------------------------------------------------------------------------

constexpr uint32_t kPatchBlocks = 8;
static_assert(kPatchBlocks == BlockPatch::x * BlockPatch::y);

// A kernel for u16, f16 and f32, the workgroup its shader declares, and whether
// it uses no subgroup operation; tools/shader_limits.py checks every row.
struct Kernel {
    struct {
        const uint32_t * code {};
        size_t size {};
    } io[3] {};
    GpuWorkgroup workgroup;
    bool no_subgroups {};
};
// pad, col2im, then fused per temporal radius: 16 lanes per block, which share 16
// rows of queued columns (vec2) and the DC gain.
static const Kernel kKernels[6] {
    { { { dfttest_u16_pad_spv, dfttest_u16_pad_spv_size },
        { dfttest_f16_pad_spv, dfttest_f16_pad_spv_size },
        { dfttest_f32_pad_spv, dfttest_f32_pad_spv_size } },
      kPadGroup,
      true },
    { { { dfttest_u16_col2im_spv, dfttest_u16_col2im_spv_size },
        { dfttest_f16_col2im_spv, dfttest_f16_col2im_spv_size },
        { dfttest_f32_col2im_spv, dfttest_f32_col2im_spv_size } },
      kPlaneGroup,
      true },
    { { { dfttest_u16_fused_r0_spv, dfttest_u16_fused_r0_spv_size },
        { dfttest_f16_fused_r0_spv, dfttest_f16_fused_r0_spv_size },
        { dfttest_f32_fused_r0_spv, dfttest_f32_fused_r0_spv_size } },
      { .x = kPatchBlocks * 16,
        .shared_bytes = kPatchBlocks * (16 * 9 * 8 + 4) },
      false },
    { { { dfttest_u16_fused_r1_spv, dfttest_u16_fused_r1_spv_size },
        { dfttest_f16_fused_r1_spv, dfttest_f16_fused_r1_spv_size },
        { dfttest_f32_fused_r1_spv, dfttest_f32_fused_r1_spv_size } },
      { .x = kPatchBlocks * 16,
        .shared_bytes = kPatchBlocks * (16 * 19 * 8 + 4) },
      false },
    { { { dfttest_u16_fused_r2_spv, dfttest_u16_fused_r2_spv_size },
        { dfttest_f16_fused_r2_spv, dfttest_f16_fused_r2_spv_size },
        { dfttest_f32_fused_r2_spv, dfttest_f32_fused_r2_spv_size } },
      { .x = kPatchBlocks * 16,
        .shared_bytes = kPatchBlocks * (16 * 21 * 8 + 4) },
      false },
    { { { dfttest_u16_fused_r3_spv, dfttest_u16_fused_r3_spv_size },
        { dfttest_f16_fused_r3_spv, dfttest_f16_fused_r3_spv_size },
        { dfttest_f32_fused_r3_spv, dfttest_f32_fused_r3_spv_size } },
      { .x = kPatchBlocks * 16,
        .shared_bytes = kPatchBlocks * (16 * 23 * 8 + 4) },
      false }
};

// The fused kernel exchanges data between the 16 lanes of a block across
// subgroupBarrier() -- a barrier whose scope is one subgroup -- so every aligned
// 16-lane tile has to live inside a single subgroup. That holds when the
// subgroup size in use is a multiple of 16, and only then; 32 is what the target
// GPU is tuned for.
//
// Its variant is baked in as specialization constants so the
// dead filter branches (and their divisions) vanish, matching the reference's
// compile-time `#if FILTER_TYPE` selection. The env overrides exist so a probe
// run can force a subgroup size (or deliberately request an invalid one and
// watch the driver reject it).
// `no_subgroups` (pad and col2im) leaves the driver's subgroup width alone
// instead of pinning it to wave32 for the fused kernel's sake.
static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size, GpuWorkgroup workgroup,
                int32_t block_step, int32_t filter_type, bool zmean,
                bool sigma_table, bool one_window, bool no_subgroups) {

    // The probe knobs win over the default selection below on purpose: they
    // exist so a run can force a subgroup size, or deliberately request one the
    // device does not offer and watch it be rejected.
    const int forced_sgsize = env_int("VSFEEL_DFTTEST_SGSIZE", 0);
    const bool forced_invalid = env_flag("VSFEEL_DFTTEST_SGSIZE_INVALID");

    // Ask for 32 when the device can be asked at all; otherwise keep the
    // driver's default only if it is itself a multiple of 16. Taking any
    // default, as this did before, ran the fused kernel on a device whose
    // subgroups are 8 lanes wide with every 16-lane tile split across two
    // subgroups: a silent race the subgroup barrier cannot order.
    uint32_t subgroup_size = 0;
    if (!no_subgroups) {
        if (forced_invalid) {
            subgroup_size = 17; // invalid on purpose, to test driver validation
        } else if (forced_sgsize > 0) {
            subgroup_size = static_cast<uint32_t>(forced_sgsize);
        } else if (gpu.has_subgroup_size(32, workgroup.invocations())) {
            subgroup_size = 32;
        } else if (gpu.subgroup_size % 16 != 0) {
            return std::string(
                       "dfttest's fused kernel needs a subgroup size that is "
                       "a multiple of 16 lanes (16-lane tiles share data across a subgroup "
                       "barrier); this device's default is ") +
                   std::to_string(gpu.subgroup_size) +
                   ", and it cannot be asked for another";
        }
    }

    // The same five constants for every kernel; each reads the ones it declares.
    const int32_t spec_values[5] { filter_type, zmean, block_step, sigma_table,
                                   one_window };
    VkSpecializationMapEntry spec_entries[5] {};
    for (uint32_t i = 0; i < 5; ++i) {
        spec_entries[i] = { .constantID = i + 1,
                            .offset =
                                static_cast<uint32_t>(i * sizeof(int32_t)),
                            .size = sizeof(int32_t) };
    }

    return gpu_create_pipeline(gpu, code, code_size, layout, spec_entries,
                               spec_values, 5, sizeof(spec_values), "dfttest",
                               subgroup_size, workgroup);
}

static bool dfttest_trace() {
    static const bool v = vsfeel_debug_trace("VSFEEL_DFTTEST_TRACE");
    return v;
}


// The scratch every frame shares: the block ring, plus the padded window when
// no source ring holds it. Sized for the largest plane, since the planes run
// one after another. Made by the first frame, so a node nobody renders is free.
static std::string dft_make_scratch(DftData & d, VSCore * core) {
    VkDeviceSize spatial_bytes = 0;
    VkDeviceSize slice_bytes = 0;
    for (int p = 0; p < d.vi->format.numPlanes; ++p) {
        if (d.process[p]) {
            spatial_bytes = std::max(spatial_bytes, d.planes[p].spatial_bytes);
            slice_bytes = std::max(slice_bytes, d.planes[p].slice_bytes);
        }
    }
    if (!d.spatial.handle) {
        if (auto e = gpu_make_buffer(*d.gpu, core, spatial_bytes, d.spatial,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            !e.empty()) {
            return "spatial buffer: " + e;
        }
    }
    for (int t = 0; t < d.tw && !d.src_ring_on; ++t) {
        if (d.padded[t].handle) {
            continue;
        }
        if (auto e = gpu_make_buffer(*d.gpu, core, slice_bytes, d.padded[t],
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            !e.empty()) {
            return "padded buffer: " + e;
        }
    }
    return {};
}

static DftPushConstants base_pc(const DftData & d) {
    DftPushConstants pc {};
    pc.sigma = d.sigma_scalar;
    pc.sigma2 = d.sigma2;
    pc.pmin = d.pmin;
    pc.pmax = d.pmax;
    pc.beta = d.beta;
    return pc;
}

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

// GPU input, GPU output: the kernels read the core's source frame planes
// directly (pad) and write the output frame plane (col2im). The core owns
// every transfer.
static const VSFrame * dft_gpu_frame(DftData * d, int n,
                                     VSFrameContext * frameCtx, VSCore * core,
                                     const VSAPI * vsapi) {

    const int numPlanes = d->vi->format.numPlanes;
    const int tw = d->tw;

    std::array<const VSFrame *, 7> src {};
    for (int t = 0; t < tw; ++t) {
        const int idx = std::clamp(n - d->radius + t, 0, d->vi->numFrames - 1);
        src[t] = vsfeel_get_frame(
            vsapi, idx, d->node, frameCtx, "DFTTest",
            "a temporal source frame could not be fetched", d->gpu.get());
        if (!src[t]) {
            for (int u = 0; u < t; ++u) {
                vsapi->freeFrame(src[u]);
            }
            return nullptr;
        }
    }
    const VSFrame * center = src[d->radius];

    // Every plane is either processed or shared from the center frame, and
    // `planes` cannot be empty (the core rejects empty arrays without the
    // `empty` marker), so at least one plane is always processed.
    bool all_process = true;
    for (int p = 0; p < numPlanes; ++p) {
        all_process &= d->process[p];
    }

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
        vsfeel_trace_error("DFTTest", n, "failed to allocate the output frame",
                           d->gpu.get());
        vsapi->setFilterError("DFTTest: failed to allocate the output frame",
                              frameCtx);
        for (int t = 0; t < tw; ++t) {
            vsapi->freeFrame(src[t]);
        }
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
        vsfeel_trace_error("DFTTest", n, message, d->gpu.get());
        vsapi->setFilterError(("DFTTest: " + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        for (int t = 0; t < tw; ++t) {
            vsapi->freeFrame(src[t]);
        }
        return nullptr;
    };
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }
    auto t1 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    // Every frame of an instance works in the same scratch. They could not have
    // overlapped anyway (a barrier waits for the whole queue), and one set of
    // buffers stays in the GPU's cache where a set per frame in flight did not.
    // The lock is held to the submit: the source ring needs record order to be
    // submission order, or a later frame could overwrite a slot before its
    // reader ran.
    std::unique_lock<std::mutex> scratch_guard(d->scratch_lock);
    // Under pressure the ring gives way and every frame pads its whole window,
    // which does not change the output. Earlier frames still read it, so wait
    // for them: handing the buffers to this recording would free them at once if
    // it failed. If the wait cannot tell, the ring stays.
    if (d->src_ring_on &&
        vsfeel_cache_poll(d->src_claim, *d->gpu, core) < d->src_ring_total &&
        vsGPUDrainSafeToDestroy(d->gpu->api->gpuExecWaitValue(
            d->pool, d->src_ring_value, errbuf, sizeof(errbuf)))) {
        for (auto & plane_ring : d->src_ring) {
            for (auto & slot : plane_ring) {
                gpu_destroy_buffer(*d->gpu, slot);
            }
            plane_ring.clear();
        }
        d->src_ring_on = false;
        d->src_slots = 0;
        d->src_ring_total = 0;
        d->src_claim = CacheClaim {};
        if (dfttest_trace()) {
            fprintf(stderr, "[dfttest-plan] padded-source ring retired under "
                            "memory pressure\n");
        }
    }
    // Slots this frame fills, published to the tags only after a good submit.
    struct RingFill {
        int plane, slot, frame;
    };
    std::array<RingFill, 21> ring_fills {};
    int ring_fill_count = 0;
    const VkPhysicalDeviceLimits & lim = d->gpu->limits;
    const bool gputrace = d->gpu_trace && n == d->gpu_trace_frame &&
                          d->probe.armed.exchange(1) == 0;
    int probe_plane = -1;
    if (gputrace) {
        for (int p = 0; p < numPlanes && probe_plane < 0; ++p) {
            if (d->process[p]) {
                probe_plane = p;
            }
        }
        d->gpu->vk->vkCmdResetQueryPool(cmd, d->probe.query, 0, 4);
        d->gpu->vk->vkCmdWriteTimestamp2(
            cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, d->probe.query, 0);
    }

    if (auto e = dft_make_scratch(*d, core); !e.empty()) {
        return fail(e);
    }

    const BlockPatch patch { d->block_step };
    for (int plane = 0; plane < numPlanes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }
        const auto & cfg = d->planes[plane];

        VSVulkanPlaneInfo dst_plane {};
        if (d->gpu->api->getGPUPlane(dst, plane, &dst_plane)) {
            return fail("output plane " + std::to_string(plane) +
                        " is not GPU resident");
        }
        if (auto e = vsfeel_plane_range_error(dst_plane, *d->gpu,
                                              "the output plane");
            !e.empty()) {
            return fail(e);
        }
        const int dst_stride =
            static_cast<int>(vsapi->getStride(dst, plane) / d->elem_bytes);
        if (!dft_offsets_fit(cfg, dst_stride)) {
            return fail("plane " + std::to_string(plane) + " output pitch " +
                        std::to_string(dst_stride) +
                        " overflows the kernel's 32-bit addressing");
        }

        DftPushConstants pc_base = base_pc(*d);
        pc_base.width = cfg.width;
        pc_base.height = cfg.height;
        pc_base.dst_stride = dst_stride;

        // The padded slices of the temporal window: from the ring where an
        // earlier frame left them, padded from the source plane otherwise.
        struct PadJob {
            VkBuffer src, dst;
            int stride;
        };
        std::array<PadJob, 7> pads {};
        int pad_count = 0;
        bool any_staged = false;
        std::array<VkBuffer, 7> slices {};
        for (int t = 0; t < tw; ++t) {
            const int frame =
                std::clamp(n - d->radius + t, 0, d->vi->numFrames - 1);
            if (d->src_ring_on) {
                const int slot = frame % d->src_slots;
                slices[t] = d->src_ring[plane][slot].buffer;
                bool ready = d->src_tag[plane][slot] == frame;
                // a clamped duplicate of a slice this frame already pads
                for (int i = 0; i < ring_fill_count; ++i) {
                    ready |= ring_fills[i].plane == plane &&
                             ring_fills[i].frame == frame;
                }
                if (ready) {
                    continue;
                }
                ring_fills[ring_fill_count++] = { plane, slot, frame };
            } else {
                slices[t] = d->padded[t].buffer;
            }

            VSVulkanPlaneInfo sp {};
            if (d->gpu->api->getGPUPlane(src[t], plane, &sp)) {
                return fail("source plane " + std::to_string(plane) +
                            " is not GPU resident");
            }
            if (auto e =
                    vsfeel_plane_range_error(sp, *d->gpu, "the source plane");
                !e.empty()) {
                return fail(e);
            }
            const int src_stride = static_cast<int>(
                vsapi->getStride(src[t], plane) / d->elem_bytes);
            if (!dft_offsets_fit(cfg, src_stride)) {
                return fail("plane " + std::to_string(plane) +
                            " source pitch " + std::to_string(src_stride) +
                            " overflows the kernel's 32-bit addressing");
            }
            PadJob job { sp.buffer, slices[t], src_stride };
            // The pad pass is the only reader of these planes; a private copy
            // (see gpu_stage_plane) is what makes it fast on some GPUs.
            if (d->stage) {
                GpuBuffer staged {};
                if (auto e =
                        gpu_stage_plane(*d->gpu, core, ctx, cmd, sp, staged);
                    !e.empty()) {
                    return fail("staged source: " + e);
                }
                job.src = staged.buffer;
                any_staged = true;
            }
            pads[pad_count++] = job;
        }
        if (any_staged) {
            gpu_stage_barrier(*d->gpu, cmd);
        }
        const VkBuffer tables[2] { d->wt.buffer, d->wt.buffer };
        const int pad_y = (cfg.ph - cfg.height) / 2;
        const int y_first = pad_y;
        const int y_last = pad_y + cfg.height - 1;

        // No barrier in front: what a pad overwrites was last read by a fused
        // pass, and every fused pass has a barrier behind it, here or in the
        // frame submitted before. The one below covers the block ring.
        vsfeel_trace_mark("pad");
        for (int i = 0; i < pad_count; ++i) {
            DftPushConstants pc = pc_base;
            pc.src_stride = pads[i].stride;
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          d->pad_pipeline);
            gpu_push_buffers_at(*d->gpu, cmd, d->pipeline_layout, 1,
                                &pads[i].dst, 1);
            gpu_push_buffers_at(*d->gpu, cmd, d->pipeline_layout, 4,
                                &pads[i].src, 1);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                               sizeof(pc));
            d->gpu->vk->vkCmdDispatch(cmd, group_count(cfg.pw, kPadGroup.x * 4),
                                      group_count(cfg.ph, kPadGroup.y), 1);
        }
        gpu_barrier(*d->gpu, cmd);
        if (gputrace && plane == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->probe.query, 1);
        }

        for (int row_base = cfg.row_first; row_base < cfg.row_last;
             row_base += cfg.stripe_rows) {
            const int row_end =
                std::min(row_base + cfg.stripe_rows, cfg.row_last);
            // Every row this stripe touches sits less than two rings above it.
            const int ring_base = std::max(0, row_base - patch.lookback()) /
                                  cfg.spatial_rows * cfg.spatial_rows;

            // fused: im2col + spatial/temporal DFT + filter + inverse, writing
            // the center temporal slice of the stripe's blocks into the ring.
            vsfeel_trace_mark("fused");
            {
                DftPushConstants pc = pc_base;
                pc.ring_rows = cfg.spatial_rows;
                pc.ring_base = ring_base;
                pc.row_base = row_base;
                d->gpu->vk->vkCmdBindPipeline(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->fused_pipeline);
                gpu_push_buffer_array(*d->gpu, cmd, d->pipeline_layout, 1,
                                      slices.data(), static_cast<uint32_t>(tw));
                gpu_push_buffers_at(*d->gpu, cmd, d->pipeline_layout, 2,
                                    &d->spatial.buffer, 1);
                gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, tables, 1);
                gpu_push_buffers_at(*d->gpu, cmd, d->pipeline_layout, 5, tables,
                                    2);
                gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                                   sizeof(pc));
                d->gpu->vk->vkCmdDispatch(cmd, cfg.patches, row_end - row_base,
                                          1);
            }
            gpu_barrier(*d->gpu, cmd);
            if (gputrace && plane == probe_plane && row_base == cfg.row_first) {
                d->gpu->vk->vkCmdWriteTimestamp2(
                    cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->probe.query,
                    2);
            }

            // col2im: overlap-add the stripe's completed output rows straight
            // into the output plane. Only rows whose block support is complete
            // (blocks up to row_end-1) are ready; the next stripe's rows need
            // blocks the next stripe produces. The last stripe has no next one,
            // and col2im clamps i2 to vn-1, so every remaining padded row is
            // ready even past row_end*block_step-1.
            vsfeel_trace_mark("col2im");
            {
                const int y_begin = std::max(y_first, row_base * patch.pitch());
                const int y_end =
                    (row_end == cfg.row_last)
                        ? y_last
                        : std::min(y_last, row_end * patch.pitch() - 1);
                if (y_end >= y_begin) {
                    DftPushConstants pc = pc_base;
                    pc.ring_rows = cfg.spatial_rows;
                    pc.ring_base = ring_base;
                    pc.y_begin = y_begin;
                    pc.y_end = y_end;
                    const VkBuffer buffers[2] { d->spatial.buffer,
                                                dst_plane.buffer };
                    d->gpu->vk->vkCmdBindPipeline(
                        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                        d->col2im_pipeline);
                    gpu_push_buffers_at(*d->gpu, cmd, d->pipeline_layout, 2,
                                        buffers, 2);
                    gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, tables,
                                     1);
                    gpu_push_buffers_at(*d->gpu, cmd, d->pipeline_layout, 5,
                                        tables, 2);
                    gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                                       sizeof(pc));
                    d->gpu->vk->vkCmdDispatch(
                        cmd, group_count(cfg.pw, kPlaneGroup.x * 4),
                        group_count(y_end - y_begin + 1, kPlaneGroup.y), 1);
                }
            }
            if (gputrace && plane == probe_plane && row_base == cfg.row_first) {
                d->gpu->vk->vkCmdWriteTimestamp2(
                    cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->probe.query,
                    3);
            }
            // The next stripe's fused overwrites the ring slots this col2im
            // read; the last stripe has no next writer (the next plane's
            // barrier covers the shared buffers).
            if (row_end < cfg.row_last) {
                gpu_barrier(*d->gpu, cmd);
            }
        }
    }
    if (gputrace) {
        d->gpu->vk->vkCmdCopyQueryPoolResults(
            cmd, d->probe.query, 0, 4, d->probe.buf.buffer, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }
    auto t2 = d->host_timing ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point {};

    // The pool turns the source planes' producer pairs into device-side waits
    // and publishes the output's producers; frames stay alive until the
    // submission completes. Clamped temporal boundaries map several slices to
    // one frame, so identical frames are declared once.
    for (int t = 0; t < tw; ++t) {
        bool dup = false;
        for (int u = 0; u < t; ++u) {
            dup |= src[u] == src[t];
        }
        if (!dup) {
            d->gpu->api->gpuExecReadsFrame(ctx, src[t]);
        }
    }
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
    d->src_ring_value = signaled;
    // Publish the slots only now: a failed submit must not claim bytes nobody
    // wrote, and from here the queue owns their contents.
    for (int i = 0; i < ring_fill_count; ++i) {
        const RingFill & c = ring_fills[i];
        d->src_tag[c.plane][c.slot] = c.frame;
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

    if (dfttest_trace()) {
        fprintf(stderr, "[dfttest-trace] n=%d tw=%d submitted\n", n, tw);
    }

    if (gputrace) {
        // One-shot probe: wait this submission out so the query results are
        // final, then read the mapped copy the command buffer made.
        char perr[256] {};
        if (d->gpu->api->gpuExecWaitValue(d->pool, signaled, perr,
                                          sizeof(perr)) == gdDrained) {
            const double period = lim.timestampPeriod;
            const auto us = [period](uint64_t a, uint64_t b) {
                return static_cast<double>(b - a) * period / 1000.0;
            };
            const uint64_t * ts = d->probe.map;
            fprintf(
                stderr,
                "[dfttest-gpu] n=%d pad=%.1fus fused=%.1fus col2im=%.1fus total=%.1fus\n",
                n, us(ts[0], ts[1]), us(ts[1], ts[2]), us(ts[2], ts[3]),
                us(ts[0], ts[3]));
        } else {
            fprintf(stderr, "[dfttest-gpu] probe wait failed: %s\n", perr);
        }
    }

    for (int t = 0; t < tw; ++t) {
        vsapi->freeFrame(src[t]);
    }

    return dst;
}

static const VSFrame * VS_CC DftGetFrame(int n, int activationReason,
                                         void * instanceData,
                                         [[maybe_unused]] void ** frameData,
                                         VSFrameContext * frameCtx,
                                         VSCore * core, const VSAPI * vsapi) {

    DftData * d = static_cast<DftData *>(instanceData);

    if (activationReason == arInitial) {
        const int start = std::max(n - d->radius, 0);
        const int end = std::min(n + d->radius, d->vi->numFrames - 1);
        for (int i = start; i <= end; ++i) {
            vsapi->requestFrameFilter(i, d->node, frameCtx);
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    return dft_gpu_frame(d, n, frameCtx, core, vsapi);
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC DftFree(void * instanceData, [[maybe_unused]] VSCore * core,
                          const VSAPI * vsapi) {

    DftData * d = static_cast<DftData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

static void VS_CC DftCreate(const VSMap * in, VSMap * out,
                            [[maybe_unused]] void * userData, VSCore * core,
                            const VSAPI * vsapi) {

    auto d { std::make_unique<DftData>() };

    // Opt-in host-path timing; the default path records no clocks.
    d->host_timing = vsfeel_debug_probe("VSFEEL_DFTTEST_TIMING");

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    int error;

    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error("DFTTest", -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, ("DFTTest: " + error_message).c_str());
        vsapi->freeNode(d->node);
    };

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error("only constant format clips are supported.");
    }

    const auto & fmt = d->vi->format;
    const int bits = fmt.bitsPerSample;
    const bool depth_ok =
        (fmt.sampleType == stFloat && (bits == 32 || bits == 16)) ||
        (fmt.sampleType == stInteger && bits == 16);
    if (!depth_ok || d->vi->width <= 0 || d->vi->height <= 0 ||
        (fmt.colorFamily != cfGray && fmt.colorFamily != cfYUV &&
         fmt.colorFamily != cfRGB)) {
        return set_error(
            "input bitdepth must be u16 (16-bit integer), f16 or f32 (16/32-bit float), Gray/YUV/RGB.");
    }
    if (d->vi->numFrames <= 0) {
        return set_error("clip frame count must be known and positive.");
    }
    d->bits = bits;
    d->elem_bytes = bits / 8;
    d->half = fmt.sampleType == stFloat && bits == 16;

    int ftype = vsh::int64ToIntS(vsapi->mapGetInt(in, "ftype", 0, &error));
    if (error) {
        ftype = 0;
    }
    if (ftype < 0 || ftype > 4) {
        return set_error("\"ftype\" must be 0, 1, 2, 3, or 4.");
    }

    double sigma = vsapi->mapGetFloat(in, "sigma", 0, &error);
    if (error) {
        sigma = 8.0;
    }
    double sigma2 = vsapi->mapGetFloat(in, "sigma2", 0, &error);
    if (error) {
        sigma2 = 8.0;
    }
    double pmin = vsapi->mapGetFloat(in, "pmin", 0, &error);
    if (error) {
        pmin = 0.0;
    }
    double pmax = vsapi->mapGetFloat(in, "pmax", 0, &error);
    if (error) {
        pmax = 500.0;
    }
    if (!std::isfinite(sigma) || !std::isfinite(sigma2) ||
        !std::isfinite(pmin) || !std::isfinite(pmax)) {
        return set_error("\"sigma\", \"sigma2\", \"pmin\" and \"pmax\" must be "
                         "finite.");
    }
    // A negative pmin/pmax makes the ftype=4 gain sqrt(negative) and poisons
    // the whole frame; a negative f0beta is pow(0, negative) in the ftype=0
    // gain. They are accepted by vszipcl but produce an all-NaN clip, so
    // refuse them at creation like the non-finite values above.
    if (pmin < 0.0 || pmax < 0.0) {
        return set_error("\"pmin\" and \"pmax\" must be non-negative.");
    }
    // ftype=2 multiplies every bin by sigma and ftype=3 uses it as the gain
    // inside [pmin, pmax]; a negative scalar sign-inverts those bins, the same
    // garbage frame the array forms already refuse.
    if (sigma < 0.0 || sigma2 < 0.0) {
        return set_error("\"sigma\" and \"sigma2\" must be non-negative.");
    }

    int sbsize = vsh::int64ToIntS(vsapi->mapGetInt(in, "sbsize", 0, &error));
    if (error) {
        sbsize = 16;
    }
    if (sbsize != 16) {
        return set_error("\"sbsize\" must be 16 (hipRTC-backend port).");
    }
    int sosize = vsh::int64ToIntS(vsapi->mapGetInt(in, "sosize", 0, &error));
    if (error) {
        sosize = 12;
    }
    if (sosize < 0 || sosize > 15) {
        return set_error("\"sosize\" must be 0..15.");
    }
    if (sosize > 8 && sbsize % (sbsize - sosize) != 0) {
        return set_error(
            "spatial overlap > 50% requires that \"sbsize\" - \"sosize\" is a "
            "divisor of \"sbsize\".");
    }
    int tbsize = vsh::int64ToIntS(vsapi->mapGetInt(in, "tbsize", 0, &error));
    if (error) {
        tbsize = 3;
    }
    if (tbsize < 1 || tbsize > 7) {
        return set_error(
            "\"tbsize\" must be odd, 1..7 (temporal radius 0..3).");
    }
    if (tbsize % 2 == 0) {
        return set_error(
            "\"tbsize\" must be odd (dfttest2 silently aliases even values to "
            "tbsize-1).");
    }
    int swin = vsh::int64ToIntS(vsapi->mapGetInt(in, "swin", 0, &error));
    if (error) {
        swin = 0;
    }
    int twin = vsh::int64ToIntS(vsapi->mapGetInt(in, "twin", 0, &error));
    if (error) {
        twin = 7;
    }
    if (swin < 0 || swin > 11 || twin < 0 || twin > 11) {
        return set_error("\"swin\" and \"twin\" must be 0..11.");
    }
    double sbeta = vsapi->mapGetFloat(in, "sbeta", 0, &error);
    if (error) {
        sbeta = 2.5;
    }
    double tbeta = vsapi->mapGetFloat(in, "tbeta", 0, &error);
    if (error) {
        tbeta = 2.5;
    }
    if (!std::isfinite(sbeta) || !std::isfinite(tbeta)) {
        return set_error("\"sbeta\" and \"tbeta\" must be finite.");
    }
    int zmean = vsh::int64ToIntS(vsapi->mapGetInt(in, "zmean", 0, &error));
    if (error) {
        zmean = 1;
    }
    double f0beta = vsapi->mapGetFloat(in, "f0beta", 0, &error);
    if (error) {
        f0beta = 1.0;
    }
    if (!std::isfinite(f0beta)) {
        return set_error("\"f0beta\" must be finite.");
    }
    if (f0beta < 0.0) {
        return set_error("\"f0beta\" must be non-negative.");
    }
    // x0 is 0 for every bin at or below sigma and GLSL leaves pow(0, 0)
    // undefined (NaN on NVIDIA, then spread over the frame), so beta 0 is the
    // same garbage frame as the negatives above.
    if (f0beta == 0.0) {
        return set_error(
            "\"f0beta\" must be greater than 0 (a beta of 0 leaves "
            "pow(0, 0) undefined for the bins below sigma).");
    }
    int ssystem = vsh::int64ToIntS(vsapi->mapGetInt(in, "ssystem", 0, &error));
    if (error) {
        ssystem = 0;
    }
    if (ssystem < 0 || ssystem > 1) {
        return set_error("\"ssystem\" must be 0 or 1.");
    }

    const double * slocation = nullptr;
    const double * ssx = nullptr;
    const double * ssy = nullptr;
    const double * sst = nullptr;
    int n_slocation = 0, n_ssx = 0, n_ssy = 0, n_sst = 0;
    if (vsapi->mapNumElements(in, "slocation") > 0) {
        slocation = vsapi->mapGetFloatArray(in, "slocation", &error);
        if (error) {
            return set_error("\"slocation\" must be an array of floats.");
        }
        n_slocation = vsapi->mapNumElements(in, "slocation");
    }
    if (vsapi->mapNumElements(in, "ssx") > 0) {
        ssx = vsapi->mapGetFloatArray(in, "ssx", &error);
        if (error) {
            return set_error("\"ssx\" must be an array of floats.");
        }
        n_ssx = vsapi->mapNumElements(in, "ssx");
    }
    if (vsapi->mapNumElements(in, "ssy") > 0) {
        ssy = vsapi->mapGetFloatArray(in, "ssy", &error);
        if (error) {
            return set_error("\"ssy\" must be an array of floats.");
        }
        n_ssy = vsapi->mapNumElements(in, "ssy");
    }
    if (vsapi->mapNumElements(in, "sst") > 0) {
        sst = vsapi->mapGetFloatArray(in, "sst", &error);
        if (error) {
            return set_error("\"sst\" must be an array of floats.");
        }
        n_sst = vsapi->mapNumElements(in, "sst");
    }
    const int array_counts[4] { n_slocation, n_ssx, n_ssy, n_sst };
    for (int cnt : array_counts) {
        if (cnt != 0 && (cnt % 2 != 0 || cnt < 2)) {
            return set_error(
                "number of elements in \"slocation\", \"ssx\", \"ssy\" and "
                "\"sst\" must be a non-zero multiple of 2.");
        }
    }
    const auto all_finite = [](const double * data, int count) {
        for (int i = 0; i < count; ++i) {
            if (!std::isfinite(data[i])) {
                return false;
            }
        }
        return true;
    };
    const auto sigmas_non_negative = [](const double * data, int count) {
        for (int i = 1; i < count; i += 2) {
            if (data[i] < 0.0) {
                return false;
            }
        }
        return true;
    };
    if ((slocation && !all_finite(slocation, n_slocation)) ||
        (ssx && !all_finite(ssx, n_ssx)) || (ssy && !all_finite(ssy, n_ssy)) ||
        (sst && !all_finite(sst, n_sst))) {
        return set_error("\"slocation\", \"ssx\", \"ssy\" and \"sst\" values "
                         "must be finite.");
    }
    if ((slocation && !sigmas_non_negative(slocation, n_slocation)) ||
        (ssx && !sigmas_non_negative(ssx, n_ssx)) ||
        (ssy && !sigmas_non_negative(ssy, n_ssy)) ||
        (sst && !sigmas_non_negative(sst, n_sst))) {
        return set_error(
            "\"slocation\", \"ssx\", \"ssy\" and \"sst\" sigma values must be "
            "non-negative.");
    }
    // initPacks sorts the locations; a duplicate makes eval divide by zero.
    const auto duplicate_locations = [](const double * data, int count) {
        std::vector<double> locs;
        locs.reserve(static_cast<size_t>(count / 2));
        for (int i = 0; i < count; i += 2) {
            locs.push_back(data[i]);
        }
        std::sort(locs.begin(), locs.end());
        return std::adjacent_find(locs.begin(), locs.end()) != locs.end();
    };
    if ((slocation && duplicate_locations(slocation, n_slocation)) ||
        (ssx && duplicate_locations(ssx, n_ssx)) ||
        (ssy && duplicate_locations(ssy, n_ssy)) ||
        (sst && duplicate_locations(sst, n_sst))) {
        return set_error("\"slocation\", \"ssx\", \"ssy\" and \"sst\" "
                         "locations must be distinct.");
    }

    d->radius = (tbsize - 1) / 2;
    d->block_step = sbsize - sosize;
    d->tw = 2 * d->radius + 1;
    d->zmean = zmean != 0;
    d->beta = static_cast<float>(f0beta);

    const int num_planes = fmt.numPlanes;
    const auto plane_mask = vsfeel_parse_planes(in, vsapi, num_planes);
    if (std::holds_alternative<std::string>(plane_mask)) {
        return set_error(std::get<std::string>(plane_mask));
    }
    for (int i = 0; i < 3; ++i) {
        d->process[i] = (std::get<uint32_t>(plane_mask) >> i) & 1u;
    }

    // FILTER_TYPE mapping (ftype 0 with f0beta variants)
    int filter_type = ftype;
    if (ftype == 0) {
        if (std::abs(f0beta - 1.0) < 0.00005) {
            filter_type = 0;
        } else if (std::abs(f0beta - 0.5) < 0.0005) {
            filter_type = 6;
        } else {
            filter_type = 5;
        }
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }

    d->stage = env_flag_or("VSFEEL_DFT_STAGE", vsfeel_stage_default(*d->gpu));

    // The stripe ring's budget, before the per-plane geometry that sizes the
    // ring from it, bounded by a sixteenth of the VRAM allowance and by one
    // buffer's range.
    {
        const VkDeviceSize vram = vsfeel_vram_limit(*d->gpu, core);
        const VkDeviceSize range = d->gpu->limits.maxStorageBufferRange;
        VkDeviceSize target = kSpatialRowBudget;
        if (vram > 0) {
            target = std::min(target, vram / 16);
        }
        if (const int forced = env_int("VSFEEL_DFTTEST_L2_TARGET", 0);
            forced > 0) {
            target = static_cast<VkDeviceSize>(forced);
        }
        d->spatial_target = std::min(target, range);
    }

    const int subW = fmt.subSamplingW;
    const int subH = fmt.subSamplingH;

    // Per-plane geometry
    const BlockPatch patch { d->block_step };
    for (int plane = 0; plane < num_planes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }
        auto & cfg = d->planes[plane];
        cfg.width = (plane == 0) ? d->vi->width : d->vi->width >> subW;
        cfg.height = (plane == 0) ? d->vi->height : d->vi->height >> subH;
        cfg.pw = calcPadSize(cfg.width, d->block_step);
        cfg.ph = calcPadSize(cfg.height, d->block_step);
        cfg.hn = calcPadNum(cfg.width, d->block_step);
        cfg.vn = calcPadNum(cfg.height, d->block_step);
        // A height just past a multiple of 16 is padded far enough that the
        // outermost block rows never reach the picture (1080 is one).
        const int pad_y = (cfg.ph - cfg.height) / 2;
        const int block_rows = std::min(
            cfg.vn, (pad_y + cfg.height + d->block_step - 1) / d->block_step);
        cfg.patches = group_count(cfg.hn, patch.x);
        cfg.row_first =
            pad_y < BS ? 0 : ((pad_y - BS) / d->block_step + 1) / patch.y;
        cfg.row_last = group_count(block_rows, patch.y);

        // single-fold reflect_pad requires pad <= dim-1
        const int ox = (cfg.pw - cfg.width) / 2;
        const int oy = (cfg.ph - cfg.height) / 2;
        if (ox > cfg.width - 1 || (cfg.pw - cfg.width - ox) > cfg.width - 1 ||
            oy > cfg.height - 1 ||
            (cfg.ph - cfg.height - oy) > cfg.height - 1) {
            return set_error(
                "a processed plane is too small for the padded block layout.");
        }

        const VkDeviceSize pad_elems =
            static_cast<VkDeviceSize>((cfg.pw + 3) / 4 * 4) * cfg.ph;
        const VkDeviceSize nblk = static_cast<VkDeviceSize>(cfg.hn) * cfg.vn;
        cfg.slice_bytes = pad_elems * d->elem_bytes;
        dft_plan_spatial(cfg, patch, d->spatial_target);
        if (dfttest_trace()) {
            const int stripes =
                (cfg.row_last - cfg.row_first + cfg.stripe_rows - 1) /
                cfg.stripe_rows;
            fprintf(stderr,
                    "[dfttest-plan] plane %d: target %.1f MiB, ring %d of %d "
                    "patch rows (%.1f MiB), %d stripes of %d rows\n",
                    plane,
                    static_cast<double>(d->spatial_target) / (1024 * 1024),
                    cfg.spatial_rows, cfg.row_last - cfg.row_first,
                    static_cast<double>(cfg.spatial_bytes) / (1024 * 1024),
                    stripes, cfg.stripe_rows);
        }

        // Every region below is addressed by an int32 push constant, so bound
        // each per-plane region in the units the shader actually uses.
        if (cfg.slice_bytes >= (1ll << 31) || nblk * 256 >= (1ll << 31)) {
            return set_error(
                "frame too large (a plane region exceeds the 2^31 addressing limit).");
        }
    }

    // Persistent ring of padded source slices. Consecutive frames share `tw - 1`
    // of their `tw` slices, so slots keyed by frame number leave one slice to
    // pad per frame. The spare slots absorb frames recorded out of order; one is
    // the least that helps. Dropped, with every frame padding its whole window,
    // when not even that fits the budget.
    if (d->radius > 0 && env_flag_or("VSFEEL_DFT_STAGECACHE", true)) {
        VkDeviceSize slot_bytes = 0;
        for (int plane = 0; plane < num_planes; ++plane) {
            if (d->process[plane]) {
                slot_bytes += d->planes[plane].slice_bytes;
            }
        }
        const auto affordable = [&](VkDeviceSize bytes, int slots) {
            return static_cast<int>(
                std::min<VkDeviceSize>(bytes / slot_bytes, slots));
        };
        const VkDeviceSize vram = vsfeel_vram_limit(*d->gpu, core);
        int slots = std::min(d->tw + 4, d->vi->numFrames);
        if (vram > 0) {
            slots = affordable(vram / 8, slots);
        }
        // Optional cache: it claims its bytes from the graph's shared capacity.
        d->src_claim = vsfeel_cache_claim(*d->gpu, core, slot_bytes * slots);
        slots = affordable(d->src_claim.granted, slots);
        const VkDeviceSize total = slot_bytes * slots;
        bool fits = slots >= std::max(2, std::min(d->tw + 1, d->vi->numFrames));
        vsfeel_cache_shrink(d->src_claim, fits ? total : 0);
        for (int plane = 0; plane < num_planes && fits; ++plane) {
            if (!d->process[plane]) {
                continue;
            }
            d->src_ring[plane].resize(slots);
            d->src_tag[plane].assign(slots, INT_MIN);
            for (auto & slot : d->src_ring[plane]) {
                if (auto e = gpu_make_buffer(
                        *d->gpu, core, d->planes[plane].slice_bytes, slot,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    !e.empty()) {
                    fits = false;
                    break;
                }
            }
        }
        d->src_ring_on = fits;
        if (fits) {
            d->src_slots = slots;
            d->src_ring_total = total;
            if (dfttest_trace()) {
                fprintf(stderr,
                        "[dfttest-plan] padded-source ring: %d slots, %.1f MiB "
                        "resident\n",
                        slots, static_cast<double>(total) / (1024 * 1024));
            }
        } else {
            for (auto & plane_ring : d->src_ring) {
                for (auto & slot : plane_ring) {
                    gpu_destroy_buffer(*d->gpu, slot);
                }
                plane_ring.clear();
            }
            d->src_claim = CacheClaim {};
        }
    }

    const auto window =
        getWindow(d->radius, d->block_step, swin, sbeta, twin, tbeta);
    if (!std::all_of(window.begin(), window.end(),
                     [](double v) { return std::isfinite(v); })) {
        return set_error(
            "sbeta/tbeta produce a non-finite window; use a smaller |beta|.");
    }

    // wscale = Shewchuk sum of the squared window
    std::vector<double> sq(window.size());
    for (size_t i = 0; i < sq.size(); ++i) {
        sq[i] = window[i] * window[i];
    }
    const double wscale = fsum(sq.data(), sq.size());

    // sigma array (per-bin) unless every sigma source is scalar
    const bool sigma_is_scalar = (slocation == nullptr && ssx == nullptr &&
                                  ssy == nullptr && sst == nullptr);
    std::vector<double> sigma_array;
    if (!sigma_is_scalar) {
        const Norm norm = (slocation != nullptr && ssystem == 1)
                              ? Norm::identity
                          : (tbsize == 1) ? Norm::sqrt
                                          : Norm::cbrt;

        // slocation is the one shared 3-D table: all three axes use the same
        // function, so the per-axis sources are just aliases of it.
        SigmaFunc fx, fy, ft;
        if (slocation != nullptr) {
            fx = SigmaFunc::initPacks(slocation, n_slocation, norm);
            fy = fx;
            ft = fx;
        } else {
            fx = (ssx != nullptr) ? SigmaFunc::initPacks(ssx, n_ssx, norm)
                                  : SigmaFunc::initConst(norm, sigma);
            fy = (ssy != nullptr) ? SigmaFunc::initPacks(ssy, n_ssy, norm)
                                  : SigmaFunc::initConst(norm, sigma);
            ft = (sst != nullptr) ? SigmaFunc::initPacks(sst, n_sst, norm)
                                  : SigmaFunc::initConst(norm, sigma);
        }

        sigma_array.resize(static_cast<size_t>(d->tw) * 16 * 9);
        size_t idx = 0;
        bool fail = false;
        if (ssystem == 0) {
            for (int t = 0; t < d->tw && !fail; ++t) {
                const auto st = getSigma(t, d->tw, ft);
                if (!st) {
                    fail = true;
                    break;
                }
                for (int y = 0; y < BS && !fail; ++y) {
                    const auto sy = getSigma(y, BS, fy);
                    if (!sy) {
                        fail = true;
                        break;
                    }
                    for (int x = 0; x < BS / 2 + 1; ++x) {
                        const auto sx = getSigma(x, BS, fx);
                        if (!sx) {
                            fail = true;
                            break;
                        }
                        sigma_array[idx] = *st * *sy * *sx;
                        idx += 1;
                    }
                }
            }
        } else {
            const double ndim = (d->radius > 0) ? 3.0 : 2.0;
            for (int t = 0; t < d->tw && !fail; ++t) {
                const double lt = getLocation(t, d->tw);
                for (int y = 0; y < BS && !fail; ++y) {
                    const double ly = getLocation(y, BS);
                    for (int x = 0; x < BS / 2 + 1; ++x) {
                        const double lx = getLocation(x, BS);
                        const double location =
                            std::sqrt((lt * lt + ly * ly + lx * lx) / ndim);
                        const auto v = ft.eval(location);
                        if (!v) {
                            fail = true;
                            break;
                        }
                        sigma_array[idx] = *v;
                        idx += 1;
                    }
                }
            }
        }
        if (fail) {
            return set_error(
                "slocation/ssx/ssy/sst must cover the full [0, 1] frequency range.");
        }
    }

    // scale sigma/sigma2/pmin/pmax by the window scale factor (ftype < 2)
    if (ftype < 2) {
        if (sigma_is_scalar) {
            sigma *= wscale;
        } else {
            for (double & s : sigma_array) {
                s *= wscale;
            }
        }
        sigma2 *= wscale;
    }
    pmin *= wscale;
    pmax *= wscale;
    d->sigma_scalar = static_cast<float>(sigma);
    d->sigma2 = static_cast<float>(sigma2);
    d->pmin = static_cast<float>(pmin);
    d->pmax = static_cast<float>(pmax);

    // window_freq (only when zmean)
    std::vector<double> window_freq;
    if (zmean) {
        std::vector<double> scaled(window.size());
        for (size_t i = 0; i < scaled.size(); ++i) {
            scaled[i] = window[i] * 255.0;
        }
        window_freq = rdftTables(d->radius, scaled);
    }

    for (int plane = 0; plane < num_planes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }
        if (auto e = dft_grid_error(d->planes[plane], plane, patch,
                                    d->gpu->limits)) {
            return set_error(*e);
        }
        // The per-frame scratch is created with gpu_make_buffer, which checks
        // this same limit; doing it here turns a per-frame failure into one
        // creation error naming the plane.
        const auto & cfg = d->planes[plane];
        const auto range =
            static_cast<VkDeviceSize>(d->gpu->limits.maxStorageBufferRange);
        if (cfg.slice_bytes > range) {
            return set_error(
                "plane " + std::to_string(plane) + "'s padded slice (" +
                std::to_string(cfg.slice_bytes) +
                " bytes) exceeds this device's maxStorageBufferRange (" +
                std::to_string(range) + " bytes); reduce the frame size");
        }
        if (cfg.spatial_bytes > range) {
            return set_error(
                "plane " + std::to_string(plane) + "'s block ring (" +
                std::to_string(cfg.spatial_bytes) +
                " bytes) exceeds this device's maxStorageBufferRange (" +
                std::to_string(range) + " bytes); reduce the frame size");
        }
    }

    // ------------------------------------------------------------------
    // Push-descriptor layout and pipeline layout
    // ------------------------------------------------------------------
    // One descriptor set per dispatch through the push descriptor set: each
    // recording rebinds its own view of the planes, so nothing is allocated
    // from a pool.
    {
        // 0 the tables, 1 the padded slices (pad writes one, fused reads tw), 2
        // the block ring, 3 the output plane, 4 pad's source plane, 5/6 the
        // tables again as vec2 and vec4. Binding 1 is sized for tbsize 7: the
        // one shared layout has to fit every radius variant.
        const uint32_t counts[7] { 1, 7, 1, 1, 1, 1, 1 };
        const auto result = gpu_push_set_layout(*d->gpu, counts, 7);
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result = gpu_pipeline_layout(*d->gpu, d->set_layout,
                                                sizeof(DftPushConstants));
        if (std::holds_alternative<std::string>(result)) {
            return set_error(std::get<std::string>(result));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    // ------------------------------------------------------------------
    // Constant buffer: window, window_freq, sigma array, at the offsets the
    // shader fixes per radius. The index that differs between lanes comes last,
    // so a group's lanes load adjacent entries.
    // ------------------------------------------------------------------
    std::vector<float> table;
    {
        const size_t tw = d->tw;
        const size_t freq_base = tw * 256, sigma_base = freq_base + tw * 288;
        table.resize(sigma_base + tw * 144);
        for (size_t i = 0; i < window.size(); ++i) {
            // [t][lane][j] -> [t][j / 4][lane][j % 4]
            const size_t t = i / 256, lane = i % 256 / 16, j = i % 16;
            table[t * 256 + j / 4 * 64 + lane * 4 + j % 4] =
                static_cast<float>(window[i]);
        }
        const auto bin_slot = [](size_t i) { // [t][y][x] -> [t][x][y]
            return i / 144 * 144 + i % 9 * 16 + i % 144 / 9;
        };
        for (size_t i = 0; i < window_freq.size(); ++i) {
            table[freq_base + 2 * bin_slot(i / 2) + i % 2] =
                static_cast<float>(window_freq[i]);
        }
        for (size_t i = 0; i < sigma_array.size(); ++i) {
            table[sigma_base + bin_slot(i)] =
                static_cast<float>(sigma_array[i]);
        }
    }

    // ------------------------------------------------------------------
    // Pipelines
    // ------------------------------------------------------------------
    {
        // As uploaded: equal slices are loaded once.
        const float * const slices = table.data();
        bool one_window = true;
        for (int t = 1; t < d->tw; ++t) {
            one_window &= std::equal(slices, slices + 256, slices + t * 256);
        }

        // `bits` alone cannot select the module: f16 is 16 bits too.
        const int io = d->bits == 32 ? 2 : d->half ? 1 : 0;
        const std::pair<int, VkPipeline *> pipelines[3] {
            { 0, &d->pad_pipeline },
            { 1, &d->col2im_pipeline },
            { 2 + d->radius, &d->fused_pipeline }
        };
        for (const auto & [row, pipeline] : pipelines) {
            const Kernel & k = kKernels[row];
            const auto result = create_pipeline(
                *d->gpu, d->pipeline_layout, k.io[io].code, k.io[io].size,
                k.workgroup, d->block_step, filter_type, d->zmean,
                !sigma_array.empty(), one_window, k.no_subgroups);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            *pipeline = std::get<VkPipeline>(result);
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

    // In VRAM: the fused kernel reads these tables more often than pixels.
    if (auto e = vsfeel_upload_table(*d->gpu, core, d->pool, table.data(),
                                     table.size() * sizeof(float), d->wt);
        !e.empty()) {
        return set_error("window buffer: " + e);
    }

    // GPU-timing probe: only when the queue family can timestamp at all, since
    // vkCmdWriteTimestamp2 there is invalid usage and a driver taking one can
    // hang the engine.
    d->gpu_trace_frame = env_int("VSFEEL_DFTTEST_GPUTRACE", 100);
    d->gpu_trace = vsfeel_debug_probe("VSFEEL_DFTTEST_GPUTRACE") &&
                   vsfeel_probe_timestamps(*d->gpu, "DFTTest");
    if (d->gpu_trace) {
        VkQueryPoolCreateInfo qp_info {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 4
        };
        if (d->gpu->vk->vkCreateQueryPool(d->gpu->device, &qp_info, nullptr,
                                          &d->probe.query) != VK_SUCCESS) {
            d->probe.query = VK_NULL_HANDLE;
            d->gpu_trace = false;
        }
    }
    if (d->gpu_trace) {
        auto e =
            gpu_make_buffer(*d->gpu, core, 4 * sizeof(uint64_t), d->probe.buf,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            0, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!e.empty() || d->probe.buf.mapped == nullptr) {
            d->gpu_trace = false;
        } else {
            d->probe.map = static_cast<uint64_t *>(d->probe.buf.mapped);
        }
    }

    if (vsfeel_debug_flag("VSFEEL_DFTTEST_VRAM")) {
        VkDeviceSize blocks = 0;
        VkDeviceSize slice = 0;
        for (int plane = 0; plane < num_planes; ++plane) {
            if (d->process[plane]) {
                blocks = std::max(blocks, d->planes[plane].spatial_bytes);
                slice = std::max(slice, d->planes[plane].slice_bytes);
            }
        }
        const VkDeviceSize padded =
            d->src_ring_on ? d->src_ring_total : slice * d->tw;
        fprintf(stderr,
                "[dfttest] %.1f MiB shared by every frame (%d planes, tw=%d): "
                "%.1f MiB padded slices + %.1f MiB block ring\n",
                (padded + blocks) / (1024.0 * 1024.0), num_planes, d->tw,
                padded / (1024.0 * 1024.0), blocks / (1024.0 * 1024.0));
    }

    DftData * data = d.release();

    VSFilterDependency deps[1] = {
        { data->node, data->radius > 0 ? rpGeneral : rpStrictSpatial }
    };

    // ffGPUOutput: the frames this filter returns live in VRAM and carry their
    // own producer pairs, so the core never downloads them for a consumer that
    // does not need host pixels.
    VSNode * result = vsapi->createVideoFilterEx2(
        "DFTTest", data->vi, DftGetFrame, DftFree, fmParallel, ffGPUOutput,
        deps, 1, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        vsfeel_trace_error("DFTTest", -1, "filter creation failed",
                           data->gpu.get());
        DftFree(data, core, vsapi);
        vsapi->mapSetError(out, "DFTTest: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_dfttest(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    // Under the R80 GPU API both the input and the output are GPU resident: the
    // core inserts the upload for a CPU clip and a GPUDownload for a CPU
    // consumer, so the filter itself never moves a frame.
    vspapi->registerFunction("DFTTest",
                             "clip:vnode:gpu;"
                             "ftype:int:opt;"
                             "sigma:float:opt;"
                             "sigma2:float:opt;"
                             "pmin:float:opt;"
                             "pmax:float:opt;"
                             "sbsize:int:opt;"
                             "sosize:int:opt;"
                             "tbsize:int:opt;"
                             "swin:int:opt;"
                             "twin:int:opt;"
                             "sbeta:float:opt;"
                             "tbeta:float:opt;"
                             "zmean:int:opt;"
                             "f0beta:float:opt;"
                             "ssystem:int:opt;"
                             "slocation:float[]:opt;"
                             "ssx:float[]:opt;"
                             "ssy:float[]:opt;"
                             "sst:float[]:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", DftCreate, nullptr, plugin);
}
