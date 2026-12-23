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
    int hn {}; // block grid columns
    int vn {}; // block grid rows
    int num_blocks {};
    int stripe_rows {};            // block rows fused/col2im process per pass
    int spatial_rows {};           // block rows the spatial buffer allocates
    int spatial_row_mask {};       // ring slot mask (power of two - 1)
    VkDeviceSize padded_bytes {};  // tw * pw * ph * bytes
    VkDeviceSize spatial_bytes {}; // spatial_rows * hn * 256 floats
};

// Block rows whose windows overlap a stripe's last output row, i.e. how far back
// col2im reaches into blocks the previous stripe produced. col2im's floor((y -
// 16 + step) / step) at y = row*step reaches row - ceil((16-step)/step); the
// integer ceiling is (BS - 1) / step for every legal block_step.
static int dft_lookback(int block_step) {
    return (BS - 1) / block_step;
}

// The spatial handoff between fused and col2im is the filter's largest traffic:
// a full-frame block buffer is num_blocks*256*4 bytes (136 MB at 1080p) written
// and read once per frame, far past the 96 MB Infinity Cache, so it lands in
// VRAM. Processing the frame in stripes of block rows and keeping the handoff
// inside a ring of kSpatialRowBudget bytes keeps the write and the read in L2
// (+18.5% shipped at 1080p, see notes/DFTTEST.md). The default is the measured
// 7900 XTX decision; VSFEEL_DFTTEST_L2_TARGET overrides it per device (a
// smaller L2 wants a smaller ring, which costs stripes).
constexpr VkDeviceSize kSpatialRowBudget = 64 * 1024 * 1024;

static void dft_plan_spatial(DftPlaneConfig & cfg, int block_step,
                             VkDeviceSize target) {
    const int lookback = dft_lookback(block_step);
    const VkDeviceSize bytes_per_row =
        static_cast<VkDeviceSize>(cfg.hn) * 256 * sizeof(float);
    const VkDeviceSize budget_rows =
        std::max<VkDeviceSize>(1, target / bytes_per_row);
    // Largest power of two that fits the budget and the frame; the ring mask
    // must cover the lookback plus at least one stripe row.
    int ring = 1;
    const int cap = static_cast<int>(
        std::min<VkDeviceSize>(budget_rows, static_cast<VkDeviceSize>(cfg.vn)));
    while (ring * 2 <= cap) {
        ring *= 2;
    }
    // Must hold the lookback rows plus at least one stripe row; a ring wider
    // than the frame makes the whole frame one stripe.
    while (ring < lookback + 1) {
        ring *= 2;
    }
    // A ring larger than the frame is wasted: with a fixed mask only vn rows are
    // ever touched when the whole frame is one stripe.
    cfg.spatial_row_mask = ring - 1;
    cfg.spatial_rows = std::min(ring, cfg.vn);
    cfg.stripe_rows = std::max(1, ring - lookback);
    cfg.spatial_bytes = static_cast<VkDeviceSize>(cfg.spatial_rows) * cfg.hn *
                        256 * sizeof(float);
}

// A 2D dispatch cannot fold an over-wide grid into Y, so reject it at creation
// instead of dispatching a clamped grid that leaves the tail unwritten.
static std::optional<std::string>
dft_grid_error(const DftPlaneConfig & cfg, int plane, int block_step,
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

    const int64_t plane_gx = (static_cast<int64_t>(cfg.pw) + 31) / 32;
    const int64_t plane_gy = (static_cast<int64_t>(cfg.ph) + 7) / 8;
    if (auto e = over(plane_gx, plane_gy, "pad pass")) {
        return e;
    }

    const int64_t stripe_blocks =
        static_cast<int64_t>(std::min(cfg.stripe_rows, cfg.vn)) * cfg.hn;
    if (auto e = over((stripe_blocks + 7) / 8, 1, "fused pass")) {
        return e;
    }

    const int y_first = (cfg.ph - cfg.height) / 2;
    const int y_last = y_first + cfg.height - 1;
    for (int row_base = 0; row_base < cfg.vn; row_base += cfg.stripe_rows) {
        const int row_end = std::min(row_base + cfg.stripe_rows, cfg.vn);
        const int y_begin = std::max(y_first, row_base * block_step);
        // Same bound the recording uses: the last stripe owns every remaining
        // row because col2im clamps its window to vn-1.
        const int y_end = (row_end == cfg.vn)
                              ? y_last
                              : std::min(y_last, row_end * block_step - 1);
        if (y_end < y_begin) {
            continue;
        }
        const int64_t col_gy =
            (static_cast<int64_t>(y_end - y_begin) + 1 + 7) / 8;
        if (auto e = over(plane_gx, col_gy, "col2im pass")) {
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
    int32_t wf_base;
    int32_t sigma_base;
    int32_t radius;
    int32_t block_step;
    int32_t width;
    int32_t height;
    int32_t wf2_base;      // vec2 element offset of window_freq[]
    int32_t win4_base;     // vec4 element offset of the transposed window[]
    int32_t src_stride[7]; // per temporal slice
    int32_t dst_stride;
    int32_t pad_slice; // pw * ph, padded plane samples per slice
    int32_t spatial_row_mask;
    int32_t block_base;
    int32_t block_end;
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
    // Bytes the stripe ring's block rows may occupy (VSFEEL_DFTTEST_L2_TARGET);
    // the default is the measured L2-sized budget.
    VkDeviceSize spatial_target { kSpatialRowBudget };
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
    int32_t wf_base {};    // float offset of window_freq (-1 if !zmean)
    int32_t sigma_base {}; // float offset of sigma array (-1 if scalar)
    int32_t wf2_base {};   // the same table as vec2 elements
    int32_t win4_base {};  // transposed window (vec4 elements) for im2col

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
    // Persistent staged-source ring: the temporal window overlaps the previous
    // frame's by tw-1 slices, so one device-local slot per slice (and one spare)
    // keyed by frame number replaces tw copies per frame with one. Correctness
    // rests on the leading whole-queue barrier plus the tags only being
    // published after a successful submit, as in WNNM's source ring.
    std::mutex stage_lock;
    std::array<std::vector<GpuBuffer>, 3> src_ring {}; // [plane][slot]
    std::array<std::vector<int>, 3>
        src_tag {}; // [plane][slot] -> frame, or INT_MIN
    std::array<VkDeviceSize, 3> src_slot_bytes {};
    int src_slots {};
    bool src_ring_on {};
    // Capacity the staged-source ring was planned against, released with the
    // instance.
    CacheClaim src_claim {};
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

// The fused kernel's shared memory is one tile per 16 invocations, exchanged
// across subgroupBarrier() -- a barrier whose scope is one subgroup -- so every
// aligned 16-lane tile has to live inside a single subgroup. That holds when the
// subgroup size in use is a multiple of 16, and only then; 32 is what the target
// GPU is tuned for. col2im does not use subgroups but is given the same required
// size, so the count the device limits, subgroups per workgroup, is read off the
// largest of the two launches.
constexpr GpuWorkgroup kFusedWorkgroup {
    .x = 8 * 16, // SUB_BLOCKS * 16
    .shared_bytes = (8 * 288 + 8) * 4
}; // trans[SUB_BLOCKS*TR_SUB] + s_gf
constexpr GpuWorkgroup kPlaneWorkgroup { .x = 32, .y = 8 };

// The fused kernel's variant is baked in as specialization constants so the
// dead filter branches (and their divisions) vanish, matching the reference's
// compile-time `#if FILTER_TYPE` selection. The env overrides exist so a probe
// run can force a subgroup size (or deliberately request an invalid one and
// watch the driver reject it).
// `no_subgroups` marks a kernel that uses no subgroup operation (pad and
// col2im): it then leaves the driver's subgroup width alone instead of being
// pinned to wave32 for the fused kernel's sake.
static std::variant<VkPipeline, std::string>
create_pipeline(const GPUDevice & gpu, VkPipelineLayout layout,
                const uint32_t * code, size_t code_size, GpuWorkgroup workgroup,
                int32_t block_step, int32_t filter_type = -1,
                int32_t zmean = -1, bool no_subgroups = false) {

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
        } else if (gpu.has_subgroup_size(32, kFusedWorkgroup.invocations())) {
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

    // Build the spec-constant map from an explicit (id, value) list so the
    // offset always matches the slot the value is stored in. BLOCK_STEP goes to
    // col2im only: that kernel divides by it four times per output pixel, while
    // pad and fused use it once per invocation and compiled better with the
    // runtime value (block_step 4 lost 3.7% when all three were specialized).
    VkSpecializationMapEntry spec_entries[3] {};
    int32_t spec_values[3] {};
    uint32_t n_spec = 0;
    if (block_step > 0) {
        spec_entries[n_spec] = { .constantID = 3,
                                 .offset = static_cast<uint32_t>(
                                     n_spec * sizeof(int32_t)),
                                 .size = sizeof(int32_t) };
        spec_values[n_spec] = block_step;
        ++n_spec;
    }
    if (filter_type >= 0) {
        spec_entries[n_spec] = { .constantID = 1,
                                 .offset = static_cast<uint32_t>(
                                     n_spec * sizeof(int32_t)),
                                 .size = sizeof(int32_t) };
        spec_values[n_spec] = filter_type;
        ++n_spec;
    }
    if (zmean >= 0) {
        spec_entries[n_spec] = { .constantID = 2,
                                 .offset = static_cast<uint32_t>(
                                     n_spec * sizeof(int32_t)),
                                 .size = sizeof(int32_t) };
        spec_values[n_spec] = zmean;
        ++n_spec;
    }

    return gpu_create_pipeline(
        gpu, code, code_size, layout, n_spec ? spec_entries : nullptr,
        n_spec ? spec_values : nullptr, n_spec, n_spec * sizeof(int32_t),
        "dfttest", subgroup_size, workgroup);
}

static bool dfttest_trace() {
    static const bool v = vsfeel_debug_trace("VSFEEL_DFTTEST_TRACE");
    return v;
}


static DftPushConstants base_pc(const DftData & d) {
    DftPushConstants pc {};
    pc.wf_base = d.wf_base;
    pc.wf2_base = d.wf2_base;
    pc.win4_base = d.win4_base;
    pc.sigma_base = d.sigma_base;
    pc.radius = d.radius;
    pc.block_step = d.block_step;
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
    // The staged-source ring is written by earlier submissions and read here, so
    // this frame's copies and dispatches start behind everything already queued.
    // Holding the lock from here to the submit is what makes record order the
    // submission order the ring needs; without it a later frame can enqueue its
    // copy before the frame whose slot it overwrites.
    std::unique_lock<std::mutex> stage_guard(d->stage_lock, std::defer_lock);
    if (d->src_ring_on) {
        stage_guard.lock();
        // Under pressure the copy cache gives way: hand every slot to this
        // recording (ownership transfers, and the pool destroys it once the
        // submission completes) and let the per-frame staging path take over.
        // The ring only holds copies, so the output does not change.
        if (vsfeel_cache_poll(d->src_claim, *d->gpu, core) <
            d->src_ring_total) {
            for (auto & plane_ring : d->src_ring) {
                for (auto & slot : plane_ring) {
                    if (slot.handle) {
                        d->gpu->api->gpuExecUsesBuffer(ctx, slot.handle);
                        slot = {};
                    }
                }
                plane_ring.clear();
            }
            for (auto & tags : d->src_tag) {
                tags.clear();
            }
            d->src_ring_on = false;
            d->src_slots = 0;
            d->src_ring_total = 0;
            vsfeel_cache_resize(d->src_claim, 0);
            if (dfttest_trace()) {
                fprintf(stderr, "[dfttest-plan] staged-source ring retired "
                                "under memory pressure\n");
            }
        }
    }
    if (d->src_ring_on) {
        gpu_queue_barrier(*d->gpu, cmd);
    }
    // Slots this frame filled, published to the tags only after a good submit.
    struct RingCopy {
        int plane, slot, frame;
    };
    std::array<RingCopy, 24> ring_copies {};
    int ring_copy_count = 0;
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

    // Per-frame scratch, shared by every processed plane: the padded source
    // window and the block-buffer ring between fused and col2im. The planes run
    // one after another inside this one recording, so the same bytes serve each
    // in turn and only the largest plane's footprint is in flight. Both are
    // handed to the context, which recycles them once the submission completes
    // (the pool's size buckets make this cheap).
    VkDeviceSize padded_bytes = 0;
    VkDeviceSize spatial_bytes = 0;
    for (int plane = 0; plane < numPlanes; ++plane) {
        if (d->process[plane]) {
            padded_bytes =
                std::max(padded_bytes, d->planes[plane].padded_bytes);
            spatial_bytes =
                std::max(spatial_bytes, d->planes[plane].spatial_bytes);
        }
    }
    GpuBuffer padded {}, spatial {};
    if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, padded_bytes, padded);
        !e.empty()) {
        return fail("padded buffer: " + e);
    }
    if (auto e = gpu_frame_buffer(*d->gpu, core, ctx, spatial_bytes, spatial);
        !e.empty()) {
        return fail("spatial buffer: " + e);
    }

    bool first_plane = true;
    for (int plane = 0; plane < numPlanes; ++plane) {
        if (!d->process[plane]) {
            continue;
        }
        const auto & cfg = d->planes[plane];

        // This plane's pad overwrites the padded window and its fused its block
        // ring, both of which the previous plane's col2im may still be reading.
        if (!first_plane) {
            gpu_barrier(*d->gpu, cmd);
        }
        first_plane = false;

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

        // pad and col2im both walk the padded plane; creation rejected any
        // grid this device cannot dispatch.
        const uint32_t plane_gx =
            static_cast<uint32_t>((static_cast<uint64_t>(cfg.pw) + 31u) / 32u);
        const uint32_t plane_gy =
            static_cast<uint32_t>((static_cast<uint64_t>(cfg.ph) + 7u) / 8u);

        // fused + col2im, stripe by stripe over block rows: the spatial block
        // buffer is a ring of cfg.spatial_rows rows, so the fused write and the
        // col2im read of each stripe stay in L2 instead of streaming a
        // full-frame block buffer through VRAM.
        // One source plane buffer per temporal slice, all read by fused: the
        // descriptor array binding. Each slice keeps its own row stride.
        std::array<VkBuffer, 7> src_buffers {};
        std::array<GpuBuffer, 7> staged {};
        DftPushConstants pc_base = base_pc(*d);
        pc_base.pad_slice = cfg.pw * cfg.ph;
        bool any_staged = false;
        for (int t = 0; t < tw; ++t) {
            const int frame =
                std::clamp(n - d->radius + t, 0, d->vi->numFrames - 1);
            const int src_stride = static_cast<int>(
                vsapi->getStride(src[t], plane) / d->elem_bytes);
            if (!dft_offsets_fit(cfg, src_stride)) {
                return fail("plane " + std::to_string(plane) +
                            " source pitch " + std::to_string(src_stride) +
                            " overflows the kernel's 32-bit addressing");
            }
            pc_base.src_stride[t] = src_stride;

            if (d->src_ring_on) {
                const int slot = frame % d->src_slots;
                bool queued = false;
                for (int u = 0; u < ring_copy_count; ++u) {
                    if (ring_copies[u].plane == plane &&
                        ring_copies[u].frame == frame) {
                        queued = true; // a clamped duplicate already copied it
                        break;
                    }
                }
                if (d->src_tag[plane][slot] == frame || queued) {
                    src_buffers[t] = d->src_ring[plane][slot].buffer;
                    continue;
                }
                VSVulkanPlaneInfo sp {};
                if (d->gpu->api->getGPUPlane(src[t], plane, &sp)) {
                    return fail("source plane " + std::to_string(plane) +
                                " is not GPU resident");
                }
                if (sp.bufferSize == d->src_slot_bytes[plane] &&
                    ring_copy_count < static_cast<int>(ring_copies.size())) {
                    VkBufferCopy2 region {};
                    region.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
                    region.size = d->src_slot_bytes[plane];
                    VkCopyBufferInfo2 info {};
                    info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2;
                    info.srcBuffer = sp.buffer;
                    info.dstBuffer = d->src_ring[plane][slot].buffer;
                    info.regionCount = 1;
                    info.pRegions = &region;
                    d->gpu->vk->vkCmdCopyBuffer2(cmd, &info);
                    ring_copies[ring_copy_count++] = { plane, slot, frame };
                    src_buffers[t] = d->src_ring[plane][slot].buffer;
                    any_staged = true;
                    continue;
                }
                // A producer whose plane does not match the probed layout still
                // has to work: fall back to a private copy for this slice.
                VSVulkanPlaneInfo sp2 = sp;
                if (auto e = vsfeel_plane_range_error(sp2, *d->gpu,
                                                      "the source plane");
                    !e.empty()) {
                    return fail(e);
                }
                GpuBuffer staged_slice {};
                if (auto e = gpu_stage_plane(*d->gpu, core, ctx, cmd, sp2,
                                             staged_slice);
                    !e.empty()) {
                    return fail("staged source: " + e);
                }
                src_buffers[t] = staged_slice.buffer;
                any_staged = true;
                continue;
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
            src_buffers[t] = sp.buffer;
            // The pad pass is the only reader of these planes; a private copy
            // (see gpu_stage_plane) is what makes it fast here.
            if (d->stage) {
                if (auto e =
                        gpu_stage_plane(*d->gpu, core, ctx, cmd, sp, staged[t]);
                    !e.empty()) {
                    return fail("staged source: " + e);
                }
                src_buffers[t] = staged[t].buffer;
                any_staged = true;
            }
        }
        if (any_staged) {
            gpu_stage_barrier(*d->gpu, cmd);
        }
        const int pad_y = (cfg.ph - cfg.height) / 2;
        const int y_first = pad_y;
        const int y_last = pad_y + cfg.height - 1;

        // pad: one dispatch writes every temporal slice of the padded plane,
        // reading the tw source frame planes through the descriptor array.
        vsfeel_trace_mark("pad");
        {
            DftPushConstants pc = pc_base;
            pc.width = cfg.width;
            pc.height = cfg.height;
            pc.dst_stride = dst_stride;
            const VkBuffer buffers[4] { d->wt.buffer, padded.buffer,
                                        spatial.buffer, dst_plane.buffer };
            d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                          d->pad_pipeline);
            gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 4);
            gpu_push_buffer_array(*d->gpu, cmd, d->pipeline_layout, 4,
                                  src_buffers.data(),
                                  static_cast<uint32_t>(tw));
            const VkBuffer tables[2] { d->wt.buffer, d->wt.buffer };
            gpu_push_buffers_at(*d->gpu, cmd, d->pipeline_layout, 5, tables, 2);
            gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                               sizeof(pc));
            d->gpu->vk->vkCmdDispatch(cmd, plane_gx, plane_gy, 1);
        }
        gpu_barrier(*d->gpu, cmd);
        if (gputrace && plane == probe_plane) {
            d->gpu->vk->vkCmdWriteTimestamp2(
                cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->probe.query, 1);
        }

        for (int row_base = 0; row_base < cfg.vn; row_base += cfg.stripe_rows) {
            const int row_end = std::min(row_base + cfg.stripe_rows, cfg.vn);

            // fused: im2col + spatial/temporal DFT + filter + inverse, writing
            // the center temporal slice of the stripe's blocks into the ring.
            vsfeel_trace_mark("fused");
            {
                DftPushConstants pc = pc_base;
                pc.width = cfg.width;
                pc.height = cfg.height;
                pc.dst_stride = dst_stride;
                pc.spatial_row_mask = cfg.spatial_row_mask;
                pc.block_base = row_base * cfg.hn;
                pc.block_end = row_end * cfg.hn;
                const uint32_t fused_gx = static_cast<uint32_t>(
                    (static_cast<uint64_t>(pc.block_end - pc.block_base) + 7u) /
                    8u);
                // 0 wt, 1 padded, 2 spatial; 3 (dst) and 4 (the source
                // array) are col2im's and pad's and stay unbound here
                const VkBuffer buffers[3] { d->wt.buffer, padded.buffer,
                                            spatial.buffer };
                d->gpu->vk->vkCmdBindPipeline(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->fused_pipeline);
                gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, 3);
                const VkBuffer tables[2] { d->wt.buffer, d->wt.buffer };
                gpu_push_buffers_at(*d->gpu, cmd, d->pipeline_layout, 5, tables,
                                    2);
                gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                                   sizeof(pc));
                d->gpu->vk->vkCmdDispatch(cmd, fused_gx, 1, 1);
            }
            gpu_barrier(*d->gpu, cmd);
            if (gputrace && plane == probe_plane && row_base == 0) {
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
                const int y_begin = std::max(y_first, row_base * d->block_step);
                const int y_end =
                    (row_end == cfg.vn)
                        ? y_last
                        : std::min(y_last, row_end * d->block_step - 1);
                if (y_end >= y_begin) {
                    DftPushConstants pc = pc_base;
                    pc.width = cfg.width;
                    pc.height = cfg.height;
                    pc.dst_stride = dst_stride;
                    pc.spatial_row_mask = cfg.spatial_row_mask;
                    pc.y_begin = y_begin;
                    pc.y_end = y_end;
                    const uint32_t col_gy = static_cast<uint32_t>(
                        (static_cast<uint64_t>(y_end - y_begin) + 1u + 7u) /
                        8u);
                    const VkBuffer buffers[4] { d->wt.buffer, padded.buffer,
                                                spatial.buffer,
                                                dst_plane.buffer };
                    d->gpu->vk->vkCmdBindPipeline(
                        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                        d->col2im_pipeline);
                    gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers,
                                     4);
                    gpu_push_constants(*d->gpu, cmd, d->pipeline_layout, &pc,
                                       sizeof(pc));
                    d->gpu->vk->vkCmdDispatch(cmd, plane_gx, col_gy, 1);
                }
            }
            if (gputrace && plane == probe_plane && row_base == 0) {
                d->gpu->vk->vkCmdWriteTimestamp2(
                    cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d->probe.query,
                    3);
            }
            // The next stripe's fused overwrites the ring slots this col2im
            // read; the last stripe has no next writer (the next plane's
            // barrier covers the shared buffers).
            if (row_end < cfg.vn) {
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
    // Publish the slots only now: a failed submit must not claim bytes nobody
    // wrote, and from here the queue owns their contents.
    for (int i = 0; i < ring_copy_count; ++i) {
        const RingCopy & c = ring_copies[i];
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

    // device_id and num_streams are registered but never read: the core owns
    // the one device and sizes in-flight depth itself (exec pool ring).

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

    // The stripe ring's budget, in bytes, before the per-plane geometry that
    // sizes the ring from it. Nothing in Vulkan reports a cache size, so the
    // tuned 64 MiB plan is bounded by the part's published last-level cache
    // (vsfeel_gpu_llc_bytes), by the VRAM allowance (a sixteenth of it, as
    // NLMeans sizes its ring) and by one buffer's range, since the ring is a
    // single buffer. The stripe ladder measured on the 96 MiB part (64/32/24/16/8
    // MiB -> 2068/1832/1484/1481/1412 fps at 1080p) puts a floor under the first
    // bound: below 32 MiB the stripe count dominates, whatever the cache does,
    // so a small cache or an unknown part gets 32 MiB rather than a ring that
    // fits it.
    {
        const VkDeviceSize tuned = kSpatialRowBudget;
        const VkDeviceSize floor = 32 * 1024 * 1024;
        const VkDeviceSize llc =
            vsfeel_gpu_llc_bytes(d->gpu->vendor_id, d->gpu->device_id);
        const VkDeviceSize vram = vsfeel_vram_limit(*d->gpu, core);
        const VkDeviceSize range = d->gpu->limits.maxStorageBufferRange;
        const VkDeviceSize vram_cap = vram > 0 ? vram / 16 : 0;
        VkDeviceSize target = vsfeel_llc_budget(*d->gpu, tuned, floor);
        if (vram_cap > 0) {
            target = std::min(target, vram_cap);
        }
        target = std::min(target, range);
        if (const int forced = env_int("VSFEEL_DFTTEST_L2_TARGET", 0);
            forced > 0) {
            target = std::min<VkDeviceSize>(static_cast<VkDeviceSize>(forced),
                                            range);
        }
        d->spatial_target = target;
        if (dfttest_trace()) {
            const double mib = 1024.0 * 1024.0;
            fprintf(
                stderr,
                "[dfttest-plan] stripe budget %.1f MiB (tuned %.1f, llc %.1f, "
                "vram/16 %.1f, max buffer %.1f; VSFEEL_DFTTEST_L2_TARGET "
                "overrides)\n",
                static_cast<double>(target) / mib,
                static_cast<double>(tuned) / mib,
                static_cast<double>(llc) / mib,
                static_cast<double>(vram_cap) / mib,
                static_cast<double>(range) / mib);
        }
    }

    const int subW = fmt.subSamplingW;
    const int subH = fmt.subSamplingH;

    // Per-plane geometry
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
        cfg.num_blocks = cfg.hn * cfg.vn;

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
            static_cast<VkDeviceSize>(cfg.pw) * cfg.ph;
        const VkDeviceSize nblk = cfg.num_blocks;
        cfg.padded_bytes =
            static_cast<VkDeviceSize>(d->tw) * pad_elems * d->elem_bytes;
        dft_plan_spatial(cfg, d->block_step, d->spatial_target);
        if (dfttest_trace()) {
            const int stripes =
                (cfg.vn + cfg.stripe_rows - 1) / cfg.stripe_rows;
            fprintf(stderr,
                    "[dfttest-plan] plane %d: target %.1f MiB, ring %d of %d "
                    "block rows (%.1f MiB), %d stripes of %d rows\n",
                    plane,
                    static_cast<double>(d->spatial_target) / (1024 * 1024),
                    cfg.spatial_rows, cfg.vn,
                    static_cast<double>(cfg.spatial_bytes) / (1024 * 1024),
                    stripes, cfg.stripe_rows);
        }

        // Every region below is addressed by an int32 push constant, so bound
        // each per-plane region in the units the shader actually uses.
        if (d->tw * pad_elems >= (1ll << 31) ||
            cfg.padded_bytes >= (1ll << 31) || nblk * 256 >= (1ll << 31)) {
            return set_error(
                "frame too large (a plane region exceeds the 2^31 addressing limit).");
        }
    }

    // Persistent staged-source ring. Every frame copies all `tw` temporal
    // slices, and consecutive frames share `tw - 1` of them, so one slot per
    // slice plus a spare, keyed by frame number, replaces the copies with one
    // per frame. Off where per-frame staging is off, and dropped (the per-frame
    // path is the fallback) when the probe fails or it does not fit the budget.
    if (d->stage && d->radius > 0 &&
        env_flag_or("VSFEEL_DFT_STAGECACHE", true)) {
        int plane_stride[3] {};
        const auto probed =
            vsfeel_probe_strides(vsapi, core, d->vi->format, d->vi->width,
                                 d->elem_bytes, plane_stride);
        const int slots = std::min(d->tw + 1, d->vi->numFrames);
        VkDeviceSize total = 0;
        bool fits = probed.empty() && slots > 1;
        for (int plane = 0; plane < num_planes && fits; ++plane) {
            if (!d->process[plane]) {
                continue;
            }
            const auto & cfg = d->planes[plane];
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(plane_stride[plane]) * cfg.height *
                d->elem_bytes;
            if (bytes == 0 || bytes > d->gpu->limits.maxStorageBufferRange) {
                fits = false;
                break;
            }
            d->src_slot_bytes[plane] = bytes;
            total += bytes * slots;
        }
        const VkDeviceSize vram = vsfeel_vram_limit(*d->gpu, core);
        // Optional cache: it claims its bytes from the graph's shared capacity,
        // and a grant short of the ring stages per frame instead.
        d->src_claim =
            fits ? vsfeel_cache_claim(*d->gpu, core, total) : CacheClaim {};
        if (fits && (vram == 0 || total <= vram / 8) &&
            d->src_claim.granted == total) {
            for (int plane = 0; plane < num_planes && fits; ++plane) {
                if (!d->process[plane]) {
                    continue;
                }
                d->src_ring[plane].resize(slots);
                for (auto & slot : d->src_ring[plane]) {
                    if (auto e = gpu_make_buffer(
                            *d->gpu, core, d->src_slot_bytes[plane], slot,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT);
                        !e.empty()) {
                        fits = false;
                        break;
                    }
                }
                d->src_tag[plane].assign(slots, INT_MIN);
            }
            d->src_slots = fits ? slots : 0;
            d->src_ring_on = fits;
            if (!fits) {
                for (auto & plane_ring : d->src_ring) {
                    for (auto & slot : plane_ring) {
                        gpu_destroy_buffer(*d->gpu, slot);
                    }
                    plane_ring.clear();
                }
            } else if (dfttest_trace()) {
                fprintf(stderr,
                        "[dfttest-plan] staged-source ring: %d slots, %.1f MiB "
                        "resident\n",
                        slots, static_cast<double>(total) / (1024 * 1024));
            }
            d->src_ring_total = fits ? total : 0;
        }
        if (!d->src_ring_on) {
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
        if (auto e = dft_grid_error(d->planes[plane], plane, d->block_step,
                                    d->gpu->limits)) {
            return set_error(*e);
        }
        // The per-frame scratch is created with gpu_make_buffer, which checks
        // this same limit; doing it here turns a per-frame failure into one
        // creation error naming the plane.
        const auto & cfg = d->planes[plane];
        const auto range =
            static_cast<VkDeviceSize>(d->gpu->limits.maxStorageBufferRange);
        if (cfg.padded_bytes > range) {
            return set_error(
                "plane " + std::to_string(plane) + "'s padded window (" +
                std::to_string(cfg.padded_bytes) +
                " bytes) exceeds this device's maxStorageBufferRange (" +
                std::to_string(range) + " bytes); lower tbsize");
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
    // recording rebinds its own view of the planes (binding 3 is a different
    // source frame per pad dispatch), so nothing is allocated from a pool.
    {
        // 0 wt, 1 padded, 2 spatial, 3 dst, 4 the tw temporal source planes as
        // one descriptor array (only pad reads it, only with a constant index).
        // 5/6 alias wt as vec2/vec4 views for the table loads. Binding 4 is
        // sized for the widest temporal window any compiled variant declares
        // (tbsize 7), not this instance's: the one shared layout must also fit
        // the other radius variants' SPIR-V array length.
        const uint32_t counts[7] { 1, 1, 1, 1, 7, 1, 1 };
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
    // Constant buffer: window + window_freq + sigma array
    // ------------------------------------------------------------------
    {
        const size_t n_window = static_cast<size_t>(d->tw) * 256;
        const size_t n_freq =
            zmean ? static_cast<size_t>(d->tw) * 16 * 9 * 2 : 0;
        const size_t n_sigma =
            sigma_array.empty() ? 0 : static_cast<size_t>(d->tw) * 16 * 9;
        // The transposed copy the fused kernel loads with vec4 (four j at a
        // time). Every region above is a multiple of four floats, so it starts
        // vec4-aligned.
        const size_t n_window_t = n_window;

        VkDeviceSize wt_bytes = static_cast<VkDeviceSize>(
            (n_window + n_freq + n_sigma + n_window_t) * sizeof(float));
        wt_bytes = std::max<VkDeviceSize>(wt_bytes, 16);
        d->wf_base = zmean ? static_cast<int32_t>(n_window) : -1;
        d->sigma_base =
            !sigma_array.empty() ? static_cast<int32_t>(n_window + n_freq) : -1;
        d->wf2_base = zmean ? static_cast<int32_t>(n_window / 2) : 0;
        d->win4_base = static_cast<int32_t>((n_window + n_freq + n_sigma) / 4);

        // Host visible and coherent, so a plain memcpy lands and no flush is
        // needed; the table is tiny and read through L2 every frame.
        auto e = gpu_make_buffer(*d->gpu, core, wt_bytes, d->wt,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!e.empty()) {
            return set_error("window buffer: " + e);
        }
        if (d->wt.mapped == nullptr) {
            return set_error("window buffer is not host visible");
        }
        auto * map = static_cast<float *>(d->wt.mapped);
        for (size_t i = 0; i < n_window; ++i) {
            map[i] = static_cast<float>(window[i]);
        }
        if (zmean) {
            for (size_t i = 0; i < n_freq; ++i) {
                map[n_window + i] = static_cast<float>(window_freq[i]);
            }
        }
        if (!sigma_array.empty()) {
            for (size_t i = 0; i < n_sigma; ++i) {
                map[n_window + n_freq + i] = static_cast<float>(sigma_array[i]);
            }
        }
        float * window_t = map + (n_window + n_freq + n_sigma);
        for (size_t t = 0; t < static_cast<size_t>(d->tw); ++t) {
            for (size_t j = 0; j < 16; ++j) {
                for (size_t lane = 0; lane < 16; ++lane) {
                    // [t][j][lane] -> [t][lane][j]; the window is symmetric in
                    // (s1, s2) so this is the same value im2col multiplies by
                    window_t[t * 256 + lane * 16 + j] =
                        static_cast<float>(window[t * 256 + j * 16 + lane]);
                }
            }
        }
        // The first submission reads these host stores through the BAR.
        store_fence();
    }

    // ------------------------------------------------------------------
    // Pipelines
    // ------------------------------------------------------------------
    {
        const uint32_t * pad_code[4] {};
        size_t pad_size[4] {};
        const uint32_t * col2im_code = nullptr;
        size_t col2im_size = 0;
        const uint32_t * col2im_cbs_code = nullptr;
        size_t col2im_cbs_size = 0;
        const uint32_t * fused_code[4] {};
        size_t fused_size[4] {};
        // Selects the half blobs, which `bits` alone cannot: f16 is 16 bits too.
        switch (d->half ? 0 : d->bits) {
        case 16:
            pad_code[0] = dfttest_u16_pad_r0_spv;
            pad_size[0] = dfttest_u16_pad_r0_spv_size;
            pad_code[1] = dfttest_u16_pad_r1_spv;
            pad_size[1] = dfttest_u16_pad_r1_spv_size;
            pad_code[2] = dfttest_u16_pad_r2_spv;
            pad_size[2] = dfttest_u16_pad_r2_spv_size;
            pad_code[3] = dfttest_u16_pad_r3_spv;
            pad_size[3] = dfttest_u16_pad_r3_spv_size;
            col2im_code = dfttest_u16_col2im_spv;
            col2im_size = dfttest_u16_col2im_spv_size;
            col2im_cbs_code = dfttest_u16_col2im_cbs_spv;
            col2im_cbs_size = dfttest_u16_col2im_cbs_spv_size;
            fused_code[0] = dfttest_u16_fused_r0_spv;
            fused_size[0] = dfttest_u16_fused_r0_spv_size;
            fused_code[1] = dfttest_u16_fused_r1_spv;
            fused_size[1] = dfttest_u16_fused_r1_spv_size;
            fused_code[2] = dfttest_u16_fused_r2_spv;
            fused_size[2] = dfttest_u16_fused_r2_spv_size;
            fused_code[3] = dfttest_u16_fused_r3_spv;
            fused_size[3] = dfttest_u16_fused_r3_spv_size;
            break;
        case 32:
            pad_code[0] = dfttest_f32_pad_r0_spv;
            pad_size[0] = dfttest_f32_pad_r0_spv_size;
            pad_code[1] = dfttest_f32_pad_r1_spv;
            pad_size[1] = dfttest_f32_pad_r1_spv_size;
            pad_code[2] = dfttest_f32_pad_r2_spv;
            pad_size[2] = dfttest_f32_pad_r2_spv_size;
            pad_code[3] = dfttest_f32_pad_r3_spv;
            pad_size[3] = dfttest_f32_pad_r3_spv_size;
            col2im_code = dfttest_f32_col2im_spv;
            col2im_size = dfttest_f32_col2im_spv_size;
            col2im_cbs_code = dfttest_f32_col2im_cbs_spv;
            col2im_cbs_size = dfttest_f32_col2im_cbs_spv_size;
            fused_code[0] = dfttest_f32_fused_r0_spv;
            fused_size[0] = dfttest_f32_fused_r0_spv_size;
            fused_code[1] = dfttest_f32_fused_r1_spv;
            fused_size[1] = dfttest_f32_fused_r1_spv_size;
            fused_code[2] = dfttest_f32_fused_r2_spv;
            fused_size[2] = dfttest_f32_fused_r2_spv_size;
            fused_code[3] = dfttest_f32_fused_r3_spv;
            fused_size[3] = dfttest_f32_fused_r3_spv_size;
            break;
        case 0: // half: stFloat + 16 bits
            pad_code[0] = dfttest_f16_pad_r0_spv;
            pad_size[0] = dfttest_f16_pad_r0_spv_size;
            pad_code[1] = dfttest_f16_pad_r1_spv;
            pad_size[1] = dfttest_f16_pad_r1_spv_size;
            pad_code[2] = dfttest_f16_pad_r2_spv;
            pad_size[2] = dfttest_f16_pad_r2_spv_size;
            pad_code[3] = dfttest_f16_pad_r3_spv;
            pad_size[3] = dfttest_f16_pad_r3_spv_size;
            col2im_code = dfttest_f16_col2im_spv;
            col2im_size = dfttest_f16_col2im_spv_size;
            col2im_cbs_code = dfttest_f16_col2im_cbs_spv;
            col2im_cbs_size = dfttest_f16_col2im_cbs_spv_size;
            fused_code[0] = dfttest_f16_fused_r0_spv;
            fused_size[0] = dfttest_f16_fused_r0_spv_size;
            fused_code[1] = dfttest_f16_fused_r1_spv;
            fused_size[1] = dfttest_f16_fused_r1_spv_size;
            fused_code[2] = dfttest_f16_fused_r2_spv;
            fused_size[2] = dfttest_f16_fused_r2_spv_size;
            fused_code[3] = dfttest_f16_fused_r3_spv;
            fused_size[3] = dfttest_f16_fused_r3_spv_size;
            break;
        default:
            return set_error("unsupported io type");
        }

        // Only this instance's temporal radius is ever dispatched, so one pad
        // and one fused pipeline are created from that radius's blobs; the
        // other variants would only cost creation time and make an unused
        // variant able to reject a valid instance.
        const int radius = d->radius;
        {
            const auto result = create_pipeline(
                *d->gpu, d->pipeline_layout, pad_code[radius], pad_size[radius],
                kPlaneWorkgroup, -1, -1, -1, /*no_subgroups=*/true);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            d->pad_pipeline = std::get<VkPipeline>(result);
        }
        {
            const auto result =
                create_pipeline(*d->gpu, d->pipeline_layout, fused_code[radius],
                                fused_size[radius], kFusedWorkgroup, -1,
                                filter_type, d->zmean ? 1 : 0);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            d->fused_pipeline = std::get<VkPipeline>(result);
        }
        {
            // The constant-step col2im is 6-13% faster at block_step 8..16 and
            // 3.5% slower at 4, where the ring traffic dominates instead, so it
            // is selected rather than always used (the default sosize=12 is 4).
            const bool const_step = d->block_step >= 8;
            const uint32_t * col2_code = col2im_code;
            size_t col2_size = col2im_size;
            if (const_step) {
                col2_code = col2im_cbs_code;
                col2_size = col2im_cbs_size;
            }
            const auto result = create_pipeline(
                *d->gpu, d->pipeline_layout, col2_code, col2_size,
                kPlaneWorkgroup, const_step ? d->block_step : -1, -1, -1,
                /*no_subgroups=*/true);
            if (std::holds_alternative<std::string>(result)) {
                return set_error(std::get<std::string>(result));
            }
            d->col2im_pipeline = std::get<VkPipeline>(result);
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
        VkDeviceSize per_frame = 0;
        for (int plane = 0; plane < num_planes; ++plane) {
            if (d->process[plane]) {
                per_frame =
                    std::max(per_frame, d->planes[plane].padded_bytes +
                                            d->planes[plane].spatial_bytes);
            }
        }
        fprintf(stderr,
                "[dfttest] %.1f MiB per in-flight frame "
                "(%d planes, tw=%d, %u bytes): padded plane + block ring "
                "shared across planes\n",
                per_frame / (1024.0 * 1024.0), num_planes, d->tw,
                static_cast<unsigned>(per_frame));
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
                             "planes:int[]:opt;"
                             "device_id:int:opt;"
                             "num_streams:int:opt;",
                             "clip:vnode:gpu;", DftCreate, nullptr, plugin);
}
