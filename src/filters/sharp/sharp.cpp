#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#if defined(__SSE__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "vsfeel.h"
#include "fused.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------
//
// vsrgtools.fine_sharp, contrasharpening and contrasharpening_dehalo, each in one
// dispatch per plane. sharp.comp has the steps, the host scales their constants. For whole numbers it
// also tabulates the two steps that depend on a difference only, with the rounding
// of the reference.

constexpr uint32_t kLanes = 128;
constexpr int kTileY = 16;
constexpr uint32_t kBindings = 5;

struct SharpSpec {
    int32_t width {}, height {}, stride {};
    float peak {}, half {};
    VkBool32 chroma {};
    VkBool32 contra {}, given {}, overshoot {};
    int32_t mode {};
    VkBool32 median_first {}, curve {}, equal {};
    int32_t merge {};
    float share {}, equalize {};
    float curve_scale { 1.0f }, curve_power { 1.0f };
    float low_damp {}, high_damp {};
    VkBool32 expression {};
    float gain {}; // of ContraDehalo
};

// What fine_sharp's arguments come to.
struct FineArgs {
    bool median_first {};
    double strength {}, equalize {}, overshoot {};
    float curve_scale { 1.0f }, curve_power { 1.0f };
    float low_damp {}, high_damp {};
};

struct SharpPass {
    VkPipeline pipeline {}; // none: nothing to do
    uint32_t grid_x {}, grid_y {};
};

struct SharpData {
    const char * name {};
    bool dehalo {}; // ContraDehalo
    // The clip to sharpen, its source unless it is FineSharp's, and for ContraSharp a
    // sharpened clip.
    std::array<VSNode *, 3> nodes {};
    const VSVideoInfo * vi {};
    std::shared_ptr<GPUDevice> gpu;
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    GpuPipelines pipelines;
    std::array<SharpPass, 3> planes {};
    std::array<bool, 3> process {};     // the others are copied
    std::array<GpuBuffer, 2> tables {}; // for limited and for full range
    VSGPUExecPool * pool {};

    ~SharpData() {
        if (!gpu) {
            return;
        }
        // The pool drains every submission it made before it returns, so what
        // follows is safe to destroy afterwards.
        if (pool) {
            gpu->api->freeGPUExecPool(pool);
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
        for (GpuBuffer & table : tables) {
            gpu_destroy_buffer(*gpu, table);
        }
    }
};

// ---------------------------------------------------------------------------
// Frame processing
// ---------------------------------------------------------------------------

static const VSFrame * VS_CC SharpGetFrame(int n, int activationReason,
                                           void * instanceData,
                                           [[maybe_unused]] void ** frameData,
                                           VSFrameContext * frameCtx,
                                           VSCore * core, const VSAPI * vsapi) {

    const SharpData * d = static_cast<const SharpData *>(instanceData);

    if (activationReason == arInitial) {
        for (VSNode * node : d->nodes) {
            if (node) {
                vsapi->requestFrameFilter(n, node, frameCtx);
            }
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const auto & fmt = d->vi->format;
    std::array<const VSFrame *, 3> in {};
    VSFrame * dst = nullptr;
    VSGPUExecContext * ctx = nullptr;
    const auto free_inputs = [&]() {
        for (const VSFrame * frame : in) {
            vsapi->freeFrame(frame);
        }
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (!d->nodes[i]) {
            continue;
        }
        in[i] = vsfeel_get_frame(vsapi, n, d->nodes[i], frameCtx, d->name,
                                 "a source frame could not be fetched",
                                 d->gpu.get());
        if (!in[i]) {
            free_inputs();
            return nullptr;
        }
    }
    const VSFrame * src = in[0];

    vsfeel_trace_frame_begin();
    vsfeel_trace_mark("acquire");

    char errbuf[512] {};
    auto fail = [&](const std::string & message) -> const VSFrame * {
        if (ctx) {
            d->gpu->api->gpuExecAbandon(ctx);
        }
        vsfeel_trace_error(d->name, n, message, d->gpu.get());
        vsapi->setFilterError((d->name + ": "s + message).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        free_inputs();
        return nullptr;
    };

    int error = 0;
    const int64_t range =
        vsapi->mapGetInt(vsapi->getFramePropertiesRO(src), "_Range", 0, &error);
    const bool full = error ? fmt.colorFamily == cfRGB : range != 0;
    const VkBuffer table = d->tables[full ? 1 : 0].buffer;

    constexpr std::array indices { 0, 1, 2 };
    std::array<const VSFrame *, 3> copied {};
    bool any_copied = false;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        copied[p] = d->process[p] ? nullptr : src;
        any_copied |= !d->process[p];
    }
    dst = any_copied
              ? vsapi->newVideoFrame2(&fmt, d->vi->width, d->vi->height,
                                      copied.data(), indices.data(), src, core)
              : d->gpu->api->newGPUVideoFrame(&fmt, d->vi->width, d->vi->height,
                                              src, core);
    if (!dst) {
        return fail("failed to allocate the output frame");
    }
    ctx = d->gpu->api->gpuExecAcquire(d->pool, errbuf, sizeof(errbuf));
    if (!ctx) {
        return fail("could not acquire a recording context: "s + errbuf);
    }

    vsfeel_trace_mark("record");
    VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const SharpPass & pass = d->planes[p];
        if (!pass.pipeline) {
            continue;
        }
        std::array<VkBuffer, 4> planes {}; // the inputs, then the output
        for (size_t i = 0; i < planes.size(); ++i) {
            const VSFrame * frame = i < in.size() ? in[i] : dst;
            VSVulkanPlaneInfo info {};
            if (frame && d->gpu->api->getGPUPlane(frame, p, &info)) {
                return fail("a frame is not GPU resident");
            }
            // A pass does not touch what it has no use for, but every binding
            // needs a buffer.
            planes[i] = frame ? info.buffer : planes[0];
        }
        const VkBuffer buffers[kBindings] { planes[0], planes[3], planes[1],
                                            planes[2],
                                            table ? table : planes[0] };
        gpu_push_buffers(*d->gpu, cmd, d->pipeline_layout, buffers, kBindings);
        d->gpu->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pass.pipeline);
        d->gpu->vk->vkCmdDispatch(cmd, pass.grid_x, pass.grid_y, 1);
        d->gpu->api->gpuExecWritesPlane(ctx, dst, p);
    }
    for (const VSFrame * frame : in) {
        if (frame) {
            d->gpu->api->gpuExecReadsFrame(ctx, frame);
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

    free_inputs();
    return dst;
}

// ---------------------------------------------------------------------------
// The reference's arithmetic
// ---------------------------------------------------------------------------

// The cubic spline through (0, 0), (0.5, 0.1), (1, 0.6), (2, 0.9), (2.5, 1),
// (3, 1.09), (3.5, 1.15), (4, 1.19), (8, 1.249) and (255, 1.5) that fine_sharp gets
// from scipy: fine_sharp's `cstr` for a strength.
static double default_equalize(double strength) {
    struct Piece {
        double from, cube, square, slope, value;
    };
    constexpr std::array<Piece, 7> pieces { {
        { 0.0, -1.1361428248839205, 2.50421423732588, -0.7680714124419601,
          0.0 },
        { 1.0, 0.37228564976784084, -0.9042142373258805, 0.8319285875580397,
          0.6 },
        { 2.0, -0.18671367279449047, 0.2126427119776425, 0.14035706220980132,
          0.9 },
        { 2.5, 0.002997516061883143, -0.06742779721409325, 0.212964519591576,
          1.0 },
        { 3.0, 0.01472360854695598, -0.06293152312126882, 0.14778485942389508,
          1.09 },
        { 3.5, 0.018108049750297228, -0.04084611030083493, 0.09589604271284323,
          1.15 },
        { 4.0, 5.344831105155235e-05, -0.013684035675389008,
          0.06863096972473123, 1.19 },
    } };
    size_t i = 0;
    while (i + 1 < pieces.size() && strength >= pieces[i + 1].from) {
        ++i;
    }
    const Piece & p = pieces[i];
    const double t = strength - p.from;
    return ((p.cube * t + p.square) * t + p.slope) * t + p.value;
}

// x to a power above 0, as akarin.Expr computes it: (1 + fraction) * scale, which
// LLVM multiplies out later. An altered version of log_ps and exp_ps from
// sse_mathfun, for one number and with fused operations:
//
//   Copyright (C) 2007 Julien Pommier
//
//   This software is provided 'as-is', without any express or implied warranty.
//   In no event will the authors be held liable for any damages arising from the
//   use of this software. Permission is granted to anyone to use this software
//   for any purpose, including commercial applications, and to alter it and
//   redistribute it freely, subject to the following restrictions:
//   1. The origin of this software must not be misrepresented; you must not claim
//      that you wrote the original software. If you use this software in a
//      product, an acknowledgment in the product documentation would be
//      appreciated but is not required.
//   2. Altered source versions must be plainly marked as such, and must not be
//      misrepresented as being the original software.
//   3. This notice may not be removed or altered from any source distribution.
struct SplitPower {
    float fraction, scale;
};
static SplitPower split_power(float x, float power) {
    const uint32_t bits =
        std::bit_cast<uint32_t>(std::max(x, std::numeric_limits<float>::min()));
    float exponent = static_cast<float>(static_cast<int>(bits >> 23) - 127);
    const float mantissa =
        std::bit_cast<float>((bits & 0x007fffffu) | 0x3f000000u);
    float t = mantissa - 1.0f;
    if (mantissa < 0.70710678118654752f) {
        t += mantissa;
    } else {
        exponent += 1.0f;
    }
    float y = 7.0376836292E-2f;
    for (const float c :
         { -1.1514610310E-1f, 1.1676998740E-1f, -1.2420140846E-1f,
           1.4249322787E-1f, -1.6668057665E-1f, 2.0000714765E-1f,
           -2.4999993993E-1f, 3.3333331174E-1f }) {
        y = fused(y, t, c);
    }
    const float square = t * t;
    y = fused(square * t, y, t);
    y = fused(exponent, -2.12194440e-4f, y);
    y = fused(-0.5f, square, y);
    y = fused(0.693359375f, exponent, y);

    y = std::clamp(y * power, -88.3762626647949f, 88.3762626647949f);
    const float whole = std::floor(fused(y, 1.44269504088896341f, 0.5f));
    y = fused(whole, -0.693359375f, y);
    y = fused(whole, 2.12194440e-4f, y);
    float z = 1.9875691500E-4f;
    for (const float c : { 1.3981999507E-3f, 8.3334519073E-3f, 4.1665795894E-2f,
                           1.6666665459E-1f, 5.0000001201E-1f }) {
        z = fused(z, y, c);
    }
    return { fused(z, y * y, y),
             std::bit_cast<float>((static_cast<int>(whole) + 127) << 23) };
}

// The same for a whole power, in LLVM's order.
static float whole_power(float x, int power) {
    return power == 1
               ? x
               : whole_power(x, power / 2) * whole_power(x, power - power / 2);
}

// What fine_sharp adds to a sample that is `difference` above its blur, a whole
// number from 0 on: ((d / lstr) ^ (1 / pstr)) * d / (d + hdmp) * d^2 / (d^2 + ldmp) *
// strength, with d in codes of 8 bits. vs-jetpack leaves it to akarin.Expr. These are
// its steps in the order that LLVM gives them.
static float curve_at(float difference, float scale, float strength,
                      const FineArgs & args) {
    const float d = difference * scale;
    if (d == 0.0f) {
        return 0.0f;
    }
    // A whole power becomes a product, and a fraction without damping cancels out.
    const float power = args.curve_power;
    const bool whole = power == std::floor(power) && power <= 32.0f;
    const bool low = args.low_damp != 0.0f, high = args.high_damp != 0.0f;
    const float square = low ? d * d : 1.0f;
    float above = high ? strength * scale : strength;
    if (power == 1.0f) {
        above *= args.curve_scale;
        above = (high ? difference * above : above) * d * square;
    } else if (whole) {
        above = (high ? difference : 1.0f) * (square * above) *
                whole_power(d * args.curve_scale, static_cast<int>(power));
    } else {
        const auto [fraction, part] = split_power(d * args.curve_scale, power);
        above = (high ? difference * above : above) * square * part;
        above = low || high ? fused(fraction, above, above)
                            : above * (fraction + 1.0f);
    }
    if (!low && !high) {
        return above;
    }
    const float below = (low ? square + args.low_damp : 1.0f) *
                        (high ? d + args.high_damp : 1.0f);
#if defined(__SSE__) || defined(_M_X64)
    // It divides with the CPU's estimate of 1 / below and one step of Newton, so
    // its last bit depends on the CPU. This follows it there.
    const float estimate = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(below)));
    const float quotient = above * estimate;
    return fused(-estimate, fused(quotient, below, -above), quotient);
#else
    return above / below;
#endif
}

// The strength on the scale of the samples: vstools.scale_delta of a value for 8 bits.
static double scaled_strength(double strength, int bits, bool is_float,
                              bool full) {
    if (is_float) {
        return strength / (full ? 255.0 : 219.0);
    }
    const double peak = (1 << bits) - 1;
    const double scale = full ? peak / 255.0 : 1 << (bits - 8);
    return std::clamp(std::nearbyint(strength * scale), 0.0, peak);
}

// What sharp.comp reads: the curve for every difference, then what the next step
// makes of every difference that the curve made, from -peak on.
static std::vector<float> fine_table(const FineArgs & args, int bits,
                                     bool is_float, bool full) {
    const float strength = static_cast<float>(
        scaled_strength(args.strength, bits, is_float, full));
    if (is_float) {
        return { strength };
    }
    const int peak = (1 << bits) - 1;
    const float scale = 256.0f / static_cast<float>(peak + 1);
    const float half = static_cast<float>(1 << (bits - 1));
    const float equalize = static_cast<float>(args.equalize);
    std::vector<float> table;
    table.reserve(static_cast<size_t>(peak) * 3 + 2);
    for (int i = 0; i <= peak; ++i) {
        table.push_back(curve_at(static_cast<float>(i), scale, strength, args));
    }
    for (int i = -peak; i <= peak; ++i) {
        const float v = fused(static_cast<float>(i), equalize, half);
        table.push_back(
            std::nearbyint(std::clamp(v, 0.0f, static_cast<float>(peak))));
    }
    return table;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

static void VS_CC SharpFree(void * instanceData, [[maybe_unused]] VSCore * core,
                            const VSAPI * vsapi) {
    SharpData * d = static_cast<SharpData *>(instanceData);
    for (VSNode * node : d->nodes) {
        vsapi->freeNode(node);
    }
    delete d;
}

// Everything after the arguments. `fine` for FineSharp's steps, `modes` for each plane
// of ContraSharp. Returns an error.
static std::string sharp_build(SharpData & d, SharpSpec common,
                               const FineArgs * fine,
                               const std::array<int, 3> & modes, VSCore * core,
                               const VSAPI * vsapi) {
    const auto & fmt = d.vi->format;
    const int bits = fmt.bitsPerSample;
    const bool is_float = fmt.sampleType == stFloat;
    const int halo = d.dehalo ? 6 : fine ? 4 : 2; // as in sharp.comp
    for (int p = 0; p < fmt.numPlanes; ++p) {
        const int w = d.vi->width >> (p > 0 ? fmt.subSamplingW : 0);
        const int h = d.vi->height >> (p > 0 ? fmt.subSamplingH : 0);
        if (d.process[p] && std::min(w, h) < (d.dehalo ? 6 : 4)) {
            return d.dehalo ? "a plane has to be at least 6x6."
                            : "a plane has to be at least 4x4.";
        }
    }

    {
        const auto result = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(result)) {
            return std::get<std::string>(result);
        }
        d.gpu = std::get<std::shared_ptr<GPUDevice>>(result);
    }
    int strides[3] {};
    if (auto e = vsfeel_probe_strides(vsapi, core, fmt, d.vi->width,
                                      fmt.bytesPerSample, strides);
        !e.empty()) {
        return e;
    }
    {
        const auto result = gpu_push_set_layout(*d.gpu, kBindings);
        if (std::holds_alternative<std::string>(result)) {
            return std::get<std::string>(result);
        }
        d.set_layout = std::get<VkDescriptorSetLayout>(result);
    }
    {
        const auto result = gpu_pipeline_layout(*d.gpu, d.set_layout, 0);
        if (std::holds_alternative<std::string>(result)) {
            return std::get<std::string>(result);
        }
        d.pipeline_layout = std::get<VkPipelineLayout>(result);
    }

    common.peak = is_float ? 1.0f : static_cast<float>((1 << bits) - 1);
    common.half = is_float ? 0.0f : static_cast<float>(1 << (bits - 1));
    if (fine) {
        common.median_first = fine->median_first;
        common.curve = fine->strength != 0.0;
        common.equal = fine->equalize != 0.0;
        common.equalize = static_cast<float>(fine->equalize);
        common.curve_scale = fine->curve_scale;
        common.curve_power = fine->curve_power;
        common.low_damp = fine->low_damp;
        common.high_damp = fine->high_damp;
        // The core's Merge: 15 bits of weight, but all of it at 1.
        common.share = static_cast<float>(fine->overshoot);
        const float weight = std::floor(common.share * 32768.0f + 0.5f);
        common.merge = common.share == 1.0f
                           ? 1 << 15
                           : std::min(static_cast<int>(weight), (1 << 15) - 1);
        common.overshoot = is_float ? common.share > 0.0f : common.merge > 0;
    }

    std::array<VkSpecializationMapEntry, sizeof(SharpSpec) / 4> entries {};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = { i, 4 * i, 4 };
    }
    const int io = is_float ? (bits == 16 ? 2 : 3) : bits > 8;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        if (!d.process[p]) {
            continue;
        }
        const bool chroma = p > 0 && fmt.colorFamily == cfYUV;
        SharpSpec spec = common;
        spec.width = d.vi->width >> (chroma ? fmt.subSamplingW : 0);
        spec.height = d.vi->height >> (chroma ? fmt.subSamplingH : 0);
        spec.stride = strides[p];
        spec.chroma = is_float && chroma;
        spec.mode = modes[p];
        if (auto e = vsfeel_plane_range_error(
                strides[p], spec.height, fmt.bytesPerSample, *d.gpu, "a plane");
            !e.empty()) {
            return e;
        }
        SharpPass & pass = d.planes[p];
        const int tile_x = static_cast<int>(kLanes) - 2 * halo;
        pass.grid_x = static_cast<uint32_t>((spec.width + tile_x - 1) / tile_x);
        pass.grid_y =
            static_cast<uint32_t>((spec.height + kTileY - 1) / kTileY);
        const auto & most = d.gpu->limits.maxComputeWorkGroupCount;
        if (pass.grid_x > most[0] || pass.grid_y > most[1]) {
            return "needs a " + std::to_string(pass.grid_x) + "x" +
                   std::to_string(pass.grid_y) +
                   " workgroup grid, more than this device can dispatch (" +
                   std::to_string(most[0]) + "x" + std::to_string(most[1]) +
                   "); reduce the frame size.";
        }

        // Plain assignments, as tools/shader_limits.py resolves a module from
        // the symbols assigned to the variable the creation helper is passed.
        const auto add = [&](const uint32_t * code, size_t size,
                             const GpuWorkgroup & workgroup) {
            d.pipelines.add(pass.pipeline, code, size, d.pipeline_layout,
                            entries.data(), &spec,
                            static_cast<uint32_t>(entries.size()), sizeof(spec),
                            "sharp", 0, workgroup);
        };
        if (fine) {
            const uint32_t * fine_code = sharp_fine_u8_spv;
            size_t fine_size = sharp_fine_u8_spv_size;
            if (io == 1) {
                fine_code = sharp_fine_u16_spv;
                fine_size = sharp_fine_u16_spv_size;
            } else if (io == 2) {
                fine_code = sharp_fine_f16_spv;
                fine_size = sharp_fine_f16_spv_size;
            } else if (io == 3) {
                fine_code = sharp_fine_f32_spv;
                fine_size = sharp_fine_f32_spv_size;
            }
            const GpuWorkgroup fine_group { .x = kLanes,
                                            .shared_bytes = 12304 };
            add(fine_code, fine_size, fine_group);
        } else if (d.dehalo) {
            const uint32_t * dehalo_code = sharp_dehalo_u8_spv;
            size_t dehalo_size = sharp_dehalo_u8_spv_size;
            if (io == 1) {
                dehalo_code = sharp_dehalo_u16_spv;
                dehalo_size = sharp_dehalo_u16_spv_size;
            } else if (io == 2) {
                dehalo_code = sharp_dehalo_f16_spv;
                dehalo_size = sharp_dehalo_f16_spv_size;
            } else if (io == 3) {
                dehalo_code = sharp_dehalo_f32_spv;
                dehalo_size = sharp_dehalo_f32_spv_size;
            }
            const GpuWorkgroup dehalo_group { .x = kLanes,
                                              .shared_bytes = 14352 };
            add(dehalo_code, dehalo_size, dehalo_group);
        } else {
            const uint32_t * contra_code = sharp_contra_u8_spv;
            size_t contra_size = sharp_contra_u8_spv_size;
            if (io == 1) {
                contra_code = sharp_contra_u16_spv;
                contra_size = sharp_contra_u16_spv_size;
            } else if (io == 2) {
                contra_code = sharp_contra_f16_spv;
                contra_size = sharp_contra_f16_spv_size;
            } else if (io == 3) {
                contra_code = sharp_contra_f32_spv;
                contra_size = sharp_contra_f32_spv_size;
            }
            const GpuWorkgroup contra_group { .x = kLanes,
                                              .shared_bytes = 10256 };
            add(contra_code, contra_size, contra_group);
        }
    }
    if (auto e = d.pipelines.compile(*d.gpu); !e.empty()) {
        return e;
    }

    {
        char err[512] {};
        d.pool =
            d.gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d.pool == nullptr) {
            return "createGPUExecPool failed: "s + err;
        }
    }
    if (fine) {
        for (size_t full = 0; full < d.tables.size(); ++full) {
            const auto table = fine_table(*fine, bits, is_float, full != 0);
            if (auto e = vsfeel_upload_table(*d.gpu, core, d.pool, table.data(),
                                             table.size() * 4, d.tables[full]);
                !e.empty()) {
                return "the table of the curve: " + e;
            }
        }
    }
    return {};
}

// Checks what the filters need of their clips and reads `planes`, which is
// `otherwise` if it is left out. Returns an error.
static std::string sharp_clips(SharpData & d, const VSMap * in,
                               uint32_t otherwise, const VSAPI * vsapi) {
    d.vi = vsapi->getVideoInfo(d.nodes[0]);
    const auto & fmt = d.vi->format;
    if (!vsh::isConstantVideoFormat(d.vi) ||
        (fmt.sampleType == stInteger && fmt.bitsPerSample > 16)) {
        return "the clip must have a constant format and size, with 8 to 16-bit "
               "integer or 16 or 32-bit float samples.";
    }
    const auto parsed = vsfeel_parse_planes(in, vsapi, fmt.numPlanes);
    if (std::holds_alternative<std::string>(parsed)) {
        return std::get<std::string>(parsed);
    }
    const uint32_t chosen = vsapi->mapNumElements(in, "planes") > 0
                                ? std::get<uint32_t>(parsed)
                                : otherwise;
    for (int p = 0; p < fmt.numPlanes; ++p) {
        d.process[p] = (chosen >> p & 1) != 0;
    }
    return {};
}

// fine_sharp's arguments, all left out without a map. Returns an error.
static std::string fine_args(FineArgs & args, const VSMap * in,
                             const VSAPI * vsapi) {
    std::string wrong;
    const auto get = [&](const char * name, double otherwise) {
        int error = in == nullptr;
        const double v =
            in ? vsapi->mapGetFloat(in, name, 0, &error) : otherwise;
        if (!error && !std::isfinite(v)) {
            wrong = "\""s + name + "\" must be a finite number.";
        }
        return error ? otherwise : v;
    };
    int error = 0;
    const int mode = in ? vsapi->mapGetIntSaturated(in, "mode", 0, &error) : 0;
    args.median_first = mode == 1;
    args.strength = get("sstr", 2.0);
    args.equalize = get("cstr", default_equalize(args.strength));
    args.overshoot = get("xstr", 0.19);
    const double lstr = get("lstr", 1.49), pstr = get("pstr", 1.272);
    args.low_damp = static_cast<float>(get("ldmp", args.strength + 0.1));
    args.high_damp = static_cast<float>(get("hdmp", 0.01));
    if (!wrong.empty()) {
        return wrong;
    }
    if (mode != 0 && mode != 1) {
        return "\"mode\" must be 0 or 1.";
    }
    if (args.overshoot < 0.0 || args.overshoot > 1.0) {
        return "\"xstr\" must be between 0 and 1.";
    }
    if (lstr <= 0.0 || pstr <= 0.0) {
        return "\"lstr\" and \"pstr\" must be above 0.";
    }
    args.curve_scale = 1.0f / static_cast<float>(lstr);
    args.curve_power = static_cast<float>(1.0 / pstr);
    return {};
}

static void VS_CC SharpCreate(const VSMap * in, VSMap * out, void * userData,
                              VSCore * core, const VSAPI * vsapi) {

    auto d { std::make_unique<SharpData>() };
    d->name = static_cast<const char *>(userData);
    const bool contra = d->name != "FineSharp"s;
    d->dehalo = d->name == "ContraDehalo"s;
    int error = 0;
    constexpr std::array names { "flt", "src", "sharp" };
    if (contra) {
        for (size_t i = 0; i < names.size(); ++i) {
            d->nodes[i] = vsapi->mapGetNode(in, names[i], 0, &error);
        }
    } else {
        d->nodes[0] = vsapi->mapGetNode(in, "clip", 0, nullptr);
    }
    auto set_error = [&](const std::string & error_message) {
        vsfeel_trace_error(d->name, -1, error_message, d->gpu.get());
        vsapi->mapSetError(out, (d->name + ": "s + error_message).c_str());
        for (VSNode * node : d->nodes) {
            vsapi->freeNode(node);
        }
    };

    if (auto e = sharp_clips(*d, in, contra ? 1u : 7u, vsapi); !e.empty()) {
        return set_error(e);
    }
    SharpSpec spec {};
    FineArgs fine {};
    std::array<int, 3> modes { 3, 3, 3 };
    bool sharpens = !contra; // with FineSharp's steps
    if (contra) {
        for (size_t i = 1; i < names.size(); ++i) {
            if (!d->nodes[i]) {
                continue;
            }
            const VSVideoInfo * vi = vsapi->getVideoInfo(d->nodes[i]);
            if (!vsh::isSameVideoInfo(vi, d->vi) ||
                vi->numFrames != d->vi->numFrames) {
                return set_error("\""s + names[i] +
                                 "\" must match \"flt\" in format, size and "
                                 "frame count.");
            }
        }
    }
    if (d->dehalo) {
        const double level = vsapi->mapGetFloat(in, "level", 0, &error);
        spec.gain = error ? 1.4f : static_cast<float>(level);
        const double alpha = vsapi->mapGetFloat(in, "alpha", 0, &error);
        spec.gain *= error ? 2.49f : static_cast<float>(alpha);
        if (!std::isfinite(spec.gain)) {
            return set_error("\"level\" and \"alpha\" must be finite numbers.");
        }
    } else if (contra) {
        for (int p = 0; p < d->vi->format.numPlanes; ++p) {
            const int mode = vsapi->mapGetIntSaturated(in, "mode", p, &error);
            modes[p] = !error ? mode : p > 0 ? modes[p - 1] : 3;
            if (!d->process[p]) {
                continue;
            }
            if (modes[p] < 0 || modes[p] == 25 || modes[p] > 28) {
                return set_error("\"mode\" must be 0 to 24 or 26 to 28.");
            }
            // One mode above zsmooth's, and vs-jetpack uses expressions for all planes.
            spec.expression |= static_cast<VkBool32>(modes[p] > 24);
        }
        spec.contra = VK_TRUE;
        spec.given = d->nodes[2] != nullptr;
        sharpens = vsapi->mapGetInt(in, "fine", 0, &error) != 0;
        if (sharpens && spec.given) {
            return set_error("\"fine\" sharpens \"flt\" itself, so it does not "
                             "go with \"sharp\".");
        }
        // Only its own sharpening has a radius.
        const int radius = vsapi->mapGetIntSaturated(in, "radius", 0, &error);
        if (!error && radius != 1 && !sharpens && !spec.given) {
            return set_error("only a \"radius\" of 1 is supported.");
        }
    }
    if (sharpens) {
        if (auto e = fine_args(fine, contra ? nullptr : in, vsapi);
            !e.empty()) {
            return set_error(e);
        }
    }
    if (auto e = sharp_build(*d, spec, sharpens ? &fine : nullptr, modes, core,
                             vsapi);
        !e.empty()) {
        return set_error(e);
    }

    SharpData * data = d.release();
    std::array<VSFilterDependency, 3> deps {};
    int count = 0;
    for (VSNode * node : data->nodes) {
        if (node) {
            deps[count++] = { node, rpStrictSpatial };
        }
    }
    VSNode * result = vsapi->createVideoFilterEx2(
        data->name, data->vi, SharpGetFrame, SharpFree, fmParallel, ffGPUOutput,
        deps.data(), count, data, core);
    if (result == nullptr) {
        // The core returns nullptr without running the free callback when the
        // node constructor throws, so release the instance through it here.
        const std::string message = data->name + ": filter creation failed"s;
        vsfeel_trace_error(data->name, -1, "filter creation failed",
                           data->gpu.get());
        SharpFree(data, core, vsapi);
        vsapi->mapSetError(out, message.c_str());
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void vsfeel_register_sharp(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    static char fine[] = "FineSharp", contra[] = "ContraSharp",
                dehalo[] = "ContraDehalo";
    vspapi->registerFunction(fine,
                             "clip:vnode:gpu;"
                             "mode:int:opt;"
                             "sstr:float:opt;"
                             "cstr:float:opt;"
                             "xstr:float:opt;"
                             "lstr:float:opt;"
                             "pstr:float:opt;"
                             "ldmp:float:opt;"
                             "hdmp:float:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", SharpCreate, fine, plugin);
    vspapi->registerFunction(contra,
                             "flt:vnode:gpu;"
                             "src:vnode:gpu;"
                             "radius:int:opt;"
                             "sharp:vnode:gpu:opt;"
                             "mode:int[]:opt;"
                             "planes:int[]:opt;"
                             "fine:int:opt;", // sharp = FineSharp(flt)
                             "clip:vnode:gpu;", SharpCreate, contra, plugin);
    vspapi->registerFunction(dehalo,
                             "flt:vnode:gpu;"
                             "src:vnode:gpu;"
                             "level:float:opt;"
                             "alpha:float:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode:gpu;", SharpCreate, dehalo, plugin);
}
