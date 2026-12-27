#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <VapourSynth4.h>
#include <VSConstants4.h>
#include <VSHelper4.h>

#include "foreign_device.h"
#include "onnx.h"
#include "vsfeel.h"
#include "spirv_binaries.h"

using namespace std::string_literals;

// ---------------------------------------------------------------------------
// Model — runs ArtCNN's networks (https://github.com/Artoriuz/ArtCNN) from ONNX
// files like a vs-mlrt backend, on the core's Vulkan device (vnode:gpu in,
// ffGPUOutput out, shrinking-halo horizontal strip tiling).
//
// Winograd F(2x2, 3x3) tensor layout and register-blocking insights from
// ArtHIP (https://github.com/TheFeelTrain/ArtHIP, MIT).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// IEEE-754 binary16 conversion (round-to-nearest-even)
// ---------------------------------------------------------------------------

static uint16_t fp32_to_fp16(float f) {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp > 15) {
        if (exp == 128 && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        }
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp finite max
    }
    if (exp < -14) {
        if (exp < -25) {
            return sign;
        }
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t sig = 0x00800000u | mant;
        const uint32_t half_ulp = uint32_t { 1 } << (shift - 1);
        const uint32_t rem = sig & ((uint32_t { 1 } << shift) - 1);
        uint32_t q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0)) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t round_bit = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    if (round_bit > 0x1000u || (round_bit == 0x1000u && (q & 1u) != 0)) {
        ++q;
    }
    const uint32_t biased = static_cast<uint32_t>(exp + 15) + (q >> 10);
    if (biased >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (biased << 10) | (q & 0x03FFu));
}

static uint32_t pack_half2(float a, float b) {
    return static_cast<uint32_t>(fp32_to_fp16(a)) |
           (static_cast<uint32_t>(fp32_to_fp16(b)) << 16);
}

// ---------------------------------------------------------------------------
// Winograd F(2x2, 3x3) transform
// ---------------------------------------------------------------------------

// Compute U = G * g * G^T for one 3x3 filter g[3][3].
// Matches artcnn.comp's B^T and A^T:
//   G = [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]].
static void winograd_transform_3x3(const float * g, float u_out[16]) {
    float t[4][3];
    for (int c = 0; c < 3; ++c) {
        const float g0 = g[0 * 3 + c];
        const float g1 = g[1 * 3 + c];
        const float g2 = g[2 * 3 + c];
        t[0][c] = g0;
        t[1][c] = 0.5f * (g0 + g1 + g2);
        t[2][c] = 0.5f * (g0 - g1 + g2);
        t[3][c] = g2;
    }
    for (int r = 0; r < 4; ++r) {
        const float t0 = t[r][0];
        const float t1 = t[r][1];
        const float t2 = t[r][2];
        u_out[r * 4 + 0] = t0;
        u_out[r * 4 + 1] = 0.5f * (t0 + t1 + t2);
        u_out[r * 4 + 2] = 0.5f * (t0 - t1 + t2);
        u_out[r * 4 + 3] = t2;
    }
}

// ---------------------------------------------------------------------------
// Shader selection tables (also checked by tools/shader_limits.py --check)
// ---------------------------------------------------------------------------

struct ShaderBlob {
    const uint32_t * code {};
    size_t size {};
};

constexpr GpuWorkgroup kFirstWorkgroup {
    .x = 16, .y = 8, .z = 1, .shared_bytes = 720
};
constexpr GpuWorkgroup kFirstChromaWorkgroup {
    .x = 16, .y = 8, .z = 1, .shared_bytes = 2160
};
constexpr GpuWorkgroup kTailWorkgroup {
    .x = 16, .y = 8, .z = 1, .shared_bytes = 5760
};
constexpr GpuWorkgroup kTailCmWorkgroup {
    .x = 32, .y = 4, .z = 1, .shared_bytes = 21440
};

struct FirstTailRow {
    ShaderBlob io[3]; // 0=u16, 1=f16, 2=f32
    GpuWorkgroup workgroup;
};

struct WinoRow {
    ShaderBlob acc[2]; // 0=fp32, 1=fp16
    GpuWorkgroup workgroup;
};

struct SingleShaderRow {
    ShaderBlob blob;
    GpuWorkgroup workgroup;
};

static const FirstTailRow kFirstShaders[4] {
    { { { artcnn_u16_first_f16_spv, artcnn_u16_first_f16_spv_size },
        { artcnn_f16_first_f16_spv, artcnn_f16_first_f16_spv_size },
        { artcnn_f32_first_f16_spv, artcnn_f32_first_f16_spv_size } },
      kFirstWorkgroup },
    { { { artcnn_u16_first_f32_spv, artcnn_u16_first_f32_spv_size },
        { artcnn_f16_first_f32_spv, artcnn_f16_first_f32_spv_size },
        { artcnn_f32_first_f32_spv, artcnn_f32_first_f32_spv_size } },
      kFirstWorkgroup },
    { { { artcnn_u16_first_f64_spv, artcnn_u16_first_f64_spv_size },
        { artcnn_f16_first_f64_spv, artcnn_f16_first_f64_spv_size },
        { artcnn_f32_first_f64_spv, artcnn_f32_first_f64_spv_size } },
      kFirstWorkgroup },
    { { { artcnn_u16_first_f96_spv, artcnn_u16_first_f96_spv_size },
        { artcnn_f16_first_f96_spv, artcnn_f16_first_f96_spv_size },
        { artcnn_f32_first_f96_spv, artcnn_f32_first_f96_spv_size } },
      kFirstWorkgroup },
};

static const FirstTailRow kTailShaders[4] {
    { { { artcnn_u16_tail_f16_spv, artcnn_u16_tail_f16_spv_size },
        { artcnn_f16_tail_f16_spv, artcnn_f16_tail_f16_spv_size },
        { artcnn_f32_tail_f16_spv, artcnn_f32_tail_f16_spv_size } },
      kTailWorkgroup },
    { { { artcnn_u16_tail_f32_spv, artcnn_u16_tail_f32_spv_size },
        { artcnn_f16_tail_f32_spv, artcnn_f16_tail_f32_spv_size },
        { artcnn_f32_tail_f32_spv, artcnn_f32_tail_f32_spv_size } },
      kTailWorkgroup },
    { { { artcnn_u16_tail_f64_spv, artcnn_u16_tail_f64_spv_size },
        { artcnn_f16_tail_f64_spv, artcnn_f16_tail_f64_spv_size },
        { artcnn_f32_tail_f64_spv, artcnn_f32_tail_f64_spv_size } },
      kTailWorkgroup },
    { { { artcnn_u16_tail_f96_spv, artcnn_u16_tail_f96_spv_size },
        { artcnn_f16_tail_f96_spv, artcnn_f16_tail_f96_spv_size },
        { artcnn_f32_tail_f96_spv, artcnn_f32_tail_f96_spv_size } },
      kTailWorkgroup },
};

static const FirstTailRow kFirstChromaShaders[4] {
    { { { artcnn_u16_first_chroma_f16_spv,
          artcnn_u16_first_chroma_f16_spv_size },
        { artcnn_f16_first_chroma_f16_spv,
          artcnn_f16_first_chroma_f16_spv_size },
        { artcnn_f32_first_chroma_f16_spv,
          artcnn_f32_first_chroma_f16_spv_size } },
      kFirstChromaWorkgroup },
    { { { artcnn_u16_first_chroma_f32_spv,
          artcnn_u16_first_chroma_f32_spv_size },
        { artcnn_f16_first_chroma_f32_spv,
          artcnn_f16_first_chroma_f32_spv_size },
        { artcnn_f32_first_chroma_f32_spv,
          artcnn_f32_first_chroma_f32_spv_size } },
      kFirstChromaWorkgroup },
    { { { artcnn_u16_first_chroma_f64_spv,
          artcnn_u16_first_chroma_f64_spv_size },
        { artcnn_f16_first_chroma_f64_spv,
          artcnn_f16_first_chroma_f64_spv_size },
        { artcnn_f32_first_chroma_f64_spv,
          artcnn_f32_first_chroma_f64_spv_size } },
      kFirstChromaWorkgroup },
    { { { artcnn_u16_first_chroma_f96_spv,
          artcnn_u16_first_chroma_f96_spv_size },
        { artcnn_f16_first_chroma_f96_spv,
          artcnn_f16_first_chroma_f96_spv_size },
        { artcnn_f32_first_chroma_f96_spv,
          artcnn_f32_first_chroma_f96_spv_size } },
      kFirstChromaWorkgroup },
};

static const FirstTailRow kTailChromaShaders[4] {
    { { { artcnn_u16_tail_chroma_f16_spv, artcnn_u16_tail_chroma_f16_spv_size },
        { artcnn_f16_tail_chroma_f16_spv, artcnn_f16_tail_chroma_f16_spv_size },
        { artcnn_f32_tail_chroma_f16_spv,
          artcnn_f32_tail_chroma_f16_spv_size } },
      kTailWorkgroup },
    { { { artcnn_u16_tail_chroma_f32_spv, artcnn_u16_tail_chroma_f32_spv_size },
        { artcnn_f16_tail_chroma_f32_spv, artcnn_f16_tail_chroma_f32_spv_size },
        { artcnn_f32_tail_chroma_f32_spv,
          artcnn_f32_tail_chroma_f32_spv_size } },
      kTailWorkgroup },
    { { { artcnn_u16_tail_chroma_f64_spv, artcnn_u16_tail_chroma_f64_spv_size },
        { artcnn_f16_tail_chroma_f64_spv, artcnn_f16_tail_chroma_f64_spv_size },
        { artcnn_f32_tail_chroma_f64_spv,
          artcnn_f32_tail_chroma_f64_spv_size } },
      kTailWorkgroup },
    { { { artcnn_u16_tail_chroma_f96_spv, artcnn_u16_tail_chroma_f96_spv_size },
        { artcnn_f16_tail_chroma_f96_spv, artcnn_f16_tail_chroma_f96_spv_size },
        { artcnn_f32_tail_chroma_f96_spv,
          artcnn_f32_tail_chroma_f96_spv_size } },
      kTailWorkgroup },
};

static const FirstTailRow kTailCmShaders[4] {
    { { { artcnn_u16_tail_cm_f16_spv, artcnn_u16_tail_cm_f16_spv_size },
        { artcnn_f16_tail_cm_f16_spv, artcnn_f16_tail_cm_f16_spv_size },
        { artcnn_f32_tail_cm_f16_spv, artcnn_f32_tail_cm_f16_spv_size } },
      kTailCmWorkgroup },
    { { { artcnn_u16_tail_cm_f32_spv, artcnn_u16_tail_cm_f32_spv_size },
        { artcnn_f16_tail_cm_f32_spv, artcnn_f16_tail_cm_f32_spv_size },
        { artcnn_f32_tail_cm_f32_spv, artcnn_f32_tail_cm_f32_spv_size } },
      kTailCmWorkgroup },
    { { { artcnn_u16_tail_cm_f64_spv, artcnn_u16_tail_cm_f64_spv_size },
        { artcnn_f16_tail_cm_f64_spv, artcnn_f16_tail_cm_f64_spv_size },
        { artcnn_f32_tail_cm_f64_spv, artcnn_f32_tail_cm_f64_spv_size } },
      kTailCmWorkgroup },
    { { { artcnn_u16_tail_cm_f96_spv, artcnn_u16_tail_cm_f96_spv_size },
        { artcnn_f16_tail_cm_f96_spv, artcnn_f16_tail_cm_f96_spv_size },
        { artcnn_f32_tail_cm_f96_spv, artcnn_f32_tail_cm_f96_spv_size } },
      kTailCmWorkgroup },
};

static const WinoRow kWinoShaders[4] {
    { { { artcnn_wino_f16_spv, artcnn_wino_f16_spv_size },
        { artcnn_wino_f16_fp16_spv, artcnn_wino_f16_fp16_spv_size } },
      { .x = 64, .y = 2, .z = 1, .shared_bytes = 16384 } },
    { { { artcnn_wino_f32_spv, artcnn_wino_f32_spv_size },
        { artcnn_wino_f32_fp16_spv, artcnn_wino_f32_fp16_spv_size } },
      { .x = 64, .y = 4, .z = 1, .shared_bytes = 16384 } },
    { { { artcnn_wino_f64_spv, artcnn_wino_f64_spv_size },
        { artcnn_wino_f64_fp16_spv, artcnn_wino_f64_fp16_spv_size } },
      { .x = 64, .y = 4, .z = 1, .shared_bytes = 16384 } },
    { { { artcnn_wino_f96_spv, artcnn_wino_f96_spv_size },
        { artcnn_wino_f96_fp16_spv, artcnn_wino_f96_fp16_spv_size } },
      { .x = 64, .y = 6, .z = 1, .shared_bytes = 16384 } },
};

static const SingleShaderRow kWinoT2Shaders[4] {
    { { artcnn_wino_t2_f16_fp16_spv, artcnn_wino_t2_f16_fp16_spv_size },
      { .x = 32, .y = 2, .z = 1, .shared_bytes = 16384 } },
    { { artcnn_wino_t2_f32_fp16_spv, artcnn_wino_t2_f32_fp16_spv_size },
      { .x = 32, .y = 4, .z = 1, .shared_bytes = 16384 } },
    { { artcnn_wino_t2_f64_fp16_spv, artcnn_wino_t2_f64_fp16_spv_size },
      { .x = 32, .y = 8, .z = 1, .shared_bytes = 16384 } },
    { { artcnn_wino_t2_f96_fp16_spv, artcnn_wino_t2_f96_fp16_spv_size },
      { .x = 32, .y = 12, .z = 1, .shared_bytes = 16384 } },
};

static const SingleShaderRow kWinoT4F32Shader {
    { artcnn_wino_t4_f32_fp16_spv, artcnn_wino_t4_f32_fp16_spv_size },
    { .x = 32, .y = 4, .z = 1, .shared_bytes = 32768 },
};

static const SingleShaderRow kWinoCmShaders[4] {
    { { artcnn_wino_cm_f16_fp16_spv, artcnn_wino_cm_f16_fp16_spv_size },
      { .x = 32, .y = 4, .z = 1, .shared_bytes = 18208 } },
    { { artcnn_wino_cm_f32_fp16_spv, artcnn_wino_cm_f32_fp16_spv_size },
      { .x = 32, .y = 4, .z = 1, .shared_bytes = 22816 } },
    { { artcnn_wino_cm_f64_fp16_spv, artcnn_wino_cm_f64_fp16_spv_size },
      { .x = 32, .y = 4, .z = 1, .shared_bytes = 32032 } },
    { { artcnn_wino_cm_f96_fp16_spv, artcnn_wino_cm_f96_fp16_spv_size },
      { .x = 32, .y = 12, .z = 1, .shared_bytes = 46688 } },
};

static const SingleShaderRow kWinoCmAmdShaders[4] {
    { { artcnn_wino_cm_amd_f16_fp16_spv, artcnn_wino_cm_amd_f16_fp16_spv_size },
      { .x = 128, .y = 1, .z = 1, .shared_bytes = 11904 } },
    { { artcnn_wino_cm_amd_f32_fp16_spv, artcnn_wino_cm_amd_f32_fp16_spv_size },
      { .x = 128, .y = 1, .z = 1, .shared_bytes = 11904 } },
    { { artcnn_wino_cm_amd_f64_fp16_spv, artcnn_wino_cm_amd_f64_fp16_spv_size },
      { .x = 128, .y = 1, .z = 1, .shared_bytes = 9600 } },
    { { artcnn_wino_cm_amd_f96_fp16_spv, artcnn_wino_cm_amd_f96_fp16_spv_size },
      { .x = 384, .y = 1, .z = 1, .shared_bytes = 11904 } },
};

// ---------------------------------------------------------------------------
// Filter state
// ---------------------------------------------------------------------------

struct ArtCnnPush {
    int32_t width;
    int32_t in_h;
    int32_t stride;
    int32_t y0;
    int32_t dst_h;
    int32_t w_offset;
    int32_t b_offset;
    int32_t skip_y_off;
    int32_t stride_u;
    int32_t stride_v;
    float y_scale;
    float y_off;
    float uv_scale;
    float uv_off;
};

struct ArtCnnRange {
    float y_fwd_scale;
    float y_inv_scale;
    float y_off;
    float uv_fwd_scale;
    float uv_inv_scale;
    float uv_off;
};

// Map 16-bit integers to [0, 1] and back according to VapourSynth's _Range frame
// property (absent defaults to limited on GRAY/YUV and to full on RGB, matching
// zimg and the other vsfeel filters).
static ArtCnnRange artcnn_u16_range(const VSFrame * src, const VSAPI * vsapi) {
    int error = 0;
    const VSMap * props = vsapi->getFramePropertiesRO(src);
    const int64_t range = vsapi->mapGetInt(props, "_Range", 0, &error);
    const bool rgb = vsapi->getVideoFrameFormat(src)->colorFamily == cfRGB;
    const bool full = error ? rgb : range != 0;
    if (rgb) { // every plane like luma
        const float scale = full ? 65535.0f : 56064.0f;
        const float off = full ? 0.0f : 4096.0f;
        return { 1.0f / scale, scale, off, 1.0f / scale, scale, off };
    }
    if (full) {
        return { 1.0f / 65535.0f, 65535.0f, 0.0f,
                 1.0f / 65535.0f, 65535.0f, 0.5f };
    }
    return { 1.0f / 56064.0f, 56064.0f, 4096.0f,
             1.0f / 57344.0f, 57344.0f, 4096.0f };
}

struct StripPlanes {
    ForeignBufferSlice src[3] {};
    int src_stride[3] {};
    ForeignBufferSlice dst[3] {};
    int dst_stride[3] {};
    ArtCnnRange range {};
};

static void artcnn_push_slices(const GPUDevice & g, VkCommandBuffer cmd,
                               VkPipelineLayout layout,
                               const ForeignBufferSlice * slices,
                               uint32_t count) {
    VkDescriptorBufferInfo infos[GPU_MAX_BINDINGS] {};
    VkWriteDescriptorSet writes[GPU_MAX_BINDINGS] {};
    for (uint32_t i = 0; i < count; ++i) {
        infos[i] = { slices[i].buffer, slices[i].offset, slices[i].range };
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    g.vk->vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                                 count, writes);
}

struct WinoSpec {
    int32_t act_mode; // 0=linear, 1=ReLU, 2=SiLU
    int32_t has_skip; // 0 or 1
};

struct LayerOp {
    int layer_idx {};
    int in_slot {};   // 0..3 scratch slot
    int out_slot {};  // 0..3 scratch slot
    int skip_slot {}; // 0..3 scratch slot (-1 if none)
    int skip_layer {};
    int act_mode {}; // 0=linear, 1=ReLU, 2=SiLU
    bool has_skip {};
    int32_t w_offset {}; // in uvec4
    int32_t b_offset {}; // in vec4
};

struct ArtCnnData {
    VSNode * node {};
    const VSVideoInfo * vi {};
    VSVideoInfo vi_out {};

    uint32_t arch {}; // 0 = C, 1 = R
    int channels {};  // 16, 32, 64, 96
    int num_layers {};
    int in_ch {};  // 1 = gray, 3 = YUV444 or RGB
    int out_ch {}; // 4 = 2x2 DCR, else the number of planes it computes
    int scale {};  // 2 with DepthToSpace, else 1
    // Prefix of the frame properties that take the output planes, one each.
    std::string flexible_prop;
    int num_scratch {}; // 3 for C, 4 for R
    int elem_bytes {};  // 2 or 4
    bool fp16_acc {};
    bool wino_t2 {};
    bool wino_t4 {};
    bool wino_coopmat {};
    bool wino_coopmat_amd {};
    bool tail_coopmat {};

    int strip_h {};           // output strip height in input-res rows
    int strips_per_submit {}; // 0 = all strips in one submission
    bool use_wino_sec_cb {};  // pre-record Winograd chain into secondary CBs
    VkDeviceSize tensor_bytes {};

    int32_t first_w_offset {}; // in vec4
    int32_t first_b_offset {}; // in vec4
    int32_t tail_w_offset {};  // in vec4
    int32_t tail_b_offset {};  // in vec4
    std::vector<LayerOp> wino_ops;

    std::shared_ptr<GPUDevice> gpu;
    std::unique_ptr<ForeignSession> foreign;
    const GPUDevice * exec_gpu {};
    VkDescriptorSetLayout set_layout {};
    VkPipelineLayout pipeline_layout {};
    GpuPipelines pipelines;

    VkPipeline pipe_first {};
    VkPipeline pipe_tail {};
    VkPipeline pipe_wino_relu {};
    VkPipeline pipe_wino_silu {};
    VkPipeline pipe_wino_skip {};

    GpuBuffer w_first_tail {}; // vec4[]
    GpuBuffer w_wino {};       // uvec4[]
    GpuBuffer b_buf {};        // vec4[]
    ForeignBuffer f_w_first_tail {};
    ForeignBuffer f_w_wino {};
    ForeignBuffer f_b_buf {};
    VkBuffer w_first_tail_buf { VK_NULL_HANDLE };
    VkBuffer w_wino_buf { VK_NULL_HANDLE };
    VkBuffer b_buf_handle { VK_NULL_HANDLE };

    // Shared scratch tensors allocated lazily on the first rendered frame so
    // an unrendered node costs no VRAM, and reused across submissions on the
    // single compute pool (ordered by frame_lock + a compute storage barrier).
    // Bounding in-flight frames keeps peak output-frame VRAM low even when
    // vspipe runs with 16+ concurrent requests (e.g. 2160p -> 4320p).
    std::mutex frame_lock;
    std::array<GpuBuffer, 4> scratch {};
    std::array<ForeignBuffer, 4> f_scratch {};
    std::array<VkBuffer, 4> scratch_bufs {};
    VkCommandPool wino_cmd_pool { VK_NULL_HANDLE };
    std::vector<VkCommandBuffer> wino_sec_cbs;
    static constexpr int kMaxInflight = 2;
    int inflight_idx { 0 };
    std::array<uint64_t, kMaxInflight> inflight_val {};

    VSGPUExecPool * pool {};
};

static void artcnn_scratch_barrier(const GPUDevice & g, VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep {};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    g.vk->vkCmdPipelineBarrier2(cmd, &dep);
}

static std::string artcnn_make_scratch(ArtCnnData * d, VSCore * core) {
    // Caller holds d->frame_lock (core) or ForeignSession's lock (foreign).
    for (int i = 0; i < d->num_scratch; ++i) {
        if (d->scratch_bufs[i] != VK_NULL_HANDLE) {
            continue;
        }
        if (d->foreign) {
            if (auto e = d->foreign->make_buffer(core, d->tensor_bytes,
                                                 d->f_scratch[i]);
                !e.empty()) {
                return "foreign scratch tensor allocation failed: " + e;
            }
            d->scratch_bufs[i] = d->f_scratch[i].buffer;
        } else {
            if (auto e = gpu_make_buffer(*d->gpu, core, d->tensor_bytes,
                                         d->scratch[i],
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                !e.empty()) {
                return "scratch tensor allocation failed: " + e;
            }
            d->scratch_bufs[i] = d->scratch[i].buffer;
        }
    }
    return {};
}

static void artcnn_destroy_wino_sec_cbs(ArtCnnData * d) {
    if (d->exec_gpu != nullptr && d->wino_cmd_pool != VK_NULL_HANDLE) {
        d->exec_gpu->vk->vkDestroyCommandPool(d->exec_gpu->device,
                                              d->wino_cmd_pool, nullptr);
        d->wino_cmd_pool = VK_NULL_HANDLE;
    }
    d->wino_sec_cbs.clear();
}

static void artcnn_release_exec_resources(ArtCnnData * d) {
    // Drain submissions before destroying secondary CBs, pipelines, or buffers.
    bool safe_to_destroy = true;
    if (d->foreign) {
        safe_to_destroy = vsGPUDrainSafeToDestroy(d->foreign->wait_idle());
    } else if (d->gpu && d->pool != nullptr) {
        d->gpu->api->freeGPUExecPool(d->pool);
        d->pool = nullptr;
    }
    if (safe_to_destroy) {
        artcnn_destroy_wino_sec_cbs(d);
        if (d->exec_gpu != nullptr) {
            d->pipelines.destroy(*d->exec_gpu);
            if (d->pipeline_layout != VK_NULL_HANDLE) {
                d->exec_gpu->vk->vkDestroyPipelineLayout(
                    d->exec_gpu->device, d->pipeline_layout, nullptr);
            }
            if (d->set_layout != VK_NULL_HANDLE) {
                d->exec_gpu->vk->vkDestroyDescriptorSetLayout(
                    d->exec_gpu->device, d->set_layout, nullptr);
            }
        }
        if (d->foreign) {
            for (ForeignBuffer & b : d->f_scratch) {
                d->foreign->destroy_buffer(b);
            }
            d->foreign->destroy_buffer(d->f_w_first_tail);
            d->foreign->destroy_buffer(d->f_w_wino);
            d->foreign->destroy_buffer(d->f_b_buf);
        } else if (d->gpu) {
            for (GpuBuffer & b : d->scratch) {
                gpu_destroy_buffer(*d->gpu, b);
            }
            gpu_destroy_buffer(*d->gpu, d->w_first_tail);
            gpu_destroy_buffer(*d->gpu, d->w_wino);
            gpu_destroy_buffer(*d->gpu, d->b_buf);
        }
    } else {
        // Incomplete drain: leave Vulkan handles stranded rather than
        // destroying pipelines, pools, or buffers under live GPU work.
        d->wino_cmd_pool = VK_NULL_HANDLE;
        d->wino_sec_cbs.clear();
        d->f_scratch.fill({});
        d->f_w_first_tail = {};
        d->f_w_wino = {};
        d->f_b_buf = {};
    }
    d->pipeline_layout = VK_NULL_HANDLE;
    d->set_layout = VK_NULL_HANDLE;
    d->foreign.reset();
    d->scratch_bufs.fill(VK_NULL_HANDLE);
    d->w_first_tail_buf = VK_NULL_HANDLE;
    d->w_wino_buf = VK_NULL_HANDLE;
    d->b_buf_handle = VK_NULL_HANDLE;
    d->pipe_first = VK_NULL_HANDLE;
    d->pipe_tail = VK_NULL_HANDLE;
    d->pipe_wino_relu = VK_NULL_HANDLE;
    d->pipe_wino_silu = VK_NULL_HANDLE;
    d->pipe_wino_skip = VK_NULL_HANDLE;
    d->wino_ops.clear();
    d->exec_gpu = nullptr;
}

static void VS_CC artcnnFree(void * instanceData, VSCore *,
                             const VSAPI * vsapi) {
    auto * d = static_cast<ArtCnnData *>(instanceData);
    artcnn_release_exec_resources(d);
    if (d->node != nullptr) {
        vsapi->freeNode(d->node);
    }
    delete d;
}

// Where the network's outputs go: a chroma network's are planes 1 and 2.
static int first_out_plane(const ArtCnnData * d) {
    return d->out_ch == 2 ? 1 : 0;
}

static int num_out_planes(const ArtCnnData * d) {
    return d->scale == 2 ? 1 : d->out_ch;
}

static VkPipeline pick_wino_pipeline(const ArtCnnData * d, const LayerOp & op) {
    if (op.has_skip) {
        return d->pipe_wino_skip;
    }
    return op.act_mode == 1 ? d->pipe_wino_relu : d->pipe_wino_silu;
}

static void compute_strip_bounds(int H, int L, int out_y0, int out_y1,
                                 std::vector<int> & y0, std::vector<int> & y1) {
    // Layer l produces frame rows [y0[l], y1[l]) so that after (L - 1 - l)
    // remaining 3x3 layers the output covers [out_y0, out_y1). Rounding y0[l]
    // down to an even row keeps 2x2 Winograd tile parity identical to
    // whole-frame execution (bit-exact across strip heights).
    for (int l = 0; l < L; ++l) {
        const int rem = (L - 1) - l;
        y0[l] = std::max(0, (out_y0 - rem) & ~1);
        y1[l] = std::min(H, out_y1 + rem);
    }
}

static void record_wino_layers(const ArtCnnData * d, VkCommandBuffer cmd,
                               const std::array<VkBuffer, 4> & scratch,
                               const std::vector<int> & y0,
                               const std::vector<int> & y1) {
    const GPUDevice & g = *d->exec_gpu;
    const int W = d->vi->width;
    const uint32_t gx_wino = d->wino_coopmat_amd
                                 ? static_cast<uint32_t>((W + 15) / 16)
                                 : static_cast<uint32_t>((W + 31) / 32);

    // Internal layers 1..L-2: ENTRY_WINO (F -> F)
    VkPipeline bound = VK_NULL_HANDLE;
    for (const LayerOp & op : d->wino_ops) {
        const int l = op.layer_idx;
        const int in_h = y1[l - 1] - y0[l - 1];
        const int dst_h = y1[l] - y0[l];
        const VkBuffer skip_b =
            op.has_skip ? scratch[op.skip_slot] : scratch[op.in_slot];
        const VkBuffer bufs[5] {
            scratch[op.in_slot], scratch[op.out_slot], skip_b,
            d->w_wino_buf,       d->b_buf_handle,
        };
        const ArtCnnPush pc {
            .width = W,
            .in_h = in_h,
            .stride = 0,
            .y0 = y0[l] - y0[l - 1],
            .dst_h = dst_h,
            .w_offset = op.w_offset,
            .b_offset = op.b_offset,
            .skip_y_off = op.has_skip ? (y0[l] - y0[op.skip_layer]) : 0,
            .stride_u = 0,
            .stride_v = 0,
            .y_scale = 0.0f,
            .y_off = 0.0f,
            .uv_scale = 0.0f,
            .uv_off = 0.0f,
        };
        const VkPipeline pipe = pick_wino_pipeline(d, op);
        if (pipe != bound) {
            g.vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            bound = pipe;
        }
        gpu_push_buffers(g, cmd, d->pipeline_layout, bufs, 5);
        gpu_push_constants(g, cmd, d->pipeline_layout, &pc, sizeof(pc));
        const uint32_t gy_wino =
            d->wino_coopmat_amd
                ? (d->channels == 64 ? static_cast<uint32_t>((dst_h + 3) / 4)
                                     : static_cast<uint32_t>((dst_h + 7) / 8))
                : (d->wino_coopmat && d->channels == 96
                       ? static_cast<uint32_t>((dst_h + 11) / 12)
                       : (d->wino_t4 ? static_cast<uint32_t>((dst_h + 15) / 16)
                                     : static_cast<uint32_t>((dst_h + 7) / 8)));
        g.vk->vkCmdDispatch(cmd, gx_wino, gy_wino, 1);
        gpu_barrier(g, cmd);
    }
}

static std::string artcnn_ensure_wino_sec_cbs(ArtCnnData * d) {
    // Caller holds d->frame_lock (core) or ForeignSession's lock (foreign).
    if (!d->use_wino_sec_cb || d->wino_ops.empty() ||
        d->wino_cmd_pool != VK_NULL_HANDLE) {
        return {};
    }
    const GPUDevice & g = *d->exec_gpu;
    const int H = d->vi->height;
    const int L = d->num_layers;
    const size_t num_strips =
        static_cast<size_t>((H + d->strip_h - 1) / d->strip_h);

    std::vector<VkCommandBuffer> cbs(num_strips, VK_NULL_HANDLE);

    VkCommandPoolCreateInfo cpci {};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = g.queue_family;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (VkResult r = g.vk->vkCreateCommandPool(g.device, &cpci, nullptr, &pool);
        r != VK_SUCCESS) {
        return "vkCreateCommandPool failed: "s + vk_result_string(r);
    }

    VkCommandBufferAllocateInfo cbai {};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    cbai.commandBufferCount = static_cast<uint32_t>(num_strips);
    if (VkResult r =
            g.vk->vkAllocateCommandBuffers(g.device, &cbai, cbs.data());
        r != VK_SUCCESS) {
        g.vk->vkDestroyCommandPool(g.device, pool, nullptr);
        return "vkAllocateCommandBuffers failed: "s + vk_result_string(r);
    }

    VkCommandBufferInheritanceInfo inherit {};
    inherit.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    VkCommandBufferBeginInfo bi {};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    bi.pInheritanceInfo = &inherit;

    for (size_t s = 0; s < num_strips; ++s) {
        const int out_y0 = static_cast<int>(s) * d->strip_h;
        const int out_y1 = std::min(out_y0 + d->strip_h, H);
        std::vector<int> y0(L);
        std::vector<int> y1(L);
        compute_strip_bounds(H, L, out_y0, out_y1, y0, y1);

        if (VkResult r = g.vk->vkBeginCommandBuffer(cbs[s], &bi);
            r != VK_SUCCESS) {
            g.vk->vkDestroyCommandPool(g.device, pool, nullptr);
            return "vkBeginCommandBuffer(secondary) failed: "s +
                   vk_result_string(r);
        }
        record_wino_layers(d, cbs[s], d->scratch_bufs, y0, y1);
        if (VkResult r = g.vk->vkEndCommandBuffer(cbs[s]); r != VK_SUCCESS) {
            g.vk->vkDestroyCommandPool(g.device, pool, nullptr);
            return "vkEndCommandBuffer(secondary) failed: "s +
                   vk_result_string(r);
        }
    }

    d->wino_cmd_pool = pool;
    d->wino_sec_cbs = std::move(cbs);
    return {};
}

static void record_strip(const ArtCnnData * d, VkCommandBuffer cmd,
                         const StripPlanes & planes,
                         const std::array<VkBuffer, 4> & scratch, int out_y0,
                         int out_y1, VkCommandBuffer wino_sec_cb) {
    const GPUDevice & g = *d->exec_gpu;
    const int W = d->vi->width;
    const int H = d->vi->height;
    const int L = d->num_layers;

    std::vector<int> y0(L);
    std::vector<int> y1(L);
    compute_strip_bounds(H, L, out_y0, out_y1, y0, y1);

    const uint32_t gx_ft = static_cast<uint32_t>((W + 15) / 16);

    // Layer 0: ENTRY_FIRST (1 -> F) or ENTRY_FIRST_CHROMA (3 -> F)
    {
        const int h0 = y1[0] - y0[0];
        const ArtCnnPush pc {
            .width = W,
            .in_h = H,
            .stride = planes.src_stride[0],
            .y0 = y0[0],
            .dst_h = h0,
            .w_offset = d->first_w_offset,
            .b_offset = d->first_b_offset,
            .skip_y_off = 0,
            .stride_u = planes.src_stride[1],
            .stride_v = planes.src_stride[2],
            .y_scale = planes.range.y_fwd_scale,
            .y_off = planes.range.y_off,
            .uv_scale = planes.range.uv_fwd_scale,
            .uv_off = planes.range.uv_off,
        };
        g.vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                d->pipe_first);
        if (d->in_ch == 3) {
            const ForeignBufferSlice slices[6] {
                planes.src[0],
                planes.src[1],
                planes.src[2],
                { scratch[0], 0, VK_WHOLE_SIZE },
                { d->w_first_tail_buf, 0, VK_WHOLE_SIZE },
                { d->b_buf_handle, 0, VK_WHOLE_SIZE },
            };
            artcnn_push_slices(g, cmd, d->pipeline_layout, slices, 6);
        } else {
            const ForeignBufferSlice slices[4] {
                planes.src[0],
                { scratch[0], 0, VK_WHOLE_SIZE },
                { d->w_first_tail_buf, 0, VK_WHOLE_SIZE },
                { d->b_buf_handle, 0, VK_WHOLE_SIZE },
            };
            artcnn_push_slices(g, cmd, d->pipeline_layout, slices, 4);
        }
        gpu_push_constants(g, cmd, d->pipeline_layout, &pc, sizeof(pc));
        g.vk->vkCmdDispatch(cmd, gx_ft, static_cast<uint32_t>((h0 + 7) / 8), 1);
        gpu_barrier(g, cmd);
    }

    // Internal layers 1..L-2: ENTRY_WINO (F -> F). Executing the Winograd loop
    // from a secondary command buffer avoids an NVIDIA driver slow phase during
    // sustained runs; primary state is rebound for ENTRY_TAIL below.
    if (wino_sec_cb != VK_NULL_HANDLE) {
        g.vk->vkCmdExecuteCommands(cmd, 1, &wino_sec_cb);
    } else {
        record_wino_layers(d, cmd, scratch, y0, y1);
    }

    // Final layer L-1: ENTRY_TAIL* (2x, or 1x into up to three planes)
    {
        const int l = L - 1;
        const int in_slot = d->wino_ops.back().out_slot;
        const int in_h = y1[l - 1] - y0[l - 1];
        const int dst_h = y1[l] - y0[l];
        const ArtCnnPush pc {
            .width = W,
            .in_h = in_h,
            .stride = planes.dst_stride[0],
            .y0 = out_y0,
            .dst_h = dst_h,
            .w_offset = d->tail_w_offset,
            .b_offset = d->tail_b_offset,
            .skip_y_off = y0[l] - y0[l - 1],
            .stride_u = planes.dst_stride[1],
            .stride_v = planes.dst_stride[2],
            .y_scale = planes.range.y_inv_scale,
            .y_off = planes.range.y_off,
            .uv_scale = planes.range.uv_inv_scale,
            .uv_off = planes.range.uv_off,
        };
        g.vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                d->pipe_tail);
        if (d->scale == 1) {
            // Planes that it doesn't write still need some buffer.
            const ForeignBufferSlice any = planes.dst[first_out_plane(d)];
            const auto dst = [&](int p) {
                return planes.dst[p].buffer != VK_NULL_HANDLE ? planes.dst[p]
                                                              : any;
            };
            const ForeignBufferSlice slices[6] {
                { scratch[in_slot], 0, VK_WHOLE_SIZE },
                dst(1),
                dst(2),
                { d->w_first_tail_buf, 0, VK_WHOLE_SIZE },
                { d->b_buf_handle, 0, VK_WHOLE_SIZE },
                dst(0),
            };
            artcnn_push_slices(g, cmd, d->pipeline_layout, slices, 6);
        } else {
            const ForeignBufferSlice slices[4] {
                { scratch[in_slot], 0, VK_WHOLE_SIZE },
                planes.dst[0],
                { d->w_first_tail_buf, 0, VK_WHOLE_SIZE },
                { d->b_buf_handle, 0, VK_WHOLE_SIZE },
            };
            artcnn_push_slices(g, cmd, d->pipeline_layout, slices, 4);
        }
        gpu_push_constants(g, cmd, d->pipeline_layout, &pc, sizeof(pc));
        const uint32_t tail_gx =
            d->tail_coopmat ? static_cast<uint32_t>((W + 63) / 64) : gx_ft;
        const uint32_t tail_gy = d->tail_coopmat
                                     ? static_cast<uint32_t>((dst_h + 3) / 4)
                                     : static_cast<uint32_t>((dst_h + 7) / 8);
        g.vk->vkCmdDispatch(cmd, tail_gx, tail_gy, 1);
    }
}

// The output frame, or with flexible_output_prop one for each output plane.
using DstFrames = std::array<VSFrame *, 3>;

static bool artcnn_alloc_dst(const ArtCnnData * d, const VSFrame * src,
                             VSCore * core, const VSAPI * vsapi,
                             DstFrames & dst) {
    if (d->out_ch == 2 && d->flexible_prop.empty()) {
        const int pl[3] { 0, 1, 2 };
        const VSFrame * fr[3] { src, nullptr, nullptr };
        dst[0] = vsapi->newVideoFrame2(&d->vi_out.format, d->vi_out.width,
                                       d->vi_out.height, fr, pl, src, core);
        return dst[0] != nullptr;
    }
    const int count = d->flexible_prop.empty() ? 1 : num_out_planes(d);
    for (int i = 0; i < count; ++i) {
        dst[i] = d->gpu->api->newGPUVideoFrame(
            &d->vi_out.format, d->vi_out.width, d->vi_out.height, src, core);
        if (dst[i] == nullptr) {
            return false;
        }
    }
    return true;
}

// The frame and plane that the network's output `i` goes to.
static std::pair<VSFrame *, int>
artcnn_dst_plane(const ArtCnnData * d, const DstFrames & dst, int i) {
    if (!d->flexible_prop.empty()) {
        return { dst[i], 0 };
    }
    return { dst[0], first_out_plane(d) + i };
}

static std::string artcnn_fetch_dst_planes(const ArtCnnData * d,
                                           const DstFrames & dst,
                                           const VSAPI * vsapi,
                                           StripPlanes & planes) {
    for (int i = 0; i < num_out_planes(d); ++i) {
        const auto [frame, p] = artcnn_dst_plane(d, dst, i);
        VSVulkanPlaneInfo info {};
        if (d->gpu->api->getGPUPlane(frame, p, &info) != 0) {
            return "output plane " + std::to_string(i) + " is not on the GPU";
        }
        if (auto e = vsfeel_plane_range_error(info, *d->gpu, "output plane");
            !e.empty()) {
            return e;
        }
        planes.dst[first_out_plane(d) + i] = { info.buffer, 0, VK_WHOLE_SIZE };
        planes.dst_stride[first_out_plane(d) + i] =
            static_cast<int>(vsapi->getStride(frame, p) / d->elem_bytes);
    }
    return {};
}

static void artcnn_mark_writes(const ArtCnnData * d, VSGPUExecContext * ctx,
                               const DstFrames & dst) {
    for (int i = 0; i < num_out_planes(d); ++i) {
        const auto [frame, p] = artcnn_dst_plane(d, dst, i);
        d->gpu->api->gpuExecWritesPlane(ctx, frame, p);
    }
}

static const VSFrame * artcnn_wrap_output(const ArtCnnData * d, DstFrames & dst,
                                          VSCore * core, const VSAPI * vsapi) {
    if (d->flexible_prop.empty()) {
        return dst[0];
    }
    VSFrame * all = vsapi->copyFrame(dst[0], core);
    VSMap * props = vsapi->getFramePropertiesRW(all);
    for (int i = 0; i < num_out_planes(d); ++i) {
        const std::string key = d->flexible_prop + std::to_string(i);
        vsapi->mapConsumeFrame(props, key.c_str(), dst[i], maReplace);
    }
    return all;
}

static const VSFrame * VS_CC artcnnGetFrame(int n, int activationReason,
                                            void * instanceData, void **,
                                            VSFrameContext * frameCtx,
                                            VSCore * core,
                                            const VSAPI * vsapi) {
    auto * d = static_cast<ArtCnnData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        // Chroma models pass plane 0 (luma) through unchanged; on the foreign
        // device an exported input frame cannot be returned or shared back to
        // the core (VSVulkan4), so request a second reference for the copy.
        if (d->foreign && d->out_ch == 2 && d->flexible_prop.empty()) {
            vsapi->requestFrameFilter(n, d->node, frameCtx);
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    vsfeel_trace_frame_begin();

    const int H = d->vi->height;
    const int num_strips = (H + d->strip_h - 1) / d->strip_h;
    const int chunk_strips =
        d->strips_per_submit > 0 ? d->strips_per_submit : num_strips;
    const int num_chunks = (num_strips + chunk_strips - 1) / chunk_strips;

    if (d->foreign) {
        char err[512] {};
        const VSFrame * orig = nullptr;
        if (d->out_ch == 2 && d->flexible_prop.empty()) {
            orig =
                vsfeel_get_frame(vsapi, n, d->node, frameCtx, "Model",
                                 "failed to fetch source frame", d->gpu.get());
            if (!orig) {
                return nullptr;
            }
        }
        const VSFrame * src = d->gpu->api->getExportableFrameFilter(
            n, d->node, frameCtx, err, sizeof(err));
        if (!src) {
            if (orig) {
                vsapi->freeFrame(orig);
            }
            const std::string msg = "getExportableFrameFilter failed: "s + err;
            vsfeel_trace_error("Model", n, msg, d->gpu.get());
            vsapi->setFilterError(("Model: " + msg).c_str(), frameCtx);
            return nullptr;
        }
        const VSFrame * prop_src = orig ? orig : src;

        ForeignPlaneRef src_refs[3] {};
        StripPlanes planes {};
        planes.range = artcnn_u16_range(prop_src, vsapi);
        for (int p = 0; p < d->in_ch; ++p) {
            src_refs[p] = { src, p };
            planes.src_stride[p] =
                static_cast<int>(vsapi->getStride(src, p) / d->elem_bytes);
        }

        DstFrames dst {};
        const auto prepare_fn = [&](ForeignPlaneRef * dst_refs, int & dst_count,
                                    int & out_chunks) -> std::string {
            if (!artcnn_alloc_dst(d, prop_src, core, vsapi, dst)) {
                return "failed to allocate output frame";
            }
            const int out_n = num_out_planes(d);
            for (int i = 0; i < out_n; ++i) {
                const auto [frame, p] = artcnn_dst_plane(d, dst, i);
                dst_refs[i] = { frame, p };
                planes.dst_stride[first_out_plane(d) + i] = static_cast<int>(
                    vsapi->getStride(frame, p) / d->elem_bytes);
            }
            dst_count = out_n;
            out_chunks = num_chunks;
            if (auto e = artcnn_make_scratch(d, core); !e.empty()) {
                return e;
            }
            return artcnn_ensure_wino_sec_cbs(d);
        };
        const auto record_fn = [&](VkCommandBuffer cmd, int chunk_idx,
                                   const ForeignBufferSlice * src_slices,
                                   const ForeignBufferSlice * dst_slices) {
            for (int p = 0; p < d->in_ch; ++p) {
                planes.src[p] = src_slices[p];
            }
            for (int i = 0; i < num_out_planes(d); ++i) {
                planes.dst[first_out_plane(d) + i] = dst_slices[i];
            }
            const int s0 = chunk_idx * chunk_strips;
            const int s1 = std::min(s0 + chunk_strips, num_strips);
            artcnn_scratch_barrier(*d->exec_gpu, cmd);
            for (int s = s0; s < s1; ++s) {
                if (s > s0) {
                    artcnn_scratch_barrier(*d->exec_gpu, cmd);
                }
                const int out_y0 = s * d->strip_h;
                const int out_y1 = std::min(out_y0 + d->strip_h, H);
                const VkCommandBuffer sec_cb =
                    (static_cast<size_t>(s) < d->wino_sec_cbs.size())
                        ? d->wino_sec_cbs[static_cast<size_t>(s)]
                        : VK_NULL_HANDLE;
                record_strip(d, cmd, planes, d->scratch_bufs, out_y0, out_y1,
                             sec_cb);
            }
        };

        if (auto e = d->foreign->run_frame(core, src_refs, d->in_ch, prepare_fn,
                                           record_fn);
            !e.empty()) {
            vsapi->freeFrame(src);
            if (orig) {
                vsapi->freeFrame(orig);
            }
            for (VSFrame * frame : dst) {
                vsapi->freeFrame(frame);
            }
            vsfeel_trace_error("Model", n, e, d->gpu.get());
            vsapi->setFilterError(("Model: " + e).c_str(), frameCtx);
            return nullptr;
        }
        vsapi->freeFrame(src);
        if (orig) {
            vsapi->freeFrame(orig);
        }
        return artcnn_wrap_output(d, dst, core, vsapi);
    }

    const VSFrame * src =
        vsfeel_get_frame(vsapi, n, d->node, frameCtx, "Model",
                         "failed to fetch source frame", d->gpu.get());
    if (!src) {
        return nullptr;
    }

    char err[512] {};
    StripPlanes planes {};
    planes.range = artcnn_u16_range(src, vsapi);
    for (int p = 0; p < d->in_ch; ++p) {
        VSVulkanPlaneInfo in_info {};
        if (d->gpu->api->getGPUPlane(src, p, &in_info) != 0) {
            vsapi->freeFrame(src);
            const std::string msg =
                "source plane " + std::to_string(p) + " is not on the GPU";
            vsfeel_trace_error("Model", n, msg, d->gpu.get());
            vsapi->setFilterError(("Model: " + msg).c_str(), frameCtx);
            return nullptr;
        }
        if (auto e = vsfeel_plane_range_error(in_info, *d->gpu, "input plane");
            !e.empty()) {
            vsapi->freeFrame(src);
            vsfeel_trace_error("Model", n, e, d->gpu.get());
            vsapi->setFilterError(("Model: " + e).c_str(), frameCtx);
            return nullptr;
        }
        planes.src[p] = { in_info.buffer, 0, VK_WHOLE_SIZE };
        planes.src_stride[p] =
            static_cast<int>(vsapi->getStride(src, p) / d->elem_bytes);
    }

    // Serialize submissions on the single compute pool so frames share one set
    // of scratch tensors instead of allocating per-frame/per-chunk scratch.
    // Waiting on the oldest in-flight slot before allocating dst bounds live
    // output frames under high concurrency while keeping 2 frames pipelined.
    std::lock_guard<std::mutex> turn(d->frame_lock);
    const uint64_t wait_val = d->inflight_val[d->inflight_idx];
    if (wait_val != 0) {
        const int drain =
            d->gpu->api->gpuExecWaitValue(d->pool, wait_val, err, sizeof(err));
        if (drain != gdDrained) {
            vsapi->freeFrame(src);
            const std::string msg = "gpuExecWaitValue failed: "s + err;
            vsfeel_trace_error("Model", n, msg, d->gpu.get());
            vsapi->setFilterError(("Model: " + msg).c_str(), frameCtx);
            return nullptr;
        }
    }

    DstFrames dst {};
    auto fail = [&](const std::string & msg) -> const VSFrame * {
        vsapi->freeFrame(src);
        for (VSFrame * frame : dst) {
            vsapi->freeFrame(frame);
        }
        vsfeel_trace_error("Model", n, msg, d->gpu.get());
        vsapi->setFilterError(("Model: " + msg).c_str(), frameCtx);
        return nullptr;
    };

    if (!artcnn_alloc_dst(d, src, core, vsapi, dst)) {
        return fail("failed to allocate output frame");
    }

    if (auto e = artcnn_fetch_dst_planes(d, dst, vsapi, planes); !e.empty()) {
        return fail(e);
    }

    if (auto e = artcnn_make_scratch(d, core); !e.empty()) {
        return fail(e);
    }
    if (auto e = artcnn_ensure_wino_sec_cbs(d); !e.empty()) {
        return fail(e);
    }

    uint64_t last_signaled = 0;
    for (int s0 = 0; s0 < num_strips; s0 += chunk_strips) {
        const int s1 = std::min(s0 + chunk_strips, num_strips);

        VSGPUExecContext * ctx =
            d->gpu->api->gpuExecAcquire(d->pool, err, sizeof(err));
        if (!ctx) {
            return fail("gpuExecAcquire failed: "s + err);
        }

        d->gpu->api->gpuExecReadsFrame(ctx, src);
        artcnn_mark_writes(d, ctx, dst);

        VkCommandBuffer cmd = d->gpu->api->gpuExecCommandBuffer(ctx);
        artcnn_scratch_barrier(*d->gpu, cmd);

        for (int s = s0; s < s1; ++s) {
            if (s > s0) {
                artcnn_scratch_barrier(*d->gpu, cmd);
            }
            const int out_y0 = s * d->strip_h;
            const int out_y1 = std::min(out_y0 + d->strip_h, H);
            const VkCommandBuffer sec_cb =
                (static_cast<size_t>(s) < d->wino_sec_cbs.size())
                    ? d->wino_sec_cbs[static_cast<size_t>(s)]
                    : VK_NULL_HANDLE;
            record_strip(d, cmd, planes, d->scratch_bufs, out_y0, out_y1,
                         sec_cb);
        }

        uint64_t signaled = 0;
        if (d->gpu->api->gpuExecSubmit(ctx, &signaled, err, sizeof(err)) != 0) {
            return fail("gpuExecSubmit failed: "s + err);
        }
        last_signaled = signaled;
    }

    if (last_signaled != 0) {
        d->inflight_val[d->inflight_idx] = last_signaled;
        d->inflight_idx = (d->inflight_idx + 1) % ArtCnnData::kMaxInflight;
    }

    vsapi->freeFrame(src);
    return artcnn_wrap_output(d, dst, core, vsapi);
}

static void VS_CC artcnnCreate(const VSMap * in, VSMap * out, void *,
                               VSCore * core, const VSAPI * vsapi) {
    auto d = std::make_unique<ArtCnnData>();

    auto set_error = [&](const std::string & msg) {
        vsfeel_trace_error("Model", -1, msg, d->gpu.get());
        vsapi->mapSetError(out, ("Model: " + msg).c_str());
        artcnnFree(d.release(), core, vsapi);
    };

    if (vsapi->mapNumElements(in, "clips") != 1) {
        return set_error("ArtCNN's networks take exactly one clip.");
    }
    d->node = vsapi->mapGetNode(in, "clips", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    RawModel model;
    const char * path = vsapi->mapGetData(in, "network_path", 0, nullptr);
    if (auto e = read_onnx_file(path, model); !e.empty()) {
        return set_error("can't run '"s + path + "': " + e +
                         ". Only ArtCNN's networks are supported.");
    }

    d->arch = model.arch;
    d->channels = static_cast<int>(model.channels);
    d->num_layers = static_cast<int>(model.layers.size());
    d->in_ch = static_cast<int>(model.in_ch);
    d->out_ch = static_cast<int>(model.out_ch);
    d->scale = static_cast<int>(model.scale);
    d->num_scratch = (d->arch == 0) ? 3 : 4;

    if (!vsh::isConstantVideoFormat(d->vi)) {
        return set_error("only constant format input is supported.");
    }
    const VSVideoFormat & fmt = d->vi->format;
    if (d->in_ch == 1 && fmt.colorFamily != cfGray) {
        return set_error("this network needs a GRAY clip.");
    }
    if (d->in_ch == 3 &&
        (fmt.numPlanes != 3 || fmt.subSamplingW != 0 || fmt.subSamplingH != 0 ||
         (d->out_ch == 2 && fmt.colorFamily != cfYUV))) {
        return set_error(d->out_ch == 2
                             ? "this network needs a YUV444 clip."
                             : "this network needs an RGB or YUV444 clip.");
    }
    int io_idx = -1;
    if (fmt.sampleType == stInteger && fmt.bitsPerSample == 16) {
        io_idx = 0;
    } else if (fmt.sampleType == stFloat) {
        io_idx = fmt.bitsPerSample == 16 ? 1 : 2;
    } else {
        return set_error("only 16-bit integer, half float, and 32-bit float "
                         "clips are supported.");
    }
    d->elem_bytes = fmt.bytesPerSample;

    // Strips already give the picture of the whole frame, without seams, so
    // tiles would change nothing. Only refuse what vs-mlrt's plugins refuse.
    for (int i = 0; i < 2; ++i) {
        const auto arg = [&](const char * name, int64_t otherwise) {
            const int given = vsapi->mapNumElements(in, name);
            return given < 1 ? otherwise
                             : vsapi->mapGetInt(
                                   in, name, std::min(i, given - 1), nullptr);
        };
        const int64_t size = i == 0 ? d->vi->width : d->vi->height;
        const int64_t tile = arg("tilesize", size);
        const int64_t overlap = arg("overlap", 0);
        if (tile < 1 || tile > size || overlap < 0 ||
            overlap > (tile - 1) / 2) {
            return set_error("tilesize must be from 1 to the clip's size and "
                             "more than twice the overlap.");
        }
    }

    int err_flag = 0;
    const char * prop =
        vsapi->mapGetData(in, "flexible_output_prop", 0, &err_flag);
    if (err_flag == 0) {
        d->flexible_prop = prop;
    }

    if (d->vi->width <= 0 || d->vi->height <= 0 ||
        d->vi->width > INT_MAX / d->scale ||
        d->vi->height > INT_MAX / d->scale) {
        return set_error("input dimensions out of range.");
    }

    d->vi_out = *d->vi;
    d->vi_out.width = d->vi->width * d->scale;
    d->vi_out.height = d->vi->height * d->scale;
    if (!d->flexible_prop.empty()) {
        vsapi->queryVideoFormat(&d->vi_out.format, cfGray, fmt.sampleType,
                                fmt.bitsPerSample, 0, 0, core);
    }

    const int f_idx = std::min(d->channels / 32, 3); // 16, 32, 64, 96
    const int f8 = d->channels / 8;
    const int f4 = d->channels / 4;

    {
        auto dev_res = get_gpu_device(core, vsapi);
        if (std::holds_alternative<std::string>(dev_res)) {
            return set_error(std::get<std::string>(dev_res));
        }
        d->gpu = std::move(std::get<std::shared_ptr<GPUDevice>>(dev_res));
    }

    if (!d->gpu->has_subgroup_ops(VK_SUBGROUP_FEATURE_BASIC_BIT |
                                  VK_SUBGROUP_FEATURE_BALLOT_BIT) ||
        d->gpu->max_subgroup_size > 64) {
        return set_error(
            "device cannot run ArtCNN (needs subgroup basic+ballot and "
            "subgroup size <= 64).");
    }

    if (auto e = vsfeel_plane_range_error(
            static_cast<VkDeviceSize>(d->vi->width), d->vi->height,
            d->elem_bytes, *d->gpu, "input plane");
        !e.empty()) {
        return set_error(e);
    }
    if (auto e = vsfeel_plane_range_error(
            static_cast<VkDeviceSize>(d->vi_out.width), d->vi_out.height,
            d->elem_bytes, *d->gpu, "output plane");
        !e.empty()) {
        return set_error(e);
    }

    if (!d->gpu->feat_shader_rte_float16) {
        return set_error("device cannot run ArtCNN (needs "
                         "shaderRoundingModeRTEFloat16).");
    }

    const auto tuning = vsfeel_tuning(*d->gpu);
    d->fp16_acc =
        d->gpu->feat_shader_float16 && d->gpu->feat_shader_rte_float16;

    d->exec_gpu = d->gpu.get();

    uint32_t coopmat_sg_size = 0;
    uint32_t tail_cm_sg_size = 0;
    // NVIDIA drivers below 615 miscompile Turing cooperative-matrix Winograd (ggml-org/llama.cpp#19075).
    constexpr uint32_t kTuringMinCoopMatDriver = 615;
    const bool turing_old_driver =
        vsfeel_is_nvidia(*d->gpu) &&
        vsfeel_limit_u32("VSFEEL_LIMIT_WARPS_PER_SM", d->gpu->warps_per_sm) ==
            32 &&
        vsfeel_nvidia_driver_major(*d->gpu) < kTuringMinCoopMatDriver;
    const bool want_coopmat =
        !turing_old_driver &&
        env_flag_or("VSFEEL_ARTCNN_COOPMAT", tuning.artcnn_coopmat);
    const bool want_coopmat_amd =
        env_flag_or("VSFEEL_ARTCNN_COOPMAT_AMD", tuning.artcnn_coopmat_amd);
    if (want_coopmat && d->fp16_acc && d->gpu->compute_full_subgroups) {
        const GpuWorkgroup & cm_wg = kWinoCmShaders[f_idx].workgroup;
        const GpuWorkgroup & amd_wg = kWinoCmAmdShaders[f_idx].workgroup;
        std::string foreign_reason;
        auto fdev = ForeignDevice::acquire(core, *d->gpu, kForeignCoopMat,
                                           foreign_reason);
        const bool use_amd =
            fdev && want_coopmat_amd && fdev->has_coopmat_16x16x16_fp32() &&
            fdev->gpu().limits.maxComputeSharedMemorySize >=
                amd_wg.shared_bytes &&
            fdev->gpu().limits.maxComputeWorkGroupInvocations >=
                amd_wg.x * amd_wg.y &&
            fdev->gpu().limits.maxComputeWorkGroupSize[0] >= amd_wg.x &&
            fdev->gpu().resolve_subgroup_size(64, amd_wg.x * amd_wg.y,
                                              coopmat_sg_size);
        const bool use_nv =
            fdev && !use_amd && fdev->has_coopmat_16x16x16_fp16() &&
            fdev->gpu().limits.maxComputeSharedMemorySize >=
                cm_wg.shared_bytes &&
            fdev->gpu().resolve_subgroup_size(32, cm_wg.x * cm_wg.y,
                                              coopmat_sg_size);
        if (use_amd || use_nv) {
            d->foreign = ForeignSession::create(std::move(fdev), core, *d->gpu,
                                                ArtCnnData::kMaxInflight,
                                                foreign_reason);
            if (d->foreign) {
                d->exec_gpu = &d->foreign->gpu();
                d->wino_coopmat = true;
                d->wino_coopmat_amd = use_amd;
                if (d->scale == 2 && !use_amd &&
                    d->foreign->device().has_coopmat_16x8x16_fp32() &&
                    d->exec_gpu->resolve_subgroup_size(32, 128u,
                                                       tail_cm_sg_size)) {
                    d->tail_coopmat = true;
                }
            }
        }
        if (!d->foreign && vsfeel_debug_enabled()) {
            std::fprintf(
                stderr,
                "[vsfeel] Model: foreign device unavailable (%s); falling back "
                "to core device\n",
                foreign_reason.empty() ? "unsupported matrix shape/subgroup"
                                       : foreign_reason.c_str());
        }
    }

    const int default_tiles = (d->channels == 32 && tuning.artcnn_wino_t4_f32)
                                  ? 4
                                  : (tuning.artcnn_wino_t2 ? 2 : 1);
    const int req_tiles = env_int("VSFEEL_ARTCNN_TILES", default_tiles);
    d->wino_t4 =
        !d->wino_coopmat && d->fp16_acc && d->channels == 32 && req_tiles >= 4;
    d->wino_t2 =
        !d->wino_coopmat && !d->wino_t4 && d->fp16_acc && req_tiles >= 2;

    const int nwaves = (d->wino_t2 || d->wino_t4 || d->channels < 32)
                           ? d->channels / 8
                           : std::max(4, d->channels / 16);
    const int tm = d->channels / nwaves;
    const int mg_count = tm / 8;

    // Strip height keeps intermediate tensors in cache on small C models and
    // keeps each submission of a larger one short: tuning.artcnn_large_strip_px
    // input pixels up to R8F64 (<= 64 ch, cost < 2),
    // tuning.artcnn_f96_coopmat_strip_px for 96-channel cooperative-matrix
    // models, and 1920 * 544 / (cost / 2) for heavier plain networks such as
    // plain R16F96.
    const bool small = d->arch == 0 && d->channels <= 32;
    const int cost = d->num_layers * d->channels * d->channels / (27 * 64 * 64);
    const int base_strip_px =
        (cost < 2 && d->channels <= 64 &&
         (d->wino_coopmat || !tuning.artcnn_large_strip_coopmat_only))
            ? tuning.artcnn_large_strip_px
            : (1920 * 544);
    const int target_strip_px = (d->wino_coopmat && d->channels == 96)
                                    ? tuning.artcnn_f96_coopmat_strip_px
                                    : (base_strip_px / std::max(1, cost / 2));
    int default_strip =
        std::max(64, ((target_strip_px / std::max(1, d->vi->width)) + 7) & ~7);
    if (small) {
        default_strip = d->channels == 16
                            ? tuning.artcnn_c4f16_strip_h
                            : ((d->wino_coopmat && !d->wino_coopmat_amd)
                                   ? 0
                                   : tuning.artcnn_c4f32_strip_h);
    }
    const int req_strip = env_int("VSFEEL_ARTCNN_STRIP_H", default_strip);
    if (req_strip <= 0 || req_strip >= d->vi->height) {
        d->strip_h = d->vi->height;
    } else {
        const int64_t rounded =
            (static_cast<int64_t>(req_strip) + 7) & ~int64_t { 7 };
        d->strip_h =
            static_cast<int>(std::min<int64_t>(rounded, d->vi->height));
    }

    d->strips_per_submit = small ? 0 : 1;
    d->use_wino_sec_cb =
        env_flag_or("VSFEEL_ARTCNN_SEC_CB", tuning.artcnn_sec_cb);

    // Size per-strip scratch tensors and shrink strip_h if needed for device
    // range or VRAM allowance.
    const VkDeviceSize row_bytes = static_cast<VkDeviceSize>(d->vi->width) *
                                   d->channels * sizeof(uint16_t);
    const int64_t halo_rows = 2 * static_cast<int64_t>(d->num_layers - 1) + 2;
    const VkDeviceSize vram_limit = vsfeel_vram_limit(*d->gpu, core);

    auto calc_tensor_bytes = [&](int sh) -> VkDeviceSize {
        const int64_t max_h0 = std::min<int64_t>(
            d->vi->height, static_cast<int64_t>(sh) + halo_rows);
        return align32(static_cast<VkDeviceSize>(max_h0) * row_bytes);
    };

    d->tensor_bytes = calc_tensor_bytes(d->strip_h);
    while (d->strip_h > 8 &&
           (d->tensor_bytes > d->gpu->limits.maxStorageBufferRange ||
            (vram_limit > 0 &&
             d->tensor_bytes * d->num_scratch > vram_limit / 8))) {
        d->strip_h = std::max(8, ((d->strip_h / 2) + 7) & ~7);
        d->tensor_bytes = calc_tensor_bytes(d->strip_h);
    }
    if (auto e = vsfeel_frame_scratch_error(d->tensor_bytes, *d->gpu,
                                            "intermediate tensor");
        !e.empty()) {
        return set_error(e);
    }

    // Check 2D dispatch grid bounds.
    const int64_t max_h0 = std::min<int64_t>(
        d->vi->height, static_cast<int64_t>(d->strip_h) + halo_rows);
    const uint64_t max_gx = (static_cast<uint64_t>(d->vi->width) + 15) / 16;
    const uint64_t max_gy =
        (d->tail_coopmat || (d->wino_coopmat_amd && d->channels == 64))
            ? (static_cast<uint64_t>(max_h0) + 3) / 4
            : (static_cast<uint64_t>(max_h0) + 7) / 8;
    if (max_gx > d->gpu->limits.maxComputeWorkGroupCount[0] ||
        max_gy > d->gpu->limits.maxComputeWorkGroupCount[1]) {
        return set_error("frame dimensions exceed device compute grid limits.");
    }

    // Build device-local weight & bias blobs and layer execution schedule.
    std::vector<float> ft_weights;  // vec4-aligned floats (first + tail)
    std::vector<uint32_t> wino_u32; // uvec4-aligned uint32s (packed half2)
    std::vector<float> biases;      // vec4-aligned floats

    auto push_bias = [&](const std::vector<float> & b) -> int32_t {
        const int32_t off = static_cast<int32_t>(biases.size() / 4);
        biases.insert(biases.end(), b.begin(), b.end());
        while ((biases.size() % 4) != 0) {
            biases.push_back(0.0f);
        }
        return off;
    };

    // Layer 0 (ENTRY_FIRST or ENTRY_FIRST_CHROMA):
    // layout [ic=0..in_ch-1][k=0..8][out_ch=0..F-1]
    {
        const RawLayer & l0 = model.layers[0];
        d->first_w_offset = static_cast<int32_t>(ft_weights.size() / 4);
        d->first_b_offset = push_bias(l0.bias);
        const size_t base = ft_weights.size();
        ft_weights.resize(
            base + static_cast<size_t>(d->in_ch * 9 * d->channels), 0.0f);
        for (int ic = 0; ic < d->in_ch; ++ic) {
            for (int k = 0; k < 9; ++k) {
                for (int oc = 0; oc < d->channels; ++oc) {
                    ft_weights[base + static_cast<size_t>(
                                          (ic * 9 + k) * f4 * 4 + oc)] =
                        l0.weights[(static_cast<size_t>(oc) * d->in_ch + ic) *
                                       9 +
                                   k];
                }
            }
        }
    }

    // Internal layers 1..L-2 (ENTRY_WINO)
    const int num_wino = d->num_layers - 2;
    const size_t uvec4_per_layer =
        static_cast<size_t>(2) * d->channels * d->channels;
    wino_u32.resize(static_cast<size_t>(num_wino) * uvec4_per_layer * 4, 0u);

    auto pack_wino_layer = [&](int layer_idx) -> int32_t {
        const RawLayer & layer = model.layers[layer_idx];
        const int wino_i = layer_idx - 1;
        const size_t base_uvec4 = static_cast<size_t>(wino_i) * uvec4_per_layer;
        const int F = d->channels;

        // Precompute U[oc][ic][16] for this layer.
        std::vector<float> U(static_cast<size_t>(F) * F * 16);
        for (int oc = 0; oc < F; ++oc) {
            for (int ic = 0; ic < F; ++ic) {
                const float * g =
                    &layer.weights[(static_cast<size_t>(oc) * F + ic) * 9];
                winograd_transform_3x3(
                    g, &U[(static_cast<size_t>(oc) * F + ic) * 16]);
            }
        }

        if (d->wino_coopmat_amd) {
            // Pack [kb][wpi][cb][wp_local][ko=0..15][ci=0..15] of fp16 for
            // direct global RowMajor 16x16 coopMatLoad of A = U.
            const int f16_blks = F / 16;
            const size_t base_u32 = base_uvec4 * 4;
            for (int kb = 0; kb < f16_blks; ++kb) {
                for (int wpi = 0; wpi < 4; ++wpi) {
                    for (int cb = 0; cb < f16_blks; ++cb) {
                        for (int wp_local = 0; wp_local < 4; ++wp_local) {
                            const int p = wpi * 4 + wp_local;
                            const size_t mat_u32 =
                                base_u32 +
                                static_cast<size_t>(
                                    (((kb * 4 + wpi) * f16_blks + cb) * 4 +
                                     wp_local) *
                                    128);
                            for (int ko = 0; ko < 16; ++ko) {
                                const int oc = kb * 16 + ko;
                                for (int ci_pair = 0; ci_pair < 8; ++ci_pair) {
                                    const int ic0 = cb * 16 + ci_pair * 2;
                                    const float v0 =
                                        U[(static_cast<size_t>(oc) * F + ic0) *
                                              16 +
                                          p];
                                    const float v1 =
                                        U[(static_cast<size_t>(oc) * F +
                                           (ic0 + 1)) *
                                              16 +
                                          p];
                                    wino_u32[mat_u32 + static_cast<size_t>(
                                                           ko * 8 + ci_pair)] =
                                        pack_half2(v0, v1);
                                }
                            }
                        }
                    }
                }
            }
            return static_cast<int32_t>(base_uvec4);
        }

        if (d->wino_coopmat) {
            // Pack into [cb16][r=0..3][oc=0..F-1][q=0..3][k_u4=0..1] of uvec4
            // (column-major 16x16 FP16 matrix B[k][n] = U[oc][cb16*16+k][r*4+q]
            // staged once per workgroup into padded shared memory).
            const int f16_blks = F / 16;
            for (int cb16 = 0; cb16 < f16_blks; ++cb16) {
                for (int r = 0; r < 4; ++r) {
                    const size_t step_uvec4 =
                        base_uvec4 +
                        static_cast<size_t>((cb16 * 4 + r) * F * 8);
                    for (int oc = 0; oc < F; ++oc) {
                        for (int q = 0; q < 4; ++q) {
                            const int p = r * 4 + q;
                            for (int k_u4 = 0; k_u4 < 2; ++k_u4) {
                                const size_t idx_uvec4 =
                                    step_uvec4 +
                                    static_cast<size_t>(oc * 8 + q * 2 + k_u4);
                                uint32_t * dst_u4 = &wino_u32[idx_uvec4 * 4];
                                for (int pair = 0; pair < 4; ++pair) {
                                    const int ic0 =
                                        cb16 * 16 + k_u4 * 8 + pair * 2;
                                    const float v0 =
                                        U[(static_cast<size_t>(oc) * F + ic0) *
                                              16 +
                                          p];
                                    const float v1 =
                                        U[(static_cast<size_t>(oc) * F +
                                           (ic0 + 1)) *
                                              16 +
                                          p];
                                    dst_u4[pair] = pack_half2(v0, v1);
                                }
                            }
                        }
                    }
                }
            }
            return static_cast<int32_t>(base_uvec4);
        }

        // Pack into [cb_blk][p][w][c][mg] of uvec4 (8 halfs = 4 uint32s).
        for (int cb_blk = 0; cb_blk < f8; ++cb_blk) {
            for (int p = 0; p < 16; ++p) {
                for (int w = 0; w < nwaves; ++w) {
                    for (int c = 0; c < 8; ++c) {
                        const int ic = cb_blk * 8 + c;
                        for (int mg = 0; mg < mg_count; ++mg) {
                            const int oc0 = w * tm + mg * 8;
                            const size_t idx_uvec4 =
                                base_uvec4 +
                                static_cast<size_t>(
                                    (((cb_blk * 16 + p) * nwaves + w) * 8 + c) *
                                        mg_count +
                                    mg);
                            uint32_t * dst_u4 = &wino_u32[idx_uvec4 * 4];
                            for (int pair = 0; pair < 4; ++pair) {
                                const float v0 =
                                    U[(static_cast<size_t>(oc0 + pair * 2) * F +
                                       ic) *
                                          16 +
                                      p];
                                const float v1 =
                                    U[(static_cast<size_t>(oc0 + pair * 2 + 1) *
                                           F +
                                       ic) *
                                          16 +
                                      p];
                                dst_u4[pair] = pack_half2(v0, v1);
                            }
                        }
                    }
                }
            }
        }
        return static_cast<int32_t>(base_uvec4);
    };

    if (d->arch == 0) {
        // C architecture: Conv0 -> skip0(0), Conv1..4 ReLU, Conv5 + skip0
        int in_slot = 0;
        int out_slot = 1;
        for (int l = 1; l <= d->num_layers - 2; ++l) {
            const bool is_last_internal = (l == d->num_layers - 2);
            LayerOp op;
            op.layer_idx = l;
            op.in_slot = in_slot;
            op.out_slot = out_slot;
            op.act_mode = is_last_internal ? 0 : 1; // ReLU on Conv1..4
            op.has_skip = is_last_internal;
            op.skip_slot = is_last_internal ? 0 : -1;
            op.skip_layer = 0;
            op.w_offset = pack_wino_layer(l);
            op.b_offset = push_bias(model.layers[l].bias);
            d->wino_ops.push_back(op);
            in_slot = out_slot;
            out_slot = (out_slot == 1) ? 2 : 1;
        }
    } else {
        // R architecture: Conv0 -> skip0(0), N residual blocks (3 convs each),
        // then Conv(3N+1) + skip0.
        // Scratch slots: 0 = skip0, {1, 2, 3} = rotating {cur, t1, t2}.
        int cur_slot = 0;
        int cur_layer = 0;
        int t1 = 1;
        int t2 = 2;
        int t3 = 3;

        for (uint32_t b = 0; b < model.num_blocks; ++b) {
            const int l1 = static_cast<int>(b * 3 + 1);
            const int l2 = l1 + 1;
            const int l3 = l1 + 2;

            // Conv 1 of block: cur -> t1 (SiLU)
            {
                LayerOp op;
                op.layer_idx = l1;
                op.in_slot = cur_slot;
                op.out_slot = t1;
                op.act_mode = 2;
                op.w_offset = pack_wino_layer(l1);
                op.b_offset = push_bias(model.layers[l1].bias);
                d->wino_ops.push_back(op);
            }
            // Conv 2 of block: t1 -> t2 (SiLU)
            {
                LayerOp op;
                op.layer_idx = l2;
                op.in_slot = t1;
                op.out_slot = t2;
                op.act_mode = 2;
                op.w_offset = pack_wino_layer(l2);
                op.b_offset = push_bias(model.layers[l2].bias);
                d->wino_ops.push_back(op);
            }
            // Conv 3 of block: t2 + cur -> out (linear + residual add)
            {
                const int out_slot = (b == 0) ? t3 : t1;
                LayerOp op;
                op.layer_idx = l3;
                op.in_slot = t2;
                op.out_slot = out_slot;
                op.act_mode = 0;
                op.has_skip = true;
                op.skip_slot = cur_slot;
                op.skip_layer = cur_layer;
                op.w_offset = pack_wino_layer(l3);
                op.b_offset = push_bias(model.layers[l3].bias);
                d->wino_ops.push_back(op);

                if (b == 0) {
                    // cur becomes t3(3); t1(1) and t2(2) remain free.
                    cur_slot = t3;
                } else {
                    // cur becomes out_slot(t1); old cur becomes free t1.
                    std::swap(cur_slot, t1);
                }
                cur_layer = l3;
            }
        }

        // Final internal conv: cur + skip0(0) -> t1 (linear + long skip)
        {
            const int l_final = d->num_layers - 2;
            LayerOp op;
            op.layer_idx = l_final;
            op.in_slot = cur_slot;
            op.out_slot = t1;
            op.act_mode = 0;
            op.has_skip = true;
            op.skip_slot = 0;
            op.skip_layer = 0;
            op.w_offset = pack_wino_layer(l_final);
            op.b_offset = push_bias(model.layers[l_final].bias);
            d->wino_ops.push_back(op);
        }
    }

    // Final layer (ENTRY_TAIL or ENTRY_TAIL_COOPMAT)
    {
        const RawLayer & l_tail = model.layers[d->num_layers - 1];
        d->tail_w_offset = static_cast<int32_t>(ft_weights.size() / 4);
        d->tail_b_offset = push_bias(l_tail.bias);
        const size_t base = ft_weights.size();
        if (d->tail_coopmat) {
            // Pack [cb16][oc=0..7][tap=0..8][k_u4=0..1] of uvec4 (half2),
            // padding oc=4..7 with zero for 16x8x16 cooperative matrix B.
            const size_t n_uvec4 = static_cast<size_t>(d->channels / 16) * 144;
            std::vector<uint32_t> tail_u32(n_uvec4 * 4, 0u);
            for (int cb16 = 0; cb16 < d->channels / 16; ++cb16) {
                for (int oc = 0; oc < 4; ++oc) {
                    for (int tap = 0; tap < 9; ++tap) {
                        for (int k_u4 = 0; k_u4 < 2; ++k_u4) {
                            const size_t idx_uvec4 =
                                static_cast<size_t>(cb16) * 144 +
                                static_cast<size_t>(oc) * 18 +
                                static_cast<size_t>(tap) * 2 +
                                static_cast<size_t>(k_u4);
                            uint32_t * dst_u4 = &tail_u32[idx_uvec4 * 4];
                            for (int pair = 0; pair < 4; ++pair) {
                                const int ic0 = cb16 * 16 + k_u4 * 8 + pair * 2;
                                const float v0 =
                                    l_tail.weights[(static_cast<size_t>(oc) *
                                                        d->channels +
                                                    ic0) *
                                                       9 +
                                                   tap];
                                const float v1 =
                                    l_tail.weights[(static_cast<size_t>(oc) *
                                                        d->channels +
                                                    (ic0 + 1)) *
                                                       9 +
                                                   tap];
                                dst_u4[pair] = pack_half2(v0, v1);
                            }
                        }
                    }
                }
            }
            ft_weights.resize(base + tail_u32.size(), 0.0f);
            std::memcpy(&ft_weights[base], tail_u32.data(),
                        tail_u32.size() * sizeof(uint32_t));
        } else {
            // Layout [cb16][k=0..8][ci=0..15] of vec4 (oc=0..out_ch-1, padded
            // to 4 with zero for chroma's 2 output channels).
            ft_weights.resize(base + static_cast<size_t>(9 * d->channels * 4),
                              0.0f);
            for (int cb16 = 0; cb16 < d->channels / 16; ++cb16) {
                for (int k = 0; k < 9; ++k) {
                    for (int ci = 0; ci < 16; ++ci) {
                        const int ic = cb16 * 16 + ci;
                        const size_t dst_off =
                            base +
                            static_cast<size_t>(((cb16 * 9 + k) * 16 + ci) * 4);
                        for (int oc = 0; oc < d->out_ch; ++oc) {
                            ft_weights[dst_off + oc] =
                                l_tail.weights[(static_cast<size_t>(oc) *
                                                    d->channels +
                                                ic) *
                                                   9 +
                                               k];
                        }
                    }
                }
            }
        }
    }

    // Descriptor set layout (6 storage bindings for ENTRY_FIRST_CHROMA),
    // pipeline layout, exec pool (core) or foreign session, and static tables.
    {
        auto res = gpu_push_set_layout(*d->exec_gpu, 6);
        if (std::holds_alternative<std::string>(res)) {
            return set_error(std::get<std::string>(res));
        }
        d->set_layout = std::get<VkDescriptorSetLayout>(res);
    }
    {
        auto res = gpu_pipeline_layout(*d->exec_gpu, d->set_layout,
                                       sizeof(ArtCnnPush));
        if (std::holds_alternative<std::string>(res)) {
            return set_error(std::get<std::string>(res));
        }
        d->pipeline_layout = std::get<VkPipelineLayout>(res);
    }
    if (d->foreign) {
        if (auto e = d->foreign->upload_table(core, ft_weights.data(),
                                              ft_weights.size() * sizeof(float),
                                              d->f_w_first_tail);
            !e.empty()) {
            return set_error("first/tail weights upload: " + e);
        }
        if (auto e = d->foreign->upload_table(
                core, wino_u32.data(), wino_u32.size() * sizeof(uint32_t),
                d->f_w_wino);
            !e.empty()) {
            return set_error("winograd weights upload: " + e);
        }
        if (auto e = d->foreign->upload_table(
                core, biases.data(), biases.size() * sizeof(float), d->f_b_buf);
            !e.empty()) {
            return set_error("biases upload: " + e);
        }
        d->w_first_tail_buf = d->f_w_first_tail.buffer;
        d->w_wino_buf = d->f_w_wino.buffer;
        d->b_buf_handle = d->f_b_buf.buffer;
    } else {
        char err[512] {};
        d->pool =
            d->gpu->api->createGPUExecPool(core, vqCompute, err, sizeof(err));
        if (d->pool == nullptr) {
            return set_error("createGPUExecPool failed: "s + err);
        }

        // Upload static weight and bias tables to device-local VRAM.
        if (auto e = vsfeel_upload_table(
                *d->gpu, core, d->pool, ft_weights.data(),
                ft_weights.size() * sizeof(float), d->w_first_tail);
            !e.empty()) {
            return set_error("first/tail weights upload: " + e);
        }
        if (auto e = vsfeel_upload_table(
                *d->gpu, core, d->pool, wino_u32.data(),
                wino_u32.size() * sizeof(uint32_t), d->w_wino);
            !e.empty()) {
            return set_error("winograd weights upload: " + e);
        }
        if (auto e =
                vsfeel_upload_table(*d->gpu, core, d->pool, biases.data(),
                                    biases.size() * sizeof(float), d->b_buf);
            !e.empty()) {
            return set_error("biases upload: " + e);
        }
        d->w_first_tail_buf = d->w_first_tail.buffer;
        d->w_wino_buf = d->w_wino.buffer;
        d->b_buf_handle = d->b_buf.buffer;
    }

    // Compile pipelines.
    const FirstTailRow & first_row =
        (d->in_ch == 3 ? kFirstChromaShaders : kFirstShaders)[f_idx];
    const FirstTailRow & tail_row =
        (d->scale == 1
             ? kTailChromaShaders
             : (d->tail_coopmat ? kTailCmShaders : kTailShaders))[f_idx];
    const WinoRow & wino_row = kWinoShaders[f_idx];
    const SingleShaderRow & wino_t2_row = kWinoT2Shaders[f_idx];
    const SingleShaderRow & wino_cm_row =
        d->wino_coopmat_amd ? kWinoCmAmdShaders[f_idx] : kWinoCmShaders[f_idx];
    const ShaderBlob & first_spv = first_row.io[io_idx];
    const ShaderBlob & tail_spv = tail_row.io[io_idx];
    const ShaderBlob & wino_spv =
        d->wino_coopmat
            ? wino_cm_row.blob
            : (d->wino_t4 ? kWinoT4F32Shader.blob
                          : (d->wino_t2 ? wino_t2_row.blob
                                        : wino_row.acc[d->fp16_acc ? 1 : 0]));
    const GpuWorkgroup wino_wg =
        d->wino_coopmat
            ? wino_cm_row.workgroup
            : (d->wino_t4
                   ? kWinoT4F32Shader.workgroup
                   : (d->wino_t2 ? wino_t2_row.workgroup : wino_row.workgroup));
    const uint32_t wino_req_sg = d->wino_coopmat ? coopmat_sg_size : 0u;
    const bool wino_full_sg = d->wino_coopmat;
    const uint32_t tail_req_sg = d->tail_coopmat ? tail_cm_sg_size : 0u;
    const bool tail_full_sg = d->tail_coopmat;

    // PIXEL_MAJOR: 0 = plane-major (plain Winograd), 1 = pixel-major
    // (F<=32 NVIDIA coopmat and AMD coopmat), 2 = block-16 [y][cb16][x][16 ch]
    // (F=64 NVIDIA coopmat; F=96 always uses block-16 when PIXEL_MAJOR != 0).
    const int32_t feature_layout =
        !d->wino_coopmat
            ? 0
            : ((!d->wino_coopmat_amd && d->channels == 64) ? 2 : 1);
    const int32_t layout_spec[2] { feature_layout, d->out_ch };
    static constexpr VkSpecializationMapEntry kLayoutEntries[2] {
        { 0, 0, sizeof(int32_t) },
        { 1, sizeof(int32_t), sizeof(int32_t) },
    };
    d->pipelines.add(d->pipe_first, first_spv.code, first_spv.size,
                     d->pipeline_layout, kLayoutEntries, layout_spec, 1,
                     sizeof(int32_t), "artcnn_first", 0, first_row.workgroup);
    d->pipelines.add(d->pipe_tail, tail_spv.code, tail_spv.size,
                     d->pipeline_layout, kLayoutEntries, layout_spec,
                     d->scale == 1 ? 2 : 1, sizeof(layout_spec), "artcnn_tail",
                     tail_req_sg, tail_row.workgroup, tail_full_sg);

    static const VkSpecializationMapEntry kWinoEntries[2] {
        { 0, offsetof(WinoSpec, act_mode), sizeof(int32_t) },
        { 1, offsetof(WinoSpec, has_skip), sizeof(int32_t) },
    };

    auto add_wino = [&](VkPipeline & handle, int32_t act_mode, int32_t has_skip,
                        const char * suffix) {
        const WinoSpec spec { act_mode, has_skip };
        d->pipelines.add(handle, wino_spv.code, wino_spv.size,
                         d->pipeline_layout, kWinoEntries, &spec, 2,
                         sizeof(spec), "artcnn_wino_"s + suffix, wino_req_sg,
                         wino_wg, wino_full_sg);
    };

    if (d->arch == 0) {
        add_wino(d->pipe_wino_relu, 1, 0, "relu");
        add_wino(d->pipe_wino_skip, 0, 1, "skip");
    } else {
        add_wino(d->pipe_wino_silu, 2, 0, "silu");
        add_wino(d->pipe_wino_skip, 0, 1, "skip");
    }

    if (auto e = d->pipelines.compile(*d->exec_gpu); !e.empty()) {
        return set_error(e);
    }

    if (vsfeel_debug_enabled()) {
        std::fprintf(stderr,
                     "[vsfeel] Model %s %dx%d->%dx%d F=%d layers=%d fp16=%d "
                     "tiles=%d foreign=%d coopmat=%d cm_amd=%d tail_cm=%d "
                     "sec_cb=%d strip_h=%d scratch=%d x %.2f MiB\n",
                     path, d->vi->width, d->vi->height, d->vi_out.width,
                     d->vi_out.height, d->channels, d->num_layers,
                     d->fp16_acc ? 1 : 0, d->wino_t4 ? 4 : (d->wino_t2 ? 2 : 1),
                     d->foreign ? 1 : 0, d->wino_coopmat ? 1 : 0,
                     d->wino_coopmat_amd ? 1 : 0, d->tail_coopmat ? 1 : 0,
                     d->use_wino_sec_cb ? 1 : 0, d->strip_h, d->num_scratch,
                     static_cast<double>(d->tensor_bytes) / (1024.0 * 1024.0));
    }

    VSFilterDependency deps[1] { { d->node, rpStrictSpatial } };
    ArtCnnData * data = d.release();

    VSNode * result = vsapi->createVideoFilterEx2(
        "Model", &data->vi_out, artcnnGetFrame, artcnnFree, fmParallel,
        ffGPUOutput, deps, 1, data, core);
    if (result == nullptr) {
        vsfeel_trace_error("Model", -1, "filter creation failed",
                           data->gpu.get());
        artcnnFree(data, core, vsapi);
        vsapi->mapSetError(out, "Model: filter creation failed");
        return;
    }
    vsapi->mapConsumeNode(out, "clip", result, maAppend);
    if (!data->flexible_prop.empty()) {
        vsapi->mapSetInt(out, "num_planes", num_out_planes(data), maReplace);
    }
}

void vsfeel_register_artcnn(const VSPLUGINAPI * vspapi, VSPlugin * plugin) {
    // The names and order of vs-mlrt's plugins.
    vspapi->registerFunction("Model",
                             "clips:vnode[]:gpu;"
                             "network_path:data;"
                             "overlap:int[]:opt;"
                             "tilesize:int[]:opt;"
                             "flexible_output_prop:data:opt;",
                             "clip:vnode:gpu;num_planes:int:opt;", artcnnCreate,
                             nullptr, plugin);
}
