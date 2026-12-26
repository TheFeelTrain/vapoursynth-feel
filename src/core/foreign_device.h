#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "vsfeel.h"

// Isolated second VkDevice for optional extensions VapourSynth's core VkDevice
// does not enable yet (VK_KHR_cooperative_matrix, VK_NV_cooperative_vector).
// One shared second VkDevice is created on demand per core VkDevice on the same
// VkPhysicalDevice, enabling every supported extension in ForeignFeature.
// Planes and timeline semaphores cross zero-copy via Linux opaque fds. Windows
// support (OPAQUE_WIN32, CloseHandle, vkImportSemaphoreWin32HandleKHR, and
// VS_GPU_IMPORT_CHARGED_AGAIN accounting) belongs in foreign_device.cpp at
// close_fd, import_plane, reap_import_cache_locked, and import_semaphore_fd.
//
// Removal checklist once VapourSynth enables these extensions natively:
//   1. Delete src/core/foreign_device.{h,cpp}.
//   2. Drop foreign_device.cpp from CMakeLists.txt and make
//      vsfeel_configure_pipeline_cache / vsfeel_device_extension_present static
//      in src/core/vsfeel.cpp again.
//   3. Remove the call sites in src/filters/artcnn/artcnn.cpp and
//      src/filters/nnedi3/nnedi3.cpp and drop d->exec_gpu.

enum ForeignFeature : uint32_t {
    kForeignCoopMat = 1u << 0, // VK_KHR_cooperative_matrix
    kForeignCoopVec = 1u << 1, // VK_NV_cooperative_vector
};

struct ForeignBufferSlice {
    VkBuffer buffer { VK_NULL_HANDLE };
    VkDeviceSize offset { 0 }, range { VK_WHOLE_SIZE };
};

inline void foreign_push_slices(const GPUDevice & g, VkCommandBuffer cmd,
                                VkPipelineLayout layout,
                                const ForeignBufferSlice * slices,
                                uint32_t count) {
    if (count > GPU_MAX_BINDINGS) {
        assert(false && "foreign_push_slices exceeds GPU_MAX_BINDINGS");
        count = GPU_MAX_BINDINGS;
    }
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

struct ForeignBuffer {
    VkBuffer buffer { VK_NULL_HANDLE };
    VkDeviceMemory memory { VK_NULL_HANDLE };
    VkDeviceSize size { 0 }, alloc_size { 0 };
    void * mapped { nullptr };
};

struct ForeignPlaneRef {
    const VSFrame * frame { nullptr };
    int plane { 0 };
};

struct ForeignDevice {
    static std::shared_ptr<ForeignDevice> acquire(VSCore * core,
                                                  const GPUDevice & core_gpu,
                                                  uint32_t required_features,
                                                  std::string & reason);

    ~ForeignDevice();
    ForeignDevice(const ForeignDevice &) = delete;
    ForeignDevice & operator=(const ForeignDevice &) = delete;

    const GPUDevice & gpu() const {
        return *gpu_;
    }
    template <typename Pfn> Pfn proc(const char * name) const {
        return reinterpret_cast<Pfn>(vk_.vkGetDeviceProcAddr(device_, name));
    }
    bool has_feature(ForeignFeature f) const {
        return (enabled_features_ & static_cast<uint32_t>(f)) != 0;
    }
    bool has_coopmat_16x16x16_fp16() const {
        return cm_16x16x16_fp16_;
    }
    bool has_coopmat_16x16x16_fp32() const {
        return cm_16x16x16_fp32_;
    }
    bool has_coopmat_16x8x16_fp32() const {
        return cm_16x8x16_fp32_;
    }
    bool is_lost() const {
        return lost_.load(std::memory_order_acquire);
    }

  private:
    friend struct ForeignSession;
    ForeignDevice() = default;

    VSGPUDrainResult lost_drain() const {
        return confirmed_lost_.load(std::memory_order_acquire) ? gdDeviceLost
                                                               : gdIncomplete;
    }
    void mark_lost(bool confirmed);
    std::string wait_timeline(VkSemaphore sem, uint64_t value,
                              VSGPUDrainResult * drain_out = nullptr);
    std::string submit(VkCommandBuffer cmd, const VkSemaphoreSubmitInfo * waits,
                       uint32_t wait_count, VkSemaphore extra_sem,
                       uint64_t * extra_val, uint64_t & dev_seq);
    std::string import_plane(const VSVulkanExportedMemory & exp,
                             ForeignBufferSlice & out,
                             std::vector<uint64_t> & touched);
    void release_blocks(const std::vector<uint64_t> & ids, uint64_t seq);
    void reap_import_cache_locked(size_t target_size);
    std::string import_semaphore_fd(const VSVulkanExportedSemaphore & exp,
                                    VkSemaphore & out);
    std::string alloc_buffer(
        VkDeviceSize bytes, VkBufferUsageFlags usage,
        VkMemoryPropertyFlags required, ForeignBuffer & out,
        const std::function<std::string(VkDeviceSize)> & reserve_fn = {});
    void destroy_buffer(ForeignBuffer & b);

    struct ImportedBlock {
        VkDeviceMemory memory { VK_NULL_HANDLE };
        VkBuffer buffer { VK_NULL_HANDLE };
        VkDeviceSize size { 0 };
        uint64_t last_submit_seq { 0 };
        uint32_t pin_count { 0 };
        std::list<uint64_t>::iterator lru_it {};
    };

    VkDevice device_ { VK_NULL_HANDLE };
    uint32_t queue_family_ { 0 }, enabled_features_ { 0 };
    VkQueue compute_queue_ { VK_NULL_HANDLE };
    std::mutex queue_lock_, import_lock_;
    VSVulkanFunctions vk_ {};
    PFN_vkImportSemaphoreFdKHR pfn_import_sem_fd_ { nullptr };
    VkPhysicalDeviceMemoryProperties mem_props_ {};
    bool cm_16x16x16_fp16_ { false }, cm_16x16x16_fp32_ { false };
    bool cm_16x8x16_fp32_ { false };
    std::atomic<bool> lost_ { false }, confirmed_lost_ { false };
    VkSemaphore device_timeline_ { VK_NULL_HANDLE };
    uint64_t next_device_seq_ { 0 };
    std::unique_ptr<GPUDevice> gpu_;
    std::unordered_map<uint64_t, ImportedBlock> imported_blocks_;
    std::list<uint64_t> import_lru_;
    size_t max_imported_blocks_ { 8 };
};

// Per-filter-instance state on a ForeignDevice: one core-exported timeline,
// per-slot primary command buffers, imported input semaphore cache, and the
// core VRAM reservation for private foreign allocations.
struct ForeignSession {
    static std::unique_ptr<ForeignSession>
    create(std::shared_ptr<ForeignDevice> dev, VSCore * core,
           const GPUDevice & core_gpu, int max_inflight, std::string & error);

    ~ForeignSession() {
        destroy();
    }
    ForeignSession(const ForeignSession &) = delete;
    ForeignSession & operator=(const ForeignSession &) = delete;

    const GPUDevice & gpu() const {
        return dev_->gpu();
    }
    ForeignDevice & device() const {
        return *dev_;
    }
    // In-flight ring slot currently executing inside run_frame()'s RecordFn.
    int current_slot() const {
        return inflight_idx_;
    }
    std::string
    make_buffer(VSCore * core, VkDeviceSize bytes, ForeignBuffer & out,
                VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    std::string
    upload_table(VSCore * core, const void * data, VkDeviceSize bytes,
                 ForeignBuffer & out,
                 VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    void destroy_buffer(ForeignBuffer & b);

    using PrepareFn = std::function<std::string(
        ForeignPlaneRef * dst_refs, int & dst_count, int & num_chunks)>;
    using RecordFn = std::function<void(VkCommandBuffer cmd, int chunk_idx,
                                        const ForeignBufferSlice * src_slices,
                                        const ForeignBufferSlice * dst_slices)>;

    std::string run_frame(VSCore * core, const ForeignPlaneRef * src_refs,
                          int src_count, const PrepareFn & prepare_fn,
                          const RecordFn & record_fn);
    VSGPUDrainResult wait_idle();
    void destroy();

  private:
    ForeignSession() = default;
    std::string reserve_vram_delta(VSCore * core, int64_t delta_bytes);
    std::string import_input_semaphore(VSCore * core, VkSemaphore core_sem,
                                       VkSemaphore & out);

    std::shared_ptr<ForeignDevice> dev_;
    const GPUDevice * core_gpu_ { nullptr };
    VSGPUTimeline * core_timeline_ { nullptr };
    VkSemaphore foreign_timeline_ { VK_NULL_HANDLE };
    uint64_t next_timeline_val_ { 0 }, last_submitted_val_ { 0 };
    std::mutex session_lock_, vram_lock_;
    int max_inflight_ { 2 }, inflight_idx_ { 0 };
    std::vector<uint64_t> inflight_val_;
    VkCommandPool cmd_pool_ { VK_NULL_HANDLE };
    std::vector<std::vector<VkCommandBuffer>> slot_cmds_;
    std::unordered_map<VkSemaphore, std::pair<VkSemaphore, uint64_t>>
        imported_sems_;
    VSGPUMemoryReservation * vram_res_ { nullptr };
    VkDeviceSize reserved_bytes_ { 0 };
};
