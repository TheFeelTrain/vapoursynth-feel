#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <thread>
#include <utility>

#include "foreign_device.h"
#ifdef _WIN32
#include <vulkan/vulkan_win32.h>
#endif

using namespace std::string_literals;

namespace {

constexpr uint64_t kWaitStepNs = 2'000'000'000ULL;
constexpr auto kMaxStall = std::chrono::seconds(120);
constexpr int kMaxPlanes = 3;

#ifdef _WIN32
constexpr auto kMemHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
constexpr auto kSemHandleType =
    VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
constexpr const char * kExtMemExt = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
constexpr const char * kExtSemExt =
    VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
constexpr const char * kImportSemProc = "vkImportSemaphoreWin32HandleKHR";
#else
constexpr auto kMemHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr auto kSemHandleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr const char * kExtMemExt = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
constexpr const char * kExtSemExt = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
constexpr const char * kImportSemProc = "vkImportSemaphoreFdKHR";
#endif

std::mutex g_foreign_lock;
std::map<VkDevice, std::weak_ptr<ForeignDevice>> g_foreign_devices;

std::string vk_err(const char * what, VkResult r) {
    return std::string(what) + " failed: " + vk_result_string(r);
}

void close_handle(intptr_t handle) {
#ifdef _WIN32
    if (handle != 0 &&
        reinterpret_cast<HANDLE>(handle) != INVALID_HANDLE_VALUE) {
        ::CloseHandle(reinterpret_cast<HANDLE>(handle));
    }
#else
    if (handle >= 0) {
        ::close(static_cast<int>(handle));
    }
#endif
}

std::string update_vram_res(const VSVULKANAPI * api, VSCore * core,
                            VSGPUMemoryReservation *& res, VkDeviceSize & bytes,
                            int64_t delta_bytes) {
    if (delta_bytes == 0 || api == nullptr) {
        return {};
    }
    const int64_t next = static_cast<int64_t>(bytes) + delta_bytes;
    const VkDeviceSize clamped = next > 0 ? static_cast<VkDeviceSize>(next) : 0;
    if (clamped == 0) {
        if (res != nullptr) {
            api->releaseGPUMemoryReservation(res);
            res = nullptr;
        }
    } else if (res == nullptr) {
        if (core == nullptr) {
            return {};
        }
        char err[256] {};
        res = api->reserveGPUMemory(core, static_cast<int64_t>(clamped), err,
                                    sizeof(err));
        if (res == nullptr) {
            return "reserveGPUMemory failed: "s + err;
        }
    } else {
        api->updateGPUMemoryReservation(res, static_cast<int64_t>(clamped));
    }
    bytes = clamped;
    return {};
}

VkResult create_timeline_sem(const VSVulkanFunctions & vk, VkDevice dev,
                             VkSemaphore & out) {
    VkSemaphoreTypeCreateInfo tci {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE
    };
    const VkSemaphoreCreateInfo sci {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tci
    };
    return vk.vkCreateSemaphore(dev, &sci, nullptr, &out);
}

VkResult bind_buffer(const VSVulkanFunctions & vk, VkDevice dev, VkBuffer buf,
                     VkDeviceMemory mem) {
    const VkBindBufferMemoryInfo bind {
        .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
        .buffer = buf,
        .memory = mem
    };
    return vk.vkBindBufferMemory2(dev, 1, &bind);
}

VkResult alloc_cmds(const VSVulkanFunctions & vk, VkDevice dev,
                    VkCommandPool pool, uint32_t count, VkCommandBuffer * out) {
    const VkCommandBufferAllocateInfo ai {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = count
    };
    return vk.vkAllocateCommandBuffers(dev, &ai, out);
}

VkResult begin_one_time(const VSVulkanFunctions & vk, VkCommandBuffer cmd) {
    const VkCommandBufferBeginInfo bi {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    return vk.vkBeginCommandBuffer(cmd, &bi);
}

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties & mp,
                       uint32_t bits, VkMemoryPropertyFlags req,
                       bool prefer_dev_only) {
    uint32_t best = UINT32_MAX;
    int best_score = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) == 0 || (f & req) != req) {
            continue;
        }
        const int score = ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) +
                          2 * (prefer_dev_only &&
                               (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0);
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
}

void emit_ext_barrier(const VSVulkanFunctions & vk, VkCommandBuffer cmd,
                      const ForeignBufferSlice * slices, int count,
                      uint32_t src_qf, uint32_t dst_qf, bool release) {
    VkBufferMemoryBarrier2 b[kMaxPlanes] {};
    const VkPipelineStageFlags2 stg = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    for (int i = 0; i < count; ++i) {
        b[i] = { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                 .srcStageMask = release ? stg : 0u,
                 .srcAccessMask =
                     release ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : 0u,
                 .dstStageMask = release ? 0u : stg,
                 .dstAccessMask =
                     release ? 0u : VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                 .srcQueueFamilyIndex = src_qf,
                 .dstQueueFamilyIndex = dst_qf,
                 .buffer = slices[i].buffer,
                 .offset = slices[i].offset,
                 .size = slices[i].range };
    }
    const VkDependencyInfo dep { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .bufferMemoryBarrierCount =
                                     static_cast<uint32_t>(count),
                                 .pBufferMemoryBarriers = b };
    vk.vkCmdPipelineBarrier2(cmd, &dep);
}

void init_foreign_gpu(GPUDevice & g, const GPUDevice & core, VkDevice device,
                      const VSVulkanFunctions * vk, uint32_t qf,
                      const VkPhysicalDeviceProperties & props) {
    g.api = core.api;
    g.vk = vk;
    g.device = device;
    g.limits = core.limits;
    g.api_version = core.api_version;
    g.driver_id = core.driver_id;
    g.driver_version = core.driver_version;
    g.vendor_id = core.vendor_id;
    g.device_id = core.device_id;
    g.compute_units = core.compute_units;
    g.warps_per_sm = core.warps_per_sm;
    g.mesh_derivatives = core.mesh_derivatives;
    g.queue_family = qf;
    g.timestamp_valid_bits = core.timestamp_valid_bits;
    g.subgroup_size = core.subgroup_size;
    g.min_subgroup_size = core.min_subgroup_size;
    g.max_subgroup_size = core.max_subgroup_size;
    g.max_compute_workgroup_subgroups = core.max_compute_workgroup_subgroups;
    g.subgroup_size_stages = core.subgroup_size_stages;
    g.subgroup_size_control = core.subgroup_size_control;
    g.compute_full_subgroups = core.compute_full_subgroups;
    g.subgroup_ops = core.subgroup_ops;
    g.max_push_descriptors = core.max_push_descriptors;
    g.feat_shader_float16 = true;
    g.feat_shader_rte_float16 = core.feat_shader_rte_float16;
    g.fast_dot4x8 = core.fast_dot4x8;
    g.pipeline_cache_lock = new std::mutex();
    vsfeel_configure_pipeline_cache(g, props);
}

} // namespace

// ---------------------------------------------------------------------------
// ForeignDevice
// ---------------------------------------------------------------------------

std::shared_ptr<ForeignDevice>
ForeignDevice::acquire(VSCore * core, const GPUDevice & core_gpu,
                       uint32_t required_features, std::string & reason) {
    reason.clear();
    auto fail = [&](std::string msg) -> std::shared_ptr<ForeignDevice> {
        reason = std::move(msg);
        return nullptr;
    };
    if (!env_flag_or("VSFEEL_FOREIGN_DEVICE", true)) {
        return fail("foreign Vulkan device disabled by configuration");
    }

    char err[512] {};
    VSVulkanCoreHandles handles {};
    VSVulkanCoreInfo info {};
    if (core_gpu.api->getVulkanHandles(core, &handles, err, sizeof(err)) != 0 ||
        core_gpu.api->getVulkanCoreInfo(core, &info, err, sizeof(err)) != 0) {
        return fail("core Vulkan query failed: "s + err);
    }
    if (info.exportHandleType != static_cast<int>(kMemHandleType) ||
        info.semaphoreExportHandleType != static_cast<int>(kSemHandleType)) {
        return fail("core does not expose supported external handle types");
    }

    std::lock_guard<std::mutex> lock(g_foreign_lock);
    std::erase_if(g_foreign_devices,
                  [](const auto & kv) { return kv.second.expired(); });
    if (auto it = g_foreign_devices.find(handles.device);
        it != g_foreign_devices.end()) {
        if (auto live = it->second.lock(); live && !live->is_lost()) {
            return (live->enabled_features_ & required_features) ==
                           required_features
                       ? live
                       : fail("shared foreign device lacks requested feature");
        }
        g_foreign_devices.erase(it);
    }

    const VSVulkanFunctions * cvk = core_gpu.vk;
    const VkPhysicalDevice phys = handles.physicalDevice;
    auto has_ext = [&](const char * name) {
        return vsfeel_device_extension_present(cvk, phys, name);
    };
    if (!core_gpu.feat_shader_float16 || !has_ext(kExtMemExt) ||
        !has_ext(kExtSemExt)) {
        return fail("physical device lacks float16 or external extensions");
    }

    const bool has_cm = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool has_cv = has_ext(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
    VkPhysicalDeviceCooperativeVectorFeaturesNV q_cv {
        .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR q_cm {
        .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .pNext = has_cv ? &q_cv : nullptr
    };
    if (has_cm || has_cv) {
        VkPhysicalDeviceFeatures2 qf {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = has_cm ? static_cast<void *>(&q_cm) : &q_cv
        };
        cvk->vkGetPhysicalDeviceFeatures2(phys, &qf);
    }
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR cm_props {
        .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR
    };
    VkPhysicalDeviceProperties2 props2 {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = has_cm ? &cm_props : nullptr
    };
    cvk->vkGetPhysicalDeviceProperties2(phys, &props2);

    auto dev = std::shared_ptr<ForeignDevice>(new ForeignDevice());
#if VS_GPU_IMPORT_CHARGED_AGAIN
    dev->core_ = core;
    dev->core_api_ = core_gpu.api;
#endif
    dev->max_imported_blocks_ = static_cast<size_t>(
        std::clamp(env_int("VSFEEL_FOREIGN_IMPORT_CACHE", 8), 4, 256));
    bool enable_cm = has_cm && q_cm.cooperativeMatrix &&
                     (cm_props.cooperativeMatrixSupportedStages &
                      VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    if (enable_cm) {
        using PfnGetCm = PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
        auto get_cm = reinterpret_cast<PfnGetCm>(handles.getInstanceProcAddr(
            handles.instance,
            "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        uint32_t n = 0;
        if (get_cm && get_cm(phys, &n, nullptr) == VK_SUCCESS && n > 0) {
            std::vector<VkCooperativeMatrixPropertiesKHR> modes(
                n, { .sType =
                         VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR });
            if (get_cm(phys, &n, modes.data()) == VK_SUCCESS) {
                for (const auto & m : modes) {
                    if (m.scope != VK_SCOPE_SUBGROUP_KHR ||
                        m.AType != VK_COMPONENT_TYPE_FLOAT16_KHR ||
                        m.BType != VK_COMPONENT_TYPE_FLOAT16_KHR ||
                        m.MSize != 16 || m.KSize != 16) {
                        continue;
                    }
                    const bool f16 =
                        m.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        m.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR;
                    const bool f32 =
                        m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                        m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
                    dev->cm_16x16x16_fp16_ |= (m.NSize == 16 && f16);
                    dev->cm_16x16x16_fp32_ |= (m.NSize == 16 && f32);
                    dev->cm_16x8x16_fp32_ |= (m.NSize == 8 && f32);
                }
            }
        }
        enable_cm = dev->cm_16x16x16_fp16_ || dev->cm_16x16x16_fp32_;
    }

    const bool enable_cv = has_cv && q_cv.cooperativeVector;
    dev->enabled_features_ =
        (enable_cm ? static_cast<uint32_t>(kForeignCoopMat) : 0u) |
        (enable_cv ? static_cast<uint32_t>(kForeignCoopVec) : 0u);
    if ((dev->enabled_features_ & required_features) != required_features) {
        return fail("physical device does not support requested feature");
    }
    dev->queue_family_ = handles.computeQueueFamily;

    // Enable only what vsfeel's Vulkan 1.4 shaders require (guaranteed by
    // VSVulkan4's core baseline plus shaderFloat16 checked above).
    VkPhysicalDeviceCooperativeVectorFeaturesNV e_cv {
        .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV,
        .cooperativeVector = VK_TRUE
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR e_cm {
        .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .pNext = enable_cv ? &e_cv : nullptr,
        .cooperativeMatrix = VK_TRUE
    };
    VkPhysicalDeviceVulkan14Features e14 {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
        .pNext = enable_cm ? static_cast<void *>(&e_cm)
                           : (enable_cv ? static_cast<void *>(&e_cv) : nullptr),
        .shaderFloatControls2 = VK_TRUE,
        .maintenance5 = VK_TRUE,
        .maintenance6 = VK_TRUE,
        .pushDescriptor = VK_TRUE
    };
    VkPhysicalDeviceVulkan13Features e13 {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &e14,
        .subgroupSizeControl =
            core_gpu.subgroup_size_control ? VK_TRUE : VK_FALSE,
        .computeFullSubgroups =
            core_gpu.compute_full_subgroups ? VK_TRUE : VK_FALSE,
        .synchronization2 = VK_TRUE,
        .shaderZeroInitializeWorkgroupMemory = VK_TRUE,
        .maintenance4 = VK_TRUE
    };
    VkPhysicalDeviceVulkan12Features e12 {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &e13,
        .storageBuffer8BitAccess = VK_TRUE,
        .shaderFloat16 = VK_TRUE,
        .shaderInt8 = VK_TRUE,
        .scalarBlockLayout = VK_TRUE,
        .uniformBufferStandardLayout = VK_TRUE,
        .shaderSubgroupExtendedTypes = VK_TRUE,
        .timelineSemaphore = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
        .vulkanMemoryModel = VK_TRUE,
        .vulkanMemoryModelDeviceScope = VK_TRUE,
        .subgroupBroadcastDynamicId = VK_TRUE
    };
    VkPhysicalDeviceVulkan11Features e11 {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &e12,
        .storageBuffer16BitAccess = VK_TRUE
    };
    VkPhysicalDeviceFeatures2 ef {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &e11,
        .features = { .shaderInt16 = VK_TRUE }
    };

    const char * exts[4] { kExtMemExt, kExtSemExt };
    uint32_t ext_count = 2;
    if (enable_cm) {
        exts[ext_count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    }
    if (enable_cv) {
        exts[ext_count++] = VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME;
    }
    const float q_prio = 1.0f;
    const VkDeviceQueueCreateInfo qci {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = dev->queue_family_,
        .queueCount = 1,
        .pQueuePriorities = &q_prio
    };
    const VkDeviceCreateInfo dci { .sType =
                                       VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                   .pNext = &ef,
                                   .queueCreateInfoCount = 1,
                                   .pQueueCreateInfos = &qci,
                                   .enabledExtensionCount = ext_count,
                                   .ppEnabledExtensionNames = exts };
    if (VkResult r = cvk->vkCreateDevice(phys, &dci, nullptr, &dev->device_);
        r != VK_SUCCESS) {
        return fail(vk_err("vkCreateDevice", r));
    }

    // Copy global/instance procs from core and resolve every device-level proc
    // against OUR VkDevice so nothing can dispatch into the core's device.
    const PFN_vkGetDeviceProcAddr gdpa = cvk->vkGetDeviceProcAddr;
#define LOAD_FOREIGN_VK(level, req, name)                                      \
    if constexpr ((level) == VS_VK_DEVICE) {                                   \
        dev->vk_.vk##name =                                                    \
            reinterpret_cast<PFN_vk##name>(gdpa(dev->device_, "vk" #name));    \
        if ((req) == VS_VK_REQUIRED && dev->vk_.vk##name == nullptr) {         \
            return fail("missing Vulkan proc: vk" #name);                      \
        }                                                                      \
    } else {                                                                   \
        dev->vk_.vk##name = cvk->vk##name;                                     \
    }
    VS_VK_FUNCTION_LIST(LOAD_FOREIGN_VK)
#undef LOAD_FOREIGN_VK

    dev->pfn_import_sem_ = dev->proc<PFN_vkVoidFunction>(kImportSemProc);
    if (dev->pfn_import_sem_ == nullptr) {
        return fail(std::string("missing Vulkan proc: ") + kImportSemProc);
    }
    const VkDeviceQueueInfo2 q_info { .sType =
                                          VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
                                      .queueFamilyIndex = dev->queue_family_ };
    dev->vk_.vkGetDeviceQueue2(dev->device_, &q_info, &dev->compute_queue_);
    if (dev->compute_queue_ == VK_NULL_HANDLE) {
        return fail("vkGetDeviceQueue2 returned null queue");
    }
    VkPhysicalDeviceMemoryProperties2 mp2 {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2
    };
    cvk->vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
    dev->mem_props_ = mp2.memoryProperties;
    if (VkResult r =
            create_timeline_sem(dev->vk_, dev->device_, dev->device_timeline_);
        r != VK_SUCCESS) {
        return fail(vk_err("vkCreateSemaphore(device_timeline)", r));
    }

    dev->gpu_ = std::make_unique<GPUDevice>();
    init_foreign_gpu(*dev->gpu_, core_gpu, dev->device_, &dev->vk_,
                     dev->queue_family_, props2.properties);
    if (vsfeel_debug_enabled()) {
        std::fprintf(stderr,
                     "[vsfeel] foreign VkDevice on %s [%04x:%04x] qf=%u cm=%d "
                     "(f16=%d f32=%d 16x8=%d) cv=%d\n",
                     props2.properties.deviceName, props2.properties.vendorID,
                     props2.properties.deviceID, dev->queue_family_,
                     enable_cm ? 1 : 0, dev->cm_16x16x16_fp16_ ? 1 : 0,
                     dev->cm_16x16x16_fp32_ ? 1 : 0,
                     dev->cm_16x8x16_fp32_ ? 1 : 0, enable_cv ? 1 : 0);
    }
    g_foreign_devices.insert_or_assign(handles.device, dev);
    return dev;
}

void ForeignDevice::mark_lost(bool confirmed) {
    if (confirmed) {
        confirmed_lost_.store(true, std::memory_order_release);
    }
    if (lost_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_foreign_lock);
    std::erase_if(g_foreign_devices, [&](const auto & kv) {
        auto live = kv.second.lock();
        return !live || live.get() == this;
    });
}

std::string ForeignDevice::wait_timeline(VkSemaphore sem, uint64_t value,
                                         VSGPUDrainResult * drain_out) {
    auto finish = [&](VSGPUDrainResult d,
                      const std::string & msg) -> std::string {
        if (drain_out != nullptr) {
            *drain_out = d;
        }
        return msg;
    };
    if (value == 0) {
        return finish(gdDrained, {});
    }
    const VkSemaphoreWaitInfo wi { .sType =
                                       VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                   .semaphoreCount = 1,
                                   .pSemaphores = &sem,
                                   .pValues = &value };
    auto stall_start = std::chrono::steady_clock::now();
    uint64_t last_dev = 0, last_sem = 0;
    bool seeded = false;

    for (;;) {
        if (is_lost()) {
            return finish(lost_drain(), "foreign Vulkan device was lost");
        }
        uint64_t cur_dev = 0, cur_sem = 0;
        const VkResult r_dev =
            vk_.vkGetSemaphoreCounterValue(device_, device_timeline_, &cur_dev);
        const VkResult r_sem =
            sem == device_timeline_
                ? r_dev
                : vk_.vkGetSemaphoreCounterValue(device_, sem, &cur_sem);
        cur_sem = sem == device_timeline_ ? cur_dev : cur_sem;
        if (r_dev == VK_ERROR_DEVICE_LOST || r_sem == VK_ERROR_DEVICE_LOST) {
            mark_lost(true);
            return finish(gdDeviceLost, "foreign Vulkan device was lost");
        }
        if (r_sem == VK_SUCCESS && cur_sem >= value) {
            return finish(gdDrained, {});
        }
        const auto now = std::chrono::steady_clock::now();
        if (!seeded || cur_dev > last_dev || cur_sem > last_sem) {
            seeded = true;
            last_dev = cur_dev;
            last_sem = cur_sem;
            stall_start = now;
        } else if (now - stall_start >= kMaxStall) {
            mark_lost(false);
            return finish(gdIncomplete,
                          "foreign Vulkan timeline made no progress for 120s");
        }
        const VkResult r = vk_.vkWaitSemaphores(device_, &wi, kWaitStepNs);
        if (r == VK_SUCCESS) {
            return finish(gdDrained, {});
        }
        if (r == VK_ERROR_DEVICE_LOST) {
            mark_lost(true);
            return finish(gdDeviceLost, vk_err("vkWaitSemaphores", r));
        }
        if (r == VK_ERROR_OUT_OF_HOST_MEMORY ||
            r == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } else if (r != VK_TIMEOUT) {
            mark_lost(false);
            return finish(gdIncomplete, vk_err("vkWaitSemaphores", r));
        }
    }
}

std::string ForeignDevice::submit(VkCommandBuffer cmd,
                                  const VkSemaphoreSubmitInfo * waits,
                                  uint32_t wait_count, VkSemaphore extra_sem,
                                  uint64_t * extra_val, uint64_t & dev_seq) {
    std::lock_guard<std::mutex> ql(queue_lock_);
    const uint64_t next_dev = next_device_seq_ + 1;
    const uint64_t next_extra = extra_val ? (*extra_val + 1) : 0;
    const VkSemaphoreSubmitInfo sigs[2] {
        { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
          .semaphore = device_timeline_,
          .value = next_dev,
          .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT },
        { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
          .semaphore = extra_sem,
          .value = next_extra,
          .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT }
    };
    const VkCommandBufferSubmitInfo cbsi {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd
    };
    const VkSubmitInfo2 si { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                             .waitSemaphoreInfoCount = wait_count,
                             .pWaitSemaphoreInfos =
                                 wait_count > 0 ? waits : nullptr,
                             .commandBufferInfoCount = 1,
                             .pCommandBufferInfos = &cbsi,
                             .signalSemaphoreInfoCount =
                                 extra_sem != VK_NULL_HANDLE ? 2u : 1u,
                             .pSignalSemaphoreInfos = sigs };
    if (VkResult r = vk_.vkQueueSubmit2(compute_queue_, 1, &si, VK_NULL_HANDLE);
        r != VK_SUCCESS) {
        if (r == VK_ERROR_DEVICE_LOST) {
            mark_lost(true);
        }
        return vk_err("foreign vkQueueSubmit2", r);
    }
    next_device_seq_ = next_dev;
    dev_seq = next_dev;
    if (extra_val) {
        *extra_val = next_extra;
    }
    return {};
}

ForeignDevice::~ForeignDevice() {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    VSGPUDrainResult drain = is_lost() ? lost_drain() : gdDrained;
    if (device_timeline_ != VK_NULL_HANDLE && next_device_seq_ > 0) {
        (void)wait_timeline(device_timeline_, next_device_seq_, &drain);
    }
    const bool safe = vsGPUDrainSafeToDestroy(drain);
    if (gpu_) {
        if (!safe) {
            gpu_->pipeline_caches.clear();
        } else if (is_lost()) {
            for (auto & [_, cache] : gpu_->pipeline_caches) {
                cache.path.clear();
            }
        }
        gpu_.reset();
    }
    if (safe) {
        for (auto & [_, blk] : imported_blocks_) {
            vk_.vkDestroyBuffer(device_, blk.buffer, nullptr);
            vk_.vkFreeMemory(device_, blk.memory, nullptr);
        }
#if VS_GPU_IMPORT_CHARGED_AGAIN
        if (import_vram_res_ != nullptr && core_api_ != nullptr) {
            core_api_->releaseGPUMemoryReservation(import_vram_res_);
            import_vram_res_ = nullptr;
            import_vram_bytes_ = 0;
        }
#endif
        vk_.vkDestroySemaphore(device_, device_timeline_, nullptr);
        if (vk_.vkDestroyDevice != nullptr) {
            vk_.vkDestroyDevice(device_, nullptr);
        }
    }
}

std::string ForeignDevice::import_plane(const VSVulkanExportedMemory & exp,
                                        ForeignBufferSlice & out,
                                        std::vector<uint64_t> & touched) {
    const VkDeviceSize align = gpu_->limits.minStorageBufferOffsetAlignment;
    if (is_lost() || exp.handleType != static_cast<int>(kMemHandleType) ||
        exp.memorySize == 0 || exp.size == 0 || exp.offset > exp.memorySize ||
        exp.size > exp.memorySize - exp.offset ||
        (align > 1 && (exp.offset % align) != 0)) {
        close_handle(exp.handle);
        return is_lost() ? "foreign Vulkan device was lost"
                         : "invalid exported GPU plane metadata";
    }

    std::lock_guard<std::mutex> lock(import_lock_);
    VkBuffer buf = VK_NULL_HANDLE;
    if (auto it = imported_blocks_.find(exp.memoryId);
        it != imported_blocks_.end()) {
        close_handle(exp.handle);
        ImportedBlock & blk = it->second;
        if (exp.offset > blk.size || exp.size > blk.size - exp.offset) {
            return "exported plane exceeds cached imported block size";
        }
        ++blk.pin_count;
        import_lru_.splice(import_lru_.begin(), import_lru_, blk.lru_it);
        buf = blk.buffer;
    } else {
        if (imported_blocks_.size() >= max_imported_blocks_) {
            reap_import_cache_locked(max_imported_blocks_ - 1);
        }
#if VS_GPU_IMPORT_CHARGED_AGAIN
        if (auto e = update_vram_res(core_api_, core_, import_vram_res_,
                                     import_vram_bytes_,
                                     static_cast<int64_t>(exp.memorySize));
            !e.empty()) {
            reap_import_cache_locked(0);
            if (auto e2 = update_vram_res(core_api_, core_, import_vram_res_,
                                          import_vram_bytes_,
                                          static_cast<int64_t>(exp.memorySize));
                !e2.empty()) {
                close_handle(exp.handle);
                return e2;
            }
        }
        auto unreserve = [&]() {
            (void)update_vram_res(core_api_, core_, import_vram_res_,
                                  import_vram_bytes_,
                                  -static_cast<int64_t>(exp.memorySize));
        };
#else
        auto unreserve = []() {};
#endif
#ifdef _WIN32
        VkImportMemoryWin32HandleInfoKHR imp {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
            .handleType = kMemHandleType,
            .handle = reinterpret_cast<HANDLE>(exp.handle)
        };
#else
        VkImportMemoryFdInfoKHR imp {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            .handleType = kMemHandleType,
            .fd = static_cast<int>(exp.handle)
        };
#endif
        const VkMemoryAllocateInfo mai {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &imp,
            .allocationSize = exp.memorySize,
            .memoryTypeIndex = exp.memoryTypeIndex
        };
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkResult r_alloc = vk_.vkAllocateMemory(device_, &mai, nullptr, &mem);
        if (r_alloc == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
            r_alloc == VK_ERROR_OUT_OF_HOST_MEMORY) {
            reap_import_cache_locked(0);
            r_alloc = vk_.vkAllocateMemory(device_, &mai, nullptr, &mem);
        }
#ifdef _WIN32
        close_handle(exp.handle);
#else
        if (r_alloc != VK_SUCCESS) {
            close_handle(exp.handle);
        }
#endif
        if (r_alloc != VK_SUCCESS) {
            unreserve();
            if (r_alloc == VK_ERROR_DEVICE_LOST) {
                mark_lost(true);
            }
            return vk_err("foreign memory import", r_alloc);
        }
        VkExternalMemoryBufferCreateInfo ext_bci {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .handleTypes = kMemHandleType
        };
        const VkBufferCreateInfo bci {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = &ext_bci,
            .size = exp.memorySize,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE
        };
        if (VkResult r = vk_.vkCreateBuffer(device_, &bci, nullptr, &buf);
            r != VK_SUCCESS) {
            vk_.vkFreeMemory(device_, mem, nullptr);
            unreserve();
            return vk_err("vkCreateBuffer(import)", r);
        }
        if (VkResult r = bind_buffer(vk_, device_, buf, mem); r != VK_SUCCESS) {
            vk_.vkDestroyBuffer(device_, buf, nullptr);
            vk_.vkFreeMemory(device_, mem, nullptr);
            unreserve();
            return vk_err("vkBindBufferMemory2(import)", r);
        }
        import_lru_.push_front(exp.memoryId);
        imported_blocks_.emplace(exp.memoryId,
                                 ImportedBlock { mem, buf, exp.memorySize, 0, 1,
                                                 import_lru_.begin() });
    }
    out = { buf, exp.offset, exp.size };
    touched.push_back(exp.memoryId);
    return {};
}

void ForeignDevice::release_blocks(const std::vector<uint64_t> & ids,
                                   uint64_t seq) {
    if (ids.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(import_lock_);
    for (uint64_t id : ids) {
        if (auto it = imported_blocks_.find(id); it != imported_blocks_.end()) {
            it->second.last_submit_seq =
                std::max(it->second.last_submit_seq, seq);
            if (it->second.pin_count > 0) {
                --it->second.pin_count;
            }
        }
    }
    reap_import_cache_locked(max_imported_blocks_);
}

void ForeignDevice::reap_import_cache_locked(size_t target_size) {
    if (imported_blocks_.size() <= target_size || is_lost()) {
        return;
    }
    uint64_t done = 0;
    if (VkResult qr =
            vk_.vkGetSemaphoreCounterValue(device_, device_timeline_, &done);
        qr != VK_SUCCESS) {
        if (qr == VK_ERROR_DEVICE_LOST) {
            mark_lost(true);
        }
        return;
    }
    VkDeviceSize freed = 0;
    auto it = import_lru_.end();
    while (imported_blocks_.size() > target_size && it != import_lru_.begin()) {
        --it;
        auto map_it = imported_blocks_.find(*it);
        if (map_it == imported_blocks_.end()) {
            it = import_lru_.erase(it);
            continue;
        }
        if (map_it->second.pin_count == 0 &&
            map_it->second.last_submit_seq <= done) {
            freed += map_it->second.size;
            vk_.vkDestroyBuffer(device_, map_it->second.buffer, nullptr);
            vk_.vkFreeMemory(device_, map_it->second.memory, nullptr);
            imported_blocks_.erase(map_it);
            it = import_lru_.erase(it);
        }
    }
#if VS_GPU_IMPORT_CHARGED_AGAIN
    if (freed > 0) {
        (void)update_vram_res(core_api_, core_, import_vram_res_,
                              import_vram_bytes_, -static_cast<int64_t>(freed));
    }
#else
    (void)freed;
#endif
}

std::string
ForeignDevice::import_semaphore(const VSVulkanExportedSemaphore & exp,
                                VkSemaphore & out) {
    if (exp.handleType != static_cast<int>(kSemHandleType)) {
        close_handle(exp.handle);
        return "unexpected exported semaphore handle type";
    }
    VkSemaphore sem = VK_NULL_HANDLE;
    if (VkResult r = create_timeline_sem(vk_, device_, sem); r != VK_SUCCESS) {
        close_handle(exp.handle);
        return vk_err("vkCreateSemaphore(import)", r);
    }
#ifdef _WIN32
    const VkImportSemaphoreWin32HandleInfoKHR imp {
        .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR,
        .semaphore = sem,
        .handleType = kSemHandleType,
        .handle = reinterpret_cast<HANDLE>(exp.handle)
    };
    const VkResult r = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(
        pfn_import_sem_)(device_, &imp);
    close_handle(exp.handle);
#else
    const VkImportSemaphoreFdInfoKHR imp {
        .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
        .semaphore = sem,
        .handleType = kSemHandleType,
        .fd = static_cast<int>(exp.handle)
    };
    const VkResult r = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
        pfn_import_sem_)(device_, &imp);
    if (r != VK_SUCCESS) {
        close_handle(exp.handle);
    }
#endif
    if (r != VK_SUCCESS) {
        vk_.vkDestroySemaphore(device_, sem, nullptr);
        if (r == VK_ERROR_DEVICE_LOST) {
            mark_lost(true);
        }
        return vk_err(kImportSemProc, r);
    }
    out = sem;
    return {};
}

std::string ForeignDevice::alloc_buffer(
    VkDeviceSize bytes, VkBufferUsageFlags usage,
    VkMemoryPropertyFlags required, ForeignBuffer & out,
    const std::function<std::string(VkDeviceSize)> & reserve_fn) {
    if (is_lost()) {
        return "foreign Vulkan device was lost";
    }
    const VkDeviceSize size = std::max<VkDeviceSize>(bytes, 4);
    const VkBufferCreateInfo bci { .sType =
                                       VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                   .size = size,
                                   .usage = usage,
                                   .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    auto fail = [&](const std::string & msg) {
        vk_.vkDestroyBuffer(device_, buf, nullptr);
        vk_.vkFreeMemory(device_, mem, nullptr);
        return msg;
    };
    if (VkResult r = vk_.vkCreateBuffer(device_, &bci, nullptr, &buf);
        r != VK_SUCCESS) {
        return vk_err("vkCreateBuffer", r);
    }
    const VkBufferMemoryRequirementsInfo2 ri {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
        .buffer = buf
    };
    VkMemoryRequirements2 req { .sType =
                                    VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 };
    vk_.vkGetBufferMemoryRequirements2(device_, &ri, &req);
    const VkDeviceSize alloc_size = req.memoryRequirements.size;
    const uint32_t mem_type = find_mem_type(
        mem_props_, req.memoryRequirements.memoryTypeBits, required,
        (required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0);
    if (mem_type == UINT32_MAX) {
        return fail("no matching Vulkan memory type on foreign device");
    }
    if (reserve_fn) {
        if (auto e = reserve_fn(alloc_size); !e.empty()) {
            return fail(e);
        }
    }
    const VkMemoryAllocateInfo mai { .sType =
                                         VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                     .allocationSize = alloc_size,
                                     .memoryTypeIndex = mem_type };
    if (VkResult r = vk_.vkAllocateMemory(device_, &mai, nullptr, &mem);
        r != VK_SUCCESS) {
        if (r == VK_ERROR_DEVICE_LOST) {
            mark_lost(true);
        }
        return fail(vk_err("vkAllocateMemory", r));
    }
    if (VkResult r = bind_buffer(vk_, device_, buf, mem); r != VK_SUCCESS) {
        return fail(vk_err("vkBindBufferMemory2", r));
    }
    void * mapped = nullptr;
    if ((required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
        const VkMemoryMapInfo mi { .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO,
                                   .memory = mem,
                                   .size = VK_WHOLE_SIZE };
        if (VkResult r = vk_.vkMapMemory2(device_, &mi, &mapped);
            r != VK_SUCCESS) {
            return fail(vk_err("vkMapMemory2", r));
        }
    }
    out = { buf, mem, size, alloc_size, mapped };
    return {};
}

void ForeignDevice::destroy_buffer(ForeignBuffer & b) {
    if (b.mapped != nullptr && b.memory != VK_NULL_HANDLE) {
        const VkMemoryUnmapInfo ui { .sType =
                                         VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO,
                                     .memory = b.memory };
        (void)vk_.vkUnmapMemory2(device_, &ui);
    }
    vk_.vkDestroyBuffer(device_, b.buffer, nullptr);
    vk_.vkFreeMemory(device_, b.memory, nullptr);
    b = {};
}

// ---------------------------------------------------------------------------
// ForeignSession
// ---------------------------------------------------------------------------

std::unique_ptr<ForeignSession>
ForeignSession::create(std::shared_ptr<ForeignDevice> dev, VSCore * core,
                       const GPUDevice & core_gpu, int max_inflight,
                       std::string & error) {
    error.clear();
    auto s = std::unique_ptr<ForeignSession>(new ForeignSession());
    s->dev_ = std::move(dev);
    s->core_gpu_ = &core_gpu;
    s->max_inflight_ = std::clamp(max_inflight, 1, 8);
    s->inflight_val_.assign(static_cast<size_t>(s->max_inflight_), 0);
    s->slot_cmds_.resize(static_cast<size_t>(s->max_inflight_));
    auto fail = [&](std::string msg) -> std::unique_ptr<ForeignSession> {
        error = std::move(msg);
        s->destroy();
        return nullptr;
    };

    const VkCommandPoolCreateInfo cpci {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = s->dev_->queue_family_
    };
    if (VkResult r = s->dev_->vk_.vkCreateCommandPool(s->dev_->device_, &cpci,
                                                      nullptr, &s->cmd_pool_);
        r != VK_SUCCESS) {
        return fail(vk_err("foreign vkCreateCommandPool", r));
    }
    char err[512] {};
    s->core_timeline_ = core_gpu.api->createGPUTimeline(core, err, sizeof(err));
    if (s->core_timeline_ == nullptr) {
        return fail("createGPUTimeline failed: "s + err);
    }
    VSVulkanExportedSemaphore exp {};
    if (core_gpu.api->exportGPUSemaphore(
            core, core_gpu.api->getGPUTimelineSemaphore(s->core_timeline_),
            &exp, err, sizeof(err)) != 0) {
        return fail("exportGPUSemaphore(timeline) failed: "s + err);
    }
    if (auto e = s->dev_->import_semaphore(exp, s->foreign_timeline_);
        !e.empty()) {
        return fail(std::move(e));
    }
    return s;
}

std::string ForeignSession::reserve_vram_delta(VSCore * core,
                                               int64_t delta_bytes) {
    std::lock_guard<std::mutex> lock(vram_lock_);
    return update_vram_res(core_gpu_->api, core, vram_res_, reserved_bytes_,
                           delta_bytes);
}

std::string ForeignSession::make_buffer(VSCore * core, VkDeviceSize bytes,
                                        ForeignBuffer & out) {
    VkDeviceSize reserved = 0;
    auto err = dev_->alloc_buffer(
        bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, out, [&](VkDeviceSize n) {
            auto e = reserve_vram_delta(core, static_cast<int64_t>(n));
            if (e.empty()) {
                reserved = n;
            }
            return e;
        });
    if (!err.empty() && reserved > 0) {
        (void)reserve_vram_delta(core, -static_cast<int64_t>(reserved));
    }
    return err;
}

std::string ForeignSession::upload_table(VSCore * core, const void * data,
                                         VkDeviceSize bytes,
                                         ForeignBuffer & out) {
    if (auto e = make_buffer(core, bytes, out); !e.empty()) {
        return e;
    }
    const VkDeviceSize size = std::max<VkDeviceSize>(bytes, 4);
    ForeignBuffer staging {};
    if (auto e = dev_->alloc_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    staging);
        !e.empty()) {
        destroy_buffer(out);
        return e;
    }
    if (bytes > 0) {
        std::memcpy(staging.mapped, data, static_cast<size_t>(bytes));
    } else {
        std::memset(staging.mapped, 0, 4);
    }
    store_fence();

    std::lock_guard<std::mutex> slock(session_lock_);
    const VSVulkanFunctions & vk = dev_->vk_;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    auto fail = [&](const std::string & msg) {
        if (cmd != VK_NULL_HANDLE) {
            vk.vkFreeCommandBuffers(dev_->device_, cmd_pool_, 1, &cmd);
        }
        dev_->destroy_buffer(staging);
        destroy_buffer(out);
        return msg;
    };
    if (VkResult r = alloc_cmds(vk, dev_->device_, cmd_pool_, 1, &cmd);
        r != VK_SUCCESS) {
        return fail(vk_err("vkAllocateCommandBuffers(upload)", r));
    }
    if (VkResult r = begin_one_time(vk, cmd); r != VK_SUCCESS) {
        return fail(vk_err("vkBeginCommandBuffer(upload)", r));
    }
    const VkBufferCopy2 region { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                                 .size = size };
    const VkCopyBufferInfo2 copy { .sType =
                                       VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
                                   .srcBuffer = staging.buffer,
                                   .dstBuffer = out.buffer,
                                   .regionCount = 1,
                                   .pRegions = &region };
    vk.vkCmdCopyBuffer2(cmd, &copy);
    gpu_stage_barrier(gpu(), cmd);
    if (VkResult r = vk.vkEndCommandBuffer(cmd); r != VK_SUCCESS) {
        return fail(vk_err("vkEndCommandBuffer(upload)", r));
    }
    uint64_t seq = 0;
    if (auto e = dev_->submit(cmd, nullptr, 0, VK_NULL_HANDLE, nullptr, seq);
        !e.empty()) {
        return fail(e);
    }
    VSGPUDrainResult drain = gdIncomplete;
    const std::string wait_err =
        dev_->wait_timeline(dev_->device_timeline_, seq, &drain);
    if (vsGPUDrainSafeToDestroy(drain)) {
        vk.vkFreeCommandBuffers(dev_->device_, cmd_pool_, 1, &cmd);
        dev_->destroy_buffer(staging);
        if (!wait_err.empty()) {
            destroy_buffer(out);
        }
    } else {
        dev_->mark_lost(false);
        out = {};
    }
    return wait_err;
}

void ForeignSession::destroy_buffer(ForeignBuffer & b) {
    const VkDeviceSize freed = b.alloc_size;
    dev_->destroy_buffer(b);
    if (freed > 0) {
        (void)reserve_vram_delta(nullptr, -static_cast<int64_t>(freed));
    }
}

std::string ForeignSession::import_input_semaphore(VSCore * core,
                                                   VkSemaphore core_sem,
                                                   VkSemaphore & out) {
    if (auto it = imported_sems_.find(core_sem); it != imported_sems_.end()) {
        out = it->second.first;
        return {};
    }
    char err[512] {};
    VSVulkanExportedSemaphore exp {};
    if (core_gpu_->api->exportGPUSemaphore(core, core_sem, &exp, err,
                                           sizeof(err)) != 0) {
        return "exportGPUSemaphore(input) failed: "s + err;
    }
    VkSemaphore sem = VK_NULL_HANDLE;
    if (auto e = dev_->import_semaphore(exp, sem); !e.empty()) {
        return e;
    }
    uint64_t done = 0;
    if (imported_sems_.size() > 32 &&
        dev_->vk_.vkGetSemaphoreCounterValue(
            dev_->device_, dev_->device_timeline_, &done) == VK_SUCCESS) {
        std::erase_if(imported_sems_, [&](const auto & kv) {
            if (kv.second.second == 0 || kv.second.second > done) {
                return false;
            }
            dev_->vk_.vkDestroySemaphore(dev_->device_, kv.second.first,
                                         nullptr);
            return true;
        });
    }
    imported_sems_.emplace(core_sem, std::pair { sem, uint64_t { 0 } });
    out = sem;
    return {};
}

std::string ForeignSession::run_frame(VSCore * core,
                                      const ForeignPlaneRef * src_refs,
                                      int src_count,
                                      const PrepareFn & prepare_fn,
                                      const RecordFn & record_fn) {
    if (dev_->is_lost()) {
        return "foreign Vulkan device was lost";
    }
    if (src_count <= 0 || src_count > kMaxPlanes) {
        return "invalid foreign source plane count";
    }

    char err[512] {};
    VSVulkanPlaneInfo in_infos[kMaxPlanes] {};
    ForeignBufferSlice src_slices[kMaxPlanes] {}, dst_slices[kMaxPlanes] {};
    ForeignPlaneRef dst_refs[kMaxPlanes] {};
    int dst_count = 0, num_chunks = 0;
    std::vector<uint64_t> touched;
    touched.reserve(kMaxPlanes * 2);
    uint64_t final_dev_seq = 0;
    struct PinGuard {
        ForeignDevice * dev;
        std::vector<uint64_t> * ids;
        uint64_t * seq;
        ~PinGuard() {
            dev->release_blocks(*ids, *seq);
        }
    } pin_guard { dev_.get(), &touched, &final_dev_seq };

    auto import_planes = [&](const ForeignPlaneRef * refs, int count,
                             const char * label, VSVulkanPlaneInfo * infos_out,
                             ForeignBufferSlice * slices_out) -> std::string {
        for (int i = 0; i < count; ++i) {
            VSVulkanPlaneInfo info {};
            if (core_gpu_->api->getGPUPlane(refs[i].frame, refs[i].plane,
                                            &info) != 0) {
                return std::string(label) + " " +
                       std::to_string(refs[i].plane) + " is not on the GPU";
            }
            if (auto e = vsfeel_plane_range_error(info, dev_->gpu(), label);
                !e.empty()) {
                return e;
            }
            if (infos_out) {
                infos_out[i] = info;
            }
            VSVulkanExportedMemory exp {};
            if (core_gpu_->api->exportGPUPlane(refs[i].frame, refs[i].plane,
                                               &exp, err, sizeof(err)) != 0) {
                return "exportGPUPlane("s + label + ") failed: " + err;
            }
            if (auto e = dev_->import_plane(exp, slices_out[i], touched);
                !e.empty()) {
                return e;
            }
        }
        return {};
    };

    // Import inputs before session_lock_ so CPU work overlaps the prior frame.
    if (auto e = import_planes(src_refs, src_count, "input plane", in_infos,
                               src_slices);
        !e.empty()) {
        return e;
    }

    std::unique_lock<std::mutex> lock(session_lock_);
    if (dev_->is_lost()) {
        return "foreign Vulkan device was lost";
    }
    const size_t slot = static_cast<size_t>(inflight_idx_);
    if (auto e = dev_->wait_timeline(foreign_timeline_, inflight_val_[slot]);
        !e.empty()) {
        return e;
    }
    if (auto e = prepare_fn(dst_refs, dst_count, num_chunks); !e.empty()) {
        return e;
    }
    if (dst_count <= 0 || dst_count > kMaxPlanes || num_chunks <= 0) {
        return "invalid foreign output configuration";
    }
    if (auto e = import_planes(dst_refs, dst_count, "output plane", nullptr,
                               dst_slices);
        !e.empty()) {
        return e;
    }

    const VSVulkanFunctions & vk = dev_->vk_;
    auto & cmds = slot_cmds_[slot];
    if (cmds.size() < static_cast<size_t>(num_chunks)) {
        const size_t add = static_cast<size_t>(num_chunks) - cmds.size();
        std::vector<VkCommandBuffer> extra(add, VK_NULL_HANDLE);
        if (VkResult r = alloc_cmds(vk, dev_->device_, cmd_pool_,
                                    static_cast<uint32_t>(add), extra.data());
            r != VK_SUCCESS) {
            return vk_err("foreign vkAllocateCommandBuffers", r);
        }
        cmds.insert(cmds.end(), extra.begin(), extra.end());
    }

    VkSemaphoreSubmitInfo waits[kMaxPlanes] {};
    VkSemaphore wait_core_sems[kMaxPlanes] {};
    uint32_t wait_count = 0;
    for (int i = 0; i < src_count; ++i) {
        if (in_infos[i].readySemaphore == VK_NULL_HANDLE ||
            in_infos[i].readyValue == 0) {
            continue;
        }
        VkSemaphore fsem = VK_NULL_HANDLE;
        if (auto e =
                import_input_semaphore(core, in_infos[i].readySemaphore, fsem);
            !e.empty()) {
            return e;
        }
        uint32_t j = 0;
        while (j < wait_count && waits[j].semaphore != fsem) {
            ++j;
        }
        if (j < wait_count) {
            waits[j].value = std::max(waits[j].value, in_infos[i].readyValue);
        } else {
            waits[wait_count] = { .sType =
                                      VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                  .semaphore = fsem,
                                  .value = in_infos[i].readyValue,
                                  .stageMask =
                                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT };
            wait_core_sems[wait_count++] = in_infos[i].readySemaphore;
        }
    }

    uint64_t last_signaled = 0;
    auto publish = [&](uint64_t val) {
        if (val == 0) {
            return;
        }
        for (int i = 0; i < dst_count; ++i) {
            core_gpu_->api->setGPUPlaneProducer(
                dst_refs[i].frame, dst_refs[i].plane, core_timeline_, val);
        }
        for (int i = 0; i < src_count; ++i) {
            core_gpu_->api->setGPUPlaneProducer(
                src_refs[i].frame, src_refs[i].plane, core_timeline_, val);
        }
        inflight_val_[slot] = std::max(inflight_val_[slot], val);
        inflight_idx_ = (inflight_idx_ + 1) % max_inflight_;
    };
    auto abort = [&](const std::string & msg) {
        publish(last_signaled);
        return msg;
    };

    for (int c = 0; c < num_chunks; ++c) {
        VkCommandBuffer cmd = cmds[static_cast<size_t>(c)];
        if (VkResult r = vk.vkResetCommandBuffer(cmd, 0); r != VK_SUCCESS) {
            return abort(vk_err("foreign vkResetCommandBuffer", r));
        }
        if (VkResult r = begin_one_time(vk, cmd); r != VK_SUCCESS) {
            return abort(vk_err("foreign vkBeginCommandBuffer", r));
        }
        if (c == 0) {
            emit_ext_barrier(vk, cmd, src_slices, src_count,
                             VK_QUEUE_FAMILY_EXTERNAL, dev_->queue_family_,
                             false);
        }
        record_fn(cmd, c, src_slices, dst_slices);
        if (c == num_chunks - 1) {
            emit_ext_barrier(vk, cmd, dst_slices, dst_count,
                             dev_->queue_family_, VK_QUEUE_FAMILY_EXTERNAL,
                             true);
        }
        if (VkResult r = vk.vkEndCommandBuffer(cmd); r != VK_SUCCESS) {
            return abort(vk_err("foreign vkEndCommandBuffer", r));
        }
        uint64_t dev_seq = 0;
        if (auto e = dev_->submit(cmd, c == 0 ? waits : nullptr,
                                  c == 0 ? wait_count : 0u, foreign_timeline_,
                                  &next_timeline_val_, dev_seq);
            !e.empty()) {
            return abort(e);
        }
        if (c == 0) {
            for (uint32_t j = 0; j < wait_count; ++j) {
                if (auto it = imported_sems_.find(wait_core_sems[j]);
                    it != imported_sems_.end()) {
                    it->second.second = dev_seq;
                }
            }
        }
        final_dev_seq = dev_seq;
        last_signaled = next_timeline_val_;
        last_submitted_val_ = last_signaled;
    }
    publish(last_signaled);
    return {};
}

VSGPUDrainResult ForeignSession::wait_idle() {
    if (!dev_ || last_submitted_val_ == 0) {
        return dev_ && dev_->is_lost() ? dev_->lost_drain() : gdDrained;
    }
    if (dev_->is_lost()) {
        return dev_->lost_drain();
    }
    if (foreign_timeline_ == VK_NULL_HANDLE) {
        return gdIncomplete;
    }
    VSGPUDrainResult drain = gdIncomplete;
    (void)dev_->wait_timeline(foreign_timeline_, last_submitted_val_, &drain);
    return drain;
}

void ForeignSession::destroy() {
    if (!dev_) {
        return;
    }
    const VSGPUDrainResult drain = wait_idle();
    const VSVulkanFunctions & vk = dev_->vk_;
    const VkDevice d = dev_->device_;
    if (vsGPUDrainSafeToDestroy(drain)) {
        vk.vkDestroyCommandPool(d, cmd_pool_, nullptr);
        for (auto & [_, entry] : imported_sems_) {
            vk.vkDestroySemaphore(d, entry.first, nullptr);
        }
        vk.vkDestroySemaphore(d, foreign_timeline_, nullptr);
        if (vram_res_ != nullptr && core_gpu_ != nullptr) {
            core_gpu_->api->releaseGPUMemoryReservation(vram_res_);
            vram_res_ = nullptr;
            reserved_bytes_ = 0;
        }
        if (core_timeline_ != nullptr && core_gpu_ != nullptr) {
            core_gpu_->api->freeGPUTimeline(core_timeline_);
            core_timeline_ = nullptr;
        }
    }
    cmd_pool_ = VK_NULL_HANDLE;
    slot_cmds_.clear();
    imported_sems_.clear();
    foreign_timeline_ = VK_NULL_HANDLE;
    dev_.reset();
}
