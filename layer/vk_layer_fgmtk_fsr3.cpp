#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <android/log.h>
#include <sys/stat.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "fsr3_gpu_pipeline.hpp"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "FGMTK_FSR3", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN,  "FGMTK_FSR3", __VA_ARGS__)

// Minimal Khronos Vulkan Layer Loader ABI (self-contained for Android NDK)
enum VkLayerFunction_ { VK_LAYER_LINK_INFO = 0 };
struct VkLayerInstanceLink {
    VkLayerInstanceLink* pNext;
    PFN_vkGetInstanceProcAddr pfnNextGetInstanceProcAddr;
    PFN_vkGetInstanceProcAddr pfnNextGetPhysicalDeviceProcAddr;
};
struct VkLayerInstanceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkLayerFunction_ function;
    union { VkLayerInstanceLink* pLayerInfo; } u;
};
struct VkLayerDeviceLink {
    VkLayerDeviceLink* pNext;
    PFN_vkGetInstanceProcAddr pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr pfnNextGetDeviceProcAddr;
};
struct VkLayerDeviceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkLayerFunction_ function;
    union { VkLayerDeviceLink* pLayerInfo; } u;
};
enum VkNegotiateLayerStructType { LAYER_NEGOTIATE_INTERFACE_STRUCT = 1 };
struct VkNegotiateLayerInterface {
    VkNegotiateLayerStructType sType;
    void* pNext;
    uint32_t loaderLayerInterfaceVersion;
    PFN_vkGetInstanceProcAddr pfnGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr pfnGetDeviceProcAddr;
    PFN_vkGetInstanceProcAddr pfnGetPhysicalDeviceProcAddr;
};

namespace {

using namespace fgmtk_fsr3;

inline void* dispatchKey(void* handle) {
    return *reinterpret_cast<void**>(handle);
}

inline int64_t nowNs() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

struct LiveConfig {
    bool enabled = true;
    bool useNpu = false;     // false = Mali-G615 FSR3 GPU Flow, true = MDLA 5.0 NPU (next step)
    bool sharpen = true;
    bool splitWipe = false;
    bool asyncPacing = true;
    float sharpness = 0.55f;
    int64_t lastCheckNs = 0;
    time_t lastMtime = 0;

    void maybeReload(int64_t now) {
        if (now - lastCheckNs < 500'000'000LL) return;
        lastCheckNs = now;
        struct stat st{};
        if (stat("/data/local/tmp/fgmtk_fsr3.cfg", &st) != 0 || st.st_mtime == lastMtime) return;
        lastMtime = st.st_mtime;
        std::ifstream f("/data/local/tmp/fgmtk_fsr3.cfg");
        std::string line;
        while (std::getline(f, line)) {
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            auto k = line.substr(0, eq);
            auto v = line.substr(eq + 1);
            if (k == "enabled") enabled = (v != "0");
            else if (k == "backend") useNpu = (v == "npu");
            else if (k == "sharpen") sharpen = (v != "0");
            else if (k == "split") splitWipe = (v == "1");
            else if (k == "pacing") asyncPacing = (v != "sync");
            else if (k == "sharpness") sharpness = std::clamp(std::stof(v), 0.0f, 1.0f);
        }
        LOGI("Config reloaded: enabled=%d backend=%s sharpen=%d(%.2f) async=%d",
             enabled, useNpu ? "npu" : "gpu", sharpen, sharpness, asyncPacing);
    }
};

struct InstanceData {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr nextGipa = nullptr;
    PFN_vkDestroyInstance destroyInstance = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties getPhysMemProps = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR getSurfCaps = nullptr;
};

struct QueueState {
    uint32_t familyIndex = 0;
    std::mutex mtx;
};

struct PendingRealPresent {
    VkQueue queue = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    uint32_t imageIndex = 0;
    VkSemaphore waitSem = VK_NULL_HANDLE;
    int64_t dueNs = 0;
};

struct DeviceData;

struct SwapchainData {
    DeviceData* dev = nullptr;
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::vector<VkImage> images;
    bool imagesFetched = false;
    Fsr3GpuPipeline gpuPipe;

    // Pacing state
    int64_t lastFrameNs = 0;
    int64_t smoothedDtNs = 16'666'667LL;
    int64_t fpsWindowNs = 0;
    uint32_t inFrames = 0;
    uint32_t outFrames = 0;

    // Async real-frame presenter
    std::mutex paceMtx;
    std::condition_variable paceCv;
    std::deque<PendingRealPresent> paceQ;
    bool paceStop = false;
    std::thread paceThread;

    void startPacer();
    void stopAndDrainPacer();
};

struct DeviceData {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physDev = VK_NULL_HANDLE;
    InstanceData* inst = nullptr;
    VkPhysicalDeviceMemoryProperties memProps{};
    DevFns fn{};
    std::mutex mapMtx;
    std::unordered_map<VkQueue, std::unique_ptr<QueueState>> queues;
    std::unordered_map<VkSwapchainKHR, std::unique_ptr<SwapchainData>> swapchains;
    LiveConfig cfg;

    QueueState* getQueueState(VkQueue q) {
        std::lock_guard<std::mutex> lk(mapMtx);
        auto& ptr = queues[q];
        if (!ptr) ptr = std::make_unique<QueueState>();
        return ptr.get();
    }
};

std::mutex g_globalMtx;
std::unordered_map<void*, std::unique_ptr<InstanceData>> g_instances;
std::unordered_map<void*, std::unique_ptr<DeviceData>> g_devices;

InstanceData* getInst(void* h) {
    std::lock_guard<std::mutex> lk(g_globalMtx);
    auto it = g_instances.find(dispatchKey(h));
    return it != g_instances.end() ? it->second.get() : nullptr;
}

DeviceData* getDev(void* h) {
    std::lock_guard<std::mutex> lk(g_globalMtx);
    auto it = g_devices.find(dispatchKey(h));
    return it != g_devices.end() ? it->second.get() : nullptr;
}

void SwapchainData::startPacer() {
    paceThread = std::thread([this]() {
        while (true) {
            PendingRealPresent item{};
            {
                std::unique_lock<std::mutex> lk(paceMtx);
                paceCv.wait(lk, [this]() { return paceStop || !paceQ.empty(); });
                if (paceQ.empty() && paceStop) break;
                item = paceQ.front();
                int64_t waitNs = item.dueNs - nowNs();
                if (waitNs > 300'000LL && !paceStop) {
                    paceCv.wait_for(lk, std::chrono::nanoseconds(waitNs));
                }
                if (paceQ.empty()) continue;
                item = paceQ.front();
                paceQ.pop_front();
            }
            auto* qs = dev->getQueueState(item.queue);
            std::lock_guard<std::mutex> qlk(qs->mtx);
            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            pi.waitSemaphoreCount = (item.waitSem != VK_NULL_HANDLE) ? 1u : 0u;
            pi.pWaitSemaphores = &item.waitSem;
            pi.swapchainCount = 1u;
            pi.pSwapchains = &item.swapchain;
            pi.pImageIndices = &item.imageIndex;
            dev->fn.queuePresentKHR(item.queue, &pi);
            outFrames++;
        }
    });
}

void SwapchainData::stopAndDrainPacer() {
    {
        std::lock_guard<std::mutex> lk(paceMtx);
        paceStop = true;
    }
    paceCv.notify_all();
    if (paceThread.joinable()) paceThread.join();
}

static VkLayerInstanceCreateInfo* findInstLayerInfo(const VkInstanceCreateInfo* ci) {
    auto* cur = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(ci->pNext));
    while (cur) {
        if (cur->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && cur->function == VK_LAYER_LINK_INFO)
            return cur;
        cur = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(cur->pNext));
    }
    return nullptr;
}

static VkLayerDeviceCreateInfo* findDevLayerInfo(const VkDeviceCreateInfo* ci) {
    auto* cur = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(ci->pNext));
    while (cur) {
        if (cur->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && cur->function == VK_LAYER_LINK_INFO)
            return cur;
        cur = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(cur->pNext));
    }
    return nullptr;
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateInstance(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance) {
    auto* lci = findInstLayerInfo(pCreateInfo);
    if (!lci || !lci->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    auto nextGipa = lci->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    lci->u.pLayerInfo = lci->u.pLayerInfo->pNext;

    auto nextCreate = reinterpret_cast<PFN_vkCreateInstance>(nextGipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = nextCreate(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    auto data = std::make_unique<InstanceData>();
    data->instance = *pInstance;
    data->nextGipa = nextGipa;
    data->destroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(nextGipa(*pInstance, "vkDestroyInstance"));
    data->getPhysMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(nextGipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties"));
    data->getSurfCaps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(nextGipa(*pInstance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));

    std::lock_guard<std::mutex> lk(g_globalMtx);
    g_instances[dispatchKey(*pInstance)] = std::move(data);
    LOGI("VK_LAYER_FGMTK_fsr3 attached to VkInstance");
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    if (!instance) return;
    std::unique_ptr<InstanceData> data;
    {
        std::lock_guard<std::mutex> lk(g_globalMtx);
        auto it = g_instances.find(dispatchKey(instance));
        if (it != g_instances.end()) { data = std::move(it->second); g_instances.erase(it); }
    }
    if (data && data->destroyInstance) data->destroyInstance(instance, pAllocator);
}

#define LOAD_DEV_FN(dst, name) d->fn.dst = reinterpret_cast<decltype(d->fn.dst)>(nextGdpa(*pDevice, #name))

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateDevice(
    VkPhysicalDevice physDev,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice) {
    auto* lci = findDevLayerInfo(pCreateInfo);
    if (!lci || !lci->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    auto nextGipa = lci->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    auto nextGdpa = lci->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    lci->u.pLayerInfo = lci->u.pLayerInfo->pNext;

    auto nextCreate = reinterpret_cast<PFN_vkCreateDevice>(nextGipa(VK_NULL_HANDLE, "vkCreateDevice"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = nextCreate(physDev, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    auto d = std::make_unique<DeviceData>();
    d->device = *pDevice;
    d->physDev = physDev;
    d->inst = getInst(physDev);
    if (d->inst && d->inst->getPhysMemProps) {
        d->inst->getPhysMemProps(physDev, &d->memProps);
    }
    d->fn.getDeviceProcAddr = nextGdpa;
    LOAD_DEV_FN(destroyDevice, vkDestroyDevice);
    LOAD_DEV_FN(deviceWaitIdle, vkDeviceWaitIdle);
    LOAD_DEV_FN(getDeviceQueue, vkGetDeviceQueue);
    LOAD_DEV_FN(getDeviceQueue2, vkGetDeviceQueue2);
    LOAD_DEV_FN(queueSubmit, vkQueueSubmit);
    LOAD_DEV_FN(queueSubmit2, vkQueueSubmit2);
    LOAD_DEV_FN(queueWaitIdle, vkQueueWaitIdle);
    LOAD_DEV_FN(createSwapchainKHR, vkCreateSwapchainKHR);
    LOAD_DEV_FN(destroySwapchainKHR, vkDestroySwapchainKHR);
    LOAD_DEV_FN(getSwapchainImagesKHR, vkGetSwapchainImagesKHR);
    LOAD_DEV_FN(acquireNextImageKHR, vkAcquireNextImageKHR);
    LOAD_DEV_FN(queuePresentKHR, vkQueuePresentKHR);
    LOAD_DEV_FN(createBuffer, vkCreateBuffer);
    LOAD_DEV_FN(destroyBuffer, vkDestroyBuffer);
    LOAD_DEV_FN(getBufferMemoryRequirements, vkGetBufferMemoryRequirements);
    LOAD_DEV_FN(bindBufferMemory, vkBindBufferMemory);
    LOAD_DEV_FN(mapMemory, vkMapMemory);
    LOAD_DEV_FN(unmapMemory, vkUnmapMemory);
    LOAD_DEV_FN(cmdClearColorImage, vkCmdClearColorImage);
    LOAD_DEV_FN(createImage, vkCreateImage);
    LOAD_DEV_FN(destroyImage, vkDestroyImage);
    LOAD_DEV_FN(getImageMemoryRequirements, vkGetImageMemoryRequirements);
    LOAD_DEV_FN(allocateMemory, vkAllocateMemory);
    LOAD_DEV_FN(freeMemory, vkFreeMemory);
    LOAD_DEV_FN(bindImageMemory, vkBindImageMemory);
    LOAD_DEV_FN(createImageView, vkCreateImageView);
    LOAD_DEV_FN(destroyImageView, vkDestroyImageView);
    LOAD_DEV_FN(createSampler, vkCreateSampler);
    LOAD_DEV_FN(destroySampler, vkDestroySampler);
    LOAD_DEV_FN(createShaderModule, vkCreateShaderModule);
    LOAD_DEV_FN(destroyShaderModule, vkDestroyShaderModule);
    LOAD_DEV_FN(createDescriptorSetLayout, vkCreateDescriptorSetLayout);
    LOAD_DEV_FN(destroyDescriptorSetLayout, vkDestroyDescriptorSetLayout);
    LOAD_DEV_FN(createPipelineLayout, vkCreatePipelineLayout);
    LOAD_DEV_FN(destroyPipelineLayout, vkDestroyPipelineLayout);
    LOAD_DEV_FN(createComputePipelines, vkCreateComputePipelines);
    LOAD_DEV_FN(destroyPipeline, vkDestroyPipeline);
    LOAD_DEV_FN(createDescriptorPool, vkCreateDescriptorPool);
    LOAD_DEV_FN(destroyDescriptorPool, vkDestroyDescriptorPool);
    LOAD_DEV_FN(allocateDescriptorSets, vkAllocateDescriptorSets);
    LOAD_DEV_FN(updateDescriptorSets, vkUpdateDescriptorSets);
    LOAD_DEV_FN(createCommandPool, vkCreateCommandPool);
    LOAD_DEV_FN(destroyCommandPool, vkDestroyCommandPool);
    LOAD_DEV_FN(allocateCommandBuffers, vkAllocateCommandBuffers);
    LOAD_DEV_FN(beginCommandBuffer, vkBeginCommandBuffer);
    LOAD_DEV_FN(endCommandBuffer, vkEndCommandBuffer);
    LOAD_DEV_FN(resetCommandBuffer, vkResetCommandBuffer);
    LOAD_DEV_FN(createSemaphore, vkCreateSemaphore);
    LOAD_DEV_FN(destroySemaphore, vkDestroySemaphore);
    LOAD_DEV_FN(createFence, vkCreateFence);
    LOAD_DEV_FN(destroyFence, vkDestroyFence);
    LOAD_DEV_FN(waitForFences, vkWaitForFences);
    LOAD_DEV_FN(resetFences, vkResetFences);
    LOAD_DEV_FN(cmdPipelineBarrier, vkCmdPipelineBarrier);
    LOAD_DEV_FN(cmdBlitImage, vkCmdBlitImage);
    LOAD_DEV_FN(cmdBindPipeline, vkCmdBindPipeline);
    LOAD_DEV_FN(cmdBindDescriptorSets, vkCmdBindDescriptorSets);
    LOAD_DEV_FN(cmdPushConstants, vkCmdPushConstants);
    LOAD_DEV_FN(cmdDispatch, vkCmdDispatch);

    std::lock_guard<std::mutex> lk(g_globalMtx);
    g_devices[dispatchKey(*pDevice)] = std::move(d);
    LOGI("VK_LAYER_FGMTK_fsr3 hooked VkDevice");
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    if (!device) return;
    std::unique_ptr<DeviceData> d;
    {
        std::lock_guard<std::mutex> lk(g_globalMtx);
        auto it = g_devices.find(dispatchKey(device));
        if (it != g_devices.end()) { d = std::move(it->second); g_devices.erase(it); }
    }
    if (d) {
        for (auto& kv : d->swapchains) {
            kv.second->stopAndDrainPacer();
            kv.second->gpuPipe.destroy();
        }
        d->swapchains.clear();
        if (d->fn.destroyDevice) d->fn.destroyDevice(device, pAllocator);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkGetDeviceQueue(VkDevice device, uint32_t qFam, uint32_t qIdx, VkQueue* pQueue) {
    auto* d = getDev(device);
    d->fn.getDeviceQueue(device, qFam, qIdx, pQueue);
    if (pQueue && *pQueue) d->getQueueState(*pQueue)->familyIndex = qFam;
}

VKAPI_ATTR void VKAPI_CALL hook_vkGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* pInfo, VkQueue* pQueue) {
    auto* d = getDev(device);
    d->fn.getDeviceQueue2(device, pInfo, pQueue);
    if (pQueue && *pQueue && pInfo) d->getQueueState(*pQueue)->familyIndex = pInfo->queueFamilyIndex;
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* pSubmits, VkFence fence) {
    auto* d = getDev(queue);
    auto* qs = d->getQueueState(queue);
    std::lock_guard<std::mutex> lk(qs->mtx);
    return d->fn.queueSubmit(queue, count, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* pSubmits, VkFence fence) {
    auto* d = getDev(queue);
    auto* qs = d->getQueueState(queue);
    std::lock_guard<std::mutex> lk(qs->mtx);
    return d->fn.queueSubmit2(queue, count, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueWaitIdle(VkQueue queue) {
    auto* d = getDev(queue);
    auto* qs = d->getQueueState(queue);
    std::lock_guard<std::mutex> lk(qs->mtx);
    return d->fn.queueWaitIdle(queue);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSwapchainKHR* pSwapchain) {
    auto* d = getDev(device);
    VkSwapchainCreateInfoKHR mod = *pCreateInfo;

    if (d->inst && d->inst->getSurfCaps && d->physDev) {
        VkSurfaceCapabilitiesKHR caps{};
        if (d->inst->getSurfCaps(d->physDev, mod.surface, &caps) == VK_SUCCESS) {
            uint32_t wanted = std::max(mod.minImageCount + 2u, 5u);
            if (caps.maxImageCount > 0) wanted = std::min(wanted, caps.maxImageCount);
            mod.minImageCount = std::max(mod.minImageCount, wanted);
            VkImageUsageFlags extra = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            mod.imageUsage |= (extra & caps.supportedUsageFlags);
        }
    }

    VkResult res = d->fn.createSwapchainKHR(device, &mod, pAllocator, pSwapchain);
    if (res != VK_SUCCESS) return res;

    auto sw = std::make_unique<SwapchainData>();
    sw->dev = d;
    sw->handle = *pSwapchain;
    sw->extent = mod.imageExtent;
    sw->format = mod.imageFormat;
    sw->fpsWindowNs = nowNs();

    uint32_t imgCount = 0;
    if (d->fn.getSwapchainImagesKHR(device, *pSwapchain, &imgCount, nullptr) == VK_SUCCESS && imgCount > 0) {
        sw->images.resize(imgCount);
        if (d->fn.getSwapchainImagesKHR(device, *pSwapchain, &imgCount, sw->images.data()) == VK_SUCCESS) {
            sw->imagesFetched = true;
        }
    }
    sw->startPacer();
    LOGI("Swapchain hooked: %ux%u fmt=%d images=%zu", mod.imageExtent.width, mod.imageExtent.height,
         static_cast<int>(mod.imageFormat), sw->images.size());

    std::lock_guard<std::mutex> lk(d->mapMtx);
    d->swapchains[*pSwapchain] = std::move(sw);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* pAllocator) {
    auto* d = getDev(device);
    std::unique_ptr<SwapchainData> sw;
    {
        std::lock_guard<std::mutex> lk(d->mapMtx);
        auto it = d->swapchains.find(swapchain);
        if (it != d->swapchains.end()) { sw = std::move(it->second); d->swapchains.erase(it); }
    }
    if (sw) {
        sw->stopAndDrainPacer();
        if (d->fn.deviceWaitIdle) d->fn.deviceWaitIdle(device);
        sw->gpuPipe.destroy();
    }
    d->fn.destroySwapchainKHR(device, swapchain, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    auto* d = getDev(queue);
    auto* qs = d->getQueueState(queue);
    int64_t tNow = nowNs();
    d->cfg.maybeReload(tNow);

    if (!d->cfg.enabled || !pPresentInfo || pPresentInfo->swapchainCount != 1) {
        std::lock_guard<std::mutex> lk(qs->mtx);
        return d->fn.queuePresentKHR(queue, pPresentInfo);
    }

    SwapchainData* sw = nullptr;
    {
        std::lock_guard<std::mutex> lk(d->mapMtx);
        auto it = d->swapchains.find(pPresentInfo->pSwapchains[0]);
        if (it != d->swapchains.end()) sw = it->second.get();
    }
    if (!sw || !sw->imagesFetched || pPresentInfo->pImageIndices[0] >= sw->images.size()) {
        std::lock_guard<std::mutex> lk(qs->mtx);
        return d->fn.queuePresentKHR(queue, pPresentInfo);
    }

    if (!sw->gpuPipe.ready() && sw->extent.width >= 64 && sw->extent.height >= 64) {
        if (!sw->gpuPipe.init(d->device, d->fn, d->memProps, qs->familyIndex, sw->extent.width, sw->extent.height)) {
            LOGW("FSR3 GPU pipeline init failed, passing through");
            std::lock_guard<std::mutex> lk(qs->mtx);
            return d->fn.queuePresentKHR(queue, pPresentInfo);
        }
        LOGI("FSR3 GPU pipeline ready (%ux%u, AMD FidelityFX OpticalFlow v1.1.4 + Mali-G615 wave16)", sw->extent.width, sw->extent.height);
    }

    // Update smoothed input frame interval
    if (sw->lastFrameNs > 0) {
        int64_t dt = std::clamp<int64_t>(tNow - sw->lastFrameNs, 8'000'000LL, 50'000'000LL);
        sw->smoothedDtNs = (sw->smoothedDtNs * 4LL + dt) / 5LL;
    }
    sw->lastFrameNs = tNow;
    sw->inFrames++;

    uint32_t realIdx = pPresentInfo->pImageIndices[0];
    uint32_t slotIdx = 0;
    FrameSlot& slot = sw->gpuPipe.acquireSlot(slotIdx);

    // Non-blocking acquire for T0.5 swapchain image (2ms max -> never deadlocks)
    uint32_t synthIdx = UINT32_MAX;
    VkResult acqRes = d->fn.acquireNextImageKHR(d->device, sw->handle, 2'000'000ULL, slot.semSynthAcq, VK_NULL_HANDLE, &synthIdx);
    bool doSynth = (acqRes == VK_SUCCESS || acqRes == VK_SUBOPTIMAL_KHR) &&
                   synthIdx < sw->images.size() && synthIdx != realIdx;

    uint32_t interpFlags = (d->cfg.sharpen ? 1u : 0u) | (d->cfg.splitWipe ? 2u : 0u);
    sw->gpuPipe.recordFrame(slot, slotIdx, sw->images[realIdx],
                            doSynth ? sw->images[synthIdx] : VK_NULL_HANDLE,
                            doSynth, d->cfg.sharpness, interpFlags);

    std::vector<VkSemaphore> waits(pPresentInfo->pWaitSemaphores,
                                   pPresentInfo->pWaitSemaphores + pPresentInfo->waitSemaphoreCount);
    std::vector<VkPipelineStageFlags> stages(waits.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    if (doSynth) {
        waits.push_back(slot.semSynthAcq);
        stages.push_back(VK_PIPELINE_STAGE_TRANSFER_BIT);
    }

    VkSemaphore sigs[2] = { slot.semRealOut, slot.semSynthOut };
    VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    sub.waitSemaphoreCount = static_cast<uint32_t>(waits.size());
    sub.pWaitSemaphores = waits.data();
    sub.pWaitDstStageMask = stages.data();
    sub.commandBufferCount = 1u;
    sub.pCommandBuffers = &slot.cmd;
    sub.signalSemaphoreCount = doSynth ? 2u : 1u;
    sub.pSignalSemaphores = sigs;

    VkResult presRes = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> lk(qs->mtx);
        d->fn.queueSubmit(queue, 1, &sub, slot.fence);
        if (doSynth) {
            VkPresentInfoKHR piMid{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            piMid.waitSemaphoreCount = 1u;
            piMid.pWaitSemaphores = &slot.semSynthOut;
            piMid.swapchainCount = 1u;
            piMid.pSwapchains = &sw->handle;
            piMid.pImageIndices = &synthIdx;
            d->fn.queuePresentKHR(queue, &piMid);
            sw->outFrames++;
        } else {
            VkPresentInfoKHR piReal{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            piReal.waitSemaphoreCount = 1u;
            piReal.pWaitSemaphores = &slot.semRealOut;
            piReal.swapchainCount = 1u;
            piReal.pSwapchains = &sw->handle;
            piReal.pImageIndices = &realIdx;
            presRes = d->fn.queuePresentKHR(queue, &piReal);
            sw->outFrames++;
        }
    }

    if (doSynth) {
        int64_t halfDt = std::clamp<int64_t>(sw->smoothedDtNs / 2LL - 1'500'000LL, 4'000'000LL, 20'000'000LL);
        if (d->cfg.asyncPacing) {
            {
                std::lock_guard<std::mutex> plk(sw->paceMtx);
                sw->paceQ.push_back({queue, sw->handle, realIdx, slot.semRealOut, nowNs() + halfDt});
            }
            sw->paceCv.notify_one();
        } else {
            std::this_thread::sleep_for(std::chrono::nanoseconds(halfDt));
            std::lock_guard<std::mutex> lk(qs->mtx);
            VkPresentInfoKHR piReal{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            piReal.waitSemaphoreCount = 1u;
            piReal.pWaitSemaphores = &slot.semRealOut;
            piReal.swapchainCount = 1u;
            piReal.pSwapchains = &sw->handle;
            piReal.pImageIndices = &realIdx;
            presRes = d->fn.queuePresentKHR(queue, &piReal);
            sw->outFrames++;
        }
    }

    if (tNow - sw->fpsWindowNs >= 2'000'000'000LL) {
        double secs = (tNow - sw->fpsWindowNs) / 1e9;
        LOGI("FSR3 %ux%u | %.1f -> %.1f FPS | dt=%.2fms",
             sw->extent.width, sw->extent.height,
             sw->inFrames / secs, sw->outFrames / secs, sw->smoothedDtNs / 1e6);
        sw->fpsWindowNs = tNow;
        sw->inFrames = 0;
        sw->outFrames = 0;
    }

    if (pPresentInfo->pResults) pPresentInfo->pResults[0] = presRes;
    return presRes;
}

} // namespace

extern "C" {

static const VkLayerProperties kFgmtkLayerProps = {
    "VK_LAYER_FGMTK_fsr3",
    VK_MAKE_API_VERSION(0, 1, 3, 247),
    1,
    "FG-MTK Offline FSR 3 Swapchain Frame Generation"
};

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(uint32_t* pPropertyCount, VkLayerProperties* pProperties) {
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    if (!pProperties) { *pPropertyCount = 1; return VK_SUCCESS; }
    if (*pPropertyCount == 0) return VK_INCOMPLETE;
    *pProperties = kFgmtkLayerProps;
    *pPropertyCount = 1;
    return VK_SUCCESS;
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* pProperties) {
    if (pLayerName && std::strcmp(pLayerName, kFgmtkLayerProps.layerName) == 0) {
        if (pPropertyCount) *pPropertyCount = 0;
        return VK_SUCCESS;
    }
    return VK_ERROR_LAYER_NOT_PRESENT;
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceLayerProperties(VkPhysicalDevice, uint32_t* pPropertyCount, VkLayerProperties* pProperties) {
    return vkEnumerateInstanceLayerProperties(pPropertyCount, pProperties);
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(VkPhysicalDevice, const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* pProperties) {
    if (pLayerName && std::strcmp(pLayerName, kFgmtkLayerProps.layerName) == 0) {
        if (pPropertyCount) *pPropertyCount = 0;
        return VK_SUCCESS;
    }
    return VK_ERROR_LAYER_NOT_PRESENT;
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)   return reinterpret_cast<PFN_vkVoidFunction>(vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyDevice") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(hook_vkDestroyDevice);
    if (std::strcmp(pName, "vkGetDeviceQueue") == 0)      return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetDeviceQueue);
    if (std::strcmp(pName, "vkGetDeviceQueue2") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(hook_vkGetDeviceQueue2);
    if (std::strcmp(pName, "vkQueueSubmit") == 0)         return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueSubmit);
    if (std::strcmp(pName, "vkQueueWaitIdle") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueWaitIdle);
    if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)  return reinterpret_cast<PFN_vkVoidFunction>(hook_vkCreateSwapchainKHR);
    if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hook_vkDestroySwapchainKHR);
    if (std::strcmp(pName, "vkQueuePresentKHR") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueuePresentKHR);
    auto* d = getDev(device);
    if (!d || !d->fn.getDeviceProcAddr) return nullptr;
    if (std::strcmp(pName, "vkQueueSubmit2") == 0) {
        return d->fn.queueSubmit2 ? reinterpret_cast<PFN_vkVoidFunction>(hook_vkQueueSubmit2) : nullptr;
    }
    return d->fn.getDeviceProcAddr(device, pName);
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(vkGetInstanceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)      return reinterpret_cast<PFN_vkVoidFunction>(hook_vkCreateInstance);
    if (std::strcmp(pName, "vkDestroyInstance") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(hook_vkDestroyInstance);
    if (std::strcmp(pName, "vkCreateDevice") == 0)        return reinterpret_cast<PFN_vkVoidFunction>(hook_vkCreateDevice);
    if (std::strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(vkEnumerateInstanceLayerProperties);
    if (std::strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0) return reinterpret_cast<PFN_vkVoidFunction>(vkEnumerateInstanceExtensionProperties);
    if (std::strcmp(pName, "vkEnumerateDeviceLayerProperties") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(vkEnumerateDeviceLayerProperties);
    if (std::strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0)   return reinterpret_cast<PFN_vkVoidFunction>(vkEnumerateDeviceExtensionProperties);
    auto* inst = getInst(instance);
    return (inst && inst->nextGipa) ? inst->nextGipa(instance, pName) : nullptr;
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pVersionStruct->loaderLayerInterfaceVersion > 2)
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    pVersionStruct->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}

} // extern "C"
