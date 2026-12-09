#pragma once
#include <android/hardware_buffer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#include "fgmtk_model.hpp"
#include "downscale_tex.spv.h"
#include "warp_raw.spv.h"
#include "warp_sharp.spv.h"

#ifndef VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME
#define VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME "VK_ANDROID_external_memory_android_hardware_buffer"
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID 0x00000400
#define VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID ((VkStructureType)1000129001)
#define VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID ((VkStructureType)1000129003)

struct VkAndroidHardwareBufferPropertiesANDROID {
    VkStructureType sType;
    void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeBits;
};

struct VkImportAndroidHardwareBufferInfoANDROID {
    VkStructureType sType;
    const void* pNext;
    struct AHardwareBuffer* buffer;
};

typedef VkResult (VKAPI_PTR *PFN_vkGetAndroidHardwareBufferPropertiesANDROID)(
    VkDevice device, const struct AHardwareBuffer* buffer,
    VkAndroidHardwareBufferPropertiesANDROID* pProperties);
#endif

struct NeuronModel;
struct NeuronCompilation;
struct NeuronExecution;
struct NeuronMemory;
struct NeuronDevice;

struct NeuronOperandType {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t* dimensions;
    float scale;
    int32_t zeroPoint;
};

enum {
    NEURON_NO_ERROR = 0,
    NEURON_INT32 = 1,
    NEURON_TENSOR_FLOAT16 = 8,
    NEURON_CONV_2D = 3,
    NEURON_FUSED_NONE = 0,
    NEURON_FUSED_RELU = 1,
    NEURON_PADDING_SAME = 1,
    NEURON_PREFER_SUSTAINED_SPEED = 2,
    NEURON_PRIORITY_HIGH = 110,
};

struct FgStepTimings {
    double downscaleMs = 0.0;
    double npuMs = 0.0;
    double warpMs = 0.0;
    double totalMs = 0.0;
};

class FgMtkEngine {
public:
    bool init(uint32_t inW, uint32_t inH, uint32_t outW, uint32_t outH,
              const FgModelSpec& spec, const std::string& cacheDir = "/data/local/tmp/fgmtk_cache") {
        inW_ = inW; inH_ = inH; outW_ = outW; outH_ = outH;
        lowW_ = spec.inW; lowH_ = spec.inH;

        if (!initNeuron(spec, cacheDir)) return false;
        if (!initVulkan()) return false;

        // Bind Neuron execution to GPU-only shared AHardwareBuffers
        napi_.execCreate(comp_, &exec_);
        napi_.execSetBoostHint(exec_, 100);
        if (napi_.execSetCacheFlushHint) napi_.execSetCacheFlushHint(exec_, 0);
        if (napi_.execSetInputFromMemory(exec_, 0, nullptr, sharedLow_.nmem, 0, lowBytes_) != NEURON_NO_ERROR ||
            napi_.execSetOutputFromMemory(exec_, 0, nullptr, sharedFlow_.nmem, 0, flowBytes_) != NEURON_NO_ERROR) {
            std::fprintf(stderr, "[FGMTK] Failed to bind AHardwareBuffer to NeuronExecution\n");
            return false;
        }
        return true;
    }

    // Upload RGBA8 frame (slot 0 = T0, slot 1 = T1) into DEVICE_LOCAL VkImage
    void uploadFrame(int slot, const uint8_t* rgbaData) {
        size_t bytes = size_t(inW_) * inH_ * 4;
        std::memcpy(stageIn_[slot].mapped, rgbaData, bytes);

        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer_(cmdXfer_, &cbbi);

        VkImageMemoryBarrier toDst{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            inImg_[slot].img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
        };
        vkCmdPipelineBarrier_(cmdXfer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &toDst);

        VkBufferImageCopy region{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {inW_, inH_, 1}};
        vkCmdCopyBufferToImage_(cmdXfer_, stageIn_[slot].buf, inImg_[slot].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        VkImageMemoryBarrier toRead{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            inImg_[slot].img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
        };
        vkCmdPipelineBarrier_(cmdXfer_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &toRead);

        vkEndCommandBuffer_(cmdXfer_);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdXfer_, 0, nullptr};
        vkQueueSubmit_(queue_, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle_(queue_);
    }

    bool step(float sharpness, bool sceneCut, FgStepTimings* outTimings = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        VkSubmitInfo subDs{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdDs_, 0, nullptr};
        vkQueueSubmit_(queue_, 1, &subDs, VK_NULL_HANDLE);
        vkQueueWaitIdle_(queue_);
        auto t1 = std::chrono::steady_clock::now();

        if (!sceneCut) {
            if (napi_.execCompute(exec_) != NEURON_NO_ERROR) return false;
        }
        auto t2 = std::chrono::steady_clock::now();

        recordWarpCmd(sharpness, sceneCut ? 1u : 0u);
        VkSubmitInfo subWp{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdWp_, 0, nullptr};
        vkQueueSubmit_(queue_, 1, &subWp, VK_NULL_HANDLE);
        vkQueueWaitIdle_(queue_);
        auto t3 = std::chrono::steady_clock::now();

        if (outTimings) {
            outTimings->downscaleMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            outTimings->npuMs       = std::chrono::duration<double, std::milli>(t2 - t1).count();
            outTimings->warpMs      = std::chrono::duration<double, std::milli>(t3 - t2).count();
            outTimings->totalMs     = std::chrono::duration<double, std::milli>(t3 - t0).count();
        }
        return true;
    }

    void readbackOutput(std::vector<uint8_t>& rgbaOut) {
        size_t bytes = size_t(outW_) * outH_ * 4;
        rgbaOut.resize(bytes);

        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer_(cmdXfer_, &cbbi);

        VkImageMemoryBarrier toSrc{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            outImg_.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
        };
        vkCmdPipelineBarrier_(cmdXfer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &toSrc);

        VkBufferImageCopy region{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {outW_, outH_, 1}};
        vkCmdCopyImageToBuffer_(cmdXfer_, outImg_.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stageOut_.buf, 1, &region);

        VkImageMemoryBarrier toGen{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            outImg_.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
        };
        vkCmdPipelineBarrier_(cmdXfer_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &toGen);

        vkEndCommandBuffer_(cmdXfer_);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdXfer_, 0, nullptr};
        vkQueueSubmit_(queue_, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle_(queue_);

        std::memcpy(rgbaOut.data(), stageOut_.mapped, bytes);
    }

    double compileTimeMs() const { return compileMs_; }
    uint32_t flowWidth() const { return flowW_; }
    uint32_t flowHeight() const { return flowH_; }

    ~FgMtkEngine() {
        if (exec_ && napi_.execFree) napi_.execFree(exec_);
        if (napi_.memFree) {
            if (sharedLow_.nmem) napi_.memFree(sharedLow_.nmem);
            if (sharedFlow_.nmem) napi_.memFree(sharedFlow_.nmem);
        }
        if (dev_) {
            vkDestroyBuffer_(dev_, sharedLow_.buf, nullptr); vkFreeMemory_(dev_, sharedLow_.mem, nullptr);
            vkDestroyBuffer_(dev_, sharedFlow_.buf, nullptr); vkFreeMemory_(dev_, sharedFlow_.mem, nullptr);
            if (sharedLow_.ahwb) AHardwareBuffer_release(sharedLow_.ahwb);
            if (sharedFlow_.ahwb) AHardwareBuffer_release(sharedFlow_.ahwb);

            for (int i = 0; i < 2; ++i) {
                vkDestroyBuffer_(dev_, stageIn_[i].buf, nullptr); vkFreeMemory_(dev_, stageIn_[i].mem, nullptr);
                vkDestroyImageView_(dev_, inImg_[i].view, nullptr); vkDestroyImage_(dev_, inImg_[i].img, nullptr); vkFreeMemory_(dev_, inImg_[i].mem, nullptr);
            }
            vkDestroyBuffer_(dev_, stageOut_.buf, nullptr); vkFreeMemory_(dev_, stageOut_.mem, nullptr);
            vkDestroyImageView_(dev_, outImg_.view, nullptr); vkDestroyImage_(dev_, outImg_.img, nullptr); vkFreeMemory_(dev_, outImg_.mem, nullptr);

            vkDestroySampler_(dev_, sampler_, nullptr);
            vkDestroyCommandPool_(dev_, cmdPool_, nullptr);
            vkDestroyDescriptorPool_(dev_, dpool_, nullptr);
            vkDestroyPipeline_(dev_, dsPipe_, nullptr); vkDestroyPipelineLayout_(dev_, dsPL_, nullptr); vkDestroyDescriptorSetLayout_(dev_, dsDSL_, nullptr); vkDestroyShaderModule_(dev_, dsSM_, nullptr);
            vkDestroyPipeline_(dev_, wpPipeRaw_, nullptr); vkDestroyPipeline_(dev_, wpPipeSharp_, nullptr); vkDestroyPipelineLayout_(dev_, wpPL_, nullptr); vkDestroyDescriptorSetLayout_(dev_, wpDSL_, nullptr); vkDestroyShaderModule_(dev_, wpSMRaw_, nullptr); vkDestroyShaderModule_(dev_, wpSMSharp_, nullptr);
            vkDestroyDevice_(dev_, nullptr);
        }
        if (instance_) vkDestroyInstance_(instance_, nullptr);
        if (comp_ && napi_.compFree) napi_.compFree(comp_);
        if (model_ && napi_.modelFree) napi_.modelFree(model_);
        if (vkLib_) dlclose(vkLib_);
        if (nlib_) dlclose(nlib_);
    }

private:
    struct NeuronAPI {
        int (*getDeviceCount)(uint32_t*);
        int (*getDevice)(uint32_t, NeuronDevice**);
        int (*deviceGetName)(const NeuronDevice*, const char**);
        int (*modelCreate)(NeuronModel**);
        void (*modelFree)(NeuronModel*);
        int (*modelAddOperand)(NeuronModel*, const NeuronOperandType*);
        int (*modelSetOperandValue)(NeuronModel*, int32_t, const void*, size_t);
        int (*modelAddOperation)(NeuronModel*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
        int (*modelIdentifyInputsAndOutputs)(NeuronModel*, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
        int (*modelFinish)(NeuronModel*);
        int (*compCreateForDevices)(const NeuronModel*, const NeuronDevice* const*, uint32_t, NeuronCompilation**);
        void (*compFree)(NeuronCompilation*);
        int (*compSetCaching)(NeuronCompilation*, const char*, const uint8_t*);
        int (*compSetPreference)(NeuronCompilation*, int32_t);
        int (*compSetPriority)(NeuronCompilation*, int32_t);
        int (*compFinish)(NeuronCompilation*);
        int (*compGetInputPaddedSize)(NeuronCompilation*, int32_t, size_t*);
        int (*compGetOutputPaddedSize)(NeuronCompilation*, int32_t, size_t*);
        int (*execCreate)(NeuronCompilation*, NeuronExecution**);
        void (*execFree)(NeuronExecution*);
        int (*execSetBoostHint)(NeuronExecution*, uint8_t);
        int (*execSetCacheFlushHint)(NeuronExecution*, uint8_t);
        int (*execSetInputFromMemory)(NeuronExecution*, int32_t, const NeuronOperandType*, const NeuronMemory*, size_t, size_t);
        int (*execSetOutputFromMemory)(NeuronExecution*, int32_t, const NeuronOperandType*, const NeuronMemory*, size_t, size_t);
        int (*execCompute)(NeuronExecution*);
        int (*memCreateFromAHWB)(const AHardwareBuffer*, NeuronMemory**);
        void (*memFree)(NeuronMemory*);
    } napi_{};

    struct SharedBuffer {
        AHardwareBuffer* ahwb = nullptr;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        NeuronMemory* nmem = nullptr;
    };
    struct DeviceImage {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };
    struct StagingBuf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void* mapped = nullptr;
    };

    struct DownscalePC { uint32_t fullW, fullH, lowW, lowH; };
    struct WarpPC {
        uint32_t inW, inH, outW, outH, flowW, flowH;
        float sharpness;
        uint32_t sceneCut;
    };

    uint32_t inW_ = 0, inH_ = 0, outW_ = 0, outH_ = 0;
    uint32_t lowW_ = 0, lowH_ = 0, flowW_ = 0, flowH_ = 0;
    size_t lowBytes_ = 0, flowBytes_ = 0, lowPad_ = 0, flowPad_ = 0;
    double compileMs_ = 0.0;

    void* nlib_ = nullptr;
    NeuronDevice* mdlaDev_ = nullptr;
    NeuronModel* model_ = nullptr;
    NeuronCompilation* comp_ = nullptr;
    NeuronExecution* exec_ = nullptr;

    void* vkLib_ = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t compQF_ = 0;
    VkPhysicalDeviceMemoryProperties memProps_{};

    DeviceImage inImg_[2]{}, outImg_{};
    StagingBuf stageIn_[2]{}, stageOut_{};
    SharedBuffer sharedLow_{}, sharedFlow_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSet dsets_[2]{};
    VkShaderModule dsSM_ = VK_NULL_HANDLE, wpSMRaw_ = VK_NULL_HANDLE, wpSMSharp_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsDSL_ = VK_NULL_HANDLE, wpDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout dsPL_ = VK_NULL_HANDLE, wpPL_ = VK_NULL_HANDLE;
    VkPipeline dsPipe_ = VK_NULL_HANDLE, wpPipeRaw_ = VK_NULL_HANDLE, wpPipeSharp_ = VK_NULL_HANDLE;
    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmdDs_ = VK_NULL_HANDLE, cmdWp_ = VK_NULL_HANDLE, cmdXfer_ = VK_NULL_HANDLE;

    PFN_vkDestroyInstance vkDestroyInstance_ = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
    PFN_vkCreateImage vkCreateImage_ = nullptr;
    PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements_ = nullptr;
    PFN_vkBindImageMemory vkBindImageMemory_ = nullptr;
    PFN_vkDestroyImage vkDestroyImage_ = nullptr;
    PFN_vkCreateImageView vkCreateImageView_ = nullptr;
    PFN_vkDestroyImageView vkDestroyImageView_ = nullptr;
    PFN_vkCreateSampler vkCreateSampler_ = nullptr;
    PFN_vkDestroySampler vkDestroySampler_ = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkMapMemory vkMapMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout_ = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline_ = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool_ = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool_ = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets_ = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets_ = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier_ = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets_ = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
    PFN_vkCmdCopyBufferToImage vkCmdCopyBufferToImage_ = nullptr;
    PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer_ = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle_ = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice_ = nullptr;
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID vkGetAHBProps_ = nullptr;

    static void computeCacheToken(const FgModelSpec& spec, uint8_t token[32]) {
        uint64_t h[4] = {0xcbf29ce484222325ULL, 0x100000001b3ULL, 0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL};
        auto mix = [&](const void* data, size_t len) {
            const uint8_t* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < len; ++i) {
                h[i & 3] ^= p[i];
                h[i & 3] *= 0x100000001b3ULL;
            }
        };
        mix(&spec.inW, sizeof(spec.inW));
        mix(&spec.inH, sizeof(spec.inH));
        for (const auto& L : spec.layers) {
            mix(&L.desc, sizeof(L.desc));
            mix(L.filterFp16.data(), L.filterFp16.size() * 2);
            mix(L.biasFp16.data(), L.biasFp16.size() * 2);
        }
        std::memcpy(token, h, 32);
    }

    bool initNeuron(const FgModelSpec& spec, const std::string& cacheDir) {
        nlib_ = dlopen("/vendor/lib64/mt6897/libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
        if (!nlib_) { std::fprintf(stderr, "dlopen libneuron_adapter_mgvi.so failed: %s\n", dlerror()); return false; }

        #define NSYM(dst, name) do { *(void**)(&(dst)) = dlsym(nlib_, name); if (!(dst)) return false; } while (0)
        NSYM(napi_.getDeviceCount, "Neuron_getDeviceCount");
        NSYM(napi_.getDevice, "Neuron_getDevice");
        NSYM(napi_.deviceGetName, "NeuronDevice_getName");
        NSYM(napi_.modelCreate, "NeuronModel_create");
        NSYM(napi_.modelFree, "NeuronModel_free");
        NSYM(napi_.modelAddOperand, "NeuronModel_addOperand");
        NSYM(napi_.modelSetOperandValue, "NeuronModel_setOperandValue");
        NSYM(napi_.modelAddOperation, "NeuronModel_addOperation");
        NSYM(napi_.modelIdentifyInputsAndOutputs, "NeuronModel_identifyInputsAndOutputs");
        NSYM(napi_.modelFinish, "NeuronModel_finish");
        NSYM(napi_.compCreateForDevices, "NeuronCompilation_createForDevices");
        NSYM(napi_.compFree, "NeuronCompilation_free");
        *(void**)(&napi_.compSetCaching) = dlsym(nlib_, "NeuronCompilation_setCaching");
        NSYM(napi_.compSetPreference, "NeuronCompilation_setPreference");
        NSYM(napi_.compSetPriority, "NeuronCompilation_setPriority");
        NSYM(napi_.compFinish, "NeuronCompilation_finish");
        NSYM(napi_.compGetInputPaddedSize, "NeuronCompilation_getInputPaddedSize");
        NSYM(napi_.compGetOutputPaddedSize, "NeuronCompilation_getOutputPaddedSize");
        NSYM(napi_.execCreate, "NeuronExecution_create");
        *(void**)(&napi_.execFree) = dlsym(nlib_, "NeuronExecution_free");
        NSYM(napi_.execSetBoostHint, "NeuronExecution_setBoostHint");
        *(void**)(&napi_.execSetCacheFlushHint) = dlsym(nlib_, "NeuronExecution_setCacheFlushHint");
        NSYM(napi_.execSetInputFromMemory, "NeuronExecution_setInputFromMemory");
        NSYM(napi_.execSetOutputFromMemory, "NeuronExecution_setOutputFromMemory");
        NSYM(napi_.execCompute, "NeuronExecution_compute");
        NSYM(napi_.memCreateFromAHWB, "NeuronMemory_createFromAHardwareBuffer");
        *(void**)(&napi_.memFree) = dlsym(nlib_, "NeuronMemory_free");
        #undef NSYM

        uint32_t devCount = 0;
        napi_.getDeviceCount(&devCount);
        for (uint32_t i = 0; i < devCount; ++i) {
            NeuronDevice* d = nullptr;
            const char* name = "";
            napi_.getDevice(i, &d);
            napi_.deviceGetName(d, &name);
            if (name && std::strcmp(name, "mtk-mdla") == 0) mdlaDev_ = d;
        }
        if (!mdlaDev_) return false;

        napi_.modelCreate(&model_);
        uint32_t nextIdx = 0;
        auto addTensor = [&](uint32_t h, uint32_t w, uint32_t c) {
            uint32_t dims[4] = {1, h, w, c};
            NeuronOperandType t{NEURON_TENSOR_FLOAT16, 4, dims, 0.0f, 0};
            napi_.modelAddOperand(model_, &t);
            return nextIdx++;
        };
        auto addScalar = [&](int32_t v) {
            NeuronOperandType t{NEURON_INT32, 0, nullptr, 0.0f, 0};
            napi_.modelAddOperand(model_, &t);
            uint32_t idx = nextIdx++;
            napi_.modelSetOperandValue(model_, idx, &v, sizeof(v));
            return idx;
        };

        uint32_t curIdx = addTensor(spec.inH, spec.inW, spec.inC);
        uint32_t inIdx = curIdx;
        uint32_t curH = spec.inH, curW = spec.inW;

        for (const auto& L : spec.layers) {
            uint32_t fd[4] = {L.desc.cOut, L.desc.k, L.desc.k, L.desc.cIn};
            NeuronOperandType ft{NEURON_TENSOR_FLOAT16, 4, fd, 0.0f, 0};
            napi_.modelAddOperand(model_, &ft);
            uint32_t fi = nextIdx++;
            napi_.modelSetOperandValue(model_, fi, L.filterFp16.data(), L.filterFp16.size() * 2);

            uint32_t bd[1] = {L.desc.cOut};
            NeuronOperandType bt{NEURON_TENSOR_FLOAT16, 1, bd, 0.0f, 0};
            napi_.modelAddOperand(model_, &bt);
            uint32_t bi = nextIdx++;
            napi_.modelSetOperandValue(model_, bi, L.biasFp16.data(), L.biasFp16.size() * 2);

            uint32_t p = addScalar(int32_t(L.desc.pad));
            uint32_t sw = addScalar(int32_t(L.desc.stride));
            uint32_t sh = addScalar(int32_t(L.desc.stride));
            uint32_t fz = addScalar(int32_t(L.desc.fuse));

            curH = (curH + L.desc.stride - 1) / L.desc.stride;
            curW = (curW + L.desc.stride - 1) / L.desc.stride;
            uint32_t outIdx = addTensor(curH, curW, L.desc.cOut);

            uint32_t ins[7] = {curIdx, fi, bi, p, sw, sh, fz};
            napi_.modelAddOperation(model_, NEURON_CONV_2D, 7, ins, 1, &outIdx);
            curIdx = outIdx;
        }
        flowH_ = curH; flowW_ = curW;

        napi_.modelIdentifyInputsAndOutputs(model_, 1, &inIdx, 1, &curIdx);
        if (napi_.modelFinish(model_) != NEURON_NO_ERROR) return false;

        napi_.compCreateForDevices(model_, &mdlaDev_, 1, &comp_);
        if (napi_.compSetCaching && !cacheDir.empty()) {
            uint8_t token[32]{};
            computeCacheToken(spec, token);
            napi_.compSetCaching(comp_, cacheDir.c_str(), token);
        }
        napi_.compSetPreference(comp_, NEURON_PREFER_SUSTAINED_SPEED);
        napi_.compSetPriority(comp_, NEURON_PRIORITY_HIGH);

        auto c0 = std::chrono::steady_clock::now();
        int rc = napi_.compFinish(comp_);
        auto c1 = std::chrono::steady_clock::now();
        compileMs_ = std::chrono::duration<double, std::milli>(c1 - c0).count();
        if (rc != NEURON_NO_ERROR) return false;

        lowBytes_ = size_t(lowH_) * lowW_ * spec.inC * sizeof(uint16_t);
        flowBytes_ = size_t(flowH_) * flowW_ * spec.outC * sizeof(uint16_t);
        napi_.compGetInputPaddedSize(comp_, 0, &lowPad_);
        napi_.compGetOutputPaddedSize(comp_, 0, &flowPad_);
        return true;
    }

    uint32_t findMemType(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((memProps_.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        return UINT32_MAX;
    }

    bool initVulkan() {
        vkLib_ = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!vkLib_) return false;
        auto getIPA = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(vkLib_, "vkGetInstanceProcAddr"));
        auto createInst = reinterpret_cast<PFN_vkCreateInstance>(getIPA(VK_NULL_HANDLE, "vkCreateInstance"));

        const char* instExts[] = {"VK_KHR_get_physical_device_properties2", "VK_KHR_external_memory_capabilities"};
        VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "FGMTK", 1, "FGMTK", 1, VK_API_VERSION_1_1};
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &appInfo, 0, nullptr, 2, instExts};
        if (createInst(&ici, nullptr, &instance_) != VK_SUCCESS) return false;

        auto enumGPUs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(getIPA(instance_, "vkEnumeratePhysicalDevices"));
        auto getQF = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(getIPA(instance_, "vkGetPhysicalDeviceQueueFamilyProperties"));
        auto getMP = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(getIPA(instance_, "vkGetPhysicalDeviceMemoryProperties"));
        auto createDev = reinterpret_cast<PFN_vkCreateDevice>(getIPA(instance_, "vkCreateDevice"));
        auto getDPA = reinterpret_cast<PFN_vkGetDeviceProcAddr>(getIPA(instance_, "vkGetDeviceProcAddr"));
        vkDestroyInstance_ = reinterpret_cast<PFN_vkDestroyInstance>(getIPA(instance_, "vkDestroyInstance"));

        uint32_t gpuCnt = 0;
        enumGPUs(instance_, &gpuCnt, nullptr);
        std::vector<VkPhysicalDevice> gpus(gpuCnt);
        enumGPUs(instance_, &gpuCnt, gpus.data());
        phys_ = gpus[0];
        getMP(phys_, &memProps_);

        uint32_t qfCnt = 0;
        getQF(phys_, &qfCnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCnt);
        getQF(phys_, &qfCnt, qfs.data());
        for (uint32_t i = 0; i < qfCnt; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { compQF_ = i; break; }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, compQF_, 1, &prio};
        const char* devExts[] = {
            "VK_KHR_external_memory", "VK_KHR_dedicated_allocation",
            "VK_KHR_get_memory_requirements2", VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME
        };
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 4, devExts, nullptr};
        if (createDev(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) return false;

        #define DSYM(dst, name) dst = reinterpret_cast<PFN_##name>(getDPA(dev_, #name))
        DSYM(vkGetDeviceQueue_, vkGetDeviceQueue);
        DSYM(vkCreateBuffer_, vkCreateBuffer);
        DSYM(vkBindBufferMemory_, vkBindBufferMemory);
        DSYM(vkGetBufferMemoryRequirements_, vkGetBufferMemoryRequirements);
        DSYM(vkDestroyBuffer_, vkDestroyBuffer);
        DSYM(vkCreateImage_, vkCreateImage);
        DSYM(vkGetImageMemoryRequirements_, vkGetImageMemoryRequirements);
        DSYM(vkBindImageMemory_, vkBindImageMemory);
        DSYM(vkDestroyImage_, vkDestroyImage);
        DSYM(vkCreateImageView_, vkCreateImageView);
        DSYM(vkDestroyImageView_, vkDestroyImageView);
        DSYM(vkCreateSampler_, vkCreateSampler);
        DSYM(vkDestroySampler_, vkDestroySampler);
        DSYM(vkAllocateMemory_, vkAllocateMemory);
        DSYM(vkMapMemory_, vkMapMemory);
        DSYM(vkFreeMemory_, vkFreeMemory);
        DSYM(vkCreateShaderModule_, vkCreateShaderModule);
        DSYM(vkDestroyShaderModule_, vkDestroyShaderModule);
        DSYM(vkCreateDescriptorSetLayout_, vkCreateDescriptorSetLayout);
        DSYM(vkDestroyDescriptorSetLayout_, vkDestroyDescriptorSetLayout);
        DSYM(vkCreatePipelineLayout_, vkCreatePipelineLayout);
        DSYM(vkDestroyPipelineLayout_, vkDestroyPipelineLayout);
        DSYM(vkCreateComputePipelines_, vkCreateComputePipelines);
        DSYM(vkDestroyPipeline_, vkDestroyPipeline);
        DSYM(vkCreateDescriptorPool_, vkCreateDescriptorPool);
        DSYM(vkDestroyDescriptorPool_, vkDestroyDescriptorPool);
        DSYM(vkAllocateDescriptorSets_, vkAllocateDescriptorSets);
        DSYM(vkUpdateDescriptorSets_, vkUpdateDescriptorSets);
        DSYM(vkCreateCommandPool_, vkCreateCommandPool);
        DSYM(vkDestroyCommandPool_, vkDestroyCommandPool);
        DSYM(vkAllocateCommandBuffers_, vkAllocateCommandBuffers);
        DSYM(vkBeginCommandBuffer_, vkBeginCommandBuffer);
        DSYM(vkEndCommandBuffer_, vkEndCommandBuffer);
        DSYM(vkCmdPipelineBarrier_, vkCmdPipelineBarrier);
        DSYM(vkCmdBindPipeline_, vkCmdBindPipeline);
        DSYM(vkCmdBindDescriptorSets_, vkCmdBindDescriptorSets);
        DSYM(vkCmdPushConstants_, vkCmdPushConstants);
        DSYM(vkCmdDispatch_, vkCmdDispatch);
        DSYM(vkCmdCopyBufferToImage_, vkCmdCopyBufferToImage);
        DSYM(vkCmdCopyImageToBuffer_, vkCmdCopyImageToBuffer);
        DSYM(vkQueueSubmit_, vkQueueSubmit);
        DSYM(vkQueueWaitIdle_, vkQueueWaitIdle);
        DSYM(vkDestroyDevice_, vkDestroyDevice);
        DSYM(vkGetAHBProps_, vkGetAndroidHardwareBufferPropertiesANDROID);
        #undef DSYM

        vkGetDeviceQueue_(dev_, compQF_, 0, &queue_);

        auto mkImg = [&](uint32_t w, uint32_t h, VkImageUsageFlags usage) -> DeviceImage {
            DeviceImage di{};
            VkImageCreateInfo iciImg{
                VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {w, h, 1}, 1, 1,
                VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED
            };
            vkCreateImage_(dev_, &iciImg, nullptr, &di.img);
            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements_(dev_, di.img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, findMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            vkAllocateMemory_(dev_, &mai, nullptr, &di.mem);
            vkBindImageMemory_(dev_, di.img, di.mem, 0);
            VkImageViewCreateInfo ivci{
                VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, di.img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
            };
            vkCreateImageView_(dev_, &ivci, nullptr, &di.view);
            return di;
        };

        auto mkStage = [&](size_t bytes, VkBufferUsageFlags usage) -> StagingBuf {
            StagingBuf sb{};
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            vkCreateBuffer_(dev_, &bci, nullptr, &sb.buf);
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements_(dev_, sb.buf, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                findMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            vkAllocateMemory_(dev_, &mai, nullptr, &sb.mem);
            vkBindBufferMemory_(dev_, sb.buf, sb.mem, 0);
            vkMapMemory_(dev_, sb.mem, 0, bytes, 0, &sb.mapped);
            return sb;
        };

        auto mkShared = [&](size_t allocBytes) -> SharedBuffer {
            SharedBuffer sb{};
            AHardwareBuffer_Desc d{uint32_t(allocBytes), 1, 1, AHARDWAREBUFFER_FORMAT_BLOB, AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER, 0, 0, 0};
            AHardwareBuffer_allocate(&d, &sb.ahwb);
            VkAndroidHardwareBufferPropertiesANDROID props{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID, nullptr, 0, 0};
            vkGetAHBProps_(dev_, sb.ahwb, &props);

            VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID};
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext, 0, allocBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            vkCreateBuffer_(dev_, &bci, nullptr, &sb.buf);

            VkImportAndroidHardwareBufferInfoANDROID imp{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, nullptr, sb.ahwb};
            VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp, VK_NULL_HANDLE, sb.buf};
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded, props.allocationSize, findMemType(props.memoryTypeBits, 0)};
            vkAllocateMemory_(dev_, &mai, nullptr, &sb.mem);
            vkBindBufferMemory_(dev_, sb.buf, sb.mem, 0);
            napi_.memCreateFromAHWB(sb.ahwb, &sb.nmem);
            return sb;
        };

        inImg_[0] = mkImg(inW_, inH_, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        inImg_[1] = mkImg(inW_, inH_, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        outImg_   = mkImg(outW_, outH_, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        stageIn_[0] = mkStage(size_t(inW_) * inH_ * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        stageIn_[1] = mkStage(size_t(inW_) * inH_ * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        stageOut_   = mkStage(size_t(outW_) * outH_ * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        sharedLow_  = mkShared(std::max(lowBytes_, lowPad_));
        sharedFlow_ = mkShared(std::max(flowBytes_, flowPad_));

        VkSamplerCreateInfo sci{
            VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0,
            VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f,
            VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE
        };
        vkCreateSampler_(dev_, &sci, nullptr, &sampler_);

        VkDescriptorSetLayoutBinding dsB[3] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };
        VkDescriptorSetLayoutBinding wpB[4] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };

        auto mkPipe = [&](const uint32_t* spv, size_t spvBytes, uint32_t cnt, const VkDescriptorSetLayoutBinding* b,
                          uint32_t pcBytes, VkShaderModule& sm, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spvBytes, spv};
            vkCreateShaderModule_(dev_, &smci, nullptr, &sm);
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, cnt, b};
            vkCreateDescriptorSetLayout_(dev_, &dslci, nullptr, &dsl);
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
            vkCreatePipelineLayout_(dev_, &plci, nullptr, &pl);
            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, pl, VK_NULL_HANDLE, -1};
            vkCreateComputePipelines_(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        };

        mkPipe(downscale_tex_spv, sizeof(downscale_tex_spv), 3, dsB, sizeof(DownscalePC), dsSM_, dsDSL_, dsPL_, dsPipe_);
        mkPipe(warp_raw_spv, sizeof(warp_raw_spv), 4, wpB, sizeof(WarpPC), wpSMRaw_, wpDSL_, wpPL_, wpPipeRaw_);
        {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(warp_sharp_spv), warp_sharp_spv};
            vkCreateShaderModule_(dev_, &smci, nullptr, &wpSMSharp_);
            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, wpSMSharp_, "main", nullptr};
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, wpPL_, VK_NULL_HANDLE, -1};
            vkCreateComputePipelines_(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &wpPipeSharp_);
        }

        VkDescriptorPoolSize poolSizes[3] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 3, poolSizes};
        vkCreateDescriptorPool_(dev_, &dpci, nullptr, &dpool_);

        VkDescriptorSetLayout layouts[2] = {dsDSL_, wpDSL_};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_, 2, layouts};
        vkAllocateDescriptorSets_(dev_, &dsai, dsets_);

        VkDescriptorImageInfo im0{sampler_, inImg_[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo im1{sampler_, inImg_[1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo imO{VK_NULL_HANDLE, outImg_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bLow{sharedLow_.buf, 0, lowBytes_};
        VkDescriptorBufferInfo bFlow{sharedFlow_.buf, 0, flowBytes_};

        VkWriteDescriptorSet writes[7] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im0, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[0], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLow, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im0, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bFlow, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imO, nullptr, nullptr}
        };
        vkUpdateDescriptorSets_(dev_, 7, writes, 0, nullptr);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, compQF_};
        vkCreateCommandPool_(dev_, &cpci, nullptr, &cmdPool_);

        VkCommandBuffer cmds[3]{};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdPool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 3};
        vkAllocateCommandBuffers_(dev_, &cbai, cmds);
        cmdDs_ = cmds[0]; cmdWp_ = cmds[1]; cmdXfer_ = cmds[2];

        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        vkBeginCommandBuffer_(cmdXfer_, &cbbi);
        VkImageMemoryBarrier initBarriers[3] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, inImg_[0].img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, inImg_[1].img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, outImg_.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        vkCmdPipelineBarrier_(cmdXfer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 3, initBarriers);
        vkEndCommandBuffer_(cmdXfer_);
        VkSubmitInfo subInit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdXfer_, 0, nullptr};
        vkQueueSubmit_(queue_, 1, &subInit, VK_NULL_HANDLE);
        vkQueueWaitIdle_(queue_);

        DownscalePC dsPC{inW_, inH_, lowW_, lowH_};
        vkBeginCommandBuffer_(cmdDs_, &cbbi);
        vkCmdBindPipeline_(cmdDs_, VK_PIPELINE_BIND_POINT_COMPUTE, dsPipe_);
        vkCmdBindDescriptorSets_(cmdDs_, VK_PIPELINE_BIND_POINT_COMPUTE, dsPL_, 0, 1, &dsets_[0], 0, nullptr);
        vkCmdPushConstants_(cmdDs_, dsPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dsPC), &dsPC);
        vkCmdDispatch_(cmdDs_, (lowW_ + 15) / 16, (lowH_ + 15) / 16, 1);
        vkEndCommandBuffer_(cmdDs_);
        return true;
    }

    void recordWarpCmd(float sharpness, uint32_t sceneCut) {
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        vkBeginCommandBuffer_(cmdWp_, &cbbi);
        WarpPC wpPC{inW_, inH_, outW_, outH_, flowW_, flowH_, sharpness, sceneCut};
        vkCmdBindPipeline_(cmdWp_, VK_PIPELINE_BIND_POINT_COMPUTE, (sharpness > 0.001f) ? wpPipeSharp_ : wpPipeRaw_);
        vkCmdBindDescriptorSets_(cmdWp_, VK_PIPELINE_BIND_POINT_COMPUTE, wpPL_, 0, 1, &dsets_[1], 0, nullptr);
        vkCmdPushConstants_(cmdWp_, wpPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(wpPC), &wpPC);
        vkCmdDispatch_(cmdWp_, (outW_ + 15) / 16, (outH_ + 15) / 16, 1);
        vkEndCommandBuffer_(cmdWp_);
    }
};
