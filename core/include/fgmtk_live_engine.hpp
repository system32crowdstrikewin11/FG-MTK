#pragma once
#include <android/hardware_buffer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <unistd.h>
#include <vector>

#include "fgmtk_model.hpp"
#include "downscale_tex.spv.h"
#include "flow_coarse.spv.h"
#include "flow_refine.spv.h"
#include "flow_smooth.spv.h"
#include "flow_unpack.spv.h"
#include "fullscreen_vert.spv.h"
#include "warp_frag.spv.h"

#ifndef VK_QUEUE_FAMILY_EXTERNAL
#define VK_QUEUE_FAMILY_EXTERNAL (~1U)
#endif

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

// Shader / engine step flags (passed in FgStepReq.sceneCut)
constexpr uint32_t FG_FLAG_PASSTHROUGH_T1 = 1u << 0; // Skip flow/NPU; run AFBC FSR1 EASU+RCAS on T1 only
constexpr uint32_t FG_FLAG_SPLIT_WIPE     = 1u << 1; // Left = Raw Bilinear, Right = FSR1 EASU+RCAS
constexpr uint32_t FG_FLAG_USE_NPU_FLOW   = 1u << 2;
constexpr uint32_t FG_FLAG_NO_FENCE       = 1u << 5; // 0 = Real 2-Level Pyramid Optical Flow, 1 = MDLA 5.0 NPU
constexpr uint32_t FG_FLAG_OUT_SRGB       = 1u << 6; // Apply sRGB->Linear before writing to _SRGB swapchain

struct NeuronModel;
struct NeuronCompilation;
struct NeuronExecution;
struct NeuronMemory;
struct NeuronDevice;
struct NeuronEvent;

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
    NEURON_ADD = 0,
    NEURON_CONCATENATION = 2,
    NEURON_CONV_2D = 3,
    NEURON_DEPTH_TO_SPACE = 5,
    NEURON_PRELU = 71,
    NEURON_PREFER_SUSTAINED_SPEED = 2,
    NEURON_PRIORITY_HIGH = 110,
};

struct LiveStepStats {
    double totalSubmitToPresentMs = 0.0;
    bool usedHardwareFences = false;
    double dsMs = 0.0, npuMs = 0.0, wpMs = 0.0;
};

class FgMtkLiveEngine {
public:
    struct ImportedFrame {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    bool init(uint32_t inW, uint32_t inH, uint32_t outW, uint32_t outH,
              const FgModelSpec& spec, const std::string& cacheDir = "/data/local/tmp/fgmtk_cache") {
        inW_ = inW; inH_ = inH; outW_ = outW; outH_ = outH;
        lowW_ = spec.inW; lowH_ = spec.inH;

        if (!initNeuron(spec, cacheDir)) { std::fprintf(stderr, "[fgmtk] initNeuron failed\n"); return false; }
        coarseW_ = std::max(1u, (flowW_ + 1u) / 2u);
        coarseH_ = std::max(1u, (flowH_ + 1u) / 2u);
        if (!initVulkan()) { std::fprintf(stderr, "[fgmtk] initVulkan failed\n"); return false; }

        napi_.execCreate(comp_, &exec_);
        napi_.execSetBoostHint(exec_, 100);
        if (napi_.execSetCacheFlushHint) napi_.execSetCacheFlushHint(exec_, 0);
        int rcIn = napi_.execSetInputFromMemory(exec_, 0, nullptr, sharedLow_.nmem, 0, std::max(lowBytes_, lowPad_));
        int rcOut = napi_.execSetOutputFromMemory(exec_, 0, nullptr, sharedFlow_.nmem, 0, std::max(flowBytes_, flowPad_));
        if (rcIn != NEURON_NO_ERROR || rcOut != NEURON_NO_ERROR) {
            std::fprintf(stderr, "[fgmtk] setMemory failed rcIn=%d rcOut=%d (low=%zu/%zu flow=%zu/%zu)\n", rcIn, rcOut, lowBytes_, lowPad_, flowBytes_, flowPad_);
            return false;
        }
        return true;
    }

    // Pure MDLA 5.0 NPU mode: zero Vulkan instance/device creation (0% GPU usage in fgmtkd)
    bool initNpuOnly(const FgModelSpec& spec, const std::string& cacheDir = "/data/local/tmp/fgmtk_cache") {
        lowW_ = spec.inW;
        lowH_ = spec.inH;
        if (!initNeuron(spec, cacheDir)) {
            std::fprintf(stderr, "[fgmtk] initNpuOnly: initNeuron failed\n");
            return false;
        }
        return true;
    }

    void destroyNpuSlot(uint32_t slot) {
        if (slot >= 16u) return;
        auto& s = npuSlots_[slot];
        if (s.exec && napi_.execFree) napi_.execFree(s.exec);
        if (napi_.memFree) {
            if (s.inMem) napi_.memFree(s.inMem);
            if (s.outMem) napi_.memFree(s.outMem);
        }
        s = {};
    }

    bool registerNpuSlot(uint32_t slot, const AHardwareBuffer* lowAhwb, const AHardwareBuffer* flowAhwb) {
        if (slot >= 16u || !comp_ || !lowAhwb || !flowAhwb) return false;
        destroyNpuSlot(slot);
        auto& s = npuSlots_[slot];
        if (napi_.memCreateFromAHWB(lowAhwb, &s.inMem) != NEURON_NO_ERROR || !s.inMem ||
            napi_.memCreateFromAHWB(flowAhwb, &s.outMem) != NEURON_NO_ERROR || !s.outMem) {
            destroyNpuSlot(slot);
            return false;
        }
        if (napi_.execCreate(comp_, &s.exec) != NEURON_NO_ERROR || !s.exec) {
            destroyNpuSlot(slot);
            return false;
        }
        napi_.execSetBoostHint(s.exec, 100);
        // Enable DMA-BUF cache flush/invalidate for cross-process Pure-NPU AHB BLOBs
        if (napi_.execSetCacheFlushHint) napi_.execSetCacheFlushHint(s.exec, 1);
        int rcIn = napi_.execSetInputFromMemory(s.exec, 0, nullptr, s.inMem, 0, lowAllocBytes());
        int rcOut = napi_.execSetOutputFromMemory(s.exec, 0, nullptr, s.outMem, 0, flowAllocBytes());
        if (rcIn != NEURON_NO_ERROR || rcOut != NEURON_NO_ERROR) {
            std::fprintf(stderr, "[fgmtk] registerNpuSlot(%u) failed rcIn=%d rcOut=%d\n", slot, rcIn, rcOut);
            destroyNpuSlot(slot);
            return false;
        }
        s.lowAhwb = lowAhwb;
        s.flowAhwb = flowAhwb;
        s.ready = true;
        return true;
    }

    bool runNpuSlot(uint32_t slot, double* outMs = nullptr) {
        if (slot >= 16u || !npuSlots_[slot].ready || !npuSlots_[slot].exec) return false;
        auto t0 = std::chrono::steady_clock::now();
        int rc = napi_.execCompute(npuSlots_[slot].exec);
        auto t1 = std::chrono::steady_clock::now();
        if (outMs) *outMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++npuRunCount_;
        if (rc == NEURON_NO_ERROR && (npuRunCount_ == 60u || npuRunCount_ == 180u || (npuRunCount_ % 300u == 0u))) {
            logAbsFlowSanity(npuSlots_[slot].lowAhwb, npuSlots_[slot].flowAhwb, npuRunCount_);
        }
        return rc == NEURON_NO_ERROR;
    }

    uint32_t lowWidth() const { return lowW_; }
    uint32_t lowHeight() const { return lowH_; }
    uint32_t flowWidth() const { return flowW_; }
    uint32_t flowHeight() const { return flowH_; }
    size_t lowAllocBytes() const { return std::max(lowBytes_, lowPad_); }
    size_t flowAllocBytes() const { return std::max(flowBytes_, flowPad_); }

    bool importAHardwareBufferImage(AHardwareBuffer* ahwb, uint32_t w, uint32_t h,
                                    VkImageUsageFlags usage, ImportedFrame& out) {
        out = {};
        out.width = w;
        out.height = h;

        VkAndroidHardwareBufferPropertiesANDROID props{
            VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID, nullptr, 0, 0
        };
        if (vkGetAHBProps_(dev_, ahwb, &props) != VK_SUCCESS) return false;

        VkExternalMemoryImageCreateInfo extImg{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID
        };
        VkImageCreateInfo ici{
            VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extImg, 0, VK_IMAGE_TYPE_2D,
            VK_FORMAT_R8G8B8A8_UNORM, {w, h, 1}, 1, 1,
            VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED
        };
        if (vkCreateImage_(dev_, &ici, nullptr, &out.img) != VK_SUCCESS) return false;

        VkImportAndroidHardwareBufferInfoANDROID imp{
            VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, nullptr, ahwb
        };
        VkMemoryDedicatedAllocateInfo ded{
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp, out.img, VK_NULL_HANDLE
        };
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded, props.allocationSize,
            findMemType(props.memoryTypeBits, 0)
        };
        if (vkAllocateMemory_(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        if (vkBindImageMemory_(dev_, out.img, out.mem, 0) != VK_SUCCESS) return false;

        VkImageViewCreateInfo ivci{
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, out.img, VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
        };
        if (vkCreateImageView_(dev_, &ivci, nullptr, &out.view) != VK_SUCCESS) return false;

        if (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
            VkFramebufferCreateInfo fbci{
                VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0,
                renderPass_, 1, &out.view, w, h, 1
            };
            if (vkCreateFramebuffer_(dev_, &fbci, nullptr, &out.fb) != VK_SUCCESS) return false;
        }
        return true;
    }

    void destroyImportedImage(ImportedFrame& f) {
        if (!dev_) return;
        if (f.fb) vkDestroyFramebuffer_(dev_, f.fb, nullptr);
        if (f.view) vkDestroyImageView_(dev_, f.view, nullptr);
        if (f.img) vkDestroyImage_(dev_, f.img, nullptr);
        if (f.mem) vkFreeMemory_(dev_, f.mem, nullptr);
        f = {};
    }

    bool synthesizeZeroCopy(const ImportedFrame& t0, const ImportedFrame& t1, const ImportedFrame& out,
                            float sharpness, uint32_t flags, LiveStepStats* stats = nullptr) {
        if (!t0.view || !t1.view || !out.fb) return false;
        auto tStart = std::chrono::steady_clock::now();

        bool passthroughT1 = (flags & FG_FLAG_PASSTHROUGH_T1) != 0u;
        bool useNpuFlow    = (flags & FG_FLAG_USE_NPU_FLOW) != 0u;
        uint32_t shaderFlags = flags & (FG_FLAG_PASSTHROUGH_T1 | FG_FLAG_SPLIT_WIPE | FG_FLAG_USE_NPU_FLOW | (3u << 3u));

        VkDescriptorImageInfo im0{sampler_, t0.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo im1{sampler_, t1.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorBufferInfo bLow{sharedLow_.buf, 0, lowBytes_};
        VkDescriptorBufferInfo bFlow{sharedFlow_.buf, 0, flowBytes_};
        VkDescriptorBufferInfo bCoarse{coarseFlowBuf_, 0, coarseBytes_};
        VkDescriptorBufferInfo bRawFlow{rawFlowBuf_, 0, rawFlowBytes_};
        VkDescriptorImageInfo imFlowMvS{sampler_, flowMvView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo imFlowMkS{sampler_, flowMaskView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo imFlowMvW{VK_NULL_HANDLE, flowMvView_, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo imFlowMkW{VK_NULL_HANDLE, flowMaskView_, VK_IMAGE_LAYOUT_GENERAL};

        bool fencedOk = false;

        if (passthroughT1) {
            // Fast path: single-pass AFBC FSR1 EASU + RCAS on T1 only (~0.5 ms)
            VkWriteDescriptorSet writes[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr}
            };
            vkUpdateDescriptorSets_(dev_, 4, writes, 0, nullptr);
            recordPassthroughT1Cmd(t1.img, out, sharpness, shaderFlags);
            VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdPassT1_, 0, nullptr};
            vkResetFences_(dev_, 1, &submitFence_);
            vkQueueSubmit_(queue_, 1, &sub, submitFence_);
            vkWaitForFences_(dev_, 1, &submitFence_, VK_TRUE, 1000000000ULL);
            fencedOk = canFenceChain_;
        } else if (!useNpuFlow) {
            // Real 2-Level Coarse-to-Fine Pyramid Optical Flow + AFBC FSR1 Warp in ONE GPU submission
            VkWriteDescriptorSet writes[18] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[2], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[2], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[2], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bCoarse, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[3], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[3], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[3], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bCoarse, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[3], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bRawFlow, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[4], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[4], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[4], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bRawFlow, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[4], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bFlow, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[5], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bFlow, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[5], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imFlowMvW, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[5], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imFlowMkW, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imFlowMvS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imFlowMkS, nullptr, nullptr}
            };
            vkUpdateDescriptorSets_(dev_, 18, writes, 0, nullptr);
            recordGpuFlowAndWarpCmd(t0.img, t1.img, out, sharpness, shaderFlags);
            VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdFlowWarp_, 0, nullptr};
            vkResetFences_(dev_, 1, &submitFence_);
            vkQueueSubmit_(queue_, 1, &sub, submitFence_);
            vkWaitForFences_(dev_, 1, &submitFence_, VK_TRUE, 1000000000ULL);
            fencedOk = true;
        } else {
            // MDLA 5.0 NPU path with hardware sync-fence chaining
            VkWriteDescriptorSet writes[10] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[0], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLow, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[5], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bFlow, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[5], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imFlowMvW, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[5], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imFlowMkW, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imFlowMvS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets_[1], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imFlowMkS, nullptr, nullptr}
            };
            vkUpdateDescriptorSets_(dev_, 10, writes, 0, nullptr);
            recordDownscaleCmd(t0.img, t1.img);
            recordWarpCmd(t0.img, t1.img, out, sharpness, shaderFlags);

            if (canFenceChain_ && (flags & FG_FLAG_NO_FENCE) == 0u) {
                VkSubmitInfo subDs{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdDs_, 1, &semDsDone_};
                if (vkQueueSubmit_(queue_, 1, &subDs, VK_NULL_HANDLE) == VK_SUCCESS) {
                    int dsFd = -1;
                    VkSemaphoreGetFdInfoKHR getFd{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, nullptr, semDsDone_, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
                    if (vkGetSemaphoreFdKHR_(dev_, &getFd, &dsFd) == VK_SUCCESS && dsFd >= 0) {
                        NeuronEvent* evIn = nullptr;
                        NeuronEvent* evOut = nullptr;
                        if (napi_.eventCreateFromFd(dsFd, &evIn) == NEURON_NO_ERROR) {
                            close(dsFd);
                            const NeuronEvent* deps[1] = {evIn};
                            if (napi_.execStartWithDeps(exec_, deps, 1, 0, &evOut) == NEURON_NO_ERROR && evOut) {
                                int npuFd = -1;
                                if (napi_.eventGetFd(evOut, &npuFd) == NEURON_NO_ERROR && npuFd >= 0) {
                                    VkImportSemaphoreFdInfoKHR impFd{
                                        VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR, nullptr, semNpuDone_,
                                        VK_SEMAPHORE_IMPORT_TEMPORARY_BIT, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT, npuFd
                                    };
                                    if (vkImportSemaphoreFdKHR_(dev_, &impFd) == VK_SUCCESS) {
                                        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                                        VkSubmitInfo subWp{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 1, &semNpuDone_, &waitStage, 1, &cmdWp_, 0, nullptr};
                                        vkResetFences_(dev_, 1, &submitFence_);
                                        vkQueueSubmit_(queue_, 1, &subWp, submitFence_);
                                        vkWaitForFences_(dev_, 1, &submitFence_, VK_TRUE, 1000000000ULL);
                                        fencedOk = true;
                                    } else {
                                        close(npuFd);
                                    }
                                } else {
                                    napi_.eventWait(evOut);
                                }
                                napi_.eventFree(evOut);
                            }
                            napi_.eventFree(evIn);
                        } else {
                            close(dsFd);
                        }
                    }
                }
                if (!fencedOk) canFenceChain_ = false;
            }

            if (!fencedOk) {
                auto ts0 = std::chrono::steady_clock::now();
                VkSubmitInfo subDs{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdDs_, 0, nullptr};
                vkResetFences_(dev_, 1, &submitFence_);
                vkQueueSubmit_(queue_, 1, &subDs, submitFence_);
                vkWaitForFences_(dev_, 1, &submitFence_, VK_TRUE, 1000000000ULL);
                auto ts1 = std::chrono::steady_clock::now();
                napi_.execCompute(exec_);
                auto ts2 = std::chrono::steady_clock::now();
                VkSubmitInfo subWp{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmdWp_, 0, nullptr};
                vkResetFences_(dev_, 1, &submitFence_);
                vkQueueSubmit_(queue_, 1, &subWp, submitFence_);
                vkWaitForFences_(dev_, 1, &submitFence_, VK_TRUE, 1000000000ULL);
                auto ts3 = std::chrono::steady_clock::now();
                if (stats) {
                    stats->dsMs  = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                    stats->npuMs = std::chrono::duration<double, std::milli>(ts2 - ts1).count();
                    stats->wpMs  = std::chrono::duration<double, std::milli>(ts3 - ts2).count();
                }
            }
        }

        auto tEnd = std::chrono::steady_clock::now();
        if (stats) {
            stats->totalSubmitToPresentMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
            stats->usedHardwareFences = fencedOk;
        }
        return true;
    }

    // Diagnostic helper: reads mean (mv0x, mv0y, mv1x, mv1y, maskLogit) in center region of sharedFlow_
    void debugReadCenterFlow(float out5[5]) const {
        for (int i = 0; i < 5; ++i) out5[i] = 0.0f;
        if (!sharedFlow_.ahwb) return;
        void* ptr = nullptr;
        void* alib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        auto pLock = alib ? (int(*)(AHardwareBuffer*, uint64_t, int32_t, const ARect*, void**))dlsym(alib, "AHardwareBuffer_lock") : nullptr;
        auto pUnlock = alib ? (int(*)(AHardwareBuffer*, int32_t*))dlsym(alib, "AHardwareBuffer_unlock") : nullptr;
        if (!pLock || !pUnlock || pLock(sharedFlow_.ahwb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &ptr) != 0 || !ptr) return;
        auto h2f = [](uint16_t h) -> float {
            uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
            uint32_t f = (e == 0) ? 0u : ((s << 31) | ((e + 112u) << 23) | (m << 13));
            float v = 0.0f; std::memcpy(&v, &f, 4); return v;
        };
        const uint16_t* p = static_cast<const uint16_t*>(ptr);
        uint32_t x0 = flowW_ / 3, x1 = (flowW_ * 2) / 3;
        uint32_t y0 = flowH_ / 3, y1 = (flowH_ * 2) / 3;
        double sum[5] = {};
        uint64_t cnt = 0;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                size_t idx = (size_t(y) * flowW_ + x) * 8;
                for (int c = 0; c < 5; ++c) sum[c] += h2f(p[idx + c]);
                cnt++;
            }
        }
        pUnlock(sharedFlow_.ahwb, nullptr);
        if (cnt > 0) for (int c = 0; c < 5; ++c) out5[c] = float(sum[c] / double(cnt));
    }

    double compileTimeMs() const { return compileMs_; }
    bool hardwareFenceSupported() const { return canFenceChain_; }

    ~FgMtkLiveEngine() {
        for (uint32_t i = 0; i < 16u; ++i) destroyNpuSlot(i);
        if (exec_ && napi_.execFree) napi_.execFree(exec_);
        if (napi_.memFree) {
            if (sharedLow_.nmem) napi_.memFree(sharedLow_.nmem);
            if (sharedFlow_.nmem) napi_.memFree(sharedFlow_.nmem);
        }
        if (dev_) {
            if (submitFence_) vkDestroyFence_(dev_, submitFence_, nullptr);
            if (semDsDone_) vkDestroySemaphore_(dev_, semDsDone_, nullptr);
            if (semNpuDone_) vkDestroySemaphore_(dev_, semNpuDone_, nullptr);
            if (coarseFlowBuf_) vkDestroyBuffer_(dev_, coarseFlowBuf_, nullptr);
            if (coarseFlowMem_) vkFreeMemory_(dev_, coarseFlowMem_, nullptr);
            if (rawFlowBuf_) vkDestroyBuffer_(dev_, rawFlowBuf_, nullptr);
            if (rawFlowMem_) vkFreeMemory_(dev_, rawFlowMem_, nullptr);
            if (flowMvView_) vkDestroyImageView_(dev_, flowMvView_, nullptr);
            if (flowMvImg_) vkDestroyImage_(dev_, flowMvImg_, nullptr);
            if (flowMvMem_) vkFreeMemory_(dev_, flowMvMem_, nullptr);
            if (flowMaskView_) vkDestroyImageView_(dev_, flowMaskView_, nullptr);
            if (flowMaskImg_) vkDestroyImage_(dev_, flowMaskImg_, nullptr);
            if (flowMaskMem_) vkFreeMemory_(dev_, flowMaskMem_, nullptr);
            vkDestroyBuffer_(dev_, sharedLow_.buf, nullptr); vkFreeMemory_(dev_, sharedLow_.mem, nullptr);
            vkDestroyBuffer_(dev_, sharedFlow_.buf, nullptr); vkFreeMemory_(dev_, sharedFlow_.mem, nullptr);
            if (sharedLow_.ahwb) AHardwareBuffer_release(sharedLow_.ahwb);
            if (sharedFlow_.ahwb) AHardwareBuffer_release(sharedFlow_.ahwb);
            vkDestroySampler_(dev_, sampler_, nullptr);
            vkDestroyCommandPool_(dev_, cmdPool_, nullptr);
            vkDestroyDescriptorPool_(dev_, dpool_, nullptr);
            vkDestroyPipeline_(dev_, dsPipe_, nullptr); vkDestroyPipelineLayout_(dev_, dsPL_, nullptr); vkDestroyDescriptorSetLayout_(dev_, dsDSL_, nullptr); vkDestroyShaderModule_(dev_, dsSM_, nullptr);
            vkDestroyPipeline_(dev_, fcPipe_, nullptr); vkDestroyPipelineLayout_(dev_, fcPL_, nullptr); vkDestroyDescriptorSetLayout_(dev_, fcDSL_, nullptr); vkDestroyShaderModule_(dev_, fcSM_, nullptr);
            vkDestroyPipeline_(dev_, frPipe_, nullptr); vkDestroyPipelineLayout_(dev_, frPL_, nullptr); vkDestroyDescriptorSetLayout_(dev_, frDSL_, nullptr); vkDestroyShaderModule_(dev_, frSM_, nullptr);
            vkDestroyPipeline_(dev_, fsPipe_, nullptr); vkDestroyPipelineLayout_(dev_, fsPL_, nullptr); vkDestroyDescriptorSetLayout_(dev_, fsDSL_, nullptr); vkDestroyShaderModule_(dev_, fsSM_, nullptr);
            vkDestroyPipeline_(dev_, fuPipe_, nullptr); vkDestroyPipelineLayout_(dev_, fuPL_, nullptr); vkDestroyDescriptorSetLayout_(dev_, fuDSL_, nullptr); vkDestroyShaderModule_(dev_, fuSM_, nullptr);
            vkDestroyPipeline_(dev_, wpGfxPipe_, nullptr); vkDestroyPipelineLayout_(dev_, wpPL_, nullptr); vkDestroyDescriptorSetLayout_(dev_, wpDSL_, nullptr);
            vkDestroyShaderModule_(dev_, wpVertSM_, nullptr); vkDestroyShaderModule_(dev_, wpFragSM_, nullptr);
            vkDestroyRenderPass_(dev_, renderPass_, nullptr);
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
        int (*execStartWithDeps)(NeuronExecution*, const NeuronEvent* const*, uint32_t, uint64_t, NeuronEvent**);
        int (*memCreateFromAHWB)(const AHardwareBuffer*, NeuronMemory**);
        void (*memFree)(NeuronMemory*);
        int (*eventCreateFromFd)(int, NeuronEvent**);
        int (*eventGetFd)(const NeuronEvent*, int*);
        int (*eventWait)(NeuronEvent*);
        void (*eventFree)(NeuronEvent*);
    } napi_{};

    struct SharedBuffer {
        AHardwareBuffer* ahwb = nullptr;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        NeuronMemory* nmem = nullptr;
    };
    struct DownscalePC { uint32_t fullW, fullH, lowW, lowH; };
    struct FlowPC      { uint32_t coarseW, coarseH, flowW, flowH; };
    struct UnpackPC    { uint32_t flowW, flowH; };
    struct WarpPC      { uint32_t inW, inH, outW, outH, flowW, flowH; float sharpness; uint32_t flags; float interpT; };

    uint32_t inW_ = 0, inH_ = 0, outW_ = 0, outH_ = 0;
    uint32_t lowW_ = 0, lowH_ = 0, flowW_ = 0, flowH_ = 0, coarseW_ = 0, coarseH_ = 0;
    size_t lowBytes_ = 0, flowBytes_ = 0, lowPad_ = 0, flowPad_ = 0, coarseBytes_ = 0, rawFlowBytes_ = 0;
    double compileMs_ = 0.0;
    bool canFenceChain_ = false;

    void* nlib_ = nullptr;
    NeuronDevice* mdlaDev_ = nullptr;
    NeuronModel* model_ = nullptr;
    NeuronCompilation* comp_ = nullptr;
    NeuronExecution* exec_ = nullptr;
    struct NpuSlot {
        NeuronMemory* inMem = nullptr;
        NeuronMemory* outMem = nullptr;
        NeuronExecution* exec = nullptr;
        const AHardwareBuffer* lowAhwb = nullptr;
        const AHardwareBuffer* flowAhwb = nullptr;
        bool ready = false;
    };
    NpuSlot npuSlots_[16]{};
    uint64_t npuRunCount_ = 0;

    void logAbsFlowSanity(const AHardwareBuffer* lowAhwb, const AHardwareBuffer* flowAhwb, uint64_t frameNo) const {
        void* alib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        auto pLock = alib ? (int(*)(AHardwareBuffer*, uint64_t, int32_t, const ARect*, void**))dlsym(alib, "AHardwareBuffer_lock") : nullptr;
        auto pUnlock = alib ? (int(*)(AHardwareBuffer*, int32_t*))dlsym(alib, "AHardwareBuffer_unlock") : nullptr;
        if (!pLock || !pUnlock) return;
        auto h2f = [](uint16_t h) -> float {
            uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
            uint32_t f = (e == 0) ? 0u : ((s << 31) | ((e + 112u) << 23) | (m << 13));
            float v = 0.0f; std::memcpy(&v, &f, 4); return v;
        };

        double inMean = 0.0, inDiff = 0.0;
        uint64_t inCnt = 0;
        if (lowAhwb) {
            void* ptr = nullptr;
            if (pLock(const_cast<AHardwareBuffer*>(lowAhwb), AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &ptr) == 0 && ptr) {
                const uint16_t* p = static_cast<const uint16_t*>(ptr);
                for (uint32_t y = lowH_ / 4; y < (lowH_ * 3) / 4; ++y) {
                    for (uint32_t x = lowW_ / 4; x < (lowW_ * 3) / 4; ++x) {
                        size_t idx = (size_t(y) * lowW_ + x) * 8;
                        float r0 = h2f(p[idx + 0]), g0 = h2f(p[idx + 1]), b0 = h2f(p[idx + 2]);
                        float r1 = h2f(p[idx + 3]), g1 = h2f(p[idx + 4]), b1 = h2f(p[idx + 5]);
                        inMean += (r0 + g0 + b0 + r1 + g1 + b1) / 6.0;
                        inDiff += (std::abs(r1 - r0) + std::abs(g1 - g0) + std::abs(b1 - b0)) / 3.0;
                        ++inCnt;
                    }
                }
                pUnlock(const_cast<AHardwareBuffer*>(lowAhwb), nullptr);
            }
        }

        double absSum[4] = {}, maxMv = 0.0, maskSum = 0.0;
        uint64_t cnt = 0;
        if (flowAhwb) {
            void* ptr = nullptr;
            if (pLock(const_cast<AHardwareBuffer*>(flowAhwb), AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &ptr) == 0 && ptr) {
                const uint16_t* p = static_cast<const uint16_t*>(ptr);
                for (uint32_t y = flowH_ / 4; y < (flowH_ * 3) / 4; ++y) {
                    for (uint32_t x = flowW_ / 4; x < (flowW_ * 3) / 4; ++x) {
                        size_t idx = (size_t(y) * flowW_ + x) * 8;
                        for (int c = 0; c < 4; ++c) {
                            float v = std::abs(h2f(p[idx + c]));
                            absSum[c] += v;
                            if (v > maxMv) maxMv = v;
                        }
                        maskSum += h2f(p[idx + 4]);
                        ++cnt;
                    }
                }
                pUnlock(const_cast<AHardwareBuffer*>(flowAhwb), nullptr);
            }
        }

        if (FILE* lf = std::fopen("/data/local/tmp/fgmtkd_npu.log", "a")) {
            std::fprintf(lf, "[frame %llu] inMean=%.3f inDiff=%.4f | mean |mv0|=(%.3f,%.3f) |mv1|=(%.3f,%.3f) maxMv=%.2f maskLogit=%.3f\n",
                         static_cast<unsigned long long>(frameNo),
                         inCnt ? (inMean / inCnt) : -1.0, inCnt ? (inDiff / inCnt) : -1.0,
                         cnt ? (absSum[0] / cnt) : -1.0, cnt ? (absSum[1] / cnt) : -1.0,
                         cnt ? (absSum[2] / cnt) : -1.0, cnt ? (absSum[3] / cnt) : -1.0,
                         maxMv, cnt ? (maskSum / cnt) : 0.0);
            std::fclose(lf);
        }
    }

    void* vkLib_ = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t gfxQF_ = 0;
    VkPhysicalDeviceMemoryProperties memProps_{};

    SharedBuffer sharedLow_{}, sharedFlow_{};
    VkBuffer coarseFlowBuf_ = VK_NULL_HANDLE;
    VkDeviceMemory coarseFlowMem_ = VK_NULL_HANDLE;
    VkBuffer rawFlowBuf_ = VK_NULL_HANDLE;
    VkDeviceMemory rawFlowMem_ = VK_NULL_HANDLE;
    VkImage flowMvImg_ = VK_NULL_HANDLE, flowMaskImg_ = VK_NULL_HANDLE;
    VkDeviceMemory flowMvMem_ = VK_NULL_HANDLE, flowMaskMem_ = VK_NULL_HANDLE;
    VkImageView flowMvView_ = VK_NULL_HANDLE, flowMaskView_ = VK_NULL_HANDLE;

    VkSemaphore semDsDone_ = VK_NULL_HANDLE, semNpuDone_ = VK_NULL_HANDLE;
    VkFence submitFence_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkRenderPass renderPass_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSet dsets_[6]{};

    VkShaderModule dsSM_ = VK_NULL_HANDLE, fcSM_ = VK_NULL_HANDLE, frSM_ = VK_NULL_HANDLE, fsSM_ = VK_NULL_HANDLE, fuSM_ = VK_NULL_HANDLE;
    VkShaderModule wpVertSM_ = VK_NULL_HANDLE, wpFragSM_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsDSL_ = VK_NULL_HANDLE, fcDSL_ = VK_NULL_HANDLE, frDSL_ = VK_NULL_HANDLE, fsDSL_ = VK_NULL_HANDLE, fuDSL_ = VK_NULL_HANDLE, wpDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout dsPL_ = VK_NULL_HANDLE, fcPL_ = VK_NULL_HANDLE, frPL_ = VK_NULL_HANDLE, fsPL_ = VK_NULL_HANDLE, fuPL_ = VK_NULL_HANDLE, wpPL_ = VK_NULL_HANDLE;
    VkPipeline dsPipe_ = VK_NULL_HANDLE, fcPipe_ = VK_NULL_HANDLE, frPipe_ = VK_NULL_HANDLE, fsPipe_ = VK_NULL_HANDLE, fuPipe_ = VK_NULL_HANDLE, wpGfxPipe_ = VK_NULL_HANDLE;

    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmdDs_ = VK_NULL_HANDLE, cmdWp_ = VK_NULL_HANDLE, cmdFlowWarp_ = VK_NULL_HANDLE, cmdPassT1_ = VK_NULL_HANDLE;

    PFN_vkDestroyInstance vkDestroyInstance_ = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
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
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkCreateSemaphore vkCreateSemaphore_ = nullptr;
    PFN_vkDestroySemaphore vkDestroySemaphore_ = nullptr;
    PFN_vkCreateFence vkCreateFence_ = nullptr;
    PFN_vkDestroyFence vkDestroyFence_ = nullptr;
    PFN_vkWaitForFences vkWaitForFences_ = nullptr;
    PFN_vkResetFences vkResetFences_ = nullptr;
    PFN_vkGetSemaphoreFdKHR vkGetSemaphoreFdKHR_ = nullptr;
    PFN_vkImportSemaphoreFdKHR vkImportSemaphoreFdKHR_ = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout_ = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
    PFN_vkCreateRenderPass vkCreateRenderPass_ = nullptr;
    PFN_vkDestroyRenderPass vkDestroyRenderPass_ = nullptr;
    PFN_vkCreateFramebuffer vkCreateFramebuffer_ = nullptr;
    PFN_vkDestroyFramebuffer vkDestroyFramebuffer_ = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
    PFN_vkCreateGraphicsPipelines vkCreateGraphicsPipelines_ = nullptr;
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
    PFN_vkCmdBeginRenderPass vkCmdBeginRenderPass_ = nullptr;
    PFN_vkCmdEndRenderPass vkCmdEndRenderPass_ = nullptr;
    PFN_vkCmdSetViewport vkCmdSetViewport_ = nullptr;
    PFN_vkCmdSetScissor vkCmdSetScissor_ = nullptr;
    PFN_vkCmdDraw vkCmdDraw_ = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets_ = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle_ = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice_ = nullptr;
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID vkGetAHBProps_ = nullptr;

    static void computeCacheToken(const FgModelSpec& spec, uint8_t token[32]) {
        uint64_t h[4] = {0xcbf29ce484222325ULL, 0x100000001b3ULL, 0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL};
        auto mix = [&](const void* data, size_t len) {
            const uint8_t* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < len; ++i) { h[i & 3] ^= p[i]; h[i & 3] *= 0x100000001b3ULL; }
        };
        mix(&spec.isGraph, sizeof(spec.isGraph));
        mix(&spec.inW, sizeof(spec.inW)); mix(&spec.inH, sizeof(spec.inH));
        if (spec.isGraph) {
            for (const auto& op : spec.ops) {
                mix(&op.desc, sizeof(op.desc));
                if (!op.weightsFp16.empty()) mix(op.weightsFp16.data(), op.weightsFp16.size() * 2);
                if (!op.biasFp16.empty()) mix(op.biasFp16.data(), op.biasFp16.size() * 2);
            }
        } else {
            for (const auto& L : spec.layers) {
                mix(&L.desc, sizeof(L.desc));
                mix(L.filterFp16.data(), L.filterFp16.size() * 2);
                mix(L.biasFp16.data(), L.biasFp16.size() * 2);
            }
        }
        std::memcpy(token, h, 32);
    }

    uint32_t findMemType(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((memProps_.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
            if (bits & (1u << i)) return i;
        }
        return UINT32_MAX;
    }

    bool initNeuron(const FgModelSpec& spec, const std::string& cacheDir) {
        nlib_ = dlopen("/vendor/lib64/mt6897/libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
        if (!nlib_) return false;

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
        *(void**)(&napi_.execStartWithDeps) = dlsym(nlib_, "NeuronExecution_startComputeWithDependencies");
        NSYM(napi_.memCreateFromAHWB, "NeuronMemory_createFromAHardwareBuffer");
        *(void**)(&napi_.memFree) = dlsym(nlib_, "NeuronMemory_free");
        *(void**)(&napi_.eventCreateFromFd) = dlsym(nlib_, "NeuronEvent_createFromSyncFenceFd");
        *(void**)(&napi_.eventGetFd) = dlsym(nlib_, "NeuronEvent_getSyncFenceFd");
        *(void**)(&napi_.eventWait) = dlsym(nlib_, "NeuronEvent_wait");
        *(void**)(&napi_.eventFree) = dlsym(nlib_, "NeuronEvent_free");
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

        uint32_t inIdx = addTensor(spec.inH, spec.inW, spec.inC);
        uint32_t curIdx = inIdx, curH = spec.inH, curW = spec.inW;

        if (spec.isGraph) {
            std::vector<uint32_t> tOp(spec.ops.size() + 1, 0);
            std::vector<uint32_t> tCh(spec.ops.size() + 1, 0);
            tOp[0] = inIdx;
            tCh[0] = spec.inC;

            for (size_t i = 0; i < spec.ops.size(); ++i) {
                const auto& op = spec.ops[i];
                const auto& d = op.desc;
                uint32_t outIdx = 0;

                if (d.opType == FG_OP_CONV2D) {
                    uint32_t inC = tCh[d.in0];
                    uint32_t fd[4] = {d.outC, d.p0, d.p0, inC};
                    NeuronOperandType ft{NEURON_TENSOR_FLOAT16, 4, fd, 0.0f, 0};
                    napi_.modelAddOperand(model_, &ft);
                    uint32_t fi = nextIdx++;
                    napi_.modelSetOperandValue(model_, fi, op.weightsFp16.data(), op.weightsFp16.size() * 2);

                    uint32_t bd[1] = {d.outC};
                    NeuronOperandType bt{NEURON_TENSOR_FLOAT16, 1, bd, 0.0f, 0};
                    napi_.modelAddOperand(model_, &bt);
                    uint32_t bi = nextIdx++;
                    napi_.modelSetOperandValue(model_, bi, op.biasFp16.data(), op.biasFp16.size() * 2);

                    uint32_t p = addScalar(int32_t(d.p2)), sw = addScalar(int32_t(d.p1));
                    uint32_t sh = addScalar(int32_t(d.p1)), fz = addScalar(int32_t(d.p3));
                    outIdx = addTensor(d.outH, d.outW, d.outC);
                    uint32_t ins[7] = {tOp[d.in0], fi, bi, p, sw, sh, fz};
                    napi_.modelAddOperation(model_, NEURON_CONV_2D, 7, ins, 1, &outIdx);
                } else if (d.opType == FG_OP_PRELU) {
                    uint32_t ad[1] = {d.outC};
                    NeuronOperandType at{NEURON_TENSOR_FLOAT16, 1, ad, 0.0f, 0};
                    napi_.modelAddOperand(model_, &at);
                    uint32_t ai = nextIdx++;
                    napi_.modelSetOperandValue(model_, ai, op.weightsFp16.data(), op.weightsFp16.size() * 2);
                    outIdx = addTensor(d.outH, d.outW, d.outC);
                    uint32_t ins[2] = {tOp[d.in0], ai};
                    napi_.modelAddOperation(model_, NEURON_PRELU, 2, ins, 1, &outIdx);
                } else if (d.opType == FG_OP_ADD) {
                    uint32_t fz = addScalar(int32_t(d.p3));
                    outIdx = addTensor(d.outH, d.outW, d.outC);
                    uint32_t ins[3] = {tOp[d.in0], tOp[d.in1], fz};
                    napi_.modelAddOperation(model_, NEURON_ADD, 3, ins, 1, &outIdx);
                } else if (d.opType == FG_OP_D2S) {
                    uint32_t blk = addScalar(int32_t(d.p0));
                    outIdx = addTensor(d.outH, d.outW, d.outC);
                    uint32_t ins[2] = {tOp[d.in0], blk};
                    napi_.modelAddOperation(model_, NEURON_DEPTH_TO_SPACE, 2, ins, 1, &outIdx);
                } else if (d.opType == FG_OP_CONCAT) {
                    uint32_t ax = addScalar(d.p0); outIdx = addTensor(d.outH, d.outW, d.outC);
                    uint32_t ins[3] = {tOp[d.in0], tOp[d.in1], ax};
                    napi_.modelAddOperation(model_, NEURON_CONCATENATION, 3, ins, 1, &outIdx);
                } else {
                    return false;
                }
                tOp[i + 1] = outIdx;
                tCh[i + 1] = d.outC;
                curIdx = outIdx;
                curH = d.outH;
                curW = d.outW;
            }
            flowH_ = curH; flowW_ = curW;
        } else {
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

                uint32_t p = addScalar(int32_t(L.desc.pad)), sw = addScalar(int32_t(L.desc.stride));
                uint32_t sh = addScalar(int32_t(L.desc.stride)), fz = addScalar(int32_t(L.desc.fuse));
                curH = (curH + L.desc.stride - 1) / L.desc.stride;
                curW = (curW + L.desc.stride - 1) / L.desc.stride;
                uint32_t outIdx = addTensor(curH, curW, L.desc.cOut);
                uint32_t ins[7] = {curIdx, fi, bi, p, sw, sh, fz};
                napi_.modelAddOperation(model_, NEURON_CONV_2D, 7, ins, 1, &outIdx);
                curIdx = outIdx;
            }
            flowH_ = curH; flowW_ = curW;
        }

        napi_.modelIdentifyInputsAndOutputs(model_, 1, &inIdx, 1, &curIdx);
        if (napi_.modelFinish(model_) != NEURON_NO_ERROR) { std::fprintf(stderr, "[fgmtk] modelFinish failed\n"); return false; }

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
        if (rc != NEURON_NO_ERROR) { std::fprintf(stderr, "[fgmtk] compFinish failed rc=%d\n", rc); return false; }

        lowBytes_ = size_t(lowH_) * lowW_ * spec.inC * sizeof(uint16_t);
        flowBytes_ = size_t(flowH_) * flowW_ * spec.outC * sizeof(uint16_t);
        napi_.compGetInputPaddedSize(comp_, 0, &lowPad_);
        napi_.compGetOutputPaddedSize(comp_, 0, &flowPad_);
        return true;
    }

    bool initVulkan() {
        vkLib_ = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!vkLib_) return false;
        auto getIPA = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(vkLib_, "vkGetInstanceProcAddr"));
        auto createInst = reinterpret_cast<PFN_vkCreateInstance>(getIPA(VK_NULL_HANDLE, "vkCreateInstance"));

        const char* instExts[] = {
            "VK_KHR_get_physical_device_properties2",
            "VK_KHR_external_memory_capabilities",
            "VK_KHR_external_semaphore_capabilities"
        };
        VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "FGMTK", 1, "FGMTK", 1, VK_API_VERSION_1_1};
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &appInfo, 0, nullptr, 3, instExts};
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
            if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                gfxQF_ = i;
                break;
            }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, gfxQF_, 1, &prio};
        std::vector<const char*> devExts = {
            "VK_KHR_external_memory", "VK_KHR_dedicated_allocation", "VK_KHR_get_memory_requirements2",
            "VK_KHR_external_semaphore", "VK_KHR_external_semaphore_fd",
            VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME
        };

        // Request REALTIME -> HIGH global queue priority (root fgmtkd) so warp/downscale preempts heavy game passes
        const char* gpExt = nullptr;
        auto enumDevExts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            getIPA(instance_, "vkEnumerateDeviceExtensionProperties"));
        if (enumDevExts) {
            uint32_t extCnt = 0;
            if (enumDevExts(phys_, nullptr, &extCnt, nullptr) == VK_SUCCESS && extCnt > 0) {
                std::vector<VkExtensionProperties> exts(extCnt);
                if (enumDevExts(phys_, nullptr, &extCnt, exts.data()) == VK_SUCCESS) {
                    for (const auto& e : exts) {
                        if (std::strcmp(e.extensionName, "VK_KHR_global_priority") == 0) { gpExt = "VK_KHR_global_priority"; break; }
                        if (std::strcmp(e.extensionName, "VK_EXT_global_priority") == 0) { gpExt = "VK_EXT_global_priority"; }
                    }
                }
            }
        }

        struct FgQueueGlobalPrioInfo {
            VkStructureType sType;
            const void* pNext;
            uint32_t globalPriority;
        };
        VkResult devRes = VK_ERROR_INITIALIZATION_FAILED;
        const char* prioName = "DEFAULT";
        if (gpExt) {
            std::vector<const char*> gpExts = devExts;
            gpExts.push_back(gpExt);
            const uint32_t prios[2] = {1024u, 512u}; // REALTIME_KHR, HIGH_KHR
            const char* names[2] = {"REALTIME", "HIGH"};
            for (int pi = 0; pi < 2; ++pi) {
                FgQueueGlobalPrioInfo gpInfo{static_cast<VkStructureType>(1000174000), nullptr, prios[pi]};
                qci.pNext = &gpInfo;
                VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr,
                                       static_cast<uint32_t>(gpExts.size()), gpExts.data(), nullptr};
                devRes = createDev(phys_, &dci, nullptr, &dev_);
                if (devRes == VK_SUCCESS) { prioName = names[pi]; break; }
            }
        }
        if (devRes != VK_SUCCESS) {
            qci.pNext = nullptr;
            VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr,
                                   static_cast<uint32_t>(devExts.size()), devExts.data(), nullptr};
            if (createDev(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) return false;
        }
        std::fprintf(stderr, "[fgmtk] Vulkan queue global priority: %s (%s)\n", prioName, gpExt ? gpExt : "none");

        #define DSYM(dst, name) dst = reinterpret_cast<PFN_##name>(getDPA(dev_, #name))
        DSYM(vkGetDeviceQueue_, vkGetDeviceQueue);
        DSYM(vkCreateBuffer_, vkCreateBuffer);
        DSYM(vkGetBufferMemoryRequirements_, vkGetBufferMemoryRequirements);
        DSYM(vkBindBufferMemory_, vkBindBufferMemory);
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
        DSYM(vkFreeMemory_, vkFreeMemory);
        DSYM(vkCreateSemaphore_, vkCreateSemaphore);
        DSYM(vkDestroySemaphore_, vkDestroySemaphore);
        DSYM(vkCreateFence_, vkCreateFence);
        DSYM(vkDestroyFence_, vkDestroyFence);
        DSYM(vkWaitForFences_, vkWaitForFences);
        DSYM(vkResetFences_, vkResetFences);
        DSYM(vkGetSemaphoreFdKHR_, vkGetSemaphoreFdKHR);
        DSYM(vkImportSemaphoreFdKHR_, vkImportSemaphoreFdKHR);
        DSYM(vkCreateShaderModule_, vkCreateShaderModule);
        DSYM(vkDestroyShaderModule_, vkDestroyShaderModule);
        DSYM(vkCreateDescriptorSetLayout_, vkCreateDescriptorSetLayout);
        DSYM(vkDestroyDescriptorSetLayout_, vkDestroyDescriptorSetLayout);
        DSYM(vkCreatePipelineLayout_, vkCreatePipelineLayout);
        DSYM(vkDestroyPipelineLayout_, vkDestroyPipelineLayout);
        DSYM(vkCreateRenderPass_, vkCreateRenderPass);
        DSYM(vkDestroyRenderPass_, vkDestroyRenderPass);
        DSYM(vkCreateFramebuffer_, vkCreateFramebuffer);
        DSYM(vkDestroyFramebuffer_, vkDestroyFramebuffer);
        DSYM(vkCreateComputePipelines_, vkCreateComputePipelines);
        DSYM(vkCreateGraphicsPipelines_, vkCreateGraphicsPipelines);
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
        DSYM(vkCmdBeginRenderPass_, vkCmdBeginRenderPass);
        DSYM(vkCmdEndRenderPass_, vkCmdEndRenderPass);
        DSYM(vkCmdSetViewport_, vkCmdSetViewport);
        DSYM(vkCmdSetScissor_, vkCmdSetScissor);
        DSYM(vkCmdDraw_, vkCmdDraw);
        DSYM(vkCmdBindPipeline_, vkCmdBindPipeline);
        DSYM(vkCmdBindDescriptorSets_, vkCmdBindDescriptorSets);
        DSYM(vkCmdPushConstants_, vkCmdPushConstants);
        DSYM(vkCmdDispatch_, vkCmdDispatch);
        DSYM(vkQueueSubmit_, vkQueueSubmit);
        DSYM(vkQueueWaitIdle_, vkQueueWaitIdle);
        DSYM(vkDestroyDevice_, vkDestroyDevice);
        DSYM(vkGetAHBProps_, vkGetAndroidHardwareBufferPropertiesANDROID);
        #undef DSYM

        vkGetDeviceQueue_(dev_, gfxQF_, 0, &queue_);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (vkCreateFence_(dev_, &fci, nullptr, &submitFence_) != VK_SUCCESS) return false;

        VkExportSemaphoreCreateInfo expSem{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, nullptr, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
        VkSemaphoreCreateInfo sciExp{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &expSem, 0};
        VkSemaphoreCreateInfo sciImp{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
        if (vkGetSemaphoreFdKHR_ && vkImportSemaphoreFdKHR_ && napi_.execStartWithDeps && napi_.eventCreateFromFd &&
            vkCreateSemaphore_(dev_, &sciExp, nullptr, &semDsDone_) == VK_SUCCESS &&
            vkCreateSemaphore_(dev_, &sciImp, nullptr, &semNpuDone_) == VK_SUCCESS) {
            canFenceChain_ = true;
        }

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

        sharedLow_  = mkShared(std::max(lowBytes_, lowPad_));
        sharedFlow_ = mkShared(std::max(flowBytes_, flowPad_));

        // Device-local coarse flow buffer (120x68 vec4 = ~130 KB)
        coarseBytes_ = size_t(coarseW_) * coarseH_ * 4 * sizeof(float);
        VkBufferCreateInfo cbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, coarseBytes_, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (vkCreateBuffer_(dev_, &cbci, nullptr, &coarseFlowBuf_) != VK_SUCCESS) return false;
        VkMemoryRequirements cReq{};
        vkGetBufferMemoryRequirements_(dev_, coarseFlowBuf_, &cReq);
        VkMemoryAllocateInfo cMai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cReq.size, findMemType(cReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (vkAllocateMemory_(dev_, &cMai, nullptr, &coarseFlowMem_) != VK_SUCCESS) return false;
        vkBindBufferMemory_(dev_, coarseFlowBuf_, coarseFlowMem_, 0);

        rawFlowBytes_ = size_t(flowW_) * flowH_ * 4 * sizeof(float);
        VkBufferCreateInfo rbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, rawFlowBytes_, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (vkCreateBuffer_(dev_, &rbci, nullptr, &rawFlowBuf_) != VK_SUCCESS) return false;
        VkMemoryRequirements rReq{};
        vkGetBufferMemoryRequirements_(dev_, rawFlowBuf_, &rReq);
        VkMemoryAllocateInfo rMai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, rReq.size, findMemType(rReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (vkAllocateMemory_(dev_, &rMai, nullptr, &rawFlowMem_) != VK_SUCCESS) return false;
        vkBindBufferMemory_(dev_, rawFlowBuf_, rawFlowMem_, 0);
        auto mkFlowTex = [&](VkFormat fmt, VkImage& im, VkDeviceMemory& dm, VkImageView& iv) -> bool {
            VkImageCreateInfo fici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt,
                {flowW_, flowH_, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (vkCreateImage_(dev_, &fici, nullptr, &im) != VK_SUCCESS) return false;
            VkMemoryRequirements mreq{}; vkGetImageMemoryRequirements_(dev_, im, &mreq);
            VkMemoryAllocateInfo fmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mreq.size, findMemType(mreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (vkAllocateMemory_(dev_, &fmai, nullptr, &dm) != VK_SUCCESS) return false;
            vkBindImageMemory_(dev_, im, dm, 0);
            VkImageViewCreateInfo fiv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            return vkCreateImageView_(dev_, &fiv, nullptr, &iv) == VK_SUCCESS;
        };
        if (!mkFlowTex(VK_FORMAT_R16G16B16A16_SFLOAT, flowMvImg_, flowMvMem_, flowMvView_)) return false;
        if (!mkFlowTex(VK_FORMAT_R16_SFLOAT, flowMaskImg_, flowMaskMem_, flowMaskView_)) return false;

        VkSamplerCreateInfo sampInfo{
            VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0,
            VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE
        };
        vkCreateSampler_(dev_, &sampInfo, nullptr, &sampler_);

        VkAttachmentDescription colorAtt{
            0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &colorRef, nullptr, nullptr, 0, nullptr};
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &colorAtt, 1, &subpass, 0, nullptr};
        if (vkCreateRenderPass_(dev_, &rpci, nullptr, &renderPass_) != VK_SUCCESS) return false;

        auto makeComputePipe = [&](const uint32_t* spv, size_t spvBytes, uint32_t numB, const VkDescriptorSetLayoutBinding* binds,
                                   uint32_t pcSize, VkShaderModule& sm, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) -> bool {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spvBytes, spv};
            if (vkCreateShaderModule_(dev_, &smci, nullptr, &sm) != VK_SUCCESS) return false;
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, numB, binds};
            if (vkCreateDescriptorSetLayout_(dev_, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
            if (vkCreatePipelineLayout_(dev_, &plci, nullptr, &pl) != VK_SUCCESS) return false;
            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, pl, VK_NULL_HANDLE, -1};
            return vkCreateComputePipelines_(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS;
        };

        VkDescriptorSetLayoutBinding b2s1[3] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };
        VkDescriptorSetLayoutBinding b2s2[4] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };
        if (!makeComputePipe(downscale_tex_spv, sizeof(downscale_tex_spv), 3, b2s1, sizeof(DownscalePC), dsSM_, dsDSL_, dsPL_, dsPipe_)) return false;
        if (!makeComputePipe(flow_coarse_spv, sizeof(flow_coarse_spv), 3, b2s1, sizeof(FlowPC), fcSM_, fcDSL_, fcPL_, fcPipe_)) return false;
        if (!makeComputePipe(flow_refine_spv, sizeof(flow_refine_spv), 4, b2s2, sizeof(FlowPC), frSM_, frDSL_, frPL_, frPipe_)) return false;
        if (!makeComputePipe(flow_smooth_spv, sizeof(flow_smooth_spv), 4, b2s2, sizeof(FlowPC), fsSM_, fsDSL_, fsPL_, fsPipe_)) return false;
        VkDescriptorSetLayoutBinding bUnp[3] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };
        if (!makeComputePipe(flow_unpack_spv, sizeof(flow_unpack_spv), 3, bUnp, sizeof(UnpackPC), fuSM_, fuDSL_, fuPL_, fuPipe_)) return false;

        // Graphics pipeline: AFBC FSR1 EASU + RCAS + Motion Warp
        VkDescriptorSetLayoutBinding wpB[4] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
        };
        VkShaderModuleCreateInfo vSmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(fullscreen_vert_spv), fullscreen_vert_spv};
        VkShaderModuleCreateInfo fSmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(warp_frag_spv), warp_frag_spv};
        vkCreateShaderModule_(dev_, &vSmci, nullptr, &wpVertSM_);
        vkCreateShaderModule_(dev_, &fSmci, nullptr, &wpFragSM_);
        VkDescriptorSetLayoutCreateInfo wpDslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, wpB};
        vkCreateDescriptorSetLayout_(dev_, &wpDslci, nullptr, &wpDSL_);
        VkPushConstantRange wpPcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(WarpPC)};
        VkPipelineLayoutCreateInfo wpPlci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &wpDSL_, 1, &wpPcr};
        vkCreatePipelineLayout_(dev_, &wpPlci, nullptr, &wpPL_);

        VkPipelineShaderStageCreateInfo gfxStages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, wpVertSM_, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, wpFragSM_, "main", nullptr}
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 0, nullptr, 0, nullptr};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE,
            VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0.0f, 0.0f, 0.0f, 1.0f
        };
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0,
            VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 1.0f, nullptr, VK_FALSE, VK_FALSE
        };
        VkPipelineColorBlendAttachmentState cbAtt{
            VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
            VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
        };
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0,
            VK_FALSE, VK_LOGIC_OP_COPY, 1, &cbAtt, {0, 0, 0, 0}
        };
        VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dynStates};
        VkGraphicsPipelineCreateInfo gpci{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0,
            2, gfxStages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &dyn,
            wpPL_, renderPass_, 0, VK_NULL_HANDLE, -1
        };
        if (vkCreateGraphicsPipelines_(dev_, VK_NULL_HANDLE, 1, &gpci, nullptr, &wpGfxPipe_) != VK_SUCCESS) return false;

        VkDescriptorPoolSize poolSizes[3] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 12},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 6, 3, poolSizes};
        vkCreateDescriptorPool_(dev_, &dpci, nullptr, &dpool_);

        VkDescriptorSetLayout layouts[6] = {dsDSL_, wpDSL_, fcDSL_, frDSL_, fsDSL_, fuDSL_};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_, 6, layouts};
        vkAllocateDescriptorSets_(dev_, &dsai, dsets_);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, gfxQF_};
        vkCreateCommandPool_(dev_, &cpci, nullptr, &cmdPool_);

        VkCommandBuffer cmds[4]{};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdPool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 4};
        vkAllocateCommandBuffers_(dev_, &cbai, cmds);
        cmdDs_ = cmds[0]; cmdWp_ = cmds[1]; cmdFlowWarp_ = cmds[2]; cmdPassT1_ = cmds[3];
        return true;
    }

    void emitFlowUnpack(VkCommandBuffer cmd) {
        VkImageMemoryBarrier toGen[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, flowMvImg_, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, flowMaskImg_, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        vkCmdPipelineBarrier_(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 0, nullptr, 0, nullptr, 2, toGen);

        UnpackPC upc{flowW_, flowH_};
        vkCmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fuPipe_);
        vkCmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fuPL_, 0, 1, &dsets_[5], 0, nullptr);
        vkCmdPushConstants_(cmd, fuPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(upc), &upc);
        vkCmdDispatch_(cmd, (flowW_ + 15) / 16, (flowH_ + 15) / 16, 1);

        VkImageMemoryBarrier toRead[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, flowMvImg_, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, flowMaskImg_, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        vkCmdPipelineBarrier_(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                              0, 0, nullptr, 0, nullptr, 2, toRead);
    }

    void emitRenderPassDraw(VkCommandBuffer cmd, const ImportedFrame& out, float sharpness, uint32_t shaderFlags) {
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, renderPass_, out.fb, {{0, 0}, {out.width, out.height}}, 0, nullptr};
        vkCmdBeginRenderPass_(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp{0.0f, 0.0f, float(out.width), float(out.height), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {out.width, out.height}};
        vkCmdSetViewport_(cmd, 0, 1, &vp);
        vkCmdSetScissor_(cmd, 0, 1, &sc);
        WarpPC wpPC{inW_, inH_, out.width, out.height, flowW_, flowH_, sharpness, shaderFlags, 0.5f};
        vkCmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wpGfxPipe_);
        vkCmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wpPL_, 0, 1, &dsets_[1], 0, nullptr);
        vkCmdPushConstants_(cmd, wpPL_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(wpPC), &wpPC);
        vkCmdDraw_(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass_(cmd);
    }

    void recordGpuFlowAndWarpCmd(VkImage img0, VkImage img1, const ImportedFrame& out, float sharpness, uint32_t shaderFlags) {
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer_(cmdFlowWarp_, &cbbi);

        VkImageMemoryBarrier acq[3] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_EXTERNAL, gfxQF_, img0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_EXTERNAL, gfxQF_, img1, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
             VK_QUEUE_FAMILY_EXTERNAL, gfxQF_, out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        if (img0 == img1) {
            acq[1] = acq[2];
            vkCmdPipelineBarrier_(cmdFlowWarp_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                  0, 0, nullptr, 0, nullptr, 2, acq);
        } else {
            vkCmdPipelineBarrier_(cmdFlowWarp_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                  0, 0, nullptr, 0, nullptr, 3, acq);
        }

        FlowPC fpc{coarseW_, coarseH_, flowW_, flowH_};
        vkCmdBindPipeline_(cmdFlowWarp_, VK_PIPELINE_BIND_POINT_COMPUTE, fcPipe_);
        vkCmdBindDescriptorSets_(cmdFlowWarp_, VK_PIPELINE_BIND_POINT_COMPUTE, fcPL_, 0, 1, &dsets_[2], 0, nullptr);
        vkCmdPushConstants_(cmdFlowWarp_, fcPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        vkCmdDispatch_(cmdFlowWarp_, (coarseW_ + 15) / 16, (coarseH_ + 15) / 16, 1);

        VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier_(cmdFlowWarp_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 1, &mb1, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline_(cmdFlowWarp_, VK_PIPELINE_BIND_POINT_COMPUTE, frPipe_);
        vkCmdBindDescriptorSets_(cmdFlowWarp_, VK_PIPELINE_BIND_POINT_COMPUTE, frPL_, 0, 1, &dsets_[3], 0, nullptr);
        vkCmdPushConstants_(cmdFlowWarp_, frPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        vkCmdDispatch_(cmdFlowWarp_, (flowW_ + 15) / 16, (flowH_ + 15) / 16, 1);

        VkMemoryBarrier mb1b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier_(cmdFlowWarp_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 1, &mb1b, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline_(cmdFlowWarp_, VK_PIPELINE_BIND_POINT_COMPUTE, fsPipe_);
        vkCmdBindDescriptorSets_(cmdFlowWarp_, VK_PIPELINE_BIND_POINT_COMPUTE, fsPL_, 0, 1, &dsets_[4], 0, nullptr);
        vkCmdPushConstants_(cmdFlowWarp_, fsPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        vkCmdDispatch_(cmdFlowWarp_, (flowW_ + 15) / 16, (flowH_ + 15) / 16, 1);

        VkMemoryBarrier mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier_(cmdFlowWarp_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 1, &mb2, 0, nullptr, 0, nullptr);

        emitFlowUnpack(cmdFlowWarp_);
        emitRenderPassDraw(cmdFlowWarp_, out, sharpness, shaderFlags);

        VkImageMemoryBarrier rel[3] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             gfxQF_, VK_QUEUE_FAMILY_EXTERNAL, out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             gfxQF_, VK_QUEUE_FAMILY_EXTERNAL, img0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             gfxQF_, VK_QUEUE_FAMILY_EXTERNAL, img1, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        uint32_t relCnt = (img0 == img1) ? 2u : 3u;
        vkCmdPipelineBarrier_(cmdFlowWarp_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                              VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, relCnt, rel);
        vkEndCommandBuffer_(cmdFlowWarp_);
    }

    void recordPassthroughT1Cmd(VkImage img1, const ImportedFrame& out, float sharpness, uint32_t shaderFlags) {
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer_(cmdPassT1_, &cbbi);

        VkImageMemoryBarrier acq[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_EXTERNAL, gfxQF_, img1, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
             VK_QUEUE_FAMILY_EXTERNAL, gfxQF_, out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        vkCmdPipelineBarrier_(cmdPassT1_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                              0, 0, nullptr, 0, nullptr, 2, acq);

        emitRenderPassDraw(cmdPassT1_, out, sharpness, shaderFlags);

        VkImageMemoryBarrier rel[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             gfxQF_, VK_QUEUE_FAMILY_EXTERNAL, out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             gfxQF_, VK_QUEUE_FAMILY_EXTERNAL, img1, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        vkCmdPipelineBarrier_(cmdPassT1_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                              VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, rel);
        vkEndCommandBuffer_(cmdPassT1_);
    }

    void recordDownscaleCmd(VkImage img0, VkImage img1) {
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer_(cmdDs_, &cbbi);

        VkImageMemoryBarrier acq[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_EXTERNAL, gfxQF_, img0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_EXTERNAL, gfxQF_, img1, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        uint32_t cnt = (img0 == img1) ? 1u : 2u;
        vkCmdPipelineBarrier_(cmdDs_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 0, nullptr, 0, nullptr, cnt, acq);

        DownscalePC dsPC{inW_, inH_, lowW_, lowH_};
        vkCmdBindPipeline_(cmdDs_, VK_PIPELINE_BIND_POINT_COMPUTE, dsPipe_);
        vkCmdBindDescriptorSets_(cmdDs_, VK_PIPELINE_BIND_POINT_COMPUTE, dsPL_, 0, 1, &dsets_[0], 0, nullptr);
        vkCmdPushConstants_(cmdDs_, dsPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dsPC), &dsPC);
        vkCmdDispatch_(cmdDs_, (lowW_ + 15) / 16, (lowH_ + 15) / 16, 1);
        vkEndCommandBuffer_(cmdDs_);
    }

    void recordWarpCmd(VkImage img0, VkImage img1, const ImportedFrame& out, float sharpness, uint32_t shaderFlags) {
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer_(cmdWp_, &cbbi);

        VkImageMemoryBarrier acqOut{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_QUEUE_FAMILY_EXTERNAL, gfxQF_, out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
        };
        vkCmdPipelineBarrier_(cmdWp_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &acqOut);

        emitFlowUnpack(cmdWp_);
        emitRenderPassDraw(cmdWp_, out, sharpness, shaderFlags);

        VkImageMemoryBarrier rel[3] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             gfxQF_, VK_QUEUE_FAMILY_EXTERNAL, out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             gfxQF_, VK_QUEUE_FAMILY_EXTERNAL, img0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             gfxQF_, VK_QUEUE_FAMILY_EXTERNAL, img1, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        uint32_t relCnt = (img0 == img1) ? 2u : 3u;
        vkCmdPipelineBarrier_(cmdWp_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                              VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, relCnt, rel);
        vkEndCommandBuffer_(cmdWp_);
    }
};
