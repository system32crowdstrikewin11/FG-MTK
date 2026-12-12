#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ffx_of_prepare_luma.spv.h"
#include "ffx_of_luma_pyramid.spv.h"
#include "ffx_of_scd_hist.spv.h"
#include "ffx_of_scd_div.spv.h"
#include "ffx_of_compute_v5.spv.h"
#include "ffx_of_filter_v5.spv.h"
#include "ffx_of_scale_v5.spv.h"
#include "fsr3_interp.spv.h"

namespace fgmtk_fsr3 {

struct DevFns {
    PFN_vkGetDeviceProcAddr           getDeviceProcAddr = nullptr;
    PFN_vkDestroyDevice               destroyDevice = nullptr;
    PFN_vkDeviceWaitIdle              deviceWaitIdle = nullptr;
    PFN_vkGetDeviceQueue              getDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2             getDeviceQueue2 = nullptr;
    PFN_vkQueueSubmit                 queueSubmit = nullptr;
    PFN_vkQueueSubmit2                queueSubmit2 = nullptr;
    PFN_vkQueueWaitIdle               queueWaitIdle = nullptr;
    PFN_vkCreateSwapchainKHR          createSwapchainKHR = nullptr;
    PFN_vkDestroySwapchainKHR         destroySwapchainKHR = nullptr;
    PFN_vkGetSwapchainImagesKHR       getSwapchainImagesKHR = nullptr;
    PFN_vkAcquireNextImageKHR         acquireNextImageKHR = nullptr;
    PFN_vkQueuePresentKHR             queuePresentKHR = nullptr;

    PFN_vkCreateBuffer                createBuffer = nullptr;
    PFN_vkDestroyBuffer               destroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements getBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory            bindBufferMemory = nullptr;
    PFN_vkMapMemory                   mapMemory = nullptr;
    PFN_vkUnmapMemory                 unmapMemory = nullptr;
    PFN_vkCmdClearColorImage          cmdClearColorImage = nullptr;

    PFN_vkCreateImage                 createImage = nullptr;
    PFN_vkDestroyImage                destroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements  getImageMemoryRequirements = nullptr;
    PFN_vkAllocateMemory              allocateMemory = nullptr;
    PFN_vkFreeMemory                  freeMemory = nullptr;
    PFN_vkBindImageMemory             bindImageMemory = nullptr;
    PFN_vkCreateImageView             createImageView = nullptr;
    PFN_vkDestroyImageView            destroyImageView = nullptr;
    PFN_vkCreateSampler               createSampler = nullptr;
    PFN_vkDestroySampler              destroySampler = nullptr;
    PFN_vkCreateShaderModule          createShaderModule = nullptr;
    PFN_vkDestroyShaderModule         destroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout   createDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout  destroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout        createPipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout       destroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines      createComputePipelines = nullptr;
    PFN_vkDestroyPipeline             destroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool        createDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool       destroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets      allocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets        updateDescriptorSets = nullptr;
    PFN_vkCreateCommandPool           createCommandPool = nullptr;
    PFN_vkDestroyCommandPool          destroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers      allocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer          beginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer            endCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer          resetCommandBuffer = nullptr;
    PFN_vkCreateSemaphore             createSemaphore = nullptr;
    PFN_vkDestroySemaphore            destroySemaphore = nullptr;
    PFN_vkCreateFence                 createFence = nullptr;
    PFN_vkDestroyFence                destroyFence = nullptr;
    PFN_vkWaitForFences               waitForFences = nullptr;
    PFN_vkResetFences                 resetFences = nullptr;
    PFN_vkCmdPipelineBarrier          cmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyImage                cmdCopyImage = nullptr;
    PFN_vkCmdBlitImage                cmdBlitImage = nullptr;
    PFN_vkCmdBindPipeline             cmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets       cmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants            cmdPushConstants = nullptr;
    PFN_vkCmdDispatch                 cmdDispatch = nullptr;
};

struct GpuImg {
    VkImage        img  = VK_NULL_HANDLE;
    VkDeviceMemory mem  = VK_NULL_HANDLE;
    VkImageView    view = VK_NULL_HANDLE;
    uint32_t       w = 0, h = 0;
    bool           inited = false;
};

struct alignas(16) CbOF {
    int32_t  iInputLumaResolution[2];
    uint32_t uOpticalFlowPyramidLevel;
    uint32_t uOpticalFlowPyramidLevelCount;
    uint32_t iFrameIndex;
    uint32_t backbufferTransferFunction;
    float    minMaxLuminance[2];
};

struct alignas(16) CbOFSpd {
    uint32_t mips;
    uint32_t numWorkGroups;
    uint32_t workGroupOffset[2];
    uint32_t numWorkGroupOpticalFlowInputPyramid;
    uint32_t pad0, pad1, pad2;
};

struct InterpPC {
    uint32_t outW, outH;
    float    sharpness;
    uint32_t flags;
    float    interpT;
    uint32_t pad0, pad1, pad2;
};

static constexpr uint32_t kMaxPyrLevels = 7;

struct FrameSlot {
    VkCommandBuffer cmd         = VK_NULL_HANDLE;
    VkFence         fence       = VK_NULL_HANDLE;
    VkSemaphore     semSynthAcq  = VK_NULL_HANDLE;
    VkSemaphore     semSynthAcq2 = VK_NULL_HANDLE;
    VkSemaphore     semSynthOut  = VK_NULL_HANDLE;
    VkSemaphore     semSynthOut2 = VK_NULL_HANDLE;
    VkSemaphore     semRealOut   = VK_NULL_HANDLE;

    VkDescriptorSet dsPrep      = VK_NULL_HANDLE;
    VkDescriptorSet dsLumaPyr   = VK_NULL_HANDLE;
    VkDescriptorSet dsScdHist   = VK_NULL_HANDLE;
    VkDescriptorSet dsScdDiv    = VK_NULL_HANDLE;
    VkDescriptorSet dsCompute[kMaxPyrLevels]{};
    VkDescriptorSet dsFilter[kMaxPyrLevels]{};
    VkDescriptorSet dsScale[kMaxPyrLevels]{};
    VkDescriptorSet dsInterp    = VK_NULL_HANDLE;

    GpuImg synthImg;
};

class Fsr3GpuPipeline {
public:
    static constexpr uint32_t kSlots = 4;
    static constexpr uint32_t kUboStride = 256;
    static constexpr uint32_t kUboSlicesPerSlot = kMaxPyrLevels + 1; // 0..6 = cbOF(level), 7 = cbOF_SPD

    bool init(VkDevice dev, const DevFns& fn, const VkPhysicalDeviceMemoryProperties& memProps,
              uint32_t queueFamily, uint32_t width, uint32_t height) {
        dev_ = dev;
        fn_ = &fn;
        memProps_ = memProps;
        w_ = width;
        h_ = height;

        // Compute pyramid levels (official AMD = 7 when resolution >= 256)
        uint32_t minDim = std::min(w_, h_);
        pyrLevels_ = (minDim >= 256u) ? 7u : (minDim >= 128u ? 6u : 5u);

        ofW_[0] = (w_ + 7u) / 8u;
        ofH_[0] = (h_ + 7u) / 8u;
        for (uint32_t i = 1; i < kMaxPyrLevels; ++i) {
            ofW_[i] = std::max(1u, (ofW_[i - 1] + 1u) / 2u);
            ofH_[i] = std::max(1u, (ofH_[i - 1] + 1u) / 2u);
        }

        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (fn_->createSampler(dev_, &sci, nullptr, &sampler_) != VK_SUCCESS) return false;

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queueFamily;
        if (fn_->createCommandPool(dev_, &cpci, nullptr, &cmdPool_) != VK_SUCCESS) return false;

        // Persistently mapped UBO for all slots & pyramid levels
        VkDeviceSize uboSize = VkDeviceSize(kSlots) * kUboSlicesPerSlot * kUboStride;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = uboSize;
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (fn_->createBuffer(dev_, &bci, nullptr, &uboBuf_) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        fn_->getBufferMemoryRequirements(dev_, uboBuf_, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = findMemType(mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (fn_->allocateMemory(dev_, &mai, nullptr, &uboMem_) != VK_SUCCESS) return false;
        if (fn_->bindBufferMemory(dev_, uboBuf_, uboMem_, 0) != VK_SUCCESS) return false;
        if (fn_->mapMemory(dev_, uboMem_, 0, uboSize, 0, reinterpret_cast<void**>(&uboPtr_)) != VK_SUCCESS) return false;

        if (!createAllPipelines()) return false;

        // Descriptor pool
        VkDescriptorPoolSize ps[4] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          256},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          256},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         128},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 128;
        dpci.poolSizeCount = 4;
        dpci.pPoolSizes = ps;
        if (fn_->createDescriptorPool(dev_, &dpci, nullptr, &descPool_) != VK_SUCCESS) return false;

        // History UNORM frames
        for (uint32_t i = 0; i < kSlots; ++i) {
            if (!createImg(w_, h_, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, hist_[i]))
                return false;
        }

        // AMD Optical Flow ping-pong luma pyramids (2 frames x 7 levels, R8_UINT)
        for (uint32_t p = 0; p < 2; ++p) {
            for (uint32_t l = 0; l < kMaxPyrLevels; ++l) {
                uint32_t lw = std::max(4u, (w_ + ((1u << l) - 1u)) >> l);
                uint32_t lh = std::max(4u, (h_ + ((1u << l) - 1u)) >> l);
                if (!createImg(lw, lh, VK_FORMAT_R8_UINT,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               luma_[p][l]))
                    return false;
            }
        }

        // AMD Optical Flow RG16I pyramids (ofRaw + ofFilt)
        for (uint32_t l = 0; l < kMaxPyrLevels; ++l) {
            VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            if (!createImg(ofW_[l], ofH_[l], VK_FORMAT_R16G16_SINT, u, ofRaw_[l])) return false;
            if (!createImg(ofW_[l], ofH_[l], VK_FORMAT_R16G16_SINT, u, ofFilt_[l])) return false;
        }

        // AMD SCD textures (256 * 9 = 2304 x 1, plus 3x1 temp/output)
        VkImageUsageFlags scdU = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!createImg(2304, 1, VK_FORMAT_R32_UINT,   scdU, scdHist_)) return false;
        if (!createImg(2304, 1, VK_FORMAT_R32_SFLOAT, scdU, scdPrevHist_)) return false;
        if (!createImg(3,    1, VK_FORMAT_R32_UINT,   scdU, scdTemp_)) return false;
        if (!createImg(3,    1, VK_FORMAT_R32_UINT,   scdU, scdOutput_)) return false;

        // Per-slot command buffers, sync, synthImg, and descriptor sets
        VkCommandBuffer cmds[kSlots]{};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdPool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, kSlots};
        if (fn_->allocateCommandBuffers(dev_, &cbai, cmds) != VK_SUCCESS) return false;
        VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};

        for (uint32_t i = 0; i < kSlots; ++i) {
            auto& s = slots_[i];
            s.cmd = cmds[i];
            if (fn_->createFence(dev_, &fci, nullptr, &s.fence) != VK_SUCCESS) return false;
            if (fn_->createSemaphore(dev_, &smci, nullptr, &s.semSynthAcq) != VK_SUCCESS) return false;
            if (fn_->createSemaphore(dev_, &smci, nullptr, &s.semSynthAcq2) != VK_SUCCESS) return false;
            if (fn_->createSemaphore(dev_, &smci, nullptr, &s.semSynthOut) != VK_SUCCESS) return false;
            if (fn_->createSemaphore(dev_, &smci, nullptr, &s.semSynthOut2) != VK_SUCCESS) return false;
            if (fn_->createSemaphore(dev_, &smci, nullptr, &s.semRealOut) != VK_SUCCESS) return false;
            if (!createImg(w_, h_, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, s.synthImg))
                return false;

            if (!allocDs(dslPrep_, s.dsPrep) || !allocDs(dslLumaPyr_, s.dsLumaPyr) ||
                !allocDs(dslScdHist_, s.dsScdHist) || !allocDs(dslScdDiv_, s.dsScdDiv) ||
                !allocDs(dslInterp_, s.dsInterp)) return false;
            for (uint32_t l = 0; l < kMaxPyrLevels; ++l) {
                if (!allocDs(dslCompute_, s.dsCompute[l]) || !allocDs(dslFilter_, s.dsFilter[l])) return false;
                if (l > 0 && !allocDs(dslScale_, s.dsScale[l])) return false;
            }
        }

        ready_ = true;
        return true;
    }

    void destroy() {
        if (!fn_ || dev_ == VK_NULL_HANDLE) return;
        for (uint32_t i = 0; i < kSlots; ++i) {
            auto& s = slots_[i];
            if (s.fence) fn_->destroyFence(dev_, s.fence, nullptr);
            if (s.semSynthAcq) fn_->destroySemaphore(dev_, s.semSynthAcq, nullptr);
            if (s.semSynthAcq2) fn_->destroySemaphore(dev_, s.semSynthAcq2, nullptr);
            if (s.semSynthOut) fn_->destroySemaphore(dev_, s.semSynthOut, nullptr);
            if (s.semSynthOut2) fn_->destroySemaphore(dev_, s.semSynthOut2, nullptr);
            if (s.semRealOut) fn_->destroySemaphore(dev_, s.semRealOut, nullptr);
            destroyImg(s.synthImg);
            destroyImg(hist_[i]);
        }
        for (uint32_t p = 0; p < 2; ++p)
            for (uint32_t l = 0; l < kMaxPyrLevels; ++l) destroyImg(luma_[p][l]);
        for (uint32_t l = 0; l < kMaxPyrLevels; ++l) { destroyImg(ofRaw_[l]); destroyImg(ofFilt_[l]); }
        destroyImg(scdHist_); destroyImg(scdPrevHist_); destroyImg(scdTemp_); destroyImg(scdOutput_);
        if (descPool_) fn_->destroyDescriptorPool(dev_, descPool_, nullptr);
        auto killP = [&](VkPipeline& p, VkPipelineLayout& pl, VkDescriptorSetLayout& d) {
            if (p) fn_->destroyPipeline(dev_, p, nullptr);
            if (pl) fn_->destroyPipelineLayout(dev_, pl, nullptr);
            if (d) fn_->destroyDescriptorSetLayout(dev_, d, nullptr);
            p = VK_NULL_HANDLE; pl = VK_NULL_HANDLE; d = VK_NULL_HANDLE;
        };
        killP(pipePrep_, plPrep_, dslPrep_);
        killP(pipeLumaPyr_, plLumaPyr_, dslLumaPyr_);
        killP(pipeScdHist_, plScdHist_, dslScdHist_);
        killP(pipeScdDiv_, plScdDiv_, dslScdDiv_);
        killP(pipeCompute_, plCompute_, dslCompute_);
        killP(pipeFilter_, plFilter_, dslFilter_);
        killP(pipeScale_, plScale_, dslScale_);
        killP(pipeInterp_, plInterp_, dslInterp_);
        if (uboPtr_ && uboMem_) { fn_->unmapMemory(dev_, uboMem_); uboPtr_ = nullptr; }
        if (uboBuf_) fn_->destroyBuffer(dev_, uboBuf_, nullptr);
        if (uboMem_) fn_->freeMemory(dev_, uboMem_, nullptr);
        if (cmdPool_) fn_->destroyCommandPool(dev_, cmdPool_, nullptr);
        if (sampler_) fn_->destroySampler(dev_, sampler_, nullptr);
        ready_ = false;
    }

    bool ready() const { return ready_; }
    bool hasHistory() const { return hasHistory_; }

    FrameSlot& acquireSlot(uint32_t& outSlotIdx) {
        outSlotIdx = slotCursor_;
        slotCursor_ = (slotCursor_ + 1) % kSlots;
        auto& s = slots_[outSlotIdx];
        fn_->waitForFences(dev_, 1, &s.fence, VK_TRUE, UINT64_MAX);
        fn_->resetFences(dev_, 1, &s.fence);
        fn_->resetCommandBuffer(s.cmd, 0);
        return s;
    }

    uint32_t pyrLevels() const { return pyrLevels_; }

    void recordFrame(FrameSlot& s, uint32_t slotIdx, VkImage realSwapImg,
                     VkImage synthSwapImg, bool doSynth, float sharpness, uint32_t interpFlags) {
        float t = 0.5f;
        recordMultiFrame(s, slotIdx, realSwapImg, &synthSwapImg, &t,
                         (doSynth && synthSwapImg != VK_NULL_HANDLE) ? 1u : 0u,
                         sharpness, interpFlags, false);
    }

    void recordMultiFrame(FrameSlot& s, uint32_t slotIdx, VkImage realSwapImg,
                          const VkImage* synthSwapImgs, const float* synthTs, uint32_t synthCount,
                          float sharpness, uint32_t interpFlags, bool useCopy = false) {
        GpuImg& currH = hist_[slotIdx];
        GpuImg& prevH = hist_[lastHistIdx_];
        uint32_t currP = frameIndex_ & 1u;
        uint32_t prevP = currP ^ 1u;

        uint32_t spdWgX = (w_ + 63u) / 64u;
        uint32_t spdWgY = (h_ + 63u) / 64u;
        uint32_t spdNumWg = spdWgX * spdWgY;
        VkDeviceSize slotBase = VkDeviceSize(slotIdx) * kUboSlicesPerSlot * kUboStride;
        for (uint32_t l = 0; l < kMaxPyrLevels; ++l) {
            CbOF cb{{static_cast<int32_t>(w_), static_cast<int32_t>(h_)}, l, pyrLevels_, frameIndex_, 0u, {0.0f, 1.0f}};
            std::memcpy(uboPtr_ + slotBase + l * kUboStride, &cb, sizeof(cb));
        }
        CbOFSpd spd{6u, spdNumWg, {0u, 0u}, spdNumWg, 0u, 0u, 0u};
        std::memcpy(uboPtr_ + slotBase + kMaxPyrLevels * kUboStride, &spd, sizeof(spd));

        updateSlotDescriptors(s, slotBase, currH, prevH, currP, prevP);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        fn_->beginCommandBuffer(s.cmd, &bi);

        auto transferImg = [&](VkImage src, VkImage dst) {
            if (useCopy && fn_->cmdCopyImage) {
                VkImageCopy cp{};
                cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                cp.extent = {w_, h_, 1};
                fn_->cmdCopyImage(s.cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
            } else {
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.srcOffsets[1] = {static_cast<int32_t>(w_), static_cast<int32_t>(h_), 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.dstOffsets[1] = {static_cast<int32_t>(w_), static_cast<int32_t>(h_), 1};
                fn_->cmdBlitImage(s.cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
            }
        };

        if (!ofInited_) {
            clearTemporalResources(s.cmd);
            ofInited_ = true;
        }

        // 1) Copy/Blit realSwapImg -> currH
        VkImageMemoryBarrier b1[2] = {
            imgBarrier(realSwapImg, VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            imgBarrier(currH.img, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                       currH.inited ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
        };
        fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b1);

        transferImg(realSwapImg, currH.img);

        VkImageMemoryBarrier b2[2] = {
            imgBarrier(realSwapImg, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
            imgBarrier(currH.img, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        };
        fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                0, 0, nullptr, 0, nullptr, 2, b2);
        currH.inited = true;

        // 2) AMD Pass 1: PrepareLuma
        VkImageMemoryBarrier bPrepL[kMaxPyrLevels];
        for (uint32_t l = 0; l < kMaxPyrLevels; ++l) {
            bPrepL[l] = imgBarrier(luma_[currP][l].img, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        }
        fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 0, nullptr, 0, nullptr, kMaxPyrLevels, bPrepL);

        dispatchPass(s.cmd, pipePrep_, plPrep_, s.dsPrep, ((w_ + 1u) / 2u + 15u) / 16u, ((h_ + 1u) / 2u + 15u) / 16u, 1u);

        VkImageMemoryBarrier bL0 = imgBarrier(luma_[currP][0].img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
        fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 0, nullptr, 0, nullptr, 1, &bL0);

        // 3) AMD Pass 2: ComputeLuminancePyramid (SPD 6 mips)
        dispatchPass(s.cmd, pipeLumaPyr_, plLumaPyr_, s.dsLumaPyr, spdWgX, spdWgY, 1u);

        VkImageMemoryBarrier bLumaRO[kMaxPyrLevels];
        for (uint32_t l = 0; l < kMaxPyrLevels; ++l) {
            bLumaRO[l] = imgBarrier(luma_[currP][l].img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 0, nullptr, 0, nullptr, kMaxPyrLevels, bLumaRO);

        // 4) AMD Passes 3-7 + Multi-Frame Interpolation (1 flow pass -> 1 or 2 synth frames)
        bool synthUsed = false;
        if (synthCount > 0 && hasHistory_ && synthSwapImgs && synthTs) {
            VkImageMemoryBarrier bHistClr = imgBarrier(scdHist_.img, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bHistClr);
            VkClearColorValue zero{};
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            fn_->cmdClearColorImage(s.cmd, scdHist_.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &rng);
            VkImageMemoryBarrier bHistGen = imgBarrier(scdHist_.img, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bHistGen);

            uint32_t strataW = std::max(1u, (w_ / 4u) / 3u);
            dispatchPass(s.cmd, pipeScdHist_, plScdHist_, s.dsScdHist, (strataW + 31u) / 32u, 16u, 9u);

            VkImageMemoryBarrier bScd1 = imgBarrier(scdHist_.img, VK_ACCESS_SHADER_WRITE_BIT,
                                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bScd1);

            dispatchPass(s.cmd, pipeScdDiv_, plScdDiv_, s.dsScdDiv, 9u, 3u, 1u);

            VkImageMemoryBarrier bScd2[2] = {
                imgBarrier(scdOutput_.img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL),
                imgBarrier(ofRaw_[pyrLevels_ - 1].img, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
            };
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, bScd2);

            for (int level = static_cast<int>(pyrLevels_) - 1; level >= 0; --level) {
                uint32_t L = static_cast<uint32_t>(level);
                uint32_t lw = std::max(1u, w_ >> L);
                uint32_t lh = std::max(1u, h_ >> L);
                uint32_t dxC = (((lw + 3u) / 4u) * 16u + 63u) / 64u;
                uint32_t dyC = (lh + 15u) / 16u;
                dispatchPass(s.cmd, pipeCompute_, plCompute_, s.dsCompute[L], dxC, dyC, 1u);

                VkImageMemoryBarrier bCF[2] = {
                    imgBarrier(ofRaw_[L].img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    imgBarrier(ofFilt_[L].img, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                };
                fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, bCF);

                dispatchPass(s.cmd, pipeFilter_, plFilter_, s.dsFilter[L], (ofW_[L] + 15u) / 16u, (ofH_[L] + 3u) / 4u, 1u);

                if (L > 0) {
                    VkImageMemoryBarrier bFS[2] = {
                        imgBarrier(ofFilt_[L].img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                        imgBarrier(ofRaw_[L - 1].img, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                    };
                    fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, bFS);

                    dispatchPass(s.cmd, pipeScale_, plScale_, s.dsScale[L], (ofW_[L - 1] + 3u) / 4u, (ofH_[L - 1] + 3u) / 4u, 1u);

                    VkImageMemoryBarrier bNext = imgBarrier(ofRaw_[L - 1].img, VK_ACCESS_SHADER_WRITE_BIT,
                                                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
                    fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bNext);
                } else {
                    VkImageMemoryBarrier bEnd = imgBarrier(ofFilt_[0].img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bEnd);
                }
            }

            for (uint32_t si = 0; si < synthCount; ++si) {
                VkImage dstSwap = synthSwapImgs[si];
                if (dstSwap == VK_NULL_HANDLE) continue;

                VkImageMemoryBarrier bPrepS = imgBarrier(
                    s.synthImg.img,
                    synthUsed ? VK_ACCESS_TRANSFER_READ_BIT : 0,
                    VK_ACCESS_SHADER_WRITE_BIT,
                    synthUsed ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL);
                fn_->cmdPipelineBarrier(s.cmd,
                                        synthUsed ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bPrepS);

                InterpPC ipc{w_, h_, sharpness, interpFlags, synthTs[si], 0u, 0u, 0u};
                fn_->cmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInterp_);
                fn_->cmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plInterp_, 0, 1, &s.dsInterp, 0, nullptr);
                fn_->cmdPushConstants(s.cmd, plInterp_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                fn_->cmdDispatch(s.cmd, (w_ + 7u) / 8u, (h_ + 7u) / 8u, 1u);

                VkImageMemoryBarrier bOut1[2] = {
                    imgBarrier(s.synthImg.img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    imgBarrier(dstSwap, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, bOut1);
                transferImg(s.synthImg.img, dstSwap);
                VkImageMemoryBarrier bOut2 = imgBarrier(dstSwap, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
                fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &bOut2);
                synthUsed = true;
            }
        }

        // Solid split-screen bar on Real frame too when Split Wipe debug mode is enabled
        if ((interpFlags & 2u) != 0u && realSwapImg != VK_NULL_HANDLE) {
            VkImageMemoryBarrier bPrepR = imgBarrier(
                s.synthImg.img,
                synthUsed ? VK_ACCESS_TRANSFER_READ_BIT : 0,
                VK_ACCESS_SHADER_WRITE_BIT,
                synthUsed ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL);
            fn_->cmdPipelineBarrier(s.cmd,
                                    synthUsed ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bPrepR);

            InterpPC rpc{w_, h_, 0.0f, (interpFlags | 4u) & ~1u, 1.0f, 0u, 0u, 0u};
            fn_->cmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInterp_);
            fn_->cmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plInterp_, 0, 1, &s.dsInterp, 0, nullptr);
            fn_->cmdPushConstants(s.cmd, plInterp_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
            fn_->cmdDispatch(s.cmd, (w_ + 7u) / 8u, (h_ + 7u) / 8u, 1u);

            VkImageMemoryBarrier bR1[2] = {
                imgBarrier(s.synthImg.img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                imgBarrier(realSwapImg, VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, bR1);
            transferImg(s.synthImg.img, realSwapImg);
            VkImageMemoryBarrier bR2 = imgBarrier(realSwapImg, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &bR2);
        }

        fn_->endCommandBuffer(s.cmd);
        lastHistIdx_ = slotIdx;
        hasHistory_ = true;
        frameIndex_++;
    }

private:
    static VkImageMemoryBarrier imgBarrier(VkImage img, VkAccessFlags srcA, VkAccessFlags dstA,
                                           VkImageLayout oldL, VkImageLayout newL) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcA; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return b;
    }

    void dispatchPass(VkCommandBuffer cmd, VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSet ds,
                      uint32_t gx, uint32_t gy, uint32_t gz) {
        fn_->cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        fn_->cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        fn_->cmdDispatch(cmd, std::max(1u, gx), std::max(1u, gy), std::max(1u, gz));
    }

    void clearTemporalResources(VkCommandBuffer cmd) {
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkClearColorValue zero{};
        std::vector<VkImageMemoryBarrier> pre, post;
        auto addClr = [&](VkImage img, VkImageLayout finalL) {
            pre.push_back(imgBarrier(img, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
            post.push_back(imgBarrier(img, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalL));
        };
        for (uint32_t p = 0; p < 2; ++p)
            for (uint32_t l = 0; l < kMaxPyrLevels; ++l) addClr(luma_[p][l].img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        addClr(scdHist_.img, VK_IMAGE_LAYOUT_GENERAL);
        addClr(scdPrevHist_.img, VK_IMAGE_LAYOUT_GENERAL);
        addClr(scdTemp_.img, VK_IMAGE_LAYOUT_GENERAL);
        addClr(scdOutput_.img, VK_IMAGE_LAYOUT_GENERAL);

        fn_->cmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(pre.size()), pre.data());
        for (auto& b : pre) fn_->cmdClearColorImage(cmd, b.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &rng);
        fn_->cmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(post.size()), post.data());
    }

    void updateSlotDescriptors(FrameSlot& s, VkDeviceSize slotBase, const GpuImg& currH, const GpuImg& prevH,
                               uint32_t currP, uint32_t prevP) {
        std::vector<VkWriteDescriptorSet> ws;
        ws.reserve(96);
        VkDescriptorBufferInfo biL[kMaxPyrLevels + 1];
        for (uint32_t i = 0; i <= kMaxPyrLevels; ++i) biL[i] = {uboBuf_, slotBase + i * kUboStride, 32};

        VkDescriptorImageInfo imCurrColor{VK_NULL_HANDLE, currH.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo imPrevSamp{sampler_, prevH.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo imCurrSamp{sampler_, currH.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo imLumaW[kMaxPyrLevels], imLumaCurrR[kMaxPyrLevels], imLumaPrevR[kMaxPyrLevels];
        VkDescriptorImageInfo imOfRawW[kMaxPyrLevels], imOfRawR[kMaxPyrLevels], imOfFiltW[kMaxPyrLevels], imOfFiltR[kMaxPyrLevels];
        for (uint32_t l = 0; l < kMaxPyrLevels; ++l) {
            imLumaW[l]     = {VK_NULL_HANDLE, luma_[currP][l].view, VK_IMAGE_LAYOUT_GENERAL};
            imLumaCurrR[l] = {VK_NULL_HANDLE, luma_[currP][l].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            imLumaPrevR[l] = {VK_NULL_HANDLE, luma_[prevP][l].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            imOfRawW[l]    = {VK_NULL_HANDLE, ofRaw_[l].view,       VK_IMAGE_LAYOUT_GENERAL};
            imOfRawR[l]    = {VK_NULL_HANDLE, ofRaw_[l].view,       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            imOfFiltW[l]   = {VK_NULL_HANDLE, ofFilt_[l].view,      VK_IMAGE_LAYOUT_GENERAL};
            imOfFiltR[l]   = {VK_NULL_HANDLE, ofFilt_[l].view,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkDescriptorImageInfo imScdH{VK_NULL_HANDLE, scdHist_.view,     VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo imScdP{VK_NULL_HANDLE, scdPrevHist_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo imScdT{VK_NULL_HANDLE, scdTemp_.view,     VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo imScdO{VK_NULL_HANDLE, scdOutput_.view,   VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo imSynth{VK_NULL_HANDLE, s.synthImg.view,  VK_IMAGE_LAYOUT_GENERAL};

        auto addImg = [&](VkDescriptorSet ds, uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* info) {
            ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0, 1, t, info, nullptr, nullptr});
        };
        auto addBuf = [&](VkDescriptorSet ds, uint32_t b, const VkDescriptorBufferInfo* info) {
            ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, info, nullptr});
        };

        // Pass 1: PrepareLuma
        addImg(s.dsPrep, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imCurrColor);
        addImg(s.dsPrep, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imLumaW[0]);
        addBuf(s.dsPrep, 2, &biL[0]);

        // Pass 2: LuminancePyramid
        for (uint32_t l = 0; l < kMaxPyrLevels; ++l) addImg(s.dsLumaPyr, l, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imLumaW[l]);
        addBuf(s.dsLumaPyr, 7, &biL[0]);
        addBuf(s.dsLumaPyr, 8, &biL[kMaxPyrLevels]);

        // Pass 3: SCD Histogram
        addImg(s.dsScdHist, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imLumaCurrR[0]);
        addImg(s.dsScdHist, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imScdH);
        addBuf(s.dsScdHist, 2, &biL[0]);

        // Pass 4: SCD Divergence
        addImg(s.dsScdDiv, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imScdH);
        addImg(s.dsScdDiv, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imScdP);
        addImg(s.dsScdDiv, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imScdT);
        addImg(s.dsScdDiv, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imScdO);
        addBuf(s.dsScdDiv, 4, &biL[0]);

        // Passes 5, 6, 7 per pyramid level
        for (uint32_t l = 0; l < pyrLevels_; ++l) {
            addImg(s.dsCompute[l], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imLumaCurrR[l]);
            addImg(s.dsCompute[l], 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imLumaPrevR[l]);
            addImg(s.dsCompute[l], 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imOfRawW[l]);
            addImg(s.dsCompute[l], 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imScdO);
            addBuf(s.dsCompute[l], 4, &biL[l]);

            addImg(s.dsFilter[l], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imOfRawR[l]);
            addImg(s.dsFilter[l], 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imOfFiltW[l]);
            addBuf(s.dsFilter[l], 2, &biL[l]);

            if (l > 0) {
                addImg(s.dsScale[l], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imLumaCurrR[l]);
                addImg(s.dsScale[l], 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imLumaPrevR[l]);
                addImg(s.dsScale[l], 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imOfFiltR[l]);
                addImg(s.dsScale[l], 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imOfRawW[l - 1]);
                addImg(s.dsScale[l], 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imScdO);
                addBuf(s.dsScale[l], 5, &biL[l]);
            }
        }

        // Interp pass
        addImg(s.dsInterp, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imPrevSamp);
        addImg(s.dsInterp, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imCurrSamp);
        addImg(s.dsInterp, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          &imOfFiltR[0]);
        addImg(s.dsInterp, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &imScdO);
        addImg(s.dsInterp, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &imSynth);

        fn_->updateDescriptorSets(dev_, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
    }

    bool createAllPipelines() {
        auto mk = [&](const uint32_t* spv, size_t bytes, const std::vector<VkDescriptorType>& types,
                      uint32_t pcSize, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
            std::vector<VkDescriptorSetLayoutBinding> b(types.size());
            for (uint32_t i = 0; i < types.size(); ++i)
                b[i] = {i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0,
                                                static_cast<uint32_t>(b.size()), b.data()};
            if (fn_->createDescriptorSetLayout(dev_, &dci, nullptr, &dsl) != VK_SUCCESS) return false;

            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, spv};
            VkShaderModule mod = VK_NULL_HANDLE;
            if (fn_->createShaderModule(dev_, &smci, nullptr, &mod) != VK_SUCCESS) return false;

            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                            1, &dsl, pcSize ? 1u : 0u, pcSize ? &pcr : nullptr};
            bool ok = (fn_->createPipelineLayout(dev_, &plci, nullptr, &pl) == VK_SUCCESS);
            if (ok) {
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
                cpci.layout = pl;
                ok = (fn_->createComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS);
            }
            fn_->destroyShaderModule(dev_, mod, nullptr);
            return ok;
        };

        using DT = VkDescriptorType;
        const DT SI = DT::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        const DT ST = DT::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        const DT UB = DT::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        const DT CS = DT::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

        return mk(ffx_of_prepare_luma_spv, sizeof(ffx_of_prepare_luma_spv), {SI, ST, UB}, 0, dslPrep_, plPrep_, pipePrep_) &&
               mk(ffx_of_luma_pyramid_spv, sizeof(ffx_of_luma_pyramid_spv), {ST, ST, ST, ST, ST, ST, ST, UB, UB}, 0, dslLumaPyr_, plLumaPyr_, pipeLumaPyr_) &&
               mk(ffx_of_scd_hist_spv,     sizeof(ffx_of_scd_hist_spv),     {SI, ST, UB}, 0, dslScdHist_, plScdHist_, pipeScdHist_) &&
               mk(ffx_of_scd_div_spv,      sizeof(ffx_of_scd_div_spv),      {ST, ST, ST, ST, UB}, 0, dslScdDiv_, plScdDiv_, pipeScdDiv_) &&
               mk(ffx_of_compute_v5_spv,   sizeof(ffx_of_compute_v5_spv),   {SI, SI, ST, ST, UB}, 0, dslCompute_, plCompute_, pipeCompute_) &&
               mk(ffx_of_filter_v5_spv,    sizeof(ffx_of_filter_v5_spv),    {SI, ST, UB}, 0, dslFilter_, plFilter_, pipeFilter_) &&
               mk(ffx_of_scale_v5_spv,     sizeof(ffx_of_scale_v5_spv),     {SI, SI, SI, ST, ST, UB}, 0, dslScale_, plScale_, pipeScale_) &&
               mk(fsr3_interp_spv,         sizeof(fsr3_interp_spv),         {CS, CS, SI, ST, ST}, sizeof(InterpPC), dslInterp_, plInterp_, pipeInterp_);
    }

    bool allocDs(VkDescriptorSetLayout dsl, VkDescriptorSet& out) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descPool_, 1, &dsl};
        return fn_->allocateDescriptorSets(dev_, &ai, &out) == VK_SUCCESS;
    }

    uint32_t findMemType(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (memProps_.memoryTypes[i].propertyFlags & req) == req) return i;
        return 0;
    }

    bool createImg(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, GpuImg& out) {
        out.w = w; out.h = h;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt; ici.extent = {w, h, 1};
        ici.mipLevels = 1; ici.arrayLayers = 1; ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (fn_->createImage(dev_, &ici, nullptr, &out.img) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        fn_->getImageMemoryRequirements(dev_, out.img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = findMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (fn_->allocateMemory(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        if (fn_->bindImageMemory(dev_, out.img, out.mem, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = out.img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return fn_->createImageView(dev_, &ivci, nullptr, &out.view) == VK_SUCCESS;
    }

    void destroyImg(GpuImg& g) {
        if (g.view) fn_->destroyImageView(dev_, g.view, nullptr);
        if (g.img) fn_->destroyImage(dev_, g.img, nullptr);
        if (g.mem) fn_->freeMemory(dev_, g.mem, nullptr);
        g = {};
    }

    VkDevice dev_ = VK_NULL_HANDLE;
    const DevFns* fn_ = nullptr;
    VkPhysicalDeviceMemoryProperties memProps_{};
    uint32_t w_ = 0, h_ = 0, pyrLevels_ = 7, frameIndex_ = 0;
    uint32_t ofW_[kMaxPyrLevels]{}, ofH_[kMaxPyrLevels]{};
    bool ready_ = false, hasHistory_ = false, ofInited_ = false;
    uint32_t slotCursor_ = 0, lastHistIdx_ = 0;

    VkSampler sampler_ = VK_NULL_HANDLE;
    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    VkBuffer uboBuf_ = VK_NULL_HANDLE;
    VkDeviceMemory uboMem_ = VK_NULL_HANDLE;
    uint8_t* uboPtr_ = nullptr;

    VkDescriptorSetLayout dslPrep_{}, dslLumaPyr_{}, dslScdHist_{}, dslScdDiv_{}, dslCompute_{}, dslFilter_{}, dslScale_{}, dslInterp_{};
    VkPipelineLayout plPrep_{}, plLumaPyr_{}, plScdHist_{}, plScdDiv_{}, plCompute_{}, plFilter_{}, plScale_{}, plInterp_{};
    VkPipeline pipePrep_{}, pipeLumaPyr_{}, pipeScdHist_{}, pipeScdDiv_{}, pipeCompute_{}, pipeFilter_{}, pipeScale_{}, pipeInterp_{};

    GpuImg hist_[kSlots]{};
    GpuImg luma_[2][kMaxPyrLevels]{};
    GpuImg ofRaw_[kMaxPyrLevels]{};
    GpuImg ofFilt_[kMaxPyrLevels]{};
    GpuImg scdHist_{}, scdPrevHist_{}, scdTemp_{}, scdOutput_{};
    FrameSlot slots_[kSlots]{};
};

} // namespace fgmtk_fsr3
