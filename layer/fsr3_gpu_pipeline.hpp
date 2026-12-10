#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "fsr3_flow.spv.h"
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
    bool           inited = false;
};

struct FlowPC {
    uint32_t flowW, flowH, imgW, imgH;
    float    zeroBias;
    uint32_t flags;
};

struct InterpPC {
    uint32_t outW, outH;
    float    sharpness;
    uint32_t flags;
};

struct FrameSlot {
    VkCommandBuffer cmd         = VK_NULL_HANDLE;
    VkFence         fence       = VK_NULL_HANDLE;
    VkSemaphore     semSynthAcq = VK_NULL_HANDLE;
    VkSemaphore     semSynthOut = VK_NULL_HANDLE;
    VkSemaphore     semRealOut  = VK_NULL_HANDLE;
    VkDescriptorSet dsFlow      = VK_NULL_HANDLE;
    VkDescriptorSet dsInterp    = VK_NULL_HANDLE;
    GpuImg          flowImg;
    GpuImg          synthImg;
};

class Fsr3GpuPipeline {
public:
    static constexpr uint32_t kSlots = 4;

    bool init(VkDevice dev, const DevFns& fn, const VkPhysicalDeviceMemoryProperties& memProps,
              uint32_t queueFamily, uint32_t width, uint32_t height) {
        dev_ = dev;
        fn_ = &fn;
        memProps_ = memProps;
        w_ = width;
        h_ = height;
        flowW_ = std::max(64u, std::min(320u, (width + 5u) / 6u));
        flowH_ = std::max(36u, std::min(180u, (height + 5u) / 6u));

        // Linear clamp sampler
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (fn_->createSampler(dev_, &sci, nullptr, &sampler_) != VK_SUCCESS) return false;

        // Command pool
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queueFamily;
        if (fn_->createCommandPool(dev_, &cpci, nullptr, &cmdPool_) != VK_SUCCESS) return false;

        // Descriptor set layouts
        VkDescriptorSetLayoutBinding bFlow[3] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dslF{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, bFlow};
        if (fn_->createDescriptorSetLayout(dev_, &dslF, nullptr, &dslFlow_) != VK_SUCCESS) return false;

        VkDescriptorSetLayoutBinding bInt[4] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dslI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, bInt};
        if (fn_->createDescriptorSetLayout(dev_, &dslI, nullptr, &dslInterp_) != VK_SUCCESS) return false;

        // Pipeline layouts + compute pipelines
        if (!createComputePipe(fsr3_flow_spv, sizeof(fsr3_flow_spv), dslFlow_, sizeof(FlowPC), plFlow_, pipeFlow_))
            return false;
        if (!createComputePipe(fsr3_interp_spv, sizeof(fsr3_interp_spv), dslInterp_, sizeof(InterpPC), plInterp_, pipeInterp_))
            return false;

        // Descriptor pool
        VkDescriptorPoolSize poolSizes[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlots * 6},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          kSlots * 3},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = kSlots * 2;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = poolSizes;
        if (fn_->createDescriptorPool(dev_, &dpci, nullptr, &descPool_) != VK_SUCCESS) return false;

        // History images (UNORM so SRGB swapchains blit cleanly into linear/unorm sampling)
        for (uint32_t i = 0; i < kSlots; ++i) {
            if (!createImg(w_, h_, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, hist_[i]))
                return false;
        }

        // Per-slot resources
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
            if (fn_->createSemaphore(dev_, &smci, nullptr, &s.semSynthOut) != VK_SUCCESS) return false;
            if (fn_->createSemaphore(dev_, &smci, nullptr, &s.semRealOut) != VK_SUCCESS) return false;

            if (!createImg(flowW_, flowH_, VK_FORMAT_R16G16B16A16_SFLOAT,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, s.flowImg))
                return false;
            if (!createImg(w_, h_, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, s.synthImg))
                return false;

            VkDescriptorSetAllocateInfo dsaiF{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descPool_, 1, &dslFlow_};
            VkDescriptorSetAllocateInfo dsaiI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descPool_, 1, &dslInterp_};
            if (fn_->allocateDescriptorSets(dev_, &dsaiF, &s.dsFlow) != VK_SUCCESS) return false;
            if (fn_->allocateDescriptorSets(dev_, &dsaiI, &s.dsInterp) != VK_SUCCESS) return false;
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
            if (s.semSynthOut) fn_->destroySemaphore(dev_, s.semSynthOut, nullptr);
            if (s.semRealOut) fn_->destroySemaphore(dev_, s.semRealOut, nullptr);
            destroyImg(s.flowImg);
            destroyImg(s.synthImg);
            destroyImg(hist_[i]);
        }
        if (descPool_) fn_->destroyDescriptorPool(dev_, descPool_, nullptr);
        if (pipeFlow_) fn_->destroyPipeline(dev_, pipeFlow_, nullptr);
        if (pipeInterp_) fn_->destroyPipeline(dev_, pipeInterp_, nullptr);
        if (plFlow_) fn_->destroyPipelineLayout(dev_, plFlow_, nullptr);
        if (plInterp_) fn_->destroyPipelineLayout(dev_, plInterp_, nullptr);
        if (dslFlow_) fn_->destroyDescriptorSetLayout(dev_, dslFlow_, nullptr);
        if (dslInterp_) fn_->destroyDescriptorSetLayout(dev_, dslInterp_, nullptr);
        if (cmdPool_) fn_->destroyCommandPool(dev_, cmdPool_, nullptr);
        if (sampler_) fn_->destroySampler(dev_, sampler_, nullptr);
        ready_ = false;
    }

    bool ready() const { return ready_; }
    uint32_t width() const { return w_; }
    uint32_t height() const { return h_; }

    FrameSlot& acquireSlot(uint32_t& outSlotIdx) {
        outSlotIdx = slotCursor_;
        slotCursor_ = (slotCursor_ + 1) % kSlots;
        auto& s = slots_[outSlotIdx];
        fn_->waitForFences(dev_, 1, &s.fence, VK_TRUE, UINT64_MAX);
        fn_->resetFences(dev_, 1, &s.fence);
        fn_->resetCommandBuffer(s.cmd, 0);
        return s;
    }

    // Records: copy realImg -> histCurr, optionally compute FSR3 T0.5 -> synthImg -> synthSwapImg
    void recordFrame(FrameSlot& s, uint32_t slotIdx, VkImage realSwapImg,
                     VkImage synthSwapImg, bool doSynth, float sharpness, uint32_t interpFlags) {
        GpuImg& currH = hist_[slotIdx];
        GpuImg& prevH = hist_[lastHistIdx_];

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        fn_->beginCommandBuffer(s.cmd, &bi);

        // 1) Blit realSwapImg -> currH
        VkImageMemoryBarrier b1[2]{};
        b1[0] = imgBarrier(realSwapImg, VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        b1[1] = imgBarrier(currH.img, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           currH.inited ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, nullptr, 0, nullptr, 2, b1);

        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {static_cast<int32_t>(w_), static_cast<int32_t>(h_), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {static_cast<int32_t>(w_), static_cast<int32_t>(h_), 1};
        fn_->cmdBlitImage(s.cmd, realSwapImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          currH.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);

        VkImageMemoryBarrier b2[2]{};
        b2[0] = imgBarrier(realSwapImg, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        b2[1] = imgBarrier(currH.img, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                0, 0, nullptr, 0, nullptr, 2, b2);
        currH.inited = true;

        // 2) FSR 3 GPU Optical Flow + Bidirectional Interpolation
        if (doSynth && hasHistory_ && synthSwapImg != VK_NULL_HANDLE) {
            VkDescriptorImageInfo imPrev{sampler_, prevH.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo imCurr{sampler_, currH.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo imFlowW{VK_NULL_HANDLE, s.flowImg.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo imFlowR{sampler_, s.flowImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo imSynthW{VK_NULL_HANDLE, s.synthImg.view, VK_IMAGE_LAYOUT_GENERAL};

            VkWriteDescriptorSet ws[7] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.dsFlow,   0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imPrev, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.dsFlow,   1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imCurr, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.dsFlow,   2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &imFlowW, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.dsInterp, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imPrev, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.dsInterp, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imCurr, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.dsInterp, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imFlowR, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s.dsInterp, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &imSynthW, nullptr, nullptr},
            };
            fn_->updateDescriptorSets(dev_, 7, ws, 0, nullptr);

            VkImageMemoryBarrier bPrep[2] = {
                imgBarrier(s.flowImg.img, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                imgBarrier(s.synthImg.img, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
            };
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    0, 0, nullptr, 0, nullptr, 2, bPrep);

            FlowPC fpc{flowW_, flowH_, w_, h_, 0.008f, 0u};
            fn_->cmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeFlow_);
            fn_->cmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plFlow_, 0, 1, &s.dsFlow, 0, nullptr);
            fn_->cmdPushConstants(s.cmd, plFlow_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            fn_->cmdDispatch(s.cmd, (flowW_ + 7u) / 8u, (flowH_ + 7u) / 8u, 1u);

            VkImageMemoryBarrier bFlow = imgBarrier(s.flowImg.img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    0, 0, nullptr, 0, nullptr, 1, &bFlow);

            InterpPC ipc{w_, h_, sharpness, interpFlags};
            fn_->cmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInterp_);
            fn_->cmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plInterp_, 0, 1, &s.dsInterp, 0, nullptr);
            fn_->cmdPushConstants(s.cmd, plInterp_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
            fn_->cmdDispatch(s.cmd, (w_ + 7u) / 8u, (h_ + 7u) / 8u, 1u);

            // Blit synthImg -> synthSwapImg (handles any swapchain format including SRGB)
            VkImageMemoryBarrier bOut1[2] = {
                imgBarrier(s.synthImg.img, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                imgBarrier(synthSwapImg, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    0, 0, nullptr, 0, nullptr, 2, bOut1);

            fn_->cmdBlitImage(s.cmd, s.synthImg.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              synthSwapImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);

            VkImageMemoryBarrier bOut2 = imgBarrier(synthSwapImg, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
            fn_->cmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                    0, 0, nullptr, 0, nullptr, 1, &bOut2);
        }

        fn_->endCommandBuffer(s.cmd);
        lastHistIdx_ = slotIdx;
        hasHistory_ = true;
    }

private:
    static VkImageMemoryBarrier imgBarrier(VkImage img, VkAccessFlags srcA, VkAccessFlags dstA,
                                           VkImageLayout oldL, VkImageLayout newL) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcA;
        b.dstAccessMask = dstA;
        b.oldLayout = oldL;
        b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return b;
    }

    uint32_t findMemType(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (memProps_.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        return 0;
    }

    bool createImg(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, GpuImg& out) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (fn_->createImage(dev_, &ici, nullptr, &out.img) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        fn_->getImageMemoryRequirements(dev_, out.img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = findMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (fn_->allocateMemory(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        if (fn_->bindImageMemory(dev_, out.img, out.mem, 0) != VK_SUCCESS) return false;

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = out.img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return fn_->createImageView(dev_, &ivci, nullptr, &out.view) == VK_SUCCESS;
    }

    void destroyImg(GpuImg& g) {
        if (g.view) fn_->destroyImageView(dev_, g.view, nullptr);
        if (g.img) fn_->destroyImage(dev_, g.img, nullptr);
        if (g.mem) fn_->freeMemory(dev_, g.mem, nullptr);
        g = {};
    }

    bool createComputePipe(const uint32_t* spv, size_t bytes, VkDescriptorSetLayout dsl,
                           uint32_t pcSize, VkPipelineLayout& pl, VkPipeline& pipe) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, spv};
        VkShaderModule mod = VK_NULL_HANDLE;
        if (fn_->createShaderModule(dev_, &smci, nullptr, &mod) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        bool ok = (fn_->createPipelineLayout(dev_, &plci, nullptr, &pl) == VK_SUCCESS);
        if (ok) {
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
            cpci.layout = pl;
            ok = (fn_->createComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS);
        }
        fn_->destroyShaderModule(dev_, mod, nullptr);
        return ok;
    }

    VkDevice dev_ = VK_NULL_HANDLE;
    const DevFns* fn_ = nullptr;
    VkPhysicalDeviceMemoryProperties memProps_{};
    uint32_t w_ = 0, h_ = 0, flowW_ = 0, flowH_ = 0;
    bool ready_ = false;
    bool hasHistory_ = false;
    uint32_t slotCursor_ = 0;
    uint32_t lastHistIdx_ = 0;

    VkSampler sampler_ = VK_NULL_HANDLE;
    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslFlow_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslInterp_ = VK_NULL_HANDLE;
    VkPipelineLayout plFlow_ = VK_NULL_HANDLE;
    VkPipelineLayout plInterp_ = VK_NULL_HANDLE;
    VkPipeline pipeFlow_ = VK_NULL_HANDLE;
    VkPipeline pipeInterp_ = VK_NULL_HANDLE;
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    GpuImg hist_[kSlots]{};
    FrameSlot slots_[kSlots]{};
};

} // namespace fgmtk_fsr3
