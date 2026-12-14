#pragma once
#include <android/hardware_buffer.h>
#ifndef VK_USE_PLATFORM_ANDROID_KHR
#define VK_USE_PLATFORM_ANDROID_KHR
#endif
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "fgmtk_fsr4_engine.hpp"
#include "fsr412_lite_0000_spv.h"
#include "fsr412_lite_0009_spv.h"
#include "fsr412_lite_0013_spv.h"
#include "fsr412_lite_weights_bin.h"

#ifndef VK_QUEUE_FAMILY_FOREIGN_EXT
#define VK_QUEUE_FAMILY_FOREIGN_EXT (~2U)
#endif
#ifndef VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID 0x00000400
#endif

namespace fgmtk_fsr4 {

constexpr uint32_t kOutW = 1920u;
constexpr uint32_t kOutH = 1080u;
constexpr uint32_t kVkSlots = 3u;

struct Fsr4OptConsts {
    float inv_size[2];
    float scale[2];
    float inv_scale[2];
    float jitter[2];
    float mv_scale[2];
    float tex_size[2];
    float max_render_size[2];
    float motion_vector_jitter_cancellation[2];
    uint32_t width;
    uint32_t height;
    uint32_t reset;
    uint32_t width_lr;
    uint32_t height_lr;
    float pre_exposure;
    float previous_pre_exposure;
    uint32_t rcas_enabled;
    float rcas_sharpness;
    float padding;
};
static_assert(sizeof(Fsr4OptConsts) == 104, "Fsr4OptConsts must be 104 B");

struct Fsr4VkApi {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps{};
    bool hasForeignQueue = false;

    PFN_vkCreateImage createImage = nullptr;
    PFN_vkDestroyImage destroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements getImageMemReq = nullptr;
    PFN_vkBindImageMemory bindImageMemory = nullptr;
    PFN_vkCreateImageView createImageView = nullptr;
    PFN_vkDestroyImageView destroyImageView = nullptr;
    PFN_vkCreateBuffer createBuffer = nullptr;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements getBufferMemReq = nullptr;
    PFN_vkBindBufferMemory bindBufferMemory = nullptr;
    PFN_vkAllocateMemory allocateMemory = nullptr;
    PFN_vkFreeMemory freeMemory = nullptr;
    PFN_vkMapMemory mapMemory = nullptr;
    PFN_vkUnmapMemory unmapMemory = nullptr;
    PFN_vkCreateSampler createSampler = nullptr;
    PFN_vkDestroySampler destroySampler = nullptr;
    PFN_vkCreateShaderModule createShaderModule = nullptr;
    PFN_vkDestroyShaderModule destroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout createDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout createPipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout destroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines createComputePipelines = nullptr;
    PFN_vkDestroyPipeline destroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool createDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool destroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets allocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets updateDescriptorSets = nullptr;
    PFN_vkCmdBindPipeline cmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmdBindDescriptorSets = nullptr;
    PFN_vkCmdDispatch cmdDispatch = nullptr;
    PFN_vkCmdPipelineBarrier cmdPipelineBarrier = nullptr;
    PFN_vkCmdClearColorImage cmdClearColorImage = nullptr;
    PFN_vkCmdBlitImage cmdBlitImage = nullptr;
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID getAhbProps = nullptr;

    int (*ahbAlloc)(const AHardwareBuffer_Desc*, AHardwareBuffer**) = nullptr;
    void (*ahbRelease)(AHardwareBuffer*) = nullptr;
};

class FgFsr4Vulkan {
public:
    bool init(const Fsr4VkApi& api) {
        destroy();
        api_ = api;
        if (!api_.device || !api_.createImage || !api_.createBuffer || !api_.createComputePipelines ||
            !api_.createShaderModule || !api_.createDescriptorSetLayout || !api_.createPipelineLayout ||
            !api_.createDescriptorPool || !api_.allocateDescriptorSets || !api_.updateDescriptorSets ||
            !api_.cmdBindPipeline || !api_.cmdBindDescriptorSets || !api_.cmdDispatch ||
            !api_.cmdPipelineBarrier || !api_.cmdClearColorImage || !api_.cmdBlitImage ||
            !api_.getAhbProps || !api_.ahbAlloc || !api_.ahbRelease || !api_.mapMemory) {
            return false;
        }

        // 1. Immutable linear clamp sampler (binding 320)
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = VK_LOD_CLAMP_NONE;
        if (api_.createSampler(api_.device, &sci, nullptr, &sampler_) != VK_SUCCESS) { destroy(); return false; }

        // 2. Descriptor set layouts & pipeline layouts for Prepass (0000) and Postpass (0009/0013)
        const std::pair<uint32_t, VkDescriptorType> preBinds[] = {
            {320u, VK_DESCRIPTOR_TYPE_SAMPLER},
            {0u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {1u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {2u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {3u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {4u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {17u,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {21u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {131u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {141u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {257u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
        };
        const std::pair<uint32_t, VkDescriptorType> postBinds[] = {
            {320u, VK_DESCRIPTOR_TYPE_SAMPLER},
            {3u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {9u,   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {17u,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
            {129u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {130u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {134u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {141u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {257u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
        };
        if (!makeLayout(preBinds, sizeof(preBinds) / sizeof(preBinds[0]), dslPre_, plPre_) ||
            !makeLayout(postBinds, sizeof(postBinds) / sizeof(postBinds[0]), dslPost_, plPost_)) {
            destroy(); return false;
        }

        // 3. Compile Mali-clean 0000 prepass, 0009 K1, and 0013 K2 pipelines
        if (!makePipe(kFsr412Lite0000Spv, sizeof(kFsr412Lite0000Spv), "fsr4_model_v07_fp8_no_scale_prepass",  plPre_,  pipePre_) ||
            !makePipe(kFsr412Lite0009Spv, sizeof(kFsr412Lite0009Spv), "fsr4_model_v07_fp8_no_scale_postpass", plPost_, pipeK1_) ||
            !makePipe(kFsr412Lite0013Spv, sizeof(kFsr412Lite0013Spv), "fsr4_model_v07_fp8_no_scale_postpass", plPost_, pipeK2_)) {
            destroy(); return false;
        }

        // 4. Internal GPU images
        const VkImageUsageFlags iu = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!makeImg(imgHistory_,   kOutW, kOutH, VK_FORMAT_R16G16B16A16_SFLOAT, iu) ||
            !makeImg(imgReproj_,    kOutW, kOutH, VK_FORMAT_R16G16B16A16_SFLOAT, iu) ||
            !makeImg(imgRecurrent_, kOutW, kOutH, VK_FORMAT_R8G8B8A8_UNORM,      iu) ||
            !makeImg(imgExposure_,  2u,    1u,    VK_FORMAT_R32_SFLOAT,          iu) ||
            !makeImg(imgOut_,       kOutW, kOutH, VK_FORMAT_R16G16B16A16_SFLOAT, iu | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
            !makeImg(imgDummyDep_,  1u,    1u,    VK_FORMAT_R32_SFLOAT,          iu) ||
            !makeImg(imgDummyMv_,   1u,    1u,    VK_FORMAT_R16G16_SFLOAT,       iu)) {
            destroy(); return false;
        }

        // 5. Weights SSBO (27,392 B) and UBO (kVkSlots * 256 B)
        if (!makeHostBuf(weightsBuf_, sizeof(kFsr412LiteWeightsBin), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
            !makeHostBuf(uboBuf_, kVkSlots * 256u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)) {
            destroy(); return false;
        }
        std::memcpy(weightsBuf_.mapped, kFsr412LiteWeightsBin, sizeof(kFsr412LiteWeightsBin));

        // 6. Zero-copy AHB scratch buffers (25,030,656 B each) for MDLA 5.0
        for (uint32_t s = 0; s < kVkSlots; ++s) {
            if (!makeAhbScratch(scratch_[s], kScratchSlotBytes)) {
                destroy(); return false;
            }
        }

        // 7. Descriptor pool & sets
        VkDescriptorPoolSize poolSizes[] = {
            {VK_DESCRIPTOR_TYPE_SAMPLER,        kVkSlots * 2u},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  kVkSlots * 10u},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  kVkSlots * 4u},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kVkSlots * 3u},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kVkSlots * 2u},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = kVkSlots * 2u;
        dpci.poolSizeCount = sizeof(poolSizes) / sizeof(poolSizes[0]);
        dpci.pPoolSizes = poolSizes;
        if (api_.createDescriptorPool(api_.device, &dpci, nullptr, &pool_) != VK_SUCCESS) { destroy(); return false; }

        for (uint32_t s = 0; s < kVkSlots; ++s) {
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorPool = pool_;
            dsai.descriptorSetCount = 1u;
            dsai.pSetLayouts = &dslPre_;
            if (api_.allocateDescriptorSets(api_.device, &dsai, &preSet_[s]) != VK_SUCCESS) { destroy(); return false; }
            dsai.pSetLayouts = &dslPost_;
            if (api_.allocateDescriptorSets(api_.device, &dsai, &postSet_[s]) != VK_SUCCESS) { destroy(); return false; }
        }

        imagesInited_ = false;
        ready_ = true;
        return true;
    }

    AHardwareBuffer* scratchAhb(uint32_t slot) const {
        return (slot < kVkSlots) ? scratch_[slot].ahb : nullptr;
    }
    bool isReady() const { return ready_; }

    void recordPrepass(VkCommandBuffer cmd, uint32_t slot, uint32_t qFam,
                       VkImageView colorView, VkImageView mvView,
                       uint32_t inW, uint32_t inH,
                       float mvScaleX, float mvScaleY, bool doReset) {
        if (!ready_ || slot >= kVkSlots) return;
        if (!imagesInited_) {
            initImages(cmd);
            imagesInited_ = true;
            doReset = true;
        }

        Fsr4OptConsts k{};
        k.inv_size[0] = 1.0f / float(kOutW);
        k.inv_size[1] = 1.0f / float(kOutH);
        k.scale[0] = float(kOutW) / float(inW ? inW : 1u);
        k.scale[1] = float(kOutH) / float(inH ? inH : 1u);
        k.inv_scale[0] = 1.0f / k.scale[0];
        k.inv_scale[1] = 1.0f / k.scale[1];
        k.mv_scale[0] = mvScaleX;
        k.mv_scale[1] = mvScaleY;
        k.tex_size[0] = float(kOutW);
        k.tex_size[1] = float(kOutH);
        k.max_render_size[0] = float(inW);
        k.max_render_size[1] = float(inH);
        k.width = kOutW;
        k.height = kOutH;
        k.reset = doReset ? 1u : 0u;
        k.width_lr = inW;
        k.height_lr = inH;
        k.pre_exposure = 1.0f;
        k.previous_pre_exposure = 1.0f;
        k.rcas_enabled = 0u; // Keep 0 so 0013.spv runs inverse Mu-Law back to RGB
        k.rcas_sharpness = 0.0f;
        std::memcpy(static_cast<uint8_t*>(uboBuf_.mapped) + size_t(slot) * 256u, &k, sizeof(k));

        VkImageView effMv = mvView ? mvView : imgDummyMv_.view;
        VkImageLayout effMvLay = mvView ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;

        VkDescriptorImageInfo ii[7] = {
            {VK_NULL_HANDLE, imgHistory_.view,   VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, effMv,              effMvLay},
            {VK_NULL_HANDLE, imgDummyDep_.view,  VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, colorView,          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {VK_NULL_HANDLE, imgRecurrent_.view, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, imgExposure_.view,  VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, imgReproj_.view,    VK_IMAGE_LAYOUT_GENERAL},
        };
        VkDescriptorBufferInfo bi[3] = {
            {weightsBuf_.buf, 0u, VK_WHOLE_SIZE},
            {scratch_[slot].buf, 0u, VK_WHOLE_SIZE},
            {uboBuf_.buf, VkDeviceSize(slot) * 256u, sizeof(Fsr4OptConsts)},
        };
        const uint32_t imgBindings[7] = {0u, 1u, 2u, 3u, 4u, 17u, 131u};
        VkWriteDescriptorSet ws[10]{};
        for (int i = 0; i < 7; ++i) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = preSet_[slot];
            ws[i].dstBinding = imgBindings[i];
            ws[i].descriptorCount = 1u;
            ws[i].descriptorType = (i == 6) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            ws[i].pImageInfo = &ii[i];
        }
        const uint32_t bufBindings[3] = {21u, 141u, 257u};
        for (int i = 0; i < 3; ++i) {
            ws[7 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[7 + i].dstSet = preSet_[slot];
            ws[7 + i].dstBinding = bufBindings[i];
            ws[7 + i].descriptorCount = 1u;
            ws[7 + i].descriptorType = (i == 2) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[7 + i].pBufferInfo = &bi[i];
        }
        api_.updateDescriptorSets(api_.device, 10u, ws, 0u, nullptr);

        if (api_.hasForeignQueue && scratch_[slot].foreignOwned) {
            bufBarrier(cmd, scratch_[slot].buf, 0, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_QUEUE_FAMILY_FOREIGN_EXT, qFam);
            scratch_[slot].foreignOwned = false;
        }

        api_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipePre_);
        api_.cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plPre_, 0u, 1u, &preSet_[slot], 0u, nullptr);
        api_.cmdDispatch(cmd, 120u, 68u, 1u);

        if (api_.hasForeignQueue) {
            bufBarrier(cmd, scratch_[slot].buf, VK_ACCESS_SHADER_WRITE_BIT, 0,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                       qFam, VK_QUEUE_FAMILY_FOREIGN_EXT);
            scratch_[slot].foreignOwned = true;
        } else {
            bufBarrier(cmd, scratch_[slot].buf, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
        }
    }

    void recordPostpassAndBlit(VkCommandBuffer cmd, uint32_t slot, uint32_t qFam,
                               VkImageView colorView,
                               VkImage dstImg, VkExtent2D dstExtent,
                               VkImageLayout dstOldLayout, VkImageLayout dstNewLayout) {
        if (!ready_ || slot >= kVkSlots) return;

        if (api_.hasForeignQueue) {
            bufBarrier(cmd, scratch_[slot].buf, 0, VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_QUEUE_FAMILY_FOREIGN_EXT, qFam);
            scratch_[slot].foreignOwned = false;
        } else {
            bufBarrier(cmd, scratch_[slot].buf, VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
        }

        VkDescriptorImageInfo ii[6] = {
            {VK_NULL_HANDLE, colorView,          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {VK_NULL_HANDLE, imgReproj_.view,    VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, imgExposure_.view,  VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, imgHistory_.view,   VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, imgOut_.view,       VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, imgRecurrent_.view, VK_IMAGE_LAYOUT_GENERAL},
        };
        VkDescriptorBufferInfo bi[2] = {
            {scratch_[slot].buf, 0u, VK_WHOLE_SIZE},
            {uboBuf_.buf, VkDeviceSize(slot) * 256u, sizeof(Fsr4OptConsts)},
        };
        const uint32_t imgBindings[6] = {3u, 9u, 17u, 129u, 130u, 134u};
        VkWriteDescriptorSet ws[8]{};
        for (int i = 0; i < 6; ++i) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = postSet_[slot];
            ws[i].dstBinding = imgBindings[i];
            ws[i].descriptorCount = 1u;
            ws[i].descriptorType = (i < 3) ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            ws[i].pImageInfo = &ii[i];
        }
        ws[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[6].dstSet = postSet_[slot]; ws[6].dstBinding = 141u; ws[6].descriptorCount = 1u;
        ws[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[6].pBufferInfo = &bi[0];
        ws[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[7].dstSet = postSet_[slot]; ws[7].dstBinding = 257u; ws[7].descriptorCount = 1u;
        ws[7].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; ws[7].pBufferInfo = &bi[1];
        api_.updateDescriptorSets(api_.device, 8u, ws, 0u, nullptr);

        // K1 (0009.spv) -> barrier -> K2 (0013.spv)
        api_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeK1_);
        api_.cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plPost_, 0u, 1u, &postSet_[slot], 0u, nullptr);
        api_.cmdDispatch(cmd, 60u, 34u, 1u);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        api_.cmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0u, 1u, &mb, 0u, nullptr, 0u, nullptr);

        api_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeK2_);
        api_.cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plPost_, 0u, 1u, &postSet_[slot], 0u, nullptr);
        api_.cmdDispatch(cmd, 60u, 34u, 1u);

        // Blit 1920x1080 reconstructed output -> swapchain target
        imgBarrier(cmd, imgOut_.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        imgBarrier(cmd, dstImg, dstOldLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   0, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.srcOffsets[1] = {int32_t(kOutW), int32_t(kOutH), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.dstOffsets[1] = {int32_t(dstExtent.width), int32_t(dstExtent.height), 1};
        api_.cmdBlitImage(cmd, imgOut_.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          dstImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &blit, VK_FILTER_LINEAR);

        imgBarrier(cmd, imgOut_.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                   VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        imgBarrier(cmd, dstImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, dstNewLayout,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }

    void destroy() {
        if (api_.device) {
            if (pool_ && api_.destroyDescriptorPool) api_.destroyDescriptorPool(api_.device, pool_, nullptr);
            if (pipePre_ && api_.destroyPipeline) api_.destroyPipeline(api_.device, pipePre_, nullptr);
            if (pipeK1_ && api_.destroyPipeline) api_.destroyPipeline(api_.device, pipeK1_, nullptr);
            if (pipeK2_ && api_.destroyPipeline) api_.destroyPipeline(api_.device, pipeK2_, nullptr);
            if (plPre_ && api_.destroyPipelineLayout) api_.destroyPipelineLayout(api_.device, plPre_, nullptr);
            if (plPost_ && api_.destroyPipelineLayout) api_.destroyPipelineLayout(api_.device, plPost_, nullptr);
            if (dslPre_ && api_.destroyDescriptorSetLayout) api_.destroyDescriptorSetLayout(api_.device, dslPre_, nullptr);
            if (dslPost_ && api_.destroyDescriptorSetLayout) api_.destroyDescriptorSetLayout(api_.device, dslPost_, nullptr);
            if (sampler_ && api_.destroySampler) api_.destroySampler(api_.device, sampler_, nullptr);
            freeImg(imgHistory_); freeImg(imgReproj_); freeImg(imgRecurrent_);
            freeImg(imgExposure_); freeImg(imgOut_); freeImg(imgDummyDep_); freeImg(imgDummyMv_);
            freeBuf(weightsBuf_); freeBuf(uboBuf_);
            for (uint32_t s = 0; s < kVkSlots; ++s) {
                if (scratch_[s].buf && api_.destroyBuffer) api_.destroyBuffer(api_.device, scratch_[s].buf, nullptr);
                if (scratch_[s].mem && api_.freeMemory) api_.freeMemory(api_.device, scratch_[s].mem, nullptr);
                if (scratch_[s].ahb && api_.ahbRelease) api_.ahbRelease(scratch_[s].ahb);
                scratch_[s] = {};
            }
        }
        pool_ = VK_NULL_HANDLE; pipePre_ = pipeK1_ = pipeK2_ = VK_NULL_HANDLE;
        plPre_ = plPost_ = VK_NULL_HANDLE; dslPre_ = dslPost_ = VK_NULL_HANDLE;
        sampler_ = VK_NULL_HANDLE;
        ready_ = false; imagesInited_ = false;
    }

private:
    struct GpuImg { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; };
    struct HostBuf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void* mapped = nullptr; };
    struct AhbScratch { AHardwareBuffer* ahb = nullptr; VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; bool foreignOwned = false; };

    uint32_t findMem(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < api_.memProps.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((api_.memProps.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        return UINT32_MAX;
    }

    bool makeLayout(const std::pair<uint32_t, VkDescriptorType>* bs, size_t n,
                    VkDescriptorSetLayout& dsl, VkPipelineLayout& pl) {
        std::vector<VkDescriptorSetLayoutBinding> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i].binding = bs[i].first;
            v[i].descriptorType = bs[i].second;
            v[i].descriptorCount = 1u;
            v[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            if (bs[i].second == VK_DESCRIPTOR_TYPE_SAMPLER) v[i].pImmutableSamplers = &sampler_;
        }
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = uint32_t(n); dlci.pBindings = v.data();
        if (api_.createDescriptorSetLayout(api_.device, &dlci, nullptr, &dsl) != VK_SUCCESS) return false;
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1u; plci.pSetLayouts = &dsl;
        return api_.createPipelineLayout(api_.device, &plci, nullptr, &pl) == VK_SUCCESS;
    }

    bool makePipe(const uint32_t* spv, size_t bytes, const char* entry, VkPipelineLayout pl, VkPipeline& out) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = bytes; smci.pCode = spv;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (api_.createShaderModule(api_.device, &smci, nullptr, &mod) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod; cpci.stage.pName = entry; cpci.layout = pl;
        VkResult r = api_.createComputePipelines(api_.device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &out);
        api_.destroyShaderModule(api_.device, mod, nullptr);
        return r == VK_SUCCESS;
    }

    bool makeImg(GpuImg& g, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt; ici.extent = {w, h, 1u};
        ici.mipLevels = 1u; ici.arrayLayers = 1u; ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (api_.createImage(api_.device, &ici, nullptr, &g.img) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{}; api_.getImageMemReq(api_.device, g.img, &mr);
        uint32_t mt = findMem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = findMem(mr.memoryTypeBits, 0);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
        if (api_.allocateMemory(api_.device, &mai, nullptr, &g.mem) != VK_SUCCESS) return false;
        if (api_.bindImageMemory(api_.device, g.img, g.mem, 0u) != VK_SUCCESS) return false;
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = g.img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        return api_.createImageView(api_.device, &ivci, nullptr, &g.view) == VK_SUCCESS;
    }

    bool makeHostBuf(HostBuf& b, VkDeviceSize sz, VkBufferUsageFlags usage) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (api_.createBuffer(api_.device, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{}; api_.getBufferMemReq(api_.device, b.buf, &mr);
        uint32_t mt = findMem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
        if (api_.allocateMemory(api_.device, &mai, nullptr, &b.mem) != VK_SUCCESS) return false;
        if (api_.bindBufferMemory(api_.device, b.buf, b.mem, 0u) != VK_SUCCESS) return false;
        return api_.mapMemory(api_.device, b.mem, 0u, sz, 0u, &b.mapped) == VK_SUCCESS && b.mapped;
    }

    bool makeAhbScratch(AhbScratch& s, uint32_t bytes) {
        AHardwareBuffer_Desc d{};
        d.width = bytes; d.height = 1u; d.layers = 1u;
        d.format = AHARDWAREBUFFER_FORMAT_BLOB;
        d.usage = AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER |
                  AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
        if (api_.ahbAlloc(&d, &s.ahb) != 0 || !s.ahb) return false;

        VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.pNext = &emb; bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (api_.createBuffer(api_.device, &bci, nullptr, &s.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{}; api_.getBufferMemReq(api_.device, s.buf, &mr);
        VkAndroidHardwareBufferPropertiesANDROID ahbp{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
        if (api_.getAhbProps(api_.device, s.ahb, &ahbp) != VK_SUCCESS || ahbp.allocationSize < mr.size) return false;
        uint32_t mt = findMem(ahbp.memoryTypeBits & mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = findMem(ahbp.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = findMem(ahbp.memoryTypeBits, 0);
        if (mt == UINT32_MAX) return false;

        VkImportAndroidHardwareBufferInfoANDROID imp{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID};
        imp.buffer = s.ahb;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &imp; mai.allocationSize = ahbp.allocationSize; mai.memoryTypeIndex = mt;
        if (api_.allocateMemory(api_.device, &mai, nullptr, &s.mem) != VK_SUCCESS) return false;
        return api_.bindBufferMemory(api_.device, s.buf, s.mem, 0u) == VK_SUCCESS;
    }

    void initImages(VkCommandBuffer cmd) {
        VkImage imgs[7] = {imgHistory_.img, imgReproj_.img, imgRecurrent_.img, imgExposure_.img,
                           imgOut_.img, imgDummyDep_.img, imgDummyMv_.img};
        for (VkImage im : imgs) {
            imgBarrier(cmd, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                       0, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        VkClearColorValue zeros{};
        VkClearColorValue ones{{1.0f, 1.0f, 1.0f, 1.0f}};
        api_.cmdClearColorImage(cmd, imgHistory_.img,   VK_IMAGE_LAYOUT_GENERAL, &zeros, 1u, &rng);
        api_.cmdClearColorImage(cmd, imgReproj_.img,    VK_IMAGE_LAYOUT_GENERAL, &zeros, 1u, &rng);
        api_.cmdClearColorImage(cmd, imgRecurrent_.img, VK_IMAGE_LAYOUT_GENERAL, &zeros, 1u, &rng);
        api_.cmdClearColorImage(cmd, imgOut_.img,       VK_IMAGE_LAYOUT_GENERAL, &zeros, 1u, &rng);
        api_.cmdClearColorImage(cmd, imgDummyMv_.img,   VK_IMAGE_LAYOUT_GENERAL, &zeros, 1u, &rng);
        api_.cmdClearColorImage(cmd, imgExposure_.img,  VK_IMAGE_LAYOUT_GENERAL, &ones,  1u, &rng);
        api_.cmdClearColorImage(cmd, imgDummyDep_.img,  VK_IMAGE_LAYOUT_GENERAL, &ones,  1u, &rng);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        api_.cmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
    }

    void imgBarrier(VkCommandBuffer cmd, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                    VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcA; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        api_.cmdPipelineBarrier(cmd, srcS, dstS, 0u, 0u, nullptr, 0u, nullptr, 1u, &b);
    }

    void bufBarrier(VkCommandBuffer cmd, VkBuffer buf, VkAccessFlags srcA, VkAccessFlags dstA,
                    VkPipelineStageFlags srcS, VkPipelineStageFlags dstS, uint32_t srcQ, uint32_t dstQ) {
        VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        b.srcAccessMask = srcA; b.dstAccessMask = dstA;
        b.srcQueueFamilyIndex = srcQ; b.dstQueueFamilyIndex = dstQ;
        b.buffer = buf; b.offset = 0u; b.size = VK_WHOLE_SIZE;
        api_.cmdPipelineBarrier(cmd, srcS, dstS, 0u, 0u, nullptr, 1u, &b, 0u, nullptr);
    }

    void freeImg(GpuImg& g) {
        if (g.view && api_.destroyImageView) api_.destroyImageView(api_.device, g.view, nullptr);
        if (g.img && api_.destroyImage) api_.destroyImage(api_.device, g.img, nullptr);
        if (g.mem && api_.freeMemory) api_.freeMemory(api_.device, g.mem, nullptr);
        g = {};
    }
    void freeBuf(HostBuf& b) {
        if (b.mapped && b.mem && api_.unmapMemory) api_.unmapMemory(api_.device, b.mem);
        if (b.buf && api_.destroyBuffer) api_.destroyBuffer(api_.device, b.buf, nullptr);
        if (b.mem && api_.freeMemory) api_.freeMemory(api_.device, b.mem, nullptr);
        b = {};
    }

    Fsr4VkApi api_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslPre_ = VK_NULL_HANDLE, dslPost_ = VK_NULL_HANDLE;
    VkPipelineLayout plPre_ = VK_NULL_HANDLE, plPost_ = VK_NULL_HANDLE;
    VkPipeline pipePre_ = VK_NULL_HANDLE, pipeK1_ = VK_NULL_HANDLE, pipeK2_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet preSet_[kVkSlots]{}, postSet_[kVkSlots]{};
    GpuImg imgHistory_{}, imgReproj_{}, imgRecurrent_{}, imgExposure_{}, imgOut_{}, imgDummyDep_{}, imgDummyMv_{};
    HostBuf weightsBuf_{}, uboBuf_{};
    AhbScratch scratch_[kVkSlots]{};
    bool ready_ = false;
    bool imagesInited_ = false;
};

} // namespace fgmtk_fsr4
