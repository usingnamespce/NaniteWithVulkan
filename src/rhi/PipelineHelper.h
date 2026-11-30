#pragma once

#include "rhi/VulkanContext.h"
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace rhi {

VkShaderModule LoadShaderModule(VkDevice device, const std::string& spvPath);

VkPipelineLayout CreatePipelineLayout(
    VkDevice device,
    const std::vector<VkDescriptorSetLayout>& setLayouts,
    uint32_t pushConstantSize = 0,
    VkShaderStageFlags pushConstantStages = VK_SHADER_STAGE_ALL);

VkPipeline CreateComputePipeline(
    VkDevice device,
    const std::string& spvPath,
    VkPipelineLayout layout);

struct GraphicsPipelineDesc {
    std::string vertexSpvPath;
    std::string fragmentSpvPath;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<VkFormat> colorAttachmentFormats; // Empty for attachment-less HWRasterize
    VkFormat depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkCullModeFlags cullMode = VK_CULL_MODE_BACK_BIT;
    VkFrontFace frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool depthTestEnable = false;
    bool depthWriteEnable = false;
    VkCompareOp depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z default
};

VkPipeline CreateGraphicsPipeline(VkDevice device, const GraphicsPipelineDesc& desc);

class DescriptorLayoutBuilder {
public:
    DescriptorLayoutBuilder& AddBinding(
        uint32_t binding,
        VkDescriptorType type,
        VkShaderStageFlags stages = VK_SHADER_STAGE_ALL,
        uint32_t count = 1);

    VkDescriptorSetLayout Build(VkDevice device) const;

private:
    std::vector<VkDescriptorSetLayoutBinding> m_bindings;
};

class DescriptorWriter {
public:
    DescriptorWriter& WriteBuffer(
        uint32_t binding,
        VkBuffer buffer,
        VkDeviceSize size,
        VkDescriptorType type,
        VkDeviceSize offset = 0);

    DescriptorWriter& WriteImage(
        uint32_t binding,
        VkImageView view,
        VkSampler sampler,
        VkImageLayout layout,
        VkDescriptorType type);

    void UpdateSet(VkDevice device, VkDescriptorSet set);

private:
    std::deque<VkDescriptorBufferInfo> m_bufferInfos;
    std::deque<VkDescriptorImageInfo> m_imageInfos;
    std::vector<VkWriteDescriptorSet> m_writes;
};

} // namespace rhi
