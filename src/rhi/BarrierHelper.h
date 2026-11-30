#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>

namespace rhi {

void CmdBufferBarrier(
    VkCommandBuffer cmd,
    VkBuffer buffer,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess,
    VkDeviceSize offset = 0,
    VkDeviceSize size = VK_WHOLE_SIZE);

void CmdImageBarrier(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess,
    uint32_t baseMipLevel = 0,
    uint32_t mipLevelCount = VK_REMAINING_MIP_LEVELS,
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT);

// Common GPU-Driven Nanite buffer barrier shortcuts
inline void CmdComputeWriteToComputeReadWrite(VkCommandBuffer cmd, VkBuffer buffer) {
    CmdBufferBarrier(
        cmd, buffer,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

inline void CmdComputeWriteToIndirectRead(VkCommandBuffer cmd, VkBuffer buffer) {
    CmdBufferBarrier(
        cmd, buffer,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

inline void CmdComputeWriteToGraphicsReadWrite(VkCommandBuffer cmd, VkBuffer buffer) {
    CmdBufferBarrier(
        cmd, buffer,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

inline void CmdGraphicsWriteToComputeRead(VkCommandBuffer cmd, VkBuffer buffer) {
    CmdBufferBarrier(
        cmd, buffer,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

} // namespace rhi
