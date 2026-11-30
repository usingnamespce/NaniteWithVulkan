#pragma once

#include "rhi/VulkanContext.h"
#include <cstdint>
#include <vector>

namespace rhi {

struct GpuImageDesc {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t mipLevels = 1;
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    const char* debugName = nullptr;
};

class GpuImage {
public:
    GpuImage() = default;
    ~GpuImage();

    GpuImage(const GpuImage&) = delete;
    GpuImage& operator=(const GpuImage&) = delete;
    GpuImage(GpuImage&& other) noexcept;
    GpuImage& operator=(GpuImage&& other) noexcept;

    void Init2D(const VulkanContext& ctx, const GpuImageDesc& desc);
    void Destroy();

    static uint32_t CalcMipLevels(uint32_t width, uint32_t height);
    static VkSampler CreateSampler(
        const VulkanContext& ctx,
        VkFilter filter = VK_FILTER_LINEAR,
        VkSamplerAddressMode addressMode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VkSamplerMipmapMode mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST);

    VkImage Handle() const { return m_image; }
    VkImageView View() const { return m_view; }
    VkImageView MipView(uint32_t mip) const { return m_mipViews[mip]; }
    uint32_t Width() const { return m_width; }
    uint32_t Height() const { return m_height; }
    uint32_t MipLevels() const { return m_mipLevels; }
    VkFormat Format() const { return m_format; }
    VkImageAspectFlags Aspect() const { return m_aspect; }
    bool IsValid() const { return m_image != VK_NULL_HANDLE; }

private:
    const VulkanContext* m_ctx = nullptr;
    VkImage m_image = VK_NULL_HANDLE;
    VkDeviceMemory m_memory = VK_NULL_HANDLE;
    VkImageView m_view = VK_NULL_HANDLE;
    std::vector<VkImageView> m_mipViews;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_mipLevels = 1;
    VkFormat m_format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags m_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
};

} // namespace rhi
