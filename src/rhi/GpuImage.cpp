#include "rhi/GpuImage.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace rhi {

GpuImage::~GpuImage() {
    Destroy();
}

GpuImage::GpuImage(GpuImage&& other) noexcept
    : m_ctx(std::exchange(other.m_ctx, nullptr)),
      m_image(std::exchange(other.m_image, VK_NULL_HANDLE)),
      m_memory(std::exchange(other.m_memory, VK_NULL_HANDLE)),
      m_view(std::exchange(other.m_view, VK_NULL_HANDLE)),
      m_mipViews(std::move(other.m_mipViews)),
      m_width(std::exchange(other.m_width, 0)),
      m_height(std::exchange(other.m_height, 0)),
      m_mipLevels(std::exchange(other.m_mipLevels, 1)),
      m_format(std::exchange(other.m_format, VK_FORMAT_UNDEFINED)),
      m_aspect(std::exchange(other.m_aspect, VK_IMAGE_ASPECT_COLOR_BIT)) {}

GpuImage& GpuImage::operator=(GpuImage&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_ctx = std::exchange(other.m_ctx, nullptr);
        m_image = std::exchange(other.m_image, VK_NULL_HANDLE);
        m_memory = std::exchange(other.m_memory, VK_NULL_HANDLE);
        m_view = std::exchange(other.m_view, VK_NULL_HANDLE);
        m_mipViews = std::move(other.m_mipViews);
        m_width = std::exchange(other.m_width, 0);
        m_height = std::exchange(other.m_height, 0);
        m_mipLevels = std::exchange(other.m_mipLevels, 1);
        m_format = std::exchange(other.m_format, VK_FORMAT_UNDEFINED);
        m_aspect = std::exchange(other.m_aspect, VK_IMAGE_ASPECT_COLOR_BIT);
    }
    return *this;
}

uint32_t GpuImage::CalcMipLevels(uint32_t width, uint32_t height) {
    const uint32_t maxDim = std::max(width, height);
    return maxDim > 0 ? static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(maxDim)))) + 1u : 1u;
}

void GpuImage::Init2D(const VulkanContext& ctx, const GpuImageDesc& desc) {
    Destroy();
    m_ctx = &ctx;
    m_width = std::max(desc.width, 1u);
    m_height = std::max(desc.height, 1u);
    m_mipLevels = std::max(desc.mipLevels, 1u);
    m_format = desc.format;
    m_aspect = desc.aspect;

    VkDevice device = ctx.Device();

    VkImageCreateInfo imageInfo{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent = { m_width, m_height, 1u };
    imageInfo.mipLevels = m_mipLevels;
    imageInfo.arrayLayers = 1;
    imageInfo.format = m_format;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = desc.usage;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateImage(device, &imageInfo, nullptr, &m_image) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create VkImage.");
    }

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(device, m_image, &memReq);

    VkMemoryAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = ctx.FindMemoryType(memReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    if (vkAllocateMemory(device, &allocInfo, nullptr, &m_memory) != VK_SUCCESS) {
        vkDestroyImage(device, m_image, nullptr);
        m_image = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to allocate VkImage memory.");
    }

    vkBindImageMemory(device, m_image, m_memory, 0);

    // Full view (all mips)
    VkImageViewCreateInfo viewInfo{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    viewInfo.image = m_image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = m_format;
    viewInfo.subresourceRange.aspectMask = m_aspect;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = m_mipLevels;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    if (vkCreateImageView(device, &viewInfo, nullptr, &m_view) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create main VkImageView.");
    }

    // Per-mip views (for HZB pyramid reduction & debug previews)
    m_mipViews.resize(m_mipLevels, VK_NULL_HANDLE);
    if (m_mipLevels == 1) {
        m_mipViews[0] = m_view;
    } else {
        for (uint32_t mip = 0; mip < m_mipLevels; ++mip) {
            VkImageViewCreateInfo mipInfo = viewInfo;
            mipInfo.subresourceRange.baseMipLevel = mip;
            mipInfo.subresourceRange.levelCount = 1;
            if (vkCreateImageView(device, &mipInfo, nullptr, &m_mipViews[mip]) != VK_SUCCESS) {
                throw std::runtime_error("Failed to create per-mip VkImageView.");
            }
        }
    }

    if (desc.debugName) {
        ctx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(m_image), desc.debugName);
    }
}

void GpuImage::Destroy() {
    if (!m_ctx) {
        return;
    }
    VkDevice device = m_ctx->Device();
    if (m_mipLevels > 1) {
        for (VkImageView mv : m_mipViews) {
            if (mv != VK_NULL_HANDLE) {
                vkDestroyImageView(device, mv, nullptr);
            }
        }
    }
    m_mipViews.clear();

    if (m_view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, m_view, nullptr);
        m_view = VK_NULL_HANDLE;
    }
    if (m_image != VK_NULL_HANDLE) {
        vkDestroyImage(device, m_image, nullptr);
        m_image = VK_NULL_HANDLE;
    }
    if (m_memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, m_memory, nullptr);
        m_memory = VK_NULL_HANDLE;
    }
    m_width = 0;
    m_height = 0;
    m_mipLevels = 1;
    m_ctx = nullptr;
}

VkSampler GpuImage::CreateSampler(
    const VulkanContext& ctx,
    VkFilter filter,
    VkSamplerAddressMode addressMode,
    VkSamplerMipmapMode mipmapMode) {
    VkSamplerCreateInfo info{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    info.magFilter = filter;
    info.minFilter = filter;
    info.mipmapMode = mipmapMode;
    info.addressModeU = addressMode;
    info.addressModeV = addressMode;
    info.addressModeW = addressMode;
    info.minLod = 0.0f;
    info.maxLod = VK_LOD_CLAMP_NONE;

    VkSampler sampler = VK_NULL_HANDLE;
    if (vkCreateSampler(ctx.Device(), &info, nullptr, &sampler) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create VkSampler.");
    }
    return sampler;
}

} // namespace rhi
