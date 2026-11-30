#include "rhi/GpuBuffer.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace rhi {

GpuBuffer::~GpuBuffer() {
    Destroy();
}

GpuBuffer::GpuBuffer(GpuBuffer&& other) noexcept
    : m_ctx(std::exchange(other.m_ctx, nullptr)),
      m_buffer(std::exchange(other.m_buffer, VK_NULL_HANDLE)),
      m_memory(std::exchange(other.m_memory, VK_NULL_HANDLE)),
      m_size(std::exchange(other.m_size, 0)),
      m_mapped(std::exchange(other.m_mapped, nullptr)) {}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_ctx = std::exchange(other.m_ctx, nullptr);
        m_buffer = std::exchange(other.m_buffer, VK_NULL_HANDLE);
        m_memory = std::exchange(other.m_memory, VK_NULL_HANDLE);
        m_size = std::exchange(other.m_size, 0);
        m_mapped = std::exchange(other.m_mapped, nullptr);
    }
    return *this;
}

void GpuBuffer::AllocateInternal(
    const VulkanContext& ctx,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags memProps,
    const char* debugName) {
    Destroy();
    m_ctx = &ctx;
    m_size = size;

    VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(ctx.Device(), &info, nullptr, &m_buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create VkBuffer.");
    }

    VkMemoryRequirements memReq{};
    vkGetBufferMemoryRequirements(ctx.Device(), m_buffer, &memReq);

    VkMemoryAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = ctx.FindMemoryType(memReq.memoryTypeBits, memProps);

    if (vkAllocateMemory(ctx.Device(), &allocInfo, nullptr, &m_memory) != VK_SUCCESS) {
        vkDestroyBuffer(ctx.Device(), m_buffer, nullptr);
        m_buffer = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to allocate VkBuffer memory.");
    }

    vkBindBufferMemory(ctx.Device(), m_buffer, m_memory, 0);
    if (debugName) {
        ctx.SetObjectName(VK_OBJECT_TYPE_BUFFER, reinterpret_cast<uint64_t>(m_buffer), debugName);
    }
}

void GpuBuffer::InitDeviceLocal(
    const VulkanContext& ctx,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    const void* initialData,
    const char* debugName) {
    if (initialData) {
        usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }
    AllocateInternal(ctx, size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, debugName);

    if (initialData) {
        GpuBuffer staging;
        staging.InitHostVisible(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, "StagingUpload");
        staging.Update(initialData, size);

        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            VkBufferCopy copy{};
            copy.size = size;
            vkCmdCopyBuffer(cmd, staging.Handle(), m_buffer, 1, &copy);
        });
    }
}

void GpuBuffer::InitHostVisible(
    const VulkanContext& ctx,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    const char* debugName) {
    AllocateInternal(
        ctx,
        size,
        usage,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        debugName);
    if (vkMapMemory(ctx.Device(), m_memory, 0, size, 0, &m_mapped) != VK_SUCCESS) {
        throw std::runtime_error("Failed to map host-visible buffer.");
    }
}

void GpuBuffer::Update(const void* data, VkDeviceSize size, VkDeviceSize offset) const {
    if (!m_mapped || !data || offset + size > m_size) {
        throw std::runtime_error("Invalid GpuBuffer::Update call.");
    }
    std::memcpy(static_cast<uint8_t*>(m_mapped) + offset, data, static_cast<size_t>(size));
}

void GpuBuffer::Destroy() {
    if (!m_ctx) {
        return;
    }
    VkDevice device = m_ctx->Device();
    if (m_mapped) {
        vkUnmapMemory(device, m_memory);
        m_mapped = nullptr;
    }
    if (m_buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device, m_buffer, nullptr);
        m_buffer = VK_NULL_HANDLE;
    }
    if (m_memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, m_memory, nullptr);
        m_memory = VK_NULL_HANDLE;
    }
    m_size = 0;
    m_ctx = nullptr;
}

} // namespace rhi
