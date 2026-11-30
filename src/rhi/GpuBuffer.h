#pragma once

#include "rhi/VulkanContext.h"
#include <cstdint>

namespace rhi {

class GpuBuffer {
public:
    GpuBuffer() = default;
    ~GpuBuffer();

    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    GpuBuffer(GpuBuffer&& other) noexcept;
    GpuBuffer& operator=(GpuBuffer&& other) noexcept;

    void InitDeviceLocal(
        const VulkanContext& ctx,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        const void* initialData = nullptr,
        const char* debugName = nullptr);

    void InitHostVisible(
        const VulkanContext& ctx,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        const char* debugName = nullptr);

    void Update(const void* data, VkDeviceSize size, VkDeviceSize offset = 0) const;
    void Destroy();

    VkBuffer Handle() const { return m_buffer; }
    VkDeviceSize Size() const { return m_size; }
    void* MappedPtr() const { return m_mapped; }
    bool IsValid() const { return m_buffer != VK_NULL_HANDLE; }

    VkDescriptorBufferInfo DescriptorInfo(VkDeviceSize offset = 0, VkDeviceSize range = VK_WHOLE_SIZE) const {
        return VkDescriptorBufferInfo{ m_buffer, offset, range };
    }

private:
    void AllocateInternal(
        const VulkanContext& ctx,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags memProps,
        const char* debugName);

    const VulkanContext* m_ctx = nullptr;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VkDeviceMemory m_memory = VK_NULL_HANDLE;
    VkDeviceSize m_size = 0;
    void* m_mapped = nullptr;
};

} // namespace rhi
