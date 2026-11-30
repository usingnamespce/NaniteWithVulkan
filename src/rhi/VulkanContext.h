#pragma once

#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>
#include <cstdint>
#include <functional>
#include <string>

namespace rhi {

struct VulkanContextConfig {
    std::string appName = "NaniteWithVulkan";
    bool enableValidation =
#ifdef NDEBUG
        false;
#else
        true;
#endif
};

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    void Init(GLFWwindow* window, const VulkanContextConfig& config = {});
    void Shutdown();

    void WaitIdle() const;
    void ImmediateSubmit(const std::function<void(VkCommandBuffer)>& recordFn) const;

    uint32_t FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) const;

    // Debug Utils (RenderDoc / GPU profiler markers & object naming)
    void SetObjectName(VkObjectType type, uint64_t handle, const char* name) const;
    void BeginLabel(VkCommandBuffer cmd, const char* name, float r = 0.2f, float g = 0.6f, float b = 0.9f) const;
    void EndLabel(VkCommandBuffer cmd) const;

    VkInstance Instance() const { return m_instance; }
    VkPhysicalDevice PhysicalDevice() const { return m_physicalDevice; }
    VkDevice Device() const { return m_device; }
    VkSurfaceKHR Surface() const { return m_surface; }
    VkQueue GraphicsQueue() const { return m_graphicsQueue; }
    uint32_t GraphicsQueueFamily() const { return m_graphicsQueueFamily; }
    VkCommandPool CommandPool() const { return m_commandPool; }
    bool ValidationEnabled() const { return m_validationEnabled; }
    bool HasDebugUtils() const { return m_hasDebugUtils; }
    const VkPhysicalDeviceProperties& DeviceProperties() const { return m_deviceProperties; }

private:
    void CreateInstance(const VulkanContextConfig& config);
    void SetupDebugMessenger();
    void CreateSurface(GLFWwindow* window);
    void PickPhysicalDevice();
    void CreateLogicalDevice();
    void CreateCommandPool();

    VkInstance m_instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_graphicsQueue = VK_NULL_HANDLE;
    uint32_t m_graphicsQueueFamily = UINT32_MAX;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;

    VkPhysicalDeviceProperties m_deviceProperties{};
    bool m_validationEnabled = false;
    bool m_hasDebugUtils = false;

    PFN_vkSetDebugUtilsObjectNameEXT m_pfnSetObjectName = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT m_pfnCmdBeginLabel = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT m_pfnCmdEndLabel = nullptr;
};

class ScopedGpuEvent {
public:
    ScopedGpuEvent(const VulkanContext& ctx, VkCommandBuffer cmd, const char* name,
                   float r = 0.2f, float g = 0.6f, float b = 0.9f)
        : m_ctx(ctx), m_cmd(cmd) {
        m_ctx.BeginLabel(m_cmd, name, r, g, b);
    }
    ~ScopedGpuEvent() {
        m_ctx.EndLabel(m_cmd);
    }
    ScopedGpuEvent(const ScopedGpuEvent&) = delete;
    ScopedGpuEvent& operator=(const ScopedGpuEvent&) = delete;

private:
    const VulkanContext& m_ctx;
    VkCommandBuffer m_cmd;
};

#define NANITE_GPU_EVENT_CONCAT_IMPL(a, b) a##b
#define NANITE_GPU_EVENT_CONCAT(a, b) NANITE_GPU_EVENT_CONCAT_IMPL(a, b)
#define SCOPED_GPU_EVENT(ctx, cmd, name) \
    ::rhi::ScopedGpuEvent NANITE_GPU_EVENT_CONCAT(_scopedGpuEvent_, __LINE__)(ctx, cmd, name)

} // namespace rhi
