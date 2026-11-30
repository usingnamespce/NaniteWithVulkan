#pragma once

#include "rhi/VulkanContext.h"
#include <array>
#include <cstdint>
#include <vector>

namespace rhi {

struct FrameSync {
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence inFlightFence = VK_NULL_HANDLE;
};

class SwapChain {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2;

    SwapChain() = default;
    ~SwapChain();

    SwapChain(const SwapChain&) = delete;
    SwapChain& operator=(const SwapChain&) = delete;

    void Init(const VulkanContext& ctx, uint32_t width, uint32_t height);
    void Recreate(uint32_t width, uint32_t height);
    void Shutdown();

    // Returns false when swapchain is out-of-date and needs Recreate().
    bool AcquireNextImage(uint32_t& outImageIndex);
    // Returns false when swapchain is out-of-date or suboptimal and needs Recreate().
    bool SubmitAndPresent(uint32_t imageIndex);

    VkSwapchainKHR Handle() const { return m_swapchain; }
    VkFormat Format() const { return m_format; }
    VkExtent2D Extent() const { return m_extent; }
    uint32_t ImageCount() const { return static_cast<uint32_t>(m_images.size()); }
    uint32_t MinImageCount() const { return m_minImageCount; }
    VkImage Image(uint32_t index) const { return m_images[index]; }
    VkImageView ImageView(uint32_t index) const { return m_imageViews[index]; }

    uint32_t CurrentFrameIndex() const { return m_currentFrame; }
    VkCommandBuffer CurrentCommandBuffer() const { return m_frames[m_currentFrame].commandBuffer; }

private:
    void CreateSwapchainObjects(uint32_t width, uint32_t height);
    void DestroySwapchainObjects();
    void CreateSyncObjects();
    void DestroySyncObjects();

    const VulkanContext* m_ctx = nullptr;
    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;
    VkFormat m_format = VK_FORMAT_UNDEFINED;
    VkExtent2D m_extent{};
    uint32_t m_minImageCount = 2;

    std::vector<VkImage> m_images;
    std::vector<VkImageView> m_imageViews;
    // One renderFinished semaphore per swapchain image avoids validation semaphore-reuse warnings.
    std::vector<VkSemaphore> m_renderFinishedSemaphores;

    std::array<FrameSync, kMaxFramesInFlight> m_frames{};
    uint32_t m_currentFrame = 0;
};

} // namespace rhi
