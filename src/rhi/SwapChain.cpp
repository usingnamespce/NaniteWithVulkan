#include "rhi/SwapChain.h"

#include <algorithm>
#include <stdexcept>

namespace rhi {

SwapChain::~SwapChain() {
    Shutdown();
}

void SwapChain::Init(const VulkanContext& ctx, uint32_t width, uint32_t height) {
    m_ctx = &ctx;
    CreateSwapchainObjects(width, height);
    CreateSyncObjects();
}

void SwapChain::Recreate(uint32_t width, uint32_t height) {
    if (!m_ctx || width == 0 || height == 0) {
        return;
    }
    m_ctx->WaitIdle();
    DestroySwapchainObjects();
    CreateSwapchainObjects(width, height);
}

void SwapChain::Shutdown() {
    if (!m_ctx) {
        return;
    }
    m_ctx->WaitIdle();
    DestroySyncObjects();
    DestroySwapchainObjects();
    m_ctx = nullptr;
}

void SwapChain::CreateSwapchainObjects(uint32_t width, uint32_t height) {
    VkPhysicalDevice phys = m_ctx->PhysicalDevice();
    VkSurfaceKHR surface = m_ctx->Surface();
    VkDevice device = m_ctx->Device();

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps);

    uint32_t formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &formatCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &formatCount, formats.data());

    VkSurfaceFormatKHR chosenFormat = formats[0];
    for (const auto& f : formats) {
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosenFormat = f;
            break;
        }
    }
    m_format = chosenFormat.format;

    uint32_t modeCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &modeCount, nullptr);
    std::vector<VkPresentModeKHR> modes(modeCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &modeCount, modes.data());

    VkPresentModeKHR chosenMode = VK_PRESENT_MODE_FIFO_KHR;
    for (VkPresentModeKHR m : modes) {
        if (m == VK_PRESENT_MODE_MAILBOX_KHR) {
            chosenMode = m;
            break;
        }
    }

    if (caps.currentExtent.width != UINT32_MAX) {
        m_extent = caps.currentExtent;
    } else {
        m_extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        m_extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    m_minImageCount = caps.minImageCount;
    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount) {
        imageCount = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    createInfo.surface = surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = chosenFormat.format;
    createInfo.imageColorSpace = chosenFormat.colorSpace;
    createInfo.imageExtent = m_extent;
    createInfo.imageArrayLayers = 1;
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    createInfo.preTransform = caps.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode = chosenMode;
    createInfo.clipped = VK_TRUE;

    if (vkCreateSwapchainKHR(device, &createInfo, nullptr, &m_swapchain) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create swapchain.");
    }

    uint32_t actualCount = 0;
    vkGetSwapchainImagesKHR(device, m_swapchain, &actualCount, nullptr);
    m_images.resize(actualCount);
    vkGetSwapchainImagesKHR(device, m_swapchain, &actualCount, m_images.data());

    m_imageViews.resize(actualCount);
    m_renderFinishedSemaphores.resize(actualCount);
    VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };

    for (uint32_t i = 0; i < actualCount; ++i) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = m_images[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = m_format;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel = 0;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = 1;

        if (vkCreateImageView(device, &viewInfo, nullptr, &m_imageViews[i]) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create swapchain image view.");
        }
        if (vkCreateSemaphore(device, &semInfo, nullptr, &m_renderFinishedSemaphores[i]) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create renderFinished semaphore.");
        }
    }
}

void SwapChain::DestroySwapchainObjects() {
    VkDevice device = m_ctx->Device();
    for (VkSemaphore sem : m_renderFinishedSemaphores) {
        if (sem != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, sem, nullptr);
        }
    }
    m_renderFinishedSemaphores.clear();

    for (VkImageView view : m_imageViews) {
        if (view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, view, nullptr);
        }
    }
    m_imageViews.clear();
    m_images.clear();

    if (m_swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device, m_swapchain, nullptr);
        m_swapchain = VK_NULL_HANDLE;
    }
}

void SwapChain::CreateSyncObjects() {
    VkDevice device = m_ctx->Device();

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = m_ctx->CommandPool();
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = kMaxFramesInFlight;

    std::array<VkCommandBuffer, kMaxFramesInFlight> cmds{};
    if (vkAllocateCommandBuffers(device, &allocInfo, cmds.data()) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate frame command buffers.");
    }

    VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    VkFenceCreateInfo fenceInfo{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        m_frames[i].commandBuffer = cmds[i];
        if (vkCreateSemaphore(device, &semInfo, nullptr, &m_frames[i].imageAvailable) != VK_SUCCESS ||
            vkCreateFence(device, &fenceInfo, nullptr, &m_frames[i].inFlightFence) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create frame sync objects.");
        }
    }
}

void SwapChain::DestroySyncObjects() {
    VkDevice device = m_ctx->Device();
    for (auto& f : m_frames) {
        if (f.imageAvailable != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, f.imageAvailable, nullptr);
            f.imageAvailable = VK_NULL_HANDLE;
        }
        if (f.inFlightFence != VK_NULL_HANDLE) {
            vkDestroyFence(device, f.inFlightFence, nullptr);
            f.inFlightFence = VK_NULL_HANDLE;
        }
        if (f.commandBuffer != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(device, m_ctx->CommandPool(), 1, &f.commandBuffer);
            f.commandBuffer = VK_NULL_HANDLE;
        }
    }
}

bool SwapChain::AcquireNextImage(uint32_t& outImageIndex) {
    VkDevice device = m_ctx->Device();
    FrameSync& frame = m_frames[m_currentFrame];

    vkWaitForFences(device, 1, &frame.inFlightFence, VK_TRUE, UINT64_MAX);

    VkResult res = vkAcquireNextImageKHR(
        device, m_swapchain, UINT64_MAX, frame.imageAvailable, VK_NULL_HANDLE, &outImageIndex);
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        return false;
    }
    if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
        throw std::runtime_error("Failed to acquire swapchain image.");
    }

    vkResetFences(device, 1, &frame.inFlightFence);
    vkResetCommandBuffer(frame.commandBuffer, 0);
    return true;
}

bool SwapChain::SubmitAndPresent(uint32_t imageIndex) {
    FrameSync& frame = m_frames[m_currentFrame];
    VkSemaphore renderFinished = m_renderFinishedSemaphores[imageIndex];

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submitInfo.waitSemaphoreCount = 1;
    submitInfo.pWaitSemaphores = &frame.imageAvailable;
    submitInfo.pWaitDstStageMask = &waitStage;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &frame.commandBuffer;
    submitInfo.signalSemaphoreCount = 1;
    submitInfo.pSignalSemaphores = &renderFinished;

    if (vkQueueSubmit(m_ctx->GraphicsQueue(), 1, &submitInfo, frame.inFlightFence) != VK_SUCCESS) {
        throw std::runtime_error("Failed to submit frame command buffer.");
    }

    VkPresentInfoKHR presentInfo{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = &renderFinished;
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &m_swapchain;
    presentInfo.pImageIndices = &imageIndex;

    VkResult res = vkQueuePresentKHR(m_ctx->GraphicsQueue(), &presentInfo);
    m_currentFrame = (m_currentFrame + 1) % kMaxFramesInFlight;

    if (res == VK_ERROR_OUT_OF_DATE_KHR || res == VK_SUBOPTIMAL_KHR) {
        return false;
    }
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to present swapchain image.");
    }
    return true;
}

} // namespace rhi
