#pragma once

#include "rhi/SwapChain.h"
#include "rhi/VulkanContext.h"
#include "Camera.h"
#include "ViewState.h"

#include <GLFW/glfw3.h>
#include <cstdint>

namespace ui {

struct FrameStats {
    float fps = 0.0f;
    float frameTimeMs = 0.0f;
    uint32_t width = 0;
    uint32_t height = 0;
    bool uiMode = false;
    // GPU culling counters (populated in Phase 1~5)
    uint32_t visibleInstances = 0;
    uint32_t visibleClustersHW = 0;
    uint32_t visibleClustersSW = 0;
};

class ImGuiLayer {
public:
    ImGuiLayer() = default;
    ~ImGuiLayer();

    ImGuiLayer(const ImGuiLayer&) = delete;
    ImGuiLayer& operator=(const ImGuiLayer&) = delete;

    void Init(GLFWwindow* window, const rhi::VulkanContext& ctx, const rhi::SwapChain& swapChain);
    void Shutdown();

    void BeginFrame();
    void DrawDebugPanel(const FrameStats& stats, Camera& camera, ViewState& viewState);
    void Render(VkCommandBuffer cmd, VkImageView targetView, VkExtent2D extent);

private:
    bool m_initialized = false;
    VkFormat m_colorFormat = VK_FORMAT_UNDEFINED;
};

} // namespace ui
