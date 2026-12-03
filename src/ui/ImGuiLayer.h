#pragma once

#include "rhi/SwapChain.h"
#include "rhi/VulkanContext.h"
#include "Camera.h"
#include "ViewState.h"

#include <GLFW/glfw3.h>
#include <cstdint>
#include <string>

namespace ui {

struct FrameStats {
    float fps = 0.0f;
    float frameTimeMs = 0.0f;
    uint32_t width = 0;
    uint32_t height = 0;
    bool uiMode = false;

    std::string meshName;
    bool isCcwOutward = false;
    float normalizeScale = 1.0f;
    uint32_t assetNodes = 0;
    uint32_t assetClusters = 0;

    uint32_t totalInstances = 0;
    uint32_t visibleInstances = 0;
    uint32_t visitedNodes = 0;
    uint32_t candidateClusters = 0;
    uint32_t visibleClustersHW = 0;
    uint32_t visibleClustersSW = 0;
    uint32_t frustumCulledNodes = 0;
    uint32_t lodCulledNodes = 0;
    uint32_t mainOccludedInstances = 0;
    uint32_t mainOccludedNodes = 0;
    uint32_t mainOccludedClusters = 0;
    uint32_t postVisibleClustersHW = 0;
    uint32_t postVisibleClustersSW = 0;
    uint32_t hzbMipCount = 1;
};

struct SceneControls {
    int gridDim = 5;
    bool enableFrustumCulling = true;
    bool enableLodCulling = true;
    bool enableHzbOcclusion = true;
    bool forceAllHW = false;
    int hzbPreviewMip = -1;
    bool dirty = false;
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
    void DrawDebugPanel(const FrameStats& stats, Camera& camera, ViewState& viewState, SceneControls& sceneControls);
    void Render(VkCommandBuffer cmd, VkImageView targetView, VkExtent2D extent);

private:
    bool m_initialized = false;
    VkFormat m_colorFormat = VK_FORMAT_UNDEFINED;
};

} // namespace ui
