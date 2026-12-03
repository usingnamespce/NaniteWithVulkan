#include "App.h"

#include "rhi/BarrierHelper.h"

#include "imgui_impl_glfw.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

App::App(const AppOptions& options) {
    m_camera.MovementSpeed = 400.0f;
    InitWindow();
    m_ctx.Init(m_window);

    int fbWidth = 0, fbHeight = 0;
    glfwGetFramebufferSize(m_window, &fbWidth, &fbHeight);
    m_swapChain.Init(m_ctx, static_cast<uint32_t>(fbWidth), static_cast<uint32_t>(fbHeight));
    m_imgui.Init(m_window, m_ctx, m_swapChain);

    for (uint32_t i = 0; i < rhi::SwapChain::kMaxFramesInFlight; ++i) {
        m_renderViewUbos[i].InitHostVisible(
            m_ctx, sizeof(ViewConstants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "RenderViewConstantsUBO");
        m_cullingViewUbos[i].InitHostVisible(
            m_ctx, sizeof(ViewConstants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "CullingViewConstantsUBO");
    }

    m_naniteRenderer.Init(
        m_ctx, m_renderViewUbos, m_cullingViewUbos,
        m_swapChain.Extent().width, m_swapChain.Extent().height,
        options.meshOptions);
    m_sceneControls.gridDim = options.meshOptions.initialGridDim;

    const std::string title = "NaniteWithVulkan - " + m_naniteRenderer.MeshName();
    glfwSetWindowTitle(m_window, title.c_str());

    SetUIMode(m_uiMode);
}

App::~App() {
    m_ctx.WaitIdle();
    m_naniteRenderer.Shutdown();
    for (auto& ubo : m_cullingViewUbos) ubo.Destroy();
    for (auto& ubo : m_renderViewUbos) ubo.Destroy();
    m_imgui.Shutdown();
    m_swapChain.Shutdown();
    m_ctx.Shutdown();

    if (m_window) {
        glfwDestroyWindow(m_window);
        m_window = nullptr;
    }
    glfwTerminate();
}

void App::InitWindow() {
    if (!glfwInit()) {
        throw std::runtime_error("Failed to initialize GLFW.");
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    m_window = glfwCreateWindow(kInitialWidth, kInitialHeight, "NaniteWithVulkan (Phase 4)", nullptr, nullptr);
    if (!m_window) {
        glfwTerminate();
        throw std::runtime_error("Failed to create GLFW window.");
    }

    glfwSetWindowUserPointer(m_window, this);
    glfwSetFramebufferSizeCallback(m_window, FramebufferResizeCallback);
    glfwSetCursorPosCallback(m_window, CursorPosCallback);
    glfwSetMouseButtonCallback(m_window, MouseButtonCallback);
    glfwSetScrollCallback(m_window, ScrollCallback);
    glfwSetKeyCallback(m_window, KeyCallback);
}

void App::Run(uint32_t maxFrames) {
    double lastTime = glfwGetTime();
    while (!glfwWindowShouldClose(m_window)) {
        if (maxFrames > 0 && m_frameIndex >= maxFrames) {
            break;
        }
        glfwPollEvents();

        int width = 0, height = 0;
        glfwGetFramebufferSize(m_window, &width, &height);
        if (width == 0 || height == 0) {
            glfwWaitEvents();
            lastTime = glfwGetTime();
            continue;
        }

        const double now = glfwGetTime();
        const float deltaTime = static_cast<float>(std::max(now - lastTime, 1e-6));
        lastTime = now;

        ProcessInput(deltaTime);

        if (m_sceneControls.dirty) {
            m_naniteRenderer.RebuildScene(m_sceneControls.gridDim);
            m_sceneControls.dirty = false;
        }

        RenderFrame(deltaTime);
    }

    if (maxFrames > 0) {
        const auto& s = m_naniteRenderer.Stats();
        std::cout << "[SmokeStats] VisibleInstances=" << s.visibleInstances << "/" << s.totalInstances
                  << " VisitedNodes=" << s.visitedNodes
                  << " MainOccluded(I=" << s.mainOccludedInstances
                  << ",N=" << s.mainOccludedNodes
                  << ",C=" << s.mainOccludedClusters << ")"
                  << " MainHW/SW=" << s.visibleClustersHW << "/" << s.visibleClustersSW
                  << " PostHW/SW=" << s.postVisibleClustersHW << "/" << s.postVisibleClustersSW << "\n";
    }
}

void App::ProcessInput(float deltaTime) {
    if (glfwGetKey(m_window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
        glfwSetWindowShouldClose(m_window, GLFW_TRUE);
    }
    if (m_uiMode) {
        return;
    }

    const float speedScale = (glfwGetKey(m_window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ? 3.0f : 1.0f;
    const float dt = deltaTime * speedScale;

    if (glfwGetKey(m_window, GLFW_KEY_W) == GLFW_PRESS) m_camera.ProcessKeyboard(Camera_Movement::FORWARD, dt);
    if (glfwGetKey(m_window, GLFW_KEY_S) == GLFW_PRESS) m_camera.ProcessKeyboard(Camera_Movement::BACKWARD, dt);
    if (glfwGetKey(m_window, GLFW_KEY_A) == GLFW_PRESS) m_camera.ProcessKeyboard(Camera_Movement::LEFT, dt);
    if (glfwGetKey(m_window, GLFW_KEY_D) == GLFW_PRESS) m_camera.ProcessKeyboard(Camera_Movement::RIGHT, dt);
    if (glfwGetKey(m_window, GLFW_KEY_E) == GLFW_PRESS) m_camera.ProcessKeyboard(Camera_Movement::UP, dt);
    if (glfwGetKey(m_window, GLFW_KEY_Q) == GLFW_PRESS) m_camera.ProcessKeyboard(Camera_Movement::DOWN, dt);
}

void App::HandleResize() {
    int width = 0, height = 0;
    glfwGetFramebufferSize(m_window, &width, &height);
    if (width == 0 || height == 0) {
        return;
    }
    m_swapChain.Recreate(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    m_naniteRenderer.OnResize(m_swapChain.Extent().width, m_swapChain.Extent().height);
    m_viewState.ResetHistory();
    m_framebufferResized = false;
}

void App::RenderFrame(float deltaTime) {
    if (m_framebufferResized) {
        HandleResize();
    }

    uint32_t imageIndex = 0;
    if (!m_swapChain.AcquireNextImage(imageIndex)) {
        HandleResize();
        return;
    }

    const VkExtent2D extent = m_swapChain.Extent();
    const uint32_t frameSlot = m_swapChain.CurrentFrameIndex();
    VkCommandBuffer cmd = m_swapChain.CurrentCommandBuffer();

    // Fence for this frameSlot has already signaled in AcquireNextImage -> zero-stall readback
    m_naniteRenderer.ReadbackStats(frameSlot);

    m_viewState.Update(m_camera, extent.width, extent.height, m_frameIndex);
    m_renderViewUbos[frameSlot].Update(&m_viewState.RenderConstants(), sizeof(ViewConstants));
    m_cullingViewUbos[frameSlot].Update(&m_viewState.CullingConstants(), sizeof(ViewConstants));

    m_imgui.BeginFrame();
    const auto& rStats = m_naniteRenderer.Stats();
    ui::FrameStats stats{};
    stats.fps = 1.0f / deltaTime;
    stats.frameTimeMs = deltaTime * 1000.0f;
    stats.width = extent.width;
    stats.height = extent.height;
    stats.uiMode = m_uiMode;
    stats.meshName = m_naniteRenderer.MeshName();
    stats.isCcwOutward = m_naniteRenderer.IsCcwOutward();
    stats.normalizeScale = m_naniteRenderer.NormalizeScale();
    stats.assetNodes = m_naniteRenderer.AssetNodeCount();
    stats.assetClusters = m_naniteRenderer.AssetClusterCount();
    stats.totalInstances = rStats.totalInstances;
    stats.visibleInstances = rStats.visibleInstances;
    stats.visitedNodes = rStats.visitedNodes;
    stats.candidateClusters = rStats.candidateClusters;
    stats.visibleClustersHW = rStats.visibleClustersHW;
    stats.visibleClustersSW = rStats.visibleClustersSW;
    stats.frustumCulledNodes = rStats.frustumCulledNodes;
    stats.lodCulledNodes = rStats.lodCulledNodes;
    stats.mainOccludedInstances = rStats.mainOccludedInstances;
    stats.mainOccludedNodes = rStats.mainOccludedNodes;
    stats.mainOccludedClusters = rStats.mainOccludedClusters;
    stats.postVisibleClustersHW = rStats.postVisibleClustersHW;
    stats.postVisibleClustersSW = rStats.postVisibleClustersSW;
    stats.hzbMipCount = m_naniteRenderer.HzbMipCount();
    m_imgui.DrawDebugPanel(stats, m_camera, m_viewState, m_sceneControls);

    nanite::CullingConfig cullConfig{};
    cullConfig.enableFrustumCulling = m_sceneControls.enableFrustumCulling;
    cullConfig.enableLodCulling = m_sceneControls.enableLodCulling;
    cullConfig.enableHzbOcclusion = m_sceneControls.enableHzbOcclusion;
    cullConfig.forceAllHW = m_sceneControls.forceAllHW;
    cullConfig.isCullingFrozen = m_viewState.IsCullingFrozen();
    cullConfig.hzbPreviewMip = m_sceneControls.hzbPreviewMip;

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    {
        SCOPED_GPU_EVENT(m_ctx, cmd, "Frame");

        // 1. Nanite GPU-Driven pipeline (Init -> InstanceCull -> BvhTraversal -> ClusterCull -> HWRasterize -> Resolve)
        m_naniteRenderer.RecordFrame(cmd, frameSlot, extent, cullConfig);

        // 2. Blit Nanite output image to swapchain
        {
            SCOPED_GPU_EVENT(m_ctx, cmd, "BlitToSwapChain");
            rhi::CmdImageBarrier(
                cmd, m_naniteRenderer.OutputImage().Handle(),
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

            rhi::CmdImageBarrier(
                cmd, m_swapChain.Image(imageIndex),
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

            VkImageBlit blit{};
            blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            blit.srcOffsets[1] = { static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1 };
            blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            blit.dstOffsets[1] = { static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1 };

            vkCmdBlitImage(
                cmd,
                m_naniteRenderer.OutputImage().Handle(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                m_swapChain.Image(imageIndex), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, &blit, VK_FILTER_NEAREST);
        }

        // 3. ImGui overlay via Vulkan 1.3 Dynamic Rendering
        {
            SCOPED_GPU_EVENT(m_ctx, cmd, "ImGuiOverlay");
            rhi::CmdImageBarrier(
                cmd, m_swapChain.Image(imageIndex),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

            m_imgui.Render(cmd, m_swapChain.ImageView(imageIndex), extent);

            rhi::CmdImageBarrier(
                cmd, m_swapChain.Image(imageIndex),
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);
        }
    }

    vkEndCommandBuffer(cmd);

    if (!m_swapChain.SubmitAndPresent(imageIndex)) {
        HandleResize();
    }
    ++m_frameIndex;
}

void App::SetUIMode(bool enabled) {
    m_uiMode = enabled;
    glfwSetInputMode(m_window, GLFW_CURSOR, enabled ? GLFW_CURSOR_NORMAL : GLFW_CURSOR_DISABLED);
    if (!enabled) {
        m_firstMouse = true;
    }
}

void App::FramebufferResizeCallback(GLFWwindow* window, int /*width*/, int /*height*/) {
    auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (app) {
        app->m_framebufferResized = true;
    }
}

void App::CursorPosCallback(GLFWwindow* window, double xpos, double ypos) {
    auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (!app) return;
    if (app->m_uiMode) {
        ImGui_ImplGlfw_CursorPosCallback(window, xpos, ypos);
        return;
    }
    if (app->m_firstMouse) {
        app->m_lastMouseX = static_cast<float>(xpos);
        app->m_lastMouseY = static_cast<float>(ypos);
        app->m_firstMouse = false;
    }
    const float xoffset = static_cast<float>(xpos) - app->m_lastMouseX;
    const float yoffset = app->m_lastMouseY - static_cast<float>(ypos);
    app->m_lastMouseX = static_cast<float>(xpos);
    app->m_lastMouseY = static_cast<float>(ypos);
    app->m_camera.ProcessMouseMovement(xoffset, yoffset);
}

void App::MouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
    auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (app && app->m_uiMode) {
        ImGui_ImplGlfw_MouseButtonCallback(window, button, action, mods);
    }
}

void App::ScrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
    auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (!app) return;
    if (app->m_uiMode) {
        ImGui_ImplGlfw_ScrollCallback(window, xoffset, yoffset);
        return;
    }
    app->m_camera.ProcessMouseScroll(static_cast<float>(yoffset));
}

void App::KeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (!app) return;
    if (app->m_uiMode) {
        ImGui_ImplGlfw_KeyCallback(window, key, scancode, action, mods);
    }
    if (action != GLFW_PRESS) return;
    if (key == GLFW_KEY_TAB) {
        app->SetUIMode(!app->m_uiMode);
    } else if (key == GLFW_KEY_F) {
        app->m_viewState.ToggleFreezeCulling();
    }
}
