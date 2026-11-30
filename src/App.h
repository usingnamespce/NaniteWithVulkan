#pragma once

#include "Camera.h"
#include "ViewState.h"
#include "rhi/GpuBuffer.h"
#include "rhi/GpuImage.h"
#include "rhi/SwapChain.h"
#include "rhi/VulkanContext.h"
#include "ui/ImGuiLayer.h"

#include <GLFW/glfw3.h>
#include <array>
#include <cstdint>

class App {
public:
    App();
    ~App();

    App(const App&) = delete;
    App& operator=(const App&) = delete;

    void Run(uint32_t maxFrames = 0);

private:
    void InitWindow();
    void InitTestPipeline();
    void CreateOutputResources(uint32_t width, uint32_t height);
    void UpdateOutputDescriptors();
    void DestroyTestPipeline();

    void ProcessInput(float deltaTime);
    void HandleResize();
    void RenderFrame(float deltaTime);
    void SetUIMode(bool enabled);

    static void FramebufferResizeCallback(GLFWwindow* window, int width, int height);
    static void CursorPosCallback(GLFWwindow* window, double xpos, double ypos);
    static void MouseButtonCallback(GLFWwindow* window, int button, int action, int mods);
    static void ScrollCallback(GLFWwindow* window, double xoffset, double yoffset);
    static void KeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods);

    static constexpr uint32_t kInitialWidth = 1280;
    static constexpr uint32_t kInitialHeight = 720;

    GLFWwindow* m_window = nullptr;
    rhi::VulkanContext m_ctx;
    rhi::SwapChain m_swapChain;
    ui::ImGuiLayer m_imgui;

    // Phase 0 end-to-end Compute verification resources
    rhi::GpuImage m_outputImage;
    std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight> m_viewUbos;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_testSetLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_testSets{};
    VkPipelineLayout m_testPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_testPipeline = VK_NULL_HANDLE;

    Camera m_camera{ glm::vec3(-330.0f, 330.0f, -330.0f), glm::vec3(0.0f, 1.0f, 0.0f), 45.0f, -30.0f };
    ViewState m_viewState;

    bool m_framebufferResized = false;
    bool m_uiMode = true; // Start in UI mode so cursor is immediately usable; press Tab to fly
    bool m_firstMouse = true;
    float m_lastMouseX = 0.0f;
    float m_lastMouseY = 0.0f;
    uint32_t m_frameIndex = 0;
};
