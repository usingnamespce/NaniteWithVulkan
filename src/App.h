#pragma once

#include "Camera.h"
#include "ViewState.h"
#include "nanite/NaniteRenderer.h"
#include "rhi/GpuBuffer.h"
#include "rhi/SwapChain.h"
#include "rhi/VulkanContext.h"
#include "ui/ImGuiLayer.h"

#include <GLFW/glfw3.h>
#include <array>
#include <cstdint>

struct AppOptions {
    nanite::MeshLoadOptions meshOptions;
    uint32_t maxFrames = 0;
};

class App {
public:
    explicit App(const AppOptions& options = {});
    ~App();

    App(const App&) = delete;
    App& operator=(const App&) = delete;

    void Run(uint32_t maxFrames = 0);

private:
    void InitWindow();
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

    std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight> m_renderViewUbos;
    std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight> m_cullingViewUbos;
    nanite::NaniteRenderer m_naniteRenderer;

    // Overview vantage point looking down at the 5x5 instance grid
    Camera m_camera{ glm::vec3(-950.0f, 620.0f, -950.0f), glm::vec3(0.0f, 1.0f, 0.0f), 45.0f, -26.0f };
    ViewState m_viewState;
    ui::SceneControls m_sceneControls;

    bool m_framebufferResized = false;
    bool m_uiMode = true;
    bool m_firstMouse = true;
    float m_lastMouseX = 0.0f;
    float m_lastMouseY = 0.0f;
    uint32_t m_frameIndex = 0;
};
