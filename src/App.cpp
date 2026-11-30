#include "App.h"

#include "rhi/BarrierHelper.h"
#include "rhi/PipelineHelper.h"

#include "imgui_impl_glfw.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

App::App() {
    m_camera.MovementSpeed = 200.0f;
    InitWindow();
    m_ctx.Init(m_window);

    int fbWidth = 0, fbHeight = 0;
    glfwGetFramebufferSize(m_window, &fbWidth, &fbHeight);
    m_swapChain.Init(m_ctx, static_cast<uint32_t>(fbWidth), static_cast<uint32_t>(fbHeight));
    m_imgui.Init(m_window, m_ctx, m_swapChain);

    InitTestPipeline();
    CreateOutputResources(m_swapChain.Extent().width, m_swapChain.Extent().height);
    SetUIMode(m_uiMode);
}

App::~App() {
    m_ctx.WaitIdle();
    DestroyTestPipeline();
    m_outputImage.Destroy();
    for (auto& ubo : m_viewUbos) {
        ubo.Destroy();
    }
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
    m_window = glfwCreateWindow(kInitialWidth, kInitialHeight, "NaniteWithVulkan (Phase 0)", nullptr, nullptr);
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

void App::InitTestPipeline() {
    VkDevice device = m_ctx.Device();

    for (uint32_t i = 0; i < rhi::SwapChain::kMaxFramesInFlight; ++i) {
        m_viewUbos[i].InitHostVisible(
            m_ctx, sizeof(ViewConstants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "ViewConstantsUBO");
    }

    m_testSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    VkDescriptorPoolSize poolSizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, rhi::SwapChain::kMaxFramesInFlight },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, rhi::SwapChain::kMaxFramesInFlight }
    };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = rhi::SwapChain::kMaxFramesInFlight;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create descriptor pool.");
    }

    std::array<VkDescriptorSetLayout, rhi::SwapChain::kMaxFramesInFlight> layouts;
    layouts.fill(m_testSetLayout);
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descriptorPool;
    allocInfo.descriptorSetCount = rhi::SwapChain::kMaxFramesInFlight;
    allocInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(device, &allocInfo, m_testSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate test descriptor sets.");
    }

    m_testPipelineLayout = rhi::CreatePipelineLayout(device, { m_testSetLayout });
    m_testPipeline = rhi::CreateComputePipeline(device, "shader/spv/clear_test.comp.spv", m_testPipelineLayout);
}

void App::CreateOutputResources(uint32_t width, uint32_t height) {
    rhi::GpuImageDesc desc{};
    desc.width = width;
    desc.height = height;
    desc.mipLevels = 1;
    desc.format = VK_FORMAT_R8G8B8A8_UNORM;
    desc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    desc.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    desc.debugName = "OutputStorageImage";
    m_outputImage.Init2D(m_ctx, desc);
    UpdateOutputDescriptors();
}

void App::UpdateOutputDescriptors() {
    for (uint32_t i = 0; i < rhi::SwapChain::kMaxFramesInFlight; ++i) {
        rhi::DescriptorWriter()
            .WriteBuffer(0, m_viewUbos[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteImage(1, m_outputImage.View(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            .UpdateSet(m_ctx.Device(), m_testSets[i]);
    }
}

void App::DestroyTestPipeline() {
    VkDevice device = m_ctx.Device();
    if (m_testPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, m_testPipeline, nullptr);
        m_testPipeline = VK_NULL_HANDLE;
    }
    if (m_testPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, m_testPipelineLayout, nullptr);
        m_testPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
        m_descriptorPool = VK_NULL_HANDLE;
    }
    if (m_testSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, m_testSetLayout, nullptr);
        m_testSetLayout = VK_NULL_HANDLE;
    }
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
        RenderFrame(deltaTime);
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
    CreateOutputResources(m_swapChain.Extent().width, m_swapChain.Extent().height);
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

    m_viewState.Update(m_camera, extent.width, extent.height, m_frameIndex);
    m_viewUbos[frameSlot].Update(&m_viewState.RenderConstants(), sizeof(ViewConstants));

    // Build ImGui draw list
    m_imgui.BeginFrame();
    ui::FrameStats stats{};
    stats.fps = 1.0f / deltaTime;
    stats.frameTimeMs = deltaTime * 1000.0f;
    stats.width = extent.width;
    stats.height = extent.height;
    stats.uiMode = m_uiMode;
    m_imgui.DrawDebugPanel(stats, m_camera, m_viewState);

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    {
        SCOPED_GPU_EVENT(m_ctx, cmd, "Frame");

        // 1. Compute test pass (dynamic resolution via ViewConstants UBO)
        {
            SCOPED_GPU_EVENT(m_ctx, cmd, "ComputeTest");
            rhi::CmdImageBarrier(
                cmd, m_outputImage.Handle(),
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_testPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_testPipelineLayout, 0, 1, &m_testSets[frameSlot], 0, nullptr);
            const uint32_t groupX = (extent.width + 7u) / 8u;
            const uint32_t groupY = (extent.height + 7u) / 8u;
            vkCmdDispatch(cmd, groupX, groupY, 1);
        }

        // 2. Blit output image to swapchain
        {
            SCOPED_GPU_EVENT(m_ctx, cmd, "BlitToSwapChain");
            rhi::CmdImageBarrier(
                cmd, m_outputImage.Handle(),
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
                m_outputImage.Handle(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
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
