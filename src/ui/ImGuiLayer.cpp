#include "ui/ImGuiLayer.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace ui {

namespace {
void CheckVkResult(VkResult err) {
    if (err != VK_SUCCESS) {
        std::cerr << "[ImGui Vulkan] Error VkResult = " << err << "\n";
    }
}
} // namespace

ImGuiLayer::~ImGuiLayer() {
    Shutdown();
}

void ImGuiLayer::Init(GLFWwindow* window, const rhi::VulkanContext& ctx, const rhi::SwapChain& swapChain) {
    if (m_initialized) {
        return;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForVulkan(window, false);

    m_colorFormat = swapChain.Format();

    VkPipelineRenderingCreateInfoKHR renderingInfo{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR };
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachmentFormats = &m_colorFormat;

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.ApiVersion = VK_API_VERSION_1_3;
    initInfo.Instance = ctx.Instance();
    initInfo.PhysicalDevice = ctx.PhysicalDevice();
    initInfo.Device = ctx.Device();
    initInfo.QueueFamily = ctx.GraphicsQueueFamily();
    initInfo.Queue = ctx.GraphicsQueue();
    initInfo.DescriptorPoolSize = 64;
    initInfo.MinImageCount = swapChain.MinImageCount();
    initInfo.ImageCount = swapChain.ImageCount();
    initInfo.UseDynamicRendering = true;
    initInfo.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo = renderingInfo;
    initInfo.CheckVkResultFn = CheckVkResult;

    if (!ImGui_ImplVulkan_Init(&initInfo)) {
        throw std::runtime_error("Failed to initialize ImGui Vulkan backend.");
    }

    m_initialized = true;
}

void ImGuiLayer::Shutdown() {
    if (!m_initialized) {
        return;
    }
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    m_initialized = false;
}

void ImGuiLayer::BeginFrame() {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void ImGuiLayer::DrawDebugPanel(const FrameStats& stats, Camera& camera, ViewState& viewState, SceneControls& sceneControls) {
    ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(340.0f, 0.0f), ImGuiCond_FirstUseEver);

    if (ImGui::Begin("Nanite Debug Panel")) {
        ImGui::Text("FPS: %.1f (%.2f ms)", stats.fps, stats.frameTimeMs);
        ImGui::Text("Resolution: %u x %u", stats.width, stats.height);
        ImGui::Text("Input Mode: %s [Tab]", stats.uiMode ? "UI (Cursor Free)" : "Camera (Cursor Locked)");

        ImGui::SeparatorText("Camera");
        ImGui::Text("Pos: (%.1f, %.1f, %.1f)", camera.Position.x, camera.Position.y, camera.Position.z);
        ImGui::Text("Dir: (%.2f, %.2f, %.2f)", camera.Front.x, camera.Front.y, camera.Front.z);
        ImGui::SliderFloat("Move Speed", &camera.MovementSpeed, 10.0f, 1500.0f, "%.1f");

        bool frozen = viewState.IsCullingFrozen();
        if (ImGui::Checkbox("Freeze Culling Camera [F]", &frozen)) {
            viewState.SetFreezeCulling(frozen);
        }

        ImGui::SeparatorText("Scene (Phase 1 Controls)");
        static const char* kGridNames[] = { "1 x 1 (1)", "3 x 3 (9)", "5 x 5 (25)", "7 x 7 (49)" };
        static constexpr int kGridDims[] = { 1, 3, 5, 7 };
        int gridIdx = 2;
        for (int i = 0; i < 4; ++i) {
            if (kGridDims[i] == sceneControls.gridDim) { gridIdx = i; break; }
        }
        if (ImGui::Combo("Instance Grid", &gridIdx, kGridNames, IM_ARRAYSIZE(kGridNames))) {
            sceneControls.gridDim = kGridDims[gridIdx];
            sceneControls.dirty = true;
        }

        if (!sceneControls.availableMips.empty()) {
            const int maxIdx = static_cast<int>(sceneControls.availableMips.size()) - 1;
            const std::string mipLabel = "Mip " + std::to_string(sceneControls.availableMips[sceneControls.selectedMipIndex]);
            if (ImGui::SliderInt("Manual Mip", &sceneControls.selectedMipIndex, 0, maxIdx, mipLabel.c_str())) {
                sceneControls.dirty = true;
            }
        }

        ImGui::SeparatorText("Nanite Settings");
        static const char* kViewNames[] = {
            "Lit (Phase 5)", "Clusters", "Triangles", "Instances",
            "HWR vs SWR (Phase 3)", "LOD Level", "Depth / HZB", "Overdraw (Phase 5)"
        };
        int viewIdx = static_cast<int>(viewState.debugViewMode);
        if (ImGui::Combo("Debug View", &viewIdx, kViewNames, IM_ARRAYSIZE(kViewNames))) {
            viewState.debugViewMode = static_cast<DebugViewMode>(viewIdx);
        }
        ImGui::SliderFloat("LOD Error (px)", &viewState.lodErrorThresholdPixels, 0.25f, 8.0f, "%.2f");
        ImGui::SliderFloat("HW Edge Thresh (px)", &viewState.hwRasterEdgePixels, 4.0f, 128.0f, "%.1f");

        ImGui::SeparatorText("GPU Stats");
        ImGui::Text("Visible Instances   : %u", stats.visibleInstances);
        ImGui::Text("Visible Clusters HW : %u", stats.visibleClustersHW);
        ImGui::Text("Visible Clusters SW : %u", stats.visibleClustersSW);
        ImGui::Text("Max Tris Submitted  : %.2f M", static_cast<float>(stats.maxTrianglesSubmitted) / 1e6f);
    }
    ImGui::End();
}

void ImGuiLayer::Render(VkCommandBuffer cmd, VkImageView targetView, VkExtent2D extent) {
    ImGui::Render();

    VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
    colorAtt.imageView = targetView;
    colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo renderInfo{ VK_STRUCTURE_TYPE_RENDERING_INFO };
    renderInfo.renderArea = { { 0, 0 }, extent };
    renderInfo.layerCount = 1;
    renderInfo.colorAttachmentCount = 1;
    renderInfo.pColorAttachments = &colorAtt;

    vkCmdBeginRendering(cmd, &renderInfo);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
    vkCmdEndRendering(cmd);
}

} // namespace ui
