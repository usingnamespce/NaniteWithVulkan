#include "nanite/NaniteRenderer.h"

#include "ViewState.h"
#include "rhi/BarrierHelper.h"
#include "rhi/PipelineHelper.h"

#include <glm/gtc/matrix_transform.hpp>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace nanite {

NaniteRenderer::~NaniteRenderer() {
    Shutdown();
}

void NaniteRenderer::Init(
    const rhi::VulkanContext& ctx,
    const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>& viewUbos,
    uint32_t width,
    uint32_t height) {
    m_ctx = &ctx;
    m_viewUbos = &viewUbos;

    m_asset.LoadFromFiles("resource/mitsuba.bvh", "resource/mitsuba.nanitemesh");
    m_asset.UploadToGpu(ctx);

    CreatePipelines();
    CreateResolutionResources(width, height);
    RebuildScene(5, 0);
}

void NaniteRenderer::Shutdown() {
    if (!m_ctx) {
        return;
    }
    VkDevice device = m_ctx->Device();

    auto destroyPipe = [device](VkPipeline& p) {
        if (p != VK_NULL_HANDLE) { vkDestroyPipeline(device, p, nullptr); p = VK_NULL_HANDLE; }
    };
    auto destroyPipeLayout = [device](VkPipelineLayout& l) {
        if (l != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, l, nullptr); l = VK_NULL_HANDLE; }
    };
    auto destroySetLayout = [device](VkDescriptorSetLayout& l) {
        if (l != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(device, l, nullptr); l = VK_NULL_HANDLE; }
    };

    destroyPipe(m_clearPipeline);
    destroyPipeLayout(m_clearPipelineLayout);
    destroyPipe(m_hwRasterPipeline);
    destroyPipeLayout(m_hwRasterPipelineLayout);
    destroyPipe(m_resolvePipeline);
    destroyPipeLayout(m_resolvePipelineLayout);

    if (m_descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
        m_descriptorPool = VK_NULL_HANDLE;
    }

    destroySetLayout(m_clearSetLayout);
    destroySetLayout(m_hwRasterSetLayout);
    destroySetLayout(m_resolveSetLayout);

    m_outputImage.Destroy();
    m_visBuffer64.Destroy();
    m_hwDrawIndirectBuffer.Destroy();
    m_visibleClustersBuffer.Destroy();
    m_instanceBuffer.Destroy();
    m_asset.DestroyGpuResources();

    m_viewUbos = nullptr;
    m_ctx = nullptr;
}

void NaniteRenderer::CreatePipelines() {
    VkDevice device = m_ctx->Device();
    constexpr uint32_t kFrames = rhi::SwapChain::kMaxFramesInFlight;

    // 1. Descriptor set layouts
    m_clearSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    m_hwRasterSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT)
        .AddBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .Build(device);

    m_resolveSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    // 2. Descriptor pool
    VkDescriptorPoolSize poolSizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kFrames * 3u },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kFrames * 8u },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  kFrames * 2u }
    };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = kFrames * 3u;
    poolInfo.poolSizeCount = 3;
    poolInfo.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("NaniteRenderer: failed to create descriptor pool.");
    }

    auto allocSets = [&](VkDescriptorSetLayout layout, std::array<VkDescriptorSet, kFrames>& outSets) {
        std::array<VkDescriptorSetLayout, kFrames> layouts;
        layouts.fill(layout);
        VkDescriptorSetAllocateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        info.descriptorPool = m_descriptorPool;
        info.descriptorSetCount = kFrames;
        info.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(device, &info, outSets.data()) != VK_SUCCESS) {
            throw std::runtime_error("NaniteRenderer: failed to allocate descriptor sets.");
        }
    };
    allocSets(m_clearSetLayout, m_clearSets);
    allocSets(m_hwRasterSetLayout, m_hwRasterSets);
    allocSets(m_resolveSetLayout, m_resolveSets);

    // 3. Pipelines
    m_clearPipelineLayout = rhi::CreatePipelineLayout(device, { m_clearSetLayout });
    m_clearPipeline = rhi::CreateComputePipeline(device, "shader/spv/visbuffer_clear.comp.spv", m_clearPipelineLayout);

    m_hwRasterPipelineLayout = rhi::CreatePipelineLayout(device, { m_hwRasterSetLayout });
    rhi::GraphicsPipelineDesc hwDesc{};
    hwDesc.vertexSpvPath = "shader/spv/hw_rasterize.vert.spv";
    hwDesc.fragmentSpvPath = "shader/spv/hw_rasterize.frag.spv";
    hwDesc.layout = m_hwRasterPipelineLayout;
    hwDesc.colorAttachmentFormats = {}; // Zero-attachment Dynamic Rendering (writes VisBuffer64 SSBO)
    hwDesc.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    hwDesc.cullMode = VK_CULL_MODE_BACK_BIT;
    hwDesc.frontFace = VK_FRONT_FACE_CLOCKWISE; // mitsuba.nanitemesh is UE5-exported (CW outward)
    hwDesc.depthTestEnable = false;
    hwDesc.depthWriteEnable = false;
    m_hwRasterPipeline = rhi::CreateGraphicsPipeline(device, hwDesc);

    m_resolvePipelineLayout = rhi::CreatePipelineLayout(device, { m_resolveSetLayout });
    m_resolvePipeline = rhi::CreateComputePipeline(device, "shader/spv/visbuffer_resolve.comp.spv", m_resolvePipelineLayout);
}

void NaniteRenderer::CreateResolutionResources(uint32_t width, uint32_t height) {
    const VkDeviceSize visSize = static_cast<VkDeviceSize>(width) * height * sizeof(uint64_t);
    m_visBuffer64.InitDeviceLocal(
        *m_ctx,
        visSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        nullptr,
        "VisBuffer64");

    rhi::GpuImageDesc imgDesc{};
    imgDesc.width = width;
    imgDesc.height = height;
    imgDesc.mipLevels = 1;
    imgDesc.format = VK_FORMAT_R8G8B8A8_UNORM;
    imgDesc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    imgDesc.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    imgDesc.debugName = "NaniteOutputImage";
    m_outputImage.Init2D(*m_ctx, imgDesc);
}

void NaniteRenderer::OnResize(uint32_t width, uint32_t height) {
    m_ctx->WaitIdle();
    CreateResolutionResources(width, height);
    UpdateDescriptors();
}

void NaniteRenderer::RebuildScene(int gridDim, uint32_t mipLevel) {
    m_ctx->WaitIdle();

    gridDim = (gridDim < 1) ? 1 : gridDim;
    const auto& mipClusters = m_asset.ClustersForMip(mipLevel);
    if (mipClusters.empty()) {
        throw std::runtime_error("Requested mipLevel has no clusters in NaniteAsset.");
    }

    // 1. Build multi-instance grid (Mitsuba rotated 180 deg around X so it stands upright above Y=0)
    std::vector<InstanceSceneData> instances;
    instances.reserve(static_cast<size_t>(gridDim) * gridDim);

    constexpr float kSpacing = 310.0f;
    const float halfSpan = 0.5f * static_cast<float>(gridDim - 1) * kSpacing;
    const glm::mat4 baseFlip = glm::rotate(glm::mat4(1.0f), glm::radians(180.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    const uint32_t rootNodeIndex = 0u;
    float rootAsFloat = 0.0f;
    std::memcpy(&rootAsFloat, &rootNodeIndex, sizeof(uint32_t));

    for (int gz = 0; gz < gridDim; ++gz) {
        for (int gx = 0; gx < gridDim; ++gx) {
            const float x = static_cast<float>(gx) * kSpacing - halfSpan;
            const float z = static_cast<float>(gz) * kSpacing - halfSpan;
            const float yawDeg = static_cast<float>((gx * 37 + gz * 73) % 360);

            glm::mat4 model(1.0f);
            model = glm::translate(model, glm::vec3(x, 0.0f, z));
            model = glm::rotate(model, glm::radians(yawDeg), glm::vec3(0.0f, 1.0f, 0.0f));
            model = model * baseFlip;

            InstanceSceneData inst{};
            inst.modelMatrix = model;
            inst.invModelMatrix = glm::inverse(model);
            inst.localBoundsCenterRadius = glm::vec4(m_asset.LocalBoundsCenter(), m_asset.LocalBoundsRadius());
            inst.localBoundsExtentRoot = glm::vec4(m_asset.LocalBoundsExtent(), rootAsFloat);
            instances.push_back(inst);
        }
    }

    // 2. Phase 1 transitional VisibleClusters list (Phase 2 replaces this with GPU parallel culling)
    std::vector<VisibleCluster> visibleClusters;
    visibleClusters.reserve(instances.size() * mipClusters.size());
    for (uint32_t instId = 0; instId < static_cast<uint32_t>(instances.size()); ++instId) {
        for (const ClusterRef& ref : mipClusters) {
            VisibleCluster vc{};
            vc.instanceId = instId;
            vc.pageIndex = ref.pageIndex;
            vc.clusterIndexInPage = ref.clusterIndexInPage;
            vc.flags = (ref.mipLevel & 0xFFu) << 8; // bit0=0 (HW)
            visibleClusters.push_back(vc);
        }
    }

    DrawIndirectCommand drawCmd{};
    drawCmd.vertexCount = 384;
    drawCmd.instanceCount = static_cast<uint32_t>(visibleClusters.size());
    drawCmd.firstVertex = 0;
    drawCmd.firstInstance = 0;

    m_instanceBuffer.InitDeviceLocal(
        *m_ctx,
        instances.size() * sizeof(InstanceSceneData),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        instances.data(),
        "InstanceSceneData");

    m_visibleClustersBuffer.InitDeviceLocal(
        *m_ctx,
        visibleClusters.size() * sizeof(VisibleCluster),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        visibleClusters.data(),
        "VisibleClusters");

    m_hwDrawIndirectBuffer.InitDeviceLocal(
        *m_ctx,
        sizeof(DrawIndirectCommand),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        &drawCmd,
        "HWDrawIndirectArgs");

    m_stats.instanceCount = static_cast<uint32_t>(instances.size());
    m_stats.visibleClustersHW = static_cast<uint32_t>(visibleClusters.size());
    m_stats.visibleClustersSW = 0;
    m_stats.maxTrianglesSubmitted = m_stats.visibleClustersHW * 128u;

    UpdateDescriptors();

    std::cout << "[NaniteRenderer] Scene rebuilt: " << gridDim << "x" << gridDim
              << " instances (" << m_stats.instanceCount << "), Mip " << mipLevel
              << " -> " << m_stats.visibleClustersHW << " visible HW clusters\n";
}

void NaniteRenderer::UpdateDescriptors() {
    if (!m_visBuffer64.IsValid() || !m_visibleClustersBuffer.IsValid() || !m_instanceBuffer.IsValid()) {
        return;
    }

    VkDevice device = m_ctx->Device();
    for (uint32_t i = 0; i < rhi::SwapChain::kMaxFramesInFlight; ++i) {
        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_viewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .UpdateSet(device, m_clearSets[i]);

        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_viewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(2, m_asset.ClusterPageBuffer().Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(3, m_visibleClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(4, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .UpdateSet(device, m_hwRasterSets[i]);

        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_viewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(2, m_visibleClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteImage(3, m_outputImage.View(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            .UpdateSet(device, m_resolveSets[i]);
    }
}

void NaniteRenderer::RecordFrame(VkCommandBuffer cmd, uint32_t frameSlot, VkExtent2D extent) {
    const uint32_t groupX = (extent.width + 7u) / 8u;
    const uint32_t groupY = (extent.height + 7u) / 8u;

    // 1. Clear VisBuffer64 (Reversed-Z empty = 0)
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "VisBufferClear");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clearPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clearPipelineLayout, 0, 1, &m_clearSets[frameSlot], 0, nullptr);
        vkCmdDispatch(cmd, groupX, groupY, 1);

        rhi::CmdComputeWriteToGraphicsReadWrite(cmd, m_visBuffer64.Handle());
    }

    // 2. HW Rasterize via attachment-less Dynamic Rendering + vkCmdDrawIndirect
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "HWRasterize");
        VkRenderingInfo renderInfo{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        renderInfo.renderArea = { { 0, 0 }, extent };
        renderInfo.layerCount = 1;
        renderInfo.colorAttachmentCount = 0;
        renderInfo.pColorAttachments = nullptr;

        vkCmdBeginRendering(cmd, &renderInfo);

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(extent.width);
        viewport.height = static_cast<float>(extent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(cmd, 0, 1, &viewport);

        VkRect2D scissor{ { 0, 0 }, extent };
        vkCmdSetScissor(cmd, 0, 1, &scissor);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_hwRasterPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_hwRasterPipelineLayout, 0, 1, &m_hwRasterSets[frameSlot], 0, nullptr);
        vkCmdDrawIndirect(cmd, m_hwDrawIndirectBuffer.Handle(), 0, 1, sizeof(DrawIndirectCommand));

        vkCmdEndRendering(cmd);

        rhi::CmdGraphicsWriteToComputeRead(cmd, m_visBuffer64.Handle());
    }

    // 3. VisBuffer Resolve -> OutputStorageImage
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "VisBufferResolve");
        rhi::CmdImageBarrier(
            cmd, m_outputImage.Handle(),
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolvePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolvePipelineLayout, 0, 1, &m_resolveSets[frameSlot], 0, nullptr);
        vkCmdDispatch(cmd, groupX, groupY, 1);
    }
}

} // namespace nanite
