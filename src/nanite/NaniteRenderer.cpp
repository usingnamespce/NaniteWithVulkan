#include "nanite/NaniteRenderer.h"

#include "ViewState.h"
#include "rhi/BarrierHelper.h"
#include "rhi/PipelineHelper.h"

#include <glm/gtc/matrix_transform.hpp>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nanite {

NaniteRenderer::~NaniteRenderer() {
    Shutdown();
}

void NaniteRenderer::Init(
    const rhi::VulkanContext& ctx,
    const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>& renderViewUbos,
    const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>& cullingViewUbos,
    uint32_t width,
    uint32_t height) {
    m_ctx = &ctx;
    m_renderViewUbos = &renderViewUbos;
    m_cullingViewUbos = &cullingViewUbos;

    m_asset.LoadFromFiles("resource/mitsuba.bvh", "resource/mitsuba.nanitemesh");
    m_asset.UploadToGpu(ctx);

    CreateGpuDrivenBuffers();
    CreatePipelines();
    CreateResolutionResources(width, height);
    RebuildScene(5);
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

    destroyPipe(m_cullInitPipeline);
    destroyPipeLayout(m_cullInitPipelineLayout);
    destroyPipe(m_instCullPipeline);
    destroyPipeLayout(m_instCullPipelineLayout);
    destroyPipe(m_bvhCullPipeline);
    destroyPipeLayout(m_bvhCullPipelineLayout);
    destroyPipe(m_clusterCullPipeline);
    destroyPipeLayout(m_clusterCullPipelineLayout);
    destroyPipe(m_clearPipeline);
    destroyPipeLayout(m_clearPipelineLayout);
    destroyPipe(m_hwRasterPipeline);
    destroyPipeLayout(m_hwRasterPipelineLayout);
    destroyPipe(m_swRasterPipeline);
    destroyPipeLayout(m_swRasterPipelineLayout);
    destroyPipe(m_resolvePipeline);
    destroyPipeLayout(m_resolvePipelineLayout);

    if (m_descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
        m_descriptorPool = VK_NULL_HANDLE;
    }

    destroySetLayout(m_cullInitSetLayout);
    destroySetLayout(m_instCullSetLayout);
    destroySetLayout(m_bvhCullSetLayout);
    destroySetLayout(m_clusterCullSetLayout);
    destroySetLayout(m_clearSetLayout);
    destroySetLayout(m_hwRasterSetLayout);
    destroySetLayout(m_swRasterSetLayout);
    destroySetLayout(m_resolveSetLayout);

    m_outputImage.Destroy();
    m_visBuffer64.Destroy();
    for (auto& rb : m_statsReadbackBuffers) rb.Destroy();
    m_cullingCountersBuffer.Destroy();
    m_swDispatchIndirectBuffer.Destroy();
    m_hwDrawIndirectBuffer.Destroy();
    m_visibleClustersBuffer.Destroy();
    m_clusterStateBuffer.Destroy();
    m_candidateClustersBuffer.Destroy();
    for (auto& b : m_nodeStateBuffers) b.Destroy();
    for (auto& b : m_nodeQueueBuffers) b.Destroy();
    m_instanceBuffer.Destroy();
    m_asset.DestroyGpuResources();

    m_renderViewUbos = nullptr;
    m_cullingViewUbos = nullptr;
    m_ctx = nullptr;
}

void NaniteRenderer::CreateGpuDrivenBuffers() {
    for (uint32_t i = 0; i < 2; ++i) {
        const std::string qName = "NodeQueue_" + std::to_string(i);
        const std::string sName = "NodeQueueState_" + std::to_string(i);
        m_nodeQueueBuffers[i].InitDeviceLocal(
            *m_ctx,
            static_cast<VkDeviceSize>(kMaxQueuedNodes) * sizeof(NodeQueueItem),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            nullptr,
            qName.c_str());

        m_nodeStateBuffers[i].InitDeviceLocal(
            *m_ctx,
            sizeof(QueueDispatchState),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            nullptr,
            sName.c_str());
    }

    m_candidateClustersBuffer.InitDeviceLocal(
        *m_ctx,
        static_cast<VkDeviceSize>(kMaxCandidateClusters) * sizeof(CandidateCluster),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        nullptr,
        "CandidateClusters");

    m_clusterStateBuffer.InitDeviceLocal(
        *m_ctx,
        sizeof(QueueDispatchState),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        nullptr,
        "ClusterDispatchState");

    m_visibleClustersBuffer.InitDeviceLocal(
        *m_ctx,
        static_cast<VkDeviceSize>(kMaxVisibleClusters) * sizeof(VisibleCluster),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        nullptr,
        "VisibleClusters");

    m_hwDrawIndirectBuffer.InitDeviceLocal(
        *m_ctx,
        sizeof(DrawIndirectCommand),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        nullptr,
        "HWDrawIndirectArgs");

    m_swDispatchIndirectBuffer.InitDeviceLocal(
        *m_ctx,
        sizeof(DispatchIndirectCommand),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        nullptr,
        "SWDispatchIndirectArgs");

    m_cullingCountersBuffer.InitDeviceLocal(
        *m_ctx,
        sizeof(CullingCounters),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        nullptr,
        "CullingCounters");

    for (uint32_t i = 0; i < rhi::SwapChain::kMaxFramesInFlight; ++i) {
        m_statsReadbackBuffers[i].InitHostVisible(
            *m_ctx,
            sizeof(CullingCounters),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            "StatsReadback");
        CullingCounters zero{};
        m_statsReadbackBuffers[i].Update(&zero, sizeof(CullingCounters));
        m_slotHasStats[i] = false;
    }
}

void NaniteRenderer::CreatePipelines() {
    VkDevice device = m_ctx->Device();
    constexpr uint32_t kFrames = rhi::SwapChain::kMaxFramesInFlight;

    // 1. Descriptor set layouts
    m_cullInitSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    m_instCullSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    m_bvhCullSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    m_clusterCullSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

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

    m_swRasterSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    m_resolveSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    // 2. Descriptor pool
    VkDescriptorPoolSize poolSizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kFrames * 12u },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kFrames * 56u + 10u },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  kFrames * 2u }
    };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = kFrames * 8u + 1u;
    poolInfo.poolSizeCount = 3;
    poolInfo.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("NaniteRenderer: failed to create descriptor pool.");
    }

    auto allocOne = [&](VkDescriptorSetLayout layout) -> VkDescriptorSet {
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        info.descriptorPool = m_descriptorPool;
        info.descriptorSetCount = 1;
        info.pSetLayouts = &layout;
        if (vkAllocateDescriptorSets(device, &info, &set) != VK_SUCCESS) {
            throw std::runtime_error("NaniteRenderer: failed to allocate descriptor set.");
        }
        return set;
    };

    m_cullInitSet = allocOne(m_cullInitSetLayout);
    for (uint32_t i = 0; i < kFrames; ++i) {
        m_instCullSets[i] = allocOne(m_instCullSetLayout);
        m_bvhCullSets[i][0] = allocOne(m_bvhCullSetLayout);
        m_bvhCullSets[i][1] = allocOne(m_bvhCullSetLayout);
        m_clusterCullSets[i] = allocOne(m_clusterCullSetLayout);
        m_clearSets[i] = allocOne(m_clearSetLayout);
        m_hwRasterSets[i] = allocOne(m_hwRasterSetLayout);
        m_swRasterSets[i] = allocOne(m_swRasterSetLayout);
        m_resolveSets[i] = allocOne(m_resolveSetLayout);
    }

    // 3. Pipelines
    m_cullInitPipelineLayout = rhi::CreatePipelineLayout(device, { m_cullInitSetLayout });
    m_cullInitPipeline = rhi::CreateComputePipeline(device, "shader/spv/culling_init.comp.spv", m_cullInitPipelineLayout);

    m_instCullPipelineLayout = rhi::CreatePipelineLayout(
        device, { m_instCullSetLayout }, sizeof(CullingPushConstants), VK_SHADER_STAGE_COMPUTE_BIT);
    m_instCullPipeline = rhi::CreateComputePipeline(device, "shader/spv/instance_cull.comp.spv", m_instCullPipelineLayout);

    m_bvhCullPipelineLayout = rhi::CreatePipelineLayout(
        device, { m_bvhCullSetLayout }, sizeof(CullingPushConstants), VK_SHADER_STAGE_COMPUTE_BIT);
    m_bvhCullPipeline = rhi::CreateComputePipeline(device, "shader/spv/bvh_node_cull.comp.spv", m_bvhCullPipelineLayout);

    m_clusterCullPipelineLayout = rhi::CreatePipelineLayout(
        device, { m_clusterCullSetLayout }, sizeof(CullingPushConstants), VK_SHADER_STAGE_COMPUTE_BIT);
    m_clusterCullPipeline = rhi::CreateComputePipeline(device, "shader/spv/cluster_cull.comp.spv", m_clusterCullPipelineLayout);

    m_clearPipelineLayout = rhi::CreatePipelineLayout(device, { m_clearSetLayout });
    m_clearPipeline = rhi::CreateComputePipeline(device, "shader/spv/visbuffer_clear.comp.spv", m_clearPipelineLayout);

    m_hwRasterPipelineLayout = rhi::CreatePipelineLayout(device, { m_hwRasterSetLayout });
    rhi::GraphicsPipelineDesc hwDesc{};
    hwDesc.vertexSpvPath = "shader/spv/hw_rasterize.vert.spv";
    hwDesc.fragmentSpvPath = "shader/spv/hw_rasterize.frag.spv";
    hwDesc.layout = m_hwRasterPipelineLayout;
    hwDesc.colorAttachmentFormats = {};
    hwDesc.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    hwDesc.cullMode = VK_CULL_MODE_BACK_BIT;
    hwDesc.frontFace = VK_FRONT_FACE_CLOCKWISE; // mitsuba.nanitemesh is UE5-exported (CW outward)
    hwDesc.depthTestEnable = false;
    hwDesc.depthWriteEnable = false;
    m_hwRasterPipeline = rhi::CreateGraphicsPipeline(device, hwDesc);

    m_swRasterPipelineLayout = rhi::CreatePipelineLayout(
        device, { m_swRasterSetLayout }, sizeof(CullingPushConstants), VK_SHADER_STAGE_COMPUTE_BIT);
    m_swRasterPipeline = rhi::CreateComputePipeline(device, "shader/spv/sw_rasterize.comp.spv", m_swRasterPipelineLayout);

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

void NaniteRenderer::RebuildScene(int gridDim) {
    m_ctx->WaitIdle();

    gridDim = (gridDim < 1) ? 1 : gridDim;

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

    m_instanceBuffer.InitDeviceLocal(
        *m_ctx,
        instances.size() * sizeof(InstanceSceneData),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        instances.data(),
        "InstanceSceneData");

    m_stats = RendererStats{};
    m_stats.totalInstances = static_cast<uint32_t>(instances.size());
    m_slotHasStats.fill(false);

    UpdateDescriptors();

    std::cout << "[NaniteRenderer] Scene rebuilt: " << gridDim << "x" << gridDim
              << " instances (" << m_stats.totalInstances << "), maxBvhDepth=" << m_asset.MaxBvhDepth() << "\n";
}

void NaniteRenderer::UpdateDescriptors() {
    if (!m_visBuffer64.IsValid() || !m_instanceBuffer.IsValid()) {
        return;
    }

    VkDevice device = m_ctx->Device();

    rhi::DescriptorWriter()
        .WriteBuffer(0, m_nodeStateBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(1, m_nodeStateBuffers[1].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(2, m_clusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(3, m_hwDrawIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(4, m_cullingCountersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(5, m_swDispatchIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .UpdateSet(device, m_cullInitSet);

    for (uint32_t i = 0; i < rhi::SwapChain::kMaxFramesInFlight; ++i) {
        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_cullingViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(2, m_nodeQueueBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(3, m_nodeStateBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(4, m_cullingCountersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .UpdateSet(device, m_instCullSets[i]);

        for (uint32_t ping = 0; ping < 2; ++ping) {
            const uint32_t pong = ping ^ 1u;
            rhi::DescriptorWriter()
                .WriteBuffer(0, (*m_cullingViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(2, m_asset.HierarchyBuffer().Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(3, m_nodeQueueBuffers[ping].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(4, m_nodeStateBuffers[ping].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(5, m_nodeQueueBuffers[pong].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(6, m_nodeStateBuffers[pong].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(7, m_candidateClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(8, m_clusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(9, m_cullingCountersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .UpdateSet(device, m_bvhCullSets[i][ping]);
        }

        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_cullingViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(2, m_asset.ClusterPageBuffer().Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(3, m_candidateClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(4, m_clusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(5, m_visibleClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(6, m_hwDrawIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(7, m_cullingCountersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(8, m_swDispatchIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .UpdateSet(device, m_clusterCullSets[i]);

        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_renderViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .UpdateSet(device, m_clearSets[i]);

        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_renderViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(2, m_asset.ClusterPageBuffer().Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(3, m_visibleClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(4, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .UpdateSet(device, m_hwRasterSets[i]);

        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_renderViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(2, m_asset.ClusterPageBuffer().Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(3, m_visibleClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(4, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .UpdateSet(device, m_swRasterSets[i]);

        rhi::DescriptorWriter()
            .WriteBuffer(0, (*m_renderViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            .WriteBuffer(1, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteBuffer(2, m_visibleClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .WriteImage(3, m_outputImage.View(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            .UpdateSet(device, m_resolveSets[i]);
    }
}

void NaniteRenderer::ReadbackStats(uint32_t frameSlot) {
    if (!m_slotHasStats[frameSlot] || !m_statsReadbackBuffers[frameSlot].MappedPtr()) {
        return;
    }
    const auto* counters = static_cast<const CullingCounters*>(m_statsReadbackBuffers[frameSlot].MappedPtr());
    m_stats.visibleInstances = counters->visibleInstances;
    m_stats.visitedNodes = counters->visitedNodes;
    m_stats.candidateClusters = counters->candidateClusters;
    m_stats.visibleClustersHW = counters->visibleClustersHW;
    m_stats.visibleClustersSW = counters->visibleClustersSW;
    m_stats.frustumCulledNodes = counters->frustumCulledNodes;
    m_stats.lodCulledNodes = counters->lodCulledNodes;
}

void NaniteRenderer::RecordFrame(
    VkCommandBuffer cmd,
    uint32_t frameSlot,
    VkExtent2D extent,
    const CullingConfig& config) {
    const uint32_t groupX = (extent.width + 7u) / 8u;
    const uint32_t groupY = (extent.height + 7u) / 8u;

    CullingPushConstants push{};
    push.instanceCount = m_stats.totalInstances;
    push.flags = (config.enableFrustumCulling ? 1u : 0u) |
                 (config.enableLodCulling ? 2u : 0u) |
                 (config.forceAllHW ? 4u : 0u);
    push.maxNodes = kMaxQueuedNodes;
    push.maxClusters = kMaxCandidateClusters;

    // 1. Reset culling queues, indirect args, counters, and clear VisBuffer64
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "InitAndClear");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cullInitPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cullInitPipelineLayout, 0, 1, &m_cullInitSet, 0, nullptr);
        vkCmdDispatch(cmd, 1, 1, 1);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clearPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clearPipelineLayout, 0, 1, &m_clearSets[frameSlot], 0, nullptr);
        vkCmdDispatch(cmd, groupX, groupY, 1);

        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_nodeStateBuffers[0].Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_nodeStateBuffers[1].Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_clusterStateBuffer.Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_hwDrawIndirectBuffer.Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_swDispatchIndirectBuffer.Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_cullingCountersBuffer.Handle());
        rhi::CmdComputeWriteToGraphicsReadWrite(cmd, m_visBuffer64.Handle());
    }

    // 2. Parallel Instance Culling -> seeds NodeQueue[0]
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "InstanceCull");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_instCullPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_instCullPipelineLayout, 0, 1, &m_instCullSets[frameSlot], 0, nullptr);
        vkCmdPushConstants(cmd, m_instCullPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &push);
        const uint32_t instGroups = (m_stats.totalInstances + 63u) / 64u;
        if (instGroups > 0) {
            vkCmdDispatch(cmd, instGroups, 1, 1);
        }

        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_nodeQueueBuffers[0].Handle());
        rhi::CmdBufferBarrier(
            cmd, m_nodeStateBuffers[0].Handle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_cullingCountersBuffer.Handle());
    }

    // 3. Multi-Pass Indirect Dispatch BVH Traversal (dynamic depth, ping-pong node queues)
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "BvhTraversal");
        const uint32_t maxDepth = m_asset.MaxBvhDepth();
        for (uint32_t level = 0; level <= maxDepth; ++level) {
            const uint32_t ping = level & 1u;
            const uint32_t pong = ping ^ 1u;

            // Clear pong's groupX (offset 0) & count (offset 12) while keeping groupY=1, groupZ=1
            if (level > 0) {
                rhi::CmdBufferBarrier(
                    cmd, m_nodeStateBuffers[pong].Handle(),
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

                vkCmdFillBuffer(cmd, m_nodeStateBuffers[pong].Handle(), 0, sizeof(uint32_t), 0u);
                vkCmdFillBuffer(cmd, m_nodeStateBuffers[pong].Handle(), 12, sizeof(uint32_t), 0u);

                rhi::CmdBufferBarrier(
                    cmd, m_nodeStateBuffers[pong].Handle(),
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }

            const std::string evName = "BvhNodeCull_L" + std::to_string(level);
            SCOPED_GPU_EVENT(*m_ctx, cmd, evName.c_str());

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bvhCullPipeline);
            vkCmdBindDescriptorSets(
                cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bvhCullPipelineLayout,
                0, 1, &m_bvhCullSets[frameSlot][ping], 0, nullptr);
            vkCmdPushConstants(cmd, m_bvhCullPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &push);
            vkCmdDispatchIndirect(cmd, m_nodeStateBuffers[ping].Handle(), 0);

            if (level < maxDepth) {
                rhi::CmdComputeWriteToComputeReadWrite(cmd, m_nodeQueueBuffers[pong].Handle());
                rhi::CmdBufferBarrier(
                    cmd, m_nodeStateBuffers[pong].Handle(),
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            }
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_candidateClustersBuffer.Handle());
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_clusterStateBuffer.Handle());
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_cullingCountersBuffer.Handle());
        }
    }

    // 4. Parallel Cluster Culling (frustum sphere + exact LOD termination)
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "ClusterCull");
        rhi::CmdBufferBarrier(
            cmd, m_clusterStateBuffer.Handle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clusterCullPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clusterCullPipelineLayout, 0, 1, &m_clusterCullSets[frameSlot], 0, nullptr);
        vkCmdPushConstants(cmd, m_clusterCullPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &push);
        vkCmdDispatchIndirect(cmd, m_clusterStateBuffer.Handle(), 0);

        rhi::CmdBufferBarrier(
            cmd, m_visibleClustersBuffer.Handle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        rhi::CmdComputeWriteToIndirectRead(cmd, m_hwDrawIndirectBuffer.Handle());
        rhi::CmdComputeWriteToIndirectRead(cmd, m_swDispatchIndirectBuffer.Handle());

        // Zero-stall copy of GPU counters to per-frame-slot host-visible readback buffer
        rhi::CmdBufferBarrier(
            cmd, m_cullingCountersBuffer.Handle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferCopy statsCopy{ 0, 0, sizeof(CullingCounters) };
        vkCmdCopyBuffer(cmd, m_cullingCountersBuffer.Handle(), m_statsReadbackBuffers[frameSlot].Handle(), 1, &statsCopy);
        m_slotHasStats[frameSlot] = true;
    }

    // 5. HW Rasterize via attachment-less Dynamic Rendering + vkCmdDrawIndirect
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

        rhi::CmdBufferBarrier(
            cmd, m_visBuffer64.Handle(),
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }

    // 6. SW Rasterize via Compute Shader + vkCmdDispatchIndirect (128 threads / cluster)
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "SWRasterize");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_swRasterPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_swRasterPipelineLayout, 0, 1, &m_swRasterSets[frameSlot], 0, nullptr);
        vkCmdPushConstants(cmd, m_swRasterPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &push);
        vkCmdDispatchIndirect(cmd, m_swDispatchIndirectBuffer.Handle(), 0);

        rhi::CmdBufferBarrier(
            cmd, m_visBuffer64.Handle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }

    // 7. VisBuffer Resolve -> OutputStorageImage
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
