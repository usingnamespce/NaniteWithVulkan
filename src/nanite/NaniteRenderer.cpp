#include "nanite/NaniteRenderer.h"

#include "ViewState.h"
#include "rhi/BarrierHelper.h"
#include "rhi/PipelineHelper.h"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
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
    uint32_t height,
    const MeshLoadOptions& loadOptions) {
    m_ctx = &ctx;
    m_renderViewUbos = &renderViewUbos;
    m_cullingViewUbos = &cullingViewUbos;

    std::string prefix = loadOptions.meshPrefix;
    // Strip optional .bvh / .nanitemesh suffix if user passed a full file path
    if (prefix.size() > 4 && prefix.compare(prefix.size() - 4, 4, ".bvh") == 0) {
        prefix.erase(prefix.size() - 4);
    } else if (prefix.size() > 11 && prefix.compare(prefix.size() - 11, 11, ".nanitemesh") == 0) {
        prefix.erase(prefix.size() - 11);
    }
    const size_t slashPos = prefix.find_last_of("/\\");
    m_meshName = (slashPos == std::string::npos) ? prefix : prefix.substr(slashPos + 1);

    m_asset.LoadFromFiles(prefix + ".bvh", prefix + ".nanitemesh");
    m_asset.UploadToGpu(ctx);

    m_isCcwOutward = (loadOptions.ccwOverride >= 0) ? (loadOptions.ccwOverride != 0) : m_asset.IsCcwOutward();
    m_flipX = (loadOptions.flipXOverride >= 0) ? (loadOptions.flipXOverride != 0) : m_asset.NeedsFlipX();

    m_hzbSampler = rhi::GpuImage::CreateSampler(
        ctx, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_MIPMAP_MODE_NEAREST);

    CreateGpuDrivenBuffers();
    CreatePipelines();
    CreateResolutionResources(width, height);
    RebuildScene(loadOptions.initialGridDim);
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
    destroyPipe(m_hzbBuildPipeline);
    destroyPipeLayout(m_hzbBuildPipelineLayout);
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
    destroySetLayout(m_hzbBuildSetLayout);
    destroySetLayout(m_resolveSetLayout);

    if (m_hzbSampler != VK_NULL_HANDLE) {
        vkDestroySampler(device, m_hzbSampler, nullptr);
        m_hzbSampler = VK_NULL_HANDLE;
    }
    for (auto& h : m_hzbImages) h.Destroy();
    m_outputImage.Destroy();
    m_visBuffer64.Destroy();
    for (auto& rb : m_statsReadbackBuffers) rb.Destroy();
    m_cullingCountersBuffer.Destroy();
    m_postSwDispatchIndirectBuffer.Destroy();
    m_postHwDrawIndirectBuffer.Destroy();
    m_swDispatchIndirectBuffer.Destroy();
    m_hwDrawIndirectBuffer.Destroy();
    m_visibleClustersBuffer.Destroy();
    m_postClusterStateBuffer.Destroy();
    m_postCandidateClustersBuffer.Destroy();
    for (auto& b : m_postNodeStateBuffers) b.Destroy();
    for (auto& b : m_postNodeQueueBuffers) b.Destroy();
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

        const std::string pqName = "PostNodeQueue_" + std::to_string(i);
        const std::string psName = "PostNodeQueueState_" + std::to_string(i);
        m_postNodeQueueBuffers[i].InitDeviceLocal(
            *m_ctx,
            static_cast<VkDeviceSize>(kMaxQueuedNodes) * sizeof(NodeQueueItem),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            nullptr,
            pqName.c_str());

        m_postNodeStateBuffers[i].InitDeviceLocal(
            *m_ctx,
            sizeof(QueueDispatchState),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            nullptr,
            psName.c_str());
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

    m_postCandidateClustersBuffer.InitDeviceLocal(
        *m_ctx,
        static_cast<VkDeviceSize>(kMaxCandidateClusters) * sizeof(CandidateCluster),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        nullptr,
        "PostCandidateClusters");

    m_postClusterStateBuffer.InitDeviceLocal(
        *m_ctx,
        sizeof(QueueDispatchState),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        nullptr,
        "PostClusterDispatchState");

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

    m_postHwDrawIndirectBuffer.InitDeviceLocal(
        *m_ctx,
        sizeof(DrawIndirectCommand),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        nullptr,
        "PostHWDrawIndirectArgs");

    m_postSwDispatchIndirectBuffer.InitDeviceLocal(
        *m_ctx,
        sizeof(DispatchIndirectCommand),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        nullptr,
        "PostSWDispatchIndirectArgs");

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
    {
        rhi::DescriptorLayoutBuilder b;
        for (uint32_t i = 0; i <= 10; ++i) {
            b.AddBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
        }
        m_cullInitSetLayout = b.Build(device);
    }

    m_instCullSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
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
        .AddBinding(10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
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
        .AddBinding(9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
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
        .AddBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    m_hzbBuildSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    m_resolveSetLayout = rhi::DescriptorLayoutBuilder()
        .AddBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .AddBinding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .Build(device);

    // 2. Descriptor pool (pre-allocated for all Main/Post/HZB ping-pong combinations -> 0 per-frame allocations)
    VkDescriptorPoolSize poolSizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         64u },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         512u },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          96u },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64u }
    };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 96u;
    poolInfo.poolSizeCount = 4;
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
        for (uint32_t h = 0; h < 2; ++h) {
            m_instCullSets[i][h] = allocOne(m_instCullSetLayout);
            m_mainBvhCullSets[i][h][0] = allocOne(m_bvhCullSetLayout);
            m_mainBvhCullSets[i][h][1] = allocOne(m_bvhCullSetLayout);
            m_postBvhCullSets[i][h][0] = allocOne(m_bvhCullSetLayout);
            m_postBvhCullSets[i][h][1] = allocOne(m_bvhCullSetLayout);
            m_mainClusterCullSets[i][h] = allocOne(m_clusterCullSetLayout);
            m_postClusterCullSets[i][h] = allocOne(m_clusterCullSetLayout);
            m_resolveSets[i][h] = allocOne(m_resolveSetLayout);
        }
        m_clearSets[i] = allocOne(m_clearSetLayout);
        m_hwRasterSets[i] = allocOne(m_hwRasterSetLayout);
        m_swRasterSets[i] = allocOne(m_swRasterSetLayout);
    }
    for (uint32_t h = 0; h < 2; ++h) {
        for (uint32_t m = 0; m < kMaxHzbMips; ++m) {
            m_hzbBuildSets[h][m] = allocOne(m_hzbBuildSetLayout);
        }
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
    hwDesc.frontFace = m_isCcwOutward ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    hwDesc.depthTestEnable = false;
    hwDesc.depthWriteEnable = false;
    m_hwRasterPipeline = rhi::CreateGraphicsPipeline(device, hwDesc);

    m_swRasterPipelineLayout = rhi::CreatePipelineLayout(
        device, { m_swRasterSetLayout }, sizeof(CullingPushConstants), VK_SHADER_STAGE_COMPUTE_BIT);
    m_swRasterPipeline = rhi::CreateComputePipeline(device, "shader/spv/sw_rasterize.comp.spv", m_swRasterPipelineLayout);

    m_hzbBuildPipelineLayout = rhi::CreatePipelineLayout(
        device, { m_hzbBuildSetLayout }, sizeof(HzbBuildPushConstants), VK_SHADER_STAGE_COMPUTE_BIT);
    m_hzbBuildPipeline = rhi::CreateComputePipeline(device, "shader/spv/hzb_build.comp.spv", m_hzbBuildPipelineLayout);

    m_resolvePipelineLayout = rhi::CreatePipelineLayout(
        device, { m_resolveSetLayout }, sizeof(ResolvePushConstants), VK_SHADER_STAGE_COMPUTE_BIT);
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

    m_hzbMipCount = std::min(rhi::GpuImage::CalcMipLevels(width, height), kMaxHzbMips);
    for (uint32_t h = 0; h < 2; ++h) {
        const std::string name = "HZB_" + std::to_string(h);
        rhi::GpuImageDesc hzbDesc{};
        hzbDesc.width = width;
        hzbDesc.height = height;
        hzbDesc.mipLevels = m_hzbMipCount;
        hzbDesc.format = VK_FORMAT_R32_SFLOAT;
        hzbDesc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        hzbDesc.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        hzbDesc.debugName = name.c_str();
        m_hzbImages[h].Init2D(*m_ctx, hzbDesc);
    }

    // Initialize both HZB pyramids into SHADER_READ_ONLY_OPTIMAL so Frame 0 bindings are layout-valid
    m_ctx->ImmediateSubmit([&](VkCommandBuffer cmd) {
        for (uint32_t h = 0; h < 2; ++h) {
            rhi::CmdImageBarrier(
                cmd, m_hzbImages[h].Handle(),
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                0, m_hzbMipCount);
        }
    });

    m_hzbHistoryValid = false;
    m_hzbHistoryIndex = 0;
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
    constexpr float kTargetSize = 240.0f;
    const float halfSpan = 0.5f * static_cast<float>(gridDim - 1) * kSpacing;

    const glm::vec3 minB = m_asset.LocalBoundsMin();
    const glm::vec3 maxB = m_asset.LocalBoundsMax();
    const glm::vec3 dims = maxB - minB;
    const float maxDim = std::max({ dims.x, dims.y, dims.z });
    m_normalizeScale = (maxDim > 1e-6f) ? (kTargetSize / maxDim) : 1.0f;

    const glm::mat4 baseFlip = m_flipX
        ? glm::rotate(glm::mat4(1.0f), glm::radians(180.0f), glm::vec3(1.0f, 0.0f, 0.0f))
        : glm::mat4(1.0f);

    // Center XZ at 0 and place the bottom of the oriented mesh cleanly on Y = 0
    const glm::vec3 centerAfterFlip = m_flipX
        ? glm::vec3(m_asset.LocalBoundsCenter().x, -m_asset.LocalBoundsCenter().y, -m_asset.LocalBoundsCenter().z)
        : m_asset.LocalBoundsCenter();
    const float minYAfterFlip = m_flipX ? -maxB.y : minB.y;
    const glm::mat4 normalizeLocal =
        glm::scale(glm::mat4(1.0f), glm::vec3(m_normalizeScale)) *
        glm::translate(glm::mat4(1.0f), glm::vec3(-centerAfterFlip.x, -minYAfterFlip, -centerAfterFlip.z)) *
        baseFlip;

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
            model = model * normalizeLocal;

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
    m_hzbHistoryValid = false;

    UpdateDescriptors();

    std::cout << "[NaniteRenderer] Scene rebuilt (" << m_meshName << "): " << gridDim << "x" << gridDim
              << " instances (" << m_stats.totalInstances << "), maxBvhDepth=" << m_asset.MaxBvhDepth()
              << ", hzbMips=" << m_hzbMipCount << ", scale=" << m_normalizeScale
              << ", winding=" << (m_isCcwOutward ? "CCW" : "CW") << "\n";
}

void NaniteRenderer::UpdateDescriptors() {
    if (!m_visBuffer64.IsValid() || !m_instanceBuffer.IsValid() || !m_hzbImages[0].IsValid()) {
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
        .WriteBuffer(6, m_postNodeStateBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(7, m_postNodeStateBuffers[1].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(8, m_postClusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(9, m_postHwDrawIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .WriteBuffer(10, m_postSwDispatchIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .UpdateSet(device, m_cullInitSet);

    for (uint32_t h = 0; h < 2; ++h) {
        for (uint32_t m = 0; m < m_hzbMipCount; ++m) {
            VkImageView srcView = (m == 0) ? m_hzbImages[h].MipView(0) : m_hzbImages[h].MipView(m - 1);
            VkImageView dstView = m_hzbImages[h].MipView(m);
            rhi::DescriptorWriter()
                .WriteBuffer(0, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteImage(1, srcView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                .WriteImage(2, dstView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                .UpdateSet(device, m_hzbBuildSets[h][m]);
        }
    }

    for (uint32_t i = 0; i < rhi::SwapChain::kMaxFramesInFlight; ++i) {
        for (uint32_t h = 0; h < 2; ++h) {
            rhi::DescriptorWriter()
                .WriteBuffer(0, (*m_cullingViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(2, m_nodeQueueBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(3, m_nodeStateBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(4, m_cullingCountersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteImage(5, m_hzbImages[h].View(), m_hzbSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                .WriteBuffer(6, m_postNodeQueueBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(7, m_postNodeStateBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .UpdateSet(device, m_instCullSets[i][h]);

            for (uint32_t ping = 0; ping < 2; ++ping) {
                const uint32_t pong = ping ^ 1u;
                // Main BVH Cull: reads PrevHZB (h), writes occluded items into Post queues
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
                    .WriteImage(10, m_hzbImages[h].View(), m_hzbSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .WriteBuffer(11, m_postNodeQueueBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(12, m_postNodeStateBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(13, m_postCandidateClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(14, m_postClusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .UpdateSet(device, m_mainBvhCullSets[i][h][ping]);

                // Post BVH Cull: reads CurrHZB (h), ping-pongs Post queues, expands into PostCandidateClusters
                rhi::DescriptorWriter()
                    .WriteBuffer(0, (*m_cullingViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                    .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(2, m_asset.HierarchyBuffer().Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(3, m_postNodeQueueBuffers[ping].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(4, m_postNodeStateBuffers[ping].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(5, m_postNodeQueueBuffers[pong].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(6, m_postNodeStateBuffers[pong].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(7, m_postCandidateClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(8, m_postClusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(9, m_cullingCountersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteImage(10, m_hzbImages[h].View(), m_hzbSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    // Unused in Post Pass (bound to valid buffers for descriptor validity)
                    .WriteBuffer(11, m_nodeQueueBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(12, m_nodeStateBuffers[0].Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(13, m_candidateClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .WriteBuffer(14, m_clusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .UpdateSet(device, m_postBvhCullSets[i][h][ping]);
            }

            // Main Cluster Cull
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
                .WriteImage(9, m_hzbImages[h].View(), m_hzbSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                .WriteBuffer(10, m_postCandidateClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(11, m_postClusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(12, m_hwDrawIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(13, m_swDispatchIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .UpdateSet(device, m_mainClusterCullSets[i][h]);

            // Post Cluster Cull
            rhi::DescriptorWriter()
                .WriteBuffer(0, (*m_cullingViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                .WriteBuffer(1, m_instanceBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(2, m_asset.ClusterPageBuffer().Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(3, m_postCandidateClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(4, m_postClusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(5, m_visibleClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(6, m_postHwDrawIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(7, m_cullingCountersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(8, m_postSwDispatchIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteImage(9, m_hzbImages[h].View(), m_hzbSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                .WriteBuffer(10, m_candidateClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(11, m_clusterStateBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(12, m_hwDrawIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(13, m_swDispatchIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .UpdateSet(device, m_postClusterCullSets[i][h]);

            // VisBuffer Resolve (binds CurrHZB for HZB mip preview)
            rhi::DescriptorWriter()
                .WriteBuffer(0, (*m_renderViewUbos)[i].Handle(), sizeof(ViewConstants), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                .WriteBuffer(1, m_visBuffer64.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteBuffer(2, m_visibleClustersBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                .WriteImage(3, m_outputImage.View(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                .WriteImage(4, m_hzbImages[h].View(), m_hzbSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                .UpdateSet(device, m_resolveSets[i][h]);
        }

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
            .WriteBuffer(5, m_swDispatchIndirectBuffer.Handle(), VK_WHOLE_SIZE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            .UpdateSet(device, m_swRasterSets[i]);
    }
}

void NaniteRenderer::RecordBuildHzb(VkCommandBuffer cmd, uint32_t hzbIdx, VkExtent2D extent, const char* label) {
    SCOPED_GPU_EVENT(*m_ctx, cmd, label);

    VkImage hzbImage = m_hzbImages[hzbIdx].Handle();

    // Transition all mip levels from SHADER_READ_ONLY_OPTIMAL -> GENERAL for compute writes
    rhi::CmdImageBarrier(
        cmd, hzbImage,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        0, m_hzbMipCount);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_hzbBuildPipeline);

    uint32_t srcW = extent.width;
    uint32_t srcH = extent.height;

    for (uint32_t mip = 0; mip < m_hzbMipCount; ++mip) {
        const uint32_t dstW = (mip == 0) ? extent.width : std::max(1u, srcW >> 1);
        const uint32_t dstH = (mip == 0) ? extent.height : std::max(1u, srcH >> 1);

        HzbBuildPushConstants hzbPush{};
        hzbPush.mode = (mip == 0) ? 0 : 1;
        hzbPush.dstWidth = static_cast<int32_t>(dstW);
        hzbPush.dstHeight = static_cast<int32_t>(dstH);
        hzbPush.srcWidth = static_cast<int32_t>(srcW);
        hzbPush.srcHeight = static_cast<int32_t>(srcH);

        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_hzbBuildPipelineLayout,
            0, 1, &m_hzbBuildSets[hzbIdx][mip], 0, nullptr);
        vkCmdPushConstants(cmd, m_hzbBuildPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(HzbBuildPushConstants), &hzbPush);
        vkCmdDispatch(cmd, (dstW + 7u) / 8u, (dstH + 7u) / 8u, 1);

        // Sync mip write -> next mip storage read
        if (mip + 1 < m_hzbMipCount) {
            rhi::CmdImageBarrier(
                cmd, hzbImage,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                mip, 1);
        }

        srcW = dstW;
        srcH = dstH;
    }

    // Transition entire pyramid GENERAL -> SHADER_READ_ONLY_OPTIMAL for sampling
    rhi::CmdImageBarrier(
        cmd, hzbImage,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        0, m_hzbMipCount);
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
    m_stats.mainOccludedInstances = counters->mainOccludedInstances;
    m_stats.mainOccludedNodes = counters->mainOccludedNodes;
    m_stats.mainOccludedClusters = counters->mainOccludedClusters;
    m_stats.postVisibleClustersHW = counters->postVisibleClustersHW;
    m_stats.postVisibleClustersSW = counters->postVisibleClustersSW;
}

void NaniteRenderer::RecordFrame(
    VkCommandBuffer cmd,
    uint32_t frameSlot,
    VkExtent2D extent,
    const CullingConfig& config) {
    const uint32_t groupX = (extent.width + 7u) / 8u;
    const uint32_t groupY = (extent.height + 7u) / 8u;
    const uint32_t maxDepth = m_asset.MaxBvhDepth();

    const uint32_t currHzbIdx = m_hzbHistoryIndex;
    const uint32_t prevHzbIdx = currHzbIdx ^ 1u;
    const bool useHzbMain = config.enableHzbOcclusion && m_hzbHistoryValid;
    const bool runPostPass = useHzbMain && !config.isCullingFrozen;

    CullingPushConstants mainPush{};
    mainPush.instanceCount = m_stats.totalInstances;
    mainPush.flags = (config.enableFrustumCulling ? 1u : 0u) |
                     (config.enableLodCulling ? 2u : 0u) |
                     (config.forceAllHW ? 4u : 0u) |
                     (useHzbMain ? 8u : 0u) |
                     (m_isCcwOutward ? 32u : 0u);
    mainPush.maxNodes = kMaxQueuedNodes;
    mainPush.maxClusters = kMaxCandidateClusters;
    mainPush.hzbMaxMip = (m_hzbMipCount > 0) ? (m_hzbMipCount - 1u) : 0u;

    // 1. Reset Main & Post queues, indirect args, counters, and clear VisBuffer64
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
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postNodeStateBuffers[0].Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postNodeStateBuffers[1].Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postClusterStateBuffer.Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postHwDrawIndirectBuffer.Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postSwDispatchIndirectBuffer.Handle());
        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_cullingCountersBuffer.Handle());
        rhi::CmdComputeWriteToGraphicsReadWrite(cmd, m_visBuffer64.Handle());
    }

    // 2. Main Pass: Instance Cull -> BVH Traversal -> Cluster Cull (against PrevHZB)
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "MainPass_Cull");
        {
            SCOPED_GPU_EVENT(*m_ctx, cmd, "InstanceCull");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_instCullPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_instCullPipelineLayout, 0, 1, &m_instCullSets[frameSlot][prevHzbIdx], 0, nullptr);
            vkCmdPushConstants(cmd, m_instCullPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &mainPush);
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
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postNodeQueueBuffers[0].Handle());
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postNodeStateBuffers[0].Handle());
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_cullingCountersBuffer.Handle());
        }

        {
            SCOPED_GPU_EVENT(*m_ctx, cmd, "MainBvhTraversal");
            for (uint32_t level = 0; level <= maxDepth; ++level) {
                const uint32_t ping = level & 1u;
                const uint32_t pong = ping ^ 1u;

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

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bvhCullPipeline);
                vkCmdBindDescriptorSets(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bvhCullPipelineLayout,
                    0, 1, &m_mainBvhCullSets[frameSlot][prevHzbIdx][ping], 0, nullptr);
                vkCmdPushConstants(cmd, m_bvhCullPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &mainPush);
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
                rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postNodeQueueBuffers[0].Handle());
                rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postNodeStateBuffers[0].Handle());
                rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postCandidateClustersBuffer.Handle());
                rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postClusterStateBuffer.Handle());
                rhi::CmdComputeWriteToComputeReadWrite(cmd, m_cullingCountersBuffer.Handle());
            }
        }

        {
            SCOPED_GPU_EVENT(*m_ctx, cmd, "MainClusterCull");
            rhi::CmdBufferBarrier(
                cmd, m_clusterStateBuffer.Handle(),
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clusterCullPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clusterCullPipelineLayout, 0, 1, &m_mainClusterCullSets[frameSlot][prevHzbIdx], 0, nullptr);
            vkCmdPushConstants(cmd, m_clusterCullPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &mainPush);
            vkCmdDispatchIndirect(cmd, m_clusterStateBuffer.Handle(), 0);

            rhi::CmdBufferBarrier(
                cmd, m_visibleClustersBuffer.Handle(),
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            rhi::CmdBufferBarrier(
                cmd, m_hwDrawIndirectBuffer.Handle(),
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            rhi::CmdBufferBarrier(
                cmd, m_swDispatchIndirectBuffer.Handle(),
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postCandidateClustersBuffer.Handle());
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postClusterStateBuffer.Handle());
            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_cullingCountersBuffer.Handle());
        }
    }

    // Helper lambda to run HW + SW Rasterize
    auto recordRasterize = [&](VkBuffer hwArgs, VkBuffer swArgs, const CullingPushConstants& rasterPush, const char* label) {
        SCOPED_GPU_EVENT(*m_ctx, cmd, label);
        {
            SCOPED_GPU_EVENT(*m_ctx, cmd, "HWRasterize");
            VkRenderingInfo renderInfo{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            renderInfo.renderArea = { { 0, 0 }, extent };
            renderInfo.layerCount = 1;
            renderInfo.colorAttachmentCount = 0;
            renderInfo.pColorAttachments = nullptr;

            vkCmdBeginRendering(cmd, &renderInfo);

            VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f };
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            VkRect2D scissor{ { 0, 0 }, extent };
            vkCmdSetScissor(cmd, 0, 1, &scissor);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_hwRasterPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_hwRasterPipelineLayout, 0, 1, &m_hwRasterSets[frameSlot], 0, nullptr);
            vkCmdDrawIndirect(cmd, hwArgs, 0, 1, sizeof(DrawIndirectCommand));

            vkCmdEndRendering(cmd);

            rhi::CmdBufferBarrier(
                cmd, m_visBuffer64.Handle(),
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        {
            SCOPED_GPU_EVENT(*m_ctx, cmd, "SWRasterize");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_swRasterPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_swRasterPipelineLayout, 0, 1, &m_swRasterSets[frameSlot], 0, nullptr);
            vkCmdPushConstants(cmd, m_swRasterPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &rasterPush);
            vkCmdDispatchIndirect(cmd, swArgs, 0);

            rhi::CmdBufferBarrier(
                cmd, m_visBuffer64.Handle(),
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
    };

    // 3. Main Pass Rasterize (HW + SW -> VisBuffer64)
    recordRasterize(m_hwDrawIndirectBuffer.Handle(), m_swDispatchIndirectBuffer.Handle(), mainPush, "MainPass_Rasterize");

    // 4. Build Main HZB & Run Post Pass (skipped when culling is frozen to preserve frozen HZB)
    if (!config.isCullingFrozen) {
        RecordBuildHzb(cmd, currHzbIdx, extent, "BuildMainHZB");

        if (runPostPass) {
            CullingPushConstants postPush = mainPush;
            postPush.flags |= 16u; // CULL_FLAG_POST_PASS

            {
                SCOPED_GPU_EVENT(*m_ctx, cmd, "PostPass_Cull");
                {
                    SCOPED_GPU_EVENT(*m_ctx, cmd, "PostBvhTraversal");
                    rhi::CmdBufferBarrier(
                        cmd, m_postNodeStateBuffers[0].Handle(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

                    for (uint32_t level = 0; level <= maxDepth; ++level) {
                        const uint32_t ping = level & 1u;
                        const uint32_t pong = ping ^ 1u;

                        if (level > 0) {
                            rhi::CmdBufferBarrier(
                                cmd, m_postNodeStateBuffers[pong].Handle(),
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                            vkCmdFillBuffer(cmd, m_postNodeStateBuffers[pong].Handle(), 0, sizeof(uint32_t), 0u);
                            vkCmdFillBuffer(cmd, m_postNodeStateBuffers[pong].Handle(), 12, sizeof(uint32_t), 0u);
                            rhi::CmdBufferBarrier(
                                cmd, m_postNodeStateBuffers[pong].Handle(),
                                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                        }

                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bvhCullPipeline);
                        vkCmdBindDescriptorSets(
                            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bvhCullPipelineLayout,
                            0, 1, &m_postBvhCullSets[frameSlot][currHzbIdx][ping], 0, nullptr);
                        vkCmdPushConstants(cmd, m_bvhCullPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &postPush);
                        vkCmdDispatchIndirect(cmd, m_postNodeStateBuffers[ping].Handle(), 0);

                        if (level < maxDepth) {
                            rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postNodeQueueBuffers[pong].Handle());
                            rhi::CmdBufferBarrier(
                                cmd, m_postNodeStateBuffers[pong].Handle(),
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
                        }
                        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postCandidateClustersBuffer.Handle());
                        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_postClusterStateBuffer.Handle());
                        rhi::CmdComputeWriteToComputeReadWrite(cmd, m_cullingCountersBuffer.Handle());
                    }
                }

                {
                    SCOPED_GPU_EVENT(*m_ctx, cmd, "PostClusterCull");
                    rhi::CmdBufferBarrier(
                        cmd, m_postClusterStateBuffer.Handle(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clusterCullPipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_clusterCullPipelineLayout, 0, 1, &m_postClusterCullSets[frameSlot][currHzbIdx], 0, nullptr);
                    vkCmdPushConstants(cmd, m_clusterCullPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullingPushConstants), &postPush);
                    vkCmdDispatchIndirect(cmd, m_postClusterStateBuffer.Handle(), 0);

                    rhi::CmdBufferBarrier(
                        cmd, m_visibleClustersBuffer.Handle(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
                    rhi::CmdComputeWriteToIndirectRead(cmd, m_postHwDrawIndirectBuffer.Handle());
                    rhi::CmdComputeWriteToIndirectRead(cmd, m_postSwDispatchIndirectBuffer.Handle());
                }
            }

            // 5. Post Pass Rasterize (appends newly disoccluded clusters into same VisBuffer64)
            recordRasterize(m_postHwDrawIndirectBuffer.Handle(), m_postSwDispatchIndirectBuffer.Handle(), postPush, "PostPass_Rasterize");

            // 6. Build Final HZB from complete Main + Post VisBuffer64
            RecordBuildHzb(cmd, currHzbIdx, extent, "BuildFinalHZB");
        }
    }

    // 7. Zero-stall copy of final GPU counters to host-visible readback buffer
    {
        rhi::CmdBufferBarrier(
            cmd, m_cullingCountersBuffer.Handle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferCopy statsCopy{ 0, 0, sizeof(CullingCounters) };
        vkCmdCopyBuffer(cmd, m_cullingCountersBuffer.Handle(), m_statsReadbackBuffers[frameSlot].Handle(), 1, &statsCopy);
        m_slotHasStats[frameSlot] = true;
    }

    // 8. VisBuffer Resolve -> OutputStorageImage (previewing CurrHZB when not frozen, PrevHZB when frozen)
    {
        SCOPED_GPU_EVENT(*m_ctx, cmd, "VisBufferResolve");
        rhi::CmdImageBarrier(
            cmd, m_outputImage.Handle(),
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        const uint32_t previewHzbIdx = config.isCullingFrozen ? prevHzbIdx : currHzbIdx;
        ResolvePushConstants resolvePush{};
        resolvePush.hzbPreviewMip = std::clamp(config.hzbPreviewMip, -1, static_cast<int32_t>(m_hzbMipCount) - 1);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolvePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolvePipelineLayout, 0, 1, &m_resolveSets[frameSlot][previewHzbIdx], 0, nullptr);
        vkCmdPushConstants(cmd, m_resolvePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ResolvePushConstants), &resolvePush);
        vkCmdDispatch(cmd, groupX, groupY, 1);
    }

    // Advance HZB history ping-pong (frozen camera preserves previous frame's HZB)
    if (!config.isCullingFrozen) {
        m_hzbHistoryIndex ^= 1u;
        m_hzbHistoryValid = true;
    }
}

} // namespace nanite
