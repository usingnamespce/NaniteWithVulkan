#pragma once

#include "nanite/NaniteAsset.h"
#include "nanite/NaniteTypes.h"
#include "rhi/GpuBuffer.h"
#include "rhi/GpuImage.h"
#include "rhi/SwapChain.h"
#include "rhi/VulkanContext.h"

#include <array>
#include <cstdint>

namespace nanite {

struct RendererStats {
    uint32_t totalInstances = 0;
    uint32_t visibleInstances = 0;
    uint32_t visitedNodes = 0;
    uint32_t candidateClusters = 0;
    uint32_t visibleClustersHW = 0;
    uint32_t visibleClustersSW = 0;
    uint32_t frustumCulledNodes = 0;
    uint32_t lodCulledNodes = 0;
};

struct CullingConfig {
    bool enableFrustumCulling = true;
    bool enableLodCulling = true;
    bool forceAllHW = false;
};

class NaniteRenderer {
public:
    static constexpr uint32_t kMaxQueuedNodes = 65536;
    static constexpr uint32_t kMaxCandidateClusters = 262144;
    static constexpr uint32_t kMaxVisibleClusters = 262144;

    NaniteRenderer() = default;
    ~NaniteRenderer();

    NaniteRenderer(const NaniteRenderer&) = delete;
    NaniteRenderer& operator=(const NaniteRenderer&) = delete;

    void Init(
        const rhi::VulkanContext& ctx,
        const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>& renderViewUbos,
        const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>& cullingViewUbos,
        uint32_t width,
        uint32_t height);
    void Shutdown();

    void OnResize(uint32_t width, uint32_t height);
    void RebuildScene(int gridDim);

    void ReadbackStats(uint32_t frameSlot);
    void RecordFrame(VkCommandBuffer cmd, uint32_t frameSlot, VkExtent2D extent, const CullingConfig& config);

    const rhi::GpuImage& OutputImage() const { return m_outputImage; }
    const RendererStats& Stats() const { return m_stats; }

private:
    void CreateGpuDrivenBuffers();
    void CreatePipelines();
    void CreateResolutionResources(uint32_t width, uint32_t height);
    void UpdateDescriptors();

    const rhi::VulkanContext* m_ctx = nullptr;
    const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>* m_renderViewUbos = nullptr;
    const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>* m_cullingViewUbos = nullptr;

    NaniteAsset m_asset;

    // Scene & GPU-Driven buffers
    rhi::GpuBuffer m_instanceBuffer;
    std::array<rhi::GpuBuffer, 2> m_nodeQueueBuffers;
    std::array<rhi::GpuBuffer, 2> m_nodeStateBuffers;
    rhi::GpuBuffer m_candidateClustersBuffer;
    rhi::GpuBuffer m_clusterStateBuffer;
    rhi::GpuBuffer m_visibleClustersBuffer;
    rhi::GpuBuffer m_hwDrawIndirectBuffer;
    rhi::GpuBuffer m_swDispatchIndirectBuffer;
    rhi::GpuBuffer m_cullingCountersBuffer;
    std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight> m_statsReadbackBuffers;
    std::array<bool, rhi::SwapChain::kMaxFramesInFlight> m_slotHasStats{};

    // Resolution-dependent resources
    rhi::GpuBuffer m_visBuffer64;
    rhi::GpuImage m_outputImage;

    // Descriptor pool & layouts
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;

    VkDescriptorSetLayout m_cullInitSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_instCullSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_bvhCullSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_clusterCullSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_clearSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_hwRasterSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_swRasterSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_resolveSetLayout = VK_NULL_HANDLE;

    VkDescriptorSet m_cullInitSet = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_instCullSets{};
    std::array<std::array<VkDescriptorSet, 2>, rhi::SwapChain::kMaxFramesInFlight> m_bvhCullSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_clusterCullSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_clearSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_hwRasterSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_swRasterSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_resolveSets{};

    // Pipelines
    VkPipelineLayout m_cullInitPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_cullInitPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_instCullPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_instCullPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_bvhCullPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_bvhCullPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_clusterCullPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_clusterCullPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_clearPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_clearPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_hwRasterPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_hwRasterPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_swRasterPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_swRasterPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_resolvePipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_resolvePipeline = VK_NULL_HANDLE;

    RendererStats m_stats{};
};

} // namespace nanite
