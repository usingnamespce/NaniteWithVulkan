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
    uint32_t mainOccludedInstances = 0;
    uint32_t mainOccludedNodes = 0;
    uint32_t mainOccludedClusters = 0;
    uint32_t postVisibleClustersHW = 0;
    uint32_t postVisibleClustersSW = 0;
};

struct CullingConfig {
    bool enableFrustumCulling = true;
    bool enableLodCulling = true;
    bool enableHzbOcclusion = true;
    bool forceAllHW = false;
    bool isCullingFrozen = false;
    int32_t hzbPreviewMip = -1;
};

class NaniteRenderer {
public:
    static constexpr uint32_t kMaxQueuedNodes = 65536;
    static constexpr uint32_t kMaxCandidateClusters = 524288;
    static constexpr uint32_t kMaxVisibleClusters = 524288;
    static constexpr uint32_t kMaxHzbMips = 16;

    NaniteRenderer() = default;
    ~NaniteRenderer();

    NaniteRenderer(const NaniteRenderer&) = delete;
    NaniteRenderer& operator=(const NaniteRenderer&) = delete;

    void Init(
        const rhi::VulkanContext& ctx,
        const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>& renderViewUbos,
        const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>& cullingViewUbos,
        uint32_t width,
        uint32_t height,
        const MeshLoadOptions& loadOptions = {});
    void Shutdown();

    void OnResize(uint32_t width, uint32_t height);
    void RebuildScene(int gridDim);

    void ReadbackStats(uint32_t frameSlot);
    void RecordFrame(VkCommandBuffer cmd, uint32_t frameSlot, VkExtent2D extent, const CullingConfig& config);

    const rhi::GpuImage& OutputImage() const { return m_outputImage; }
    const RendererStats& Stats() const { return m_stats; }
    uint32_t HzbMipCount() const { return m_hzbMipCount; }
    const std::string& MeshName() const { return m_meshName; }
    bool IsCcwOutward() const { return m_isCcwOutward; }
    float NormalizeScale() const { return m_normalizeScale; }
    uint32_t AssetNodeCount() const { return m_asset.NumNodes(); }
    uint32_t AssetClusterCount() const { return m_asset.TotalClusters(); }

private:
    void CreateGpuDrivenBuffers();
    void CreatePipelines();
    void CreateResolutionResources(uint32_t width, uint32_t height);
    void UpdateDescriptors();
    void RecordBuildHzb(VkCommandBuffer cmd, uint32_t hzbIdx, VkExtent2D extent, const char* label);

    const rhi::VulkanContext* m_ctx = nullptr;
    const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>* m_renderViewUbos = nullptr;
    const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>* m_cullingViewUbos = nullptr;

    NaniteAsset m_asset;
    std::string m_meshName = "bun";
    bool m_isCcwOutward = true;
    bool m_flipX = false;
    float m_normalizeScale = 1.0f;

    // Scene & GPU-Driven buffers (Main + Post)
    rhi::GpuBuffer m_instanceBuffer;
    std::array<rhi::GpuBuffer, 2> m_nodeQueueBuffers;
    std::array<rhi::GpuBuffer, 2> m_nodeStateBuffers;
    rhi::GpuBuffer m_candidateClustersBuffer;
    rhi::GpuBuffer m_clusterStateBuffer;

    std::array<rhi::GpuBuffer, 2> m_postNodeQueueBuffers;
    std::array<rhi::GpuBuffer, 2> m_postNodeStateBuffers;
    rhi::GpuBuffer m_postCandidateClustersBuffer;
    rhi::GpuBuffer m_postClusterStateBuffer;

    rhi::GpuBuffer m_visibleClustersBuffer;
    rhi::GpuBuffer m_hwDrawIndirectBuffer;
    rhi::GpuBuffer m_swDispatchIndirectBuffer;
    rhi::GpuBuffer m_postHwDrawIndirectBuffer;
    rhi::GpuBuffer m_postSwDispatchIndirectBuffer;

    rhi::GpuBuffer m_cullingCountersBuffer;
    std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight> m_statsReadbackBuffers;
    std::array<bool, rhi::SwapChain::kMaxFramesInFlight> m_slotHasStats{};

    // Resolution-dependent resources
    rhi::GpuBuffer m_visBuffer64;
    rhi::GpuImage m_outputImage;
    std::array<rhi::GpuImage, 2> m_hzbImages;
    VkSampler m_hzbSampler = VK_NULL_HANDLE;
    uint32_t m_hzbMipCount = 1;
    uint32_t m_hzbHistoryIndex = 0;
    bool m_hzbHistoryValid = false;

    // Descriptor pool & layouts
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;

    VkDescriptorSetLayout m_cullInitSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_instCullSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_bvhCullSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_clusterCullSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_clearSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_hwRasterSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_swRasterSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_hzbBuildSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_resolveSetLayout = VK_NULL_HANDLE;

    VkDescriptorSet m_cullInitSet = VK_NULL_HANDLE;
    std::array<std::array<VkDescriptorSet, 2>, rhi::SwapChain::kMaxFramesInFlight> m_instCullSets{};
    std::array<std::array<std::array<VkDescriptorSet, 2>, 2>, rhi::SwapChain::kMaxFramesInFlight> m_mainBvhCullSets{};
    std::array<std::array<std::array<VkDescriptorSet, 2>, 2>, rhi::SwapChain::kMaxFramesInFlight> m_postBvhCullSets{};
    std::array<std::array<VkDescriptorSet, 2>, rhi::SwapChain::kMaxFramesInFlight> m_mainClusterCullSets{};
    std::array<std::array<VkDescriptorSet, 2>, rhi::SwapChain::kMaxFramesInFlight> m_postClusterCullSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_clearSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_hwRasterSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_swRasterSets{};
    std::array<std::array<VkDescriptorSet, kMaxHzbMips>, 2> m_hzbBuildSets{};
    std::array<std::array<VkDescriptorSet, 2>, rhi::SwapChain::kMaxFramesInFlight> m_resolveSets{};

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

    VkPipelineLayout m_hzbBuildPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_hzbBuildPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_resolvePipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_resolvePipeline = VK_NULL_HANDLE;

    RendererStats m_stats{};
};

} // namespace nanite
