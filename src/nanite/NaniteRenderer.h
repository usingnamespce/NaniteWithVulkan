#pragma once

#include "nanite/NaniteAsset.h"
#include "nanite/NaniteTypes.h"
#include "rhi/GpuBuffer.h"
#include "rhi/GpuImage.h"
#include "rhi/SwapChain.h"
#include "rhi/VulkanContext.h"

#include <array>
#include <cstdint>
#include <vector>

namespace nanite {

struct RendererStats {
    uint32_t instanceCount = 0;
    uint32_t visibleClustersHW = 0;
    uint32_t visibleClustersSW = 0;
    uint32_t maxTrianglesSubmitted = 0;
};

class NaniteRenderer {
public:
    NaniteRenderer() = default;
    ~NaniteRenderer();

    NaniteRenderer(const NaniteRenderer&) = delete;
    NaniteRenderer& operator=(const NaniteRenderer&) = delete;

    void Init(
        const rhi::VulkanContext& ctx,
        const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>& viewUbos,
        uint32_t width,
        uint32_t height);
    void Shutdown();

    void OnResize(uint32_t width, uint32_t height);
    void RebuildScene(int gridDim, uint32_t mipLevel);

    void RecordFrame(VkCommandBuffer cmd, uint32_t frameSlot, VkExtent2D extent);

    const rhi::GpuImage& OutputImage() const { return m_outputImage; }
    const RendererStats& Stats() const { return m_stats; }
    const std::vector<uint32_t>& AvailableMipLevels() const { return m_asset.AvailableMipLevels(); }

private:
    void CreatePipelines();
    void CreateResolutionResources(uint32_t width, uint32_t height);
    void UpdateDescriptors();

    const rhi::VulkanContext* m_ctx = nullptr;
    const std::array<rhi::GpuBuffer, rhi::SwapChain::kMaxFramesInFlight>* m_viewUbos = nullptr;

    NaniteAsset m_asset;

    // Scene & GPU-Driven buffers
    rhi::GpuBuffer m_instanceBuffer;
    rhi::GpuBuffer m_visibleClustersBuffer;
    rhi::GpuBuffer m_hwDrawIndirectBuffer;

    // Resolution-dependent resources
    rhi::GpuBuffer m_visBuffer64;
    rhi::GpuImage m_outputImage;

    // Descriptor pool & layouts
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;

    VkDescriptorSetLayout m_clearSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_hwRasterSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_resolveSetLayout = VK_NULL_HANDLE;

    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_clearSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_hwRasterSets{};
    std::array<VkDescriptorSet, rhi::SwapChain::kMaxFramesInFlight> m_resolveSets{};

    // Pipelines
    VkPipelineLayout m_clearPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_clearPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_hwRasterPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_hwRasterPipeline = VK_NULL_HANDLE;

    VkPipelineLayout m_resolvePipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_resolvePipeline = VK_NULL_HANDLE;

    RendererStats m_stats{};
};

} // namespace nanite
