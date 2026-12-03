#pragma once

#include "nanite/NaniteTypes.h"
#include "rhi/GpuBuffer.h"
#include "rhi/VulkanContext.h"

#include <glm/glm.hpp>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace nanite {

class NaniteAsset {
public:
    void LoadFromFiles(const std::string& bvhPath, const std::string& meshPath);
    void UploadToGpu(const rhi::VulkanContext& ctx);
    void DestroyGpuResources();

    const rhi::GpuBuffer& HierarchyBuffer() const { return m_hierarchyBuffer; }
    const rhi::GpuBuffer& ClusterPageBuffer() const { return m_clusterPageBuffer; }

    const std::vector<uint32_t>& AvailableMipLevels() const { return m_availableMipLevels; }
    const std::vector<ClusterRef>& ClustersForMip(uint32_t mipLevel) const;

    glm::vec3 LocalBoundsMin() const { return m_localBoundsMin; }
    glm::vec3 LocalBoundsMax() const { return m_localBoundsMax; }
    glm::vec3 LocalBoundsCenter() const { return m_localBoundsCenter; }
    glm::vec3 LocalBoundsExtent() const { return m_localBoundsExtent; }
    float LocalBoundsRadius() const { return m_localBoundsRadius; }
    bool IsCcwOutward() const { return m_isCcwOutward; }
    bool NeedsFlipX() const { return m_needsFlipX; }
    uint32_t NumNodes() const { return m_numNodes; }
    uint32_t MaxBvhDepth() const { return m_maxBvhDepth; }
    uint32_t TotalClusters() const { return m_totalClusters; }
    uint32_t PageCount() const { return m_pageCount; }

private:
    void ParseBvhMetadata();
    void DetectWindingOrder();
    uint32_t ComputeBvhDepth(uint32_t nodeIdx, uint32_t depth) const;

    std::vector<uint8_t> m_bvhBytes;
    std::vector<uint8_t> m_meshBytes;

    rhi::GpuBuffer m_hierarchyBuffer;
    rhi::GpuBuffer m_clusterPageBuffer;

    uint32_t m_numNodes = 0;
    uint32_t m_maxBvhDepth = 0;
    uint32_t m_pageCount = 0;
    uint32_t m_totalClusters = 0;

    glm::vec3 m_localBoundsMin{ -1.0f };
    glm::vec3 m_localBoundsMax{ 1.0f };
    glm::vec3 m_localBoundsCenter{ 0.0f };
    glm::vec3 m_localBoundsExtent{ 1.0f };
    float m_localBoundsRadius = 1.0f;
    bool m_isCcwOutward = false;
    bool m_needsFlipX = false;

    std::vector<uint32_t> m_availableMipLevels;
    std::map<uint32_t, std::vector<ClusterRef>> m_clustersByMip;
};

} // namespace nanite
