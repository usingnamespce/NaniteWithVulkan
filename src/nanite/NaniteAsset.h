#pragma once

#include "nanite/NaniteTypes.h"
#include "rhi/GpuBuffer.h"
#include "rhi/VulkanContext.h"

#include <glm/glm.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace nanite {

class NaniteAsset {
public:
    // Loads a single-file .nanitemesh v1 container (80-byte header + BVH + ClusterPageData).
    void LoadFromFile(const std::string& naniteMeshPath);
    void UploadToGpu(const rhi::VulkanContext& ctx);
    void DestroyGpuResources();

    const rhi::GpuBuffer& HierarchyBuffer() const { return m_hierarchyBuffer; }
    const rhi::GpuBuffer& ClusterPageBuffer() const { return m_clusterPageBuffer; }

    glm::vec3 LocalBoundsMin() const { return m_localBoundsMin; }
    glm::vec3 LocalBoundsMax() const { return m_localBoundsMax; }
    glm::vec3 LocalBoundsCenter() const { return m_localBoundsCenter; }
    glm::vec3 LocalBoundsExtent() const { return m_localBoundsExtent; }
    float LocalBoundsRadius() const { return m_localBoundsRadius; }
    bool IsCcwOutward() const { return m_isCcwOutward; }
    bool NeedsFlipX() const { return m_needsFlipX; }
    uint32_t NumNodes() const { return m_header.nodeCount; }
    uint32_t MaxBvhDepth() const { return m_header.maxBvhDepth; }
    uint32_t TotalClusters() const { return m_header.clusterCount; }
    uint32_t PageCount() const { return m_header.pageCount; }

private:
    std::vector<uint8_t> m_fileBytes;
    NaniteFileHeader m_header{};

    rhi::GpuBuffer m_hierarchyBuffer;
    rhi::GpuBuffer m_clusterPageBuffer;

    glm::vec3 m_localBoundsMin{ -1.0f };
    glm::vec3 m_localBoundsMax{ 1.0f };
    glm::vec3 m_localBoundsCenter{ 0.0f };
    glm::vec3 m_localBoundsExtent{ 1.0f };
    float m_localBoundsRadius = 1.0f;
    bool m_isCcwOutward = true;
    bool m_needsFlipX = false;
};

} // namespace nanite
