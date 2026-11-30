#pragma once

#include <glm/glm.hpp>
#include <cstdint>

namespace nanite {

// Matches std430 layout in shader/common.glsl
struct alignas(16) InstanceSceneData {
    glm::mat4 modelMatrix{ 1.0f };
    glm::mat4 invModelMatrix{ 1.0f };
    glm::vec4 localBoundsCenterRadius{ 0.0f }; // xyz = center, w = radius
    glm::vec4 localBoundsExtentRoot{ 0.0f };   // xyz = extent, w = uintBitsToFloat(bvhRootNodeIndex)
};

// 16-byte packed visible cluster entry shared by HWRasterize, SWRasterize, and VisBufferResolve
struct alignas(16) VisibleCluster {
    uint32_t instanceId = 0;
    uint32_t pageIndex = 0;
    uint32_t clusterIndexInPage = 0;
    uint32_t flags = 0; // bit 0: 0=HW, 1=SW; bits[8..15]: mipLevel
};

struct DrawIndirectCommand {
    uint32_t vertexCount = 384; // Max 128 triangles * 3 vertices per cluster
    uint32_t instanceCount = 0;
    uint32_t firstVertex = 0;
    uint32_t firstInstance = 0;
};

struct DispatchIndirectCommand {
    uint32_t x = 0;
    uint32_t y = 1;
    uint32_t z = 1;
};

struct QueueDispatchState {
    uint32_t groupX = 0;
    uint32_t groupY = 1;
    uint32_t groupZ = 1;
    uint32_t count = 0;
};

struct NodeQueueItem {
    uint32_t instanceId = 0;
    uint32_t nodeIndex = 0;
};

struct CandidateCluster {
    uint32_t instanceId = 0;
    uint32_t pageIndex = 0;
    uint32_t clusterIndexInPage = 0;
    uint32_t mipLevel = 0;
};

struct CullingCounters {
    uint32_t visibleInstances = 0;
    uint32_t visitedNodes = 0;
    uint32_t candidateClusters = 0;
    uint32_t visibleClustersHW = 0;
    uint32_t visibleClustersSW = 0;
    uint32_t frustumCulledNodes = 0;
    uint32_t lodCulledNodes = 0;
    uint32_t pad0 = 0;
};

struct CullingPushConstants {
    uint32_t instanceCount = 0;
    uint32_t flags = 0; // bit 0 = enableFrustumCull, bit 1 = enableLodCull
    uint32_t maxNodes = 0;
    uint32_t maxClusters = 0;
};

struct ClusterRef {
    uint32_t pageIndex = 0;
    uint32_t clusterIndexInPage = 0;
    uint32_t mipLevel = 0;
};

} // namespace nanite
