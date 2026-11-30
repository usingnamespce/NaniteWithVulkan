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

struct ClusterRef {
    uint32_t pageIndex = 0;
    uint32_t clusterIndexInPage = 0;
    uint32_t mipLevel = 0;
};

} // namespace nanite
