#pragma once

#include <glm/glm.hpp>
#include <cstdint>
#include <string>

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
    uint32_t mainOccludedInstances = 0;
    uint32_t mainOccludedNodes = 0;
    uint32_t mainOccludedClusters = 0;
    uint32_t postVisibleClustersHW = 0;
    uint32_t postVisibleClustersSW = 0;
};

struct CullingPushConstants {
    uint32_t instanceCount = 0;
    uint32_t flags = 0; // bit0=Frustum, bit1=LOD, bit2=ForceHW, bit3=HZB, bit4=PostPass
    uint32_t maxNodes = 0;
    uint32_t maxClusters = 0;
    uint32_t hzbMaxMip = 0;
    uint32_t pad0 = 0;
};

struct HzbBuildPushConstants {
    int32_t mode = 0;      // 0 = extract Mip 0 from VisBuffer64, 1 = conservative min downsample
    int32_t dstWidth = 0;
    int32_t dstHeight = 0;
    int32_t srcWidth = 0;
    int32_t srcHeight = 0;
};

struct ResolvePushConstants {
    int32_t hzbPreviewMip = -1; // -1 = VisBuffer depth, >= 0 = HZB mip preview
};

struct ClusterRef {
    uint32_t pageIndex = 0;
    uint32_t clusterIndexInPage = 0;
    uint32_t mipLevel = 0;
};

struct NaniteFileHeader {
    uint32_t magic = 0;             // 0x4D4E414E ("NANM")
    uint32_t version = 0;           // 1
    uint32_t flags = 0;             // bit 0: 1 = CCW outward, 0 = CW outward
    uint32_t maxBvhDepth = 0;

    uint32_t bvhOffset = 0;         // 80
    uint32_t bvhSizeBytes = 0;      // nodeCount * 208
    uint32_t pageDataOffset = 0;    // 80 + bvhSizeBytes
    uint32_t pageDataSizeBytes = 0;

    uint32_t nodeCount = 0;
    uint32_t pageCount = 0;
    uint32_t clusterCount = 0;
    uint32_t reserved0 = 0;

    float boundsMin[3]{};
    uint32_t reserved1 = 0;
    float boundsMax[3]{};
    uint32_t reserved2 = 0;
};
static_assert(sizeof(NaniteFileHeader) == 80, "NaniteFileHeader must be 80 bytes");

constexpr uint32_t kNaniteFileMagic = 0x4D4E414Eu;
constexpr uint32_t kNaniteFileVersion = 1u;
constexpr uint32_t kNaniteFlagCcwOutward = 1u << 0;

struct MeshLoadOptions {
    std::string meshPath = "resource/bun.nanitemesh";
    int initialGridDim = 5;
    int flipXOverride = -1; // -1 = auto, 0 = false, 1 = true
    int ccwOverride = -1;   // -1 = auto, 0 = CW, 1 = CCW
};

} // namespace nanite
