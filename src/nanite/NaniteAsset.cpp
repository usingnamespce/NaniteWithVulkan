#include "nanite/NaniteAsset.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace nanite {

namespace {

constexpr uint32_t kHierarchyNodeSizeBytes = 208; // 4 children * 13 uint32s * 4 bytes
constexpr uint32_t kNodeStrideU32 = kHierarchyNodeSizeBytes / sizeof(uint32_t); // 52
constexpr uint32_t kMaxClustersPerGroupBits = 9;
constexpr uint32_t kMaxGroupPartsBits = 5;

uint32_t BitFieldExtractU32(uint32_t data, uint32_t size, uint32_t offset) {
    return (data >> offset) & ((1u << size) - 1u);
}

std::vector<uint8_t> ReadBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open Nanite asset file: " + path);
    }
    const size_t size = static_cast<size_t>(file.tellg());
    if (size == 0) {
        throw std::runtime_error("Nanite asset file is empty: " + path);
    }
    std::vector<uint8_t> bytes(size);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    return bytes;
}

} // namespace

void NaniteAsset::LoadFromFiles(const std::string& bvhPath, const std::string& meshPath) {
    m_bvhBytes = ReadBinaryFile(bvhPath);
    m_meshBytes = ReadBinaryFile(meshPath);

    if (m_bvhBytes.size() % kHierarchyNodeSizeBytes != 0) {
        throw std::runtime_error("Unexpected BVH file size (not multiple of 208 bytes).");
    }
    m_numNodes = static_cast<uint32_t>(m_bvhBytes.size() / kHierarchyNodeSizeBytes);

    if (m_meshBytes.size() < sizeof(uint32_t)) {
        throw std::runtime_error("Invalid NaniteMesh file.");
    }
    std::memcpy(&m_pageCount, m_meshBytes.data(), sizeof(uint32_t));

    ParseBvhMetadata();

    std::cout << "[NaniteAsset] Loaded BVH (" << m_numNodes << " nodes, maxDepth=" << m_maxBvhDepth
              << ", " << m_totalClusters << " clusters across " << m_availableMipLevels.size()
              << " mip levels) & Mesh (" << m_pageCount << " pages, "
              << m_meshBytes.size() << " bytes)\n";
}

uint32_t NaniteAsset::ComputeBvhDepth(uint32_t nodeIdx, uint32_t depth) const {
    if (nodeIdx >= m_numNodes) {
        return depth;
    }
    const auto* rawU32 = reinterpret_cast<const uint32_t*>(m_bvhBytes.data());
    const uint32_t base = nodeIdx * kNodeStrideU32;
    uint32_t maxD = depth;
    for (uint32_t childIdx = 0; childIdx < 4; ++childIdx) {
        const uint32_t misc2 = rawU32[base + 48 + childIdx];
        const bool enabled = (misc2 != 0u);
        const bool isLeaf = (misc2 != 0xFFFFFFFFu);
        if (enabled && !isLeaf) {
            const uint32_t childNode = rawU32[base + 32 + childIdx * 4 + 3];
            maxD = std::max(maxD, ComputeBvhDepth(childNode, depth + 1));
        }
    }
    return maxD;
}

void NaniteAsset::ParseBvhMetadata() {
    m_clustersByMip.clear();
    m_availableMipLevels.clear();
    m_totalClusters = 0;

    glm::vec3 minB(std::numeric_limits<float>::max());
    glm::vec3 maxB(std::numeric_limits<float>::lowest());

    const auto* rawU32 = reinterpret_cast<const uint32_t*>(m_bvhBytes.data());

    for (uint32_t nodeIdx = 0; nodeIdx < m_numNodes; ++nodeIdx) {
        const uint32_t base = nodeIdx * kNodeStrideU32;
        for (uint32_t childIdx = 0; childIdx < 4; ++childIdx) {
            const uint32_t misc2 = rawU32[base + 48 + childIdx];
            const bool enabled = (misc2 != 0u);
            const bool isLeaf = (misc2 != 0xFFFFFFFFu);
            if (!enabled || !isLeaf) {
                continue;
            }

            glm::vec3 boxCenter{};
            glm::vec3 boxExtent{};
            std::memcpy(&boxCenter, &rawU32[base + 16 + childIdx * 4], sizeof(glm::vec3));
            std::memcpy(&boxExtent, &rawU32[base + 32 + childIdx * 4], sizeof(glm::vec3));
            minB = glm::min(minB, boxCenter - boxExtent);
            maxB = glm::max(maxB, boxCenter + boxExtent);

            const uint32_t childStartRef = rawU32[base + 32 + childIdx * 4 + 3];
            const uint32_t numChildren = BitFieldExtractU32(misc2, kMaxClustersPerGroupBits, 0);
            const uint32_t mipLevel = BitFieldExtractU32(misc2, kMaxGroupPartsBits, kMaxClustersPerGroupBits);

            const uint32_t pageIndex = childStartRef >> 8;
            const uint32_t clusterOffsetInPage = childStartRef & 0xFFu;

            auto& list = m_clustersByMip[mipLevel];
            for (uint32_t c = 0; c < numChildren; ++c) {
                list.push_back(ClusterRef{ pageIndex, clusterOffsetInPage + c, mipLevel });
                ++m_totalClusters;
            }
        }
    }

    for (const auto& [mip, _] : m_clustersByMip) {
        m_availableMipLevels.push_back(mip);
    }

    m_maxBvhDepth = (m_numNodes > 0) ? ComputeBvhDepth(0, 0) : 0;

    m_localBoundsCenter = 0.5f * (minB + maxB);
    m_localBoundsExtent = 0.5f * (maxB - minB);
    m_localBoundsRadius = glm::length(m_localBoundsExtent);
}

void NaniteAsset::UploadToGpu(const rhi::VulkanContext& ctx) {
    m_hierarchyBuffer.InitDeviceLocal(
        ctx,
        m_bvhBytes.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        m_bvhBytes.data(),
        "HierarchyBuffer");

    m_clusterPageBuffer.InitDeviceLocal(
        ctx,
        m_meshBytes.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        m_meshBytes.data(),
        "ClusterPageData");
}

void NaniteAsset::DestroyGpuResources() {
    m_hierarchyBuffer.Destroy();
    m_clusterPageBuffer.Destroy();
}

const std::vector<ClusterRef>& NaniteAsset::ClustersForMip(uint32_t mipLevel) const {
    static const std::vector<ClusterRef> kEmpty;
    auto it = m_clustersByMip.find(mipLevel);
    return (it != m_clustersByMip.end()) ? it->second : kEmpty;
}

} // namespace nanite
