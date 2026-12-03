#include "nanite/NaniteAsset.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace nanite {

namespace {

constexpr uint32_t kHierarchyNodeSizeBytes = 208;

std::vector<uint8_t> ReadBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open Nanite asset file: " + path);
    }
    const size_t size = static_cast<size_t>(file.tellg());
    if (size < sizeof(NaniteFileHeader)) {
        throw std::runtime_error("Nanite asset file is too small: " + path);
    }
    std::vector<uint8_t> bytes(size);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    return bytes;
}

} // namespace

void NaniteAsset::LoadFromFile(const std::string& naniteMeshPath) {
    m_fileBytes = ReadBinaryFile(naniteMeshPath);
    std::memcpy(&m_header, m_fileBytes.data(), sizeof(NaniteFileHeader));

    if (m_header.magic != kNaniteFileMagic) {
        throw std::runtime_error("Invalid .nanitemesh magic (expected NANM v1 container): " + naniteMeshPath);
    }
    if (m_header.version != kNaniteFileVersion) {
        throw std::runtime_error("Unsupported .nanitemesh version: " + std::to_string(m_header.version));
    }
    if (m_header.nodeCount == 0 || m_header.pageCount == 0 ||
        m_header.bvhSizeBytes != m_header.nodeCount * kHierarchyNodeSizeBytes) {
        throw std::runtime_error("Corrupted .nanitemesh header counts/sizes: " + naniteMeshPath);
    }

    const size_t fileSize = m_fileBytes.size();
    if (static_cast<size_t>(m_header.bvhOffset) + m_header.bvhSizeBytes > fileSize ||
        static_cast<size_t>(m_header.pageDataOffset) + m_header.pageDataSizeBytes > fileSize) {
        throw std::runtime_error("Corrupted .nanitemesh section offsets exceed file size: " + naniteMeshPath);
    }

    m_localBoundsMin = glm::vec3(m_header.boundsMin[0], m_header.boundsMin[1], m_header.boundsMin[2]);
    m_localBoundsMax = glm::vec3(m_header.boundsMax[0], m_header.boundsMax[1], m_header.boundsMax[2]);
    m_localBoundsCenter = 0.5f * (m_localBoundsMin + m_localBoundsMax);
    m_localBoundsExtent = 0.5f * (m_localBoundsMax - m_localBoundsMin);
    m_localBoundsRadius = glm::length(m_localBoundsExtent);

    m_isCcwOutward = (m_header.flags & kNaniteFlagCcwOutward) != 0u;
    const float height = m_localBoundsMax.y - m_localBoundsMin.y;
    m_needsFlipX = (height > 1e-6f) && (m_localBoundsCenter.y < 0.0f) && (m_localBoundsMax.y < 0.2f * height);

    std::cout << "[NaniteAsset] Loaded v" << m_header.version << " container (" << naniteMeshPath << ", "
              << fileSize << " bytes): " << m_header.nodeCount << " BVH nodes (maxDepth="
              << m_header.maxBvhDepth << "), " << m_header.pageCount << " pages, "
              << m_header.clusterCount << " clusters, winding=" << (m_isCcwOutward ? "CCW" : "CW")
              << ", autoFlipX=" << (m_needsFlipX ? "yes" : "no") << "\n";
}

void NaniteAsset::UploadToGpu(const rhi::VulkanContext& ctx) {
    m_hierarchyBuffer.InitDeviceLocal(
        ctx,
        m_header.bvhSizeBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        m_fileBytes.data() + m_header.bvhOffset,
        "HierarchyBuffer");

    m_clusterPageBuffer.InitDeviceLocal(
        ctx,
        m_header.pageDataSizeBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        m_fileBytes.data() + m_header.pageDataOffset,
        "ClusterPageData");
}

void NaniteAsset::DestroyGpuResources() {
    m_hierarchyBuffer.Destroy();
    m_clusterPageBuffer.Destroy();
}

} // namespace nanite
