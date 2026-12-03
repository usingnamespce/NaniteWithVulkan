#pragma once

#include "Camera.h"
#include <glm/glm.hpp>
#include <array>
#include <cstdint>

struct alignas(16) ViewConstants {
    glm::mat4 proj{ 1.0f };
    glm::mat4 view{ 1.0f };
    glm::mat4 viewProj{ 1.0f };
    glm::mat4 prevViewProj{ 1.0f };
    glm::mat4 invViewProj{ 1.0f };

    glm::vec4 cameraPosWS{ 0.0f };    // xyz = pos, w = lodScale
    glm::vec4 viewForwardWS{ 0.0f };  // xyz = forward, w = lodScaleHW
    glm::vec4 viewRect{ 0.0f };       // width, height, 1/width, 1/height
    glm::vec4 nearFar{ 0.0f };        // zNear, zFar, float(frameIndex), float(debugViewMode)

    glm::vec4 frustumPlanes[6]{};     // xyz = inward normal, w = d
};

enum class DebugViewMode : int {
    Lit = 0,
    Clusters,
    Triangles,
    Instances,
    HWRvsSWR,
    LODLevel,
    DepthHZB,
    Overdraw,
    Count
};

class ViewState {
public:
    void Update(const Camera& camera, uint32_t width, uint32_t height, uint32_t frameIndex);

    void SetFreezeCulling(bool freeze);
    bool IsCullingFrozen() const { return m_freezeCulling; }
    void ToggleFreezeCulling() { SetFreezeCulling(!m_freezeCulling); }

    void ResetHistory() { m_hasHistory = false; }

    const ViewConstants& RenderConstants() const { return m_renderConstants; }
    const ViewConstants& CullingConstants() const { return m_freezeCulling ? m_frozenCullingConstants : m_renderConstants; }

    float zNear = 1.0f;
    float zFar = 20000.0f;
    float lodErrorThresholdPixels = 10.0f;
    float hwRasterEdgePixels = 32.0f;
    DebugViewMode debugViewMode = DebugViewMode::Clusters;

private:
    static glm::mat4 MakeReversedZPerspective(float fovYRadians, float aspect, float zNear, float zFar);
    static void ExtractFrustumPlanesReversedZ(const glm::mat4& viewProj, glm::vec4 outPlanes[6]);

    ViewConstants m_renderConstants{};
    ViewConstants m_frozenCullingConstants{};
    glm::mat4 m_prevViewProj{ 1.0f };
    bool m_hasHistory = false;
    bool m_freezeCulling = false;
};
