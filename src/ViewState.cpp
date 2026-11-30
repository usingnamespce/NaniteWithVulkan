#include "ViewState.h"

#include <algorithm>
#include <cmath>

glm::mat4 ViewState::MakeReversedZPerspective(float fovYRadians, float aspect, float nearPlane, float farPlane) {
    const float f = 1.0f / std::tan(fovYRadians * 0.5f);
    glm::mat4 m(0.0f);
    m[0][0] = f / aspect;
    m[1][1] = -f; // Vulkan NDC Y points downward
    m[2][2] = nearPlane / (farPlane - nearPlane);
    m[2][3] = -1.0f;
    m[3][2] = (farPlane * nearPlane) / (farPlane - nearPlane);
    return m;
}

void ViewState::ExtractFrustumPlanesReversedZ(const glm::mat4& vp, glm::vec4 outPlanes[6]) {
    // Rows of column-major matrix vp
    const glm::vec4 r0(vp[0][0], vp[1][0], vp[2][0], vp[3][0]);
    const glm::vec4 r1(vp[0][1], vp[1][1], vp[2][1], vp[3][1]);
    const glm::vec4 r2(vp[0][2], vp[1][2], vp[2][2], vp[3][2]);
    const glm::vec4 r3(vp[0][3], vp[1][3], vp[2][3], vp[3][3]);

    outPlanes[0] = r3 + r0; // Left:   x >= -w
    outPlanes[1] = r3 - r0; // Right:  x <=  w
    outPlanes[2] = r3 + r1; // Bottom: y >= -w
    outPlanes[3] = r3 - r1; // Top:    y <=  w
    outPlanes[4] = r3 - r2; // Near:   z <=  w (Reversed-Z near = 1)
    outPlanes[5] = r2;      // Far:    z >=  0 (Reversed-Z far  = 0)

    for (int i = 0; i < 6; ++i) {
        const float len = glm::length(glm::vec3(outPlanes[i]));
        if (len > 1e-6f) {
            outPlanes[i] /= len;
        }
    }
}

void ViewState::Update(const Camera& camera, uint32_t width, uint32_t height, uint32_t frameIndex) {
    const float w = static_cast<float>(std::max(width, 1u));
    const float h = static_cast<float>(std::max(height, 1u));
    const float aspect = w / h;

    const glm::mat4 proj = MakeReversedZPerspective(glm::radians(camera.Zoom), aspect, zNear, zFar);
    const glm::mat4 view = camera.GetViewMatrix();
    const glm::mat4 vp = proj * view;

    if (!m_hasHistory) {
        m_prevViewProj = vp;
        m_hasHistory = true;
    }

    const float viewToPixels = 0.5f * std::abs(proj[1][1]) * h;
    const float lodScale = viewToPixels / std::max(lodErrorThresholdPixels, 0.01f);
    const float lodScaleHW = viewToPixels / std::max(hwRasterEdgePixels, 1.0f);

    m_renderConstants.proj = proj;
    m_renderConstants.view = view;
    m_renderConstants.viewProj = vp;
    m_renderConstants.prevViewProj = m_prevViewProj;
    m_renderConstants.invViewProj = glm::inverse(vp);
    m_renderConstants.cameraPosWS = glm::vec4(camera.Position, lodScale);
    m_renderConstants.viewForwardWS = glm::vec4(glm::normalize(camera.Front), lodScaleHW);
    m_renderConstants.viewRect = glm::vec4(w, h, 1.0f / w, 1.0f / h);
    m_renderConstants.nearFar = glm::vec4(zNear, zFar, static_cast<float>(frameIndex), static_cast<float>(static_cast<int>(debugViewMode)));

    ExtractFrustumPlanesReversedZ(vp, m_renderConstants.frustumPlanes);

    m_prevViewProj = vp;
}

void ViewState::SetFreezeCulling(bool freeze) {
    if (freeze && !m_freezeCulling) {
        m_frozenCullingConstants = m_renderConstants;
    }
    m_freezeCulling = freeze;
}
