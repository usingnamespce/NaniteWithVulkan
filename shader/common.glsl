#ifndef NANITE_COMMON_GLSL
#define NANITE_COMMON_GLSL

struct ViewConstantsData
{
    mat4 proj;
    mat4 view;
    mat4 viewProj;
    mat4 prevViewProj;
    mat4 invViewProj;

    vec4 cameraPosWS;    // xyz = camera world pos, w = lodScale
    vec4 viewForwardWS;  // xyz = camera forward dir, w = lodScaleHW
    vec4 viewRect;       // x = width, y = height, z = 1/width, w = 1/height
    vec4 nearFar;        // x = zNear, y = zFar, z = float(frameIndex), w = float(debugViewMode)

    vec4 frustumPlanes[6]; // xyz = normal (pointing inward), w = distance
};

struct InstanceSceneData
{
    mat4 modelMatrix;
    mat4 invModelMatrix;
    vec4 localBoundsCenterRadius; // xyz = center, w = radius
    vec4 localBoundsExtentRoot;   // xyz = extent, w = uintBitsToFloat(bvhRootNodeIndex)
};

struct VisibleCluster
{
    uint instanceId;
    uint pageIndex;
    uint clusterIndexInPage;
    uint flags; // bit 0: 0=HW, 1=SW; bits[8..15]: mipLevel
};

struct ClusterInfo
{
    uint  baseOffset;
    uint  indexOffsetLocal;
    uint  indexCount;
    vec4  lodBounds;
    float lodError;
    float edgeLength;
};

uint MurmurMix(uint h)
{
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

vec3 IntToColor(uint index)
{
    uint h = MurmurMix(index);
    vec3 c = vec3(
        float((h >>  0) & 255u),
        float((h >>  8) & 255u),
        float((h >> 16) & 255u)
    );
    return (c * (1.0 / 255.0)) * 0.78 + 0.18;
}

vec3 HeatmapColor(float t)
{
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.10, 0.25, 0.85);
    vec3 c1 = vec3(0.10, 0.80, 0.45);
    vec3 c2 = vec3(0.95, 0.85, 0.15);
    vec3 c3 = vec3(0.95, 0.20, 0.15);
    if (t < 0.333) return mix(c0, c1, t * 3.0);
    if (t < 0.666) return mix(c1, c2, (t - 0.333) * 3.0);
    return mix(c2, c3, (t - 0.666) * 3.0);
}

#endif // NANITE_COMMON_GLSL
