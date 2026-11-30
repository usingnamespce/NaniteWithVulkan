#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_shader_atomic_int64 : require

#include "common.glsl"

layout(set = 0, binding = 0, std140) uniform ViewUBO
{
    ViewConstantsData uView;
};

layout(set = 0, binding = 4, std430) buffer VisBuffer64SSBO
{
    uint64_t data[];
} uVisBuffer64;

layout(location = 0) flat in uvec2 vVisData; // x = visibleClusterIndex, y = triangleIndex

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    ivec2 resolution = ivec2(uView.viewRect.xy);
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, resolution)))
    {
        return;
    }

    // Reversed-Z: depth in [0, 1], nearer fragments have LARGER z -> atomicMax
    uint depthBits = floatBitsToUint(gl_FragCoord.z);
    uint payload = ((vVisData.x + 1u) << 7) | (vVisData.y & 0x7Fu);
    uint64_t packed = (uint64_t(depthBits) << 32) | uint64_t(payload);

    int pixelIndex = pixel.y * resolution.x + pixel.x;
    atomicMax(uVisBuffer64.data[pixelIndex], packed);
}
