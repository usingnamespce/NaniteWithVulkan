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

#endif // NANITE_COMMON_GLSL
