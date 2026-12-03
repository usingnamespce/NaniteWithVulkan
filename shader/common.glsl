#ifndef NANITE_COMMON_GLSL
#define NANITE_COMMON_GLSL

#define NANITE_MAX_CLUSTERS_PER_GROUP_BITS 9u
#define NANITE_MAX_GROUP_PARTS_BITS        5u
#define NANITE_MAX_RESOURCE_PAGES_BITS     16u
#define NANITE_HIERARCHY_NODE_STRIDE_U32   52u // 208 bytes / 4

#define CULL_FLAG_FRUSTUM   1u
#define CULL_FLAG_LOD       2u
#define CULL_FLAG_FORCE_HW  4u
#define CULL_FLAG_HZB       8u
#define CULL_FLAG_POST_PASS 16u
#define CULL_FLAG_CCW       32u

#define CLUSTER_FLAG_SW     1u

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

struct NodeQueueItem
{
    uint instanceId;
    uint nodeIndex;
};

struct CandidateCluster
{
    uint instanceId;
    uint pageIndex;
    uint clusterIndexInPage;
    uint mipLevel;
};

struct QueueDispatchState
{
    uint groupX;
    uint groupY;
    uint groupZ;
    uint count;
};

struct CullingCounters
{
    uint visibleInstances;
    uint visitedNodes;
    uint candidateClusters;
    uint visibleClustersHW;
    uint visibleClustersSW;
    uint frustumCulledNodes;
    uint lodCulledNodes;
    uint mainOccludedInstances;
    uint mainOccludedNodes;
    uint mainOccludedClusters;
    uint postVisibleClustersHW;
    uint postVisibleClustersSW;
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

struct HierarchyNodeSlice
{
    vec4  lodBounds;
    vec3  boxBoundsCenter;
    vec3  boxBoundsExtent;
    float minLodError;
    float maxParentLodError;
    uint  childStartReference;
    uint  numChildren;
    uint  mipLevel;
    bool  bEnabled;
    bool  bLeaf;
};

uint BitFieldExtractU32(uint data, uint size, uint offset)
{
    size &= 31u;
    offset &= 31u;
    return (data >> offset) & ((1u << size) - 1u);
}

HierarchyNodeSlice UnpackHierarchyNodeSlice(uvec4 raw0, uvec4 raw1, uvec4 raw2, uint raw3)
{
    HierarchyNodeSlice slice;
    slice.lodBounds = uintBitsToFloat(raw0);
    slice.boxBoundsCenter = uintBitsToFloat(raw1.xyz);
    slice.boxBoundsExtent = uintBitsToFloat(raw2.xyz);

    vec2 errPair = unpackHalf2x16(raw1.w);
    slice.minLodError = errPair.x;
    slice.maxParentLodError = errPair.y;

    slice.childStartReference = raw2.w;
    slice.numChildren = BitFieldExtractU32(raw3, NANITE_MAX_CLUSTERS_PER_GROUP_BITS, 0u);
    slice.mipLevel = BitFieldExtractU32(raw3, NANITE_MAX_GROUP_PARTS_BITS, NANITE_MAX_CLUSTERS_PER_GROUP_BITS);
    slice.bEnabled = (raw3 != 0u);
    slice.bLeaf = (raw3 != 0xFFFFFFFFu);
    return slice;
}

float GetMatrixMaxScale(mat4 m)
{
    float sx = length(m[0].xyz);
    float sy = length(m[1].xyz);
    float sz = length(m[2].xyz);
    return max(sx, max(sy, sz));
}

bool IsBoxInFrustum(vec3 localCenter, vec3 localExtent, mat4 model, vec4 frustumPlanes[6])
{
    vec3 worldCenter = (model * vec4(localCenter, 1.0)).xyz;
    mat3 absM = mat3(abs(model[0].xyz), abs(model[1].xyz), abs(model[2].xyz));
    vec3 worldExtent = absM * localExtent;

    for (int i = 0; i < 6; ++i)
    {
        vec4 p = frustumPlanes[i];
        float r = dot(worldExtent, abs(p.xyz));
        float d = dot(p.xyz, worldCenter) + p.w;
        if (d + r < 0.0)
        {
            return false;
        }
    }
    return true;
}

bool IsSphereInFrustum(vec3 worldCenter, float worldRadius, vec4 frustumPlanes[6])
{
    for (int i = 0; i < 6; ++i)
    {
        vec4 p = frustumPlanes[i];
        if (dot(p.xyz, worldCenter) + p.w + worldRadius < 0.0)
        {
            return false;
        }
    }
    return true;
}

// Conservative Reversed-Z HZB occlusion test for a projected 8-corner AABB.
// Returns true ONLY when the box is strictly behind the farthest depth in its HZB footprint.
bool IsProjectedCornersOccludedByHZB(vec4 cornersClip[8], sampler2D hzbTex, vec2 hzbSize0, int maxMip)
{
    vec2 minUV = vec2(1.0);
    vec2 maxUV = vec2(0.0);
    float maxZ = 0.0; // Reversed-Z: larger Z is nearer

    for (int i = 0; i < 8; ++i)
    {
        vec4 c = cornersClip[i];
        // Any corner behind or on the near plane -> conservatively visible
        if (c.w <= 1e-4)
        {
            return false;
        }
        vec3 ndc = c.xyz / c.w;
        vec2 uv = ndc.xy * 0.5 + 0.5;
        minUV = min(minUV, uv);
        maxUV = max(maxUV, uv);
        maxZ = max(maxZ, ndc.z);
    }

    // Outside screen in previous/current HZB -> cannot prove occluded
    if (maxUV.x <= 0.0 || maxUV.y <= 0.0 || minUV.x >= 1.0 || minUV.y >= 1.0)
    {
        return false;
    }

    // Nearer than near plane -> conservatively visible
    if (maxZ >= 1.0)
    {
        return false;
    }

    minUV = clamp(minUV, vec2(0.0), vec2(1.0));
    maxUV = clamp(maxUV, vec2(0.0), vec2(1.0));

    vec2 rectPx = (maxUV - minUV) * hzbSize0;
    float maxDim = max(rectPx.x, rectPx.y);
    int mip = clamp(int(ceil(log2(max(maxDim, 1.0)))), 0, maxMip);

    ivec2 mipSize = textureSize(hzbTex, mip);
    ivec2 minT = clamp(ivec2(floor(minUV * vec2(mipSize))), ivec2(0), mipSize - ivec2(1));
    ivec2 maxT = clamp(ivec2(floor(maxUV * vec2(mipSize))), ivec2(0), mipSize - ivec2(1));

    if ((maxT.x - minT.x > 1 || maxT.y - minT.y > 1) && mip < maxMip)
    {
        mip += 1;
        mipSize = textureSize(hzbTex, mip);
        minT = clamp(ivec2(floor(minUV * vec2(mipSize))), ivec2(0), mipSize - ivec2(1));
        maxT = clamp(ivec2(floor(maxUV * vec2(mipSize))), ivec2(0), mipSize - ivec2(1));
    }

    // Sample all covered texels (at most 2x2) and take conservative MIN (farthest depth in Reversed-Z)
    float hzbMinZ = 1.0;
    for (int y = minT.y; y <= maxT.y; ++y)
    {
        for (int x = minT.x; x <= maxT.x; ++x)
        {
            hzbMinZ = min(hzbMinZ, texelFetch(hzbTex, ivec2(x, y), mip).r);
        }
    }

    return maxZ < hzbMinZ;
}

bool IsLocalBoxOccludedByHZB(vec3 localCenter, vec3 localExtent, mat4 model, mat4 vp,
                             sampler2D hzbTex, vec2 hzbSize0, int maxMip)
{
    mat4 mvp = vp * model;
    vec4 corners[8];
    corners[0] = mvp * vec4(localCenter + vec3(-localExtent.x, -localExtent.y, -localExtent.z), 1.0);
    corners[1] = mvp * vec4(localCenter + vec3( localExtent.x, -localExtent.y, -localExtent.z), 1.0);
    corners[2] = mvp * vec4(localCenter + vec3(-localExtent.x,  localExtent.y, -localExtent.z), 1.0);
    corners[3] = mvp * vec4(localCenter + vec3( localExtent.x,  localExtent.y, -localExtent.z), 1.0);
    corners[4] = mvp * vec4(localCenter + vec3(-localExtent.x, -localExtent.y,  localExtent.z), 1.0);
    corners[5] = mvp * vec4(localCenter + vec3( localExtent.x, -localExtent.y,  localExtent.z), 1.0);
    corners[6] = mvp * vec4(localCenter + vec3(-localExtent.x,  localExtent.y,  localExtent.z), 1.0);
    corners[7] = mvp * vec4(localCenter + vec3( localExtent.x,  localExtent.y,  localExtent.z), 1.0);
    return IsProjectedCornersOccludedByHZB(corners, hzbTex, hzbSize0, maxMip);
}

bool IsSphereOccludedByHZB(vec3 worldCenter, float worldRadius, mat4 vp,
                           sampler2D hzbTex, vec2 hzbSize0, int maxMip)
{
    vec3 r = vec3(worldRadius);
    vec4 corners[8];
    corners[0] = vp * vec4(worldCenter + vec3(-r.x, -r.y, -r.z), 1.0);
    corners[1] = vp * vec4(worldCenter + vec3( r.x, -r.y, -r.z), 1.0);
    corners[2] = vp * vec4(worldCenter + vec3(-r.x,  r.y, -r.z), 1.0);
    corners[3] = vp * vec4(worldCenter + vec3( r.x,  r.y, -r.z), 1.0);
    corners[4] = vp * vec4(worldCenter + vec3(-r.x, -r.y,  r.z), 1.0);
    corners[5] = vp * vec4(worldCenter + vec3( r.x, -r.y,  r.z), 1.0);
    corners[6] = vp * vec4(worldCenter + vec3(-r.x,  r.y,  r.z), 1.0);
    corners[7] = vp * vec4(worldCenter + vec3( r.x,  r.y,  r.z), 1.0);
    return IsProjectedCornersOccludedByHZB(corners, hzbTex, hzbSize0, maxMip);
}

// UE5 Nanite GetProjectedEdgeScales: returns vec2(minScale, maxScale) proportional to distance.
vec2 GetProjectedEdgeScales(vec4 sphereViewRel, vec3 viewForward, float zNear, bool isOrtho)
{
    if (isOrtho)
    {
        return vec2(1.0, 1.0);
    }

    vec3 center = sphereViewRel.xyz;
    float radius = sphereViewRel.w;

    float distSq = dot(center, center);
    if (distSq <= radius * radius)
    {
        return vec2(0.0, 0.0);
    }

    float z = dot(viewForward, center);
    if (z + radius <= zNear)
    {
        return vec2(0.0, 0.0);
    }

    float xSq = max(0.0, distSq - z * z);
    float x = sqrt(xSq);
    float distToT = sqrt(distSq - radius * radius);

    float invDistSq = 1.0 / distSq;
    float ty = (-radius * x + distToT * z) * invDistSq;
    float by = ( radius * x + distToT * z) * invDistSq;

    float minZ = max(z - radius, zNear);
    float maxZ = max(z + radius, zNear);
    return vec2(max(0.0, minZ * ty), max(0.0, maxZ * by));
}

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
