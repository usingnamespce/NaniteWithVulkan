#version 460
#extension GL_GOOGLE_include_directive : require

#include "common.glsl"

layout(set = 0, binding = 0, std140) uniform ViewUBO
{
    ViewConstantsData uView;
};

layout(set = 0, binding = 1, std430) readonly buffer InstanceSSBO
{
    InstanceSceneData instances[];
} uInstances;

layout(set = 0, binding = 2, std430) readonly buffer ClusterPageSSBO
{
    uint data[];
} uClusterPageData;

layout(set = 0, binding = 3, std430) readonly buffer VisibleClusterSSBO
{
    VisibleCluster clusters[];
} uVisibleClusters;

layout(location = 0) flat out uvec2 vVisData; // x = visibleClusterIndex, y = triangleIndex

ClusterInfo GetClusterInfo(uint pageIndex, uint clusterIndexInPage)
{
    ClusterInfo info;
    uint pageBaseOffset = uClusterPageData.data[1u + pageIndex] >> 2;
    uint clusterCountOnPage = uClusterPageData.data[pageBaseOffset];
    uint clusterBaseOffsetLocal = uClusterPageData.data[pageBaseOffset + 1u + clusterIndexInPage] >> 2;
    uint clusterBaseOffset = pageBaseOffset + 1u + clusterCountOnPage + clusterBaseOffsetLocal;

    info.baseOffset = clusterBaseOffset;
    info.indexOffsetLocal = uClusterPageData.data[clusterBaseOffset] >> 2;
    info.indexCount = uClusterPageData.data[clusterBaseOffset + 1u];

    uvec4 rawBounds = uvec4(
        uClusterPageData.data[clusterBaseOffset + 2u],
        uClusterPageData.data[clusterBaseOffset + 3u],
        uClusterPageData.data[clusterBaseOffset + 4u],
        uClusterPageData.data[clusterBaseOffset + 5u]
    );
    info.lodBounds = uintBitsToFloat(rawBounds);

    vec2 errEdge = unpackHalf2x16(uClusterPageData.data[clusterBaseOffset + 6u]);
    info.lodError = errEdge.x;
    info.edgeLength = errEdge.y;
    return info;
}

void main()
{
    uint visClusterIdx = uint(gl_InstanceIndex);
    uint vertexIdx = uint(gl_VertexIndex);

    VisibleCluster vc = uVisibleClusters.clusters[visClusterIdx];
    ClusterInfo cluster = GetClusterInfo(vc.pageIndex, vc.clusterIndexInPage);

    if (vertexIdx >= cluster.indexCount)
    {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        vVisData = uvec2(0u, 0u);
        return;
    }

    uint indexInCluster = uClusterPageData.data[cluster.baseOffset + cluster.indexOffsetLocal + vertexIdx];
    uint posOffset = cluster.baseOffset + 7u + indexInCluster * 3u;
    vec3 posMS = uintBitsToFloat(uvec3(
        uClusterPageData.data[posOffset + 0u],
        uClusterPageData.data[posOffset + 1u],
        uClusterPageData.data[posOffset + 2u]
    ));

    mat4 model = uInstances.instances[vc.instanceId].modelMatrix;
    vec4 posWS = model * vec4(posMS, 1.0);
    gl_Position = uView.viewProj * posWS;
    vVisData = uvec2(visClusterIdx, vertexIdx / 3u);
}
