# NaniteWithVulkan 架构设计与开发计划

## 1. 项目目标与架构设计原则

**NaniteWithVulkan** 是一个基于 **Vulkan 1.3** 从 0 到 1 实现 UE5 风格 **Nanite GPU-Driven 虚拟几何体渲染管线**的工程项目。

### 核心设计原则

- **现代 Vulkan 1.3 轻量模块化底座**：
  - 使用 **CMake + C++20 + GLFW + GLM + Dear ImGui**，配合离线 GLSL -> SPIR-V 自动编译（`glslangValidator`）。
  - 采用 **Dynamic Rendering**（零附件 `HWRasterize` 与 ImGui 叠加）与 **Synchronization2**（`vkCmdPipelineBarrier2`），单帧单 CommandBuffer 录制、Frames-in-Flight 双缓冲同步，严格释放无资源泄漏。
  - 按职责拆分为轻量的 RHI 模块（`VulkanContext`、`SwapChain`、`GpuBuffer`、`GpuImage`、`BarrierHelper`、`PipelineHelper`），区分 `DEVICE_LOCAL` 显存与 Staging 上传，内置 `VK_EXT_debug_utils` 命名与事件标记，便于配合 RenderDoc 逐 Pass 调试。
- **面向 Buffer-centric GPU-Driven 的显式编排**：
  - Nanite 管线 80% 以上的核心数据流与同步发生在 **SSBO 与 Indirect Buffer**（节点队列、候选 Cluster 队列、可见 Cluster 列表、Indirect Draw/Dispatch 参数、`VisBuffer64`）之间。
  - 采用显式 Pass 编排 + 统一 `BarrierHelper`（封装 `CmdBufferBarrier` 与 `CmdImageBarrier`），配合预分配的乒乓 Descriptor Sets，实现零每帧分配、清晰易排查的帧内调度。
- **零硬编码与完备调试基建**：
  - 所有分辨率、近远平面、视锥 6 平面、LOD 阈值均通过统一 UBO（`ViewConstants`）动态传入，窗口缩放自动重建分辨率相关资源（`VisBuffer64`、`HZB`、`OutputImage`）。
  - 内置 **双 UBO 分离（`RenderViewUBO` vs `CullingViewUBO`）** 支持 **冻结剔除相机（Freeze Culling Camera）**，以及零停顿双缓冲 GPU 统计回读与多种实时 Debug 视图。

---

## 2. 管线总体架构

一帧内的 GPU-Driven 执行流如下：

```mermaid
flowchart TD
    A["InitAndClear<br/>清零 VisBuffer64 / Main & Post 队列 / Indirect Args / Counters"] --> B["Main Pass: Instance & BVH Culling<br/>视锥剔除 + LOD 判定 + PrevHZB 遮挡测试"]
    B -->|被 PrevHZB 遮挡| P1["Post Occluded Queues<br/>(供 Post Pass 复查)"]
    B -->|可见叶节点 Cluster| C["Main Pass: Cluster Cull & HW/SW Split<br/>球体视锥 + 精确 LOD + PrevHZB + 边长分流"]
    C -->|大三角形 / 跨近平面| D1["Main HW Rasterize<br/>(Dynamic Rendering + vkCmdDrawIndirect)"]
    C -->|微多边形小三角形| D2["Main SW Rasterize<br/>(Compute 128 + vkCmdDispatchIndirect)"]
    D1 --> E["VisBuffer64<br/>(Reversed-Z 64-bit atomicMax)"]
    D2 --> E
    E --> F["Build Main HZB<br/>提取本帧深度并生成非 2 的幂保守 min 金字塔"]
    F --> G["Post Pass: Occluded BVH & Cluster Recull<br/>用本帧 Main HZB 重新测试 Post 队列"]
    P1 --> G
    G -->|本帧新露出可见| H["Post HW + SW Rasterize<br/>无覆盖追加补画至同一个 VisBuffer64"]
    H --> E2["完整 VisBuffer64"]
    E2 --> I["Build Final HZB<br/>更新完整 HZB 并与 PrevHZB 乒乓交换"]
    E2 --> J["VisBuffer Resolve & Debug Views / Shading<br/>解码 VisBuffer64 -> OutputImage"]
    J --> K["Blit to SwapChain + ImGui Overlay"]
```

### 核心数据约定

1. **深度约定**：全管线采用 **Reversed-Z**（近平面 `1.0`，远平面 `0.0`），深度写入与比较统一使用 64 位 `atomicMax`（空背景清零为 `0ul`）。
2. **标准 `VisBuffer64` 像素编码（64-bit `uint64_t`）**：
   - 高 32 位：`floatBitsToUint(Depth)`（Reversed-Z 深度）。
   - 低 32 位：`((VisibleClusterIndex + 1u) << 7) | (TriangleIndex & 0x7Fu)`
     - `VisibleClusterIndex`（25 bit，单帧最多支持 3,300 万可见 Cluster，`0` 表示背景无效像素）
     - `TriangleIndex`（7 bit，支持单 Cluster 最多 128 个三角形）
3. **双端 `VisibleClusters` 缓冲布局**：
   - `VisibleCluster` 记录 `{ instanceId, pageIndex, clusterIndexInPage, flags }`（16 字节，其中 `flags` bit 0 区分 HW/SW，bits 8..15 记录 Mip Level）。
   - **HW 可见 Cluster** 从缓冲区头部 `0` 向上写入（Post HW 紧接 Main HW 之后通过 `firstInstance = mainHW` 绘制）；
   - **SW 可见 Cluster** 从缓冲区尾部 `maxClusters - 1` 向下写入（Post SW 紧接 Main SW 之后继续向下增长）；
   - HW / SW 与 Main / Post 共用同一编码与同一 `VisBuffer64`，无覆写冲突。

---

## 3. 分阶段开发状态与规划

### ✅ Phase 0：Vulkan 1.3 模块化框架与调试基建（已完成）

- **工程构建**：[CMakeLists.txt](./CMakeLists.txt) 生成 VS2022 x64 工程，自动定位 Vulkan SDK 1.3+ / GLFW / GLM，集成 ImGui 静态库与 `CompileShaders` 离线 SPIR-V 自动编译目标。
- **RHI 封装 (`src/rhi/`)**：
  - `VulkanContext`：启用 `dynamicRendering`、`synchronization2`、`shaderInt64`、`shaderBufferInt64Atomics`、`fragmentStoresAndAtomics`、`drawIndirectFirstInstance`、`shaderStorageImageExtendedFormats`，提供 `SetObjectName` 与 `SCOPED_GPU_EVENT`。
  - `SwapChain`：双缓冲 Frames-in-Flight 同步原语、Resize 重建与最小化保护。
  - `GpuBuffer` / `GpuImage`：支持 `DEVICE_LOCAL` Staging 上传、持久映射 UBO/回读缓冲，以及带逐级 `mipViews[]` 的 2D 纹理。
  - `BarrierHelper` / `PipelineHelper`：基于 `vkCmdPipelineBarrier2` 封装 Buffer/Image Barrier，以及 Compute / Dynamic Rendering Graphics Pipeline 与 DescriptorSet 构建器。
- **应用层与交互**：`App` 主循环、`Camera` 自由漫游（`WASD`/`QE`/`Shift` + 鼠标）、`Tab` 键切换 UI/相机模式、`ViewState`（Reversed-Z 投影、视锥 6 平面提取、LODScale 计算与 `F` 键冻结剔除相机）、`ImGuiLayer` 调试面板与 `--frames N` 自动化冒烟测试参数。

---

### ✅ Phase 1：多实例场景、Reversed-Z 与标准 `VisBuffer64` 闭环（已完成）

- **资产加载与场景数据 (`src/nanite/`)**：
  - `NaniteAsset` 加载由 `BuildNaniteMesh` 导出的单文件 `.nanitemesh`（v1）容器，直接从 80 字节文件头 $O(1)$ 读取包围盒、BVH 最大深度与网格绕序（CW/CCW），并将 BVH 与 ClusterPageData 两段切片上传至 `DEVICE_LOCAL` SSBO（`HierarchyBuffer`、`ClusterPageData`）。
  - 引入 `InstanceSceneData` SSBO，支持多实例网格阵列（1×1 / 3×3 / 5×5 / 7×7 / 10×10 可实时切换），自动按最大边长归一化缩放、居中落地并适配绕序。
- **VisBuffer64 写入与基础解析**：
  - `visbuffer_clear.comp` 按动态分辨率清零 `VisBuffer64`。
  - `hw_rasterize.vert/.frag` 通过零附件 Dynamic Rendering + `vkCmdDrawIndirect` 光栅化（`VK_FRONT_FACE_CLOCKWISE` + 背面剔除），以 64-bit `atomicMax` 写入标准 `VisBuffer64`。
  - `visbuffer_resolve.comp` 解码 `VisBuffer64`，支持 **Clusters / Triangles / Instances / LOD Level / Depth** 实时调试视图。

---

### ✅ Phase 2：GPU 并行 BVH 遍历、视锥剔除与无缝 LOD 选择（已完成）

- **全 GPU 并行剔除 (`local_size_x = 64`)**：
  - `culling_init.comp` 每帧重置队列状态、Indirect 参数与统计计数器。
  - `instance_cull.comp` 执行实例级世界空间 AABB 视锥 6 平面剔除，将可见实例根节点压入 `NodeQueue[0]`。
  - `bvh_node_cull.comp` 按 `NaniteAsset::MaxBvhDepth()` 动态循环，使用乒乓队列与 `vkCmdDispatchIndirect` 逐层并行遍历；**对内部节点与叶节点统一执行视锥剔除与 `ShouldVisitChild(MaxParentLODError)` 剪枝**，内部子节点压入下一层队列，叶节点展开写入 `CandidateClusters`。
  - `cluster_cull.comp` 通过 `vkCmdDispatchIndirect` 执行 Cluster 球体视锥剔除与无缝 LOD 终止判定（`lodError == 0 || ProjectedEdgeScale > lodError * lodScale`）。
- **调试与统计**：
  - 接入 `RenderViewUBO` 与 `CullingViewUBO` 双 UBO 分离，支持按 `F` 冻结剔除相机后自由飞行检视视锥裁剪与 LOD 过渡。
  - 双缓冲零停顿 GPU 统计回读（`StatsReadback`），ImGui 实时展示可见实例、访问/剪枝节点、候选与可见 Cluster 数量，并提供 `Enable Frustum Culling` / `Enable LOD Culling` A/B 开关。

---

### ✅ Phase 3：HW / SW 混合光栅化管线（已完成）

- **HW / SW 自动分流 (`cluster_cull.comp`)**：
  - 根据 `ProjectedEdgeScale` 与 `abs(edgeLength) * lodScaleHW` 判断微多边形 Cluster，跨近平面或相机位于包围球内时强制回退 HW。
  - 采用双端 `VisibleClusters` 布局分别累加 `HWDrawIndirectArgs` 与 `SWDispatchIndirectArgs`。
- **Compute 软件光栅化器 (`sw_rasterize.comp`)**：
  - `local_size_x = 128`（1 Workgroup = 1 Cluster），使用 `shared vec4 sScreenPos[256]` 协作缓存屏幕空间顶点。
  - 内置 `clip.w <= 0` 安全保护、CW 背面与退化三角形剔除、视口裁剪、**Sub-pixel 亚像素剔除**、Top-Left 填充规则与增量式 Edge Function，以 64-bit `atomicMax` 写入同一个 `VisBuffer64`。
- **可视化与对比**：启用 **`HWR vs SWR`** 视图（HW 绿 / SW 蓝）与 ImGui **`Force All HW (A/B)`** 对比开关。

---

### ✅ Phase 4：Two-Pass HZB 遮挡剔除（已完成）

- **保守 Reversed-Z HZB 金字塔 (`hzb_build.comp`)**：
  - 维护 `m_hzbImages[2]`（`R32_SFLOAT`，全 Mip 链）乒乓历史对，Resize 或场景重建时自动重建并重置历史有效标志。
  - Mode 0 从 `VisBuffer64` 高 32 位提取 Mip 0；Mode 1 逐级取区域 **`min`（最远深度）** 归约，奇数源尺寸自动扩展至 3×3 保证任意非 2 的幂分辨率严格保守。
- **Two-Pass 遮挡剔除与零闪烁补画**：
  - **Main Pass**：`instance_cull` / `bvh_node_cull` / `cluster_cull` 基于 `PrevHZB` + `prevViewProj` 执行保守 8 角点投影遮挡测试；被遮挡的实例、节点与 Cluster 写入 `PostNodeQueue` / `PostCandidateClusters`，可见 Cluster 先行完成 Main HW + SW 光栅化。
  - **Build Main HZB -> Post Pass**：基于 Main `VisBuffer64` 构建 `MainHZB`；Post Pass 使用 `MainHZB` + `currViewProj` 复查被遮挡队列，本帧新露出的 Cluster 无覆盖追加到 `VisibleClusters` 并执行 Post HW + SW 补画，最后构建 `FinalHZB` 供下一帧使用。
  - **冻结相机 HZB 保护**：冻结剔除相机 (`F`) 时保留冻结帧的 `PrevHZB` 不被观察视角覆写，便于飞至遮挡物后方检验遮挡效果。
- **可视化与统计**：`Depth / HZB` 视图支持 **`HZB Preview Mip`** 逐级预览；ImGui 提供 `Enable Two-Pass HZB Occlusion` 开关与 Main 遮挡 / Post 补画实时统计。

---

### ⏳ Phase 5：VisBuffer 延迟解析着色与完备可视化体系（待开发 / 暂停）

- **VisBuffer Resolve 与属性重建**：在全屏 Resolve Shader 中解码 `VisBuffer64` -> 读取三角形三顶点 -> 计算精确的 **透视校正重心坐标 $(\lambda_0, \lambda_1, \lambda_2)$** 及其屏幕空间偏导数（`ddx/ddy`）。
- **几何法线与光照着色**：计算世界空间面法线（或接入扩展顶点属性），实现方向光 + 半球环境光 + Blinn-Phong / 简化 PBR 的 **`Lit`** 正常光照视图。
- **Overdraw 热力图**：新增 `R32_UINT` 原子计数 Buffer，在 HW/SW 写像素时 `atomicAdd(1)`，直观量化 Two-Pass HZB 遮挡剔除的 Overdraw 收益。

---

### 🔭 Phase 6（可选进阶方向）

1. **Persistent Threads 单 Pass BVH 遍历**：将 Multi-Pass Indirect Dispatch BVH 升级为单 Dispatch 持久线程工作窃取队列，消除层间 Barrier 开销。
2. **扩展离线 Nanite 资产属性**：在配套构建器 [BuildNaniteMesh](https://github.com/usingnamespce/BuildNaniteMesh) 的单文件 `.nanitemesh` 容器基础上升级版本，支持法线、UV、切线与材质 ID。
3. **Tile-based 延迟材质着色（Material Classification）**：仿照 UE5 `EmitMaterialDepth` + Material Tile 分类与 Indirect Dispatch 多材质着色。
4. **虚拟几何体流式加载（Page Streaming）**：引入按需反馈缓冲，支持超大规模场景下的显存流式换页。
5. **Mesh Shader 硬件光栅化**：利用 `VK_EXT_mesh_shader` 进一步加速硬件光栅化路径。
