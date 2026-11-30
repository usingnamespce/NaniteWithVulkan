# 从 0 到 1 实现完备 Nanite 渲染管线（Vulkan 1.3）开发计划

## 1. 背景与架构选型

本项目现有目录 `0001` ~ `0020` 展示了基于 Vulkan 搭建简易 Nanite 渲染流程的入门思路（如 UE5 BVH 数据解包、LOD 误差投影公式、VisBuffer64 基本概念）。但在复现一个**较为完备、结构清晰且贴近 UE5 真实架构的 Nanite 管线**时，原教程代码在底层框架和算法完整度上都存在明显局限。

### 1.1 底层框架选型结论（工作目录：`NaniteWithVulkan/`）

经过对原教程 `0001搭建好Vulkan项目` 与已有现代 Vulkan 项目 `F:\Project\Git\VulkanStudy` 的对比评估，确立以下架构原则：

- **放弃以 `0001` 为代码模板**：`0001` 的原生 Win32 窗口、旧式 `VkRenderPass/VkFramebuffer`、手写数学库以及每 Pass 阻塞 `vkWaitForFences` 的历史包袱过重；`0001` ~ `0020` 仅作为 **Nanite 数据格式（`mitsuba.bvh` / `mitsuba.nanitemesh`）与 UE5 投影公式的参考资料**。
- **采用现代 Vulkan 1.3 + GLFW + GLM + ImGui 轻量底座**：在 [NaniteWithVulkan](file:///f:/Project/NaniteInUE5.5.4WithVulkan/NaniteWithVulkan) 目录中已准备好 `Camera`（GLM）、`third_party/imgui`（GLFW + Vulkan 后端）与 `resource/` 资产，后续借鉴 `VulkanStudy` 的以下精华设计，**从零按模块做加法**（不复制其 `Renderer` 巨石类）：
  - **窗口与交互**：GLFW 窗口、最小化/Resize 保护、`Tab` 键切换“相机漫游 / ImGui UI”模式。
  - **Vulkan 1.3 核心特性**：Dynamic Rendering（极大简化零附件 `HWRasterize` 与 ImGui Overlay）、显式单 CommandBuffer 录制 + Pipeline Barrier。
  - **Hi-Z 与历史缓冲思路**：借鉴 `VulkanStudy` 的非 2 的幂保守降采样（奇数宽高多采第 3 行/列）、单级 `MipView` 与 `HistoryPair`（`PrevHZB` / `CurrHZB` 乒乓交换 + Resize 自动失效）。
- **不引入 UFG RenderGraph 图编译器**：Nanite 是一套高度 **Buffer-centric（SSBO + Indirect Buffer）** 且拓扑固定的管线，80% 以上的同步是 `VkBufferMemoryBarrier`（Compute Write -> Indirect / Vertex / Fragment Atomic），而非 `VkImageMemoryBarrier`。因此采用**显式 Pass 编排 + 轻量 `BarrierHelper`（统一封装 Buffer/Image Barrier）**，结构更直白，也更利于配合 **RenderDoc MCP** 逐 Pass 排查 GPU 队列与 Indirect 参数。

### 1.2 原教程 (`0001` ~ `0020`) 主要不足与本计划改进目标

| 维度 | 原教程实现现状 | 本计划改进目标 |
| :--- | :--- | :--- |
| **工程与 Vulkan 架构** | Win32 + 旧 RenderPass；每 Pass 独立 Submit + `vkWaitForFences`（严重串行且泄漏 Fence）；缺乏 Indirect Dispatch、Push Constants、Mipmap；所有 SSBO 均为 `HOST_VISIBLE`。 | Vulkan 1.3 Dynamic Rendering + GLFW + GLM + ImGui；单帧单 CommandBuffer + 显式 Buffer/Image Barrier；支持 `vkCmdDispatchIndirect` 与 Mipmap；区分 `DEVICE_LOCAL` 与 Staging 上传。 |
| **硬编码问题** | 分辨率 `1280x720` 硬编码在多个 Shader 中；`ZNear=10.0`、BVH 层数 `4`、Buffer 偏移 `1024`、每 Cluster 顶点数 `384` 均写死。 | 全部通过统一 UBO（`ViewConstants`）和常量定义动态传入，支持任意分辨率与任意深度 BVH。 |
| **剔除并行度** | `NodeAndClusterCull` 与 `ClusterCull` 均以 `local_size_x=1`、Dispatch `(1,1,1)` 单线程跑完所有循环。 | 全面 GPU 多线程并行化（Workgroup 并发消费队列 + 原子操作）。 |
| **BVH 与视锥剔除** | BVH 内部节点**无条件放行**（忽略 `ShouldVisitChild`）；完全没有视锥剔除（Frustum Culling）。 | 内部节点与叶节点统一执行视锥剔除 + LOD 误差裁剪，精准剪枝。 |
| **遮挡剔除 (HZB)** | 完全缺失。 | 完整实现 **Two-Pass HZB Occlusion Culling**（Main Pass 用上一帧 HZB + Post Pass 用本帧 HZB 补画），零闪烁。 |
| **光栅化管线** | 仅支持硬件光栅化（HW Rasterize），SW 分支为空；使用正向深度 + `atomicMin`。 | 实现 **HW + SW 混合光栅化**（微多边形走 Compute 软光栅，含 Sub-pixel/背面剔除）；全面采用 **Reversed-Z + `atomicMax`**。 |
| **场景与着色** | 仅单实例单模型；`VisBuffer64` 未编码三角形索引；仅能输出 Cluster 随机色；相机移动未更新 ViewMatrix。 | 支持多实例场景（`InstanceSceneData`）；标准 `VisBuffer64` 编码；实现 VisBuffer 延迟解析着色 + 完整 Debug 可视化视图 + 冻结剔除相机调试。 |

---

## 2. 目标管线总体架构

最终完成的 Nanite 渲染管线在一帧内的 GPU-Driven 执行流如下：

```mermaid
flowchart TD
    A["Frame Init & Clear<br/>清空 VisBuffer64 / 队列计数器 / Indirect Args"] --> B["Main Pass: Instance & BVH Culling<br/>视锥剔除 + LOD 判定 + 上一帧 HZB 遮挡测试"]
    B -->|被遮挡节点/Cluster| P1["Occluded Queue<br/>(供 Post Pass 复查)"]
    B -->|可见叶节点 Cluster| C["Main Pass: Cluster Cull & HW/SW Split<br/>精确 LOD + 视锥 + 上一帧 HZB + 边长分流"]
    C -->|大三角形/跨近平面| D1["Main HW Rasterize<br/>(Indirect Draw, Dynamic Rendering)"]
    C -->|微多边形小三角形| D2["Main SW Rasterize<br/>(Compute Indirect Dispatch)"]
    D1 --> E["VisBuffer64<br/>(Reversed-Z atomicMax)"]
    D2 --> E
    E --> F["Build Main HZB<br/>提取本帧深度并生成保守 Mipmap 金字塔"]
    F --> G["Post Pass: Occluded Node & Cluster Recull<br/>用本帧 Main HZB 重新测试 Post 队列"]
    P1 --> G
    G -->|本帧新露出可见| H["Post HW + SW Rasterize<br/>补画到同一个 VisBuffer64"]
    H --> E2["完整 VisBuffer64"]
    E2 --> I["Build Final HZB<br/>更新完整 HZB 并与 PrevHZB 乒乓交换"]
    E2 --> J["VisBuffer Resolve & Shading / Debug Views<br/>重心坐标重建 + 光照着色 / 多种调试视图"]
    J --> K["Present to SwapChain + ImGui Overlay"]
```

### 核心数据约定（提前统一）

1. **深度约定**：统一采用 **Reversed-Z**（近平面 `1.0`，远平面 `0.0`），大幅提升远距离深度精度；深度比较与写入统一使用 `atomicMax`。
2. **标准 `VisBuffer64` 像素编码（64-bit `uint64_t`）**：
   - 高 32 位：`floatBitsToUint(Depth)`（Reversed-Z 深度，背景清零 `0x00000000`）。
   - 低 32 位：`((VisibleClusterIndex + 1) << 7) | (TriangleIndex & 0x7F)`
     - `VisibleClusterIndex`（25 bit，支持单帧最多 3300 万可见 Cluster，`0` 表示背景无效像素）
     - `TriangleIndex`（7 bit，支持每个 Cluster 最多 128 个三角形）
3. **`VisibleCluster` 结构**：记录 `{ InstanceID, PageIndex, ClusterIndexInPage, Flags }`，供光栅化阶段与最终着色解析阶段共同索引。

---

## 3. 分阶段实现计划 (Phases)

### Phase 0：Vulkan 1.3 模块化框架搭建与调试基建（`NaniteWithVulkan/`）

#### 核心任务
1. **工程与编译配置**：
   - 搭建 `NaniteWithVulkan` 工程（VS2022 / CMake），接入 Vulkan SDK 1.3+、GLFW、GLM、`third_party/imgui`（GLFW + Vulkan 后端）与离线 GLSL -> SPIR-V（`glslangValidator`）编译脚本。
2. **模块化 Vulkan 1.3 核心封装**（小而清晰的职责拆分，面向 GPU-Driven）：
   - **`VulkanContext`**：Instance、Validation Layer + Debug Messenger、Physical/Logical Device、Graphics/Compute Queue、CommandPool，以及 `VK_EXT_debug_utils` 封装（`SCOPED_EVENT` 与 `SetObjectName`，供 RenderDoc 抓帧查看）。
     - **必需开启的设备特性**：`dynamicRendering`、`synchronization2`（可选但推荐）、`shaderInt64`、`shaderBufferInt64Atomics`（64 位 `VisBuffer64` 必需）、`drawIndirectFirstInstance`、`shaderStorageImageExtendedFormats`。
   - **`SwapChain`**：Swapchain 创建、ImageView 管理、窗口 Resize 重建与最小化（`width == 0 || height == 0`）保护、Frames-in-Flight 同步原语（Semaphore + Fence，严格销毁无泄漏）。
   - **`GpuBuffer`**：统一封装 `VkBuffer` + `VkDeviceMemory`，支持：
     - `DEVICE_LOCAL` 显存缓冲 + 一次性 Staging 上传（静态 BVH / NaniteMesh）；
     - GPU 内部 SSBO / Indirect Buffer（`STORAGE_BUFFER | INDIRECT_BUFFER | TRANSFER_DST`）；
     - Host-Visible Persistent-Mapped UBO / GPU 统计回读 Buffer。
   - **`GpuImage`**：统一封装 `VkImage` + `VkDeviceMemory` + 主 `VkImageView` + **逐级 `mipViews[]`**（为 Phase 4 HZB 做好准备）+ Sampler 辅助。
   - **`BarrierHelper`**：借鉴 `VulkanStudy` 的 `ResourceUsage` 语义映射风格，同时提供 **`CmdBufferBarrier`**（覆盖 Compute Write -> Indirect / Compute / Vertex / Fragment Read/Write）与 **`CmdImageBarrier`**（支持整图与单级 Mip 同步）。
   - **`PipelineHelper`**：简洁封装 Compute Pipeline、Dynamic Rendering Graphics Pipeline（支持无 Color Attachment 的 `HWRasterize` 与全屏呈现 Pass）、Push Constants 以及 DescriptorSet 管理。
3. **应用层、相机与调试基建**：
   - **`App` 主循环**：GLFW 窗口、帧时间计算、`Tab` 键切换“相机漫游模式（锁定光标）”与“UI 交互模式（释放光标并转发事件给 ImGui）”。
   - **相机与冻结调试**：复用已拷贝的 [Camera.h](file:///f:/Project/NaniteInUE5.5.4WithVulkan/NaniteWithVulkan/src/Camera.h)，外层封装 `ViewState`：每帧生成 Reversed-Z 投影矩阵、`ViewProj`、`PrevViewProj`、`InvViewProj`、视锥 6 平面、`LODScale / LODScaleHW` 以及 **冻结剔除相机（Freeze Culling Camera）** 快照（按下快捷键后，剔除使用冻结视角，观察视角可自由飞行）。
   - **`ImGuiLayer`**：基于 Dynamic Rendering 叠加在 Swapchain 上，预留统计信息区（FPS、分辨率、GPU 剔除计数）与调试控制区（Debug View 下拉框、冻结相机开关、LOD 阈值滑条）。
   - **统一 `ViewConstants` UBO**：严禁任何 Shader 硬编码分辨率或近平面。

#### 期望效果与验收标准
- 程序稳定高帧率运行（清屏 + ImGui 调试面板），无 Vulkan Validation Layer 警告/错误，退出无内存/句柄泄漏。
- 窗口自由缩放、最小化恢复正常，修改分辨率无需改任何 Shader。
- `Tab` 键顺畅切换自由相机与 ImGui 面板；冻结剔除相机快捷键状态正常切换。
- RenderDoc（及本机已配置的 `renderdoc-mcp`）抓帧可见单个 CommandBuffer 下清晰的 `SCOPED_EVENT` 层级与命名资源。

---

### Phase 1：多实例场景数据、Reversed-Z 与最小化 VisBuffer64 闭环

#### 核心任务
1. **资产加载与多实例场景构建**：
   - 复用 `resource/mitsuba.bvh` 与 `resource/mitsuba.nanitemesh` 数据格式，封装 C++ 资产加载器并通过 Staging Buffer 上传至 `DEVICE_LOCAL` SSBO。
   - 引入 **`InstanceSceneData` SSBO**：每个实例存储 `ModelMatrix`、`InvModelMatrix`、`LocalBoundsCenter/Extent`、`BVHRootNodeIndex`、`MeshID` 等。
   - 在场景中布置多个 Mitsuba 实例（例如 5×5 或 10×10 阵列，或带有前后遮挡关系的布局），为后续剔除与 HZB 测试提供真实负载。
2. **Reversed-Z 投影与标准 `VisBuffer64` 管线**：
   - `ClearVisBuffer` Compute Pass：按当前动态分辨率清空 `VisBuffer64` 为 `0ul`，同时初始化各队列计数器与 Indirect 参数。
   - 搭建最小化端到端通路：先不开启复杂剔除（或仅提取固定 Mip 层的 Cluster），生成 `VisibleClusters` -> 走 **HW Rasterize**（Dynamic Rendering 零附件，仅设 Viewport/Scissor）-> 使用 `atomicMax` 将 `Depth(32) | (VisibleClusterIndex+1)(25) | TriangleIndex(7)` 写入 `VisBuffer64`。
3. **基础 VisBuffer Resolve Pass**：
   - 全屏 Compute Pass 读取 `VisBuffer64`，解码 `VisibleClusterIndex` 和 `TriangleIndex`，支持按 **Cluster ID** 和 **Triangle ID** 两种模式哈希着色输出到 `VisualizeTexture`，再绘制到 SwapChain。

#### 期望效果与验收标准
- 屏幕清晰渲染出多个 Mitsuba 模型实例，前后遮挡关系准确（Reversed-Z 生效）。
- 可在 ImGui 中切换 **Cluster 视图**与 **Triangle 视图**，验证 `VisBuffer64` 中 `VisibleClusterIndex` 与 `TriangleIndex` 编码/解码完全正确。
- 通过 RenderDoc 检查 `VisBuffer64` 写入、Buffer Barrier 与 Indirect Draw 参数，无越界读写或同步竞态。

---

### Phase 2：GPU 并行 BVH 遍历、视锥剔除与无缝 LOD 选择

#### 核心任务
1. **Instance Culling（实例级粗剔除）**：
   - 并行 Compute Pass，每线程处理 1 个实例，对实例世界空间 AABB 做视锥 6 平面剔除；通过的实例将其 `{ InstanceID, RootNodeIndex }` 原子压入初始节点队列（Node Queue）。
2. **修复 BVH 遍历逻辑并实现全并行队列消费**：
   - **彻底解决原教程“内部节点无条件放行”的问题**：对内部节点与叶子节点统一执行：
     1. **视锥剔除**：将节点的 `BoxBoundsCenter/Extent` 结合 `Instance.ModelMatrix` 变换后，与视锥 6 平面做保守 AABB/OBB 相交测试，在视锥外直接剪枝。
     2. **LOD 误差判定 (`ShouldVisitChild`)**：利用 `GetProjectedEdgeScales` 计算节点包围球投影尺寸，与 `LODScale * MaxParentLODError` 比较，决定是否继续向下展开。
   - **GPU 多线程并行化**：废除 `local_size_x=1`！使用 `local_size_x=64`，通过 `vkCmdDispatchIndirect` 按层动态驱动多轮 Pass（每轮消费当前层 Node Queue，原子累加写入下一层 Node Queue 与下一轮 `DispatchIndirectArgs`，支持任意深度 BVH，不再写死 4 层；*后续 Phase 6 可升级为 Persistent Threads 单 Pass 模式*）。
3. **并行 Cluster Culling 与无缝 LOD 判定**：
   - 通过 `vkCmdDispatchIndirect` 启动，每线程处理 1 个候选 Cluster（从叶节点展开进入 Candidate Cluster Queue）。
   - 执行 **Cluster 级视锥剔除** + **精确的双边 LOD 判定**（父级误差不满足要求且当前 Cluster 误差满足要求，确保相邻 LOD 之间**既不出现裂缝，也不出现双层重叠**）。
   - 通过的 Cluster 写入 `VisibleClusters` 并原子累加 `DrawIndirectArgs.instanceCount`。

#### 期望效果与验收标准
- 开启 **“冻结剔除相机”** 并移开观察视角：视锥之外的实例、BVH 节点和 Cluster 均被干净裁剪，视锥边缘呈清晰几何轮廓。
- 拉近/拉远相机时，模型不同部位的 Cluster 密度随距离平滑过渡，**无空洞、无双层重叠闪烁**。
- ImGui 面板通过回读 GPU 计数器实时展示：总实例/节点/Cluster 数 vs 通过剔除后的可见数量；100 个实例下剔除阶段耗时在亚毫秒级别。
- RenderDoc 中可见各层 BVH 与 ClusterCull 的 `vkCmdDispatchIndirect` 线程组数量随视角实时变化。

---

### Phase 3：HW / SW 混合光栅化管线（Compute Software Rasterizer）

#### 核心任务
1. **HW / SW 自动分流（在 ClusterCull 中完成）**：
   - 计算可见 Cluster 的屏幕空间投影边长（或包围盒覆盖像素尺寸），结合 `LODScaleHW` 阈值以及 Cluster 是否与近平面相交（跨近平面强制走 HW 以利用硬件裁剪）：
     - 大三角形 / 跨近平面 -> 写入 `VisibleClustersHW` 区间，累加 `HWDrawIndirectArgs`。
     - 微多边形 / 小三角形 -> 写入 `VisibleClustersSW` 区间，累加 `SWDispatchIndirectArgs`（每 1 个 SW Cluster 对应 1 个 Compute Workgroup）。
2. **完善硬件光栅化 (HW Rasterize)**：
   - 开启背面剔除（`VK_CULL_MODE_BACK_BIT`），高效光栅化大三角形并 `atomicMax` 写入 `VisBuffer64`。
3. **实现软件光栅化 (SW Rasterize Compute Shader)**：
   - 调度配置：`local_size_x = 128`（1 个 Workgroup 处理 1 个 Cluster，最多 128 个三角形）。
   - **Shared Memory 顶点复用**：Workgroup 内线程协作将当前 Cluster 的所有顶点变换到屏幕空间（`xy` 像素坐标，`z` Reversed-Z 深度）并存入 `shared vec3 sScreenPos[MAX_VERTS]`。
   - **三角形级剔除**：每线程负责 1 个三角形，依次执行：
     1. **背面剔除**：2D 叉积有向面积剔除背面与零面积退化三角形；
     2. **屏幕边界裁剪**：包围盒与 `ViewRect` 求交，完全出界直接丢弃；
     3. **亚像素剔除 (Sub-pixel Culling)**：包围盒未覆盖任何像素采样中心时直接跳过。
   - **Edge Function 光栅化**：遍历包围盒内像素中心，插值深度 `z`，满足边函数条件时使用 64-bit `atomicMax(VisBuffer64[pixelIdx], packedValue)` 写入。

#### 期望效果与验收标准
- 切换至 **HWR vs SWR 可视化视图**（如 HW 绿色、SW 蓝色）：近处大三角形自动走 HW，远处/高密微多边形区域自动走 SW，交界处**无缝衔接、无裂缝、无深度打架**。
- ImGui 提供“强制全部走 HW”对比开关：在微多边形密集场景下，开启 SW 软光栅后帧率有可观测提升。
- 相机贴近模型穿插近平面时，跨近平面 Cluster 自动回退 HW，无软光栅爆炸或花屏。

---

### Phase 4：Two-Pass HZB 遮挡剔除（Hierarchical Z-Buffer Occlusion Culling）

#### 核心任务
1. **HZB 深度金字塔构建 (`BuildHZB`)**：
   - 使用 `GpuImage` 创建 `PrevHZB` 与 `CurrHZB` 乒乓历史对（`R32_SFLOAT`，含完整 `mipViews` 链；Resize 时自动重建并重置 `historyValid = false`）。
   - **直接改造复用 `VulkanStudy` 的 `hiz_build.comp` 保守归约思路**：
     - Mode 0（Mip 0）：从 `VisBuffer64` 高 32 位提取 Reversed-Z 深度写入 Mip 0；
     - Mode 1（Mip $i-1 \to i$）：Reversed-Z 下取覆盖区域内的 **`min` 深度**（最远深度作为保守遮挡上界）；当上一级宽/高为奇数时额外包含第 3 列/行（最多 3×3），确保任意非 2 的幂分辨率下严格保守不漏画；级间使用 `CmdImageBarrier` 同步。
2. **HZB 遮挡测试 (`IsOccludedByHZB`)**：
   - 将节点或 Cluster 包围盒投影到目标 HZB 的 NDC 空间，求屏幕矩形 `[minX, maxX, minY, maxY]` 与最近深度 `maxZ`（Reversed-Z 下越大越近）。
   - 按矩形跨度选取最多覆盖 2×2 Texel 的 Mip Level，采样 4 个 Texel 的 `min` 深度 `hzbMinZ`；若 `maxZ < hzbMinZ`，判定为 **Occluded**。
3. **改造 Main Pass（一阶段）**：
   - 在 Instance Cull、BVH Node Cull、Cluster Cull 中接入 `PrevHZB`（使用 `PrevViewProj` 投影）。
   - 被 `PrevHZB` 判定为遮挡的 Node 和 Cluster **不直接丢弃**，写入 `OccludedNodesQueue` / `OccludedClustersQueue`。
   - 可见 Cluster 执行 Main HW + SW 光栅化写入 `VisBuffer64`。
4. **构建 Main HZB & 执行 Post Pass（二阶段）**：
   - 基于 Main Pass 的 `VisBuffer64` 构建 `MainHZB`。
   - **Post Pass**：用 `MainHZB` 和本帧 `CurrViewProj` 对 `OccludedNodesQueue`（继续展开 BVH）与 `OccludedClustersQueue` 重新测试；本帧实际露出的 Cluster 送入 Post HW + SW 光栅化，直接 `atomicMax` 补画到同一个 `VisBuffer64`。
   - 帧末基于完整 `VisBuffer64` 更新 `FinalHZB` 并交换为下一帧的 `PrevHZB`。

#### 期望效果与验收标准
- 在前景放置遮挡物或前后叠放多排 Mitsuba 阵列：
  - 开启 **冻结剔除相机** 绕到遮挡物后方，被完全遮住的后排物体与 Cluster **成片消失**，Overdraw 显著下降。
  - ImGui 实时展示 Main Pass 剔除率、Post Pass 复查数与最终补画数。
- 快速甩动摄像机让被遮挡区域突然露出时，Post Pass 当帧补齐，**无任何 1 帧闪烁/黑洞**。
- Debug 视图支持预览 HZB 任意 Mip Level，确认深度金字塔无偏移、无漏像素。

---

### Phase 5：VisBuffer 延迟解析着色与完备可视化调试体系

#### 核心任务
1. **VisBuffer Resolve 与重心坐标重建**：
   - 在全屏 Resolve Compute Shader 中解码 `VisBuffer64` -> 查表获取 `VisibleCluster` 与 `TriangleIndex` -> 读取三角形三顶点并变换至裁剪空间 -> 根据当前像素 NDC 坐标计算精确的 **透视校正重心坐标 $(\lambda_0, \lambda_1, \lambda_2)$** 及其屏幕空间偏导数（`ddx/ddy`）。
2. **几何法线与光照着色**：
   - 基于三顶点计算世界空间面法线（或接入未来扩展的平滑法线/UV 属性），实现方向光 + 半球环境光 + Blinn-Phong / 简化 PBR 着色，清晰呈现微多边形几何光影细节。
3. **全套 Nanite Debug 可视化模式**（ImGui 下拉框 / 数字快捷键一键切换）：
   - `Lit`：正常光照着色
   - `Clusters`：按 Cluster ID 随机着色
   - `Triangles`：按 Triangle ID 随机着色
   - `Instances`：按 Instance ID 随机着色
   - `HWR vs SWR`：硬件光栅化（绿）vs 软件光栅化（蓝）
   - `LOD / Mip`：热力图显示当前像素所处的 LOD 层级/误差
   - `Depth / HZB`：线性化深度图 & 可选 Mip 级别的 HZB 预览
   - `Overdraw`：额外 `R32_UINT` 原子计数 Buffer 统计每像素写入次数，热力图直观量化 HZB 收益

#### 期望效果与验收标准
- 8 种视图一键切换且准确无伪影。
- `Lit` 视图下微多边形表面明暗过渡自然、无裂缝。
- `Overdraw` 视图下开关 HZB 遮挡剔除，可直观看到高 Overdraw 区域骤降为接近 1x。

---

### Phase 6（可选进阶）：向生产级 UE5 Nanite 演进的扩展方向

完成 Phase 0 ~ Phase 5 后，已具备完整、严谨、高性能的现代 Nanite 渲染管线。后续可按需独立扩展：

1. **Persistent Threads 单 Pass BVH 遍历**：将 Phase 2 的 Multi-Pass Indirect Dispatch 升级为 UE5 标准的单 Dispatch 持久线程工作窃取队列，消除层间 Barrier 开销。
2. **自研离线 Nanite 资产构建管线**：结合 `meshoptimizer`、`METIS`（Cluster DAG 分组）与 QEM 简化，将任意 `.obj` / `.gltf`（含法线、UV、材质 ID）离线编译为自己的 `.bvh` + `.nanitemesh`。
3. **Tile-based 延迟材质着色（Material Classification）**：仿照 UE5 的 `EmitMaterialDepth` + `MaterialTile` 分类与 Indirect Dispatch 多材质着色。
4. **虚拟几何体流式加载（Page Streaming）**：引入按需反馈缓冲，模拟超大规模场景下的显存流式换页。
5. **Mesh Shader 加速硬件光栅化**：利用 `VK_EXT_mesh_shader` 替代传统 `vkCmdDrawIndirect` 硬件路径。

---

## 4. 附录：参考资料映射表

| 参考来源 | 可直接参考/复用的部分 | 不采纳/需重写的说明 |
| :--- | :--- | :--- |
| **`0001` ~ `0020` 原教程** | `0003`/`0006` 的 `UnpackHierarchyNodeSlice` 位解包逻辑；`0013`/`0016` 的 `mitsuba.nanitemesh` 二级寻址（`GetClusterInfo`）；`0008`/`0018`/`0019` 的 `LODScale` 与 `GetProjectedEdgeScales` 公式；`SCOPED_EVENT` 标记思路。 | 弃用其 Win32 框架、旧 RenderPass、每 Pass 阻塞 Submit、单线程剔除、无条件放行 BVH 内部节点、硬编码分辨率与正向深度。 |
| **`VulkanStudy` 已有项目** | `Camera`（已拷贝）、`third_party/imgui`（已拷贝）；GLFW 窗口与 Tab 切换相机/UI 模式；Vulkan 1.3 Dynamic Rendering 设备与交换链初始化骨架；`hiz_build.comp` 非 2 的幂保守归约、`GetMipView` 与 `HistoryPair` 乒乓思路。 | 不搬 UFG RenderGraph（仅管 Image 不管 Buffer/Indirect）、不搬 `Renderer` 巨石类、不搬传统 OBJ/PBR `Scene/Material` 与无关后处理。 |
