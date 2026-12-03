# NaniteWithVulkan

基于 **Vulkan 1.3** 从 0 到 1 复现 UE5 风格 **Nanite** GPU-Driven 虚拟几何体渲染管线的实践项目。

- 完整分阶段开发路线与技术设计详见 [plan.md](./plan.md)。
- 配套离线资产构建器（将三角化 OBJ 编译为本项目所需的单文件 `.nanitemesh`）：[usingnamespce/BuildNaniteMesh](https://github.com/usingnamespce/BuildNaniteMesh)。

## 路线与当前进度

- [x] **Phase 0**：Vulkan 1.3 模块化轻量框架搭建（CMake + VS2022、GLFW、GLM、ImGui Dynamic Rendering、Shader 自动编译、`ViewState` Reversed-Z 与冻结剔除相机、Compute -> Blit -> ImGui 端到端闭环）
- [x] **Phase 1**：多实例场景数据（`InstanceSceneData`）、单文件 `.nanitemesh` (v1) 容器加载（自动归一化缩放与 CW/CCW 绕序读取）、零附件 Dynamic Rendering `HWRasterize`（`vkCmdDrawIndirect`）与标准 Reversed-Z `VisBuffer64` 解析闭环
- [x] **Phase 2**：GPU 并行 Instance / BVH / Cluster 剔除（乒乓队列 + `vkCmdDispatchIndirect` 动态深度遍历、内部与叶节点统一视锥剔除与无缝 LOD 判定、双 UBO 冻结剔除相机、零停顿 GPU 统计回读）
- [x] **Phase 3**：HW / SW 混合光栅化管线（双端 `VisibleClusters` 缓冲、128 线程 Compute Software Rasterizer、256 顶点 Shared Memory 缓存、背面/视口/亚像素剔除、Top-Left 填充规则、`HWR vs SWR` 视图与 `Force All HW` 对比开关）
- [x] **Phase 4**：Two-Pass HZB 遮挡剔除（非 2 的幂保守 Reversed-Z 最小深度金字塔、`PrevHZB` / `CurrHZB` 乒乓历史对、Main Pass 遮挡入队 + Post Pass 无覆盖追加补画、冻结相机 HZB 保护与逐级 Mip 预览）
- [ ] **Phase 5**：基于 `VisBuffer64` 的延迟解析着色与全套 Debug 可视化视图（暂停开发）

## 目录结构

```text
NaniteWithVulkan/
├── CMakeLists.txt          # CMake 工程与离线 GLSL -> SPIR-V 自动编译
├── plan.md                 # 分阶段开发计划
├── resource/               # 存放由 BuildNaniteMesh 导出的单文件 .nanitemesh 资产（不随仓库提交）
├── shader/                 # GLSL 着色器源码（编译产物输出至 shader/spv/）
├── third_party/imgui/      # Dear ImGui (GLFW + Vulkan Dynamic Rendering 后端)
└── src/
    ├── main.cpp            # 程序入口（支持 --frames N 冒烟测试）
    ├── App.*               # GLFW 窗口、输入模式切换与主循环
    ├── Camera.*            # 自由漫游相机 (GLM)
    ├── ViewState.*         # ViewConstants UBO、Reversed-Z 投影、视锥提取与冻结剔除相机
    ├── rhi/                # Vulkan 1.3 轻量封装 (VulkanContext / SwapChain / GpuBuffer / GpuImage / BarrierHelper / PipelineHelper)
    ├── nanite/             # Nanite 数据结构、资产加载与渲染管线 (NaniteTypes / NaniteAsset / NaniteRenderer)
    └── ui/                 # ImGui 调试面板 (ImGuiLayer)
```

## 环境要求

- **OS**：Windows 10 / 11 (x64)
- **IDE / 编译器**：Visual Studio 2022（MSVC v143，C++20）
- **构建工具**：CMake 3.20+
- **GPU & SDK**：支持 Vulkan 1.3 及 `shaderInt64` / `shaderBufferInt64Atomics` / `dynamicRendering` / `synchronization2` 的显卡，安装 Vulkan SDK 1.3+（需设置 `VULKAN_SDK` 环境变量，并包含 `GLFW`、`GLM` 与 `glslangValidator`）

## 构建与运行

```powershell
# 1. 生成 Visual Studio 2022 x64 工程
cmake -S . -B build -G "Visual Studio 17 2022" -A x64

# 2. 编译（自动编译 shader/ 下的着色器并生成可执行文件）
cmake --build build --config Debug --parallel

# 3. 准备 Nanite 资产（使用配套离线构建器 BuildNaniteMesh 将三角化 OBJ 导出至 resource/）
# 配套构建器仓库：https://github.com/usingnamespce/BuildNaniteMesh
# 示例输出：resource/bun.nanitemesh

# 4. 运行（或在 VS2022 中打开 build/NaniteWithVulkan.sln 按 F5）
.\build\Debug\NaniteWithVulkan.exe --mesh resource/bun.nanitemesh
.\build\Debug\NaniteWithVulkan.exe --mesh resource/dragon.nanitemesh --grid 1

# 可选：运行指定帧数后自动退出（用于验证层冒烟测试）
.\build\Debug\NaniteWithVulkan.exe --mesh resource/bun.nanitemesh --frames 30
```

## 交互快捷键

| 按键 | 功能 |
| :--- | :--- |
| `Tab` | 切换 **UI 交互模式（光标自由）** / **相机漫游模式（光标锁定）** |
| `W / A / S / D` | 相机前后左右移动（相机模式下） |
| `Q / E` | 相机垂直下降 / 上升（相机模式下） |
| `Shift` | 移动速度 3x 加速 |
| `鼠标移动 / 滚轮` | 旋转视角 / 调整 FOV |
| `F` | 开启 / 关闭 **冻结剔除相机 (Freeze Culling Camera)** |
| `ESC` | 退出程序 |
