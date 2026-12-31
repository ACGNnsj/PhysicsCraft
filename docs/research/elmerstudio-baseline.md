# ElmerStudio 与开源求解器工作台能力基线调研报告

> 对应工单：Wayfinder「调研 ElmerStudio 与开源求解器工作台能力基线」（GitHub Issue #52）  
> 调研日期：2027-01-01  
> 调研范围：一手官方仓库、官方文档、发行说明、官方 PDF 手册及本地 PhysicsCraft (`comsolui/src/sif/`) 只读源码对照

## 0. 一句话核心结论

**AltElmer/ElmerStudio（v1.4.0，GPL-2.0）已建立起面向 Elmer FEM（并可选 OpenFOAM / NASTRAN-95 / OpenCourant / pdae-asymp）的完整 COMSOL 风格桌面建模、Python 脚本化、MPI 并行与 VTK 内置后处理基线；相比之下，PhysicsCraft 现有 Elmer 后端（`comsolui/src/sif/`）已具备稳固的原生网格写出、9 种物理模式、MATC 表达式、Mortar 非协调边界与模态/单频谐响应基础，但在物理场广度（缺磁流体/电磁感应/声学/传质/电化学/湍流/通用 PDE/板壳）、求解器与并行管控（硬编码 BiCGStab+ILU0、无直接求解器切换、无 MPI/ElmerGrid 分区）、瞬态/扫频能力以及 Elmer 原生内置后处理闭环上存在显著差距。**

> **同名项目消歧**：当前检索到的主流活跃开源项目为 [AltElmer/ElmerStudio](https://github.com/AltElmer/ElmerStudio)（Python/PySide6/VTK/gmsh，最新发行版 v1.4.0，2026 年 12 月发布）。另有 YouTube 频道 `@masoudmim` 发布的「ElmerStudio walkthroughs」系列视频（如 [ElmerStudio: a GUI workflow for the Elmer FEM solver](https://www.youtube.com/watch?v=DGWUpYdniXY)，2026-05-16）提及另一独立 ElmerStudio 前端，但因搜索摘要中仓库 URL 被截断、未能获取一手源码页，本报告以 **AltElmer/ElmerStudio** 为主基线，并辅以官方 **ElmerGUI**（Elmer 26.1）作为对照。

---

## 1. 定位、技术栈与交互范式

| 维度 | AltElmer/ElmerStudio (v1.4.0) | ElmerGUI (Elmer 26.1 官方) | PhysicsCraft `comsolui/src/sif/` (现状) |
| --- | --- | --- | --- |
| **核心定位** | COMSOL 风格多物理场桌面模型构建器，主后端 Elmer FEM，支持多求解器后端（OpenFOAM、NASTRAN-95、OpenCourant、pdae-asymp） | Elmer 官方传统前处理 GUI，封装网格导入/划分、PDE 配置、SIF 生成及 `ElmerSolver_mpi` 启动 | 内置求解器之外的外部 Elmer FEM 导出与执行后端（原生写 `mesh/` + `case.sif`，后台运行并回读 ASCII VTU） |
| **许可证** | GPL-2.0（独立项目，与 COMSOL AB 及 CSC 无关） | 随 Elmer FEM 发布 | 本地仓库实现 |
| **技术栈** | Python 3.10+（仓库占比 99.1%）、PySide6 (Qt)、VTK（OpenGL 3.2，无 GPU 可用 OSMesa/Mesa 软渲染）、gmsh (OpenCASCADE)；核心层 `elmerstudio/core` 与 UI 层 `elmerstudio/ui` 解耦 | Qt 跨平台框架、Qwt 科学绘图、Open CASCADE Community Edition (OCE)、可选 Netgen (`nglib`) / Tetgen (`tetlib`)、内置 ElmerGrid | Rust（`src/sif/{mod,builder,runner,tests}.rs`，共 6,482 行） |
| **模型组织与交互** | 单一 **Model Builder 树状结构** + Ribbon（Home / Definitions / Geometry / Materials / Physics / Mesh / Study / Results / Developer）+ Settings + Graphics + Messages/Progress/Log/Table，支持停靠布局、Model Wizard、Application Libraries（9 个内置示例）、Undo/Redo、参数依赖图（Used By / 过期标记）、崩溃恢复文件 | 顶部菜单驱动（Model → Setup / Equation / Material / BoundaryCondition / Mesh / Sif / Run），基于目录与 `egproject.xml` 保存状态；**不支持复杂工作流树** | 由 PhysicsCraft 上层项目模型（`Project` / `StudyKind` / `PhysicsKind`）单向导出生成 `case.sif` |
| **SIF 生成与编辑关系** | 正常建模**无需手写 `.sif`**；可通过 `Study > Show Elmer Input File` 查看或 `Export Elmer Case` 导出；每个物理接口提供 `Additional Elmer solver keywords` 文本框兜底；v1.2.0 起校验 Elmer 已知关键字防静默拼错 | 可通过 `Sif → Generate` 生成并在 `Sif → Edit` 中语法高亮编辑；但官方教程明确警告：**手改 SIF 不会回写 `egproject.xml`，下次保存项目会被 GUI 覆盖** | 纯程序化生成 `case.sif`（Header 设 `CHECK KEYWORDS Warn`），无独立 SIF 双向编辑/回写链路 |
| **脚本与无头模式** | GUI 构建在**无头 Python API** 之上（`elmerstudio.core.builder` / `build_geometry` / `StudyRunner`），提供 `Developer > Run Python Script` 与 CLI（`python -m elmerstudio run model.esm --param ... --json -`） | 菜单可定制，主要面向 GUI 交互，无完整 Python 建模 API | Rust 内部模块 API，暂未见对应 Elmer 无头批处理 CLI 参数规范 |
| **项目文件格式** | `.esm`（zip 归档：模型 JSON + 求解结果 + 导入 CAD + SHA-256 manifest 校验） | 项目目录 + Elmer mesh 文件 + `egproject.xml` | 临时/指定 `case_dir`（含 `mesh/`、`case.sif`、`ELMERSOLVER_STARTINFO`、输出 `case*.vtu`） |
| **分发与开箱即用** | GitHub Releases 单文件分发（Win x64 `.exe`、Linux x86_64 `.AppImage`、macOS arm64 `.dmg`），v1.3.0+ **内置经 SHA-256 校验的 Elmer FEM 26.2.1**（由 `AltElmer/elmer-portable` 构建） | 随 Elmer 官方安装包（Windows `gui-mpi` 含 MS-MPI、Ubuntu PPA、Homebrew 等） | 需外部自行安装 `ElmerSolver`（通过 `find_elmer_solver_with_override` / PATH 查找） |

来源：[AltElmer/ElmerStudio GitHub README](https://github.com/AltElmer/ElmerStudio)、[Elmer Studio 官方文档首页](https://altelmer.github.io/ElmerStudio/)、[AltElmer/ElmerStudio Releases](https://github.com/AltElmer/ElmerStudio/releases)、[ElmerGUI Manual (Elmer 26.1)](https://mirrors.nic.funet.fi/pub/sci/physics/elmer/doc/ElmerGUIManual.pdf)、[Elmer GUI Tutorials](https://www.dma.uvigo.es/files/cursos/elmer2/Manuales/ElmerTutorials.pdf)、[Get Started with Elmer](https://mirrors.nic.funet.fi/pub/sci/physics/elmer/doc/GetStartedElmer.pdf)、本地源码 `mod.rs` (L1–L20)。

---

## 2. 物理场模块与 Elmer SIF 求解器卡片覆盖范围

### 2.1 AltElmer/ElmerStudio 物理接口与 SIF 求解器映射

依据 [AltElmer/ElmerStudio README](https://github.com/AltElmer/ElmerStudio)、[Elmer Studio 文档首页](https://altelmer.github.io/ElmerStudio/) 及 [Releases (v1.2.0)](https://github.com/AltElmer/ElmerStudio/releases)：

| 物理领域 | 接口 / 缩写 | 核心功能特征 | 对应 Elmer 求解器卡片 |
| --- | --- | --- | --- |
| **传热** | Heat Transfer in Solids (`ht`) | 固体、流体（给定或 `spf` 耦合速度）、热源、温度、热流（一般/对流）、表面-环境辐射、对称、绝热 | `HeatSolver` + `FluxSolver` |
| **结构力学** | Solid Mechanics (`solid`) | 线弹性、体力、重力、固定约束、指定位移、滚支、对称、边界载荷（总力/压力）、弹簧基础、Rayleigh 阻尼；平面应力/应变；v1.2.0 新增预应力模态、线性屈曲、大变形（随动压力） | `StressSolver`（稳态 / 瞬态 Bossak / 特征频率 / 谐响应） |
| **板单元** | Plate (`plate`, 2D) | Reissner-Mindlin 平板弯曲（厚度、面载荷、固定/简支/指定挠度与转角/自由） | `SmitcSolver`（稳态 / 特征频率） |
| **静电** | Electrostatics (`es`) | 电荷守恒、空间电荷密度、接地、电势、表面电荷密度、零电荷；v1.2.0 新增电容矩阵（Terminal）与 Electric Infinity | `StatElecSolver` |
| **静电流** | Electric Currents (`ec`) | 电流守恒、接地、电势、法向电流密度、电绝缘 | `StatCurrentSolver` |
| **磁场与电路** | Magnetic Fields (`mf`, 2D / 2D 轴对称) & Electrical Circuit (`cir`) | 安培定律、外部电流密度、磁绝缘、磁势、理想磁导体；v1.2.0 新增频域涡流（绞线/实体线圈）、串联电阻/电感/电源电路、磁能 `mf.W_mag` / `mf.Wm` | `MagnetoDynamics2D` / `MagnetoDynamics2DHarmonic` + `CalcFields` |
| **流体** | Laminar Flow (`spf`) | 流体属性、体积力、重力、壁面（无滑移/滑移/壁面函数）、入口（速度/压力）、出口（含 Normal flow）、对称、开放边界；Stokes 选项；v1.2.0 新增 **k-epsilon 湍流**（2D/2D 轴对称，Elmer 侧带已知版本限制；OpenFOAM 侧支持 k-epsilon 与 k-omega SST） | `FlowSolve`（稳定化 P1-P1） / `KESolver` |
| **声学** | Pressure Acoustics, Frequency Domain (`acpr`) | 硬/软声壁、声压、法向加速度、阻抗、平面波辐射、球面波辐射（含入射平面波）、外场计算（Kirchhoff-Helmholtz 积分）、声压级 (SPL) | `HelmholtzSolver` |
| **稀物质传递** | Transport of Diluted Species (`tds`) | 扩散+对流（可耦合 `spf`）、反应、浓度、通量、传质、无通量、出口、电迁移（Nernst-Planck）；默认开启 SUPG 流线扩散 | `AdvectionDiffusion` 或 `ModelPDE` |
| **电化学** | Secondary Current Distribution (`cd`) | 电解质、电极表面动力学（Primary / Butler-Volmer / 线性化 / Tafel / 极限电流 / 插值函数自定义 $i(\eta)$）、三次电流分布（耦合 `tds`）、变形电极（Time Dependent + Heun + 自动重划网格） | `StatCurrentSolve`（Primary）/ `HeatSolve` 或 `ModelPDE`（Newton-Robin 动力学） |
| **通用 PDE** | Coefficient Form PDE (`pde`) | $c, a, f, d_a, \beta$ 系数；Dirichlet、通量/源、零通量 | `ModelPDE` |
| **多物理场耦合** | Multiphysics | 电磁焦耳热（Joule）、热膨胀、非等温流（含 Boussinesq 浮力）、电化学-传质耦合 | 多求解器耦合（含 segregrated 迭代阻尼与收敛容差） |

> **ElmerStudio 官方明确标注的缺失项（Known gaps）**：曲面壳与梁单元（Elmer 的 `ShellSolver` / `BeamSolver3D` 需 3D 面/线体，GUI 未暴露）、3D 磁场（A-V 格式）、接触力学、非线性材料与预应力谐响应、阻尼复特征频率、边界元 (BEM) 与完美匹配层 (PML)、2D 平面声学外场计算、k-omega SST（Elmer 后端未实现，仅 OpenFOAM 后端支持）、自适应网格、LiveLink 式 CAD 同步、Application Builder、读写 `.mph` 文件。来源：[AltElmer/ElmerStudio README](https://github.com/AltElmer/ElmerStudio)。

> **ElmerFEM 底层能力参照**：据 [Elmer Models Manual (Elmer 26.1)](http://www.funet.fi/pub/sci/physics/elmer/doc/ElmerModelsManual.pdf)，Elmer 自身还提供优化版 `HeatSolveVec`、内部固定网格相变模型（焓法有效热容 `cp,eff`）、漫灰体辐射/Gebhart 因子辐射度模型、ALE 动网格等高级特性。

### 2.2 研究类型、非线性与时间积分控制对比

- **ElmerStudio**：
  - 支持 **Stationary**（稳态）、**Time Dependent**（瞬态 BDF；结构支持 Bossak 时间积分，变形电极默认 Heun 时间积分；支持多段递增步长数组 `Timestep Sizes`/`Intervals`）、**Eigenfrequency**（ARPACK）、**Frequency Domain**（含扫频）、**Parametric Sweep**（多参数 All/Specified 组合，支持基于 restart 文件复用上一步解）、**Linear Buckling** 与 **Explicit Dynamics**（via OpenCourant）。
  - 材料属性支持依赖场变量与坐标的表达式（自动转 **MATC** 代码，并**自动将对应求解器切换为非线性迭代**，如 Newton + HeatSolve line search）。
  - 耦合稳态迭代支持配置耦合容差（coupling tolerance）与阻尼因子（coupling damping factor），并支持多组件（`comp1`、`comp2`）及 `Form an Assembly`（Mortar BCs：传热、静电、静电流、系数型 PDE）。
  - 线性求解器：串行默认直接法（如 UMFPACK），3D 电流分布约 30,000 DOF 以上自动切换迭代法；MPI 多进程下将 UMFPACK 切换为 BiCGStab + ILU(0) 并关闭 Newton line search（Elmer 并行直接法仅限 MUMPS）。
  - 来源：[AltElmer/ElmerStudio README](https://github.com/AltElmer/ElmerStudio)、[Releases v1.1.1 / v1.2.0](https://github.com/AltElmer/ElmerStudio/releases)。
- **PhysicsCraft (`comsolui/src/sif/`) 现状**：
  - `ElmerPhysicsMode` 枚举覆盖 10 项（`Auto` + 9 种物理模式）：`HeatTransfer`、`Electrostatics`、`ElectricCurrents`、`JouleHeating`、`SolidMechanics`、`ThermalStress`、`ElectroThermalStress`、`LaminarFlow`、`ConjugateHeatTransfer`（`mod.rs` L122–L159）。
  - **时间积分**：仅 `uses_heat()`（传热/焦耳热/热应力/电热力/共轭传热，注：校验报错文案写为“仅支持固体传热或焦耳热耦合模式”，但代码 `supports_transient()` 返回 `self.uses_heat()`）支持瞬态 `BDF`（1–5 阶，单一固定 `Timestep Sizes(1)` / `Timestep Intervals(1)` / `Output Intervals(1)`）；固体力学在瞬态下强制设 `Quasi Stationary = Logical True`（`mod.rs` L253–L255, L326–L331；`builder.rs` L822–L833, L1301–L1303）。
  - **特征值与频域**：仅支持固体力学特征频率（含 `Eigen System Shift`）与**单频点**谐响应（`freq_steps > 1` 直接报错返回）；明确拒绝 `LinearBuckling` 与 `TopologyOptimization`（`mod.rs` L356–L360；`builder.rs` L1261–L1300；`runner.rs` L950–L956）。
  - **非线性与线性求解器**：`emit_linear_solver_block` 硬编码所有求解器为 `Iterative / BiCGStab / ILU0 / Max Iterations = 1000 / Tolerance = 1.0e-10` 与 `Steady State Convergence Tolerance = 1.0e-6`（`builder.rs` L86）；仅 `FlowSolve` 追加 `Stabilize = Logical True` 与 `Nonlinear System Max Iterations = 25 / Tolerance = 1.0e-5`（`builder.rs` L1304）；无直接求解器（UMFPACK/MUMPS）、无 Newton 线搜索、无变步长数组、无收敛失败中止（`Linear System Abort Not Converged`）配置。

---

## 3. 几何/CAD、网格生成与材料/边界配置

| 能力项 | AltElmer/ElmerStudio | ElmerGUI (官方) | PhysicsCraft `comsolui/src/sif/` |
| --- | --- | --- | --- |
| **几何建模与 CAD 导入** | 基于 **gmsh / OpenCASCADE**：内置 Block/Sphere/Cylinder/Cone/Torus/Ellipsoid/Rectangle/Circle/Ellipse/Polygon、工作平面+拉伸/旋转、布尔运算、变换/阵列、2D 圆角/倒角、参数曲线；支持 **STEP/IGES/BREP** 导入（v1.2.0 修复多体 STEP 保持实体与每体一域） | 基于 **OCE**（Open CASCADE Community Edition）导入 CAD；不具备 COMSOL 式参数化建模树；对 `.stl` 等无边界标记格式提供基于尖锐边检测（默认 20°）的边界分割与合并工具 | 本模块不负责几何/CAD，直接接收上层 `MeshData`（四面体体网格+三角形边界面） |
| **网格生成与转换** | 1) **gmsh → 原生 Elmer 网格**（含父单元），支持物理控制网格（Extremely fine…coarse，流体/声学自动校准，含 λ/5 准则）、用户控制 Size / Free Tet / Free Tri / Free Quad / 分级 Distribution / 2D 边界层、统计与质量图；2) 可选 **ElmerGrid** 结构化网格（轴对齐矩形/长方体） | 内置 **ElmerGrid**，可选 **Netgen (`nglib`)** 与 **Tetgen (`tetlib`)**；亦可通过 ElmerGrid 转换 Gmsh `.msh` 等外部网格格式 | **跳过 Gmsh/ElmerGrid**：`write_elmer_mesh` 直接写出原生 Elmer 网格文件（`mesh.header` / `mesh.nodes` / `mesh.elements` / `mesh.boundary` / `mesh.names`），体单元 504（四面体），边界面 303（三角形），通过 O(N) 面映射计算父体单元（`mod.rs` L7–L11, L589） |
| **实体选择与装配** | 基于位置编号、点击/悬停高亮、**关联重编号 Selection**、Box Selection、Form an Assembly（Mortar BCs） | 支持在图形窗口 Alt+双击设边界属性，按 Body / Boundary 列表管理 | 上层几何 ID 映射；已实现 `plan_elmer_mortar` 生成 `Apply Mortar BCs = Logical True`（`mod.rs` L979–L988；`builder.rs` L80–L81） |
| **材料库配置** | 内置 **20 种材料** + 用户材料，含 Material Contents 必填属性状态校验；支持随场变量/坐标变化的 **MATC 表达式**（自动触发非线性迭代） | Material 窗口手动定义或从库选择，对应 SIF `Material` 段 | 导出 `Material` 段，支持表达式求值与 `Heat Expansion Coefficient` / `Reference Temperature`（`builder.rs` L851, L1074–L1081）；**未内置独立 Elmer 材料库/温度相关属性自动切非线性机制** |
| **边界条件覆盖** | 覆盖传热（含表面-环境辐射）、结构（含总力、弹簧、滚支、Rayleigh 阻尼）、电、磁（2D）、流（含滑移/开放边界/Normal flow/壁面函数）、声、传质、电化学 | 覆盖 Elmer 标准边界条件菜单（需按求解器模块匹配） | 覆盖传热（温度/热流/对流，**无辐射**）、静电（接地/电势/表面电荷）、静电流（接地/电势/法向电流密度）、结构（固定/指定位移/轴对齐与法切向滚支/力/Rayleigh 阻尼，**无弹簧/重力/总力**）、流体（速度/压力/对称法切向，**无滑移壁/开放边界/重力/Boussinesq**） |

来源：[AltElmer/ElmerStudio README](https://github.com/AltElmer/ElmerStudio)、[ElmerGUI Manual (Elmer 26.1)](https://mirrors.nic.funet.fi/pub/sci/physics/elmer/doc/ElmerGUIManual.pdf)、[Get Started with Elmer](https://mirrors.nic.funet.fi/pub/sci/physics/elmer/doc/GetStartedElmer.pdf)、本地源码 `mod.rs` & `builder.rs`。

---

## 4. 求解作业管理与后处理/可视化能力

| 能力项 | AltElmer/ElmerStudio | ElmerGUI (官方) | PhysicsCraft `comsolui/src/sif/` |
| --- | --- | --- | --- |
| **本地串行求解** | 后台运行 `ElmerSolver`，自动按优先级探测 Elmer 目录（偏好设置 / `--elmer-home` / `ELMER_HOME` / 内置 / PATH） | `Run → Start solver` 启动 `ElmerSolver` | `spawn_elmer_solver` 后台启动 `ElmerSolver case.sif`，支持原子取消 (`AtomicBool`) |
| **本地并行 / MPI** | 支持设置 `Study > Number of MPI processes`：自动探测 `mpiexec`（含 Homebrew/MacPorts、`/usr/lib64/openmpi/bin`、MS-MPI）、调用 **ElmerGrid** 分区、启动 **`ElmerSolver_mpi`**；若缺组件则诚实降级串行并在 Messages 说明原因；MPI 下自动切 BiCGStab+ILU0 并关 Newton line search | `Run → Parallel settings` 配置进程数、MPI 启动命令及 `ElmerGrid -partdual -metiskway %n` 分区命令，调用 `ElmerSolver_mpi`（无 `ElmerSolver_mpi` 时菜单置灰） | **完全未实现**：`mod.rs` 中 `MPI` / `mpiexec` / `ElmerSolver_mpi` 命中均为 0；仅单进程启动 `ElmerSolver` |
| **收敛监控与日志** | 实时 Convergence Plot、Progress、Log、Messages 窗格；**线性不收敛中止**、Newton/耦合超限标记为未收敛；瞬态求解期间实时更新探针表/图 | 运行时弹出 Log 窗口（语法高亮）与 Convergence Monitor，支持 `Run → Kill solver` | `parse_elmer_line` 解析 stdout 残差、稳态迭代、时间步、特征值，通过 `SolverMsg::Progress` / `Log` 流式推送；但**结束时硬编码 `converged: true`**（`runner.rs` L1135, L1212），未真正校验 Elmer 是否收敛 |
| **结果格式** | VTU 结果读取，`.esm` 打包保存；支持导出 Image、GIF/PNG 序列动画、CSV、VTU、HTML 报告 | 输出结果文件（VTU 等）供外部分析 | `ResultOutputSolver` 固定输出 **ASCII VTU**（`Binary Output = False`, `Single Precision = False`），通过 `find_latest_vtu` / `find_all_vtus` 回读（`builder.rs` L1256；`runner.rs` L94–L139） |
| **内置后处理/可视化** | **极强（基于 VTK）**：3D/2D/1D/极坐标绘图组；Surface/Volume/Slice/Multislice/Isosurface/Contour/Arrow/Streamline/Mesh/Line/Annotation/Deformation/Selection/Color Expression/Line Graph/Point Graph/Table Graph/Radiation Pattern/Directivity；Cut Line/Point/Plane、Parametric Extrusion、Revolution 2D、Mirror、Grid 2D/3D 等可链式数据集；Derived Values（积分/平均/极值/点值/全局）与点击拾取估值（Evaluation 2D/3D）；2D 轴对称自动 $2\pi r$ 旋转积分 | **弱**：早期依赖已淘汰的 ElmerPost 或简化版 ElmerVTK，官方手册与流程推荐直接调用 **ParaView** 查看结果 | **轻量回读**：仅回读主字段（`temperature` / `potential` / `displacement` / `velocity`）及可选辅助场至 PhysicsCraft 自有 3D 视口，无独立 ElmerStudio 式派生数据集/切片/流线/探针表体系 |

来源：[AltElmer/ElmerStudio README](https://github.com/AltElmer/ElmerStudio)、[Releases v1.1.1 / v1.2.0](https://github.com/AltElmer/ElmerStudio/releases)、[ElmerGUI Manual](https://mirrors.nic.funet.fi/pub/sci/physics/elmer/doc/ElmerGUIManual.pdf)、[ElmerSolver Manual](https://www.dma.uvigo.es/files/cursos/elmer2/Manuales/ElmerSolverManual.pdf)、[Get Started with Elmer](https://mirrors.nic.funet.fi/pub/sci/physics/elmer/doc/GetStartedElmer.pdf)、本地源码 `builder.rs` & `runner.rs`。

---

## 5. PhysicsCraft 现有 Elmer 后端关键差距清单

基于上述一手资料与 `comsolui/src/sif/` 源码的直接对照，核心差距按优先级归纳如下：

1. **求解器控制与收敛诚实性差距（高优先级·工程可靠性）**
   - `runner.rs` L1135 / L1212 在 `ElmerSolver` 退出码为 0 时直接硬编码 `converged: true`，缺少像 ElmerStudio 一样的线性/非线性未收敛检测与 `Linear System Abort Not Converged` / 状态透传。
   - `builder.rs` L86 硬编码 `BiCGStab + ILU0`，缺少直接求解器（UMFPACK 串行 / MUMPS 并行）选项与失败降级策略。
2. **并行计算 / MPI 空白（高优先级·算力基线）**
   - 当前仅单进程 `ElmerSolver`；相比 ElmerStudio 和 ElmerGUI 均已具备 `ElmerGrid` 网格分区 + `mpiexec` + `ElmerSolver_mpi` 调度及缺失组件提示。
3. **物理场与 Elmer SIF 卡片覆盖缺口（中~高优先级·能力边界）**
   - 缺失：`HelmholtzSolver`（声学）、`MagnetoDynamics2D` / `MagnetoDynamics2DHarmonic` + `CalcFields`（磁/涡流）、`AdvectionDiffusion`（传质）、`ModelPDE`（通用 PDE）、`SmitcSolver`（2D 板）、`FluxSolver`（热通量/梯度精确计算）、`KESolver`（湍流）。
   - 现有物理场内部缺口：传热无**表面-环境辐射**与**相变**；流体无**重力/Boussinesq 浮力**、**滑移壁/开放边界**；结构无**弹簧基础/重力/总力**、**大变形/预应力模态/屈曲**；瞬态不支持**多段变步长数组**与结构 **Bossak** 时间积分；频域**不支持多频点扫频**（`freq_steps > 1` 报错）。
4. **VTU I/O 性能与结果提取差距（中优先级·体验）**
   - 当前固定输出 ASCII VTU（`Ascii Output = Logical True`），在大网格瞬态/多模态下磁盘 I/O 与解析开销高于二进制 VTU；且未实现 `ElmerStudio` 级别的通量/反力精确积分、派生数据集与运行期探针（Probes）。
5. **交互与校验机制差距（中优先级·可用性）**
   - 缺少 SIF 关键字静态校验（类似 ElmerStudio 防止拼错静默忽略）以及原生「查看/导出当前 SIF」和 `Additional Elmer solver keywords` 逃生舱。
   - `mod.rs` L328 校验提示与 `supports_transient()`（L253–L255）存在口径不一致（注释/报错称仅支持固体传热或焦耳热，但代码允许所有 `uses_heat()` 模式）。

---

## 6. 建议的参考借鉴路径

若 PhysicsCraft 后续演进 Elmer 后端，可优先对标 ElmerStudio 的四项低成本高收益实践：
1. **收敛状态诚实化**：解析 Elmer stdout 收敛标志，在 `CaseSolution.stats.converged` 中如实反映未收敛状态，并可配置 `Linear System Abort Not Converged`。
2. **求解器策略升级**：为串行小/中等规模问题引入直接法（UMFPACK）与可配置 `Nonlinear System` / `Line Search` 选项；再逐步补齐 `ElmerGrid` + `ElmerSolver_mpi` 并行管线。
3. **补齐高频 SIF 卡片**：优先补入 `FluxSolver`、辐射边界、Boussinesq 浮力、多频点谐响应扫频及 `Timestep Sizes/Intervals` 变步长数组；中长期评估 `HelmholtzSolver`、`MagnetoDynamics2D` 与 `ModelPDE`。
4. **二进制 VTU 与逃生舱**：升级 ASCII VTU 解析器以支持 Binary VTU（降 I/O），并保留 `Additional Elmer solver keywords` 级可扩展入口。

---

## UNVERIFIED / GAPS:
- `https://altelmer.github.io/ElmerStudio/known-limitations.html` 与 `https://altelmer.github.io/ElmerStudio/capabilities.html` 在本次 `google:browse` 中无法直接访问，相关已知限制与能力台账结论均已交叉核对自 [AltElmer/ElmerStudio GitHub README](https://github.com/AltElmer/ElmerStudio) 与 [Releases](https://github.com/AltElmer/ElmerStudio/releases)（两页链接亦被 README 和 Releases 直接引用）。
- YouTube `@masoudmim` 提及的同名独立项目 ElmerStudio 因搜索结果中 GitHub URL 被截断，未能验证其仓库内容与技术细节；本报告结论聚焦于活跃且可核实的 `AltElmer/ElmerStudio` 与官方 `ElmerGUI`。
- PhysicsCraft 上层 UI/网格生成模块（`comsolui/src/sif/` 之外）未在本次工单范围内详查，涉及上层 CAD/网格/后处理视口的对比仅基于 `src/sif/` 接口契约与公开行为。
