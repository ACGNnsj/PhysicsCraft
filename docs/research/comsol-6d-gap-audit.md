# PhysicsCraft 与 COMSOL Multiphysics 六大维度现状差距审计报告

> 对应工单：Wayfinder 调研工单「审计 PhysicsCraft 与 COMSOL 六大维度现状差距」（GitHub Issue #53）  
> 审计对象：`/working_dir/c_1c9c98ea8bbd8211/comsolui/src/`（纯 Rust，78,395 行源码，只读审计，无仓库写操作）  
> 对标基线：COMSOL Multiphysics 官方参考手册与模块文档（`doc.comsol.com`）  
> 审计日期：2027-01-01  

---

## 核心结论

PhysicsCraft 已建成可独立运行的纯 Rust 多物理场仿真工作台（内置 9 类物理场、7 类研究、4 大开源后端闭环与无头 CLI 批处理），但在**几何参数化草图约束、非四面体/边界层网格与质量诊断、非线性本构/接触/湍流/多相/低频电磁、通用全耦合/分离式求解器与续算、外部后端双向保真一致性，以及表达式驱动后处理/动画/非局部耦合算子**六大维度上仍处于 COMSOL 核心能力的早期子集阶段。

---

## 审计方法与状态口径

- **已有**：仓库源码中存在完整、可直接调用或导出回读的实现（含对应数据结构、求解/导出路径与测试）。
- **部分实现**：仅覆盖基础子集、特定物理场/后端受限，或依赖简化假设（例如仅小变形、仅四面体、仅固定步长、无完整 GUI/算法闭环）。
- **缺失**：在 `src/` 核心模块中未检索到对应数据模型、算法实现或外部卡片映射。

---

## 维度 ①：几何 / CAD 与参数化草图

COMSOL 参考基线：[Overview of the Reference Manual](https://doc.comsol.com/v2027/help/comsol/comsol_ref_introduction.19.11)、[CAD Import Module User's Guide](https://doc.comsol.com/6.3/doc/com.comsol.help.cad/CADImportModuleUsersGuide.pdf)、[Introduction to the CAD Import Module](https://doc.comsol.com/6.3/doc/com.comsol.help.cad/IntroductionToCADImportModule.pdf)。

| 子项 | COMSOL 一手能力定义 | PhysicsCraft 状态 | 源码路径与事实证据 | 核心差距说明 |
|---|---|---|---|---|
| 3D 基本体素与表达式参数化 | 长方体、圆柱、球、圆锥、圆环、参数化表达式驱动 | **已有** | `src/model/mod.rs`（`GeometryKind::{Box, Cylinder, Sphere, Cone, Torus}`）、`src/geometry.rs`（`eval_geom`） | 支持符号表达式尺寸、位置与预览三角化 |
| 2D 工作平面草图与拉伸/旋转 | Work Plane + 2D 草图 + Extrude / Revolve | **部分实现** | `src/model/mod.rs`（`WorkPlane`, `Extrude2D`, `Revolve2D`）、`src/geometry.rs`（`preview_extrude2d`, `preview_revolve2d`）、`src/app/sketch_ui.rs` | 仅支持 `u0,v0; u1,v1; ...` 多边形折线与可选圆角，不支持样条曲线、圆弧/椭圆原语与自由草图布尔 |
| 2D 草图几何约束求解 | 尺寸约束、重合/平行/垂直/相切/等长等参数化约束 | **缺失** | `src/app/sketch_ui.rs`（正则检索 `constraint/约束/tangent/parallel/perp/coincid/equal/dim` 为 0 命中） | 无 2D 约束求解器，无法自动维护草图拓扑与尺寸驱动联动 |
| 3D 特征操作（圆角/镜像/布尔） | Fillet、Chamfer、Mirror、Array、Union/Difference/Intersection、Partition | **部分实现** | `src/model/mod.rs`（`Fillet`, `Mirror`, `Boolean`）、`src/geometry.rs`（`is_fillet_source_supported`, `preview_boolean`） | 缺乏倒角（Chamfer）、扫掠（Sweep）、放样（Loft）、壳/抽壳（Shell）及任意边级选择圆角 |
| 装配体与一致性界面 | Form Union / Form Assembly、Identity Pair / Contact Pair | **部分实现** | `src/model/mod.rs`（`GeometryFinalization::{FormUnion, FormAssembly}`, `IdentityPair`） | 支持 Form Union / Assembly 及自动识别共面一致对（含热接触阻/法向惩罚刚度字段），缺乏复杂装配体配合与多级零件树 |
| CAD 导入（STEP/IGES/BREP/Parasolid） | 原生 CAD 内核导入 STEP/IGES/ACIS/Parasolid、修复与去特征（Defeaturing/Repair） | **部分实现** | `src/geometry.rs`（`parse_stl`, `parse_obj`）、`src/gmsh.rs`（`GmshSource::CadFile` 经 Gmsh OpenCASCADE 导入 STEP/IGES） | 本身无 B-Rep/OCCT 内核；STEP/IGES 依赖外部 Gmsh 转 `.msh`，不支持 Parasolid/ACIS、几何修复、去小特征与虚拟几何操作 |
| 拓扑实体选择（面/边/点） | 基于 B-Rep 拓扑 ID 的域/边界/边/点持久选择集 | **部分实现** | `src/geometry.rs`（`classify_shape_boundary_bin`, `boundary_id`）、`src/mesh_import.rs`（`group_boundary_faces_by_feature_angle`） | 依赖 6 向法向分箱（`-X/+X/-Y/+Y/-Z/+Z`）或特征角分组，缺乏基于 B-Rep 拓扑面的持久 ID 与边/点级选择 |

---

## 维度 ②：网格与单元类型

COMSOL 参考基线：[Mesh Creation Functions](https://doc.comsol.com/6.4/doc/com.comsol.help.llmatlab/llmatlab_ug_model.6.21.html)、[Submarine Cable Geometry & Mesh 3D](https://doc.comsol.com/6.4/doc/com.comsol.help.models.acdc.submarine_cable_07_geom_mesh_3d/submarine_cable_07_geom_mesh_3d.html)、[Mesh Element Quality](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_mesh.24.24.html)、[Mesh Plots](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_mesh.24.26.html)。

| 子项 | COMSOL 一手能力定义 | PhysicsCraft 状态 | 源码路径与事实证据 | 核心差距说明 |
|---|---|---|---|---|
| 四面体网格生成与 5 级预设 | Free Tetrahedral + `hauto` 预设分级 | **已有** | `src/mesh.rs`（`generate_mesh`）、`src/model/mod.rs`（`MeshPreset` 5 级） | 内置结构化/体素化四面体网格器，并支持 Gmsh 外部四面体网格 |
| 一阶 / 二阶单元 | P1/P2/P3+ 高阶单元与曲面几何形函数 | **部分实现** | `src/model/mod.rs`（`ElementOrder::{LinearP1, QuadraticP2}`）、`src/fem/p2.rs`（`P2Mesh`, Tet10/Tri6） | 仅支持 Tet4（P1）与 Tet10（P2）；不支持三次及以上高阶拉格朗日/Serendipity 单元及曲面高阶几何节点可视化 |
| 六面体 / 棱柱 / 金字塔 / 四边形单元 | Free Quad / Mapped / Swept（Hex/Prism）混合网格 | **缺失** | `src/mesh_import.rs` L520–554（`is_unsupported_3d_elem_type` 明确拒绝类型 5/6/7/12/13/14/17/18/19，仅接受类型 4/11 四面体） | 内置与导入管线均仅支持四面体，不支持六面体、三棱柱、金字塔及 2D 四边形网格 |
| 边界层网格（Boundary Layers） | 流体/电磁趋肤效应近壁面拉伸层、层数/拉伸率/首层厚度控制 | **缺失** | `src/mesh.rs` 检索 `boundary_layer` 仅指体素同步逻辑，无壁面棱柱/边界层加密生成 | 无法为 CFD 近壁面或高频电磁趋肤深度生成各向异性边界层网格 |
| 扫掠网格（Swept Mesh） | 沿路径/方向将 2D 源面扫掠为 3D Hex/Prism | **缺失** | `src/mesh.rs` 无 swept/extrude 网格操作 | 大长径比薄壁/管道几何只能用四面体划分，自由度开销高 |
| 局部尺寸场 | 全局/域/边界/边/点级 Size、`hmin/hmax/hgrad/hcurve` | **部分实现** | `src/model/mod.rs`（`MeshSettings::domain_size_factors`）、`src/gmsh.rs` | 仅支持分域统一缩放系数（0.25–2.0），不支持边界/边/点级尺寸控制与曲率/窄缝分辨率参数 |
| 自适应网格细化（AMR） | 误差估计器驱动的 Regular / Longest-edge 细化、粗化与重网格化 | **部分实现** | `src/amr.rs`（`compute_element_error_indicators`, `refine_mesh_adaptive`, Longest-Edge Bisection） | 支持 1–3 轮最长边二分局部细化；不支持网格粗化（coarsening）、多场联合误差泛函权重、拓扑优化/大变形自动重网格化 |
| 网格质量诊断与可视化 | Skewness、Max angle、Volume/circumradius、Condition number、Growth rate、Element Filter 绘图 | **缺失** | `src/mesh.rs` 与 `src/model/results_cfg.rs` 均无质量指标计算/绘图枚举 | 无歪斜度/长宽比/雅可比/条件数统计面板，也无按单元质量过滤的 3D 云图 |

---

## 维度 ③：物理场与非线性 / 耦合深度

COMSOL 参考基线：[Overview of the Reference Manual](https://doc.comsol.com/v2027/help/comsol/comsol_ref_introduction.19.11)、[Hyperelastic Material](https://doc.comsol.com/v2027/help/sme/sme_ug_solid.07.010)。

| 子项 | COMSOL 一手能力定义 | PhysicsCraft 状态 | 源码路径与事实证据 | 核心差距说明 |
|---|---|---|---|---|
| 传热（稳态/瞬态/非线性） | 导热、对流、辐射、相变、温度相关物性 | **部分实现** | `src/model/mod.rs`（`HeatTransfer`）、`src/fem.rs`（`solve_heat_nonlinear_picard`, `eval_k`） | 已有线性/温度相关导热、Robin 对流、热接触阻；缺失表面对表面辐射（S2S）、参与介质辐射与相变潜热 |
| 固体力学：线弹性与 2D/轴对称 | 3D / 平面应力 / 平面应变 / 轴对称、壳/板/梁/桁架 | **部分实现** | `src/fem/solid.rs`、`src/fem/solid_2d.rs`（`SolidFormulation` 4 种模式） | 已覆盖 3D/平面应力/平面应变/轴对称实体；缺失壳（Shell）、板（Plate）、梁（Beam）、桁架（Truss）结构接口 |
| 固体力学：弹塑性 | 各向同性/随动硬化、屈服准则、蠕变、粘弹性 | **部分实现** | `src/fem/plasticity.rs`（`j2_radial_return`, `j2_plane_stress_return`） | 仅支持小应变 J2 von Mises 线性各向同性硬化；缺失随动硬化、Drucker-Prager/Mohr-Coulomb、蠕变与粘弹性 |
| 固体力学：大变形 / 超弹性 | 几何非线性（Green-Lagrange）、Neo-Hookean / Mooney-Rivlin / Ogden | **缺失** | `src/fem/` 全目录检索 `hyperelastic/mooney/neo_hookean/ogden/large_deform/piola` 0 命中 | 仅小应变线弹性与小应变 J2 塑性，无几何非线性与超弹性本构 |
| 固体力学：接触力学 | 法向单边接触（罚/增广拉格朗日）、库仑摩擦、自接触、分离/滑移 | **缺失 / 极早期** | `src/fem.rs` L1816–1820（`IdentityPair` 仅恒定法向惩罚刚度 `contact_stiffness` 绑定耦合） | 无间隙开合判断（active-set / unilateral contact）、无摩擦切向滑移、无增广拉格朗日接触对 |
| 流体：层流与共轭传热 | 稳态/瞬态不可压缩/可压缩 N-S、共轭传热 | **部分实现** | `src/fem/fluid.rs`（PSPG+SUPG 稳定化 P1-P1 Picard，`solve_laminar_flow_steady`, `solve_conjugate_heat_steady`） | 内置仅支持 3D 稳态/瞬态不可压缩层流与简化 Boussinesq/能量方程单向或弱耦合 CHT |
| 流体：湍流与多相流 | k-ε / k-ω SST / Spalart-Allmaras / LES、VOF / Level Set / Phase Field / Euler-Euler | **缺失（内置）** | `src/fem/` 全目录检索 `turbulen/k_omega/k_epsilon/multiphase/vof/level_set` 0 命中 | 内置求解器完全无湍流与多相流；湍流（k-ω SST / k-ε）仅通过外部 OpenFOAM 后端提供 |
| 低频电磁（磁场/涡流/感应） | Electrostatics / Electric Currents / Magnetic Fields (A/H) / 感应加热 / 电机旋转 | **部分实现** | `src/model/mod.rs`（`Electrostatics`, `ElectricCurrents`, `JouleHeating`） | 仅涵盖静电场、静电流场与焦耳热；缺失磁场（Magnetic Fields）、频域涡流、磁-热感应加热与麦克斯韦应力张量 |
| 弱形式 / 通用 PDE 接口 | Coefficient Form PDE、General Form PDE、Weak Form PDE | **缺失** | `src/model/mod.rs`（`PhysicsKind` 固定 9 枚举）、`src/fem/` 检索 `weak_form/pde_interface` 0 命中 | 无法让用户自定义控制方程、弱形式测试函数与边界弱贡献 |
| 多物理场双向耦合 | 单体全耦合与任意多场双向耦合编排 | **部分实现** | `src/model/mod.rs`（预设 `JouleHeating`, `ThermalStress`, `ElectroThermalStress`, `ConjugateHeatTransfer`） | 仅内置 4 种硬编码耦合组合（主要为顺序/Picard 迭代），缺乏可组合的多物理场节点与通用双向耦合框架（如流固耦合 FSI） |

---

## 维度 ④：研究类型与求解器控制

COMSOL 参考基线：[Stationary Study Extensions](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_solver.36.015.html)、[Common Study Step Settings](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_solver.36.011.html)、[The General Optimization Study](https://doc.comsol.com/v2027/help/opt/opt_ug_solver.8.06)、[Choosing the Right Linear System Solver](https://doc.comsol.com/v2027/help/comsol/comsol_ref_solver.38.160)、[Stationary Analysis](https://doc.comsol.com/v2027/help/sme/sme_ug_modeling.05.003)。

| 子项 | COMSOL 一手能力定义 | PhysicsCraft 状态 | 源码路径与事实证据 | 核心差距说明 |
|---|---|---|---|---|
| 稳态 / 瞬态 / 模态 / 频域 / 屈曲 | Stationary、Time Dependent、Eigenfrequency、Frequency Domain、Linear Buckling | **已有** | `src/model/mod.rs`（`StudyKind` 7 类）、`src/fem/{transient,freq,buckling}.rs`、`src/fem/solid.rs` | 已覆盖 5 类主流研究，瞬态含 BDF1/BDF2/CN + 自适应时间步 |
| 拓扑优化与通用参数优化 | SIMP 拓扑优化 + 梯度法（MMA/SNOPT）/ 无梯度（Nelder-Mead/EGO）参数/形状优化 | **部分实现** | `src/fem/topology.rs`（SIMP + OC 迭代） | 仅支持结构柔度最小化 SIMP 拓扑优化；缺失通用目标/约束参数优化、灵敏度分析与形状优化 |
| 参数化扫描与辅助延拓扫描 | Parametric Sweep（嵌套/组合）+ Auxiliary Sweep（非线性载荷延拓 continuation） | **部分实现** | `src/model/mod.rs`（`StudyConfig::{sweep_parameter, sweep_values}`） | 仅支持单参数列表扫描；缺失多参数笛卡尔积/组合扫描与非线性路径延拓（Continuation）配置 |
| 直接求解器 | 多线程稀疏直接求解器（PARDISO / MUMPS / SPOOLES），支持非对称与大规模内存外求解 | **部分实现** | `src/fem/direct.rs`（`solve_direct_ldlt`，RCM + Skyline LDLᵀ，`MAX_SKYLINE_ENTRIES = 64_000_000`） | 仅支持对称矩阵的 Skyline LDLᵀ（约 512MB 上限、适合 ≤ ~1 万自由度），缺乏多前线/超节点 LU/LDLᵀ（支持非对称 CFD/耦合矩阵） |
| 迭代求解器与预条件 | GMRES / BiCGSTAB / CG + AMG（代数多重网格）/ Vanka / ILU 预条件 | **部分实现** | `src/fem/solver.rs`（`Ilu0Precond`）、`src/fem.rs`（`solve_cg`）、`src/fem/fluid.rs`（`solve_bicgstab`）、`src/fem/freq.rs`（复数 BiCGSTAB） | 缺少 GMRES 与 AMG 代数多重网格预条件器，大规模 3D 病态多物理场/CFD 迭代收敛性受限 |
| 分离式 vs 全耦合非线性控制 | 可切换 Segregated / Fully Coupled、阻尼牛顿（Automatic/Constant/Double Dogleg）、雅可比更新策略 | **缺失** | `src/fem.rs`（硬编码 `solve_heat_nonlinear_picard` / `solve_joule_nonlinear_picard`）、`src/fem/plasticity.rs`（硬编码 NR） | 用户无法在 UI/配置中选择分离式或全耦合求解策略，也无法配置阻尼牛顿、雅可比更新频次与线搜索 |
| 续算 / 检查点 / 研究步串联 | 从上次解/指定时间步续算（Continue / Restart）、多研究步顺序串联（如稳态→频域预应力） | **缺失** | `src/fem/` 与 `src/model/mod.rs` 无 checkpoint/restart 或 Study Step 列表 | 仅支持单一 `StudyConfig::kind`；无断点续算、无自定义多步研究序列串联 |

---

## 维度 ⑤：外部后端覆盖率与双向保真

| 后端 | 已覆盖能力（源码证据） | 缺失 / 不一致的关键能力（源码证据） | 2D / 轴对称 / 高阶 / 非线性 / 多物理场一致性 |
|---|---|---|---|
| **Gmsh** (`src/gmsh.rs`) | 参数化 `.geo` 生成、基本体素/拉伸/旋转/圆角/布尔、Form Union Fragment、多域尺寸场、STEP/IGES 导入（统一米制）、P1/P2 `.msh`（ASCII/二进制）导出与回读 | 无边界层/棱柱/六面体/扫掠网格生成；`mesh_import.rs` 拒收非四面体 3D 单元；无 CAD 修复与虚拟拓扑去特征控制 | **高阶/多域四面体一致**；不支持混合单元与 2D 平面直连输出 |
| **Elmer FEM** (`src/sif/`) | `HeatSolve` / `StatElecSolve` / `StatCurrentSolve` / `JouleHeating` / `StressSolve` / `ThermalStress` / `ElectroThermalStress` / `FlowSolve` / `CHT` 共 9 模式、瞬态 BDF 1–5、Mortar 一致对、VTU 回读 | `sif/mod.rs` L356–361 明确不支持 `LinearBuckling` 与 `TopologyOptimization`；瞬态仅支持传热/焦耳热；无 J2 塑性/超弹性/大变形/单边接触；特征频率移位与 ν 不支持空间坐标表达式 | **物理场覆盖最广**，但非线性结构/屈曲/拓扑优化与内置不一致；`ThermalStress`/`Eigenfrequency` 有专用退化约束 |
| **CalculiX (`ccx`)** (`src/calculix.rs`) | `SolidMechanics` / `HeatTransfer` / `ThermalStress`、`C3D4`/`C3D10` 与 2D `CPS`/`CPE`/`CAX` 导出、`*PLASTIC`、`*BUCKLE`、`*FREQUENCY`、`*STEADY STATE DYNAMICS`、`*COUPLED TEMPERATURE-DISPLACEMENT`、`*CONTACT PAIR`/`*GAP CONDUCTANCE`、`.frd`/`.dat` 回读 | `validate_calculix_project` L114–156 不支持电磁/焦耳热/流体/参数扫描/拓扑优化；瞬态不支持自适应步长与 BDF2/CN（仅固定步长 BDF1）；热应力不支持特征频率/频域/屈曲预应力；拒绝斜向辊支承 | **结构/2D/轴对称/P2/塑性保真度最高**；但瞬态格式、多参数扫描与预应力模态存在明显断层 |
| **OpenFOAM** (`src/openfoam.rs`) | 自动生成 `polyMesh`（四面体）与字典、`simpleFoam` / `pimpleFoam` / `buoyantBoussinesqSimpleFoam` / `buoyantBoussinesqPimpleFoam`、层流 / `kOmegaSST` / `kEpsilon`、均匀体积力/热源 `fvOptions`、ASCII 场回读与单元到节点插值 | `validate_openfoam_project` L154–184 仅支持层流/CHT；瞬态仅固定步长 BDF1（拒绝自适应步长与 BDF2/CN）；**CHT 不支持对流换热 Robin 边界**；不支持多区域共轭固体导热（`chtMultiRegionFoam`）；不支持多相流/可压缩/非牛顿流体 | **唯一提供湍流（k-ω SST / k-ε）的后端**，但与内置 CHT 边界条件及时间积分格式不完全兼容 |

---

## 维度 ⑥：后处理、可视化与工程自动化

COMSOL 参考基线：[Branches and Subbranches in the Tree Structure](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_modeling.19.009.html)、[Overview of the Reference Manual](https://doc.comsol.com/v2027/help/comsol/comsol_ref_introduction.19.11)。

| 子项 | COMSOL 一手能力定义 | PhysicsCraft 状态 | 源码路径与事实证据 | 核心差距说明 |
|---|---|---|---|---|
| 3D 云图/切片/等值面/矢量/流线/形变 | Surface / Volume / Slice / Isosurface / Arrow / Streamline / Deformation | **已有** | `src/model/results_cfg.rs`、`src/results/fields.rs`、`src/render.rs`、`src/viewport.wgsl` | 支持 Viridis/Rainbow/Jet、截平面、Marching Tetrahedra 等值面、RK4 3D 流线、2D 轴对称 3D 旋转展示 |
| 派生值与积分/极值/通量/探针 | Derived Values（体积/面积/线/点积分、平均、极值、全局求值）、Table 汇总 | **部分实现** | `src/model/results_cfg.rs`（`DerivedValueKind` 10 项）、`src/results/derived.rs` | 支持域/面平均、积分、极值、法向通量积分与点探针；**缺失任意表达式求值**（如 `sqrt(ux^2+uy^2)`、自定义应力张量组合）与线积分 |
| 表达式绘图（Plot Expression） | 任意物理量/空间坐标/算子组合表达式直接绘制云图与曲线 | **缺失** | `src/model/results_cfg.rs`（`PlotQuantity` 固定 13 枚举） | 只能从硬编码枚举中选择绘图量，不支持用户输入任意后处理表达式 |
| 动画与视频导出 | 瞬态/参数扫描/模态动画播放与 GIF/MP4/AVI 导出 | **缺失** | `src/model/results_cfg.rs`（检索 `anim/video/gif/mp4` 为 0 命中） | 仅支持手动切换工况索引，无播放控件与视频/GIF 导出 |
| 数据集过滤与高级衍生数据集 | Solution / Cut Plane / Cut Line / Cut Point / Revolution / Mirror / Filter / Join | **部分实现** | `src/model/results_cfg.rs`（`DatasetKind` 4 种：Solution, CutPlane, CutLine3D, CutPoint3D） | 缺失逻辑条件过滤（Element/Surface Filter）、镜像/阵列数据集、数据集差/合（Join）与任意法向斜切平面（仅支持 X/Y/Z 轴对齐） |
| 建模树选择集与非局部耦合算子 | Explicit/Box/Cylinder/Ball/Adjacent/Boolean 选择集 + `intop`/`aveop`/`maxop`/`minop`/`genext` | **部分实现** | `src/model/mod.rs`（仅 `BoxSelectionDef`） | 仅支持轴对齐长方体框选择；**缺失非局部耦合算子**（`intop`/`aveop`/`maxop`/`minop`/拉伸映射），无法在物理场方程或边界条件中引用跨区域积分/平均量 |
| CLI 批处理与报告导出 | Batch/Cluster、Java/MATLAB API、Report Generator（HTML/DOCX/PDF 全模型文档） | **部分实现** | `src/cli.rs`（`solve`, `doctor`, `library`, `--param`, `--export-vtu/pvd/vtk/csv/derived-csv/report`, `--summary-json`, `--strict-converge`）、`src/results/mod.rs`（`export_html_report`） | 无头 CLI 工程闭环较扎实（含 JSON 摘要与退出码）；缺失参数扫描批处理调度、Python/脚本控制 API、DOCX/PDF 格式化工程报告（当前仅基础 HTML 报告） |

---

## 优先级差距总结（工程演进建议参考）

1. **求解器与非线性底座**：引入支持非对称矩阵的现代稀疏直接求解器（LU/LDLᵀ）与 GMRES/AMG 预条件，解耦分离式/全耦合框架与阻尼牛顿控制，并打通大变形/接触/超弹性与研究步续算。
2. **网格与几何拓扑内核**：引入真正的 B-Rep/OCCT 持久拓扑选择与 2D 草图约束求解，补齐非四面体单元（Hex/Prism/Quad）、边界层与扫掠网格，以及网格质量诊断指标（Skewness / Jacobian / Aspect Ratio）。
3. **表达式驱动与后端保真**：开放后处理任意表达式绘图、非局部耦合算子（`intop`/`aveop`）与弱形式 PDE 接口；收敛 CalculiX/OpenFOAM/Elmer 在瞬态格式、CHT 对流边界、预应力模态与参数扫描上的差异矩阵。

---

## 参考文档清单（COMSOL 官方文档）

1. [Overview of the Reference Manual — COMSOL Documentation](https://doc.comsol.com/v2027/help/comsol/comsol_ref_introduction.19.11)
2. [The CAD Import Module User's Guide — COMSOL 6.3](https://doc.comsol.com/6.3/doc/com.comsol.help.cad/CADImportModuleUsersGuide.pdf)
3. [Introduction to the CAD Import Module — COMSOL 6.3](https://doc.comsol.com/6.3/doc/com.comsol.help.cad/IntroductionToCADImportModule.pdf)
4. [Mesh Creation Functions — COMSOL 6.4](https://doc.comsol.com/6.4/doc/com.comsol.help.llmatlab/llmatlab_ug_model.6.21.html)
5. [Submarine Cable 7 — Geometry & Mesh 3D — COMSOL 6.4](https://doc.comsol.com/6.4/doc/com.comsol.help.models.acdc.submarine_cable_07_geom_mesh_3d/submarine_cable_07_geom_mesh_3d.html)
6. [Mesh Element Quality — COMSOL 6.4](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_mesh.24.24.html)
7. [Mesh Plots — COMSOL 6.4](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_mesh.24.26.html)
8. [Hyperelastic Material — COMSOL Documentation](https://doc.comsol.com/v2027/help/sme/sme_ug_solid.07.010)
9. [Stationary Analysis — COMSOL Documentation](https://doc.comsol.com/v2027/help/sme/sme_ug_modeling.05.003)
10. [Stationary Study Extensions — COMSOL 6.3](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_solver.36.015.html)
11. [Common Study Step Settings — COMSOL 6.3](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_solver.36.011.html)
12. [Choosing the Right Linear System Solver — COMSOL Documentation](https://doc.comsol.com/v2027/help/comsol/comsol_ref_solver.38.160)
13. [The General Optimization Study — COMSOL Documentation](https://doc.comsol.com/v2027/help/opt/opt_ug_solver.8.06)
14. [Branches and Subbranches in the Tree Structure — COMSOL 6.3](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_modeling.19.009.html)

---

**UNVERIFIED / GAPS:** 本次审计为纯静态源码只读检查与官方文档对标，未在本机实测运行 `cargo test` 或调用外部求解器二进制（`gmsh`/`ccx`/`ElmerSolver`/`simpleFoam`）；同时未逐行核查 `src/app/` 全部 UI 交互细节（如快捷键、拖拽体验与对话框细项）及 `src/external_e2e_tests.rs` 的断言覆盖阈值。
