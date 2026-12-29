# PhysicsCraft — 多物理场仿真工作台（Rust + eframe/egui + wgpu + WGSL）

以 COMSOL Multiphysics 桌面端交互范式为参考、采用纯 Rust 从零实现的跨平台多物理场仿真工作台（可执行文件 `physiccraft`）。默认采用浅色工程界面，支持深色主题一键切换，无需安装商业软件即可独立运行，同时内置 **Gmsh / Elmer / CalculiX / OpenFOAM** 四大开源外部后端闭环。

> 说明：本项目为独立 clean-room 实现，仅参考 COMSOL Multiphysics 桌面端的界面布局与工作流，不包含任何商业授权逻辑、JVM 桥接或商业求解器组件。方程排版由 `latex-rust` 渲染，内嵌字体为 STIX Two Math（SIL OFL 1.1），许可声明见 `NOTICE.md`。

## 构建与运行

```bash
cargo build --release
./target/release/physiccraft        # Linux / macOS
.\target\release\physiccraft.exe    # Windows
```

Linux 构建前需安装 X11 / GTK / OpenGL 开发库（如 `libx11-dev libxkbcommon-dev libwayland-dev libgtk-3-dev libasound2-dev libgl1-mesa-dev`）。

可选命令行参数与无头批处理模式（无需显示服务器或 GPU）：

```text
physiccraft [--open <project.json>] [--screenshot <file.png>]
physiccraft solve (<project.json> | --library <id>) [--backend internal|elmer|calculix|openfoam]
                  [--param NAME=EXPR ...] [--export-vtu <f.vtu>] [--export-pvd <dir>]
                  [--export-csv <f.csv>] [--export-derived-csv <f.csv>] [--export-report <f.html>]
                  [--summary-json <f.json|->] [--json] [--strict-converge]
physiccraft doctor [--json]
physiccraft library list [--json]
physiccraft library export <id> <output.json>
```

- `--open <path>`：启动时打开 JSON 工程文件。支持读取通过校验的 `schema_version` 0–2 旧工程并自动迁移；`schema_version` 高于 2 的文件会被拒绝并提示升级 PhysicsCraft。
- `--screenshot <path>`：自动加载并求解演示案例，渲染完成后保存窗口 PNG 并退出。
- 默认启动：加载内置演示案例但**不自动求解**，点击「生成网格」→「计算」即可运行。

## 测试与数值验证

```bash
cargo test --all-targets
```

当前包含 **130 项**自动化测试，覆盖：
- **单元测试**：表达式解析/求值、LaTeX 排版、参数依赖与循环检测、JSON 工程 `schema_version` 迁移、几何布尔与装配体（Form Union / Form Assembly）、网格与 AMR 局部加密、直接法 LDL^T / CG / BiCGSTAB+ILU0、四大外部后端导出与结果解析、后处理切片/探针/派生值/VTU/HTML 报告导出。
- **定量解析基准（`src/fem/benchmarks.rs`）**：1D 稳态热源+Robin 对流解析解与网格收敛、1D 瞬态 Fourier 级数冷却（BDF1/BDF2/CN）、3D P2 悬臂梁 Timoshenko 挠度、Euler 柱线性屈曲、J2 弹塑性单轴拉伸、Poiseuille 管道质量守恒与粘性标度、SIMP 拓扑优化柔度下降与体积守恒、几何单位换算不变性（m vs mm）。
- **真实二进制端到端测试（`src/external_e2e_tests.rs`）**：自动探测本机 `gmsh`、`ccx`、`simpleFoam`/`pimpleFoam`、`ElmerSolver`，缺失工具时自动跳过（GitHub Actions CI 默认未预装外部求解器二进制，因此外部后端实测覆盖来自本机环境）：覆盖 Gmsh 参数化与 STEP `mm -> m` 单位闭环、CalculiX 单轴拉伸与 P2 模态、OpenFOAM 层流/kOmegaSST 湍流/瞬态管道流、Elmer 导热一致性。

## 核心能力矩阵

### 1. 界面与工作流
- **顶部 Ribbon + 四栏可停靠布局**（`egui_dock`）：模型开发器树（带实时筛选）、设置面板（表达式实时校验与单位换算）、wgpu 离屏 3D 视口（4×MSAA、切片、形变叠加、矢量箭头、等值面、3D 流线、射线拾取）、底部日志/收敛残差/1D 剖线与扫描曲线。
- **全局定义**：参数表（依赖解析与循环检测）、自定义函数、变量、局部坐标系、框选择与材料库（内置铜/铝/水/空气/硅/玻璃及自定义表达式物性）。

### 2. 几何与网格
- **内置几何**：长方体、圆柱、球、圆锥、圆环、2D 多边形拉伸（`Extrude2D`）、阵列/镜像、布尔并/差/交；支持 Form Union 共形合并与 Form Assembly 装配体一致对（Identity Pair）连续性/热接触阻/法向惩罚接触。
- **CAD / 网格导入**：STL（ASCII/二进制）、OBJ、Gmsh `.msh`（v2/v4），以及通过 Gmsh OpenCASCADE 导入 **STEP / IGES** CAD 文件（自动统一为米制）。
- **网格与自适应**：5 级预设、P1 一阶 / P2 二阶四面体、分域局部加密系数、误差驱动的自适应网格细化（AMR / Longest-Edge Bisection）。

### 3. 九大物理场 × 七类研究
- **物理场接口**：
  1. 固体传热（`ht`，含非线性温度相关导热、对流、装配体热接触阻）
  2. 静电场（`es`）
  3. 电流（`ec`）
  4. 焦耳热（`jh`，电-热双向耦合）
  5. 固体力学（`solid`，线弹性、P2 二阶单元、J2 弹塑性）
  6. 热应力（`ts`，热-力耦合）
  7. 电-热-力三场耦合（`ets`）
  8. 层流（`spf`，Navier-Stokes 稳态/瞬态）
  9. 共轭传热（`cht`，流-热耦合）
- **研究类型**：稳态、参数扫描、瞬态（BDF1 / BDF2 / Crank-Nicolson + 自适应时间步）、特征频率（模态）、频域（Rayleigh 阻尼扫频）、线性屈曲、SIMP 拓扑优化。

### 4. 四大开源外部工具链闭环
- **Gmsh**（`src/gmsh.rs`）：参数化 `.geo` 导出、STEP/IGES 网格化与 `.msh` 回读。
- **Elmer FEM**（`src/sif/`）：自动生成 `case.sif` 与原生网格、Mortar 一致对、`ElmerSolver` 后台运行与 VTU 回读。
- **CalculiX (`ccx`)**（`src/calculix.rs`）：导出 `case.inp`（P1/P2、弹塑性、模态、屈曲、热应力）、后台求解与 `.frd`/`.dat` 回读。
- **OpenFOAM**（`src/openfoam.rs`）：生成标准 `polyMesh` 与算例字典（`simpleFoam` / `pimpleFoam` / `buoyantBoussinesq*`、层流 / `kOmegaSST` / `kEpsilon`）、自动探测 `WM_PROJECT_DIR`/`FOAM_ETC` 与 ASCII 场回读。
- **通用外部求解器协议**（`external/PROTOCOL.md`）：通过 `job.json` 对接任意自定义脚本或求解器（附带 `external/example_solver.py` 仅演示协议、输出为合成场，非真实有限元求解结果）。

### 5. 后处理与导出
- 表面云图、剖切面云图、点探针、1D 剖线、派生值（体积/面积积分、通量）、矢量箭头、形变网格、Marching Tetrahedra 等值面、RK4 3D 流线。
- 导出：CSV、VTK / VTU + PVD 时间序列（ParaView 兼容）、独立 HTML 仿真报告、JSON 工程文件（`format: "multifield-workbench-project"`，`schema_version: 2`）。

## 源码结构

```text
src/
  main.rs                 CLI 分发、窗口与 eframe 启动
  cli.rs                  无头批处理 CLI（solve / doctor / library / 结构化导出）
  expr.rs                 零依赖数学表达式解析与求值
  model/                  工程数据模型、schema_version 迁移、参数求值与演示案例
  geometry.rs             几何解析、布尔、边界命名、STL/OBJ 导入与预览三角化
  mesh.rs + amr.rs        四面体网格生成、表面提取、空间哈希定位器与 AMR 细化
  mesh_import.rs          Gmsh .msh (v2/v4) 与 STL 网格导入
  fem.rs + fem/           CSR、直接/迭代求解器、9 物理场装配、屈曲/弹塑性/拓扑优化与解析基准
  results/                色带、切片、探针、剖线、等值面、流线、派生值、CSV/VTK/HTML 导出
  vtu_export.rs           VTU / PVD 时间序列导出
  gmsh.rs                 Gmsh 外部网格器与 STEP/IGES CAD 管线
  sif/                    Elmer FEM .sif 导出与 ElmerSolver 后台运行
  calculix.rs             CalculiX (ccx) .inp 导出与 .frd/.dat 回读
  openfoam.rs             OpenFOAM polyMesh/算例导出与求解器后台运行
  external.rs             通用外部求解器 job.json 协议
  external_e2e_tests.rs   四大外部工具真实二进制端到端验证测试
  render.rs               wgpu 离屏 3D 渲染器
  viewport.wgsl           表面/线框/云图/剖切/形变着色器
  app/                    桌面 UI（主状态、Ribbon、模型树、设置、图形、底部面板、控件）
  math_render.rs          LaTeX 方程排版与 egui 纹理缓存
  theme.rs + fonts.rs     深/浅主题调色板与中文字体回退
external/                 外部求解器协议文档与示例脚本
```
