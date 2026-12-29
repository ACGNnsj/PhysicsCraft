# 多物理场仿真工作台 MVP（Rust + eframe/egui + wgpu + WGSL）

以 COMSOL Multiphysics 桌面端交互范式为参考，从零实现的轻量跨平台多物理场仿真工作台。默认采用浅色工程界面（贴近 COMSOL 桌面风格），同时支持深色主题一键切换。

> 说明：本项目为独立 clean-room 实现，仅参考 COMSOL Multiphysics 桌面端的界面布局与工作流，不包含任何 COMSOL 授权逻辑、JVM 桥接或商业求解器组件，也不依赖 COMSOL 安装即可运行。界面配色与色带参考 COMSOL 公开的调色板（`COMSOL.txt` 分类色、Viridis / Rainbow 色带表）。方程排版由 `latex-rust` 渲染，内嵌字体为 STIX Two Math（SIL OFL 1.1），许可声明见 `NOTICE.md`。

## 构建与运行

```powershell
cd app
cargo build --release
.\target\release\physiccraft.exe
```

可选参数：

```text
physiccraft.exe [--open <project.json>] [--screenshot <file.png>]
```

- `--open <path>`：启动时打开 JSON 工程文件。
- `--screenshot <path>`：以无焦点、置底窗口渲染约 110–120 帧，自动加载并求解演示案例，保存窗口 PNG 后退出（用于自动化校验）。首次绘制约第 104 帧请求截图。
- 默认启动：加载内置演示案例但**不自动求解**：点击“生成网格”→“计算”即可跑通端到端流程。

测试：`cargo test`（29 项：表达式、LaTeX 转换与渲染、参数依赖/循环、变量/函数、框选择、网格体积/面积、热传导与静电场求解、参数扫描、探针/剖线/切片、CSV/VTK 导出、JSON 往返、STL 导入网格、外部求解器协议与示例脚本端到端调用，以及色带表与原版 COMSOL 色带数值一致性）。

## 界面与工作流（对标 COMSOL 桌面）

- **顶部 Ribbon**：主页、定义、几何、材料、物理场、网格、研究、结果 8 个分组；矢量绘制图标并按原版 `data/colors/COMSOL.txt` 分类色着色（几何橙、物理场琥珀/蓝、网格灰、研究青、结果紫）；显示当前工程与主题切换；双击选项卡、按 `Ctrl+F1` 或点击右侧「收起功能区」可折叠命令区（对应 `CsRibbonVm.IsMinimized`）。
- **四栏可停靠布局**（`egui_dock`，标签可拖拽重排/停靠）：
  - 左：**模型开发器**（Model Builder）树，节点贴近 COMSOL 命名：`全局定义 → 参数 1 / 材料库`、`组件 1 (comp1) → 几何 1 / 材料 / 固体传热 (ht) 或 静电场 (es) / 网格 1`、`研究 1 → 步骤 1：稳态 / 参数扫描`、`结果 → 表面云图 / 剖切面云图 / 点探针 / 1D 剖线图`；带原版「筛选文本」输入框（输入即只显示匹配节点，点击跳转）。
  - 中：**设置**（Settings）——随选中节点切换表单，所有表达式字段带实时语法检查、计算值与单位换算。
  - 右：**图形**（Graphics）——独立离屏 wgpu 渲染的 3D 视口、坐标轴指示器、Colorbar、探针标记、可拖动剖切滑块。
  - 下：**消息与收敛**（日志 + 对数残差 CG 收敛图）与 **剖线 / 扫描图**（1D 剖线 + 参数扫描曲线）。

## 主要功能

### 参数与表达式
- 内置零依赖数学表达式解析器：`+ - * / % ^`、括号、一元正负号；`sin cos tan asin acos atan sinh cosh tanh exp exp2 ln log10 log2 sqrt abs floor ceil round sign atan2 pow hypot min max clamp step gauss`；常数 `pi/e/tau`。
- 参数表支持名称 / 表达式 / 计算值 / 描述，递归求值并检测循环引用与重复命名；可被几何尺寸、位置、材料物性、热源/电荷、边界条件、探针、剖线与扫描取值引用。
- 物理场/材料表达式还可使用空间变量 `x, y, z`。

### 几何与材料
- 参数化长方体、圆柱体（Z 轴）、球体；支持导入 STL（ASCII/二进制）与 OBJ。
- 多域：每个图元是一个独立域（6 个方向边界分区，ID = `domain*6 + bin + 1`）。
- 材料库：铜、铝、水、空气、硅、玻璃；项目材料物性（k、ρ、cp、εr、σ）均可编辑为表达式，支持自定义材料并按域指派。

### 物理场接口
- **固体传热（稳态）**：`-∇·(k∇T) = Q`；域热源表达式；边界：固定温度、向内热通量、对流换热（`q_out = h(T−T∞)`），未设置默认绝热。
- **静电场**：`-∇·(ε0 εr∇V) = ρ`；域体电荷；边界：接地、固定电势、表面电荷密度，未设置默认零电荷。
- 3D 视口点击面片可射线拾取边界并高亮，与边界条件选择列表双向联动。

### 网格
- 预设：极粗 / 较粗 / 标准 / 较细 / 极细。
- 长方体：结构化 Kuhn 四面体剖分（共形）；圆柱：贴体棱柱/四面体网格；球：八面体细分同心壳贴体网格；STL/OBJ：封闭表面体素化 + 四面体剖分。
- 生成后在视口显示实际表面网格线框；带空间哈希的四面体定位器支持探针、剖线与切片插值。

### 内置有限元求解器
- 线性四面体单元、4 点高斯积分源项、一致边界积分；CSR 稀疏矩阵 + Jacobi 预处理共轭梯度（CG）。
- 后台线程求解，通过 channel 推送每次迭代相对残差；界面显示进度条与对数残差收敛曲线；支持取消。
- 支持稳态与单参数扫描（逗号/空格/分号分隔表达式或 `range(start, step, stop)`），每个工况按覆盖参数重新生成几何/网格并求解。

### 结果与导出
- 3D 表面云图、可拖动透明剖切平面 + 剖切面插值云图（`Clip Plane` 自动朝向相机一侧裁剪）。
- 色带：Viridis / Rainbow 来自原版 `data/colortables/Viridis.txt`（256 行）与 `Rainbow.txt`（43 行，第 4 列为区间权重，和为 1.0），按 `t = i/32` 重采样为 33 个停靠点；Jet 不在原版色带库中，保留经典 6 段。WGSL 与 CPU Colorbar 共用同一组表。
- Colorbar 图例、点探针（四面体插值 + 3D 标记 + 标签）、1D 剖线（egui_plot）。
- 导出：节点场 CSV、剖线 CSV、legacy ASCII VTK（四面体类型 10，ParaView 可打开）。
- JSON 工程保存 / 重新加载（`format: "multifield-workbench-project"`）。

### 3D 视口（wgpu 离屏渲染）
- 独立 `Rgba8Unorm` 离屏纹理 + 4×MSAA 颜色目标 + `Depth32Float` 深度缓冲，随视口尺寸重建；通过 `egui_wgpu::Renderer::register_native_texture / update_egui_texture_from_wgpu_texture` 注册为 `egui::TextureId`，不侵入 egui 主渲染通道。
- 使用 eframe 重导出的 `egui` / `wgpu` / `egui_wgpu`，统一 wgpu 30.0.1。
- WGSL 着色器：全屏背景渐变（浅色主题采用原版桌面截图采样的 `#F7FAFF → #E7F3FF` 蓝白渐变；深色主题含中心柔光与暗角）、实体光照、线框叠加（深度微偏置防 z-fighting）、标量场顶点插值云图、色带切换、剖切平面裁剪、选中边界橙色高亮。
- 交互：左键旋转、中键/右键平移、滚轮缩放、双击或 F/Home 归位、右上 `XY / XZ / YZ` 快速视角（原版 `view_xy/xz/yz` 彩色坐标轴图标样式）、底部/设置中拖动剖切位置；CPU 射线检测（Möller–Trumbore）拾取边界/域。
- Colorbar：图标标题、96 段色带与 5 个刻度；坐标轴指示器带彩色端点与 X/Y/Z 字母。

### 外部求解器扩展协议
- 导出 `job.json`（含解析参数、几何、完整工程、网格节点/四面体/边界面、结果文件路径）。
- CLI 子进程调用外部命令，支持 `{job}` 占位符；解析 stdout 的 `PROGRESS/LOG/RESULT` 或 JSON 行；回读结果 JSON 渲染云图。
- 详见 [`external/PROTOCOL.md`](external/PROTOCOL.md)，附纯标准库示例脚本 [`external/example_solver.py`](external/example_solver.py)（协议演示，合成场；替换为 Elmer/FEniCSx/自研求解器即可）。

## 快捷键与提示

- `F` / `Home`：3D 视图归位（鼠标位于视口内）；双击视口也可归位。
- `Ctrl+F1`：收起 / 展开 Ribbon 命令区；双击任意 Ribbon 选项卡同样切换。
- 单击 3D 面片：选择边界并联动边界条件列表；点击空白处取消选择。
- 设置面板表达式输入实时校验；错误以红色显示并阻止求解。

## 源码结构

```text
src/
  main.rs         CLI、窗口与 eframe 启动
  expr.rs         表达式解析/求值
  model/          工程数据模型、参数求值、内置演示（mod / results_cfg / project）
  geometry.rs     几何解析、边界命名、预览三角化、STL/OBJ 导入
  mesh.rs         四面体网格生成、表面提取、四面体定位器
  fem.rs + fem/   CSR、装配、CG/直接求解器、固体/流体/瞬态/屈曲/拓扑优化
  results/        色带、切片云图、探针、剖线、派生值、CSV/VTK/HTML 导出
  external.rs     job.json、外部 CLI 运行与结果回读
  render.rs       wgpu 离屏渲染器 + egui 纹理注册
  viewport.wgsl   表面/线框/云图/剖切着色器
  theme.rs        深/浅主题与调色板
  fonts.rs        中文字体回退（Windows 优先 msyh.ttc / simhei.ttf）
  app/            应用状态、Ribbon、模型树、设置、图形、底部面板、控件
external/         外部求解器协议文档与示例脚本
```

## 已知边界

- 外部求解器示例脚本只演示协议，不进行真实有限元计算；真实精度取决于所接入的外部求解器。
- 导入 STL/OBJ 的体积网格采用体素化近似，薄壁/非封闭网格可能失败或精度有限；预览与拾取使用原始三角面片。
- 圆柱/球体网格为贴体四面体，但边界分区沿用 6 个轴向 bin（便于与统一边界条件/拾取协议一致）。
- 参数扫描取值为单参数；`active_case` 默认切到最后一个工况，可在结果设置中切换。
- 视觉风格参考 COMSOL 桌面端的通用布局与配色惯例，未对真实 COMSOL 做逐像素比对。
