# 机制说明（MECHANICS）— 原始程序界面证据与实现对齐

本文件记录从目标程序及其桌面界面程序集中实际读到、并用于本构建的界面规则、色值与常量。
研究范围严格遵守任务限制：**只检查界面布局、Ribbon、模型树、主题资源和视口交互**；
没有分析授权校验、JVM 桥接（`JavaBridge*.dll` / `Ijwhost.dll` 等）或任何商业求解器 DLL。

对应机器可读版本见 `app/mechanics.json`。

---

## 1. 原始程序结构（Deep 模式反编译记录）

### 1.1 原生启动器 `ComsolUI.exe`（PE x86_64，260,128 字节）

| 地址 / RVA | 函数 | 作用（由伪代码确认） |
|---|---|---|
| `0x140011460` | `entry` | 调用 `__security_init_cookie()`，再调用 `FUN_1400112dc()` |
| `0x1400112dc` | `FUN_1400112dc` | C 运行时启动，取 `argc/argv/env` 后调用 `FUN_14000fd80(argc, argv, env)` |
| `0x14000fd80` | `FUN_14000fd80` | `main`：写入诊断版本串 `8.0.16 @Commit: efd5742bb5dd1677fbbbeb277bcfb5c9025548e5`，随后调用 `FUN_14000f270(argc, argv)`（.NET apphost 宿主入口） |
| `0x14000ef30` | `sub_14000ef30` | 引用字符串 `ComsolUI.dll`（`0x140021180`），即桌面界面程序集 |
| 导入/字符串引用 | `hostfxr.dll` | 由 `sub_14000e050`、`sub_14000e8b0`、`sub_14000f270` 引用，确认启动器为 .NET 8 apphost，本身不含界面代码 |

因此：Ribbon、模型树、设置与 3D 视口的**实际界面逻辑位于 `ComsolUI.dll`**，启动器只负责加载 .NET 运行时。

### 1.2 界面程序集 `ComsolUI.dll`（.NET 8.0 / WPF）

- 入口点：`ComsolDesktop.App::Main()`，方法 token `0x0600003b`。
- 规模：1543 个类型、8910 个方法、52 个程序集引用；IL-only，x64，`TargetFramework .NETCoreApp,Version=v8.0`。
- 关键引用：`PresentationFramework` / `PresentationCore`（WPF）、`System.Windows.Controls.Ribbon`、
  `ActiproSoftware.Bars.Wpf(.Mvvm)`、`ActiproSoftware.Docking.Wpf`、`Xceed.Wpf.Toolkit`、
  `ComsolControls`、`csgraphics_wpf_common`（3D 图形由底层渲染器负责，不在本 MVP 复刻范围内）。
- 内嵌资源：`ComsolUI.g.resources`（3,405,118 字节，含编译后的 XAML/BAML 与画刷字典）。
- 说明：`ilspycmd` 未安装，`managed_ilspy_decompile` 不可用；因此使用内置 `managed_members_list`
  和 .NET 元数据读取器读取方法体 IL 常量、调用目标与字符串，未改动或运行原始程序。

---

## 2. Ribbon（顶部功能区）

| 类型 / 成员 | Token | RVA | 读到的规则 |
|---|---|---|---|
| `ComsolDesktop.BarVm.CsRibbonVm` | `0x020002a2` | — | 继承 `Actipro...RibbonViewModel`；字段 `isMinimized`、`visibility`、`activeForeground` |
| `get_IsMinimized` / `set_IsMinimized` | `0x06001ac6` / `0x06001ac7` | `0x8df1d` / `0x8df25` | Ribbon 可最小化为仅剩选项卡条；属性变更使用 `ObservableObjectBase.SetProperty(..., "IsMinimized")` |
| `get_Visibility` / `get_ActiveForeground` | `0x06001ac8` / `0x06001aca` | `0x8df3a` / `0x8df57` | Ribbon 可整体隐藏；活动前景色由主题画刷提供 |
| `ComsolDesktop.CsRibbonTabVm` | `0x02000022` | — | 字段 `isEnabled`、`activeForeground`；属性 `IsEnabled`（`0x06000188`, RVA `0x882d`）、`ActiveForeground`（`0x0600018a`, RVA `0x884a`）、`IsVisible`（`0x0600018c`, RVA `0x8867`） |
| `ComsolDesktop.CsRibbonGroupVm` | `0x02000021` | — | 字段/属性 `IsEnabled`（`0x06000179`, RVA `0x8742`）、`Highlighted`、`DPIScale`（`0x0600017c`, RVA `0x8767`）、`SizeWhenIcon`、`SmallImageSupplier`、`LargeImageSupplier`、`IsVisible`（`0x06000184`, RVA `0x87fb`） |
| `UpdateSmallImageSource` / `UpdateLargeImageSource` | `0x06000182` / `0x06000183` | `0x87bb` / `0x87db` | 图标按 DPI 缩放刷新；构造 `RibbonGroupViewModel` 时读取 `CsCustom.PlatformDependent.FrameworkUtil::PrimaryScale` |
| `ComsolDesktop.MainWindow.get_UsingRibbon` | `0x0600033e` | `0x12497` | 主窗口以开关决定是否启用 Ribbon 命令区 |

### 本构建采用的做法

- `WorkbenchApp.ribbon_minimized`（`src/app/mod.rs`，初始化 false）对应 `CsRibbonVm.IsMinimized`。
- `src/app/ribbon.rs::ui_ribbon`：
  - 双击任意选项卡切换折叠；
  - `Ctrl+F1` 切换折叠；
  - 选项卡条右侧「收起功能区 / 展开功能区」按钮切换；
  - 折叠时仅保留标题栏与选项卡条，点击选项卡会切换并展开命令区；
  - 「重置布局」会同时恢复 Ribbon。
- 活动选项卡文字/下划线、活动按钮描边/角标使用强调蓝；禁用按钮显示弱化色，对应 `IsEnabled` / `ActiveForeground` 规则。
- 图标全部为矢量绘制（`src/app/widgets.rs::draw_icon`），在任意 DPI 下按逻辑点缩放，对应 `DPIScale` + 小/大图像源规则。

---

## 3. 主题与调色板

### 3.1 类型与资源层次

| 类型 / 成员 | Token | RVA | 内容 |
|---|---|---|---|
| `ComsolDesktop.ColorPaletteResourceDictionary` | `0x02000026` | — | 继承 `System.Windows.ResourceDictionary`；字段 `sources`、`baseSources`、`theme` |
| `.cctor` | `0x060001ab` | `0x8d64` | IL 先 `ldc.i4.5`、后 `ldc.i4.4` 建立两组资源 URI：主题资源 5 个、基础资源 4 个 |
| `UpdateSource` | `0x060001aa` | `0x8cec` | 按当前主题与基础主题切换 `ResourceDictionary.Source` |

`ColorPaletteResourceDictionary` 引用的真实 XAML 字典：
`BrushesEmpty.xaml`、`Brushes.xaml`、`BrushesDark.xaml`、`BrushesLight.xaml`、
`BrushesBase.xaml`、`BrushesDarkBase.xaml`、`BrushesLightBase.xaml`。

### 3.2 从 `ComsolUI.dll` 提取的真实颜色字面量

| 用途 | 值 | 出现次数（提取计数） |
|---|---|---|
| 品牌/强调蓝 | `#1291F3`（RGB 18,145,243） | 12 次（6 位）；另见下列 Alpha 变体 |
| 蓝色 20% 叠加 | `#331291F3`（Alpha 0x33） | 29 |
| 蓝色 27% 叠加 | `#441291F3`（Alpha 0x44） | 11 |
| 蓝色 30% 叠加 | `#4C1291F3`（Alpha 0x4C） | 13 |
| 蓝色 40% 叠加 | `#661291F3`（Alpha 0x66） | 34 |
| 蓝色 50% 叠加 | `#7F1291F3`（Alpha 0x7F） | 6 |
| 蓝色 60% 叠加 | `#991291F3`（Alpha 0x99） | 16 |
| 浅色表面 | `#FFF0F0F0`(14)、`#FFFEFEFE`(11)、`#FFFAFBFE`(5)、`#FFF5F5F5`(4)、`#FFF0F0F1`(4)、`#FFEFF1F2`(4)、`#FFECECEE`(4)、`#FFE9E9EB`(4)、`#FFE6F3FD`(3)、`#FFDFE9F5`(3) | 括号内为计数 |
| 浅色边框 | `#FFD0D6DB`(4)、`#FFA3AEB9`(4)、`#FFAFAFB1`(8)、`#FF8399A9`(8)、`#FF718597`(8)、`#FF617584`(8) | |
| 深色表面 | `#171719`(6)、`#252527`(5)、`#313134`(4)、`#FF313134`(3)、`#484849`(4) | |
| 文本灰阶 | `#FF212121`(3)、`#FF575757`(7)、`#575757`(8)、`#FF6C747D`(3)、`#FF848589`(3)、`#333333`(10) | |
| 错误红 | `#D81F2A` | 9 |
| 警告琥珀 | `#C69200` | 8 |
| 成功青绿 | `#17AA8F` | 6 |
| 高亮橙 | `#EA9629` | 3 |
| 警示黄 | `#F3C33B` | 4 |
| 经典选择蓝 | `#2B579A` | 7 |
| 辅助青蓝 | `#368CCB` | 10 |

### 3.3 本构建的映射（`src/theme.rs`）

- `Palette.accent = #1291F3`，`accent_dim = rgba(18,145,243, 0x33)`；
  图标底板/活动描边使用 `0x33`（20%）与 `0x66`（40%）两档真实叠加。
- 由于白字直接压在 `#1291F3` 上对比度不足，主操作按钮（“计算”等）使用更深的 `accent_strong = #0C74C9`，
  悬停转为真实 `#1291F3`；所有指示性强调色仍为 `#1291F3`。
- 浅色：窗口 `#EFF1F2`、Ribbon `#FAFBFE`、面板 `#FEFEFE`、控件底 `#F5F5F5`、选项卡 `#F0F0F1`、
  边框 `#D0D6DB` / `#A3AEB9`、正文 `#212121`、次级文本 `#575757`、弱文本 `#848589`、
  语义色 `#17AA8F` / `#C69200` / `#D81F2A` / `#EA9629`。
- 深色：窗口 `#171719`、Ribbon `#252527`、面板 `#212123`、卡片 `#262628`、边框 `#313134` / `#484849`、
  正文 `#F0F0F0`、次级文本 `#AFAFB1`（对应深色画刷族），活动控件填充为真实 `#2B579A`。
- 视口底色随主题：浅色 `#F2F4F7`，深色 `#171719`；由 WGSL 背景管线绘制渐变、柔光与暗角。

---

## 4. Model Builder（模型开发器树）

| 类型 / 成员 | Token | RVA | 读到的规则 |
|---|---|---|---|
| `ComsolDesktop.ModelBuilder` | `0x02000053` | — | 继承 `AbstractMultiTreeViewModel`；字段 `ModelTag`、`contextMenuTreeViewItem`、`lastContextMenuTreeViewItem`、`contextMenuCounter` |
| `.ctor` | `0x060003a5` | `0x15374` | IL 确认：`TriggerFocusLostOnSelectionChange = true`、`Mute = true`、设置 `ModelTag`、挂接 `DragDropHandler`，并调用 `Rebuild()` / `Update()` |
| `HandleExpandChange` | `0x060003a8` | `0x15475` | 展开状态变化时发出 `SetExpandedCommand` |
| `HandleMainLabelUpdated` | `0x060003a9` | `0x154b1` | 先 `RemoveControlCharacters` 再发出 `SetMainLabelCommand` |
| `HandleSelectionChange` | `0x060003aa` | `0x154e4` | 处理待定焦点丢失，并发出 `SetContextCommand` |
| `OnContextMenuOpen` | `0x060003ab` | `0x15508` | `Monitor.Enter/Exit` 保护后取 `Builder::MainWindow` 与 `GetSelectionObjects()` |
| `ResponseAction` | `0x060003ac` | `0x15590` | IL 含 `TimeSpan::FromMilliseconds(10000)`：右键菜单响应后以 **10000 ms** 定时关闭 |
| `HideContextMenu` | `0x060003ad` | `0x15628` | 隐藏上下文菜单并复位上下文菜单计数 |

### 本构建采用的做法（`src/app/tree.rs`）

- 节点点击立即切换 `Selection` 并同步 `RibbonTab`（等价于 `HandleSelectionChange` 的“选择变化即失焦并更新上下文”）。
- 展开/折叠全部、逐节点展开箭头（`HandleExpandChange`）；点击箭头只切换展开，不改变选中。
- 每个节点用圆角色块承载图标（20% / 40% 蓝色或节点语义色叠加），层级间绘制细参考线，选中行带
  `#1291F3` 左侧 3 px 指示条与 20% 填充。
- 底部状态卡显示求解状态、物理场、网格规模，求解中显示进度条；上下文菜单与拖放未在 MVP 中实现，
  因此 `ResponseAction` 的 10000 ms 定时规则未直接使用，仅作为已确认的界面常量记录。

---

## 5. 主窗口与停靠布局

| 类型 / 成员 | Token | RVA | 读到的规则 |
|---|---|---|---|
| `ComsolDesktop.MainWindow` | `0x02000052` | — | 属性含 `UsingRibbon`、`MainView`、`ModelBuilder`、`ProgressWindow`、`BarState` |
| `.ctor` | `0x0600032d` | `0x12118` | IL 创建两个 `DispatcherTimer`：间隔 **300 ms** 与 **1500 ms**（界面刷新/进度定时器） |
| `get_ModelBuilder` | `0x0600034f` | `0x1252d` | 模型树是主窗口的一等成员，与 Ribbon 同级挂载 |
| `ComsolDesktop.DesktopApplication` | `0x02000038` | — | 属性 `WindowManager`（`0x06000227`, RVA `0xadb1`）、`CommandManager`、`GraphicsInitialized/Disconnected` |
| `HandleStatusBarDataUpdate` | `0x06000236` | `0xb038` | 后端状态栏数据更新入口 |
| `InitRenderer` / `DisposeRenderer` | `0x0600023e` / `0x0600023f` | `0xb2d8` / `0xb589` | 图形渲染器初始化与销毁（实际 3D 渲染由 `csgraphics_wpf_common` 承担，本 MVP 用 wgpu 独立实现） |

### 本构建采用的做法（`src/app/mod.rs::build_dock`）

- 停靠树：左侧「模型开发器」占根节点宽度 21%，中间「设置」再切 36%，其余为「图形」；
  底部以 64% 高度切出「消息与收敛 / 剖线 · 扫描图」选项卡组，使用 `egui_dock` 可拖拽重排。
- 状态信息分布在模型树底部状态卡与底部面板标题行（相当于 `HandleStatusBarDataUpdate` 的状态展示）。
- 主窗口的 300 ms / 1500 ms 定时器服务于 WPF 后端消息刷新，本实现由 `ctx.request_repaint()` 与求解
  channel 驱动，不照搬固定轮询间隔；数值已记录在 `mechanics.json`。

---

## 6. 求解器、网格与演示模型（任务规格值 + 本实现）

原程序的物理场求解位于受限制的商业后端，未做反编译。下列数值来自用户任务规格与本项目实现
（`src/model/`、`src/fem.rs` / `src/fem/`、`src/mesh.rs`），用于保证“演示案例 → 生成网格 → 计算 → 云图”端到端可复现。

### 6.1 演示案例「带局部热源与对流散热的 3D 金属散热块」（`Project::demo`）

| 参数 | 值 | 说明 |
|---|---|---|
| `L`, `W`, `H` | `0.12`, `0.08`, `0.02` m | 铝块尺寸 |
| `Q0` | `4.0e7` W/m³ | 高斯热源峰值 |
| `Rq` | `0.016` m | 高斯热源特征半径 |
| `h_conv` | `28` W/(m²·K) | 表面对流换热系数 |
| `T_amb`, `T_base` | `293.15` K | 环境温度与底面固定温度 |
| `k_al` | `205` W/(m·K) | 铝导热系数 |
| `rho0`, `V0` | `1e-6` C/m³, `10` V | 静电场接口备用参数 |
| 体热源表达式 | `Q0*exp(-(x^2+y^2)/(2*Rq^2))` | 空间坐标参与的表达式 |
| 边界条件 | 底面（bin 4，-Z）固定温度 `T_base`；其余 5 面对流 `h_conv`、`T_amb` | 同时生成静电场备用边界：-X 接地 0 V、+X 电势 `V0` |
| 扫描 | 参数 `h_conv`，取值 `10, 25, 50, 100` | 单参数扫描 |
| 收敛容差 / 最大迭代 | `1e-8` / `4000` | 相对残差 ‖r‖/‖b‖ |

控制方程：
- 固体传热（稳态）：`-∇·(k∇T) = Q`
- 静电场：`-∇·(ε∇V) = ρ`

### 6.2 网格预设（`MeshPreset::factor`）

| 预设 | 最长包围盒边上的目标单元层数 |
|---|---|
| 极粗 `ExtremelyCoarse` | 8 |
| 较粗 `Coarser` | 12 |
| 标准 `Normal` | 18 |
| 较细 `Finer` | 26 |
| 极细 `ExtremelyFine` | 34 |

每个六面体单元按 Kuhn 对角线拆为 6 个四面体（`src/mesh.rs`）；标准预设 12×8×2 单元对应
988 节点、3888 四面体、1224 边界三角形。求解器为纯 Rust CSR 稀疏矩阵 + Jacobi 预处理共轭梯度，
在后台线程运行，每次迭代通过 channel 发送 `ConvergencePoint { iter, rel_residual }`；
演示案例约 48 次迭代收敛，残差降至约 `8.8e-9`，温度约 293.15–314.06 K（随网格预设变化）。

### 6.3 外部求解器协议（`src/external.rs`）

- 导出 `job.json`：包含网格节点/单元、物理场、参数、结果文件路径。
- 外部进程 stdout 行：
  - `PROGRESS <iter> <residual>` → 推送到收敛图；
  - `LOG <message>` → 推送到日志；
  - `RESULT <file>` → 回读标量场 JSON（`values[]`、可选 `field`/`unit`）。
- 示例脚本 `external/example_solver.py` 仅演示协议，不代替内置求解器。

---

## 7. 3D 视口（`src/render.rs`, `src/viewport.wgsl`, `src/app/graphics.rs`）

- 离屏 `wgpu::Texture`（`Rgba8Unorm`）+ 4×MSAA + `Depth32Float` 深度缓冲，随视口像素尺寸重建，
  通过 `egui_wgpu::Renderer` 注册为 `egui::TextureId` 显示，不侵入 egui 主渲染通道。
- 新增全屏背景管线 `bg_pipeline`（`vs_bg`/`fs_bg`）：浅色主题采用从 COMSOL 6.4 桌面截图
  `doc/help/wtpwebapps/ROOT/doc/com.comsol.help.comsol/images/comsol_ref_environment.18.02.05.png`
  采样的 Graphics 渐变：顶部 `#F7FAFF` → 底部 `#E7F3FF`（`theme.rs` 的 `viewport_bg` 存底部色
  `[0.906, 0.953, 1.0]`，`fs_bg` 顶部乘 `(1.069, 1.028, 1.0)`，无柔光/暗角）；
  深色主题保留顶部 `base × 1.24`、底部 `base × 0.78`、中心柔光 `0.085`（衰减 4.2）与暗角 `0.30`
  （`smoothstep(0.45, 0.98, d)`）。
- 表面着色：sRGB→线性 → 主光漫反射 0.60 + 环境 0.44 + 补光 0.16 + Blinn 高光 0.22（指数 48），
  再转回 sRGB；切片面环境 0.82 / 漫反射 0.22；线框深度偏移 `-0.0011` 防 z-fighting。
- 色带：Viridis / Rainbow 采用原版 `data/colortables/Viridis.txt`（256 行）与 `Rainbow.txt`
  （43 行，第 4 列为区间权重，权重和为 1.0，末行为终止色）按 `t = i/32` 重采样的 33 个停靠点，
  CPU（`results.rs`）与 WGSL（`viewport.wgsl`）共用同一组表；Jet 不在原版色带库中，保留经典 6 段。
  切片平面沿 X/Y/Z + 偏移滑块；边界高亮强度 0.62（橙色混合）。
- 相机（`OrbitCamera`）：`fov_y = 0.5585 rad ≈ 32°`；默认 `yaw = -0.93 rad`、`pitch = 0.52 rad`；
  轨道灵敏度 `0.008 rad/px`，俯仰限制 `±1.45 rad`；缩放 `distance *= exp(-scroll × 0.0015)`；
  视图归位距离系数 `1.16`（`radius / tan(fov/2) × 1.16`）；窄视口按 `1/aspect` 补偿。
- 视口浮层：
  - 左上模式标签（图标底板 + 模式/物理场/工况文本，带投影与 8 px 圆角）；
  - 右上「线框」「归位」按钮及其下方 `XY / XZ / YZ` 三个快速视角芯片
    （俯视 `yaw=-π/2, pitch=1.45`；前视 `yaw=-π/2, pitch=0`；侧视 `yaw=0, pitch=0`）；
  - 右侧 Colorbar：96 段色带、5 个刻度（0/25/50/75/100%）、图标标题与单位说明；
  - 左下坐标轴指示器：三轴端点色帽 + X/Y/Z 字母 + 内圈参考环；
  - 底部提示条与可拖动剖切滑块；探针点标签；单击射线拾取边界并与物理场边界列表联动。
- 渲染性能：每帧仅在尺寸变化时重建离屏纹理；场景仅在 `scene_rev` 变化时重新上传 GPU 缓冲。

---

## 8. 已确认但本 MVP 未照搬的原程序常量

| 常量 | 值 | 位置 | 原因 |
|---|---|---|---|
| 模型树右键菜单响应定时 | 10000 ms | `ModelBuilder.ResponseAction`, RVA `0x15590` | MVP 未实现树节点右键菜单 |
| 主窗口 DispatcherTimer #1 | 300 ms | `MainWindow..ctor`, RVA `0x12118` | WPF 后端消息节奏，egui 由事件与 `request_repaint` 驱动 |
| 主窗口 DispatcherTimer #2 | 1500 ms | `MainWindow..ctor`, RVA `0x12118` | 同上 |
| Actipro Ribbon 视图模型 | 第三方控件 | `CsRibbonVm` 继承 | 本构建用 egui 自绘 Ribbon，只复刻交互规则 |
| 真实 3D 渲染后端 | `csgraphics_wpf_common` | `ComsolUI.dll` 引用 | 属图形/求解后端，本构建用 wgpu + WGSL 独立实现 |

---

## 9. 证据编号

- `ev_94fc9100184e6261e237d27c2560511d748d8e863c4eaf6575fba4b6e49e01b4` — `ComsolUI.exe` 函数列表（506 个）。
- `ev_5453290eea3a52332b1bb959907a45d1cfe735d0e7d692d5158aac001355bdaf` — 字符串 `ComsolUI.dll` 及其引用 `sub_14000ef30`。
- `ev_f0f5c45fa6414e48a622802d753be38dc06e2d9ca3ec420a84c991eba97e2687` — `.dll` 字符串（`hostfxr.dll`、`ComsolUI.dll`）。
- `ev_f7dc52c0422949844d6a1984e402e756ecc0e9f0e31974eecd5a25beb528e75b` — 入口 `0x140011460` 伪代码。
- `ev_675915a8af9326041e10faf5c52a659aa5a2b17db1a478b6329010aac6099a95` — `FUN_1400112dc` 伪代码。
- `ev_354474ffc508c1b23013ee4fb8a538e4f1e6b396a1319237b3f2b0fb4b9ca4d8` — `FUN_14000fd80`（main）伪代码。
- `ev_2912f238a62f25eac2c8546f4dce5d57b99585dbd547c38db862868c06b8f349` — `ComsolUI.dll` 程序集总览。
- `ev_5204549808c219515976a8f4161e78e55244f35fef0005348df5319facfa8af5` — `CsRibbonVm` 成员与 IL。
- `ev_f960f44e0c4d6ac9aa19c87754c7a03fa688fad2bea92294fab540a1c02843be` — `ModelBuilder` 成员与 IL。
- 色值计数来自对 `ComsolUI.dll` 的只读十六进制字面量提取（`#1291F3` 与 `#33/#44/#4C/#66/#7F/#99` 叠加等）。

---

## 10. 原版数据资源（`data/` 与帮助文档）

安装目录 `C:\Program Files\COMSOL\COMSOL64\Multiphysics` 中可直接读取的界面相关资源：

| 资源 | 内容 | 本构建的用法 |
|---|---|---|
| `data/colors/COMSOL.txt` | 主题色：Blue high hue `54 140 203`（`#368CCB`）、Red high hue `191 36 94`（`#BF245E`）、Green high hue `112 175 26`（`#70AF1A`）、Yellow high hue `253 185 19`（`#FDB913`）、Turquoise `64 224 208`；低色相 Yellow low `242 101 34`（`#F26522`）等 | `theme.rs` 的 `Palette::cat_blue / cat_orange / cat_amber / cat_red / cat_green / cat_cyan`；图标分类色（几何橙、传热琥珀、静电场蓝、研究青、结果紫取自 `data/icons` 采样） |
| `data/colors/LightSelection.txt`、`Dark.txt`、`Light.txt` | 图形选择色：浅色 `selected_surface 159 210 249`、`selected_line 18 145 243`、`hover_surface 206 231 252 100`；深色 `selected_surface 200 200 255`、`selected_line 100 160 255`、`hover_surface 255 180 180 120` | 记录为参考；当前视口拾取边界仍用橙色高亮以保证在 Viridis 云图上清晰可辨 |
| `data/colortables/Viridis.txt` | 256 行 RGB（0..1），标准 Viridis | 重采样 33 点写入 `results.rs`（`VIRIDIS_STOPS`）与 `viewport.wgsl`（`VIRIDIS_MAP`），并新增一致性测试 |
| `data/colortables/Rainbow.txt` | 43 行，前 3 列为 RGB，第 4 列为区间宽度（前 42 行之和 = 1.0，末行为终止色） | 按累计宽度分段线性采样 33 点写入 `RAINBOW_STOPS` / `RAINBOW_MAP` |
| `data/icons/` | `geometry`(54)、`graphics`(42)、`mesh`(40)、`study`(20)、`plottypes`(74)、`physics`(268)、`file`(18)、`navigation`、`general`（9 色 × 160）、`status`、`functions` 等；每项含 16 px 与 `_32` 32 px 版本 | 作为手绘矢量图标（`widgets.rs`）的形状/配色参考：水平圆柱、波浪传热线、实心闪电、网格立方体、坐标轴+曲线研究图标、紫色结果立方体/切片、彩色 XY/XZ/YZ 视角图标等；不复制 PNG 资源 |
| `doc/help/wtpwebapps/ROOT/doc/com.comsol.help.comsol/images/comsol_ref_environment.18.02.05.png` | COMSOL 6.4 桌面截图：Ribbon 激活页签蓝色文字、Model Builder 顶部 Filter Text、Graphics 蓝白渐变背景 `#F7FAFF → #E7F3FF`、右侧 Colorbar | 浅色视口渐变、模型开发器「筛选文本」输入框与过滤列表（`tree_filter` / `tree_filtered`）、树节点分类色 |

### 10.1 图标像素级重绘（读取 `data/icons/*_32.png`）

为对齐原版图标，直接解码了 `data/icons/` 下 32 px PNG（`tools/icon_ascii.py` 只读打印为彩色 ASCII），
把每个图标的像素几何放到 32×32 网格上重绘为矢量（`src/app/widgets.rs::draw_icon`，`gx/gy` 映射）。
分类色改为采样自 PNG 的真实色值（`widgets::icon_hue`），不再用通用分类色：

| 应用图标 | 原版 PNG | 观测（像素坐标，32×32） | 主色 |
|---|---|---|---|
| 长方体 `Cube` | `geometry/block_32.png` | 白色面 + 粗描边等轴块，px 3..29、py 3..27，中缝 px 15 | `#D84818` RGB 216,72,24 |
| 圆柱 `Cylinder` | `geometry/cylinder_32.png` | 横放圆柱，左端面 px 5.5、右端面 px 27、半径 py 6..23 | `#D84818` |
| 球 `Sphere` | `geometry/sphere_32.png` | 白球半径 0.38 s，赤道线 py 14，经线 px 22 | `#D84818` |
| 导入 `Import` | `import_32.png` | 灰板 px 3..26 + 右向橙箭头 px 11..31 | `#D84818` / 灰 128 |
| 新建 `New` | `file/new_32.png` | 白色页面 px 6..25、py 2..28，折角竖线 px 13、横线 py 12 | `#3078C0` 蓝边 |
| 打开 `Open/Folder` | `file/open_32.png` | 实心琥珀色文件夹带斜盖 | `#D89030` 216,144,48 |
| 保存 `Save` | `file/save_32.png` | 3×3..28×27.5 软盘外框、标签槽 py 3..17、下挡板 py 19..27.5 | `#3078C0` |
| 材料 `Material` | `material_32.png` | 琥珀色 5.5×3 方块棋盘，上部亮 `#D89030`、下部暗 `#C07818` | 216,144,48 / 192,120,24 |
| 材料库 `Library` | `library_32.png` | 蓝色外框 `#306090` + 四本彩书（青 96,192,240 / 黄 240,168,0 / 绿 96,192,24 / 品红 216,0,144），白条 py 8..12 | 多色 |
| 固体传热 `Heat` | `physics/heat_transfer_32.png` | 三条粗（约 2.4 px）竖向波浪线 px 9.5 / 16 / 22，py 1..28 | `#F09000` 240,144,0 |
| 静电场 `Bolt` | `physics/electrostatics_32.png` | 实心钢蓝闪电，上段 px 3..26/py 1..14，下段 px 5..29/py 14..29.5 | `#4878A8` 72,120,168 |
| 网格 `Mesh` | `mesh_32.png` | 灰色三角网格（顶点 px 16,py 2；底边 py 29 从 px 1 到 31），横线 py 8/13/18/22.8 渐密 | 灰 128 + 高亮 214 |
| 计算 `Solve` | `compute_32.png` | 两条实心青色横条 px 7..24，py 11..15 与 py 18..22（主按钮上用白色前景） | `#1890A8` 24,144,168 |
| 稳态研究 `Study` | `study/study_stationary_32.png` | 灰色 L 形坐标轴带箭头 + 青色饱和曲线 | `#1890A8` / 灰 |
| 参数扫描 `Sweep` | `study/study_parametric_sweep_32.png` | 顶部 "1 2 3" + 下方 3×3 组青色小横条（px 步距 9.5，高 3.2） | `#1890A8` |
| 结果 `Results` | `plot_32.png` | 品红页面 `#A84890` px 3..28、py 6..25 + 白色/淡紫曲线 | 168,72,144 |
| 3D 表面云图 `Surface` | `plottypes/3d_surface_32.png` | 品红顶面 + 灰色线框盒 | `#A84890` / 灰 |
| 剖切 `Slice` | `plottypes/3d_slice_32.png` | 灰色线框盒 + 淡紫前面 `#C090C0` 与品红条纹顶面 | 168,72,144 / 196,152,196 |
| 曲线/探针 `Curve`/`Probe` | `plottypes/1d_line_graph_32.png`、`1d_point_graph_32.png` | 灰轴 + 品红下凹曲线；点图在曲线上多三个采样点 | `#A84890` |
| 导出 `Export` | `export_32.png` | 灰文档框 px 1..25 + 蓝色右向箭头 px 10..32 | `#3078C0` |
| 边界选择 `Boundary` | `graphics/select_boundaries_32.png` | 浅灰立方体 + 蓝色前面 px 10..28、py 14..26 | `#3078C0` |
| 加号 `Add` | `general/blue/add_thick_blue_32.png` | 3 px 粗蓝十字，臂 px 6..25、py 6..25 | `#3078C0` |
| 删除 `Delete` | `general/blue/remove_thick_blue_32.png` | 3 px 粗横条 px 6..25、py 14..17.5 | `#3078C0` |
| 信息/帮助 `Info`/`Help` | `information_32.png`、`help_32.png` | 信息为蓝色圆环+i；帮助为实心蓝圆角方块 + 白色问号 | `#3078C0` |

未变（原版无对应专用图标或以文字表示）：`Sigma`（参数 "Pi" 文字）、`Stop`、`Reset`、`Theme`、
`Wireframe`、`Layout`、`Demo`（沿用 `build_all` 砖块）、`Job`、`External`、`Colorbar`、`Cmap*`、`Tolerance`。
模型树不再画淡色底板，图标以 17 px 原色直接绘制（原版树节点即彩色小图标）。
