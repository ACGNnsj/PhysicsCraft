//! Top ribbon: title bar, tab strip and grouped COMSOL-style command groups.

use super::widgets::{draw_icon, ribbon_button, with_alpha, Icon};
use super::*;
use crate::model::{BooleanOp, ColormapKind, DisplayMode, GeometryFinalization, MeshPreset, PhysicsKind, StudyKind};
use crate::results::{export_field_csv, export_html_report, export_vtk};
use crate::theme::Palette;

pub(super) enum RibbonAction {
    New,
    OpenWizard,
    OpenAppLibrary,
    OpenToolchain,
    Open,
    Save,
    SaveAs,
    Undo,
    Redo,
    Demo,
    ExportHtmlReport,
    GenerateMesh,
    ImportMesh,
    Solve,
    Cancel,
    ResetView,
    ToggleTheme,
    ResetLayout,
    Help,
    AddParam,
    OpenParameters,
    OpenFunctions,
    AddFunction,
    OpenVariables,
    AddVariable,
    OpenEquationView,
    OpenCoordSystems,
    AddCoordSystem,
    Measure,
    Query,
    BoxSelection,
    ExportElmer,
    RunElmer,
    ExportCalculix,
    ExportOpenFoam,
    OpenGmsh,
    Array,
    Split,
    Mirror,
    Scale,
    DeleteFeature,
    OpenLibrary,
    AddBox,
    AddCylinder,
    AddSphere,
    AddCone,
    AddTorus,
    AddExtrude2D,
    AddRevolve2D,
    AddFillet,
    ImportGeometry,
    Boolean(BooleanOp),
    Combine,
    SetFinalization(GeometryFinalization),
    OpenGeometry,
    OpenMaterials,
    AssignMaterial(usize),
    Physics(PhysicsKind),
    OpenPhysics,
    AddBc,
    OpenMesh,
    SetPreset(MeshPreset),
    ToggleWireframe,
    StudyKind(StudyKind),
    OpenStudy,
    Display(DisplayMode),
    Colormap(ColormapKind),
    ToggleColorbar,
    ExportCsv,
    ExportVtk,
    ExportVtuPvd,
    ExportJob,
    RunExternal,
    OpenResults(ResultView),
    OpenPlotsTab,
}

fn small_title_button(ui: &mut egui::Ui, pal: &Palette, icon: Icon, text: &str, tooltip: &str) -> bool {
    small_title_button_enabled(ui, pal, icon, text, true, tooltip)
}

fn small_title_button_enabled(
    ui: &mut egui::Ui,
    pal: &Palette,
    icon: Icon,
    text: &str,
    enabled: bool,
    tooltip: &str,
) -> bool {
    let text_w = text.chars().map(|c| if c.is_ascii() { 7.2 } else { 12.8 }).sum::<f32>();
    let size = Vec2::new(text_w + 38.0, 26.0);
    let sense = if enabled { egui::Sense::click() } else { egui::Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(size, sense);
    let hovered = enabled && response.hovered();
    if hovered {
        ui.painter().rect_filled(rect, egui::CornerRadius::same(6), pal.hover_bg);
        ui.painter().rect_stroke(
            rect.shrink(0.5),
            egui::CornerRadius::same(6),
            egui::Stroke::new(1.0, with_alpha(pal.accent, 70)),
            egui::StrokeKind::Inside,
        );
    }
    let icon_color = if !enabled {
        with_alpha(pal.text_muted, 95)
    } else if hovered {
        pal.accent
    } else {
        pal.text_muted
    };
    let text_color = if !enabled {
        with_alpha(pal.text_muted, 110)
    } else if hovered {
        pal.text
    } else {
        pal.text_muted
    };
    draw_icon(
        ui.painter(),
        Pos2::new(rect.left() + 16.0, rect.center().y),
        15.0,
        icon,
        icon_color,
    );
    ui.painter().text(
        Pos2::new(rect.left() + 28.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        text,
        egui::FontId::proportional(12.2),
        text_color,
    );
    let response = response.on_hover_text(tooltip);
    if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
    } else {
        false
    }
}

/// Returns `(double_clicked, clicked)` so the caller can reproduce the
/// ribbon collapse toggle on a tab double-click.
fn ribbon_tab(ui: &mut egui::Ui, pal: &Palette, label: &str, active: bool) -> (bool, bool) {
    let text_w = label.chars().map(|c| if c.is_ascii() { 8.0 } else { 14.0 }).sum::<f32>();
    let size = Vec2::new(text_w + 30.0, 30.0);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = response.hovered();
    if active {
        ui.painter().rect_filled(
            egui::Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.max.y + 5.0)),
            egui::CornerRadius { nw: 7, ne: 7, sw: 0, se: 0 },
            pal.ribbon_bg,
        );
        ui.painter().rect_filled(
            egui::Rect::from_min_size(Pos2::new(rect.left() + 9.0, rect.bottom() - 2.5), Vec2::new(rect.width() - 18.0, 3.0)),
            egui::CornerRadius::same(1),
            pal.accent,
        );
    } else if hovered {
        ui.painter().rect_filled(rect.shrink2(Vec2::new(2.0, 3.0)), egui::CornerRadius::same(6), pal.hover_bg);
    }
    let color = if active {
        pal.accent
    } else if hovered {
        pal.text
    } else {
        pal.text_muted
    };
    ui.painter().text(
        Pos2::new(rect.center().x, rect.center().y - 0.5),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(13.8),
        color,
    );
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    (response.double_clicked(), response.clicked())
}

fn group<R>(ui: &mut egui::Ui, pal: &Palette, title: &str, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let result = ui
        .vertical(|ui| {
            ui.add_space(2.0);
            let inner = ui
                .horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    add(ui)
                })
                .inner;
            ui.add_space(1.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (dash, _) = ui.allocate_exact_size(Vec2::new(10.0, 12.0), egui::Sense::hover());
                ui.painter().rect_filled(
                    egui::Rect::from_center_size(dash.center(), Vec2::new(10.0, 1.5)),
                    egui::CornerRadius::same(1),
                    with_alpha(pal.accent, 110),
                );
                ui.label(RichText::new(title).size(11.0).color(pal.text_muted));
            });
            inner
        })
        .inner;
    ui.add_space(3.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(1.0, 54.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 0.0, with_alpha(pal.stroke_strong, 120));
    ui.add_space(5.0);
    result
}

impl WorkbenchApp {
    pub(super) fn ui_ribbon(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal;
        let ctx = ui.ctx().clone();
        egui::Panel::top("ribbon_panel")
            .resizable(false)
            .frame(egui::Frame::new().fill(pal.ribbon_bg).inner_margin(egui::Margin::symmetric(10, 0)))
            .show(ui, |ui| {
                // Title bar
                ui.add_space(5.0);
                let mut title_action: Option<RibbonAction> = None;
                ui.horizontal(|ui| {
                    let (logo_rect, _) = ui.allocate_exact_size(Vec2::new(26.0, 26.0), egui::Sense::hover());
                    ui.painter().rect_filled(logo_rect.translate(Vec2::new(0.0, 1.5)), egui::CornerRadius::same(7), with_alpha(pal.accent, 60));
                    ui.painter().rect_filled(logo_rect, egui::CornerRadius::same(7), pal.accent);
                    let gloss = egui::Rect::from_min_size(logo_rect.min + Vec2::new(2.0, 1.2), Vec2::new(logo_rect.width() - 4.0, 10.5));
                    ui.painter().rect_filled(
                        gloss,
                        egui::CornerRadius { nw: 5, ne: 5, sw: 2, se: 2 },
                        egui::Color32::from_white_alpha(38),
                    );
                    draw_icon(ui.painter(), logo_rect.center(), 16.0, Icon::Cube, pal.accent_text);
                    ui.add_space(3.0);
                    ui.label(RichText::new("多物理场仿真工作台").size(15.5).strong().color(pal.text));
                    // Small version pill instead of loose muted text.
                    let tag = "MVP · Rust + wgpu";
                    let g = ui.painter().layout_no_wrap(tag.to_owned(), egui::FontId::proportional(10.8), pal.text_muted);
                    let (tr, _) = ui.allocate_exact_size(Vec2::new(g.size().x + 16.0, 19.0), egui::Sense::hover());
                    ui.painter().rect_filled(tr, egui::CornerRadius::same(9), pal.panel_alt);
                    ui.painter().rect_stroke(tr.shrink(0.5), egui::CornerRadius::same(9), egui::Stroke::new(1.0, pal.stroke), egui::StrokeKind::Inside);
                    ui.painter().galley(Pos2::new(tr.left() + 8.0, tr.center().y - g.size().y * 0.5), g, pal.text_muted);
                    ui.add_space(6.0);
                    let (sep, _) = ui.allocate_exact_size(Vec2::new(1.0, 16.0), egui::Sense::hover());
                    ui.painter().rect_filled(sep, 0.0, pal.stroke);
                    ui.add_space(6.0);
                    let (dot, _) = ui.allocate_exact_size(Vec2::new(7.0, 18.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot.center(), 2.6, pal.highlight);
                    let title = if self.project.name.chars().count() > 34 {
                        format!("{}…", self.project.name.chars().take(34).collect::<String>())
                    } else {
                        self.project.name.clone()
                    };
                    ui.label(RichText::new(title).size(12.5).color(pal.text_muted));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if small_title_button(ui, &pal, Icon::Help, "帮助", "查看操作提示与求解器协议说明") {
                            title_action = Some(RibbonAction::Help);
                        }
                        if small_title_button(ui, &pal, Icon::External, "工具链", "外部工具链诊断、自动探测与便携部署 (Gmsh / Elmer / CalculiX / OpenFOAM)") {
                            title_action = Some(RibbonAction::OpenToolchain);
                        }
                        let theme_text = match self.theme_mode {
                            ThemeMode::Dark => "浅色主题",
                            ThemeMode::Light => "深色主题",
                        };
                        if small_title_button(ui, &pal, Icon::Theme, theme_text, "切换深色 / 浅色主题") {
                            title_action = Some(RibbonAction::ToggleTheme);
                        }
                        // Hairline separator between file actions and preferences
                        // (right-to-left layout puts it between 打开 and 主题).
                        let (sep, _) = ui.allocate_exact_size(Vec2::new(1.0, 16.0), egui::Sense::hover());
                        ui.painter().rect_filled(sep, 0.0, pal.stroke);
                        ui.add_space(2.0);
                        if small_title_button(ui, &pal, Icon::Open, "打开", "打开 JSON 工程文件") {
                            title_action = Some(RibbonAction::Open);
                        }
                        if small_title_button(ui, &pal, Icon::Save, "保存", "保存当前工程为 JSON") {
                            title_action = Some(RibbonAction::Save);
                        }
                        let (sep2, _) = ui.allocate_exact_size(Vec2::new(1.0, 16.0), egui::Sense::hover());
                        ui.painter().rect_filled(sep2, 0.0, pal.stroke);
                        ui.add_space(2.0);
                        let redo_tip = if self.can_redo() {
                            format!("重做 (Ctrl+Y / Ctrl+Shift+Z) · 可重做 {} 步", self.history.redo_count())
                        } else {
                            "重做 (Ctrl+Y / Ctrl+Shift+Z) · 暂无可重做操作".to_owned()
                        };
                        if small_title_button_enabled(ui, &pal, Icon::Redo, "重做", self.can_redo(), &redo_tip) {
                            title_action = Some(RibbonAction::Redo);
                        }
                        let undo_tip = if self.can_undo() {
                            format!("撤销 (Ctrl+Z) · 可撤销 {} 步", self.history.undo_count())
                        } else {
                            "撤销 (Ctrl+Z) · 暂无可撤销操作".to_owned()
                        };
                        if small_title_button_enabled(ui, &pal, Icon::Undo, "撤销", self.can_undo(), &undo_tip) {
                            title_action = Some(RibbonAction::Undo);
                        }
                    });
                });

                // Tab strip. Mirrors the COMSOL ribbon collapse toggle:
                // double-click a tab, press Ctrl+F1, or use the chevron to
                // collapse the command area down to this strip.
                if ui.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::F1)) {
                    self.ribbon_minimized = !self.ribbon_minimized;
                }
                ui.add_space(3.0);
                let mut toggle_minimize = false;
                egui::Frame::new()
                    .fill(pal.ribbon_tab_bg)
                    .corner_radius(egui::CornerRadius { nw: 7, ne: 7, sw: 0, se: 0 })
                    .inner_margin(egui::Margin::symmetric(6, 0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for tab in RibbonTab::ALL {
                                let (double_clicked, clicked) = ribbon_tab(ui, &pal, tab.label(), self.active_ribbon == tab);
                                if double_clicked {
                                    toggle_minimize = true;
                                } else if clicked {
                                    self.active_ribbon = tab;
                                    if self.ribbon_minimized {
                                        self.ribbon_minimized = false;
                                    }
                                }
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let (icon, text) = if self.ribbon_minimized { (Icon::ExpandAll, "展开功能区") } else { (Icon::CollapseAll, "收起功能区") };
                                if small_title_button(ui, &pal, icon, text, "双击任意选项卡或按 Ctrl+F1 也可展开 / 收起功能区") {
                                    toggle_minimize = true;
                                }
                            });
                        });
                    });
                if toggle_minimize {
                    self.ribbon_minimized = !self.ribbon_minimized;
                }

                // Command groups
                let mut action: Option<RibbonAction> = None;
                if !self.ribbon_minimized {
                    egui::ScrollArea::horizontal()
                        .id_salt("ribbon_scroll")
                        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                self.ribbon_content(ui, &pal, &mut action);
                            });
                        });
                    ui.add_space(3.0);
                } else {
                    ui.add_space(2.0);
                }
                if let Some(a) = action {
                    self.handle_ribbon_action(&ctx, a);
                } else if let Some(a) = title_action {
                    self.handle_ribbon_action(&ctx, a);
                }
            });
    }

    fn ribbon_content(&self, ui: &mut egui::Ui, pal: &Palette, action: &mut Option<RibbonAction>) {
        let mut btn = |ui: &mut egui::Ui, icon: Icon, label: &str, enabled: bool, primary: bool, active: bool, tip: &str, act: RibbonAction| {
            if ribbon_button(ui, pal, icon, label, enabled, primary, active, tip).clicked() {
                *action = Some(act);
            }
        };
        let solving = self.solving;
        let busy = self.history_locked();
        match self.active_ribbon {
            RibbonTab::Home => {
                group(ui, pal, "文件", |ui| {
                    btn(ui, Icon::New, "模型向导", true, false, false, "三步引导新建模型：选物理场 → 选研究 → 选起步几何", RibbonAction::OpenWizard);
                    btn(ui, Icon::New, "空白新建", true, false, false, "新建一个基础金属块稳态传热模型", RibbonAction::New);
                    btn(ui, Icon::Open, "打开", true, false, false, "打开 JSON 工程文件", RibbonAction::Open);
                    btn(ui, Icon::Save, "保存", true, false, false, "保存工程到 JSON 文件", RibbonAction::Save);
                    btn(ui, Icon::Save, "另存为", true, false, false, "将工程另存到新的 JSON 文件", RibbonAction::SaveAs);
                });
                group(ui, pal, "编辑", |ui| {
                    let undo_tip = if self.can_undo() {
                        format!("撤销上一步模型修改 (Ctrl+Z) · 当前可撤销 {} 步（最多 50 步）", self.history.undo_count())
                    } else {
                        "撤销上一步模型修改 (Ctrl+Z) · 暂无可撤销操作".to_owned()
                    };
                    let redo_tip = if self.can_redo() {
                        format!("重做已撤销的修改 (Ctrl+Y / Ctrl+Shift+Z) · 当前可重做 {} 步", self.history.redo_count())
                    } else {
                        "重做已撤销的修改 (Ctrl+Y / Ctrl+Shift+Z) · 暂无可重做操作".to_owned()
                    };
                    btn(ui, Icon::Undo, "撤销", self.can_undo(), false, false, &undo_tip, RibbonAction::Undo);
                    btn(ui, Icon::Redo, "重做", self.can_redo(), false, false, &redo_tip, RibbonAction::Redo);
                });
                group(ui, pal, "模型", |ui| {
                    btn(ui, Icon::Library, "案例库", true, false, false, "浏览并一键加载 8 个内置经典多物理场案例（传热/焦耳热/模态/FRF/屈曲/拓扑优化/层流/CHT）", RibbonAction::OpenAppLibrary);
                    btn(ui, Icon::Demo, "热传导案例", true, false, false, "快速加载：带局部热源与对流散热的 3D 金属散热块", RibbonAction::Demo);
                    btn(ui, Icon::Mesh, "生成网格", !busy, false, false, "按当前网格预设生成 3D 四面体网格并显示线框", RibbonAction::GenerateMesh);
                    btn(ui, Icon::Solve, "计算", !busy, true, false, "在后台运行内置 3D 有限元求解器（CSR + CG）", RibbonAction::Solve);
                    btn(ui, Icon::Stop, "停止", solving, false, false, "取消当前求解任务", RibbonAction::Cancel);
                });
                group(ui, pal, "视图", |ui| {
                    btn(ui, Icon::Reset, "视图归位", true, false, false, "将 3D 视图重置为默认等轴测视角", RibbonAction::ResetView);
                    let theme_label = match self.theme_mode {
                        ThemeMode::Dark => "浅色",
                        ThemeMode::Light => "深色",
                    };
                    btn(ui, Icon::Theme, theme_label, true, false, false, "切换深色 / 浅色主题", RibbonAction::ToggleTheme);
                    btn(ui, Icon::Wireframe, "线框", true, false, self.project.mesh.show_wireframe, "显示 / 隐藏表面网格线框叠加", RibbonAction::ToggleWireframe);
                    btn(ui, Icon::Layout, "重置布局", true, false, false, "恢复默认的四栏停靠布局", RibbonAction::ResetLayout);
                });
                group(ui, pal, "帮助", |ui| {
                    btn(ui, Icon::External, "工具链管理", true, false, self.show_toolchain, "自动探测与管理 Gmsh / Elmer / CalculiX / OpenFOAM 外部工具链", RibbonAction::OpenToolchain);
                    btn(ui, Icon::Help, "使用说明", true, false, false, "查看工作流、快捷键与外部求解器协议", RibbonAction::Help);
                });
            }
            RibbonTab::Definitions => {
                group(ui, pal, "参数", |ui| {
                    btn(ui, Icon::Sigma, "参数表", true, false, false, "打开全局参数表（名称 / 表达式 / 计算值 / 描述）", RibbonAction::OpenParameters);
                    btn(ui, Icon::Add, "添加参数", true, false, false, "向参数表添加一个新参数", RibbonAction::AddParam);
                });
                group(ui, pal, "定义", |ui| {
                    btn(ui, Icon::Sigma, "函数", true, false, false, "打开用户自定义函数（全局定义 › 函数）", RibbonAction::OpenFunctions);
                    btn(ui, Icon::Add, "添加函数", true, false, false, "添加一个用户自定义函数 f(x1, x2, …)", RibbonAction::AddFunction);
                    btn(ui, Icon::Sigma, "变量", true, false, false, "打开组件变量（组件 1 › 定义 › 变量）", RibbonAction::OpenVariables);
                    btn(ui, Icon::Add, "添加变量", true, false, false, "添加一个由参数推导的变量", RibbonAction::AddVariable);
                    btn(ui, Icon::Info, "方程视图", true, false, false, "查看控制方程、材料属性与源项（全局定义 › 方程视图）", RibbonAction::OpenEquationView);
                    btn(ui, Icon::Layout, "坐标系", true, false, false, "打开全局坐标系（全局定义 › 坐标系）", RibbonAction::OpenCoordSystems);
                });
                group(ui, pal, "建模操作", |ui| {
                    btn(ui, Icon::Cube, "阵列", true, false, false, "将当前几何图元复制成 X / Y / Z 方向阵列", RibbonAction::Array);
                    btn(ui, Icon::Layout, "分割", true, false, false, "把选中的几何图元沿 X / Y / Z 等分成多个子块", RibbonAction::Split);
                    btn(ui, Icon::Layout, "镜像", true, false, false, "把选中的几何图元关于 X / Y / Z = 0 平面镜像", RibbonAction::Mirror);
                    btn(ui, Icon::Layout, "缩放", true, false, false, "把选中的几何图元按缩放因子关于原点缩放", RibbonAction::Scale);
                });
                group(ui, pal, "更多", |ui| {
                    btn(ui, Icon::Delete, "删除图元", true, false, false, "删除当前选中的几何图元", RibbonAction::DeleteFeature);
                });
                group(ui, pal, "测量", |ui| {
                    btn(ui, Icon::Search, "测量", true, false, false, "测量几何：包围盒尺寸、表面积与体积", RibbonAction::Measure);
                    btn(ui, Icon::Search, "查询", true, false, false, "按域查询：材料、包围盒、表面积与体积", RibbonAction::Query);
                    btn(ui, Icon::Add, "框选择", true, false, false, "新建一个空间包围盒选择集（几何重建后自动重新解析边界）", RibbonAction::BoxSelection);
                });
                group(ui, pal, "外部求解器", |ui| {
                    btn(ui, Icon::Export, "导出 Elmer", true, false, false, "导出 Elmer 案例目录（case.sif + 原生网格），可用 ElmerSolver 求解", RibbonAction::ExportElmer);
                    btn(ui, Icon::Export, "CalculiX", true, false, false, "导出或运行 CalculiX (ccx) 结构/热-力耦合案例（case.inp + .frd/.dat 回读）", RibbonAction::ExportCalculix);
                    btn(ui, Icon::Export, "OpenFOAM", true, false, false, "导出或运行 OpenFOAM CFD 案例（polyMesh + simpleFoam/pimpleFoam/buoyantBoussinesq + 场回读）", RibbonAction::ExportOpenFoam);
                });
                group(ui, pal, "材料", |ui| {
                    btn(ui, Icon::Library, "材料库", true, false, false, "查看内置材料库（铜 / 铝 / 水 / 空气 / 硅 / 玻璃）", RibbonAction::OpenLibrary);
                    btn(ui, Icon::Material, "项目材料", true, false, false, "编辑项目材料物性表达式并指派到几何域", RibbonAction::OpenMaterials);
                });
            }
            RibbonTab::Geometry => {
                group(ui, pal, "参数化图元", |ui| {
                    btn(ui, Icon::Cube, "长方体", true, false, false, "添加参数化长方体图元", RibbonAction::AddBox);
                    btn(ui, Icon::Cylinder, "圆柱体", true, false, false, "添加参数化圆柱体图元（轴向 Z）", RibbonAction::AddCylinder);
                    btn(ui, Icon::Sphere, "球体", true, false, false, "添加参数化球体图元", RibbonAction::AddSphere);
                    btn(ui, Icon::Cylinder, "圆锥/圆台", true, false, false, "添加参数化圆锥/圆台图元", RibbonAction::AddCone);
                    btn(ui, Icon::Sphere, "圆环", true, false, false, "添加参数化圆环图元", RibbonAction::AddTorus);
                    btn(ui, Icon::Cube, "2D 拉伸", true, false, false, "添加工作平面 2D 草图拉伸体（支持 2D 圆角）", RibbonAction::AddExtrude2D);
                    btn(ui, Icon::Cylinder, "2D 旋转", true, false, false, "添加工作平面 2D 草图旋转体（支持任意角度与 2D 圆角）", RibbonAction::AddRevolve2D);
                    btn(ui, Icon::Cube, "3D 倒角", true, false, false, "对当前选中几何体施加 3D 棱边圆角/倒角", RibbonAction::AddFillet);
                });
                group(ui, pal, "导入", |ui| {
                    btn(ui, Icon::Import, "STL/OBJ", true, false, false, "导入 STL 或 OBJ 三角网格作为几何域", RibbonAction::ImportGeometry);
                });
                let has_two = self.project.geometry.len() >= 2;
                group(ui, pal, "布尔与组合", |ui| {
                    btn(ui, Icon::Layout, "并集", has_two && !busy, false, false, "对两个几何对象执行布尔并集 (A ∪ B)", RibbonAction::Boolean(BooleanOp::Union));
                    btn(ui, Icon::Layout, "差集", has_two && !busy, false, false, "对两个几何对象执行布尔差集 (A − B)", RibbonAction::Boolean(BooleanOp::Difference));
                    btn(ui, Icon::Layout, "交集", has_two && !busy, false, false, "对两个几何对象执行布尔交集 (A ∩ B)", RibbonAction::Boolean(BooleanOp::Intersection));
                    btn(ui, Icon::Layout, "组合", has_two && !busy, false, false, "将多个几何对象组合成单一复合几何体", RibbonAction::Combine);
                });
                group(ui, pal, "完成几何", |ui| {
                    let fin = self.project.geometry_finalization;
                    btn(ui, Icon::Cube, "形成联合体", !busy, false, fin == GeometryFinalization::FormUnion, GeometryFinalization::FormUnion.short_desc(), RibbonAction::SetFinalization(GeometryFinalization::FormUnion));
                    btn(ui, Icon::Layout, "形成装配", !busy, false, fin == GeometryFinalization::FormAssembly, GeometryFinalization::FormAssembly.short_desc(), RibbonAction::SetFinalization(GeometryFinalization::FormAssembly));
                });
                group(ui, pal, "操作", |ui| {
                    btn(ui, Icon::Cube, "几何设置", true, false, false, "打开几何设置面板", RibbonAction::OpenGeometry);
                    btn(ui, Icon::Mesh, "生成网格", !busy, true, false, "按当前网格预设生成四面体网格", RibbonAction::GenerateMesh);
                });
            }
            RibbonTab::Materials => {
                group(ui, pal, "材料", |ui| {
                    btn(ui, Icon::Library, "材料库", true, false, false, "查看内置材料库", RibbonAction::OpenLibrary);
                    btn(ui, Icon::Material, "材料设置", true, false, false, "编辑材料物性表达式与域指派", RibbonAction::OpenMaterials);
                });
                group(ui, pal, "指派到选中域", |ui| {
                    let names = ["铜", "铝", "水", "空气"];
                    let icons = [Icon::Material; 4];
                    for (i, name) in names.iter().enumerate() {
                        btn(ui, icons[i], name, i < self.project.materials.len(), false, false, &format!("将材料“{name}”指派到当前选中的几何域"), RibbonAction::AssignMaterial(i));
                    }
                });
                group(ui, pal, "更多材料", |ui| {
                    if self.project.materials.len() > 4 {
                        btn(ui, Icon::Material, "硅", true, false, false, "将硅指派到当前选中的几何域", RibbonAction::AssignMaterial(4));
                    }
                    if self.project.materials.len() > 5 {
                        btn(ui, Icon::Material, "玻璃", true, false, false, "将玻璃指派到当前选中的几何域", RibbonAction::AssignMaterial(5));
                    }
                });
            }
            RibbonTab::Physics => {
                group(ui, pal, "物理场接口", |ui| {
                    btn(ui, Icon::Heat, "固体传热", true, false, self.project.physics.kind == PhysicsKind::HeatTransfer, "切换到“固体传热（稳态）”接口：-∇·(k∇T) = Q", RibbonAction::Physics(PhysicsKind::HeatTransfer));
                    btn(ui, Icon::Bolt, "静电场", true, false, self.project.physics.kind == PhysicsKind::Electrostatics, "切换到“静电场”接口：-∇·(ε∇V) = ρ", RibbonAction::Physics(PhysicsKind::Electrostatics));
                    btn(ui, Icon::Bolt, "静电流场", true, false, self.project.physics.kind == PhysicsKind::ElectricCurrents, "切换到“静电流场”接口：-∇·(σ∇V) = Qj", RibbonAction::Physics(PhysicsKind::ElectricCurrents));
                    btn(ui, Icon::Heat, "焦耳热", true, false, self.project.physics.kind == PhysicsKind::JouleHeating, "切换到“焦耳热耦合”接口：先求电流场 V，再以 Qj = σ|∇V|² 耦合传热 T", RibbonAction::Physics(PhysicsKind::JouleHeating));
                    btn(ui, Icon::Cube, "固体力学", true, false, self.project.physics.kind == PhysicsKind::SolidMechanics, "切换到“固体力学（线弹性）”接口：-∇·σ(u) = f，支持 3D 变形与 von Mises 应力", RibbonAction::Physics(PhysicsKind::SolidMechanics));
                    btn(ui, Icon::Heat, "热应力", true, false, self.project.physics.kind == PhysicsKind::ThermalStress, "切换到“热应力（热-力耦合）”接口：传热 T 与热膨胀 α(T-T_ref) 耦合求解位移与应力", RibbonAction::Physics(PhysicsKind::ThermalStress));
                    btn(ui, Icon::Bolt, "电热力", true, false, self.project.physics.kind == PhysicsKind::ElectroThermalStress, "切换到“焦耳热应力（电-热-力耦合）”接口：V → Q_J → T → 热应力与 3D 变形", RibbonAction::Physics(PhysicsKind::ElectroThermalStress));
                    btn(ui, Icon::Cube, "层流", true, false, self.project.physics.kind == PhysicsKind::LaminarFlow, "切换到“层流（不可压缩 Navier-Stokes）”接口：ρ(u·∇)u - ∇·(μ(∇u+∇uᵀ)) + ∇p = f", RibbonAction::Physics(PhysicsKind::LaminarFlow));
                    btn(ui, Icon::Heat, "共轭传热", true, false, self.project.physics.kind == PhysicsKind::ConjugateHeatTransfer, "切换到“共轭传热（流-热耦合）”接口：层流速度场耦合对流扩散传热", RibbonAction::Physics(PhysicsKind::ConjugateHeatTransfer));
                });
                group(ui, pal, "设置", |ui| {
                    btn(ui, Icon::Boundary, "物理场设置", true, false, false, "编辑域源项与边界条件", RibbonAction::OpenPhysics);
                    btn(ui, Icon::Add, "边界条件", true, false, false, "选中一个边界并在设置中配置边界条件（也可直接点击 3D 面片）", RibbonAction::AddBc);
                });
            }
            RibbonTab::Mesh => {
                group(ui, pal, "尺寸预设", |ui| {
                    for preset in MeshPreset::ALL {
                        btn(ui, Icon::Mesh, preset.label(), true, false, self.project.mesh.preset == preset, preset.description(), RibbonAction::SetPreset(preset));
                    }
                });
                group(ui, pal, "操作", |ui| {
                    btn(ui, Icon::Mesh, "生成网格", !busy, true, false, "一键生成 3D 四面体网格并在视口显示线框", RibbonAction::GenerateMesh);
                    btn(ui, Icon::Open, "导入网格", !busy, false, false, "导入外部 Gmsh (.msh) 或 STL (.stl) 3D 网格并自动分组边界面", RibbonAction::ImportMesh);
                    btn(ui, Icon::Mesh, "Gmsh / STEP", !solving && self.frame_export.is_none(), false, false, "使用外部 Gmsh 划分参数化几何或导入 STEP/IGES CAD 文件", RibbonAction::OpenGmsh);
                    btn(ui, Icon::Wireframe, "线框", true, false, self.project.mesh.show_wireframe, "显示 / 隐藏线框叠加", RibbonAction::ToggleWireframe);
                    btn(ui, Icon::Info, "网格设置", true, false, false, "打开网格设置面板", RibbonAction::OpenMesh);
                });
            }
            RibbonTab::Study => {
                group(ui, pal, "研究类型", |ui| {
                    btn(ui, Icon::Study, "稳态", true, false, self.project.study.kind == StudyKind::Stationary, "稳态求解（单工况）", RibbonAction::StudyKind(StudyKind::Stationary));
                    btn(ui, Icon::Sweep, "参数扫描", true, false, self.project.study.kind == StudyKind::Parametric, "单参数扫描：对指定参数的一组取值依次求解", RibbonAction::StudyKind(StudyKind::Parametric));
                    btn(ui, Icon::Study, "瞬态", true, false, self.project.study.kind == StudyKind::Transient, "瞬态时间步进求解（向后欧拉 BDF1，支持传热、焦耳热与热应力）", RibbonAction::StudyKind(StudyKind::Transient));
                    btn(ui, Icon::Study, "特征频率", true, false, self.project.study.kind == StudyKind::Eigenfrequency, "结构模态分析（Ku = ω²Mu），求解前 N 阶固有频率与 3D 振型", RibbonAction::StudyKind(StudyKind::Eigenfrequency));
                    btn(ui, Icon::Sweep, "频域", true, false, self.project.study.kind == StudyKind::FrequencyDomain, "频域谐响应扫频分析：(K - ω²M + iωC)û = f̂，求解幅频响应与复相位动画", RibbonAction::StudyKind(StudyKind::FrequencyDomain));
                    btn(ui, Icon::Study, "线性屈曲", true, false, self.project.study.kind == StudyKind::LinearBuckling, "结构线性屈曲特征值分析：(K₀ + λ K_G)φ = 0，求解临界屈曲载荷因子 λ 与屈曲模态", RibbonAction::StudyKind(StudyKind::LinearBuckling));
                    btn(ui, Icon::Study, "拓扑优化", true, false, self.project.study.kind == StudyKind::TopologyOptimization, "3D SIMP 密度法柔度最小化拓扑优化", RibbonAction::StudyKind(StudyKind::TopologyOptimization));
                });
                group(ui, pal, "求解", |ui| {
                    btn(ui, Icon::Solve, "计算", !busy, true, false, "运行内置有限元求解器", RibbonAction::Solve);
                    btn(ui, Icon::Stop, "停止", solving, false, false, "取消当前求解任务", RibbonAction::Cancel);
                    btn(ui, Icon::Info, "研究设置", true, false, false, "打开研究设置面板", RibbonAction::OpenStudy);
                });
                group(ui, pal, "外部求解器", |ui| {
                    btn(ui, Icon::Job, "导出 job", true, false, false, "导出标准 job.json 供外部 CLI 求解器使用", RibbonAction::ExportJob);
                    btn(ui, Icon::External, "运行外部", !busy, false, false, "调用外部求解器命令，解析 stdout 进度并回读结果", RibbonAction::RunExternal);
                    btn(ui, Icon::Solve, "Elmer 求解", !busy, false, false, "导出并后台运行 ElmerSolver，实时绘制残差曲线并回读 ASCII VTU 云图", RibbonAction::RunElmer);
                });
            }
            RibbonTab::Results => {
                group(ui, pal, "绘图", |ui| {
                    btn(ui, Icon::Surface, "表面云图", true, false, self.project.results.mode == DisplayMode::SurfaceContour, "在 3D 表面渲染标量场云图", RibbonAction::Display(DisplayMode::SurfaceContour));
                    btn(ui, Icon::Slice, "剖切面", true, false, self.project.results.mode == DisplayMode::SliceContour, "使用可拖动剖切平面显示内部截面云图", RibbonAction::Display(DisplayMode::SliceContour));
                    btn(ui, Icon::Cube, "几何视图", true, false, self.project.results.mode == DisplayMode::Geometry, "显示几何 / 网格，不显示云图", RibbonAction::Display(DisplayMode::Geometry));
                    btn(ui, Icon::Probe, "点探针", true, false, false, "管理探针点并查看插值结果", RibbonAction::OpenResults(ResultView::Probes));
                    btn(ui, Icon::Curve, "剖线图", true, false, false, "编辑 1D 剖线并查看曲线", RibbonAction::OpenResults(ResultView::CutLine));
                    btn(ui, Icon::Sigma, "衍生值", true, false, false, "域体积/边界面积分、平均值、最值、法向通量积分与 CSV 导出", RibbonAction::OpenResults(ResultView::DerivedValues));
                });
                group(ui, pal, "色带", |ui| {
                    for cm in ColormapKind::ALL {
                        let icon = match cm {
                            ColormapKind::Viridis => Icon::CmapViridis,
                            ColormapKind::Rainbow => Icon::CmapRainbow,
                            ColormapKind::Jet => Icon::CmapJet,
                        };
                        btn(ui, icon, cm.label(), true, false, self.project.results.colormap == cm, "选择云图色带", RibbonAction::Colormap(cm));
                    }
                });
                group(ui, pal, "显示", |ui| {
                    btn(ui, Icon::Wireframe, "线框", true, false, self.project.mesh.show_wireframe, "显示 / 隐藏线框叠加", RibbonAction::ToggleWireframe);
                    btn(ui, Icon::Colorbar, "Colorbar", true, false, self.project.results.colorbar, "显示 / 隐藏 3D 视口右侧的 Colorbar 图例", RibbonAction::ToggleColorbar);
                    btn(ui, Icon::Curve, "结果曲线", true, false, false, "切换到“剖线 / 扫描图”面板", RibbonAction::OpenPlotsTab);
                });
                group(ui, pal, "导出", |ui| {
                    btn(ui, Icon::Export, "导出 CSV", true, false, false, "导出当前标量场的节点数据为 CSV", RibbonAction::ExportCsv);
                    btn(ui, Icon::Export, "导出 VTK", true, false, false, "导出当前网格与标量/矢量场为 legacy VTK", RibbonAction::ExportVtk);
                    btn(ui, Icon::Export, "VTU/PVD", true, false, false, "导出原生 VTK XML (.vtu) 及多工况 ParaView 序列 (.pvd)", RibbonAction::ExportVtuPvd);
                    btn(ui, Icon::Export, "导出报告", true, false, false, "导出当前仿真参数、网格与场量统计的独立 HTML 报告", RibbonAction::ExportHtmlReport);
                });
            }
        }
    }

    fn handle_ribbon_action(&mut self, ctx: &egui::Context, action: RibbonAction) {
        match action {
            RibbonAction::New => self.action_new_project(),
            RibbonAction::OpenWizard => {
                self.wizard_step = 0;
                self.show_wizard = true;
            }
            RibbonAction::OpenAppLibrary => {
                self.show_library = true;
            }
            RibbonAction::OpenToolchain => {
                self.open_toolchain_manager(ctx);
            }
            RibbonAction::Open => self.action_open_project(),
            RibbonAction::Save => self.action_save_project(false),
            RibbonAction::SaveAs => self.action_save_project(true),
            RibbonAction::Undo => self.action_undo(),
            RibbonAction::Redo => self.action_redo(),
            RibbonAction::Demo => self.action_load_demo(),
            RibbonAction::ExportHtmlReport => self.action_export_html_report(),
            RibbonAction::ImportMesh => self.action_import_mesh(),
            RibbonAction::GenerateMesh => {
                self.do_generate_mesh();
                self.selection = Selection::Mesh;
                self.active_ribbon = RibbonTab::Mesh;
            }
            RibbonAction::Solve => self.start_internal_solve(ctx),
            RibbonAction::Cancel => self.action_cancel_solve(),
            RibbonAction::ResetView => {
                self.fit_view();
                self.invalidate_results();
            }
            RibbonAction::ToggleTheme => self.action_toggle_theme(ctx),
            RibbonAction::ResetLayout => self.action_reset_layout(),
            RibbonAction::Help => self.show_help = true,
            RibbonAction::AddParam => self.action_add_parameter(),
            RibbonAction::OpenParameters => {
                self.selection = Selection::Parameters;
                self.active_ribbon = RibbonTab::Definitions;
            }
            RibbonAction::OpenFunctions => {
                self.selection = Selection::Functions;
                self.active_ribbon = RibbonTab::Definitions;
                self.expanded.insert("functions".into());
            }
            RibbonAction::AddFunction => {
                self.expanded.insert("functions".into());
                self.action_add_function();
            }
            RibbonAction::OpenVariables => {
                self.selection = Selection::Variables;
                self.active_ribbon = RibbonTab::Definitions;
                self.expanded.insert("variables".into());
            }
            RibbonAction::AddVariable => {
                self.expanded.insert("variables".into());
                self.action_add_variable();
            }
            RibbonAction::Measure => self.action_measure(),
            RibbonAction::OpenEquationView => {
                self.selection = Selection::EquationView;
                self.active_ribbon = RibbonTab::Definitions;
            }
            RibbonAction::OpenCoordSystems => {
                self.selection = Selection::CoordSystems;
                self.active_ribbon = RibbonTab::Definitions;
                self.expanded.insert("csys".into());
            }
            RibbonAction::AddCoordSystem => {
                self.expanded.insert("csys".into());
                self.action_add_csys();
            }
            RibbonAction::Query => self.action_query(),
            RibbonAction::BoxSelection => {
                self.active_ribbon = RibbonTab::Definitions;
                self.show_box_selection = true;
            }
            RibbonAction::ExportElmer => {
                self.active_ribbon = RibbonTab::Definitions;
                self.show_export = true;
            }
            RibbonAction::ExportCalculix => {
                self.active_ribbon = RibbonTab::Definitions;
                self.show_calculix = true;
            }
            RibbonAction::ExportOpenFoam => {
                self.active_ribbon = RibbonTab::Definitions;
                self.show_openfoam = true;
            }
            RibbonAction::OpenGmsh => {
                self.active_ribbon = RibbonTab::Mesh;
                self.show_gmsh = true;
            }
            RibbonAction::Array => {
                self.active_ribbon = RibbonTab::Definitions;
                self.show_array = true;
            }
            RibbonAction::Split => {
                self.active_ribbon = RibbonTab::Definitions;
                self.show_split = true;
            }
            RibbonAction::Mirror => {
                self.active_ribbon = RibbonTab::Definitions;
                self.show_mirror = true;
            }
            RibbonAction::Scale => {
                self.active_ribbon = RibbonTab::Definitions;
                self.show_scale = true;
            }
            RibbonAction::DeleteFeature => self.action_delete_selected_feature(),
            RibbonAction::OpenLibrary => {
                self.selection = Selection::MaterialLibrary;
                self.active_ribbon = RibbonTab::Materials;
            }
            RibbonAction::AddBox => self.action_add_box(),
            RibbonAction::AddCylinder => self.action_add_cylinder(),
            RibbonAction::AddSphere => self.action_add_sphere(),
            RibbonAction::AddCone => self.action_add_cone(),
            RibbonAction::AddTorus => self.action_add_torus(),
            RibbonAction::AddExtrude2D => self.action_add_extrude2d(),
            RibbonAction::AddRevolve2D => self.action_add_revolve2d(),
            RibbonAction::AddFillet => self.action_add_fillet(),
            RibbonAction::ImportGeometry => self.action_import_geometry(),
            RibbonAction::Boolean(op) => {
                self.active_ribbon = RibbonTab::Geometry;
                self.boolean_op = op;
                let n = self.project.geometry.len();
                if n >= 2 {
                    let a = self.selected_domain.unwrap_or(0).min(n - 1);
                    let b = if a == 0 { 1 } else { 0 };
                    self.boolean_a = a;
                    self.boolean_b = b;
                    self.show_boolean = true;
                } else {
                    self.push_log(LogLevel::Warn, "布尔运算至少需要 2 个几何对象，请先添加更多图元。".to_owned());
                }
            }
            RibbonAction::Combine => {
                self.active_ribbon = RibbonTab::Geometry;
                let n = self.project.geometry.len();
                if n >= 2 {
                    self.combine_selected = vec![true; n];
                    self.show_combine = true;
                } else {
                    self.push_log(LogLevel::Warn, "组合至少需要 2 个几何对象，请先添加更多图元。".to_owned());
                }
            }
            RibbonAction::SetFinalization(mode) => self.action_set_finalization(mode),
            RibbonAction::OpenGeometry => {
                self.selection = Selection::Geometry;
                self.active_ribbon = RibbonTab::Geometry;
            }
            RibbonAction::OpenMaterials => {
                self.selection = Selection::Materials;
                self.active_ribbon = RibbonTab::Materials;
            }
            RibbonAction::AssignMaterial(i) => self.action_assign_material(i),
            RibbonAction::Physics(kind) => self.action_set_physics(kind),
            RibbonAction::OpenPhysics => {
                self.selection = Selection::Physics;
                self.active_ribbon = RibbonTab::Physics;
            }
            RibbonAction::AddBc => {
                self.selection = Selection::Physics;
                self.active_ribbon = RibbonTab::Physics;
                self.expanded.insert("physics".into());
                if self.selected_boundary.is_none() {
                    self.selected_boundary = Some(1);
                }
                if let Some(id) = self.selected_boundary {
                    self.selected_domain = Some(crate::geometry::domain_of_boundary(id));
                }
                self.invalidate_results();
                if let Some(id) = self.selected_boundary {
                    let name = self
                        .preview
                        .as_ref()
                        .and_then(|p| p.boundaries.iter().find(|b| b.id == id))
                        .map(|b| b.name.clone())
                        .unwrap_or_else(|| format!("边界 {id}"));
                    self.push_log(LogLevel::Info, format!("已选中 {name}，请在“物理场”设置中为该边界添加或编辑边界条件。"));
                }
            }
            RibbonAction::OpenMesh => {
                self.selection = Selection::Mesh;
                self.active_ribbon = RibbonTab::Mesh;
            }
            RibbonAction::SetPreset(p) => {
                if self.project.mesh.preset != p {
                    self.project.mesh.preset = p;
                    if self.mesh.is_some() {
                        self.mesh_stale = true;
                    }
                    self.push_log(LogLevel::Info, format!("网格尺寸预设已切换为“{}”：{}。请重新点击“生成网格”。", p.label(), p.description()));
                    self.invalidate_results();
                }
            }
            RibbonAction::ToggleWireframe => {
                self.project.mesh.show_wireframe = !self.project.mesh.show_wireframe;
                self.invalidate_results();
            }
            RibbonAction::StudyKind(kind) => {
                if self.project.study.kind != kind {
                    self.project.study.kind = kind;
                    self.push_log(LogLevel::Info, format!("研究类型已切换为：{}", kind.label()));
                }
                self.selection = Selection::Study;
                self.active_ribbon = RibbonTab::Study;
            }
            RibbonAction::OpenStudy => {
                self.selection = Selection::Study;
                self.active_ribbon = RibbonTab::Study;
            }
            RibbonAction::Display(mode) => {
                match mode {
                    DisplayMode::SurfaceContour => {
                        self.select_node(Selection::Results(ResultView::Surface), RibbonTab::Results);
                    }
                    DisplayMode::SliceContour => {
                        self.select_node(Selection::Results(ResultView::Slice), RibbonTab::Results);
                    }
                    DisplayMode::Geometry => {
                        self.project.results.mode = DisplayMode::Geometry;
                        self.active_ribbon = RibbonTab::Results;
                        self.invalidate_results();
                    }
                }
                if mode != DisplayMode::Geometry && self.solution.is_none() {
                    self.push_log(LogLevel::Warn, "当前尚无计算结果，视口仍显示几何。请先点击“计算”。");
                }
            }
            RibbonAction::Colormap(kind) => {
                self.project.results.set_active_colormap(kind);
                self.invalidate_results();
            }
            RibbonAction::ToggleColorbar => {
                let next = !self.project.results.colorbar;
                self.project.results.set_active_colorbar(next);
                self.invalidate_results();
            }
            RibbonAction::ExportCsv => self.action_export_csv(),
            RibbonAction::ExportVtk => self.action_export_vtk(),
            RibbonAction::ExportVtuPvd => self.action_export_vtu_pvd(),
            RibbonAction::ExportJob => self.action_export_job(),
            RibbonAction::RunExternal => self.start_external_solve(ctx),
            RibbonAction::RunElmer => self.start_elmer_solve(ctx),
            RibbonAction::OpenResults(view) => {
                self.select_node(Selection::Results(view), RibbonTab::Results);
            }
            RibbonAction::OpenPlotsTab => {
                self.select_node(Selection::Results(ResultView::CutLine), RibbonTab::Results);
                let target = self
                    .dock
                    .iter_all_tabs()
                    .find(|(_, t)| **t == DockTab::Plots)
                    .map(|(p, _)| p);
                if let Some(p) = target {
                    let _ = self.dock.set_active_tab(p);
                }
            }
        }
    }

    pub(super) fn action_export_csv(&mut self) {
        let Some(case) = self.active_case().cloned() else {
            self.push_log(LogLevel::Error, "导出 CSV 失败：请先完成求解");
            return;
        };
        let name = format!("{}_field.csv", case.result.field);
        let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name(name).save_file() else {
            return;
        };
        match export_field_csv(&path, &case.mesh, &case.result) {
            Ok(()) => self.push_log(LogLevel::Success, format!("已导出节点场 CSV: {}", path.display())),
            Err(e) => self.push_log(LogLevel::Error, format!("导出 CSV 失败: {e}")),
        }
    }

    pub(super) fn action_export_html_report(&mut self) {
        let Some(case) = self.active_case().cloned() else {
            self.push_log(LogLevel::Error, "导出报告失败：请先完成求解");
            return;
        };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("HTML 仿真报告", &["html"])
            .set_file_name("simulation_report.html")
            .save_file()
        else {
            return;
        };
        match export_html_report(&path, &self.project, &case) {
            Ok(()) => self.push_log(LogLevel::Success, format!("已导出 HTML 仿真报告: {}", path.display())),
            Err(e) => self.push_log(LogLevel::Error, format!("导出报告失败: {e}")),
        }
    }

    pub(super) fn action_export_vtk(&mut self) {
        let Some(case) = self.active_case().cloned() else {
            self.push_log(LogLevel::Error, "导出 VTK 失败：请先完成求解");
            return;
        };
        let name = format!("result_{}.vtk", case.result.field.to_lowercase());
        let Some(path) = rfd::FileDialog::new().add_filter("VTK", &["vtk"]).set_file_name(name).save_file() else {
            return;
        };
        match export_vtk(&path, &case.mesh, &case.result) {
            Ok(()) => self.push_log(LogLevel::Success, format!("已导出 VTK: {}", path.display())),
            Err(e) => self.push_log(LogLevel::Error, format!("导出 VTK 失败: {e}")),
        }
    }
}
