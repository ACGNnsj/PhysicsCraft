//! Settings panel (centre-left dock): context-sensitive forms for every node
//! in the Model Builder tree, with live expression validation.

use super::widgets::{
    badge, card, colormap_preview, draw_icon, expr_edit, paint_icon_tile, panel_header, pill_button,
    section_title, Icon,
};
use super::*;
use crate::expr;
use crate::geometry::{boundary_id, domain_of_boundary};
use crate::model::{
    builtin_materials, parse_sweep_values, ClipAxis, ColormapKind, CurrentBc, CurrentBcKind, SolidBc, SolidBcKind,
    CutLineDef, DatasetDef, DatasetKind, DerivedValueKind, DisplayMode, ElectroBc, ElectroBcKind,
    FluidBc, FluidBcKind, GeometryKind, HeatBc, HeatBcKind, MaterialDef, MeshPreset, PlotGroupDef, PlotGroupKind,
    PlotQuantity, ProbeDef, StudyKind,
};
use crate::results::{
    evaluate_dataset, evaluate_derived_values_sweep, export_cutline_csv,
    export_derived_values_csv, export_resolved_dataset_csv, fmt_smart, ResolvedDataset,
};
use crate::theme::Palette;

/// Evaluate an expression that may use x/y/z (when `sample` is Some) plus parameters.
pub(super) fn eval_spatial(
    text: &str,
    params: &HashMap<String, f64>,
    sample: Option<[f64; 3]>,
) -> Result<f64, String> {
    if text.trim().is_empty() {
        return Err("表达式为空".to_owned());
    }
    let ast = expr::parse(text)?;
    let p = sample.unwrap_or([0.0, 0.0, 0.0]);
    let mut lookup = |name: &str| -> Option<f64> {
        match name {
            "x" if sample.is_some() => Some(p[0]),
            "y" if sample.is_some() => Some(p[1]),
            "z" if sample.is_some() => Some(p[2]),
            _ => params.get(name).copied().or_else(|| expr::builtin_constant(name)),
        }
    };
    expr::eval_ast(&ast, &mut lookup)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expr_field(
    ui: &mut egui::Ui,
    pal: &Palette,
    label: &str,
    id: impl std::hash::Hash + std::fmt::Debug + Clone,
    text: &mut String,
    params: &HashMap<String, f64>,
    sample: Option<[f64; 3]>,
    unit: &str,
    display_scale: f64,
    display_unit: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
        ui.painter().text(
            Pos2::new(r.left(), r.center().y),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(12.5),
            pal.text_muted,
        );
        let width = (ui.available_width() - 4.0).clamp(100.0, 190.0);
        let resp = expr_edit(ui, pal, id, text, width);
        changed = resp.changed();
    });
    let res = eval_spatial(text, params, sample);
    ui.horizontal_wrapped(|ui| {
        ui.add_space(92.0);
        match res {
            Ok(v) => {
                let (val, u) = if display_scale != 1.0 {
                    (v * display_scale, display_unit)
                } else {
                    (v, unit)
                };
                let extra = if display_scale != 1.0 && !unit.is_empty() {
                    format!("  ({} {})", fmt_smart(v), unit)
                } else {
                    String::new()
                };
                ui.label(
                    RichText::new(format!("= {} {}{}", fmt_smart(val), u, extra))
                        .size(11.5)
                        .color(pal.text_muted),
                );
            }
            Err(e) => {
                ui.label(RichText::new(format!("× {e}")).size(11.5).color(pal.error));
            }
        }
    });
    ui.add_space(3.0);
    changed
}

fn hint_card(ui: &mut egui::Ui, pal: &Palette, text: &str) {
    egui::Frame::new()
        .fill(pal.panel_alt)
        .stroke(egui::Stroke::new(1.0, pal.stroke))
        .corner_radius(egui::CornerRadius::same(7))
        .inner_margin(egui::Margin { left: 8, right: 9, top: 7, bottom: 7 })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                let (r, _) = ui.allocate_exact_size(Vec2::new(20.0, 20.0), egui::Sense::hover());
                paint_icon_tile(ui.painter(), r, pal, Icon::Info, pal.accent, false);
                ui.add(
                    egui::Label::new(RichText::new(text).size(12.0).color(pal.text_muted))
                        .wrap()
                        .halign(egui::Align::LEFT),
                );
            });
        });
}

fn icon_for_selection(sel: Selection) -> Icon {
    match sel {
        Selection::Parameters => Icon::Sigma,
        Selection::Functions => Icon::Sigma,
        Selection::Variables => Icon::Sigma,
        Selection::EquationView => Icon::Info,
        Selection::CoordSystems => Icon::Layout,
        Selection::IdentityPairs => Icon::Layout,
        Selection::MaterialLibrary => Icon::Library,
        Selection::Geometry => Icon::Cube,
        Selection::GeometryFeature(_) => Icon::Cube,
        Selection::Materials => Icon::Material,
        Selection::Physics => Icon::Boundary,
        Selection::Mesh => Icon::Mesh,
        Selection::Study => Icon::Study,
        Selection::Results(ResultView::Surface) => Icon::Surface,
        Selection::Results(ResultView::Slice) => Icon::Slice,
        Selection::Results(ResultView::Probes) => Icon::Probe,
        Selection::Results(ResultView::CutLine) => Icon::Curve,
        Selection::Results(ResultView::DerivedValues) => Icon::Sigma,
        Selection::Results(ResultView::Dataset(_)) => Icon::Library,
        Selection::Results(ResultView::PlotGroup(_)) => Icon::Results,
    }
}

impl WorkbenchApp {
    pub(super) fn ui_settings(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal;
        let (title, subtitle) = self.settings_header();
        egui::Frame::new()
            .fill(pal.panel_bg)
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| {
                panel_header(ui, &pal, icon_for_selection(self.selection), &title, Some(&subtitle));
                let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(sep, 0.0, pal.stroke);
                ui.add_space(6.0);
                egui::ScrollArea::vertical()
                    .id_salt("settings_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 6.0;
                        match self.selection {
                            Selection::Parameters => self.settings_parameters(ui, &pal),
                            Selection::Functions => self.settings_functions(ui, &pal),
                            Selection::Variables => self.settings_variables(ui, &pal),
                            Selection::EquationView => self.settings_equation_view(ui, &pal),
                            Selection::CoordSystems => self.settings_coord_systems(ui, &pal),
                            Selection::IdentityPairs => self.settings_identity_pairs(ui, &pal),
                            Selection::MaterialLibrary => self.settings_material_library(ui, &pal),
                            Selection::Geometry => self.settings_geometry(ui, &pal),
                            Selection::GeometryFeature(i) => self.settings_geometry_feature(ui, &pal, i),
                            Selection::Materials => self.settings_materials(ui, &pal),
                            Selection::Physics => self.settings_physics(ui, &pal),
                            Selection::Mesh => self.settings_mesh(ui, &pal),
                            Selection::Study => self.settings_study(ui, &pal),
                            Selection::Results(view) => self.settings_results(ui, &pal, view),
                        }
                        ui.add_space(16.0);
                    });
            });
    }

    fn settings_header(&self) -> (String, String) {
        match self.selection {
            Selection::Parameters => ("参数 1".into(), "全局定义 · 表达式实时求值".into()),
            Selection::Functions => ("函数".into(), "全局定义 · 用户自定义函数".into()),
            Selection::Variables => ("变量 1".into(), "组件 1 · 定义 · 由参数与函数推导的变量".into()),
            Selection::EquationView => ("方程视图".into(), "全局定义 · 控制方程与已代入的模型数据".into()),
            Selection::CoordSystems => ("坐标系".into(), "全局定义 · 局部坐标系（原点与绕 Z 旋转角）".into()),
            Selection::IdentityPairs => ("一致对 (Identity Pairs)".into(), "组件定义 · 形成装配接触面连续性（内部求解器 / Elmer Mortar BC）".into()),
            Selection::MaterialLibrary => ("材料库".into(), "全局定义 · 内置材料".into()),
            Selection::Geometry => ("几何 1".into(), "组件 1 · 参数化图元".into()),
            Selection::GeometryFeature(i) => {
                let name = self
                    .project
                    .geometry
                    .get(i)
                    .map(|g| g.name.clone())
                    .unwrap_or_else(|| "几何图元".into());
                let kind = self
                    .project
                    .geometry
                    .get(i)
                    .map(|g| g.kind.kind_label())
                    .unwrap_or("");
                (name, format!("组件 1 · 几何 · {kind}"))
            }
            Selection::Materials => ("材料".into(), "组件 1 · 物性表达式与域指派".into()),
            Selection::Physics => {
                let kind = self.project.physics.kind;
                (
                    format!(
                        "{} ({})",
                        kind.short_label(),
                        match kind {
                            PhysicsKind::HeatTransfer => "ht",
                            PhysicsKind::Electrostatics => "es",
                            PhysicsKind::ElectricCurrents => "ec",
                            PhysicsKind::JouleHeating => "jh",
                            PhysicsKind::SolidMechanics => "solid",
                            PhysicsKind::ThermalStress => "ts",
                            PhysicsKind::ElectroThermalStress => "ets",
                            PhysicsKind::LaminarFlow => "spf",
                            PhysicsKind::ConjugateHeatTransfer => "cht",
                        }
                    ),
                    format!("组件 1 · {}", kind.label()),
                )
            }
            Selection::Mesh => ("网格 1".into(), format!("组件 1 · 预设“{}”", self.project.mesh.preset.label())),
            Selection::Study => ("研究 1".into(), format!("研究 · {}", self.project.study.kind.label())),
            Selection::Results(ResultView::Dataset(i)) => {
                if let Some(ds) = self.project.results.datasets.get(i) {
                    (ds.name.clone(), format!("结果 · 数据集 ({} · {})", ds.id, ds.kind_badge()))
                } else {
                    ("数据集".into(), "结果 · 数据集".into())
                }
            }
            Selection::Results(ResultView::PlotGroup(i)) => {
                if let Some(pg) = self.project.results.plot_groups.get(i) {
                    (pg.name.clone(), format!("结果 · 绘图组 ({} → {})", pg.id, pg.dataset_id))
                } else {
                    ("绘图组".into(), "结果 · 绘图组".into())
                }
            }
            Selection::Results(v) => (v_title(v).into(), "结果 · 后处理与导出".into()),
        }
    }

    // -----------------------------------------------------------------------
    // Global definitions: parameters
    // -----------------------------------------------------------------------

    fn settings_parameters(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        hint_card(
            ui,
            pal,
            "支持 + − × ÷ ^、括号、sin/exp/sqrt 等函数与常数 pi、e；参数可相互引用并自动检测循环引用。几何、材料、源项、边界条件与扫描取值随之实时联动。",
        );
        let mut changed = false;
        let mut delete_idx: Option<usize> = None;
        let mut add_clicked = false;

        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(Vec2::new(76.0, 18.0), egui::Sense::hover());
            ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "名称", egui::FontId::proportional(11.5), pal.text_muted);
            ui.label(RichText::new("表达式").size(11.5).color(pal.text_muted));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new("计算值/描述").size(11.5).color(pal.text_muted));
            });
        });
        let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
        ui.painter().rect_filled(sep, 0.0, pal.stroke);
        ui.add_space(3.0);

        let n = self.project.parameters.len();
        for i in 0..n {
            ui.push_id(("param_row", i), |ui| {
                ui.horizontal(|ui| {
                    let p = &mut self.project.parameters[i];
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut p.name)
                            .id_salt("name")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(76.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    let w = (ui.available_width() - 22.0).max(90.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut p.expression)
                            .id_salt("expr")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(w)
                            .hint_text("例如 L/2 或 4.0e7")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    let del = ui.add(egui::Button::new(RichText::new("×").size(14.0).color(pal.text_muted)).frame(false));
                    if del.on_hover_text("删除参数").clicked() {
                        delete_idx = Some(i);
                    }
                });
                ui.horizontal(|ui| {
                    let ev = self.param_evals.get(i);
                    let (value_text, value_color, err_text) = match ev {
                        Some(pe) if pe.error.is_none() => {
                            let v = pe.value.unwrap_or(f64::NAN);
                            (format!("= {}", fmt_smart(v)), pal.success, None)
                        }
                        Some(pe) => ("错误".to_owned(), pal.error, pe.error.clone().or_else(|| Some("表达式错误".to_owned()))),
                        None => ("—".to_owned(), pal.text_faint, None),
                    };
                    let val = ui.add_sized(
                        [100.0, 20.0],
                        egui::Label::new(RichText::new(value_text).size(12.0).color(value_color)),
                    );
                    if let Some(err) = err_text {
                        val.on_hover_text(err);
                    }
                    let p = &mut self.project.parameters[i];
                    let w = (ui.available_width() - 4.0).max(80.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut p.description)
                            .id_salt("desc")
                            .font(egui::FontId::proportional(11.5))
                            .desired_width(w)
                            .hint_text("描述（可选）")
                            .text_color(pal.text_muted)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                });
                let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(sep, 0.0, pal.stroke.gamma_multiply(0.55));
                ui.add_space(2.0);
            });
        }
        ui.add_space(2.0);

        // Error summary
        let errors: Vec<(String, String)> = self
            .project
            .parameters
            .iter()
            .zip(self.param_evals.iter())
            .filter_map(|(p, ev)| ev.error.as_ref().map(|e| (p.name.clone(), e.clone())))
            .collect();
        if !errors.is_empty() {
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(255, 90, 90, 26))
                .stroke(egui::Stroke::new(1.0, pal.error))
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.label(RichText::new("参数表达式错误").size(12.5).strong().color(pal.error));
                    for (name, err) in &errors {
                        ui.label(RichText::new(format!("· {name}: {err}")).size(12.0).color(pal.error));
                    }
                });
            ui.add_space(4.0);
        }

        ui.horizontal(|ui| {
            if ui.button("＋ 添加参数").clicked() {
                add_clicked = true;
            }
            ui.label(RichText::new(format!("共 {} 个参数", self.project.parameters.len())).size(12.0).color(pal.text_muted));
        });
        if add_clicked {
            self.action_add_parameter();
            return;
        }
        if let Some(i) = delete_idx {
            if i < self.project.parameters.len() {
                let name = self.project.parameters.remove(i).name;
                self.push_log(LogLevel::Info, format!("已删除参数: {name}"));
                changed = true;
            }
        }
        if changed {
            self.recompute_model(false);
        }
    }

    // -----------------------------------------------------------------------
    // User-defined functions (全局定义 › 函数)
    // -----------------------------------------------------------------------

    fn settings_functions(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        hint_card(
            ui,
            pal,
            "函数用于在任意表达式里复用自定义公式，例如 f(x) 或 k_T(T)。函数体可使用自变量、常数（pi、e）与内置函数；参数表、热源、材料属性、边界条件与扫描取值都能调用它。",
        );
        let mut changed = false;
        let mut delete_idx: Option<usize> = None;
        let mut add_clicked = false;
        let n = self.project.functions.len();
        for i in 0..n {
            ui.push_id(("func_row", i), |ui| {
                let f = &mut self.project.functions[i];
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut f.name)
                            .id_salt("fname")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(70.0)
                            .hint_text("名称")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    ui.label(RichText::new("(").size(13.0).color(pal.text_muted));
                    let mut args_text = f.args.join(", ");
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut args_text)
                            .id_salt("fargs")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(70.0)
                            .hint_text("自变量")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    if resp.changed() {
                        f.args = args_text
                            .split(',')
                            .map(|s| s.trim().to_owned())
                            .filter(|s| !s.is_empty())
                            .collect();
                        changed = true;
                    }
                    ui.label(RichText::new(") =").size(13.0).color(pal.text_muted));
                    let w = (ui.available_width() - 22.0).max(90.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut f.expression)
                            .id_salt("fexpr")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(w)
                            .hint_text("例如 x^2*exp(-x^2)")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    let del = ui.add(egui::Button::new(RichText::new("×").size(14.0).color(pal.text_muted)).frame(false));
                    if del.on_hover_text("删除函数").clicked() {
                        delete_idx = Some(i);
                    }
                });
                ui.horizontal(|ui| {
                    match crate::expr::check_syntax(&f.expression) {
                        Ok(()) => {
                            ui.label(RichText::new("语法正确").size(11.5).color(pal.success));
                        }
                        Err(e) => {
                            ui.label(RichText::new(format!("语法错误：{e}")).size(11.5).color(pal.error));
                        }
                    }
                    let signature = if f.args.is_empty() {
                        format!("{}( )", f.name.trim())
                    } else {
                        format!("{}({})", f.name.trim(), f.args.join(", "))
                    };
                    ui.label(RichText::new(signature).size(11.5).color(pal.text_faint));
                });
                let f = &mut self.project.functions[i];
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut f.description)
                        .id_salt("fdesc")
                        .font(egui::FontId::proportional(11.5))
                        .desired_width(ui.available_width().max(80.0))
                        .hint_text("描述（可选）")
                        .text_color(pal.text_muted)
                        .background_color(pal.input_bg),
                );
                changed |= resp.changed();
                // Live LaTeX preview of the function body.
                let preview = expr::to_latex_opt(&f.expression);
                let preview: Option<String> = preview.map(|body| {
                    let args = if f.args.is_empty() { " ".to_owned() } else { f.args.join(", ") };
                    format!(r"{}({}) = {}", f.name.trim(), args, body)
                });
                if let Some(latex) = preview {
                    crate::math_render::equation_box(
                        ui,
                        &mut self.math_cache,
                        &latex,
                        12.5,
                        pal.text,
                        pal.input_bg,
                        pal.stroke,
                    );
                }
                let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(sep, 0.0, pal.stroke.gamma_multiply(0.55));
                ui.add_space(2.0);
            });
        }
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            if ui.button("＋ 添加函数").clicked() {
                add_clicked = true;
            }
            ui.label(RichText::new(format!("共 {} 个函数", self.project.functions.len())).size(12.0).color(pal.text_muted));
        });
        if add_clicked {
            self.action_add_function();
            return;
        }
        if let Some(i) = delete_idx {
            if i < self.project.functions.len() {
                let name = self.project.functions.remove(i).name;
                self.push_log(LogLevel::Info, format!("已删除函数: {name}"));
                changed = true;
            }
        }
        if changed {
            self.recompute_model(false);
        }
    }

    // -----------------------------------------------------------------------
    // Variables (组件 1 › 定义 › 变量)
    // -----------------------------------------------------------------------

    fn settings_variables(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        hint_card(
            ui,
            pal,
            "变量在全局参数与函数之后求值，可引用参数（如 T_amb）、函数（如 k_T(T)）和前面的变量。求值后的变量与参数一样可用于热源、材料、边界条件和扫描取值。",
        );
        let evals = evaluate_variables(&self.project.variables, &self.params);
        let mut changed = false;
        let mut delete_idx: Option<usize> = None;
        let mut add_clicked = false;
        let n = self.project.variables.len();
        for i in 0..n {
            ui.push_id(("var_row", i), |ui| {
                ui.horizontal(|ui| {
                    let v = &mut self.project.variables[i];
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut v.name)
                            .id_salt("vname")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(84.0)
                            .hint_text("名称")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    ui.label(RichText::new("=").size(13.0).color(pal.text_muted));
                    let w = (ui.available_width() - 22.0).max(90.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut v.expression)
                            .id_salt("vexpr")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(w)
                            .hint_text("例如 T_amb + 50")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    let del = ui.add(egui::Button::new(RichText::new("×").size(14.0).color(pal.text_muted)).frame(false));
                    if del.on_hover_text("删除变量").clicked() {
                        delete_idx = Some(i);
                    }
                });
                ui.horizontal(|ui| {
                    match evals.get(i) {
                        Some(pe) if pe.error.is_none() => {
                            ui.label(RichText::new(format!("= {}", fmt_smart(pe.value.unwrap_or(f64::NAN)))).size(12.0).color(pal.success));
                        }
                        Some(pe) => {
                            ui.label(RichText::new(format!("错误：{}", pe.error.clone().unwrap_or_default())).size(12.0).color(pal.error));
                        }
                        None => {}
                    }
                    let v = &mut self.project.variables[i];
                    let w = (ui.available_width() - 4.0).max(80.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut v.description)
                            .id_salt("vdesc")
                            .font(egui::FontId::proportional(11.5))
                            .desired_width(w)
                            .hint_text("描述（可选）")
                            .text_color(pal.text_muted)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                });
                // Live LaTeX preview of the variable definition.
                if let Some(body) = expr::to_latex_opt(&self.project.variables[i].expression) {
                    let name = self.project.variables[i].name.trim();
                    let preview = format!(r"{} = {}", name, body);
                    crate::math_render::equation_box(
                        ui,
                        &mut self.math_cache,
                        &preview,
                        12.5,
                        pal.text,
                        pal.input_bg,
                        pal.stroke,
                    );
                }
                let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(sep, 0.0, pal.stroke.gamma_multiply(0.55));
                ui.add_space(2.0);
            });
        }
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            if ui.button("＋ 添加变量").clicked() {
                add_clicked = true;
            }
            ui.label(RichText::new(format!("共 {} 个变量", self.project.variables.len())).size(12.0).color(pal.text_muted));
        });
        if add_clicked {
            self.action_add_variable();
            return;
        }
        if let Some(i) = delete_idx {
            if i < self.project.variables.len() {
                let name = self.project.variables.remove(i).name;
                self.push_log(LogLevel::Info, format!("已删除变量: {name}"));
                changed = true;
            }
        }
        if changed {
            self.recompute_model(false);
        }
    }

    // -----------------------------------------------------------------------
    // Equation view (全局定义 › 方程视图)
    // -----------------------------------------------------------------------

    fn settings_equation_view(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        hint_card(
            ui,
            pal,
            "方程视图显示当前求解的偏微分方程、弱形式，以及代入到方程中的材料属性、源项和边界条件表达式（随参数、函数和变量实时更新）。",
        );
        let mono = |ui: &mut egui::Ui, text: &str, color: Color32| {
            ui.add(
                egui::Label::new(
                    RichText::new(text).font(egui::FontId::monospace(12.5)).color(color),
                )
                .wrap(),
            );
        };
        let val = |e: &str, params: &HashMap<String, f64>| -> String {
            match crate::expr::eval(e, params) {
                Ok(v) => format!("{e}  (= {})", fmt_smart(v)),
                Err(err) => format!("{e}  (错误: {err})"),
            }
        };
        let kind = self.project.physics.kind;
        let is_transient = self.project.study.kind == StudyKind::Transient;
        let (title, pde, pde_latex, weak_latex) = match (kind, is_transient) {
            (PhysicsKind::HeatTransfer, false) => (
                "固体传热 (ht · 稳态)",
                "−∇·( k ∇T ) = Q(x, y, z)    in Ω",
                r"-\nabla \cdot (k \nabla T) = Q(x, y, z) \quad (\Omega)",
                r"\int_{\Omega} k \nabla T \cdot \nabla v \,\mathrm{d}\Omega = \int_{\Omega} Q v \,\mathrm{d}\Omega + \int_{\partial\Omega} q_n v \,\mathrm{d}S",
            ),
            (PhysicsKind::HeatTransfer, true) => (
                "固体传热 (ht · 瞬态 BDF1)",
                "ρ Cp ∂T/∂t − ∇·( k ∇T ) = Q(x, y, z)    in Ω",
                r"\rho C_p \frac{\partial T}{\partial t} - \nabla \cdot (k \nabla T) = Q(x, y, z) \quad (\Omega)",
                r"\int_{\Omega} \rho C_p \frac{\partial T}{\partial t} v \,\mathrm{d}\Omega + \int_{\Omega} k \nabla T \cdot \nabla v \,\mathrm{d}\Omega = \int_{\Omega} Q v \,\mathrm{d}\Omega + \int_{\partial\Omega} q_n v \,\mathrm{d}S",
            ),
            (PhysicsKind::Electrostatics, _) => (
                "静电场 (es · 稳态)",
                "−∇·( ε0 εr ∇V ) = ρ(x, y, z)    in Ω",
                r"-\nabla \cdot (\varepsilon_0 \varepsilon_r \nabla V) = \rho(x, y, z) \quad (\Omega)",
                r"\int_{\Omega} \varepsilon_0 \varepsilon_r \nabla V \cdot \nabla v \,\mathrm{d}\Omega = \int_{\Omega} \rho v \,\mathrm{d}\Omega + \int_{\partial\Omega} D_n v \,\mathrm{d}S",
            ),
            (PhysicsKind::ElectricCurrents, _) => (
                "静电流场 (ec · 稳态)",
                "−∇·( σ ∇V ) = Qj(x, y, z)    in Ω",
                r"-\nabla \cdot (\sigma \nabla V) = Q_j(x, y, z) \quad (\Omega)",
                r"\int_{\Omega} \sigma \nabla V \cdot \nabla v \,\mathrm{d}\Omega = \int_{\Omega} Q_j v \,\mathrm{d}\Omega + \int_{\partial\Omega} J_n v \,\mathrm{d}S",
            ),
            (PhysicsKind::JouleHeating, false) => (
                "焦耳热耦合 (jh · 稳态 ec + ht)",
                "−∇·( σ ∇V ) = Qj,  −∇·( k ∇T ) = Q + σ|∇V|²    in Ω",
                r"-\nabla \cdot (\sigma \nabla V) = Q_j,\; -\nabla \cdot (k \nabla T) = Q + \sigma |\nabla V|^2",
                r"\int_{\Omega} k \nabla T \cdot \nabla v \,\mathrm{d}\Omega = \int_{\Omega} (Q + \sigma |\nabla V|^2) v \,\mathrm{d}\Omega + \int_{\partial\Omega} q_n v \,\mathrm{d}S",
            ),
            (PhysicsKind::JouleHeating, true) => (
                "焦耳热耦合 (jh · 瞬态 ec + ht)",
                "−∇·( σ ∇V ) = Qj,  ρ Cp ∂T/∂t − ∇·( k ∇T ) = Q + σ|∇V|²    in Ω",
                r"-\nabla \cdot (\sigma \nabla V) = Q_j,\; \rho C_p \frac{\partial T}{\partial t} - \nabla \cdot (k \nabla T) = Q + \sigma |\nabla V|^2",
                r"\int_{\Omega} \rho C_p \frac{\partial T}{\partial t} v \,\mathrm{d}\Omega + \int_{\Omega} k \nabla T \cdot \nabla v \,\mathrm{d}\Omega = \int_{\Omega} (Q + \sigma |\nabla V|^2) v \,\mathrm{d}\Omega + \int_{\partial\Omega} q_n v \,\mathrm{d}S",
            ),
            (PhysicsKind::SolidMechanics, _) => (
                "固体力学（线弹性）",
                "−∇·σ(u) = f,  σ = D(E, ν) : ε(u)    in Ω",
                r"-\nabla \cdot \boldsymbol{\sigma}(\mathbf{u}) = \mathbf{f},\; \boldsymbol{\sigma} = \mathbf{D}(E,\nu):\boldsymbol{\varepsilon}(\mathbf{u})",
                r"\int_{\Omega} \boldsymbol{\sigma}(\mathbf{u}) : \boldsymbol{\varepsilon}(\mathbf{v}) \,\mathrm{d}\Omega = \int_{\Omega} \mathbf{f} \cdot \mathbf{v} \,\mathrm{d}\Omega + \int_{\partial\Omega} \mathbf{t} \cdot \mathbf{v} \,\mathrm{d}S",
            ),
            (PhysicsKind::ThermalStress, _) => (
                "热应力耦合 (ts · ht + solid)",
                "−∇·(k∇T) = Q,  −∇·σ(u, T) = f,  σ = D : (ε(u) − α(T − T_ref)I)",
                r"-\nabla \cdot (k\nabla T) = Q,\; -\nabla \cdot \boldsymbol{\sigma} = \mathbf{f},\; \boldsymbol{\sigma} = \mathbf{D}:(\boldsymbol{\varepsilon}(\mathbf{u}) - \alpha(T - T_{\mathrm{ref}})\mathbf{I})",
                r"\int_{\Omega} \mathbf{D}\boldsymbol{\varepsilon}(\mathbf{u}) : \boldsymbol{\varepsilon}(\mathbf{v}) \,\mathrm{d}\Omega = \int_{\Omega} \mathbf{D}\boldsymbol{\varepsilon}_{\mathrm{th}} : \boldsymbol{\varepsilon}(\mathbf{v}) \,\mathrm{d}\Omega + \int_{\Omega} \mathbf{f} \cdot \mathbf{v} \,\mathrm{d}\Omega",
            ),
            (PhysicsKind::ElectroThermalStress, _) => (
                "焦耳热应力耦合 (ets · ec + ht + solid)",
                "−∇·(σ∇V) = Qj,  −∇·(k∇T) = Q + σ|∇V|²,  −∇·σ(u, T) = f",
                r"-\nabla \cdot (\sigma \nabla V) = Q_j,\; -\nabla \cdot (k\nabla T) = Q + \sigma|\nabla V|^2,\; -\nabla \cdot \boldsymbol{\sigma}(\mathbf{u}, T) = \mathbf{f}",
                r"\int_{\Omega} \mathbf{D}\boldsymbol{\varepsilon}(\mathbf{u}) : \boldsymbol{\varepsilon}(\mathbf{v}) \,\mathrm{d}\Omega = \int_{\Omega} \mathbf{D}\boldsymbol{\varepsilon}_{\mathrm{th}}(T) : \boldsymbol{\varepsilon}(\mathbf{v}) \,\mathrm{d}\Omega + \int_{\Omega} \mathbf{f} \cdot \mathbf{v} \,\mathrm{d}\Omega",
            ),
            (PhysicsKind::LaminarFlow, _) => (
                "层流 (spf · 不可压缩 Navier-Stokes)",
                "ρ(u·∇)u − ∇·(μ(∇u + ∇uᵀ)) + ∇p = f,   ∇·u = 0    in Ω",
                r"\rho(\mathbf{u}\cdot\nabla)\mathbf{u} - \nabla\cdot(\mu(\nabla\mathbf{u}+\nabla\mathbf{u}^T)) + \nabla p = \mathbf{f},\; \nabla\cdot\mathbf{u} = 0",
                r"\int_{\Omega}\left[\rho(\mathbf{u}\cdot\nabla)\mathbf{u}\cdot\mathbf{v} + 2\mu\,\boldsymbol{\varepsilon}(\mathbf{u}):\boldsymbol{\varepsilon}(\mathbf{v}) - p\nabla\cdot\mathbf{v} + q\nabla\cdot\mathbf{u}\right]\mathrm{d}\Omega = \int_{\Omega}\mathbf{f}\cdot\mathbf{v}\,\mathrm{d}\Omega",
            ),
            (PhysicsKind::ConjugateHeatTransfer, _) => (
                "共轭传热 (cht · 层流 + 对流扩散传热)",
                "ρ(u·∇)u − ∇·(μ(∇u+∇uᵀ)) + ∇p = f,   ρCp u·∇T − ∇·(k∇T) = Q",
                r"\rho(\mathbf{u}\cdot\nabla)\mathbf{u} - \nabla\cdot(2\mu\boldsymbol{\varepsilon}) + \nabla p = \mathbf{f},\; \rho C_p\,\mathbf{u}\cdot\nabla T - \nabla\cdot(k\nabla T) = Q",
                r"\int_{\Omega} \rho C_p (\mathbf{u}\cdot\nabla T) w \,\mathrm{d}\Omega + \int_{\Omega} k\nabla T\cdot\nabla w \,\mathrm{d}\Omega = \int_{\Omega} Q w \,\mathrm{d}\Omega + \int_{\partial\Omega} q_n w \,\mathrm{d}S",
            ),
        };
        ui.label(RichText::new(title).size(13.5).strong().color(pal.accent));
        ui.add_space(4.0);
        // Collapsible "方程" block with the LaTeX-typeset control equation and
        // weak form (COMSOL-style), followed by the plain-text fallback.
        egui::CollapsingHeader::new(RichText::new("方程").size(12.5).strong().color(pal.text))
            .default_open(true)
            .show(ui, |ui| {
                mono(ui, "控制方程", pal.text_muted);
                crate::math_render::equation_box(
                    ui,
                    &mut self.math_cache,
                    pde_latex,
                    14.0,
                    pal.text,
                    pal.input_bg,
                    pal.stroke,
                );
                mono(ui, pde, pal.text_faint);
                ui.add_space(4.0);
                mono(ui, "弱形式", pal.text_muted);
                crate::math_render::equation_box(
                    ui,
                    &mut self.math_cache,
                    weak_latex,
                    14.0,
                    pal.text,
                    pal.input_bg,
                    pal.stroke,
                );
            });
        ui.add_space(8.0);
        mono(ui, "域与材料", pal.text_muted);
        let n = self.project.geometry.len();
        for i in 0..n {
            let g = &self.project.geometry[i];
            let mat = self.project.materials.get(g.material);
            let (mat_txt, prop_txt) = match mat {
                Some(m) => {
                    let prop = match kind {
                        PhysicsKind::HeatTransfer => format!("k = {}", val(&m.k, &self.params)),
                        PhysicsKind::Electrostatics => format!("εr = {}", val(&m.eps_r, &self.params)),
                        PhysicsKind::ElectricCurrents => format!("σ = {}", val(&m.sigma, &self.params)),
                        PhysicsKind::JouleHeating => format!(
                            "σ = {}, k = {}",
                            val(&m.sigma, &self.params),
                            val(&m.k, &self.params)
                        ),
                        PhysicsKind::SolidMechanics => format!(
                            "E = {}, ν = {}",
                            val(&m.youngs_modulus, &self.params),
                            val(&m.poisson_ratio, &self.params)
                        ),
                        PhysicsKind::ThermalStress => format!(
                            "k = {}, E = {}, ν = {}, α = {}",
                            val(&m.k, &self.params),
                            val(&m.youngs_modulus, &self.params),
                            val(&m.poisson_ratio, &self.params),
                            val(&m.thermal_expansion, &self.params)
                        ),
                        PhysicsKind::ElectroThermalStress => format!(
                            "σ = {}, k = {}, E = {}, α = {}",
                            val(&m.sigma, &self.params),
                            val(&m.k, &self.params),
                            val(&m.youngs_modulus, &self.params),
                            val(&m.thermal_expansion, &self.params)
                        ),
                        PhysicsKind::LaminarFlow => format!(
                            "ρ = {}, μ = {}",
                            val(&m.rho, &self.params),
                            val(&m.mu, &self.params)
                        ),
                        PhysicsKind::ConjugateHeatTransfer => format!(
                            "ρ = {}, μ = {}, k = {}, Cp = {}",
                            val(&m.rho, &self.params),
                            val(&m.mu, &self.params),
                            val(&m.k, &self.params),
                            val(&m.cp, &self.params)
                        ),
                    };
                    (m.name.clone(), prop)
                }
                None => ("—".to_owned(), "未指派材料".to_owned()),
            };
            let src = match kind {
                PhysicsKind::HeatTransfer => self
                    .project
                    .physics
                    .heat
                    .domain_sources
                    .iter()
                    .find(|c| c.domain == i)
                    .map(|c| format!("Q = {}", val(&c.expression, &self.params))),
                PhysicsKind::Electrostatics => self
                    .project
                    .physics
                    .electro
                    .domain_sources
                    .iter()
                    .find(|c| c.domain == i)
                    .map(|c| format!("ρ = {}", val(&c.expression, &self.params))),
                PhysicsKind::ElectricCurrents => self
                    .project
                    .physics
                    .current
                    .domain_sources
                    .iter()
                    .find(|c| c.domain == i)
                    .map(|c| format!("Qj = {}", val(&c.expression, &self.params))),
                PhysicsKind::JouleHeating => self
                    .project
                    .physics
                    .heat
                    .domain_sources
                    .iter()
                    .find(|c| c.domain == i)
                    .map(|c| format!("Q = {} (+ σ|∇V|²)", val(&c.expression, &self.params))),
                PhysicsKind::SolidMechanics
                | PhysicsKind::ThermalStress
                | PhysicsKind::ElectroThermalStress => self
                    .project
                    .physics
                    .solid
                    .domain_sources
                    .iter()
                    .find(|c| c.domain == i)
                    .map(|c| format!("f = ({}) N/m³", c.expression)),
                PhysicsKind::LaminarFlow => self
                    .project
                    .physics
                    .fluid
                    .domain_sources
                    .iter()
                    .find(|c| c.domain == i)
                    .map(|c| format!("f = ({}) N/m³", c.expression)),
                PhysicsKind::ConjugateHeatTransfer => self
                    .project
                    .physics
                    .heat
                    .domain_sources
                    .iter()
                    .find(|c| c.domain == i)
                    .map(|c| format!("Q = {}", val(&c.expression, &self.params))),
            }
            .unwrap_or_else(|| "源项 = 0".to_owned());
            mono(
                ui,
                &format!("域 {} · {} · 材料 {}", i, g.name, mat_txt),
                pal.text,
            );
            mono(ui, &format!("    {prop_txt}"), pal.text_muted);
            mono(ui, &format!("    {src}"), pal.text_muted);
        }
        ui.add_space(8.0);
        mono(ui, "边界条件", pal.text_muted);
        match kind {
            PhysicsKind::HeatTransfer => self.render_heat_bc_equations(ui, pal, "    "),
            PhysicsKind::Electrostatics => {
                for b in &self.project.physics.electro.boundaries {
                    let txt = match b.kind {
                        crate::model::ElectroBcKind::Ground => format!("边界 {}: V = 0（接地）", b.boundary),
                        crate::model::ElectroBcKind::Potential => format!("边界 {}: V = {}", b.boundary, val(&b.value, &self.params)),
                        crate::model::ElectroBcKind::SurfaceCharge => format!("边界 {}: D_n = {}", b.boundary, val(&b.value, &self.params)),
                    };
                    mono(ui, &format!("    {txt}"), pal.text);
                }
                if self.project.physics.electro.boundaries.is_empty() {
                    mono(ui, "    （未显式设置，其余边界默认零电荷）", pal.text_muted);
                }
            }
            PhysicsKind::ElectricCurrents => self.render_current_bc_equations(ui, pal, "    "),
            PhysicsKind::JouleHeating => {
                mono(ui, "    [静电流场 ec]", pal.text_muted);
                self.render_current_bc_equations(ui, pal, "      ");
                mono(ui, "    [固体传热 ht]", pal.text_muted);
                self.render_heat_bc_equations(ui, pal, "      ");
            }
            PhysicsKind::SolidMechanics => self.render_solid_bc_equations(ui, pal, "    "),
            PhysicsKind::ThermalStress => {
                mono(ui, "    [固体传热 ht]", pal.text_muted);
                self.render_heat_bc_equations(ui, pal, "      ");
                mono(ui, "    [固体力学 solid]", pal.text_muted);
                self.render_solid_bc_equations(ui, pal, "      ");
            }
            PhysicsKind::ElectroThermalStress => {
                mono(ui, "    [静电流场 ec]", pal.text_muted);
                self.render_current_bc_equations(ui, pal, "      ");
                mono(ui, "    [固体传热 ht]", pal.text_muted);
                self.render_heat_bc_equations(ui, pal, "      ");
                mono(ui, "    [固体力学 solid]", pal.text_muted);
                self.render_solid_bc_equations(ui, pal, "      ");
            }
            PhysicsKind::LaminarFlow => self.render_fluid_bc_equations(ui, pal, "    "),
            PhysicsKind::ConjugateHeatTransfer => {
                mono(ui, "    [层流 spf]", pal.text_muted);
                self.render_fluid_bc_equations(ui, pal, "      ");
                mono(ui, "    [固体传热 ht]", pal.text_muted);
                self.render_heat_bc_equations(ui, pal, "      ");
            }
        }
        ui.add_space(8.0);
        mono(ui, "常数", pal.text_muted);
        match kind {
            PhysicsKind::HeatTransfer => mono(ui, "    k —— 材料导热系数 [W/(m·K)]；Q —— 体热源 [W/m³]", pal.text_muted),
            PhysicsKind::Electrostatics => mono(ui, "    ε0 = 8.8541878e-12 F/m；εr —— 相对介电常数；ρ —— 体电荷密度 [C/m³]", pal.text_muted),
            PhysicsKind::ElectricCurrents => mono(ui, "    σ —— 材料电导率 [S/m]；Qj —— 体电流源 [A/m³]；J_n —— 向内法向电流密度 [A/m²]", pal.text_muted),
            PhysicsKind::JouleHeating => mono(ui, "    σ —— 电导率 [S/m]；k —— 导热系数 [W/(m·K)]；ρ·Cp —— 体积热容 [J/(m³·K)]；焦耳热源 Q_J = σ|∇V|²", pal.text_muted),
            PhysicsKind::SolidMechanics => mono(ui, "    E —— 杨氏模量 [Pa]；ν —— 泊松比 [-]；f —— 体积力 [N/m³]；t —— 表面牵引力 [N/m²]", pal.text_muted),
            PhysicsKind::ThermalStress => mono(ui, "    k —— 导热系数；E, ν —— 弹性参数；α —— 热膨胀系数 [1/K]；T_ref —— 参考温度 [K]", pal.text_muted),
            PhysicsKind::ElectroThermalStress => mono(ui, "    σ —— 电导率；k —— 导热系数；E, ν —— 弹性参数；α —— 热膨胀系数 [1/K]；Q_J = σ|∇V|²", pal.text_muted),
            PhysicsKind::LaminarFlow => mono(ui, "    ρ —— 流体密度 [kg/m³]；μ —— 动力粘度 [Pa·s]；u —— 流速矢量 [m/s]；p —— 压力 [Pa]", pal.text_muted),
            PhysicsKind::ConjugateHeatTransfer => mono(ui, "    ρ, μ —— 流体密度与粘度；k, Cp —— 导热系数与比热容；对流项 ρ·Cp·(u·∇T) 采用 SUPG 稳定化", pal.text_muted),
        }
    }

    fn render_fluid_bc_equations(&self, ui: &mut egui::Ui, pal: &Palette, indent: &str) {
        if self.project.physics.fluid.boundaries.is_empty() {
            Self::eq_mono(ui, &format!("{indent}全部外边界默认无滑移壁面：u = 0"), pal.text_faint);
            return;
        }
        for bc in &self.project.physics.fluid.boundaries {
            let line = match bc.kind {
                FluidBcKind::Wall => format!("{indent}边界 #{}: 无滑移壁面  u = 0", bc.boundary),
                FluidBcKind::Inlet => format!(
                    "{indent}边界 #{}: 速度入口  u = ({}, {}, {}) m/s",
                    bc.boundary, bc.velocity[0], bc.velocity[1], bc.velocity[2]
                ),
                FluidBcKind::Outlet => format!("{indent}边界 #{}: 压力出口  p = {} Pa", bc.boundary, bc.pressure),
                FluidBcKind::Symmetry => format!("{indent}边界 #{}: 对称面  u·n = 0", bc.boundary),
            };
            Self::eq_mono(ui, &line, pal.text);
        }
    }

    fn render_solid_bc_equations(&self, ui: &mut egui::Ui, pal: &Palette, indent: &str) {
        for b in &self.project.physics.solid.boundaries {
            let txt = match b.kind {
                SolidBcKind::FixedConstraint => format!("边界 {}: u = (0, 0, 0)（固定约束）", b.boundary),
                SolidBcKind::PrescribedDisplacement => format!(
                    "边界 {}: {}",
                    b.boundary,
                    format_prescribed_disp_summary(&b.values, &b.mask)
                ),
                SolidBcKind::BoundaryLoad => format!(
                    "边界 {}: t = ({}, {}, {}) N/m²",
                    b.boundary, b.values[0], b.values[1], b.values[2]
                ),
                SolidBcKind::Roller => format!("边界 {}: u·n = 0（辊支承）", b.boundary),
            };
            Self::eq_mono(ui, &format!("{indent}{txt}"), pal.text);
        }
        if self.project.physics.solid.boundaries.is_empty() {
            Self::eq_mono(ui, &format!("{indent}（未显式设置，其余边界默认自由表面）"), pal.text_muted);
        }
    }

    fn eq_mono(ui: &mut egui::Ui, text: &str, color: Color32) {
        ui.add(
            egui::Label::new(
                RichText::new(text).font(egui::FontId::monospace(12.5)).color(color),
            )
            .wrap(),
        );
    }

    fn eq_val(&self, expr: &str) -> String {
        match crate::expr::eval(expr, &self.params) {
            Ok(v) => format!("{expr}  (= {})", fmt_smart(v)),
            Err(err) => format!("{expr}  (错误: {err})"),
        }
    }

    fn render_heat_bc_equations(&self, ui: &mut egui::Ui, pal: &Palette, indent: &str) {
        for b in &self.project.physics.heat.boundaries {
            let txt = match b.kind {
                HeatBcKind::Temperature => format!("边界 {}: T = {}", b.boundary, self.eq_val(&b.value)),
                HeatBcKind::HeatFlux => format!("边界 {}: q_n = {}", b.boundary, self.eq_val(&b.value)),
                HeatBcKind::Convection => format!(
                    "边界 {}: q_n = h (T∞ − T), h = {}, T∞ = {}",
                    b.boundary,
                    self.eq_val(&b.h),
                    self.eq_val(&b.t_inf)
                ),
            };
            Self::eq_mono(ui, &format!("{indent}{txt}"), pal.text);
        }
        if self.project.physics.heat.boundaries.is_empty() {
            Self::eq_mono(ui, &format!("{indent}（未显式设置，其余边界默认绝热）"), pal.text_muted);
        }
    }

    fn render_current_bc_equations(&self, ui: &mut egui::Ui, pal: &Palette, indent: &str) {
        for b in &self.project.physics.current.boundaries {
            let txt = match b.kind {
                CurrentBcKind::Ground => format!("边界 {}: V = 0（接地）", b.boundary),
                CurrentBcKind::Potential => format!("边界 {}: V = {}", b.boundary, self.eq_val(&b.value)),
                CurrentBcKind::NormalCurrentDensity => format!("边界 {}: J_n = {}", b.boundary, self.eq_val(&b.value)),
            };
            Self::eq_mono(ui, &format!("{indent}{txt}"), pal.text);
        }
        if self.project.physics.current.boundaries.is_empty() {
            Self::eq_mono(ui, &format!("{indent}（未显式设置，其余边界默认电绝缘）"), pal.text_muted);
        }
    }

    // -----------------------------------------------------------------------
    // Coordinate systems (全局定义 › 坐标系)
    // -----------------------------------------------------------------------

    fn settings_coord_systems(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        hint_card(
            ui,
            pal,
            "坐标系由原点 (x0, y0, z0) 与绕 Z 轴的旋转角（度）定义，可引用参数、函数与变量。在“定义 › 阵列”中勾选“沿坐标系旋转”后，阵列的 X / Y 间距沿第一个坐标系的轴向排布。",
        );
        let mut delete_idx: Option<usize> = None;
        let mut add_clicked = false;
        let n = self.project.coord_systems.len();
        for i in 0..n {
            ui.push_id(("csys_row", i), |ui| {
                let c = &mut self.project.coord_systems[i];
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut c.name)
                            .id_salt("csname")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(90.0)
                            .hint_text("名称")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    let _ = resp;
                    let del = ui.add(egui::Button::new(RichText::new("×").size(14.0).color(pal.text_muted)).frame(false));
                    if del.on_hover_text("删除坐标系").clicked() {
                        delete_idx = Some(i);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("原点 x0").size(11.5).color(pal.text_muted));
                    ui.add(egui::TextEdit::singleline(&mut c.x0).id_salt("cx0").font(egui::FontId::monospace(12.0)).desired_width(54.0).text_color(pal.text).background_color(pal.input_bg));
                    ui.label(RichText::new("y0").size(11.5).color(pal.text_muted));
                    ui.add(egui::TextEdit::singleline(&mut c.y0).id_salt("cy0").font(egui::FontId::monospace(12.0)).desired_width(54.0).text_color(pal.text).background_color(pal.input_bg));
                    ui.label(RichText::new("z0").size(11.5).color(pal.text_muted));
                    ui.add(egui::TextEdit::singleline(&mut c.z0).id_salt("cz0").font(egui::FontId::monospace(12.0)).desired_width(54.0).text_color(pal.text).background_color(pal.input_bg));
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("绕 Z 旋转 [°]").size(11.5).color(pal.text_muted));
                    ui.add(egui::TextEdit::singleline(&mut c.rot_z_deg).id_salt("crot").font(egui::FontId::monospace(12.0)).desired_width(70.0).text_color(pal.text).background_color(pal.input_bg));
                });
                let params = self.params.clone();
                let vals = ["x0", "y0", "z0"].iter().zip([&c.x0, &c.y0, &c.z0]).map(|(k, e)| {
                    match crate::expr::eval(e, &params) {
                        Ok(v) => format!("{k} = {}", fmt_smart(v)),
                        Err(err) => format!("{k} 错误: {err}"),
                    }
                }).collect::<Vec<_>>();
                let rot_txt = match crate::expr::eval(&c.rot_z_deg, &params) {
                    Ok(v) => format!("旋转 = {}°", fmt_smart(v)),
                    Err(err) => format!("旋转错误: {err}"),
                };
                ui.label(RichText::new(format!("{} · {rot_txt}", vals.join(" · "))).size(11.5).color(pal.text_faint));
                let c = &mut self.project.coord_systems[i];
                ui.add(
                    egui::TextEdit::singleline(&mut c.description)
                        .id_salt("csdesc")
                        .font(egui::FontId::proportional(11.5))
                        .desired_width(ui.available_width().max(80.0))
                        .hint_text("描述（可选）")
                        .text_color(pal.text_muted)
                        .background_color(pal.input_bg),
                );
                let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(sep, 0.0, pal.stroke.gamma_multiply(0.55));
                ui.add_space(2.0);
            });
        }
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            if ui.button("＋ 添加坐标系").clicked() {
                add_clicked = true;
            }
            ui.label(RichText::new(format!("共 {} 个坐标系", self.project.coord_systems.len())).size(12.0).color(pal.text_muted));
        });
        if add_clicked {
            self.action_add_csys();
            return;
        }
        if let Some(i) = delete_idx {
            if i < self.project.coord_systems.len() {
                let name = self.project.coord_systems.remove(i).name;
                self.push_log(LogLevel::Info, format!("已删除坐标系: {name}"));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Materials
    // -----------------------------------------------------------------------

    fn settings_material_library(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        hint_card(ui, pal, "内置材料库提供常见工程材料的基础物性。点击“指派到选中域”会写入项目的材料副本，可在“组件 1 → 材料”中继续编辑为自定义表达式。");
        let lib = builtin_materials();
        let params = self.params.clone();
        let mut assign: Option<usize> = None;
        for (i, m) in lib.iter().enumerate() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    draw_icon(ui.painter(), Pos2::new(ui.cursor().left() + 8.0, ui.cursor().top() + 10.0), 16.0, Icon::Material, pal.highlight);
                    ui.add_space(18.0);
                    ui.label(RichText::new(&m.name).size(14.0).strong().color(pal.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("指派到选中域").clicked() {
                            assign = Some(i);
                        }
                    });
                });
                ui.label(RichText::new(&m.note).size(11.5).color(pal.text_muted));
                ui.add_space(3.0);
                let props = [
                    ("导热系数 k", &m.k, "W/(m·K)"),
                    ("密度 ρ", &m.rho, "kg/m³"),
                    ("比热容 cp", &m.cp, "J/(kg·K)"),
                    ("相对介电常数 εr", &m.eps_r, "-"),
                    ("电导率 σ", &m.sigma, "S/m"),
                ];
                egui::Grid::new(("lib_mat", i)).num_columns(3).spacing(Vec2::new(8.0, 3.0)).show(ui, |ui| {
                    for (label, expr_text, unit) in props {
                        ui.label(RichText::new(label).size(12.0).color(pal.text_muted));
                        ui.label(RichText::new(expr_text).size(12.0).monospace().color(pal.text));
                        let v = eval_spatial(expr_text, &params, None).unwrap_or(f64::NAN);
                        ui.label(RichText::new(format!("= {} {}", fmt_smart(v), unit)).size(11.5).color(pal.text_muted));
                        ui.end_row();
                    }
                });
            });
        }
        if let Some(i) = assign {
            self.action_assign_material(i);
        }
    }

    fn settings_materials(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        hint_card(ui, pal, "物性字段可直接输入公式并引用参数（也可使用 x、y、z）。当前物理场只使用对应物性：固体传热使用导热系数 k，静电场使用相对介电常数 εr。");
        let params = self.params.clone();
        let kind = self.project.physics.kind;
        let mut changed = false;
        let mut delete_mat: Option<usize> = None;
        let mut add_custom = false;
        let n = self.project.materials.len();
        for i in 0..n {
            card(ui, pal, |ui| {
                let mat = &mut self.project.materials[i];
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut mat.name)
                            .id_salt(("mat_name", i))
                            .font(egui::FontId::proportional(13.5))
                            .desired_width(140.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    if n > 1 {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(RichText::new("删除").size(11.5).color(pal.error)).frame(false)).clicked() {
                                delete_mat = Some(i);
                            }
                        });
                    }
                });
                if !mat.note.is_empty() {
                    ui.label(RichText::new(&mat.note).size(11.0).color(pal.text_faint));
                }
                ui.add_space(3.0);
                changed |= expr_field(ui, pal, "导热系数 k", ("mat_k", i), &mut mat.k, &params, Some([0.0, 0.0, 0.0]), "W/(m·K)", 1.0, "");
                changed |= expr_field(ui, pal, "密度 ρ", ("mat_rho", i), &mut mat.rho, &params, Some([0.0, 0.0, 0.0]), "kg/m³", 1.0, "");
                changed |= expr_field(ui, pal, "比热容 cp", ("mat_cp", i), &mut mat.cp, &params, Some([0.0, 0.0, 0.0]), "J/(kg·K)", 1.0, "");
                changed |= expr_field(ui, pal, "相对介电 εr", ("mat_eps", i), &mut mat.eps_r, &params, Some([0.0, 0.0, 0.0]), "-", 1.0, "");
                changed |= expr_field(ui, pal, "电导率 σ", ("mat_sigma", i), &mut mat.sigma, &params, Some([0.0, 0.0, 0.0]), "S/m", 1.0, "");
                changed |= expr_field(ui, pal, "杨氏模量 E", ("mat_e", i), &mut mat.youngs_modulus, &params, Some([0.0, 0.0, 0.0]), "Pa", 1.0, "");
                changed |= expr_field(ui, pal, "泊松比 ν", ("mat_nu", i), &mut mat.poisson_ratio, &params, Some([0.0, 0.0, 0.0]), "-", 1.0, "");
                changed |= expr_field(ui, pal, "热膨胀 α", ("mat_alpha", i), &mut mat.thermal_expansion, &params, Some([0.0, 0.0, 0.0]), "1/K", 1.0, "");
                changed |= expr_field(ui, pal, "动力粘度 μ", ("mat_mu", i), &mut mat.mu, &params, Some([0.0, 0.0, 0.0]), "Pa·s", 1.0, "");
                egui::CollapsingHeader::new(RichText::new("非线性温度相关物性 (Picard 迭代)").size(11.5).color(pal.text_muted))
                    .id_salt(("mat_nl", i))
                    .default_open(
                        !mat.k_temp_coeff.trim().is_empty()
                            || !mat.sigma_temp_coeff.trim().is_empty()
                            || !mat.mu_temp_coeff.trim().is_empty(),
                    )
                    .show(ui, |ui| {
                        changed |= expr_field(ui, pal, "导热温度系数 αk", ("mat_ak", i), &mut mat.k_temp_coeff, &params, None, "1/K", 0.0, "0 (线性)");
                        changed |= expr_field(ui, pal, "电阻温度系数 ασ", ("mat_asig", i), &mut mat.sigma_temp_coeff, &params, None, "1/K", 0.0, "0 (线性)");
                        changed |= expr_field(ui, pal, "粘度温度系数 βμ", ("mat_bmu", i), &mut mat.mu_temp_coeff, &params, None, "1/K", 0.0, "0 (线性)");
                        changed |= expr_field(ui, pal, "参考温度 T_ref", ("mat_tref", i), &mut mat.ref_temp, &params, None, "K", 293.15, "293.15");
                    });
                egui::CollapsingHeader::new(RichText::new("J2 弹塑性屈服模型 (von Mises)").size(11.5).color(pal.text_muted))
                    .id_salt(("mat_plast", i))
                    .default_open(!mat.yield_stress.trim().is_empty())
                    .show(ui, |ui| {
                        changed |= expr_field(ui, pal, "屈服应力 σ_y", ("mat_sy", i), &mut mat.yield_stress, &params, None, "Pa", 0.0, "空 = 线弹性");
                        changed |= expr_field(ui, pal, "强化模量 H", ("mat_h", i), &mut mat.hardening_modulus, &params, None, "Pa", 0.0, "0 (理想弹塑性)");
                    });
                let active_label = match kind {
                    PhysicsKind::HeatTransfer => "当前接口使用：导热系数 k",
                    PhysicsKind::Electrostatics => "当前接口使用：相对介电常数 εr",
                    PhysicsKind::ElectricCurrents => "当前接口使用：电导率 σ",
                    PhysicsKind::JouleHeating => "当前接口使用：电导率 σ 与导热系数 k",
                    PhysicsKind::SolidMechanics => "当前接口使用：杨氏模量 E、泊松比 ν 与密度 ρ",
                    PhysicsKind::ThermalStress => "当前接口使用：k、E、ν 与热膨胀系数 α",
                    PhysicsKind::ElectroThermalStress => "当前接口使用：σ、k、E、ν 与热膨胀系数 α",
                    PhysicsKind::LaminarFlow => "当前接口使用：密度 ρ 与动力粘度 μ",
                    PhysicsKind::ConjugateHeatTransfer => "当前接口使用：ρ、μ、导热系数 k 与比热容 Cp",
                };
                ui.label(RichText::new(active_label).size(11.0).color(pal.accent));
            });
        }
        ui.add_space(2.0);
        if ui.button("＋ 自定义材料").clicked() {
            add_custom = true;
        }
        if let Some(i) = delete_mat {
            if self.project.materials.len() > 1 && i < self.project.materials.len() {
                let name = self.project.materials.remove(i).name;
                for g in &mut self.project.geometry {
                    if g.material == i {
                        g.material = 0;
                    } else if g.material > i {
                        g.material -= 1;
                    }
                }
                self.push_log(LogLevel::Info, format!("已删除材料: {name}"));
                changed = true;
            }
        }
        if add_custom {
            let mut n = self.project.materials.len() + 1;
            let name = loop {
                let c = format!("自定义材料 {n}");
                if !self.project.materials.iter().any(|m| m.name == c) {
                    break c;
                }
                n += 1;
            };
            self.project.materials.push(MaterialDef::new(&name, "1.0", "1000", "1000", "1.0", "1e-12", "用户自定义材料"));
            changed = true;
        }

        ui.add_space(6.0);
        section_title(ui, pal, "域材料指派");
        let domains = self.project.geometry.len();
        let mat_names: Vec<String> = self.project.materials.iter().map(|m| m.name.clone()).collect();
        let mut assignments: Vec<usize> = self.project.geometry.iter().map(|g| g.material.min(mat_names.len().saturating_sub(1))).collect();
        let mut assign_changed = false;
        for d in 0..domains {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("域 {} · {}", d + 1, self.project.geometry[d].name)).size(12.5).color(pal.text));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let before = assignments[d];
                    egui::ComboBox::from_id_salt(("domain_mat", d))
                        .selected_text(mat_names.get(before).cloned().unwrap_or_default())
                        .width(100.0)
                        .show_ui(ui, |ui| {
                            for (mi, name) in mat_names.iter().enumerate() {
                                ui.selectable_value(&mut assignments[d], mi, name);
                            }
                        });
                    if assignments[d] != before {
                        assign_changed = true;
                    }
                });
            });
        }
        if assign_changed {
            for (d, mi) in assignments.into_iter().enumerate() {
                if let Some(g) = self.project.geometry.get_mut(d) {
                    g.material = mi;
                }
            }
            self.recompute_model(false);
            let names: Vec<String> = self.project.geometry.iter().map(|g| {
                mat_names.get(g.material).cloned().unwrap_or_default()
            }).collect();
            self.push_log(LogLevel::Success, format!("域材料指派已更新: {}", names.join(" / ")));
        } else if changed {
            self.recompute_model(false);
        }
    }

    // -----------------------------------------------------------------------
    // Geometry
    // -----------------------------------------------------------------------

    fn settings_identity_pairs(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let is_assembly = self.project.geometry_finalization == crate::model::GeometryFinalization::FormAssembly;
        if !is_assembly {
            hint_card(
                ui,
                pal,
                "当前几何完成方式为“形成联合体”，相邻域已在网格层共形焊接，无需一致对。切换为“形成装配”并重新生成网格后，系统会为接触面自动创建一致对。",
            );
            ui.add_space(4.0);
            if ui.add_enabled(!self.solving, egui::Button::new("切换为“形成装配”并生成网格")).clicked() {
                self.action_set_finalization(crate::model::GeometryFinalization::FormAssembly);
                self.do_generate_mesh();
            }
            return;
        }
        hint_card(
            ui,
            pal,
            "形成装配模式下，接触面两侧保持独立节点。启用一致对后，内部求解器通过对称连续性耦合、Elmer 导出通过 Mortar BC 保持场量跨界面连续；禁用则等效为绝热/绝缘断开。",
        );
        ui.add_space(4.0);
        if self.project.identity_pairs.is_empty() {
            card(ui, pal, |ui| {
                ui.label(
                    RichText::new("尚未检测到装配一致对。请确保至少有两个接触的几何域，并点击下方按钮生成网格以自动检测。")
                        .size(11.5)
                        .color(pal.text_muted),
                );
                ui.add_space(4.0);
                if ui.add_enabled(!self.solving, egui::Button::new("重新生成网格并检测一致对")).clicked() {
                    self.do_generate_mesh();
                }
            });
            return;
        }
        let geom_names: Vec<String> = self.project.geometry.iter().map(|g| g.name.clone()).collect();
        let solving = self.solving;
        let mut toggled: Option<(usize, bool)> = None;
        for (idx, pair) in self.project.identity_pairs.iter_mut().enumerate() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    let mut en = pair.enabled;
                    if ui.add_enabled(!solving, egui::Checkbox::new(&mut en, "")).changed() {
                        pair.enabled = en;
                        toggled = Some((idx, en));
                    }
                    ui.label(RichText::new(&pair.name).strong().size(12.5).color(pal.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let status = if pair.enabled { "已启用 (连续)" } else { "已禁用 (断开)" };
                        let col = if pair.enabled { pal.accent } else { pal.text_muted };
                        ui.label(RichText::new(status).size(11.0).color(col));
                    });
                });
                let na = geom_names
                    .get(pair.domain_a)
                    .cloned()
                    .unwrap_or_else(|| format!("域 {}", pair.domain_a + 1));
                let nb = geom_names
                    .get(pair.domain_b)
                    .cloned()
                    .unwrap_or_else(|| format!("域 {}", pair.domain_b + 1));
                let src_str = pair
                    .source_boundaries
                    .iter()
                    .map(|b| b.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let dst_str = pair
                    .destination_boundaries
                    .iter()
                    .map(|b| b.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                ui.label(
                    RichText::new(format!(
                        "接触域: 域 {} ({na})  ↔  域 {} ({nb})",
                        pair.domain_a + 1,
                        pair.domain_b + 1
                    ))
                    .size(11.5)
                    .color(pal.text_muted),
                );
                ui.label(
                    RichText::new(format!("源边界: [{src_str}]   →   目标边界: [{dst_str}]"))
                        .size(11.5)
                        .color(pal.text_muted),
                );
                if pair.enabled {
                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("热接触导率 hc [W/(m²·K)]:").size(11.0).color(pal.text_muted));
                        if ui
                            .add_enabled(
                                !solving,
                                egui::TextEdit::singleline(&mut pair.thermal_conductance)
                                    .desired_width(90.0)
                                    .hint_text("留空=理想连续"),
                            )
                            .changed()
                        {
                            toggled = Some((idx, true));
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("法向接触刚度 kn [N/m³]:").size(11.0).color(pal.text_muted));
                        if ui
                            .add_enabled(
                                !solving,
                                egui::TextEdit::singleline(&mut pair.contact_stiffness)
                                    .desired_width(90.0)
                                    .hint_text("留空=绑定连续"),
                            )
                            .changed()
                        {
                            toggled = Some((idx, true));
                        }
                    });
                }
            });
        }
        if let Some((idx, en)) = toggled {
            let name = self.project.identity_pairs[idx].name.clone();
            self.project.identity_pairs_initialized = true;
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
            self.push_log(
                LogLevel::Info,
                format!(
                    "{name} 已{}，请重新求解以更新结果。",
                    if en { "启用" } else { "禁用" }
                ),
            );
        }
    }

    fn settings_geometry(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let mut add_box = false;
        let mut add_cyl = false;
        let mut add_sph = false;
        let mut import = false;
        ui.horizontal_wrapped(|ui| {
            if pill_button(ui, pal, "＋ 长方体", false, true).clicked() {
                add_box = true;
            }
            if pill_button(ui, pal, "＋ 圆柱体", false, true).clicked() {
                add_cyl = true;
            }
            if pill_button(ui, pal, "＋ 球体", false, true).clicked() {
                add_sph = true;
            }
            if pill_button(ui, pal, "导入 STL/OBJ", false, true).clicked() {
                import = true;
            }
        });
        if add_box { self.action_add_box(); return; }
        if add_cyl { self.action_add_cylinder(); return; }
        if add_sph { self.action_add_sphere(); return; }
        if import { self.action_import_geometry(); return; }

        if let Some(err) = &self.geometry_error {
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(255, 90, 90, 26))
                .stroke(egui::Stroke::new(1.0, pal.error))
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.label(RichText::new("几何表达式错误").size(12.5).strong().color(pal.error));
                    ui.label(RichText::new(err).size(12.0).color(pal.error));
                });
            ui.add_space(4.0);
        }

        if self.project.geometry.is_empty() {
            hint_card(ui, pal, "当前几何为空。请使用上方按钮添加参数化图元，或导入 STL / OBJ 网格。");
            return;
        }

        let bbox = features_bbox(&self.features);
        let mut select_idx: Option<usize> = None;
        let params = self.params.clone();
        for i in 0..self.project.geometry.len() {
            let feat = &self.project.geometry[i];
            let icon = match feat.kind {
                GeometryKind::Box { .. } => Icon::Cube,
                GeometryKind::Cylinder { .. } => Icon::Cylinder,
                GeometryKind::Sphere { .. } => Icon::Sphere,
                GeometryKind::Cone { .. } => Icon::Cylinder,
                GeometryKind::Torus { .. } => Icon::Sphere,
                GeometryKind::Extrude2D { .. } => Icon::Cube,
                GeometryKind::Mirror { .. } => Icon::Layout,
                GeometryKind::Imported { .. } => Icon::Import,
                GeometryKind::Boolean { .. } => Icon::Layout,
            };
            let mat_name = self.project.materials.get(feat.material).map(|m| m.name.clone()).unwrap_or_default();
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(20.0, 20.0), egui::Sense::hover());
                    draw_icon(ui.painter(), r.center(), 17.0, icon, pal.accent);
                    ui.label(RichText::new(&feat.name).size(13.5).strong().color(pal.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("编辑").clicked() {
                            select_idx = Some(i);
                        }
                    });
                });
                ui.horizontal(|ui| {
                    badge(ui, pal, feat.kind.kind_label(), pal.text_muted);
                    badge(ui, pal, &format!("材料: {mat_name}"), pal.highlight);
                });
                ui.add_space(3.0);
                let mut rows: Vec<(String, String)> = Vec::new();
                match &feat.kind {
                    GeometryKind::Box { width, depth, height } => {
                        rows.push(("尺寸 (X×Y×Z)".into(), format!("{} × {} × {}", show_eval(width, &params), show_eval(depth, &params), show_eval(height, &params))));
                    }
                    GeometryKind::Cylinder { radius, height } => {
                        rows.push(("半径 / 高度".into(), format!("{} / {}", show_eval(radius, &params), show_eval(height, &params))));
                    }
                    GeometryKind::Sphere { radius } => {
                        rows.push(("半径".into(), show_eval(radius, &params)));
                    }
                    GeometryKind::Cone { bottom_radius, top_radius, height } => {
                        rows.push(("底/顶半径 / 高".into(), format!("{} / {} / {}", show_eval(bottom_radius, &params), show_eval(top_radius, &params), show_eval(height, &params))));
                    }
                    GeometryKind::Torus { major_radius, minor_radius } => {
                        rows.push(("主/管半径".into(), format!("{} / {}", show_eval(major_radius, &params), show_eval(minor_radius, &params))));
                    }
                    GeometryKind::Extrude2D { height, .. } => {
                        rows.push(("2D 拉伸高度".into(), show_eval(height, &params)));
                    }
                    GeometryKind::Mirror { axis, offset, source } => {
                        rows.push(("镜像平面".into(), format!("{} @ {}", axis.label(), show_eval(offset, &params))));
                        rows.push(("源对象".into(), source.name.clone()));
                    }
                    GeometryKind::Imported { source, triangles } => {
                        rows.push(("来源".into(), source.clone()));
                        rows.push(("三角形数".into(), format!("{}", triangles.len())));
                    }
                    GeometryKind::Boolean { op, a, b } => {
                        rows.push(("布尔运算".into(), format!("{} ({})", op.label(), op.symbol())));
                        rows.push(("输入对象".into(), format!("{} {} {}", a.name, op.symbol(), b.name)));
                    }
                }
                rows.push(("中心位置".into(), format!("({}, {}, {}) m", show_eval(&feat.position[0], &params), show_eval(&feat.position[1], &params), show_eval(&feat.position[2], &params))));
                egui::Grid::new(("geom_card", i)).num_columns(2).spacing(Vec2::new(8.0, 2.0)).show(ui, |ui| {
                    for (k, v) in rows {
                        ui.label(RichText::new(k).size(11.5).color(pal.text_muted));
                        ui.label(RichText::new(v).size(11.5).color(pal.text));
                        ui.end_row();
                    }
                });
            });
        }
        if let Some(i) = select_idx {
            self.selected_domain = Some(i);
            self.select_node(Selection::GeometryFeature(i), RibbonTab::Geometry);
            return;
        }
        if !bbox.is_empty() {
            let ext = bbox.extents();
            let c = bbox.center();
            ui.add_space(2.0);
            hint_card(
                ui,
                pal,
                &format!(
                    "整体包围盒: {:.1} × {:.1} × {:.1} mm，中心 ({:.1}, {:.1}, {:.1}) mm。边界按 6 个方向分区命名（-X/+X/-Y/+Y/-Z/+Z），用于物理场边界条件与 3D 拾取联动。",
                    ext.x * 1e3, ext.y * 1e3, ext.z * 1e3, c.x * 1e3, c.y * 1e3, c.z * 1e3
                ),
            );
        }
        section_title(ui, pal, "几何完成方式 (Finalize)");
        let mut next_fin = None;
        card(ui, pal, |ui| {
            let cur = self.project.geometry_finalization;
            ui.horizontal(|ui| {
                for mode in [
                    crate::model::GeometryFinalization::FormUnion,
                    crate::model::GeometryFinalization::FormAssembly,
                ] {
                    if ui.selectable_label(cur == mode, mode.label()).clicked() && cur != mode {
                        next_fin = Some(mode);
                    }
                }
            });
            ui.add_space(2.0);
            ui.label(RichText::new(cur.short_desc()).size(11.5).color(pal.text_muted));
            if cur == crate::model::GeometryFinalization::FormAssembly {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("当前已检测 {} 个一致对", self.project.identity_pairs.len()))
                            .size(11.5)
                            .color(pal.accent),
                    );
                    if ui.small_button("查看一致对").clicked() {
                        self.select_node(Selection::IdentityPairs, RibbonTab::Definitions);
                    }
                });
            }
        });
        if let Some(mode) = next_fin {
            self.action_set_finalization(mode);
        }
        self.ui_two_point_measurement_card(ui, pal);
        ui.add_space(4.0);
        if ui.button("生成网格").clicked() {
            self.do_generate_mesh();
            self.selection = Selection::Mesh;
            self.active_ribbon = RibbonTab::Mesh;
        }
    }

    fn settings_geometry_feature(&mut self, ui: &mut egui::Ui, pal: &Palette, idx: usize) {
        if idx >= self.project.geometry.len() {
            hint_card(ui, pal, "该几何图元已不存在。");
            return;
        }
        let params = self.params.clone();
        let mat_names: Vec<String> = self.project.materials.iter().map(|m| m.name.clone()).collect();
        let kind_before = self.project.geometry[idx].kind.kind_label();
        let mut changed = false;
        let mut mat_changed = false;
        let mut delete_clicked = false;
        let mut generate_clicked = false;
        let mut new_mat = self.project.geometry[idx].material;

        // Header name edit
        card(ui, pal, |ui| {
            let feat = &mut self.project.geometry[idx];
            ui.horizontal(|ui| {
                ui.label(RichText::new("名称").size(12.5).color(pal.text_muted));
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut feat.name)
                        .id_salt("geom_feat_name")
                        .font(egui::FontId::proportional(13.5))
                        .desired_width(190.0)
                        .text_color(pal.text)
                        .background_color(pal.input_bg),
                );
                changed |= resp.changed();
            });
            ui.horizontal(|ui| {
                badge(ui, pal, kind_before, pal.accent);
                ui.label(RichText::new(format!("域 {} · 边界 ID {}–{}", idx + 1, idx as u32 * 6 + 1, idx as u32 * 6 + 6)).size(11.5).color(pal.text_muted));
            });
        });

        section_title(ui, pal, "尺寸（可输入公式，引用参数）");
        card(ui, pal, |ui| {
            let feat = &mut self.project.geometry[idx];
            match &mut feat.kind {
                GeometryKind::Box { width, depth, height } => {
                    changed |= expr_field(ui, pal, "长度 X (width)", "g_w", width, &params, None, "m", 1000.0, "mm");
                    changed |= expr_field(ui, pal, "宽度 Y (depth)", "g_d", depth, &params, None, "m", 1000.0, "mm");
                    changed |= expr_field(ui, pal, "高度 Z (height)", "g_h", height, &params, None, "m", 1000.0, "mm");
                }
                GeometryKind::Cylinder { radius, height } => {
                    changed |= expr_field(ui, pal, "半径 radius", "g_r", radius, &params, None, "m", 1000.0, "mm");
                    changed |= expr_field(ui, pal, "高度 height", "g_h", height, &params, None, "m", 1000.0, "mm");
                    ui.label(RichText::new("圆柱轴线沿 Z 方向，几何中心位于“位置”处。").size(11.5).color(pal.text_faint));
                }
                GeometryKind::Sphere { radius } => {
                    changed |= expr_field(ui, pal, "半径 radius", "g_r", radius, &params, None, "m", 1000.0, "mm");
                    ui.label(RichText::new("球体中心位于“位置”处。").size(11.5).color(pal.text_faint));
                }
                kind @ (GeometryKind::Cone { .. }
                | GeometryKind::Torus { .. }
                | GeometryKind::Extrude2D { .. }
                | GeometryKind::Mirror { .. }) => {
                    changed |= Self::ui_advanced_geometry_fields(ui, pal, kind, &params);
                }
                GeometryKind::Imported { source, triangles } => {
                    ui.label(RichText::new(format!("来源文件: {source}")).size(12.0).color(pal.text));
                    ui.label(RichText::new(format!("三角形数量: {}", triangles.len())).size(12.0).color(pal.text_muted));
                    hint_card(ui, pal, "导入网格在预览中按原始三角面片显示；生成体积网格时采用封闭表面体素化 + 四面体剖分。若提示无法生成体素，请确认网格是封闭的并尝试不同预设。");
                }
                GeometryKind::Boolean { op, a, b } => {
                    let prev_op = *op;
                    let auto_name_before = format!("{} {} {}", a.name, prev_op.symbol(), b.name);
                    let mut op_changed = false;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("运算类型").size(12.5).color(pal.text_muted));
                        egui::ComboBox::from_id_salt("geom_bool_op")
                            .selected_text(format!("{} ({})", op.label(), op.symbol()))
                            .width(140.0)
                            .show_ui(ui, |ui| {
                                for cand in [
                                    crate::model::BooleanOp::Union,
                                    crate::model::BooleanOp::Difference,
                                    crate::model::BooleanOp::Intersection,
                                ] {
                                    if ui.selectable_value(op, cand, format!("{} ({})", cand.label(), cand.symbol())).changed() {
                                        op_changed = true;
                                        changed = true;
                                    }
                                }
                            });
                        if ui.button("交换 A / B").on_hover_text("互换布尔运算的两个输入对象").clicked() {
                            std::mem::swap(a, b);
                            op_changed = true;
                            changed = true;
                        }
                    });
                    if op_changed && feat.name == auto_name_before {
                        feat.name = format!("{} {} {}", a.name, op.symbol(), b.name);
                    }
                    ui.label(RichText::new(format!("对象 A: {} ({})", a.name, a.kind.kind_label())).size(12.0).color(pal.text));
                    ui.label(RichText::new(format!("对象 B: {} ({})", b.name, b.kind.kind_label())).size(12.0).color(pal.text));
                    hint_card(ui, pal, "布尔复合体按 CSG 集合运算求值并采用体素四面体剖分；下方“位置”将对整个复合体施加整体平移偏移。");
                }
            }
        });

        section_title(ui, pal, "位置（几何中心）");
        card(ui, pal, |ui| {
            let feat = &mut self.project.geometry[idx];
            changed |= expr_field(ui, pal, "位置 X", "g_px", &mut feat.position[0], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "位置 Y", "g_py", &mut feat.position[1], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "位置 Z", "g_pz", &mut feat.position[2], &params, None, "m", 1000.0, "mm");
        });

        section_title(ui, pal, "材料指派");
        card(ui, pal, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("域材料").size(12.5).color(pal.text_muted));
                egui::ComboBox::from_id_salt("geom_feat_mat")
                    .selected_text(mat_names.get(new_mat).cloned().unwrap_or_default())
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        for (mi, name) in mat_names.iter().enumerate() {
                            ui.selectable_value(&mut new_mat, mi, name);
                        }
                    });
            });
            if let Some(m) = self.project.materials.get(new_mat) {
                let prop = match self.project.physics.kind {
                    PhysicsKind::HeatTransfer => format!("k = {}", m.k),
                    PhysicsKind::Electrostatics => format!("εr = {}", m.eps_r),
                    PhysicsKind::ElectricCurrents => format!("σ = {}", m.sigma),
                    PhysicsKind::JouleHeating => format!("σ = {}, k = {}", m.sigma, m.k),
                    PhysicsKind::SolidMechanics => format!("E = {}, ν = {}", m.youngs_modulus, m.poisson_ratio),
                    PhysicsKind::ThermalStress => format!("k = {}, E = {}, α = {}", m.k, m.youngs_modulus, m.thermal_expansion),
                    PhysicsKind::ElectroThermalStress => format!("σ = {}, k = {}, E = {}, α = {}", m.sigma, m.k, m.youngs_modulus, m.thermal_expansion),
                    PhysicsKind::LaminarFlow => format!("ρ = {}, μ = {}", m.rho, m.mu),
                    PhysicsKind::ConjugateHeatTransfer => format!("ρ = {}, μ = {}, k = {}, Cp = {}", m.rho, m.mu, m.k, m.cp),
                };
                ui.label(RichText::new(format!("当前物理场使用: {prop}")).size(11.5).color(pal.text_muted));
            }
        });

        if new_mat != self.project.geometry[idx].material && new_mat < self.project.materials.len() {
            self.project.geometry[idx].material = new_mat;
            mat_changed = true;
        }

        if let Some(err) = &self.geometry_error {
            ui.label(RichText::new(format!("× {err}")).size(12.0).color(pal.error));
        }

        ui.horizontal(|ui| {
            if ui.button("生成网格").clicked() {
                generate_clicked = true;
            }
            if ui.add(egui::Button::new(RichText::new("删除图元").color(pal.error))).clicked() {
                delete_clicked = true;
            }
        });

        if delete_clicked {
            self.action_delete_feature(idx);
            return;
        }
        if generate_clicked {
            self.do_generate_mesh();
            self.selection = Selection::Mesh;
            self.active_ribbon = RibbonTab::Mesh;
            return;
        }
        if mat_changed {
            let name = mat_names.get(new_mat).cloned().unwrap_or_default();
            self.recompute_model(false);
            self.push_log(LogLevel::Success, format!("域 {} 已改用材料: {name}", idx + 1));
        } else if changed {
            self.recompute_model(true);
        }
    }

    // -----------------------------------------------------------------------
    // Mesh
    // -----------------------------------------------------------------------

    fn settings_mesh(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        section_title(ui, pal, "单元尺寸预设");
        let mut new_preset: Option<MeshPreset> = None;
        ui.horizontal_wrapped(|ui| {
            for preset in MeshPreset::ALL {
                if pill_button(ui, pal, preset.label(), self.project.mesh.preset == preset, true).clicked() {
                    new_preset = Some(preset);
                }
            }
        });
        if let Some(p) = new_preset {
            if p != self.project.mesh.preset {
                self.project.mesh.preset = p;
                if self.mesh.is_some() {
                    self.mesh_stale = true;
                }
                self.invalidate_results();
            }
        }
        hint_card(ui, pal, self.project.mesh.preset.description());

        ui.add_space(4.0);
        section_title(ui, pal, "单元阶次（结构力学）");
        let mut new_order: Option<crate::model::ElementOrder> = None;
        ui.horizontal_wrapped(|ui| {
            for ord in crate::model::ElementOrder::ALL {
                if pill_button(ui, pal, ord.label(), self.project.mesh.element_order == ord, true).clicked() {
                    new_order = Some(ord);
                }
            }
        });
        if let Some(o) = new_order {
            if o != self.project.mesh.element_order {
                self.project.mesh.element_order = o;
                self.solution = None;
                self.invalidate_results();
            }
        }
        hint_card(ui, pal, "二阶 P2（10 节点四面体）可消除薄壁/细长梁弯曲剪切自锁，显著提升固体力学、热应力、特征频率与频域分析精度。");

        if !self.project.geometry.is_empty() {
            ui.add_space(4.0);
            section_title(ui, pal, "局部网格加密（按几何域倍率）");
            let mut dom_changed = false;
            for d in 0..self.project.geometry.len() {
                let gname = self.project.geometry[d].name.clone();
                let mut fac = self.project.mesh.domain_factor(d);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("域 {} · {}", d + 1, gname)).size(11.5).color(pal.text_muted));
                    if ui.add(egui::Slider::new(&mut fac, 0.25..=2.0).fixed_decimals(2).suffix("x")).changed() {
                        self.project.mesh.set_domain_factor(d, fac);
                        dom_changed = true;
                    }
                });
            }
            if dom_changed {
                if self.mesh.is_some() {
                    self.mesh_stale = true;
                }
                self.solution = None;
                self.invalidate_results();
            }
            hint_card(ui, pal, "倍率 < 1.0 表示对该域局部加密（如 0.50x 为双倍细化），修改后请重新点击「生成网格」。");
        }

        ui.add_space(6.0);
        section_title(ui, pal, "外部网格 / CAD 导入 (.msh / .stl)");
        let mut import_clicked = false;
        let mut clear_clicked = false;
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.solving, egui::Button::new("导入外部网格…")).clicked() {
                import_clicked = true;
            }
            if !self.project.mesh.imported_mesh_path.is_empty()
                && ui.add_enabled(!self.solving, egui::Button::new("恢复内置网格")).clicked()
            {
                clear_clicked = true;
            }
        });
        if !self.project.mesh.imported_mesh_path.is_empty() {
            ui.label(
                RichText::new(format!("当前导入: {}", self.project.mesh.imported_mesh_path))
                    .size(11.0)
                    .color(pal.accent),
            );
        }
        let mut ang = self.project.mesh.feature_angle_deg;
        ui.horizontal(|ui| {
            ui.label(RichText::new("自动分组特征角").size(11.5).color(pal.text_muted));
            if ui.add(egui::Slider::new(&mut ang, 5.0..=85.0).fixed_decimals(0).suffix("°")).changed() {
                self.project.mesh.feature_angle_deg = ang;
                if !self.project.mesh.imported_mesh_path.is_empty() {
                    self.mesh_stale = true;
                }
            }
        });
        if import_clicked {
            self.action_import_mesh();
        }
        ui.add_space(6.0);
        section_title(ui, pal, "自适应网格加密 (AMR)");
        card(ui, pal, |ui| {
            let amr_auto_supported = matches!(
                self.project.study.kind,
                StudyKind::Stationary | StudyKind::Parametric
            );
            ui.add_enabled(
                amr_auto_supported,
                egui::Checkbox::new(&mut self.project.mesh.amr_enabled, "求解时自动执行误差驱动 AMR"),
            );
            if !amr_auto_supported {
                ui.label(
                    RichText::new("注：求解时自动 AMR 仅在稳态与参数化扫描研究中生效；其他研究可使用下方手动加密按钮。")
                        .size(11.0)
                        .color(pal.warning),
                );
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("最大加密轮数").size(12.0).color(pal.text_muted));
                ui.add(egui::DragValue::new(&mut self.project.mesh.amr_max_passes).range(1..=3).speed(1));
            });
            let mut frac_pct = (self.project.mesh.amr_refine_fraction * 100.0).clamp(5.0, 60.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("高误差单元比例").size(12.0).color(pal.text_muted));
                if ui.add(egui::Slider::new(&mut frac_pct, 5.0..=60.0).fixed_decimals(0).suffix("%")).changed() {
                    self.project.mesh.amr_refine_fraction = frac_pct / 100.0;
                }
            });
            let has_sol = self.active_case().is_some();
            if ui
                .add_enabled(has_sol && !self.solving, egui::Button::new("按当前结果执行一次 AMR 加密"))
                .on_hover_text("基于 Zienkiewicz-Zhu 梯度恢复误差指示子与三维 Rivara 最长边二分对高误差区域加密")
                .clicked()
            {
                self.action_amr_refine_now();
            }
            ui.label(
                RichText::new("采用 Zienkiewicz-Zhu 梯度恢复误差估计与无悬挂节点三维最长边二分 (LEB)，支持参数化与导入网格。")
                    .size(11.0)
                    .color(pal.text_faint),
            );
        });
        if clear_clicked {
            self.action_clear_imported_mesh();
        }

        let mut gen = false;
        ui.horizontal(|ui| {
            if ui.add(egui::Button::new(RichText::new("生成网格").strong())).clicked() {
                gen = true;
            }
            let mut wire = self.project.mesh.show_wireframe;
            if ui.checkbox(&mut wire, "显示线框").changed() {
                self.project.mesh.show_wireframe = wire;
                self.invalidate_results();
            }
        });
        if gen {
            self.do_generate_mesh();
            return;
        }

        ui.add_space(4.0);
        section_title(ui, pal, "网格统计");
        if let Some(mesh) = &self.mesh {
            let nodes = mesh.nodes.len();
            let tets = mesh.tets.len();
            let faces = mesh.boundary_faces.len();
            let edges = mesh.edges.len();
            let ms = mesh.generation_ms;
            let preset = mesh.preset.label();
            let bbox = mesh.bbox;
            let ext = bbox.extents();
            let stale = self.mesh_stale;
            let stale_preset = self.project.mesh.preset.label();
            card(ui, pal, |ui| {
                egui::Grid::new("mesh_stats_grid").num_columns(2).spacing(Vec2::new(10.0, 3.0)).show(ui, |ui| {
                    let rows = [
                        ("预设".to_owned(), preset.to_owned()),
                        ("节点数".to_owned(), format!("{nodes}")),
                        ("四面体单元".to_owned(), format!("{tets}")),
                        ("边界三角形".to_owned(), format!("{faces}")),
                        ("表面边".to_owned(), format!("{edges}")),
                        ("包围盒".to_owned(), format!("{:.1} × {:.1} × {:.1} mm", ext.x * 1e3, ext.y * 1e3, ext.z * 1e3)),
                        ("生成耗时".to_owned(), format!("{ms:.1} ms")),
                    ];
                    for (k, v) in rows {
                        ui.label(RichText::new(k).size(12.0).color(pal.text_muted));
                        ui.label(RichText::new(v).size(12.0).color(pal.text));
                        ui.end_row();
                    }
                });
                if stale {
                    ui.add_space(4.0);
                    ui.label(RichText::new(format!("网格已过期：当前预设为“{stale_preset}”，请重新生成网格。")).size(12.0).color(pal.warning));
                }
            });
        } else {
            hint_card(ui, pal, "尚未生成网格。点击“生成网格”后，将按当前几何与预设生成 3D 四面体网格，并在图形视口叠加显示线框。");
        }
        ui.add_space(2.0);
        hint_card(ui, pal, "网格类型：长方体采用结构化 Kuhn 四面体剖分；圆柱与球体采用贴体网格；导入 STL/OBJ 采用体素化四面体剖分。求解时会在后台按当前参数重建网格。");
    }

    // -----------------------------------------------------------------------
    // Study
    // -----------------------------------------------------------------------

    fn settings_study(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let ctx = ui.ctx().clone();
        section_title(ui, pal, "研究类型");
        let mut new_kind: Option<StudyKind> = None;
        ui.horizontal_wrapped(|ui| {
            if pill_button(ui, pal, "稳态", self.project.study.kind == StudyKind::Stationary, true).clicked() {
                new_kind = Some(StudyKind::Stationary);
            }
            if pill_button(ui, pal, "参数扫描", self.project.study.kind == StudyKind::Parametric, true).clicked() {
                new_kind = Some(StudyKind::Parametric);
            }
            if pill_button(ui, pal, "瞬态", self.project.study.kind == StudyKind::Transient, true).clicked() {
                new_kind = Some(StudyKind::Transient);
            }
            if pill_button(ui, pal, "特征频率", self.project.study.kind == StudyKind::Eigenfrequency, true).clicked() {
                new_kind = Some(StudyKind::Eigenfrequency);
            }
            if pill_button(ui, pal, "频域扫频", self.project.study.kind == StudyKind::FrequencyDomain, true).clicked() {
                new_kind = Some(StudyKind::FrequencyDomain);
            }
            if pill_button(ui, pal, "线性屈曲", self.project.study.kind == StudyKind::LinearBuckling, true).clicked() {
                new_kind = Some(StudyKind::LinearBuckling);
            }
            if pill_button(ui, pal, "拓扑优化", self.project.study.kind == StudyKind::TopologyOptimization, true).clicked() {
                new_kind = Some(StudyKind::TopologyOptimization);
            }
        });
        if let Some(k) = new_kind {
            if self.project.study.kind != k {
                self.project.study.kind = k;
                self.push_log(LogLevel::Info, format!("研究类型已切换为：{}", k.label()));
            }
        }

        if self.project.study.kind == StudyKind::Parametric {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("扫描参数").size(12.5).color(pal.text_muted));
                    let names: Vec<String> = self.project.parameters.iter().map(|p| p.name.clone()).collect();
                    let current = self.project.study.sweep_parameter.clone();
                    egui::ComboBox::from_id_salt("sweep_param_combo")
                        .selected_text(if current.is_empty() { "选择参数".to_owned() } else { current.clone() })
                        .width(150.0)
                        .show_ui(ui, |ui| {
                            for name in names {
                                ui.selectable_value(&mut self.project.study.sweep_parameter, name.clone(), name);
                            }
                        });
                });
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                    ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "取值列表", egui::FontId::proportional(12.5), pal.text_muted);
                    let width = (ui.available_width() - 4.0).clamp(100.0, 190.0);
                    expr_edit(ui, pal, "sweep_values", &mut self.project.study.sweep_values, width);
                });
                match parse_sweep_values(&self.project.study.sweep_values, &self.params) {
                    Ok(vals) => {
                        let preview: Vec<String> = vals.iter().take(8).map(|v| fmt_smart(*v)).collect();
                        let more = if vals.len() > 8 { " …" } else { "" };
                        ui.label(RichText::new(format!("= {} 个工况: {}{}", vals.len(), preview.join(", "), more)).size(11.5).color(pal.success));
                    }
                    Err(e) => {
                        ui.label(RichText::new(format!("× {e}")).size(11.5).color(pal.error));
                    }
                }
                ui.label(RichText::new("支持逗号/空格分隔的表达式（如 10, 25, 50）或 range(起点, 步长, 终点)。每个工况都会按覆盖后的参数重新生成几何、网格并求解。").size(11.0).color(pal.text_faint));
            });
        } else if self.project.study.kind == StudyKind::Eigenfrequency {
            let params_snap = self.params.clone();
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                    ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "求解模态阶数", egui::FontId::proportional(12.5), pal.text_muted);
                    ui.add(egui::DragValue::new(&mut self.project.study.eigen_modes).range(1..=20).speed(1));
                });
                expr_field(ui, pal, "移频 f₀", "study_eigen_shift", &mut self.project.study.eigen_shift_hz, &params_snap, None, "Hz", 1.0, "");
                ui.label(RichText::new("求解广义特征值问题 K·u = ω²·M·u（f = ω/2π）。f₀ = 0 时求最低阶固有频率；f₀ > 0 时搜索最接近 f₀ 的模态（可用于自由-自由模态）。").size(11.0).color(pal.text_faint));
                if !self.project.physics.kind.is_structural() {
                    ui.label(RichText::new("⚠ 特征频率分析仅适用于结构力学类物理场（固体力学 / 热应力 / 电热力）。").size(11.5).color(pal.error));
                }
            });
        } else if self.project.study.kind == StudyKind::FrequencyDomain {
            let params_snap = self.params.clone();
            card(ui, pal, |ui| {
                expr_field(ui, pal, "起始频率 f₁", "study_f_start", &mut self.project.study.freq_start_hz, &params_snap, None, "Hz", 1.0, "");
                expr_field(ui, pal, "终止频率 f₂", "study_f_end", &mut self.project.study.freq_end_hz, &params_snap, None, "Hz", 1.0, "");
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                    ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "扫频点数", egui::FontId::proportional(12.5), pal.text_muted);
                    ui.add(egui::DragValue::new(&mut self.project.study.freq_steps).range(1..=200).speed(1));
                    ui.checkbox(&mut self.project.study.freq_log_scale, "对数分布");
                });
                expr_field(ui, pal, "质量阻尼 α_d", "study_damp_a", &mut self.project.study.damping_alpha, &params_snap, None, "1/s", 1.0, "");
                expr_field(ui, pal, "刚度阻尼 β_d", "study_damp_b", &mut self.project.study.damping_beta, &params_snap, None, "s", 1.0, "");
                ui.label(RichText::new("求解复谐响应 (K − ω²M + iω(α_d M + β_d K))û = f̂，支持 3D 复相位动画与幅频曲线。").size(11.0).color(pal.text_faint));
                if !self.project.physics.kind.is_structural() {
                    ui.label(RichText::new("⚠ 频域谐响应分析仅适用于结构力学类物理场。").size(11.5).color(pal.error));
                }
            });
        } else if self.project.study.kind == StudyKind::LinearBuckling {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                    ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "屈曲模态阶数", egui::FontId::proportional(12.5), pal.text_muted);
                    ui.add(egui::DragValue::new(&mut self.project.study.buckling_modes).range(1..=16).speed(1));
                });
                ui.label(RichText::new("先求解预应力静力平衡 K₀·u₀ = f，再组装几何刚度矩阵 K_G(σ₀) 求解 (K₀ + λ·K_G)·φ = 0，得到临界屈曲载荷因子 λ_cr 与屈曲振型。").size(11.0).color(pal.text_faint));
                if !self.project.physics.kind.is_structural() {
                    ui.label(RichText::new("⚠ 线性屈曲分析仅适用于结构力学类物理场（固体力学 / 热应力 / 电热力）。").size(11.5).color(pal.error));
                }
            });
        } else if self.project.study.kind == StudyKind::TopologyOptimization {
            self.ui_topology_study_card(ui, pal);
        } else if self.project.study.kind == StudyKind::Transient {
            let params_snap = self.params.clone();
            let is_fluid = self.project.physics.kind.uses_fluid();
            if is_fluid {
                self.project.study.time_stepper = crate::model::TimeStepperKind::Bdf1;
                self.project.study.adaptive_time_step = false;
            }
            card(ui, pal, |ui| {
                ui.add_enabled_ui(!is_fluid, |ui| {
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                        ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "时间积分格式", egui::FontId::proportional(12.5), pal.text_muted);
                        egui::ComboBox::from_id_salt("time_stepper_combo")
                            .selected_text(self.project.study.time_stepper.label())
                            .width(168.0)
                            .show_ui(ui, |ui| {
                                for kind in [
                                    crate::model::TimeStepperKind::Bdf1,
                                    crate::model::TimeStepperKind::Bdf2,
                                    crate::model::TimeStepperKind::CrankNicolson,
                                ] {
                                    ui.selectable_value(&mut self.project.study.time_stepper, kind, kind.label());
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.project.study.adaptive_time_step, "误差控制自适应步长");
                    });
                });
                if is_fluid {
                    ui.label(RichText::new("注：流体瞬态求解目前仅支持固定步长 BDF1。").size(11.0).color(pal.text_faint));
                }
                if self.project.study.adaptive_time_step {
                    expr_field(ui, pal, "步长容差 tol_t", "study_time_tol", &mut self.project.study.time_tol, &params_snap, None, "-", 1e-3, "1e-3");
                }
                expr_field(ui, pal, "时间步长 Δt", "study_dt", &mut self.project.study.time_step, &params_snap, None, "s", 1.0, "");
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                    ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "时间步数 N", egui::FontId::proportional(12.5), pal.text_muted);
                    ui.add(egui::DragValue::new(&mut self.project.study.time_steps).range(1..=500).speed(1));
                });
                expr_field(ui, pal, "初始温度 T₀", "study_t0", &mut self.project.study.initial_temp, &params_snap, None, "K", 1.0, "");
                match expr::eval(&self.project.study.time_step, &params_snap) {
                    Ok(dt) if dt.is_finite() && dt > 0.0 => {
                        let n = self.project.study.time_steps.clamp(1, 500);
                        let t_end = dt * n as f64;
                        let mode_tag = if self.project.study.adaptive_time_step { "自适应" } else { "定步长" };
                        ui.label(
                            RichText::new(format!(
                                "= 0 … {} s（{} · {}）",
                                fmt_smart(t_end),
                                self.project.study.time_stepper.label(),
                                mode_tag
                            ))
                            .size(11.5)
                            .color(pal.success),
                        );
                    }
                    _ => {
                        ui.label(RichText::new("× 时间步长 Δt 必须为正数").size(11.5).color(pal.error));
                    }
                }
                if !self.project.physics.kind.uses_heat() && !self.project.physics.kind.uses_fluid() {
                    ui.label(RichText::new("提示：内置瞬态步进支持固体传热、焦耳热、热应力、电热力、层流与共轭传热接口。").size(11.0).color(pal.warning));
                }
            });
        } else {
            hint_card(ui, pal, "稳态求解：在当前参数下执行一次有限元求解。若修改了参数、材料或边界条件，请重新点击“计算”。");
        }

        section_title(ui, pal, "内置求解器（CG / 稀疏直接 LDLᵀ）");
        card(ui, pal, |ui| {
            self.ui_linear_solver_selector(ui, pal);
            expr_field(ui, pal, "收敛容差", "study_tol", &mut self.project.study.tolerance, &self.params.clone(), None, "", 1.0, "");
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "最大迭代次数", egui::FontId::proportional(12.5), pal.text_muted);
                ui.add(egui::DragValue::new(&mut self.project.study.max_iterations).range(10..=50000).speed(50));
            });
            ui.label(RichText::new("线性求解器：Jacobi 预处理共轭梯度法；相对残差 ‖r‖/‖b‖ 实时推送到进度条与收敛曲线。").size(11.5).color(pal.text_muted));
        });

        ui.add_space(2.0);
        ui.horizontal(|ui| {
            let solve_clicked = ui.add_enabled(!self.solving, egui::Button::new(RichText::new("▶ 计算").strong())).clicked();
            let stop_clicked = ui.add_enabled(self.solving, egui::Button::new("■ 停止")).clicked();
            if solve_clicked {
                self.start_internal_solve(&ctx);
            }
            if stop_clicked {
                self.action_cancel_solve();
            }
        });

        if self.solving {
            ui.add_space(2.0);
            let frac = if self.live_max_iter > 0 { (self.live_iter as f32 / self.live_max_iter as f32).clamp(0.0, 1.0) } else { 0.5 };
            let text = if self.solve_is_external {
                format!("外部求解器运行中 · 迭代 {}", self.live_iter)
            } else {
                format!("工况 {}/{} · 迭代 {}/{} · 相对残差 {:.3e}", self.live_case.0 + 1, self.live_case.1.max(1), self.live_iter, self.live_max_iter, self.live_residual)
            };
            ui.add(egui::ProgressBar::new(frac).text(text));
        }

        // Last result stats
        if let Some(sol) = &self.solution {
            let case = sol.cases.get(sol.active_case.min(sol.cases.len().saturating_sub(1))).cloned();
            if let Some(c) = case {
                ui.add_space(4.0);
                section_title(ui, pal, "最近一次求解");
                card(ui, pal, |ui| {
                    egui::Grid::new("solve_stats_grid").num_columns(2).spacing(Vec2::new(10.0, 3.0)).show(ui, |ui| {
                        let mut rows: Vec<(String, String)> = vec![
                            ("工况".into(), c.case_label.clone()),
                            ("自由度".into(), format!("{}", c.stats.dof)),
                            ("非零元 (CSR)".into(), format!("{}", c.stats.nnz)),
                            ("CG 迭代".into(), format!("{} / {}", c.stats.iterations, c.stats.max_iterations)),
                            ("最终相对残差".into(), format!("{:.3e}", c.stats.final_rel_residual)),
                            ("Dirichlet 节点".into(), format!("{}", c.stats.dirichlet_nodes)),
                            ("耗时".into(), format!("{:.1} ms", c.stats.time_ms)),
                        ];
                        if c.stats.external {
                            rows.push(("来源".into(), "外部 CLI 求解器".into()));
                        }
                        for (k, v) in rows {
                            ui.label(RichText::new(k).size(12.0).color(pal.text_muted));
                            ui.label(RichText::new(v).size(12.0).color(pal.text));
                            ui.end_row();
                        }
                    });
                    let status = if c.stats.external { "外部结果已载入".to_owned() } else if c.stats.converged { "已收敛".to_owned() } else { "达到最大迭代次数（结果可能未完全收敛）".to_owned() };
                    ui.label(RichText::new(status).size(12.0).color(if c.stats.external || c.stats.converged { pal.success } else { pal.warning }));
                });
            }
        }

        // External solver
        ui.add_space(6.0);
        section_title(ui, pal, "外部求解器（CLI 子进程）");
        card(ui, pal, |ui| {
            ui.label(RichText::new("命令（{job} 会替换为 job.json 路径；省略时自动追加）").size(11.5).color(pal.text_muted));
            ui.add(
                egui::TextEdit::singleline(&mut self.project.external.command)
                    .id_salt("external_command")
                    .font(egui::FontId::monospace(12.0))
                    .desired_width(f32::INFINITY)
                    .hint_text("python external/example_solver.py {job}")
                    .text_color(pal.text)
                    .background_color(pal.input_bg),
            );
            ui.horizontal(|ui| {
                if ui.button("浏览可执行文件…").clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_file() {
                        let s = p.to_string_lossy();
                        self.project.external.command = if s.contains(' ') { format!("\"{s}\" {{job}}") } else { format!("{s} {{job}}") };
                    }
                }
                if ui.button("填入示例命令").clicked() {
                    let script = example_solver_path();
                    self.project.external.command = match script {
                        Some(p) => format!("python \"{}\" {{job}}", p.to_string_lossy()),
                        None => "python external/example_solver.py {job}".into(),
                    };
                }
            });
            ui.label(RichText::new("job.json 输出路径").size(11.5).color(pal.text_muted));
            ui.add(
                egui::TextEdit::singleline(&mut self.project.external.job_path)
                    .id_salt("external_job_path")
                    .font(egui::FontId::monospace(12.0))
                    .desired_width(f32::INFINITY)
                    .text_color(pal.text)
                    .background_color(pal.input_bg),
            );
            ui.horizontal_wrapped(|ui| {
                if ui.button("导出 job.json").clicked() {
                    self.action_export_job();
                }
                if ui.add_enabled(!self.solving, egui::Button::new("运行外部求解器")).clicked() {
                    self.start_external_solve(&ctx);
                }
            });
            ui.label(RichText::new("stdout 协议：PROGRESS <iter> <residual> [max_iter] · LOG <msg> · RESULT <file>。结果 JSON 至少包含 values[]（按节点顺序），可附带 field/unit/mesh。详见 external/PROTOCOL.md 与示例脚本。").size(11.0).color(pal.text_faint));
        });
    }
}

impl WorkbenchApp {
    pub(super) fn focus_dock_tab(&mut self, tab: DockTab) {
        let target = self
            .dock
            .iter_all_tabs()
            .find(|(_, t)| **t == tab)
            .map(|(p, _)| p);
        if let Some(p) = target {
            let _ = self.dock.set_active_tab(p);
        }
    }

    fn boundary_sample(&self, bid: u32) -> Option<[f64; 3]> {
        if let Some(p) = &self.preview {
            let mut sum = [0.0f64; 3];
            let mut cnt = 0usize;
            for t in &p.tris {
                if t.boundary_id == bid {
                    for q in t.p {
                        sum[0] += q[0] as f64;
                        sum[1] += q[1] as f64;
                        sum[2] += q[2] as f64;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                return Some([sum[0] / cnt as f64, sum[1] / cnt as f64, sum[2] / cnt as f64]);
            }
        }
        let b = features_bbox(&self.features);
        if b.is_empty() {
            None
        } else {
            let c = b.center();
            Some([c.x, c.y, c.z])
        }
    }

    fn bc_summary(&self, bid: u32) -> (String, bool) {
        match self.project.physics.kind {
            PhysicsKind::HeatTransfer => {
                let list: Vec<&HeatBc> = self.project.physics.heat.boundaries.iter().filter(|b| b.boundary == bid).collect();
                if list.is_empty() {
                    ("默认（绝热）".to_owned(), false)
                } else {
                    let parts: Vec<String> = list
                        .iter()
                        .map(|b| match b.kind {
                            HeatBcKind::Temperature => format!("固定温度 T = {}", b.value),
                            HeatBcKind::HeatFlux => format!("热通量 q = {}", b.value),
                            HeatBcKind::Convection => format!("对流 h = {}, T∞ = {}", b.h, b.t_inf),
                        })
                        .collect();
                    (parts.join(" + "), true)
                }
            }
            PhysicsKind::Electrostatics => {
                let list: Vec<&ElectroBc> = self.project.physics.electro.boundaries.iter().filter(|b| b.boundary == bid).collect();
                if list.is_empty() {
                    ("默认（零电荷）".to_owned(), false)
                } else {
                    let parts: Vec<String> = list
                        .iter()
                        .map(|b| match b.kind {
                            ElectroBcKind::Ground => "接地 V = 0".to_owned(),
                            ElectroBcKind::Potential => format!("固定电势 V = {}", b.value),
                            ElectroBcKind::SurfaceCharge => format!("表面电荷 σ = {}", b.value),
                        })
                        .collect();
                    (parts.join(" + "), true)
                }
            }
            PhysicsKind::ElectricCurrents => {
                let list: Vec<&CurrentBc> = self.project.physics.current.boundaries.iter().filter(|b| b.boundary == bid).collect();
                if list.is_empty() {
                    ("默认（电绝缘）".to_owned(), false)
                } else {
                    let parts: Vec<String> = list
                        .iter()
                        .map(|b| match b.kind {
                            CurrentBcKind::Ground => "接地 V = 0".to_owned(),
                            CurrentBcKind::Potential => format!("固定电势 V = {}", b.value),
                            CurrentBcKind::NormalCurrentDensity => format!("法向电流密度 Jn = {}", b.value),
                        })
                        .collect();
                    (parts.join(" + "), true)
                }
            }
            PhysicsKind::JouleHeating => {
                let mut parts = Vec::new();
                for b in self.project.physics.current.boundaries.iter().filter(|b| b.boundary == bid) {
                    parts.push(match b.kind {
                        CurrentBcKind::Ground => "接地 V=0".to_owned(),
                        CurrentBcKind::Potential => format!("V={}", b.value),
                        CurrentBcKind::NormalCurrentDensity => format!("Jn={}", b.value),
                    });
                }
                for b in self.project.physics.heat.boundaries.iter().filter(|b| b.boundary == bid) {
                    parts.push(match b.kind {
                        HeatBcKind::Temperature => format!("T={}", b.value),
                        HeatBcKind::HeatFlux => format!("q={}", b.value),
                        HeatBcKind::Convection => format!("h={}, T∞={}", b.h, b.t_inf),
                    });
                }
                if parts.is_empty() {
                    ("默认（电绝缘 + 绝热）".to_owned(), false)
                } else {
                    (parts.join(" | "), true)
                }
            }
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => {
                let mut parts = Vec::new();
                let pk = self.project.physics.kind;
                if pk.uses_current() {
                    for b in self.project.physics.current.boundaries.iter().filter(|b| b.boundary == bid) {
                        parts.push(match b.kind {
                            CurrentBcKind::Ground => "V=0".to_owned(),
                            CurrentBcKind::Potential => format!("V={}", b.value),
                            CurrentBcKind::NormalCurrentDensity => format!("Jn={}", b.value),
                        });
                    }
                }
                if pk.uses_heat() {
                    for b in self.project.physics.heat.boundaries.iter().filter(|b| b.boundary == bid) {
                        parts.push(match b.kind {
                            HeatBcKind::Temperature => format!("T={}", b.value),
                            HeatBcKind::HeatFlux => format!("q={}", b.value),
                            HeatBcKind::Convection => format!("h={}, T∞={}", b.h, b.t_inf),
                        });
                    }
                }
                for b in self.project.physics.solid.boundaries.iter().filter(|b| b.boundary == bid) {
                    parts.push(match b.kind {
                        SolidBcKind::FixedConstraint => "固定约束 u=0".to_owned(),
                        SolidBcKind::PrescribedDisplacement => format_prescribed_disp_summary(&b.values, &b.mask),
                        SolidBcKind::BoundaryLoad => format!("t=({},{},{})", b.values[0], b.values[1], b.values[2]),
                        SolidBcKind::Roller => "辊支承 u·n=0".to_owned(),
                    });
                }
                if parts.is_empty() {
                    let def = match pk {
                        PhysicsKind::ThermalStress => "默认（绝热 + 自由表面）",
                        PhysicsKind::ElectroThermalStress => "默认（电绝缘 + 绝热 + 自由表面）",
                        _ => "默认（自由表面）",
                    };
                    (def.to_owned(), false)
                } else {
                    (parts.join(" | "), true)
                }
            }
            PhysicsKind::LaminarFlow | PhysicsKind::ConjugateHeatTransfer => {
                let mut parts = Vec::new();
                for b in self.project.physics.fluid.boundaries.iter().filter(|b| b.boundary == bid) {
                    parts.push(match b.kind {
                        FluidBcKind::Wall => "无滑移壁面 u=0".to_owned(),
                        FluidBcKind::Inlet => format!("入口 u=({},{},{})", b.velocity[0], b.velocity[1], b.velocity[2]),
                        FluidBcKind::Outlet => format!("出口 p={}", b.pressure),
                        FluidBcKind::Symmetry => "对称面 u·n=0".to_owned(),
                    });
                }
                if self.project.physics.kind == PhysicsKind::ConjugateHeatTransfer {
                    for b in self.project.physics.heat.boundaries.iter().filter(|b| b.boundary == bid) {
                        parts.push(match b.kind {
                            HeatBcKind::Temperature => format!("T={}", b.value),
                            HeatBcKind::HeatFlux => format!("q={}", b.value),
                            HeatBcKind::Convection => format!("h={}, T∞={}", b.h, b.t_inf),
                        });
                    }
                }
                if parts.is_empty() {
                    let def = if self.project.physics.kind == PhysicsKind::ConjugateHeatTransfer {
                        "默认（壁面 + 绝热）"
                    } else {
                        "默认（无滑移壁面）"
                    };
                    (def.to_owned(), false)
                } else {
                    (parts.join(" | "), true)
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Physics
    // -----------------------------------------------------------------------

    fn settings_physics(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let kind = self.project.physics.kind;
        let mut switch: Option<PhysicsKind> = None;
        ui.horizontal_wrapped(|ui| {
            if pill_button(ui, pal, "固体传热（稳态）", kind == PhysicsKind::HeatTransfer, true).clicked() {
                switch = Some(PhysicsKind::HeatTransfer);
            }
            if pill_button(ui, pal, "静电场", kind == PhysicsKind::Electrostatics, true).clicked() {
                switch = Some(PhysicsKind::Electrostatics);
            }
            if pill_button(ui, pal, "静电流场", kind == PhysicsKind::ElectricCurrents, true).clicked() {
                switch = Some(PhysicsKind::ElectricCurrents);
            }
            if pill_button(ui, pal, "焦耳热耦合", kind == PhysicsKind::JouleHeating, true).clicked() {
                switch = Some(PhysicsKind::JouleHeating);
            }
            if pill_button(ui, pal, "固体力学", kind == PhysicsKind::SolidMechanics, true).clicked() {
                switch = Some(PhysicsKind::SolidMechanics);
            }
            if pill_button(ui, pal, "热应力耦合", kind == PhysicsKind::ThermalStress, true).clicked() {
                switch = Some(PhysicsKind::ThermalStress);
            }
            if pill_button(ui, pal, "电热力耦合", kind == PhysicsKind::ElectroThermalStress, true).clicked() {
                switch = Some(PhysicsKind::ElectroThermalStress);
            }
            if pill_button(ui, pal, "层流", kind == PhysicsKind::LaminarFlow, true).clicked() {
                switch = Some(PhysicsKind::LaminarFlow);
            }
            if pill_button(ui, pal, "共轭传热", kind == PhysicsKind::ConjugateHeatTransfer, true).clicked() {
                switch = Some(PhysicsKind::ConjugateHeatTransfer);
            }
        });
        if let Some(k) = switch {
            if k != kind {
                self.action_set_physics(k);
                return;
            }
        }
        hint_card(
            ui,
            pal,
            match kind {
                PhysicsKind::HeatTransfer => "控制方程：−∇·(k∇T) = Q（稳态）。边界：固定温度、向内热通量、对流换热；未设置时默认绝热。",
                PhysicsKind::Electrostatics => "控制方程：−∇·(ε0·εr∇V) = ρ。边界：接地、固定电势、表面电荷密度；未设置时默认零电荷（绝缘）。",
                PhysicsKind::ElectricCurrents => "控制方程：−∇·(σ∇V) = Qj（稳态传导电流）。边界：接地、固定电势、向内法向电流密度；未设置时默认电绝缘。",
                PhysicsKind::JouleHeating => "多物理场耦合：先求解静电流场 −∇·(σ∇V) = Qj，自动计算单元焦耳热 Q_J = σ|∇V|²，再耦合求解传热方程 −∇·(k∇T) = Q + Q_J（支持稳态与瞬态）。",
                PhysicsKind::SolidMechanics => "控制方程：−∇·σ(u) = f（3D 线弹性静力学，亦支持特征频率模态分析）。边界：固定约束、指定位移、边界载荷、辊支承；未设置时默认自由表面。",
                PhysicsKind::ThermalStress => "热-力顺序耦合：先求解传热温度场 T，再以热应变 ε_th = α(T − T_ref)I 耦合求解 3D 位移与热应力（支持稳态、参数扫描与瞬态）。",
                PhysicsKind::ElectroThermalStress => "电-热-力三场顺序耦合：先求静电流电势 V 与焦耳热 Q_J = σ|∇V|²，再求温度场 T，最后由热膨胀耦合求解 3D 变形与热应力。",
                PhysicsKind::LaminarFlow => "3D 不可压缩稳态层流（PSPG/SUPG 稳定化有限元）：求解速度场 u 与压力场 p；支持速度入口、压力出口、无滑移壁面与对称面。",
                PhysicsKind::ConjugateHeatTransfer => "流-热顺序耦合：先求层流速度场 u 与压力场 p，再通过 SUPG 稳定化对流扩散方程 ρ·Cp·(u·∇T) − ∇·(k∇T) = Q 求解温度分布。",
            },
        );
        if matches!(kind, PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress) {
            let params_snap = self.params.clone();
            card(ui, pal, |ui| {
                if expr_field(
                    ui,
                    pal,
                    "参考温度 T_ref",
                    "solid_ref_temp",
                    &mut self.project.physics.solid.ref_temperature,
                    &params_snap,
                    None,
                    "K",
                    1.0,
                    "",
                ) {
                    self.solution = None;
                    self.deform_anim_playing = false;
                    self.deform_anim_active = false;
                    self.deform_anim_phase = 0.0;
                    self.deform_anim_case_ptr = 0;
                    self.invalidate_results();
                }
                ui.label(RichText::new("无热应变基准温度 T_ref（热应变 ε_th = α·(T − T_ref)）。").size(11.0).color(pal.text_faint));
            });
        }

        // Domain sources
        let params = self.params.clone();
        let domains = self.project.geometry.len();
        if kind.uses_fluid() && domains > 0 {
            section_title(ui, pal, "流体域选择（空 = 全部域为流体）");
            let mut fd_changed = false;
            card(ui, pal, |ui| {
                for d in 0..domains {
                    let gname = self.project.geometry.get(d).map(|g| g.name.as_str()).unwrap_or("");
                    let mut is_fl = self.project.physics.fluid.fluid_domains.contains(&d);
                    if ui.checkbox(&mut is_fl, format!("域 {} · {}（流体）", d + 1, gname)).changed() {
                        if is_fl {
                            if !self.project.physics.fluid.fluid_domains.contains(&d) {
                                self.project.physics.fluid.fluid_domains.push(d);
                                self.project.physics.fluid.fluid_domains.sort_unstable();
                            }
                        } else {
                            self.project.physics.fluid.fluid_domains.retain(|&x| x != d);
                        }
                        fd_changed = true;
                    }
                }
                let hint = if self.project.physics.fluid.fluid_domains.is_empty() {
                    "当前未勾选特定域：默认全部几何域均作为流体域求解。".to_owned()
                } else {
                    let nf = self.project.physics.fluid.fluid_domains.len();
                    format!("已指定 {nf} 个流体域，其余 {} 个域作为固体域（CHT 仅导热、流固界面无滑移）。", domains.saturating_sub(nf))
                };
                ui.label(RichText::new(hint).size(11.0).color(pal.text_faint));
            });
            if fd_changed {
                self.solution = None;
                self.invalidate_results();
            }
            ui.add_space(4.0);
        }
        section_title(ui, pal, "域条件");
        if domains == 0 {
            hint_card(ui, pal, "几何为空，暂无域条件。");
        } else {
            let mut exprs: Vec<String> = (0..domains).map(|d| self.project.domain_condition_expr(kind, d).to_owned()).collect();
            let mut changed = false;
            for d in 0..domains {
                let name = self.project.geometry.get(d).map(|g| g.name.clone()).unwrap_or_default();
                let sample = self.features.get(d).map(|f| [f.center.x, f.center.y, f.center.z]);
                card(ui, pal, |ui| {
                    ui.label(RichText::new(format!("域 {} · {}", d + 1, name)).size(12.5).strong().color(pal.text));
                    let (label, unit) = match kind {
                        PhysicsKind::HeatTransfer => ("热源 Q", "W/m³"),
                        PhysicsKind::Electrostatics => ("体电荷 ρ", "C/m³"),
                        PhysicsKind::ElectricCurrents => ("体电流源 Qj", "A/m³"),
                        PhysicsKind::JouleHeating => ("附加体热源 Q", "W/m³"),
                        PhysicsKind::SolidMechanics
                        | PhysicsKind::ThermalStress
                        | PhysicsKind::ElectroThermalStress => ("体积力 (fx,fy,fz)", "N/m³"),
                        PhysicsKind::LaminarFlow => ("流体体积力 (fx,fy,fz)", "N/m³"),
                        PhysicsKind::ConjugateHeatTransfer => ("体热源 Q", "W/m³"),
                    };
                    if kind.is_structural() || kind == PhysicsKind::LaminarFlow {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(label).size(12.0).color(pal.text_muted));
                            if ui.text_edit_singleline(&mut exprs[d]).changed() {
                                changed = true;
                            }
                            ui.label(RichText::new(unit).size(11.0).color(pal.text_faint));
                        });
                        ui.label(RichText::new("逗号分隔三分量，例如 0, 0, -7850*9.81（重力）。").size(11.0).color(pal.text_faint));
                    } else {
                        changed |= expr_field(ui, pal, label, ("domain_src", d), &mut exprs[d], &params, sample, unit, 1.0, "");
                        ui.label(RichText::new("可使用 x、y、z 与全局参数，例如 Q0*exp(-(x^2+y^2)/(2*Rq^2))。").size(11.0).color(pal.text_faint));
                    }
                    // Live LaTeX preview of the source expression.
                    if !kind.is_structural() && kind != PhysicsKind::LaminarFlow {
                        if let Some(body) = expr::to_latex_opt(&exprs[d]) {
                            let lhs = match kind {
                                PhysicsKind::HeatTransfer => "Q",
                                PhysicsKind::Electrostatics => r"\rho",
                                PhysicsKind::ElectricCurrents => "Q_j",
                                PhysicsKind::JouleHeating => "Q",
                                PhysicsKind::SolidMechanics
                                | PhysicsKind::ThermalStress
                                | PhysicsKind::ElectroThermalStress
                                | PhysicsKind::LaminarFlow => "f",
                                PhysicsKind::ConjugateHeatTransfer => "Q",
                            };
                            let latex = format!("{lhs} = {body}");
                            crate::math_render::equation_box(
                                ui,
                                &mut self.math_cache,
                                &latex,
                                12.5,
                                pal.text,
                                pal.input_bg,
                                pal.stroke,
                            );
                        }
                    }
                });
            }
            if changed {
                for d in 0..domains {
                    self.project.set_domain_condition(kind, d, exprs[d].clone());
                }
                self.solution = None;
                self.live_convergence.clear();
                self.invalidate_results();
            }
        }

        // Boundaries list
        ui.add_space(6.0);
        section_title(ui, pal, "边界条件选择列表");
        hint_card(ui, pal, "单击 3D 面片或下方列表项均可选择边界，并在视口中高亮联动。");
        let boundaries = if let Some(p) = &self.preview {
            p.boundaries.clone()
        } else {
            let mut list = Vec::new();
            for (d, f) in self.features.iter().enumerate() {
                for bin in 0..6 {
                    list.push(crate::geometry::BoundaryInfo {
                        id: boundary_id(d, bin),
                        domain: d,
                        bin,
                        name: crate::geometry::boundary_name(&f.shape, d, bin),
                        area: 0.0,
                    });
                }
            }
            list
        };
        let mut selected = self.selected_boundary.filter(|id| boundaries.iter().any(|b| b.id == *id));
        let old_selected = self.selected_boundary;
        for b in &boundaries {
            let is_sel = selected == Some(b.id);
            let (summary, has_bc) = self.bc_summary(b.id);
            let width = ui.available_width().max(100.0);
            let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 38.0), egui::Sense::click());
            let painter = ui.painter();
            if is_sel {
                painter.rect_filled(rect, egui::CornerRadius::same(5), pal.accent_dim);
                painter.rect_stroke(rect.shrink(0.5), egui::CornerRadius::same(5), egui::Stroke::new(1.0, pal.accent), egui::StrokeKind::Inside);
            } else if response.hovered() {
                painter.rect_filled(rect, egui::CornerRadius::same(5), pal.hover_bg);
            }
            draw_icon(
                painter,
                Pos2::new(rect.left() + 15.0, rect.center().y),
                15.0,
                Icon::Boundary,
                if is_sel { pal.highlight } else if has_bc { pal.accent } else { pal.text_faint },
            );
            let max_text_w = rect.width() - 32.0 - 68.0;
            let name_galley = painter.layout(b.name.clone(), egui::FontId::proportional(12.5), pal.text, max_text_w);
            painter.galley(Pos2::new(rect.left() + 28.0, rect.top() + 4.0), name_galley, pal.text);
            let sum_color = if has_bc { pal.text_muted } else { pal.text_faint };
            let sum_galley = painter.layout(summary, egui::FontId::proportional(11.0), sum_color, max_text_w);
            painter.galley(Pos2::new(rect.left() + 28.0, rect.top() + 20.5), sum_galley, sum_color);
            painter.text(
                Pos2::new(rect.right() - 6.0, rect.center().y),
                egui::Align2::RIGHT_CENTER,
                format!("{:.2} cm²", b.area * 1e4),
                egui::FontId::proportional(10.8),
                pal.text_faint,
            );
            if response.clicked() {
                selected = Some(b.id);
            }
        }
        if selected != old_selected {
            self.selected_boundary = selected;
            self.selected_domain = selected.map(domain_of_boundary);
            self.invalidate_results();
        }

        // Selected boundary editor
        if let Some(bid) = selected {
            let info = boundaries.iter().find(|b| b.id == bid).cloned();
            if let Some(info) = info {
                ui.add_space(4.0);
                section_title(ui, pal, &format!("边界条件 · {}", info.name));
                let sample = self.boundary_sample(bid);
                match kind {
                    PhysicsKind::HeatTransfer => self.heat_bc_editor(ui, pal, bid, &params, sample),
                    PhysicsKind::Electrostatics => self.electro_bc_editor(ui, pal, bid, &params, sample),
                    PhysicsKind::ElectricCurrents => self.current_bc_editor(ui, pal, bid, &params, sample),
                    PhysicsKind::JouleHeating => {
                        ui.label(RichText::new("电学边界条件 (ec)").size(12.0).strong().color(pal.cat_cyan));
                        self.current_bc_editor(ui, pal, bid, &params, sample);
                        ui.add_space(6.0);
                        ui.label(RichText::new("热学边界条件 (ht)").size(12.0).strong().color(pal.cat_amber));
                        self.heat_bc_editor(ui, pal, bid, &params, sample);
                    }
                    PhysicsKind::SolidMechanics => self.solid_bc_editor(ui, pal, bid, &params, sample),
                    PhysicsKind::ThermalStress => {
                        ui.label(RichText::new("热学边界条件 (ht)").size(12.0).strong().color(pal.cat_amber));
                        self.heat_bc_editor(ui, pal, bid, &params, sample);
                        ui.add_space(6.0);
                        ui.label(RichText::new("结构边界条件 (solid)").size(12.0).strong().color(pal.cat_green));
                        self.solid_bc_editor(ui, pal, bid, &params, sample);
                    }
                    PhysicsKind::ElectroThermalStress => {
                        ui.label(RichText::new("电学边界条件 (ec)").size(12.0).strong().color(pal.cat_cyan));
                        self.current_bc_editor(ui, pal, bid, &params, sample);
                        ui.add_space(6.0);
                        ui.label(RichText::new("热学边界条件 (ht)").size(12.0).strong().color(pal.cat_amber));
                        self.heat_bc_editor(ui, pal, bid, &params, sample);
                        ui.add_space(6.0);
                        ui.label(RichText::new("结构边界条件 (solid)").size(12.0).strong().color(pal.cat_green));
                        self.solid_bc_editor(ui, pal, bid, &params, sample);
                    }
                    PhysicsKind::LaminarFlow => self.fluid_bc_editor(ui, pal, bid, &params, sample),
                    PhysicsKind::ConjugateHeatTransfer => {
                        ui.label(RichText::new("流体边界条件 (spf)").size(12.0).strong().color(pal.cat_cyan));
                        self.fluid_bc_editor(ui, pal, bid, &params, sample);
                        ui.add_space(6.0);
                        ui.label(RichText::new("热学边界条件 (ht)").size(12.0).strong().color(pal.cat_amber));
                        self.heat_bc_editor(ui, pal, bid, &params, sample);
                    }
                }
            }
        } else {
            hint_card(ui, pal, "请在上方列表或 3D 视口中选择一个边界，以添加或编辑边界条件。");
        }
    }

    fn heat_bc_editor(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        bid: u32,
        params: &HashMap<String, f64>,
        sample: Option<[f64; 3]>,
    ) {
        let mut drafts: Vec<HeatBc> = self.project.physics.heat.boundaries.iter().filter(|b| b.boundary == bid).cloned().collect();
        let next_id = self
            .project
            .physics
            .heat
            .boundaries
            .iter()
            .map(|b| b.id)
            .chain(self.project.physics.electro.boundaries.iter().map(|b| b.id))
            .max()
            .unwrap_or(0)
            + 1;
        if drafts.is_empty() {
            hint_card(ui, pal, "该边界当前为默认条件（绝热，q·n = 0）。可在下方添加固定温度、向内热通量或对流换热。");
        }
        let mut changed = false;
        let mut remove_idx: Option<usize> = None;
        let mut add_kind: Option<HeatBcKind> = None;
        for (di, bc) in drafts.iter_mut().enumerate() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("边界条件 {}", di + 1)).size(12.5).strong().color(pal.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("移除").size(11.5).color(pal.error)).frame(false)).clicked() {
                            remove_idx = Some(di);
                        }
                    });
                });
                let resp = egui::ComboBox::from_id_salt(("hbc_kind", bid, di))
                    .selected_text(bc.kind.label())
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        let mut c = false;
                        for k in [HeatBcKind::Temperature, HeatBcKind::HeatFlux, HeatBcKind::Convection] {
                            if ui.selectable_value(&mut bc.kind, k, k.label()).changed() {
                                c = true;
                            }
                        }
                        c
                    });
                if resp.inner.unwrap_or(false) {
                    changed = true;
                }
                ui.add_space(2.0);
                match bc.kind {
                    HeatBcKind::Temperature => {
                        changed |= expr_field(ui, pal, "温度 T [K]", ("hbc_val", bid, di), &mut bc.value, params, sample, "K", 1.0, "");
                        ui.label(RichText::new("Dirichlet 条件：该边界节点温度固定为给定值。").size(11.0).color(pal.text_faint));
                    }
                    HeatBcKind::HeatFlux => {
                        changed |= expr_field(ui, pal, "向内热通量 q", ("hbc_val", bid, di), &mut bc.value, params, sample, "W/m²", 1.0, "");
                        ui.label(RichText::new("正值表示热量流入域内，负值表示流出。").size(11.0).color(pal.text_faint));
                    }
                    HeatBcKind::Convection => {
                        changed |= expr_field(ui, pal, "换热系数 h", ("hbc_h", bid, di), &mut bc.h, params, sample, "W/(m²·K)", 1.0, "");
                        changed |= expr_field(ui, pal, "环境温度 T∞", ("hbc_tinf", bid, di), &mut bc.t_inf, params, sample, "K", 1.0, "");
                        ui.label(RichText::new("Robin 条件：向外热流 q_out = h (T − T∞)。").size(11.0).color(pal.text_faint));
                    }
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button("＋ 固定温度").clicked() {
                add_kind = Some(HeatBcKind::Temperature);
            }
            if ui.button("＋ 热通量").clicked() {
                add_kind = Some(HeatBcKind::HeatFlux);
            }
            if ui.button("＋ 对流换热").clicked() {
                add_kind = Some(HeatBcKind::Convection);
            }
        });
        if let Some(i) = remove_idx {
            if i < drafts.len() {
                drafts.remove(i);
                changed = true;
            }
        }
        if let Some(k) = add_kind {
            let default_t = if params.contains_key("T_base") { "T_base".to_owned() } else { "293.15".to_owned() };
            let default_h = if params.contains_key("h_conv") { "h_conv".to_owned() } else { "25".to_owned() };
            let default_tinf = if params.contains_key("T_amb") { "T_amb".to_owned() } else { "293.15".to_owned() };
            let (value, h, t_inf) = match k {
                HeatBcKind::Temperature => (default_t, default_h.clone(), default_tinf.clone()),
                HeatBcKind::HeatFlux => ("1000".to_owned(), default_h.clone(), default_tinf.clone()),
                HeatBcKind::Convection => ("0".to_owned(), default_h, default_tinf),
            };
            drafts.push(HeatBc { id: next_id, boundary: bid, kind: k, value, h, t_inf, selection: None });
            changed = true;
        }
        if changed {
            self.project.physics.heat.boundaries.retain(|b| b.boundary != bid);
            self.project.physics.heat.boundaries.extend(drafts);
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    fn electro_bc_editor(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        bid: u32,
        params: &HashMap<String, f64>,
        sample: Option<[f64; 3]>,
    ) {
        let mut drafts: Vec<ElectroBc> = self.project.physics.electro.boundaries.iter().filter(|b| b.boundary == bid).cloned().collect();
        let next_id = self
            .project
            .physics
            .heat
            .boundaries
            .iter()
            .map(|b| b.id)
            .chain(self.project.physics.electro.boundaries.iter().map(|b| b.id))
            .max()
            .unwrap_or(0)
            + 1;
        if drafts.is_empty() {
            hint_card(ui, pal, "该边界当前为默认条件（零电荷，ε∂V/∂n = 0，绝缘）。可添加接地、固定电势或表面电荷密度。");
        }
        let mut changed = false;
        let mut remove_idx: Option<usize> = None;
        let mut add_kind: Option<ElectroBcKind> = None;
        for (di, bc) in drafts.iter_mut().enumerate() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("边界条件 {}", di + 1)).size(12.5).strong().color(pal.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("移除").size(11.5).color(pal.error)).frame(false)).clicked() {
                            remove_idx = Some(di);
                        }
                    });
                });
                let resp = egui::ComboBox::from_id_salt(("ebc_kind", bid, di))
                    .selected_text(bc.kind.label())
                    .width(170.0)
                    .show_ui(ui, |ui| {
                        let mut c = false;
                        for k in [ElectroBcKind::Ground, ElectroBcKind::Potential, ElectroBcKind::SurfaceCharge] {
                            if ui.selectable_value(&mut bc.kind, k, k.label()).changed() {
                                c = true;
                            }
                        }
                        c
                    });
                if resp.inner.unwrap_or(false) {
                    changed = true;
                }
                ui.add_space(2.0);
                match bc.kind {
                    ElectroBcKind::Ground => {
                        ui.label(RichText::new("Dirichlet 条件：V = 0 V。").size(11.5).color(pal.text_muted));
                    }
                    ElectroBcKind::Potential => {
                        changed |= expr_field(ui, pal, "电势 V [V]", ("ebc_val", bid, di), &mut bc.value, params, sample, "V", 1.0, "");
                        ui.label(RichText::new("Dirichlet 条件：该边界节点电势固定为给定值。").size(11.0).color(pal.text_faint));
                    }
                    ElectroBcKind::SurfaceCharge => {
                        changed |= expr_field(ui, pal, "表面电荷 σ", ("ebc_val", bid, di), &mut bc.value, params, sample, "C/m²", 1.0, "");
                        ui.label(RichText::new("Neumann 条件：D·n = σ（ε∂V/∂n = −σ）。").size(11.0).color(pal.text_faint));
                    }
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button("＋ 接地").clicked() {
                add_kind = Some(ElectroBcKind::Ground);
            }
            if ui.button("＋ 固定电势").clicked() {
                add_kind = Some(ElectroBcKind::Potential);
            }
            if ui.button("＋ 表面电荷").clicked() {
                add_kind = Some(ElectroBcKind::SurfaceCharge);
            }
        });
        if let Some(i) = remove_idx {
            if i < drafts.len() {
                drafts.remove(i);
                changed = true;
            }
        }
        if let Some(k) = add_kind {
            let value = match k {
                ElectroBcKind::Ground => "0".to_owned(),
                ElectroBcKind::Potential => if params.contains_key("V0") { "V0".to_owned() } else { "10".to_owned() },
                ElectroBcKind::SurfaceCharge => "1e-6".to_owned(),
            };
            drafts.push(ElectroBc { id: next_id, boundary: bid, kind: k, value, selection: None });
            changed = true;
        }
        if changed {
            self.project.physics.electro.boundaries.retain(|b| b.boundary != bid);
            self.project.physics.electro.boundaries.extend(drafts);
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    fn current_bc_editor(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        bid: u32,
        params: &HashMap<String, f64>,
        sample: Option<[f64; 3]>,
    ) {
        let mut drafts: Vec<CurrentBc> = self.project.physics.current.boundaries.iter().filter(|b| b.boundary == bid).cloned().collect();
        let next_id = self.project.next_bc_id();
        if drafts.is_empty() {
            hint_card(ui, pal, "该边界当前为默认条件（电绝缘，J·n = 0）。可添加接地、固定电势或法向电流密度。");
        }
        let mut changed = false;
        let mut remove_idx: Option<usize> = None;
        let mut add_kind: Option<CurrentBcKind> = None;
        for (di, bc) in drafts.iter_mut().enumerate() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("边界条件 {}", di + 1)).size(12.5).strong().color(pal.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("移除").size(11.5).color(pal.error)).frame(false)).clicked() {
                            remove_idx = Some(di);
                        }
                    });
                });
                let resp = egui::ComboBox::from_id_salt(("cbc_kind", bid, di))
                    .selected_text(bc.kind.label())
                    .width(170.0)
                    .show_ui(ui, |ui| {
                        let mut c = false;
                        for k in [CurrentBcKind::Ground, CurrentBcKind::Potential, CurrentBcKind::NormalCurrentDensity] {
                            if ui.selectable_value(&mut bc.kind, k, k.label()).changed() {
                                c = true;
                            }
                        }
                        c
                    });
                if resp.inner.unwrap_or(false) {
                    changed = true;
                }
                ui.add_space(2.0);
                match bc.kind {
                    CurrentBcKind::Ground => {
                        ui.label(RichText::new("Dirichlet 条件：V = 0 V。").size(11.5).color(pal.text_muted));
                    }
                    CurrentBcKind::Potential => {
                        changed |= expr_field(ui, pal, "电势 V [V]", ("cbc_val", bid, di), &mut bc.value, params, sample, "V", 1.0, "");
                        ui.label(RichText::new("Dirichlet 条件：该边界节点电势固定为给定值。").size(11.0).color(pal.text_faint));
                    }
                    CurrentBcKind::NormalCurrentDensity => {
                        changed |= expr_field(ui, pal, "法向电流密度 Jn", ("cbc_val", bid, di), &mut bc.value, params, sample, "A/m²", 1.0, "");
                        ui.label(RichText::new("Neumann 条件：正值表示电流向内流入域内（−σ∇V·n_in = Jn）。").size(11.0).color(pal.text_faint));
                    }
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button("＋ 接地").clicked() {
                add_kind = Some(CurrentBcKind::Ground);
            }
            if ui.button("＋ 固定电势").clicked() {
                add_kind = Some(CurrentBcKind::Potential);
            }
            if ui.button("＋ 法向电流密度").clicked() {
                add_kind = Some(CurrentBcKind::NormalCurrentDensity);
            }
        });
        if let Some(i) = remove_idx {
            if i < drafts.len() {
                drafts.remove(i);
                changed = true;
            }
        }
        if let Some(k) = add_kind {
            let value = match k {
                CurrentBcKind::Ground => "0".to_owned(),
                CurrentBcKind::Potential => if params.contains_key("V0") { "V0".to_owned() } else { "10".to_owned() },
                CurrentBcKind::NormalCurrentDensity => "1e4".to_owned(),
            };
            drafts.push(CurrentBc { id: next_id, boundary: bid, kind: k, value, selection: None });
            changed = true;
        }
        if changed {
            self.project.physics.current.boundaries.retain(|b| b.boundary != bid);
            self.project.physics.current.boundaries.extend(drafts);
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    // -----------------------------------------------------------------------
    // Results
    // -----------------------------------------------------------------------


    fn fluid_bc_editor(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        bid: u32,
        params: &HashMap<String, f64>,
        sample: Option<[f64; 3]>,
    ) {
        let mut drafts: Vec<FluidBc> = self
            .project
            .physics
            .fluid
            .boundaries
            .iter()
            .filter(|b| b.boundary == bid)
            .cloned()
            .collect();
        let next_id = self.project.next_bc_id();
        if drafts.is_empty() {
            hint_card(ui, pal, "该边界当前默认无滑移壁面（u = 0）。可显式添加速度入口、压力出口、壁面或对称面。");
        }
        let mut changed = false;
        let mut remove_idx: Option<usize> = None;
        let mut add_kind: Option<FluidBcKind> = None;
        for (di, bc) in drafts.iter_mut().enumerate() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("流体边界 {}", di + 1)).size(12.5).strong().color(pal.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("移除").size(11.5).color(pal.error)).frame(false)).clicked() {
                            remove_idx = Some(di);
                        }
                    });
                });
                let resp = egui::ComboBox::from_id_salt(("fbc_kind", bid, di))
                    .selected_text(bc.kind.label())
                    .width(175.0)
                    .show_ui(ui, |ui| {
                        let mut c = false;
                        for k in [
                            FluidBcKind::Inlet,
                            FluidBcKind::Outlet,
                            FluidBcKind::Wall,
                            FluidBcKind::Symmetry,
                        ] {
                            if ui.selectable_value(&mut bc.kind, k, k.label()).changed() {
                                c = true;
                            }
                        }
                        c
                    });
                if resp.inner.unwrap_or(false) {
                    changed = true;
                }
                ui.add_space(2.0);
                match bc.kind {
                    FluidBcKind::Wall => {
                        ui.label(RichText::new("无滑移壁面：u_x = u_y = u_z = 0。").size(11.5).color(pal.text_muted));
                    }
                    FluidBcKind::Symmetry => {
                        ui.label(RichText::new("对称面：法向速度 u·n = 0，切向零剪应力。").size(11.5).color(pal.text_muted));
                    }
                    FluidBcKind::Inlet => {
                        for (lbl, ax) in [("u_x", 0usize), ("u_y", 1), ("u_z", 2)] {
                            changed |= expr_field(ui, pal, lbl, ("fbc_vel", bid, di, ax), &mut bc.velocity[ax], params, sample, "m/s", 1.0, "");
                        }
                    }
                    FluidBcKind::Outlet => {
                        changed |= expr_field(ui, pal, "出口压力 p", ("fbc_pres", bid, di), &mut bc.pressure, params, sample, "Pa", 1.0, "");
                    }
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button("＋ 速度入口").clicked() {
                add_kind = Some(FluidBcKind::Inlet);
            }
            if ui.button("＋ 压力出口").clicked() {
                add_kind = Some(FluidBcKind::Outlet);
            }
            if ui.button("＋ 无滑移壁面").clicked() {
                add_kind = Some(FluidBcKind::Wall);
            }
            if ui.button("＋ 对称面").clicked() {
                add_kind = Some(FluidBcKind::Symmetry);
            }
        });
        if let Some(rm) = remove_idx {
            drafts.remove(rm);
            changed = true;
        }
        if let Some(k) = add_kind {
            drafts.push(FluidBc {
                id: next_id,
                boundary: bid,
                selection: None,
                kind: k,
                velocity: ["0.01".to_owned(), "0".to_owned(), "0".to_owned()],
                pressure: "0".to_owned(),
            });
            changed = true;
        }
        if changed {
            self.project.physics.fluid.boundaries.retain(|b| b.boundary != bid);
            self.project.physics.fluid.boundaries.extend(drafts);
            self.solution = None;
            self.invalidate_results();
        }
    }

    fn solid_bc_editor(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        bid: u32,
        params: &HashMap<String, f64>,
        sample: Option<[f64; 3]>,
    ) {
        let mut drafts: Vec<SolidBc> = self
            .project
            .physics
            .solid
            .boundaries
            .iter()
            .filter(|b| b.boundary == bid)
            .cloned()
            .collect();
        let next_id = self.project.next_bc_id();
        if drafts.is_empty() {
            hint_card(ui, pal, "该边界当前为自由表面（t = 0）。可添加固定约束、指定位移、边界载荷或辊支承。");
        }
        let mut changed = false;
        let mut remove_idx: Option<usize> = None;
        let mut add_kind: Option<SolidBcKind> = None;
        for (di, bc) in drafts.iter_mut().enumerate() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("力学边界 {}", di + 1)).size(12.5).strong().color(pal.text));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("移除").size(11.5).color(pal.error)).frame(false)).clicked() {
                            remove_idx = Some(di);
                        }
                    });
                });
                let resp = egui::ComboBox::from_id_salt(("sbc_kind", bid, di))
                    .selected_text(bc.kind.label())
                    .width(175.0)
                    .show_ui(ui, |ui| {
                        let mut c = false;
                        for k in [
                            SolidBcKind::FixedConstraint,
                            SolidBcKind::PrescribedDisplacement,
                            SolidBcKind::BoundaryLoad,
                            SolidBcKind::Roller,
                        ] {
                            if ui.selectable_value(&mut bc.kind, k, k.label()).changed() {
                                c = true;
                            }
                        }
                        c
                    });
                if resp.inner.unwrap_or(false) {
                    changed = true;
                }
                ui.add_space(2.0);
                match bc.kind {
                    SolidBcKind::FixedConstraint => {
                        ui.label(RichText::new("固定所有位移分量：u_x = u_y = u_z = 0。").size(11.5).color(pal.text_muted));
                    }
                    SolidBcKind::Roller => {
                        ui.label(RichText::new("法向位移为零（u·n = 0），切向允许自由滑动。").size(11.5).color(pal.text_muted));
                    }
                    SolidBcKind::PrescribedDisplacement => {
                        let axes = [("u_x", 0usize), ("u_y", 1), ("u_z", 2)];
                        for (lbl, ax) in axes {
                            ui.horizontal(|ui| {
                                changed |= ui.checkbox(&mut bc.mask[ax], "").changed();
                                ui.add_enabled_ui(bc.mask[ax], |ui| {
                                    changed |= expr_field(ui, pal, lbl, ("sbc_disp", bid, di, ax), &mut bc.values[ax], params, sample, "m", 1.0, "");
                                });
                            });
                        }
                    }
                    SolidBcKind::BoundaryLoad => {
                        let axes = [("载荷 t_x", 0usize), ("载荷 t_y", 1), ("载荷 t_z", 2)];
                        for (lbl, ax) in axes {
                            changed |= expr_field(ui, pal, lbl, ("sbc_load", bid, di, ax), &mut bc.values[ax], params, sample, "N/m²", 1.0, "");
                        }
                    }
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button("＋ 固定约束").clicked() {
                add_kind = Some(SolidBcKind::FixedConstraint);
            }
            if ui.button("＋ 边界载荷").clicked() {
                add_kind = Some(SolidBcKind::BoundaryLoad);
            }
            if ui.button("＋ 指定位移").clicked() {
                add_kind = Some(SolidBcKind::PrescribedDisplacement);
            }
            if ui.button("＋ 辊支承").clicked() {
                add_kind = Some(SolidBcKind::Roller);
            }
        });
        if let Some(ri) = remove_idx {
            if ri < drafts.len() {
                drafts.remove(ri);
                changed = true;
            }
        }
        if let Some(kind) = add_kind {
            let default_vals = match kind {
                SolidBcKind::BoundaryLoad => ["0".into(), "0".into(), "-1e6".into()],
                _ => ["0".into(), "0".into(), "0".into()],
            };
            drafts.push(SolidBc {
                id: next_id,
                boundary: bid,
                kind,
                values: default_vals,
                mask: [true, true, true],
                selection: None,
            });
            changed = true;
        }
        if changed {
            self.project.physics.solid.boundaries.retain(|b| b.boundary != bid);
            self.project.physics.solid.boundaries.extend(drafts);
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    fn settings_results(&mut self, ui: &mut egui::Ui, pal: &Palette, view: ResultView) {
        let mut switch_view: Option<ResultView> = None;
        ui.horizontal_wrapped(|ui| {
            for (v, label) in [
                (ResultView::Surface, "表面云图"),
                (ResultView::Slice, "剖切面"),
                (ResultView::Probes, "点探针"),
                (ResultView::CutLine, "剖线图"),
                (ResultView::DerivedValues, "衍生值"),
            ] {
                if pill_button(ui, pal, label, view == v, true).clicked() {
                    switch_view = Some(v);
                }
            }
        });
        if let Some(v) = switch_view {
            self.select_node(Selection::Results(v), RibbonTab::Results);
            return;
        }
        if self.active_case().is_none() {
            hint_card(ui, pal, "尚无计算结果：请先点击“计算”运行内置有限元求解器，或在“研究”中配置外部求解器。");
        }
        // Sweep case selector
        let mut new_case: Option<usize> = None;
        if let Some(sol) = &self.solution {
            if sol.cases.len() > 1 {
                let labels: Vec<String> = sol.cases.iter().map(|c| c.case_label.clone()).collect();
                let cur = sol.active_case.min(labels.len() - 1);
                let is_trans = sol.is_transient;
                ui.horizontal(|ui| {
                    ui.label(RichText::new(if is_trans { "时间步" } else { "工况" }).size(12.5).color(pal.text_muted));
                    egui::ComboBox::from_id_salt("result_case_combo")
                        .selected_text(labels.get(cur).cloned().unwrap_or_default())
                        .width(145.0)
                        .show_ui(ui, |ui| {
                            for (i, label) in labels.iter().enumerate() {
                                if ui.selectable_label(i == cur, label).clicked() {
                                    new_case = Some(i);
                                }
                            }
                        });
                    let play_label = if self.transient_playing { "⏸ 暂停" } else { "▶ 播放" };
                    if ui.button(play_label).clicked() {
                        self.transient_playing = !self.transient_playing;
                        self.transient_last_tick = Instant::now();
                    }
                });
            }
        }
        if let Some(i) = new_case {
            if let Some(sol) = &mut self.solution {
                sol.active_case = i;
            }
            self.project.results.set_legacy_case(i);
            self.invalidate_results();
        }

        match view {
            ResultView::Surface => {
                self.results_display_section(ui, pal);
                self.results_clip_section(ui, pal);
                self.results_probes_section(ui, pal);
                self.results_cut_section(ui, pal);
                self.results_export_section(ui, pal);
            }
            ResultView::Slice => {
                self.results_clip_section(ui, pal);
                self.results_display_section(ui, pal);
                self.results_probes_section(ui, pal);
                self.results_cut_section(ui, pal);
                self.results_export_section(ui, pal);
            }
            ResultView::Probes => {
                self.results_probes_section(ui, pal);
                self.results_display_section(ui, pal);
                self.results_clip_section(ui, pal);
                self.results_cut_section(ui, pal);
                self.results_export_section(ui, pal);
            }
            ResultView::CutLine => {
                self.results_cut_section(ui, pal);
                self.results_display_section(ui, pal);
                self.results_clip_section(ui, pal);
                self.results_probes_section(ui, pal);
                self.results_export_section(ui, pal);
            }
            ResultView::DerivedValues => {
                self.results_derived_values_section(ui, pal);
            }
            ResultView::Dataset(idx) => {
                self.results_dataset_section(ui, pal, idx);
            }
            ResultView::PlotGroup(idx) => {
                self.results_plot_group_section(ui, pal, idx);
            }
        }
    }

    fn results_dataset_section(&mut self, ui: &mut egui::Ui, pal: &Palette, idx: usize) {
        ui.add_space(4.0);
        section_title(ui, pal, "数据集管理 (Datasets)");
        let mut add_kind: Option<(&'static str, &'static str, DatasetKind)> = None;
        ui.horizontal_wrapped(|ui| {
            if ui.button("+ 截平面").clicked() {
                add_kind = Some((
                    "cpl",
                    "三维截平面",
                    DatasetKind::CutPlane {
                        source: "dset1".into(),
                        axis: ClipAxis::Z,
                        offset: 0.0,
                    },
                ));
            }
            if ui.button("+ 截线").clicked() {
                add_kind = Some((
                    "cln",
                    "三维截线",
                    DatasetKind::CutLine3D {
                        source: "dset1".into(),
                        cut_line: CutLineDef {
                            start: ["0".into(), "W/2".into(), "H/2".into()],
                            end: ["L".into(), "W/2".into(), "H/2".into()],
                            samples: 60,
                        },
                    },
                ));
            }
            if ui.button("+ 截点").clicked() {
                add_kind = Some((
                    "cpt",
                    "三维截点",
                    DatasetKind::CutPoint3D {
                        source: "dset1".into(),
                        probes: self.project.results.probes.clone(),
                    },
                ));
            }
            if ui.button("+ 解").clicked() {
                add_kind = Some((
                    "dset",
                    "求解数据集",
                    DatasetKind::Solution { case_index: 0 },
                ));
            }
        });
        if let Some((prefix, base_name, kind)) = add_kind {
            let id = self.project.results.next_dataset_id(prefix);
            let n = self.project.results.datasets.len() + 1;
            self.project.results.datasets.push(DatasetDef {
                id,
                name: format!("{base_name} {n}"),
                kind,
            });
            let new_idx = self.project.results.datasets.len() - 1;
            self.select_node(Selection::Results(ResultView::Dataset(new_idx)), RibbonTab::Results);
            return;
        }

        let Some(ds_snapshot) = self.project.results.datasets.get(idx).cloned() else {
            hint_card(ui, pal, "选中的数据集不存在。");
            return;
        };
        let ds_choices: Vec<(String, String)> = self
            .project
            .results
            .datasets
            .iter()
            .filter(|d| d.id != ds_snapshot.id)
            .map(|d| (d.id.clone(), format!("{} ({})", d.name, d.id)))
            .collect();
        let case_count = self.solution.as_ref().map(|s| s.cases.len()).unwrap_or(1).max(1);

        let can_delete = self.project.results.datasets.len() > 1;
        let mut changed = false;
        let mut delete_clicked = false;
        card(ui, pal, |ui| {
            let ds = &mut self.project.results.datasets[idx];
            ui.horizontal(|ui| {
                ui.label(RichText::new("名称").size(12.0).color(pal.text_muted));
                changed |= ui.text_edit_singleline(&mut ds.name).changed();
                badge(ui, pal, &ds.id, pal.accent);
            });
            ui.add_space(4.0);
            match &mut ds.kind {
                DatasetKind::Solution { case_index } => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("工况索引").size(12.0).color(pal.text_muted));
                        let max_idx = case_count.saturating_sub(1);
                        changed |= ui
                            .add(
                                egui::DragValue::new(case_index)
                                    .range(0..=max_idx)
                                    .clamp_existing_to_range(false),
                            )
                            .changed();
                    });
                }
                DatasetKind::CutPlane { source, axis, offset } => {
                    changed |= dataset_source_combo(ui, pal, ("ds_src", idx), source, &ds_choices);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("剖切轴").size(12.0).color(pal.text_muted));
                        for a in [ClipAxis::X, ClipAxis::Y, ClipAxis::Z] {
                            if pill_button(ui, pal, a.label(), *axis == a, true).clicked() {
                                *axis = a;
                                changed = true;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("偏移").size(12.0).color(pal.text_muted));
                        changed |= ui.add(egui::Slider::new(offset, -1.0..=1.0)).changed();
                    });
                }
                DatasetKind::CutLine3D { source, cut_line } => {
                    changed |= dataset_source_combo(ui, pal, ("ds_src", idx), source, &ds_choices);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("起点").size(12.0).color(pal.text_muted));
                        for (k, v) in ["x", "y", "z"].iter().zip(cut_line.start.iter_mut()) {
                            changed |= expr_edit(ui, pal, ("ds_cl_s", idx, *k), v, 56.0).changed();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("终点").size(12.0).color(pal.text_muted));
                        for (k, v) in ["x", "y", "z"].iter().zip(cut_line.end.iter_mut()) {
                            changed |= expr_edit(ui, pal, ("ds_cl_e", idx, *k), v, 56.0).changed();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("采样点").size(12.0).color(pal.text_muted));
                        changed |= ui
                            .add(egui::DragValue::new(&mut cut_line.samples).range(2..=500))
                            .changed();
                    });
                }
                DatasetKind::CutPoint3D { source, probes } => {
                    changed |= dataset_source_combo(ui, pal, ("ds_src", idx), source, &ds_choices);
                    ui.label(
                        RichText::new(format!("包含 {} 个采样点", probes.len()))
                            .size(12.0)
                            .color(pal.text_muted),
                    );
                    if ui.button("从全局点探针同步").clicked() {
                        *probes = self.project.results.probes.clone();
                        changed = true;
                    }
                }
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(can_delete, egui::Button::new("删除数据集")).clicked() {
                    delete_clicked = true;
                }
            });
        });

        if delete_clicked {
            let ds_id = self.project.results.datasets[idx].id.clone();
            let deps = self.project.results.dataset_dependents(&ds_id);
            if !deps.is_empty() {
                self.push_log(
                    LogLevel::Warn,
                    format!("数据集 {ds_id} 正被以下项引用，无法删除：{}", deps.join("、")),
                );
            } else {
                self.project.results.datasets.remove(idx);
                let next = idx.saturating_sub(1);
                self.select_node(Selection::Results(ResultView::Dataset(next)), RibbonTab::Results);
                return;
            }
        }
        if changed {
            self.invalidate_results();
        }

        // Cached per-(scene_rev, ds_id) evaluation and CSV export
        let ds_id = self.project.results.datasets[idx].id.clone();
        let cache_hit = self
            .dataset_eval_cache
            .as_ref()
            .map(|(rev, id, _)| *rev == self.scene_rev && id == &ds_id)
            .unwrap_or(false);
        if !cache_hit {
            let res = {
                let src = self.dataset_source();
                evaluate_dataset(&ds_id, &self.project.results.datasets, &src, &self.params)
                    .map(Arc::new)
            };
            self.dataset_eval_cache = Some((self.scene_rev, ds_id.clone(), res));
        }
        let eval_res = self
            .dataset_eval_cache
            .as_ref()
            .map(|(_, _, r)| r.clone())
            .unwrap_or_else(|| Err("求值缓存未就绪".to_owned()));
        ui.add_space(4.0);
        match eval_res {
            Ok(resolved) => {
                let summary = match resolved.as_ref() {
                    ResolvedDataset::Volume { mesh, result, .. } => format!(
                        "体数据已就绪：{} 节点 / {} 四面体，范围 {} ~ {} {}",
                        mesh.nodes.len(),
                        mesh.tets.len(),
                        fmt_smart(result.min),
                        fmt_smart(result.max),
                        result.unit
                    ),
                    ResolvedDataset::Slice { tris, axis, offset, .. } => format!(
                        "截平面已就绪：{} 轴（{:+.0}%），{} 个剖面三角形",
                        axis.label(),
                        offset * 100.0,
                        tris.len()
                    ),
                    ResolvedDataset::CutLine { cut, .. } => {
                        if let Some(msg) = &cut.message {
                            format!("截线求值异常：{msg}")
                        } else if cut.points.is_empty() {
                            "截线暂无有效采样点（请先求解或检查坐标范围）".to_owned()
                        } else {
                            format!(
                                "截线已就绪：{} 个采样点，长度 {} m",
                                cut.points.len(),
                                fmt_smart(cut.length)
                            )
                        }
                    }
                    ResolvedDataset::Probes { evals, .. } => {
                        let valid = evals.iter().filter(|e| e.value.is_some()).count();
                        if evals.is_empty() {
                            "截点为空：请添加探针点".to_owned()
                        } else if valid == 0 {
                            format!("截点暂无有效求值（0 / {}，请先求解或检查坐标）", evals.len())
                        } else if valid < evals.len() {
                            format!("截点部分求值成功：{valid} / {} 个探针点有效", evals.len())
                        } else {
                            format!("截点已就绪：共 {valid} 个探针点全部有效")
                        }
                    }
                };
                hint_card(ui, pal, &summary);
                if ui.button("导出此数据集 CSV…").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("CSV (*.csv)", &["csv"])
                        .set_file_name(format!("{ds_id}.csv"))
                        .save_file()
                    {
                        match export_resolved_dataset_csv(&path, resolved.as_ref()) {
                            Ok(()) => self.push_log(
                                LogLevel::Success,
                                format!("已导出数据集 {ds_id} 到 {}", path.display()),
                            ),
                            Err(e) => self.push_log(LogLevel::Error, e),
                        }
                    }
                }
            }
            Err(e) => {
                hint_card(ui, pal, &format!("数据集暂不可用：{e}"));
            }
        }
    }

    fn results_plot_group_section(&mut self, ui: &mut egui::Ui, pal: &Palette, idx: usize) {
        ui.add_space(4.0);
        section_title(ui, pal, "绘图组管理 (Plot Groups)");
        let mut add_pg: Option<(&'static str, String, PlotGroupKind)> = None;
        let default_ds = self
            .project
            .results
            .datasets
            .first()
            .map(|d| d.id.clone())
            .unwrap_or_else(|| "dset1".into());
        ui.horizontal_wrapped(|ui| {
            if ui.button("+ 3D 表面").clicked() {
                add_pg = Some((
                    "3D 表面云图",
                    default_ds.clone(),
                    PlotGroupKind::Surface3D {
                        colormap: self.project.results.colormap,
                        colorbar: true,
                    },
                ));
            }
            if ui.button("+ 3D 剖切面").clicked() {
                let cpl_ds = self
                    .project
                    .results
                    .datasets
                    .iter()
                    .find(|d| matches!(d.kind, DatasetKind::CutPlane { .. }))
                    .map(|d| d.id.clone())
                    .unwrap_or_else(|| default_ds.clone());
                add_pg = Some((
                    "剖切面云图",
                    cpl_ds,
                    PlotGroupKind::Slice3D {
                        colormap: self.project.results.colormap,
                        colorbar: true,
                    },
                ));
            }
            if ui.button("+ 1D 剖线").clicked() {
                let cln_ds = self
                    .project
                    .results
                    .datasets
                    .iter()
                    .find(|d| matches!(d.kind, DatasetKind::CutLine3D { .. }))
                    .map(|d| d.id.clone())
                    .unwrap_or_else(|| default_ds.clone());
                add_pg = Some(("1D 剖线图", cln_ds, PlotGroupKind::LineGraph1D));
            }
            if ui.button("+ 点求值").clicked() {
                let cpt_ds = self
                    .project
                    .results
                    .datasets
                    .iter()
                    .find(|d| matches!(d.kind, DatasetKind::CutPoint3D { .. }))
                    .map(|d| d.id.clone())
                    .unwrap_or_else(|| default_ds.clone());
                add_pg = Some(("点探针求值", cpt_ds, PlotGroupKind::PointEval));
            }
        });
        if let Some((base_name, dataset_id, kind)) = add_pg {
            let id = self.project.results.next_plot_group_id();
            let n = self.project.results.plot_groups.len() + 1;
            self.project.results.plot_groups.push(PlotGroupDef {
                id,
                name: format!("{base_name} {n}"),
                dataset_id,
                kind,
            });
            let new_idx = self.project.results.plot_groups.len() - 1;
            self.select_node(Selection::Results(ResultView::PlotGroup(new_idx)), RibbonTab::Results);
            return;
        }

        if idx >= self.project.results.plot_groups.len() {
            hint_card(ui, pal, "选中的绘图组不存在。");
            return;
        }
        let pg_kind = self.project.results.plot_groups[idx].kind.clone();
        let ds_choices: Vec<(String, String)> = self
            .project
            .results
            .datasets
            .iter()
            .filter(|d| pg_kind.accepts_dataset(&d.kind))
            .map(|d| (d.id.clone(), format!("{} ({})", d.name, d.id)))
            .collect();

        let can_delete = self.project.results.plot_groups.len() > 1;
        let mut changed = false;
        let mut delete_clicked = false;
        card(ui, pal, |ui| {
            let pg = &mut self.project.results.plot_groups[idx];
            ui.horizontal(|ui| {
                ui.label(RichText::new("名称").size(12.0).color(pal.text_muted));
                changed |= ui.text_edit_singleline(&mut pg.name).changed();
                badge(ui, pal, &pg.id, pal.accent);
            });
            ui.add_space(4.0);
            changed |= dataset_source_combo(ui, pal, ("pg_ds", idx), &mut pg.dataset_id, &ds_choices);
            match &mut pg.kind {
                PlotGroupKind::Surface3D { colormap, colorbar }
                | PlotGroupKind::Slice3D { colormap, colorbar } => {
                    ui.add_space(4.0);
                    ui.label(RichText::new("色带").size(12.0).color(pal.text_muted));
                    for cm in ColormapKind::ALL {
                        ui.horizontal(|ui| {
                            if pill_button(ui, pal, cm.label(), *colormap == cm, true).clicked() {
                                *colormap = cm;
                                changed = true;
                            }
                            colormap_preview(ui, cm, 120.0, 14.0);
                        });
                    }
                    changed |= ui.checkbox(colorbar, "显示 Colorbar 图例").changed();
                }
                PlotGroupKind::LineGraph1D => {
                    hint_card(ui, pal, "此绘图组绑定 1D 截线数据集，曲线将在底部“绘图”标签页实时显示。");
                }
                PlotGroupKind::PointEval => {
                    hint_card(ui, pal, "此绘图组绑定三维截点数据集，探针结果可在“点探针”视图查看或导出。");
                }
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(can_delete, egui::Button::new("删除绘图组")).clicked() {
                    delete_clicked = true;
                }
            });
        });

        if delete_clicked {
            self.project.results.plot_groups.remove(idx);
            let next = idx.saturating_sub(1);
            self.select_node(Selection::Results(ResultView::PlotGroup(next)), RibbonTab::Results);
            return;
        }
        if changed {
            let pg_id = self.project.results.plot_groups[idx].id.clone();
            self.activate_plot_group(&pg_id);
        }
        if let Some(err) = self.plot_eval_error.clone() {
            ui.add_space(4.0);
            hint_card(ui, pal, &format!("绘图组求值失败：{err}"));
        }
    }

    fn results_display_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "绘图与色带");
        let mut new_mode: Option<DisplayMode> = None;
        ui.horizontal_wrapped(|ui| {
            for (m, label) in [
                (DisplayMode::SurfaceContour, "表面云图"),
                (DisplayMode::SliceContour, "剖切面云图"),
                (DisplayMode::Geometry, "几何视图"),
            ] {
                if pill_button(ui, pal, label, self.project.results.mode == m, true).clicked() {
                    new_mode = Some(m);
                }
            }
        });
        if let Some(m) = new_mode {
            if m != self.project.results.mode {
                match m {
                    DisplayMode::SliceContour => {
                        self.select_node(Selection::Results(ResultView::Slice), RibbonTab::Results);
                    }
                    DisplayMode::SurfaceContour => {
                        self.select_node(Selection::Results(ResultView::Surface), RibbonTab::Results);
                    }
                    DisplayMode::Geometry => {
                        self.project.results.mode = DisplayMode::Geometry;
                        self.invalidate_results();
                    }
                }
                if m != DisplayMode::Geometry && self.solution.is_none() {
                    self.push_log(LogLevel::Warn, "尚无计算结果，视口仍显示几何。请先点击“计算”。");
                }
            }
        }
        if let Some(c) = self.active_case().cloned() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(c.result.label_with_unit()).size(13.0).strong().color(pal.text));
                    if c.stats.external {
                        badge(ui, pal, "外部求解", pal.highlight);
                    }
                    if self.solution.as_ref().map(|s| s.cases.len() > 1).unwrap_or(false) {
                        badge(ui, pal, &c.case_label, pal.accent);
                    }
                });
                ui.add_space(2.0);
                egui::Grid::new("result_stats_grid").num_columns(2).spacing(Vec2::new(10.0, 3.0)).show(ui, |ui| {
                    let rows = [
                        ("最小值".to_owned(), format!("{} {}", fmt_smart(c.result.min), c.result.unit)),
                        ("最大值".to_owned(), format!("{} {}", fmt_smart(c.result.max), c.result.unit)),
                        ("平均值".to_owned(), format!("{} {}", fmt_smart(c.result.avg), c.result.unit)),
                        ("CG 迭代".to_owned(), format!("{}", c.stats.iterations)),
                        ("相对残差".to_owned(), format!("{:.2e}", c.stats.final_rel_residual)),
                    ];
                    for (k, v) in rows {
                        ui.label(RichText::new(k).size(12.0).color(pal.text_muted));
                        ui.label(RichText::new(v).size(12.0).color(pal.text));
                        ui.end_row();
                    }
                });
            });
        }
        ui.add_space(4.0);
        card(ui, pal, |ui| {
            ui.label(RichText::new("绘图物理量与 3D 矢量").size(12.5).strong().color(pal.text));
            let physics = self
                .active_case()
                .map(|c| c.physics)
                .unwrap_or(self.project.physics.kind);
            let has_secondary = self
                .active_case()
                .and_then(|c| c.result.secondary_values.as_ref())
                .is_some();
            let has_disp = self
                .active_case()
                .and_then(|c| c.result.displacement.as_ref())
                .is_some();
            let mut qty_changed = false;
            if !PlotQuantity::available_for(physics).contains(&self.project.results.plot_quantity)
                || (self.project.results.plot_quantity == PlotQuantity::ElectricPotential && !has_secondary)
            {
                self.project.results.plot_quantity = PlotQuantity::Primary;
                qty_changed = true;
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("标量场").size(12.0).color(pal.text_muted));
                egui::ComboBox::from_id_salt("plot_quantity_combo")
                    .selected_text(self.project.results.plot_quantity.label(physics))
                    .width(165.0)
                    .show_ui(ui, |ui| {
                        let has_temp = self
                            .active_case()
                            .is_some_and(|c| c.result.temperature.is_some());
                        let has_vel = self
                            .active_case()
                            .is_some_and(|c| c.result.velocity.is_some());
                        let has_pres = self
                            .active_case()
                            .is_some_and(|c| c.result.pressure.is_some());
                        for &q in PlotQuantity::available_for(physics) {
                            let enabled = (q != PlotQuantity::ElectricPotential || has_secondary)
                                && (q != PlotQuantity::Temperature || has_temp)
                                && (q != PlotQuantity::VelocityMag || has_vel)
                                && (q != PlotQuantity::Pressure || has_pres);
                            ui.add_enabled_ui(enabled, |ui| {
                                if ui.selectable_value(&mut self.project.results.plot_quantity, q, q.label(physics)).changed() {
                                    qty_changed = true;
                                }
                            });
                        }
                    });
            });
            let mut vec_changed = false;
            if has_disp || physics.is_structural() {
                ui.add_space(3.0);
                vec_changed |= ui
                    .checkbox(&mut self.project.results.deform_enabled, "3D 变形云图 (x + s·u)")
                    .changed();
                if self.project.results.deform_enabled {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("变形倍率").size(11.5).color(pal.text_muted));
                        vec_changed |= ui
                            .add(
                                egui::DragValue::new(&mut self.project.results.deform_scale)
                                    .range(0.0..=1.0e8)
                                    .speed(10.0),
                            )
                            .changed();
                        ui.label(RichText::new("(0=自动)").size(10.5).color(pal.text_faint));
                    });
                    vec_changed |= ui
                        .checkbox(&mut self.project.results.deform_show_undeformed, "显示未变形轮廓线")
                        .changed();
                    ui.horizontal(|ui| {
                        let anim_lbl = if self.deform_anim_playing { "⏸ 暂停动画" } else { "▶ 振型/变形动画" };
                        if ui.button(anim_lbl).clicked() {
                            self.deform_anim_playing = !self.deform_anim_playing;
                            if self.deform_anim_playing {
                                self.deform_anim_active = true;
                                self.deform_anim_case_ptr = self
                                    .active_case()
                                    .map_or(0, |c| std::sync::Arc::as_ptr(c) as usize);
                                self.deform_anim_last_tick = std::time::Instant::now();
                            }
                            vec_changed = true;
                        }
                        if self.deform_anim_active && !self.deform_anim_playing && ui.button("↺ 重置").clicked() {
                            self.deform_anim_active = false;
                            self.deform_anim_phase = 0.0;
                            self.deform_anim_case_ptr = 0;
                            vec_changed = true;
                        }
                        if self.deform_anim_playing {
                            ui.add(egui::Slider::new(&mut self.deform_anim_speed, 0.2..=3.0).fixed_decimals(1).text("倍速"));
                        }
                    });
                }
            }
            ui.add_space(3.0);
            let arrow_lbl = if physics.is_structural() {
                "叠加 3D 位移矢量箭头 (u)"
            } else if physics.uses_fluid() {
                "叠加 3D 流速矢量箭头 (u)"
            } else {
                "叠加 3D 通量矢量箭头 (−c∇u)"
            };
            vec_changed |= ui.checkbox(&mut self.project.results.vector_overlay, arrow_lbl).changed();
            if self.project.results.vector_overlay {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("箭头缩放").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::Slider::new(&mut self.project.results.arrow_scale, 0.2..=3.0).fixed_decimals(2))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("最大数量").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::DragValue::new(&mut self.project.results.arrow_max_count).range(50..=3000).speed(25))
                        .changed();
                });
            }
            ui.add_space(3.0);
            vec_changed |= ui
                .checkbox(&mut self.project.results.isosurface_enabled, "3D 等值面 (Isosurface)")
                .changed();
            if self.project.results.isosurface_enabled {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("等值面层数").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::Slider::new(&mut self.project.results.isosurface_levels, 1..=16))
                        .changed();
                });
            }
            vec_changed |= ui
                .checkbox(&mut self.project.results.streamline_enabled, "叠加 3D 流线 (RK4 Streamlines)")
                .changed();
            if self.project.results.streamline_enabled {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("流线数量").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::Slider::new(&mut self.project.results.streamline_count, 4..=100))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("积分步数").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::Slider::new(&mut self.project.results.streamline_max_steps, 30..=300))
                        .changed();
                });
            }
            if qty_changed || vec_changed {
                self.invalidate_results();
            }
        });
        ui.add_space(3.0);
        ui.label(RichText::new("色带 (Colormap)").size(12.0).color(pal.text_muted));
        let mut new_cm: Option<ColormapKind> = None;
        for cm in ColormapKind::ALL {
            let selected = self.project.results.colormap == cm;
            ui.horizontal(|ui| {
                if pill_button(ui, pal, cm.label(), selected, true).clicked() {
                    new_cm = Some(cm);
                }
                colormap_preview(ui, cm, 130.0, 15.0);
            });
        }
        if let Some(cm) = new_cm {
            self.project.results.set_active_colormap(cm);
            self.invalidate_results();
        }
        let mut colorbar = self.project.results.colorbar;
        if ui.checkbox(&mut colorbar, "显示 Colorbar 图例").changed() {
            self.project.results.set_active_colorbar(colorbar);
            self.invalidate_results();
        }
        let mut wire = self.project.mesh.show_wireframe;
        if ui.checkbox(&mut wire, "在云图上叠加线框").changed() {
            self.project.mesh.show_wireframe = wire;
            self.invalidate_results();
        }
    }

    fn results_clip_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "剖切平面 (Clip Plane)");
        let mut enabled = self.project.results.clip_enabled;
        if ui.checkbox(&mut enabled, "启用剖切平面").changed() {
            self.project.results.clip_enabled = enabled;
            if !enabled && self.project.results.mode == DisplayMode::SliceContour {
                self.select_node(Selection::Results(ResultView::Surface), RibbonTab::Results);
            } else {
                self.invalidate_results();
            }
        }
        let axis = self.project.results.clip_axis;
        let mut new_axis: Option<ClipAxis> = None;
        ui.horizontal(|ui| {
            ui.label(RichText::new("剖切轴").size(12.5).color(pal.text_muted));
            for a in [ClipAxis::X, ClipAxis::Y, ClipAxis::Z] {
                if pill_button(ui, pal, a.label(), axis == a, true).clicked() {
                    new_axis = Some(a);
                }
            }
        });
        if let Some(a) = new_axis {
            self.project.results.set_active_clip_axis(a);
            self.invalidate_results();
        }
        let mut offset = self.project.results.clip_offset;
        ui.horizontal(|ui| {
            ui.label(RichText::new("剖切位置").size(12.5).color(pal.text_muted));
            let resp = ui.add(egui::Slider::new(&mut offset, -1.0..=1.0).show_value(false));
            if resp.changed() {
                self.project.results.set_active_clip_offset(offset);
                self.invalidate_results();
            }
        });
        let bbox = self.active_bbox();
        let coord_text = if bbox.is_empty() {
            "—".to_owned()
        } else {
            let coord = slice_plane_coord(bbox, self.project.results.clip_axis, self.project.results.clip_offset);
            format!("{} = {} m（相对包围盒 {:+.0}%）", self.project.results.clip_axis.label(), fmt_smart(coord), self.project.results.clip_offset * 100.0)
        };
        ui.label(RichText::new(coord_text).size(11.5).color(pal.text_muted));
        let mut show_slice = self.project.results.clip_show_slice;
        if ui.checkbox(&mut show_slice, "显示剖切面云图").changed() {
            self.project.results.clip_show_slice = show_slice;
            self.invalidate_results();
        }
        if ui.button("以剖切面云图显示").clicked() {
            self.select_node(Selection::Results(ResultView::Slice), RibbonTab::Results);
        }
        ui.label(RichText::new("也可在 3D 视口底部拖动“剖切位置”滑块；裁剪方向自动朝向相机一侧，便于观察内部截面。").size(11.0).color(pal.text_faint));
    }

    fn results_probes_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "点探针");
        let evals = self.probes.clone();
        let (unit, field_name) = self
            .active_case()
            .map(|c| (c.result.unit.clone(), c.result.field_name.clone()))
            .unwrap_or_else(|| (self.project.physics.kind.unit().to_owned(), self.project.physics.kind.field_name().to_owned()));
        let mut changed = false;
        let mut remove_idx: Option<usize> = None;
        let mut add_clicked = false;
        let n = self.project.results.probes.len();
        for i in 0..n {
            card(ui, pal, |ui| {
                let probe = &mut self.project.results.probes[i];
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut probe.name)
                            .id_salt(("probe_name", i))
                            .font(egui::FontId::proportional(12.5))
                            .desired_width(140.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("×").size(13.0).color(pal.text_muted)).frame(false)).on_hover_text("删除探针").clicked() {
                            remove_idx = Some(i);
                        }
                    });
                });
                ui.horizontal(|ui| {
                    for (axis, field) in [("x", &mut probe.x), ("y", &mut probe.y), ("z", &mut probe.z)] {
                        ui.label(RichText::new(axis).size(12.0).color(pal.text_muted));
                        let resp = expr_edit(ui, pal, ("probe_coord", i, axis), field, 54.0);
                        changed |= resp.changed();
                    }
                });
                if let Some(ev) = evals.get(i) {
                    if let Some(v) = ev.value {
                        ui.label(RichText::new(format!("{} = {} {}", field_name, fmt_smart(v), unit)).size(12.5).strong().color(pal.accent));
                    } else if let Some(msg) = &ev.message {
                        let color = if msg.contains("尚未") { pal.text_faint } else { pal.warning };
                        ui.label(RichText::new(msg).size(11.5).color(color));
                    }
                }
            });
        }
        ui.horizontal(|ui| {
            if ui.button("＋ 添加探针").clicked() {
                add_clicked = true;
            }
            ui.label(RichText::new("坐标为表达式，例如 0, 0, H").size(11.0).color(pal.text_faint));
        });
        if let Some(i) = remove_idx {
            if i < self.project.results.probes.len() {
                self.project.results.probes.remove(i);
                changed = true;
            }
        }
        if add_clicked {
            let b = self.active_bbox();
            let c = if b.is_empty() { [0.0, 0.0, 0.0] } else { let cc = b.center(); [cc.x, cc.y, cc.z] };
            let n = self.project.results.probes.len() + 1;
            self.project.results.probes.push(ProbeDef {
                name: format!("探针 {n}"),
                x: fmt_expr_num(c[0]),
                y: fmt_expr_num(c[1]),
                z: fmt_expr_num(c[2]),
            });
            changed = true;
        }
        if changed {
            self.refresh_result_cache();
        }
    }

    fn results_cut_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "1D 剖线");
        let params = self.params.clone();
        let mut changed = false;
        card(ui, pal, |ui| {
            let def = &mut self.project.results.cut_line;
            ui.label(RichText::new("起点 (x, y, z)").size(11.5).color(pal.text_muted));
            changed |= expr_field(ui, pal, "起点 X", "cut_sx", &mut def.start[0], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "起点 Y", "cut_sy", &mut def.start[1], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "起点 Z", "cut_sz", &mut def.start[2], &params, None, "m", 1000.0, "mm");
            ui.label(RichText::new("终点 (x, y, z)").size(11.5).color(pal.text_muted));
            changed |= expr_field(ui, pal, "终点 X", "cut_ex", &mut def.end[0], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "终点 Y", "cut_ey", &mut def.end[1], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "终点 Z", "cut_ez", &mut def.end[2], &params, None, "m", 1000.0, "mm");
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "采样点数", egui::FontId::proportional(12.5), pal.text_muted);
                if ui.add(egui::DragValue::new(&mut def.samples).range(2..=1000).speed(1)).changed() {
                    changed = true;
                }
            });
        });
        if changed {
            self.refresh_result_cache();
        }
        let cut = self.cut_line.clone();
        let unit = self.active_case().map(|c| c.result.unit.clone()).unwrap_or_else(|| self.project.physics.kind.unit().to_owned());
        card(ui, pal, |ui| {
            if let Some(msg) = &cut.message {
                ui.label(RichText::new(msg).size(12.0).color(pal.text_muted));
            } else {
                ui.label(
                    RichText::new(format!(
                        "剖线长度 {} m · {} 点 · 范围 {} … {} {}",
                        fmt_smart(cut.length),
                        cut.points.len(),
                        fmt_smart(cut.min.unwrap_or(f64::NAN)),
                        fmt_smart(cut.max.unwrap_or(f64::NAN)),
                        unit
                    ))
                    .size(12.0)
                    .color(pal.text_muted),
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("打开剖线 / 扫描图").clicked() {
                self.selection = Selection::Results(ResultView::CutLine);
                self.focus_dock_tab(DockTab::Plots);
            }
            if ui.button("导出剖线 CSV").clicked() {
                self.action_export_cutline_csv();
            }
        });
        ui.label(RichText::new("剖线沿线段等间距采样，使用四面体线性插值得到场值；位于几何域外的采样点会被忽略。").size(11.0).color(pal.text_faint));
    }

    fn results_export_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "导出结果");
        ui.horizontal_wrapped(|ui| {
            if ui.button("导出 CSV（节点场）").clicked() {
                self.action_export_csv();
            }
            if ui.button("导出 VTK").clicked() {
                self.action_export_vtk();
            }
            if ui.button("导出剖线 CSV").clicked() {
                self.action_export_cutline_csv();
            }
        });
        hint_card(ui, pal, "CSV 包含节点坐标与场值；VTK 为 legacy ASCII UNSTRUCTURED_GRID（4 节点四面体，单元类型 10），可在 ParaView 中直接打开。");
    }

    pub(super) fn ensure_derived_eval_cache(&mut self) -> Vec<DerivedSweepRow> {
        let cache_sig = self.derived_values_cache_sig();
        let cache_hit = matches!(
            (&self.derived_eval_cache, cache_sig, &self.solution),
            (Some((gen, s, _)), Some(sig), Some(sol))
                if *gen == sol.generation && *s == sig
        );
        if !cache_hit {
            if let (Some(sig), Some(sol)) = (cache_sig, &self.solution) {
                let rows = evaluate_derived_values_sweep(
                    &self.project.results.derived_values,
                    &self.project,
                    &self.params,
                    &sol.cases,
                    sol.sweep_parameter.as_deref(),
                );
                self.derived_eval_cache = Some((sol.generation, sig, rows));
            } else {
                self.derived_eval_cache = None;
            }
        }
        self.derived_eval_cache
            .as_ref()
            .map(|(_, _, rows)| rows.clone())
            .unwrap_or_default()
    }

    fn derived_values_cache_sig(&self) -> Option<u64> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let sol = self.solution.as_ref()?;
        let mut h = DefaultHasher::new();
        sol.cases.len().hash(&mut h);
        std::mem::discriminant(&sol.physics).hash(&mut h);
        sol.sweep_parameter.hash(&mut h);
        for def in &self.project.results.derived_values {
            def.id.hash(&mut h);
            def.name.hash(&mut h);
            std::mem::discriminant(&def.kind).hash(&mut h);
            def.domain.hash(&mut h);
            def.boundary.hash(&mut h);
            def.point.hash(&mut h);
        }
        let mut sorted_params: Vec<(&str, u64)> = self
            .params
            .iter()
            .map(|(k, v)| (k.as_str(), v.to_bits()))
            .collect();
        sorted_params.sort_unstable_by(|a, b| a.0.cmp(b.0));
        sorted_params.hash(&mut h);
        for mat in &self.project.materials {
            mat.name.hash(&mut h);
            mat.k.hash(&mut h);
            mat.eps_r.hash(&mut h);
            mat.sigma.hash(&mut h);
        }
        std::mem::discriminant(&self.project.geometry_finalization).hash(&mut h);
        for ip in &self.project.identity_pairs {
            ip.id.hash(&mut h);
            ip.enabled.hash(&mut h);
            ip.domain_a.hash(&mut h);
            ip.domain_b.hash(&mut h);
            ip.source_boundaries.hash(&mut h);
            ip.destination_boundaries.hash(&mut h);
        }
        Some(h.finish())
    }

    fn results_derived_values_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        section_title(ui, pal, "衍生值与全局求值 (Derived Values)");
        hint_card(
            ui,
            pal,
            "计算选定域/边界的体积或面积平均、积分、最值、法向通量积分（总热功率 W / 总电荷 C / 总电流 A）及点探针，支持参数扫描结果表与 CSV 导出。",
        );

        let sweep_rows = self.ensure_derived_eval_cache();
        let active_idx = self
            .solution
            .as_ref()
            .map(|s| s.active_case.min(s.cases.len().saturating_sub(1)))
            .unwrap_or(0);

        ui.horizontal_wrapped(|ui| {
            if ui.button("＋ 体积平均").clicked() {
                self.project.results.add_derived_value(DerivedValueKind::VolumeAverage);
            }
            if ui.button("＋ 面平均").clicked() {
                self.project.results.add_derived_value(DerivedValueKind::SurfaceAverage);
            }
            if ui.button("＋ 法向通量积分").clicked() {
                self.project.results.add_derived_value(DerivedValueKind::SurfaceFluxIntegral);
            }
            if ui.button("＋ 点探针").clicked() {
                self.project.results.add_derived_value(DerivedValueKind::PointProbe);
            }
            if ui
                .add_enabled(!sweep_rows.is_empty() && !self.project.results.derived_values.is_empty(), egui::Button::new("导出 CSV..."))
                .clicked()
            {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("CSV", &["csv"])
                    .set_file_name("derived_values.csv")
                    .save_file()
                {
                    match export_derived_values_csv(&path, &sweep_rows) {
                        Ok(()) => self.push_log(
                            LogLevel::Success,
                            format!("已导出衍生值 CSV: {}", path.display()),
                        ),
                        Err(e) => self.push_log(LogLevel::Error, format!("导出衍生值 CSV 失败: {e}")),
                    }
                }
            }
        });

        let domain_names: Vec<String> = self.project.geometry.iter().map(|g| g.name.clone()).collect();
        let boundaries: Vec<(u32, String)> = self
            .active_case()
            .map(|c| c.mesh.boundaries.iter().map(|b| (b.id, b.name.clone())).collect())
            .or_else(|| {
                self.preview
                    .as_ref()
                    .map(|p| p.boundaries.iter().map(|b| (b.id, b.name.clone())).collect())
            })
            .unwrap_or_default();

        let mut remove_idx: Option<usize> = None;
        for (i, def) in self.project.results.derived_values.iter_mut().enumerate() {
            let active_eval = sweep_rows
                .get(active_idx)
                .and_then(|r| r.evals.get(i));
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&def.id).size(11.5).monospace().color(pal.text_faint));
                    ui.add(egui::TextEdit::singleline(&mut def.name).desired_width(140.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(egui::Button::new(RichText::new("移除").size(11.5).color(pal.error)).frame(false))
                            .clicked()
                        {
                            remove_idx = Some(i);
                        }
                    });
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("类型").size(12.0).color(pal.text_muted));
                    egui::ComboBox::from_id_salt(("dv_kind", i))
                        .selected_text(def.kind.label())
                        .width(150.0)
                        .show_ui(ui, |ui| {
                            for k in DerivedValueKind::ALL {
                                ui.selectable_value(&mut def.kind, k, k.label());
                            }
                        });
                });
                if def.kind.is_volume() {
                    let dom_label = match def.domain {
                        None => "全部域".to_owned(),
                        Some(d) => domain_names
                            .get(d)
                            .map(|n| format!("域 {} ({n})", d + 1))
                            .unwrap_or_else(|| format!("域 {}", d + 1)),
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("作用域").size(12.0).color(pal.text_muted));
                        egui::ComboBox::from_id_salt(("dv_dom", i))
                            .selected_text(dom_label)
                            .width(150.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut def.domain, None, "全部域");
                                for (d, n) in domain_names.iter().enumerate() {
                                    ui.selectable_value(&mut def.domain, Some(d), format!("域 {} ({n})", d + 1));
                                }
                            });
                    });
                } else if def.kind.is_surface() {
                    let bnd_label = match def.boundary {
                        None => "全部外边界".to_owned(),
                        Some(bid) => boundaries
                            .iter()
                            .find(|(id, _)| *id == bid)
                            .map(|(id, n)| format!("边界 {id} ({n})"))
                            .unwrap_or_else(|| format!("边界 {bid}")),
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("边界").size(12.0).color(pal.text_muted));
                        egui::ComboBox::from_id_salt(("dv_bnd", i))
                            .selected_text(bnd_label)
                            .width(170.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut def.boundary, None, "全部外边界");
                                for (bid, name) in &boundaries {
                                    ui.selectable_value(&mut def.boundary, Some(*bid), format!("边界 {bid} ({name})"));
                                }
                            });
                    });
                } else {
                    ui.horizontal(|ui| {
                        for (k, lbl) in ["x", "y", "z"].iter().enumerate() {
                            ui.label(RichText::new(*lbl).size(11.5).color(pal.text_muted));
                            ui.add(egui::TextEdit::singleline(&mut def.point[k]).desired_width(56.0));
                        }
                    });
                }
                if let Some(ev) = active_eval {
                    ui.add_space(2.0);
                    if let Some(v) = ev.value {
                        let meas = ev.measure.map(|m| {
                            if def.kind.is_volume() {
                                format!("  (体积 = {} m³)", fmt_smart(m))
                            } else {
                                format!("  (面积 = {} m²)", fmt_smart(m))
                            }
                        }).unwrap_or_default();
                        ui.label(
                            RichText::new(format!("结果：{} {}{meas}", fmt_smart(v), ev.unit))
                                .size(12.5)
                                .strong()
                                .color(pal.accent),
                        );
                    } else if let Some(msg) = &ev.message {
                        ui.label(RichText::new(msg).size(11.5).color(pal.error));
                    }
                }
            });
        }
        if let Some(idx) = remove_idx {
            if idx < self.project.results.derived_values.len() {
                self.project.results.derived_values.remove(idx);
            }
        }

        if sweep_rows.len() > 1 {
            ui.add_space(6.0);
            section_title(ui, pal, "参数扫描求值表");
            egui::ScrollArea::horizontal().show(ui, |ui| {
                egui::Grid::new("dv_sweep_table").striped(true).spacing([10.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("工况").size(11.5).strong().color(pal.text));
                    if let Some(first) = sweep_rows.first() {
                        for ev in &first.evals {
                            ui.label(RichText::new(format!("{} [{}]", ev.name, ev.unit)).size(11.5).strong().color(pal.text));
                        }
                    }
                    ui.end_row();
                    for row in &sweep_rows {
                        ui.label(RichText::new(&row.case_label).size(11.5).color(pal.text_muted));
                        for ev in &row.evals {
                            let txt = ev.value.map(fmt_smart).unwrap_or_else(|| "—".to_owned());
                            ui.label(RichText::new(txt).size(11.5).monospace().color(pal.text));
                        }
                        ui.end_row();
                    }
                });
            });
        }
    }

    pub(super) fn action_export_cutline_csv(&mut self) {
        let unit = self.active_case().map(|c| c.result.unit.clone()).unwrap_or_else(|| self.project.physics.kind.unit().to_owned());
        if self.cut_line.points.is_empty() {
            self.push_log(LogLevel::Error, "导出剖线 CSV 失败：当前没有可用的剖线数据，请先完成求解并检查剖线位置");
            return;
        }
        let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("cutline.csv").save_file() else {
            return;
        };
        match export_cutline_csv(&path, &self.cut_line, &unit) {
            Ok(()) => self.push_log(LogLevel::Success, format!("已导出剖线 CSV: {}", path.display())),
            Err(e) => self.push_log(LogLevel::Error, format!("导出剖线 CSV 失败: {e}")),
        }
    }
}

fn example_solver_path() -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    candidates.push(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("external").join("example_solver.py"));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("external").join("example_solver.py"));
        candidates.push(cwd.join("..").join("external").join("example_solver.py"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("external").join("example_solver.py"));
            candidates.push(dir.join("..").join("external").join("example_solver.py"));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn show_eval(text: &str, params: &HashMap<String, f64>) -> String {
    match eval_spatial(text, params, None) {
        Ok(v) => format!("{} m", fmt_smart(v)),
        Err(_) => "错误".to_owned(),
    }
}

fn dataset_source_combo(
    ui: &mut egui::Ui,
    pal: &Palette,
    id: impl std::hash::Hash + std::fmt::Debug,
    selected: &mut String,
    choices: &[(String, String)],
) -> bool {
    let mut changed = false;
    let label = choices
        .iter()
        .find(|(cid, _)| cid == selected)
        .map(|(_, l)| l.clone())
        .unwrap_or_else(|| selected.clone());
    ui.horizontal(|ui| {
        ui.label(RichText::new("数据集").size(12.0).color(pal.text_muted));
        egui::ComboBox::from_id_salt(id)
            .selected_text(label)
            .width(170.0)
            .show_ui(ui, |ui| {
                for (cid, clabel) in choices {
                    if ui.selectable_label(selected == cid, clabel).clicked() {
                        *selected = cid.clone();
                        changed = true;
                    }
                }
            });
    });
    changed
}

fn v_title(v: ResultView) -> &'static str {
    match v {
        ResultView::Surface => "3D 表面云图",
        ResultView::Slice => "剖切面云图",
        ResultView::Probes => "点探针",
        ResultView::CutLine => "1D 剖线图",
        ResultView::DerivedValues => "衍生值",
        ResultView::Dataset(_) => "数据集",
        ResultView::PlotGroup(_) => "绘图组",
    }
}

fn format_prescribed_disp_summary(values: &[String; 3], mask: &[bool; 3]) -> String {
    let names = ["u_x", "u_y", "u_z"];
    let mut parts = Vec::new();
    for i in 0..3 {
        if mask[i] {
            parts.push(format!("{}={}", names[i], values[i]));
        }
    }
    if parts.is_empty() {
        "指定位移（未勾选约束分量）".to_owned()
    } else {
        parts.join(", ")
    }
}
