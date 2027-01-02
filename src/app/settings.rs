//! Settings panel (centre-left dock): context-sensitive forms for every node
//! in the Model Builder tree, with live expression validation.

use super::widgets::{
    badge, card, draw_icon, expr_edit, paint_icon_tile, panel_header, pill_button,
    section_title, Icon,
};
use super::*;
use crate::expr;
use crate::model::{
    builtin_materials, CurrentBcKind, FluidBcKind, GeometryKind, HeatBcKind,
    MaterialDef, MeshPreset, SolidBcKind, StudyKind,
};
use crate::results::fmt_smart;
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
    expr_field_inner(ui, pal, label, id, text, params, sample, unit, display_scale, display_unit, false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expr_field_optional(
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
    expr_field_inner(ui, pal, label, id, text, params, sample, unit, display_scale, display_unit, true)
}

#[allow(clippy::too_many_arguments)]
fn expr_field_inner(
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
    allow_empty_zero: bool,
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
    let res = if allow_empty_zero && text.trim().is_empty() {
        Ok(0.0)
    } else {
        eval_spatial(text, params, sample)
    };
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

pub(super) fn hint_card(ui: &mut egui::Ui, pal: &Palette, text: &str) {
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
        Selection::NamedSelections | Selection::NamedSelection(_) => Icon::Boundary,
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
                            Selection::NamedSelections => self.settings_named_selections(ui, &pal, None),
                            Selection::NamedSelection(i) => self.settings_named_selections(ui, &pal, Some(i)),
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
            Selection::NamedSelections => ("命名选择集 (Named Selections)".into(), "组件定义 · 域 / 面 / 边 / 点持久拓扑选择与签名重绑定".into()),
            Selection::NamedSelection(i) => {
                let name = self
                    .project
                    .named_selections
                    .get(i)
                    .map(|n| n.name.clone())
                    .unwrap_or_else(|| "命名选择集".into());
                (name, "组件定义 · 持久拓扑选择集".into())
            }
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
                let fn_name_tex = expr::format_ident_latex(&f.name);
                let preview: Option<String> = if fn_name_tex.is_empty() {
                    None
                } else {
                    expr::to_latex_opt(&f.expression).map(|body| {
                        let args_vec: Vec<String> = f
                            .args
                            .iter()
                            .map(|a| expr::format_ident_latex(a))
                            .filter(|a| !a.is_empty())
                            .collect();
                        let args = if args_vec.is_empty() {
                            " ".to_owned()
                        } else {
                            args_vec.join(", ")
                        };
                        format!(r"{}({}) = {}", fn_name_tex, args, body)
                    })
                };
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
                let var_name_tex = expr::format_ident_latex(&self.project.variables[i].name);
                if !var_name_tex.is_empty() {
                    if let Some(body) = expr::to_latex_opt(&self.project.variables[i].expression) {
                        let preview = format!(r"{} = {}", var_name_tex, body);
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
        let (title, pde_latex, weak_latex) = crate::math_render::physics_equations(
            kind,
            is_transient,
            self.project.physics.heat.axisymmetric,
            self.project.physics.solid.formulation,
        );
        ui.label(RichText::new(title).size(13.5).strong().color(pal.accent));
        ui.add_space(4.0);
        // Collapsible "方程" block with the LaTeX-typeset control equation and
        // weak form (COMSOL-style); `equation_box` automatically falls back to
        // plain text on any render error.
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
                GeometryKind::Revolve2D { .. } => Icon::Cylinder,
                GeometryKind::Fillet { .. } => Icon::Cube,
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
                    GeometryKind::Extrude2D { height, plane, fillet_radius, .. } => {
                        rows.push(("工作平面 / 拉伸高".into(), format!("{} / {}", plane.label(), show_eval(height, &params))));
                        if !fillet_radius.trim().is_empty() && fillet_radius.trim() != "0" {
                            rows.push(("2D 圆角半径".into(), show_eval(fillet_radius, &params)));
                        }
                    }
                    GeometryKind::Revolve2D { angle_deg, plane, fillet_radius, .. } => {
                        rows.push(("工作平面 / 旋转角".into(), format!("{} / {}°", plane.label(), show_eval_unitless(angle_deg, &params))));
                        if !fillet_radius.trim().is_empty() && fillet_radius.trim() != "0" {
                            rows.push(("2D 圆角半径".into(), show_eval(fillet_radius, &params)));
                        }
                    }
                    GeometryKind::Fillet { source, radius } => {
                        rows.push(("源对象 / 倒角半径".into(), format!("{} / {}", source.name, show_eval(radius, &params))));
                    }
                    GeometryKind::Mirror { axis, offset, source } => {
                        rows.push(("镜像平面".into(), format!("{} @ {}", axis.label(), show_eval(offset, &params))));
                        rows.push(("源对象".into(), source.name.clone()));
                    }
                    GeometryKind::Imported { source, triangles, scale } => {
                        rows.push(("来源".into(), source.clone()));
                        rows.push(("三角形数".into(), format!("{}", triangles.len())));
                        rows.push(("缩放因子".into(), show_eval(scale, &params)));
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
                | GeometryKind::Revolve2D { .. }
                | GeometryKind::Fillet { .. }
                | GeometryKind::Mirror { .. }) => {
                    changed |= Self::ui_advanced_geometry_fields(ui, pal, kind, &params);
                }
                GeometryKind::Imported { source, triangles, scale } => {
                    ui.label(RichText::new(format!("来源文件: {source}")).size(12.0).color(pal.text));
                    ui.label(RichText::new(format!("三角形数量: {}", triangles.len())).size(12.0).color(pal.text_muted));
                    changed |= expr_field(ui, pal, "缩放因子 (scale)", "g_imp_scale", scale, &params, None, "-", 1.0, "");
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
        let mesh_editable = !self.solving && !self.gmsh_running && self.frame_export.is_none();
        ui.horizontal_wrapped(|ui| {
            for ord in crate::model::ElementOrder::ALL {
                if pill_button(ui, pal, ord.label(), self.project.mesh.element_order == ord, mesh_editable).clicked() {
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
                    if ui.add_enabled(mesh_editable, egui::Slider::new(&mut fac, 0.25..=2.0).fixed_decimals(2).suffix("x")).changed() {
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
        self.settings_local_sizing_and_curvature(ui, pal);

        ui.add_space(6.0);
        section_title(ui, pal, "外部网格 / CAD 导入 (.msh / .stl)");
        let mut import_clicked = false;
        let mut clear_clicked = false;
        ui.horizontal(|ui| {
            if ui.add_enabled(mesh_editable, egui::Button::new("导入外部网格…")).clicked() {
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

            self.settings_mesh_quality(ui, pal);
        } else {
            hint_card(ui, pal, "尚未生成网格。点击“生成网格”后，将按当前几何与预设生成 3D 四面体网格，并在图形视口叠加显示线框。");
        }
        ui.add_space(2.0);
        hint_card(ui, pal, "网格类型：长方体采用结构化 Kuhn 四面体剖分；圆柱与球体采用贴体网格；导入 STL/OBJ 采用体素化四面体剖分。求解时会在后台按当前参数重建网格。");
    }

    fn settings_local_sizing_and_curvature(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        use crate::model::{
            LocalSizeRule, LocalSizeTarget, MAX_CURVATURE_ELEMENTS_PER_2PI, MAX_LOCAL_SIZE_RULES,
            MIN_CURVATURE_ELEMENTS_PER_2PI,
        };
        use crate::topology::EntityDim;

        section_title(ui, pal, "局部尺寸场控制（面 / 边 / 点 / 命名选择）");
        let mut sizing_changed = false;
        let editable = !self.solving && !self.gmsh_running && self.frame_export.is_none();
        let non_domain_sels: Vec<(String, String, EntityDim)> = if self.project.mesh.local_size_rules.is_empty() {
            Vec::new()
        } else {
            self.project
                .named_selections
                .iter()
                .filter(|ns| ns.dim != EntityDim::Domain)
                .map(|ns| (ns.id.clone(), ns.name.clone(), ns.dim))
                .collect()
        };

        card(ui, pal, |ui| {
            let can_add = self.project.mesh.local_size_rules.len() < MAX_LOCAL_SIZE_RULES;
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(can_add && editable, egui::Button::new("+ 添加局部尺寸规则"))
                    .clicked()
                {
                    let new_id = self.project.mesh.next_local_size_rule_id();
                    let idx = self.project.mesh.local_size_rules.len() + 1;
                    self.project.mesh.local_size_rules.push(LocalSizeRule {
                        id: new_id,
                        name: format!("局部加密 {idx}"),
                        enabled: true,
                        target: LocalSizeTarget::Entity {
                            dim: EntityDim::Face,
                            entity_id: 1,
                        },
                        h_min: 0.005,
                        dist_max: 0.02,
                    });
                    sizing_changed = true;
                }
                ui.label(
                    RichText::new(format!(
                        "{} / {} 条",
                        self.project.mesh.local_size_rules.len(),
                        MAX_LOCAL_SIZE_RULES
                    ))
                    .size(11.0)
                    .color(pal.text_faint),
                );
            });

            let mut remove_idx: Option<usize> = None;
            ui.add_enabled_ui(editable, |ui| {
                for (idx, rule) in self.project.mesh.local_size_rules.iter_mut().enumerate() {
                    ui.add_space(4.0);
                    egui::Frame::new()
                        .fill(pal.panel_bg)
                        .corner_radius(4.0)
                        .inner_margin(egui::Margin::same(6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                if ui.checkbox(&mut rule.enabled, "").changed() {
                                    sizing_changed = true;
                                }
                                // Pure display label: editing name must not invalidate mesh or solved results.
                                ui.add(egui::TextEdit::singleline(&mut rule.name).desired_width(130.0));
                                if ui
                                    .add(egui::Button::new("✕").small())
                                    .on_hover_text("删除此局部尺寸规则")
                                    .clicked()
                                {
                                    remove_idx = Some(idx);
                                }
                            });

                            let is_ns = matches!(rule.target, LocalSizeTarget::NamedSelection { .. });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("目标类型").size(11.0).color(pal.text_muted));
                                if ui.selectable_label(!is_ns, "实体 ID").clicked() && is_ns {
                                    rule.target = LocalSizeTarget::Entity {
                                        dim: EntityDim::Face,
                                        entity_id: 1,
                                    };
                                    sizing_changed = true;
                                }
                                let ns_resp = ui
                                    .add_enabled(
                                        is_ns || !non_domain_sels.is_empty(),
                                        egui::Button::selectable(is_ns, "命名选择"),
                                    )
                                    .on_disabled_hover_text("请先创建至少一个面/边/点命名选择集");
                                if ns_resp.clicked() && !is_ns {
                                    if let Some((default_sid, _, _)) = non_domain_sels.first() {
                                        rule.target = LocalSizeTarget::NamedSelection {
                                            selection_id: default_sid.clone(),
                                        };
                                        sizing_changed = true;
                                    }
                                }
                            });

                            match &mut rule.target {
                                LocalSizeTarget::Entity { dim, entity_id } => {
                                    ui.horizontal(|ui| {
                                        egui::ComboBox::from_id_salt(("lsr_dim", rule.id.as_str(), idx))
                                            .selected_text(dim.label())
                                            .width(86.0)
                                            .show_ui(ui, |ui| {
                                                for cand in [EntityDim::Face, EntityDim::Edge, EntityDim::Vertex] {
                                                    if ui.selectable_value(dim, cand, cand.label()).changed() {
                                                        sizing_changed = true;
                                                    }
                                                }
                                            });
                                        ui.label(RichText::new("ID").size(11.0).color(pal.text_muted));
                                        if ui
                                            .add(egui::DragValue::new(entity_id).range(1..=100_000).speed(1))
                                            .changed()
                                        {
                                            sizing_changed = true;
                                        }
                                    });
                                }
                                LocalSizeTarget::NamedSelection { selection_id } => {
                                    let selected_label = non_domain_sels
                                        .iter()
                                        .find(|(id, _, _)| id == selection_id)
                                        .map_or_else(
                                            || {
                                                if selection_id.is_empty() {
                                                    "请选择命名选择集…".to_owned()
                                                } else {
                                                    format!("⚠ 已失效: {selection_id}")
                                                }
                                            },
                                            |(_, name, dim)| format!("{} ({})", name, dim.label()),
                                        );
                                    egui::ComboBox::from_id_salt(("lsr_ns", rule.id.as_str(), idx))
                                        .selected_text(selected_label)
                                        .width(200.0)
                                        .show_ui(ui, |ui| {
                                            for (sid, sname, sdim) in &non_domain_sels {
                                                let lbl = format!("{} ({})", sname, sdim.label());
                                                if ui.selectable_value(selection_id, sid.clone(), lbl).changed() {
                                                    sizing_changed = true;
                                                }
                                            }
                                        });
                                    if !selection_id.is_empty()
                                        && !non_domain_sels.iter().any(|(id, _, _)| id == selection_id)
                                    {
                                        ui.label(
                                            RichText::new("所绑定的命名选择集已不存在，请重新选择或禁用此规则。")
                                                .size(10.5)
                                                .color(pal.error),
                                        );
                                    }
                                }
                            }

                            ui.horizontal(|ui| {
                                ui.label(RichText::new("h_min [m]").size(11.0).color(pal.text_muted));
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut rule.h_min)
                                            .range(1e-5..=10.0)
                                            .speed(0.0005)
                                            .max_decimals(5),
                                    )
                                    .changed()
                                {
                                    sizing_changed = true;
                                }
                                ui.label(RichText::new("过渡半径 [m]").size(11.0).color(pal.text_muted));
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut rule.dist_max)
                                            .range(1e-5..=100.0)
                                            .speed(0.001)
                                            .max_decimals(5),
                                    )
                                    .changed()
                                {
                                    sizing_changed = true;
                                }
                            });
                        });
                }
            });
            if let Some(rm) = remove_idx {
                self.project.mesh.local_size_rules.remove(rm);
                sizing_changed = true;
            }
            if self.project.mesh.local_size_rules.is_empty() {
                ui.label(
                    RichText::new("暂无局部尺寸规则。可绑定面/边/点或命名选择集，在内置 LEB 网格器与 Gmsh 管线中统一生效。")
                        .size(11.0)
                        .color(pal.text_faint),
                );
            }
        });

        ui.add_space(6.0);
        section_title(ui, pal, "曲率自适应加密");
        card(ui, pal, |ui| {
            ui.add_enabled_ui(editable, |ui| {
                let cr = &mut self.project.mesh.curvature_refinement;
                if ui.checkbox(&mut cr.enabled, "启用曲率自适应加密（曲面按曲率自动加密）").changed() {
                    sizing_changed = true;
                }
                if cr.enabled {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("每 2π 弧度单元数").size(11.5).color(pal.text_muted));
                        if ui
                            .add(
                                egui::DragValue::new(&mut cr.elements_per_2pi)
                                    .range(MIN_CURVATURE_ELEMENTS_PER_2PI..=MAX_CURVATURE_ELEMENTS_PER_2PI)
                                    .speed(1),
                            )
                            .changed()
                        {
                            sizing_changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("最小尺寸下限 [m]").size(11.5).color(pal.text_muted));
                        if ui
                            .add(
                                egui::DragValue::new(&mut cr.min_size)
                                    .range(1e-5..=10.0)
                                    .speed(0.0005)
                                    .max_decimals(5),
                            )
                            .changed()
                        {
                            sizing_changed = true;
                        }
                    });
                }
            });
        });

        if let Err(err) = self
            .project
            .mesh
            .validate_local_sizing(&self.project.named_selections)
        {
            ui.add_space(2.0);
            ui.label(RichText::new(format!("⚠ 尺寸场配置无效：{err}")).size(11.0).color(pal.error));
        }

        if sizing_changed {
            if self.mesh.is_some() {
                self.mesh_stale = true;
            }
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    fn settings_mesh_quality(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let Some(mesh) = self.mesh.clone() else { return };
        let report = self.mesh_quality.ensure_report(&mesh);

        ui.add_space(6.0);
        section_title(ui, pal, "网格质量诊断");
        card(ui, pal, |ui| {
            Self::paint_mesh_quality_summary(ui, pal, &report);
            ui.add_space(6.0);
            let mut scene_changed = self.paint_mesh_quality_metric_histogram(ui, pal, &report);
            ui.add_space(6.0);
            scene_changed |= self.paint_mesh_quality_viewport_controls(ui, pal, &report);
            if scene_changed {
                self.scene_rev = self.scene_rev.wrapping_add(1);
            }
        });
    }

    fn paint_mesh_quality_summary(
        ui: &mut egui::Ui,
        pal: &Palette,
        report: &crate::mesh_quality::MeshQualityReport,
    ) {
        use crate::mesh_quality::{QualityHealth, QualityMetric};

        let (health_col, health_txt) = match report.health {
            QualityHealth::Good => (pal.success, report.health.label_zh()),
            QualityHealth::Warning => (pal.warning, report.health.label_zh()),
            QualityHealth::Critical => (pal.error, report.health.label_zh()),
        };
        let bad_count = report.degenerate_count + report.inverted_count;
        ui.horizontal(|ui| {
            ui.label(RichText::new("健康状态").size(12.0).color(pal.text_muted));
            ui.label(RichText::new(health_txt).size(12.0).strong().color(health_col));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("退化 {} · 翻转 {}", report.degenerate_count, report.inverted_count))
                        .size(11.0)
                        .color(if bad_count > 0 { pal.error } else { pal.text_muted }),
                );
            });
        });

        if !report.warnings.is_empty() {
            ui.add_space(4.0);
            let warn_col = if report.health == QualityHealth::Critical {
                pal.error
            } else {
                pal.warning
            };
            egui::Frame::new()
                .fill(warn_col.gamma_multiply(0.12))
                .stroke(egui::Stroke::new(1.0, warn_col.gamma_multiply(0.55)))
                .corner_radius(egui::CornerRadius::same(5))
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    for w in &report.warnings {
                        ui.label(RichText::new(format!("⚠ {w}")).size(11.0).color(warn_col));
                    }
                });
        }

        ui.add_space(5.0);
        let fmt_stat = |v: f64, dec: usize| -> String {
            if v.is_finite() {
                format!("{v:.dec$}")
            } else {
                "∞".to_owned()
            }
        };
        egui::Grid::new("mesh_quality_stats_grid")
            .num_columns(6)
            .spacing(Vec2::new(8.0, 3.0))
            .striped(true)
            .show(ui, |ui| {
                for h in ["指标", "Min", "P5", "Mean", "P95", "Max"] {
                    ui.label(RichText::new(h).size(11.0).strong().color(pal.text_muted));
                }
                ui.end_row();
                for m in QualityMetric::ALL {
                    let s = report.stats(m);
                    let dec = if matches!(m, QualityMetric::AspectRatio) { 2 } else { 3 };
                    ui.label(RichText::new(m.short_label()).size(11.0).color(pal.text));
                    ui.label(RichText::new(fmt_stat(s.min, dec)).size(11.0).color(pal.text));
                    ui.label(RichText::new(fmt_stat(s.p5, dec)).size(11.0).color(pal.text_muted));
                    ui.label(RichText::new(fmt_stat(s.mean, dec)).size(11.0).color(pal.text));
                    ui.label(RichText::new(fmt_stat(s.p95, dec)).size(11.0).color(pal.text_muted));
                    ui.label(RichText::new(fmt_stat(s.max, dec)).size(11.0).color(pal.text));
                    ui.end_row();
                }
            });
    }

    fn paint_mesh_quality_metric_histogram(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        report: &crate::mesh_quality::MeshQualityReport,
    ) -> bool {
        use crate::mesh_quality::{QualityMetric, HISTOGRAM_BINS};

        let mut scene_changed = false;
        ui.label(RichText::new("3D 质量云图与直方图指标").size(11.5).color(pal.text_muted));
        ui.horizontal_wrapped(|ui| {
            for m in QualityMetric::ALL {
                if pill_button(ui, pal, m.short_label(), self.mesh_quality.metric == m, true).clicked()
                    && self.mesh_quality.metric != m
                {
                    self.mesh_quality.metric = m;
                    self.mesh_quality.filter_threshold = m.default_filter_threshold();
                    self.mesh_quality.filter_below = m.default_filter_below();
                    scene_changed = true;
                }
            }
        });

        let active_stats = report.stats(self.mesh_quality.metric);
        let max_bin = (*active_stats.histogram.iter().max().unwrap_or(&1)).max(1) as f32;
        let hist_h = 56.0;
        let (hist_rect, _) = ui.allocate_exact_size(
            Vec2::new(ui.available_width().max(120.0), hist_h + 16.0),
            egui::Sense::hover(),
        );
        let painter = ui.painter_at(hist_rect);
        let bar_area = Rect::from_min_max(
            hist_rect.min,
            Pos2::new(hist_rect.max.x, hist_rect.max.y - 16.0),
        );
        let bin_w = bar_area.width() / HISTOGRAM_BINS as f32;
        for (i, &count) in active_stats.histogram.iter().enumerate() {
            let frac = count as f32 / max_bin;
            let bh = (frac * (bar_area.height() - 4.0)).max(if count > 0 { 2.0 } else { 0.0 });
            let r = Rect::from_min_max(
                Pos2::new(bar_area.left() + i as f32 * bin_w + 1.5, bar_area.bottom() - bh),
                Pos2::new(bar_area.left() + (i + 1) as f32 * bin_w - 1.5, bar_area.bottom()),
            );
            let col = if count == 0 {
                pal.stroke.gamma_multiply(0.4)
            } else {
                pal.accent
            };
            painter.rect_filled(r, egui::CornerRadius::same(2), col);
        }
        painter.line_segment(
            [bar_area.left_bottom(), bar_area.right_bottom()],
            egui::Stroke::new(1.0, pal.stroke_strong),
        );
        painter.text(
            Pos2::new(hist_rect.left() + 2.0, hist_rect.bottom() - 2.0),
            egui::Align2::LEFT_BOTTOM,
            format!("{:.2}", active_stats.bin_edges[0]),
            egui::FontId::proportional(9.5),
            pal.text_faint,
        );
        painter.text(
            Pos2::new(hist_rect.right() - 2.0, hist_rect.bottom() - 2.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("{:.2}", active_stats.bin_edges[HISTOGRAM_BINS]),
            egui::FontId::proportional(9.5),
            pal.text_faint,
        );

        let worst = report.worst_indices(self.mesh_quality.metric);
        if !worst.is_empty() {
            let list: Vec<String> = worst.iter().take(5).map(|i| format!("#{i}")).collect();
            ui.label(
                RichText::new(format!("最差单元索引: {}", list.join(", ")))
                    .size(10.5)
                    .color(pal.text_faint),
            );
        }
        scene_changed
    }

    fn paint_mesh_quality_viewport_controls(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        report: &crate::mesh_quality::MeshQualityReport,
    ) -> bool {
        let mut scene_changed = false;
        if ui
            .checkbox(&mut self.mesh_quality.view_enabled, "在 3D 视口显示质量云图")
            .changed()
        {
            if self.mesh_quality.view_enabled && self.solution_active() {
                self.project.results.mode = crate::model::DisplayMode::Geometry;
            }
            scene_changed = true;
        }
        if ui
            .checkbox(&mut self.mesh_quality.filter_enabled, "按阈值过滤显示劣质四面体（含内部单元）")
            .changed()
        {
            if self.mesh_quality.filter_enabled {
                self.mesh_quality.view_enabled = true;
                if self.solution_active() {
                    self.project.results.mode = crate::model::DisplayMode::Geometry;
                }
            }
            scene_changed = true;
        }
        if !self.mesh_quality.filter_enabled {
            return scene_changed;
        }
        ui.horizontal(|ui| {
            let op_lbl = if self.mesh_quality.filter_below { "≤" } else { "≥" };
            if ui
                .small_button(op_lbl)
                .on_hover_text("切换过滤方向（≤ 或 ≥）")
                .clicked()
            {
                self.mesh_quality.filter_below = !self.mesh_quality.filter_below;
                scene_changed = true;
            }
            let range = self.mesh_quality.metric.slider_range();
            if ui
                .add(
                    egui::Slider::new(&mut self.mesh_quality.filter_threshold, range)
                        .fixed_decimals(2),
                )
                .changed()
            {
                scene_changed = true;
            }
        });
        ui.horizontal(|ui| {
            if ui
                .checkbox(&mut self.mesh_quality.outer_wireframe, "保留外表面线框参照")
                .changed()
            {
                scene_changed = true;
            }
            let matched = report.count_filtered_tets(
                self.mesh_quality.metric,
                self.mesh_quality.filter_threshold,
                self.mesh_quality.filter_below,
            );
            ui.label(
                RichText::new(format!("匹配 {matched} / {} 个", report.tet_count))
                    .size(11.0)
                    .color(pal.text_muted),
            );
        });
        if ui.small_button("重置为推荐告警阈值").clicked() {
            self.mesh_quality.filter_threshold = self.mesh_quality.metric.default_filter_threshold();
            self.mesh_quality.filter_below = self.mesh_quality.metric.default_filter_below();
            scene_changed = true;
        }
        scene_changed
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
                if self.project.study.sweep_params.is_empty() {
                    let seed = crate::model::effective_sweep_specs(&self.project.study);
                    self.project.study.sweep_params = seed;
                }
                ui.horizontal(|ui| {
                    ui.label(RichText::new("组合模式").size(12.5).color(pal.text_muted));
                    let mode = &mut self.project.study.sweep_combine_mode;
                    ui.selectable_value(mode, crate::model::SweepCombineMode::Cartesian, "全组合 (Cartesian)");
                    ui.selectable_value(mode, crate::model::SweepCombineMode::Specified, "按行配对 (Specified)");
                });
                ui.add_space(4.0);
                let names: Vec<String> = self.project.parameters.iter().map(|p| p.name.clone()).collect();
                let mut remove_idx: Option<usize> = None;
                let mut edited = false;
                let row_count = self.project.study.sweep_params.len();
                for idx in 0..row_count {
                    ui.horizontal(|ui| {
                        let current = self.project.study.sweep_params[idx].parameter.clone();
                        egui::ComboBox::from_id_salt(("sweep_param_combo", idx))
                            .selected_text(if current.is_empty() { "选择参数".to_owned() } else { current.clone() })
                            .width(108.0)
                            .show_ui(ui, |ui| {
                                for name in &names {
                                    if ui.selectable_value(&mut self.project.study.sweep_params[idx].parameter, name.clone(), name).changed() {
                                        edited = true;
                                    }
                                }
                            });
                        let width = (ui.available_width() - 28.0).clamp(80.0, 175.0);
                        if expr_edit(ui, pal, ("sweep_values", idx), &mut self.project.study.sweep_params[idx].values, width).changed() {
                            edited = true;
                        }
                        let can_remove = row_count > 1;
                        if ui.add_enabled(can_remove, egui::Button::new("×").small()).on_hover_text("删除此参数行").clicked() {
                            remove_idx = Some(idx);
                        }
                    });
                    ui.add_space(2.0);
                }
                if let Some(i) = remove_idx {
                    self.project.study.sweep_params.remove(i);
                    edited = true;
                }
                ui.horizontal(|ui| {
                    if ui.small_button("+ 添加参数").clicked() {
                        let used: std::collections::HashSet<&str> = self
                            .project
                            .study
                            .sweep_params
                            .iter()
                            .map(|s| s.parameter.as_str())
                            .collect();
                        let next_name = names
                            .iter()
                            .find(|n| !used.contains(n.as_str()))
                            .cloned()
                            .or_else(|| names.first().cloned())
                            .unwrap_or_default();
                        let default_vals = self
                            .params
                            .get(&next_name)
                            .copied()
                            .map(|v| format!("{}, {}", fmt_smart(v), fmt_smart(if v == 0.0 { 1.0 } else { v * 2.0 })))
                            .unwrap_or_else(|| "1, 2".to_owned());
                        self.project.study.sweep_params.push(crate::model::SweepParamSpec {
                            parameter: next_name,
                            values: default_vals,
                        });
                        edited = true;
                    }
                });
                if edited {
                    crate::model::sync_legacy_sweep_fields(&mut self.project.study);
                }
                match crate::model::expand_sweep_combinations(&self.project.study, &self.params) {
                    Ok(combos) => {
                        let preview: Vec<String> = combos
                            .iter()
                            .take(4)
                            .map(|t| format!("({})", crate::model::format_param_tuple_label(t)))
                            .collect();
                        let more = if combos.len() > 4 { " …" } else { "" };
                        ui.label(
                            RichText::new(format!(
                                "= {} 个工况 (上限 {}): {}{}",
                                combos.len(),
                                crate::model::MAX_SWEEP_COMBINATIONS,
                                preview.join("  "),
                                more
                            ))
                            .size(11.5)
                            .color(pal.success),
                        );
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
            let solve_clicked = ui.add_enabled(!self.history_locked(), egui::Button::new(RichText::new("▶ 计算").strong())).clicked();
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
                if ui.add_enabled(!self.history_locked(), egui::Button::new("运行外部求解器")).clicked() {
                    self.start_external_solve(&ctx);
                }
            });
            ui.label(RichText::new("stdout 协议：PROGRESS <iter> <residual> [max_iter] · LOG <msg> · RESULT <file>。结果 JSON 至少包含 values[]（按节点顺序），可附带 field/unit/mesh。详见 external/PROTOCOL.md 与示例脚本。").size(11.0).color(pal.text_faint));
        });
    }
}


pub(super) fn example_solver_path() -> Option<std::path::PathBuf> {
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

pub(super) fn show_eval(text: &str, params: &HashMap<String, f64>) -> String {
    match eval_spatial(text, params, None) {
        Ok(v) => format!("{} m", fmt_smart(v)),
        Err(_) => "错误".to_owned(),
    }
}

pub(super) fn show_eval_unitless(text: &str, params: &HashMap<String, f64>) -> String {
    match eval_spatial(text, params, None) {
        Ok(v) => fmt_smart(v),
        Err(_) => "错误".to_owned(),
    }
}

pub(super) fn dataset_source_combo(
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

pub(super) fn v_title(v: ResultView) -> &'static str {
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

pub(super) fn format_prescribed_disp_summary(values: &[String; 3], mask: &[bool; 3]) -> String {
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
