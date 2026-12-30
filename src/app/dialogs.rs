//! Modal dialog windows (boolean, combine, mirror, scale, export, selection, split, array, query, measure, help).

use super::*;

impl WorkbenchApp {
    pub(super) fn ui_boolean_window(&mut self, ctx: &egui::Context) {
        if !self.show_boolean {
            return;
        }
        let n = self.project.geometry.len();
        if n < 2 {
            self.show_boolean = false;
            return;
        }
        self.boolean_a = self.boolean_a.min(n - 1);
        self.boolean_b = self.boolean_b.min(n - 1);
        if self.boolean_a == self.boolean_b {
            self.boolean_b = (self.boolean_a + 1) % n;
        }
        let names: Vec<String> = self
            .project
            .geometry
            .iter()
            .enumerate()
            .map(|(i, g)| format!("{}（域 {}）", g.name, i + 1))
            .collect();
        let mut open = self.show_boolean;
        let mut apply = false;
        let mut cancel = false;
        let diff_mat = self.project.geometry[self.boolean_a].material != self.project.geometry[self.boolean_b].material;
        egui::Window::new(format!("几何布尔运算 — {}", self.boolean_op.label()))
            .open(&mut open)
            .resizable(false)
            .default_width(360.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("运算类型:");
                    for op in [
                        crate::model::BooleanOp::Union,
                        crate::model::BooleanOp::Difference,
                        crate::model::BooleanOp::Intersection,
                    ] {
                        ui.selectable_value(&mut self.boolean_op, op, format!("{} ({})", op.label(), op.symbol()));
                    }
                });
                ui.add_space(4.0);
                egui::Grid::new("boolean_grid").num_columns(2).spacing(Vec2::new(8.0, 6.0)).show(ui, |ui| {
                    ui.label(if self.boolean_op == crate::model::BooleanOp::Difference { "目标对象 A（被减）:" } else { "对象 A:" });
                    egui::ComboBox::from_id_salt("boolean_a_combo")
                        .selected_text(&names[self.boolean_a])
                        .width(210.0)
                        .show_ui(ui, |ui| {
                            for (i, label) in names.iter().enumerate() {
                                ui.selectable_value(&mut self.boolean_a, i, label);
                            }
                        });
                    ui.end_row();

                    ui.label(if self.boolean_op == crate::model::BooleanOp::Difference { "工具对象 B（减去）:" } else { "对象 B:" });
                    egui::ComboBox::from_id_salt("boolean_b_combo")
                        .selected_text(&names[self.boolean_b])
                        .width(210.0)
                        .show_ui(ui, |ui| {
                            for (i, label) in names.iter().enumerate() {
                                ui.selectable_value(&mut self.boolean_b, i, label);
                            }
                        });
                    ui.end_row();
                });
                ui.add_space(4.0);
                ui.checkbox(&mut self.boolean_keep_inputs, "保留输入对象（不删除原图元）");
                if self.boolean_a == self.boolean_b {
                    ui.colored_label(egui::Color32::from_rgb(200, 90, 40), "对象 A 与对象 B 不能相同。");
                } else if diff_mat && self.boolean_op == crate::model::BooleanOp::Union {
                    ui.colored_label(egui::Color32::from_rgb(190, 120, 30), "提示: 两对象材料不同，合并后将采用对象 A 的材料；如需多材料域请用“形成联合体”。");
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let valid = self.boolean_a != self.boolean_b;
                    if ui.add_enabled(valid, egui::Button::new("执行布尔运算")).clicked() {
                        apply = true;
                    }
                    if ui.button("取消").clicked() {
                        cancel = true;
                    }
                });
            });
        self.show_boolean = open && !apply && !cancel;
        if apply {
            self.action_apply_boolean();
        }
    }

    pub(super) fn ui_combine_window(&mut self, ctx: &egui::Context) {
        if !self.show_combine {
            return;
        }
        let n = self.project.geometry.len();
        if n < 2 {
            self.show_combine = false;
            return;
        }
        if self.combine_selected.len() != n {
            self.combine_selected = vec![true; n];
        }
        let labels: Vec<String> = self
            .project
            .geometry
            .iter()
            .enumerate()
            .map(|(i, g)| format!("{}（域 {} · {}）", g.name, i + 1, g.kind.kind_label()))
            .collect();
        let mut open = self.show_combine;
        let mut apply = false;
        let mut cancel = false;
        let selected_mats: std::collections::HashSet<usize> = self
            .combine_selected
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s && i < n).then_some(self.project.geometry[i].material))
            .collect();
        egui::Window::new("组合几何对象")
            .open(&mut open)
            .resizable(false)
            .default_width(340.0)
            .show(ctx, |ui| {
                ui.label("勾选要合并为单一复合体的几何对象（至少 2 个）：");
                ui.add_space(4.0);
                for (i, label) in labels.iter().enumerate() {
                    ui.checkbox(&mut self.combine_selected[i], label);
                }
                ui.add_space(4.0);
                ui.checkbox(&mut self.combine_keep_inputs, "保留输入对象（不删除原图元）");
                if selected_mats.len() > 1 {
                    ui.colored_label(egui::Color32::from_rgb(190, 120, 30), "提示: 选中对象包含不同材料，组合后将采用首个对象的材料。");
                }
                let count = self.combine_selected.iter().filter(|&&b| b).count();
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.add_enabled(count >= 2, egui::Button::new(format!("组合选中的 {count} 个对象"))).clicked() {
                        apply = true;
                    }
                    if ui.button("取消").clicked() {
                        cancel = true;
                    }
                });
            });
        self.show_combine = open && !apply && !cancel;
        if apply {
            self.action_apply_combine();
        }
    }

    pub(super) fn ui_mirror_window(&mut self, ctx: &egui::Context) {
        if !self.show_mirror {
            return;
        }
        let mut open = self.show_mirror;
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let pal = self.pal;
        let target = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => {
                format!("{}（域 {}）", self.project.geometry[i].name, i + 1)
            }
            _ => "（未选中几何图元，请先在模型树中点击一个图元）".to_owned(),
        };
        egui::Window::new("镜像")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(320.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("镜像").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 镜像 · 把选中的图元关于经过原点的坐标平面镜像，生成一个新副本").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.label(RichText::new(format!("目标：{target}")).size(12.0).color(pal.text));
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    for (i, label) in ["关于 X = 0 平面", "关于 Y = 0 平面", "关于 Z = 0 平面"].iter().enumerate() {
                        ui.selectable_value(&mut self.mirror_axis, i, *label);
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("生成镜像").clicked() {
                        apply_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if apply_clicked {
            let axis = self.mirror_axis;
            self.action_mirror(axis);
            open = false;
        }
        self.show_mirror = open;
    }

    pub(super) fn ui_scale_window(&mut self, ctx: &egui::Context) {
        if !self.show_scale {
            return;
        }
        let mut open = self.show_scale;
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let pal = self.pal;
        let target = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => {
                format!("{}（域 {}）", self.project.geometry[i].name, i + 1)
            }
            _ => "（未选中几何图元，请先在模型树中点击一个图元）".to_owned(),
        };
        egui::Window::new("缩放")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(320.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("缩放").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 缩放 · 把选中的图元按缩放因子（可为参数表达式）关于原点缩放，生成一个新副本").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.label(RichText::new(format!("目标：{target}")).size(12.0).color(pal.text));
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("缩放因子").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.scale_factor)
                            .id_salt("scale_factor")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(90.0)
                            .hint_text("例如 0.5 或 L/2")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    let f = self.scale_factor.trim();
                    let val = crate::expr::eval(f, &self.params);
                    let txt = match &val {
                        Ok(v) if *v > 0.0 => format!("= {}", fmt_expr_num(*v)),
                        Ok(_) => "必须为正".to_owned(),
                        Err(_) => "表达式错误".to_owned(),
                    };
                    ui.label(RichText::new(txt).size(11.5).color(if val.map(|v| v > 0.0).unwrap_or(false) { pal.success } else { pal.error }));
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("生成缩放副本").clicked() {
                        apply_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if apply_clicked {
            let f = self.scale_factor.clone();
            self.action_scale(&f);
            open = false;
        }
        self.show_scale = open;
    }

    pub(super) fn build_elmer_options(&self) -> Result<crate::sif::ElmerExportOptions, String> {
        let resolved = self.elmer_mode.resolve(self.project.physics.kind);
        let time = if self.elmer_transient && resolved.supports_transient() {
            let dt = crate::expr::eval(self.elmer_dt.trim(), &self.params)
                .map_err(|e| format!("时间步长 Δt 解析失败: {e}"))?;
            let steps: u32 = self
                .elmer_steps
                .trim()
                .parse()
                .map_err(|_| "瞬态总步数必须为正整数".to_owned())?;
            let out_iv: u32 = self
                .elmer_out_interval
                .trim()
                .parse()
                .map_err(|_| "瞬态输出间隔必须为正整数".to_owned())?;
            crate::sif::ElmerTimeMode::Transient {
                timestep_size: dt,
                timestep_intervals: steps,
                output_interval: out_iv,
                bdf_order: self.elmer_bdf_order,
            }
        } else {
            crate::sif::ElmerTimeMode::SteadyState
        };
        let opts = crate::sif::ElmerExportOptions {
            mode: self.elmer_mode,
            time,
        };
        opts.validate(self.project.physics.kind)?;
        Ok(opts)
    }

    pub(super) fn ui_export_window(&mut self, ctx: &egui::Context) {
        if !self.show_export {
            return;
        }
        let mut open = self.show_export;
        let mut close_clicked = false;
        let mut export_clicked = false;
        let mut solve_clicked = false;
        let mut cancel_clicked = false;
        let pal = self.pal;
        let has_mesh = self.mesh.is_some();
        let solving = self.solving;
        let elmer_solver = crate::sif::find_elmer_solver_with_override(&self.elmer_bin);
        let has_elmer = elmer_solver.is_ok();
        egui::Window::new("导出 / 运行 Elmer")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(480.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("Elmer 多物理场求解器").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 外部求解器 · 写出 case.sif、ELMERSOLVER_STARTINFO 与 mesh/ 原生网格，支持传热、静电场、静电流场与焦耳热多物理场耦合（含稳态/瞬态 BDF 与 Mortar BC）").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("工作目录").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.export_dir)
                            .id_salt("export_dir")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(240.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("物理场模式").size(12.5).color(pal.text_muted));
                    egui::ComboBox::from_id_salt("elmer_physics_mode")
                        .selected_text(self.elmer_mode.label())
                        .width(260.0)
                        .show_ui(ui, |ui| {
                            for m in crate::sif::ElmerPhysicsMode::ALL {
                                ui.selectable_value(&mut self.elmer_mode, m, m.label());
                            }
                        });
                });
                let resolved_mode = self.elmer_mode.resolve(self.project.physics.kind);
                if resolved_mode == crate::sif::ResolvedElmerPhysics::JouleHeating {
                    ui.label(
                        RichText::new("焦耳热耦合：同时导出静电流场边界（接地/固定电势/法向电流密度）与热学边界（温度/热通量/对流），使用材料电导率 σ 与热物性。")
                            .size(11.0)
                            .color(pal.text_muted),
                    );
                }
                if resolved_mode.supports_transient() {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("时间模式").size(12.5).color(pal.text_muted));
                        ui.selectable_value(&mut self.elmer_transient, false, "稳态 (Steady state)");
                        ui.selectable_value(&mut self.elmer_transient, true, "瞬态 (Transient BDF)");
                    });
                    if self.elmer_transient {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Δt [s]").size(11.5).color(pal.text_muted));
                            ui.add(
                                egui::TextEdit::singleline(&mut self.elmer_dt)
                                    .id_salt("elmer_dt")
                                    .font(egui::FontId::monospace(11.5))
                                    .desired_width(64.0)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                            ui.label(RichText::new("步数").size(11.5).color(pal.text_muted));
                            ui.add(
                                egui::TextEdit::singleline(&mut self.elmer_steps)
                                    .id_salt("elmer_steps")
                                    .font(egui::FontId::monospace(11.5))
                                    .desired_width(48.0)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                            ui.label(RichText::new("输出间隔").size(11.5).color(pal.text_muted));
                            ui.add(
                                egui::TextEdit::singleline(&mut self.elmer_out_interval)
                                    .id_salt("elmer_out_iv")
                                    .font(egui::FontId::monospace(11.5))
                                    .desired_width(40.0)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                            ui.label(RichText::new("BDF").size(11.5).color(pal.text_muted));
                            for order in 1..=5 {
                                ui.selectable_value(&mut self.elmer_bdf_order, order, order.to_string());
                            }
                        });
                    }
                }
                if !has_mesh {
                    ui.add_space(4.0);
                    ui.label(RichText::new("当前没有网格：请先生成网格再导出或求解。").size(11.5).color(pal.error));
                }
                match &elmer_solver {
                    Ok(p) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(format!("已找到 ElmerSolver: {p}")).size(11.5).color(pal.success));
                    }
                    Err(e) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(e).size(11.5).color(pal.text_muted));
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(has_mesh && has_elmer && !solving, egui::Button::new("用 Elmer 求解"))
                        .clicked()
                    {
                        solve_clicked = true;
                    }
                    if solving && ui.button("停止求解").clicked() {
                        cancel_clicked = true;
                    }
                    if ui.add_enabled(has_mesh, egui::Button::new("仅导出")).clicked() {
                        export_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                if !self.export_log.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("导出结果").size(12.0).strong().color(pal.text));
                    for line in &self.export_log {
                        ui.label(RichText::new(line).font(egui::FontId::monospace(11.0)).color(pal.text_muted));
                    }
                }
            });
        if close_clicked {
            open = false;
        }
        if cancel_clicked {
            self.action_cancel_solve();
        }
        if solve_clicked {
            open = false;
            self.start_elmer_solve(ctx);
        }
        if export_clicked {
            let dir = self.export_dir.trim().to_owned();
            match &self.mesh {
                Some(mesh) => {
                    let out = std::path::Path::new(&dir);
                    match self.build_elmer_options().and_then(|opts| {
                        crate::sif::write_elmer_case_with_options(
                            &self.project,
                            &self.params,
                            mesh,
                            out,
                            &opts,
                        )
                    }) {
                        Ok(sif) => {
                            let mut lines = vec![format!("已写出 {}", sif.display())];
                            for f in [
                                "ELMERSOLVER_STARTINFO",
                                "mesh/mesh.header",
                                "mesh/mesh.nodes",
                                "mesh/mesh.elements",
                                "mesh/mesh.boundary",
                                "mesh/mesh.names",
                            ] {
                                lines.push(format!("  {f}"));
                            }
                            if let Some(vtu) = crate::sif::find_latest_vtu(out, "case")
                                .or_else(|| crate::sif::find_latest_vtu(&out.join("mesh"), "case"))
                            {
                                lines.push(format!("已存在 VTU 结果: {}", vtu.display()));
                            }
                            self.push_log(LogLevel::Success, format!("已导出 Elmer 案例到 {dir}"));
                            self.export_log = lines;
                        }
                        Err(e) => {
                            self.push_log(LogLevel::Error, format!("Elmer 导出失败: {e}"));
                            self.export_log = vec![format!("导出失败: {e}")];
                        }
                    }
                }
                None => {
                    self.export_log = vec!["当前没有网格，无法导出。".to_owned()];
                }
            }
        }
        self.show_export = open;
    }

    pub(super) fn ui_box_selection_window(&mut self, ctx: &egui::Context) {
        if !self.show_box_selection {
            return;
        }
        let mut open = self.show_box_selection;
        let mut close_clicked = false;
        let mut add_clicked = false;
        let pal = self.pal;
        let mono = egui::FontId::monospace(12.5);
        egui::Window::new("框选择")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("框选择").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 框选择 · 用空间包围盒选择边界；几何重建（分割 / 阵列 / 镜像 / 缩放）后按位置重新解析边界号").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("名称").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.sel_name)
                            .id_salt("sel_name")
                            .font(mono.clone())
                            .desired_width(90.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                for (row, label) in ["最小 corner", "最大 corner"].iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(*label).size(12.0).color(pal.text_muted));
                        let vals = if row == 0 { &mut self.sel_min } else { &mut self.sel_max };
                        for (axis, name) in ["X", "Y", "Z"].iter().enumerate() {
                            ui.label(RichText::new(*name).size(11.5).color(pal.text_faint));
                            ui.add(
                                egui::TextEdit::singleline(&mut vals[axis])
                                    .id_salt(format!("sel_{row}_{axis}"))
                                    .font(mono.clone())
                                    .desired_width(70.0)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                        }
                    });
                }
                ui.add_space(4.0);
                let ok = (0..3).all(|i| {
                    crate::expr::eval(&self.sel_min[i], &self.params).is_ok()
                        && crate::expr::eval(&self.sel_max[i], &self.params).is_ok()
                });
                ui.label(
                    RichText::new(if ok { "边界表达式可用" } else { "边界表达式无法求值" })
                        .size(11.5)
                        .color(if ok { pal.success } else { pal.error }),
                );
                if let Some(scene) = &self.preview {
                    let probe = BoxSelectionDef {
                        name: self.sel_name.trim().to_owned(),
                        min: self.sel_min.clone(),
                        max: self.sel_max.clone(),
                        kind: HeatBcKind::Temperature,
                        value: "0".into(),
                        h: "0".into(),
                        t_inf: "0".into(),
                    };
                    match probe.resolve_boundary(scene, &self.params) {
                        Some(id) => ui.label(RichText::new(format!("将解析到边界 #{id}")).size(11.5).color(pal.text_muted)),
                        None => ui.label(RichText::new("该范围内没有边界").size(11.5).color(pal.text_muted)),
                    };
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("添加选择集").clicked() {
                        add_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                if !self.project.box_selections.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("已有选择集").size(12.0).strong().color(pal.text));
                    let mut remove: Option<usize> = None;
                    egui::Grid::new("box_sel_grid").num_columns(4).spacing([10.0, 4.0]).show(ui, |ui| {
                        for (i, s) in self.project.box_selections.iter().enumerate() {
                            ui.label(RichText::new(&s.name).size(12.0).font(mono.clone()).color(pal.text));
                            let bound = self
                                .project
                                .physics
                                .heat
                                .boundaries
                                .iter()
                                .find(|b| b.selection.as_deref() == Some(s.name.as_str()))
                                .map(|b| b.boundary);
                            ui.label(RichText::new(format!("边界 #{}", bound.unwrap_or(0))).size(12.0).color(pal.text_muted));
                            ui.label(RichText::new(if s.value.trim() == "0" { "温度" } else { "自定义" }).size(11.5).color(pal.text_faint));
                            if ui.button("删除").clicked() {
                                remove = Some(i);
                            }
                            ui.end_row();
                        }
                    });
                    if let Some(i) = remove {
                        self.project.box_selections.remove(i);
                    }
                }
            });
        if close_clicked {
            open = false;
        }
        if add_clicked {
            let name = self.sel_name.trim();
            if name.is_empty() {
                self.push_log(LogLevel::Warn, "框选择: 名称不能为空。".to_owned());
            } else if self.project.box_selections.iter().any(|s| s.name == name) {
                self.push_log(LogLevel::Warn, format!("框选择: 已存在同名选择集 {name}。"));
            } else if !(0..3).all(|i| {
                crate::expr::eval(&self.sel_min[i], &self.params).is_ok()
                    && crate::expr::eval(&self.sel_max[i], &self.params).is_ok()
            }) {
                self.push_log(LogLevel::Warn, "框选择: 角点表达式无法求值。".to_owned());
            } else {
                let sel = BoxSelectionDef {
                    name: name.to_owned(),
                    min: self.sel_min.clone(),
                    max: self.sel_max.clone(),
                    kind: HeatBcKind::Temperature,
                    value: "T_base".into(),
                    h: "h_conv".into(),
                    t_inf: "T_amb".into(),
                };
                let id = self.project.next_bc_id();
                let bc = sel.to_heat_bc(id);
                self.project.physics.heat.boundaries.push(bc);
                self.project.box_selections.push(sel);
                self.push_log(
                    LogLevel::Success,
                    format!("框选择: 已添加 {name}（边界条件 #{id}），几何重建时会自动重新解析边界号"),
                );
            }
        }
        self.show_box_selection = open;
    }

    pub(super) fn ui_split_window(&mut self, ctx: &egui::Context) {
        if !self.show_split {
            return;
        }
        let mut open = self.show_split;
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let pal = self.pal;
        let (target, axial_only_label) = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => {
                let g = &self.project.geometry[i];
                match &g.kind {
                    GeometryKind::Box { .. } => (format!("{}（域 {}，支持 X/Y/Z 三向分割）", g.name, i + 1), None),
                    GeometryKind::Cylinder { .. } => (format!("{}（域 {}，支持 Z 轴向分段）", g.name, i + 1), Some("轴向分段 (Z)")),
                    GeometryKind::Extrude2D { plane, .. } => {
                        let (axis_lbl, ctrl_lbl) = match plane {
                            crate::model::WorkPlane::XY => ("Z", "拉伸法向分段 (Z)"),
                            crate::model::WorkPlane::XZ => ("Y", "拉伸法向分段 (Y)"),
                            crate::model::WorkPlane::YZ => ("X", "拉伸法向分段 (X)"),
                        };
                        (format!("{}（域 {}，支持沿 {axis_lbl} 拉伸法向分段）", g.name, i + 1), Some(ctrl_lbl))
                    }
                    _ => (format!("{}（仅支持长方体、圆柱体与 2D 拉伸体分割）", g.name), None),
                }
            }
            _ => ("（未选中几何图元，请先在模型树中点击长方体、圆柱体或 2D 拉伸体）".to_owned(), None),
        };
        let mono = egui::FontId::monospace(12.5);
        egui::Window::new("分割")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(330.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("分割").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 分割 · 长方体支持三向分割，圆柱体与 2D 拉伸体支持沿轴向/拉伸法向分段，原图元被替换").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.label(RichText::new(format!("目标：{target}")).size(12.0).color(pal.text));
                ui.add_space(4.0);
                if let Some(axial_label) = axial_only_label {
                    let mut axial_n = self.split_nz.max(2);
                    egui::Grid::new("split_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                        ui.label(RichText::new(axial_label).size(12.5).color(pal.text_muted));
                        if ui
                            .add(egui::DragValue::new(&mut axial_n).range(2..=9).speed(0.1).prefix("").suffix(" 段"))
                            .changed()
                        {
                            self.split_nz = axial_n;
                        }
                        ui.end_row();
                    });
                } else {
                    egui::Grid::new("split_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                        for (label, n) in [
                            ("X 方向分段", &mut self.split_nx),
                            ("Y 方向分段", &mut self.split_ny),
                            ("Z 方向分段", &mut self.split_nz),
                        ] {
                            ui.label(RichText::new(label).size(12.5).color(pal.text_muted));
                            ui.add(egui::DragValue::new(n).range(1..=9).speed(0.1).prefix("").suffix(" 段"));
                            ui.end_row();
                        }
                    });
                }
                let total = if axial_only_label.is_some() {
                    self.split_nz.max(2)
                } else {
                    self.split_nx.max(1) * self.split_ny.max(1) * self.split_nz.max(1)
                };
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("将分成 {total} 个子块（{}）", if total > 27 { "超过上限 27" } else { "替换原图元" }))
                        .size(11.5)
                        .color(if total > 27 { pal.error } else { pal.text_muted }),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("执行分割").clicked() {
                        apply_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                let _ = mono;
            });
        if close_clicked {
            open = false;
        }
        if apply_clicked {
            let (nx, ny, nz) = if axial_only_label.is_some() {
                (1, 1, self.split_nz.max(2))
            } else {
                (self.split_nx, self.split_ny, self.split_nz)
            };
            self.action_split(nx, ny, nz);
            open = false;
        }
        self.show_split = open;
    }

    pub(super) fn ui_array_window(&mut self, ctx: &egui::Context) {
        if !self.show_array {
            return;
        }
        let mut open = self.show_array;
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let pal = self.pal;
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => 0,
        };
        let src_name = self
            .project
            .geometry
            .get(src)
            .map(|g| g.name.clone())
            .unwrap_or_else(|| "（无几何）".into());
        let mono = egui::FontId::monospace(12.5);
        egui::Window::new("阵列")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(360.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("阵列").size(15.0).strong().color(pal.text));
                ui.label(RichText::new(format!("定义 › 建模操作 › 阵列 · 沿 X / Y / Z 复制“{src_name}”，每个副本成为一个独立域")).size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                egui::Grid::new("array_grid").num_columns(4).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label(RichText::new("方向").size(12.0).color(pal.text_muted));
                    ui.label(RichText::new("数量").size(12.0).color(pal.text_muted));
                    ui.label(RichText::new("间距 [m]").size(12.0).color(pal.text_muted));
                    ui.label(RichText::new("").size(12.0));
                    ui.end_row();
                    for (label, n, d) in [
                        ("X", &mut self.array_nx, &mut self.array_dx),
                        ("Y", &mut self.array_ny, &mut self.array_dy),
                        ("Z", &mut self.array_nz, &mut self.array_dz),
                    ] {
                        ui.label(RichText::new(label).size(12.5).font(mono.clone()).color(pal.text));
                        ui.add(egui::DragValue::new(n).range(1..=13).speed(0.1));
                        ui.add(
                            egui::TextEdit::singleline(d)
                                .id_salt(format!("arr_d{label}"))
                                .font(mono.clone())
                                .desired_width(90.0)
                                .text_color(pal.text)
                                .background_color(pal.input_bg),
                        );
                        ui.label(RichText::new("").size(12.0));
                        ui.end_row();
                    }
                });
                let total = self.array_nx.max(1) * self.array_ny.max(1) * self.array_nz.max(1);
                ui.add_space(4.0);
                let csys_label = self
                    .project
                    .coord_systems
                    .first()
                    .map(|c| format!("沿坐标系 {} 旋转 X/Y 间距（绕 Z 旋转 {}°）", c.name, c.rot_z_deg))
                    .unwrap_or_else(|| "沿坐标系旋转（尚无坐标系）".to_owned());
                ui.add_enabled(
                    !self.project.coord_systems.is_empty(),
                    egui::Checkbox::new(&mut self.array_use_csys, csys_label),
                );
                ui.label(
                    RichText::new(format!(
                        "将新增 {} 个副本（总计 {} 个域）",
                        total.saturating_sub(1),
                        self.project.geometry.len() + total.saturating_sub(1)
                    ))
                    .size(11.5)
                    .color(if total > 13 { pal.error } else { pal.text_muted }),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("生成阵列").clicked() {
                        apply_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if apply_clicked {
            let (nx, ny, nz) = (self.array_nx, self.array_ny, self.array_nz);
            let (dx, dy, dz) = (self.array_dx.clone(), self.array_dy.clone(), self.array_dz.clone());
            let rot = if self.array_use_csys {
                self.project
                    .coord_systems
                    .first()
                    .and_then(|c| crate::expr::eval(&c.rot_z_deg, &self.params).ok())
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            self.action_array(nx, ny, nz, &dx, &dy, &dz, rot);
            open = false;
        }
        self.show_array = open;
    }

    pub(super) fn ui_query_window(&mut self, ctx: &egui::Context) {
        if !self.show_query {
            return;
        }
        let mut open = self.show_query;
        let mut close_clicked = false;
        let mut recompute_clicked = false;
        let pal = self.pal;
        let mono = egui::FontId::monospace(12.0);
        egui::Window::new("查询")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(460.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("域查询").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 查询 · 每个几何域的材料、包围盒、表面积与体积").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                if self.query_domains.is_empty() {
                    ui.label(RichText::new("当前没有几何域。").size(12.5).color(pal.text_muted));
                } else {
                    egui::ScrollArea::vertical().max_height(320.0).id_salt("query_scroll").show(ui, |ui| {
                        egui::Grid::new("query_grid").num_columns(5).spacing([12.0, 5.0]).striped(true).show(ui, |ui| {
                            for h in ["域", "名称 / 材料", "包围盒尺寸 [m]", "表面积 [m²]", "体积 [m³]"] {
                                ui.label(RichText::new(h).size(11.5).color(pal.text_muted));
                            }
                            ui.end_row();
                            for r in &self.query_domains {
                                let feat = self.features.iter().find(|f| f.index == r.domain as usize);
                                let name = feat.map(|f| f.name.clone()).unwrap_or_else(|| "—".into());
                                let mat = feat
                                    .and_then(|f| self.project.materials.get(f.material))
                                    .map(|m| m.name.clone())
                                    .unwrap_or_else(|| "—".into());
                                let size = r.bbox.extents();
                                ui.label(RichText::new(format!("{}", r.domain)).size(12.0).font(mono.clone()).color(pal.text));
                                ui.label(RichText::new(format!("{name} · {mat}")).size(12.0).color(pal.text));
                                ui.label(RichText::new(format!("{:.4} × {:.4} × {:.4}", size.x, size.y, size.z)).size(12.0).font(mono.clone()).color(pal.text));
                                ui.label(RichText::new(format!("{:.4e}", r.area)).size(12.0).font(mono.clone()).color(pal.text));
                                ui.label(RichText::new(format!("{:.4e}", r.volume)).size(12.0).font(mono.clone()).color(pal.text));
                                ui.end_row();
                            }
                        });
                    });
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("重新查询").clicked() {
                        recompute_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if recompute_clicked {
            self.action_query();
            open = true;
        }
        self.show_query = open;
    }

    pub(super) fn ui_measure_window(&mut self, ctx: &egui::Context) {
        if !self.show_measure {
            return;
        }
        let mut open = self.show_measure;
        let mut close_clicked = false;
        let mut recompute_clicked = false;
        let pal = self.pal;
        egui::Window::new("测量")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(360.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("几何测量").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 测量 · 基于当前网格化几何的包围盒、表面积与体积").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                match &self.measure {
                    Some(m) => {
                        let rows: [(&str, String); 9] = [
                            ("域数量", format!("{}", m.domains)),
                            ("边界数量", format!("{}", m.boundaries)),
                            ("X 范围", format!("{:.6} … {:.6} m", m.min.x, m.max.x)),
                            ("Y 范围", format!("{:.6} … {:.6} m", m.min.y, m.max.y)),
                            ("Z 范围", format!("{:.6} … {:.6} m", m.min.z, m.max.z)),
                            ("包围盒尺寸", format!("{:.6} × {:.6} × {:.6} m", m.size.x, m.size.y, m.size.z)),
                            ("对角线", format!("{:.6} m", m.size.length())),
                            ("表面积", format!("{:.6e} m²", m.surface_area)),
                            ("体积", format!("{:.6e} m³", m.volume)),
                        ];
                        egui::Grid::new("measure_grid").num_columns(2).spacing([16.0, 5.0]).show(ui, |ui| {
                            for (k, v) in rows {
                                ui.label(RichText::new(k).size(12.0).color(pal.text_muted));
                                ui.label(RichText::new(v).size(12.5).font(egui::FontId::monospace(12.5)).color(pal.text));
                                ui.end_row();
                            }
                        });
                    }
                    None => {
                        ui.label(RichText::new("当前没有可测量的几何。").size(12.5).color(pal.text_muted));
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("重新测量").clicked() {
                        recompute_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if recompute_clicked {
            self.action_measure();
            open = true;
        }
        self.show_measure = open;
    }

    pub(super) fn ui_help_window(&mut self, ctx: &egui::Context) {
        if !self.show_help {
            return;
        }
        let mut open = self.show_help;
        let mut close_clicked = false;
        let pal = self.pal;
        egui::Window::new("使用说明")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(580.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(16)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("多物理场仿真工作台 · 快速上手").size(17.0).strong().color(pal.text));
                ui.add_space(4.0);
                let sections: [(&str, &str); 6] = [
                    ("1. 推荐工作流", "加载演示案例（或新建工程）→ 在“模型开发器”中检查参数与几何 → 点击“生成网格” → 点击“计算”。求解在后台线程中运行，日志和残差曲线实时刷新；完成后视口自动切换到 3D 温度（或电势）云图并显示 Colorbar。"),
                    ("2. 3D 视口操作", "左键拖动旋转，中键或右键拖动平移，滚轮缩放；单击面片可拾取边界并高亮，同时联动“物理场 → 边界条件”列表；双击视口或按 F / Home 归位。右上角按钮可快速归位、切换线框，并用 XY / XZ / YZ 一键切换俯视、前视与侧视。双击 Ribbon 选项卡、按 Ctrl+F1 或点击右侧“收起功能区”可折叠顶部命令区；按 Ctrl+Z 撤销、Ctrl+Y 或 Ctrl+Shift+Z 重做（最多保留 50 步工程快照）。"),
                    ("3. 模型开发器", "全局定义 → 参数：名称 / 表达式 / 计算值 / 描述，修改后几何、材料、源项、边界条件实时联动。组件 1 包含几何、材料、物理场（固体传热稳态 / 静电场）与网格。研究 1 支持稳态与单参数扫描；结果包含表面云图、剖切面云图、点探针与 1D 剖线图。"),
                    ("4. 结果与导出", "结果设置可切换 Viridis / Rainbow / Jet 色带、启用可拖动剖切平面（自动朝向相机裁剪，底部滑块可直接拖动），并配置探针与剖线。可导出节点场 CSV、legacy VTK（ParaView 可打开）与剖线 CSV。JSON 工程可保存并重新加载。"),
                    ("5. 表达式语法", "支持 + − × ÷ ^、括号、sin/cos/tan/exp/ln/sqrt/min/max/clamp 等函数与常数 pi、e；参数可互相引用并自动检测循环引用。物理场源项与边界条件还可使用空间变量 x、y、z。"),
                    ("6. 外部求解器协议", "在“研究 → 外部求解器”中配置命令（{job} 替换为 job.json 路径）。程序导出包含网格、材料、物理场与参数的 job.json；外部 CLI 在 stdout 输出 PROGRESS <iter> <residual>、LOG <消息>、RESULT <结果文件>；结果 JSON 至少包含 values[]（可附 field/unit/mesh）。详见 external/PROTOCOL.md 与示例脚本 external/example_solver.py。"),
                ];
                for (title, body) in sections {
                    ui.add_space(6.0);
                    ui.label(RichText::new(title).size(13.5).strong().color(pal.accent));
                    ui.label(RichText::new(body).size(12.5).color(pal.text));
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("知道了").clicked() {
                        close_clicked = true;
                    }
                    ui.label(RichText::new("提示：演示案例的“生成网格 → 计算”端到端流程无需安装任何外部软件。").size(11.5).color(pal.text_muted));
                });
            });
        if close_clicked {
            open = false;
        }
        self.show_help = open;
    }
}

