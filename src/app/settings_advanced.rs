//! Modular settings UI components for advanced CAD primitives (Cone, Torus,
//! Extrude2D, Mirror), two-point geometric measurement, sparse direct solver
//! selection, and 3D SIMP topology optimization.

use super::settings::expr_field;
use super::widgets::{card, section_title};
use super::WorkbenchApp;
use crate::geometry::measure_two_points;
use crate::model::{GeometryKind, LinearSolverKind, MirrorAxis, PhysicsKind};
use crate::results::fmt_smart;
use crate::theme::Palette;
use eframe::egui::{self, Pos2, RichText, Vec2};
use glam::DVec3;
use std::collections::HashMap;

impl WorkbenchApp {
    /// Render parameter editors for advanced CAD geometry kinds (Cone, Torus, Extrude2D, Mirror).
    /// Returns `true` if any geometry parameter was modified.
    pub(super) fn ui_advanced_geometry_fields(
        ui: &mut egui::Ui,
        pal: &Palette,
        kind: &mut GeometryKind,
        params_snap: &HashMap<String, f64>,
    ) -> bool {
        let mut changed = false;
        match kind {
            GeometryKind::Cone {
                bottom_radius,
                top_radius,
                height,
            } => {
                changed |= expr_field(ui, pal, "底半径 R₁", "cone_rb", bottom_radius, params_snap, None, "m", 1.0, "");
                changed |= expr_field(ui, pal, "顶半径 R₂", "cone_rt", top_radius, params_snap, None, "m", 1.0, "0 为圆锥");
                changed |= expr_field(ui, pal, "高度 H", "cone_h", height, params_snap, None, "m", 1.0, "");
            }
            GeometryKind::Torus {
                major_radius,
                minor_radius,
            } => {
                changed |= expr_field(ui, pal, "主半径 R", "torus_rmaj", major_radius, params_snap, None, "m", 1.0, "");
                changed |= expr_field(ui, pal, "管半径 r", "torus_rmin", minor_radius, params_snap, None, "m", 1.0, "");
            }
            GeometryKind::Extrude2D { polygon, height } => {
                changed |= expr_field(ui, pal, "拉伸高度 H", "ext2d_h", height, params_snap, None, "m", 1.0, "");
                ui.label(
                    RichText::new("2D 闭合多边形顶点（x,y; 分号分隔，支持参数表达式）：")
                        .size(11.5)
                        .color(pal.text_muted),
                );
                let resp = ui.add(
                    egui::TextEdit::multiline(polygon)
                        .desired_rows(3)
                        .desired_width(f32::INFINITY)
                        .font(egui::TextStyle::Monospace),
                );
                changed |= resp.changed();
            }
            GeometryKind::Mirror { axis, offset, .. } => {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(82.0, 22.0), egui::Sense::hover());
                    ui.painter().text(
                        Pos2::new(r.left(), r.center().y),
                        egui::Align2::LEFT_CENTER,
                        "镜像平面",
                        egui::FontId::proportional(12.5),
                        pal.text_muted,
                    );
                    egui::ComboBox::from_id_salt("mirror_axis_combo")
                        .selected_text(axis.label())
                        .width(156.0)
                        .show_ui(ui, |ui| {
                            for ax in [MirrorAxis::X, MirrorAxis::Y, MirrorAxis::Z] {
                                if ui.selectable_value(axis, ax, ax.label()).changed() {
                                    changed = true;
                                }
                            }
                        });
                });
                changed |= expr_field(ui, pal, "平面坐标", "mirror_off", offset, params_snap, None, "m", 1.0, "0");
            }
            _ => {}
        }
        changed
    }

    /// Render the interactive two-point distance & domain measurement card in Geometry settings.
    pub(super) fn ui_two_point_measurement_card(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(6.0);
        section_title(ui, pal, "交互式几何测量");
        card(ui, pal, |ui| {
            let params_snap = self.params.clone();
            ui.horizontal(|ui| {
                ui.label(RichText::new("点 A [m]").size(11.5).color(pal.text_muted));
                for (i, lbl) in ["X", "Y", "Z"].iter().enumerate() {
                    ui.label(RichText::new(*lbl).size(11.0).color(pal.text_faint));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.measure_pt_a[i])
                            .desired_width(52.0)
                            .font(egui::TextStyle::Monospace),
                    );
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("点 B [m]").size(11.5).color(pal.text_muted));
                for (i, lbl) in ["X", "Y", "Z"].iter().enumerate() {
                    ui.label(RichText::new(*lbl).size(11.0).color(pal.text_faint));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.measure_pt_b[i])
                            .desired_width(52.0)
                            .font(egui::TextStyle::Monospace),
                    );
                }
            });
            let eval_pt = |arr: &[String; 3]| -> Option<DVec3> {
                let x = crate::expr::eval(&arr[0], &params_snap).ok()?;
                let y = crate::expr::eval(&arr[1], &params_snap).ok()?;
                let z = crate::expr::eval(&arr[2], &params_snap).ok()?;
                Some(DVec3::new(x, y, z))
            };
            if let (Some(a), Some(b)) = (eval_pt(&self.measure_pt_a), eval_pt(&self.measure_pt_b)) {
                let (dist, d) = measure_two_points(a, b);
                ui.label(
                    RichText::new(format!(
                        "欧氏距离 L = {} m  (Δx={}, Δy={}, Δz={})",
                        fmt_smart(dist),
                        fmt_smart(d.x),
                        fmt_smart(d.y),
                        fmt_smart(d.z)
                    ))
                    .size(11.5)
                    .color(pal.success),
                );
            } else {
                ui.label(RichText::new("× 请输入合法坐标表达式").size(11.0).color(pal.error));
            }
            if let Some(bid) = self.selected_boundary {
                let b_entry = self
                    .active_mesh()
                    .and_then(|m| {
                        m.boundaries
                            .iter()
                            .find(|b| b.id == bid)
                            .map(|b| (b.id, b.name.clone(), b.area))
                    })
                    .or_else(|| {
                        self.preview.as_ref().and_then(|prev| {
                            prev.boundaries
                                .iter()
                                .find(|b| b.id == bid)
                                .map(|b| (b.id, b.name.clone(), b.area))
                        })
                    });
                if let Some((id, name, area)) = b_entry {
                    ui.label(
                        RichText::new(format!(
                            "当前选中边界 #{}（{}）：面积 = {} m²",
                            id,
                            name,
                            fmt_smart(area)
                        ))
                        .size(11.5)
                        .color(pal.accent),
                    );
                }
            }
        });
    }

    /// Render the linear solver selector (Iterative CG / Direct LDLᵀ / Auto) inside Study settings.
    pub(super) fn ui_linear_solver_selector(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
            ui.painter().text(
                Pos2::new(r.left(), r.center().y),
                egui::Align2::LEFT_CENTER,
                "线性求解器",
                egui::FontId::proportional(12.5),
                pal.text_muted,
            );
            egui::ComboBox::from_id_salt("linear_solver_kind_combo")
                .selected_text(self.project.study.linear_solver.label())
                .width(196.0)
                .show_ui(ui, |ui| {
                    for kind in [
                        LinearSolverKind::IterativeCg,
                        LinearSolverKind::DirectLdlt,
                        LinearSolverKind::Auto,
                    ] {
                        ui.selectable_value(&mut self.project.study.linear_solver, kind, kind.label());
                    }
                });
        });
    }

    /// Render the SIMP 3D Topology Optimization settings card in Study settings.
    pub(super) fn ui_topology_study_card(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let params_snap = self.params.clone();
        card(ui, pal, |ui| {
            expr_field(
                ui,
                pal,
                "目标体积分数 Vf",
                "topo_vf",
                &mut self.project.study.topo_vol_frac,
                &params_snap,
                None,
                "-",
                1.0,
                "0.4",
            );
            expr_field(
                ui,
                pal,
                "SIMP 惩罚系数 p",
                "topo_p",
                &mut self.project.study.topo_penalty,
                &params_snap,
                None,
                "-",
                1.0,
                "3.0",
            );
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                ui.painter().text(
                    Pos2::new(r.left(), r.center().y),
                    egui::Align2::LEFT_CENTER,
                    "滤波半径 r_min",
                    egui::FontId::proportional(12.5),
                    pal.text_muted,
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.project.study.topo_filter_radius)
                        .id_salt("topo_rmin")
                        .hint_text("留空自动 1.8h")
                        .desired_width(110.0)
                        .font(egui::TextStyle::Monospace),
                );
                let trimmed = self.project.study.topo_filter_radius.trim();
                if trimmed.is_empty() {
                    ui.label(RichText::new("自动 (1.8·h)").size(11.0).color(pal.text_muted));
                } else {
                    match crate::expr::eval(trimmed, &params_snap) {
                        Ok(v) if v.is_finite() && v > 0.0 => {
                            ui.label(RichText::new(format!("= {} m", fmt_smart(v))).size(11.0).color(pal.success));
                        }
                        Ok(_) => {
                            ui.label(RichText::new("× 需为正数").size(11.0).color(pal.error));
                        }
                        Err(_) => {
                            ui.label(RichText::new("× 表达式无效").size(11.0).color(pal.error));
                        }
                    }
                }
            });
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                ui.painter().text(
                    Pos2::new(r.left(), r.center().y),
                    egui::Align2::LEFT_CENTER,
                    "最大优化迭代",
                    egui::FontId::proportional(12.5),
                    pal.text_muted,
                );
                ui.add(egui::DragValue::new(&mut self.project.study.topo_max_iter).range(3..=100).speed(1));
            });
            ui.label(
                RichText::new("SIMP 密度法柔度最小化（c = uᵀKu），使用锥形灵敏度滤波与 OC 准则迭代，求解后可在云图量中选择「拓扑密度 ρ」或开启 0.5 等值面查看传力路径。")
                    .size(11.0)
                    .color(pal.text_faint),
            );
            if self.project.physics.kind != PhysicsKind::SolidMechanics {
                ui.label(
                    RichText::new("⚠ 拓扑优化仅适用于「固体力学」物理场。")
                        .size(11.5)
                        .color(pal.error),
                );
            }
        });
    }

    /// Render the CalculiX (`ccx`) export & run dialog window.
    pub(super) fn ui_calculix_window(&mut self, ctx: &egui::Context) {
        if !self.show_calculix {
            return;
        }
        let mut open = self.show_calculix;
        let mut close_clicked = false;
        let mut export_clicked = false;
        let mut solve_clicked = false;
        let mut cancel_clicked = false;
        let pal = self.pal;
        let has_mesh = self.mesh.is_some();
        let solving = self.solving;
        let need_probe = self
            .calculix_solver_cache
            .as_ref()
            .map_or(true, |(k, _)| k != &self.calculix_bin);
        if need_probe {
            let probed = crate::calculix::find_calculix_solver(&self.calculix_bin);
            self.calculix_solver_cache = Some((self.calculix_bin.clone(), probed));
        }
        let ccx_solver = self
            .calculix_solver_cache
            .as_ref()
            .map(|(_, r)| r.clone())
            .unwrap_or_else(|| crate::calculix::find_calculix_solver(&self.calculix_bin));
        let has_ccx = ccx_solver.is_ok();
        let validation = crate::calculix::validate_calculix_project(&self.project);
        let valid_project = validation.is_ok();

        egui::Window::new("导出 / 运行 CalculiX (ccx)")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(500.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("CalculiX (ccx) 结构与热-力耦合求解器").size(15.0).strong().color(pal.text));
                ui.label(
                    RichText::new("写出 Abaqus 兼容 case.inp（支持 P1 C3D4 / P2 C3D10、J2 弹塑性、NLGEOM 大变形、模态、频响、特征值屈曲、热应力与 *TIE/*CONTACT PAIR），并可直接回读 .frd / .dat 结果。")
                        .size(11.5)
                        .color(pal.text_muted),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("工作目录").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.calculix_dir)
                            .id_salt("calculix_dir")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(280.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("ccx 路径").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.calculix_bin)
                            .id_salt("calculix_bin")
                            .hint_text("留空自动从 PATH 查找 ccx")
                            .font(egui::FontId::monospace(12.0))
                            .desired_width(280.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                ui.checkbox(&mut self.calculix_nlgeom, "启用几何非线性大变形 (*STEP, NLGEOM)");
                if let Err(err) = &validation {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).size(11.5).color(pal.error));
                }
                if !has_mesh {
                    ui.add_space(4.0);
                    ui.label(RichText::new("当前没有网格：请先生成网格再导出或求解。").size(11.5).color(pal.error));
                }
                match &ccx_solver {
                    Ok(p) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(format!("已找到 CalculiX: {p}")).size(11.5).color(pal.success));
                    }
                    Err(e) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(e).size(11.5).color(pal.text_muted));
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(has_mesh && has_ccx && valid_project && !solving, egui::Button::new("用 CalculiX 求解"))
                        .clicked()
                    {
                        solve_clicked = true;
                    }
                    if solving && ui.button("停止求解").clicked() {
                        cancel_clicked = true;
                    }
                    if ui
                        .add_enabled(has_mesh && valid_project, egui::Button::new("仅导出 .inp"))
                        .clicked()
                    {
                        export_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                if !self.calculix_log.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("导出结果").size(12.0).strong().color(pal.text));
                    for line in &self.calculix_log {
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
            self.start_calculix_solve(ctx);
        }
        if export_clicked {
            if (self.mesh.is_none() || self.mesh_stale) && !self.do_generate_mesh() {
                self.calculix_log = vec!["导出失败: 网格已过期且重新生成失败".to_owned()];
            } else if let Some(mesh) = &self.mesh {
                let dir = self.calculix_dir.trim().to_owned();
                let out = std::path::Path::new(if dir.is_empty() { "physiccraft_calculix" } else { &dir });
                let opts = crate::calculix::CalculixOptions {
                    nlgeom: self.calculix_nlgeom,
                    solver_path: self.calculix_bin.clone(),
                };
                match crate::calculix::write_calculix_case(&self.project, &self.params, mesh, out, &opts) {
                    Ok(inp_path) => {
                        let quote_arg = |raw: &str| format!("'{}'", raw.replace('\'', "'\\''"));
                        let ccx_bin = crate::calculix::find_calculix_solver(&self.calculix_bin).unwrap_or_else(|_| {
                            let trimmed = self.calculix_bin.trim();
                            if trimmed.is_empty() {
                                "ccx".to_owned()
                            } else {
                                trimmed.to_owned()
                            }
                        });
                        let dir_s = out.display().to_string();
                        self.calculix_log = vec![
                            format!("已写出 {}", inp_path.display()),
                            format!("运行命令: cd {} && {} -i case", quote_arg(&dir_s), quote_arg(&ccx_bin)),
                        ];
                        self.push_log(super::LogLevel::Success, format!("已导出 CalculiX 案例: {}", inp_path.display()));
                    }
                    Err(e) => {
                        self.calculix_log = vec![format!("导出失败: {e}")];
                        self.push_log(super::LogLevel::Error, format!("导出 CalculiX 案例失败: {e}"));
                    }
                }
            }
        }
        if !open {
            self.calculix_solver_cache = None;
        }
        self.show_calculix = open;
    }
}
