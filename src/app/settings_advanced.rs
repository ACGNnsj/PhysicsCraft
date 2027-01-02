//! Modular settings UI components for advanced CAD primitives (Cone, Torus,
//! Extrude2D, Mirror), two-point geometric measurement, sparse direct solver
//! selection, and 3D SIMP topology optimization.

use super::settings::{expr_field, expr_field_optional};
use super::LogLevel;

fn shell_quote_path(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

use super::widgets::{card, section_title};
use super::WorkbenchApp;
use crate::geometry::measure_two_points;
use crate::model::{
    CouplingStrategy, GeometryKind, LinearSolverKind, MirrorAxis, NonlinearSolverKind, PhysicsKind,
};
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
            GeometryKind::Extrude2D { polygon, height, plane, fillet_radius } => {
                changed |= expr_field(ui, pal, "拉伸高度 H", "ext2d_h", height, params_snap, None, "m", 1000.0, "mm");
                changed |= expr_field_optional(ui, pal, "2D 圆角 R", "ext2d_r", fillet_radius, params_snap, None, "m", 1000.0, "mm");
                let r_val = if fillet_radius.trim().is_empty() {
                    0.0
                } else {
                    crate::expr::eval(fillet_radius, params_snap).unwrap_or(0.0).max(0.0)
                };
                changed |= super::sketch_ui::ui_workplane_sketch_editor(
                    ui,
                    pal,
                    "ext2d_sketch",
                    plane,
                    polygon,
                    r_val,
                    params_snap,
                    false,
                );
            }
            GeometryKind::Revolve2D { polygon, angle_deg, plane, fillet_radius, segments } => {
                changed |= expr_field(ui, pal, "旋转角度", "rev2d_ang", angle_deg, params_snap, None, "°", 1.0, "360");
                changed |= expr_field_optional(ui, pal, "2D 圆角 R", "rev2d_r", fillet_radius, params_snap, None, "m", 1000.0, "mm");
                ui.horizontal(|ui| {
                    ui.label(RichText::new("周向分段").size(12.0).color(pal.text_muted));
                    changed |= ui.add(egui::Slider::new(segments, 8..=96)).changed();
                });
                let r_val = if fillet_radius.trim().is_empty() {
                    0.0
                } else {
                    crate::expr::eval(fillet_radius, params_snap).unwrap_or(0.0).max(0.0)
                };
                changed |= super::sketch_ui::ui_workplane_sketch_editor(
                    ui,
                    pal,
                    "rev2d_sketch",
                    plane,
                    polygon,
                    r_val,
                    params_snap,
                    true,
                );
            }
            GeometryKind::Fillet { source, radius } => {
                ui.label(RichText::new(format!("源几何体: {} ({})", source.name, source.kind.kind_label())).size(12.0).color(pal.text));
                changed |= expr_field(ui, pal, "3D 倒角半径", "fillet_r", radius, params_snap, None, "m", 1000.0, "mm");
                ui.label(
                    RichText::new("支持对长方体、圆柱体、2D 拉伸体及镜像体施加精确棱边圆角，并原生导出 Gmsh OpenCASCADE Fillet。")
                        .size(11.0)
                        .color(pal.text_faint),
                );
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
                .width(232.0)
                .show_ui(ui, |ui| {
                    for kind in [
                        LinearSolverKind::IterativeCg,
                        LinearSolverKind::Gmres,
                        LinearSolverKind::DirectLdlt,
                        LinearSolverKind::DirectLu,
                        LinearSolverKind::Auto,
                    ] {
                        ui.selectable_value(&mut self.project.study.linear_solver, kind, kind.label());
                    }
                });
        });
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
            ui.painter().text(
                Pos2::new(r.left(), r.center().y),
                egui::Align2::LEFT_CENTER,
                "非线性求解器",
                egui::FontId::proportional(12.5),
                pal.text_muted,
            );
            egui::ComboBox::from_id_salt("nonlinear_solver_kind_combo")
                .selected_text(self.project.study.nonlinear.kind.label())
                .width(232.0)
                .show_ui(ui, |ui| {
                    for kind in [
                        NonlinearSolverKind::Picard,
                        NonlinearSolverKind::DampedNewton,
                    ] {
                        ui.selectable_value(&mut self.project.study.nonlinear.kind, kind, kind.label());
                    }
                });
        });
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
            ui.painter().text(
                Pos2::new(r.left(), r.center().y),
                egui::Align2::LEFT_CENTER,
                "多物理场耦合",
                egui::FontId::proportional(12.5),
                pal.text_muted,
            );
            egui::ComboBox::from_id_salt("coupling_strategy_combo")
                .selected_text(self.project.study.nonlinear.coupling.label())
                .width(232.0)
                .show_ui(ui, |ui| {
                    for c in [
                        CouplingStrategy::Segregated,
                        CouplingStrategy::FullyCoupled,
                    ] {
                        ui.selectable_value(&mut self.project.study.nonlinear.coupling, c, c.label());
                    }
                });
        });
        if self.project.study.nonlinear.kind == NonlinearSolverKind::DampedNewton
            || self.project.study.nonlinear.coupling == CouplingStrategy::FullyCoupled
        {
            ui.horizontal(|ui| {
                ui.label(RichText::new("初始阻尼").size(11.5).color(pal.text_muted));
                ui.add(
                    egui::DragValue::new(&mut self.project.study.nonlinear.initial_damping)
                        .range(1e-4..=1.0)
                        .speed(0.02),
                );
                ui.label(RichText::new("最小阻尼").size(11.5).color(pal.text_muted));
                ui.add(
                    egui::DragValue::new(&mut self.project.study.nonlinear.min_damping)
                        .range(1e-8..=1.0)
                        .speed(1e-4),
                );
            });
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("最大迭代").size(11.5).color(pal.text_muted));
            ui.add(
                egui::DragValue::new(&mut self.project.study.nonlinear.max_iterations)
                    .range(1..=500),
            );
            ui.label(RichText::new("相对容差").size(11.5).color(pal.text_muted));
            ui.add(
                egui::DragValue::new(&mut self.project.study.nonlinear.rel_tol)
                    .range(1e-12..=1e-2)
                    .speed(1e-6),
            );
        });
        ui.checkbox(
            &mut self.project.study.elmer_abort_not_converged,
            "Elmer 线性不收敛即中止 (Abort Not Converged)",
        )
        .on_hover_text("导出或运行 ElmerSolver 时写入 Linear System Abort Not Converged = True/False，避免未收敛结果被静默接受。");
        self.ui_elmer_solver_controls(ui, pal);
        let can_edit_study = !self.solving && self.frame_export.is_none();
        ui.add_space(6.0);
        ui.add_enabled_ui(can_edit_study, |ui| {
            self.ui_aux_sweep_controls(ui, pal);
            ui.add_space(6.0);
            self.ui_multi_step_controls(ui, pal);
        });
    }

    /// Render nonlinear load continuation (Auxiliary Sweep) controls (#93).
    pub(super) fn ui_aux_sweep_controls(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.separator();
        ui.label(
            RichText::new("辅助扫描 / 非线性载荷延拓")
                .size(12.0)
                .strong()
                .color(pal.text),
        );
        ui.checkbox(
            &mut self.project.study.aux_sweep.enabled,
            "启用辅助延拓（热启动 + 自动子步回退）",
        )
        .on_hover_text(
            "沿给定参数序列逐步递进求解，将前一步收敛场（含塑性历史）作为下一步初值；与外层参数扫描正交组合。",
        );
        if !self.project.study.aux_sweep.enabled {
            return;
        }
        let param_names: Vec<String> = self
            .project
            .parameters
            .iter()
            .map(|p| p.name.clone())
            .filter(|n| !n.trim().is_empty())
            .collect();
        ui.horizontal(|ui| {
            ui.label(RichText::new("延拓参数").size(11.5).color(pal.text_muted));
            if !param_names.is_empty() {
                egui::ComboBox::from_id_salt("aux_sweep_param_combo")
                    .selected_text(if self.project.study.aux_sweep.parameter.trim().is_empty() {
                        "选择参数..."
                    } else {
                        self.project.study.aux_sweep.parameter.as_str()
                    })
                    .width(120.0)
                    .show_ui(ui, |ui| {
                        for name in &param_names {
                            ui.selectable_value(
                                &mut self.project.study.aux_sweep.parameter,
                                name.clone(),
                                name,
                            );
                        }
                    });
            }
            ui.add(
                egui::TextEdit::singleline(&mut self.project.study.aux_sweep.parameter)
                    .desired_width(90.0)
                    .hint_text("参数名"),
            );
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("目标值序列").size(11.5).color(pal.text_muted));
            ui.add(
                egui::TextEdit::singleline(&mut self.project.study.aux_sweep.values)
                    .desired_width(180.0)
                    .hint_text("0.2, 0.5, 1.0 或 range(0.1,0.1,1.0)"),
            );
        });
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut self.project.study.aux_sweep.auto_substep,
                "自动子步折半回退",
            );
            if self.project.study.aux_sweep.auto_substep {
                ui.label(RichText::new("最小步长比").size(11.5).color(pal.text_muted));
                ui.add(
                    egui::DragValue::new(&mut self.project.study.aux_sweep.min_step_ratio)
                        .range(1e-6..=1.0)
                        .speed(1e-3),
                );
            }
        });
        ui.checkbox(
            &mut self.project.study.aux_sweep.keep_intermediate_steps,
            "保留所有收敛中间步结果（默认仅保留末步）",
        );
    }

    /// Render Multi-Step Study sequential chain editor (#94).
    pub(super) fn ui_multi_step_controls(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        use crate::model::{PhysicsKind, StudyKind, StudyStepConfig};
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("多研究步串联 (Multi-Step)")
                    .size(12.0)
                    .strong()
                    .color(pal.text),
            );
            if ui.small_button("+ 添加研究步").clicked() {
                if self.project.study.steps.is_empty() {
                    let first_kind = if self.project.study.kind == StudyKind::Parametric {
                        StudyKind::Stationary
                    } else {
                        self.project.study.kind
                    };
                    self.project.study.steps.push(StudyStepConfig {
                        id: 1,
                        name: format!("步骤 1：{}", first_kind.label()),
                        kind: first_kind,
                        ..Default::default()
                    });
                    let second_kind = match first_kind {
                        StudyKind::Stationary => StudyKind::Eigenfrequency,
                        _ => StudyKind::Stationary,
                    };
                    self.project.study.steps.push(StudyStepConfig {
                        id: 2,
                        name: format!("步骤 2：{}", second_kind.label()),
                        kind: second_kind,
                        ..Default::default()
                    });
                } else {
                    let next_id = self
                        .project
                        .study
                        .steps
                        .iter()
                        .map(|s| s.id)
                        .max()
                        .unwrap_or(0)
                        + 1;
                    let idx = self.project.study.steps.len() + 1;
                    self.project.study.steps.push(StudyStepConfig {
                        id: next_id,
                        name: format!("步骤 {idx}：稳态"),
                        kind: StudyKind::Stationary,
                        ..Default::default()
                    });
                }
            }
            if !self.project.study.steps.is_empty() && ui.small_button("清空(回退单步)").clicked() {
                self.project.study.steps.clear();
            }
        });
        if self.project.study.steps.is_empty() {
            ui.label(
                RichText::new("未配置多研究步时按当前单步研究执行；添加后可串联稳态→模态/瞬态/屈曲/跨物理场。")
                    .size(10.5)
                    .color(pal.text_faint),
            );
            return;
        }

        let mut swap_action: Option<(usize, usize)> = None;
        let mut remove_idx: Option<usize> = None;
        let step_count = self.project.study.steps.len();

        for idx in 0..step_count {
            let step = &mut self.project.study.steps[idx];
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut step.enabled, "");
                    ui.label(RichText::new(format!("#{}", idx + 1)).strong().size(11.5));
                    ui.add(
                        egui::TextEdit::singleline(&mut step.name)
                            .id_salt(format!("step_name_{}", step.id))
                            .desired_width(120.0),
                    );
                    if idx > 0 && ui.small_button("↑").clicked() {
                        swap_action = Some((idx, idx - 1));
                    }
                    if idx + 1 < step_count && ui.small_button("↓").clicked() {
                        swap_action = Some((idx, idx + 1));
                    }
                    if ui.small_button("×").clicked() {
                        remove_idx = Some(idx);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("类型").size(11.0).color(pal.text_muted));
                    egui::ComboBox::from_id_salt(format!("step_kind_{}", step.id))
                        .selected_text(step.kind.label())
                        .width(100.0)
                        .show_ui(ui, |ui| {
                            for k in [
                                StudyKind::Stationary,
                                StudyKind::Eigenfrequency,
                                StudyKind::Transient,
                                StudyKind::LinearBuckling,
                                StudyKind::FrequencyDomain,
                                StudyKind::TopologyOptimization,
                            ] {
                                ui.selectable_value(&mut step.kind, k, k.label());
                            }
                        });
                    ui.label(RichText::new("物理场").size(11.0).color(pal.text_muted));
                    let phys_txt = step
                        .physics_override
                        .map(|p| p.label())
                        .unwrap_or("沿用全局");
                    egui::ComboBox::from_id_salt(format!("step_phys_{}", step.id))
                        .selected_text(phys_txt)
                        .width(110.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut step.physics_override, None, "沿用全局");
                            for pk in &[
                                PhysicsKind::HeatTransfer,
                                PhysicsKind::Electrostatics,
                                PhysicsKind::ElectricCurrents,
                                PhysicsKind::JouleHeating,
                                PhysicsKind::SolidMechanics,
                                PhysicsKind::ThermalStress,
                                PhysicsKind::ElectroThermalStress,
                                PhysicsKind::LaminarFlow,
                                PhysicsKind::ConjugateHeatTransfer,
                            ] {
                                ui.selectable_value(
                                    &mut step.physics_override,
                                    Some(*pk),
                                    pk.label(),
                                );
                            }
                        });
                });
                ui.checkbox(&mut step.inherit_prev_step, "继承前步收敛场（预应力 / 初值 / 跨物理场传递）");
            });
        }

        if let Some((a, b)) = swap_action {
            self.project.study.steps.swap(a, b);
        }
        if let Some(rm) = remove_idx {
            self.project.study.steps.remove(rm);
        }
        if self.project.study.kind == StudyKind::Parametric {
            ui.label(
                RichText::new("提示：多研究步暂不支持与外层“参数化扫描”并存，运行前请将全局研究类型切换为非参数化模式。")
                    .size(10.5)
                    .color(pal.cat_amber),
            );
        }
        ui.label(
            RichText::new("求解完成后将自动注册分步数据集 dset_step1..N，dset1 默认绑定最后一步。")
                .size(10.5)
                .color(pal.text_faint),
        );
    }

    /// Render Elmer linear solver strategy (BiCGStab+ILU0 vs UMFPACK) and Newton line search controls.
    pub(super) fn ui_elmer_solver_controls(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Elmer 线性求解器")
                    .size(11.5)
                    .color(pal.text_muted),
            );
            egui::ComboBox::from_id_salt("elmer_linear_solver_combo")
                .selected_text(self.project.study.elmer_linear_solver.label())
                .width(208.0)
                .show_ui(ui, |ui| {
                    for kind in [
                        crate::model::ElmerLinearSolver::Iterative,
                        crate::model::ElmerLinearSolver::Umfpack,
                        crate::model::ElmerLinearSolver::Mumps,
                    ] {
                        ui.selectable_value(
                            &mut self.project.study.elmer_linear_solver,
                            kind,
                            kind.label(),
                        );
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Elmer MPI 进程数")
                    .size(11.5)
                    .color(pal.text_muted),
            );
            ui.add(
                egui::DragValue::new(&mut self.project.study.elmer_mpi_procs)
                    .range(1..=64)
                    .speed(0.1),
            )
            .on_hover_text(
                "1 = 串行求解；>1 时使用 ElmerGrid + mpirun + ElmerSolver_mpi 并行求解，缺组件时自动降级串行并在日志中提示。",
            );
            if self.project.study.elmer_mpi_procs > 1 {
                ui.label(
                    RichText::new("并行模式")
                        .size(10.5)
                        .color(pal.accent),
                );
            }
        });
        if self.project.study.elmer_mpi_procs > 1
            && self.project.study.elmer_linear_solver == crate::model::ElmerLinearSolver::Umfpack
        {
            ui.label(
                RichText::new("提示：UMFPACK 仅支持串行，运行时将自动降级单进程（并行直接法请选 MUMPS）")
                    .size(10.5)
                    .color(pal.warning),
            );
        }
        ui.checkbox(
            &mut self.project.study.elmer_newton_line_search,
            "Elmer 启用牛顿法与线搜索 (Newton + Linesearch)",
        )
        .on_hover_text(
            "开启后写入 Nonlinear System Newton After Iterations = 3、Newton After Tolerance = 1.0e-3、Linesearch = Logical True 与 Linesearch Iterations = 5。",
        );
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("非线性容差")
                    .size(11.5)
                    .color(pal.text_muted),
            );
            let tol_id = ui.make_persistent_id("elmer_nonlinear_tol_buf");
            let tol_dirty_id = ui.make_persistent_id("elmer_nonlinear_tol_dirty");
            let mut tol_buf = ui.data_mut(|d| {
                d.get_temp::<String>(tol_id).unwrap_or_else(|| {
                    self.project
                        .study
                        .elmer_nonlinear_tol
                        .map_or_else(String::default, |v| format!("{v:.2e}"))
                })
            });
            let mut tol_dirty = ui.data_mut(|d| d.get_temp::<bool>(tol_dirty_id).unwrap_or(false));
            let tol_resp = ui.add(
                egui::TextEdit::singleline(&mut tol_buf)
                    .id_salt("elmer_nonlinear_tol")
                    .hint_text("默认")
                    .desired_width(86.0)
                    .font(egui::FontId::monospace(11.5))
                    .text_color(pal.text)
                    .background_color(pal.input_bg),
            );
            if tol_resp.changed() {
                tol_dirty = true;
            }
            let tol_enter = tol_resp.has_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if tol_resp.lost_focus() || tol_enter {
                if tol_dirty {
                    let t = tol_buf.trim();
                    if t.is_empty() {
                        self.project.study.elmer_nonlinear_tol = None;
                    } else if let Ok(val) = t.parse::<f64>() {
                        if val.is_finite() && (1e-15..=1.0).contains(&val) {
                            self.project.study.elmer_nonlinear_tol = Some(val);
                        }
                    }
                    tol_dirty = false;
                }
                tol_buf = self
                    .project
                    .study
                    .elmer_nonlinear_tol
                    .map_or_else(String::default, |v| format!("{v:.2e}"));
            } else if !tol_resp.has_focus() {
                tol_dirty = false;
                tol_buf = self
                    .project
                    .study
                    .elmer_nonlinear_tol
                    .map_or_else(String::default, |v| format!("{v:.2e}"));
            }
            ui.data_mut(|d| {
                d.insert_temp(tol_id, tol_buf);
                d.insert_temp(tol_dirty_id, tol_dirty);
            });

            ui.label(
                RichText::new("最大迭代")
                    .size(11.5)
                    .color(pal.text_muted),
            );
            let iter_id = ui.make_persistent_id("elmer_nonlinear_max_iter_buf");
            let mut iter_buf = ui.data_mut(|d| {
                d.get_temp::<String>(iter_id).unwrap_or_else(|| {
                    self.project
                        .study
                        .elmer_nonlinear_max_iter
                        .map_or_else(String::default, |v| v.to_string())
                })
            });
            let iter_resp = ui.add(
                egui::TextEdit::singleline(&mut iter_buf)
                    .id_salt("elmer_nonlinear_max_iter")
                    .hint_text("默认")
                    .desired_width(60.0)
                    .font(egui::FontId::monospace(11.5))
                    .text_color(pal.text)
                    .background_color(pal.input_bg),
            );
            let iter_enter = iter_resp.has_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if iter_resp.lost_focus() || iter_enter {
                let t = iter_buf.trim();
                if t.is_empty() {
                    self.project.study.elmer_nonlinear_max_iter = None;
                } else if let Ok(val) = t.parse::<usize>() {
                    if (1..=10_000).contains(&val) {
                        self.project.study.elmer_nonlinear_max_iter = Some(val);
                    }
                }
                iter_buf = self
                    .project
                    .study
                    .elmer_nonlinear_max_iter
                    .map_or_else(String::default, |v| v.to_string());
            } else if !iter_resp.has_focus() {
                iter_buf = self
                    .project
                    .study
                    .elmer_nonlinear_max_iter
                    .map_or_else(String::default, |v| v.to_string());
            }
            ui.data_mut(|d| d.insert_temp(iter_id, iter_buf));
        });
    }

    /// Render the Elmer binary VTU output format toggle.
    pub(super) fn ui_elmer_binary_vtu_toggle(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.checkbox(
            &mut self.project.study.elmer_binary_vtu,
            "使用二进制 VTU 输出（Binary Output，文件更小且回读更快）",
        )
        .on_hover_text(
            "开启后 ResultOutputSolver 写出 Binary Output = Logical True，未开启时写出 ASCII VTU。两者均可被内置解析器无缝回读。",
        );
        if self.project.study.elmer_binary_vtu {
            ui.label(
                RichText::new("已启用二进制 VTU：兼容未压缩 / vtkZLibDataCompressor 及 Appended raw/base64 回读。")
                    .size(11.0)
                    .color(pal.text_faint),
            );
        }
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
                    RichText::new("写出 Abaqus 兼容 case.inp（支持 3D C3D4/C3D10、2D CPS/CPE 与轴对称 CAX 单元、J2 弹塑性、NLGEOM 大变形、模态、频响、特征值屈曲、热应力与 *TIE/*CONTACT PAIR），并可直接回读 .frd / .dat 结果。")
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
                        .add_enabled(has_mesh && has_ccx && valid_project && !self.history_locked(), egui::Button::new("用 CalculiX 求解"))
                        .clicked()
                    {
                        solve_clicked = true;
                    }
                    if solving && ui.button("停止求解").clicked() {
                        cancel_clicked = true;
                    }
                    if ui
                        .add_enabled(has_mesh && valid_project && !self.history_locked(), egui::Button::new("仅导出 .inp"))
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

    /// Render the OpenFOAM external CFD export & run dialog window.
    pub(super) fn ui_openfoam_window(&mut self, ctx: &egui::Context) {
        if !self.show_openfoam {
            return;
        }
        let mut open = self.show_openfoam;
        let mut close_clicked = false;
        let mut export_clicked = false;
        let mut solve_clicked = false;
        let mut cancel_clicked = false;
        let pal = self.pal;
        let has_mesh = self.mesh.is_some();
        let solving = self.solving;
        let validation = crate::openfoam::validate_openfoam_project(&self.project);
        let valid_project = validation.is_ok();
        let solver_name = crate::openfoam::openfoam_solver_name(
            self.project.physics.kind,
            self.project.study.kind,
        )
        .unwrap_or("simpleFoam");

        let cache_key = (solver_name.to_owned(), self.openfoam_bin.clone());
        let need_probe = self
            .openfoam_solver_cache
            .as_ref()
            .map_or(true, |(k, _)| k != &cache_key);
        if need_probe {
            let probed = crate::openfoam::find_openfoam_solver(solver_name, &self.openfoam_bin);
            self.openfoam_solver_cache = Some((cache_key, probed));
        }
        let of_solver = self
            .openfoam_solver_cache
            .as_ref()
            .map(|(_, r)| r.clone())
            .unwrap_or_else(|| crate::openfoam::find_openfoam_solver(solver_name, &self.openfoam_bin));
        let has_of = of_solver.is_ok();

        egui::Window::new("导出 / 运行 OpenFOAM CFD")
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
                ui.label(RichText::new("OpenFOAM 外部流体与对流传热求解器").size(15.0).strong().color(pal.text));
                ui.label(
                    RichText::new("导出原生 polyMesh + 0/constant/system（支持 simpleFoam / pimpleFoam / buoyantBoussinesq 及 k-ω SST / k-ε 湍流），并回读速度/压力/温度场。")
                        .size(11.5)
                        .color(pal.text_muted),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("案例目录").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.openfoam_dir)
                            .id_salt("openfoam_dir")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(280.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("bin 路径").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.openfoam_bin)
                            .id_salt("openfoam_bin")
                            .hint_text("留空自动从 PATH 查找求解器")
                            .font(egui::FontId::monospace(12.0))
                            .desired_width(280.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("湍流模型").size(12.5).color(pal.text_muted));
                    egui::ComboBox::from_id_salt("openfoam_turb_combo")
                        .selected_text(self.openfoam_turbulence.label())
                        .show_ui(ui, |ui| {
                            for m in crate::openfoam::OpenFoamTurbulence::ALL {
                                ui.selectable_value(&mut self.openfoam_turbulence, m, m.label());
                            }
                        });
                    ui.add_space(8.0);
                    ui.label(RichText::new("稳态迭代").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.openfoam_max_iter)
                            .id_salt("openfoam_max_iter")
                            .font(egui::FontId::monospace(12.0))
                            .desired_width(64.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                if let Err(err) = &validation {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).size(11.5).color(pal.error));
                }
                if !has_mesh {
                    ui.add_space(4.0);
                    ui.label(RichText::new("当前没有网格：请先生成网格再导出或求解。").size(11.5).color(pal.error));
                }
                match &of_solver {
                    Ok(p) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(format!("已找到 {solver_name}: {p}")).size(11.5).color(pal.success));
                    }
                    Err(e) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(e).size(11.5).color(pal.text_muted));
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(has_mesh && has_of && valid_project && !solving && !self.gmsh_running && self.frame_export.is_none(), egui::Button::new("用 OpenFOAM 求解"))
                        .clicked()
                    {
                        solve_clicked = true;
                    }
                    if solving && ui.button("停止求解").clicked() {
                        cancel_clicked = true;
                    }
                    if ui
                        .add_enabled(has_mesh && valid_project && !solving && !self.gmsh_running && self.frame_export.is_none(), egui::Button::new("仅导出算例"))
                        .clicked()
                    {
                        export_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                if !self.openfoam_log.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("导出结果").size(12.0).strong().color(pal.text));
                    for line in &self.openfoam_log {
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
            self.start_openfoam_solve(ctx);
        }
        if export_clicked {
            if (self.mesh.is_none() || self.mesh_stale) && !self.do_generate_mesh() {
                self.openfoam_log = vec!["导出失败: 网格已过期且重新生成失败".to_owned()];
            } else if let Some(mesh) = &self.mesh {
                let dir = self.openfoam_dir.trim().to_owned();
                let out = std::path::Path::new(if dir.is_empty() { "physiccraft_openfoam" } else { &dir });
                let opts = crate::openfoam::OpenFoamOptions {
                    turbulence: self.openfoam_turbulence,
                    max_iterations: self.openfoam_max_iter.trim().parse::<u32>().unwrap_or(400),
                    bin_dir_override: self.openfoam_bin.clone(),
                };
                match crate::openfoam::write_openfoam_case(&self.project, &self.params, mesh, out, &opts) {
                    Ok(sum) => {
                        let out_q = shell_quote_path(&out.display().to_string());
                        let solver_cmd = match &of_solver {
                            Ok(p) => shell_quote_path(p),
                            Err(_) => sum.solver_name.to_owned(),
                        };
                        self.openfoam_log = vec![
                            format!("已导出 OpenFOAM 案例: {}", out.display()),
                            format!("网格: {} 单元 / {} 边界面组，求解器: {}", sum.n_cells, sum.n_patches, sum.solver_name),
                            format!("运行命令: cd {out_q} && {solver_cmd}"),
                        ];
                        self.push_log(LogLevel::Success, format!("已导出 OpenFOAM 案例: {}", out.display()));
                    }
                    Err(e) => {
                        self.openfoam_log = vec![format!("导出失败: {e}")];
                        self.push_log(LogLevel::Error, format!("导出 OpenFOAM 案例失败: {e}"));
                    }
                }
            }
        }
        if !open {
            self.openfoam_solver_cache = None;
        }
        self.show_openfoam = open;
    }

    /// Render the Gmsh external mesher & STEP/IGES CAD import dialog window.
    pub(super) fn ui_gmsh_window(&mut self, ctx: &egui::Context) {
        if !self.show_gmsh {
            return;
        }
        let mut open = self.show_gmsh;
        let mut close_clicked = false;
        let mut export_geo_clicked = false;
        let mut mesh_clicked = false;
        let mut cancel_gmsh_clicked = false;
        let pal = self.pal;
        let solving = self.solving;
        let gmsh_running = self.gmsh_running;

        let need_probe = self
            .gmsh_bin_cache
            .as_ref()
            .map_or(true, |(k, _)| k != &self.gmsh_bin);
        if need_probe {
            let probed = crate::gmsh::find_gmsh_binary(&self.gmsh_bin);
            self.gmsh_bin_cache = Some((self.gmsh_bin.clone(), probed));
        }
        let gmsh_probe = self
            .gmsh_bin_cache
            .as_ref()
            .map(|(_, r)| r.clone())
            .unwrap_or_else(|| crate::gmsh::find_gmsh_binary(&self.gmsh_bin));
        let has_gmsh = gmsh_probe.is_ok();

        egui::Window::new("Gmsh 外部网格器 / STEP 导入")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(510.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("Gmsh OpenCASCADE 3D 四面体网格划分").size(15.0).strong().color(pal.text));
                ui.label(
                    RichText::new("支持将当前参数化几何导出为 OpenCASCADE .geo，或直接导入 .step/.stp/.iges/.igs CAD 文件，调用 gmsh -3 生成网格并无缝加载。")
                        .size(11.5)
                        .color(pal.text_muted),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.radio_value(&mut self.gmsh_use_cad, false, "当前参数化几何");
                    ui.radio_value(&mut self.gmsh_use_cad, true, "导入 STEP / IGES CAD 文件");
                });
                ui.add_space(4.0);
                if self.gmsh_use_cad {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("CAD 路径").size(12.5).color(pal.text_muted));
                        ui.add(
                            egui::TextEdit::singleline(&mut self.gmsh_cad_path)
                                .id_salt("gmsh_cad_path")
                                .hint_text("/path/to/model.step 或 .iges")
                                .font(egui::FontId::monospace(12.0))
                                .desired_width(300.0)
                                .text_color(pal.text)
                                .background_color(pal.input_bg),
                        );
                    });
                    ui.add_space(4.0);
                }
                ui.horizontal(|ui| {
                    ui.label(RichText::new("输出目录").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.gmsh_dir)
                            .id_salt("gmsh_dir")
                            .font(egui::FontId::monospace(12.0))
                            .desired_width(280.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("gmsh 路径").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.gmsh_bin)
                            .id_salt("gmsh_bin")
                            .hint_text("留空自动从 PATH 查找 gmsh")
                            .font(egui::FontId::monospace(12.0))
                            .desired_width(280.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("目标尺寸 [m]").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.gmsh_target_size)
                            .id_salt("gmsh_target_size")
                            .hint_text("留空按当前网格预设自动估算")
                            .font(egui::FontId::monospace(12.0))
                            .desired_width(180.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                match &gmsh_probe {
                    Ok(p) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(format!("已找到 Gmsh: {p}")).size(11.5).color(pal.success));
                    }
                    Err(e) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(e).size(11.5).color(pal.text_muted));
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(has_gmsh && !solving && !gmsh_running && self.frame_export.is_none(), egui::Button::new("用 Gmsh 划分并加载"))
                        .clicked()
                    {
                        mesh_clicked = true;
                    }
                    if gmsh_running && ui.button("取消划分").clicked() {
                        cancel_gmsh_clicked = true;
                    }
                    if ui
                        .add_enabled(!gmsh_running, egui::Button::new("仅导出 .geo"))
                        .clicked()
                    {
                        export_geo_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                if self.gmsh_bnds_need_review {
                    let max_bnd = self.mesh.as_ref().map(|m| m.boundaries.len() as u32).unwrap_or(0);
                    if let Some(reason) = self.format_invalid_boundary_reason(max_bnd) {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!("物理场边界条件存在{reason}，请先修正后再求解。"))
                                .size(11.5)
                                .color(pal.error),
                        );
                    }
                }
                if !self.gmsh_log.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("Gmsh 输出").size(12.0).strong().color(pal.text));
                    for line in &self.gmsh_log {
                        ui.label(RichText::new(line).font(egui::FontId::monospace(11.0)).color(pal.text_muted));
                    }
                }
            });

        if close_clicked {
            open = false;
        }
        let build_opts = |this: &Self| -> Result<crate::gmsh::GmshOptions, String> {
            let source = if this.gmsh_use_cad {
                let cp = this.gmsh_cad_path.trim();
                if cp.is_empty() {
                    return Err("请先输入 STEP / IGES CAD 文件路径".to_owned());
                }
                crate::gmsh::GmshSource::CadFile(std::path::PathBuf::from(cp))
            } else {
                crate::gmsh::GmshSource::ParametricGeometry
            };
            let target_size = if this.gmsh_target_size.trim().is_empty() {
                None
            } else {
                let v = this
                    .gmsh_target_size
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| format!("无效的目标网格尺寸: '{}'", this.gmsh_target_size))?;
                Some(v)
            };
            let element_order = match this.project.mesh.element_order {
                crate::model::ElementOrder::LinearP1 => 1,
                crate::model::ElementOrder::QuadraticP2 => 2,
            };
            Ok(crate::gmsh::GmshOptions {
                source,
                target_size,
                feature_angle_deg: this.project.mesh.feature_angle_deg,
                gmsh_bin_override: this.gmsh_bin.clone(),
                binary_msh: false,
                element_order,
                reference_topology: this.mesh.as_ref().map(|m| m.topology.clone()),
            })
        };
        if export_geo_clicked {
            let dir = self.gmsh_dir.trim().to_owned();
            let out = std::path::Path::new(if dir.is_empty() { "physiccraft_gmsh" } else { &dir });
            match build_opts(self).and_then(|opts| {
                crate::gmsh::write_gmsh_geo(&self.project, &self.params, out, &opts)
            }) {
                Ok(geo) => {
                    let gmsh_cmd = match &gmsh_probe {
                        Ok(p) => shell_quote_path(p),
                        Err(_) => "gmsh".to_owned(),
                    };
                    self.gmsh_log = vec![
                        format!("已导出 OpenCASCADE 脚本: {}", geo.display()),
                        format!("手动运行: {gmsh_cmd} -3 -format msh4 {}", shell_quote_path(&geo.display().to_string())),
                    ];
                    self.push_log(LogLevel::Success, format!("已导出 Gmsh .geo: {}", geo.display()));
                }
                Err(e) => {
                    self.gmsh_log = vec![format!("导出失败: {e}")];
                    self.push_log(LogLevel::Error, format!("导出 Gmsh .geo 失败: {e}"));
                }
            }
        }
        if cancel_gmsh_clicked {
            self.gmsh_cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            self.gmsh_log.push("正在取消 Gmsh 网格划分...".to_owned());
        }
        if mesh_clicked && !self.gmsh_running && self.frame_export.is_none() {
            let dir = self.gmsh_dir.trim().to_owned();
            let out_dir = std::path::PathBuf::from(if dir.is_empty() { "physiccraft_gmsh" } else { &dir });
            match build_opts(self) {
                Ok(opts) => {
                    let project = self.project.clone();
                    let params = self.params.clone();
                    let (tx, rx) = std::sync::mpsc::channel();
                    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    self.gmsh_cancel = cancel.clone();
                    self.gmsh_rx = Some(rx);
                    self.gmsh_running = true;
                    self.gmsh_launch_rev = self.project_rev;
                    self.gmsh_launched_parametric = !self.gmsh_use_cad;
                    self.gmsh_launch_mesh_sig = self.current_mesh_sig();
                    self.gmsh_log = vec!["正在后台运行 Gmsh 网格划分...".to_owned()];
                    std::thread::spawn(move || {
                        let res = crate::gmsh::run_gmsh_mesher_cancellable(
                            &project, &params, &out_dir, &opts, &cancel,
                        );
                        let _ = tx.send(res);
                    });
                    ctx.request_repaint();
                }
                Err(e) => {
                    self.gmsh_log = vec![format!("网格划分失败: {e}")];
                    self.push_log(LogLevel::Error, format!("Gmsh 网格划分失败: {e}"));
                }
            }
        }
        if !open {
            self.gmsh_bin_cache = None;
        }
        self.show_gmsh = open;
    }

    /// Generate or refresh the read-only Elmer SIF preview buffer from the active project and mesh.
    pub(super) fn refresh_elmer_sif_preview(&mut self) {
        let Some(mesh) = &self.mesh else {
            self.elmer_sif_preview.clear();
            self.elmer_sif_preview_error = Some("当前没有网格：请先生成网格后再预览 SIF。".to_owned());
            return;
        };
        match self.build_elmer_options().and_then(|opts| {
            crate::sif::build_sif_text_with_options(&self.project, &self.params, mesh, &opts)
        }) {
            Ok(sif) => {
                self.elmer_sif_preview = sif;
                self.elmer_sif_preview_error = None;
            }
            Err(err) => {
                self.elmer_sif_preview.clear();
                self.elmer_sif_preview_error = Some(err);
            }
        }
    }

    /// Render the additional Elmer solver keywords escape-hatch editor with live static validation
    /// and a "预览 / 导出当前 SIF" action button.
    pub(super) fn ui_elmer_advanced_keywords_card(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        card(ui, pal, |ui| {
            ui.label(
                RichText::new("附加 Elmer 求解器关键字（高级逃生舱）")
                    .size(12.0)
                    .strong()
                    .color(pal.text),
            );
            ui.label(
                RichText::new("每行一个 `Key = Value`（`!` 开头为注释），将安全追加到每个生成的 Solver 区块内。")
                    .size(11.0)
                    .color(pal.text_muted),
            );
            ui.add_space(4.0);
            ui.add(
                egui::TextEdit::multiline(&mut self.project.study.elmer_additional_keywords)
                    .id_salt("elmer_additional_keywords")
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .font(egui::FontId::monospace(11.5))
                    .hint_text("Linear System Direct Method = UMFPACK\n! 自定义求解器参数")
                    .text_color(pal.text)
                    .background_color(pal.input_bg),
            );

            let check = crate::sif::validate_additional_elmer_keywords_with_options(
                &self.project.study.elmer_additional_keywords,
                self.project.study.elmer_linear_solver,
                self.project.study.elmer_mpi_procs,
                self.project.study.elmer_newton_line_search,
            );
            for err in &check.errors {
                ui.label(RichText::new(format!("× {err}")).size(11.0).color(pal.error));
            }
            for warn in &check.warnings {
                ui.label(RichText::new(format!("⚠ {warn}")).size(11.0).color(pal.warning));
            }
            if check.is_ok() && check.warnings.is_empty() && !check.valid_lines.is_empty() {
                ui.label(
                    RichText::new(format!("✓ 已校验 {} 条附加关键字", check.valid_lines.len()))
                        .size(11.0)
                        .color(pal.success),
                );
            }

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let has_mesh = self.mesh.is_some();
                if ui
                    .add_enabled(has_mesh, egui::Button::new("预览 / 导出当前 SIF"))
                    .clicked()
                {
                    self.refresh_elmer_sif_preview();
                    self.show_elmer_sif_preview = true;
                }
                if !has_mesh {
                    ui.label(RichText::new("需先生成网格").size(11.0).color(pal.text_faint));
                }
            });
        });
    }

    /// Render the multi-segment variable-step transient schedule editor for Elmer exports.
    pub(super) fn ui_elmer_transient_segments_card(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("多段变步长时间表（可选，留空则使用上方统一时间步）")
                    .size(11.0)
                    .color(pal.text_muted),
            );
            if ui.small_button("+ 添加段").clicked() {
                let default_dt = if self.elmer_dt.trim().is_empty() {
                    "0.1".to_owned()
                } else {
                    self.elmer_dt.trim().to_owned()
                };
                self.project
                    .study
                    .elmer_transient_segments
                    .push(crate::model::ElmerTransientSegment {
                        timestep_size: default_dt,
                        timestep_intervals: 5,
                        output_interval: 1,
                    });
            }
            if !self.project.study.elmer_transient_segments.is_empty()
                && ui.small_button("清空").clicked()
            {
                self.project.study.elmer_transient_segments.clear();
            }
        });
        let mut remove_idx: Option<usize> = None;
        for (idx, seg) in self
            .project
            .study
            .elmer_transient_segments
            .iter_mut()
            .enumerate()
        {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("段 #{}", idx + 1))
                        .size(11.0)
                        .color(pal.text_faint),
                );
                ui.label(RichText::new("Δt [s]").size(11.0).color(pal.text_muted));
                ui.add(
                    egui::TextEdit::singleline(&mut seg.timestep_size)
                        .id_salt(("elmer_seg_dt", idx))
                        .font(egui::FontId::monospace(11.0))
                        .desired_width(60.0)
                        .text_color(pal.text)
                        .background_color(pal.input_bg),
                );
                ui.label(RichText::new("步数").size(11.0).color(pal.text_muted));
                ui.add(
                    egui::DragValue::new(&mut seg.timestep_intervals)
                        .range(1..=100_000)
                        .speed(1),
                );
                ui.label(RichText::new("输出间隔").size(11.0).color(pal.text_muted));
                ui.add(
                    egui::DragValue::new(&mut seg.output_interval)
                        .range(1..=100_000)
                        .speed(1),
                );
                if ui.small_button("删除").clicked() {
                    remove_idx = Some(idx);
                }
            });
        }
        if let Some(idx) = remove_idx {
            self.project.study.elmer_transient_segments.remove(idx);
        }
        if !self.project.study.elmer_transient_segments.is_empty() {
            match crate::sif::eval_elmer_transient_segments(
                &self.project.study.elmer_transient_segments,
                &self.params,
                self.elmer_bdf_order,
            ) {
                Ok(mode) => {
                    let (n_frames, total_t) = crate::sif::summarize_elmer_transient_schedule(&mode);
                    ui.label(
                        RichText::new(format!(
                            "✓ {} 段有效（预期输出 {n_frames} 帧，末端 t ≈ {total_t:.4} s）",
                            self.project.study.elmer_transient_segments.len(),
                        ))
                        .size(11.0)
                        .color(pal.success),
                    );
                }
                Err(e) => {
                    ui.label(RichText::new(format!("× {e}")).size(11.0).color(pal.error));
                }
            }
        }
    }

    /// Render the read-only Elmer SIF preview & export modal window.
    pub(super) fn ui_elmer_sif_preview_window(&mut self, ctx: &egui::Context) {
        if !self.show_elmer_sif_preview {
            return;
        }
        let mut open = self.show_elmer_sif_preview;
        let mut refresh_clicked = false;
        let mut export_clicked = false;
        let mut close_clicked = false;
        let pal = self.pal;
        let has_mesh = self.mesh.is_some();

        egui::Window::new("预览 / 导出 Elmer SIF")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([620.0, 440.0])
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.add_enabled(has_mesh, egui::Button::new("刷新预览")).clicked() {
                        refresh_clicked = true;
                    }
                    if ui
                        .add_enabled(
                            has_mesh,
                            egui::Button::new("导出完整算例 (case.sif)"),
                        )
                        .clicked()
                    {
                        export_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                ui.add_space(6.0);
                if let Some(err) = &self.elmer_sif_preview_error {
                    ui.label(RichText::new(format!("生成失败：{err}")).size(11.5).color(pal.error));
                } else {
                    let mut preview_buf = self.elmer_sif_preview.as_str();
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut preview_buf)
                                    .id_salt("elmer_sif_preview_text")
                                    .font(egui::FontId::monospace(11.0))
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(22)
                                    .interactive(true)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                        });
                }
            });

        if close_clicked {
            open = false;
        }
        if refresh_clicked {
            self.refresh_elmer_sif_preview();
        }
        if export_clicked {
            if let Some(mesh) = &self.mesh {
                let dir = self.export_dir.trim().to_owned();
                let out = std::path::Path::new(if dir.is_empty() { "physiccraft_elmer" } else { &dir });
                match self.build_elmer_options().and_then(|opts| {
                    crate::sif::write_elmer_case_with_options(
                        &self.project,
                        &self.params,
                        mesh,
                        out,
                        &opts,
                    )
                }) {
                    Ok(sif_path) => {
                        self.refresh_elmer_sif_preview();
                        let msg = format!("已导出 Elmer 算例: {}", sif_path.display());
                        self.export_log = vec![msg.clone()];
                        self.push_log(LogLevel::Success, msg);
                    }
                    Err(e) => {
                        let msg = format!("导出失败: {e}");
                        self.elmer_sif_preview_error = Some(e.clone());
                        self.export_log = vec![msg.clone()];
                        self.push_log(LogLevel::Error, msg);
                    }
                }
            }
        }
        self.show_elmer_sif_preview = open;
    }
}
