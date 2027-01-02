//! Physics & boundary-condition settings panels.

//! Settings panel (centre-left dock): context-sensitive forms for every node
//! in the Model Builder tree, with live expression validation.

use super::widgets::{card, draw_icon, pill_button, section_title, Icon};
use super::*;
use crate::expr;
use crate::geometry::{boundary_id, domain_of_boundary};
use crate::model::{
    CurrentBc, CurrentBcKind, ElectroBc, ElectroBcKind, FluidBc, FluidBcKind, HeatBc, HeatBcKind,
    SolidBc, SolidBcKind,
};
use crate::theme::Palette;

/// Evaluate an expression that may use x/y/z (when `sample` is Some) plus parameters.
use super::settings::{expr_field, format_prescribed_disp_summary, hint_card};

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

    pub(super) fn boundary_sample(&self, bid: u32) -> Option<[f64; 3]> {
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

    pub(crate) fn bc_applies_to_boundary(
        boundary: u32,
        named_selection_id: Option<&str>,
        named_selections: &[crate::model::NamedSelection],
        bid: u32,
    ) -> bool {
        if let Some(ns_id) = named_selection_id.map(str::trim).filter(|s| !s.is_empty()) {
            return named_selections
                .iter()
                .find(|n| n.id == ns_id)
                .is_some_and(|ns| {
                    ns.dim == crate::topology::EntityDim::Face
                        && !ns.resolved_ids.is_empty()
                        && ns.resolved_ids.contains(&bid)
                });
        }
        boundary == bid
    }

    /// Whether a boundary condition should appear in the interactive BC editor for `bid`.
    /// Unlike `bc_applies_to_boundary` (strictly fail-closed for summaries), broken
    /// named-selection bindings (missing, non-Face, or empty `resolved_ids`) stay accessible
    /// on their stored `boundary` (or on face 1 if `boundary` is out of range for `max_bnd`)
    /// so the user can rebind or remove them.
    pub(crate) fn bc_editable_on_boundary(
        boundary: u32,
        named_selection_id: Option<&str>,
        named_selections: &[crate::model::NamedSelection],
        bid: u32,
        max_bnd: u32,
    ) -> bool {
        if Self::bc_applies_to_boundary(boundary, named_selection_id, named_selections, bid) {
            return true;
        }
        if let Some(ns_id) = named_selection_id.map(str::trim).filter(|s| !s.is_empty()) {
            let is_valid = named_selections.iter().find(|n| n.id == ns_id).is_some_and(|ns| {
                ns.dim == crate::topology::EntityDim::Face && !ns.resolved_ids.is_empty()
            });
            if !is_valid {
                return boundary == bid
                    || (bid == 1 && max_bnd > 0 && (boundary == 0 || boundary > max_bnd));
            }
        }
        false
    }

    pub(super) fn bc_summary(&self, bid: u32) -> (String, bool) {
        match self.project.physics.kind {
            PhysicsKind::HeatTransfer => {
                let list: Vec<&HeatBc> = self.project.physics.heat.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)).collect();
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
                let list: Vec<&ElectroBc> = self.project.physics.electro.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)).collect();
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
                let list: Vec<&CurrentBc> = self.project.physics.current.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)).collect();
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
                for b in self.project.physics.current.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)) {
                    parts.push(match b.kind {
                        CurrentBcKind::Ground => "接地 V=0".to_owned(),
                        CurrentBcKind::Potential => format!("V={}", b.value),
                        CurrentBcKind::NormalCurrentDensity => format!("Jn={}", b.value),
                    });
                }
                for b in self.project.physics.heat.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)) {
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
                    for b in self.project.physics.current.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)) {
                        parts.push(match b.kind {
                            CurrentBcKind::Ground => "V=0".to_owned(),
                            CurrentBcKind::Potential => format!("V={}", b.value),
                            CurrentBcKind::NormalCurrentDensity => format!("Jn={}", b.value),
                        });
                    }
                }
                if pk.uses_heat() {
                    for b in self.project.physics.heat.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)) {
                        parts.push(match b.kind {
                            HeatBcKind::Temperature => format!("T={}", b.value),
                            HeatBcKind::HeatFlux => format!("q={}", b.value),
                            HeatBcKind::Convection => format!("h={}, T∞={}", b.h, b.t_inf),
                        });
                    }
                }
                for b in self.project.physics.solid.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)) {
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
                for b in self.project.physics.fluid.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)) {
                    parts.push(match b.kind {
                        FluidBcKind::Wall => "无滑移壁面 u=0".to_owned(),
                        FluidBcKind::Inlet => format!("入口 u=({},{},{})", b.velocity[0], b.velocity[1], b.velocity[2]),
                        FluidBcKind::Outlet => format!("出口 p={}", b.pressure),
                        FluidBcKind::Symmetry => "对称面 u·n=0".to_owned(),
                    });
                }
                if self.project.physics.kind == PhysicsKind::ConjugateHeatTransfer {
                    for b in self.project.physics.heat.boundaries.iter().filter(|b| Self::bc_applies_to_boundary(b.boundary, b.named_selection_id.as_deref(), &self.project.named_selections, bid)) {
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

    pub(super) fn settings_physics(&mut self, ui: &mut egui::Ui, pal: &Palette) {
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
        if matches!(kind, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating) {
            let mut axi_changed = false;
            card(ui, pal, |ui| {
                ui.add_enabled_ui(!self.solving, |ui| {
                    axi_changed |= ui
                        .checkbox(
                            &mut self.project.physics.heat.axisymmetric,
                            "2D 轴对称 (r = X ≥ 0, z = Z，绕 X = 0 旋转)",
                        )
                        .changed();
                });
                if self.project.physics.heat.axisymmetric {
                    ui.label(
                        RichText::new("启用柱坐标 2πr 加权传导、热容与对流/热通量积分，派生值自动按旋转测度计算。要求 X ≥ 0、多域 Y 坐标范围一致；虚拟 ±Y 面自动忽略。")
                            .size(11.0)
                            .color(pal.text_faint),
                    );
                }
            });
            if axi_changed {
                self.solution = None;
                self.invalidate_results();
            }
        }
        if matches!(
            kind,
            PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress
        ) {
            let params_snap = self.params.clone();
            let mut form_changed = false;
            let mut thickness_changed = false;
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("力学假定").size(12.5).color(pal.text_muted));
                    ui.add_enabled_ui(!self.solving, |ui| {
                        egui::ComboBox::from_id_salt("solid_formulation_combo")
                            .selected_text(self.project.physics.solid.formulation.label())
                            .width(172.0)
                            .show_ui(ui, |ui| {
                                for f in crate::model::SolidFormulation::all() {
                                    if ui
                                        .selectable_value(
                                            &mut self.project.physics.solid.formulation,
                                            f,
                                            f.label(),
                                        )
                                        .changed()
                                    {
                                        form_changed = true;
                                    }
                                }
                            });
                    });
                });
                match self.project.physics.solid.formulation {
                    crate::model::SolidFormulation::Full3D => {}
                    crate::model::SolidFormulation::PlaneStress
                    | crate::model::SolidFormulation::PlaneStrain => {
                        thickness_changed |= expr_field(
                            ui,
                            pal,
                            "参考厚度 d_z (元数据)",
                            "solid_plane_t",
                            &mut self.project.physics.solid.thickness,
                            &params_snap,
                            None,
                            "m",
                            1000.0,
                            "mm",
                        );
                        let hint = if self.project.physics.solid.formulation
                            == crate::model::SolidFormulation::PlaneStress
                        {
                            "XY 平面应力 (σ_zz = 0, u_z = 0)：适合薄板受面内载荷。"
                        } else {
                            "XY 平面应变 (ε_zz = 0, u_z = 0)：适合长柱/坝体横截面。"
                        };
                        ui.label(RichText::new(hint).size(11.0).color(pal.text_faint));
                    }
                    crate::model::SolidFormulation::Axisymmetric2D => {
                        ui.label(
                            RichText::new("2D 轴对称 (r = X ≥ 0, z = Z, u_y = 0)：自动计入环向应变 ε_θ = u_r/r 与 2πr 柱坐标积分。要求 X ≥ 0、多域 Y 坐标范围一致；虚拟 ±Y 面自动忽略。")
                                .size(11.0)
                                .color(pal.text_faint),
                        );
                    }
                }
            });
            if form_changed {
                self.solution = None;
                self.deform_anim_playing = false;
                self.deform_anim_active = false;
                self.deform_anim_phase = 0.0;
                self.deform_anim_case_ptr = 0;
                self.invalidate_results();
            } else if thickness_changed {
                self.project_rev = self.project_rev.wrapping_add(1);
            }
        }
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
                            ui.push_id(("dom_eq", d), |ui| {
                                crate::math_render::equation_box(
                                    ui,
                                    &mut self.math_cache,
                                    &latex,
                                    12.5,
                                    pal.text,
                                    pal.input_bg,
                                    pal.stroke,
                                );
                            });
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
                        native_tag: None,
                        native_name: None,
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

    fn named_selection_picker(
        ui: &mut egui::Ui,
        pal: &Palette,
        salt: (&str, u32, usize),
        selections: &[crate::model::NamedSelection],
        current_id: &mut Option<String>,
        bc_boundary: &mut u32,
        current_bid: u32,
    ) -> bool {
        let mut changed = false;
        let face_sels: Vec<&crate::model::NamedSelection> = selections
            .iter()
            .filter(|s| s.dim == crate::topology::EntityDim::Face)
            .collect();
        let active_sel = current_id
            .as_deref()
            .and_then(|id| selections.iter().find(|s| s.id == id));
        let selected_text = match (current_id.as_deref(), active_sel) {
            (None, _) | (Some(""), _) => "显式边界编号（兼容）".to_owned(),
            (Some(_), Some(ns)) if ns.dim != crate::topology::EntityDim::Face => {
                format!("{} ({} · 维度不符 ⚠)", ns.name, ns.dim.label())
            }
            (Some(_), Some(ns)) => {
                let warn = if ns.status != crate::topology::RebindStatus::Resolved
                    || ns.resolved_ids.is_empty()
                {
                    " ⚠"
                } else {
                    ""
                };
                format!("{} ({}){}", ns.name, ns.resolved_ids.len(), warn)
            }
            (Some(missing), None) => format!("缺失: {missing} ⚠"),
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new("选择集").size(11.5).color(pal.text_muted));
            egui::ComboBox::from_id_salt(salt)
                .selected_text(selected_text)
                .width(175.0)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(current_id.is_none(), "显式边界编号（兼容）").clicked()
                        && current_id.is_some()
                    {
                        *current_id = None;
                        *bc_boundary = current_bid;
                        changed = true;
                    }
                    for ns in face_sels {
                        let is_sel = current_id.as_deref() == Some(ns.id.as_str());
                        let tag = match ns.status {
                            crate::topology::RebindStatus::Resolved => "已解析",
                            crate::topology::RebindStatus::Partial => "部分⚠",
                            crate::topology::RebindStatus::Unresolved => "未解析⚠",
                        };
                        let lbl = format!("{} ({} 面 · {tag})", ns.name, ns.resolved_ids.len());
                        if ui.selectable_label(is_sel, lbl).clicked() && !is_sel {
                            *current_id = Some(ns.id.clone());
                            changed = true;
                        }
                    }
                });
        });
        if let Some(id) = current_id.as_deref().filter(|s| !s.is_empty()) {
            match active_sel {
                Some(ns) if ns.dim != crate::topology::EntityDim::Face => {
                    ui.colored_label(
                        pal.error,
                        format!(
                            "⚠ 选择集「{}」维度为「{}」（边界面条件仅支持「面」维度），求解将被阻止",
                            ns.name,
                            ns.dim.label()
                        ),
                    );
                }
                Some(ns)
                    if ns.status == crate::topology::RebindStatus::Resolved
                        && !ns.resolved_ids.is_empty() => {}
                Some(ns) => {
                    let diag = ns.status_message.as_deref().unwrap_or("无详细诊断");
                    ui.colored_label(
                        if ns.status == crate::topology::RebindStatus::Partial { pal.warning } else { pal.error },
                        format!("⚠ 选择集「{}」{}：{diag}", ns.name, ns.status.label()),
                    );
                }
                None => {
                    ui.colored_label(pal.error, format!("⚠ 引用的命名选择集 '{id}' 不存在，求解将被阻止"));
                }
            }
        }
        changed
    }

    pub(super) fn heat_bc_editor(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        bid: u32,
        params: &HashMap<String, f64>,
        sample: Option<[f64; 3]>,
    ) {
        let mut drafts: Vec<HeatBc> = self
            .project
            .physics
            .heat
            .boundaries
            .iter()
            .filter(|b| {
                let max_bnd = self.mesh.as_ref().map_or(0, |m| m.boundaries.len() as u32);
                Self::bc_editable_on_boundary(
                    b.boundary,
                    b.named_selection_id.as_deref(),
                    &self.project.named_selections,
                    bid,
                    max_bnd,
                )
            })
            .cloned()
            .collect();
        let matched_ids: std::collections::HashSet<u32> = drafts.iter().map(|b| b.id).collect();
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
                if Self::named_selection_picker(ui, pal, ("hbc_ns", bid, di), &self.project.named_selections, &mut bc.named_selection_id, &mut bc.boundary, bid) {
                    changed = true;
                }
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
            drafts.push(HeatBc { id: next_id, boundary: bid, kind: k, value, h, t_inf, selection: None, named_selection_id: None });
            changed = true;
        }
        if changed {
            self.project.physics.heat.boundaries.retain(|b| !matched_ids.contains(&b.id));
            self.project.physics.heat.boundaries.extend(drafts);
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    pub(super) fn electro_bc_editor(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        bid: u32,
        params: &HashMap<String, f64>,
        sample: Option<[f64; 3]>,
    ) {
        let mut drafts: Vec<ElectroBc> = self
            .project
            .physics
            .electro
            .boundaries
            .iter()
            .filter(|b| {
                let max_bnd = self.mesh.as_ref().map_or(0, |m| m.boundaries.len() as u32);
                Self::bc_editable_on_boundary(
                    b.boundary,
                    b.named_selection_id.as_deref(),
                    &self.project.named_selections,
                    bid,
                    max_bnd,
                )
            })
            .cloned()
            .collect();
        let matched_ids: std::collections::HashSet<u32> = drafts.iter().map(|b| b.id).collect();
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
                if Self::named_selection_picker(ui, pal, ("ebc_ns", bid, di), &self.project.named_selections, &mut bc.named_selection_id, &mut bc.boundary, bid) {
                    changed = true;
                }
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
            drafts.push(ElectroBc { id: next_id, boundary: bid, kind: k, value, selection: None, named_selection_id: None });
            changed = true;
        }
        if changed {
            self.project.physics.electro.boundaries.retain(|b| !matched_ids.contains(&b.id));
            self.project.physics.electro.boundaries.extend(drafts);
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    pub(super) fn current_bc_editor(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        bid: u32,
        params: &HashMap<String, f64>,
        sample: Option<[f64; 3]>,
    ) {
        let mut drafts: Vec<CurrentBc> = self
            .project
            .physics
            .current
            .boundaries
            .iter()
            .filter(|b| {
                let max_bnd = self.mesh.as_ref().map_or(0, |m| m.boundaries.len() as u32);
                Self::bc_editable_on_boundary(
                    b.boundary,
                    b.named_selection_id.as_deref(),
                    &self.project.named_selections,
                    bid,
                    max_bnd,
                )
            })
            .cloned()
            .collect();
        let matched_ids: std::collections::HashSet<u32> = drafts.iter().map(|b| b.id).collect();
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
                if Self::named_selection_picker(ui, pal, ("cbc_ns", bid, di), &self.project.named_selections, &mut bc.named_selection_id, &mut bc.boundary, bid) {
                    changed = true;
                }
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
            drafts.push(CurrentBc { id: next_id, boundary: bid, kind: k, value, selection: None, named_selection_id: None });
            changed = true;
        }
        if changed {
            self.project.physics.current.boundaries.retain(|b| !matched_ids.contains(&b.id));
            self.project.physics.current.boundaries.extend(drafts);
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    // -----------------------------------------------------------------------
    // Results
    // -----------------------------------------------------------------------


    pub(super) fn fluid_bc_editor(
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
            .filter(|b| {
                let max_bnd = self.mesh.as_ref().map_or(0, |m| m.boundaries.len() as u32);
                Self::bc_editable_on_boundary(
                    b.boundary,
                    b.named_selection_id.as_deref(),
                    &self.project.named_selections,
                    bid,
                    max_bnd,
                )
            })
            .cloned()
            .collect();
        let matched_ids: std::collections::HashSet<u32> = drafts.iter().map(|b| b.id).collect();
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
                if Self::named_selection_picker(ui, pal, ("fbc_ns", bid, di), &self.project.named_selections, &mut bc.named_selection_id, &mut bc.boundary, bid) {
                    changed = true;
                }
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
                named_selection_id: None,
            });
            changed = true;
        }
        if changed {
            self.project.physics.fluid.boundaries.retain(|b| !matched_ids.contains(&b.id));
            self.project.physics.fluid.boundaries.extend(drafts);
            self.solution = None;
            self.invalidate_results();
        }
    }

    pub(super) fn solid_bc_editor(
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
            .filter(|b| {
                let max_bnd = self.mesh.as_ref().map_or(0, |m| m.boundaries.len() as u32);
                Self::bc_editable_on_boundary(
                    b.boundary,
                    b.named_selection_id.as_deref(),
                    &self.project.named_selections,
                    bid,
                    max_bnd,
                )
            })
            .cloned()
            .collect();
        let matched_ids: std::collections::HashSet<u32> = drafts.iter().map(|b| b.id).collect();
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
                if Self::named_selection_picker(ui, pal, ("sbc_ns", bid, di), &self.project.named_selections, &mut bc.named_selection_id, &mut bc.boundary, bid) {
                    changed = true;
                }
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
                named_selection_id: None,
            });
            changed = true;
        }
        if changed {
            self.project.physics.solid.boundaries.retain(|b| !matched_ids.contains(&b.id));
            self.project.physics.solid.boundaries.extend(drafts);
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

}

#[cfg(test)]
mod tests {
    use super::WorkbenchApp;
    use crate::model::{NamedSelection, SelectionRule};
    use crate::topology::{EntityDim, RebindStatus};

    #[test]
    fn bc_applies_to_boundary_fails_closed_when_selection_deleted_unresolved_or_wrong_dim() {
        let unresolved = NamedSelection {
            id: "ns_1".into(),
            name: "EmptyFaces".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::ExplicitEntities { entities: vec![] },
            resolved_ids: vec![],
            status: RebindStatus::Unresolved,
            status_message: None,
        };
        let wrong_dim = NamedSelection {
            id: "ns_2".into(),
            name: "DomainSel".into(),
            dim: EntityDim::Domain,
            rule: SelectionRule::ExplicitEntities { entities: vec![] },
            resolved_ids: vec![3],
            status: RebindStatus::Resolved,
            status_message: None,
        };
        let valid = NamedSelection {
            id: "ns_3".into(),
            name: "InletFaces".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::ExplicitEntities { entities: vec![] },
            resolved_ids: vec![5],
            status: RebindStatus::Resolved,
            status_message: None,
        };

        let sels = vec![unresolved, wrong_dim, valid];

        // Deleted selection must NOT fall back to stored boundary == 3.
        assert!(!WorkbenchApp::bc_applies_to_boundary(3, Some("ns_deleted"), &sels, 3));
        // Unresolved Face selection must NOT fall back to stored boundary == 3.
        assert!(!WorkbenchApp::bc_applies_to_boundary(3, Some("ns_1"), &sels, 3));
        // Wrong-dimension selection must NOT fall back to stored boundary == 3.
        assert!(!WorkbenchApp::bc_applies_to_boundary(3, Some("ns_2"), &sels, 3));
        // Valid Face selection matches resolved_ids (5), not stored placeholder (3).
        assert!(WorkbenchApp::bc_applies_to_boundary(3, Some("ns_3"), &sels, 5));
        assert!(!WorkbenchApp::bc_applies_to_boundary(3, Some("ns_3"), &sels, 3));
        // Direct boundary BC (no named_selection_id) still matches stored boundary.
        assert!(WorkbenchApp::bc_applies_to_boundary(3, None, &sels, 3));

        // Editor visibility: broken bindings remain reachable on their stored boundary (or face 1 if out of range),
        // while valid bindings only appear on their resolved faces.
        assert!(WorkbenchApp::bc_editable_on_boundary(3, Some("ns_deleted"), &sels, 3, 6));
        assert!(!WorkbenchApp::bc_editable_on_boundary(3, Some("ns_deleted"), &sels, 4, 6));
        assert!(WorkbenchApp::bc_editable_on_boundary(99, Some("ns_deleted"), &sels, 1, 6));
        assert!(WorkbenchApp::bc_editable_on_boundary(3, Some("ns_1"), &sels, 3, 6));
        assert!(WorkbenchApp::bc_editable_on_boundary(3, Some("ns_2"), &sels, 3, 6));
        assert!(WorkbenchApp::bc_editable_on_boundary(3, Some("ns_3"), &sels, 5, 6));
        assert!(!WorkbenchApp::bc_editable_on_boundary(3, Some("ns_3"), &sels, 3, 6));
    }
}
