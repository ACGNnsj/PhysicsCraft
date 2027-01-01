//! Named Selection Manager inspector panel (`Selection::NamedSelections` / `Selection::NamedSelection`).

use super::*;
use crate::model::{NamedSelection, SelectionRule};
use crate::topology::{EntityDim, RebindConfig, RebindStatus};
use eframe::egui::{self, RichText};

impl WorkbenchApp {
    pub(super) fn settings_named_selections(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        focused: Option<usize>,
    ) {
        let mut pending_highlight: Option<(EntityDim, Vec<u32>)> = None;
        let mut pending_delete: Option<usize> = None;
        let mut pending_dup: Option<usize> = None;
        let mut pending_add_picked: Option<usize> = None;
        let mut pending_remove_picked: Option<usize> = None;
        let mut pending_create_empty = false;
        let mut pending_create_from_picked = false;
        let mut pending_resolve = false;

        ui.horizontal_wrapped(|ui| {
            if ui.button("➕ 从视口创建").on_hover_text("将当前 3D 视口选中实体创建为命名选择集").clicked() {
                pending_create_from_picked = true;
            }
            if ui.button("➕ 新建包围盒").on_hover_text("新建基于空间包围盒规则的面选择集").clicked() {
                pending_create_empty = true;
            }
            if ui
                .button("🔄 重新解析")
                .on_hover_text("根据当前网格拓扑与参数重新解析所有命名选择集")
                .clicked()
            {
                pending_resolve = true;
            }
        });
        ui.add_space(6.0);

        if self.project.named_selections.is_empty() {
            ui.label(
                RichText::new("暂无命名选择集。可在 3D 视口选择域/面/边/点后点击「+选择集」，或在上方新建包围盒规则。")
                    .size(12.0)
                    .color(pal.text_muted),
            );
            if pending_create_from_picked {
                self.create_named_selection_from_picked();
            }
            if pending_create_empty {
                self.create_default_bbox_named_selection();
            }
            return;
        }

        let sel_idx = focused
            .unwrap_or(self.target_ns_idx)
            .min(self.project.named_selections.len() - 1);
        self.target_ns_idx = sel_idx;

        // Compact selector list
        egui::Frame::new()
            .fill(pal.panel_alt)
            .inner_margin(egui::Margin::same(6))
            .corner_radius(egui::CornerRadius::same(5))
            .show(ui, |ui| {
                for (i, ns) in self.project.named_selections.iter().enumerate() {
                    let (badge, badge_color) = status_badge(ns.status, pal);
                    let is_cur = i == sel_idx;
                    ui.horizontal(|ui| {
                        let label = format!("{} [{}] ({})", ns.name, ns.dim.label(), ns.resolved_ids.len());
                        if ui.selectable_label(is_cur, label).clicked() {
                            self.selection = Selection::NamedSelection(i);
                            self.target_ns_idx = i;
                        }
                        ui.label(RichText::new(badge).size(10.5).color(badge_color));
                    });
                }
            });

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);

        // Inspector for currently selected NamedSelection
        if let Some(ns) = self.project.named_selections.get_mut(sel_idx) {
            let (badge, badge_color) = status_badge(ns.status, pal);
            ui.horizontal(|ui| {
                ui.label(RichText::new("状态:").strong());
                ui.label(RichText::new(badge).color(badge_color).strong());
                ui.label(
                    RichText::new(format!("· {} · 已解析 {} 项", ns.dim.label(), ns.resolved_ids.len()))
                        .size(11.5)
                        .color(pal.text_muted),
                );
            });
            if let Some(msg) = &ns.status_message {
                if ns.status != RebindStatus::Resolved {
                    ui.colored_label(badge_color, format!("⚠ {msg}"));
                }
            }
            ui.add_space(4.0);

            ui.horizontal(|ui| {
                ui.label("名称:");
                ui.text_edit_singleline(&mut ns.name);
            });
            ui.horizontal(|ui| {
                ui.label("标识 ID:");
                ui.label(RichText::new(&ns.id).monospace().size(11.5).color(pal.text_muted));
            });
            ui.add_space(4.0);

            ui.horizontal_wrapped(|ui| {
                if ui.button("🔍 视口高亮定位").clicked() {
                    pending_highlight = Some((ns.dim, ns.resolved_ids.clone()));
                }
                if ui.button("📋 复制").clicked() {
                    pending_dup = Some(sel_idx);
                }
                if ui.button("🗑 删除").clicked() {
                    pending_delete = Some(sel_idx);
                }
            });

            ui.add_space(6.0);
            ui.label(RichText::new("选择规则").strong());
            let mut switch_rule = None;
            ui.horizontal(|ui| {
                let is_exp = matches!(ns.rule, SelectionRule::ExplicitEntities { .. });
                let is_box = matches!(ns.rule, SelectionRule::BoundingBox { .. });
                let is_nat = matches!(ns.rule, SelectionRule::NativeGroup { .. });
                if ui.selectable_label(is_exp, "显式实体").clicked() && !is_exp {
                    switch_rule = Some(0);
                }
                if ui.selectable_label(is_box, "包围盒").clicked() && !is_box {
                    switch_rule = Some(1);
                }
                if ui.selectable_label(is_nat, "原生组").clicked() && !is_nat {
                    switch_rule = Some(2);
                }
            });
            if let Some(kind) = switch_rule {
                ns.rule = match kind {
                    0 => SelectionRule::ExplicitEntities { entities: Vec::new() },
                    1 => SelectionRule::BoundingBox {
                        min: ["-1".into(), "-1".into(), "-1".into()],
                        max: ["1".into(), "1".into(), "1".into()],
                    },
                    _ => SelectionRule::NativeGroup {
                        tag: None,
                        name: ns.name.clone(),
                    },
                };
            }

            match &mut ns.rule {
                SelectionRule::ExplicitEntities { entities } => {
                    ui.label(
                        RichText::new(format!("已记录 {} 个带几何签名的实体引用", entities.len()))
                            .size(11.5)
                            .color(pal.text_muted),
                    );
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("+ 追加视口选中").clicked() {
                            pending_add_picked = Some(sel_idx);
                        }
                        if ui.button("− 移除视口选中").clicked() {
                            pending_remove_picked = Some(sel_idx);
                        }
                    });
                }
                SelectionRule::BoundingBox { min, max } => {
                    egui::Grid::new(("ns_bbox_grid", sel_idx))
                        .num_columns(3)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            ui.label("轴");
                            ui.label("最小 (m)");
                            ui.label("最大 (m)");
                            ui.end_row();
                            for (i, axis) in ["X", "Y", "Z"].iter().enumerate() {
                                ui.label(*axis);
                                ui.add(egui::TextEdit::singleline(&mut min[i]).desired_width(80.0));
                                ui.add(egui::TextEdit::singleline(&mut max[i]).desired_width(80.0));
                                ui.end_row();
                            }
                        });
                }
                SelectionRule::NativeGroup { tag, name } => {
                    ui.horizontal(|ui| {
                        ui.label("原生组名:");
                        ui.text_edit_singleline(name);
                    });
                    let mut tag_str = tag.map(|t| t.to_string()).unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.label("物理组标签:");
                        if ui.add(egui::TextEdit::singleline(&mut tag_str).desired_width(80.0)).changed() {
                            *tag = tag_str.trim().parse::<i64>().ok();
                        }
                    });
                }
            }
        }

        if pending_create_from_picked {
            self.create_named_selection_from_picked();
        }
        if pending_create_empty {
            self.create_default_bbox_named_selection();
        }
        if let Some((dim, ids)) = pending_highlight {
            self.pick_mode = dim;
            self.picked_entities = ids;
            self.hovered_entity = None;
            if dim == EntityDim::Face {
                self.selected_boundary = self.picked_entities.first().copied();
            }
            self.push_log(
                LogLevel::Info,
                format!("已在视口高亮定位 {} 个{}实体", self.picked_entities.len(), dim.label()),
            );
        }
        if let Some(idx) = pending_add_picked {
            self.append_picked_to_existing_ns(idx);
        }
        if let Some(idx) = pending_remove_picked {
            self.remove_picked_from_existing_ns(idx);
        }
        if let Some(idx) = pending_dup {
            self.history.apply_system_mutation(&mut self.project, |p| {
                if let Some(orig) = p.named_selections.get(idx).cloned() {
                    let new_id = p.next_named_selection_id();
                    let mut copy = orig;
                    copy.id = new_id;
                    copy.name = format!("{} (副本)", copy.name);
                    p.named_selections.push(copy);
                }
            });
            let new_idx = self.project.named_selections.len().saturating_sub(1);
            self.selection = Selection::NamedSelection(new_idx);
        }
        if let Some(idx) = pending_delete {
            self.history.apply_system_mutation(&mut self.project, |p| {
                if idx < p.named_selections.len() {
                    p.named_selections.remove(idx);
                }
            });
            self.selection = Selection::NamedSelections;
        }
        if pending_resolve {
            if let Some(mesh) = self.mesh.clone() {
                let params = self.params.clone();
                self.history.apply_system_mutation(&mut self.project, |p| {
                    let diag = mesh.topology.bbox_diagonal(mesh.bbox);
                    let cfg = RebindConfig::default();
                    for ns in &mut p.named_selections {
                        ns.resolve(&mesh.topology, &params, diag, &cfg);
                    }
                });
                self.push_log(LogLevel::Success, "已重新解析所有命名选择集");
            } else {
                self.push_log(LogLevel::Warn, "尚未生成网格，无法解析命名选择集");
            }
        }
    }

    fn create_default_bbox_named_selection(&mut self) {
        let mut created_idx = 0usize;
        self.history.apply_system_mutation(&mut self.project, |p| {
            let id = p.next_named_selection_id();
            let name = format!("盒选择_{}", p.named_selections.len() + 1);
            p.named_selections.push(NamedSelection {
                id,
                name,
                dim: EntityDim::Face,
                rule: SelectionRule::BoundingBox {
                    min: ["-1".into(), "-1".into(), "-1".into()],
                    max: ["1".into(), "1".into(), "1".into()],
                },
                resolved_ids: Vec::new(),
                status: RebindStatus::Unresolved,
                status_message: Some("请调整包围盒范围后重新解析".into()),
            });
            created_idx = p.named_selections.len() - 1;
        });
        self.selection = Selection::NamedSelection(created_idx);
    }

    fn remove_picked_from_existing_ns(&mut self, ns_idx: usize) {
        if self.picked_entities.is_empty() {
            return;
        }
        let picked = self.picked_entities.clone();
        let mesh_opt = self.mesh.clone();
        let params = self.params.clone();
        self.history.apply_system_mutation(&mut self.project, |p| {
            let Some(ns) = p.named_selections.get_mut(ns_idx) else {
                return;
            };
            if let SelectionRule::ExplicitEntities { entities } = &mut ns.rule {
                entities.retain(|e| !e.entity_id.is_some_and(|id| picked.contains(&id)));
            }
            ns.resolved_ids.retain(|id| !picked.contains(id));
            if let Some(mesh) = &mesh_opt {
                let diag = mesh.topology.bbox_diagonal(mesh.bbox);
                ns.resolve(&mesh.topology, &params, diag, &RebindConfig::default());
            }
        });
        self.push_log(LogLevel::Info, "已从命名选择集中移除视口选中实体");
    }
}

fn status_badge(status: RebindStatus, pal: &Palette) -> (&'static str, egui::Color32) {
    match status {
        RebindStatus::Resolved => ("已解析", pal.success),
        RebindStatus::Partial => ("部分解析", pal.warning),
        RebindStatus::Unresolved => ("未解析", pal.error),
    }
}
