//! Graphics panel: offscreen wgpu viewport, orbit camera, ray-cast picking,
//! axis triad, colorbar, probe markers and draggable clip-plane control.

use super::widgets::{draw_icon, paint_icon_tile, with_alpha, Icon};
use super::*;
use crate::geometry::{bin_of_boundary, boundary_name};
use crate::results::{colormap_rgb, fmt_smart, slice_plane_coord};
use eframe::egui::{
    Align2, Color32, CornerRadius, CursorIcon, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2,
};
use glam::Vec3;

use super::picking::{
    clip_segment_to_plane, clip_triangle_to_plane, entity_ref_from_topology, pick_domain_or_face, pick_surface_point, pick_edge_screen,
    pick_vertex_screen, point_clipped, toggle_entity_selection, PickedEntity, EDGE_PICK_RADIUS_PX,
    VERTEX_PICK_RADIUS_PX,
};
use crate::model::{
    NamedSelection, SelectionRule, MAX_NAMED_SELECTIONS, MAX_SELECTION_ENTITIES,
};
use crate::topology::{EntityDim, RebindStatus};

fn overlay_button(
    ui: &mut egui::Ui,
    id: &str,
    rect: Rect,
    pal: &Palette,
    icon: Icon,
    label: &str,
    active: bool,
    tooltip: &str,
) -> bool {
    let response = ui
        .interact(rect, egui::Id::new(id), Sense::click())
        .on_hover_text(tooltip)
        .on_hover_cursor(CursorIcon::PointingHand);
    let hovered = response.hovered();
    let fill = if active {
        pal.accent_dim
    } else if hovered {
        pal.hover_bg
    } else {
        pal.overlay_bg
    };
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(6), fill);
    painter.rect_stroke(
        rect.shrink(0.5),
        CornerRadius::same(6),
        Stroke::new(1.0, if active || hovered { pal.accent } else { pal.overlay_stroke }),
        StrokeKind::Inside,
    );
    let fg = if active { pal.accent } else if hovered { pal.text } else { pal.text };
    let icon_center = Pos2::new(rect.left() + 15.0, rect.center().y);
    draw_icon(painter, icon_center, 14.0, icon, fg);
    painter.text(
        Pos2::new(rect.left() + 26.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(12.0),
        fg,
    );
    response.clicked()
}

/// Compact square chip for the XY / XZ / YZ quick-view presets.
fn view_preset_button(
    ui: &mut egui::Ui,
    id: &str,
    rect: Rect,
    pal: &Palette,
    label: &str,
    active: bool,
    tooltip: &str,
) -> bool {
    let response = ui
        .interact(rect, egui::Id::new(id), Sense::click())
        .on_hover_text(tooltip)
        .on_hover_cursor(CursorIcon::PointingHand);
    let hovered = response.hovered();
    let fill = if active {
        pal.accent_dim
    } else if hovered {
        pal.hover_bg
    } else {
        pal.overlay_bg
    };
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(6), fill);
    painter.rect_stroke(
        rect.shrink(0.5),
        CornerRadius::same(6),
        Stroke::new(1.0, if active || hovered { pal.accent } else { pal.overlay_stroke }),
        StrokeKind::Inside,
    );
    if active {
        painter.rect_filled(
            Rect::from_min_size(Pos2::new(rect.center().x - 6.0, rect.bottom() - 2.5), Vec2::new(12.0, 2.0)),
            CornerRadius::same(1),
            pal.accent,
        );
    }
    // Real COMSOL `graphics/view_xy|xz|yz` icons: two coloured axis arrows
    // (red = X, green = Y, blue = Z) plus the plane label in grey.
    let (vert, horiz) = match label {
        "XY" => (pal.cat_green, pal.cat_red),
        "XZ" => (pal.cat_blue, pal.cat_red),
        _ => (pal.cat_blue, pal.cat_green),
    };
    let ox = rect.left() + 6.0;
    let oy = rect.bottom() - 6.0;
    painter.line_segment([Pos2::new(ox, oy), Pos2::new(ox, oy - 10.0)], Stroke::new(1.6, vert));
    painter.add(egui::Shape::convex_polygon(
        vec![Pos2::new(ox, oy - 13.5), Pos2::new(ox - 2.6, oy - 8.5), Pos2::new(ox + 2.6, oy - 8.5)],
        vert,
        Stroke::NONE,
    ));
    painter.line_segment([Pos2::new(ox, oy), Pos2::new(ox + 10.0, oy)], Stroke::new(1.6, horiz));
    painter.add(egui::Shape::convex_polygon(
        vec![Pos2::new(ox + 13.5, oy), Pos2::new(ox + 8.5, oy - 2.6), Pos2::new(ox + 8.5, oy + 2.6)],
        horiz,
        Stroke::NONE,
    ));
    painter.text(
        Pos2::new(rect.right() - 11.5, rect.center().y - 2.5),
        Align2::CENTER_CENTER,
        label.to_lowercase(),
        FontId::proportional(9.2),
        if active { pal.accent } else { pal.text_muted },
    );
    response.clicked()
}

impl WorkbenchApp {
    pub(super) fn ui_graphics(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal;
        egui::Frame::new()
            .fill(pal.panel_bg)
            .inner_margin(egui::Margin::same(0))
            .show(ui, |ui| {
                let avail = ui.available_size();
                if avail.x < 20.0 || avail.y < 20.0 {
                    return;
                }
                let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
                let ctx = ui.ctx().clone();
                let aspect = (rect.width() / rect.height().max(1.0)).max(0.05);
                self.last_viewport_size = [rect.width(), rect.height()];

                // Make sure CPU scene is current, then upload to the GPU.
                if self.scene_cache.rev != self.scene_rev {
                    self.rebuild_scene_cpu();
                }
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.upload_scene(
                        self.scene_cache.rev,
                        &self.scene_cache.tris,
                        &self.scene_cache.wire,
                        self.scene_cache.wire_color,
                        &self.scene_cache.arrows,
                        self.scene_cache.arrow_color,
                        &self.scene_cache.colored_lines,
                    );
                }

                // Overlay button rects (computed early so viewport input ignores them).
                let reset_rect = Rect::from_min_size(Pos2::new(rect.right() - 82.0, rect.top() + 10.0), Vec2::new(72.0, 28.0));
                let wire_rect = Rect::from_min_size(Pos2::new(rect.right() - 160.0, rect.top() + 10.0), Vec2::new(72.0, 28.0));
                // XY / XZ / YZ quick-view chips under the top-right buttons.
                let preset_y = wire_rect.bottom() + 6.0;
                let preset_x = reset_rect.right() - 3.0 * 34.0 - 2.0 * 4.0;
                let preset_rects = [
                    Rect::from_min_size(Pos2::new(preset_x, preset_y), Vec2::new(34.0, 24.0)),
                    Rect::from_min_size(Pos2::new(preset_x + 38.0, preset_y), Vec2::new(34.0, 24.0)),
                    Rect::from_min_size(Pos2::new(preset_x + 76.0, preset_y), Vec2::new(34.0, 24.0)),
                ];
                let clip_active = self.scene_cache.clip_active
                    && self.scene_cache.clip_plane.is_some()
                    && !self.active_bbox().is_empty();
                let slider_rect = if clip_active {
                    Rect::from_min_size(Pos2::new(rect.center().x - 170.0, rect.bottom() - 46.0), Vec2::new(340.0, 34.0))
                } else {
                    Rect::NOTHING
                };
                let show_eval_pill = self.solution_active() && matches!(self.selection, Selection::Results(_));
                let eval_extra_w = if show_eval_pill { 46.0 } else { 0.0 };
                let pick_bar_rect = Rect::from_min_size(
                    Pos2::new(rect.left() + 10.0, rect.top() + 48.0),
                    Vec2::new(
                        eval_extra_w + if self.picked_entities.is_empty() { 156.0 } else { 324.0 },
                        26.0,
                    ),
                );
                let over_overlay = |pos: Pos2| {
                    reset_rect.contains(pos)
                        || wire_rect.contains(pos)
                        || preset_rects.iter().any(|r| r.contains(pos))
                        || slider_rect.contains(pos)
                        || pick_bar_rect.contains(pos)
                };

                // Camera + picking input.
                let pointer_pos = response.interact_pointer_pos();
                let dragging = response.dragged_by(egui::PointerButton::Primary)
                    || response.dragged_by(egui::PointerButton::Middle)
                    || response.dragged_by(egui::PointerButton::Secondary);
                if response.dragged_by(egui::PointerButton::Primary) && !pointer_pos.is_some_and(over_overlay) {
                    let d = response.drag_delta();
                    self.camera.orbit(d.x, d.y);
                }
                if (response.dragged_by(egui::PointerButton::Middle) || response.dragged_by(egui::PointerButton::Secondary))
                    && !pointer_pos.is_some_and(over_overlay)
                {
                    let d = response.drag_delta();
                    self.camera.pan(d.x, d.y, rect.height());
                }
                if response.hovered() && !pointer_pos.is_some_and(over_overlay) {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.01 {
                        self.camera.zoom(scroll);
                    }
                    if !dragging {
                        if let Some(hover_pos) = ui.input(|i| i.pointer.hover_pos()) {
                            if !over_overlay(hover_pos) {
                                self.update_hover_at(hover_pos, rect, aspect);
                            } else {
                                self.hovered_entity = None;
                            }
                        }
                    } else {
                        self.hovered_entity = None;
                    }
                } else {
                    self.hovered_entity = None;
                }
                if response.clicked_by(egui::PointerButton::Primary) {
                    if let Some(pos) = response.interact_pointer_pos() {
                        if !over_overlay(pos) {
                            if self.is_result_click_eval_active() {
                                self.click_evaluate_at(pos, rect, aspect);
                            } else {
                                let multi = ui.input(|i| i.modifiers.shift || i.modifiers.ctrl || i.modifiers.command);
                                self.pick_at(pos, rect, aspect, multi);
                            }
                        }
                    }
                }
                if response.double_clicked() && !pointer_pos.is_some_and(over_overlay) {
                    self.fit_view();
                }
                if !ctx.egui_wants_keyboard_input() && response.hovered() {
                    let fit_key = ui.input(|i| i.key_pressed(egui::Key::F) || i.key_pressed(egui::Key::Home));
                    if fit_key {
                        self.fit_view();
                    }
                }

                // Record viewport rect for animation export cropping.
                self.last_viewport_rect = Some(rect);

                // Render offscreen and blit the texture through egui.
                let uniforms = self.frame_uniforms(aspect);
                let ppp = ctx.pixels_per_point();
                let size_px = [
                    (rect.width() * ppp).round().clamp(1.0, 8192.0) as u32,
                    (rect.height() * ppp).round().clamp(1.0, 8192.0) as u32,
                ];
                let tex_id = self.renderer.as_mut().and_then(|r| r.render(size_px, &uniforms));
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 0.0, pal.viewport_bg_color());
                if let Some(id) = tex_id {
                    painter.image(
                        id,
                        rect,
                        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                } else {
                    let msg = self.render_error.clone().unwrap_or_else(|| "wgpu 离屏视口不可用".to_owned());
                    painter.text(rect.center(), Align2::CENTER_CENTER, msg, FontId::proportional(14.0), pal.error);
                }

                // Overlays.
                self.paint_viewport_overlays(ui, rect, aspect, &uniforms, reset_rect, wire_rect, preset_rects, slider_rect);
            });
    }

    fn pick_entity_at(&self, pos: Pos2, rect: Rect, aspect: f32) -> Option<PickedEntity> {
        if rect.width() <= 0.0 || rect.height() <= 0.0 {
            return None;
        }
        match self.pick_mode {
            EntityDim::Domain | EntityDim::Face => {
                let ndc_x = 2.0 * (pos.x - rect.left()) / rect.width() - 1.0;
                let ndc_y = 1.0 - 2.0 * (pos.y - rect.top()) / rect.height();
                let (origin, dir) = self.camera.ray(ndc_x, ndc_y, aspect);
                let uniforms = self.frame_uniforms(aspect);
                let clip = uniforms
                    .clip_enabled
                    .then_some((Vec3::from_array(uniforms.clip_normal), uniforms.clip_d));
                pick_domain_or_face(origin, dir, &self.scene_cache.tris, clip, self.pick_mode)
            }
            EntityDim::Edge => {
                if self.scene_cache.raw_topology_transformed {
                    return None;
                }
                let mesh = self.mesh.as_ref()?;
                let cursor = [pos.x, pos.y];
                let ndc_x = 2.0 * (pos.x - rect.left()) / rect.width() - 1.0;
                let ndc_y = 1.0 - 2.0 * (pos.y - rect.top()) / rect.height();
                let ray = self.camera.ray(ndc_x, ndc_y, aspect);
                let uniforms = self.frame_uniforms(aspect);
                let clip = uniforms
                    .clip_enabled
                    .then_some((Vec3::from_array(uniforms.clip_normal), uniforms.clip_d));
                let eye = self.camera.eye();
                let id = pick_edge_screen(
                    cursor,
                    mesh,
                    |w| self.camera.project(w, rect, aspect).map(|p| [p.x, p.y]),
                    EDGE_PICK_RADIUS_PX,
                    clip,
                    Some(ray),
                    Some((eye, &self.scene_cache.tris)),
                )?;
                Some(PickedEntity { id, boundary_id: 0, domain: 0 })
            }
            EntityDim::Vertex => {
                if self.scene_cache.raw_topology_transformed {
                    return None;
                }
                let mesh = self.mesh.as_ref()?;
                let cursor = [pos.x, pos.y];
                let uniforms = self.frame_uniforms(aspect);
                let clip = uniforms
                    .clip_enabled
                    .then_some((Vec3::from_array(uniforms.clip_normal), uniforms.clip_d));
                let eye = self.camera.eye();
                let id = pick_vertex_screen(
                    cursor,
                    mesh,
                    |w| self.camera.project(w, rect, aspect).map(|p| [p.x, p.y]),
                    VERTEX_PICK_RADIUS_PX,
                    clip,
                    Some((eye, &self.scene_cache.tris)),
                )?;
                Some(PickedEntity { id, boundary_id: 0, domain: 0 })
            }
        }
    }

    fn update_hover_at(&mut self, pos: Pos2, rect: Rect, aspect: f32) {
        if self.is_result_click_eval_active() {
            self.hovered_entity = None;
            return;
        }
        self.hovered_entity = self.pick_entity_at(pos, rect, aspect).map(|hit| hit.id);
    }

    fn click_evaluate_at(&mut self, pos: Pos2, rect: Rect, aspect: f32) {
        if rect.width() <= 0.0 || rect.height() <= 0.0 {
            return;
        }
        let ndc_x = 2.0 * (pos.x - rect.left()) / rect.width() - 1.0;
        let ndc_y = 1.0 - 2.0 * (pos.y - rect.top()) / rect.height();
        let (origin, dir) = self.camera.ray(ndc_x, ndc_y, aspect);
        let uniforms = self.frame_uniforms(aspect);
        let clip = uniforms
            .clip_enabled
            .then_some((Vec3::from_array(uniforms.clip_normal), uniforms.clip_d));
        if let Some(hit) = pick_surface_point(origin, dir, &self.scene_cache.tris, clip) {
            self.evaluate_result_click_hit(hit);
        } else {
            self.active_click_eval = None;
        }
    }

    fn pick_at(&mut self, pos: Pos2, rect: Rect, aspect: f32, multi: bool) {
        let hit = self.pick_entity_at(pos, rect, aspect);
        let was_selected = hit.is_some_and(|h| self.picked_entities.contains(&h.id));
        toggle_entity_selection(&mut self.picked_entities, hit.map(|h| h.id), multi);
        let deselected = multi && was_selected;
        match (self.pick_mode, hit) {
            (EntityDim::Face, Some(PickedEntity { boundary_id: bid, domain: dom, .. })) if bid > 0 => {
                if deselected {
                    self.selected_boundary = self.picked_entities.last().copied();
                    self.selected_domain = self.selected_boundary.and_then(|rem_bid| {
                        self.mesh
                            .as_ref()
                            .and_then(|m| m.boundaries.iter().find(|b| b.id == rem_bid).map(|b| b.domain))
                            .or_else(|| {
                                self.scene_cache
                                    .tris
                                    .iter()
                                    .find(|t| t.boundary_id == rem_bid)
                                    .map(|t| t.domain as usize)
                            })
                    });
                    self.push_log(
                        LogLevel::Info,
                        format!("取消拾取面: 边界 {bid}（剩余选中 {} 个）", self.picked_entities.len()),
                    );
                } else {
                    self.selected_boundary = Some(bid);
                    self.selected_domain = Some(dom as usize);
                    let name = self
                        .preview
                        .as_ref()
                        .and_then(|p| p.boundaries.iter().find(|b| b.id == bid))
                        .map(|b| b.name.clone())
                        .or_else(|| {
                            self.features
                                .get(dom as usize)
                                .map(|f| boundary_name(&f.shape, dom as usize, bin_of_boundary(bid)))
                        })
                        .unwrap_or_else(|| format!("边界 {bid}"));
                    self.push_log(
                        LogLevel::Info,
                        format!("拾取面: {name}（边界 {bid}，共选中 {} 个）", self.picked_entities.len()),
                    );
                }
                self.invalidate_results();
            }
            (EntityDim::Domain, Some(PickedEntity { id, domain: dom, .. })) => {
                if deselected {
                    self.selected_domain = self
                        .picked_entities
                        .last()
                        .map(|&rem| rem.saturating_sub(1) as usize);
                    self.push_log(
                        LogLevel::Info,
                        format!("取消拾取域: #{id}（剩余选中 {} 个）", self.picked_entities.len()),
                    );
                } else {
                    self.selected_domain = Some(dom as usize);
                    self.push_log(
                        LogLevel::Info,
                        format!("拾取域: #{id}（共选中 {} 个）", self.picked_entities.len()),
                    );
                }
                self.invalidate_results();
            }
            (EntityDim::Edge, Some(PickedEntity { id, .. })) => {
                self.push_log(
                    LogLevel::Info,
                    format!("拾取边: #{id}（共选中 {} 个）", self.picked_entities.len()),
                );
            }
            (EntityDim::Vertex, Some(PickedEntity { id, .. })) => {
                self.push_log(
                    LogLevel::Info,
                    format!("拾取点: #{id}（共选中 {} 个）", self.picked_entities.len()),
                );
            }
            _ => {
                if !multi && self.selected_boundary.is_some() {
                    self.selected_boundary = None;
                    self.invalidate_results();
                }
            }
        }
    }

    pub(super) fn create_named_selection_from_picked(&mut self) {
        if self.picked_entities.is_empty() {
            return;
        }
        if self.project.named_selections.len() >= MAX_NAMED_SELECTIONS {
            self.push_log(
                LogLevel::Warn,
                format!("命名选择集数量已达上限 ({MAX_NAMED_SELECTIONS})，无法继续新建"),
            );
            return;
        }
        let dim = self.pick_mode;
        let entities: Vec<_> = match self.mesh.as_ref() {
            Some(m) => self
                .picked_entities
                .iter()
                .filter_map(|&id| entity_ref_from_topology(&m.topology, dim, id))
                .collect(),
            None => Vec::new(),
        };
        if entities.is_empty() {
            self.push_log(LogLevel::Warn, "请先生成网格以获取持久拓扑签名，再创建命名选择集");
            return;
        }
        if entities.len() > MAX_SELECTION_ENTITIES {
            self.push_log(
                LogLevel::Warn,
                format!(
                    "选中实体数量 ({}) 超过单个选择集上限 ({MAX_SELECTION_ENTITIES})",
                    entities.len()
                ),
            );
            return;
        }
        let mut resolved_ids: Vec<u32> = entities.iter().filter_map(|e| e.entity_id).collect();
        resolved_ids.sort_unstable();
        resolved_ids.dedup();
        let custom_name = self.new_ns_name.trim().to_owned();
        let id = self.project.next_named_selection_id();
        let created_name = if custom_name.is_empty() {
            format!(
                "{}_{}",
                match dim {
                    EntityDim::Domain => "域选择",
                    EntityDim::Face => "面选择",
                    EntityDim::Edge => "边选择",
                    EntityDim::Vertex => "点选择",
                },
                self.project.named_selections.len() + 1
            )
        } else {
            custom_name
        };
        self.project.named_selections.push(NamedSelection {
            id,
            name: created_name.clone(),
            dim,
            rule: SelectionRule::ExplicitEntities { entities },
            resolved_ids,
            status: RebindStatus::Resolved,
            status_message: None,
        });
        let created_idx = self.project.named_selections.len() - 1;
        self.new_ns_name.clear();
        self.target_ns_idx = created_idx;
        self.selection = Selection::NamedSelection(created_idx);
        self.push_log(LogLevel::Success, format!("已从视口选中创建命名选择集「{created_name}」"));
    }

    pub(super) fn append_picked_to_existing_ns(&mut self, ns_idx: usize) {
        if self.picked_entities.is_empty() {
            return;
        }
        let dim = self.pick_mode;
        let Some(mesh) = self.mesh.as_ref() else {
            self.push_log(LogLevel::Warn, "请先生成网格以获取持久拓扑签名");
            return;
        };
        let new_refs: Vec<_> = self
            .picked_entities
            .iter()
            .filter_map(|&id| entity_ref_from_topology(&mesh.topology, dim, id))
            .collect();
        if new_refs.is_empty() {
            return;
        }
        let topo = mesh.topology.clone();
        let bbox = mesh.bbox;
        let params = self.params.clone();
        let ns_id_bound = self
            .project
            .named_selections
            .get(ns_idx)
            .map(|n| n.id.clone());
        let Some(ns) = self.project.named_selections.get_mut(ns_idx) else {
            return;
        };
        if ns.dim != dim {
            let err = format!(
                "维度不匹配：命名选择集「{}」为 {}，当前拾取为 {}",
                ns.name,
                ns.dim.label(),
                dim.label()
            );
            self.push_log(LogLevel::Warn, err);
            return;
        }
        let mut next_entities: Vec<_> = match &ns.rule {
            SelectionRule::ExplicitEntities { entities } => entities.clone(),
            _ => ns
                .resolved_ids
                .iter()
                .filter_map(|&id| entity_ref_from_topology(&topo, dim, id))
                .collect(),
        };
        for r in new_refs {
            if !next_entities.iter().any(|e| e.entity_id == r.entity_id) {
                next_entities.push(r);
            }
        }
        if next_entities.len() > MAX_SELECTION_ENTITIES {
            self.push_log(
                LogLevel::Warn,
                format!(
                    "追加后实体数量 ({}) 超过单个选择集上限 ({MAX_SELECTION_ENTITIES})",
                    next_entities.len()
                ),
            );
            return;
        }
        ns.rule = SelectionRule::ExplicitEntities {
            entities: next_entities,
        };
        let diag = topo.bbox_diagonal(bbox);
        ns.resolve(&topo, &params, diag, &crate::topology::RebindConfig::default());
        if let Some(id) = ns_id_bound.as_deref() {
            self.on_bound_named_selection_mutated(id);
        }
        self.push_log(LogLevel::Success, "已将当前视口选中实体追加到命名选择集");
    }

    fn paint_pick_toolbar(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let pal = self.pal;
        let top = rect.top() + 48.0;
        let left = rect.left() + 10.0;
        let modes = [
            (EntityDim::Domain, "域", "拾取 3D 域"),
            (EntityDim::Face, "面", "拾取 2D 边界面"),
            (EntityDim::Edge, "边", "拾取 1D 拓扑边"),
            (EntityDim::Vertex, "点", "拾取 0D 拓扑顶点"),
        ];
        let mut x = left;
        let show_eval_pill = self.solution_active() && matches!(self.selection, Selection::Results(_));
        if show_eval_pill {
            let r = Rect::from_min_size(Pos2::new(x, top), Vec2::new(42.0, 24.0));
            let active = self.result_click_eval_mode;
            let resp = ui
                .interact(r, egui::Id::new("vp_pick_result_eval"), Sense::click())
                .on_hover_text("3D 结果点击估值模式（左键点击表面或切面读取场值）")
                .on_hover_cursor(CursorIcon::PointingHand);
            let fill = if active {
                pal.accent_dim
            } else if resp.hovered() {
                pal.hover_bg
            } else {
                pal.overlay_bg
            };
            let p = ui.painter();
            p.rect_filled(r, CornerRadius::same(5), fill);
            p.rect_stroke(
                r.shrink(0.5),
                CornerRadius::same(5),
                Stroke::new(1.0, if active || resp.hovered() { pal.accent } else { pal.overlay_stroke }),
                StrokeKind::Inside,
            );
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                "估值",
                FontId::proportional(11.5),
                if active { pal.accent } else { pal.text },
            );
            if resp.clicked() {
                self.result_click_eval_mode = true;
                self.hovered_entity = None;
            }
            x += 46.0;
        }
        for (dim, label, tip) in modes {
            let r = Rect::from_min_size(Pos2::new(x, top), Vec2::new(34.0, 24.0));
            let active = !(show_eval_pill && self.result_click_eval_mode) && self.pick_mode == dim;
            let resp = ui
                .interact(r, egui::Id::new(("vp_pick_mode", dim.as_u8())), Sense::click())
                .on_hover_text(tip)
                .on_hover_cursor(CursorIcon::PointingHand);
            let fill = if active {
                pal.accent_dim
            } else if resp.hovered() {
                pal.hover_bg
            } else {
                pal.overlay_bg
            };
            let p = ui.painter();
            p.rect_filled(r, CornerRadius::same(5), fill);
            p.rect_stroke(
                r.shrink(0.5),
                CornerRadius::same(5),
                Stroke::new(1.0, if active || resp.hovered() { pal.accent } else { pal.overlay_stroke }),
                StrokeKind::Inside,
            );
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(11.5),
                if active { pal.accent } else { pal.text },
            );
            if resp.clicked() {
                if show_eval_pill && self.result_click_eval_mode {
                    self.result_click_eval_mode = false;
                }
                if self.pick_mode != dim {
                    let leaving_face = self.pick_mode == EntityDim::Face;
                    self.pick_mode = dim;
                    self.picked_entities.clear();
                    self.hovered_entity = None;
                    if leaving_face && self.selected_boundary.is_some() {
                        self.selected_boundary = None;
                        self.invalidate_results();
                    }
                }
            }
            x += 38.0;
        }
        if !self.picked_entities.is_empty() {
            let count_txt = format!("已选 {}", self.picked_entities.len());
            let cr = Rect::from_min_size(Pos2::new(x + 4.0, top), Vec2::new(48.0, 24.0));
            ui.painter().rect_filled(cr, CornerRadius::same(5), pal.overlay_bg);
            ui.painter().text(cr.center(), Align2::CENTER_CENTER, count_txt, FontId::proportional(11.0), pal.accent);
            x += 56.0;

            let new_r = Rect::from_min_size(Pos2::new(x, top), Vec2::new(70.0, 24.0));
            let new_resp = ui
                .interact(new_r, egui::Id::new("vp_pick_create_ns"), Sense::click())
                .on_hover_text("将当前选中实体创建为新的命名选择集")
                .on_hover_cursor(CursorIcon::PointingHand);
            ui.painter().rect_filled(
                new_r,
                CornerRadius::same(5),
                if new_resp.hovered() { pal.accent_dim } else { pal.overlay_bg },
            );
            ui.painter().rect_stroke(
                new_r.shrink(0.5),
                CornerRadius::same(5),
                Stroke::new(1.0, pal.accent),
                StrokeKind::Inside,
            );
            ui.painter().text(new_r.center(), Align2::CENTER_CENTER, "+选择集", FontId::proportional(11.0), pal.accent);
            if new_resp.clicked() {
                self.create_named_selection_from_picked();
            }
            x += 74.0;

            let clr_r = Rect::from_min_size(Pos2::new(x, top), Vec2::new(38.0, 24.0));
            let clr_resp = ui
                .interact(clr_r, egui::Id::new("vp_pick_clear"), Sense::click())
                .on_hover_text("清空当前视口选择")
                .on_hover_cursor(CursorIcon::PointingHand);
            ui.painter().rect_filled(
                clr_r,
                CornerRadius::same(5),
                if clr_resp.hovered() { pal.hover_bg } else { pal.overlay_bg },
            );
            ui.painter().text(clr_r.center(), Align2::CENTER_CENTER, "清空", FontId::proportional(11.0), pal.text_muted);
            if clr_resp.clicked() {
                self.picked_entities.clear();
                self.selected_boundary = None;
                self.invalidate_results();
            }
        }
    }

    fn paint_entity_highlights(&self, painter: &egui::Painter, rect: Rect, aspect: f32) {
        let Some(mesh) = self.mesh.as_ref() else {
            return;
        };
        let uniforms = self.frame_uniforms(aspect);
        let clip = uniforms
            .clip_enabled
            .then_some((Vec3::from_array(uniforms.clip_normal), uniforms.clip_d));
        let sel_color = Color32::from_rgb(0, 210, 255);
        let hov_color = Color32::from_rgb(255, 190, 40);
        let draw_set = |ids: &[u32], color: Color32, width: f32, radius: f32| {
            match self.pick_mode {
                EntityDim::Edge => {
                    if self.scene_cache.raw_topology_transformed {
                        return;
                    }
                    for seg in &mesh.topology.edge_segments {
                        if !ids.contains(&seg.edge_id) {
                            continue;
                        }
                        let (Some(&na), Some(&nb)) = (
                            mesh.nodes.get(seg.nodes[0] as usize),
                            mesh.nodes.get(seg.nodes[1] as usize),
                        ) else {
                            continue;
                        };
                        let raw_a = Vec3::new(na[0] as f32, na[1] as f32, na[2] as f32);
                        let raw_b = Vec3::new(nb[0] as f32, nb[1] as f32, nb[2] as f32);
                        let Some((pa, pb)) = clip_segment_to_plane(raw_a, raw_b, clip) else {
                            continue;
                        };
                        if let (Some(sa), Some(sb)) = (
                            self.camera.project(pa, rect, aspect),
                            self.camera.project(pb, rect, aspect),
                        ) {
                            painter.line_segment([sa, sb], Stroke::new(width, color));
                        }
                    }
                }
                EntityDim::Vertex => {
                    if self.scene_cache.raw_topology_transformed {
                        return;
                    }
                    for v in &mesh.topology.vertices {
                        if !ids.contains(&v.id) {
                            continue;
                        }
                        let Some(&ni) = v.members.first() else {
                            continue;
                        };
                        let Some(&n) = mesh.nodes.get(ni as usize) else {
                            continue;
                        };
                        let p = Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32);
                        if point_clipped(p, clip) {
                            continue;
                        }
                        if let Some(sp) = self.camera.project(p, rect, aspect) {
                            painter.circle_filled(sp, radius, color);
                            painter.circle_stroke(sp, radius + 1.0, Stroke::new(1.0, Color32::BLACK));
                        }
                    }
                }
                EntityDim::Face => {
                    let fill = with_alpha(color, 72);
                    let stroke = Stroke::new(width * 0.4, with_alpha(color, 130));
                    for tri in &self.scene_cache.tris {
                        if tri.boundary_id == 0 || !ids.contains(&tri.boundary_id) {
                            continue;
                        }
                        let poly = clip_triangle_to_plane(
                            Vec3::from_array(tri.p[0]),
                            Vec3::from_array(tri.p[1]),
                            Vec3::from_array(tri.p[2]),
                            clip,
                        );
                        if poly.len() < 3 {
                            continue;
                        }
                        let projected: Option<Vec<egui::Pos2>> = poly
                            .into_iter()
                            .map(|v| self.camera.project(v, rect, aspect))
                            .collect();
                        if let Some(pts) = projected {
                            painter.add(egui::Shape::convex_polygon(pts, fill, stroke));
                        }
                    }
                }
                EntityDim::Domain => {
                    let fill = with_alpha(color, 55);
                    for tri in &self.scene_cache.tris {
                        if tri.boundary_id == 0 || !ids.contains(&(tri.domain + 1)) {
                            continue;
                        }
                        let poly = clip_triangle_to_plane(
                            Vec3::from_array(tri.p[0]),
                            Vec3::from_array(tri.p[1]),
                            Vec3::from_array(tri.p[2]),
                            clip,
                        );
                        if poly.len() < 3 {
                            continue;
                        }
                        let projected: Option<Vec<egui::Pos2>> = poly
                            .into_iter()
                            .map(|v| self.camera.project(v, rect, aspect))
                            .collect();
                        if let Some(pts) = projected {
                            painter.add(egui::Shape::convex_polygon(pts, fill, Stroke::NONE));
                        }
                    }
                }
            }
        };
        if let Some(hid) = self.hovered_entity {
            if !self.picked_entities.contains(&hid) {
                draw_set(&[hid], hov_color, 2.8, 5.5);
            }
        }
        if !self.picked_entities.is_empty() {
            draw_set(&self.picked_entities, sel_color, 3.6, 6.5);
        }
    }

    fn viewport_mode_text(&self) -> (String, Icon) {
        if self.solution_active() {
            let mut s = format!("{} · {}", self.scene_cache.mode.label(), self.active_field_label());
            if let Some(c) = self.active_case() {
                if self.solution.as_ref().map(|x| x.cases.len() > 1).unwrap_or(false) {
                    s.push_str(&format!(" · {}", c.case_label));
                }
                if c.stats.external {
                    s.push_str(" · 外部求解器");
                }
            }
            (s, Icon::Surface)
        } else if let Some(m) = &self.mesh {
            let s = if self.mesh_quality.view_enabled {
                if self.mesh_quality.filter_enabled {
                    format!(
                        "网格质量 · {} · 过滤 {} / {} 四面体",
                        self.mesh_quality.metric.short_label(),
                        self.mesh_quality.filtered_count,
                        m.tets.len()
                    )
                } else {
                    format!(
                        "网格质量 · {} · {} 四面体",
                        self.mesh_quality.metric.short_label(),
                        m.tets.len()
                    )
                }
            } else if self.mesh_stale {
                format!("网格视图 · {} 节点 · 需重建", m.nodes.len())
            } else {
                format!("网格视图 · {} 节点 · {} 四面体 · 预设“{}”", m.nodes.len(), m.tets.len(), m.preset.label())
            };
            (s, Icon::Mesh)
        } else {
            let status = if self.geometry_error.is_some() { "表达式错误" } else { "未求解" };
            (format!("几何预览 · {} · {status}", self.project.physics.kind.label()), Icon::Cube)
        }
    }

    fn paint_mode_and_error_pills(&self, painter: &egui::Painter, rect: Rect) {
        let pal = self.pal;
        let visible_filter_empty = self.solution_active()
            && self.project.results.filter_enabled
            && self.effective_filter_stats().is_some_and(|s| s.kept == 0);
        if (self.scene_cache.tris.is_empty() || visible_filter_empty) && !self.solving {
            let empty_msg = if self.solution_active() && self.filter_eval_error.is_some() {
                "条件过滤表达式求值失败（请检查左侧结果设置）"
            } else if self.solution_active() && self.plot_eval_error.is_some() {
                "后处理表达式求值失败（请检查左侧结果设置）"
            } else if visible_filter_empty {
                "条件过滤命中为空（0 个面片满足当前过滤条件）"
            } else if self.mesh.is_some()
                && !self.solution_active()
                && self.mesh_quality.view_enabled
                && self.mesh_quality.filter_enabled
            {
                "当前过滤阈值下无匹配四面体"
            } else {
                "暂无几何\n在左侧“几何”中添加长方体 / 圆柱体 / 球体，或加载演示案例"
            };
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                empty_msg,
                FontId::proportional(15.0),
                pal.text_muted,
            );
        }
        let (mode_text, mode_icon) = self.viewport_mode_text();
        let galley = painter.layout_no_wrap(mode_text.clone(), FontId::proportional(12.5), pal.text);
        let pill_w = (galley.size().x + 68.0).min((rect.width() - 190.0).max(120.0));
        let pill = Rect::from_min_size(Pos2::new(rect.left() + 10.0, rect.top() + 10.0), Vec2::new(pill_w, 31.0));
        painter.rect_filled(pill.translate(Vec2::new(0.0, 1.5)), CornerRadius::same(8), Color32::from_black_alpha(if pal.dark { 70 } else { 18 }));
        painter.rect_filled(pill, CornerRadius::same(8), pal.overlay_bg);
        painter.rect_stroke(pill.shrink(0.5), CornerRadius::same(8), Stroke::new(1.0, pal.overlay_stroke), StrokeKind::Inside);
        let tile = Rect::from_center_size(Pos2::new(pill.left() + 18.0, pill.center().y), Vec2::splat(22.0));
        paint_icon_tile(painter, tile, &pal, mode_icon, pal.accent, true);
        let clip = Rect::from_min_max(Pos2::new(pill.left() + 34.0, pill.top()), Pos2::new(pill.right() - 10.0, pill.bottom()));
        painter.with_clip_rect(clip).text(
            Pos2::new(pill.left() + 36.0, pill.center().y),
            Align2::LEFT_CENTER,
            &mode_text,
            FontId::proportional(12.5),
            pal.text,
        );

        if let Some(err) = &self.geometry_error {
            let text = format!("几何错误: {err}");
            let g = painter.layout(text, FontId::proportional(11.5), pal.error, (rect.width() - 40.0).max(120.0));
            let er = Rect::from_min_size(Pos2::new(rect.left() + 10.0, rect.top() + 44.0), Vec2::new(g.size().x + 16.0, g.size().y + 10.0));
            painter.rect_filled(er, CornerRadius::same(5), Color32::from_rgba_unmultiplied(60, 20, 22, 225));
            painter.galley(Pos2::new(er.left() + 8.0, er.top() + 5.0), g, pal.error);
        }
    }

    fn paint_overlay_controls(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        reset_rect: Rect,
        wire_rect: Rect,
        preset_rects: [Rect; 3],
    ) {
        let pal = self.pal;
        if overlay_button(ui, "vp_reset_btn", reset_rect, &pal, Icon::Reset, "归位", false, "视图归位（快捷键 F / Home，或双击视口）") {
            self.fit_view();
            self.invalidate_results();
        }
        if overlay_button(ui, "vp_wire_btn", wire_rect, &pal, Icon::Wireframe, "线框", self.project.mesh.show_wireframe, "显示 / 隐藏线框叠加") {
            self.project.mesh.show_wireframe = !self.project.mesh.show_wireframe;
            self.invalidate_results();
        }
        let half_pi = std::f32::consts::FRAC_PI_2;
        let presets: [(&str, &str, &str, f32, f32); 3] = [
            ("vp_view_xy", "XY", "俯视图（XY 平面，沿 -Z 观察）", -half_pi, 1.45),
            ("vp_view_xz", "XZ", "前视图（XZ 平面，沿 +Y 观察）", -half_pi, 0.0),
            ("vp_view_yz", "YZ", "侧视图（YZ 平面，沿 -X 观察）", 0.0, 0.0),
        ];
        for (i, (id, label, tip, yaw, pitch)) in presets.iter().enumerate() {
            let active = (self.camera.yaw - yaw).abs() < 0.04 && (self.camera.pitch - pitch).abs() < 0.04;
            if view_preset_button(ui, id, preset_rects[i], &pal, label, active, tip) {
                self.camera.yaw = *yaw;
                self.camera.pitch = *pitch;
                ctx.request_repaint();
            }
        }
    }

    fn paint_solving_banner(&self, painter: &egui::Painter, rect: Rect) {
        if !self.solving {
            return;
        }
        let pal = self.pal;
        let frac = if self.live_max_iter > 0 {
            (self.live_iter as f32 / self.live_max_iter as f32).clamp(0.0, 1.0)
        } else {
            0.35
        };
        let text = if self.solve_is_external {
            format!("外部求解器运行中 · 迭代 {}", self.live_iter)
        } else {
            format!(
                "求解中 · 工况 {}/{} · 迭代 {} · 相对残差 {:.2e}",
                self.live_case.0 + 1,
                self.live_case.1.max(1),
                self.live_iter,
                self.live_residual
            )
        };
        let bw = (rect.width() * 0.42).clamp(240.0, 380.0);
        let brect = Rect::from_min_size(Pos2::new(rect.center().x - bw * 0.5, rect.top() + 46.0), Vec2::new(bw, 38.0));
        painter.rect_filled(brect, CornerRadius::same(7), pal.overlay_bg);
        painter.rect_stroke(brect.shrink(0.5), CornerRadius::same(7), Stroke::new(1.0, pal.overlay_stroke), StrokeKind::Inside);
        painter.text(Pos2::new(brect.center().x, brect.top() + 12.0), Align2::CENTER_CENTER, text, FontId::proportional(11.5), pal.text);
        let track = Rect::from_min_size(Pos2::new(brect.left() + 12.0, brect.bottom() - 11.0), Vec2::new(brect.width() - 24.0, 4.0));
        painter.rect_filled(track, CornerRadius::same(2), pal.panel_alt);
        let fill_w = (track.width() * frac).max(2.0);
        painter.rect_filled(Rect::from_min_size(track.min, Vec2::new(fill_w, track.height())), CornerRadius::same(2), pal.accent);
    }

    fn paint_colorbar_overlay(&self, painter: &egui::Painter, rect: Rect) {
        let quality_mode = self.mesh_quality.view_enabled && !self.solution_active() && self.mesh.is_some();
        if !(self.scene_cache.contour && (self.project.results.colorbar && self.solution_active() || quality_mode)) {
            return;
        }
        let (symbol, unit) = if quality_mode {
            (self.scene_cache.field_symbol.as_str(), self.scene_cache.field_unit.as_str())
        } else {
            let Some(case) = self.active_case() else { return };
            if self.scene_cache.field_symbol.is_empty() {
                (case.result.field.as_str(), case.result.unit.as_str())
            } else {
                (self.scene_cache.field_symbol.as_str(), self.scene_cache.field_unit.as_str())
            }
        };
        let pal = self.pal;
        let (vmin, vmax) = self.effective_scalar_range();
        let cm = self.project.results.colormap;
        let panel_w = 116.0f32;
        let bar_h = (rect.height() - 176.0).clamp(130.0, 300.0);
        let panel_h = bar_h + 58.0;
        let panel = Rect::from_min_size(
            Pos2::new(rect.right() - panel_w - 10.0, rect.top() + ((rect.height() - panel_h) * 0.5 + 10.0).max(58.0)),
            Vec2::new(panel_w, panel_h),
        );
        painter.rect_filled(panel.translate(Vec2::new(0.0, 2.0)), CornerRadius::same(9), Color32::from_black_alpha(if pal.dark { 90 } else { 26 }));
        painter.rect_filled(panel, CornerRadius::same(9), pal.overlay_bg);
        painter.rect_stroke(panel.shrink(0.5), CornerRadius::same(9), Stroke::new(1.0, pal.overlay_stroke), StrokeKind::Inside);

        let tile = Rect::from_center_size(Pos2::new(panel.left() + 20.0, panel.top() + 20.0), Vec2::splat(22.0));
        paint_icon_tile(painter, tile, &pal, Icon::Colorbar, pal.accent, true);
        painter.text(Pos2::new(tile.right() + 6.0, panel.top() + 15.0), Align2::LEFT_CENTER, symbol, FontId::proportional(13.5), pal.text);
        let bar_subtitle = if unit.trim().is_empty() {
            "色标".to_owned()
        } else {
            format!("色标 · [{unit}]")
        };
        painter.text(Pos2::new(tile.right() + 6.0, panel.top() + 29.0), Align2::LEFT_CENTER, bar_subtitle, FontId::proportional(10.0), pal.text_faint);

        let bar = Rect::from_min_size(Pos2::new(panel.left() + 14.0, panel.top() + 40.0), Vec2::new(16.0, bar_h));
        let inner = bar.shrink(1.0);
        let segments = 96usize;
        for i in 0..segments {
            let t0 = i as f32 / segments as f32;
            let t1 = (i + 1) as f32 / segments as f32;
            let c = colormap_rgb(cm, (t0 + t1) * 0.5);
            let col = Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8);
            let y0 = inner.bottom() - t1 * inner.height();
            let y1 = inner.bottom() - t0 * inner.height();
            painter.rect_filled(Rect::from_min_max(Pos2::new(inner.left(), y0), Pos2::new(inner.right(), y1 + 0.6)), 0.0, col);
        }
        painter.rect_stroke(bar, CornerRadius::same(4), Stroke::new(1.0, pal.stroke_strong), StrokeKind::Inside);
        for k in 0..=4 {
            let frac = k as f32 / 4.0;
            let y = inner.bottom() - frac * inner.height();
            painter.line_segment([Pos2::new(bar.right() + 1.0, y), Pos2::new(bar.right() + 5.0, y)], Stroke::new(1.0, pal.text_muted));
            let value = vmin as f64 + (frac as f64) * (vmax as f64 - vmin as f64);
            painter.text(
                Pos2::new(bar.right() + 8.0, y.clamp(bar.top() + 2.0, bar.bottom() - 2.0)),
                Align2::LEFT_CENTER,
                fmt_smart(value),
                FontId::proportional(10.4),
                pal.text,
            );
        }
        if !quality_mode {
            if let Some(stats) = self.effective_filter_stats() {
                let pct = stats.ratio() * 100.0;
                let badge = Rect::from_min_size(
                    Pos2::new(panel.left(), panel.bottom() + 6.0),
                    Vec2::new(panel_w, 22.0),
                );
                painter.rect_filled(badge, CornerRadius::same(6), pal.overlay_bg);
                painter.rect_stroke(
                    badge.shrink(0.5),
                    CornerRadius::same(6),
                    Stroke::new(1.0, pal.overlay_stroke),
                    StrokeKind::Inside,
                );
                painter.text(
                    badge.center(),
                    Align2::CENTER_CENTER,
                    format!("过滤 {}/{} ({:.0}%)", stats.kept, stats.total, pct),
                    FontId::proportional(10.0),
                    if stats.kept == 0 { pal.warning } else { pal.accent },
                );
            }
        }
    }

    fn paint_click_eval_bubble(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        aspect: f32,
        uniforms: &FrameUniforms,
    ) {
        if !self.solution_active() {
            return;
        }
        let Some(rec) = &self.active_click_eval else {
            return;
        };
        let w = Vec3::new(
            rec.world_pos[0] as f32,
            rec.world_pos[1] as f32,
            rec.world_pos[2] as f32,
        );
        let clip = uniforms
            .clip_enabled
            .then_some((Vec3::from_array(uniforms.clip_normal), uniforms.clip_d));
        if rec.boundary_id != 0 && point_clipped(w, clip) {
            return;
        }
        let Some(sp) = self.camera.project(w, rect, aspect) else {
            return;
        };
        if !rect.shrink(4.0).contains(sp) {
            return;
        }
        let pal = self.pal;
        painter.circle_filled(sp, 6.5, Color32::from_black_alpha(150));
        painter.circle_stroke(sp, 5.5, Stroke::new(2.0, pal.accent));
        painter.circle_filled(sp, 2.0, Color32::WHITE);

        let coord_line = format!(
            "({:.4}, {:.4}, {:.4}) m",
            rec.world_pos[0], rec.world_pos[1], rec.world_pos[2]
        );
        let primary_line = if let Some(v) = rec.primary_value {
            if rec.primary_unit.trim().is_empty() {
                format!("{} = {}", rec.primary_label, fmt_smart(v))
            } else {
                format!("{} = {} {}", rec.primary_label, fmt_smart(v), rec.primary_unit)
            }
        } else {
            format!("{} = —", rec.primary_label)
        };
        let show_active_line = rec.active_error.is_some()
            || rec.active_label != rec.primary_label
            || rec.active_unit != rec.primary_unit;
        let mut text = format!("{coord_line}\n{primary_line}");
        let mut is_err = false;
        if show_active_line {
            if let Some(err) = &rec.active_error {
                text.push_str(&format!("\n表达式错误: {err}"));
                is_err = true;
            } else if let Some(v) = rec.active_value {
                if rec.active_unit.trim().is_empty() {
                    text.push_str(&format!("\n{} = {}", rec.active_label, fmt_smart(v)));
                } else {
                    text.push_str(&format!(
                        "\n{} = {} {}",
                        rec.active_label,
                        fmt_smart(v),
                        rec.active_unit
                    ));
                }
            }
        }
        let g = painter.layout(
            text,
            FontId::proportional(11.0),
            if is_err { pal.error } else { pal.text },
            260.0,
        );
        let pad_x = 8.0;
        let pad_y = 6.0;
        let bw = g.size().x + pad_x * 2.0;
        let bh = g.size().y + pad_y * 2.0;
        let lx = if sp.x + 12.0 + bw > rect.right() - 8.0 {
            (sp.x - bw - 12.0).max(rect.left() + 6.0)
        } else {
            sp.x + 12.0
        };
        let ly = if sp.y - bh - 10.0 < rect.top() + 6.0 {
            (sp.y + 10.0).min(rect.bottom() - bh - 6.0)
        } else {
            sp.y - bh - 10.0
        };
        let lrect = Rect::from_min_size(Pos2::new(lx, ly), Vec2::new(bw, bh));
        painter.rect_filled(lrect, CornerRadius::same(6), pal.overlay_bg);
        painter.rect_stroke(
            lrect,
            CornerRadius::same(6),
            Stroke::new(1.2, if is_err { pal.error } else { pal.accent }),
            StrokeKind::Inside,
        );
        painter.galley(
            Pos2::new(lrect.left() + pad_x, lrect.top() + pad_y),
            g,
            pal.text,
        );
    }

    fn paint_probe_markers(&self, painter: &egui::Painter, rect: Rect, aspect: f32, uniforms: &FrameUniforms) {
        if !self.solution_active() {
            return;
        }
        let pal = self.pal;
        let field_unit = if self.project.results.plot_quantity != crate::model::PlotQuantity::Primary {
            self.probes_unit.as_str()
        } else {
            self.active_case().map_or("", |c| c.result.unit.as_str())
        };
        for ev in &self.probes {
            let (Some(p), Some(v)) = (ev.point, ev.value) else { continue };
            let w = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
            if uniforms.clip_enabled && w.dot(Vec3::from_array(uniforms.clip_normal)) > uniforms.clip_d + 1e-5 {
                continue;
            }
            let Some(sp) = self.camera.project(w, rect, aspect) else { continue };
            if !rect.shrink(4.0).contains(sp) {
                continue;
            }
            painter.circle_filled(sp, 6.0, Color32::from_black_alpha(140));
            painter.circle_stroke(sp, 5.0, Stroke::new(2.0, pal.highlight));
            painter.circle_filled(sp, 1.8, Color32::WHITE);
            let text = if field_unit.is_empty() {
                format!("{}: {}", ev.name, fmt_smart(v))
            } else {
                format!("{}: {} {}", ev.name, fmt_smart(v), field_unit)
            };
            let g = painter.layout_no_wrap(text, FontId::proportional(11.0), pal.text);
            let lx = if sp.x + 10.0 + g.size().x + 12.0 > rect.right() - 8.0 { sp.x - g.size().x - 14.0 } else { sp.x + 10.0 };
            let ly = if sp.y - 24.0 < rect.top() + 6.0 { sp.y + 8.0 } else { sp.y - 24.0 };
            let lrect = Rect::from_min_size(Pos2::new(lx, ly), Vec2::new(g.size().x + 12.0, g.size().y + 6.0));
            painter.rect_filled(lrect, CornerRadius::same(4), pal.overlay_bg);
            painter.rect_stroke(lrect, CornerRadius::same(4), Stroke::new(1.0, pal.overlay_stroke), StrokeKind::Inside);
            painter.galley(Pos2::new(lrect.left() + 6.0, lrect.top() + 3.0), g, pal.text);
        }
    }

    fn paint_axis_triad(&self, painter: &egui::Painter, rect: Rect) {
        let pal = self.pal;
        let center = Pos2::new(rect.left() + 56.0, rect.bottom() - 56.0);
        let radius = 24.0;
        painter.circle_filled(center, 39.0, pal.overlay_bg);
        painter.circle_stroke(center, 39.0, Stroke::new(1.0, pal.overlay_stroke));
        painter.circle_stroke(center, 29.0, Stroke::new(1.0, with_alpha(pal.stroke_strong, 70)));
        let (forward, right, up) = self.camera.basis();
        let axes = [(Vec3::X, pal.axis_x, "X"), (Vec3::Y, pal.axis_y, "Y"), (Vec3::Z, pal.axis_z, "Z")];
        let mut ordered: Vec<(f32, Vec3, Color32, &str)> = axes.iter().map(|(a, c, n)| (a.dot(forward), *a, *c, *n)).collect();
        ordered.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, axis, color, name) in ordered {
            let tip = Pos2::new(center.x + axis.dot(right) * radius, center.y - axis.dot(up) * radius);
            let depth_fade = if axis.dot(forward) > 0.0 { 0.62 } else { 1.0 };
            let col = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), (255.0 * depth_fade) as u8);
            painter.line_segment([center, tip], Stroke::new(2.6, col));
            painter.circle_filled(tip, 8.4, pal.overlay_bg);
            painter.circle_filled(tip, 7.4, col);
            painter.text(tip, Align2::CENTER_CENTER, name, FontId::proportional(9.8), Color32::WHITE);
        }
        painter.circle_filled(center, 3.2, pal.overlay_stroke);
        painter.circle_filled(center, 1.7, pal.overlay_bg);
    }

    fn paint_clip_slider_overlay(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, painter: &egui::Painter, slider_rect: Rect) {
        let pal = self.pal;
        let resp = ui.interact(slider_rect, egui::Id::new("vp_clip_slider"), Sense::click_and_drag());
        let track_left = slider_rect.left() + 82.0;
        let track_right = slider_rect.right() - 54.0;
        let track_y = slider_rect.center().y;
        if self.scene_cache.clip_plane_ortho.is_some() && (resp.dragged() || resp.clicked()) {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - track_left) / (track_right - track_left)).clamp(0.0, 1.0);
                let offset = t * 2.0 - 1.0;
                if (offset - self.project.results.clip_offset).abs() > 1e-4 {
                    self.project.results.set_active_clip_offset(offset);
                    self.invalidate_results();
                    ctx.request_repaint();
                }
            }
        }
        let hovered = resp.hovered() || resp.dragged();
        painter.rect_filled(slider_rect, CornerRadius::same(8), pal.overlay_bg);
        painter.rect_stroke(slider_rect.shrink(0.5), CornerRadius::same(8), Stroke::new(1.0, if hovered { pal.accent } else { pal.overlay_stroke }), StrokeKind::Inside);
        draw_icon(painter, Pos2::new(slider_rect.left() + 17.0, track_y), 14.0, Icon::Slice, pal.accent);
        if let Some((disp_axis, disp_offset)) = self.scene_cache.clip_plane_ortho {
            let disp_bbox = self
                .scene_cache
                .clip_plane
                .map(|(_, b)| b)
                .unwrap_or_else(|| self.active_bbox());
            painter.text(Pos2::new(slider_rect.left() + 28.0, track_y), Align2::LEFT_CENTER, format!("{} 剖切", disp_axis.label()), FontId::proportional(12.0), pal.text);
            painter.line_segment([Pos2::new(track_left, track_y), Pos2::new(track_right, track_y)], Stroke::new(3.0, pal.stroke_strong));
            let hx = track_left + (disp_offset + 1.0) * 0.5 * (track_right - track_left);
            painter.line_segment([Pos2::new(track_left, track_y), Pos2::new(hx, track_y)], Stroke::new(3.0, pal.accent));
            painter.circle_filled(Pos2::new(hx, track_y), 7.5, pal.accent_text);
            painter.circle_stroke(Pos2::new(hx, track_y), 7.5, Stroke::new(2.5, pal.accent));
            let coord_text = if !disp_bbox.is_empty() {
                fmt_smart(slice_plane_coord(disp_bbox, disp_axis, disp_offset) * 1000.0) + "mm"
            } else {
                format!("{:+.0}%", disp_offset * 100.0)
            };
            painter.text(Pos2::new(slider_rect.right() - 10.0, track_y), Align2::RIGHT_CENTER, coord_text, FontId::proportional(11.0), pal.text_muted);
            resp.on_hover_cursor(CursorIcon::ResizeHorizontal);
        } else if let Some((plane, _)) = self.scene_cache.clip_plane {
            let n = plane.normal;
            let info = format!(
                "斜切面 n=({:.2}, {:.2}, {:.2})",
                n.x, n.y, n.z
            );
            painter.text(
                Pos2::new(slider_rect.left() + 28.0, track_y),
                Align2::LEFT_CENTER,
                info,
                FontId::proportional(12.0),
                pal.text,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_viewport_overlays(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        aspect: f32,
        uniforms: &FrameUniforms,
        reset_rect: Rect,
        wire_rect: Rect,
        preset_rects: [Rect; 3],
        slider_rect: Rect,
    ) {
        let pal = self.pal;
        let painter = ui.painter_at(rect);
        let ctx = ui.ctx().clone();

        self.paint_entity_highlights(&painter, rect, aspect);
        self.paint_mode_and_error_pills(&painter, rect);
        self.paint_pick_toolbar(ui, rect);
        self.paint_overlay_controls(ui, &ctx, reset_rect, wire_rect, preset_rects);
        self.paint_solving_banner(&painter, rect);
        self.paint_colorbar_overlay(&painter, rect);
        self.paint_probe_markers(&painter, rect, aspect, uniforms);
        self.paint_click_eval_bubble(&painter, rect, aspect, uniforms);
        self.paint_axis_triad(&painter, rect);

        self.paint_animation_bar_overlay(ui, &ctx, rect, slider_rect != Rect::NOTHING);

        if slider_rect != Rect::NOTHING {
            self.paint_clip_slider_overlay(ui, &ctx, &painter, slider_rect);
        } else if rect.height() > 220.0 {
            let hint = "左键旋转 · 中/右键平移 · 滚轮缩放 · 单击拾取 / Shift+单击多选 · F 归位";
            let g = painter.layout_no_wrap(hint.to_owned(), FontId::proportional(11.0), pal.text_muted);
            let hr = Rect::from_min_size(
                Pos2::new(rect.center().x - g.size().x * 0.5 - 8.0, rect.bottom() - 27.0),
                Vec2::new(g.size().x + 16.0, g.size().y + 6.0),
            );
            painter.rect_filled(hr, CornerRadius::same(5), pal.overlay_bg);
            painter.galley(Pos2::new(hr.left() + 8.0, hr.top() + 3.0), g, pal.text_muted);
        }
    }

    fn paint_animation_bar_overlay(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        rect: Rect,
        has_clip_slider: bool,
    ) {
        if !self.solution_active() || rect.width() < 360.0 || rect.height() < 240.0 {
            return;
        }
        let case_count = self.solution.as_ref().map(|s| s.cases.len()).unwrap_or(0);
        let has_disp = self
            .active_case()
            .map(|c| c.result.displacement.is_some())
            .unwrap_or(false);
        if case_count <= 1 && !has_disp {
            return;
        }
        let pal = self.pal;
        // Exclude the interactive animation bar (and any export controls) from captured frames.
        if self.frame_export.is_some() {
            return;
        }
        let bar_w = (rect.width() - 40.0).clamp(320.0, 520.0);
        let bar_h = 30.0;
        let bottom_offset = if has_clip_slider { 82.0 } else { 36.0 };
        let bar_rect = Rect::from_min_size(
            Pos2::new(rect.center().x - bar_w * 0.5, rect.bottom() - bottom_offset - bar_h),
            Vec2::new(bar_w, bar_h),
        );
        ui.painter_at(rect).rect_filled(bar_rect, CornerRadius::same(7), pal.overlay_bg);
        ui.painter_at(rect).rect_stroke(
            bar_rect,
            CornerRadius::same(7),
            Stroke::new(1.0, pal.stroke_strong),
            egui::StrokeKind::Inside,
        );

        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(bar_rect.shrink2(Vec2::new(8.0, 3.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        child.spacing_mut().item_spacing.x = 5.0;

        let export_info = self
            .frame_export
            .as_ref()
            .map(|f| (f.current_frame, f.total_frames, f.config.format));
        let exporting = export_info.is_some();

        child.add_enabled_ui(!exporting, |child| {
        if case_count > 1 {
            let active_idx = self.solution.as_ref().map(|s| s.active_case).unwrap_or(0);
            let play_txt = if self.transient_playing { "⏸" } else { "▶" };
            if child.small_button(play_txt).on_hover_text("播放 / 暂停多工况或瞬态动画").clicked() {
                self.transient_playing = !self.transient_playing;
                self.transient_last_tick = std::time::Instant::now();
            }
            if child.small_button("⏮").on_hover_text("上一帧").clicked() {
                self.transient_playing = false;
                let prev = if active_idx == 0 { case_count - 1 } else { active_idx - 1 };
                if let Some(s) = &mut self.solution {
                    s.active_case = prev;
                }
                self.project.results.set_legacy_case(prev);
                self.clear_click_eval_history();
                self.invalidate_results();
            }
            if child.small_button("⏭").on_hover_text("下一帧").clicked() {
                self.transient_playing = false;
                let next = (active_idx + 1) % case_count;
                if let Some(s) = &mut self.solution {
                    s.active_case = next;
                }
                self.project.results.set_legacy_case(next);
                self.clear_click_eval_history();
                self.invalidate_results();
            }
            let mut idx_val = active_idx;
            child.style_mut().spacing.slider_width = (bar_w - 265.0).clamp(60.0, 180.0);
            if child
                .add(egui::Slider::new(&mut idx_val, 0..=(case_count - 1)).show_value(false))
                .changed()
            {
                self.transient_playing = false;
                if let Some(s) = &mut self.solution {
                    s.active_case = idx_val;
                }
                self.project.results.set_legacy_case(idx_val);
                self.clear_click_eval_history();
                self.invalidate_results();
            }
            child.label(
                egui::RichText::new(format!("{}/{}", active_idx + 1, case_count))
                    .size(11.0)
                    .color(pal.text_muted),
            );
            let spd_lbl = format!("{:.1}x", self.transient_speed);
            if child.small_button(spd_lbl).on_hover_text("切换播放倍速 (0.5x / 1x / 2x)").clicked() {
                self.transient_speed = if self.transient_speed < 0.8 {
                    1.0
                } else if self.transient_speed < 1.5 {
                    2.0
                } else {
                    0.5
                };
            }
            let loop_lbl = if self.transient_loop { "循环" } else { "单次" };
            if child.small_button(loop_lbl).on_hover_text("切换循环播放").clicked() {
                self.transient_loop = !self.transient_loop;
            }
        } else if has_disp {
            let play_txt = if self.deform_anim_playing { "⏸" } else { "▶" };
            if child.small_button(play_txt).on_hover_text("播放 / 暂停变形相位动画").clicked() {
                self.project.results.deform_enabled = true;
                self.active_click_eval = None;
                self.deform_anim_playing = !self.deform_anim_playing;
                if self.deform_anim_playing {
                    self.deform_anim_active = true;
                    self.deform_anim_case_ptr = self.active_case().map_or(0, |c| std::sync::Arc::as_ptr(c) as usize);
                    self.deform_anim_last_tick = std::time::Instant::now();
                }
            }
            let mut deg = self.deform_anim_phase.to_degrees().rem_euclid(360.0);
            child.style_mut().spacing.slider_width = (bar_w - 230.0).clamp(60.0, 200.0);
            if child.add(egui::Slider::new(&mut deg, 0.0..=360.0).fixed_decimals(0).suffix("°")).changed() {
                self.project.results.deform_enabled = true;
                self.active_click_eval = None;
                self.deform_anim_playing = false;
                self.deform_anim_active = true;
                self.deform_anim_case_ptr = self.active_case().map_or(0, |c| std::sync::Arc::as_ptr(c) as usize);
                self.deform_anim_phase = deg.to_radians();
                self.scene_rev = self.scene_rev.wrapping_add(1);
            }
            let spd_lbl = format!("{:.1}x", self.deform_anim_speed);
            if child.small_button(spd_lbl).on_hover_text("切换相位倍速").clicked() {
                self.deform_anim_speed = if self.deform_anim_speed < 0.8 {
                    1.0
                } else if self.deform_anim_speed < 1.5 {
                    2.0
                } else {
                    0.5
                };
            }
        }

        });

        if let Some((cur, total, _fmt)) = export_info {
            let shown = cur.min(total);
            child.label(
                egui::RichText::new(format!("导出 {shown}/{total}"))
                    .size(11.0)
                    .strong()
                    .color(pal.accent),
            );
            if child
                .add(egui::Button::new(egui::RichText::new("取消").size(11.0).color(pal.error)).small())
                .on_hover_text("取消动画导出并清理临时文件")
                .clicked()
            {
                self.cancel_frame_export();
                ctx.request_repaint();
            }
        } else {
            let fmt = self.project.results.animation.format;
            let exp_lbl = match fmt {
                crate::model::AnimationFormat::Gif => "导出GIF",
                crate::model::AnimationFormat::PngSequence => "帧PNG",
            };
            let tip = match fmt {
                crate::model::AnimationFormat::Gif => "按当前动画配置导出原生 GIF 动画（可在结果面板调整帧源、FPS 与倍率）",
                crate::model::AnimationFormat::PngSequence => "按当前动画配置导出编号 PNG 帧序列（可在结果面板调整帧源与倍率）",
            };
            let can_export = !self.solving && !self.gmsh_running;
            if child
                .add_enabled(can_export, egui::Button::new(egui::RichText::new(exp_lbl).size(11.0)).small())
                .on_hover_text(tip)
                .clicked()
            {
                self.start_frame_export(true);
                ctx.request_repaint();
            }
        }
    }
}

impl Palette {
    fn viewport_bg_color(&self) -> Color32 {
        Color32::from_rgb(
            (self.viewport_bg[0] * 255.0) as u8,
            (self.viewport_bg[1] * 255.0) as u8,
            (self.viewport_bg[2] * 255.0) as u8,
        )
    }
}
