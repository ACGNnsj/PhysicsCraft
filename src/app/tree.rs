//! Model Builder tree panel (left dock).

use super::widgets::{draw_icon, icon_hue, panel_header, with_alpha, Icon};
use super::*;
use crate::geometry::Shape;
use crate::model::{DatasetKind, GeometryKind, PlotGroupKind};
use crate::theme::Palette;

struct RowOut {
    clicked: bool,
    arrow_clicked: bool,
}

#[allow(clippy::too_many_arguments)]
fn tree_row(
    ui: &mut egui::Ui,
    pal: &Palette,
    depth: usize,
    icon: Icon,
    icon_color: Color32,
    label: &str,
    selected: bool,
    expandable: Option<bool>,
    badge: Option<(&str, Color32)>,
    right_text: Option<&str>,
) -> RowOut {
    let width = ui.available_width().max(80.0);
    let icon_color = icon_hue(icon).unwrap_or(icon_color);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 27.0), egui::Sense::click());
    let hovered = response.hovered();
    let painter = ui.painter();

    // Faint indentation guides connect children to their parent branch.
    for k in 0..depth {
        let gx = rect.left() + 6.0 + k as f32 * 15.0 + 7.5;
        painter.line_segment(
            [Pos2::new(gx, rect.top() + 1.0), Pos2::new(gx, rect.bottom() - 1.0)],
            egui::Stroke::new(1.0, with_alpha(pal.stroke_strong, 80)),
        );
    }

    if selected {
        painter.rect_filled(rect, egui::CornerRadius::same(6), pal.accent_dim);
        painter.rect_stroke(
            rect.shrink(0.5),
            egui::CornerRadius::same(6),
            egui::Stroke::new(1.0, with_alpha(pal.accent, 0x66)),
            egui::StrokeKind::Inside,
        );
        painter.rect_filled(
            egui::Rect::from_min_size(Pos2::new(rect.left() + 1.0, rect.top() + 4.0), Vec2::new(3.0, rect.height() - 8.0)),
            egui::CornerRadius::same(2),
            pal.accent,
        );
    } else if hovered {
        painter.rect_filled(rect, egui::CornerRadius::same(6), pal.hover_bg);
    }

    let mut x = rect.left() + 6.0 + depth as f32 * 15.0;
    let mut arrow_rect = egui::Rect::NOTHING;
    if let Some(expanded) = expandable {
        arrow_rect = egui::Rect::from_center_size(Pos2::new(x + 7.5, rect.center().y), Vec2::new(17.0, 22.0));
        let c = arrow_rect.center();
        let ac = if hovered || selected { pal.accent } else { pal.text_muted };
        let astroke = egui::Stroke::new(1.7, ac);
        if expanded {
            painter.add(egui::Shape::line(vec![Pos2::new(c.x - 3.4, c.y - 1.7), Pos2::new(c.x, c.y + 1.9), Pos2::new(c.x + 3.4, c.y - 1.7)], astroke));
        } else {
            painter.add(egui::Shape::line(vec![Pos2::new(c.x - 1.7, c.y - 3.4), Pos2::new(c.x + 1.9, c.y), Pos2::new(c.x - 1.7, c.y + 3.4)], astroke));
        }
        x += 17.0;
    }

    // Soft tinted icon tile gives every node a crisp anchor. Real COMSOL icons
    // are full-colour glyphs on a flat row, so the tile stays very faint.
    let tile = egui::Rect::from_center_size(Pos2::new(x + 9.5, rect.center().y), Vec2::splat(19.0));
    let _ = tile;
    draw_icon(painter, Pos2::new(x + 9.5, rect.center().y), 17.0, icon, icon_color);
    x += 24.0;

    // Right-side badge / secondary text.
    let mut right_x = rect.right() - 6.0;
    if let Some((btext, bcolor)) = badge {
        let w = (btext.chars().map(|c| if c.is_ascii() { 6.2 } else { 11.2 }).sum::<f32>() + 14.0).min(rect.width() * 0.42);
        let brect = egui::Rect::from_min_max(Pos2::new(right_x - w, rect.center().y - 9.0), Pos2::new(right_x, rect.center().y + 9.0));
        painter.rect_filled(brect, egui::CornerRadius::same(9), pal.panel_alt);
        painter.rect_stroke(
            brect.shrink(0.5),
            egui::CornerRadius::same(9),
            egui::Stroke::new(1.0, with_alpha(bcolor, 46)),
            egui::StrokeKind::Inside,
        );
        painter.text(brect.center(), egui::Align2::CENTER_CENTER, btext, egui::FontId::proportional(10.8), bcolor);
        right_x -= w + 5.0;
    }
    if let Some(rt) = right_text {
        let w = (rt.chars().map(|c| if c.is_ascii() { 6.2 } else { 11.0 }).sum::<f32>()).min(rect.width() * 0.35);
        painter.text(
            Pos2::new(right_x, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            rt,
            egui::FontId::proportional(10.8),
            pal.text_faint,
        );
        right_x -= w + 5.0;
    }

    // Label (clipped to available room).
    let label_color = pal.text;
    let max_w = (right_x - x - 4.0).max(20.0);
    let galley = painter.layout(label.to_owned(), egui::FontId::proportional(13.2), label_color, max_w);
    let text_pos = Pos2::new(x, rect.center().y - galley.size().y * 0.5);
    painter.galley(text_pos, galley, label_color);

    let mut out = RowOut { clicked: false, arrow_clicked: false };
    if response.clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            if expandable.is_some() && arrow_rect.expand(5.0).contains(pos) {
                out.arrow_clicked = true;
            } else {
                out.clicked = true;
            }
        } else {
            out.clicked = true;
        }
    }
    out
}

fn is_expanded(expanded: &HashSet<String>, key: &str) -> bool {
    expanded.contains(key)
}

/// Compact text+icon control used by the Model Builder toolbar.
fn tree_tool_button(ui: &mut egui::Ui, pal: &Palette, icon: Icon, label: &str, tip: &str) -> bool {
    let text_w = label.chars().map(|c| if c.is_ascii() { 6.8 } else { 11.8 }).sum::<f32>();
    let size = Vec2::new(text_w + 30.0, 22.0);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = response.hovered();
    if hovered {
        ui.painter().rect_filled(rect, egui::CornerRadius::same(5), pal.hover_bg);
        ui.painter().rect_stroke(rect.shrink(0.5), egui::CornerRadius::same(5), egui::Stroke::new(1.0, with_alpha(pal.accent, 0x66)), egui::StrokeKind::Inside);
    }
    draw_icon(ui.painter(), Pos2::new(rect.left() + 13.0, rect.center().y), 12.5, icon, if hovered { pal.accent } else { pal.text_muted });
    ui.painter().text(
        Pos2::new(rect.left() + 23.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(11.2),
        if hovered { pal.text } else { pal.text_muted },
    );
    response.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

fn tree_divider(ui: &mut egui::Ui, pal: &Palette) {
    ui.add_space(4.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 0.0, with_alpha(pal.stroke_strong, 90));
    ui.add_space(4.0);
}

impl WorkbenchApp {
    pub(super) fn ui_model_builder(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal;
        let domains = self.project.geometry.len();
        egui::Frame::new()
            .fill(pal.panel_bg)
            .inner_margin(egui::Margin { left: 8, right: 8, top: 8, bottom: 8 })
            .show(ui, |ui| {
                panel_header(ui, &pal, Icon::Component, "模型开发器", Some(&format!("{domains} 个域")));
                let mut expand_all = false;
                let mut collapse_all = false;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("工作流").size(11.0).color(pal.text_faint));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if tree_tool_button(ui, &pal, Icon::CollapseAll, "折叠", "折叠全部节点") {
                            collapse_all = true;
                        }
                        if tree_tool_button(ui, &pal, Icon::ExpandAll, "展开", "展开全部节点") {
                            expand_all = true;
                        }
                    });
                });
                let (toolbar_sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(toolbar_sep, 0.0, pal.stroke);
                ui.add_space(5.0);
                // Real COMSOL Model Builder has a "Filter Text" input above the
                // tree; typing shows only matching nodes.
                ui.horizontal(|ui| {
                    let (ir, _) = ui.allocate_exact_size(Vec2::new(14.0, 22.0), egui::Sense::hover());
                    draw_icon(ui.painter(), ir.center(), 12.0, Icon::Search, pal.text_faint);
                    ui.add(
                        egui::TextEdit::singleline(&mut self.tree_filter)
                            .id_salt("tree_filter_edit")
                            .font(egui::FontId::proportional(12.2))
                            .text_color(pal.text)
                            .background_color(pal.input_bg)
                            .hint_text(RichText::new("筛选文本").size(12.0).color(pal.text_faint))
                            .desired_width((ui.available_width() - 2.0).max(40.0)),
                    );
                });
                ui.add_space(4.0);
                if expand_all {
                    for k in ["global", "component", "geometry", "materials", "physics", "study", "results", "pairs"] {
                        self.expanded.insert(k.to_owned());
                    }
                }
                if collapse_all {
                    self.expanded.clear();
                }
                let filtering = !self.tree_filter.trim().is_empty();
                let avail_h = ui.available_height();
                let scroll_h = (avail_h - 88.0).max(120.0);
                egui::ScrollArea::vertical()
                    .id_salt("model_tree_scroll")
                    .auto_shrink([false, false])
                    .max_height(scroll_h)
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        if filtering {
                            self.tree_filtered(ui, &pal);
                        } else {
                            self.tree_contents(ui, &pal);
                        }
                        ui.add_space(8.0);
                    });
                ui.add_space(4.0);
                self.tree_footer(ui, &pal);
            });
    }

    fn tree_footer(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, 0.0, pal.stroke);
        ui.add_space(6.0);
        let state_color = if self.solving { pal.warning } else if self.solution.is_some() { pal.success } else { pal.text_faint };
        egui::Frame::new()
            .fill(pal.card_bg)
            .stroke(egui::Stroke::new(1.0, pal.stroke))
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(egui::Margin { left: 10, right: 10, top: 8, bottom: 8 })
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                ui.horizontal(|ui| {
                    let (dot, _) = ui.allocate_exact_size(Vec2::new(13.0, 18.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot.center(), 5.2, with_alpha(state_color, 0x33));
                    ui.painter().circle_filled(dot.center(), 2.8, state_color);
                    let status = if self.solving {
                        if self.solve_is_external { "外部求解器运行中…".to_owned() } else { format!("求解中… 迭代 {}", self.live_iter) }
                    } else if let Some(sol) = &self.solution {
                        if sol.cases.len() > 1 { format!("已完成 · {} 个工况", sol.cases.len()) } else if sol.external { "外部求解结果已载入".to_owned() } else { "已求解 · 云图可用".to_owned() }
                    } else {
                        "尚未求解".to_owned()
                    };
                    ui.label(RichText::new(status).size(12.2).strong().color(pal.text));
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("物理场: {}", self.project.physics.kind.short_label())).size(11.5).color(pal.text_muted));
                    ui.label(RichText::new("·").size(11.5).color(pal.text_faint));
                    let mesh_text = match &self.mesh {
                        Some(m) if self.mesh_stale => format!("网格 {} 节点（需重建）", m.nodes.len()),
                        Some(m) => format!("网格 {} 节点", m.nodes.len()),
                        None => "网格未生成".to_owned(),
                    };
                    ui.label(RichText::new(mesh_text).size(11.5).color(pal.text_muted));
                });
                if self.solving {
                    let frac = if self.live_max_iter > 0 {
                        (self.live_iter as f32 / self.live_max_iter as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let (track, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 4.0), egui::Sense::hover());
                    ui.painter().rect_filled(track, egui::CornerRadius::same(2), pal.panel_alt);
                    let fill_w = (track.width() * frac).max(3.0);
                    ui.painter().rect_filled(
                        egui::Rect::from_min_size(track.min, Vec2::new(fill_w, track.height())),
                        egui::CornerRadius::same(2),
                        pal.accent,
                    );
                }
            });
    }

    fn tree_global_definitions(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let global_open = is_expanded(&self.expanded, "global");
        let out = tree_row(ui, pal, 0, Icon::Folder, pal.cat_blue, "全局定义", false, Some(global_open), None, None);
        if out.arrow_clicked || out.clicked {
            toggle_set(&mut self.expanded, "global");
        }
        if !global_open {
            return;
        }
        let param_badge = format!("{}", self.project.parameters.len());
        let out = tree_row(
            ui, pal, 1, Icon::Sigma, pal.cat_blue, "参数 1",
            self.selection == Selection::Parameters, None, Some((&param_badge, pal.text_muted)), None,
        );
        if out.clicked {
            self.select_node(Selection::Parameters, RibbonTab::Definitions);
        }
        let funcs_open = is_expanded(&self.expanded, "functions");
        let func_badge = format!("{}", self.project.functions.len());
        let out = tree_row(
            ui, pal, 1, Icon::Sigma, pal.cat_blue, "函数",
            self.selection == Selection::Functions, Some(funcs_open), Some((&func_badge, pal.text_muted)), None,
        );
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "functions");
        } else if out.clicked {
            self.expanded.insert("functions".into());
            self.select_node(Selection::Functions, RibbonTab::Definitions);
        }
        if funcs_open {
            let signatures: Vec<String> = self
                .project
                .functions
                .iter()
                .map(|f| if f.args.is_empty() { format!("{}()", f.name) } else { format!("{}({})", f.name, f.args.join(", ")) })
                .collect();
            for signature in signatures {
                if tree_row(ui, pal, 2, Icon::Sigma, pal.cat_blue, &signature, false, None, None, None).clicked {
                    self.select_node(Selection::Functions, RibbonTab::Definitions);
                }
            }
        }
        if tree_row(
            ui, pal, 1, Icon::Library, pal.cat_amber, "材料库",
            self.selection == Selection::MaterialLibrary, None, Some(("6 种", pal.text_muted)), None,
        ).clicked {
            self.select_node(Selection::MaterialLibrary, RibbonTab::Materials);
        }
        if tree_row(
            ui, pal, 1, Icon::Info, pal.cat_gray, "方程视图",
            self.selection == Selection::EquationView, None, None, None,
        ).clicked {
            self.select_node(Selection::EquationView, RibbonTab::Definitions);
        }
        let cs_open = is_expanded(&self.expanded, "csys");
        let cs_badge = format!("{}", self.project.coord_systems.len());
        let out = tree_row(
            ui, pal, 1, Icon::Layout, pal.cat_blue, "坐标系",
            self.selection == Selection::CoordSystems, Some(cs_open), Some((&cs_badge, pal.text_muted)), None,
        );
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "csys");
        } else if out.clicked {
            self.expanded.insert("csys".into());
            self.select_node(Selection::CoordSystems, RibbonTab::Definitions);
        }
        if cs_open {
            let names: Vec<String> = self.project.coord_systems.iter().map(|c| c.name.clone()).collect();
            for name in names {
                if tree_row(ui, pal, 2, Icon::Layout, pal.cat_blue, &name, false, None, None, None).clicked {
                    self.select_node(Selection::CoordSystems, RibbonTab::Definitions);
                }
            }
        }
    }

    fn tree_geometry_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let geom_open = is_expanded(&self.expanded, "geometry");
        let geom_badge = format!("{} 个域", self.project.geometry.len());
        let out = tree_row(
            ui, pal, 1, Icon::Cube, pal.cat_orange, "几何 1",
            self.selection == Selection::Geometry, Some(geom_open), Some((&geom_badge, pal.text_muted)), None,
        );
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "geometry");
        } else if out.clicked {
            self.expanded.insert("geometry".into());
            self.select_node(Selection::Geometry, RibbonTab::Geometry);
        }
        if !geom_open {
            return;
        }
        let n = self.project.geometry.len();
        for i in 0..n {
            let (name, icon) = {
                let g = &self.project.geometry[i];
                let icon = match g.kind {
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
                (g.name.clone(), icon)
            };
            let mat_name = self
                .project
                .geometry
                .get(i)
                .and_then(|g| self.project.materials.get(g.material))
                .map(|m| m.name.clone())
                .unwrap_or_default();
            if tree_row(
                ui, pal, 2, icon, pal.cat_orange, &name,
                self.selection == Selection::GeometryFeature(i), None, None, Some(&mat_name),
            ).clicked {
                self.selected_domain = Some(i);
                self.select_node(Selection::GeometryFeature(i), RibbonTab::Geometry);
            }
        }
        if n == 0 {
            if tree_row(ui, pal, 2, Icon::Add, pal.text_faint, "添加图元（几何为空）", false, None, None, None).clicked {
                self.select_node(Selection::Geometry, RibbonTab::Geometry);
            }
        } else {
            let fin_label = format!("{} (fin)", self.project.geometry_finalization.label());
            if tree_row(ui, pal, 2, Icon::Layout, pal.text_muted, &fin_label, false, None, None, Some("完成")).clicked {
                self.select_node(Selection::Geometry, RibbonTab::Geometry);
            }
        }
    }

    fn tree_variables_and_pairs(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let vars_open = is_expanded(&self.expanded, "variables");
        let var_badge = format!("{}", self.project.variables.len());
        let out = tree_row(
            ui, pal, 1, Icon::Sigma, pal.cat_blue, "变量 1",
            self.selection == Selection::Variables, Some(vars_open), Some((&var_badge, pal.text_muted)), None,
        );
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "variables");
        } else if out.clicked {
            self.expanded.insert("variables".into());
            self.select_node(Selection::Variables, RibbonTab::Definitions);
        }
        if vars_open {
            let names: Vec<String> = self.project.variables.iter().map(|v| v.name.clone()).collect();
            for name in names {
                if tree_row(ui, pal, 2, Icon::Sigma, pal.cat_blue, &name, false, None, None, None).clicked {
                    self.select_node(Selection::Variables, RibbonTab::Definitions);
                }
            }
        }
        if self.project.geometry_finalization == crate::model::GeometryFinalization::FormAssembly
            || !self.project.identity_pairs.is_empty()
        {
            let pairs_open = is_expanded(&self.expanded, "pairs");
            let pair_badge = format!("{}", self.project.identity_pairs.len());
            let out = tree_row(
                ui, pal, 1, Icon::Layout, pal.cat_blue, "一致对",
                self.selection == Selection::IdentityPairs, Some(pairs_open), Some((&pair_badge, pal.text_muted)), None,
            );
            if out.arrow_clicked {
                toggle_set(&mut self.expanded, "pairs");
            } else if out.clicked {
                self.expanded.insert("pairs".into());
                self.select_node(Selection::IdentityPairs, RibbonTab::Definitions);
            }
            if pairs_open {
                let items: Vec<(String, bool)> = self
                    .project
                    .identity_pairs
                    .iter()
                    .map(|p| (p.name.clone(), p.enabled))
                    .collect();
                for (name, enabled) in items {
                    let badge = if enabled { ("启用", pal.accent) } else { ("禁用", pal.text_muted) };
                    let color = if enabled { pal.cat_blue } else { pal.text_muted };
                    if tree_row(ui, pal, 2, Icon::Layout, color, &name, false, None, Some(badge), None).clicked {
                        self.select_node(Selection::IdentityPairs, RibbonTab::Definitions);
                    }
                }
            }
        }
        // Named Selections section
        let ns_open = is_expanded(&self.expanded, "named_selections");
        let ns_count = self.project.named_selections.len();
        let has_warn = self.project.named_selections.iter().any(|n| n.status != crate::topology::RebindStatus::Resolved);
        let ns_badge = format!("{ns_count}");
        let ns_badge_color = if has_warn { pal.warning } else { pal.text_muted };
        let out = tree_row(
            ui, pal, 1, Icon::Boundary, if has_warn { pal.warning } else { pal.accent }, "命名选择集",
            self.selection == Selection::NamedSelections, Some(ns_open), Some((&ns_badge, ns_badge_color)), None,
        );
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "named_selections");
        } else if out.clicked {
            self.expanded.insert("named_selections".into());
            self.select_node(Selection::NamedSelections, RibbonTab::Definitions);
        }
        if ns_open {
            let items: Vec<(usize, String, crate::topology::RebindStatus)> = self
                .project
                .named_selections
                .iter()
                .enumerate()
                .map(|(i, n)| (i, n.name.clone(), n.status))
                .collect();
            for (i, name, status) in items {
                let (btxt, bcol) = match status {
                    crate::topology::RebindStatus::Resolved => ("已解析", pal.success),
                    crate::topology::RebindStatus::Partial => ("部分", pal.warning),
                    crate::topology::RebindStatus::Unresolved => ("未解析", pal.error),
                };
                if tree_row(
                    ui, pal, 2, Icon::Boundary, bcol, &name,
                    self.selection == Selection::NamedSelection(i), None, Some((btxt, bcol)), None,
                ).clicked {
                    self.select_node(Selection::NamedSelection(i), RibbonTab::Definitions);
                }
            }
        }
    }

    fn tree_materials_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let mats_open = is_expanded(&self.expanded, "materials");
        let mat_badge = format!("{} 种", self.project.materials.len());
        let out = tree_row(
            ui, pal, 1, Icon::Material, pal.cat_amber, "材料",
            self.selection == Selection::Materials, Some(mats_open), Some((&mat_badge, pal.text_muted)), None,
        );
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "materials");
        } else if out.clicked {
            self.expanded.insert("materials".into());
            self.select_node(Selection::Materials, RibbonTab::Materials);
        }
        if !mats_open {
            return;
        }
        let mats: Vec<(String, bool)> = self
            .project
            .materials
            .iter()
            .enumerate()
            .map(|(i, m)| (m.name.clone(), self.project.geometry.iter().any(|g| g.material == i)))
            .collect();
        for (name, used) in mats {
            let color = if used { pal.cat_amber } else { pal.text_faint };
            let badge = if used { Some(("已指派", pal.success)) } else { None };
            if tree_row(ui, pal, 2, Icon::Material, color, &name, false, None, badge, None).clicked {
                self.select_node(Selection::Materials, RibbonTab::Materials);
            }
        }
    }

    fn tree_physics_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let phys_open = is_expanded(&self.expanded, "physics");
        let kind = self.project.physics.kind;
        let phys_icon = match kind {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ThermalStress
            | PhysicsKind::ConjugateHeatTransfer => Icon::Heat,
            PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents | PhysicsKind::ElectroThermalStress => Icon::Bolt,
            PhysicsKind::SolidMechanics | PhysicsKind::LaminarFlow => Icon::Cube,
        };
        let phys_color = match kind {
            PhysicsKind::HeatTransfer => pal.cat_amber,
            PhysicsKind::Electrostatics => pal.cat_blue,
            PhysicsKind::ElectricCurrents => pal.cat_cyan,
            PhysicsKind::JouleHeating | PhysicsKind::ThermalStress => pal.cat_orange,
            PhysicsKind::SolidMechanics => pal.cat_green,
            PhysicsKind::ElectroThermalStress => pal.cat_purple,
            PhysicsKind::LaminarFlow => pal.cat_cyan,
            PhysicsKind::ConjugateHeatTransfer => pal.cat_orange,
        };
        let phys_badge = if self.solution_active() { Some(("已求解", pal.success)) } else { None };
        let tag = match kind {
            PhysicsKind::HeatTransfer => "ht",
            PhysicsKind::Electrostatics => "es",
            PhysicsKind::ElectricCurrents => "ec",
            PhysicsKind::JouleHeating => "jh",
            PhysicsKind::SolidMechanics => "solid",
            PhysicsKind::ThermalStress => "ts",
            PhysicsKind::ElectroThermalStress => "ets",
            PhysicsKind::LaminarFlow => "spf",
            PhysicsKind::ConjugateHeatTransfer => "cht",
        };
        let phys_label = format!("{} ({tag})", kind.short_label());
        let out = tree_row(
            ui, pal, 1, phys_icon, phys_color, &phys_label,
            self.selection == Selection::Physics, Some(phys_open), phys_badge, None,
        );
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "physics");
        } else if out.clicked {
            self.expanded.insert("physics".into());
            self.select_node(Selection::Physics, RibbonTab::Physics);
        }
        if !phys_open {
            return;
        }
        let domain_count = format!("{}", self.project.geometry.len());
        if tree_row(ui, pal, 2, Icon::Sigma, pal.cat_blue, "域条件 1", false, None, Some((&domain_count, pal.text_muted)), None).clicked {
            self.select_node(Selection::Physics, RibbonTab::Physics);
        }
        let bc_count = match kind {
            PhysicsKind::HeatTransfer => self.project.physics.heat.boundaries.len(),
            PhysicsKind::Electrostatics => self.project.physics.electro.boundaries.len(),
            PhysicsKind::ElectricCurrents => self.project.physics.current.boundaries.len(),
            PhysicsKind::JouleHeating => {
                self.project.physics.heat.boundaries.len() + self.project.physics.current.boundaries.len()
            }
            PhysicsKind::SolidMechanics => self.project.physics.solid.boundaries.len(),
            PhysicsKind::ThermalStress => {
                self.project.physics.heat.boundaries.len() + self.project.physics.solid.boundaries.len()
            }
            PhysicsKind::ElectroThermalStress => {
                self.project.physics.current.boundaries.len()
                    + self.project.physics.heat.boundaries.len()
                    + self.project.physics.solid.boundaries.len()
            }
            PhysicsKind::LaminarFlow => self.project.physics.fluid.boundaries.len(),
            PhysicsKind::ConjugateHeatTransfer => {
                self.project.physics.fluid.boundaries.len()
                    + self.project.physics.heat.boundaries.len()
            }
        };
        let bc_badge = format!("{bc_count}");
        if tree_row(ui, pal, 2, Icon::Boundary, pal.accent, "边界条件", false, None, Some((&bc_badge, pal.text_muted)), None).clicked {
            self.select_node(Selection::Physics, RibbonTab::Physics);
        }
        if let Some(bid) = self.selected_boundary {
            let name = self
                .preview
                .as_ref()
                .and_then(|p| p.boundaries.iter().find(|b| b.id == bid))
                .map(|b| b.name.clone())
                .unwrap_or_else(|| format!("边界 {bid}"));
            if tree_row(ui, pal, 2, Icon::ProbePoint, pal.highlight, &format!("已选: {name}"), false, None, None, None).clicked {
                self.select_node(Selection::Physics, RibbonTab::Physics);
            }
        }
    }

    fn tree_mesh_row(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let (mesh_badge_text, mesh_badge_color) = match &self.mesh {
            Some(_) if self.mesh_stale => ("需重建".to_owned(), pal.warning),
            Some(m) => (format!("{} 节点", m.nodes.len()), pal.success),
            None => ("未生成".to_owned(), pal.text_muted),
        };
        let preset_label = self.project.mesh.preset.label().to_owned();
        if tree_row(
            ui, pal, 1, Icon::Mesh, pal.cat_gray, "网格 1",
            self.selection == Selection::Mesh, None, Some((&mesh_badge_text, mesh_badge_color)), Some(&preset_label),
        ).clicked {
            self.select_node(Selection::Mesh, RibbonTab::Mesh);
        }
    }

    fn tree_contents(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        self.tree_global_definitions(ui, pal);
        tree_divider(ui, pal);
        let comp_open = is_expanded(&self.expanded, "component");
        let out = tree_row(ui, pal, 0, Icon::Component, pal.cat_blue, "组件 1 (comp1)", false, Some(comp_open), None, None);
        if out.arrow_clicked || out.clicked {
            toggle_set(&mut self.expanded, "component");
        }
        if comp_open {
            self.tree_geometry_section(ui, pal);
            self.tree_variables_and_pairs(ui, pal);
            self.tree_materials_section(ui, pal);
            self.tree_physics_section(ui, pal);
            self.tree_mesh_row(ui, pal);
        }
        self.tree_research_results(ui, pal);
    }

    fn tree_research_results(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        tree_divider(ui, pal);
        // ---------------- 研究 ----------------
        let study_open = is_expanded(&self.expanded, "study");
        let kind = self.project.study.kind;
        let badge_text = kind.label();
        let out = tree_row(
            ui,
            pal,
            0,
            Icon::Study,
            pal.cat_cyan,
            "研究 1",
            self.selection == Selection::Study,
            Some(study_open),
            Some((badge_text, pal.text_muted)),
            None,
        );
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "study");
        } else if out.clicked {
            self.expanded.insert("study".into());
            self.select_node(Selection::Study, RibbonTab::Study);
        }
        if study_open {
            if !self.project.study.steps.is_empty() {
                let mut clicked_study_step = false;
                for (si, step) in self.project.study.steps.iter().enumerate() {
                    let s_name = if step.name.trim().is_empty() {
                        format!("步骤 {}：{}", si + 1, step.kind.label())
                    } else {
                        format!("步骤 {}：{}", si + 1, step.name.trim())
                    };
                    let s_icon = match step.kind {
                        StudyKind::Stationary => Icon::Solve,
                        StudyKind::Parametric | StudyKind::FrequencyDomain => Icon::Sweep,
                        _ => Icon::Study,
                    };
                    let badge = if !step.enabled {
                        Some(("停用", pal.text_faint))
                    } else if let Some(pk) = step.physics_override {
                        Some((pk.label(), pal.text_muted))
                    } else {
                        None
                    };
                    let out = tree_row(ui, pal, 1, s_icon, pal.cat_cyan, &s_name, false, None, badge, None);
                    if out.clicked {
                        clicked_study_step = true;
                    }
                }
                if clicked_study_step {
                    self.select_node(Selection::Study, RibbonTab::Study);
                }
            } else {
            let label = match kind {
                StudyKind::Stationary => "步骤 1：稳态".to_owned(),
                StudyKind::Parametric => format!(
                    "步骤 1：参数扫描 ({})",
                    crate::model::sweep_summary_label(&self.project.study)
                ),
                StudyKind::Transient => format!(
                    "步骤 1：瞬态 (Δt={} s, {} 步)",
                    self.project.study.time_step, self.project.study.time_steps
                ),
                StudyKind::Eigenfrequency => format!("步骤 1：特征频率 ({} 阶)", self.project.study.eigen_modes),
                StudyKind::FrequencyDomain => format!("步骤 1：频域扫频 ({} 点)", self.project.study.freq_steps),
                StudyKind::LinearBuckling => format!("步骤 1：线性屈曲 ({} 阶)", self.project.study.buckling_modes),
                StudyKind::TopologyOptimization => format!("步骤 1：拓扑优化 (Vf={})", self.project.study.topo_vol_frac),
            };
            let icon = match kind {
                StudyKind::Stationary => Icon::Solve,
                StudyKind::Parametric => Icon::Sweep,
                StudyKind::Transient
                | StudyKind::Eigenfrequency
                | StudyKind::LinearBuckling
                | StudyKind::TopologyOptimization => Icon::Study,
                StudyKind::FrequencyDomain => Icon::Sweep,
            };
            let out = tree_row(ui, pal, 1, icon, pal.cat_cyan, &label, false, None, None, None);
            if out.clicked {
                self.select_node(Selection::Study, RibbonTab::Study);
            }
            }
        }

        tree_divider(ui, pal);
        // ---------------- 结果 ----------------
        let res_open = is_expanded(&self.expanded, "results");
        let current_view = match self.selection {
            Selection::Results(v) => Some(v),
            _ => None,
        };
        let res_badge = if self.solution.is_some() { Some(("可用", pal.success)) } else { Some(("待求解", pal.text_faint)) };
        let out = tree_row(ui, pal, 0, Icon::Results, pal.cat_purple, "结果", false, Some(res_open), res_badge, None);
        if out.arrow_clicked {
            toggle_set(&mut self.expanded, "results");
        } else if out.clicked {
            self.expanded.insert("results".into());
            self.select_node(Selection::Results(ResultView::Surface), RibbonTab::Results);
        }
        if res_open {
            // 数据集子分支
            let ds_open = is_expanded(&self.expanded, "results_datasets");
            let ds_count = format!("{}", self.project.results.datasets.len());
            let ds_out = tree_row(
                ui,
                pal,
                1,
                Icon::Library,
                pal.cat_purple,
                "数据集",
                false,
                Some(ds_open),
                Some((&ds_count, pal.text_muted)),
                None,
            );
            if ds_out.arrow_clicked {
                toggle_set(&mut self.expanded, "results_datasets");
            } else if ds_out.clicked {
                self.expanded.insert("results_datasets".into());
                if !self.project.results.datasets.is_empty() {
                    self.select_node(Selection::Results(ResultView::Dataset(0)), RibbonTab::Results);
                }
            }
            if ds_open {
                let items: Vec<(usize, String, &'static str, Icon)> = self
                    .project
                    .results
                    .datasets
                    .iter()
                    .enumerate()
                    .map(|(i, ds)| {
                        let icon = match ds.kind {
                            DatasetKind::Solution { .. } => Icon::Results,
                            DatasetKind::CutPlane { .. } => Icon::Slice,
                            DatasetKind::CutLine3D { .. } => Icon::Curve,
                            DatasetKind::CutPoint3D { .. } => Icon::Probe,
                        };
                        (i, ds.name.clone(), ds.kind_badge(), icon)
                    })
                    .collect();
                for (i, name, badge_lbl, icon) in items {
                    let out = tree_row(
                        ui,
                        pal,
                        2,
                        icon,
                        pal.cat_purple,
                        &name,
                        current_view == Some(ResultView::Dataset(i)),
                        None,
                        Some((badge_lbl, pal.text_muted)),
                        None,
                    );
                    if out.clicked {
                        self.select_node(Selection::Results(ResultView::Dataset(i)), RibbonTab::Results);
                    }
                }
            }

            // 绘图组子分支
            let pg_open = is_expanded(&self.expanded, "results_plots");
            let pg_count = format!("{}", self.project.results.plot_groups.len());
            let pg_out = tree_row(
                ui,
                pal,
                1,
                Icon::Surface,
                pal.cat_purple,
                "绘图组",
                false,
                Some(pg_open),
                Some((&pg_count, pal.text_muted)),
                None,
            );
            if pg_out.arrow_clicked {
                toggle_set(&mut self.expanded, "results_plots");
            } else if pg_out.clicked {
                self.expanded.insert("results_plots".into());
                if !self.project.results.plot_groups.is_empty() {
                    self.select_node(Selection::Results(ResultView::PlotGroup(0)), RibbonTab::Results);
                }
            }
            if pg_open {
                let items: Vec<(usize, String, String, Icon)> = self
                    .project
                    .results
                    .plot_groups
                    .iter()
                    .enumerate()
                    .map(|(i, pg)| {
                        let icon = match pg.kind {
                            PlotGroupKind::Surface3D { .. } => Icon::Surface,
                            PlotGroupKind::Slice3D { .. } => Icon::Slice,
                            PlotGroupKind::LineGraph1D => Icon::Curve,
                            PlotGroupKind::PointEval => Icon::Probe,
                        };
                        (i, pg.name.clone(), pg.dataset_id.clone(), icon)
                    })
                    .collect();
                for (i, name, ds_id, icon) in items {
                    let out = tree_row(
                        ui,
                        pal,
                        2,
                        icon,
                        pal.cat_purple,
                        &name,
                        current_view == Some(ResultView::PlotGroup(i)),
                        None,
                        Some((&ds_id, pal.text_muted)),
                        None,
                    );
                    if out.clicked {
                        self.select_node(Selection::Results(ResultView::PlotGroup(i)), RibbonTab::Results);
                    }
                }
            }

            let rows = [
                (ResultView::Surface, Icon::Surface, "3D 表面云图"),
                (ResultView::Slice, Icon::Slice, "剖切面云图"),
                (ResultView::Probes, Icon::Probe, "点探针"),
                (ResultView::CutLine, Icon::Curve, "1D 剖线图"),
                (ResultView::DerivedValues, Icon::Sigma, "衍生值"),
            ];
            for (view, icon, label) in rows {
                let badge = match view {
                    ResultView::Probes => Some(format!("{}", self.project.results.probes.len())),
                    ResultView::CutLine => Some(format!("{} 点", self.project.results.cut_line.samples)),
                    ResultView::DerivedValues => Some(format!("{}", self.project.results.derived_values.len())),
                    _ => None,
                };
                let out = tree_row(
                    ui,
                    pal,
                    1,
                    icon,
                    pal.cat_purple,
                    label,
                    current_view == Some(view),
                    None,
                    badge.as_deref().map(|b| (b, pal.text_muted)),
                    None,
                );
                if out.clicked {
                    self.select_node(Selection::Results(view), RibbonTab::Results);
                }
            }
        }
    }

    /// Flat match list shown while the Model Builder "筛选文本" box is non-empty,
    /// mirroring COMSOL's Filter Text behaviour (only matching nodes remain).
    fn tree_filtered(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let needle = self.tree_filter.trim().to_lowercase();
        type Entry = (String, Icon, Color32, Selection, RibbonTab, Option<&'static str>, Option<String>);
        let (phys_label, phys_icon, phys_color) = match self.project.physics.kind {
            PhysicsKind::HeatTransfer => (
                "固体传热 (ht)".to_owned(),
                Icon::Heat,
                pal.cat_amber,
            ),
            PhysicsKind::Electrostatics => ("静电场 (es)".to_owned(), Icon::Bolt, pal.cat_blue),
            PhysicsKind::ElectricCurrents => ("静电流场 (ec)".to_owned(), Icon::Bolt, pal.cat_cyan),
            PhysicsKind::JouleHeating => ("焦耳热耦合 (jh)".to_owned(), Icon::Heat, pal.cat_orange),
            PhysicsKind::SolidMechanics => ("固体力学 (solid)".to_owned(), Icon::Cube, pal.cat_green),
            PhysicsKind::ThermalStress => ("热应力耦合 (ts)".to_owned(), Icon::Heat, pal.cat_orange),
            PhysicsKind::ElectroThermalStress => ("电热力耦合 (ets)".to_owned(), Icon::Bolt, pal.cat_purple),
            PhysicsKind::LaminarFlow => ("层流 (spf)".to_owned(), Icon::Cube, pal.cat_cyan),
            PhysicsKind::ConjugateHeatTransfer => ("共轭传热 (cht)".to_owned(), Icon::Heat, pal.cat_orange),
        };
        let mut entries: Vec<Entry> = vec![
            ("参数 1".into(), Icon::Sigma, pal.cat_blue, Selection::Parameters, RibbonTab::Definitions, Some("global"), None),
            ("函数".into(), Icon::Sigma, pal.cat_blue, Selection::Functions, RibbonTab::Definitions, Some("global"), None),
            ("变量 1".into(), Icon::Sigma, pal.cat_blue, Selection::Variables, RibbonTab::Definitions, Some("variables"), None),
            ("方程视图".into(), Icon::Info, pal.cat_gray, Selection::EquationView, RibbonTab::Definitions, Some("global"), None),
            ("坐标系".into(), Icon::Layout, pal.cat_blue, Selection::CoordSystems, RibbonTab::Definitions, Some("csys"), None),
            ("材料库".into(), Icon::Library, pal.cat_amber, Selection::MaterialLibrary, RibbonTab::Materials, Some("global"), None),
            ("组件 1 (comp1)".into(), Icon::Component, pal.cat_blue, Selection::Geometry, RibbonTab::Geometry, Some("component"), None),
            ("几何 1".into(), Icon::Cube, pal.cat_orange, Selection::Geometry, RibbonTab::Geometry, Some("geometry"), None),
            ("材料".into(), Icon::Material, pal.cat_amber, Selection::Materials, RibbonTab::Materials, Some("materials"), None),
            (phys_label, phys_icon, phys_color, Selection::Physics, RibbonTab::Physics, Some("physics"), None),
            ("边界条件".into(), Icon::Boundary, pal.cat_blue, Selection::Physics, RibbonTab::Physics, Some("physics"), None),
            ("网格 1".into(), Icon::Mesh, pal.cat_gray, Selection::Mesh, RibbonTab::Mesh, None, None),
            ("研究 1".into(), Icon::Study, pal.cat_cyan, Selection::Study, RibbonTab::Study, Some("study"), None),
            ("结果".into(), Icon::Results, pal.cat_purple, Selection::Results(ResultView::Surface), RibbonTab::Results, Some("results"), None),
            ("3D 表面云图".into(), Icon::Surface, pal.cat_purple, Selection::Results(ResultView::Surface), RibbonTab::Results, Some("results"), None),
            ("剖切面云图".into(), Icon::Slice, pal.cat_purple, Selection::Results(ResultView::Slice), RibbonTab::Results, Some("results"), None),
            ("点探针".into(), Icon::Probe, pal.cat_purple, Selection::Results(ResultView::Probes), RibbonTab::Results, Some("results"), None),
            ("1D 剖线图".into(), Icon::Curve, pal.cat_purple, Selection::Results(ResultView::CutLine), RibbonTab::Results, Some("results"), None),
            ("衍生值".into(), Icon::Sigma, pal.cat_purple, Selection::Results(ResultView::DerivedValues), RibbonTab::Results, Some("results"), None),
        ];
        for (i, g) in self.project.geometry.iter().enumerate() {
            let icon = match g.kind {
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
            entries.push((g.name.clone(), icon, pal.cat_orange, Selection::GeometryFeature(i), RibbonTab::Geometry, Some("geometry"), None));
        }
        if !self.project.geometry.is_empty() {
            let fin_label = format!("{} (fin)", self.project.geometry_finalization.label());
            entries.push((fin_label, Icon::Layout, pal.text_muted, Selection::Geometry, RibbonTab::Geometry, Some("geometry"), None));
        }
        for (idx, step) in self.project.study.steps.iter().enumerate() {
            let step_label = format!("研究步 {}: {} ({})", idx + 1, step.name, step.kind.label());
            entries.push((step_label, Icon::Study, pal.cat_cyan, Selection::Study, RibbonTab::Study, Some("study"), None));
        }
        for m in &self.project.materials {
            entries.push((m.name.clone(), Icon::Material, pal.cat_amber, Selection::Materials, RibbonTab::Materials, Some("materials"), None));
        }
        for f in &self.project.functions {
            entries.push((f.name.clone(), Icon::Sigma, pal.cat_blue, Selection::Functions, RibbonTab::Definitions, Some("functions"), None));
        }
        for v in &self.project.variables {
            entries.push((v.name.clone(), Icon::Sigma, pal.cat_blue, Selection::Variables, RibbonTab::Definitions, Some("variables"), None));
        }
        for c in &self.project.coord_systems {
            entries.push((c.name.clone(), Icon::Layout, pal.cat_blue, Selection::CoordSystems, RibbonTab::Definitions, Some("csys"), None));
        }
        if self.project.geometry_finalization == crate::model::GeometryFinalization::FormAssembly
            || !self.project.identity_pairs.is_empty()
        {
            entries.push(("一致对".into(), Icon::Layout, pal.cat_blue, Selection::IdentityPairs, RibbonTab::Definitions, Some("pairs"), None));
            for p in &self.project.identity_pairs {
                entries.push((p.name.clone(), Icon::Layout, pal.cat_blue, Selection::IdentityPairs, RibbonTab::Definitions, Some("pairs"), None));
            }
        }
        entries.push(("命名选择集".into(), Icon::Boundary, pal.accent, Selection::NamedSelections, RibbonTab::Definitions, Some("named_selections"), Some(format!("{}", self.project.named_selections.len()))));
        for (i, ns) in self.project.named_selections.iter().enumerate() {
            entries.push((ns.name.clone(), Icon::Boundary, pal.accent, Selection::NamedSelection(i), RibbonTab::Definitions, Some("named_selections"), Some(ns.id.clone())));
        }
        for (i, ds) in self.project.results.datasets.iter().enumerate() {
            entries.push((ds.name.clone(), Icon::Library, pal.cat_purple, Selection::Results(ResultView::Dataset(i)), RibbonTab::Results, Some("results_datasets"), Some(ds.id.clone())));
        }
        for (i, pg) in self.project.results.plot_groups.iter().enumerate() {
            entries.push((pg.name.clone(), Icon::Surface, pal.cat_purple, Selection::Results(ResultView::PlotGroup(i)), RibbonTab::Results, Some("results_plots"), Some(pg.dataset_id.clone())));
        }
        let matches: Vec<&Entry> = entries
            .iter()
            .filter(|e| e.0.to_lowercase().contains(&needle))
            .collect();
        ui.label(RichText::new(format!("匹配项 · {}", matches.len())).size(10.8).color(pal.text_faint));
        ui.add_space(2.0);
        if matches.is_empty() {
            tree_row(ui, pal, 0, Icon::Search, pal.text_faint, "无匹配项", false, None, None, None);
            return;
        }
        let mut chosen: Option<(Selection, RibbonTab, Option<&'static str>)> = None;
        for (label, icon, color, sel, ribbon, expand, badge) in matches {
            let selected = *sel == self.selection;
            let out = tree_row(ui, pal, 0, *icon, *color, label, selected, None, badge.as_deref().map(|b| (b, pal.text_muted)), None);
            if out.clicked {
                chosen = Some((*sel, *ribbon, *expand));
            }
        }
        if let Some((sel, ribbon, expand)) = chosen {
            if let Some(key) = expand {
                self.expanded.insert(key.to_owned());
            }
            self.select_node(sel, ribbon);
        }
    }

    pub(super) fn select_node(&mut self, sel: Selection, ribbon: RibbonTab) {
        self.selection = sel;
        self.active_ribbon = ribbon;
        match sel {
            Selection::GeometryFeature(i) => {
                self.selected_domain = Some(i);
            }
            Selection::Results(ResultView::Surface) => {
                let target = self
                    .project
                    .results
                    .plot_groups
                    .iter()
                    .find(|p| p.id == "pg1" && matches!(p.kind, PlotGroupKind::Surface3D { .. }))
                    .or_else(|| {
                        self.project
                            .results
                            .plot_groups
                            .iter()
                            .find(|p| matches!(p.kind, PlotGroupKind::Surface3D { .. }))
                    })
                    .map(|p| p.id.clone());
                if let Some(id) = target {
                    self.activate_plot_group(&id);
                } else {
                    self.project.results.active_plot_group = None;
                    self.invalidate_results();
                }
                self.project.results.mode = DisplayMode::SurfaceContour;
            }
            Selection::Results(ResultView::Slice) => {
                let target = self
                    .project
                    .results
                    .plot_groups
                    .iter()
                    .find(|p| p.id == "pg2" && matches!(p.kind, PlotGroupKind::Slice3D { .. }))
                    .or_else(|| {
                        self.project
                            .results
                            .plot_groups
                            .iter()
                            .find(|p| matches!(p.kind, PlotGroupKind::Slice3D { .. }))
                    })
                    .map(|p| p.id.clone());
                if let Some(id) = target {
                    self.activate_plot_group(&id);
                } else {
                    self.project.results.active_plot_group = None;
                    self.invalidate_results();
                }
                self.project.results.mode = DisplayMode::SliceContour;
                self.project.results.clip_enabled = true;
                self.project.results.clip_show_slice = true;
            }
            Selection::Results(ResultView::CutLine | ResultView::Probes | ResultView::DerivedValues) => {
                self.invalidate_results();
            }
            Selection::Results(ResultView::Dataset(_)) => {
                self.invalidate_results();
            }
            Selection::Results(ResultView::PlotGroup(i)) => {
                if let Some(pg) = self.project.results.plot_groups.get(i).cloned() {
                    self.activate_plot_group(&pg.id);
                }
            }
            _ => {}
        }
    }
}

fn toggle_set(set: &mut HashSet<String>, key: &str) {
    if set.contains(key) {
        set.remove(key);
    } else {
        set.insert(key.to_owned());
    }
}

// Keep imports used by helper code paths explicit.
#[allow(dead_code)]
fn _shape_icon(shape: &Shape) -> Icon {
    match shape {
        Shape::Box { .. } => Icon::Cube,
        Shape::Cylinder { .. } => Icon::Cylinder,
        Shape::Sphere { .. } => Icon::Sphere,
        Shape::Cone { .. } => Icon::Cylinder,
        Shape::Torus { .. } => Icon::Sphere,
        Shape::Extrude2D { .. } => Icon::Cube,
        Shape::Revolve2D { .. } => Icon::Cylinder,
        Shape::Fillet { .. } => Icon::Cube,
        Shape::Mirror { .. } => Icon::Layout,
        Shape::Imported { .. } => Icon::Import,
        Shape::Boolean { .. } => Icon::Layout,
    }
}
