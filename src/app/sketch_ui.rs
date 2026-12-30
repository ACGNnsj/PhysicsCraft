//! Interactive 2D Work Plane sketch canvas & preset generator for `Extrude2D`
//! and `Revolve2D` geometry features.

use crate::geometry::{
    ear_clip_2d, fillet_polygon_2d_with_options, parse_polygon_2d_with_tokens,
};
use crate::model::WorkPlane;
use crate::theme::Palette;
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct DragViewTransform {
    cu: f64,
    cv: f64,
    scale: f64,
    step: f64,
}

fn format_coord(v: f64) -> String {
    let clean = if v.abs() < 1e-12 { 0.0 } else { v };
    let s = format!("{clean:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn format_tokens_string(tokens: &[(String, String)], reversed: bool) -> String {
    let iter: Box<dyn Iterator<Item = &(String, String)>> = if reversed {
        Box::new(tokens.iter().rev())
    } else {
        Box::new(tokens.iter())
    };
    iter.map(|(u, v)| format!("{u},{v}"))
        .collect::<Vec<_>>()
        .join("; ")
}

fn polygon_area_2d(verts: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    for i in 0..verts.len() {
        let p = verts[i];
        let q = verts[(i + 1) % verts.len()];
        a += p[0] * q[1] - q[0] * p[1];
    }
    0.5 * a.abs()
}

fn preset_circle(cx: f64, cy: f64, r: f64, segs: usize) -> String {
    (0..segs)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64) / (segs as f64);
            format!("{},{}", format_coord(cx + r * a.cos()), format_coord(cy + r * a.sin()))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Render the Work Plane selector, quick sketch presets, interactive 2D sketch
/// canvas (drag vertices, right-click delete, double-click append), and raw
/// parametric vertex editor. Returns `true` when the sketch or plane changed.
pub(super) fn ui_workplane_sketch_editor(
    ui: &mut egui::Ui,
    pal: &Palette,
    id_salt: &str,
    plane: &mut WorkPlane,
    polygon: &mut String,
    fillet_radius_val: f64,
    params: &HashMap<String, f64>,
    is_revolve: bool,
) -> bool {
    let mut changed = false;

    // 1. Work Plane selector
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(Vec2::new(82.0, 22.0), Sense::hover());
        ui.painter().text(
            Pos2::new(r.left(), r.center().y),
            egui::Align2::LEFT_CENTER,
            "工作平面",
            egui::FontId::proportional(12.5),
            pal.text_muted,
        );
        egui::ComboBox::from_id_salt(format!("{id_salt}_workplane"))
            .selected_text(plane.label())
            .width(166.0)
            .show_ui(ui, |ui| {
                for wp in [WorkPlane::XY, WorkPlane::XZ, WorkPlane::YZ] {
                    if ui.selectable_value(plane, wp, wp.label()).changed() {
                        changed = true;
                    }
                }
            });
    });

    // 2. Quick 2D sketch presets
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("草图预设:").size(11.5).color(pal.text_muted));
        if is_revolve {
            if ui.small_button("空心圆筒").clicked() {
                *polygon = "0.02,0; 0.04,0; 0.04,0.06; 0.02,0.06".to_owned();
                changed = true;
            }
            if ui.small_button("法兰盘").clicked() {
                *polygon = "0.015,0; 0.05,0; 0.05,0.012; 0.028,0.012; 0.028,0.05; 0.015,0.05".to_owned();
                changed = true;
            }
            if ui.small_button("实心轴肩").clicked() {
                *polygon = "0,0; 0.035,0; 0.035,0.02; 0.02,0.02; 0.02,0.06; 0,0.06".to_owned();
                changed = true;
            }
        } else {
            if ui.small_button("矩形").clicked() {
                *polygon = "-0.03,-0.02; 0.03,-0.02; 0.03,0.02; -0.03,0.02".to_owned();
                changed = true;
            }
            if ui.small_button("圆形").clicked() {
                *polygon = preset_circle(0.0, 0.0, 0.03, 24);
                changed = true;
            }
            if ui.small_button("L 形").clicked() {
                *polygon = "0,0; 0.06,0; 0.06,0.02; 0.02,0.02; 0.02,0.06; 0,0.06".to_owned();
                changed = true;
            }
            if ui.small_button("T 形").clicked() {
                *polygon = "-0.01,0; 0.01,0; 0.01,0.04; 0.03,0.04; 0.03,0.06; -0.03,0.06; -0.03,0.04; -0.01,0.04".to_owned();
                changed = true;
            }
        }
    });

    // 3. Interactive 2D sketch canvas
    let parsed = parse_polygon_2d_with_tokens(polygon, params, "2D草图");
    let canvas_w = ui.available_width().clamp(180.0, 420.0);
    let canvas_h = 175.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(canvas_w, canvas_h), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, 6.0, pal.panel_alt);
    painter.rect_stroke(rect, 6.0, Stroke::new(1.0, pal.stroke), egui::StrokeKind::Inside);

    let drag_id = ui.make_persistent_id(format!("{id_salt}_drag_vert"));
    let xform_id = ui.make_persistent_id(format!("{id_salt}_drag_xform"));

    let (u_lbl, v_lbl) = plane.axis_labels();
    match parsed {
        Ok(mut poly) => {
            let filleted = if fillet_radius_val > 1e-12 {
                fillet_polygon_2d_with_options(&poly.verts, fillet_radius_val, 8, is_revolve)
            } else {
                poly.verts.clone()
            };

            let mut active_drag: Option<usize> = ui.data(|d| d.get_temp::<usize>(drag_id));
            if active_drag.is_some_and(|vi| vi >= poly.verts.len()) {
                active_drag = None;
                ui.data_mut(|d| {
                    d.remove::<usize>(drag_id);
                    d.remove::<DragViewTransform>(xform_id);
                });
            }
            let frozen_xform: Option<DragViewTransform> = ui.data(|d| d.get_temp(xform_id));

            let inner = rect.shrink(14.0);
            let live_xform = {
                let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
                for &[u, v] in &poly.verts {
                    min_u = min_u.min(u);
                    max_u = max_u.max(u);
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
                if is_revolve {
                    min_u = min_u.min(0.0);
                }
                let span = (max_u - min_u).max(max_v - min_v).max(1e-4);
                let pad = span * 0.22;
                let half_world = 0.5 * span + pad;
                DragViewTransform {
                    cu: 0.5 * (min_u + max_u),
                    cv: 0.5 * (min_v + max_v),
                    scale: (inner.width().min(inner.height()) as f64) / (2.0 * half_world),
                    step: (span / 40.0).max(span * 1e-6),
                }
            };
            // Keep the viewport transform and snap interval frozen while actively dragging
            // so moving an extreme vertex past the old bbox does not runaway-rescale.
            let xform = if active_drag.is_some() {
                frozen_xform.unwrap_or(live_xform)
            } else {
                live_xform
            };

            let to_screen = |u: f64, v: f64| -> Pos2 {
                Pos2::new(
                    inner.center().x + ((u - xform.cu) * xform.scale) as f32,
                    inner.center().y - ((v - xform.cv) * xform.scale) as f32,
                )
            };
            let to_world = |p: Pos2| -> [f64; 2] {
                let u = xform.cu + ((p.x - inner.center().x) as f64) / xform.scale;
                let v = xform.cv - ((p.y - inner.center().y) as f64) / xform.scale;
                let su = (u / xform.step).round() * xform.step;
                let sv = (v / xform.step).round() * xform.step;
                [if is_revolve { su.max(0.0) } else { su }, sv]
            };

            // Draw axes
            let origin = to_screen(0.0, 0.0);
            let axis_col = Color32::from_rgba_unmultiplied(
                pal.text_faint.r(),
                pal.text_faint.g(),
                pal.text_faint.b(),
                120,
            );
            if origin.y >= rect.top() && origin.y <= rect.bottom() {
                painter.line_segment(
                    [Pos2::new(rect.left() + 4.0, origin.y), Pos2::new(rect.right() - 4.0, origin.y)],
                    Stroke::new(1.0, axis_col),
                );
            }
            if origin.x >= rect.left() && origin.x <= rect.right() {
                let rev_col = if is_revolve { pal.accent } else { axis_col };
                painter.line_segment(
                    [Pos2::new(origin.x, rect.top() + 4.0), Pos2::new(origin.x, rect.bottom() - 4.0)],
                    Stroke::new(if is_revolve { 1.4 } else { 1.0 }, rev_col),
                );
            }

            // Axis labels
            painter.text(
                Pos2::new(rect.right() - 8.0, rect.bottom() - 8.0),
                egui::Align2::RIGHT_BOTTOM,
                format!("{u_lbl} →"),
                egui::FontId::proportional(10.5),
                pal.text_faint,
            );
            painter.text(
                Pos2::new(rect.left() + 8.0, rect.top() + 6.0),
                egui::Align2::LEFT_TOP,
                if is_revolve {
                    format!("↑ {v_lbl} (旋转轴)")
                } else {
                    format!("↑ {v_lbl}")
                },
                egui::FontId::proportional(10.5),
                pal.text_faint,
            );

            // Raw control polygon (subtle guide when filleted)
            if fillet_radius_val > 1e-12 {
                let raw_pts: Vec<Pos2> = poly.verts.iter().map(|&[u, v]| to_screen(u, v)).collect();
                painter.add(egui::Shape::closed_line(
                    raw_pts,
                    Stroke::new(1.0, axis_col),
                ));
            }

            // Filleted / final contour outline
            let final_pts: Vec<Pos2> = filleted.iter().map(|&[u, v]| to_screen(u, v)).collect();
            let fill_col = Color32::from_rgba_unmultiplied(
                pal.accent.r(),
                pal.accent.g(),
                pal.accent.b(),
                42,
            );
            // Translucent fill for both convex and concave polygons via ear clipping
            for tri in ear_clip_2d(&filleted) {
                painter.add(egui::Shape::convex_polygon(
                    vec![final_pts[tri[0]], final_pts[tri[1]], final_pts[tri[2]]],
                    fill_col,
                    Stroke::NONE,
                ));
            }
            painter.add(egui::Shape::closed_line(
                final_pts,
                Stroke::new(2.0, pal.accent),
            ));

            // Interactive vertex handles (drag to move, right-click to remove)
            if resp.drag_started() {
                if let Some(pointer) = resp.interact_pointer_pos() {
                    let mut best = None;
                    let mut best_d = 12.0f32;
                    for (i, &[u, v]) in poly.verts.iter().enumerate() {
                        let d = to_screen(u, v).distance(pointer);
                        if d < best_d {
                            best_d = d;
                            best = Some(i);
                        }
                    }
                    active_drag = best;
                    ui.data_mut(|d| {
                        if let Some(vi) = active_drag {
                            d.insert_temp(drag_id, vi);
                            d.insert_temp(xform_id, live_xform);
                        } else {
                            d.remove::<usize>(drag_id);
                            d.remove::<DragViewTransform>(xform_id);
                        }
                    });
                }
            }
            if resp.dragged() {
                if let (Some(vi), Some(pointer)) = (active_drag, resp.interact_pointer_pos()) {
                    let n = poly.verts.len();
                    if vi < poly.tokens.len() && n >= 3 {
                        let [nu, nv] = to_world(pointer);
                        let prev = poly.verts[(vi + n - 1) % n];
                        let next = poly.verts[(vi + 1) % n];
                        let min_sep = (xform.step * 0.25).max(1e-8);
                        let too_close = (nu - prev[0]).hypot(nv - prev[1]) <= min_sep
                            || (nu - next[0]).hypot(nv - next[1]) <= min_sep;
                        if !too_close {
                            poly.verts[vi] = [nu, nv];
                            poly.tokens[vi] = (format_coord(nu), format_coord(nv));
                            *polygon = format_tokens_string(&poly.tokens, poly.reversed);
                            changed = true;
                        }
                    }
                }
            }
            if resp.drag_stopped() {
                active_drag = None;
                ui.data_mut(|d| {
                    d.remove::<usize>(drag_id);
                    d.remove::<DragViewTransform>(xform_id);
                });
            }

            // Right-click a vertex to delete (keep >= 3), preserving untouched expressions
            if resp.secondary_clicked() && poly.tokens.len() > 3 {
                if let Some(pointer) = resp.interact_pointer_pos() {
                    if let Some((vi, _)) = poly
                        .verts
                        .iter()
                        .enumerate()
                        .find(|(_, &[u, v])| to_screen(u, v).distance(pointer) < 11.0)
                    {
                        poly.verts.remove(vi);
                        poly.tokens.remove(vi);
                        *polygon = format_tokens_string(&poly.tokens, poly.reversed);
                        changed = true;
                    }
                }
            }

            // Double-click empty canvas to append vertex, preserving existing expressions
            if resp.double_clicked() {
                if let Some(pointer) = resp.interact_pointer_pos() {
                    let [nu, nv] = to_world(pointer);
                    poly.verts.push([nu, nv]);
                    poly.tokens.push((format_coord(nu), format_coord(nv)));
                    *polygon = format_tokens_string(&poly.tokens, poly.reversed);
                    changed = true;
                }
            }

            // Draw vertex handles (only if <= 32 vertices so circles stay clean)
            if poly.verts.len() <= 32 {
                for (i, &[u, v]) in poly.verts.iter().enumerate() {
                    let sp = to_screen(u, v);
                    let is_dragged = active_drag == Some(i);
                    let r = if is_dragged { 5.0 } else { 3.8 };
                    painter.circle_filled(sp, r, if is_dragged { pal.warning } else { pal.accent });
                    painter.circle_stroke(sp, r, Stroke::new(1.0, pal.panel_bg));
                }
            }

            let area_cm2 = polygon_area_2d(&filleted) * 1.0e4;
            ui.label(
                RichText::new(format!(
                    "顶点 {} 个 · 截面积 {:.2} cm² · 拖拽顶点改形状，双击加点，右键删点",
                    poly.verts.len(),
                    area_cm2
                ))
                .size(10.8)
                .color(pal.text_faint),
            );
        }
        Err(err) => {
            // Clear drag state if an edit produced an invalid/self-intersecting polygon
            ui.data_mut(|d| {
                d.remove::<usize>(drag_id);
                d.remove::<DragViewTransform>(xform_id);
            });
            let msg_rect = Rect::from_center_size(rect.center(), Vec2::new(rect.width() - 16.0, 48.0));
            painter.text(
                msg_rect.center(),
                egui::Align2::CENTER_CENTER,
                format!("草图预览不可用：{err}"),
                egui::FontId::proportional(11.5),
                pal.warning,
            );
        }
    }

    // 4. Parametric vertex text editor
    ui.label(
        RichText::new(format!(
            "2D 草图顶点（{u_lbl},{v_lbl}; 分号分隔，支持参数表达式）："
        ))
        .size(11.5)
        .color(pal.text_muted),
    );
    let edit_resp = ui.add(
        egui::TextEdit::multiline(polygon)
            .desired_rows(3)
            .desired_width(f32::INFINITY)
            .font(egui::TextStyle::Monospace),
    );
    changed |= edit_resp.changed();

    changed
}
