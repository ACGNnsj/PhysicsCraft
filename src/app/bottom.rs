//! Bottom dock tabs: messages + residual convergence plot, and 1D cut-line /
//! parameter-sweep plots.

use super::widgets::{badge, paint_icon_tile, Icon};
use super::*;
use crate::expr;
use crate::fem::ConvergencePoint;
use crate::results::fmt_smart;
use eframe::egui::{Align, Align2, FontId, Layout, Pos2, RichText, Sense, Stroke, Vec2};
use egui_plot::{HLine, Line, LineStyle, Plot, Points};

fn fmt_log_tick(v: f64) -> String {
    if (v - v.round()).abs() < 0.04 {
        format!("1e{}", v.round() as i32)
    } else {
        format!("1e{v:.1}")
    }
}

fn log_points(conv: &[ConvergencePoint]) -> Vec<[f64; 2]> {
    conv.iter()
        .map(|p| [p.iter as f64, p.rel_residual.max(1e-300).log10()])
        .collect()
}

/// Pick a "nice" 1/2/5×10^n tick step for a linear axis.
fn nice_step(lo: f64, hi: f64, target_ticks: usize) -> f64 {
    let span = (hi - lo).abs();
    if !span.is_finite() || span <= 0.0 {
        return 1.0;
    }
    let raw = span / target_ticks.max(1) as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let nice = if norm < 1.5 {
        1.0
    } else if norm < 3.0 {
        2.0
    } else if norm < 7.0 {
        5.0
    } else {
        10.0
    };
    nice * mag
}

fn linear_marks(bounds: (f64, f64), target_ticks: usize) -> Vec<egui_plot::GridMark> {
    let (a, b) = bounds;
    let (lo, hi) = (a.min(b), a.max(b));
    if !lo.is_finite() || !hi.is_finite() || hi - lo < 1e-12 {
        return Vec::new();
    }
    let step = nice_step(lo, hi, target_ticks);
    let mut out = Vec::new();
    let mut v = (lo / step).ceil() * step;
    let mut guard = 0;
    while v <= hi + 1e-9 * step.abs().max(1.0) && guard < 200 {
        out.push(egui_plot::GridMark { value: v, step_size: step });
        v += step;
        guard += 1;
    }
    out
}

fn legend_swatch(ui: &mut egui::Ui, color: eframe::egui::Color32, dashed: bool) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(30.0, 14.0), Sense::hover());
    let y = rect.center().y;
    if dashed {
        let mut x = rect.left();
        while x < rect.right() {
            let x2 = (x + 6.0).min(rect.right());
            ui.painter().line_segment([Pos2::new(x, y), Pos2::new(x2, y)], Stroke::new(1.8, color));
            x += 10.0;
        }
    } else {
        ui.painter().line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(2.2, color));
    }
}

impl WorkbenchApp {
    pub(super) fn ui_messages(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal;
        let mut clear_logs = false;
        let tol = expr::eval(&self.project.study.tolerance, &self.params)
            .ok()
            .filter(|v| *v > 0.0)
            .unwrap_or(1e-8);

        // Which convergence series to show?
        let (conv, mode_note, status_text, status_color) = if self.solving {
            let note = if self.solve_is_external {
                "外部求解器 · 实时".to_owned()
            } else {
                format!("实时 · 工况 {}/{}", self.live_case.0 + 1, self.live_case.1.max(1))
            };
            let status = format!("迭代 {} · 相对残差 {:.3e}", self.live_iter, self.live_residual);
            (self.live_convergence.clone(), note, status, pal.warning)
        } else if let Some(sol) = &self.solution {
            let active = sol.cases.get(sol.active_case.min(sol.cases.len().saturating_sub(1)));
            let chosen = active
                .filter(|c| !c.convergence.is_empty())
                .or_else(|| sol.cases.iter().find(|c| !c.convergence.is_empty()));
            match chosen {
                Some(c) => {
                    let note = if sol.cases.len() > 1 {
                        format!("{} · {}", c.case_label, if c.stats.external { "外部" } else { "内置 CG" })
                    } else if c.stats.external {
                        "外部求解器".to_owned()
                    } else {
                        "内置 CG".to_owned()
                    };
                    let status = format!(
                        "{} · {} 次迭代 · 最终残差 {:.2e}",
                        if c.stats.external { "外部结果" } else if c.stats.converged { "已收敛" } else { "未完全收敛" },
                        c.stats.iterations,
                        c.stats.final_rel_residual,
                    );
                    let color = if c.stats.external { pal.accent } else if c.stats.converged { pal.success } else { pal.warning };
                    (c.convergence.clone(), note, status, color)
                }
                None => {
                    if sol.external && !self.live_convergence.is_empty() {
                        let status = format!("外部求解器 · {} 次迭代 · 最终残差 {:.2e}", self.live_iter, self.live_residual);
                        (self.live_convergence.clone(), "外部求解器".to_owned(), status, pal.accent)
                    } else {
                        (Vec::new(), "外部求解器".to_owned(), "外部求解器未提供迭代残差数据".to_owned(), pal.text_muted)
                    }
                }
            }
        } else {
            (Vec::new(), "尚未求解".to_owned(), "尚无收敛数据".to_owned(), pal.text_muted)
        };
        let conv_points = log_points(&conv);
        let tol_log = tol.log10();

        egui::Frame::new()
            .fill(pal.panel_bg)
            .inner_margin(egui::Margin::same(8))
            .show(ui, |ui| {
                // Top row
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(24.0, 24.0), Sense::hover());
                    paint_icon_tile(ui.painter(), r, &pal, Icon::Curve, pal.accent, true);
                    ui.add_space(2.0);
                    ui.label(RichText::new("消息与收敛").size(14.5).strong().color(pal.text));
                    badge(ui, &pal, &mode_note, pal.accent);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(RichText::new(&status_text).size(11.5).color(status_color));
                        let (dot, _) = ui.allocate_exact_size(Vec2::new(12.0, 16.0), Sense::hover());
                        ui.painter().circle_filled(dot.center(), 3.2, status_color);
                    });
                });
                ui.add_space(2.0);
                let avail = ui.available_size();
                let log_w = (avail.x * 0.38).clamp(250.0, 560.0);
                ui.horizontal(|ui| {
                    // ---------------- Log column ----------------
                    ui.allocate_ui_with_layout(Vec2::new(log_w, avail.y), Layout::top_down(Align::LEFT), |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("求解日志").size(12.5).strong().color(pal.text));
                            badge(ui, &pal, &format!("{} 条", self.logs.len()), pal.text_muted);
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.add(egui::Button::new(RichText::new("清空").size(11.5)).frame(false)).clicked() {
                                    clear_logs = true;
                                }
                            });
                        });
                        let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
                        ui.painter().rect_filled(sep, 0.0, pal.stroke);
                        ui.add_space(3.0);
                        egui::ScrollArea::vertical()
                            .id_salt("log_scroll")
                            .auto_shrink([false, false])
                            .max_height((avail.y - 34.0).max(60.0))
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;
                                for entry in &self.logs {
                                    let (color, sym) = match entry.level {
                                        LogLevel::Info => (pal.log_info, "·"),
                                        LogLevel::Success => (pal.log_success, "✓"),
                                        LogLevel::Warn => (pal.log_warn, "!"),
                                        LogLevel::Error => (pal.log_error, "×"),
                                    };
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing.x = 5.0;
                                        ui.label(RichText::new(&entry.time).font(FontId::monospace(10.8)).color(pal.text_faint));
                                        ui.label(RichText::new(sym).size(12.0).strong().color(color));
                                        ui.label(RichText::new(&entry.text).size(12.2).color(color));
                                    });
                                }
                            });
                    });

                    // Vertical separator
                    let (sep, _) = ui.allocate_exact_size(Vec2::new(1.0, avail.y.max(40.0)), Sense::hover());
                    ui.painter().rect_filled(sep, 0.0, pal.stroke);
                    ui.add_space(6.0);

                    // ---------------- Convergence column ----------------
                    ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), avail.y), Layout::top_down(Align::LEFT), |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("残差收敛").size(12.5).strong().color(pal.text));
                            ui.label(RichText::new("log10(相对残差) vs CG 迭代").size(11.0).color(pal.text_faint));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(RichText::new(format!("容差 {:.0e}", tol)).size(11.0).color(pal.text_muted));
                                legend_swatch(ui, pal.success, true);
                                ui.add_space(8.0);
                                ui.label(RichText::new("相对残差 ‖r‖/‖b‖").size(11.0).color(pal.text_muted));
                                legend_swatch(ui, pal.accent, false);
                            });
                        });
                        let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
                        ui.painter().rect_filled(sep, 0.0, pal.stroke);
                        ui.add_space(2.0);
                        let plot_h = (avail.y - 42.0).max(80.0);
                        if conv_points.is_empty() {
                            let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), plot_h), Sense::hover());
                            ui.painter().rect_filled(r, egui::CornerRadius::same(8), pal.panel_alt);
                            ui.painter().rect_stroke(r.shrink(0.5), egui::CornerRadius::same(8), Stroke::new(1.0, pal.stroke), egui::StrokeKind::Inside);
                            let tile = egui::Rect::from_center_size(Pos2::new(r.center().x, r.center().y - 24.0), Vec2::splat(28.0));
                            paint_icon_tile(ui.painter(), tile, &pal, Icon::Curve, pal.accent, true);
                            ui.painter().text(
                                Pos2::new(r.center().x, r.center().y + 12.0),
                                Align2::CENTER_CENTER,
                                "尚无收敛数据\n点击“计算”后，这里将实时绘制每次 CG 迭代的相对残差下降曲线",
                                FontId::proportional(12.8),
                                pal.text_muted,
                            );
                        } else {
                            let accent = pal.accent;
                            let success = pal.success;
                            let grid = pal.stroke;
                            let plot_pts = conv_points.clone();
                            let last_pt = conv_points.last().copied();
                            Plot::new("convergence_plot")
                                .height(plot_h)
                                .allow_drag(true)
                                .allow_zoom(true)
                                .allow_scroll(true)
                                .show_background(false)
                                .show_grid([true, true])
                                .grid_color(grid)
                                .y_grid_spacer(|input| {
                                    let (a, b) = input.bounds;
                                    let (lo, hi) = (a.min(b), a.max(b));
                                    let step = if hi - lo > 14.0 { 4.0 } else { 2.0 };
                                    let mut marks = Vec::new();
                                    let mut v = (lo / step).ceil() * step;
                                    while v <= hi + 1e-9 {
                                        marks.push(egui_plot::GridMark { value: v, step_size: step });
                                        v += step;
                                    }
                                    marks
                                })
                                .y_axis_formatter(|mark, _| fmt_log_tick(mark.value))
                                .y_axis_min_width(46.0)
                                .x_axis_label("CG 迭代")
                                .auto_bounds([true, true])
                                .include_y(0.0)
                                .include_y(tol_log - 0.8)
                                .show(ui, |plot_ui| {
                                    plot_ui.hline(
                                        HLine::new("收敛容差", tol_log)
                                            .color(success)
                                            .width(1.5)
                                            .style(LineStyle::Dashed { length: 6.0 }),
                                    );
                                    plot_ui.line(
                                        Line::new("相对残差", plot_pts)
                                            .color(accent)
                                            .width(2.3),
                                    );
                                    if let Some(pt) = last_pt {
                                        plot_ui.points(Points::new("当前迭代", vec![pt]).radius(3.8).color(accent));
                                    }
                                });
                        }
                    });
                });
            });
        if clear_logs {
            self.logs.clear();
        }
    }

    pub(super) fn ui_plots(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal;
        let cut = self.cut_line.clone();
        let (unit, field_name) = self
            .active_case()
            .map(|c| (c.result.unit.clone(), c.result.field_name.clone()))
            .unwrap_or_else(|| (self.project.physics.kind.unit().to_owned(), self.project.physics.kind.field_name().to_owned()));
        let field_symbol = self
            .active_case()
            .map(|c| c.result.field.clone())
            .unwrap_or_else(|| self.project.physics.kind.field_symbol().to_owned());
        let is_transient = self.solution.as_ref().map(|s| s.is_transient).unwrap_or(false);
        let derived_defs = self.project.results.derived_values.clone();
        if let Some(id) = self.plot_series_id.as_deref() {
            if !derived_defs.iter().any(|d| d.id == id) {
                self.plot_series_id = None;
            }
        }
        let selected_idx = self
            .plot_series_id
            .as_deref()
            .and_then(|id| derived_defs.iter().position(|d| d.id == id));
        let (series_pts, series_name, series_unit) = if let Some(dv_idx) = selected_idx {
            let rows = self.ensure_derived_eval_cache();
            let mut pts = Vec::new();
            let mut y_unit = unit.clone();
            let mut y_name = derived_defs
                .get(dv_idx)
                .map(|d| d.name.clone())
                .unwrap_or_else(|| "衍生值".to_owned());
            for (ci, row) in rows.iter().enumerate() {
                if let Some(ev) = row.evals.get(dv_idx) {
                    y_unit = ev.unit.clone();
                    y_name = ev.name.clone();
                    if let Some(yv) = ev.value {
                        let xv = row.param_value.unwrap_or(ci as f64);
                        pts.push([xv, yv]);
                    }
                }
            }
            (pts, y_name, y_unit)
        } else {
            let pts: Vec<[f64; 2]> = self.sweep_plot.iter().map(|(a, b)| [*a, *b]).collect();
            (pts, format!("{} 最大值", field_symbol), unit.clone())
        };

        let sweep_param = self
            .solution
            .as_ref()
            .and_then(|s| s.sweep_parameter.clone())
            .unwrap_or_else(|| self.project.study.sweep_parameter.clone());
        let x_axis_label = if is_transient {
            "时间 t [s]".to_owned()
        } else {
            format!("参数 {}", sweep_param)
        };
        let plot_title = if is_transient { "瞬态曲线" } else { "参数扫描" };
        let sweep_label = if self.solution.as_ref().map(|s| s.cases.len() > 1).unwrap_or(false) {
            if is_transient {
                format!("{} 随时间变化", series_name)
            } else {
                format!("{} 随 {} 变化", series_name, sweep_param)
            }
        } else if is_transient {
            "瞬态曲线".to_owned()
        } else {
            "参数扫描曲线".to_owned()
        };
        let sweep_note = if series_pts.len() > 1 {
            format!(
                "{} 个{} · 纵轴为 {} [{}]",
                series_pts.len(),
                if is_transient { "时间步" } else { "工况" },
                series_name,
                series_unit
            )
        } else {
            "将研究类型设为“参数扫描”或“瞬态”并完成计算后，这里显示主场最大值或任意衍生值的演化曲线。".to_owned()
        };

        egui::Frame::new()
            .fill(pal.panel_bg)
            .inner_margin(egui::Margin::same(8))
            .show(ui, |ui| {
                let avail_h = ui.available_height();
                let plot_h = (avail_h - 50.0).max(80.0);
                ui.columns(2, |cols| {
                    // Cut line
                    let ui = &mut cols[0];
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("1D 剖线图").size(12.5).strong().color(pal.text));
                        badge(ui, &pal, &format!("{} {} [{}]", field_name, field_symbol, unit), pal.accent);
                    });
                    ui.add_space(2.0);
                    if cut.points.is_empty() {
                        let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), plot_h), Sense::hover());
                        ui.painter().rect_filled(r, egui::CornerRadius::same(6), pal.panel_alt);
                        let msg = cut.message.clone().unwrap_or_else(|| "暂无剖线数据".to_owned());
                        ui.painter().text(r.center(), Align2::CENTER_CENTER, format!("{msg}\n请先完成计算，并在“结果 → 1D 剖线图”中设置起点与终点"), FontId::proportional(12.5), pal.text_muted);
                    } else {
                        let pts = cut.points.clone();
                        let accent = pal.accent;
                        let grid = pal.stroke;
                        Plot::new("cutline_plot")
                            .height(plot_h)
                            .allow_drag(true)
                            .allow_zoom(true)
                            .allow_scroll(true)
                            .show_background(false)
                            .show_grid([true, true])
                            .grid_color(grid)
                            .x_grid_spacer(|input| linear_marks(input.bounds, 6))
                            .y_grid_spacer(|input| linear_marks(input.bounds, 4))
                            .y_axis_min_width(46.0)
                            .x_axis_label("弧长 s [m]")
                            .y_axis_label(format!("{} [{}]", field_symbol, unit))
                            .show(ui, |plot_ui| {
                                plot_ui.line(Line::new(format!("剖线 {}", field_symbol), pts).color(accent).width(2.2));
                            });
                        let summary = if let (Some(mn), Some(mx)) = (cut.min, cut.max) {
                            format!("长度 {} m · 采样 {} 点 · 范围 {} … {} {}", fmt_smart(cut.length), cut.points.len(), fmt_smart(mn), fmt_smart(mx), unit)
                        } else {
                            format!("长度 {} m · 采样 {} 点", fmt_smart(cut.length), cut.points.len())
                        };
                        ui.label(RichText::new(summary).size(11.0).color(pal.text_muted));
                    }

                    // Sweep / Transient plot
                    let ui = &mut cols[1];
                    let mut next_series = self.plot_series_id.clone();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(plot_title).size(12.5).strong().color(pal.text));
                        badge(ui, &pal, &sweep_label, if series_pts.len() > 1 { pal.success } else { pal.text_muted });
                        if !derived_defs.is_empty() {
                            let cur_label = match next_series.as_deref() {
                                None => "主场最大值".to_owned(),
                                Some(id) => derived_defs
                                    .iter()
                                    .find(|d| d.id == id)
                                    .map(|d| d.name.clone())
                                    .unwrap_or_else(|| "衍生值".to_owned()),
                            };
                            egui::ComboBox::from_id_salt("bottom_plot_series_combo")
                                .selected_text(cur_label)
                                .width(120.0)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut next_series, None, "主场最大值");
                                    for dv in &derived_defs {
                                        ui.selectable_value(&mut next_series, Some(dv.id.clone()), &dv.name);
                                    }
                                });
                        }
                    });
                    self.plot_series_id = next_series;
                    ui.add_space(2.0);
                    if series_pts.len() < 2 {
                        let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), plot_h), Sense::hover());
                        ui.painter().rect_filled(r, egui::CornerRadius::same(6), pal.panel_alt);
                        ui.painter().text(r.center(), Align2::CENTER_CENTER, &sweep_note, FontId::proportional(12.5), pal.text_muted);
                    } else {
                        let accent = pal.accent;
                        let highlight = pal.highlight;
                        let grid = pal.stroke;
                        Plot::new("sweep_plot")
                            .height(plot_h)
                            .allow_drag(true)
                            .allow_zoom(true)
                            .allow_scroll(true)
                            .show_background(false)
                            .show_grid([true, true])
                            .grid_color(grid)
                            .x_grid_spacer(|input| linear_marks(input.bounds, 6))
                            .y_grid_spacer(|input| linear_marks(input.bounds, 4))
                            .y_axis_min_width(46.0)
                            .x_axis_label(x_axis_label)
                            .y_axis_label(format!("{} [{}]", series_name, series_unit))
                            .show(ui, |plot_ui| {
                                plot_ui.line(Line::new(series_name.clone(), series_pts.clone()).color(accent).width(2.2));
                                plot_ui.points(Points::new(if is_transient { "时间步" } else { "工况点" }, series_pts).radius(3.4).color(highlight));
                            });
                        ui.label(RichText::new(&sweep_note).size(11.0).color(pal.text_muted));
                    }
                });
            });
    }
}
