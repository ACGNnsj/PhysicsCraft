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
                        let mut extra_h = 0.0f32;
                        if self.solving {
                            extra_h = 26.0;
                            ui.add_space(3.0);
                            let elapsed = self
                                .solve_started_at
                                .map(|t| t.elapsed().as_secs_f32())
                                .unwrap_or(0.0);
                            let frac = if self.live_case.1 > 1 {
                                (self.live_case.0 as f32 + 0.5) / self.live_case.1 as f32
                            } else if self.live_max_iter > 0 {
                                (self.live_iter as f32 / self.live_max_iter as f32).clamp(0.05, 0.98)
                            } else {
                                0.5
                            };
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .desired_width((ui.available_width() - 180.0).max(80.0))
                                        .text(format!(
                                            "工况 {}/{} · 迭代 {} · {:.1}s",
                                            self.live_case.0 + 1,
                                            self.live_case.1.max(1),
                                            self.live_iter,
                                            elapsed
                                        )),
                                );
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new("取消求解").size(11.5).color(egui::Color32::WHITE))
                                            .fill(pal.error),
                                    )
                                    .clicked()
                                {
                                    self.action_cancel_solve();
                                }
                            });
                        }
                        ui.add_space(2.0);
                        let plot_h = (avail.y - 42.0 - extra_h).max(80.0);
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

    fn resolve_sweep_series(
        &mut self,
        unit: &str,
        field_symbol: &str,
    ) -> (Vec<[f64; 2]>, String, String) {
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
        let Some(dv_idx) = selected_idx else {
            let pts: Vec<[f64; 2]> = self.sweep_plot.iter().map(|(a, b)| [*a, *b]).collect();
            return (pts, format!("{field_symbol} 最大值"), unit.to_owned());
        };
        let rows = self.ensure_derived_eval_cache();
        let mut pts = Vec::new();
        let mut y_unit = unit.to_owned();
        let mut y_name = derived_defs
            .get(dv_idx)
            .map(|d| d.name.clone())
            .unwrap_or_else(|| "衍生值".to_owned());
        let is_multi_param = rows.iter().any(|r| r.param_values.len() > 1);
        for (ci, row) in rows.iter().enumerate() {
            if let Some(ev) = row.evals.get(dv_idx) {
                y_unit = ev.unit.clone();
                y_name = ev.name.clone();
                if let Some(yv) = ev.value {
                    let x = if is_multi_param {
                        (ci + 1) as f64
                    } else {
                        row.param_value.unwrap_or(ci as f64)
                    };
                    pts.push([x, yv]);
                }
            }
        }
        (pts, y_name, y_unit)
    }

    fn styled_1d_plot(
        id: &'static str,
        plot_h: f32,
        grid: egui::Color32,
        x_label: String,
        y_label: String,
    ) -> Plot<'static> {
        Plot::new(id)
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
            .x_axis_label(x_label)
            .y_axis_label(y_label)
    }

    #[allow(clippy::too_many_arguments)]
    fn ui_cutline_column(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        cut: &crate::results::CutLineResult,
        field_name: &str,
        field_symbol: &str,
        unit: &str,
        plot_h: f32,
    ) {
        let multi_cases = self.solution.as_ref().map(|s| s.cases.len() > 1).unwrap_or(false);
        let active_cut_def = self.active_cut_line_def.clone().unwrap_or_else(|| self.project.results.cut_line.clone());

        let qty = self.project.results.plot_quantity;
        let mut overlay_series: Vec<(String, Vec<[f64; 2]>)> = Vec::new();
        if self.cutline_overlay_multi && multi_cases && self.sample_eval_error.is_none() {
            if let Some(sol) = &self.solution {
                let step = (sol.cases.len() / 6).max(1);
                for (ci, case) in sol.cases.iter().enumerate() {
                    if ci % step == 0 || ci + 1 == sol.cases.len() || ci == sol.active_case {
                        let case_params = case.apply_params_for_project(
                            &self.project,
                            &self.params,
                            sol.sweep_parameter.as_deref(),
                        );
                        let c = if qty == crate::model::PlotQuantity::CustomExpression {
                            match crate::results::compute_cut_line_expression(
                                &active_cut_def,
                                case,
                                &self.project,
                                &case_params,
                                self.project.results.custom_expr.trim(),
                            ) {
                                Ok(res) => res,
                                Err(_) => continue,
                            }
                        } else if qty != crate::model::PlotQuantity::Primary {
                            if let Ok((vals, ..)) = crate::results::compute_plot_nodal_values(
                                case,
                                &self.project,
                                &case_params,
                                qty,
                            ) {
                                if vals.len() == case.mesh.nodes.len() {
                                    crate::results::compute_cut_line(
                                        &active_cut_def,
                                        &case_params,
                                        Some(case.mesh.as_ref()),
                                        Some(&vals),
                                    )
                                } else {
                                    continue;
                                }
                            } else {
                                continue;
                            }
                        } else {
                            crate::results::compute_cut_line(
                                &active_cut_def,
                                &case_params,
                                Some(case.mesh.as_ref()),
                                Some(&case.result.values),
                            )
                        };
                        if !c.points.is_empty() {
                            overlay_series.push((case.case_label.clone(), c.points));
                        }
                    }
                }
            }
        }
        if overlay_series.is_empty() && !cut.points.is_empty() {
            overlay_series.push((format!("剖线 {field_symbol}"), cut.points.clone()));
        }

        let y_axis_label = if unit.is_empty() {
            field_symbol.to_owned()
        } else {
            format!("{field_symbol} [{unit}]")
        };
        let badge_text = if field_name == field_symbol {
            y_axis_label.clone()
        } else if unit.is_empty() {
            format!("{field_name} {field_symbol}")
        } else {
            format!("{field_name} {field_symbol} [{unit}]")
        };

        let mut export_svg_clicked = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new("1D 剖线图").size(12.5).strong().color(pal.text));
            badge(ui, pal, &badge_text, pal.accent);
            if multi_cases {
                ui.checkbox(&mut self.cutline_overlay_multi, "多工况叠加");
            }
            if !overlay_series.is_empty() && ui.small_button("导出 SVG").clicked() {
                export_svg_clicked = true;
            }
        });
        ui.add_space(2.0);
        if overlay_series.is_empty() {
            let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), plot_h), Sense::hover());
            ui.painter().rect_filled(r, egui::CornerRadius::same(6), pal.panel_alt);
            let msg = cut.message.clone().unwrap_or_else(|| "暂无剖线数据".to_owned());
            ui.painter().text(
                r.center(),
                Align2::CENTER_CENTER,
                format!("{msg}\n请先完成计算，并在“结果 → 1D 剖线图”中设置起点与终点"),
                FontId::proportional(12.5),
                pal.text_muted,
            );
            return;
        }
        if export_svg_clicked {
            self.action_export_cutline_svg(&overlay_series, "弧长 s [m]", &y_axis_label);
        }
        let peak_pt = cut
            .points
            .iter()
            .copied()
            .max_by(|a, b| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal));
        let palette_colors = [
            pal.accent,
            pal.highlight,
            pal.success,
            pal.warning,
            egui::Color32::from_rgb(124, 58, 237),
            egui::Color32::from_rgb(8, 145, 178),
        ];
        Self::styled_1d_plot(
            "cutline_plot",
            plot_h,
            pal.stroke,
            "弧长 s [m]".to_owned(),
            y_axis_label,
        )
        .show(ui, |plot_ui| {
            for (si, (name, pts)) in overlay_series.iter().enumerate() {
                let color = palette_colors[si % palette_colors.len()];
                plot_ui.line(Line::new(name.clone(), pts.clone()).color(color).width(2.2));
            }
            if let Some(pk) = peak_pt {
                plot_ui.points(Points::new("峰值", vec![pk]).radius(4.0).color(pal.error));
            }
        });
        let summary = if let (Some(mn), Some(mx)) = (cut.min, cut.max) {
            format!("长度 {} m · 采样 {} 点 · 范围 {} … {} {}", fmt_smart(cut.length), cut.points.len(), fmt_smart(mn), fmt_smart(mx), unit)
        } else {
            format!("长度 {} m · 采样 {} 点", fmt_smart(cut.length), cut.points.len())
        };
        ui.label(RichText::new(summary).size(11.0).color(pal.text_muted));
    }

    fn ui_series_selector(
        ui: &mut egui::Ui,
        derived_defs: &[crate::model::DerivedValueDef],
        selected_id: &mut Option<String>,
    ) {
        if derived_defs.is_empty() {
            return;
        }
        let cur_label = selected_id
            .as_deref()
            .and_then(|id| derived_defs.iter().find(|d| d.id == id))
            .map(|d| d.name.as_str())
            .unwrap_or("主场最大值");
        egui::ComboBox::from_id_salt("bottom_plot_series_combo")
            .selected_text(cur_label)
            .width(120.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(selected_id, None, "主场最大值");
                for dv in derived_defs {
                    ui.selectable_value(selected_id, Some(dv.id.clone()), &dv.name);
                }
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn ui_sweep_column(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        is_transient: bool,
        series_pts: Vec<[f64; 2]>,
        series_name: &str,
        series_unit: &str,
        plot_h: f32,
    ) {
        let derived_defs = self.project.results.derived_values.clone();
        let sweep_param = self
            .solution
            .as_ref()
            .and_then(|s| s.sweep_parameter.clone())
            .unwrap_or_else(|| crate::model::sweep_summary_label(&self.project.study));
        let has_multi = self.solution.as_ref().map(|s| s.cases.len() > 1).unwrap_or(false);
        let is_freq = self.solution.as_ref()
            .and_then(|s| s.cases.first())
            .is_some_and(|c| c.result.frequency_hz.is_some());
        let plot_title = if is_transient {
            "瞬态曲线"
        } else if is_freq {
            "频域响应 (FRF)"
        } else {
            "参数扫描"
        };
        let sweep_label = match (has_multi, is_transient) {
            (true, true) => format!("{series_name} 随时间变化"),
            (true, false) => format!("{series_name} 随 {sweep_param} 变化"),
            (false, true) => "瞬态曲线".to_owned(),
            (false, false) => "参数扫描曲线".to_owned(),
        };
        let sweep_note = if series_pts.len() > 1 {
            format!(
                "{} 个{} · 纵轴为 {series_name} [{series_unit}]",
                series_pts.len(),
                if is_transient { "时间点" } else { "工况" },
            )
        } else {
            "将研究类型设为“参数扫描”或“瞬态”并完成计算后，这里显示主场最大值或任意衍生值的演化曲线。".to_owned()
        };

        let badge_color = if series_pts.len() > 1 { pal.success } else { pal.text_muted };
        ui.horizontal(|ui| {
            ui.label(RichText::new(plot_title).size(12.5).strong().color(pal.text));
            badge(ui, pal, &sweep_label, badge_color);
            Self::ui_series_selector(ui, &derived_defs, &mut self.plot_series_id);
            if is_freq {
                ui.checkbox(&mut self.frf_db_scale, "dB 幅频");
                let phase_ok = self.plot_series_id.is_none();
                if !phase_ok {
                    self.frf_show_phase = false;
                }
                ui.add_enabled(phase_ok, egui::Checkbox::new(&mut self.frf_show_phase, "相频 (°)"))
                    .on_disabled_hover_text("仅主场复位移响应支持相频曲线，请将纵轴切换回默认主场");
            }
        });
        ui.add_space(2.0);
        if series_pts.len() < 2 {
            let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), plot_h), Sense::hover());
            ui.painter().rect_filled(r, egui::CornerRadius::same(6), pal.panel_alt);
            ui.painter().text(r.center(), Align2::CENTER_CENTER, &sweep_note, FontId::proportional(12.5), pal.text_muted);
            return;
        }
        let (plot_pts, y_label, line_name) = if is_freq && self.frf_show_phase && self.plot_series_id.is_none() {
            if let Some(sol) = self.solution.as_ref() {
                if self.frf_phase_cache_gen != Some(sol.generation) {
                    self.frf_phase_cache = compute_frf_phase_points(&sol.cases);
                    self.frf_phase_cache_gen = Some(sol.generation);
                }
            }
            (self.frf_phase_cache.clone(), "峰值位移相位角 [°]".to_owned(), "峰值位移相位角".to_owned())
        } else if is_freq && self.frf_db_scale {
            let db_pts: Vec<[f64; 2]> = series_pts
                .iter()
                .map(|p| [p[0], 20.0 * p[1].abs().max(1e-30).log10()])
                .collect();
            (db_pts, format!("{series_name} [dB]"), format!("{series_name} (dB)"))
        } else {
            (series_pts, format!("{series_name} [{series_unit}]"), series_name.to_owned())
        };
        let is_multi_param = self
            .solution
            .as_ref()
            .is_some_and(|s| s.cases.iter().any(|c| c.param_values.len() > 1));
        let x_axis_label = if is_transient {
            "时间 t [s]".to_owned()
        } else if is_freq {
            "频率 f [Hz]".to_owned()
        } else if is_multi_param {
            format!("算例序号 ({sweep_param})")
        } else {
            format!("参数 {sweep_param}")
        };
        let accent = pal.accent;
        let highlight = pal.highlight;
        Self::styled_1d_plot(
            "sweep_plot",
            plot_h,
            pal.stroke,
            x_axis_label,
            y_label,
        )
        .show(ui, |plot_ui| {
            plot_ui.line(Line::new(line_name, plot_pts.clone()).color(accent).width(2.2));
            plot_ui.points(Points::new(if is_transient { "时间点" } else if is_freq { "频点" } else { "工况点" }, plot_pts).radius(3.4).color(highlight));
        });
        let eff_note = if is_freq && self.frf_show_phase { format!("{} 个频点 · 纵轴为 峰值位移相位角 [°]", self.frf_phase_cache.len()) } else { sweep_note };
        ui.label(RichText::new(&eff_note).size(11.0).color(pal.text_muted));
    }

    pub(super) fn ui_plots(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal;
        let cut = self.cut_line.clone();
        let (base_unit, base_name) = self
            .active_case()
            .map(|c| (c.result.unit.clone(), c.result.field_name.clone()))
            .unwrap_or_else(|| (self.project.physics.kind.unit().to_owned(), self.project.physics.kind.field_name().to_owned()));
        let base_symbol = self
            .active_case()
            .map(|c| c.result.field.clone())
            .unwrap_or_else(|| self.project.physics.kind.field_symbol().to_owned());
        let (cut_name, cut_symbol, cut_unit) = if self.project.results.plot_quantity != crate::model::PlotQuantity::Primary
            && !self.cut_line_label.is_empty()
        {
            (self.cut_line_label.clone(), self.cut_line_label.clone(), self.cut_line_unit.clone())
        } else {
            (base_name, base_symbol.clone(), base_unit.clone())
        };
        let is_transient = self.solution.as_ref().is_some_and(|s| s.is_transient);
        let (series_pts, series_name, series_unit) = self.resolve_sweep_series(&base_unit, &base_symbol);

        egui::Frame::new()
            .fill(pal.panel_bg)
            .inner_margin(egui::Margin::same(8))
            .show(ui, |ui| {
                let plot_h = (ui.available_height() - 50.0).max(80.0);
                ui.columns(2, |cols| {
                    self.ui_cutline_column(&mut cols[0], &pal, &cut, &cut_name, &cut_symbol, &cut_unit, plot_h);
                    self.ui_sweep_column(&mut cols[1], &pal, is_transient, series_pts, &series_name, &series_unit, plot_h);
                });
            });
    }
}

/// Compute FRF phase angle (°) at the single global peak-amplitude node and
/// dominant displacement component across the entire frequency sweep.
fn compute_frf_phase_points(cases: &[std::sync::Arc<crate::fem::CaseSolution>]) -> Vec<[f64; 2]> {
    let mut best_mag2 = -1.0f64;
    let mut ref_node = 0usize;
    let mut ref_comp = 0usize;
    for c in cases {
        if let (Some(re), Some(im)) = (
            c.result.displacement.as_deref(),
            c.result.displacement_imag.as_deref(),
        ) {
            for (ni, (r, q)) in re.iter().zip(im.iter()).enumerate() {
                for comp in 0..3 {
                    let m2 = r[comp] * r[comp] + q[comp] * q[comp];
                    if m2 > best_mag2 {
                        best_mag2 = m2;
                        ref_node = ni;
                        ref_comp = comp;
                    }
                }
            }
        }
    }
    if best_mag2 < 0.0 {
        return Vec::new();
    }
    cases
        .iter()
        .filter_map(|c| {
            let f = c.result.frequency_hz?;
            let re = c.result.displacement.as_deref()?.get(ref_node)?[ref_comp];
            let im = c.result.displacement_imag.as_deref()?.get(ref_node)?[ref_comp];
            Some([f, im.atan2(re).to_degrees()])
        })
        .collect()
}
