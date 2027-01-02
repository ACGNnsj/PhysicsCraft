//! Results, datasets, plot groups, probes, cut lines, and derived-values settings panels.

//! Settings panel (centre-left dock): context-sensitive forms for every node
//! in the Model Builder tree, with live expression validation.

use super::widgets::{badge, card, colormap_preview, expr_edit, pill_button, section_title};
use super::*;
use crate::model::{
    ArbitraryPlaneDef, ClipAxis, ColormapKind, CutLineDef, CutPlaneMode, DatasetDef, DatasetKind,
    DerivedValueKind, DisplayMode, PlotGroupDef, PlotGroupKind, PlotQuantity, ProbeDef,
};
use crate::results::{
    evaluate_dataset, evaluate_derived_values_sweep, export_cutline_csv,
    export_derived_values_csv, export_resolved_dataset_csv, fmt_smart, slice_plane_coord, ResolvedClipPlane,
    ResolvedDataset,
};
use crate::theme::Palette;

/// Evaluate an expression that may use x/y/z (when `sample` is Some) plus parameters.
use super::settings::{dataset_source_combo, expr_field, hint_card};

impl WorkbenchApp {
    pub(super) fn settings_results(&mut self, ui: &mut egui::Ui, pal: &Palette, view: ResultView) {
        let mut switch_view: Option<ResultView> = None;
        ui.horizontal_wrapped(|ui| {
            for (v, label) in [
                (ResultView::Surface, "表面云图"),
                (ResultView::Slice, "剖切面"),
                (ResultView::Probes, "点探针"),
                (ResultView::CutLine, "剖线图"),
                (ResultView::DerivedValues, "衍生值"),
            ] {
                if pill_button(ui, pal, label, view == v, true).clicked() {
                    switch_view = Some(v);
                }
            }
        });
        if let Some(v) = switch_view {
            self.select_node(Selection::Results(v), RibbonTab::Results);
            return;
        }
        if self.active_case().is_none() {
            hint_card(ui, pal, "尚无计算结果：请先点击“计算”运行内置有限元求解器，或在“研究”中配置外部求解器。");
        }
        // Sweep case selector
        let mut new_case: Option<usize> = None;
        if let Some(sol) = &self.solution {
            if sol.cases.len() > 1 {
                let labels: Vec<String> = sol.cases.iter().map(|c| c.case_label.clone()).collect();
                let cur = sol.active_case.min(labels.len() - 1);
                let is_trans = sol.is_transient;
                let exporting = self.frame_export.is_some();
                ui.add_enabled_ui(!exporting, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(if is_trans { "时间步" } else { "工况" }).size(12.5).color(pal.text_muted));
                    egui::ComboBox::from_id_salt("result_case_combo")
                        .selected_text(labels.get(cur).cloned().unwrap_or_default())
                        .width(145.0)
                        .show_ui(ui, |ui| {
                            for (i, label) in labels.iter().enumerate() {
                                if ui.selectable_label(i == cur, label).clicked() {
                                    new_case = Some(i);
                                }
                            }
                        });
                    let play_label = if self.transient_playing { "⏸ 暂停" } else { "▶ 播放" };
                    if ui.button(play_label).clicked() {
                        self.transient_playing = !self.transient_playing;
                        self.transient_last_tick = Instant::now();
                    }
                });
                });
            }
        }
        if let Some(i) = new_case {
            if let Some(sol) = &mut self.solution {
                sol.active_case = i;
            }
            self.project.results.set_legacy_case(i);
            self.clear_click_eval_history();
            self.invalidate_results();
        }

        match view {
            ResultView::Surface => {
                self.results_display_section(ui, pal);
                self.results_clip_section(ui, pal);
                self.results_probes_section(ui, pal);
                self.results_cut_section(ui, pal);
                self.results_export_section(ui, pal);
            }
            ResultView::Slice => {
                self.results_clip_section(ui, pal);
                self.results_display_section(ui, pal);
                self.results_probes_section(ui, pal);
                self.results_cut_section(ui, pal);
                self.results_export_section(ui, pal);
            }
            ResultView::Probes => {
                self.results_probes_section(ui, pal);
                self.results_display_section(ui, pal);
                self.results_clip_section(ui, pal);
                self.results_cut_section(ui, pal);
                self.results_export_section(ui, pal);
            }
            ResultView::CutLine => {
                self.results_cut_section(ui, pal);
                self.results_display_section(ui, pal);
                self.results_clip_section(ui, pal);
                self.results_probes_section(ui, pal);
                self.results_export_section(ui, pal);
            }
            ResultView::DerivedValues => {
                self.results_derived_values_section(ui, pal);
            }
            ResultView::Dataset(idx) => {
                self.results_dataset_section(ui, pal, idx);
            }
            ResultView::PlotGroup(idx) => {
                self.results_plot_group_section(ui, pal, idx);
            }
        }
    }

    pub(super) fn results_dataset_section(&mut self, ui: &mut egui::Ui, pal: &Palette, idx: usize) {
        ui.add_space(4.0);
        section_title(ui, pal, "数据集管理 (Datasets)");
        let mut add_kind: Option<(&'static str, &'static str, DatasetKind)> = None;
        ui.horizontal_wrapped(|ui| {
            if ui.button("+ 截平面").clicked() {
                add_kind = Some((
                    "cpl",
                    "三维截平面",
                    DatasetKind::CutPlane {
                        source: "dset1".into(),
                        axis: ClipAxis::Z,
                        offset: 0.0,
                        mode: CutPlaneMode::Orthogonal,
                        arbitrary: ArbitraryPlaneDef::default(),
                    },
                ));
            }
            if ui.button("+ 截线").clicked() {
                add_kind = Some((
                    "cln",
                    "三维截线",
                    DatasetKind::CutLine3D {
                        source: "dset1".into(),
                        cut_line: CutLineDef {
                            start: ["0".into(), "W/2".into(), "H/2".into()],
                            end: ["L".into(), "W/2".into(), "H/2".into()],
                            samples: 60,
                        },
                    },
                ));
            }
            if ui.button("+ 截点").clicked() {
                add_kind = Some((
                    "cpt",
                    "三维截点",
                    DatasetKind::CutPoint3D {
                        source: "dset1".into(),
                        probes: self.project.results.probes.clone(),
                    },
                ));
            }
            if ui.button("+ 解").clicked() {
                add_kind = Some((
                    "dset",
                    "求解数据集",
                    DatasetKind::Solution { case_index: 0 },
                ));
            }
        });
        if let Some((prefix, base_name, kind)) = add_kind {
            let id = self.project.results.next_dataset_id(prefix);
            let n = self.project.results.datasets.len() + 1;
            self.project.results.datasets.push(DatasetDef {
                id,
                name: format!("{base_name} {n}"),
                kind,
            });
            let new_idx = self.project.results.datasets.len() - 1;
            self.select_node(Selection::Results(ResultView::Dataset(new_idx)), RibbonTab::Results);
            return;
        }

        let Some(ds_snapshot) = self.project.results.datasets.get(idx).cloned() else {
            hint_card(ui, pal, "选中的数据集不存在。");
            return;
        };
        let ds_choices: Vec<(String, String)> = self
            .project
            .results
            .datasets
            .iter()
            .filter(|d| d.id != ds_snapshot.id)
            .map(|d| (d.id.clone(), format!("{} ({})", d.name, d.id)))
            .collect();
        let case_count = self.solution.as_ref().map(|s| s.cases.len()).unwrap_or(1).max(1);

        let can_delete = self.project.results.datasets.len() > 1;
        let ds_snapshot = self.project.results.datasets.clone();
        let mut changed = false;
        let mut delete_clicked = false;
        card(ui, pal, |ui| {
            let ds = &mut self.project.results.datasets[idx];
            ui.horizontal(|ui| {
                ui.label(RichText::new("名称").size(12.0).color(pal.text_muted));
                changed |= ui.text_edit_singleline(&mut ds.name).changed();
                badge(ui, pal, &ds.id, pal.accent);
            });
            ui.add_space(4.0);
            match &mut ds.kind {
                DatasetKind::Solution { case_index } => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("工况索引").size(12.0).color(pal.text_muted));
                        let max_idx = case_count.saturating_sub(1);
                        changed |= ui
                            .add(
                                egui::DragValue::new(case_index)
                                    .range(0..=max_idx)
                                    .clamp_existing_to_range(false),
                            )
                            .changed();
                    });
                }
                DatasetKind::CutPlane { source, axis, offset, mode, arbitrary } => {
                    changed |= dataset_source_combo(ui, pal, ("ds_src", idx), source, &ds_choices);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("切面模式").size(12.0).color(pal.text_muted));
                        for (m, lbl) in [
                            (CutPlaneMode::Orthogonal, "正交轴"),
                            (CutPlaneMode::Arbitrary, "任意法向"),
                        ] {
                            if pill_button(ui, pal, lbl, *mode == m, true).clicked() {
                                *mode = m;
                                changed = true;
                            }
                        }
                    });
                    match *mode {
                        CutPlaneMode::Orthogonal => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("剖切轴").size(12.0).color(pal.text_muted));
                                for a in [ClipAxis::X, ClipAxis::Y, ClipAxis::Z] {
                                    if pill_button(ui, pal, a.label(), *axis == a, true).clicked() {
                                        *axis = a;
                                        changed = true;
                                    }
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("偏移").size(12.0).color(pal.text_muted));
                                changed |= ui.add(egui::Slider::new(offset, -1.0..=1.0)).changed();
                            });
                        }
                        CutPlaneMode::Arbitrary => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("基准点").size(12.0).color(pal.text_muted));
                                for (k, v) in ["x", "y", "z"].iter().zip(arbitrary.point.iter_mut()) {
                                    changed |= expr_edit(ui, pal, ("ds_cpl_p", idx, *k), v, 56.0).changed();
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("法向量").size(12.0).color(pal.text_muted));
                                for (k, v) in ["nx", "ny", "nz"].iter().zip(arbitrary.normal.iter_mut()) {
                                    changed |= expr_edit(ui, pal, ("ds_cpl_n", idx, *k), v, 56.0).changed();
                                }
                            });
                            let bound_res = {
                                let case_idx = crate::results::resolve_dataset_case_index(&ds_snapshot, source);
                                let mut p = self.params.clone();
                                let mut oob_err = None;
                                if let (Some(sol), Some(ci)) = (&self.solution, case_idx) {
                                    if let Some(target) = sol.cases.get(ci) {
                                        if let (Some(sw), Some(pval)) = (
                                            sol.sweep_parameter.as_deref(),
                                            target.param_value,
                                        ) {
                                            if !sw.is_empty() {
                                                p.insert(sw.to_owned(), pval);
                                            }
                                        }
                                    } else {
                                        oob_err = Some(format!(
                                            "绑定的工况 #{ci} 不存在（当前共 {} 个工况）",
                                            sol.cases.len()
                                        ));
                                    }
                                }
                                match oob_err {
                                    Some(e) => Err(e),
                                    None => ResolvedClipPlane::from_arbitrary(arbitrary, &p),
                                }
                            };
                            match bound_res {
                                Ok(pl) => {
                                    ui.label(
                                        RichText::new(format!(
                                            "单位法向: ({:.3}, {:.3}, {:.3})",
                                            pl.normal.x, pl.normal.y, pl.normal.z
                                        ))
                                        .size(11.0)
                                        .color(pal.text_muted),
                                    );
                                }
                                Err(err) => {
                                    ui.label(RichText::new(err).size(11.5).color(pal.error));
                                }
                            }
                        }
                    }
                }
                DatasetKind::CutLine3D { source, cut_line } => {
                    changed |= dataset_source_combo(ui, pal, ("ds_src", idx), source, &ds_choices);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("起点").size(12.0).color(pal.text_muted));
                        for (k, v) in ["x", "y", "z"].iter().zip(cut_line.start.iter_mut()) {
                            changed |= expr_edit(ui, pal, ("ds_cl_s", idx, *k), v, 56.0).changed();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("终点").size(12.0).color(pal.text_muted));
                        for (k, v) in ["x", "y", "z"].iter().zip(cut_line.end.iter_mut()) {
                            changed |= expr_edit(ui, pal, ("ds_cl_e", idx, *k), v, 56.0).changed();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("采样点").size(12.0).color(pal.text_muted));
                        changed |= ui
                            .add(egui::DragValue::new(&mut cut_line.samples).range(2..=500))
                            .changed();
                    });
                }
                DatasetKind::CutPoint3D { source, probes } => {
                    changed |= dataset_source_combo(ui, pal, ("ds_src", idx), source, &ds_choices);
                    ui.label(
                        RichText::new(format!("包含 {} 个采样点", probes.len()))
                            .size(12.0)
                            .color(pal.text_muted),
                    );
                    if ui.button("从全局点探针同步").clicked() {
                        *probes = self.project.results.probes.clone();
                        changed = true;
                    }
                }
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(can_delete, egui::Button::new("删除数据集")).clicked() {
                    delete_clicked = true;
                }
            });
        });

        if delete_clicked {
            let ds_id = self.project.results.datasets[idx].id.clone();
            let deps = self.project.results.dataset_dependents(&ds_id);
            if !deps.is_empty() {
                self.push_log(
                    LogLevel::Warn,
                    format!("数据集 {ds_id} 正被以下项引用，无法删除：{}", deps.join("、")),
                );
            } else {
                self.project.results.datasets.remove(idx);
                let next = idx.saturating_sub(1);
                self.select_node(Selection::Results(ResultView::Dataset(next)), RibbonTab::Results);
                return;
            }
        }
        if changed {
            self.invalidate_results();
        }

        // Cached per-(scene_rev, ds_id) evaluation and CSV export
        let ds_id = self.project.results.datasets[idx].id.clone();
        let cache_hit = self
            .dataset_eval_cache
            .as_ref()
            .map(|(rev, id, _)| *rev == self.scene_rev && id == &ds_id)
            .unwrap_or(false);
        if !cache_hit {
            let res = {
                let src = self.dataset_source();
                evaluate_dataset(&ds_id, &self.project.results.datasets, &src, &self.params)
                    .map(Arc::new)
            };
            self.dataset_eval_cache = Some((self.scene_rev, ds_id.clone(), res));
        }
        let eval_res = self
            .dataset_eval_cache
            .as_ref()
            .map(|(_, _, r)| r.clone())
            .unwrap_or_else(|| Err("求值缓存未就绪".to_owned()));
        ui.add_space(4.0);
        match eval_res {
            Ok(resolved) => {
                let summary = match resolved.as_ref() {
                    ResolvedDataset::Volume { mesh, result, .. } => format!(
                        "体数据已就绪：{} 节点 / {} 四面体，范围 {} ~ {} {}",
                        mesh.nodes.len(),
                        mesh.tets.len(),
                        fmt_smart(result.min),
                        fmt_smart(result.max),
                        result.unit
                    ),
                    ResolvedDataset::Slice { tris, mode, axis, offset, plane, .. } => match mode {
                        CutPlaneMode::Orthogonal => format!(
                            "截平面已就绪：{} 轴（{:+.0}%），{} 个剖面三角形",
                            axis.label(),
                            offset * 100.0,
                            tris.len()
                        ),
                        CutPlaneMode::Arbitrary => format!(
                            "任意斜切面已就绪：法向 ({:.2}, {:.2}, {:.2})，{} 个剖面三角形",
                            plane.normal.x,
                            plane.normal.y,
                            plane.normal.z,
                            tris.len()
                        ),
                    },
                    ResolvedDataset::CutLine { cut, .. } => {
                        if let Some(msg) = &cut.message {
                            format!("截线求值异常：{msg}")
                        } else if cut.points.is_empty() {
                            "截线暂无有效采样点（请先求解或检查坐标范围）".to_owned()
                        } else {
                            format!(
                                "截线已就绪：{} 个采样点，长度 {} m",
                                cut.points.len(),
                                fmt_smart(cut.length)
                            )
                        }
                    }
                    ResolvedDataset::Probes { evals, .. } => {
                        let valid = evals.iter().filter(|e| e.value.is_some()).count();
                        if evals.is_empty() {
                            "截点为空：请添加探针点".to_owned()
                        } else if valid == 0 {
                            format!("截点暂无有效求值（0 / {}，请先求解或检查坐标）", evals.len())
                        } else if valid < evals.len() {
                            format!("截点部分求值成功：{valid} / {} 个探针点有效", evals.len())
                        } else {
                            format!("截点已就绪：共 {valid} 个探针点全部有效")
                        }
                    }
                };
                hint_card(ui, pal, &summary);
                if ui.button("导出此数据集 CSV…").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("CSV (*.csv)", &["csv"])
                        .set_file_name(format!("{ds_id}.csv"))
                        .save_file()
                    {
                        match export_resolved_dataset_csv(&path, resolved.as_ref()) {
                            Ok(()) => self.push_log(
                                LogLevel::Success,
                                format!("已导出数据集 {ds_id} 到 {}", path.display()),
                            ),
                            Err(e) => self.push_log(LogLevel::Error, e),
                        }
                    }
                }
            }
            Err(e) => {
                hint_card(ui, pal, &format!("数据集暂不可用：{e}"));
            }
        }
    }

    pub(super) fn results_plot_group_section(&mut self, ui: &mut egui::Ui, pal: &Palette, idx: usize) {
        ui.add_space(4.0);
        section_title(ui, pal, "绘图组管理 (Plot Groups)");
        let mut add_pg: Option<(&'static str, String, PlotGroupKind)> = None;
        let default_ds = self
            .project
            .results
            .datasets
            .first()
            .map(|d| d.id.clone())
            .unwrap_or_else(|| "dset1".into());
        ui.horizontal_wrapped(|ui| {
            if ui.button("+ 3D 表面").clicked() {
                add_pg = Some((
                    "3D 表面云图",
                    default_ds.clone(),
                    PlotGroupKind::Surface3D {
                        colormap: self.project.results.colormap,
                        colorbar: true,
                    },
                ));
            }
            if ui.button("+ 3D 剖切面").clicked() {
                let cpl_ds = self
                    .project
                    .results
                    .datasets
                    .iter()
                    .find(|d| matches!(d.kind, DatasetKind::CutPlane { .. }))
                    .map(|d| d.id.clone())
                    .unwrap_or_else(|| default_ds.clone());
                add_pg = Some((
                    "剖切面云图",
                    cpl_ds,
                    PlotGroupKind::Slice3D {
                        colormap: self.project.results.colormap,
                        colorbar: true,
                    },
                ));
            }
            if ui.button("+ 1D 剖线").clicked() {
                let cln_ds = self
                    .project
                    .results
                    .datasets
                    .iter()
                    .find(|d| matches!(d.kind, DatasetKind::CutLine3D { .. }))
                    .map(|d| d.id.clone())
                    .unwrap_or_else(|| default_ds.clone());
                add_pg = Some(("1D 剖线图", cln_ds, PlotGroupKind::LineGraph1D));
            }
            if ui.button("+ 点求值").clicked() {
                let cpt_ds = self
                    .project
                    .results
                    .datasets
                    .iter()
                    .find(|d| matches!(d.kind, DatasetKind::CutPoint3D { .. }))
                    .map(|d| d.id.clone())
                    .unwrap_or_else(|| default_ds.clone());
                add_pg = Some(("点探针求值", cpt_ds, PlotGroupKind::PointEval));
            }
        });
        if let Some((base_name, dataset_id, kind)) = add_pg {
            let id = self.project.results.next_plot_group_id();
            let n = self.project.results.plot_groups.len() + 1;
            self.project.results.plot_groups.push(PlotGroupDef {
                id,
                name: format!("{base_name} {n}"),
                dataset_id,
                kind,
            });
            let new_idx = self.project.results.plot_groups.len() - 1;
            self.select_node(Selection::Results(ResultView::PlotGroup(new_idx)), RibbonTab::Results);
            return;
        }

        if idx >= self.project.results.plot_groups.len() {
            hint_card(ui, pal, "选中的绘图组不存在。");
            return;
        }
        let pg_kind = self.project.results.plot_groups[idx].kind.clone();
        let ds_choices: Vec<(String, String)> = self
            .project
            .results
            .datasets
            .iter()
            .filter(|d| pg_kind.accepts_dataset(&d.kind))
            .map(|d| (d.id.clone(), format!("{} ({})", d.name, d.id)))
            .collect();

        let can_delete = self.project.results.plot_groups.len() > 1;
        let mut changed = false;
        let mut delete_clicked = false;
        card(ui, pal, |ui| {
            let pg = &mut self.project.results.plot_groups[idx];
            ui.horizontal(|ui| {
                ui.label(RichText::new("名称").size(12.0).color(pal.text_muted));
                changed |= ui.text_edit_singleline(&mut pg.name).changed();
                badge(ui, pal, &pg.id, pal.accent);
            });
            ui.add_space(4.0);
            changed |= dataset_source_combo(ui, pal, ("pg_ds", idx), &mut pg.dataset_id, &ds_choices);
            match &mut pg.kind {
                PlotGroupKind::Surface3D { colormap, colorbar }
                | PlotGroupKind::Slice3D { colormap, colorbar } => {
                    ui.add_space(4.0);
                    ui.label(RichText::new("色带").size(12.0).color(pal.text_muted));
                    for cm in ColormapKind::ALL {
                        ui.horizontal(|ui| {
                            if pill_button(ui, pal, cm.label(), *colormap == cm, true).clicked() {
                                *colormap = cm;
                                changed = true;
                            }
                            colormap_preview(ui, cm, 120.0, 14.0);
                        });
                    }
                    changed |= ui.checkbox(colorbar, "显示 Colorbar 图例").changed();
                }
                PlotGroupKind::LineGraph1D => {
                    hint_card(ui, pal, "此绘图组绑定 1D 截线数据集，曲线将在底部“绘图”标签页实时显示。");
                }
                PlotGroupKind::PointEval => {
                    hint_card(ui, pal, "此绘图组绑定三维截点数据集，探针结果可在“点探针”视图查看或导出。");
                }
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(can_delete, egui::Button::new("删除绘图组")).clicked() {
                    delete_clicked = true;
                }
            });
        });

        if delete_clicked {
            self.project.results.plot_groups.remove(idx);
            let next = idx.saturating_sub(1);
            self.select_node(Selection::Results(ResultView::PlotGroup(next)), RibbonTab::Results);
            return;
        }
        if changed {
            let pg_id = self.project.results.plot_groups[idx].id.clone();
            self.activate_plot_group(&pg_id);
        }
        let pg_is_sample = matches!(
            self.project.results.plot_groups.get(idx).map(|p| &p.kind),
            Some(PlotGroupKind::LineGraph1D | PlotGroupKind::PointEval)
        );
        let active_err = if pg_is_sample {
            self.sample_eval_error.as_deref().or(self.plot_eval_error.as_deref()).map(str::to_owned)
        } else {
            self.plot_eval_error.as_deref().or(self.sample_eval_error.as_deref()).map(str::to_owned)
        };
        if let Some(err) = active_err {
            ui.add_space(4.0);
            hint_card(ui, pal, &format!("绘图组求值失败：{err}"));
        }
    }

    pub(super) fn results_display_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "绘图与色带");
        let mut new_mode: Option<DisplayMode> = None;
        ui.horizontal_wrapped(|ui| {
            for (m, label) in [
                (DisplayMode::SurfaceContour, "表面云图"),
                (DisplayMode::SliceContour, "剖切面云图"),
                (DisplayMode::Geometry, "几何视图"),
            ] {
                if pill_button(ui, pal, label, self.project.results.mode == m, true).clicked() {
                    new_mode = Some(m);
                }
            }
        });
        if let Some(m) = new_mode {
            if m != self.project.results.mode {
                match m {
                    DisplayMode::SliceContour => {
                        self.select_node(Selection::Results(ResultView::Slice), RibbonTab::Results);
                    }
                    DisplayMode::SurfaceContour => {
                        self.select_node(Selection::Results(ResultView::Surface), RibbonTab::Results);
                    }
                    DisplayMode::Geometry => {
                        self.project.results.mode = DisplayMode::Geometry;
                        self.invalidate_results();
                    }
                }
                if m != DisplayMode::Geometry && self.solution.is_none() {
                    self.push_log(LogLevel::Warn, "尚无计算结果，视口仍显示几何。请先点击“计算”。");
                }
            }
        }
        if let Some(c) = self.active_case().cloned() {
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(c.result.label_with_unit()).size(13.0).strong().color(pal.text));
                    if c.stats.external {
                        badge(ui, pal, "外部求解", pal.highlight);
                    }
                    if self.solution.as_ref().map(|s| s.cases.len() > 1).unwrap_or(false) {
                        badge(ui, pal, &c.case_label, pal.accent);
                    }
                });
                ui.add_space(2.0);
                egui::Grid::new("result_stats_grid").num_columns(2).spacing(Vec2::new(10.0, 3.0)).show(ui, |ui| {
                    let rows = [
                        ("最小值".to_owned(), format!("{} {}", fmt_smart(c.result.min), c.result.unit)),
                        ("最大值".to_owned(), format!("{} {}", fmt_smart(c.result.max), c.result.unit)),
                        ("平均值".to_owned(), format!("{} {}", fmt_smart(c.result.avg), c.result.unit)),
                        ("CG 迭代".to_owned(), format!("{}", c.stats.iterations)),
                        ("相对残差".to_owned(), format!("{:.2e}", c.stats.final_rel_residual)),
                    ];
                    for (k, v) in rows {
                        ui.label(RichText::new(k).size(12.0).color(pal.text_muted));
                        ui.label(RichText::new(v).size(12.0).color(pal.text));
                        ui.end_row();
                    }
                });
            });
        }
        ui.add_space(4.0);
        card(ui, pal, |ui| {
            ui.label(RichText::new("绘图物理量与 3D 矢量").size(12.5).strong().color(pal.text));
            let physics = self
                .active_case()
                .map(|c| c.physics)
                .unwrap_or(self.project.physics.kind);
            let has_secondary = self
                .active_case()
                .and_then(|c| c.result.secondary_values.as_ref())
                .is_some();
            let has_disp = self
                .active_case()
                .and_then(|c| c.result.displacement.as_ref())
                .is_some();
            let mut qty_changed = false;
            if !PlotQuantity::available_for(physics).contains(&self.project.results.plot_quantity)
                || (self.project.results.plot_quantity == PlotQuantity::ElectricPotential && !has_secondary)
            {
                self.project.results.plot_quantity = PlotQuantity::Primary;
                qty_changed = true;
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("标量场").size(12.0).color(pal.text_muted));
                egui::ComboBox::from_id_salt("plot_quantity_combo")
                    .selected_text(self.project.results.plot_quantity.label(physics))
                    .width(165.0)
                    .show_ui(ui, |ui| {
                        let has_temp = self
                            .active_case()
                            .is_some_and(|c| c.result.temperature.is_some());
                        let has_vel = self
                            .active_case()
                            .is_some_and(|c| c.result.velocity.is_some());
                        let has_pres = self
                            .active_case()
                            .is_some_and(|c| c.result.pressure.is_some());
                        for &q in PlotQuantity::available_for(physics) {
                            let enabled = (q != PlotQuantity::ElectricPotential || has_secondary)
                                && (q != PlotQuantity::Temperature || has_temp)
                                && (q != PlotQuantity::VelocityMag || has_vel)
                                && (q != PlotQuantity::Pressure || has_pres);
                            ui.add_enabled_ui(enabled, |ui| {
                                if ui.selectable_value(&mut self.project.results.plot_quantity, q, q.label(physics)).changed() {
                                    qty_changed = true;
                                }
                            });
                        }
                    });
            });
            if self.project.results.plot_quantity == PlotQuantity::CustomExpression {
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("表达式").size(12.0).color(pal.text_muted));
                    let resp = expr_edit(
                        ui,
                        pal,
                        "custom_plot_expr",
                        &mut self.project.results.custom_expr,
                        185.0,
                    );
                    if resp.changed() {
                        qty_changed = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("单位").size(12.0).color(pal.text_muted));
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.project.results.custom_expr_unit)
                            .id_salt("custom_plot_unit")
                            .desired_width(90.0)
                            .hint_text("可选，如 °C"),
                    );
                    if resp.changed() {
                        qty_changed = true;
                    }
                });
                ui.label(
                    RichText::new("支持变量：x, y, z, r, phi, T, V, p, u, ux..uz, vx..vz, vm, ep, rho, grad_mag, flux_mag, t, freq，及比较/逻辑运算 (<, <=, >, >=, ==, !=, &&, ||, !, if)")
                        .size(10.5)
                        .color(pal.text_faint),
                );
                if let Some(err) = self.plot_eval_error.as_deref().or(self.sample_eval_error.as_deref()) {
                    ui.label(RichText::new(err).size(11.5).color(pal.error));
                }
            }
            ui.add_space(3.0);
            let mut filter_changed = ui
                .checkbox(&mut self.project.results.filter_enabled, "表达式条件过滤 (非零显示)")
                .changed();
            if self.project.results.filter_enabled {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("条件").size(12.0).color(pal.text_muted));
                    let resp = expr_edit(
                        ui,
                        pal,
                        "plot_filter_expr",
                        &mut self.project.results.filter_expr,
                        185.0,
                    );
                    if resp.changed() {
                        filter_changed = true;
                    }
                });
                filter_changed |= ui
                    .checkbox(
                        &mut self.project.results.filter_rescale_colorbar,
                        "过滤后自动重标色标范围",
                    )
                    .changed();
                if let Some(stats) = self.effective_filter_stats() {
                    let pct = stats.ratio() * 100.0;
                    let col = if stats.kept == 0 { pal.warning } else { pal.accent };
                    ui.label(
                        RichText::new(format!(
                            "命中面片：{} / {} ({:.1}%)",
                            stats.kept, stats.total, pct
                        ))
                        .size(11.0)
                        .color(col),
                    );
                }
                if let Some(err) = self.filter_eval_error.as_deref() {
                    ui.label(RichText::new(err).size(11.5).color(pal.error));
                }
            }
            if filter_changed {
                qty_changed = true;
            }
            let mut vec_changed = false;
            if has_disp || physics.is_structural() {
                ui.add_space(3.0);
                vec_changed |= ui
                    .checkbox(&mut self.project.results.deform_enabled, "3D 变形云图 (x + s·u)")
                    .changed();
                if self.project.results.deform_enabled {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("变形倍率").size(11.5).color(pal.text_muted));
                        vec_changed |= ui
                            .add(
                                egui::DragValue::new(&mut self.project.results.deform_scale)
                                    .range(0.0..=1.0e8)
                                    .speed(10.0),
                            )
                            .changed();
                        ui.label(RichText::new("(0=自动)").size(10.5).color(pal.text_faint));
                    });
                    vec_changed |= ui
                        .checkbox(&mut self.project.results.deform_show_undeformed, "显示未变形轮廓线")
                        .changed();
                    ui.horizontal(|ui| {
                        let anim_lbl = if self.deform_anim_playing { "⏸ 暂停动画" } else { "▶ 振型/变形动画" };
                        if ui.button(anim_lbl).clicked() {
                            self.deform_anim_playing = !self.deform_anim_playing;
                            if self.deform_anim_playing {
                                self.deform_anim_active = true;
                                self.deform_anim_case_ptr = self
                                    .active_case()
                                    .map_or(0, |c| std::sync::Arc::as_ptr(c) as usize);
                                self.deform_anim_last_tick = std::time::Instant::now();
                            }
                            vec_changed = true;
                        }
                        if self.deform_anim_active && !self.deform_anim_playing && ui.button("↺ 重置").clicked() {
                            self.deform_anim_active = false;
                            self.deform_anim_phase = 0.0;
                            self.deform_anim_case_ptr = 0;
                            vec_changed = true;
                        }
                        if self.deform_anim_playing {
                            ui.add(egui::Slider::new(&mut self.deform_anim_speed, 0.2..=3.0).fixed_decimals(1).text("倍速"));
                        }
                    });
                }
            }
            ui.add_space(3.0);
            let arrow_lbl = if physics.is_structural() {
                "叠加 3D 位移矢量箭头 (u)"
            } else if physics.uses_fluid() {
                "叠加 3D 流速矢量箭头 (u)"
            } else {
                "叠加 3D 通量矢量箭头 (−c∇u)"
            };
            vec_changed |= ui.checkbox(&mut self.project.results.vector_overlay, arrow_lbl).changed();
            if self.project.results.vector_overlay {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("箭头缩放").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::Slider::new(&mut self.project.results.arrow_scale, 0.2..=3.0).fixed_decimals(2))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("最大数量").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::DragValue::new(&mut self.project.results.arrow_max_count).range(50..=3000).speed(25))
                        .changed();
                });
            }
            if self.project.physics.is_axisymmetric_active() {
                ui.add_space(3.0);
                vec_changed |= ui
                    .checkbox(&mut self.project.results.axisym_revolve_3d, "2D 轴对称 3D 旋转视图 (Revolve 3D)")
                    .changed();
                if self.project.results.axisym_revolve_3d {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("旋转角度 (°)").size(11.5).color(pal.text_muted));
                        if pill_button(
                            ui,
                            pal,
                            "270° 剖切",
                            (self.project.results.axisym_revolve_angle_deg - 270.0).abs() < 1.0,
                            true,
                        )
                        .clicked()
                        {
                            self.project.results.axisym_revolve_angle_deg = 270.0;
                            vec_changed = true;
                        }
                        if pill_button(
                            ui,
                            pal,
                            "360° 整周",
                            (self.project.results.axisym_revolve_angle_deg - 360.0).abs() < 1.0,
                            true,
                        )
                        .clicked()
                        {
                            self.project.results.axisym_revolve_angle_deg = 360.0;
                            vec_changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        vec_changed |= ui
                            .add(
                                egui::Slider::new(&mut self.project.results.axisym_revolve_angle_deg, 15.0..=360.0)
                                    .suffix("°"),
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("周向分段").size(11.5).color(pal.text_muted));
                        vec_changed |= ui
                            .add(egui::Slider::new(&mut self.project.results.axisym_revolve_segments, 16..=96))
                            .changed();
                    });
                }
            }
            ui.add_space(3.0);
            vec_changed |= ui
                .checkbox(&mut self.project.results.isosurface_enabled, "3D 等值面 (Isosurface)")
                .changed();
            if self.project.results.isosurface_enabled {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("等值面层数").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::Slider::new(&mut self.project.results.isosurface_levels, 1..=16))
                        .changed();
                });
            }
            vec_changed |= ui
                .checkbox(&mut self.project.results.streamline_enabled, "叠加 3D 流线 (RK4 Streamlines)")
                .changed();
            if self.project.results.streamline_enabled {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("流线数量").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::Slider::new(&mut self.project.results.streamline_count, 4..=100))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("积分步数").size(11.5).color(pal.text_muted));
                    vec_changed |= ui
                        .add(egui::Slider::new(&mut self.project.results.streamline_max_steps, 30..=300))
                        .changed();
                });
            }
            if qty_changed || vec_changed {
                self.active_click_eval = None;
                self.invalidate_results();
            }
        });
        ui.add_space(3.0);
        ui.label(RichText::new("色带 (Colormap)").size(12.0).color(pal.text_muted));
        let mut new_cm: Option<ColormapKind> = None;
        for cm in ColormapKind::ALL {
            let selected = self.project.results.colormap == cm;
            ui.horizontal(|ui| {
                if pill_button(ui, pal, cm.label(), selected, true).clicked() {
                    new_cm = Some(cm);
                }
                colormap_preview(ui, cm, 130.0, 15.0);
            });
        }
        if let Some(cm) = new_cm {
            self.project.results.set_active_colormap(cm);
            self.invalidate_results();
        }
        let mut colorbar = self.project.results.colorbar;
        if ui.checkbox(&mut colorbar, "显示 Colorbar 图例").changed() {
            self.project.results.set_active_colorbar(colorbar);
            self.invalidate_results();
        }
        let mut wire = self.project.mesh.show_wireframe;
        if ui.checkbox(&mut wire, "在云图上叠加线框").changed() {
            self.project.mesh.show_wireframe = wire;
            self.invalidate_results();
        }
        ui.add_space(6.0);
        section_title(ui, pal, "3D 点击估值记录 (Click Evaluation)");
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.result_click_eval_mode, "启用视口点击估值");
            if ui
                .add_enabled(!self.click_eval_history.is_empty(), egui::Button::new("清空记录"))
                .clicked()
            {
                self.clear_click_eval_history();
            }
        });
        if self.click_eval_history.is_empty() {
            ui.label(
                RichText::new("在 3D 视口左键点击云图或切面，可即时读取坐标与物理场值并一键钉选为探针。")
                    .size(11.0)
                    .color(pal.text_faint),
            );
        } else {
            let mut pin_idx: Option<usize> = None;
            let mut select_idx: Option<usize> = None;
            for (idx, rec) in self.click_eval_history.iter().enumerate() {
                card(ui, pal, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "#{}: ({:.4}, {:.4}, {:.4}) m",
                                idx + 1,
                                rec.world_pos[0],
                                rec.world_pos[1],
                                rec.world_pos[2]
                            ))
                            .size(11.0)
                            .monospace()
                            .color(pal.text_muted),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    !self.history_locked(),
                                    egui::Button::new("钉选为探针").small(),
                                )
                                .clicked()
                            {
                                pin_idx = Some(idx);
                            }
                            if ui.small_button("定位").clicked() {
                                select_idx = Some(idx);
                            }
                        });
                    });
                    if let Some(err) = &rec.active_error {
                        ui.label(RichText::new(format!("表达式错误: {err}")).size(11.0).color(pal.error));
                    } else if let Some(v) = rec.active_value {
                        let unit_suffix = if rec.active_unit.trim().is_empty() {
                            String::default()
                        } else {
                            format!(" {}", rec.active_unit)
                        };
                        ui.label(
                            RichText::new(format!("{} = {}{}", rec.active_label, fmt_smart(v), unit_suffix))
                                .size(11.5)
                                .strong()
                                .color(pal.accent),
                        );
                    }
                    if rec.active_label != rec.primary_label {
                        if let Some(pv) = rec.primary_value {
                            let prim_text = if rec.primary_unit.trim().is_empty() {
                                format!("主场 {} = {}", rec.primary_label, fmt_smart(pv))
                            } else {
                                format!(
                                    "主场 {} = {} {}",
                                    rec.primary_label,
                                    fmt_smart(pv),
                                    rec.primary_unit
                                )
                            };
                            ui.label(
                                RichText::new(prim_text)
                                .size(10.5)
                                .color(pal.text_faint),
                            );
                        }
                    }
                });
            }
            if let Some(idx) = select_idx {
                if let Some(rec) = self.click_eval_history.get(idx).cloned() {
                    self.active_click_eval = Some(rec);
                }
            }
            if let Some(idx) = pin_idx {
                self.pin_click_eval_as_probe(idx);
            }
        }
    }

    pub(super) fn results_clip_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "剖切平面 (Clip Plane)");
        let mut enabled = self.project.results.clip_enabled;
        if ui.checkbox(&mut enabled, "启用剖切平面").changed() {
            self.project.results.clip_enabled = enabled;
            if !enabled && self.project.results.mode == DisplayMode::SliceContour {
                self.select_node(Selection::Results(ResultView::Surface), RibbonTab::Results);
            } else {
                self.invalidate_results();
            }
        }
        let clip_mode = self.project.results.clip_mode;
        let mut new_mode_clip: Option<CutPlaneMode> = None;
        ui.horizontal(|ui| {
            ui.label(RichText::new("切面模式").size(12.5).color(pal.text_muted));
            for (m, lbl) in [
                (CutPlaneMode::Orthogonal, "正交轴"),
                (CutPlaneMode::Arbitrary, "任意法向"),
            ] {
                if pill_button(ui, pal, lbl, clip_mode == m, true).clicked() {
                    new_mode_clip = Some(m);
                }
            }
        });
        if let Some(m) = new_mode_clip {
            self.project.results.set_active_clip_mode(m);
            self.invalidate_results();
        }
        match self.project.results.clip_mode {
            CutPlaneMode::Orthogonal => {
                let axis = self.project.results.clip_axis;
                let mut new_axis: Option<ClipAxis> = None;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("剖切轴").size(12.5).color(pal.text_muted));
                    for a in [ClipAxis::X, ClipAxis::Y, ClipAxis::Z] {
                        if pill_button(ui, pal, a.label(), axis == a, true).clicked() {
                            new_axis = Some(a);
                        }
                    }
                });
                if let Some(a) = new_axis {
                    self.project.results.set_active_clip_axis(a);
                    self.invalidate_results();
                }
                let mut offset = self.project.results.clip_offset;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("剖切位置").size(12.5).color(pal.text_muted));
                    let resp = ui.add(egui::Slider::new(&mut offset, -1.0..=1.0).show_value(false));
                    if resp.changed() {
                        self.project.results.set_active_clip_offset(offset);
                        self.invalidate_results();
                    }
                });
                let bbox = self.display_bbox();
                let coord_text = if bbox.is_empty() {
                    "—".to_owned()
                } else {
                    let coord = slice_plane_coord(bbox, self.project.results.clip_axis, self.project.results.clip_offset);
                    format!("{} = {} m（相对包围盒 {:+.0}%）", self.project.results.clip_axis.label(), fmt_smart(coord), self.project.results.clip_offset * 100.0)
                };
                ui.label(RichText::new(coord_text).size(11.5).color(pal.text_muted));
            }
            CutPlaneMode::Arbitrary => {
                let mut arb = self.project.results.clip_arbitrary.clone();
                let mut arb_changed = false;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("基准点").size(12.0).color(pal.text_muted));
                    for (k, v) in ["x", "y", "z"].iter().zip(arb.point.iter_mut()) {
                        arb_changed |= expr_edit(ui, pal, ("clip_arb_p", *k), v, 56.0).changed();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("法向量").size(12.0).color(pal.text_muted));
                    for (k, v) in ["nx", "ny", "nz"].iter().zip(arb.normal.iter_mut()) {
                        arb_changed |= expr_edit(ui, pal, ("clip_arb_n", *k), v, 56.0).changed();
                    }
                });
                if arb_changed {
                    self.project.results.set_active_clip_arbitrary(arb.clone());
                    self.invalidate_results();
                }
                let eff_params = self
                    .active_case()
                    .map(|c| self.effective_case_params(c))
                    .unwrap_or_else(|| self.params.clone());
                match ResolvedClipPlane::from_arbitrary(&arb, &eff_params) {
                    Ok(pl) => {
                        ui.label(
                            RichText::new(format!(
                                "单位法向 n = ({:.3}, {:.3}, {:.3}), d = {} m",
                                pl.normal.x,
                                pl.normal.y,
                                pl.normal.z,
                                fmt_smart(pl.d)
                            ))
                            .size(11.5)
                            .color(pal.text_muted),
                        );
                    }
                    Err(err) => {
                        ui.label(RichText::new(err).size(11.5).color(pal.error));
                    }
                }
            }
        }
        let mut show_slice = self.project.results.clip_show_slice;
        if ui.checkbox(&mut show_slice, "显示剖切面云图").changed() {
            self.project.results.clip_show_slice = show_slice;
            self.invalidate_results();
        }
        if ui.button("以剖切面云图显示").clicked() {
            self.select_node(Selection::Results(ResultView::Slice), RibbonTab::Results);
        }
        ui.label(RichText::new("也可在 3D 视口底部拖动“剖切位置”滑块；裁剪方向自动朝向相机一侧，便于观察内部截面。").size(11.0).color(pal.text_faint));
    }

    pub(super) fn results_probes_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "点探针");
        let evals = self.probes.clone();
        let (unit, field_name) = if self.project.results.plot_quantity != PlotQuantity::Primary
            && !self.probes_label.is_empty()
        {
            (self.probes_unit.clone(), self.probes_label.clone())
        } else {
            self.active_case()
                .map(|c| (c.result.unit.clone(), c.result.field_name.clone()))
                .unwrap_or_else(|| (self.project.physics.kind.unit().to_owned(), self.project.physics.kind.field_name().to_owned()))
        };
        let mut changed = false;
        let mut remove_idx: Option<usize> = None;
        let mut add_clicked = false;
        let n = self.project.results.probes.len();
        for i in 0..n {
            card(ui, pal, |ui| {
                let probe = &mut self.project.results.probes[i];
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut probe.name)
                            .id_salt(("probe_name", i))
                            .font(egui::FontId::proportional(12.5))
                            .desired_width(140.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    changed |= resp.changed();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("×").size(13.0).color(pal.text_muted)).frame(false)).on_hover_text("删除探针").clicked() {
                            remove_idx = Some(i);
                        }
                    });
                });
                ui.horizontal(|ui| {
                    for (axis, field) in [("x", &mut probe.x), ("y", &mut probe.y), ("z", &mut probe.z)] {
                        ui.label(RichText::new(axis).size(12.0).color(pal.text_muted));
                        let resp = expr_edit(ui, pal, ("probe_coord", i, axis), field, 54.0);
                        changed |= resp.changed();
                    }
                });
                if let Some(ev) = evals.get(i) {
                    if let Some(v) = ev.value {
                        ui.label(RichText::new(format!("{} = {} {}", field_name, fmt_smart(v), unit)).size(12.5).strong().color(pal.accent));
                    } else if let Some(msg) = &ev.message {
                        let color = if msg.contains("尚未") { pal.text_faint } else { pal.warning };
                        ui.label(RichText::new(msg).size(11.5).color(color));
                    }
                }
            });
        }
        ui.horizontal(|ui| {
            if ui.button("＋ 添加探针").clicked() {
                add_clicked = true;
            }
            ui.label(RichText::new("坐标为表达式，例如 0, 0, H").size(11.0).color(pal.text_faint));
        });
        if let Some(i) = remove_idx {
            if i < self.project.results.probes.len() {
                self.project.results.probes.remove(i);
                changed = true;
            }
        }
        if add_clicked {
            let b = self.active_bbox();
            let c = if b.is_empty() { [0.0, 0.0, 0.0] } else { let cc = b.center(); [cc.x, cc.y, cc.z] };
            let n = self.project.results.probes.len() + 1;
            self.project.results.probes.push(ProbeDef {
                name: format!("探针 {n}"),
                x: fmt_expr_num(c[0]),
                y: fmt_expr_num(c[1]),
                z: fmt_expr_num(c[2]),
            });
            changed = true;
        }
        if changed {
            self.refresh_result_cache();
        }
    }

    pub(super) fn results_cut_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(4.0);
        section_title(ui, pal, "1D 剖线");
        let params = self.params.clone();
        let mut changed = false;
        card(ui, pal, |ui| {
            let def = &mut self.project.results.cut_line;
            ui.label(RichText::new("起点 (x, y, z)").size(11.5).color(pal.text_muted));
            changed |= expr_field(ui, pal, "起点 X", "cut_sx", &mut def.start[0], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "起点 Y", "cut_sy", &mut def.start[1], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "起点 Z", "cut_sz", &mut def.start[2], &params, None, "m", 1000.0, "mm");
            ui.label(RichText::new("终点 (x, y, z)").size(11.5).color(pal.text_muted));
            changed |= expr_field(ui, pal, "终点 X", "cut_ex", &mut def.end[0], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "终点 Y", "cut_ey", &mut def.end[1], &params, None, "m", 1000.0, "mm");
            changed |= expr_field(ui, pal, "终点 Z", "cut_ez", &mut def.end[2], &params, None, "m", 1000.0, "mm");
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), egui::Sense::hover());
                ui.painter().text(Pos2::new(r.left(), r.center().y), egui::Align2::LEFT_CENTER, "采样点数", egui::FontId::proportional(12.5), pal.text_muted);
                if ui.add(egui::DragValue::new(&mut def.samples).range(2..=1000).speed(1)).changed() {
                    changed = true;
                }
            });
        });
        if changed {
            self.refresh_result_cache();
        }
        let cut = self.cut_line.clone();
        let unit = if self.project.results.plot_quantity != PlotQuantity::Primary {
            self.cut_line_unit.clone()
        } else {
            self.active_case().map(|c| c.result.unit.clone()).unwrap_or_else(|| self.project.physics.kind.unit().to_owned())
        };
        card(ui, pal, |ui| {
            if let Some(msg) = &cut.message {
                ui.label(RichText::new(msg).size(12.0).color(pal.text_muted));
            } else {
                ui.label(
                    RichText::new(format!(
                        "剖线长度 {} m · {} 点 · 范围 {} … {} {}",
                        fmt_smart(cut.length),
                        cut.points.len(),
                        fmt_smart(cut.min.unwrap_or(f64::NAN)),
                        fmt_smart(cut.max.unwrap_or(f64::NAN)),
                        unit
                    ))
                    .size(12.0)
                    .color(pal.text_muted),
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("打开剖线 / 扫描图").clicked() {
                self.selection = Selection::Results(ResultView::CutLine);
                self.focus_dock_tab(DockTab::Plots);
            }
            if ui.button("导出剖线 CSV").clicked() {
                self.action_export_cutline_csv();
            }
        });
        ui.label(RichText::new("剖线沿线段等间距采样，使用四面体线性插值得到场值；位于几何域外的采样点会被忽略。").size(11.0).color(pal.text_faint));
    }

    pub(super) fn results_export_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        use crate::model::{
            AnimationFormat, AnimationFrameSource, ANIM_MAX_FPS, ANIM_MAX_LOOP_COUNT,
            ANIM_MAX_PHASE_FRAMES, ANIM_MAX_RES_SCALE, ANIM_MIN_FPS, ANIM_MIN_PHASE_FRAMES,
            ANIM_MIN_RES_SCALE,
        };

        ui.add_space(4.0);
        section_title(ui, pal, "动画导出（GIF / PNG 序列）");
        let export_status = self
            .frame_export
            .as_ref()
            .map(|f| (f.current_frame, f.total_frames, f.config.format, f.source));
        let exporting = export_status.is_some();
        let avail = self.animation_source_availability();
        let mut start_clicked = false;
        let mut cancel_clicked = false;

        card(ui, pal, |ui| {
            ui.add_enabled_ui(!exporting, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("输出格式").size(12.0).color(pal.text_muted));
                    for fmt in AnimationFormat::ALL {
                        let sel = self.project.results.animation.format == fmt;
                        if ui.selectable_label(sel, fmt.label()).clicked() {
                            self.project.results.animation.format = fmt;
                        }
                    }
                });

                ui.horizontal(|ui| {
                    ui.label(RichText::new("帧源模式").size(12.0).color(pal.text_muted));
                    let cur_src = self.project.results.animation.source;
                    egui::ComboBox::from_id_salt("anim_frame_source_combo")
                        .selected_text(cur_src.label())
                        .width(165.0)
                        .show_ui(ui, |ui| {
                            for src in AnimationFrameSource::ALL {
                                let suffix = match (avail, src) {
                                    (Some(a), AnimationFrameSource::TransientSteps) => match a.transient_steps {
                                        Some(n) => format!(" ({n} 步)"),
                                        None => " (不可用)".to_owned(),
                                    },
                                    (Some(a), AnimationFrameSource::HarmonicPhase) => {
                                        if a.harmonic_phase {
                                            format!(" ({} 帧)", self.project.results.animation.phase_frame_count)
                                        } else {
                                            " (无位移场)".to_owned()
                                        }
                                    }
                                    (Some(a), AnimationFrameSource::ParametricSweep) => match a.parametric_sweep {
                                        Some(n) => format!(" ({n} 算例)"),
                                        None => " (少于2算例)".to_owned(),
                                    },
                                    (None, _) => " (无结果)".to_owned(),
                                };
                                let label = format!("{}{}", src.label(), suffix);
                                if ui.selectable_label(cur_src == src, label).clicked() {
                                    self.project.results.animation.source = src;
                                }
                            }
                        });
                });

                if self.project.results.animation.format == AnimationFormat::Gif {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("帧率 (FPS)").size(12.0).color(pal.text_muted));
                        let mut fps = self.project.results.animation.fps;
                        if ui
                            .add(egui::Slider::new(&mut fps, ANIM_MIN_FPS..=ANIM_MAX_FPS).suffix(" fps"))
                            .changed()
                        {
                            self.project.results.animation.fps = fps;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("循环次数").size(12.0).color(pal.text_muted));
                        let mut lc = self.project.results.animation.loop_count;
                        if ui
                            .add(
                                egui::DragValue::new(&mut lc)
                                    .range(0..=ANIM_MAX_LOOP_COUNT)
                                    .speed(0.2),
                            )
                            .changed()
                        {
                            self.project.results.animation.loop_count = lc;
                        }
                        let loop_hint = if lc == 0 { "0 = 无限循环" } else { "次循环" };
                        ui.label(RichText::new(loop_hint).size(11.0).color(pal.text_muted));
                    });
                }

                if self.project.results.animation.source == AnimationFrameSource::HarmonicPhase {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("相位帧数").size(12.0).color(pal.text_muted));
                        let mut n = self.project.results.animation.phase_frame_count;
                        if ui
                            .add(
                                egui::Slider::new(&mut n, ANIM_MIN_PHASE_FRAMES..=ANIM_MAX_PHASE_FRAMES)
                                    .suffix(" 帧"),
                            )
                            .changed()
                        {
                            self.project.results.animation.phase_frame_count = n;
                        }
                    });
                }

                ui.horizontal(|ui| {
                    ui.label(RichText::new("分辨率倍率").size(12.0).color(pal.text_muted));
                    let mut scale = self.project.results.animation.resolution_scale;
                    if ui
                        .add(
                            egui::Slider::new(&mut scale, ANIM_MIN_RES_SCALE..=ANIM_MAX_RES_SCALE)
                                .fixed_decimals(2)
                                .suffix("x"),
                        )
                        .changed()
                    {
                        self.project.results.animation.resolution_scale = scale;
                    }
                });
            });

            ui.add_space(4.0);
            if let Some((cur, total, fmt, src)) = export_status {
                let frac = if total > 0 {
                    (cur as f32 / total as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .text(format!("{} · {} ({}/{})", fmt.label(), src.label(), cur.min(total), total))
                        .animate(true),
                );
                ui.add_space(3.0);
                if ui
                    .button(RichText::new("取消导出").color(pal.error))
                    .clicked()
                {
                    cancel_clicked = true;
                }
            } else {
                let plan_preview = avail.and_then(|_| {
                    let sol = self.solution.as_ref()?;
                    let has_disp = self
                        .active_case()
                        .map(|c| c.result.displacement.is_some())
                        .unwrap_or(false);
                    Some(crate::results::resolve_animation_frame_plan(
                        &self.project.results.animation,
                        self.project.study.kind,
                        sol.is_transient,
                        sol.cases.len(),
                        has_disp,
                    ))
                });
                let can_start = !self.solving
                    && !self.gmsh_running
                    && matches!(plan_preview, Some(Ok(_)));
                ui.horizontal(|ui| {
                    let btn_txt = match self.project.results.animation.format {
                        AnimationFormat::Gif => "导出 GIF 动画",
                        AnimationFormat::PngSequence => "导出 PNG 帧序列",
                    };
                    if ui.add_enabled(can_start, egui::Button::new(btn_txt)).clicked() {
                        start_clicked = true;
                    }
                    match &plan_preview {
                        Some(Ok(plan)) => {
                            ui.label(
                                RichText::new(format!("预计 {} 帧", plan.total_frames))
                                    .size(11.5)
                                    .color(pal.text_muted),
                            );
                        }
                        Some(Err(reason)) => {
                            ui.label(RichText::new(reason).size(11.0).color(pal.warning));
                        }
                        None => {
                            ui.label(
                                RichText::new("请先运行求解").size(11.0).color(pal.text_muted),
                            );
                        }
                    }
                });
            }
        });

        if cancel_clicked {
            self.cancel_frame_export();
        } else if start_clicked {
            self.start_frame_export(false);
        }

        ui.add_space(4.0);
        section_title(ui, pal, "导出结果");
        ui.horizontal_wrapped(|ui| {
            if ui.button("导出 CSV（节点场）").clicked() {
                self.action_export_csv();
            }
            if ui.button("导出 VTK").clicked() {
                self.action_export_vtk();
            }
            if ui.button("导出剖线 CSV").clicked() {
                self.action_export_cutline_csv();
            }
        });
        hint_card(ui, pal, "动画导出自动兼容当前自定义表达式云图、条件过滤与任意法向斜剖面，导出结束后自动恢复原视口帧状态；CSV/VTK 可在 ParaView 中打开。");
    }

    pub(super) fn ensure_derived_eval_cache(&mut self) -> Vec<DerivedSweepRow> {
        let cache_sig = self.derived_values_cache_sig();
        let cache_hit = matches!(
            (&self.derived_eval_cache, cache_sig, &self.solution),
            (Some((gen, s, _)), Some(sig), Some(sol))
                if *gen == sol.generation && *s == sig
        );
        if !cache_hit {
            if let (Some(sig), Some(sol)) = (cache_sig, &self.solution) {
                let rows = evaluate_derived_values_sweep(
                    &self.project.results.derived_values,
                    &self.project,
                    &self.params,
                    &sol.cases,
                    sol.sweep_parameter.as_deref(),
                );
                self.derived_eval_cache = Some((sol.generation, sig, rows));
            } else {
                self.derived_eval_cache = None;
            }
        }
        self.derived_eval_cache
            .as_ref()
            .map(|(_, _, rows)| rows.clone())
            .unwrap_or_default()
    }

    pub(super) fn derived_values_cache_sig(&self) -> Option<u64> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let sol = self.solution.as_ref()?;
        let mut h = DefaultHasher::new();
        sol.cases.len().hash(&mut h);
        std::mem::discriminant(&sol.physics).hash(&mut h);
        sol.sweep_parameter.hash(&mut h);
        for def in &self.project.results.derived_values {
            def.id.hash(&mut h);
            def.name.hash(&mut h);
            std::mem::discriminant(&def.kind).hash(&mut h);
            def.domain.hash(&mut h);
            def.boundary.hash(&mut h);
            def.point.hash(&mut h);
            def.expression.hash(&mut h);
            def.custom_unit.hash(&mut h);
            def.filter_enabled.hash(&mut h);
            def.filter_expr.hash(&mut h);
        }
        for func in &self.project.functions {
            func.name.hash(&mut h);
            func.args.hash(&mut h);
            func.expression.hash(&mut h);
        }
        let mut sorted_params: Vec<(&str, u64)> = self
            .params
            .iter()
            .map(|(k, v)| (k.as_str(), v.to_bits()))
            .collect();
        sorted_params.sort_unstable_by(|a, b| a.0.cmp(b.0));
        sorted_params.hash(&mut h);
        for mat in &self.project.materials {
            mat.name.hash(&mut h);
            mat.k.hash(&mut h);
            mat.eps_r.hash(&mut h);
            mat.sigma.hash(&mut h);
        }
        std::mem::discriminant(&self.project.geometry_finalization).hash(&mut h);
        for ip in &self.project.identity_pairs {
            ip.id.hash(&mut h);
            ip.enabled.hash(&mut h);
            ip.domain_a.hash(&mut h);
            ip.domain_b.hash(&mut h);
            ip.source_boundaries.hash(&mut h);
            ip.destination_boundaries.hash(&mut h);
        }
        Some(h.finish())
    }

    pub(super) fn results_derived_values_section(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        section_title(ui, pal, "衍生值与全局求值 (Derived Values)");
        hint_card(
            ui,
            pal,
            "计算选定域/边界的体积或面积平均、积分、最值、法向通量积分（总热功率 W / 总电荷 C / 总电流 A）及点探针，支持参数扫描结果表与 CSV 导出。",
        );

        let sweep_rows = self.ensure_derived_eval_cache();
        let active_idx = self
            .solution
            .as_ref()
            .map(|s| s.active_case.min(s.cases.len().saturating_sub(1)))
            .unwrap_or(0);

        ui.horizontal_wrapped(|ui| {
            if ui.button("＋ 体积平均").clicked() {
                self.project.results.add_derived_value(DerivedValueKind::VolumeAverage);
            }
            if ui.button("＋ 面平均").clicked() {
                self.project.results.add_derived_value(DerivedValueKind::SurfaceAverage);
            }
            if ui.button("＋ 法向通量积分").clicked() {
                self.project.results.add_derived_value(DerivedValueKind::SurfaceFluxIntegral);
            }
            if ui.button("＋ 点探针").clicked() {
                self.project.results.add_derived_value(DerivedValueKind::PointProbe);
            }
            if ui
                .add_enabled(!sweep_rows.is_empty() && !self.project.results.derived_values.is_empty(), egui::Button::new("导出 CSV..."))
                .clicked()
            {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("CSV", &["csv"])
                    .set_file_name("derived_values.csv")
                    .save_file()
                {
                    match export_derived_values_csv(&path, &sweep_rows) {
                        Ok(()) => self.push_log(
                            LogLevel::Success,
                            format!("已导出衍生值 CSV: {}", path.display()),
                        ),
                        Err(e) => self.push_log(LogLevel::Error, format!("导出衍生值 CSV 失败: {e}")),
                    }
                }
            }
        });

        let domain_names: Vec<String> = self.project.geometry.iter().map(|g| g.name.clone()).collect();
        let boundaries: Vec<(u32, String)> = self
            .active_case()
            .map(|c| c.mesh.boundaries.iter().map(|b| (b.id, b.name.clone())).collect())
            .or_else(|| {
                self.preview
                    .as_ref()
                    .map(|p| p.boundaries.iter().map(|b| (b.id, b.name.clone())).collect())
            })
            .unwrap_or_default();

        let mut remove_idx: Option<usize> = None;
        for (i, def) in self.project.results.derived_values.iter_mut().enumerate() {
            let active_eval = sweep_rows
                .get(active_idx)
                .and_then(|r| r.evals.get(i));
            card(ui, pal, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&def.id).size(11.5).monospace().color(pal.text_faint));
                    ui.add(egui::TextEdit::singleline(&mut def.name).desired_width(140.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(egui::Button::new(RichText::new("移除").size(11.5).color(pal.error)).frame(false))
                            .clicked()
                        {
                            remove_idx = Some(i);
                        }
                    });
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("类型").size(12.0).color(pal.text_muted));
                    egui::ComboBox::from_id_salt(("dv_kind", i))
                        .selected_text(def.kind.label())
                        .width(150.0)
                        .show_ui(ui, |ui| {
                            for k in DerivedValueKind::ALL {
                                if ui.selectable_value(&mut def.kind, k, k.label()).changed()
                                    && def.kind == DerivedValueKind::SurfaceFluxIntegral
                                {
                                    def.expression = None;
                                }
                            }
                        });
                });
                if def.kind.is_volume() {
                    let dom_label = match def.domain {
                        None => "全部域".to_owned(),
                        Some(d) => domain_names
                            .get(d)
                            .map(|n| format!("域 {} ({n})", d + 1))
                            .unwrap_or_else(|| format!("域 {}", d + 1)),
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("作用域").size(12.0).color(pal.text_muted));
                        egui::ComboBox::from_id_salt(("dv_dom", i))
                            .selected_text(dom_label)
                            .width(150.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut def.domain, None, "全部域");
                                for (d, n) in domain_names.iter().enumerate() {
                                    ui.selectable_value(&mut def.domain, Some(d), format!("域 {} ({n})", d + 1));
                                }
                            });
                    });
                } else if def.kind.is_surface() {
                    let bnd_label = match def.boundary {
                        None => "全部外边界".to_owned(),
                        Some(bid) => boundaries
                            .iter()
                            .find(|(id, _)| *id == bid)
                            .map(|(id, n)| format!("边界 {id} ({n})"))
                            .unwrap_or_else(|| format!("边界 {bid}")),
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("边界").size(12.0).color(pal.text_muted));
                        egui::ComboBox::from_id_salt(("dv_bnd", i))
                            .selected_text(bnd_label)
                            .width(170.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut def.boundary, None, "全部外边界");
                                for (bid, name) in &boundaries {
                                    ui.selectable_value(&mut def.boundary, Some(*bid), format!("边界 {bid} ({name})"));
                                }
                            });
                    });
                } else {
                    ui.horizontal(|ui| {
                        for (k, lbl) in ["x", "y", "z"].iter().enumerate() {
                            ui.label(RichText::new(*lbl).size(11.5).color(pal.text_muted));
                            ui.add(egui::TextEdit::singleline(&mut def.point[k]).desired_width(56.0));
                        }
                    });
                }
                if def.kind == DerivedValueKind::SurfaceFluxIntegral {
                    if def.expression.is_some() {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("通量积分不支持自定义表达式")
                                    .size(11.0)
                                    .color(pal.warning),
                            );
                            if ui.small_button("清除表达式").clicked() {
                                def.expression = None;
                            }
                        });
                    }
                } else {
                    let mut expr_buf = def.expression.clone().unwrap_or_default();
                    let mut expr_edited = false;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("表达式").size(11.5).color(pal.text_muted));
                        expr_edited |= ui
                            .add(
                                egui::TextEdit::singleline(&mut expr_buf)
                                    .id_salt(("dv_expr", i))
                                    .desired_width(145.0)
                                    .char_limit(crate::expr::MAX_EXPR_CHARS)
                                    .hint_text("留空=主物理量"),
                            )
                            .changed();
                    });
                    if expr_edited {
                        let trimmed = expr_buf.trim();
                        def.expression = if trimmed.is_empty() {
                            None
                        } else {
                            Some(expr_buf)
                        };
                    }
                    if def.expression.is_some() {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("单位").size(11.5).color(pal.text_muted));
                            ui.add(
                                egui::TextEdit::singleline(&mut def.custom_unit)
                                    .id_salt(("dv_unit", i))
                                    .desired_width(80.0)
                                    .hint_text("可选"),
                            );
                        });
                    }
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut def.filter_enabled, "条件过滤");
                    if def.filter_enabled {
                        ui.add(
                            egui::TextEdit::singleline(&mut def.filter_expr)
                                .id_salt(("dv_filter", i))
                                .desired_width(135.0)
                                .char_limit(crate::expr::MAX_EXPR_CHARS)
                                .hint_text("如 T > 350 && x > 0"),
                        );
                    }
                });
                if let Some(ev) = active_eval {
                    ui.add_space(2.0);
                    if let Some(v) = ev.value {
                        let meas = ev.measure.map(|m| {
                            if def.kind.is_volume() {
                                format!("  (体积 = {} m³)", fmt_smart(m))
                            } else {
                                format!("  (面积 = {} m²)", fmt_smart(m))
                            }
                        }).unwrap_or_default();
                        ui.label(
                            RichText::new(format!("结果：{} {}{meas}", fmt_smart(v), ev.unit))
                                .size(12.5)
                                .strong()
                                .color(pal.accent),
                        );
                    } else if let Some(msg) = &ev.message {
                        ui.label(RichText::new(msg).size(11.5).color(pal.error));
                    }
                }
            });
        }
        if let Some(idx) = remove_idx {
            if idx < self.project.results.derived_values.len() {
                self.project.results.derived_values.remove(idx);
            }
        }

        if sweep_rows.len() > 1 {
            ui.add_space(6.0);
            section_title(ui, pal, "参数扫描求值表");
            egui::ScrollArea::horizontal().show(ui, |ui| {
                egui::Grid::new("dv_sweep_table").striped(true).spacing([10.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("工况").size(11.5).strong().color(pal.text));
                    if let Some(first) = sweep_rows.first() {
                        for ev in &first.evals {
                            ui.label(RichText::new(format!("{} [{}]", ev.name, ev.unit)).size(11.5).strong().color(pal.text));
                        }
                    }
                    ui.end_row();
                    for row in &sweep_rows {
                        ui.label(RichText::new(&row.case_label).size(11.5).color(pal.text_muted));
                        for ev in &row.evals {
                            let txt = ev.value.map(fmt_smart).unwrap_or_else(|| "—".to_owned());
                            ui.label(RichText::new(txt).size(11.5).monospace().color(pal.text));
                        }
                        ui.end_row();
                    }
                });
            });
        }
    }

    pub(super) fn action_export_cutline_csv(&mut self) {
        let unit = if self.project.results.plot_quantity != PlotQuantity::Primary {
            self.cut_line_unit.clone()
        } else {
            self.active_case().map(|c| c.result.unit.clone()).unwrap_or_else(|| self.project.physics.kind.unit().to_owned())
        };
        if self.cut_line.points.is_empty() {
            self.push_log(LogLevel::Error, "导出剖线 CSV 失败：当前没有可用的剖线数据，请先完成求解并检查剖线位置");
            return;
        }
        let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("cutline.csv").save_file() else {
            return;
        };
        match export_cutline_csv(&path, &self.cut_line, &unit) {
            Ok(()) => self.push_log(LogLevel::Success, format!("已导出剖线 CSV: {}", path.display())),
            Err(e) => self.push_log(LogLevel::Error, format!("导出剖线 CSV 失败: {e}")),
        }
    }
}
