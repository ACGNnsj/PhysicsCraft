//! Model Wizard (3-step guided setup) and Built-in Application Library modals.

use super::widgets::with_alpha;
use super::*;
use crate::model::{
    application_library, build_wizard_project, compatible_studies, physics_summary, study_summary,
    LibraryCategory, WizardGeometryTemplate, ALL_PHYSICS, ALL_STUDIES,
};

fn modal_frame(pal: Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(pal.panel_bg)
        .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
        .corner_radius(egui::CornerRadius::same(10))
        .inner_margin(egui::Margin::same(16))
}

fn pill_button(ui: &mut egui::Ui, pal: Palette, label: &str, active: bool) -> bool {
    let fill = if active { pal.accent } else { pal.panel_alt };
    let fg = if active { pal.accent_text } else { pal.text_muted };
    let btn = egui::Button::new(RichText::new(label).size(12.2).color(fg))
        .fill(fill)
        .corner_radius(egui::CornerRadius::same(6));
    ui.add(btn).clicked()
}

fn accent_button(ui: &mut egui::Ui, pal: Palette, label: &str, strong: bool) -> bool {
    let mut text = RichText::new(label).size(12.6).color(pal.accent_text);
    if strong {
        text = text.strong();
    }
    let btn = egui::Button::new(text)
        .fill(pal.accent)
        .corner_radius(egui::CornerRadius::same(6));
    ui.add(btn).clicked()
}

fn card_title_color(pal: Palette, selected: bool, enabled: bool) -> egui::Color32 {
    if !enabled {
        with_alpha(pal.text_muted, 130)
    } else if selected {
        pal.accent
    } else {
        pal.text
    }
}

fn selectable_card(
    ui: &mut egui::Ui,
    pal: Palette,
    min_width: f32,
    selected: bool,
    enabled: bool,
    add_contents: impl FnOnce(&mut egui::Ui),
) -> bool {
    let fill = if selected {
        with_alpha(pal.accent, 24)
    } else if enabled {
        pal.panel_alt
    } else {
        with_alpha(pal.panel_alt, 110)
    };
    let stroke = egui::Stroke::new(
        if selected { 1.5 } else { 1.0 },
        if selected { pal.accent } else { pal.stroke },
    );
    let resp = egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(egui::CornerRadius::same(7))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.set_min_width(min_width);
            add_contents(ui);
        })
        .response;
    enabled
        && resp
            .interact(egui::Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
}

impl WorkbenchApp {
    pub(super) fn ui_wizard_window(&mut self, ctx: &egui::Context) {
        if !self.show_wizard {
            return;
        }
        let mut open = self.show_wizard;
        let pal = self.pal;
        let mut create_project: Option<(Project, bool)> = None;

        egui::Window::new("模型向导 (Model Wizard)")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(680.0)
            .default_height(500.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(modal_frame(pal))
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("按步骤选择物理场、研究类型与起步几何，自动生成可立即划分网格并求解的工程")
                        .size(12.2)
                        .color(pal.text_muted),
                );
                ui.add_space(8.0);

                let steps = ["1. 选择物理场", "2. 选择研究", "3. 几何与确认"];
                ui.horizontal(|ui| {
                    for (idx, label) in steps.iter().enumerate() {
                        if pill_button(ui, pal, label, self.wizard_step == idx) {
                            self.wizard_step = idx;
                        }
                        if idx + 1 < steps.len() {
                            ui.label(RichText::new("›").size(14.0).color(pal.text_muted));
                        }
                    }
                });
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);

                egui::ScrollArea::vertical()
                    .id_salt("wizard_body_scroll")
                    .max_height(340.0)
                    .show(ui, |ui| match self.wizard_step {
                        0 => self.ui_wizard_step_physics(ui, pal),
                        1 => self.ui_wizard_step_study(ui, pal),
                        _ => self.ui_wizard_step_geometry(ui, pal),
                    });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if self.wizard_step > 0 && ui.button("上一步").clicked() {
                        self.wizard_step -= 1;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if accent_button(ui, pal, "创建工程", true) {
                            let proj = build_wizard_project(&self.wizard_cfg);
                            create_project = Some((proj, self.wizard_cfg.auto_mesh));
                        }
                        if self.wizard_step < 2 && ui.button("下一步 ›").clicked() {
                            self.wizard_step += 1;
                        }
                    });
                });
            });

        if let Some((proj, auto_mesh)) = create_project {
            let desc = format!("{} · {}", proj.physics.kind.label(), proj.study.kind.label());
            self.load_project(proj, None);
            if auto_mesh {
                self.do_generate_mesh();
            }
            self.push_log(LogLevel::Success, format!("已通过模型向导创建工程：{desc}"));
            open = false;
        }
        self.show_wizard = open;
    }

    fn ui_wizard_step_physics(&mut self, ui: &mut egui::Ui, pal: Palette) {
        egui::Grid::new("wizard_physics_grid")
            .num_columns(2)
            .spacing([10.0, 8.0])
            .show(ui, |ui| {
                for (i, &phys) in ALL_PHYSICS.iter().enumerate() {
                    let selected = self.wizard_cfg.physics == phys;
                    if selectable_card(ui, pal, 290.0, selected, true, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(phys.label())
                                    .size(13.2)
                                    .strong()
                                    .color(card_title_color(pal, selected, true)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{} [{}]",
                                            phys.field_symbol(),
                                            phys.unit()
                                        ))
                                        .size(11.0)
                                        .color(pal.text_muted),
                                    );
                                },
                            );
                        });
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new(physics_summary(phys))
                                .size(11.5)
                                .color(pal.text_muted),
                        );
                    }) {
                        self.wizard_cfg.set_physics(phys);
                    }
                    if i % 2 == 1 {
                        ui.end_row();
                    }
                }
            });
    }

    fn ui_wizard_step_study(&mut self, ui: &mut egui::Ui, pal: Palette) {
        let compat = compatible_studies(self.wizard_cfg.physics);
        ui.label(
            RichText::new(format!(
                "当前物理场「{}」支持以下 {} 种研究类型：",
                self.wizard_cfg.physics.label(),
                compat.len()
            ))
            .size(12.2)
            .color(pal.text_muted),
        );
        ui.add_space(6.0);
        for &study in &ALL_STUDIES {
            let supported = compat.contains(&study);
            let selected = self.wizard_cfg.study == study;
            if selectable_card(ui, pal, 610.0, selected, supported, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(study.label())
                            .size(13.2)
                            .strong()
                            .color(card_title_color(pal, selected, supported)),
                    );
                    if !supported {
                        ui.label(
                            RichText::new("（不适用于当前物理场）")
                                .size(11.2)
                                .color(with_alpha(pal.text_muted, 140)),
                        );
                    }
                });
                let desc_color = if supported {
                    pal.text_muted
                } else {
                    with_alpha(pal.text_muted, 120)
                };
                ui.label(RichText::new(study_summary(study)).size(11.5).color(desc_color));
            }) {
                self.wizard_cfg.study = study;
            }
            ui.add_space(6.0);
        }
    }

    fn ui_wizard_step_geometry(&mut self, ui: &mut egui::Ui, pal: Palette) {
        let is_cht = self.wizard_cfg.physics == PhysicsKind::ConjugateHeatTransfer;
        ui.horizontal(|ui| {
            ui.label(RichText::new("工程名称：").size(12.8).color(pal.text));
            ui.add(
                egui::TextEdit::singleline(&mut self.wizard_cfg.project_name)
                    .desired_width(340.0)
                    .hint_text(format!(
                        "{} · {}",
                        self.wizard_cfg.physics.label(),
                        self.wizard_cfg.study.label()
                    )),
            );
        });
        ui.add_space(10.0);
        ui.label(RichText::new("选择起步几何模板：").size(12.8).strong().color(pal.text));
        if is_cht {
            ui.label(
                RichText::new("提示：共轭传热 (CHT) 需要固体域与流体域，已自动锁定为双域叠层模板。")
                    .size(11.5)
                    .color(pal.accent),
            );
        }
        ui.add_space(6.0);
        for &tpl in &WizardGeometryTemplate::ALL {
            let allowed = !is_cht || tpl == WizardGeometryTemplate::TwoDomainStack;
            let selected = self.wizard_cfg.geometry == tpl;
            if selectable_card(ui, pal, 610.0, selected, allowed, |ui| {
                ui.label(
                    RichText::new(tpl.label())
                        .size(13.0)
                        .strong()
                        .color(card_title_color(pal, selected, allowed)),
                );
                ui.label(
                    RichText::new(tpl.description())
                        .size(11.5)
                        .color(pal.text_muted),
                );
            }) {
                self.wizard_cfg.geometry = tpl;
            }
            ui.add_space(5.0);
        }
        ui.add_space(6.0);
        ui.checkbox(
            &mut self.wizard_cfg.auto_mesh,
            "创建后自动生成初始网格并预览",
        );
    }

    pub(super) fn ui_library_window(&mut self, ctx: &egui::Context) {
        if !self.show_library {
            return;
        }
        let mut open = self.show_library;
        let pal = self.pal;
        let mut chosen: Option<(Project, &'static str, bool)> = None;

        egui::Window::new("内置案例库 (Application Library)")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(760.0)
            .default_height(540.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(modal_frame(pal))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let all_label = format!("全部 ({})", application_library().len());
                    if pill_button(ui, pal, &all_label, self.library_category.is_none()) {
                        self.library_category = None;
                    }
                    for cat in LibraryCategory::ALL {
                        if pill_button(ui, pal, cat.label(), self.library_category == Some(cat)) {
                            self.library_category = Some(cat);
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.library_query)
                                .desired_width(180.0)
                                .hint_text("搜索案例 / 物理场 / 标签…"),
                        );
                    });
                });
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);

                let q = self.library_query.trim().to_ascii_lowercase();
                let filtered: Vec<_> = application_library()
                    .iter()
                    .filter(|e| {
                        self.library_category.is_none_or(|c| e.category == c)
                            && (q.is_empty()
                                || e.title.to_ascii_lowercase().contains(&q)
                                || e.summary.to_ascii_lowercase().contains(&q)
                                || e.physics.label().to_ascii_lowercase().contains(&q)
                                || e.study.label().to_ascii_lowercase().contains(&q)
                                || e.tags.iter().any(|t| t.to_ascii_lowercase().contains(&q)))
                    })
                    .collect();

                if filtered.is_empty() {
                    ui.label(
                        RichText::new("没有匹配的案例，请尝试清空搜索词或切换分类。")
                            .size(12.5)
                            .color(pal.text_muted),
                    );
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("app_library_scroll")
                        .max_height(430.0)
                        .show(ui, |ui| {
                            egui::Grid::new("app_library_grid")
                                .num_columns(2)
                                .spacing([12.0, 12.0])
                                .show(ui, |ui| {
                                    for (i, entry) in filtered.iter().enumerate() {
                                        egui::Frame::new()
                                            .fill(pal.panel_alt)
                                            .stroke(egui::Stroke::new(1.0, pal.stroke))
                                            .corner_radius(egui::CornerRadius::same(8))
                                            .inner_margin(egui::Margin::same(12))
                                            .show(ui, |ui| {
                                                ui.set_min_width(335.0);
                                                ui.label(
                                                    RichText::new(entry.title)
                                                        .size(14.0)
                                                        .strong()
                                                        .color(pal.text),
                                                );
                                                ui.add_space(3.0);
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{} · {}",
                                                        entry.physics.label(),
                                                        entry.study.label()
                                                    ))
                                                    .size(11.5)
                                                    .color(pal.accent),
                                                );
                                                ui.add_space(4.0);
                                                ui.label(
                                                    RichText::new(entry.summary)
                                                        .size(11.8)
                                                        .color(pal.text_muted),
                                                );
                                                ui.add_space(6.0);
                                                ui.horizontal_wrapped(|ui| {
                                                    for tag in entry.tags {
                                                        egui::Frame::new()
                                                            .fill(with_alpha(pal.accent, 22))
                                                            .corner_radius(egui::CornerRadius::same(4))
                                                            .inner_margin(egui::Margin::symmetric(6, 2))
                                                            .show(ui, |ui| {
                                                                ui.label(
                                                                    RichText::new(*tag)
                                                                        .size(10.5)
                                                                        .color(pal.text_muted),
                                                                );
                                                            });
                                                    }
                                                });
                                                ui.add_space(8.0);
                                                ui.horizontal(|ui| {
                                                    if accent_button(ui, pal, "一键加载", false) {
                                                        chosen = Some(((entry.build)(), entry.title, false));
                                                    }
                                                    if ui.button("加载并求解").clicked() {
                                                        chosen = Some(((entry.build)(), entry.title, true));
                                                    }
                                                });
                                            });
                                        if i % 2 == 1 {
                                            ui.end_row();
                                        }
                                    }
                                });
                        });
                }
            });

        if let Some((proj, title, auto_solve)) = chosen {
            self.load_project(proj, None);
            self.push_log(LogLevel::Success, format!("已从案例库加载：{title}"));
            if auto_solve && self.do_generate_mesh() {
                self.start_internal_solve(ctx);
            }
            open = false;
        }
        self.show_library = open;
    }
}
