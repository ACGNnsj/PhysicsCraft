//! External Toolchain Diagnostics & Management modal window:
//! auto-scans PATH, common install folders, and the managed portable directory
//! on a background worker thread, displays version & health status for
//! Gmsh / Elmer / CalculiX / OpenFOAM, and supports one-click portable archive
//! download + SHA-256 verification.

use super::widgets::with_alpha;
use super::*;
use crate::toolchain::{
    deploy_portable_archive, managed_tools_root, probe_all, uninstall_managed_tool, DeployMsg,
    PathSource, ToolHealth, ToolProbeReport, ToolchainKind,
};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::channel;
use std::sync::Arc;

impl WorkbenchApp {
    /// Open the Toolchain Diagnostics & Management modal and kick off an async probe if needed.
    pub(super) fn open_toolchain_manager(&mut self, ctx: &egui::Context) {
        self.show_toolchain = true;
        if self.toolchain_reports.is_empty() && !self.toolchain_probing {
            self.start_toolchain_probe(ctx);
        }
    }

    fn current_toolchain_key(&self) -> [String; 4] {
        [
            self.gmsh_bin.clone(),
            self.elmer_bin.clone(),
            self.calculix_bin.clone(),
            self.openfoam_bin.clone(),
        ]
    }

    /// Launch a background scan of all 4 external toolchains and invalidate per-dialog caches.
    pub(super) fn start_toolchain_probe(&mut self, ctx: &egui::Context) {
        self.gmsh_bin_cache = None;
        self.calculix_solver_cache = None;
        self.openfoam_solver_cache = None;
        self.toolchain_override_dirty = [false; 4];

        let key = self.current_toolchain_key();
        let [gmsh_ov, elmer_ov, ccx_ov, of_ov] = key.clone();
        self.toolchain_probe_key = Some(key);
        let (tx, rx) = channel();
        let ctx_bg = ctx.clone();

        self.toolchain_probing = true;
        self.toolchain_probe_rx = Some(rx);
        std::thread::spawn(move || {
            let reports = probe_all(&gmsh_ov, &elmer_ov, &ccx_ov, &of_ov);
            let _ = tx.send(reports);
            ctx_bg.request_repaint();
        });
    }

    fn poll_toolchain_probe(&mut self) {
        if let Some(rx) = &self.toolchain_probe_rx {
            if let Ok(reports) = rx.try_recv() {
                self.toolchain_reports = reports;
                self.toolchain_probe_rx = None;
                self.toolchain_probing = false;
            }
        }
    }

    /// Poll background portable deployment messages every frame.
    pub(super) fn poll_toolchain_deploy(&mut self, ctx: &egui::Context) {
        let mut finished: Option<Result<crate::toolchain::DeployOutcome, String>> = None;
        if let Some(rx) = &self.toolchain_deploy_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    DeployMsg::Progress(line) => self.toolchain_log.push(line),
                    DeployMsg::Done(res) => {
                        finished = Some(res);
                        break;
                    }
                }
            }
        }
        if let Some(res) = finished {
            self.toolchain_deploy_rx = None;
            let kind = self.toolchain_deploying.take();
            match res {
                Ok(outcome) => {
                    let badge = if outcome.sha256_verified {
                        "SHA-256 已校验"
                    } else {
                        "已计算 SHA-256"
                    };
                    let msg = format!(
                        "{} 便携部署成功（{}）：{}",
                        outcome.kind.label(),
                        badge,
                        outcome.executable_path
                    );
                    self.toolchain_log.push(msg.clone());
                    self.push_log(LogLevel::Success, msg);
                    self.set_tool_override(outcome.kind, String::new());
                    self.start_toolchain_probe(ctx);
                }
                Err(err) => {
                    let label = kind.map(ToolchainKind::label).unwrap_or("工具链");
                    let msg = format!("{label} 部署失败：{err}");
                    self.toolchain_log.push(msg.clone());
                    self.push_log(LogLevel::Error, msg);
                }
            }
        }
    }

    fn tool_override_mut(&mut self, kind: ToolchainKind) -> &mut String {
        match kind {
            ToolchainKind::Gmsh => &mut self.gmsh_bin,
            ToolchainKind::Elmer => &mut self.elmer_bin,
            ToolchainKind::CalculiX => &mut self.calculix_bin,
            ToolchainKind::OpenFoam => &mut self.openfoam_bin,
        }
    }

    fn set_tool_override(&mut self, kind: ToolchainKind, value: String) {
        *self.tool_override_mut(kind) = value;
        match kind {
            ToolchainKind::Gmsh => self.gmsh_bin_cache = None,
            ToolchainKind::CalculiX => self.calculix_solver_cache = None,
            ToolchainKind::OpenFoam => self.openfoam_solver_cache = None,
            ToolchainKind::Elmer => {}
        }
    }

    fn start_portable_deploy(&mut self, ctx: &egui::Context, kind: ToolchainKind, idx: usize) {
        if self.toolchain_deploying.is_some() {
            return;
        }
        let source = self.toolchain_urls[idx].trim().to_owned();
        let expected_sha = self.toolchain_sha256s[idx].trim().to_owned();
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = cancel.clone();
        let ctx_bg = ctx.clone();

        self.toolchain_deploying = Some(kind);
        self.toolchain_deploy_rx = Some(rx);
        self.toolchain_deploy_cancel = cancel;
        self.toolchain_log
            .push(format!("开始部署 {}（来源：{source}）", kind.label()));

        std::thread::spawn(move || {
            let res = deploy_portable_archive(kind, &source, &expected_sha, &cancel_bg, |line| {
                let _ = tx.send(DeployMsg::Progress(line));
                ctx_bg.request_repaint();
            });
            let _ = tx.send(DeployMsg::Done(res));
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn ui_toolchain_window(&mut self, ctx: &egui::Context) {
        self.poll_toolchain_probe();
        self.poll_toolchain_deploy(ctx);
        if !self.show_toolchain {
            return;
        }
        if self.toolchain_reports.is_empty() && !self.toolchain_probing {
            self.start_toolchain_probe(ctx);
        }

        let mut open = self.show_toolchain;
        let pal = self.pal;
        let mut need_refresh = false;
        let mut deploy_request: Option<(ToolchainKind, usize)> = None;
        let mut uninstall_request: Option<ToolchainKind> = None;
        let mut browse_override: Option<ToolchainKind> = None;
        let mut browse_archive: Option<usize> = None;
        let mut cancel_deploy = false;
        let mut any_override_focused = false;

        let ready_count = self
            .toolchain_reports
            .iter()
            .filter(|r| matches!(r.health, ToolHealth::Ready { .. }))
            .count();
        let managed_root_str = managed_tools_root().to_string_lossy().into_owned();
        let reports_snapshot = self.toolchain_reports.clone();
        let probing = self.toolchain_probing;

        egui::Window::new("外部工具链诊断与管理")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(760.0)
            .default_height(580.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(16)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if probing {
                        ui.spinner();
                        ui.label(
                            RichText::new("正在后台探测外部工具链版本与健康状态…")
                                .size(13.0)
                                .color(pal.accent),
                        );
                    } else {
                        let summary_color = if ready_count == ToolchainKind::ALL.len() {
                            pal.success
                        } else if ready_count > 0 {
                            pal.accent
                        } else {
                            pal.warning
                        };
                        ui.label(
                            RichText::new(format!(
                                "已就绪 {ready_count} / {} 个外部后端",
                                ToolchainKind::ALL.len()
                            ))
                            .size(13.5)
                            .strong()
                            .color(summary_color),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let rescan_btn = egui::Button::new(
                            RichText::new("全部重新探测")
                                .size(12.2)
                                .color(pal.accent_text),
                        )
                        .fill(pal.accent)
                        .corner_radius(egui::CornerRadius::same(6));
                        if ui.add_enabled(!probing, rescan_btn).clicked() {
                            need_refresh = true;
                        }
                        if let Some(active_kind) = self.toolchain_deploying {
                            if ui.button(format!("取消部署 {}", active_kind.label())).clicked() {
                                cancel_deploy = true;
                            }
                        }
                    });
                });
                ui.label(
                    RichText::new(format!("便携托管目录：{managed_root_str}"))
                        .size(11.2)
                        .color(pal.text_muted),
                );
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(8.0);

                let busy = self.toolchain_deploying.is_some();
                egui::ScrollArea::vertical()
                    .id_salt("toolchain_cards_scroll")
                    .max_height(410.0)
                    .show(ui, |ui| {
                        if reports_snapshot.is_empty() {
                            ui.label(
                                RichText::new("正在扫描 PATH、常见安装目录与托管便携目录…")
                                    .size(12.0)
                                    .color(pal.text_muted),
                            );
                        }
                        for (idx, report) in reports_snapshot.iter().enumerate() {
                            let kind = report.kind;
                            let override_orig = self.tool_override_mut(kind).clone();
                            let mut override_buf = override_orig.clone();
                            let url_buf = &mut self.toolchain_urls[idx];
                            let sha_buf = &mut self.toolchain_sha256s[idx];

                            let card_out = render_tool_card(
                                ui,
                                pal,
                                report,
                                &mut override_buf,
                                url_buf,
                                sha_buf,
                                busy,
                            );
                            if card_out.override_has_focus {
                                any_override_focused = true;
                            }
                            if override_buf != override_orig {
                                self.set_tool_override(kind, override_buf);
                                self.toolchain_override_dirty[idx] = true;
                            }
                            if card_out.override_lost_focus && self.toolchain_override_dirty[idx] {
                                self.toolchain_override_dirty[idx] = false;
                                need_refresh = true;
                            }
                            match card_out.action {
                                CardAction::None => {}
                                CardAction::Rescan => need_refresh = true,
                                CardAction::BrowseOverride => browse_override = Some(kind),
                                CardAction::ClearOverride => {
                                    self.set_tool_override(kind, String::new());
                                    self.toolchain_override_dirty[idx] = false;
                                    need_refresh = true;
                                }
                                CardAction::BrowseArchive => browse_archive = Some(idx),
                                CardAction::Deploy => deploy_request = Some((kind, idx)),
                                CardAction::Uninstall => uninstall_request = Some(kind),
                            }
                            ui.add_space(8.0);
                        }
                    });

                if !self.toolchain_log.is_empty() {
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("部署与诊断日志").size(11.8).strong().color(pal.text));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("清空").clicked() {
                                self.toolchain_log.clear();
                            }
                        });
                    });
                    egui::ScrollArea::vertical()
                        .id_salt("toolchain_log_scroll")
                        .max_height(78.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for line in &self.toolchain_log {
                                ui.label(RichText::new(line).size(11.0).monospace().color(pal.text_muted));
                            }
                        });
                }
            });

        if cancel_deploy {
            self.toolchain_deploy_cancel
                .store(true, std::sync::atomic::Ordering::Relaxed);
            self.toolchain_log.push("正在请求取消当前部署任务…".into());
        }
        if let Some(kind) = browse_override {
            let picked = if kind == ToolchainKind::OpenFoam {
                rfd::FileDialog::new()
                    .set_title("选择 OpenFOAM bin 目录")
                    .pick_folder()
            } else {
                rfd::FileDialog::new()
                    .set_title(format!("选择 {} 可执行文件", kind.label()))
                    .pick_file()
            };
            if let Some(path) = picked {
                self.set_tool_override(kind, path.to_string_lossy().into_owned());
                need_refresh = true;
            }
        }
        if let Some(idx) = browse_archive {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("选择本地便携压缩包 (.tar.gz / .tgz / .zip)")
                .add_filter("便携归档", &["gz", "tgz", "zip", "tar", "xz"])
                .pick_file()
            {
                self.toolchain_urls[idx] = path.to_string_lossy().into_owned();
            }
        }
        if let Some((kind, idx)) = deploy_request {
            self.start_portable_deploy(ctx, kind, idx);
        }
        if let Some(kind) = uninstall_request {
            match uninstall_managed_tool(kind) {
                Ok(()) => {
                    let msg = format!("已卸载 {} 便携托管目录", kind.label());
                    self.toolchain_log.push(msg.clone());
                    self.push_log(LogLevel::Info, msg);
                    need_refresh = true;
                }
                Err(e) => {
                    self.toolchain_log.push(e.clone());
                    self.push_log(LogLevel::Error, e);
                }
            }
        }
        let key_stale = !any_override_focused
            && self.toolchain_probe_key.as_ref() != Some(&self.current_toolchain_key());
        if (need_refresh || key_stale) && !self.toolchain_probing {
            self.start_toolchain_probe(ctx);
        }
        self.show_toolchain = open;
    }
}

enum CardAction {
    None,
    Rescan,
    BrowseOverride,
    ClearOverride,
    BrowseArchive,
    Deploy,
    Uninstall,
}

struct CardOutcome {
    action: CardAction,
    override_has_focus: bool,
    override_lost_focus: bool,
}

fn render_tool_card(
    ui: &mut egui::Ui,
    pal: Palette,
    report: &ToolProbeReport,
    override_buf: &mut String,
    url_buf: &mut String,
    sha_buf: &mut String,
    busy: bool,
) -> CardOutcome {
    let mut action = CardAction::None;
    let mut override_has_focus = false;
    let mut override_lost_focus = false;
    let kind = report.kind;
    let spec = kind.default_portable_spec();

    let (badge_text, badge_color, is_managed) = match &report.health {
        ToolHealth::Ready { source, .. } => ("已就绪", pal.success, *source == PathSource::Managed),
        ToolHealth::Warning { source, .. } => ("异常", pal.warning, *source == PathSource::Managed),
        ToolHealth::Missing { .. } => ("未检测到", pal.text_muted, false),
    };

    egui::Frame::new()
        .fill(pal.panel_alt)
        .stroke(egui::Stroke::new(1.0, pal.stroke))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(12))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(kind.label()).size(14.0).strong().color(pal.text));
                egui::Frame::new()
                    .fill(with_alpha(badge_color, 34))
                    .corner_radius(egui::CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(RichText::new(badge_text).size(11.0).strong().color(badge_color));
                    });
                ui.label(RichText::new(kind.role()).size(11.6).color(pal.text_muted));
            });

            ui.add_space(4.0);
            match &report.health {
                ToolHealth::Ready {
                    path,
                    version,
                    source,
                    details,
                } => {
                    ui.label(
                        RichText::new(format!("版本：{version}  ·  来源：{}", source.label()))
                            .size(11.6)
                            .color(pal.text),
                    );
                    ui.label(
                        RichText::new(format!("路径：{path}"))
                            .size(11.0)
                            .monospace()
                            .color(pal.text_muted),
                    );
                    if !details.is_empty() {
                        ui.label(
                            RichText::new(format!("伴随组件：{}", details.join("  |  ")))
                                .size(11.0)
                                .color(pal.text_muted),
                        );
                    }
                }
                ToolHealth::Warning { path, source, reason } => {
                    ui.label(
                        RichText::new(format!("诊断警告（{}）：{reason}", source.label()))
                            .size(11.6)
                            .color(pal.warning),
                    );
                    ui.label(
                        RichText::new(format!("路径：{path}"))
                            .size(11.0)
                            .monospace()
                            .color(pal.text_muted),
                    );
                }
                ToolHealth::Missing { hint } => {
                    ui.label(RichText::new(hint).size(11.4).color(pal.text_muted));
                }
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("路径覆盖：").size(11.5).color(pal.text_muted));
                let hint = if kind == ToolchainKind::OpenFoam {
                    "留空自动探测，或填写 FOAM_APPBIN 目录"
                } else {
                    "留空自动探测，或填写可执行文件 / 安装目录"
                };
                let resp = ui.add(
                    egui::TextEdit::singleline(override_buf)
                        .desired_width(360.0)
                        .hint_text(hint),
                );
                override_has_focus = resp.has_focus();
                if resp.lost_focus() {
                    override_lost_focus = true;
                    if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        action = CardAction::Rescan;
                    }
                }
                if ui.button("浏览…").clicked() {
                    action = CardAction::BrowseOverride;
                }
                if !override_buf.trim().is_empty() && ui.button("清除").clicked() {
                    action = CardAction::ClearOverride;
                }
                if ui.button("探测").clicked() {
                    action = CardAction::Rescan;
                }
            });

            if spec.supports_one_click {
                ui.add_space(4.0);
                egui::CollapsingHeader::new(
                    RichText::new("一键便携部署与 SHA-256 校验")
                        .size(11.8)
                        .color(pal.accent),
                )
                .id_salt(format!("portable_deploy_{}", kind.id()))
                .default_open(matches!(report.health, ToolHealth::Missing { .. }))
                .show(ui, |ui| {
                    ui.label(RichText::new(spec.notes).size(11.2).color(pal.text_muted));
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("归档来源：").size(11.4).color(pal.text_muted));
                        ui.add(
                            egui::TextEdit::singleline(url_buf)
                                .desired_width(400.0)
                                .hint_text("https://... 或本地 .tar.gz / .tgz / .zip 路径"),
                        );
                        if ui.button("本地包…").clicked() {
                            action = CardAction::BrowseArchive;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("SHA-256：").size(11.4).color(pal.text_muted));
                        ui.add(
                            egui::TextEdit::singleline(sha_buf)
                                .desired_width(400.0)
                                .hint_text("可选：64 位十六进制 SHA-256（填写则严格校验，留空仅计算展示）"),
                        );
                        let deploy_btn = egui::Button::new(
                            RichText::new("下载并部署")
                                .size(11.8)
                                .color(pal.accent_text),
                        )
                        .fill(pal.accent)
                        .corner_radius(egui::CornerRadius::same(5));
                        if ui.add_enabled(!busy && !url_buf.trim().is_empty(), deploy_btn).clicked() {
                            action = CardAction::Deploy;
                        }
                        if is_managed && ui.add_enabled(!busy, egui::Button::new("卸载托管版")).clicked() {
                            action = CardAction::Uninstall;
                        }
                    });
                });
            } else {
                ui.add_space(2.0);
                ui.label(RichText::new(spec.notes).size(11.0).color(pal.text_muted));
            }
        });

    CardOutcome {
        action,
        override_has_focus,
        override_lost_focus,
    }
}
