//! Mesh generation, internal/external solver orchestration, Gmsh polling, AMR, and frame export.

use super::*;

impl WorkbenchApp {
    // -----------------------------------------------------------------------
    // Mesh / solver / external actions
    // -----------------------------------------------------------------------

    fn log_selection_warnings(&mut self) {
        let mut warnings = Vec::new();
        for ns in &self.project.named_selections {
            match ns.status {
                crate::topology::RebindStatus::Resolved => {}
                crate::topology::RebindStatus::Partial => {
                    let detail = ns.status_message.as_deref().unwrap_or("部分实体未匹配");
                    warnings.push(format!("命名选择「{}」部分解析：{detail}", ns.name));
                }
                crate::topology::RebindStatus::Unresolved => {
                    let detail = ns.status_message.as_deref().unwrap_or("未找到匹配实体");
                    warnings.push(format!("命名选择「{}」解析失败：{detail}", ns.name));
                }
            }
        }
        for w in warnings {
            self.push_log(LogLevel::Warn, w);
        }
    }

    pub fn do_generate_mesh(&mut self) -> bool {
        self.cancel_gmsh_background();
        self.project_rev = self.project_rev.wrapping_add(1);
        let has_import = !self.project.mesh.imported_mesh_path.trim().is_empty();
        if !has_import {
            if let Some(err) = self.geometry_error.clone() {
                self.push_log(LogLevel::Error, format!("无法生成网格：{err}"));
                return false;
            }
            if self.project.geometry.is_empty() {
                self.push_log(LogLevel::Error, "无法生成网格：几何为空，请先添加几何图元或导入外部网格");
                return false;
            }
        }
        match generate_mesh(&self.project, &self.params) {
            Ok(mesh) => {
                let nodes = mesh.nodes.len();
                let tets = mesh.tets.len();
                let faces = mesh.boundary_faces.len();
                let ms = mesh.generation_ms;
                let preset = mesh.preset.label();
                let pair_count = mesh.identity_pairs.len();
                let pairs = if !has_import {
                    Some(mesh.identity_pairs.clone())
                } else {
                    None
                };
                self.history.apply_system_mutation(&mut self.project, |p| {
                    if let Some(ip) = &pairs {
                        p.sync_identity_pairs(ip.clone());
                    }
                    if has_import {
                        p.sync_native_group_selections(&mesh.topology);
                    }
                    p.mesh.show_wireframe = true;
                    p.resolve_named_selections(&mesh.topology, mesh.bbox, &self.params);
                });
                let q_report = crate::mesh_quality::evaluate_mesh(&mesh);
                self.set_mesh(mesh);
                self.mesh_quality.set_report(q_report);
                self.amr_mesh_override = None;
                self.mesh_stale = false;
                self.solution = None;
                self.live_convergence.clear();
                self.selected_boundary = None;
                let max_bnd = self.mesh.as_ref().map(|m| m.boundaries.len() as u32).unwrap_or(0);
                self.gmsh_bnds_need_review = self.has_invalid_boundary_conditions(max_bnd);
                self.invalidate_results();
                let pair_note = if self.project.geometry_finalization == crate::model::GeometryFinalization::FormAssembly {
                    format!("，检测到 {pair_count} 个装配一致对")
                } else {
                    String::new()
                };
                self.push_log(
                    LogLevel::Success,
                    format!("网格生成完成（{preset}）：{nodes} 节点，{tets} 四面体单元，{faces} 边界三角形{pair_note}，耗时 {ms:.1} ms"),
                );
                self.log_selection_warnings();
                true
            }
            Err(e) => {
                self.push_log(LogLevel::Error, format!("网格生成失败：{e}"));
                false
            }
        }
    }

    pub fn start_internal_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        if let Some(err) = self.geometry_error.clone() {
            self.push_log(LogLevel::Error, format!("无法求解：{err}"));
            return;
        }
        if self.project.geometry.is_empty() && self.project.mesh.imported_mesh_path.trim().is_empty() {
            self.push_log(LogLevel::Error, "无法求解：几何为空且未导入外部网格");
            return;
        }
        self.solution = None;
        self.sweep_plot.clear();
        self.live_convergence.clear();
        self.live_case = (0, 1);
        self.live_iter = 0;
        self.live_max_iter = self.project.study.max_iterations;
        self.live_residual = 1.0;
        self.live_param_value = None;
        self.active_solve_sweep_param = if self.project.study.kind == StudyKind::Parametric {
            let trimmed = self.project.study.sweep_parameter.trim();
            if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
        } else if self.project.study.kind == StudyKind::FrequencyDomain {
            Some("频率 f [Hz]".to_owned())
        } else {
            None
        };
        self.active_solve_is_transient = self.project.study.kind == StudyKind::Transient;
        self.transient_playing = false;
        self.solving = true;
        self.solve_is_external = false;
        self.solve_started_at = Some(Instant::now());
        self.cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        self.solver_rx = Some(rx);
        let initial_mesh = if !self.mesh_stale && self.project.study.kind != StudyKind::Parametric {
            self.amr_mesh_override.clone()
        } else {
            None
        };
        let project = self.project.clone();
        let cancel = self.cancel.clone();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            run_study_with_mesh(project, initial_mesh, tx, cancel);
            ctx2.request_repaint();
        });
        self.invalidate_results();
        self.solve_scene_rev = self.scene_rev;
        let kind_label = self.project.physics.kind.label();
        let study_label = self.project.study.kind.label();
        self.push_log(
            LogLevel::Info,
            format!("开始内置有限元求解：{kind_label} · {study_label} · 网格预设“{}”", self.project.mesh.preset.label()),
        );
        ctx.request_repaint();
    }

    pub fn start_external_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        let command = self.project.external.command.trim().to_owned();
        if command.is_empty() {
            self.selection = Selection::Study;
            self.active_ribbon = RibbonTab::Study;
            self.push_log(
                LogLevel::Error,
                "尚未配置外部求解器命令。请在“设置 → 研究 → 外部求解器”中填写命令，例如：python external/example_solver.py {job}",
            );
            return;
        }
        if self.mesh.is_none() || self.mesh_stale {
            if !self.do_generate_mesh() {
                return;
            }
        }
        let mesh = match self.mesh.clone() {
            Some(m) => m,
            None => return,
        };
        let features = self.features.clone();
        let job_raw = PathBuf::from(self.project.external.job_path.trim());
        let abs_job = if job_raw.is_absolute() {
            job_raw
        } else {
            std::env::current_dir().unwrap_or_default().join(job_raw)
        };
        let result_path = match write_job_file(&self.project, &self.params, &mesh, &features, &abs_job) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("导出 job.json 失败: {e}"));
                return;
            }
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        match spawn_external_solver(
            &command,
            &abs_job,
            &result_path,
            mesh,
            features,
            self.project.physics.kind,
            tx,
            cancel.clone(),
        ) {
            Ok(()) => {
                self.begin_external_solve(rx, cancel, 0, self.project.study.kind == StudyKind::Transient);
                self.push_log(
                    LogLevel::Success,
                    format!("已导出 job.json: {}", abs_job.display()),
                );
                self.push_log(LogLevel::Info, format!("已启动外部求解器: {command}"));
                ctx.request_repaint();
            }
            Err(e) => self.push_log(LogLevel::Error, format!("启动外部求解器失败: {e}")),
        }
    }

    pub(super) fn begin_external_solve(
        &mut self,
        rx: Receiver<SolverMsg>,
        cancel: Arc<AtomicBool>,
        max_iter: u32,
        is_transient: bool,
    ) {
        self.cancel = cancel;
        self.solver_rx = Some(rx);
        self.solving = true;
        self.solve_is_external = true;
        self.solve_started_at = Some(Instant::now());
        self.active_solve_is_transient = is_transient;
        self.transient_playing = false;
        self.solution = None;
        self.sweep_plot.clear();
        self.live_convergence.clear();
        self.live_case = (0, 1);
        self.live_iter = 0;
        self.live_max_iter = max_iter;
        self.live_residual = 1.0;
        self.live_param_value = None;
        self.invalidate_results();
    }

    pub fn start_elmer_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        if self.toolchain_deploying == Some(crate::toolchain::ToolchainKind::Elmer) {
            self.push_log(LogLevel::Warn, "Elmer 便携工具链正在部署中，请等待部署完成后再启动求解");
            return;
        }
        let solver = match crate::sif::find_elmer_solver_with_override(&self.elmer_bin) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, e);
                return;
            }
        };
        if (self.mesh.is_none() || self.mesh_stale) && !self.do_generate_mesh() {
            return;
        }
        let Some(mesh) = self.mesh.clone() else { return };
        let features = self.features.clone();
        let dir_str = self.export_dir.trim();
        let raw_dir = PathBuf::from(if dir_str.is_empty() { "physiccraft_elmer" } else { dir_str });
        let abs_dir = if raw_dir.is_absolute() {
            raw_dir
        } else {
            std::env::current_dir().unwrap_or_default().join(raw_dir)
        };
        let elmer_options = match self.build_elmer_options() {
            Ok(opt) => opt,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("Elmer 配置无效: {e}"));
                return;
            }
        };
        let sif_path = match crate::sif::write_elmer_case_with_options(
            &self.project,
            &self.params,
            &mesh,
            &abs_dir,
            &elmer_options,
        ) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("导出 Elmer 案例失败: {e}"));
                return;
            }
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let elmer_is_transient = elmer_options.time.is_transient();
        match crate::sif::spawn_elmer_solver(
            &solver,
            &abs_dir,
            mesh,
            features,
            self.project.physics.kind,
            self.project.study.kind,
            elmer_options,
            tx,
            cancel.clone(),
        ) {
            Ok(()) => {
                self.begin_external_solve(rx, cancel, 1000, elmer_is_transient);
                self.push_log(
                    LogLevel::Success,
                    format!("已导出 Elmer 案例: {}", sif_path.display()),
                );
                self.push_log(LogLevel::Info, format!("已启动 ElmerSolver: {solver}"));
                ctx.request_repaint();
            }
            Err(e) => self.push_log(LogLevel::Error, format!("启动 ElmerSolver 失败: {e}")),
        }
    }

    pub fn start_calculix_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        let solver = match crate::calculix::find_calculix_solver(&self.calculix_bin) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, e);
                return;
            }
        };
        if (self.mesh.is_none() || self.mesh_stale) && !self.do_generate_mesh() {
            return;
        }
        let Some(mesh) = self.mesh.clone() else { return };
        let features = self.features.clone();
        let dir_str = self.calculix_dir.trim();
        let raw_dir = PathBuf::from(if dir_str.is_empty() {
            "physiccraft_calculix"
        } else {
            dir_str
        });
        let abs_dir = if raw_dir.is_absolute() {
            raw_dir
        } else {
            std::env::current_dir().unwrap_or_default().join(raw_dir)
        };
        let opts = crate::calculix::CalculixOptions {
            nlgeom: self.calculix_nlgeom,
            solver_path: self.calculix_bin.clone(),
        };
        let inp_path = match crate::calculix::write_calculix_case(
            &self.project,
            &self.params,
            &mesh,
            &abs_dir,
            &opts,
        ) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("导出 CalculiX 案例失败: {e}"));
                return;
            }
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        match crate::calculix::spawn_calculix_solver(
            &solver,
            &abs_dir,
            mesh,
            Arc::new(features),
            self.project.physics.kind,
            self.project.study.kind,
            self.project.mesh.element_order == crate::model::ElementOrder::QuadraticP2,
            tx,
            cancel.clone(),
        ) {
            Ok(()) => {
                self.begin_external_solve(rx, cancel, 100, self.project.study.kind == StudyKind::Transient);
                self.push_log(
                    LogLevel::Success,
                    format!("已导出 CalculiX 案例: {}", inp_path.display()),
                );
                self.push_log(LogLevel::Info, format!("已启动 CalculiX (ccx): {solver}"));
                ctx.request_repaint();
            }
            Err(e) => self.push_log(LogLevel::Error, format!("启动 CalculiX 失败: {e}")),
        }
    }

    pub fn start_openfoam_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        let solver_name = match crate::openfoam::openfoam_solver_name(
            self.project.physics.kind,
            self.project.study.kind,
        ) {
            Ok(n) => n,
            Err(e) => {
                self.push_log(LogLevel::Error, e);
                return;
            }
        };
        let solver_bin = match crate::openfoam::find_openfoam_solver(solver_name, &self.openfoam_bin) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, e);
                return;
            }
        };
        if (self.mesh.is_none() || self.mesh_stale) && !self.do_generate_mesh() {
            return;
        }
        let Some(mesh) = self.mesh.clone() else {
            return;
        };
        let features = Arc::new(self.features.clone());
        let raw_dir = self.openfoam_dir.trim();
        let dir_path = std::path::PathBuf::from(if raw_dir.is_empty() {
            "physiccraft_openfoam"
        } else {
            raw_dir
        });
        let abs_dir = if dir_path.is_absolute() {
            dir_path
        } else {
            std::env::current_dir().unwrap_or_default().join(dir_path)
        };
        let max_iter = self.openfoam_max_iter.trim().parse::<u32>().unwrap_or(400);
        let opts = crate::openfoam::OpenFoamOptions {
            turbulence: self.openfoam_turbulence,
            max_iterations: max_iter,
            bin_dir_override: self.openfoam_bin.clone(),
        };
        let summary = match crate::openfoam::write_openfoam_case(
            &self.project,
            &self.params,
            &mesh,
            &abs_dir,
            &opts,
        ) {
            Ok(s) => s,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("导出 OpenFOAM 案例失败: {e}"));
                return;
            }
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let is_transient = self.project.study.kind == StudyKind::Transient;
        match crate::openfoam::spawn_openfoam_solver(
            &solver_bin,
            &abs_dir,
            mesh,
            features,
            self.project.physics.kind,
            self.project.study.kind,
            summary.rho,
            summary.max_steps,
            tx,
            cancel.clone(),
        ) {
            Ok(()) => {
                self.begin_external_solve(rx, cancel, summary.max_steps, is_transient);
                self.push_log(
                    LogLevel::Success,
                    format!(
                        "已导出 OpenFOAM 案例 ({} 单元, {} 边界) 并启动 {}",
                        summary.n_cells, summary.n_patches, summary.solver_name
                    ),
                );
                ctx.request_repaint();
            }
            Err(e) => self.push_log(LogLevel::Error, format!("启动 OpenFOAM 失败: {e}")),
        }
    }

    pub fn action_export_job(&mut self) {
        if self.mesh.is_none() || self.mesh_stale {
            if !self.do_generate_mesh() {
                return;
            }
        }
        let Some(mesh) = self.mesh.clone() else { return };
        let job_raw = PathBuf::from(self.project.external.job_path.trim());
        let abs_job = if job_raw.is_absolute() {
            job_raw
        } else {
            std::env::current_dir().unwrap_or_default().join(job_raw)
        };
        match write_job_file(&self.project, &self.params, &mesh, &self.features, &abs_job) {
            Ok(result_path) => {
                self.push_log(LogLevel::Success, format!("已导出 job.json: {}", abs_job.display()));
                self.push_log(LogLevel::Info, format!("外部求解器应写入结果文件: {}", result_path.display()));
            }
            Err(e) => self.push_log(LogLevel::Error, format!("导出 job.json 失败: {e}")),
        }
    }

    pub fn action_cancel_solve(&mut self) {
        if self.solving {
            self.cancel.store(true, Ordering::Relaxed);
            self.push_log(LogLevel::Warn, "已请求取消求解…");
        }
    }

    pub fn action_import_mesh(&mut self) {
        if self.solving {
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_title("导入外部 3D 网格 (.msh / .stl)")
            .add_filter("3D 网格文件 (.msh, .stl)", &["msh", "stl"])
            .pick_file()
        else {
            return;
        };
        let path_str = path.to_string_lossy().into_owned();
        let prev = std::mem::replace(&mut self.project.mesh.imported_mesh_path, path_str.clone());
        if self.do_generate_mesh() {
            self.push_log(LogLevel::Success, format!("已导入外部网格: {path_str}"));
        } else {
            self.project.mesh.imported_mesh_path = prev;
        }
    }

    pub fn action_clear_imported_mesh(&mut self) {
        if self.solving || self.project.mesh.imported_mesh_path.is_empty() {
            return;
        }
        self.project_rev = self.project_rev.wrapping_add(1);
        self.gmsh_bnds_need_review = false;
        self.project.mesh.imported_mesh_path.clear();
        self.clear_mesh();
        self.amr_mesh_override = None;
        self.mesh_stale = true;
        self.solution = None;
        self.invalidate_results();
        self.push_log(LogLevel::Info, "已清除导入网格，恢复内置几何网格剖分。");
    }

    pub(super) fn poll_gmsh(&mut self, ctx: &egui::Context) {
        if !self.gmsh_running {
            return;
        }
        ctx.request_repaint();
        let finished = if let Some(rx) = &self.gmsh_rx {
            match rx.try_recv() {
                Ok(res) => Some(res),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some(Err("Gmsh 后台线程意外中断".to_owned()))
                }
            }
        } else {
            None
        };
        if let Some(res) = finished {
            self.gmsh_running = false;
            self.gmsh_rx = None;
            let was_cancelled = self.gmsh_cancel.load(Ordering::Relaxed);
            if was_cancelled {
                self.gmsh_log.push("已取消 Gmsh 网格划分，未修改当前网格。".to_owned());
                self.push_log(LogLevel::Info, "Gmsh 网格划分已取消");
                return;
            }
            if self.solving
                || self.project_rev != self.gmsh_launch_rev
                || self.current_mesh_sig() != self.gmsh_launch_mesh_sig
            {
                self.gmsh_log.push("当前工程或网格设置已变更，或正在求解，已丢弃过期的 Gmsh 网格结果。".to_owned());
                self.push_log(LogLevel::Warn, "Gmsh 网格划分完成但工程/网格设置已变更，已忽略过期结果");
                return;
            }
            match res {
                Ok((mesh, msh_path, logs)) => {
                    let n_nodes = mesh.nodes.len();
                    let n_tets = mesh.tets.len();
                    let n_bnds = mesh.boundaries.len();
                    if self.gmsh_launched_parametric {
                        let pairs = if self.project.geometry_finalization == crate::model::GeometryFinalization::FormAssembly {
                            Some(mesh.identity_pairs.clone())
                        } else {
                            None
                        };
                        self.history.apply_system_mutation(&mut self.project, |p| {
                            if let Some(ip) = &pairs {
                                p.sync_identity_pairs(ip.clone());
                            }
                            // Keep parametric geometry authoritative so subsequent geometry edits do not reload stale `.msh`
                            p.mesh.imported_mesh_path.clear();
                            p.resolve_named_selections(&mesh.topology, mesh.bbox, &self.params);
                        });
                    } else {
                        // CAD-imported Gmsh mesh changes the user's active mesh path (kept undoable).
                        self.project.mesh.imported_mesh_path = msh_path.to_string_lossy().into_owned();
                        self.project.sync_native_group_selections(&mesh.topology);
                        self.project.resolve_named_selections(&mesh.topology, mesh.bbox, &self.params);
                    }
                    let q_report = crate::mesh_quality::evaluate_mesh(&mesh);
                    self.set_mesh(mesh);
                    self.mesh_quality.set_report(q_report);
                    self.mesh_stale = false;
                    self.amr_mesh_override = None;
                    self.solution = None;
                    self.live_convergence.clear();
                    self.selected_boundary = None;
                    self.invalidate_results();
                    self.gmsh_log = logs;
                    self.gmsh_log.push(format!("已加载 Gmsh 网格: {n_nodes} 节点 / {n_tets} 四面体 / {n_bnds} 边界面组"));
                    self.push_log(
                        LogLevel::Success,
                        format!("Gmsh 网格划分完成并加载: {n_nodes} 节点 / {n_tets} 四面体"),
                    );
                    self.log_selection_warnings();
                    if let Some(reason) = self.format_invalid_boundary_reason(n_bnds as u32) {
                        self.gmsh_bnds_need_review = true;
                        let src_lbl = if self.gmsh_launched_parametric { "Gmsh 参数化网格" } else { "导入的 CAD 网格" };
                        let err_msg = format!(
                            "警告：{src_lbl}共有 {n_bnds} 个边界面组（1..={n_bnds}），但当前激活物理场存在{reason}；求解已暂时拦截，请修正或删除这些边界条件后再求解。"
                        );
                        self.gmsh_log.push(err_msg.clone());
                        self.push_log(LogLevel::Error, err_msg);
                    } else {
                        self.gmsh_bnds_need_review = false;
                        if self.gmsh_launched_parametric {
                            let warn_msg = format!(
                                "提示：Gmsh 网格已按特征角重新分组边界（共 {n_bnds} 个边界面组，编号 1..={n_bnds}），求解前请核对物理场边界条件编号。"
                            );
                            self.gmsh_log.push(warn_msg.clone());
                            self.push_log(LogLevel::Warn, warn_msg);
                        }
                    }
                }
                Err(e) => {
                    self.gmsh_log = vec![format!("网格划分失败: {e}")];
                    self.push_log(LogLevel::Error, format!("Gmsh 网格划分失败: {e}"));
                }
            }
        }
    }

    pub(super) fn poll_solver(&mut self, ctx: &egui::Context) {
        loop {
            let msg = match self.solver_rx.as_ref() {
                Some(rx) => match rx.try_recv() {
                    Ok(m) => Some(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => None,
                },
                None => break,
            };
            match msg {
                Some(m) => self.handle_solver_msg(m, ctx),
                None => {
                    self.solver_rx = None;
                    if self.solving {
                        self.solving = false;
                        self.push_log(LogLevel::Warn, "求解线程已结束");
                    }
                    break;
                }
            }
        }
        if self.solving {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }

    pub(super) fn handle_solver_msg(&mut self, msg: SolverMsg, ctx: &egui::Context) {
        match msg {
            SolverMsg::Log(text) => self.push_log(LogLevel::Info, text),
            SolverMsg::Progress { case, case_count, iter, max_iter, residual, rel_residual, param_value } => {
                if iter == 0 || self.live_case.0 != case {
                    self.live_convergence.clear();
                }
                self.live_case = (case, case_count);
                self.live_iter = iter;
                self.live_max_iter = max_iter;
                self.live_residual = rel_residual;
                self.live_param_value = param_value;
                self.live_convergence.push(ConvergencePoint { iter, residual, rel_residual });
                if self.live_convergence.len() > 20_000 {
                    let drop_n = self.live_convergence.len() - 20_000;
                    self.live_convergence.drain(0..drop_n);
                }
            }
            SolverMsg::CaseDone { index, solution } => {
                let external = solution.stats.external;
                let sweep_param = if external { None } else { self.active_solve_sweep_param.clone() };
                let is_transient = self.active_solve_is_transient;
                let mut sol = self.solution.take().unwrap_or(SolutionData {
                    generation: 0,
                    cases: Vec::new(),
                    physics: solution.physics,
                    active_case: 0,
                    external,
                    sweep_parameter: sweep_param.clone(),
                    is_transient,
                });
                if sol.external != external || (external && index == 0) {
                    sol = SolutionData {
                        generation: 0,
                        cases: Vec::new(),
                        physics: solution.physics,
                        active_case: 0,
                        external,
                        sweep_parameter: sweep_param.clone(),
                        is_transient,
                    };
                }
                sol.generation = next_solution_gen();
                sol.sweep_parameter = sweep_param;
                sol.is_transient = is_transient;
                if sol.cases.len() <= index {
                    sol.cases.resize(index + 1, solution.clone());
                }
                sol.cases[index] = solution.clone();
                sol.active_case = index;
                self.clear_click_eval_history();
                sol.physics = solution.physics;
                sol.external = external;
                let case_count = sol.cases.len();
                self.solution = Some(sol);
                self.clear_click_eval_history();
                let is_sweep = self.active_solve_sweep_param.is_some() || solution.param_value.is_some();
                let current_non_sweep = !is_sweep && self.scene_rev == self.solve_scene_rev;
                let sync_pairs = if external || case_count <= 1 {
                    let pairs = if !external && current_non_sweep {
                        Some(solution.mesh.identity_pairs.clone())
                    } else {
                        None
                    };
                    self.set_mesh(solution.mesh.clone());
                    self.mesh_stale = false;
                    pairs
                } else {
                    None
                };
                let clear_secondary = solution.result.secondary_values.is_none();
                let rebind_mesh = if (external || case_count <= 1) && current_non_sweep {
                    Some(solution.mesh.clone())
                } else {
                    None
                };
                self.history.apply_system_mutation(&mut self.project, |p| {
                    if let Some(ip) = &sync_pairs {
                        p.sync_identity_pairs(ip.clone());
                    }
                    if let Some(m) = &rebind_mesh {
                        p.resolve_named_selections(&m.topology, m.bbox, &self.params);
                    }
                    p.results.set_legacy_case(index);
                    if p.results.plot_quantity == PlotQuantity::ElectricPotential && clear_secondary {
                        p.results.plot_quantity = PlotQuantity::Primary;
                    }
                    if p.results.mode == DisplayMode::Geometry {
                        p.results.mode = DisplayMode::SurfaceContour;
                    }
                });
                if rebind_mesh.is_some() {
                    self.log_selection_warnings();
                }
                self.invalidate_results();
                if self.screenshot.is_some() && !external {
                    self.selection = Selection::Results(if self.project.results.mode == DisplayMode::SliceContour {
                        ResultView::Slice
                    } else {
                        ResultView::Surface
                    });
                    self.active_ribbon = RibbonTab::Results;
                }
            }
            SolverMsg::Finished { cases } => {
                self.solving = false;
                self.solve_is_external = false;
                self.solver_rx = None;
                if cases > 1 {
                    let is_transient = self.solution.as_ref().map(|s| s.is_transient).unwrap_or(false);
                    if is_transient {
                        let steps = cases.saturating_sub(1);
                        self.push_log(
                            LogLevel::Success,
                            format!("瞬态求解完成：共 {steps} 个时间步（{cases} 个时间点）。可在“结果 → 表面云图”中播放或切换时间步，或在“剖线 / 扫描图”查看随时间演化曲线。"),
                        );
                    } else {
                        self.push_log(
                            LogLevel::Success,
                            format!("参数扫描完成：共 {cases} 个工况。在“结果 → 表面云图”中切换工况，或在“剖线 / 扫描图”查看最大值随参数变化曲线。"),
                        );
                    }
                } else {
                    self.push_log(LogLevel::Success, "求解流程完成。已切换到结果云图，可在“结果”设置中调整色带、剖切与探针。");
                }
            }
            SolverMsg::Failed { message } => {
                self.solving = false;
                self.solve_is_external = false;
                self.solver_rx = None;
                self.push_log(LogLevel::Error, format!("求解失败：{message}"));
            }
            SolverMsg::Cancelled => {
                self.solving = false;
                self.solve_is_external = false;
                self.solver_rx = None;
                self.push_log(LogLevel::Warn, "求解已取消");
            }
        }
        ctx.request_repaint();
    }

    // -----------------------------------------------------------------------
    // Screenshot support
    // -----------------------------------------------------------------------

    pub fn action_amr_refine_now(&mut self) {
        let Some(case) = self.active_case().cloned() else {
            self.push_log(LogLevel::Warn, "请先完成一次求解后再执行自适应网格加密 (AMR)".to_owned());
            return;
        };
        let indicators = crate::amr::compute_element_error_indicators(&case.mesh, &case.result);
        match crate::amr::refine_mesh_adaptive(
            &case.mesh,
            &indicators,
            self.project.mesh.amr_refine_fraction,
            100_000,
        ) {
            Ok((refined, stats)) => {
                self.project.resolve_named_selections(&refined.topology, refined.bbox, &self.params);
                let q_report = crate::mesh_quality::evaluate_mesh(&refined);
                self.set_mesh(refined.clone());
                self.mesh_quality.set_report(q_report);
                self.amr_mesh_override = Some(refined);
                self.solution = None;
                self.mesh_stale = false;
                self.invalidate_results();
                self.push_log(
                    LogLevel::Success,
                    format!(
                        "AMR 自适应加密完成：标记 {} 个高误差单元，四面体 {} → {}，节点 {} → {}，最大误差指示子 {:.3e}（可重新点击计算）",
                        stats.marked_tets,
                        stats.tets_before,
                        stats.tets_after,
                        stats.nodes_before,
                        stats.nodes_after,
                        stats.max_indicator
                    ),
                );
                self.log_selection_warnings();
            }
            Err(e) => {
                self.push_log(LogLevel::Warn, format!("AMR 加密未执行：{e}"));
            }
        }
    }

    pub fn start_frame_export(&mut self) {
        let Some(sol) = self.solution.as_ref() else {
            self.push_log(LogLevel::Warn, "当前无求解结果可导出动画帧".to_owned());
            return;
        };
        let Some(dir) = rfd::FileDialog::new()
            .set_title("选择动画 PNG 帧序列输出目录")
            .pick_folder()
        else {
            return;
        };
        let has_disp = self
            .active_case()
            .map(|c| c.result.displacement.is_some())
            .unwrap_or(false);
        let phase_mode = has_disp
            && (sol.cases.len() <= 1
                || self.deform_anim_active
                || self.deform_anim_playing
                || matches!(
                    self.project.study.kind,
                    StudyKind::Eigenfrequency | StudyKind::LinearBuckling
                ));
        let total_frames = if phase_mode { 24 } else { sol.cases.len() };
        if total_frames == 0 {
            return;
        }
        let mut out_dir = dir.join("anim_001");
        for idx in 1u32..=9999 {
            let candidate = dir.join(format!("anim_{idx:03}"));
            if !candidate.exists() {
                out_dir = candidate;
                break;
            }
        }
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            self.push_log(LogLevel::Error, format!("无法创建动画输出目录 {}: {e}", out_dir.display()));
            return;
        }
        self.transient_playing = false;
        self.deform_anim_playing = false;
        if phase_mode {
            self.project.results.deform_enabled = true;
            self.deform_anim_active = true;
            self.deform_anim_phase = 0.0;
            self.deform_anim_case_ptr = self
                .active_case()
                .map_or(0, |c| Arc::as_ptr(c) as usize);
            self.scene_rev = self.scene_rev.wrapping_add(1);
        } else if let Some(s) = &mut self.solution {
            s.active_case = 0;
                self.clear_click_eval_history();
            self.history.apply_system_mutation(&mut self.project, |p| {
                p.results.set_legacy_case(0);
            });
            self.invalidate_results();
        }
        self.frame_export = Some(FrameExportState {
            dir: out_dir.clone(),
            total_frames,
            current_frame: 0,
            phase_mode,
            wait_frames: 0,
            requested: false,
        });
        self.push_log(
            LogLevel::Info,
            format!("开始导出 {} 帧 PNG 动画序列至 {}", total_frames, out_dir.display()),
        );
    }

    pub(super) fn frame_export_tick(&mut self, ctx: &egui::Context) {
        let mut finished_msg: Option<(LogLevel, String)> = None;
        let mut advance_to: Option<(usize, bool)> = None;
        {
            let Some(fe) = self.frame_export.as_mut() else { return };
            if !fe.requested {
                fe.wait_frames += 1;
                if fe.wait_frames >= 2 {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
                    fe.requested = true;
                }
            } else {
                let mut image: Option<Arc<egui::ColorImage>> = None;
                ctx.input(|i| {
                    for ev in &i.events {
                        if let egui::Event::Screenshot { image: img, .. } = ev {
                            image = Some(img.clone());
                        }
                    }
                });
                if let Some(img) = image {
                    let path = fe.dir.join(format!("frame_{:03}.png", fe.current_frame));
                    if let Err(e) = save_png(&path, &img) {
                        finished_msg = Some((LogLevel::Error, format!("帧导出失败: {e}")));
                    } else {
                        fe.current_frame += 1;
                        if fe.current_frame >= fe.total_frames {
                            finished_msg = Some((
                                LogLevel::Success,
                                format!(
                                    "已成功导出 {} 帧 PNG 序列至 {}",
                                    fe.total_frames,
                                    fe.dir.display()
                                ),
                            ));
                        } else {
                            fe.requested = false;
                            fe.wait_frames = 0;
                            advance_to = Some((fe.current_frame, fe.phase_mode));
                        }
                    }
                }
            }
        }
        if let Some((idx, phase_mode)) = advance_to {
            if phase_mode {
                let total = self.frame_export.as_ref().map(|f| f.total_frames).unwrap_or(24).max(1);
                self.deform_anim_phase = (idx as f32 / total as f32) * std::f32::consts::TAU;
                self.scene_rev = self.scene_rev.wrapping_add(1);
            } else if let Some(sol) = &mut self.solution {
                let target_case = idx.min(sol.cases.len().saturating_sub(1));
                sol.active_case = target_case;
                self.clear_click_eval_history();
                self.history.apply_system_mutation(&mut self.project, |p| {
                    p.results.set_legacy_case(target_case);
                });
                self.invalidate_results();
            }
        }
        if let Some((lvl, msg)) = finished_msg {
            self.frame_export = None;
            self.push_log(lvl, msg);
        }
    }

    pub(super) fn screenshot_tick(&mut self, ctx: &egui::Context) {
        let mut log: Option<(LogLevel, String)> = None;
        let mut close_now = false;
        {
            let Some(ss) = self.screenshot.as_mut() else { return };
            ss.frame += 1;
            if !ss.saved {
                let mut image: Option<Arc<egui::ColorImage>> = None;
                ctx.input(|i| {
                    for ev in &i.events {
                        if let egui::Event::Screenshot { image: img, .. } = ev {
                            image = Some(img.clone());
                        }
                    }
                });
                if let Some(img) = image {
                    match save_png(&ss.path, &img) {
                        Ok(()) => log = Some((LogLevel::Success, format!("截图已保存: {}", ss.path.display()))),
                        Err(e) => log = Some((LogLevel::Error, format!("截图保存失败: {e}"))),
                    }
                    ss.saved = true;
                    ss.saved_at = ss.frame;
                }
            }
            if ss.saved {
                if ss.frame >= ss.saved_at + 3 {
                    close_now = true;
                }
            } else {
                let request_frame = if self.solving { 124 } else { 104 };
                let can_request = ss.frame >= request_frame
                    && ss.last_request.map(|last| ss.frame >= last + 10).unwrap_or(true);
                if can_request {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
                    ss.last_request = Some(ss.frame);
                }
                if ss.frame > 180 {
                    log = Some((LogLevel::Error, "截图超时：窗口未在预期帧数内返回画面".to_owned()));
                    ss.saved = true;
                    ss.saved_at = ss.frame;
                }
            }
        }
        if let Some((level, text)) = log {
            self.push_log(level, text);
        }
        if close_now {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

pub(super) fn save_png(path: &std::path::Path, image: &egui::ColorImage) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("无法创建目录: {e}"))?;
        }
    }
    let (w, h) = (image.size[0], image.size[1]);
    let mut raw = Vec::with_capacity(w * h * 4);
    for px in &image.pixels {
        raw.extend_from_slice(&px.to_array());
    }
    image::save_buffer_with_format(
        path,
        &raw,
        w as u32,
        h as u32,
        image::ExtendedColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("{e}"))
}
