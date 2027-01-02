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
        if self.frame_export.is_some() {
            self.push_log(LogLevel::Warn, "正在导出动画，请等待完成或先取消后再重新划分网格");
            return false;
        }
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
        if self.frame_export.is_some() {
            self.push_log(LogLevel::Warn, "正在导出动画，请等待完成或先取消后再求解");
            return;
        }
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
            let label = crate::model::sweep_summary_label(&self.project.study);
            if label == "未选择" { None } else { Some(label) }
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
        if self.frame_export.is_some() {
            self.push_log(LogLevel::Warn, "正在导出动画，请等待完成或先取消后再求解");
            return;
        }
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
        if self.frame_export.is_some() {
            self.push_log(LogLevel::Warn, "正在导出动画，请等待完成或先取消后再求解");
            return;
        }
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
        if self.project.study.kind == StudyKind::Parametric {
            self.push_log(
                LogLevel::Error,
                "GUI 暂不支持 Elmer 外部参数化多工况扫描；请切换至内置求解器，或使用 CLI（physiccraft solve --backend elmer）执行多参数扫描",
            );
            return;
        }
        if let Err(msg) = crate::external::validate_external_backend_preflight(
            crate::external::ExternalBackend::Elmer,
            &self.project,
        ) {
            self.push_log(LogLevel::Error, msg);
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
        if self.frame_export.is_some() {
            self.push_log(LogLevel::Warn, "正在导出动画，请等待完成或先取消后再求解");
            return;
        }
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
        if self.project.study.kind == StudyKind::Parametric {
            self.push_log(
                LogLevel::Error,
                "GUI 暂不支持 CalculiX 外部参数化多工况扫描；请切换至内置求解器，或使用 CLI（physiccraft solve --backend calculix）执行多参数扫描",
            );
            return;
        }
        if let Err(msg) = crate::external::validate_external_backend_preflight(
            crate::external::ExternalBackend::CalculiX,
            &self.project,
        ) {
            self.push_log(LogLevel::Error, msg);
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
        if self.frame_export.is_some() {
            self.push_log(LogLevel::Warn, "正在导出动画，请等待完成或先取消后再求解");
            return;
        }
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
        if self.project.study.kind == StudyKind::Parametric {
            self.push_log(
                LogLevel::Error,
                "GUI 暂不支持 OpenFOAM 外部参数化多工况扫描；请切换至内置求解器，或使用 CLI（physiccraft solve --backend openfoam）执行多参数扫描",
            );
            return;
        }
        if let Err(msg) = crate::external::validate_external_backend_preflight(
            crate::external::ExternalBackend::OpenFoam,
            &self.project,
        ) {
            self.push_log(LogLevel::Error, msg);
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
        if self.solving || self.frame_export.is_some() {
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
        if self.solving || self.frame_export.is_some() || self.project.mesh.imported_mesh_path.is_empty() {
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
                let sweep_param = if external && solution.param_values.is_empty() {
                    None
                } else {
                    self.active_solve_sweep_param.clone()
                };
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
                let mut step_last_cases: Vec<(usize, String, usize)> = Vec::new();
                if let Some(ref sol) = self.solution {
                    for (ci, c) in sol.cases.iter().enumerate() {
                        if let Some(si) = c.step_index {
                            let label = c
                                .step_label
                                .clone()
                                .unwrap_or_else(|| format!("步骤 {}", si + 1));
                            if let Some(entry) = step_last_cases.iter_mut().find(|(idx, _, _)| *idx == si) {
                                entry.2 = ci;
                            } else {
                                step_last_cases.push((si, label, ci));
                            }
                        }
                    }
                }
                let is_multi_step = !step_last_cases.is_empty();
                self.history.apply_system_mutation(&mut self.project, |p| {
                    p.sync_step_datasets(&step_last_cases);
                });
                self.invalidate_results();
                if is_multi_step {
                    let ds_list: Vec<String> = step_last_cases
                        .iter()
                        .map(|(si, lbl, _)| format!("dset_step{}({})", si + 1, lbl))
                        .collect();
                    self.push_log(
                        LogLevel::Success,
                        format!(
                            "多研究步求解完成：共 {} 个研究步、{} 个工况；已注册分步数据集：{}（dset1 已绑定末步）",
                            step_last_cases.len(),
                            cases,
                            ds_list.join("、")
                        ),
                    );
                } else if cases > 1 {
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
                self.history.apply_system_mutation(&mut self.project, |p| {
                    p.sync_step_datasets(&[]);
                });
                self.invalidate_results();
                self.push_log(LogLevel::Error, format!("求解失败：{message}"));
            }
            SolverMsg::Cancelled => {
                self.solving = false;
                self.solve_is_external = false;
                self.solver_rx = None;
                self.history.apply_system_mutation(&mut self.project, |p| {
                    p.sync_step_datasets(&[]);
                });
                self.invalidate_results();
                self.push_log(LogLevel::Warn, "求解已取消");
            }
        }
        ctx.request_repaint();
    }

    // -----------------------------------------------------------------------
    // Screenshot support
    // -----------------------------------------------------------------------

    pub fn action_amr_refine_now(&mut self) {
        if self.frame_export.is_some() {
            self.push_log(LogLevel::Warn, "正在导出动画，请等待完成或先取消后再执行 AMR 加密".to_owned());
            return;
        }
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

    pub fn animation_source_availability(&self) -> Option<crate::results::AnimationSourceAvailability> {
        let sol = self.solution.as_ref()?;
        let has_disp = self
            .active_case()
            .map(|c| c.result.displacement.is_some())
            .unwrap_or(false);
        Some(crate::results::AnimationSourceAvailability::from_solution(
            self.project.study.kind,
            sol.is_transient,
            sol.cases.len(),
            has_disp,
        ))
    }

    pub fn abort_frame_export_discard(&mut self) {
        if let Some(mut fe) = self.frame_export.take() {
            if let Some(writer) = fe.writer.take() {
                writer.abort();
            }
        }
    }

    fn restore_frame_export_state(
        &mut self,
        restore: FrameExportRestoreState,
        expected_solution_gen: u64,
        switched_cases: bool,
    ) {
        let same_solution = self
            .solution
            .as_ref()
            .map(|s| s.generation)
            == Some(expected_solution_gen);
        if same_solution && switched_cases {
            if let Some(sol) = &mut self.solution {
                if !sol.cases.is_empty() {
                    sol.active_case = restore.active_case.min(sol.cases.len() - 1);
                }
            }
        }
        self.history.apply_system_mutation(&mut self.project, |p| {
            if switched_cases {
                p.results
                    .restore_legacy_and_dset1_case(restore.legacy_case, restore.dset1_case);
            }
            p.results.deform_enabled = restore.deform_enabled;
        });
        self.deform_anim_active = restore.deform_anim_active;
        self.deform_anim_playing = restore.deform_anim_playing;
        self.deform_anim_phase = restore.deform_anim_phase;
        self.deform_anim_case_ptr = restore.deform_anim_case_ptr;
        self.transient_playing = restore.transient_playing;
        if !same_solution {
            self.clear_click_eval_history();
        } else if switched_cases {
            self.active_click_eval = restore.active_click_eval;
            self.click_eval_history = restore.click_eval_history;
        }
        self.invalidate_results();
        self.scene_rev = self.scene_rev.wrapping_add(1);
    }

    pub fn cancel_frame_export(&mut self) {
        let Some(mut fe) = self.frame_export.take() else {
            return;
        };
        if let Some(writer) = fe.writer.take() {
            writer.abort();
        }
        let done = fe.current_frame;
        let total = fe.total_frames;
        let path = fe.output_path.clone();
        let switched = fe.source != crate::model::AnimationFrameSource::HarmonicPhase;
        self.restore_frame_export_state(fe.restore, fe.solution_generation, switched);
        self.push_log(
            LogLevel::Warn,
            format!(
                "已取消动画导出（已完成 {done}/{total} 帧），已清理临时文件并恢复视口状态（目标：{}）",
                path.display()
            ),
        );
    }

    fn open_animation_writer_from_dialog(
        &mut self,
        cfg: &crate::model::AnimationExportConfig,
    ) -> Option<(PathBuf, crate::results::AnimationWriter)> {
        match cfg.format {
            crate::model::AnimationFormat::Gif => {
                let mut file = rfd::FileDialog::new()
                    .set_title("导出原生 GIF 动画")
                    .add_filter("GIF 动画 (.gif)", &["gif"])
                    .set_file_name("animation.gif")
                    .save_file()?;
                if file.extension().is_none() {
                    file.set_extension("gif");
                }
                match crate::results::AnimationWriter::new_gif(
                    file.clone(),
                    cfg.fps,
                    cfg.loop_count,
                    cfg.resolution_scale,
                ) {
                    Ok(w) => Some((file, w)),
                    Err(e) => {
                        self.push_log(LogLevel::Error, format!("初始化动画写入器失败：{e}"));
                        None
                    }
                }
            }
            crate::model::AnimationFormat::PngSequence => {
                let dir = rfd::FileDialog::new()
                    .set_title("选择动画 PNG 帧序列输出目录")
                    .pick_folder()?;
                for idx in 1u32..=9999 {
                    let candidate = dir.join(format!("anim_{idx:03}"));
                    match crate::results::AnimationWriter::new_png_sequence(
                        candidate.clone(),
                        cfg.resolution_scale,
                    ) {
                        Ok(w) => return Some((candidate, w)),
                        Err(_) if candidate.exists() => continue,
                        Err(e) => {
                            self.push_log(LogLevel::Error, format!("初始化动画写入器失败：{e}"));
                            return None;
                        }
                    }
                }
                let fallback = dir.join(format!("anim_{}", std::process::id()));
                match crate::results::AnimationWriter::new_png_sequence(
                    fallback.clone(),
                    cfg.resolution_scale,
                ) {
                    Ok(w) => Some((fallback, w)),
                    Err(e) => {
                        self.push_log(
                            LogLevel::Error,
                            format!("目标目录下动画序列目录已满或无法创建：{e}"),
                        );
                        None
                    }
                }
            }
        }
    }

    pub fn start_frame_export(&mut self, auto_fallback_source: bool) {
        if self.frame_export.is_some() {
            self.push_log(LogLevel::Warn, "已有动画导出任务正在进行中".to_owned());
            return;
        }
        if self.solving || self.gmsh_running {
            self.push_log(
                LogLevel::Warn,
                "当前正在求解或划分网格，请等待完成后再导出动画".to_owned(),
            );
            return;
        }
        if !self.solution_active() {
            self.push_log(
                LogLevel::Warn,
                "当前视口未显示求解结果（如处于几何模式），请先切换到结果显示后再导出动画".to_owned(),
            );
            return;
        }
        let Some(sol) = self.solution.as_ref() else {
            self.push_log(LogLevel::Warn, "当前无求解结果可导出动画".to_owned());
            return;
        };
        let active = self.active_case();
        let has_disp = active.map(|c| c.result.displacement.is_some()).unwrap_or(false);
        let active_case_ptr = active.map_or(0, |c| Arc::as_ptr(c) as usize);
        let (is_transient, case_count, active_case_idx, solution_generation) =
            (sol.is_transient, sol.cases.len(), sol.active_case, sol.generation);

        let mut cfg = self.project.results.animation.clone();
        cfg.sanitize();
        let avail = crate::results::AnimationSourceAvailability::from_solution(
            self.project.study.kind,
            is_transient,
            case_count,
            has_disp,
        );
        if auto_fallback_source && !avail.is_supported(cfg.source) {
            if let Some(best) = avail.preferred_source(self.project.study.kind) {
                cfg.source = best;
            }
        }
        let plan = match crate::results::resolve_animation_frame_plan(
            &cfg,
            self.project.study.kind,
            is_transient,
            case_count,
            has_disp,
        ) {
            Ok(plan) => plan,
            Err(e) => {
                self.push_log(LogLevel::Warn, format!("无法启动动画导出：{e}"));
                return;
            }
        };

        let Some((output_path, writer)) = self.open_animation_writer_from_dialog(&cfg) else {
            return;
        };

        let restore = FrameExportRestoreState {
            active_case: active_case_idx,
            legacy_case: self.project.results.active_case,
            dset1_case: self.project.results.dset1_case_index(),
            deform_enabled: self.project.results.deform_enabled,
            deform_anim_active: self.deform_anim_active,
            deform_anim_playing: self.deform_anim_playing,
            deform_anim_phase: self.deform_anim_phase,
            deform_anim_case_ptr: self.deform_anim_case_ptr,
            transient_playing: self.transient_playing,
            active_click_eval: self.active_click_eval.clone(),
            click_eval_history: self.click_eval_history.clone(),
        };

        self.transient_playing = false;
        self.deform_anim_playing = false;
        self.position_export_frame(0, plan.source, plan.total_frames, active_case_ptr);

        self.frame_export = Some(FrameExportState {
            config: cfg.clone(),
            source: plan.source,
            solution_generation,
            output_path: output_path.clone(),
            writer: Some(writer),
            total_frames: plan.total_frames,
            current_frame: 0,
            wait_frames: 0,
            requested: false,
            restore,
        });
        self.push_log(
            LogLevel::Info,
            format!(
                "开始导出 {}（帧源：{}，共 {} 帧，分辨率倍率 {:.2}x）至 {}",
                cfg.format.label(),
                plan.source.label(),
                plan.total_frames,
                cfg.resolution_scale,
                output_path.display()
            ),
        );
    }

    fn position_export_frame(
        &mut self,
        idx: usize,
        source: crate::model::AnimationFrameSource,
        total: usize,
        active_case_ptr: usize,
    ) {
        match source {
            crate::model::AnimationFrameSource::HarmonicPhase => {
                if idx == 0 {
                    self.history.apply_system_mutation(&mut self.project, |p| {
                        p.results.deform_enabled = true;
                    });
                    self.deform_anim_active = true;
                    self.deform_anim_case_ptr = active_case_ptr;
                }
                self.deform_anim_phase =
                    (idx as f32 / total.max(1) as f32) * std::f32::consts::TAU;
                self.scene_rev = self.scene_rev.wrapping_add(1);
            }
            crate::model::AnimationFrameSource::TransientSteps
            | crate::model::AnimationFrameSource::ParametricSweep => {
                if idx == 0 {
                    self.deform_anim_active = false;
                    self.deform_anim_phase = 0.0;
                    self.deform_anim_case_ptr = 0;
                }
                if let Some(sol) = &mut self.solution {
                    let target_case = idx.min(sol.cases.len().saturating_sub(1));
                    sol.active_case = target_case;
                    self.clear_click_eval_history();
                    self.history.apply_system_mutation(&mut self.project, |p| {
                        p.results.set_legacy_case(target_case);
                    });
                    self.invalidate_results();
                }
            }
        }
    }

    fn finalize_frame_export(&mut self, ok: bool, err_msg: Option<String>) {
        let Some(mut fe) = self.frame_export.take() else {
            return;
        };
        let (lvl, msg) = if ok {
            match fe.writer.take() {
                Some(writer) => match writer.finish() {
                    Ok(summary) => (
                        LogLevel::Success,
                        format!(
                            "已成功导出 {}（{} 帧，{}×{}）至 {}",
                            summary.format.label(),
                            summary.frames_written,
                            summary.width,
                            summary.height,
                            summary.output_path.display()
                        ),
                    ),
                    Err(e) => (LogLevel::Error, format!("动画封装/落盘失败：{e}")),
                },
                None => (LogLevel::Error, "动画写入器缺失，导出失败".to_owned()),
            }
        } else {
            if let Some(writer) = fe.writer.take() {
                writer.abort();
            }
            (
                LogLevel::Error,
                format!(
                    "动画帧导出失败：{}（已清理临时文件）",
                    err_msg.unwrap_or_else(|| "未知错误".to_owned())
                ),
            )
        };
        let switched = fe.source != crate::model::AnimationFrameSource::HarmonicPhase;
        self.restore_frame_export_state(fe.restore, fe.solution_generation, switched);
        self.push_log(lvl, msg);
    }

    fn crop_screenshot_to_viewport(
        img: &egui::ColorImage,
        viewport_rect: Option<egui::Rect>,
        ppp: f32,
    ) -> Result<crate::results::RgbaFrame, String> {
        let rect = viewport_rect
            .ok_or_else(|| "3D 图形视口当前不可见，已中止导出以避免截取无关面板".to_owned())?;
        let raw_rgba: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
        let full = crate::results::RgbaFrame::new(img.size[0] as u32, img.size[1] as u32, raw_rgba)?;
        let x = (rect.min.x * ppp).floor().max(0.0) as u32;
        let y = (rect.min.y * ppp).floor().max(0.0) as u32;
        let w = (rect.width() * ppp).round().max(1.0) as u32;
        let h = (rect.height() * ppp).round().max(1.0) as u32;
        full.crop(x, y, w, h)
    }

    pub(super) fn frame_export_tick(&mut self, ctx: &egui::Context) {
        let expected_gen = self.frame_export.as_ref().map(|f| f.solution_generation);
        let cur_gen = self.solution.as_ref().map(|s| s.generation);
        if expected_gen.is_some() && cur_gen != expected_gen {
            self.finalize_frame_export(
                false,
                Some("源求解结果在导出期间发生变化或被清空，已中止导出".to_owned()),
            );
            return;
        }
        if !self.solution_active() {
            self.finalize_frame_export(
                false,
                Some("视口在导出期间已切换离开结果显示（如几何模式），已中止导出".to_owned()),
            );
            return;
        }

        let viewport_rect = self.last_viewport_rect;
        let ppp = ctx.pixels_per_point();
        let mut finalize_outcome: Option<(bool, Option<String>)> = None;
        let mut advance_to: Option<(usize, crate::model::AnimationFrameSource, usize)> = None;

        if let Some(fe) = self.frame_export.as_mut() {
            if !fe.requested {
                fe.wait_frames += 1;
                if fe.wait_frames >= 2 && viewport_rect.is_some() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
                        egui::UserData::default(),
                    ));
                    fe.requested = true;
                    fe.wait_frames = 0;
                } else if fe.wait_frames >= 30 {
                    finalize_outcome = Some((
                        false,
                        Some("3D 图形视口当前不可见（请保持“图形”标签页打开后重试）".to_owned()),
                    ));
                }
            } else {
                let image = ctx.input(|i| {
                    i.events.iter().rev().find_map(|ev| match ev {
                        egui::Event::Screenshot { image, .. } => Some(image.clone()),
                        _ => None,
                    })
                });
                if let Some(img) = image {
                    let res = Self::crop_screenshot_to_viewport(&img, viewport_rect, ppp).and_then(
                        |frame| {
                            fe.writer
                                .as_mut()
                                .ok_or_else(|| "动画写入器已关闭".to_owned())?
                                .push_frame(&frame)
                        },
                    );
                    match res {
                        Err(e) => finalize_outcome = Some((false, Some(e))),
                        Ok(_) => {
                            fe.current_frame += 1;
                            if fe.current_frame >= fe.total_frames {
                                finalize_outcome = Some((true, None));
                            } else {
                                fe.requested = false;
                                fe.wait_frames = 0;
                                advance_to = Some((fe.current_frame, fe.source, fe.total_frames));
                            }
                        }
                    }
                } else {
                    fe.wait_frames += 1;
                    if fe.wait_frames >= 180 {
                        finalize_outcome = Some((
                            false,
                            Some("等待视口截图返回超时（窗口可能最小化或事件丢失），已中止导出".to_owned()),
                        ));
                    }
                }
            }
        }

        if let Some((idx, source, total)) = advance_to {
            self.position_export_frame(idx, source, total, 0);
        }
        if let Some((ok, err_msg)) = finalize_outcome {
            self.finalize_frame_export(ok, err_msg);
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
