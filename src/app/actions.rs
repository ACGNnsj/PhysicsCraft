//! Project, geometry, material, and physics user actions for WorkbenchApp.

use super::*;

impl WorkbenchApp {
    pub fn load_project(&mut self, mut project: Project, path: Option<PathBuf>) {
        self.cancel_background();
        self.project_rev = self.project_rev.wrapping_add(1);
        self.gmsh_bnds_need_review = false;
        project.results.active_case = 0;
        project.results.ensure_defaults();
        self.project = project;
        self.project_path = path;
        self.clear_mesh();
            self.amr_mesh_override = None;
        self.mesh_stale = false;
        self.solution = None;
        self.features.clear();
        self.preview = None;
        self.params.clear();
        self.param_evals.clear();
        self.geometry_error = None;
        self.selected_boundary = None;
        self.selected_domain = None;
        self.picked_entities.clear();
        self.hovered_entity = None;
        self.target_ns_idx = 0;
        self.new_ns_name.clear();
        self.live_convergence.clear();
        self.sweep_plot.clear();
        self.dataset_eval_cache = None;
        self.derived_eval_cache = None;
        self.plot_eval_error = None;
        self.filter_eval_error = None;
        self.sample_eval_error = None;
        self.clear_click_eval_history();
        self.active_solve_sweep_param = None;
        self.solving = false;
        self.solve_is_external = false;
        self.abort_frame_export_discard();
        self.expanded = default_expanded();
        self.selection = Selection::Parameters;
        self.active_ribbon = RibbonTab::Home;
        self.camera = OrbitCamera::default();
        self.recompute_model(true);
        self.fit_view();
        self.invalidate_results();
        self.history.reset(&self.project);
    }

    pub fn action_new_project(&mut self) {
        self.load_project(Project::blank(), None);
        self.push_log(LogLevel::Success, "已新建空白工程（金属块稳态传热）");
    }

    pub fn action_load_demo(&mut self) {
        self.load_project(Project::demo(), None);
        self.push_log(
            LogLevel::Success,
            "已加载演示案例：带局部热源与对流散热的 3D 金属散热块（铝，L×W×H = 120×80×20 mm）",
        );
    }

    pub fn action_open_project(&mut self) {
        let picked = rfd::FileDialog::new()
            .add_filter("多物理场工程 (*.json)", &["json"])
            .pick_file();
        if let Some(path) = picked {
            match std::fs::read_to_string(&path)
                .map_err(|e| format!("无法读取文件: {e}"))
                .and_then(|t| Project::from_json(&t))
            {
                Ok(p) => {
                    self.load_project(p, Some(path.clone()));
                    self.push_log(LogLevel::Success, format!("已打开工程: {}", path.display()));
                }
                Err(e) => self.push_log(LogLevel::Error, format!("打开工程失败: {e}")),
            }
        }
    }

    pub fn action_save_project(&mut self, save_as: bool) {
        if self.frame_export.is_some() {
            self.push_log(
                LogLevel::Warn,
                "正在导出动画，请等待完成或先取消后再保存工程（避免写入临时导出状态）",
            );
            return;
        }
        let path = if !save_as {
            self.project_path.clone()
        } else {
            None
        };
        let path = match path {
            Some(p) => p,
            None => {
                let default_name = format!("{}.json", sanitize_filename(&self.project.name));
                match rfd::FileDialog::new()
                    .add_filter("多物理场工程 (*.json)", &["json"])
                    .set_file_name(default_name)
                    .save_file()
                {
                    Some(p) => {
                        let mut p = p;
                        if p.extension().is_none() {
                            p.set_extension("json");
                        }
                        p
                    }
                    None => return,
                }
            }
        };
        self.project.results.active_case = self
            .solution
            .as_ref()
            .map(|s| s.active_case)
            .unwrap_or(0);
        match self.project.to_json() {
            Ok(text) => match std::fs::write(&path, text) {
                Ok(()) => {
                    self.project_path = Some(path.clone());
                    self.push_log(LogLevel::Success, format!("工程已保存: {}", path.display()));
                }
                Err(e) => self.push_log(LogLevel::Error, format!("保存工程失败: {e}")),
            },
            Err(e) => self.push_log(LogLevel::Error, e),
        }
    }

    // -----------------------------------------------------------------------
    // Geometry actions
    // -----------------------------------------------------------------------

    pub(super) fn next_feature_name(&self, base: &str) -> String {
        let mut n = self.project.geometry.len() + 1;
        loop {
            let name = format!("{base} {n}");
            if !self.project.geometry.iter().any(|g| g.name == name) {
                return name;
            }
            n += 1;
        }
    }

    pub(super) fn next_free_x(&self, half_width: f64) -> f64 {
        let b = features_bbox(&self.features);
        if b.is_empty() {
            0.0
        } else {
            b.max.x + 0.01 + half_width
        }
    }

    pub fn action_add_box(&mut self) {
        let idx = self.project.geometry.len();
        let half = 0.02;
        let x = self.next_free_x(half);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.02 } else { features_bbox(&self.features).center().z };
        let mat = if self.project.materials.len() > 1 { 1 } else { 0 };
        let feat = GeometryFeature {
            name: self.next_feature_name("长方体"),
            kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "0.04".into() },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: mat,
        };
        self.project.geometry.push(feat);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化长方体（域 {}）", idx + 1));
    }

    pub fn action_add_cylinder(&mut self) {
        let idx = self.project.geometry.len();
        let half = 0.025;
        let x = self.next_free_x(half);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.03 } else { features_bbox(&self.features).center().z };
        let mat = if self.project.materials.len() > 1 { 1 } else { 0 };
        let feat = GeometryFeature {
            name: self.next_feature_name("圆柱体"),
            kind: GeometryKind::Cylinder { radius: "0.025".into(), height: "0.06".into() },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: mat,
        };
        self.project.geometry.push(feat);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化圆柱体（域 {}）", idx + 1));
    }

    pub fn action_add_sphere(&mut self) {
        let idx = self.project.geometry.len();
        let half = 0.03;
        let x = self.next_free_x(half);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().z };
        let mat = if self.project.materials.len() > 1 { 1 } else { 0 };
        let feat = GeometryFeature {
            name: self.next_feature_name("球体"),
            kind: GeometryKind::Sphere { radius: "0.03".into() },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: mat,
        };
        self.project.geometry.push(feat);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化球体（域 {}）", idx + 1));
    }

    pub fn action_add_cone(&mut self) {
        let idx = self.project.geometry.len();
        let x = self.next_free_x(0.03);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().z };
        self.project.geometry.push(GeometryFeature {
            name: self.next_feature_name("圆台"),
            kind: GeometryKind::Cone {
                bottom_radius: "0.03".into(),
                top_radius: "0.012".into(),
                height: "0.06".into(),
            },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: 0,
        });
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化圆台/圆锥（域 {}）", idx + 1));
    }

    pub fn action_add_torus(&mut self) {
        let idx = self.project.geometry.len();
        let x = self.next_free_x(0.045);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().z };
        self.project.geometry.push(GeometryFeature {
            name: self.next_feature_name("圆环"),
            kind: GeometryKind::Torus {
                major_radius: "0.035".into(),
                minor_radius: "0.01".into(),
            },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: 0,
        });
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化圆环（域 {}）", idx + 1));
    }

    pub fn action_add_extrude2d(&mut self) {
        let idx = self.project.geometry.len();
        let x = self.next_free_x(0.0);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y - 0.03 };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().z };
        self.project.geometry.push(GeometryFeature {
            name: self.next_feature_name("2D 拉伸"),
            kind: GeometryKind::Extrude2D {
                polygon: "0,0; 0.06,0; 0.06,0.02; 0.02,0.02; 0.02,0.06; 0,0.06".into(),
                height: "0.03".into(),
                plane: crate::model::WorkPlane::XY,
                fillet_radius: "0".into(),
            },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: 0,
        });
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加工作平面 L 形 2D 拉伸图元（域 {}）", idx + 1));
    }

    pub fn action_add_revolve2d(&mut self) {
        let idx = self.project.geometry.len();
        let x = self.next_free_x(0.05);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).min.z };
        self.project.geometry.push(GeometryFeature {
            name: self.next_feature_name("2D 旋转"),
            kind: GeometryKind::Revolve2D {
                polygon: "0.015,0; 0.045,0; 0.045,0.012; 0.028,0.012; 0.028,0.05; 0.015,0.05".into(),
                angle_deg: "360".into(),
                plane: crate::model::WorkPlane::XZ,
                fillet_radius: "0.002".into(),
                segments: 32,
            },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: 0,
        });
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加工作平面 2D 旋转图元（域 {}）", idx + 1));
    }

    pub fn action_add_fillet(&mut self) {
        let target_idx = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => Some(i),
            _ => None,
        };
        if let Some(i) = target_idx {
            let orig = self.project.geometry[i].clone();
            if !crate::geometry::is_fillet_source_supported(&orig.kind) {
                self.push_log(
                    LogLevel::Warn,
                    format!(
                        "「{}」({}) 暂不支持 3D 倒角；请选用长方体、圆柱、2D 拉伸或其镜像（2D 旋转体请直接设置草图 2D 圆角半径）",
                        orig.name,
                        orig.kind.kind_label()
                    ),
                );
                return;
            }
            let orig_name = orig.name.clone();
            let mat = orig.material;
            let default_r = crate::geometry::validate_feature(
                &orig,
                &self.params,
                self.project.materials.len(),
            )
            .ok()
            .and_then(|res| crate::geometry::max_fillet_radius(&res.shape))
            .filter(|lim| lim.is_finite() && *lim > 1e-6)
            .map(|lim| 0.003_f64.min(lim * 0.25))
            .unwrap_or(0.003);
            let candidate = GeometryFeature {
                name: format!("{orig_name} (圆角)"),
                kind: GeometryKind::Fillet {
                    source: Box::new(orig),
                    radius: fmt_expr_num(default_r),
                },
                position: ["0".into(), "0".into(), "0".into()],
                material: mat,
            };
            if let Err(err) = crate::geometry::validate_feature(
                &candidate,
                &self.params,
                self.project.materials.len(),
            ) {
                self.push_log(LogLevel::Warn, format!("无法对「{orig_name}」施加 3D 倒角：{err}"));
                return;
            }
            self.project.geometry[i] = candidate;
            self.selection = Selection::GeometryFeature(i);
            self.active_ribbon = RibbonTab::Geometry;
            self.recompute_model(true);
            self.push_log(LogLevel::Success, format!("已对「{orig_name}」施加 3D 倒角/圆角"));
        } else {
            let idx = self.project.geometry.len();
            let x = self.next_free_x(0.03);
            let base = GeometryFeature::box_feature("圆角源块", "0.06", "0.04", "0.03", 0);
            self.project.geometry.push(GeometryFeature {
                name: self.next_feature_name("圆角块"),
                kind: GeometryKind::Fillet {
                    source: Box::new(base),
                    radius: "0.004".into(),
                },
                position: [fmt_expr_num(x), "0".into(), "0".into()],
                material: 0,
            });
            self.project.add_domain_defaults(idx);
            self.selection = Selection::GeometryFeature(idx);
            self.active_ribbon = RibbonTab::Geometry;
            self.recompute_model(true);
            self.fit_view();
            self.push_log(LogLevel::Success, format!("已添加 3D 圆角长方体（域 {}）", idx + 1));
        }
    }

    pub fn action_export_vtu_pvd(&mut self) {
        let Some(sol) = self.solution.as_ref() else {
            self.push_log(LogLevel::Warn, "请先完成求解后再导出 VTU/PVD 文件".to_owned());
            return;
        };
        if sol.cases.len() <= 1 {
            let Some(case) = self.active_case().cloned() else { return };
            let Some(path) = rfd::FileDialog::new()
                .set_title("导出 ParaView VTU 文件")
                .add_filter("VTK UnstructuredGrid", &["vtu"])
                .set_file_name("solution.vtu")
                .save_file()
            else {
                return;
            };
            match crate::vtu_export::export_case_vtu(&path, &case) {
                Ok(()) => self.push_log(LogLevel::Success, format!("已导出 VTU 文件：{}", path.display())),
                Err(e) => self.push_log(LogLevel::Error, format!("导出 VTU 失败：{e}")),
            }
        } else {
            let cases = sol.cases.clone();
            let Some(dir) = rfd::FileDialog::new()
                .set_title("选择 ParaView PVD + VTU 序列输出目录")
                .pick_folder()
            else {
                return;
            };
            match crate::vtu_export::export_solution_pvd(&dir, &self.project.name, &cases) {
                Ok(pvd) => self.push_log(
                    LogLevel::Success,
                    format!("已导出 {} 个工况的 VTU 序列与索引：{}", cases.len(), pvd.display()),
                ),
                Err(e) => self.push_log(LogLevel::Error, format!("导出 PVD/VTU 失败：{e}")),
            }
        }
    }

    pub fn action_export_cutline_svg(&mut self, series: &[(String, Vec<[f64; 2]>)], xlabel: &str, ylabel: &str) {
        if series.is_empty() || series.iter().all(|(_, pts)| pts.is_empty()) {
            self.push_log(LogLevel::Warn, "当前无剖线数据可导出 SVG".to_owned());
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_title("导出 1D 曲线为 SVG 矢量图")
            .add_filter("SVG 矢量图", &["svg"])
            .set_file_name("cutline_plot.svg")
            .save_file()
        else {
            return;
        };
        let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
        for (_, pts) in series {
            for &[x, y] in pts {
                if x.is_finite() && y.is_finite() {
                    xmin = xmin.min(x);
                    xmax = xmax.max(x);
                    ymin = ymin.min(y);
                    ymax = ymax.max(y);
                }
            }
        }
        let dx = (xmax - xmin).max(1e-12);
        let dy = (ymax - ymin).max(1e-12);
        let (w, h, ml, mr, mt, mb) = (720.0f64, 400.0f64, 68.0, 24.0, 30.0, 48.0);
        let pw = w - ml - mr;
        let ph = h - mt - mb;
        let colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"];
        let mut svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
<rect width="100%" height="100%" fill="#ffffff"/>
<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#cbd5e1"/>
"##
        );
        for (si, (name, pts)) in series.iter().enumerate() {
            let color = colors[si % colors.len()];
            let mut poly = String::new();
            for &[x, y] in pts {
                let sx = ml + ((x - xmin) / dx) * pw;
                let sy = mt + ph - ((y - ymin) / dy) * ph;
                poly.push_str(&format!("{sx:.2},{sy:.2} "));
            }
            svg.push_str(&format!(
                r##"<polyline fill="none" stroke="{color}" stroke-width="2" points="{poly}"/>
"##
            ));
            let ly = mt + 16.0 + si as f64 * 16.0;
            let safe_name = name.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{color}" stroke-width="2.5"/><text x="{:.1}" y="{:.1}" font-size="11" fill="#1e293b">{safe_name}</text>
"##,
                ml + 10.0, ly - 4.0, ml + 28.0, ly - 4.0, ml + 34.0, ly
            ));
        }
        // Numeric axis ticks (min, mid, max) for both X and Y axes
        for (ti, frac) in [0.0f64, 0.5, 1.0].iter().enumerate() {
            let xv = xmin + frac * (xmax - xmin);
            let sx = ml + frac * pw;
            let anchor = match ti { 0 => "start", 2 => "end", _ => "middle" };
            svg.push_str(&format!(
                r##"<line x1="{sx:.1}" y1="{:.1}" x2="{sx:.1}" y2="{:.1}" stroke="#94a3b8"/>
<text x="{sx:.1}" y="{:.1}" text-anchor="{anchor}" font-size="10" fill="#475569">{}</text>
"##,
                mt + ph, mt + ph + 4.0, mt + ph + 16.0, crate::results::fmt_smart(xv)
            ));
            let yv = ymin + frac * (ymax - ymin);
            let sy = mt + ph - frac * ph;
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{sy:.1}" x2="{ml:.1}" y2="{sy:.1}" stroke="#94a3b8"/>
<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10" fill="#475569">{}</text>
"##,
                ml - 4.0, ml - 7.0, sy + 3.5, crate::results::fmt_smart(yv)
            ));
        }
        let safe_xl = xlabel.replace('&', "&amp;").replace('<', "&lt;");
        let safe_yl = ylabel.replace('&', "&amp;").replace('<', "&lt;");
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="12" fill="#334155">{safe_xl}</text>
<text x="14" y="{:.1}" transform="rotate(-90 14,{:.1})" text-anchor="middle" font-size="12" fill="#334155">{safe_yl}</text>
</svg>
"##,
            ml + pw * 0.5, h - 8.0, mt + ph * 0.5, mt + ph * 0.5
        ));
        match std::fs::write(&path, svg) {
            Ok(()) => self.push_log(LogLevel::Success, format!("已导出 SVG 矢量曲线图：{}", path.display())),
            Err(e) => self.push_log(LogLevel::Error, format!("导出 SVG 失败：{e}")),
        }
    }

    pub fn action_import_geometry(&mut self) {
        let picked = rfd::FileDialog::new()
            .add_filter("网格文件 (*.stl, *.obj)", &["stl", "obj"])
            .pick_file();
        let Some(path) = picked else { return };
        match import_mesh_file(&path) {
            Ok((source, triangles)) => {
                let idx = self.project.geometry.len();
                let mat = if self.project.materials.len() > 1 { 1 } else { 0 };
                let feat = GeometryFeature {
                    name: format!("导入: {source}"),
                    kind: GeometryKind::Imported { source, triangles: triangles.clone(), scale: "1".to_owned() },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: mat,
                };
                self.project.geometry.push(feat);
                self.project.add_domain_defaults(idx);
                self.selection = Selection::GeometryFeature(idx);
                self.active_ribbon = RibbonTab::Geometry;
                self.recompute_model(true);
                self.fit_view();
                self.push_log(
                    LogLevel::Success,
                    format!("已导入 {}（{} 个三角形）。体积网格采用体素化剖分，建议使用“较粗/标准”预设。", path.display(), triangles.len()),
                );
            }
            Err(e) => self.push_log(LogLevel::Error, format!("导入网格失败: {e}")),
        }
    }

    pub fn action_delete_feature(&mut self, idx: usize) {
        if idx >= self.project.geometry.len() {
            return;
        }
        let name = self.project.geometry[idx].name.clone();
        self.project.remove_domain(idx);
        self.project.geometry.remove(idx);
        self.selected_boundary = None;
        self.selected_domain = None;
        self.selection = Selection::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已删除几何图元: {name}"));
    }

    pub fn action_assign_material(&mut self, mat_idx: usize) {
        if self.project.materials.is_empty() {
            return;
        }
        let mat_idx = mat_idx.min(self.project.materials.len() - 1);
        let domain = match self.selection {
            Selection::GeometryFeature(i) => i,
            _ => self.selected_domain.unwrap_or(0),
        };
        let Some(feat) = self.project.geometry.get_mut(domain) else {
            self.push_log(LogLevel::Warn, "没有可指派材料的几何域，请先添加几何图元");
            return;
        };
        feat.material = mat_idx;
        let mat_name = self.project.materials[mat_idx].name.clone();
        self.recompute_model(false);
        self.push_log(
            LogLevel::Success,
            format!("已为域 {} 指派材料: {mat_name}", domain + 1),
        );
    }

    pub fn action_add_parameter(&mut self) {
        let mut n = self.project.parameters.len() + 1;
        let name = loop {
            let candidate = format!("p{n}");
            if !self.project.parameters.iter().any(|p| p.name == candidate) {
                break candidate;
            }
            n += 1;
        };
        self.project.parameters.push(Parameter {
            name,
            expression: "1".into(),
            description: "新参数".into(),
        });
        self.selection = Selection::Parameters;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(false);
    }

    pub fn action_add_function(&mut self) {
        let mut n = self.project.functions.len() + 1;
        let name = loop {
            let candidate = format!("f{n}");
            if !self
                .project
                .functions
                .iter()
                .any(|f| f.name.eq_ignore_ascii_case(&candidate))
            {
                break candidate;
            }
            n += 1;
        };
        self.project
            .functions
            .push(FunctionDef::new(&name, &["x"], "x", "新函数"));
        self.selection = Selection::Functions;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(false);
    }

    pub fn action_add_variable(&mut self) {
        let mut n = self.project.variables.len() + 1;
        let name = loop {
            let candidate = format!("v{n}");
            if !self
                .project
                .variables
                .iter()
                .any(|v| v.name.eq_ignore_ascii_case(&candidate))
            {
                break candidate;
            }
            n += 1;
        };
        self.project
            .variables
            .push(VariableDef::new(&name, "1", "新变量"));
        self.selection = Selection::Variables;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(false);
    }

    pub fn action_add_csys(&mut self) {
        let mut n = self.project.coord_systems.len() + 1;
        let name = loop {
            let candidate = format!("csys{n}");
            if !self
                .project
                .coord_systems
                .iter()
                .any(|c| c.name.eq_ignore_ascii_case(&candidate))
            {
                break candidate;
            }
            n += 1;
        };
        self.project
            .coord_systems
            .push(CoordSystem::new(&name, "0", "0", "0", "0", "新坐标系"));
        self.selection = Selection::CoordSystems;
        self.active_ribbon = RibbonTab::Definitions;
    }

    /// Definitions › 测量: measure the current geometry preview (bounding box,
    /// surface area, volume) and show the result window.
    pub fn action_measure(&mut self) {
        match &self.preview {
            Some(p) => {
                let m = measure_preview(p);
                self.push_log(
                    LogLevel::Info,
                    format!(
                        "测量: 包围盒 {:.4} × {:.4} × {:.4} m，表面积 {:.6e} m²，体积 {:.6e} m³（{} 个域，{} 个边界）",
                        m.size.x, m.size.y, m.size.z, m.surface_area, m.volume, m.domains, m.boundaries
                    ),
                );
                self.measure = Some(m);
            }
            None => {
                self.measure = None;
                self.push_log(LogLevel::Warn, "测量: 当前没有可测量的几何，请先在“几何”中添加图元。".to_owned());
            }
        }
        self.show_measure = true;
    }

    /// Definitions › 查询: list each domain with its material, bounding box,
    /// surface area and volume.
    pub fn action_query(&mut self) {
        match &self.preview {
            Some(p) => {
                let rows = measure_domains(p);
                self.push_log(
                    LogLevel::Info,
                    format!("查询: 共 {} 个域", rows.len()),
                );
                for r in &rows {
                    let name = self
                        .features
                        .iter()
                        .find(|f| f.index == r.domain as usize)
                        .map(|f| f.name.clone())
                        .unwrap_or_else(|| format!("域 {}", r.domain));
                    self.push_log(
                        LogLevel::Info,
                        format!(
                            "  域 {} ({}) · 表面积 {:.6e} m² · 体积 {:.6e} m³",
                            r.domain, name, r.area, r.volume
                        ),
                    );
                }
                self.query_domains = rows;
            }
            None => {
                self.query_domains.clear();
                self.push_log(LogLevel::Warn, "查询: 当前没有几何域。".to_owned());
            }
        }
        self.show_query = true;
    }

    /// Definitions › 阵列: duplicate the source feature (the selected geometry
    /// feature, or the first one) into an nx × ny × nz array with the given
    /// spacing. Each copy becomes its own geometry domain.
    pub fn action_array(&mut self, nx: usize, ny: usize, nz: usize, dx: &str, dy: &str, dz: &str, rot_deg: f64) {
        if self.project.geometry.is_empty() {
            self.push_log(LogLevel::Warn, "阵列: 当前没有可复制的几何图元。".to_owned());
            return;
        }
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => 0,
        };
        let nx = nx.max(1);
        let ny = ny.max(1);
        let nz = nz.max(1);
        let total = nx.saturating_mul(ny).saturating_mul(nz);
        if total <= 1 {
            self.push_log(LogLevel::Warn, "阵列: 数量至少有一个方向大于 1。".to_owned());
            return;
        }
        if total > 13 {
            self.push_log(LogLevel::Warn, format!("阵列: 共 {total} 个副本，超过上限 13；请减少数量。"));
            return;
        }
        let base = self.project.geometry[src].clone();
        let mut added = 0usize;
        let deg = format!("{rot_deg}");
        let cos_t = format!("cos(({deg})*pi/180)");
        let sin_t = format!("sin(({deg})*pi/180)");
        for k in 0..nx {
            for j in 0..ny {
                for l in 0..nz {
                    if k == 0 && j == 0 && l == 0 {
                        continue;
                    }
                    let mut copy = base.clone();
                    copy.name = format!("{} ({},{},{})", base.name, k + 1, j + 1, l + 1);
                    let mut px = base.position[0].clone();
                    let mut py = base.position[1].clone();
                    let mut pz = base.position[2].clone();
                    if rot_deg == 0.0 {
                        if k > 0 {
                            px = format!("({px})+({dx})*{k}");
                        }
                        if j > 0 {
                            py = format!("({py})+({dy})*{j}");
                        }
                    } else {
                        if k > 0 {
                            px = format!("({px})+({dx})*{k}*{cos_t}");
                            py = format!("({py})+({dx})*{k}*{sin_t}");
                        }
                        if j > 0 {
                            px = format!("({px})+(-({dy})*{j}*{sin_t})");
                            py = format!("({py})+({dy})*{j}*{cos_t}");
                        }
                    }
                    if l > 0 {
                        pz = format!("({pz})+({dz})*{l}");
                    }
                    copy.position = [px, py, pz];
                    let idx = self.project.geometry.len();
                    self.project.geometry.push(copy);
                    self.project.add_domain_defaults(idx);
                    added += 1;
                }
            }
        }
        self.selection = Selection::Geometry;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(
            LogLevel::Success,
            format!("阵列: 由“{}”生成了 {added} 个副本（共 {} 个域）", base.name, self.project.geometry.len()),
        );
    }

    /// Definitions › 分割: split the selected box feature into nx × ny × nz
    /// sub-boxes (replacing the original; each sub-box is its own domain).
    pub fn action_split(&mut self, nx: usize, ny: usize, nz: usize) {
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => {
                self.push_log(LogLevel::Warn, "分割: 请先在模型树或几何中选择一个几何图元。".to_owned());
                return;
            }
        };
        let nx = nx.max(1);
        let ny = ny.max(1);
        let nz = nz.max(1);
        let total = nx.saturating_mul(ny).saturating_mul(nz);
        if total <= 1 {
            self.push_log(LogLevel::Warn, "分割: 至少一个方向的分段数要大于 1。".to_owned());
            return;
        }
        if total > 27 {
            self.push_log(LogLevel::Warn, format!("分割: 共 {total} 个子块，超过上限 27；请减少分段数。"));
            return;
        }
        let base = self.project.geometry[src].clone();
        let name = base.name.clone();
        let parts = match split_geometry_feature(&base, nx, ny, nz, &self.params) {
            Ok(v) => v,
            Err(msg) => {
                self.push_log(LogLevel::Warn, msg);
                return;
            }
        };
        self.project.remove_domain(src);
        self.project.geometry.remove(src);
        let added = parts.len();
        for feat in parts {
            let idx = self.project.geometry.len();
            self.project.geometry.push(feat);
            self.project.add_domain_defaults(idx);
        }
        self.selection = Selection::Geometry;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(
            LogLevel::Success,
            format!("分割: “{name}”已分成 {added} 个子块（共 {} 个域）", self.project.geometry.len()),
        );
    }

    /// Definitions › 变换 › 镜像: add a mirrored copy of the selected feature
    /// across the plane X = 0, Y = 0 or Z = 0.
    pub fn action_mirror(&mut self, axis: usize) {
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => {
                self.push_log(LogLevel::Warn, "镜像: 请先在模型树或几何中选择一个几何图元。".to_owned());
                return;
            }
        };
        let axis = axis.min(2);
        let base = self.project.geometry[src].clone();
        let label = ["X", "Y", "Z"][axis];
        let is_symmetric_on_axis = matches!(
            base.kind,
            GeometryKind::Box { .. }
                | GeometryKind::Cylinder { .. }
                | GeometryKind::Sphere { .. }
                | GeometryKind::Torus { .. }
        ) || (matches!(base.kind, GeometryKind::Cone { .. }) && axis != 2);
        let copy = if is_symmetric_on_axis {
            let mut c = base.clone();
            c.name = format!("{} (镜像 {label})", base.name);
            c.position[axis] = format!("-({})", base.position[axis]);
            c
        } else {
            let mirror_axis = match axis {
                0 => crate::model::MirrorAxis::X,
                1 => crate::model::MirrorAxis::Y,
                _ => crate::model::MirrorAxis::Z,
            };
            GeometryFeature {
                name: format!("{} (镜像 {label})", base.name),
                position: ["0".to_owned(), "0".to_owned(), "0".to_owned()],
                material: base.material,
                kind: GeometryKind::Mirror {
                    source: Box::new(base.clone()),
                    axis: mirror_axis,
                    offset: "0".to_owned(),
                },
            }
        };
        let idx = self.project.geometry.len();
        self.project.geometry.push(copy);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(
            LogLevel::Success,
            format!("镜像: 已添加“{}”关于 {label} = 0 平面的镜像副本（域 {}）", base.name, idx + 1),
        );
    }

    /// Definitions › 变换 › 缩放: add a copy of the selected feature scaled by
    /// the given factor about the origin (position, size and radius scale).
    pub fn action_scale(&mut self, factor: &str) {
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => {
                self.push_log(LogLevel::Warn, "缩放: 请先在模型树或几何中选择一个几何图元。".to_owned());
                return;
            }
        };
        let f = factor.trim();
        if f.is_empty() {
            self.push_log(LogLevel::Warn, "缩放: 缩放因子不能为空。".to_owned());
            return;
        }
        match crate::expr::eval(f, &self.params) {
            Ok(v) if v > 0.0 => {}
            Ok(_) => {
                self.push_log(LogLevel::Warn, "缩放: 缩放因子必须为正数。".to_owned());
                return;
            }
            Err(e) => {
                self.push_log(LogLevel::Warn, format!("缩放: 缩放因子表达式错误: {e}"));
                return;
            }
        }
        let base = self.project.geometry[src].clone();
        let mut copy = base.clone();
        copy.name = format!("{} (缩放 {f})", base.name);
        if let Err(msg) = scale_geometry_feature(&mut copy, f, &self.params) {
            self.push_log(LogLevel::Warn, format!("缩放失败: {msg}"));
            return;
        }
        let idx = self.project.geometry.len();
        self.project.geometry.push(copy);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(
            LogLevel::Success,
            format!("缩放: 已添加“{}”按因子 {f} 缩放并关于原点缩放的副本（域 {}）", base.name, idx + 1),
        );
    }

    /// Definitions › 更多 › 删除图元: delete the selected geometry feature.
    pub fn action_delete_selected_feature(&mut self) {
        match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => self.action_delete_feature(i),
            _ => self.push_log(LogLevel::Warn, "删除图元: 请先在模型树或几何中选择一个几何图元。".to_owned()),
        }
    }

    pub fn action_set_physics(&mut self, kind: PhysicsKind) {
        if self.project.physics.kind != kind {
            self.project.physics.kind = kind;
            if !PlotQuantity::available_for(kind).contains(&self.project.results.plot_quantity) {
                self.project.results.plot_quantity = PlotQuantity::Primary;
            }
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
            self.push_log(
                LogLevel::Success,
                format!("已切换物理场接口: {}（物理场与材料表达式已联动）", kind.label()),
            );
        }
        self.selection = Selection::Physics;
        self.active_ribbon = RibbonTab::Physics;
    }

    pub fn action_toggle_theme(&mut self, ctx: &egui::Context) {
        self.theme_mode = self.theme_mode.toggled();
        self.pal = apply_theme(ctx, self.theme_mode);
        self.invalidate_results();
    }

    pub fn action_reset_layout(&mut self) {
        self.dock = build_dock();
        self.ribbon_minimized = false;
    }


    pub(super) fn action_set_finalization(&mut self, mode: crate::model::GeometryFinalization) {
        if self.project.geometry_finalization != mode {
            self.project_rev = self.project_rev.wrapping_add(1);
            self.project.geometry_finalization = mode;
            if mode == crate::model::GeometryFinalization::FormUnion {
                self.project.identity_pairs.clear();
            } else {
                self.project.identity_pairs_initialized = true;
            }
            if self.mesh.is_some() {
                self.mesh_stale = true;
            }
            self.invalidate_results();
            self.push_log(
                LogLevel::Info,
                format!("几何完成方式已切换为“{}”：{}。请重新生成网格以生效。", mode.label(), mode.short_desc()),
            );
        }
    }

    pub(super) fn action_apply_boolean(&mut self) {
        let n = self.project.geometry.len();
        let a = self.boolean_a;
        let b = self.boolean_b;
        if a >= n || b >= n || a == b {
            self.push_log(LogLevel::Warn, "布尔运算: 请选择两个不同的几何对象。".to_owned());
            return;
        }
        let op = self.boolean_op;
        let fa = self.project.geometry[a].clone();
        let fb = self.project.geometry[b].clone();
        let diff_mat = fa.material != fb.material;
        let composite = GeometryFeature {
            name: format!("{} {} {}", fa.name, op.symbol(), fb.name),
            material: fa.material,
            kind: GeometryKind::Boolean {
                op,
                a: Box::new(fa),
                b: Box::new(fb),
            },
            position: ["0".to_owned(), "0".to_owned(), "0".to_owned()],
        };
        if let Err(err) = crate::geometry::validate_feature(&composite, &self.params, self.project.materials.len()) {
            self.push_log(LogLevel::Error, format!("布尔{}失败: {err}", op.label()));
            return;
        }
        if !self.boolean_keep_inputs {
            let hi = a.max(b);
            let lo = a.min(b);
            self.project.geometry.remove(hi);
            self.project.remove_domain(hi);
            self.project.geometry.remove(lo);
            self.project.remove_domain(lo);
            self.selected_boundary = None;
        }
        let idx = self.project.geometry.len();
        let name = composite.name.clone();
        self.project.geometry.push(composite);
        self.project.add_domain_defaults(idx);
        self.selected_domain = Some(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        if diff_mat && op == crate::model::BooleanOp::Union {
            self.push_log(
                LogLevel::Warn,
                format!("布尔{}: 两个对象材料不同，已采用对象 A 的材料；如需保留不同材料域请改用“形成联合体”。", op.label()),
            );
        }
        self.push_log(LogLevel::Info, format!("布尔{}: 已生成复合几何体“{name}”。", op.label()));
    }

    pub(super) fn action_apply_combine(&mut self) {
        let n = self.project.geometry.len();
        let mut indices: Vec<usize> = self
            .combine_selected
            .iter()
            .enumerate()
            .filter_map(|(i, &sel)| (sel && i < n).then_some(i))
            .collect();
        if indices.len() < 2 {
            self.push_log(LogLevel::Warn, "组合: 请至少勾选 2 个几何对象。".to_owned());
            return;
        }
        let first_mat = self.project.geometry[indices[0]].material;
        let diff_mat = indices.iter().any(|&i| self.project.geometry[i].material != first_mat);
        let count = indices.len();
        // Build a balanced binary union tree so nesting depth stays O(log N) for JSON roundtrip.
        let mut level: Vec<GeometryFeature> = indices
            .iter()
            .map(|&i| self.project.geometry[i].clone())
            .collect();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut iter = level.into_iter();
            while let Some(lhs) = iter.next() {
                if let Some(rhs) = iter.next() {
                    next.push(GeometryFeature {
                        name: format!("{} ∪ {}", lhs.name, rhs.name),
                        material: first_mat,
                        kind: GeometryKind::Boolean {
                            op: crate::model::BooleanOp::Union,
                            a: Box::new(lhs),
                            b: Box::new(rhs),
                        },
                        position: ["0".to_owned(), "0".to_owned(), "0".to_owned()],
                    });
                } else {
                    next.push(lhs);
                }
            }
            level = next;
        }
        let mut acc = level.into_iter().next().unwrap();
        acc.name = format!("组合 ({count} 个对象)");
        if let Err(err) = crate::geometry::validate_feature(&acc, &self.params, self.project.materials.len()) {
            self.push_log(LogLevel::Error, format!("组合失败: {err}"));
            return;
        }
        if !self.combine_keep_inputs {
            indices.sort_unstable();
            for idx in indices.into_iter().rev() {
                self.project.geometry.remove(idx);
                self.project.remove_domain(idx);
            }
            self.selected_boundary = None;
        }
        let new_idx = self.project.geometry.len();
        let name = acc.name.clone();
        self.project.geometry.push(acc);
        self.project.add_domain_defaults(new_idx);
        self.selected_domain = Some(new_idx);
        self.selection = Selection::GeometryFeature(new_idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        if diff_mat {
            self.push_log(
                LogLevel::Warn,
                "组合: 选中对象材料不一致，已统一采用首个对象的材料；如需保留多材料域请改用“形成联合体”。".to_owned(),
            );
        }
        self.push_log(LogLevel::Info, format!("组合: 已将 {count} 个对象合并为“{name}”。"));
    }
}

pub(crate) fn scale_polygon_expr(polygon: &str, f: &str) -> Result<String, String> {
    let mut parts = Vec::new();
    for raw in polygon.split(';') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (u, v) = crate::geometry::split_top_level_comma(trimmed)
            .ok_or_else(|| format!("2D 多边形顶点 '{trimmed}' 缺少合法的 u,v 分隔逗号"))?;
        parts.push(format!("({})*({f}), ({})*({f})", u.trim(), v.trim()));
    }
    if parts.len() < 3 {
        return Err("2D 多边形至少需要 3 个顶点才能缩放".to_owned());
    }
    Ok(parts.join("; "))
}

pub(crate) fn scale_geometry_feature(
    feat: &mut GeometryFeature,
    f: &str,
    params: &HashMap<String, f64>,
) -> Result<(), String> {
    let scale_val = crate::expr::eval(f, params)
        .map_err(|e| format!("缩放因子 '{f}' 求值失败: {e}"))?;
    if !scale_val.is_finite() || scale_val <= 0.0 {
        return Err(format!("缩放因子必须为正有限数（当前 {scale_val}）"));
    }
    match &mut feat.kind {
        GeometryKind::Box { width, depth, height } => {
            *width = format!("({width})*({f})");
            *depth = format!("({depth})*({f})");
            *height = format!("({height})*({f})");
        }
        GeometryKind::Cylinder { radius, height } => {
            *radius = format!("({radius})*({f})");
            *height = format!("({height})*({f})");
        }
        GeometryKind::Sphere { radius } => {
            *radius = format!("({radius})*({f})");
        }
        GeometryKind::Cone { bottom_radius, top_radius, height } => {
            *bottom_radius = format!("({bottom_radius})*({f})");
            *top_radius = format!("({top_radius})*({f})");
            *height = format!("({height})*({f})");
        }
        GeometryKind::Torus { major_radius, minor_radius } => {
            *major_radius = format!("({major_radius})*({f})");
            *minor_radius = format!("({minor_radius})*({f})");
        }
        GeometryKind::Extrude2D { polygon, height, fillet_radius, .. } => {
            *polygon = scale_polygon_expr(polygon, f)?;
            *height = format!("({height})*({f})");
            if !fillet_radius.trim().is_empty() {
                *fillet_radius = format!("({fillet_radius})*({f})");
            }
        }
        GeometryKind::Revolve2D { polygon, fillet_radius, .. } => {
            *polygon = scale_polygon_expr(polygon, f)?;
            if !fillet_radius.trim().is_empty() {
                *fillet_radius = format!("({fillet_radius})*({f})");
            }
        }
        GeometryKind::Imported { scale, .. } => {
            let base_s = if scale.trim().is_empty() { "1" } else { scale.as_str() };
            *scale = format!("({base_s})*({f})");
        }
        GeometryKind::Mirror { source, offset, .. } => {
            *offset = format!("({offset})*({f})");
            scale_geometry_feature(source, f, params)?;
        }
        GeometryKind::Fillet { source, radius } => {
            *radius = format!("({radius})*({f})");
            scale_geometry_feature(source, f, params)?;
        }
        GeometryKind::Boolean { a, b, .. } => {
            scale_geometry_feature(a, f, params)?;
            scale_geometry_feature(b, f, params)?;
        }
    }
    for p in &mut feat.position {
        *p = format!("({p})*({f})");
    }
    Ok(())
}

fn format_split_coord(v: f64) -> String {
    if !v.is_finite() || v.abs() < 1e-15 {
        return "0".to_owned();
    }
    if v.abs() >= 1e-4 && v.abs() < 1e9 {
        let s = format!("{v:.12}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed.is_empty() || trimmed == "-0" {
            "0".to_owned()
        } else {
            trimmed.to_owned()
        }
    } else {
        format!("{v:.12e}")
    }
}

fn clip_poly_plane(poly: &[glam::DVec3], axis: usize, limit: f64, keep_ge: bool) -> Vec<glam::DVec3> {
    let n = poly.len();
    if n == 0 {
        return Vec::new();
    }
    let coord = |p: glam::DVec3| match axis {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    };
    let inside = |p: glam::DVec3| {
        let v = coord(p);
        if keep_ge { v >= limit } else { v <= limit }
    };
    let mut out = Vec::with_capacity(n + 1);
    let mut prev = poly[n - 1];
    let mut prev_in = inside(prev);
    for &curr in poly {
        let curr_in = inside(curr);
        if curr_in != prev_in {
            let d0 = coord(prev) - limit;
            let d1 = coord(curr) - limit;
            let denom = d0 - d1;
            if denom.abs() > 1e-30 {
                let t = (d0 / denom).clamp(0.0, 1.0);
                out.push(prev.lerp(curr, t));
            }
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_in = curr_in;
    }
    out
}

fn tri_clipped_area_in_aabb(p: [[f32; 3]; 3], cmin: glam::DVec3, cmax: glam::DVec3) -> f64 {
    let v0 = glam::DVec3::new(p[0][0] as f64, p[0][1] as f64, p[0][2] as f64);
    let v1 = glam::DVec3::new(p[1][0] as f64, p[1][1] as f64, p[1][2] as f64);
    let v2 = glam::DVec3::new(p[2][0] as f64, p[2][1] as f64, p[2][2] as f64);
    let tmin = v0.min(v1).min(v2);
    let tmax = v0.max(v1).max(v2);
    if tmax.x < cmin.x || tmin.x > cmax.x || tmax.y < cmin.y || tmin.y > cmax.y || tmax.z < cmin.z || tmin.z > cmax.z {
        return 0.0;
    }
    let mut poly = vec![v0, v1, v2];
    for &(axis, limit, keep_ge) in &[
        (0usize, cmin.x, true),
        (0, cmax.x, false),
        (1, cmin.y, true),
        (1, cmax.y, false),
        (2, cmin.z, true),
        (2, cmax.z, false),
    ] {
        poly = clip_poly_plane(&poly, axis, limit, keep_ge);
        if poly.len() < 3 {
            return 0.0;
        }
    }
    let mut area = 0.0;
    for i in 1..(poly.len() - 1) {
        area += 0.5 * (poly[i] - poly[0]).cross(poly[i + 1] - poly[0]).length();
    }
    area
}

fn mirror_aabb(
    min: glam::DVec3,
    max: glam::DVec3,
    center: glam::DVec3,
    axis: crate::model::MirrorAxis,
    offset: f64,
) -> (glam::DVec3, glam::DVec3) {
    let a = crate::geometry::mirror_point(min - center, axis, offset);
    let b = crate::geometry::mirror_point(max - center, axis, offset);
    (a.min(b), a.max(b))
}

enum OccupancyNode<'a> {
    Box(&'a crate::geometry::ResolvedFeature),
    Mirror {
        feat: &'a crate::geometry::ResolvedFeature,
        axis: crate::model::MirrorAxis,
        offset: f64,
        source: Box<OccupancyNode<'a>>,
    },
    Boolean {
        op: crate::model::BooleanOp,
        feat: &'a crate::geometry::ResolvedFeature,
        a: Box<OccupancyNode<'a>>,
        b: Box<OccupancyNode<'a>>,
    },
    Leaf {
        feat: &'a crate::geometry::ResolvedFeature,
        preview_tris: Vec<crate::geometry::SurfaceTri>,
    },
}

impl<'a> OccupancyNode<'a> {
    fn build(feat: &'a crate::geometry::ResolvedFeature) -> Self {
        match &feat.shape {
            crate::geometry::Shape::Box { .. } => Self::Box(feat),
            crate::geometry::Shape::Mirror { source, axis, offset } => Self::Mirror {
                feat,
                axis: *axis,
                offset: *offset,
                source: Box::new(Self::build(source)),
            },
            crate::geometry::Shape::Boolean { op, a, b } => Self::Boolean {
                op: *op,
                feat,
                a: Box::new(Self::build(a)),
                b: Box::new(Self::build(b)),
            },
            _ => Self::Leaf {
                feat,
                preview_tris: crate::geometry::build_preview(std::slice::from_ref(feat)).tris,
            },
        }
    }

    fn feature(&self) -> &'a crate::geometry::ResolvedFeature {
        match self {
            Self::Box(f)
            | Self::Mirror { feat: f, .. }
            | Self::Boolean { feat: f, .. }
            | Self::Leaf { feat: f, .. } => f,
        }
    }

    /// Conservative containment check: returns `true` only when `[min, max]` is provably
    /// completely inside `self`.
    fn contains_cell(&self, min: glam::DVec3, max: glam::DVec3) -> bool {
        const EPS: f64 = 1e-12;
        let bbox = self.feature().bbox;
        if min.x < bbox.min.x - EPS
            || max.x > bbox.max.x + EPS
            || min.y < bbox.min.y - EPS
            || max.y > bbox.max.y + EPS
            || min.z < bbox.min.z - EPS
            || max.z > bbox.max.z + EPS
        {
            return false;
        }
        match self {
            Self::Box(_) => true,
            Self::Mirror { feat, axis, offset, source } => {
                let (m_min, m_max) = mirror_aabb(min, max, feat.center, *axis, *offset);
                source.contains_cell(m_min, m_max)
            }
            Self::Boolean { op, a, b, .. } => match op {
                crate::model::BooleanOp::Union => {
                    a.contains_cell(min, max) || b.contains_cell(min, max)
                }
                crate::model::BooleanOp::Intersection => {
                    a.contains_cell(min, max) && b.contains_cell(min, max)
                }
                crate::model::BooleanOp::Difference => {
                    a.contains_cell(min, max) && !b.intersects_cell(min, max)
                }
            },
            Self::Leaf { feat, .. } => match &feat.shape {
                // Convex primitives contain an AABB iff all 8 corners lie inside.
                crate::geometry::Shape::Sphere { .. }
                | crate::geometry::Shape::Cylinder { .. }
                | crate::geometry::Shape::Cone { .. } => {
                    for &x in &[min.x, max.x] {
                        for &y in &[min.y, max.y] {
                            for &z in &[min.z, max.z] {
                                if !crate::geometry::shape_contains_point(feat, glam::DVec3::new(x, y, z)) {
                                    return false;
                                }
                            }
                        }
                    }
                    true
                }
                _ => false,
            },
        }
    }

    fn intersects_cell(&self, min: glam::DVec3, max: glam::DVec3) -> bool {
        const EPS: f64 = 1e-12;
        let bbox = self.feature().bbox;
        let ov_min = min.max(bbox.min);
        let ov_max = max.min(bbox.max);
        if ov_max.x <= ov_min.x + EPS || ov_max.y <= ov_min.y + EPS || ov_max.z <= ov_min.z + EPS {
            return false;
        }
        match self {
            Self::Box(_) => true,
            Self::Mirror { feat, axis, offset, source } => {
                let (m_min, m_max) = mirror_aabb(min, max, feat.center, *axis, *offset);
                source.intersects_cell(m_min, m_max)
            }
            Self::Boolean { op, feat, a, b } => match op {
                crate::model::BooleanOp::Union => {
                    a.intersects_cell(min, max) || b.intersects_cell(min, max)
                }
                crate::model::BooleanOp::Difference => {
                    a.intersects_cell(min, max) && !b.contains_cell(min, max)
                }
                crate::model::BooleanOp::Intersection => {
                    if !a.intersects_cell(min, max) || !b.intersects_cell(min, max) {
                        return false;
                    }
                    if a.contains_cell(min, max)
                        || b.contains_cell(min, max)
                        || crate::geometry::shape_contains_point(feat, (min + max) * 0.5)
                    {
                        return true;
                    }
                    let ab_min = min.max(a.feature().bbox.min).max(b.feature().bbox.min);
                    let ab_max = max.min(a.feature().bbox.max).min(b.feature().bbox.max);
                    ab_max.x > ab_min.x + EPS
                        && ab_max.y > ab_min.y + EPS
                        && ab_max.z > ab_min.z + EPS
                }
            },
            Self::Leaf { feat, preview_tris } => {
                if crate::geometry::shape_contains_point(feat, (min + max) * 0.5) {
                    return true;
                }
                let ext = max - min;
                let inset = ext * 1e-7;
                let cmin = min + inset;
                let cmax = max - inset;
                let min_area = ext.length_squared() * 1e-16;
                for tri in preview_tris {
                    if tri_clipped_area_in_aabb(tri.p, cmin, cmax) > min_area {
                        return true;
                    }
                }
                false
            }
        }
    }
}

fn expr_add(a: &str, b: &str) -> String {
    let at = a.trim();
    let bt = b.trim();
    if at == "0" || at.is_empty() {
        bt.to_owned()
    } else if bt == "0" || bt.is_empty() {
        at.to_owned()
    } else {
        format!("(({at})+({bt}))")
    }
}

fn expr_sub(a: &str, b: &str) -> String {
    let at = a.trim();
    let bt = b.trim();
    if bt == "0" || bt.is_empty() {
        at.to_owned()
    } else if at == "0" || at.is_empty() {
        format!("-({bt})")
    } else {
        format!("(({at})-({bt}))")
    }
}

fn expr_fold_minmax(op: &str, items: &[String]) -> Option<String> {
    let mut iter = items.iter();
    let mut acc = iter.next()?.trim().to_owned();
    for item in iter {
        acc = format!("{op}(({acc}),({}))", item.trim());
    }
    Some(acc)
}

fn symbolic_feature_bbox(feat: &GeometryFeature) -> Option<([String; 3], [String; 3])> {
    let p = &feat.position;
    let shift = |mut bmin: [String; 3], mut bmax: [String; 3]| -> ([String; 3], [String; 3]) {
        for i in 0..3 {
            bmin[i] = expr_add(&p[i], &bmin[i]);
            bmax[i] = expr_add(&p[i], &bmax[i]);
        }
        (bmin, bmax)
    };
    match &feat.kind {
        GeometryKind::Box { width, depth, height } => {
            let hx = format!("0.5*({width})");
            let hy = format!("0.5*({depth})");
            let hz = format!("0.5*({height})");
            Some((
                [expr_sub(&p[0], &hx), expr_sub(&p[1], &hy), expr_sub(&p[2], &hz)],
                [expr_add(&p[0], &hx), expr_add(&p[1], &hy), expr_add(&p[2], &hz)],
            ))
        }
        GeometryKind::Cylinder { radius, height } => {
            let hz = format!("0.5*({height})");
            Some((
                [expr_sub(&p[0], radius), expr_sub(&p[1], radius), expr_sub(&p[2], &hz)],
                [expr_add(&p[0], radius), expr_add(&p[1], radius), expr_add(&p[2], &hz)],
            ))
        }
        GeometryKind::Sphere { radius } => Some((
            [expr_sub(&p[0], radius), expr_sub(&p[1], radius), expr_sub(&p[2], radius)],
            [expr_add(&p[0], radius), expr_add(&p[1], radius), expr_add(&p[2], radius)],
        )),
        GeometryKind::Cone { bottom_radius, top_radius, height } => {
            let rmax = format!("max(({bottom_radius}),({top_radius}))");
            let hz = format!("0.5*({height})");
            Some((
                [expr_sub(&p[0], &rmax), expr_sub(&p[1], &rmax), expr_sub(&p[2], &hz)],
                [expr_add(&p[0], &rmax), expr_add(&p[1], &rmax), expr_add(&p[2], &hz)],
            ))
        }
        GeometryKind::Torus { major_radius, minor_radius } => {
            let ro = expr_add(major_radius, minor_radius);
            Some((
                [expr_sub(&p[0], &ro), expr_sub(&p[1], &ro), expr_sub(&p[2], minor_radius)],
                [expr_add(&p[0], &ro), expr_add(&p[1], &ro), expr_add(&p[2], minor_radius)],
            ))
        }
        GeometryKind::Imported { triangles, scale, .. } => {
            if triangles.is_empty() {
                return None;
            }
            let mut rmin = [f64::INFINITY; 3];
            let mut rmax = [f64::NEG_INFINITY; 3];
            for tri in triangles {
                for v in tri {
                    for ax in 0..3 {
                        let val = v[ax] as f64;
                        if !val.is_finite() {
                            return None;
                        }
                        rmin[ax] = rmin[ax].min(val);
                        rmax[ax] = rmax[ax].max(val);
                    }
                }
            }
            let sc = if scale.trim().is_empty() { "1" } else { scale.trim() };
            let bmin = [0, 1, 2].map(|ax| format!("({})*({sc})", format_split_coord(rmin[ax])));
            let bmax = [0, 1, 2].map(|ax| format!("({})*({sc})", format_split_coord(rmax[ax])));
            Some(shift(bmin, bmax))
        }
        GeometryKind::Extrude2D { polygon, height, plane, fillet_radius } => {
            if !fillet_radius.trim().is_empty() && fillet_radius.trim() != "0" {
                return None;
            }
            let mut us = Vec::new();
            let mut vs = Vec::new();
            for pair in polygon.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let mut parts = pair.split(',');
                let u = parts.next()?.trim();
                let v = parts.next()?.trim();
                if u.is_empty() || v.is_empty() || parts.next().is_some() {
                    return None;
                }
                us.push(u.to_owned());
                vs.push(v.to_owned());
            }
            if us.len() < 3 || us.len() > 16 {
                return None;
            }
            let umin = expr_fold_minmax("min", &us)?;
            let umax = expr_fold_minmax("max", &us)?;
            let vmin = expr_fold_minmax("min", &vs)?;
            let vmax = expr_fold_minmax("max", &vs)?;
            let wmin = format!("-0.5*({height})");
            let wmax = format!("0.5*({height})");
            let (lmin, lmax) = match plane {
                crate::model::WorkPlane::XY => ([umin, vmin, wmin], [umax, vmax, wmax]),
                crate::model::WorkPlane::XZ => ([umin, wmin, vmin], [umax, wmax, vmax]),
                crate::model::WorkPlane::YZ => ([wmin, umin, vmin], [wmax, umax, vmax]),
            };
            Some(shift(lmin, lmax))
        }
        GeometryKind::Fillet { source, .. } => {
            let (smin, smax) = symbolic_feature_bbox(source)?;
            Some(shift(smin, smax))
        }
        GeometryKind::Mirror { source, axis, offset } => {
            let (mut smin, mut smax) = symbolic_feature_bbox(source)?;
            let ax = match axis {
                crate::model::MirrorAxis::X => 0,
                crate::model::MirrorAxis::Y => 1,
                crate::model::MirrorAxis::Z => 2,
            };
            let two_off = format!("2*({offset})");
            let new_min = expr_sub(&two_off, &smax[ax]);
            let new_max = expr_sub(&two_off, &smin[ax]);
            smin[ax] = new_min;
            smax[ax] = new_max;
            Some(shift(smin, smax))
        }
        GeometryKind::Boolean { op, a, b } => {
            let (amin, amax) = symbolic_feature_bbox(a)?;
            let (bmin, bmax) = symbolic_feature_bbox(b)?;
            let (lmin, lmax) = match op {
                crate::model::BooleanOp::Union => (
                    [0, 1, 2].map(|i| format!("min(({}),({}))", amin[i], bmin[i])),
                    [0, 1, 2].map(|i| format!("max(({}),({}))", amax[i], bmax[i])),
                ),
                crate::model::BooleanOp::Difference => (amin, amax),
                crate::model::BooleanOp::Intersection => (
                    [0, 1, 2].map(|i| format!("max(({}),({}))", amin[i], bmin[i])),
                    [0, 1, 2].map(|i| format!("min(({}),({}))", amax[i], bmax[i])),
                ),
            };
            Some(shift(lmin, lmax))
        }
        GeometryKind::Revolve2D { polygon, angle_deg, plane, fillet_radius, .. } => {
            if !fillet_radius.trim().is_empty() && fillet_radius.trim() != "0" {
                return None;
            }
            // Only emit symbolic bounds for constant full 360° revolutions so angle parameter
            // edits never diverge from the analytical swept AABB.
            let deg = crate::expr::eval(angle_deg, &HashMap::new()).ok()?;
            if !deg.is_finite() || (deg - 360.0).abs() > 1e-9 {
                return None;
            }
            let mut us = Vec::new();
            let mut vs = Vec::new();
            for pair in polygon.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let mut parts = pair.split(',');
                let u = parts.next()?.trim();
                let v = parts.next()?.trim();
                if u.is_empty() || v.is_empty() || parts.next().is_some() {
                    return None;
                }
                us.push(u.to_owned());
                vs.push(v.to_owned());
            }
            if us.len() < 3 || us.len() > 16 {
                return None;
            }
            let rmax = expr_fold_minmax("max", &us)?;
            let neg_rmax = format!("-({rmax})");
            let vmin = expr_fold_minmax("min", &vs)?;
            let vmax = expr_fold_minmax("max", &vs)?;
            let (lmin, lmax) = match plane {
                crate::model::WorkPlane::XY => ([neg_rmax.clone(), vmin, neg_rmax], [rmax.clone(), vmax, rmax]),
                crate::model::WorkPlane::XZ | crate::model::WorkPlane::YZ => {
                    ([neg_rmax.clone(), neg_rmax, vmin], [rmax.clone(), rmax, vmax])
                }
            };
            Some(shift(lmin, lmax))
        }
    }
}

pub(crate) fn split_geometry_feature(
    base: &GeometryFeature,
    nx: usize,
    ny: usize,
    nz: usize,
    params: &HashMap<String, f64>,
) -> Result<Vec<GeometryFeature>, String> {
    if nx == 0 || ny == 0 || nz == 0 {
        return Err("分割: 各方向分段数必须 >= 1。".to_owned());
    }
    let total = nx
        .checked_mul(ny)
        .and_then(|p| p.checked_mul(nz))
        .ok_or_else(|| "分割: 分段总数溢出，请控制在 27 个子块以内。".to_owned())?;
    if total > 27 {
        return Err(format!("分割: 子块总数 ({total}) 超过上限 27。"));
    }
    if total == 1 {
        return Ok(vec![base.clone()]);
    }
    let name = base.name.as_str();
    let pos = &base.position;
    let mat = base.material;

    // Exact symbolic fast paths preserving primitive geometry types when possible.
    match &base.kind {
        GeometryKind::Box { width, depth, height } => {
            let mut out = Vec::with_capacity(total);
            for k in 0..nx {
                for j in 0..ny {
                    for l in 0..nz {
                        out.push(GeometryFeature {
                            name: format!("{name} ({},{},{})", k + 1, j + 1, l + 1),
                            kind: GeometryKind::Box {
                                width: format!("({width})/({nx})"),
                                depth: format!("({depth})/({ny})"),
                                height: format!("({height})/({nz})"),
                            },
                            position: [
                                format!("({})+(({width})/({nx}))*({k} + 0.5 - ({nx})/2.0)", pos[0]),
                                format!("({})+(({depth})/({ny}))*({j} + 0.5 - ({ny})/2.0)", pos[1]),
                                format!("({})+(({height})/({nz}))*({l} + 0.5 - ({nz})/2.0)", pos[2]),
                            ],
                            material: mat,
                        });
                    }
                }
            }
            return Ok(out);
        }
        GeometryKind::Cylinder { radius, height } if nx == 1 && ny == 1 && nz > 1 => {
            let mut out = Vec::with_capacity(nz);
            for l in 0..nz {
                out.push(GeometryFeature {
                    name: format!("{name} (Z {}/{nz})", l + 1),
                    kind: GeometryKind::Cylinder {
                        radius: radius.clone(),
                        height: format!("({height})/({nz})"),
                    },
                    position: [
                        pos[0].clone(),
                        pos[1].clone(),
                        format!("({})+(({height})/({nz}))*({l} + 0.5 - ({nz})/2.0)", pos[2]),
                    ],
                    material: mat,
                });
            }
            return Ok(out);
        }
        GeometryKind::Extrude2D { polygon, height, plane, fillet_radius } => {
            let axial_match = match plane {
                crate::model::WorkPlane::XY if nx == 1 && ny == 1 && nz > 1 => Some((2usize, "+", nz)),
                crate::model::WorkPlane::XZ if nx == 1 && ny > 1 && nz == 1 => Some((1usize, "-", ny)),
                crate::model::WorkPlane::YZ if nx > 1 && ny == 1 && nz == 1 => Some((0usize, "+", nx)),
                _ => None,
            };
            if let Some((axis_idx, sign_str, count)) = axial_match {
                let mut out = Vec::with_capacity(count);
                for l in 0..count {
                    let mut child_pos = pos.clone();
                    child_pos[axis_idx] = format!(
                        "({}){sign_str}(({height})/({count}))*({l} + 0.5 - ({count})/2.0)",
                        pos[axis_idx]
                    );
                    out.push(GeometryFeature {
                        name: format!("{name} ({}/{count})", l + 1),
                        kind: GeometryKind::Extrude2D {
                            polygon: polygon.clone(),
                            height: format!("({height})/({count})"),
                            plane: *plane,
                            fillet_radius: fillet_radius.clone(),
                        },
                        position: child_pos,
                        material: mat,
                    });
                }
                return Ok(out);
            }
        }
        _ => {}
    }

    // General 3-axis split for all geometry types (Sphere, Cone, Torus, Revolve2D, Imported,
    // Boolean, Mirror, Fillet, and off-axis Cylinder/Extrude2D) via Boolean intersection with
    // axis-aligned partition cells. Interior cut planes are exact (flush); outer cell faces are
    // padded outward slightly to prevent tangent grazing degeneracies on curved boundaries.
    let resolved = crate::geometry::validate_feature(base, params, 1)
        .map_err(|e| format!("分割: 无法解析几何图元「{name}」: {e}"))?;
    let bmin = resolved.bbox.min;
    let bmax = resolved.bbox.max;
    let ext = bmax - bmin;
    if !ext.is_finite() || ext.x <= 1e-12 || ext.y <= 1e-12 || ext.z <= 1e-12 {
        return Err(format!("分割: 几何图元「{name}」包围盒退化或无效。"));
    }
    let pad = ext * 0.02;
    let occupancy = OccupancyNode::build(&resolved);

    // Preserve live symbolic clip bounds when the source bbox can be expressed symbolically
    // and agrees with the resolved bbox at current parameter values.
    let sym_tol = ext.max_element().max(1.0) * 1e-6;
    let sym_bbox = symbolic_feature_bbox(base).filter(|(smin, smax)| {
        let bmin_arr = [bmin.x, bmin.y, bmin.z];
        let bmax_arr = [bmax.x, bmax.y, bmax.z];
        (0..3).all(|ax| {
            crate::expr::eval(&smin[ax], params).is_ok_and(|v| (v - bmin_arr[ax]).abs() <= sym_tol)
                && crate::expr::eval(&smax[ax], params).is_ok_and(|v| (v - bmax_arr[ax]).abs() <= sym_tol)
        })
    });
    let sym_ext = sym_bbox
        .as_ref()
        .map(|(smin, smax)| [0, 1, 2].map(|ax| expr_sub(&smax[ax], &smin[ax])));

    let mut out = Vec::with_capacity(total);
    for k in 0..nx {
        let x0_exact = bmin.x + ext.x * (k as f64) / (nx as f64);
        let x1_exact = bmin.x + ext.x * ((k + 1) as f64) / (nx as f64);
        let x0 = if k == 0 { x0_exact - pad.x } else { x0_exact };
        let x1 = if k + 1 == nx { x1_exact + pad.x } else { x1_exact };

        for j in 0..ny {
            let y0_exact = bmin.y + ext.y * (j as f64) / (ny as f64);
            let y1_exact = bmin.y + ext.y * ((j + 1) as f64) / (ny as f64);
            let y0 = if j == 0 { y0_exact - pad.y } else { y0_exact };
            let y1 = if j + 1 == ny { y1_exact + pad.y } else { y1_exact };

            for l in 0..nz {
                let z0_exact = bmin.z + ext.z * (l as f64) / (nz as f64);
                let z1_exact = bmin.z + ext.z * ((l + 1) as f64) / (nz as f64);
                let z0 = if l == 0 { z0_exact - pad.z } else { z0_exact };
                let z1 = if l + 1 == nz { z1_exact + pad.z } else { z1_exact };

                let cell_min = glam::DVec3::new(x0_exact, y0_exact, z0_exact);
                let cell_max = glam::DVec3::new(x1_exact, y1_exact, z1_exact);
                if !occupancy.intersects_cell(cell_min, cell_max) {
                    continue;
                }

                let (width_expr, depth_expr, height_expr, pos_exprs) =
                    if let (Some((smin, _)), Some(sext)) = (&sym_bbox, &sym_ext) {
                        let axis_exprs = |ax: usize, idx: usize, count: usize| -> (String, String) {
                            let lo_f = if idx == 0 { -0.02 } else { idx as f64 / count as f64 };
                            let hi_f = if idx + 1 == count { 1.02 } else { (idx + 1) as f64 / count as f64 };
                            let w_f = hi_f - lo_f;
                            let m_f = 0.5 * (lo_f + hi_f);
                            let size_e = format!("({})*({})", sext[ax], format_split_coord(w_f));
                            let pos_e = expr_add(&smin[ax], &format!("({})*({})", sext[ax], format_split_coord(m_f)));
                            (size_e, pos_e)
                        };
                        let (wx, px) = axis_exprs(0, k, nx);
                        let (wy, py) = axis_exprs(1, j, ny);
                        let (wz, pz) = axis_exprs(2, l, nz);
                        (wx, wy, wz, [px, py, pz])
                    } else {
                        (
                            format_split_coord(x1 - x0),
                            format_split_coord(y1 - y0),
                            format_split_coord(z1 - z0),
                            [
                                format_split_coord(0.5 * (x0 + x1)),
                                format_split_coord(0.5 * (y0 + y1)),
                                format_split_coord(0.5 * (z0 + z1)),
                            ],
                        )
                    };

                let clip_box = GeometryFeature {
                    name: format!("{name} 切块 ({},{},{})", k + 1, j + 1, l + 1),
                    kind: GeometryKind::Box {
                        width: width_expr,
                        depth: depth_expr,
                        height: height_expr,
                    },
                    position: pos_exprs,
                    material: mat,
                };
                let cand = GeometryFeature {
                    name: format!("{name} ({},{},{})", k + 1, j + 1, l + 1),
                    kind: GeometryKind::Boolean {
                        op: crate::model::BooleanOp::Intersection,
                        a: Box::new(base.clone()),
                        b: Box::new(clip_box),
                    },
                    position: ["0".to_owned(), "0".to_owned(), "0".to_owned()],
                    material: mat,
                };
                if crate::geometry::validate_feature(&cand, params, 1).is_ok() {
                    out.push(cand);
                }
            }
        }
    }

    if out.len() <= 1 {
        return Err(format!(
            "分割: 当前分段 ({nx}×{ny}×{nz}) 未将「{name}」切分为多个有效子块，请调整分段数。"
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod cad_ops_tests {
    use super::*;
    use crate::geometry::resolve_features;
    use crate::model::{BooleanOp, Project, WorkPlane};

    fn resolve_slice(feats: &[GeometryFeature], params: &HashMap<String, f64>) -> Vec<crate::geometry::ResolvedFeature> {
        let mut p = Project::demo();
        p.geometry = feats.to_vec();
        resolve_features(&p, params).unwrap()
    }

    #[test]
    fn scale_geometry_supports_extrude2d_revolve2d_imported_and_boolean() {
        let params: HashMap<String, f64> = [("W".into(), 0.04)].into_iter().collect();

        // 1. Extrude2D with function-comma expression & fillet
        let mut ext = GeometryFeature {
            name: "ext".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "0, 0; max(W, 0.02), 0; W, 0.03; 0, 0.03".into(),
                height: "0.02".into(),
                plane: WorkPlane::XY,
                fillet_radius: "0.002".into(),
            },
            position: ["0.01".into(), "0".into(), "0".into()],
            material: 0,
        };
        let b0 = resolve_slice(&[ext.clone()], &params)[0].bbox;
        scale_geometry_feature(&mut ext, "2.0", &params).unwrap();
        let b1 = resolve_slice(&[ext], &params)[0].bbox;
        assert!(((b1.extents().x / b0.extents().x) - 2.0).abs() < 1e-6);
        assert!(((b1.extents().z / b0.extents().z) - 2.0).abs() < 1e-6);

        // 2. Revolve2D preserves angle_deg while scaling profile & radius
        let mut rev = GeometryFeature {
            name: "rev".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "0.01, 0; 0.03, 0; 0.03, 0.04; 0.01, 0.04".into(),
                angle_deg: "270".into(),
                plane: WorkPlane::XZ,
                fillet_radius: "".into(),
                segments: 24,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let rb0 = resolve_slice(&[rev.clone()], &params)[0].bbox;
        scale_geometry_feature(&mut rev, "1.5", &params).unwrap();
        let rb1 = resolve_slice(&[rev], &params)[0].bbox;
        assert!(((rb1.extents().x / rb0.extents().x) - 1.5).abs() < 1e-5);
        assert!(((rb1.extents().z / rb0.extents().z) - 1.5).abs() < 1e-5);

        // 3. Imported triangle soup preserves original vertices & scales symbolically with parameters
        let mut p_scale: HashMap<String, f64> = [("S".into(), 2.0)].into_iter().collect();
        let mut imp = GeometryFeature {
            name: "stl".into(),
            kind: GeometryKind::Imported {
                source: "tri.stl".into(),
                triangles: vec![[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]],
                scale: "1".into(),
            },
            position: ["0.5".into(), "0".into(), "0".into()],
            material: 0,
        };
        scale_geometry_feature(&mut imp, "S", &p_scale).unwrap();
        // Original vertex coordinate remains unbaked (1.0)
        if let GeometryKind::Imported { triangles, .. } = &imp.kind {
            assert!((triangles[0][1][0] - 1.0).abs() < 1e-6);
        } else {
            panic!("expected Imported");
        }
        // At S=2: x_max = 1*2 + 0.5*2 = 3.0; after updating S=3: x_max = 1*3 + 0.5*3 = 4.5
        let ib2 = resolve_slice(&[imp.clone()], &p_scale)[0].bbox;
        assert!((ib2.max.x - 3.0).abs() < 1e-5, "at S=2 expected 3.0, got {}", ib2.max.x);
        p_scale.insert("S".into(), 3.0);
        let ib3 = resolve_slice(&[imp], &p_scale)[0].bbox;
        assert!((ib3.max.x - 4.5).abs() < 1e-5, "at S=3 expected 4.5, got {}", ib3.max.x);

        // 4. Boolean recursively scales both operands
        let mut boolean = GeometryFeature {
            name: "bool".into(),
            kind: GeometryKind::Boolean {
                op: BooleanOp::Union,
                a: Box::new(GeometryFeature {
                    name: "a".into(),
                    kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "0.04".into() },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: 0,
                }),
                b: Box::new(GeometryFeature {
                    name: "b".into(),
                    kind: GeometryKind::Cylinder { radius: "0.01".into(), height: "0.06".into() },
                    position: ["0.02".into(), "0".into(), "0".into()],
                    material: 0,
                }),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let bb0 = resolve_slice(&[boolean.clone()], &params)[0].bbox;
        scale_geometry_feature(&mut boolean, "2.0", &params).unwrap();
        let bb1 = resolve_slice(&[boolean], &params)[0].bbox;
        assert!(((bb1.extents().x / bb0.extents().x) - 2.0).abs() < 1e-5);
        assert!(((bb1.extents().z / bb0.extents().z) - 2.0).abs() < 1e-5);
    }

    #[test]
    fn split_geometry_supports_cylinder_and_extrude2d_along_axis() {
        let params = HashMap::new();

        // Cylinder Z-split uses exact parametric Cylinder fast path; off-axis (2,1,2) uses Boolean split
        let cyl = GeometryFeature {
            name: "cyl".into(),
            kind: GeometryKind::Cylinder { radius: "0.02".into(), height: "0.12".into() },
            position: ["0.01".into(), "-0.02".into(), "0.05".into()],
            material: 0,
        };
        let c_quad = split_geometry_feature(&cyl, 2, 1, 2, &params).unwrap();
        assert_eq!(c_quad.len(), 4);
        assert!(c_quad.iter().all(|f| matches!(f.kind, GeometryKind::Boolean { op: BooleanOp::Intersection, .. })));

        let c_parts = split_geometry_feature(&cyl, 1, 1, 3, &params).unwrap();
        assert_eq!(c_parts.len(), 3);
        assert!(c_parts.iter().all(|f| matches!(f.kind, GeometryKind::Cylinder { .. })));
        let c_orig = resolve_slice(&[cyl], &params)[0].bbox;
        let c_res = resolve_slice(&c_parts, &params);
        let z_min = c_res.iter().map(|f| f.bbox.min.z).fold(f64::INFINITY, f64::min);
        let z_max = c_res.iter().map(|f| f.bbox.max.z).fold(f64::NEG_INFINITY, f64::max);
        assert!((z_min - c_orig.min.z).abs() < 1e-9);
        assert!((z_max - c_orig.max.z).abs() < 1e-9);

        // Extrude2D on XZ plane splits along Y via exact parametric fast path, and along X via Boolean
        let ext = GeometryFeature {
            name: "slab".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "0, 0; 0.04, 0; 0.04, 0.03; 0, 0.03".into(),
                height: "0.08".into(),
                plane: WorkPlane::XZ,
                fillet_radius: "".into(),
            },
            position: ["0".into(), "0.02".into(), "0".into()],
            material: 0,
        };
        let e_orig = resolve_slice(&[ext.clone()], &params)[0].bbox;
        let e_parts = split_geometry_feature(&ext, 1, 4, 1, &params).unwrap();
        assert_eq!(e_parts.len(), 4);
        assert!(e_parts.iter().all(|f| matches!(f.kind, GeometryKind::Extrude2D { .. })));
        let e_res = resolve_slice(&e_parts, &params);
        let y_min = e_res.iter().map(|f| f.bbox.min.y).fold(f64::INFINITY, f64::min);
        let y_max = e_res.iter().map(|f| f.bbox.max.y).fold(f64::NEG_INFINITY, f64::max);
        assert!((y_min - e_orig.min.y).abs() < 1e-9);
        assert!((y_max - e_orig.max.y).abs() < 1e-9);

        let e_x_parts = split_geometry_feature(&ext, 2, 1, 1, &params).unwrap();
        assert_eq!(e_x_parts.len(), 2);
        let e_x_res = resolve_slice(&e_x_parts, &params);
        let x_min = e_x_res.iter().map(|f| f.bbox.min.x).fold(f64::INFINITY, f64::min);
        let x_max = e_x_res.iter().map(|f| f.bbox.max.x).fold(f64::NEG_INFINITY, f64::max);
        assert!((x_min - e_orig.min.x).abs() < 1e-6);
        assert!((x_max - e_orig.max.x).abs() < 1e-6);
    }

    #[test]
    fn split_geometry_supports_all_shape_types_and_skips_empty_cells() {
        let params = HashMap::new();

        // 1. Sphere 2x2x2 octant split preserves exact union bbox and volume under meshing
        let sph = GeometryFeature {
            name: "sph".into(),
            kind: GeometryKind::Sphere { radius: "0.05".into() },
            position: ["0.01".into(), "-0.02".into(), "0.03".into()],
            material: 0,
        };
        let sph_orig = resolve_slice(&[sph.clone()], &params)[0].bbox;
        let sph_parts = split_geometry_feature(&sph, 2, 2, 2, &params).unwrap();
        assert_eq!(sph_parts.len(), 8);
        let sph_res = resolve_slice(&sph_parts, &params);
        let mut sph_union = Bounds::empty();
        for f in &sph_res {
            sph_union.union(&f.bbox);
        }
        assert!((sph_union.min - sph_orig.min).length() < 1e-6);
        assert!((sph_union.max - sph_orig.max).length() < 1e-6);

        // 2. Torus 3x3x1 split automatically skips the empty center hole cell (returns 8, not 9)
        let torus = GeometryFeature {
            name: "torus".into(),
            kind: GeometryKind::Torus {
                major_radius: "0.05".into(),
                minor_radius: "0.012".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let t_parts = split_geometry_feature(&torus, 3, 3, 1, &params).unwrap();
        assert_eq!(t_parts.len(), 8, "3x3x1 torus split must skip empty center hole cell");
        let _t_res = resolve_slice(&t_parts, &params);

        // 3. Cone, Revolve2D, Boolean, Fillet, Mirror, and closed Imported all split cleanly
        let cone = GeometryFeature {
            name: "cone".into(),
            kind: GeometryKind::Cone {
                bottom_radius: "0.04".into(),
                top_radius: "0.01".into(),
                height: "0.08".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let cone_parts = split_geometry_feature(&cone, 2, 1, 2, &params).unwrap();
        assert_eq!(cone_parts.len(), 4);
        let _ = resolve_slice(&cone_parts, &params);

        let rev = GeometryFeature {
            name: "rev".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "0.02, 0; 0.05, 0; 0.05, 0.04; 0.02, 0.04".into(),
                angle_deg: "360".into(),
                plane: WorkPlane::XZ,
                fillet_radius: "".into(),
                segments: 24,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let rev_parts = split_geometry_feature(&rev, 2, 2, 1, &params).unwrap();
        assert_eq!(rev_parts.len(), 4);
        let _ = resolve_slice(&rev_parts, &params);

        let boolean = GeometryFeature {
            name: "union".into(),
            kind: GeometryKind::Boolean {
                op: BooleanOp::Union,
                a: Box::new(GeometryFeature {
                    name: "a".into(),
                    kind: GeometryKind::Box { width: "0.06".into(), depth: "0.04".into(), height: "0.04".into() },
                    position: ["-0.02".into(), "0".into(), "0".into()],
                    material: 0,
                }),
                b: Box::new(GeometryFeature {
                    name: "b".into(),
                    kind: GeometryKind::Box { width: "0.06".into(), depth: "0.04".into(), height: "0.04".into() },
                    position: ["0.02".into(), "0".into(), "0".into()],
                    material: 0,
                }),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let b_parts = split_geometry_feature(&boolean, 2, 1, 1, &params).unwrap();
        assert_eq!(b_parts.len(), 2);
        let _ = resolve_slice(&b_parts, &params);

        // Closed unit cube as Imported mesh
        let v = [
            [0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let cube_tris = vec![
            [v[0], v[2], v[1]], [v[0], v[3], v[2]],
            [v[4], v[5], v[6]], [v[4], v[6], v[7]],
            [v[0], v[1], v[5]], [v[0], v[5], v[4]],
            [v[2], v[3], v[7]], [v[2], v[7], v[6]],
            [v[1], v[2], v[6]], [v[1], v[6], v[5]],
            [v[3], v[0], v[4]], [v[3], v[4], v[7]],
        ];
        let imp = GeometryFeature {
            name: "cube_stl".into(),
            kind: GeometryKind::Imported {
                source: "cube.stl".into(),
                triangles: cube_tris,
                scale: "0.04".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let imp_parts = split_geometry_feature(&imp, 2, 1, 1, &params).unwrap();
        assert_eq!(imp_parts.len(), 2);
        let _ = resolve_slice(&imp_parts, &params);

        // 4. Fillet and Mirror also split cleanly and export valid Gmsh .geo scripts
        let fillet = GeometryFeature {
            name: "fillet_box".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(GeometryFeature {
                    name: "b".into(),
                    kind: GeometryKind::Box { width: "0.06".into(), depth: "0.06".into(), height: "0.06".into() },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: 0,
                }),
                radius: "0.005".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let fil_parts = split_geometry_feature(&fillet, 2, 1, 1, &params).unwrap();
        assert_eq!(fil_parts.len(), 2);
        let _ = resolve_slice(&fil_parts, &params);

        let mirror = GeometryFeature {
            name: "mir_cyl".into(),
            kind: GeometryKind::Mirror {
                source: Box::new(GeometryFeature {
                    name: "c".into(),
                    kind: GeometryKind::Cylinder { radius: "0.02".into(), height: "0.06".into() },
                    position: ["0.03".into(), "0".into(), "0".into()],
                    material: 0,
                }),
                axis: crate::model::MirrorAxis::X,
                offset: "0".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let mir_parts = split_geometry_feature(&mirror, 1, 1, 2, &params).unwrap();
        assert_eq!(mir_parts.len(), 2);
        let _ = resolve_slice(&mir_parts, &params);

        // 5. Meshing volume conservation on split Sphere (2x1x1) and Gmsh .geo export
        let sph_halves = split_geometry_feature(&sph, 2, 1, 1, &params).unwrap();
        assert_eq!(sph_halves.len(), 2);
        let mut p_orig = Project::demo();
        p_orig.mesh.preset = crate::model::MeshPreset::Coarser;
        p_orig.geometry = vec![sph.clone()];
        let m_orig = crate::mesh::generate_mesh(&p_orig, &params).unwrap();
        let mut p_split = p_orig.clone();
        p_split.geometry = sph_halves;
        let m_split = crate::mesh::generate_mesh(&p_split, &params).unwrap();
        let vol_of = |m: &crate::mesh::MeshData| -> f64 {
            m.tets
                .iter()
                .map(|&[a, b, c, d]| {
                    let pa = m.node_vec(a);
                    let pb = m.node_vec(b);
                    let pc = m.node_vec(c);
                    let pd = m.node_vec(d);
                    ((pb - pa).cross(pc - pa).dot(pd - pa)).abs() / 6.0
                })
                .sum()
        };
        let v_orig = vol_of(&m_orig);
        let v_split = vol_of(&m_split);
        assert!(v_orig > 0.0 && v_split > 0.0);
        assert!(
            ((v_split - v_orig) / v_orig).abs() < 0.08,
            "split sphere meshed volume {v_split:.6e} drifted from original {v_orig:.6e}"
        );
        let geo = crate::gmsh::build_gmsh_geo(
            &p_split,
            &params,
            &crate::gmsh::GmshOptions::default(),
        )
        .unwrap();
        assert!(geo.contains("BooleanIntersection"));

        // Guards: zero count and >27 total are rejected; 1x1x1 returns identity
        assert!(split_geometry_feature(&sph, 0, 1, 1, &params).is_err());
        assert!(split_geometry_feature(&sph, 4, 3, 3, &params).is_err());
        assert_eq!(split_geometry_feature(&sph, 1, 1, 1, &params).unwrap().len(), 1);
    }

    #[test]
    fn split_preserves_thin_flange_and_meshes_curved_3x1x1_form_union() {
        let params = HashMap::new();

        // 1. Thin-walled L-bracket Extrude2D (3 mm flange in 100 mm span) split 2x2x1 must keep
        // all 3 occupied quadrants (lower-left, upper-left, lower-right) and drop only the empty upper-right.
        let l_bracket = GeometryFeature {
            name: "l_bracket".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "0,0; 0.1,0; 0.1,0.003; 0.003,0.003; 0.003,0.1; 0,0.1".into(),
                height: "0.02".into(),
                plane: WorkPlane::XY,
                fillet_radius: String::new(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let parts = split_geometry_feature(&l_bracket, 2, 2, 1, &params).unwrap();
        assert_eq!(
            parts.len(),
            3,
            "thin 3mm flange quadrant must not be silently dropped by split"
        );

        // 2. Curved 3x1x1 Sphere split must mesh cleanly under default FormUnion (off-center cut planes).
        let sph = GeometryFeature {
            name: "sph3".into(),
            kind: GeometryKind::Sphere { radius: "0.05".into() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let sph3 = split_geometry_feature(&sph, 3, 1, 1, &params).unwrap();
        assert_eq!(sph3.len(), 3);
        let mut proj = Project::demo();
        proj.geometry_finalization = crate::model::GeometryFinalization::FormUnion;
        proj.mesh.preset = crate::model::MeshPreset::Coarser;
        proj.geometry = sph3;
        let mesh = crate::mesh::generate_mesh(&proj, &params)
            .expect("3x1x1 split sphere must mesh cleanly under default FormUnion");
        assert_eq!(mesh.domains.len(), 3);
        assert!(!mesh.tets.is_empty());

        // 3. Parameterized Sphere split stays live-parametric when R doubles (no fixed-bbox truncation).
        let mut p1 = HashMap::new();
        p1.insert("R".to_owned(), 0.05);
        let param_sph = GeometryFeature {
            name: "param_sph".into(),
            kind: GeometryKind::Sphere { radius: "R".into() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let param_halves = split_geometry_feature(&param_sph, 2, 1, 1, &p1).unwrap();
        assert_eq!(param_halves.len(), 2);
        let mut p2 = HashMap::new();
        p2.insert("R".to_owned(), 0.10);
        let mut proj_p = Project::demo();
        proj_p.geometry = param_halves;
        let resolved_p2 = resolve_features(&proj_p, &p2).unwrap();
        assert_eq!(resolved_p2.len(), 2);
        let mut union_bbox = crate::geometry::Bounds::empty();
        for f in &resolved_p2 {
            union_bbox.union(&f.bbox);
        }
        assert!(
            (union_bbox.min.x - (-0.10)).abs() < 1e-9 && (union_bbox.max.x - 0.10).abs() < 1e-9,
            "doubled R=0.10 split sphere should span [-0.10, 0.10] without truncation, got [{}, {}]",
            union_bbox.min.x,
            union_bbox.max.x
        );
        assert!(
            (resolved_p2[0].bbox.max.x - 0.0).abs() < 1e-9 && (resolved_p2[1].bbox.min.x - 0.0).abs() < 1e-9,
            "cut plane must remain flush at x = 0 after parameter update"
        );

        // 4. Multi-thousand-triangle closed Imported mesh splits and previews rapidly via ImportedRayGrid.
        let mut big_tris: Vec<[[f32; 3]; 3]> = Vec::with_capacity(12 * 16 * 16);
        let n_sub = 16usize;
        let push_grid_face = |tris: &mut Vec<[[f32; 3]; 3]>, origin: [f32; 3], u: [f32; 3], v: [f32; 3]| {
            for iu in 0..n_sub {
                let s0 = iu as f32 / n_sub as f32;
                let s1 = (iu + 1) as f32 / n_sub as f32;
                for iv in 0..n_sub {
                    let t0 = iv as f32 / n_sub as f32;
                    let t1 = (iv + 1) as f32 / n_sub as f32;
                    let pt = |s: f32, t: f32| [
                        origin[0] + u[0] * s + v[0] * t,
                        origin[1] + u[1] * s + v[1] * t,
                        origin[2] + u[2] * s + v[2] * t,
                    ];
                    let p00 = pt(s0, t0);
                    let p10 = pt(s1, t0);
                    let p11 = pt(s1, t1);
                    let p01 = pt(s0, t1);
                    tris.push([p00, p10, p11]);
                    tris.push([p00, p11, p01]);
                }
            }
        };
        push_grid_face(&mut big_tris, [0.0, 0.0, 0.0], [0.0, 0.06, 0.0], [0.06, 0.0, 0.0]);
        push_grid_face(&mut big_tris, [0.0, 0.0, 0.06], [0.06, 0.0, 0.0], [0.0, 0.06, 0.0]);
        push_grid_face(&mut big_tris, [0.0, 0.0, 0.0], [0.06, 0.0, 0.0], [0.0, 0.0, 0.06]);
        push_grid_face(&mut big_tris, [0.0, 0.06, 0.0], [0.0, 0.0, 0.06], [0.06, 0.0, 0.0]);
        push_grid_face(&mut big_tris, [0.0, 0.0, 0.0], [0.0, 0.0, 0.06], [0.0, 0.06, 0.0]);
        push_grid_face(&mut big_tris, [0.06, 0.0, 0.0], [0.0, 0.06, 0.0], [0.0, 0.0, 0.06]);
        let big_imp = GeometryFeature {
            name: "dense_imported".into(),
            kind: GeometryKind::Imported {
                source: "dense.stl".into(),
                triangles: big_tris,
                scale: "1".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let imp_parts = split_geometry_feature(&big_imp, 2, 2, 1, &params).unwrap();
        assert_eq!(imp_parts.len(), 4);
        let mut proj_imp = Project::demo();
        proj_imp.geometry = imp_parts;
        let resolved_imp = resolve_features(&proj_imp, &params).unwrap();
        let prev = crate::geometry::build_preview(&resolved_imp);
        assert!(!prev.tris.is_empty());
    }

    #[test]
    fn split_boolean_thin_web_empty_slot_revolve_param_and_disjoint_tori() {
        let params = HashMap::new();

        // 1. Boolean::Union with thin middle web (Y in [0.06, 0.085]) split 3x1x1 must retain all 3 cells.
        let col_l = GeometryFeature {
            name: "col_l".into(),
            kind: GeometryKind::Box { width: "0.2".into(), depth: "1.0".into(), height: "1.0".into() },
            position: ["0.1".into(), "0.5".into(), "0.5".into()],
            material: 0,
        };
        let col_r = GeometryFeature {
            name: "col_r".into(),
            kind: GeometryKind::Box { width: "0.2".into(), depth: "1.0".into(), height: "1.0".into() },
            position: ["0.9".into(), "0.5".into(), "0.5".into()],
            material: 0,
        };
        let web = GeometryFeature {
            name: "web".into(),
            kind: GeometryKind::Box { width: "1.0".into(), depth: "0.025".into(), height: "1.0".into() },
            position: ["0.5".into(), "0.0725".into(), "0.5".into()],
            material: 0,
        };
        let cols = GeometryFeature {
            name: "cols".into(),
            kind: GeometryKind::Boolean { op: BooleanOp::Union, a: Box::new(col_l), b: Box::new(col_r) },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let bridge = GeometryFeature {
            name: "bridge".into(),
            kind: GeometryKind::Boolean { op: BooleanOp::Union, a: Box::new(cols), b: Box::new(web) },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let bridge_parts = split_geometry_feature(&bridge, 3, 1, 1, &params).unwrap();
        assert_eq!(bridge_parts.len(), 3, "thin Boolean::Union web must not be dropped in middle cell");

        // 2. Boolean::Difference with through-slot X in [0.285, 0.715] split 7x1x1 must skip empty slot cells.
        let cube = GeometryFeature {
            name: "cube".into(),
            kind: GeometryKind::Box { width: "1.0".into(), depth: "1.0".into(), height: "1.0".into() },
            position: ["0.5".into(), "0.5".into(), "0.5".into()],
            material: 0,
        };
        let slot = GeometryFeature {
            name: "slot".into(),
            kind: GeometryKind::Box { width: "0.43".into(), depth: "1.2".into(), height: "1.2".into() },
            position: ["0.5".into(), "0.5".into(), "0.5".into()],
            material: 0,
        };
        let slotted = GeometryFeature {
            name: "slotted".into(),
            kind: GeometryKind::Boolean { op: BooleanOp::Difference, a: Box::new(cube), b: Box::new(slot) },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let slot_parts = split_geometry_feature(&slotted, 7, 1, 1, &params).unwrap();
        assert_eq!(
            slot_parts.len(),
            4,
            "cells [2/7,3/7], [3/7,4/7], [4/7,5/7] inside the through-slot must be skipped"
        );
        let mut proj_slot = Project::demo();
        proj_slot.mesh.preset = crate::model::MeshPreset::Coarser;
        proj_slot.geometry = slot_parts;
        let mesh_slot = crate::mesh::generate_mesh(&proj_slot, &params)
            .expect("slotted split parts must mesh cleanly without empty domains");
        assert_eq!(mesh_slot.domains.len(), 4);

        // 3. Parameterized 360-deg Revolve2D split scales live when outer radius R doubles.
        let mut p1 = HashMap::new();
        p1.insert("R".to_owned(), 0.05);
        let rev = GeometryFeature {
            name: "param_rev".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "0.02,0; R,0; R,0.04; 0.02,0.04".into(),
                angle_deg: "360".into(),
                plane: WorkPlane::XZ,
                fillet_radius: String::new(),
                segments: 24,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let rev_halves = split_geometry_feature(&rev, 2, 1, 1, &p1).unwrap();
        assert_eq!(rev_halves.len(), 2);
        let mut p2 = HashMap::new();
        p2.insert("R".to_owned(), 0.10);
        let mut proj_rev = Project::demo();
        proj_rev.geometry = rev_halves;
        let resolved_rev = resolve_features(&proj_rev, &p2).unwrap();
        let mut rev_bbox = crate::geometry::Bounds::empty();
        for f in &resolved_rev {
            rev_bbox.union(&f.bbox);
        }
        assert!(
            (rev_bbox.min.x - (-0.10)).abs() < 1e-9 && (rev_bbox.max.x - 0.10).abs() < 1e-9,
            "doubled R=0.10 split Revolve2D must span [-0.10, 0.10], got [{}, {}]",
            rev_bbox.min.x,
            rev_bbox.max.x
        );

        // 4. Two disjoint thin tori under FormUnion + Coarser must NOT bypass torus refinement/connectivity.
        let mut proj_tori = Project::demo();
        proj_tori.geometry_finalization = crate::model::GeometryFinalization::FormUnion;
        proj_tori.mesh.preset = crate::model::MeshPreset::Coarser;
        proj_tori.geometry = vec![
            GeometryFeature {
                name: "torus_a".into(),
                kind: GeometryKind::Torus { major_radius: "5.5".into(), minor_radius: "0.5".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: 0,
            },
            GeometryFeature {
                name: "torus_b".into(),
                kind: GeometryKind::Torus { major_radius: "5.5".into(), minor_radius: "0.5".into() },
                position: ["0".into(), "0".into(), "2.0".into()],
                material: 0,
            },
        ];
        let tori_mesh = crate::mesh::generate_mesh(&proj_tori, &params)
            .expect("disjoint tori must use torus-refined connected voxelization");
        assert_eq!(tori_mesh.domains.len(), 2);
        // Each torus with minor_radius=0.5 refined to eff_h=0.375 has > 1000 tets (vs broken ~12x12x1 grid).
        assert!(
            tori_mesh.tets.len() > 2000,
            "disjoint tori must not degrade to coarse disconnected grid, got {} tets",
            tori_mesh.tets.len()
        );

        // 5. Split thin torus (2x1x1) under FormUnion + Coarser must also inherit minor_radius refinement.
        let thin_torus = GeometryFeature {
            name: "thin_torus".into(),
            kind: GeometryKind::Torus { major_radius: "5.5".into(), minor_radius: "0.5".into() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let torus_halves = split_geometry_feature(&thin_torus, 2, 1, 1, &params).unwrap();
        assert_eq!(torus_halves.len(), 2);
        let mut proj_split_torus = Project::demo();
        proj_split_torus.geometry_finalization = crate::model::GeometryFinalization::FormUnion;
        proj_split_torus.mesh.preset = crate::model::MeshPreset::Coarser;
        proj_split_torus.geometry = torus_halves;
        let split_torus_mesh = crate::mesh::generate_mesh(&proj_split_torus, &params)
            .expect("2x1x1 split thin torus must mesh conformally under FormUnion");
        assert_eq!(split_torus_mesh.domains.len(), 2);
        assert!(
            split_torus_mesh.tets.len() > 1000,
            "split thin torus must preserve minor_radius refinement, got {} tets",
            split_torus_mesh.tets.len()
        );
    }
}
