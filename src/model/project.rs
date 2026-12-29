//! Top-level Project model, templates, functions, coordinate systems, and selections.

use super::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ExternalConfig {
    pub command: String,
    pub job_path: String,
}

impl Default for ExternalConfig {
    fn default() -> Self {
        Self {
            command: String::new(),
            job_path: "physiccraft_job/job.json".into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Project
// ---------------------------------------------------------------------------

/// A user-defined function (COMSOL 全局定义 › 函数): name(a, b) = expression.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    pub args: Vec<String>,
    pub expression: String,
    #[serde(default)]
    pub description: String,
}

impl FunctionDef {
    pub fn new(name: &str, args: &[&str], expression: &str, description: &str) -> Self {
        Self {
            name: name.into(),
            args: args.iter().map(|a| a.to_string()).collect(),
            expression: expression.into(),
            description: description.into(),
        }
    }
}

/// A named coordinate system (COMSOL 全局定义 › 坐标系): origin and a
/// rotation about the Z axis. Used as the array direction when requested.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoordSystem {
    pub name: String,
    pub x0: String,
    pub y0: String,
    pub z0: String,
    #[serde(default)]
    pub rot_z_deg: String,
    #[serde(default)]
    pub description: String,
}

impl CoordSystem {
    pub fn new(name: &str, x0: &str, y0: &str, z0: &str, rot_z_deg: &str, description: &str) -> Self {
        Self {
            name: name.into(),
            x0: x0.into(),
            y0: y0.into(),
            z0: z0.into(),
            rot_z_deg: rot_z_deg.into(),
            description: description.into(),
        }
    }
}

/// Resolve a Box Selection to the boundary condition it defines. Boundary ids
/// are deliberately *not* stored: they are re-picked from the spatial box by
/// the caller after every geometry rebuild.
impl BoxSelectionDef {
    pub fn to_heat_bc(&self, id: u32) -> HeatBc {
        HeatBc {
            id,
            boundary: 1,
            kind: self.kind.clone(),
            value: self.value.clone(),
            h: self.h.clone(),
            t_inf: self.t_inf.clone(),
            selection: Some(self.name.clone()),
        }
    }

    /// Pick the boundary whose centre is closest to the selection's centre,
    /// scanning the preview scene's boundaries (the same list the UI shows).
    /// Returns the boundary id, or None when nothing matches.
    pub fn resolve_boundary(&self, scene: &crate::geometry::PreviewScene, params: &HashMap<String, f64>) -> Option<u32> {
        let lo = crate::expr::eval(&self.min[0], params).ok()?;
        let hi = crate::expr::eval(&self.max[0], params).ok()?;
        let mut lo = [lo, lo, lo];
        let mut hi = [hi, hi, hi];
        for axis in 0..3 {
            let a = crate::expr::eval(&self.min[axis], params).ok()?;
            let b = crate::expr::eval(&self.max[axis], params).ok()?;
            lo[axis] = a.min(b);
            hi[axis] = a.max(b);
        }
        let target = [
            (lo[0] + hi[0]) * 0.5,
            (lo[1] + hi[1]) * 0.5,
            (lo[2] + hi[2]) * 0.5,
        ];
        let mut best: Option<(f64, u32)> = None;
        for b in &scene.boundaries {
            // Boundary centroid from the preview triangles carrying this id.
            let mut sum = [0.0f64; 3];
            let mut n = 0usize;
            for t in &scene.tris {
                if t.boundary_id == b.id {
                    for v in 0..3 {
                        sum[0] += t.p[v][0] as f64;
                        sum[1] += t.p[v][1] as f64;
                        sum[2] += t.p[v][2] as f64;
                    }
                    n += 3;
                }
            }
            if n == 0 {
                continue;
            }
            let centre = [sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64];
            let d2 = (centre[0] - target[0]).powi(2)
                + (centre[1] - target[1]).powi(2)
                + (centre[2] - target[2]).powi(2);
            if best.map(|(d, _)| d2 < d).unwrap_or(true) {
                best = Some((d2, b.id));
            }
        }
        best.map(|(_, id)| id)
    }
}

/// A user-defined variable (COMSOL 组件 › 定义 › 变量): name = expression,
/// evaluated after the global parameters and functions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VariableDef {
    pub name: String,
    pub expression: String,
    #[serde(default)]
    pub description: String,
}

impl VariableDef {
    pub fn new(name: &str, expression: &str, description: &str) -> Self {
        Self { name: name.into(), expression: expression.into(), description: description.into() }
    }
}

/// User-defined functions (COMSOL 全局定义 › 函数).
fn default_project_version() -> u32 {
    PROJECT_VERSION
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Project {
    pub format: String,
    #[serde(default = "default_project_version")]
    pub version: u32,
    /// Schema revision for forward/backward-compatible project JSON migrations.
    /// Legacy files without this field deserialize as `0` and are upgraded in `Project::from_json`.
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub parameters: Vec<Parameter>,
    #[serde(default)]
    pub functions: Vec<FunctionDef>,
    #[serde(default)]
    pub variables: Vec<VariableDef>,
    #[serde(default)]
    pub coord_systems: Vec<CoordSystem>,
    #[serde(default)]
    pub box_selections: Vec<BoxSelectionDef>,
    #[serde(default)]
    pub geometry: Vec<GeometryFeature>,
    #[serde(default = "default_finalization_legacy")]
    pub geometry_finalization: GeometryFinalization,
    #[serde(default)]
    pub identity_pairs: Vec<IdentityPair>,
    /// Distinguishes projects created/edited with Identity Pair support from legacy FormAssembly
    /// JSON files so legacy files keep disconnected domains until the user opts into continuity.
    #[serde(default)]
    pub identity_pairs_initialized: bool,
    #[serde(default)]
    pub materials: Vec<MaterialDef>,
    #[serde(default)]
    pub physics: PhysicsConfig,
    #[serde(default)]
    pub mesh: MeshSettings,
    #[serde(default)]
    pub study: StudyConfig,
    #[serde(default)]
    pub results: ResultsConfig,
    #[serde(default)]
    pub external: ExternalConfig,
}

impl Project {
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("序列化工程失败: {e}"))
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let raw: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("解析工程文件失败: {e}"))?;
        let has_current_section = raw
            .get("physics")
            .and_then(|ph| ph.get("current"))
            .is_some();
        let mut p: Project =
            serde_json::from_value(raw).map_err(|e| format!("解析工程文件失败: {e}"))?;
        if p.format != PROJECT_FORMAT {
            return Err(format!(
                "不是受支持的工程文件格式（format = {}）",
                p.format
            ));
        }
        if p.schema_version > PROJECT_SCHEMA_VERSION {
            return Err(format!(
                "工程文件 schema_version={} 高于当前软件支持的版本 ({PROJECT_SCHEMA_VERSION})，请升级 PhysicsCraft 后打开。",
                p.schema_version
            ));
        }
        if p.materials.is_empty() {
            return Err("工程文件缺少材料定义".to_owned());
        }
        p.ensure_domain_conditions(p.geometry.len().max(1));
        if !has_current_section && p.physics.current.boundaries.is_empty() && !p.geometry.is_empty() {
            let mut next_id = p.next_bc_id();
            for eb in &p.physics.electro.boundaries {
                match eb.kind {
                    ElectroBcKind::Ground => {
                        p.physics.current.boundaries.push(CurrentBc {
                            id: next_id,
                            boundary: eb.boundary,
                            kind: CurrentBcKind::Ground,
                            value: "0".into(),
                            selection: eb.selection.clone(),
                        });
                        next_id += 1;
                    }
                    ElectroBcKind::Potential => {
                        p.physics.current.boundaries.push(CurrentBc {
                            id: next_id,
                            boundary: eb.boundary,
                            kind: CurrentBcKind::Potential,
                            value: eb.value.clone(),
                            selection: eb.selection.clone(),
                        });
                        next_id += 1;
                    }
                    ElectroBcKind::SurfaceCharge => {}
                }
            }
            if p.physics.current.boundaries.is_empty() {
                let pot_val = if p.parameters.iter().any(|par| par.name == "V0") {
                    "V0".to_owned()
                } else {
                    "10".to_owned()
                };
                p.physics.current.boundaries.push(CurrentBc {
                    id: next_id,
                    boundary: 1,
                    kind: CurrentBcKind::Ground,
                    value: "0".into(),
                    selection: None,
                });
                p.physics.current.boundaries.push(CurrentBc {
                    id: next_id + 1,
                    boundary: 2,
                    kind: CurrentBcKind::Potential,
                    value: pot_val,
                    selection: None,
                });
            }
        }
        p.results.ensure_defaults();
        p.schema_version = PROJECT_SCHEMA_VERSION;
        Ok(p)
    }

    /// Resolve parameter values into a map.
    /// Built-in engineering template: steel cantilever beam harmonic frequency sweep (FRF).
    pub fn demo_cantilever_frf() -> Self {
        let mut p = Self::demo();
        p.name = "悬臂梁频域谐响应 (FRF)".into();
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::FrequencyDomain;
        p.study.freq_start_hz = "30".into();
        p.study.freq_end_hz = "140".into();
        p.study.freq_steps = 12;
        p.study.freq_log_scale = false;
        p.study.damping_alpha = "2.0".into();
        p.study.damping_beta = "1e-4".into();
        p.mesh.preset = MeshPreset::Coarser;
        p.mesh.element_order = ElementOrder::QuadraticP2;
        p.geometry = vec![GeometryFeature {
            name: "悬臂钢梁".into(),
            kind: GeometryKind::Box {
                width: "1.0".into(),
                depth: "0.1".into(),
                height: "0.1".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 6.min(p.materials.len().saturating_sub(1)),
        }];
        p.physics.solid.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "0, 0, 0".into(),
        }];
        // Box domain 0 boundary IDs: 1(-X), 2(+X), 3(-Y), 4(+Y), 5(-Z), 6(+Z)
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: 1,
                selection: None,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true; 3],
            },
            SolidBc {
                id: 2,
                boundary: 2,
                selection: None,
                kind: SolidBcKind::BoundaryLoad,
                values: ["0".into(), "0".into(), "-1e4".into()],
                mask: [true; 3],
            },
        ];
        p
    }

    /// Built-in engineering template: 3D microchannel laminar Poiseuille flow.
    pub fn demo_poiseuille_channel() -> Self {
        let mut p = Self::demo();
        p.name = "微流道层流 (Poiseuille)".into();
        p.physics.kind = PhysicsKind::LaminarFlow;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = MeshPreset::Normal;
        p.geometry = vec![GeometryFeature {
            name: "流体微通道".into(),
            kind: GeometryKind::Box {
                width: "0.2".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        if let Some(m) = p.materials.get_mut(0) {
            m.name = "流体介质".into();
            m.rho = "1000".into();
            m.mu = "0.05".into();
            m.k = "0.6".into();
            m.cp = "4180".into();
        }
        p.physics.fluid.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "0, 0, 0".into(),
        }];
        p.physics.fluid.fluid_domains.clear();
        p.physics.fluid.boundaries = vec![
            FluidBc { id: 1, boundary: 1, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 2, boundary: 2, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 3, boundary: 3, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 4, boundary: 4, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 5, boundary: 5, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 6, boundary: 6, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
        ];
        p
    }

    /// Built-in engineering template: 2-domain heatsink Conjugate Heat Transfer (solid + fluid).
    pub fn demo_heatsink_cht() -> Self {
        let mut p = Self::demo();
        p.name = "散热基板共轭传热 (CHT)".into();
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = MeshPreset::Normal;
        // Keep builtin Aluminum (index 1) intact for the substrate and append a dedicated coolant material.
        let al_idx = 1.min(p.materials.len().saturating_sub(1));
        let mut coolant = p.materials[0].clone();
        coolant.name = "冷却液 (水)".into();
        coolant.rho = "1000".into();
        coolant.mu = "0.05".into();
        coolant.k = "0.6".into();
        coolant.cp = "4180".into();
        let coolant_idx = p.materials.len();
        p.materials.push(coolant);
        p.geometry = vec![
            GeometryFeature {
                name: "发热铝基板".into(),
                kind: GeometryKind::Box {
                    width: "0.2".into(),
                    depth: "0.04".into(),
                    height: "0.02".into(),
                },
                position: ["0".into(), "0".into(), "-0.02".into()],
                material: al_idx,
            },
            GeometryFeature {
                name: "冷却流道".into(),
                kind: GeometryKind::Box {
                    width: "0.2".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0".into(), "0".into(), "0.01".into()],
                material: coolant_idx,
            },
        ];
        // Domain 1 is fluid, domain 0 is solid heatsink
        p.physics.fluid.fluid_domains = vec![1];
        p.physics.fluid.domain_sources = vec![
            DomainCondition { domain: 0, expression: "0, 0, 0".into() },
            DomainCondition { domain: 1, expression: "0, 0, 0".into() },
        ];
        // Domain 1 boundaries: 7(-X), 8(+X), 9(-Y), 10(+Y), 11(-Z), 12(+Z)
        p.physics.fluid.boundaries = vec![
            FluidBc { id: 1, boundary: 7, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.03".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 2, boundary: 8, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 3, boundary: 9, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 4, boundary: 10, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 5, boundary: 12, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
        ];
        p.physics.heat.domain_sources = vec![
            DomainCondition { domain: 0, expression: "5e5".into() },
            DomainCondition { domain: 1, expression: "0".into() },
        ];
        p.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: 7, selection: None, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "10".into(), t_inf: "293.15".into() },
        ];
        p
    }

    pub fn param_map(&self) -> HashMap<String, f64> {
        evaluate_parameters(&self.parameters).0
    }

    fn default_parameters() -> Vec<Parameter> {
        vec![
            Parameter { name: "L".into(), expression: "0.10".into(), description: "模型长度 (X 方向) [m]".into() },
            Parameter { name: "W".into(), expression: "0.06".into(), description: "模型宽度 (Y 方向) [m]".into() },
            Parameter { name: "H".into(), expression: "0.02".into(), description: "模型高度 (Z 方向) [m]".into() },
            Parameter { name: "Q0".into(), expression: "8e6".into(), description: "热源功率密度 [W/m³]".into() },
            Parameter { name: "Rq".into(), expression: "0.025".into(), description: "高斯热源特征半径 [m]".into() },
            Parameter { name: "h_conv".into(), expression: "15".into(), description: "表面对流换热系数 [W/(m²·K)]".into() },
            Parameter { name: "T_amb".into(), expression: "293.15".into(), description: "环境温度 [K]".into() },
            Parameter { name: "T_base".into(), expression: "293.15".into(), description: "底面固定温度 [K]".into() },
            Parameter { name: "k_al".into(), expression: "205".into(), description: "铝的导热系数 [W/(m·K)]".into() },
            Parameter { name: "rho0".into(), expression: "1e-6".into(), description: "体电荷密度 [C/m³]".into() },
            Parameter { name: "V0".into(), expression: "10".into(), description: "电极电势 [V]".into() },
        ]
    }

    fn default_functions() -> Vec<FunctionDef> {
        vec![FunctionDef::new("f", &["x"], "x^2*exp(-x^2)", "示例：单变量解析函数 f(x)")]
    }

    fn default_heat(domain_sources: Vec<DomainCondition>, boundaries: Vec<HeatBc>) -> HeatPhysics {
        HeatPhysics { domain_sources, boundaries }
    }

    fn default_electro(
        domain_sources: Vec<DomainCondition>,
        boundaries: Vec<ElectroBc>,
    ) -> ElectroPhysics {
        ElectroPhysics { domain_sources, boundaries }
    }

    fn default_cut_line() -> CutLineDef {
        CutLineDef {
            start: ["-L/2".into(), "0".into(), "H".into()],
            end: ["L/2".into(), "0".into(), "H".into()],
            samples: 80,
        }
    }

    fn default_probe() -> ProbeDef {
        ProbeDef { name: "探针 1 · 顶面中心".into(), x: "0".into(), y: "0".into(), z: "H".into() }
    }

    /// A new, simple, solvable block model.
    pub fn blank() -> Self {
        let materials = builtin_materials();
        let mut p = Self {
            format: PROJECT_FORMAT.into(),
            version: PROJECT_VERSION,
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "未命名模型".into(),
            parameters: Self::default_parameters(),
            functions: Self::default_functions(),
            variables: vec![VariableDef::new("T_max", "T_amb + 50", "示例：由参数推导出的温度上限 [K]")],
            coord_systems: vec![CoordSystem::new("csys1", "0", "0", "0", "0", "默认全局坐标系")],
            box_selections: Vec::new(),
            geometry: vec![GeometryFeature::box_feature("金属块", "L", "W", "H", 1)],
            geometry_finalization: GeometryFinalization::FormUnion,
            identity_pairs: Vec::new(),
            identity_pairs_initialized: true,
            materials,
            physics: PhysicsConfig {
                kind: PhysicsKind::HeatTransfer,
                heat: Self::default_heat(
                    vec![DomainCondition { domain: 0, expression: "Q0".into() }],
                    vec![],
                ),
                electro: Self::default_electro(
                    vec![DomainCondition { domain: 0, expression: "0".into() }],
                    vec![],
                ),
                current: CurrentPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0".into() }],
                    boundaries: vec![],
                },
                solid: SolidPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0, 0, 0".into() }],
                    boundaries: vec![],
                    ref_temperature: default_ref_temperature(),
                },
                fluid: FluidPhysics::default(),
            },
            mesh: MeshSettings { preset: MeshPreset::Normal, show_wireframe: true, element_order: ElementOrder::LinearP1, domain_size_factors: Vec::new(), imported_mesh_path: String::new(), feature_angle_deg: default_feature_angle_deg(), amr_enabled: false, amr_max_passes: default_amr_max_passes(), amr_refine_fraction: default_amr_refine_fraction() },
            study: StudyConfig {
                kind: StudyKind::Stationary,
                sweep_parameter: "h_conv".into(),
                sweep_values: "10, 25, 50, 100".into(),
                tolerance: "1e-8".into(),
                max_iterations: 4000,
                time_step: default_time_step(),
                time_steps: default_time_steps(),
                initial_temp: default_initial_temp(),
                eigen_modes: default_eigen_modes(),
                eigen_shift_hz: default_eigen_shift_hz(),
                freq_start_hz: default_freq_start_hz(),
                freq_end_hz: default_freq_end_hz(),
                freq_steps: default_freq_steps(),
                freq_log_scale: false,
                damping_alpha: default_damping_alpha(),
                damping_beta: default_damping_beta(),
                time_stepper: TimeStepperKind::Bdf1,
                adaptive_time_step: false,
                time_tol: default_time_tol(),
                buckling_modes: default_buckling_modes(),
                linear_solver: LinearSolverKind::IterativeCg,
                topo_vol_frac: default_topo_vol_frac(),
                topo_penalty: default_topo_penalty(),
                topo_filter_radius: String::new(),
                topo_max_iter: default_topo_max_iter(),
            },
            results: ResultsConfig {
                mode: DisplayMode::SurfaceContour,
                colormap: ColormapKind::Viridis,
                colorbar: true,
                clip_enabled: false,
                clip_axis: ClipAxis::X,
                clip_offset: 0.0,
                clip_show_slice: true,
                probes: vec![Self::default_probe()],
                cut_line: Self::default_cut_line(),
                active_case: 0,
                datasets: Vec::new(),
                plot_groups: Vec::new(),
                active_plot_group: None,
                next_ds_seq: 0,
                next_pg_seq: 0,
                derived_values: Vec::new(),
                next_dv_seq: 0,
                plot_quantity: PlotQuantity::Primary,
                vector_overlay: false,
                arrow_scale: default_arrow_scale(),
                arrow_max_count: default_arrow_max_count(),
                deform_enabled: true,
                deform_scale: 0.0,
                deform_show_undeformed: true,
                isosurface_enabled: false,
                isosurface_levels: default_iso_levels(),
                streamline_enabled: false,
                streamline_count: default_streamline_count(),
                streamline_max_steps: default_streamline_steps(),
            },
            external: ExternalConfig {
                command: String::new(),
                job_path: "physiccraft_job/job.json".into(),
            },
        };
        p.add_domain_defaults(0);
        p.results.ensure_defaults();
        p
    }

    /// Built-in one-click demo: aluminium heat-spreader block with a localised
    /// Gaussian heat source on top of a fixed-temperature base and convective
    /// cooling on the remaining faces.
    pub fn demo() -> Self {
        let materials = builtin_materials();
        let mut p = Self {
            format: PROJECT_FORMAT.into(),
            version: PROJECT_VERSION,
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "演示：带局部热源与对流散热的 3D 金属散热块".into(),
            parameters: vec![
                Parameter { name: "L".into(), expression: "0.12".into(), description: "散热块长度 (X) [m]".into() },
                Parameter { name: "W".into(), expression: "0.08".into(), description: "散热块宽度 (Y) [m]".into() },
                Parameter { name: "H".into(), expression: "0.02".into(), description: "散热块高度 (Z) [m]".into() },
                Parameter { name: "Q0".into(), expression: "4.0e7".into(), description: "热源峰值功率密度 [W/m³]".into() },
                Parameter { name: "Rq".into(), expression: "0.016".into(), description: "高斯热源特征半径 [m]".into() },
                Parameter { name: "h_conv".into(), expression: "28".into(), description: "表面对流换热系数 [W/(m²·K)]".into() },
                Parameter { name: "T_amb".into(), expression: "293.15".into(), description: "环境温度 [K]".into() },
                Parameter { name: "T_base".into(), expression: "293.15".into(), description: "底面固定温度 [K]".into() },
                Parameter { name: "k_al".into(), expression: "205".into(), description: "铝的导热系数 [W/(m·K)]".into() },
                Parameter { name: "rho0".into(), expression: "1e-6".into(), description: "体电荷密度 [C/m³]".into() },
                Parameter { name: "V0".into(), expression: "10".into(), description: "电极电势 [V]".into() },
                Parameter { name: "k_T_amb".into(), expression: "k_T(T_amb)".into(), description: "演示：由自定义函数 k_T(T) 求得的导热系数 [W/(m·K)]".into() },
            ],
            functions: vec![
                FunctionDef::new("f", &["x"], "x^2*exp(-x^2)", "示例：单变量解析函数 f(x)"),
                FunctionDef::new("k_T", &["T"], "205 - 0.1*(T - 293.15)", "示例：随温度变化的导热系数 k(T) [W/(m·K)]"),
            ],
            variables: vec![
                VariableDef::new("T_max", "T_amb + 50", "示例：由参数推导出的温度上限 [K]"),
                VariableDef::new("Q_avg", "Q0/2", "示例：高斯热源的平均功率密度 [W/m³]"),
            ],
            coord_systems: vec![
                CoordSystem::new("csys1", "0", "0", "0", "0", "全局坐标系（原点在模型中心）"),
                CoordSystem::new("csys_diag", "0", "0", "0", "45", "示例：绕 Z 轴旋转 45° 的坐标系"),
            ],
            box_selections: vec![
                BoxSelectionDef {
                    name: "sel_bottom".into(),
                    min: ["-L/2", "-W/2", "-H/2"].map(String::from),
                    max: ["L/2", "W/2", "-H/2"].map(String::from),
                    kind: HeatBcKind::Temperature,
                    value: "T_base".into(),
                    h: "0".into(),
                    t_inf: "0".into(),
                },
            ],
            geometry: vec![GeometryFeature::box_feature("散热块 (铝)", "L", "W", "H", 1)],
            geometry_finalization: GeometryFinalization::FormUnion,
            identity_pairs: Vec::new(),
            identity_pairs_initialized: true,
            materials,
            physics: PhysicsConfig {
                kind: PhysicsKind::HeatTransfer,
                heat: Self::default_heat(
                    vec![DomainCondition {
                        domain: 0,
                        expression: "Q0*exp(-(x^2+y^2)/(2*Rq^2))".into(),
                    }],
                    vec![],
                ),
                electro: Self::default_electro(
                    vec![DomainCondition { domain: 0, expression: "0".into() }],
                    vec![],
                ),
                current: CurrentPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0".into() }],
                    boundaries: vec![],
                },
                solid: SolidPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0, 0, 0".into() }],
                    boundaries: vec![],
                    ref_temperature: default_ref_temperature(),
                },
                fluid: FluidPhysics::default(),
            },
            mesh: MeshSettings { preset: MeshPreset::Normal, show_wireframe: true, element_order: ElementOrder::LinearP1, domain_size_factors: Vec::new(), imported_mesh_path: String::new(), feature_angle_deg: default_feature_angle_deg(), amr_enabled: false, amr_max_passes: default_amr_max_passes(), amr_refine_fraction: default_amr_refine_fraction() },
            study: StudyConfig {
                kind: StudyKind::Stationary,
                sweep_parameter: "h_conv".into(),
                sweep_values: "10, 25, 50, 100".into(),
                tolerance: "1e-8".into(),
                max_iterations: 4000,
                time_step: default_time_step(),
                time_steps: default_time_steps(),
                initial_temp: default_initial_temp(),
                eigen_modes: default_eigen_modes(),
                eigen_shift_hz: default_eigen_shift_hz(),
                freq_start_hz: default_freq_start_hz(),
                freq_end_hz: default_freq_end_hz(),
                freq_steps: default_freq_steps(),
                freq_log_scale: false,
                damping_alpha: default_damping_alpha(),
                damping_beta: default_damping_beta(),
                time_stepper: TimeStepperKind::Bdf1,
                adaptive_time_step: false,
                time_tol: default_time_tol(),
                buckling_modes: default_buckling_modes(),
                linear_solver: LinearSolverKind::IterativeCg,
                topo_vol_frac: default_topo_vol_frac(),
                topo_penalty: default_topo_penalty(),
                topo_filter_radius: String::new(),
                topo_max_iter: default_topo_max_iter(),
            },
            results: ResultsConfig {
                mode: DisplayMode::SurfaceContour,
                colormap: ColormapKind::Viridis,
                colorbar: true,
                clip_enabled: false,
                clip_axis: ClipAxis::X,
                clip_offset: 0.0,
                clip_show_slice: true,
                probes: vec![Self::default_probe()],
                cut_line: Self::default_cut_line(),
                active_case: 0,
                datasets: Vec::new(),
                plot_groups: Vec::new(),
                active_plot_group: None,
                next_ds_seq: 0,
                next_pg_seq: 0,
                derived_values: Vec::new(),
                next_dv_seq: 0,
                plot_quantity: PlotQuantity::Primary,
                vector_overlay: false,
                arrow_scale: default_arrow_scale(),
                arrow_max_count: default_arrow_max_count(),
                deform_enabled: true,
                deform_scale: 0.0,
                deform_show_undeformed: true,
                isosurface_enabled: false,
                isosurface_levels: default_iso_levels(),
                streamline_enabled: false,
                streamline_count: default_streamline_count(),
                streamline_max_steps: default_streamline_steps(),
            },
            external: ExternalConfig {
                command: String::new(),
                job_path: "physiccraft_job/job.json".into(),
            },
        };
        p.add_domain_defaults(0);
        p.results.ensure_defaults();
        p
    }

    pub fn next_bc_id(&self) -> u32 {
        let mut max_id = 0;
        for b in &self.physics.heat.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.electro.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.current.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.solid.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.fluid.boundaries {
            max_id = max_id.max(b.id);
        }
        max_id + 1
    }

    /// Append sensible default boundary conditions for a domain (boundary ids
    /// `domain*6+1 ..= domain*6+6`, bins -X,+X,-Y,+Y,-Z,+Z).
    pub fn add_domain_defaults(&mut self, domain: usize) {
        let base = (domain as u32) * 6;
        // Heat: bottom fixed temperature, everything else convective cooling.
        for bin in 0..6u32 {
            let boundary = base + bin + 1;
            let bc = if bin == 4 {
                HeatBc {
                    id: 0,
                    boundary,
                    kind: HeatBcKind::Temperature,
                    value: "T_base".into(),
                    h: "h_conv".into(),
                    t_inf: "T_amb".into(),
                    selection: None,
                }
            } else {
                HeatBc {
                    id: 0,
                    boundary,
                    kind: HeatBcKind::Convection,
                    value: "0".into(),
                    h: "h_conv".into(),
                    t_inf: "T_amb".into(),
                    selection: None,
                }
            };
            let id = self.next_bc_id();
            let mut bc = bc;
            bc.id = id;
            self.physics.heat.boundaries.push(bc);
        }
        // Electrostatics: ground on -X, potential on +X, neutral elsewhere.
        for (bin, kind, value) in [(0u32, ElectroBcKind::Ground, "0"), (1, ElectroBcKind::Potential, "V0")] {
            let id = self.next_bc_id();
            self.physics.electro.boundaries.push(ElectroBc {
                id,
                boundary: base + bin + 1,
                kind,
                value: value.into(),
                selection: None,
            });
        }
        // Electric Currents: ground on -X, potential on +X, insulated elsewhere.
        for (bin, kind, value) in [(0u32, CurrentBcKind::Ground, "0"), (1, CurrentBcKind::Potential, "V0")] {
            let id = self.next_bc_id();
            self.physics.current.boundaries.push(CurrentBc {
                id,
                boundary: base + bin + 1,
                kind,
                value: value.into(),
                selection: None,
            });
        }
        // Solid Mechanics: fixed constraint on -X, downward traction on +X (cantilever default).
        let id_fix = self.next_bc_id();
        self.physics.solid.boundaries.push(SolidBc {
            id: id_fix,
            boundary: base + 1,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
        });
        let id_load = self.next_bc_id();
        self.physics.solid.boundaries.push(SolidBc {
            id: id_load,
            boundary: base + 2,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "0".into(), "-1e6".into()],
            mask: [true, true, true],
            selection: None,
        });
        // Laminar Flow: velocity inlet on -X, pressure outlet on +X, no-slip walls elsewhere.
        let id_in = self.next_bc_id();
        self.physics.fluid.boundaries.push(FluidBc {
            id: id_in,
            boundary: base + 1,
            kind: FluidBcKind::Inlet,
            velocity: ["0.05".into(), "0".into(), "0".into()],
            pressure: "0".into(),
            selection: None,
        });
        let id_out = self.next_bc_id();
        self.physics.fluid.boundaries.push(FluidBc {
            id: id_out,
            boundary: base + 2,
            kind: FluidBcKind::Outlet,
            velocity: ["0".into(), "0".into(), "0".into()],
            pressure: "0".into(),
            selection: None,
        });
        self.ensure_domain_conditions(domain + 1);
    }

    pub fn ensure_domain_conditions(&mut self, domains: usize) {
        for d in 0..domains {
            if !self.physics.heat.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.heat.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.electro.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.electro.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.current.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.current.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.solid.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.solid.domain_sources.push(DomainCondition { domain: d, expression: "0, 0, 0".into() });
            }
            if !self.physics.fluid.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.fluid.domain_sources.push(DomainCondition { domain: d, expression: "0, 0, 0".into() });
            }
        }
        self.physics.heat.domain_sources.retain(|c| c.domain < domains);
        self.physics.electro.domain_sources.retain(|c| c.domain < domains);
        self.physics.current.domain_sources.retain(|c| c.domain < domains);
        self.physics.solid.domain_sources.retain(|c| c.domain < domains);
        self.physics.fluid.domain_sources.retain(|c| c.domain < domains);
    }

    /// Remove boundary conditions and domain conditions belonging to a removed
    /// geometry feature, shifting later domains down by one.
    pub fn remove_domain(&mut self, removed: usize) {
        let base = (removed as u32) * 6;
        let lo = base + 1;
        let hi = base + 6;
        self.physics.heat.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.heat.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics.electro.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.electro.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics.current.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.current.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics.solid.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.solid.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics.fluid.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.fluid.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.results.derived_values.retain(|dv| {
            let domain_removed = dv.kind.is_volume() && dv.domain == Some(removed);
            let boundary_removed =
                dv.kind.is_surface() && dv.boundary.is_some_and(|bid| bid >= lo && bid <= hi);
            !domain_removed && !boundary_removed
        });
        for dv in &mut self.results.derived_values {
            if let Some(d) = dv.domain {
                if d == removed {
                    dv.domain = None;
                } else if d > removed {
                    dv.domain = Some(d - 1);
                }
            }
            if let Some(bid) = dv.boundary {
                if bid >= lo && bid <= hi {
                    dv.boundary = None;
                } else if bid > hi {
                    dv.boundary = Some(bid - 6);
                }
            }
        }
        for conds in [
            &mut self.physics.heat.domain_sources,
            &mut self.physics.electro.domain_sources,
            &mut self.physics.current.domain_sources,
            &mut self.physics.solid.domain_sources,
            &mut self.physics.fluid.domain_sources,
        ] {
            conds.retain(|c| c.domain != removed);
            for c in conds.iter_mut() {
                if c.domain > removed {
                    c.domain -= 1;
                }
            }
        }
        self.physics.fluid.fluid_domains.retain(|&d| d != removed);
        for d in &mut self.physics.fluid.fluid_domains {
            if *d > removed {
                *d -= 1;
            }
        }
        self.mesh.domain_size_factors.retain(|(d, _)| *d != removed);
        for (d, _) in &mut self.mesh.domain_size_factors {
            if *d > removed {
                *d -= 1;
            }
        }
        self.identity_pairs.retain(|p| p.domain_a != removed && p.domain_b != removed);
        for p in &mut self.identity_pairs {
            if p.domain_a > removed {
                p.domain_a -= 1;
            }
            if p.domain_b > removed {
                p.domain_b -= 1;
            }
            for b in p.source_boundaries.iter_mut().chain(p.destination_boundaries.iter_mut()) {
                if *b > hi {
                    *b -= 6;
                }
            }
            let (lo_d, hi_d) = if p.domain_a <= p.domain_b {
                (p.domain_a, p.domain_b)
            } else {
                (p.domain_b, p.domain_a)
            };
            p.key = format!("{lo_d}|{hi_d}");
        }
    }

    /// Synchronize `project.identity_pairs` with newly detected assembly contact pairs,
    /// preserving each pair's `enabled` state and custom name when the domain-pair key matches.
    pub fn sync_identity_pairs(&mut self, detected: Vec<IdentityPair>) {
        if self.geometry_finalization != GeometryFinalization::FormAssembly {
            self.identity_pairs.clear();
            return;
        }
        let prev = std::mem::take(&mut self.identity_pairs);
        self.identity_pairs = detected
            .into_iter()
            .map(|mut p| {
                if let Some(old) = prev.iter().find(|o| {
                    (!o.key.is_empty() && o.key == p.key)
                        || (o.domain_a == p.domain_a && o.domain_b == p.domain_b)
                }) {
                    p.enabled = old.enabled;
                    if !old.name.trim().is_empty() {
                        p.name = old.name.clone();
                    }
                    p.thermal_conductance = old.thermal_conductance.clone();
                    p.contact_stiffness = old.contact_stiffness.clone();
                }
                p
            })
            .collect();
    }

    /// Return the active (enabled) identity pairs for solving / Elmer export, applying any
    /// `project.identity_pairs` enabled/disabled overrides onto `mesh_pairs`.
    pub fn active_identity_pairs(&self, mesh_pairs: &[IdentityPair]) -> Vec<IdentityPair> {
        if self.geometry_finalization != GeometryFinalization::FormAssembly {
            return Vec::new();
        }
        let default_en = self.identity_pairs_initialized;
        mesh_pairs
            .iter()
            .filter_map(|mp| {
                let matched = self.identity_pairs.iter().find(|pp| {
                    (!pp.key.is_empty() && pp.key == mp.key)
                        || (pp.domain_a == mp.domain_a && pp.domain_b == mp.domain_b)
                });
                let enabled = matched
                    .map(|pp| pp.enabled)
                    .unwrap_or(default_en && mp.enabled);
                if enabled && !mp.source_boundaries.is_empty() && !mp.destination_boundaries.is_empty() {
                    let mut p = mp.clone();
                    p.enabled = true;
                    if let Some(pp) = matched {
                        p.thermal_conductance = pp.thermal_conductance.clone();
                        p.contact_stiffness = pp.contact_stiffness.clone();
                    }
                    Some(p)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn domain_condition_expr(&self, physics: PhysicsKind, domain: usize) -> &str {
        let list = match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => &self.physics.heat.domain_sources,
            PhysicsKind::Electrostatics => &self.physics.electro.domain_sources,
            PhysicsKind::ElectricCurrents => &self.physics.current.domain_sources,
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => &self.physics.solid.domain_sources,
            PhysicsKind::LaminarFlow => &self.physics.fluid.domain_sources,
        };
        list.iter()
            .find(|c| c.domain == domain)
            .map(|c| c.expression.as_str())
            .unwrap_or(if physics.is_structural() || physics == PhysicsKind::LaminarFlow {
                "0, 0, 0"
            } else {
                "0"
            })
    }

    pub fn set_domain_condition(&mut self, physics: PhysicsKind, domain: usize, expr: String) {
        let list = match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => &mut self.physics.heat.domain_sources,
            PhysicsKind::Electrostatics => &mut self.physics.electro.domain_sources,
            PhysicsKind::ElectricCurrents => &mut self.physics.current.domain_sources,
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => &mut self.physics.solid.domain_sources,
            PhysicsKind::LaminarFlow => &mut self.physics.fluid.domain_sources,
        };
        if let Some(c) = list.iter_mut().find(|c| c.domain == domain) {
            c.expression = expr;
        } else {
            list.push(DomainCondition { domain, expression: expr });
        }
    }
}

#[cfg(test)]
mod schema_tests {
    use super::*;

    #[test]
    fn from_json_loads_minimal_legacy_schema_and_migrates() {
        let legacy = format!(
            r#"{{
                "format": "{PROJECT_FORMAT}",
                "version": 1,
                "name": "LegacyModel",
                "materials": [{{
                    "name": "Copper",
                    "k": "400",
                    "rho": "8960",
                    "cp": "385",
                    "eps_r": "1",
                    "sigma": "5.96e7"
                }}]
            }}"#
        );
        let p = Project::from_json(&legacy).expect("minimal legacy JSON should load cleanly");
        assert_eq!(p.schema_version, PROJECT_SCHEMA_VERSION);
        assert_eq!(p.name, "LegacyModel");
        assert_eq!(p.mesh.preset, MeshPreset::Normal);
        assert_eq!(p.study.kind, StudyKind::Stationary);
        assert_eq!(p.physics.kind, PhysicsKind::HeatTransfer);
        assert!(!p.results.datasets.is_empty(), "results defaults should be populated");
    }

    #[test]
    fn from_json_rejects_unsupported_future_schema_version() {
        let mut p = Project::blank();
        p.schema_version = PROJECT_SCHEMA_VERSION + 10;
        let json = p.to_json().unwrap();
        let err = Project::from_json(&json).expect_err("future schema_version must be rejected");
        assert!(err.contains("schema_version"), "unexpected error: {err}");
    }
}
