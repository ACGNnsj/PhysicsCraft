//! Model Wizard builder and built-in Application Library (8 classic solvable models).

use super::{
    SolidFormulation,
    CurrentBc, CurrentBcKind, CutLineDef, DomainCondition, ElectroBc, ElectroBcKind, ElementOrder,
    FluidBc, FluidBcKind, GeometryFeature, GeometryKind, HeatBc, HeatBcKind, MeshPreset, Parameter,
    PhysicsKind, ProbeDef, Project, SolidBc, SolidBcKind, StudyKind,
};

/// All supported physics interfaces in UI display order.
pub const ALL_PHYSICS: [PhysicsKind; 9] = [
    PhysicsKind::HeatTransfer,
    PhysicsKind::JouleHeating,
    PhysicsKind::SolidMechanics,
    PhysicsKind::ThermalStress,
    PhysicsKind::ElectroThermalStress,
    PhysicsKind::Electrostatics,
    PhysicsKind::ElectricCurrents,
    PhysicsKind::LaminarFlow,
    PhysicsKind::ConjugateHeatTransfer,
];

/// All supported study types in UI display order.
pub const ALL_STUDIES: [StudyKind; 7] = [
    StudyKind::Stationary,
    StudyKind::Parametric,
    StudyKind::Transient,
    StudyKind::Eigenfrequency,
    StudyKind::FrequencyDomain,
    StudyKind::LinearBuckling,
    StudyKind::TopologyOptimization,
];

/// Return the study types supported by the built-in solver for `physics`.
pub fn compatible_studies(physics: PhysicsKind) -> Vec<StudyKind> {
    let mut out = vec![StudyKind::Stationary, StudyKind::Parametric];
    if physics.uses_heat() || physics.uses_fluid() {
        out.push(StudyKind::Transient);
    }
    if physics.is_structural() {
        out.push(StudyKind::Eigenfrequency);
        out.push(StudyKind::LinearBuckling);
    }
    if physics == PhysicsKind::SolidMechanics {
        out.push(StudyKind::FrequencyDomain);
        out.push(StudyKind::TopologyOptimization);
    }
    out
}

/// Short user-facing summary of each physics interface for the Model Wizard.
pub fn physics_summary(physics: PhysicsKind) -> &'static str {
    match physics {
        PhysicsKind::HeatTransfer => "固体导热、体热源与边界对流/热通量",
        PhysicsKind::Electrostatics => "静电场电势分布、电容与介电边界",
        PhysicsKind::ElectricCurrents => "恒定电流传导、电势降与电流密度",
        PhysicsKind::JouleHeating => "电流焦耳热源与固体传热双向/单向耦合",
        PhysicsKind::SolidMechanics => "3D 线弹性/J2 弹塑性静力、模态、频域与屈曲",
        PhysicsKind::ThermalStress => "温度场热膨胀驱动的结构变形与应力",
        PhysicsKind::ElectroThermalStress => "电-热-结构三场耦合（焦耳热致热变形）",
        PhysicsKind::LaminarFlow => "不可压缩 Stokes/Navier-Stokes 层流速度与压力场",
        PhysicsKind::ConjugateHeatTransfer => "固体导热与冷却流体对流共轭传热",
    }
}

/// Short user-facing summary of each study type for the Model Wizard.
pub fn study_summary(study: StudyKind) -> &'static str {
    match study {
        StudyKind::Stationary => "求解平衡态稳态场分布",
        StudyKind::Parametric => "沿参数序列批量求解并绘制响应曲线",
        StudyKind::Transient => "按时间步推进瞬态演化（支持 BDF1/BDF2/CN）",
        StudyKind::Eigenfrequency => "提取结构前若干阶固有频率与振型",
        StudyKind::FrequencyDomain => "扫频求解结构阻尼谐响应（FRF 幅频/相频）",
        StudyKind::LinearBuckling => "计算压杆/薄壁结构的临界屈曲载荷因子 λ",
        StudyKind::TopologyOptimization => "基于 SIMP 变密度法最小化柔度并轻量化",
    }
}

/// Category filter for the built-in Application Library.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LibraryCategory {
    HeatAndFluid,
    Structural,
    ElectroMultiphysics,
}

impl LibraryCategory {
    pub const ALL: [LibraryCategory; 3] = [
        LibraryCategory::HeatAndFluid,
        LibraryCategory::Structural,
        LibraryCategory::ElectroMultiphysics,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LibraryCategory::HeatAndFluid => "传热与流体",
            LibraryCategory::Structural => "结构力学",
            LibraryCategory::ElectroMultiphysics => "电磁与多物理场",
        }
    }
}

/// Metadata + factory for a one-click built-in Application Library example.
pub struct AppLibraryEntry {
    pub id: &'static str,
    pub title: &'static str,
    pub category: LibraryCategory,
    pub physics: PhysicsKind,
    pub study: StudyKind,
    pub summary: &'static str,
    pub tags: &'static [&'static str],
    pub build: fn() -> Project,
}

/// Return the curated built-in Application Library (8 one-click solvable models).
pub fn application_library() -> &'static [AppLibraryEntry] {
    static ENTRIES: &[AppLibraryEntry] = &[
        AppLibraryEntry {
            id: "heat-block",
            title: "金属散热块稳态传热",
            category: LibraryCategory::HeatAndFluid,
            physics: PhysicsKind::HeatTransfer,
            study: StudyKind::Stationary,
            summary: "带局部体热源与顶部/侧面自然对流的 3D 铝合金散热块（120×80×20 mm），适合快速熟悉建模到后处理全流程。",
            tags: &["3D", "传热", "稳态", "对流"],
            build: Project::demo,
        },
        AppLibraryEntry {
            id: "busbar-joule",
            title: "铜母排焦耳热耦合",
            category: LibraryCategory::ElectroMultiphysics,
            physics: PhysicsKind::JouleHeating,
            study: StudyKind::Stationary,
            summary: "120×30×10 mm 铜母排两端施加 50 mV 压降，求解电流密度、焦耳热源与表面对流散热下的稳态温升。",
            tags: &["3D", "焦耳热", "电-热耦合", "铜母排"],
            build: demo_busbar_joule,
        },
        AppLibraryEntry {
            id: "cantilever-modal",
            title: "悬臂钢梁特征频率与模态",
            category: LibraryCategory::Structural,
            physics: PhysicsKind::SolidMechanics,
            study: StudyKind::Eigenfrequency,
            summary: "1.0×0.1×0.1 m 钢制悬臂梁（二阶 P2 单元），提取前 4 阶固有频率与弯曲振型，可对照 Euler-Bernoulli 解析解。",
            tags: &["3D", "模态", "P2 单元", "悬臂梁"],
            build: demo_cantilever_modal,
        },
        AppLibraryEntry {
            id: "cantilever-frf",
            title: "悬臂梁频域谐响应 (FRF)",
            category: LibraryCategory::Structural,
            physics: PhysicsKind::SolidMechanics,
            study: StudyKind::FrequencyDomain,
            summary: "1.0×0.1×0.1 m 悬臂钢梁在端部简谐激励下的 30–140 Hz 阻尼扫频谐响应，可在绘图区查看幅频曲线与共振峰。",
            tags: &["3D", "频域", "FRF", "阻尼扫频"],
            build: demo_cantilever_frf,
        },
        AppLibraryEntry {
            id: "column-buckling",
            title: "细长柱线性屈曲分析",
            category: LibraryCategory::Structural,
            physics: PhysicsKind::SolidMechanics,
            study: StudyKind::LinearBuckling,
            summary: "底端固支、顶端承受轴向压缩面载荷的 40×40×400 mm 细长钢柱，求解一阶临界屈曲载荷因子 λ 与失稳模态。",
            tags: &["3D", "线性屈曲", "临界载荷", "特征值"],
            build: demo_column_buckling,
        },
        AppLibraryEntry {
            id: "bracket-topology",
            title: "悬臂支架 SIMP 拓扑优化",
            category: LibraryCategory::Structural,
            physics: PhysicsKind::SolidMechanics,
            study: StudyKind::TopologyOptimization,
            summary: "160×40×80 mm 悬臂设计域在 45% 体积分数约束下进行 SIMP 柔度最小化迭代，生成轻量化传力路径。",
            tags: &["3D", "拓扑优化", "SIMP", "轻量化"],
            build: demo_bracket_topology,
        },
        AppLibraryEntry {
            id: "poiseuille-channel",
            title: "3D 微流道 Poiseuille 层流",
            category: LibraryCategory::HeatAndFluid,
            physics: PhysicsKind::LaminarFlow,
            study: StudyKind::Stationary,
            summary: "200×40×40 mm 矩形微通道内的不可压缩稳态层流，展示速度剖面发展、压力降与质量守恒。",
            tags: &["3D", "层流", "CFD", "Poiseuille"],
            build: Project::demo_poiseuille_channel,
        },
        AppLibraryEntry {
            id: "heatsink-cht",
            title: "散热基板共轭传热 (CHT)",
            category: LibraryCategory::HeatAndFluid,
            physics: PhysicsKind::ConjugateHeatTransfer,
            study: StudyKind::Stationary,
            summary: "发热铝基板（固体域）与上方冷却液流道（流体域）的双域共轭传热模型，同步求解流场与温度场。",
            tags: &["3D", "共轭传热", "双域", "散热器"],
            build: Project::demo_heatsink_cht,
        },
        AppLibraryEntry {
            id: "plane-stress-plate",
            title: "薄板单轴拉伸 (2D 平面应力)",
            category: LibraryCategory::Structural,
            physics: PhysicsKind::SolidMechanics,
            study: StudyKind::Stationary,
            summary: "100×40×5 mm 铝薄板在 XY 平面内受 10 MPa 均布拉应力，采用 2D 平面应力假定 (σ_zz = 0) 精确验证泊松收缩与等效应力。",
            tags: &["2D", "平面应力", "固体力学", "解析验证"],
            build: demo_plane_stress_plate,
        },
        AppLibraryEntry {
            id: "axisymmetric-pressure-vessel",
            title: "厚壁压力容器 (2D 轴对称)",
            category: LibraryCategory::Structural,
            physics: PhysicsKind::SolidMechanics,
            study: StudyKind::Stationary,
            summary: "内半径 20 mm、外半径 40 mm 厚壁钢筒受 10 MPa 内压的 2D 轴对称 (r-z) 模型，自动计入环向应变 ε_θ = u_r/r 与 2πr 柱坐标积分（Lamé 基准）。",
            tags: &["2D", "轴对称", "压力容器", "Lamé"],
            build: demo_axisymmetric_pressure_vessel,
        },
    ];
    ENTRIES
}

// ---------------------------------------------------------------------------
// Concise builder helpers (keep factory definitions DRY & self-contained)
// ---------------------------------------------------------------------------

fn param(name: &str, expression: &str, description: &str) -> Parameter {
    Parameter {
        name: name.into(),
        expression: expression.into(),
        description: description.into(),
    }
}

/// Update existing parameters by name or append new ones, preserving workbench
/// defaults (`T_base`, `h_conv`, `T_amb`, `V0`, etc.) needed when the user later
/// adds domains or switches physics.
fn upsert_params(p: &mut Project, overrides: &[(&str, &str, &str)]) {
    for &(name, expr, desc) in overrides {
        if let Some(existing) = p.parameters.iter_mut().find(|q| q.name == name) {
            existing.expression = expr.into();
            existing.description = desc.into();
        } else {
            p.parameters.push(param(name, expr, desc));
        }
    }
}

fn heat_bc(id: u32, boundary: u32, kind: HeatBcKind, value: &str, h: &str, t_inf: &str) -> HeatBc {
    HeatBc {
        id,
        boundary,
        selection: None,
        kind,
        value: value.into(),
        h: h.into(),
        t_inf: t_inf.into(),
        named_selection_id: None,
    }
}

fn solid_bc(id: u32, boundary: u32, kind: SolidBcKind, values: [&str; 3]) -> SolidBc {
    SolidBc {
        id,
        boundary,
        selection: None,
        kind,
        values: values.map(String::from),
        mask: [true; 3],
        named_selection_id: None,
    }
}

fn fluid_bc(id: u32, boundary: u32, kind: FluidBcKind, velocity: [&str; 3]) -> FluidBc {
    FluidBc {
        id,
        boundary,
        selection: None,
        kind,
        velocity: velocity.map(String::from),
        pressure: "0".into(),
        named_selection_id: None,
    }
}

fn box_feat(name: &str, w: &str, d: &str, h: &str, pos: [&str; 3], material: usize) -> GeometryFeature {
    GeometryFeature {
        name: name.into(),
        kind: GeometryKind::Box {
            width: w.into(),
            depth: d.into(),
            height: h.into(),
        },
        position: pos.map(String::from),
        material,
    }
}

/// Replace inherited `Project::blank()` sampling definitions (`probes`,
/// `cut_line`, and their derived `datasets` copies) with expressions valid for
/// the generated geometry's own parameters.
fn reset_sampling_results(
    p: &mut Project,
    probe_name: &str,
    probe: [&str; 3],
    cut_start: [&str; 3],
    cut_end: [&str; 3],
) {
    p.results.probes = vec![ProbeDef {
        name: probe_name.into(),
        x: probe[0].into(),
        y: probe[1].into(),
        z: probe[2].into(),
    }];
    p.results.cut_line = CutLineDef {
        start: cut_start.map(String::from),
        end: cut_end.map(String::from),
        samples: 40,
    };
    // Clear inherited dataset/plot-group copies so ensure_defaults() rebuilds
    // them from the updated probes & cut_line.
    p.results.datasets.clear();
    p.results.plot_groups.clear();
    p.results.ensure_defaults();
}

/// Ensure built-in Aluminum does not rely on an external `k_al` parameter when
/// a template defines its own parameter table.
fn make_builtin_materials_self_contained(p: &mut Project) {
    if let Some(al) = p.materials.get_mut(1) {
        if al.k.trim() == "k_al" {
            al.k = "205".into();
        }
    }
}

// ---------------------------------------------------------------------------
// Classic built-in Application Library models
// ---------------------------------------------------------------------------

/// Built-in example: copper busbar Joule heating (electric currents + heat transfer).
pub fn demo_busbar_joule() -> Project {
    let mut p = Project::blank();
    p.name = "铜母排焦耳热耦合".into();
    p.parameters = vec![
        param("L", "0.12", "母排长度 [m]"),
        param("W", "0.03", "母排宽度 [m]"),
        param("H", "0.01", "母排厚度 [m]"),
        param("V_in", "0.05", "左端电压 [V]"),
        param("h_conv", "25", "表面对流系数 [W/(m^2*K)]"),
        param("T_amb", "293.15", "环境温度 [K]"),
    ];
    p.geometry = vec![box_feat("铜母排", "L", "W", "H", ["0", "0", "0"], 0)];
    p.physics.kind = PhysicsKind::JouleHeating;
    p.study.kind = StudyKind::Stationary;
    p.mesh.preset = MeshPreset::Coarser;
    p.physics.current.domain_sources = vec![DomainCondition { domain: 0, expression: "0".into() }];
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Potential, value: "V_in".into(), named_selection_id: None },
        CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
    ];
    p.physics.heat.domain_sources = vec![DomainCondition { domain: 0, expression: "0".into() }];
    p.physics.heat.boundaries = [3_u32, 4, 5, 6]
        .into_iter()
        .enumerate()
        .map(|(i, bnd)| heat_bc((i + 1) as u32, bnd, HeatBcKind::Convection, "0", "h_conv", "T_amb"))
        .collect();
    reset_sampling_results(&mut p, "中心探针", ["0", "0", "0"], ["-L/2", "0", "0"], ["L/2", "0", "0"]);
    p
}

/// Built-in example: steel cantilever beam frequency-response (FRF) sweep.
pub fn demo_cantilever_frf() -> Project {
    let mut p = Project::demo_cantilever_frf();
    // Use P1 elements and a generous iteration cap so the complex BiCGSTAB
    // harmonic solver converges reliably across the full sweep out of the box.
    p.mesh.element_order = ElementOrder::LinearP1;
    p.study.max_iterations = 20_000;
    reset_sampling_results(&mut p, "自由端探针", ["0.5", "0", "0"], ["-0.5", "0", "0"], ["0.5", "0", "0"]);
    p
}

/// Built-in example: steel cantilever beam eigenfrequency (modal) analysis.
pub fn demo_cantilever_modal() -> Project {
    let mut p = Project::demo_cantilever_frf();
    p.name = "悬臂钢梁特征频率与模态".into();
    p.study.kind = StudyKind::Eigenfrequency;
    p.study.eigen_modes = 4;
    p.study.eigen_shift_hz = "0".into();
    p.physics.solid.boundaries.retain(|bc| bc.kind == SolidBcKind::FixedConstraint);
    reset_sampling_results(&mut p, "自由端探针", ["0.5", "0", "0"], ["-0.5", "0", "0"], ["0.5", "0", "0"]);
    p
}

/// Built-in example: slender steel column linear buckling analysis.
pub fn demo_column_buckling() -> Project {
    let mut p = Project::blank();
    p.name = "细长柱线性屈曲分析".into();
    p.variables.clear();
    upsert_params(
        &mut p,
        &[
            ("B", "0.04", "柱截面边长 [m]"),
            ("H", "0.40", "柱高 [m]"),
            ("P_ax", "1e6", "顶端参考压应力 [Pa]"),
        ],
    );
    let steel_idx = 6.min(p.materials.len().saturating_sub(1));
    p.geometry = vec![box_feat("细长钢柱", "B", "B", "H", ["0", "0", "0"], steel_idx)];
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::LinearBuckling;
    p.study.buckling_modes = 2;
    p.mesh.preset = MeshPreset::Coarser;
    p.mesh.element_order = ElementOrder::LinearP1;
    p.physics.solid.domain_sources = vec![DomainCondition { domain: 0, expression: "0, 0, 0".into() }];
    p.physics.solid.boundaries = vec![
        solid_bc(1, 5, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        solid_bc(2, 6, SolidBcKind::BoundaryLoad, ["0", "0", "-P_ax"]),
    ];
    reset_sampling_results(&mut p, "顶端探针", ["0", "0", "H/2"], ["0", "0", "-H/2"], ["0", "0", "H/2"]);
    p
}

/// Built-in example: cantilever bracket SIMP topology optimization.
pub fn demo_bracket_topology() -> Project {
    let mut p = Project::blank();
    p.name = "悬臂支架 SIMP 拓扑优化".into();
    p.variables.clear();
    make_builtin_materials_self_contained(&mut p);
    upsert_params(
        &mut p,
        &[
            ("L", "0.16", "支架长度 [m]"),
            ("W", "0.04", "支架厚度 [m]"),
            ("H", "0.08", "支架高度 [m]"),
            ("F_load", "2e5", "右端向下均布载荷 [Pa]"),
        ],
    );
    let al_idx = 1.min(p.materials.len().saturating_sub(1));
    p.geometry = vec![box_feat("悬臂设计域", "L", "W", "H", ["0", "0", "0"], al_idx)];
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::TopologyOptimization;
    p.study.linear_solver = super::LinearSolverKind::DirectLdlt;
    p.study.topo_vol_frac = "0.45".into();
    p.study.topo_penalty = "3.0".into();
    p.study.topo_max_iter = 25;
    p.mesh.preset = MeshPreset::Coarser;
    p.mesh.element_order = ElementOrder::LinearP1;
    p.physics.solid.domain_sources = vec![DomainCondition { domain: 0, expression: "0, 0, 0".into() }];
    p.physics.solid.boundaries = vec![
        solid_bc(1, 1, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        solid_bc(2, 2, SolidBcKind::BoundaryLoad, ["0", "0", "-F_load"]),
    ];
    reset_sampling_results(&mut p, "中心探针", ["0", "0", "0"], ["-L/2", "0", "0"], ["L/2", "0", "0"]);
    p
}

// ---------------------------------------------------------------------------
// 3-step Model Wizard
// ---------------------------------------------------------------------------

/// Starter geometry options in the 3-step Model Wizard.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WizardGeometryTemplate {
    SingleBlock,
    SlenderBeam,
    Cylinder,
    TwoDomainStack,
}

impl WizardGeometryTemplate {
    pub const ALL: [WizardGeometryTemplate; 4] = [
        WizardGeometryTemplate::SingleBlock,
        WizardGeometryTemplate::SlenderBeam,
        WizardGeometryTemplate::Cylinder,
        WizardGeometryTemplate::TwoDomainStack,
    ];

    pub fn label(self) -> &'static str {
        match self {
            WizardGeometryTemplate::SingleBlock => "单块体 (120×80×20 mm)",
            WizardGeometryTemplate::SlenderBeam => "细长梁 / 杆 (500×50×50 mm)",
            WizardGeometryTemplate::Cylinder => "圆柱体 (R=40, H=100 mm)",
            WizardGeometryTemplate::TwoDomainStack => "双域叠层 (散热/多材料/CHT)",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            WizardGeometryTemplate::SingleBlock => "通用 3D 块体，适合传热、电磁、结构静力或层流快速起步。",
            WizardGeometryTemplate::SlenderBeam => "长宽比 10:1 梁结构，适合悬臂弯曲、模态、FRF 与屈曲分析。",
            WizardGeometryTemplate::Cylinder => "回转圆柱实体，适合轴向导热、电极或柱体受压分析。",
            WizardGeometryTemplate::TwoDomainStack => "上下贴合双材料域，自动配置域 0（固体）与域 1（第二材料/冷却流道）。",
        }
    }
}

/// Configuration state for the interactive 3-step Model Wizard.
#[derive(Clone, Debug)]
pub struct ModelWizardConfig {
    pub physics: PhysicsKind,
    pub study: StudyKind,
    pub geometry: WizardGeometryTemplate,
    pub project_name: String,
    pub auto_mesh: bool,
}

impl Default for ModelWizardConfig {
    fn default() -> Self {
        Self {
            physics: PhysicsKind::HeatTransfer,
            study: StudyKind::Stationary,
            geometry: WizardGeometryTemplate::SingleBlock,
            project_name: String::new(),
            auto_mesh: true,
        }
    }
}

impl ModelWizardConfig {
    /// Ensure `self.study` is always compatible with `self.physics`, and pick
    /// a sensible starter geometry when switching to Conjugate Heat Transfer.
    pub fn set_physics(&mut self, physics: PhysicsKind) {
        self.physics = physics;
        let compat = compatible_studies(physics);
        if !compat.contains(&self.study) {
            self.study = compat[0];
        }
        if physics == PhysicsKind::ConjugateHeatTransfer {
            self.geometry = WizardGeometryTemplate::TwoDomainStack;
        }
    }
}

/// Build a ready-to-mesh, ready-to-solve [`Project`] from a [`ModelWizardConfig`].
pub fn build_wizard_project(cfg: &ModelWizardConfig) -> Project {
    let mut p = Project::blank();
    p.variables.clear();
    make_builtin_materials_self_contained(&mut p);

    let compat = compatible_studies(cfg.physics);
    let study = if compat.contains(&cfg.study) { cfg.study } else { compat[0] };

    p.name = if cfg.project_name.trim().is_empty() {
        format!("{} · {}", cfg.physics.label(), study.label())
    } else {
        cfg.project_name.trim().to_owned()
    };
    p.physics.kind = cfg.physics;
    p.study.kind = study;
    p.mesh.preset = MeshPreset::Coarser;
    p.mesh.element_order = match study {
        StudyKind::Eigenfrequency | StudyKind::FrequencyDomain => ElementOrder::QuadraticP2,
        _ => ElementOrder::LinearP1,
    };

    // Material indices in builtin_materials(): 0=Copper, 1=Aluminum, 2=Water, 6=Structural Steel.
    let solid_mat = if cfg.physics.is_structural() {
        6.min(p.materials.len().saturating_sub(1))
    } else if matches!(cfg.physics, PhysicsKind::ElectricCurrents | PhysicsKind::JouleHeating) {
        0
    } else {
        1.min(p.materials.len().saturating_sub(1))
    };
    let fluid_mat = 2.min(p.materials.len().saturating_sub(1));

    let primary_mat = if cfg.physics == PhysicsKind::LaminarFlow { fluid_mat } else { solid_mat };
    let geom_tpl = if cfg.physics == PhysicsKind::ConjugateHeatTransfer {
        WizardGeometryTemplate::TwoDomainStack
    } else {
        cfg.geometry
    };

    let (probe_pt, cut_start, cut_end) = match geom_tpl {
        WizardGeometryTemplate::SingleBlock => {
            upsert_params(&mut p, &[
                ("L", "0.12", "长度 [m]"),
                ("W", "0.08", "宽度 [m]"),
                ("H", "0.02", "高度 [m]"),
            ]);
            p.geometry = vec![box_feat("块体 1", "L", "W", "H", ["0", "0", "0"], primary_mat)];
            (["0", "0", "0"], ["-L/2", "0", "0"], ["L/2", "0", "0"])
        }
        WizardGeometryTemplate::SlenderBeam => {
            upsert_params(&mut p, &[
                ("L", "0.50", "梁长 [m]"),
                ("W", "0.05", "截面宽 [m]"),
                ("H", "0.05", "截面高 [m]"),
            ]);
            p.geometry = vec![box_feat("梁体 1", "L", "W", "H", ["0", "0", "0"], primary_mat)];
            (["0", "0", "0"], ["-L/2", "0", "0"], ["L/2", "0", "0"])
        }
        WizardGeometryTemplate::Cylinder => {
            upsert_params(&mut p, &[
                ("R", "0.04", "半径 [m]"),
                ("H", "0.10", "高度 [m]"),
            ]);
            p.geometry = vec![GeometryFeature {
                name: "圆柱 1".into(),
                kind: GeometryKind::Cylinder { radius: "R".into(), height: "H".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: primary_mat,
            }];
            (["0", "0", "0"], ["0", "0", "-H/2"], ["0", "0", "H/2"])
        }
        WizardGeometryTemplate::TwoDomainStack => {
            upsert_params(&mut p, &[
                ("L", "0.16", "长度 [m]"),
                ("W", "0.04", "宽度 [m]"),
                ("H1", "0.02", "下层高度 [m]"),
                ("H2", "0.03", "上层高度 [m]"),
            ]);
            let lower_mat = if cfg.physics == PhysicsKind::LaminarFlow { fluid_mat } else { solid_mat };
            let upper_mat = if cfg.physics.uses_fluid() { fluid_mat } else { 0 };
            let upper_name = if cfg.physics == PhysicsKind::ConjugateHeatTransfer {
                "冷却流道"
            } else {
                "上层域"
            };
            p.geometry = vec![
                box_feat("下层域", "L", "W", "H1", ["0", "0", "-H1/2"], lower_mat),
                box_feat(upper_name, "L", "W", "H2", ["0", "0", "H2/2"], upper_mat),
            ];
            (["0", "0", "0"], ["-L/2", "0", "0"], ["L/2", "0", "0"])
        }
    };

    let n_dom = p.geometry.len();
    p.ensure_domain_conditions(n_dom);

    let (bnd_a, bnd_b) = match geom_tpl {
        WizardGeometryTemplate::Cylinder => (5_u32, 6_u32),
        _ => (1_u32, 2_u32),
    };

    if cfg.physics.uses_heat() {
        let needs_external_source = !matches!(
            cfg.physics,
            PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress
        );
        p.physics.heat.domain_sources = (0..n_dom)
            .map(|d| DomainCondition {
                domain: d,
                expression: if d == 0 && needs_external_source { "2e5".into() } else { "0".into() },
            })
            .collect();
        p.physics.heat.boundaries = vec![
            heat_bc(1, bnd_a, HeatBcKind::Temperature, "293.15", "0", "293.15"),
            heat_bc(2, bnd_b, HeatBcKind::Convection, "0", "25", "293.15"),
        ];
    }

    if cfg.physics == PhysicsKind::Electrostatics {
        p.physics.electro.boundaries = vec![
            ElectroBc { id: 1, boundary: bnd_a, selection: None, kind: ElectroBcKind::Potential, value: "10".into(), named_selection_id: None },
            ElectroBc { id: 2, boundary: bnd_b, selection: None, kind: ElectroBcKind::Ground, value: "0".into(), named_selection_id: None },
        ];
    }

    if matches!(
        cfg.physics,
        PhysicsKind::ElectricCurrents | PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress
    ) {
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: bnd_a, selection: None, kind: CurrentBcKind::Potential, value: "0.05".into(), named_selection_id: None },
            CurrentBc { id: 2, boundary: bnd_b, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        ];
    }

    if cfg.physics.is_structural() {
        let mut bcs = vec![solid_bc(1, bnd_a, SolidBcKind::FixedConstraint, ["0", "0", "0"])];
        if study != StudyKind::Eigenfrequency {
            let load_vec = if study == StudyKind::LinearBuckling {
                if geom_tpl == WizardGeometryTemplate::Cylinder {
                    ["0", "0", "-1e6"]
                } else {
                    ["-1e6", "0", "0"]
                }
            } else {
                ["0", "0", "-1e5"]
            };
            bcs.push(solid_bc(2, bnd_b, SolidBcKind::BoundaryLoad, load_vec));
        }
        p.physics.solid.boundaries = bcs;
    }

    if cfg.physics.uses_fluid() {
        if cfg.physics == PhysicsKind::ConjugateHeatTransfer {
            p.physics.fluid.fluid_domains = vec![1];
            p.physics.fluid.boundaries = vec![
                fluid_bc(1, 7, FluidBcKind::Inlet, ["0.03", "0", "0"]),
                fluid_bc(2, 8, FluidBcKind::Outlet, ["0", "0", "0"]),
                fluid_bc(3, 9, FluidBcKind::Wall, ["0", "0", "0"]),
                fluid_bc(4, 10, FluidBcKind::Wall, ["0", "0", "0"]),
                fluid_bc(5, 12, FluidBcKind::Wall, ["0", "0", "0"]),
            ];
            p.physics.heat.boundaries = vec![heat_bc(1, 7, HeatBcKind::Temperature, "293.15", "0", "293.15")];
        } else {
            p.physics.fluid.fluid_domains.clear();
            let mut bcs = Vec::new();
            let mut next_id = 1_u32;
            if geom_tpl == WizardGeometryTemplate::TwoDomainStack {
                // Both stacked domains are fluid: bind exterior faces on both domains,
                // leaving the shared internal interface (6 / 11) free.
                for (inlet, outlet, walls) in [(1_u32, 2_u32, &[3_u32, 4, 5][..]), (7, 8, &[9, 10, 12][..])] {
                    bcs.push(fluid_bc(next_id, inlet, FluidBcKind::Inlet, ["0.02", "0", "0"]));
                    next_id += 1;
                    bcs.push(fluid_bc(next_id, outlet, FluidBcKind::Outlet, ["0", "0", "0"]));
                    next_id += 1;
                    for &wb in walls {
                        bcs.push(fluid_bc(next_id, wb, FluidBcKind::Wall, ["0", "0", "0"]));
                        next_id += 1;
                    }
                }
            } else {
                let (inlet_v, walls): ([&str; 3], &[u32]) = match geom_tpl {
                    WizardGeometryTemplate::Cylinder => (["0", "0", "0.02"], &[1, 2, 3, 4]),
                    _ => (["0.02", "0", "0"], &[3, 4, 5, 6]),
                };
                bcs.push(fluid_bc(next_id, bnd_a, FluidBcKind::Inlet, inlet_v));
                next_id += 1;
                bcs.push(fluid_bc(next_id, bnd_b, FluidBcKind::Outlet, ["0", "0", "0"]));
                next_id += 1;
                for &wb in walls {
                    bcs.push(fluid_bc(next_id, wb, FluidBcKind::Wall, ["0", "0", "0"]));
                    next_id += 1;
                }
            }
            p.physics.fluid.boundaries = bcs;
        }
    }

    if study == StudyKind::Parametric {
        if let Some(first) = p.parameters.first() {
            p.study.sweep_parameter = first.name.clone();
            if let Ok(v) = first.expression.trim().parse::<f64>() {
                p.study.sweep_values = format!("{:.4}, {:.4}, {:.4}", v * 0.8, v, v * 1.2);
            } else {
                p.study.sweep_values = format!("{}, {}", first.expression, first.expression);
            }
        }
    }
    if study == StudyKind::Transient {
        p.study.time_step = "0.5".into();
        p.study.time_steps = 10;
    }
    if study == StudyKind::TopologyOptimization {
        p.study.topo_vol_frac = "0.45".into();
        p.study.topo_max_iter = 8;
    }

    reset_sampling_results(&mut p, "中心探针", probe_pt, cut_start, cut_end);
    p
}

fn demo_plane_stress_plate() -> Project {
    let mut p = Project::demo();
    p.name = "薄板单轴拉伸 (2D 平面应力)".into();
    upsert_params(
        &mut p,
        &[
            ("L", "0.10", "薄板长度 [m]"),
            ("W", "0.04", "薄板宽度 [m]"),
            ("t_plate", "0.005", "薄板厚度 [m]"),
            ("sigma_0", "1.0e7", "端面均布拉应力 [Pa]"),
        ],
    );
    p.geometry = vec![GeometryFeature {
        name: "铝薄板".into(),
        kind: GeometryKind::Box {
            width: "L".into(),
            depth: "W".into(),
            height: "t_plate".into(),
        },
        position: ["L/2".into(), "W/2".into(), "t_plate/2".into()],
        material: 1,
    }];
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.physics.solid.formulation = SolidFormulation::PlaneStress;
    p.physics.solid.thickness = "t_plate".into();
    p.physics.solid.domain_sources.clear();
    p.physics.solid.boundaries = vec![
        solid_bc(1, 1, SolidBcKind::Roller, ["0", "0", "0"]),
        solid_bc(2, 3, SolidBcKind::Roller, ["0", "0", "0"]),
        solid_bc(3, 2, SolidBcKind::BoundaryLoad, ["sigma_0", "0", "0"]),
    ];
    p.mesh.preset = MeshPreset::Coarser;
    p.study.kind = StudyKind::Stationary;
    reset_sampling_results(
        &mut p,
        "薄板中心探针",
        ["L/2", "W/2", "t_plate/2"],
        ["0", "W/2", "t_plate/2"],
        ["L", "W/2", "t_plate/2"],
    );
    p
}

fn demo_axisymmetric_pressure_vessel() -> Project {
    let mut p = Project::demo();
    p.name = "厚壁压力容器 (2D 轴对称)".into();
    upsert_params(
        &mut p,
        &[
            ("r_in", "0.02", "内半径 a [m]"),
            ("r_out", "0.04", "外半径 b [m]"),
            ("H_cyl", "0.04", "筒体高度 [m]"),
            ("p_in", "1.0e7", "内壁压力 [Pa]"),
        ],
    );
    p.materials[0].name = "结构钢 (Steel)".into();
    p.materials[0].youngs_modulus = "2.0e11".into();
    p.materials[0].poisson_ratio = "0.3".into();
    p.geometry = vec![GeometryFeature {
        name: "压力容器壁截面 (r-z)".into(),
        kind: GeometryKind::Box {
            width: "r_out - r_in".into(),
            depth: "0.004".into(),
            height: "H_cyl".into(),
        },
        position: ["(r_in + r_out)/2".into(), "0".into(), "H_cyl/2".into()],
        material: 0,
    }];
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    p.physics.solid.domain_sources.clear();
    p.physics.solid.boundaries = vec![
        solid_bc(1, 1, SolidBcKind::BoundaryLoad, ["p_in", "0", "0"]),
        solid_bc(2, 5, SolidBcKind::Roller, ["0", "0", "0"]),
        solid_bc(3, 6, SolidBcKind::Roller, ["0", "0", "0"]),
    ];
    p.mesh.preset = MeshPreset::Normal;
    p.study.kind = StudyKind::Stationary;
    reset_sampling_results(
        &mut p,
        "壁厚中心探针",
        ["(r_in+r_out)/2", "0", "H_cyl/2"],
        ["r_in", "0", "H_cyl/2"],
        ["r_out", "0", "H_cyl/2"],
    );
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr;
    use crate::fem::{run_study_with_mesh, SolverMsg};
    use crate::mesh::generate_mesh;
    use crate::model::{evaluate_project_parameters, evaluate_variables, DatasetKind};
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc::channel;
    use std::sync::Arc;

    fn assert_project_expressions_valid(tag: &str, project: &Project) -> std::collections::HashMap<String, f64> {
        let (params, evals) = evaluate_project_parameters(project);
        for ev in &evals {
            assert!(ev.error.is_none() && ev.value.is_some(), "{tag}: param failed: {:?}", ev.error);
        }
        let var_evals = evaluate_variables(&project.variables, &params);
        for ev in &var_evals {
            assert!(ev.error.is_none() && ev.value.is_some(), "{tag}: variable failed: {:?}", ev.error);
        }
        let check_probe = |ctx: &str, probe: &ProbeDef| {
            for coord in [&probe.x, &probe.y, &probe.z] {
                assert!(
                    expr::eval(coord, &params).is_ok(),
                    "{tag}: {ctx} probe coord `{coord}` failed to evaluate"
                );
            }
        };
        let check_cut_line = |ctx: &str, cl: &CutLineDef| {
            for coord in cl.start.iter().chain(cl.end.iter()) {
                assert!(
                    expr::eval(coord, &params).is_ok(),
                    "{tag}: {ctx} cut_line coord `{coord}` failed to evaluate"
                );
            }
        };
        for probe in &project.results.probes {
            check_probe("results", probe);
        }
        check_cut_line("results", &project.results.cut_line);
        for ds in &project.results.datasets {
            match &ds.kind {
                DatasetKind::CutLine3D { cut_line, .. } => check_cut_line("dataset", cut_line),
                DatasetKind::CutPoint3D { probes, .. } => {
                    for probe in probes {
                        check_probe("dataset", probe);
                    }
                }
                _ => {}
            }
        }
        params
    }

    fn run_and_assert_converged_solve(tag: &str, project: Project) {
        let params = assert_project_expressions_valid(tag, &project);
        let mesh = generate_mesh(&project, &params)
            .unwrap_or_else(|e| panic!("{tag}: mesh failed: {e}"));
        assert!(!mesh.tets.is_empty(), "{tag}: empty mesh");

        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        run_study_with_mesh(project, Some(mesh), tx, cancel);

        let mut solved_cases = 0usize;
        let mut finished = false;
        for msg in rx {
            match msg {
                SolverMsg::CaseDone { solution, .. } => {
                    assert!(!solution.result.values.is_empty(), "{tag}: empty solution values");
                    assert!(
                        solution.result.values.iter().all(|v| v.is_finite()),
                        "{tag}: non-finite values in solution"
                    );
                    assert!(
                        solution.stats.converged,
                        "{tag}: solve did not converge (rel residual {:.2e})",
                        solution.stats.final_rel_residual
                    );
                    solved_cases += 1;
                }
                SolverMsg::Finished { .. } => finished = true,
                SolverMsg::Failed { message } => panic!("{tag}: solve failed: {message}"),
                _ => {}
            }
        }
        assert!(finished && solved_cases > 0, "{tag}: did not finish cleanly");
    }

    #[test]
    fn all_application_library_models_roundtrip_mesh_and_solve() {
        let entries = application_library();
        assert!(entries.len() >= 8, "expected at least 8 library entries");

        for entry in entries {
            let project = (entry.build)();
            assert_eq!(project.physics.kind, entry.physics, "physics mismatch on {}", entry.id);
            assert_eq!(project.study.kind, entry.study, "study mismatch on {}", entry.id);

            let json = project.to_json().expect("library model must serialize");
            let reloaded = Project::from_json(&json).expect("library model must deserialize");
            assert_eq!(reloaded.physics.kind, entry.physics);

            run_and_assert_converged_solve(entry.id, project);
        }
    }

    #[test]
    fn wizard_builds_valid_meshable_and_solvable_projects() {
        for &physics in &ALL_PHYSICS {
            let studies = compatible_studies(physics);
            assert!(!studies.is_empty(), "every physics must support at least one study");
            for &study in &studies {
                let mut cfg = ModelWizardConfig::default();
                cfg.set_physics(physics);
                cfg.study = study;
                let p = build_wizard_project(&cfg);
                assert_eq!(p.physics.kind, physics);
                assert_eq!(p.study.kind, study);
                let params = assert_project_expressions_valid(&format!("{physics:?}/{study:?}"), &p);
                let mesh = generate_mesh(&p, &params)
                    .unwrap_or_else(|e| panic!("{physics:?}/{study:?}: mesh failed: {e}"));
                assert!(!mesh.tets.is_empty());
                let json = p.to_json().expect("wizard project must serialize");
                let _ = Project::from_json(&json).expect("wizard project must deserialize");
            }
        }

        // Verify all 4 starter geometry templates + key wizard solves end-to-end.
        let solve_cases = [
            ("wizard-heat-block", PhysicsKind::HeatTransfer, WizardGeometryTemplate::SingleBlock),
            ("wizard-heat-cyl", PhysicsKind::HeatTransfer, WizardGeometryTemplate::Cylinder),
            ("wizard-cht-stack", PhysicsKind::ConjugateHeatTransfer, WizardGeometryTemplate::TwoDomainStack),
            ("wizard-laminar-stack", PhysicsKind::LaminarFlow, WizardGeometryTemplate::TwoDomainStack),
            ("wizard-solid-beam", PhysicsKind::SolidMechanics, WizardGeometryTemplate::SlenderBeam),
        ];
        for (tag, physics, geom) in solve_cases {
            let mut cfg = ModelWizardConfig {
                physics,
                study: StudyKind::Stationary,
                geometry: geom,
                project_name: tag.into(),
                auto_mesh: true,
            };
            cfg.set_physics(physics);
            if physics != PhysicsKind::ConjugateHeatTransfer {
                cfg.geometry = geom;
            }
            let p = build_wizard_project(&cfg);
            run_and_assert_converged_solve(tag, p);
        }
    }
}
