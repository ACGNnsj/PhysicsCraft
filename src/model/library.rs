//! Model Wizard builder and built-in Application Library (8 classic solvable models).

use super::{
    CurrentBc, CurrentBcKind, DomainCondition, ElectroBc, ElectroBcKind, ElementOrder, FluidBc,
    FluidBcKind, GeometryFeature, GeometryKind, HeatBc, HeatBcKind, MeshPreset, Parameter,
    PhysicsKind, Project, SolidBc, SolidBcKind, StudyKind,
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
            summary: "二阶 P2 悬臂钢梁在端部简谐激励下的 30–140 Hz 扫频谐响应，可在绘图区查看幅频曲线与共振峰。",
            tags: &["3D", "频域", "FRF", "阻尼扫频"],
            build: Project::demo_cantilever_frf,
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
    ];
    ENTRIES
}

/// Built-in example: copper busbar Joule heating (electric currents + heat transfer).
pub fn demo_busbar_joule() -> Project {
    let mut p = Project::blank();
    p.name = "铜母排焦耳热耦合".into();
    p.parameters = vec![
        Parameter { name: "L".into(), expression: "0.12".into(), description: "母排长度 [m]".into() },
        Parameter { name: "W".into(), expression: "0.03".into(), description: "母排宽度 [m]".into() },
        Parameter { name: "H".into(), expression: "0.01".into(), description: "母排厚度 [m]".into() },
        Parameter { name: "V_in".into(), expression: "0.05".into(), description: "左端电压 [V]".into() },
        Parameter { name: "h_conv".into(), expression: "25".into(), description: "表面对流系数 [W/(m^2*K)]".into() },
        Parameter { name: "T_amb".into(), expression: "293.15".into(), description: "环境温度 [K]".into() },
    ];
    // Copper is material index 0 in builtin_materials().
    p.geometry = vec![GeometryFeature {
        name: "铜母排".into(),
        kind: GeometryKind::Box {
            width: "L".into(),
            depth: "W".into(),
            height: "H".into(),
        },
        position: ["0".into(), "0".into(), "0".into()],
        material: 0,
    }];
    p.physics.kind = PhysicsKind::JouleHeating;
    p.study.kind = StudyKind::Stationary;
    p.mesh.preset = MeshPreset::Coarser;
    p.physics.current.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "0".into(),
    }];
    p.physics.current.boundaries = vec![
        CurrentBc {
            id: 1,
            boundary: 1,
            selection: None,
            kind: CurrentBcKind::Potential,
            value: "V_in".into(),
        },
        CurrentBc {
            id: 2,
            boundary: 2,
            selection: None,
            kind: CurrentBcKind::Ground,
            value: "0".into(),
        },
    ];
    p.physics.heat.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "0".into(),
    }];
    p.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: 5,
            selection: None,
            kind: HeatBcKind::Convection,
            value: "0".into(),
            h: "h_conv".into(),
            t_inf: "T_amb".into(),
        },
        HeatBc {
            id: 2,
            boundary: 6,
            selection: None,
            kind: HeatBcKind::Convection,
            value: "0".into(),
            h: "h_conv".into(),
            t_inf: "T_amb".into(),
        },
        HeatBc {
            id: 3,
            boundary: 3,
            selection: None,
            kind: HeatBcKind::Convection,
            value: "0".into(),
            h: "h_conv".into(),
            t_inf: "T_amb".into(),
        },
        HeatBc {
            id: 4,
            boundary: 4,
            selection: None,
            kind: HeatBcKind::Convection,
            value: "0".into(),
            h: "h_conv".into(),
            t_inf: "T_amb".into(),
        },
    ];
    p.results.ensure_defaults();
    p
}

/// Built-in example: steel cantilever beam eigenfrequency (modal) analysis.
pub fn demo_cantilever_modal() -> Project {
    let mut p = Project::demo_cantilever_frf();
    p.name = "悬臂钢梁特征频率与模态".into();
    p.study.kind = StudyKind::Eigenfrequency;
    p.study.eigen_modes = 4;
    p.study.eigen_shift_hz = "0".into();
    // Free vibration only needs the clamped root constraint.
    p.physics.solid.boundaries.retain(|bc| bc.kind == SolidBcKind::FixedConstraint);
    p.results.ensure_defaults();
    p
}

/// Built-in example: slender steel column linear buckling analysis.
pub fn demo_column_buckling() -> Project {
    let mut p = Project::blank();
    p.name = "细长柱线性屈曲分析".into();
    p.parameters = vec![
        Parameter { name: "B".into(), expression: "0.04".into(), description: "柱截面边长 [m]".into() },
        Parameter { name: "H".into(), expression: "0.40".into(), description: "柱高 [m]".into() },
        Parameter { name: "P_ax".into(), expression: "1e6".into(), description: "顶端参考压应力 [Pa]".into() },
    ];
    let steel_idx = 6.min(p.materials.len().saturating_sub(1));
    p.geometry = vec![GeometryFeature {
        name: "细长钢柱".into(),
        kind: GeometryKind::Box {
            width: "B".into(),
            depth: "B".into(),
            height: "H".into(),
        },
        position: ["0".into(), "0".into(), "0".into()],
        material: steel_idx,
    }];
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::LinearBuckling;
    p.study.buckling_modes = 2;
    p.mesh.preset = MeshPreset::Coarser;
    p.mesh.element_order = ElementOrder::LinearP1;
    p.physics.solid.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "0, 0, 0".into(),
    }];
    p.physics.solid.boundaries = vec![
        SolidBc {
            id: 1,
            boundary: 5,
            selection: None,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true; 3],
        },
        SolidBc {
            id: 2,
            boundary: 6,
            selection: None,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "0".into(), "-P_ax".into()],
            mask: [true; 3],
        },
    ];
    p.results.ensure_defaults();
    p
}

/// Built-in example: cantilever bracket SIMP topology optimization.
pub fn demo_bracket_topology() -> Project {
    let mut p = Project::blank();
    p.name = "悬臂支架 SIMP 拓扑优化".into();
    p.parameters = vec![
        Parameter { name: "L".into(), expression: "0.16".into(), description: "支架长度 [m]".into() },
        Parameter { name: "W".into(), expression: "0.04".into(), description: "支架厚度 [m]".into() },
        Parameter { name: "H".into(), expression: "0.08".into(), description: "支架高度 [m]".into() },
        Parameter { name: "F_load".into(), expression: "2e5".into(), description: "右端向下均布载荷 [Pa]".into() },
    ];
    let al_idx = 1.min(p.materials.len().saturating_sub(1));
    p.geometry = vec![GeometryFeature {
        name: "悬臂设计域".into(),
        kind: GeometryKind::Box {
            width: "L".into(),
            depth: "W".into(),
            height: "H".into(),
        },
        position: ["0".into(), "0".into(), "0".into()],
        material: al_idx,
    }];
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::TopologyOptimization;
    p.study.topo_vol_frac = "0.45".into();
    p.study.topo_penalty = "3.0".into();
    p.study.topo_max_iter = 8;
    p.mesh.preset = MeshPreset::Coarser;
    p.mesh.element_order = ElementOrder::LinearP1;
    p.physics.solid.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "0, 0, 0".into(),
    }];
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
            values: ["0".into(), "0".into(), "-F_load".into()],
            mask: [true; 3],
        },
    ];
    p.results.ensure_defaults();
    p
}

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
    let compat = compatible_studies(cfg.physics);
    let study = if compat.contains(&cfg.study) {
        cfg.study
    } else {
        compat[0]
    };

    let default_name = format!("{} · {}", cfg.physics.label(), study.label());
    p.name = if cfg.project_name.trim().is_empty() {
        default_name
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

    // Material indices in builtin_materials(): 0=Copper, 1=Aluminum, 6=Structural Steel.
    let solid_mat = if cfg.physics.is_structural() {
        6.min(p.materials.len().saturating_sub(1))
    } else if matches!(cfg.physics, PhysicsKind::ElectricCurrents | PhysicsKind::JouleHeating) {
        0
    } else {
        1.min(p.materials.len().saturating_sub(1))
    };

    // Append a clean fluid material when fluid physics is selected.
    let fluid_mat = if cfg.physics.uses_fluid() {
        let mut fluid = p.materials[0].clone();
        fluid.name = "冷却液 (水)".into();
        fluid.rho = "1000".into();
        fluid.mu = "0.05".into();
        fluid.k = "0.6".into();
        fluid.cp = "4180".into();
        let idx = p.materials.len();
        p.materials.push(fluid);
        idx
    } else {
        0
    };

    let primary_mat = if cfg.physics == PhysicsKind::LaminarFlow {
        fluid_mat
    } else {
        solid_mat
    };

    // Effective geometry template: CHT requires a solid domain + a fluid domain.
    let geom_tpl = if cfg.physics == PhysicsKind::ConjugateHeatTransfer {
        WizardGeometryTemplate::TwoDomainStack
    } else {
        cfg.geometry
    };

    match geom_tpl {
        WizardGeometryTemplate::SingleBlock => {
            p.parameters = vec![
                Parameter { name: "L".into(), expression: "0.12".into(), description: "长度 [m]".into() },
                Parameter { name: "W".into(), expression: "0.08".into(), description: "宽度 [m]".into() },
                Parameter { name: "H".into(), expression: "0.02".into(), description: "高度 [m]".into() },
            ];
            p.geometry = vec![GeometryFeature {
                name: "块体 1".into(),
                kind: GeometryKind::Box { width: "L".into(), depth: "W".into(), height: "H".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: primary_mat,
            }];
        }
        WizardGeometryTemplate::SlenderBeam => {
            p.parameters = vec![
                Parameter { name: "L".into(), expression: "0.50".into(), description: "梁长 [m]".into() },
                Parameter { name: "W".into(), expression: "0.05".into(), description: "截面宽 [m]".into() },
                Parameter { name: "H".into(), expression: "0.05".into(), description: "截面高 [m]".into() },
            ];
            p.geometry = vec![GeometryFeature {
                name: "梁体 1".into(),
                kind: GeometryKind::Box { width: "L".into(), depth: "W".into(), height: "H".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: primary_mat,
            }];
        }
        WizardGeometryTemplate::Cylinder => {
            p.parameters = vec![
                Parameter { name: "R".into(), expression: "0.04".into(), description: "半径 [m]".into() },
                Parameter { name: "H".into(), expression: "0.10".into(), description: "高度 [m]".into() },
            ];
            p.geometry = vec![GeometryFeature {
                name: "圆柱 1".into(),
                kind: GeometryKind::Cylinder { radius: "R".into(), height: "H".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: primary_mat,
            }];
        }
        WizardGeometryTemplate::TwoDomainStack => {
            p.parameters = vec![
                Parameter { name: "L".into(), expression: "0.16".into(), description: "长度 [m]".into() },
                Parameter { name: "W".into(), expression: "0.04".into(), description: "宽度 [m]".into() },
                Parameter { name: "H1".into(), expression: "0.02".into(), description: "下层高度 [m]".into() },
                Parameter { name: "H2".into(), expression: "0.03".into(), description: "上层高度 [m]".into() },
            ];
            let top_mat = if cfg.physics == PhysicsKind::ConjugateHeatTransfer {
                fluid_mat
            } else {
                0
            };
            p.geometry = vec![
                GeometryFeature {
                    name: "下层域".into(),
                    kind: GeometryKind::Box { width: "L".into(), depth: "W".into(), height: "H1".into() },
                    position: ["0".into(), "0".into(), "-H1/2".into()],
                    material: solid_mat,
                },
                GeometryFeature {
                    name: if cfg.physics == PhysicsKind::ConjugateHeatTransfer {
                        "冷却流道".into()
                    } else {
                        "上层域".into()
                    },
                    kind: GeometryKind::Box { width: "L".into(), depth: "W".into(), height: "H2".into() },
                    position: ["0".into(), "0".into(), "H2/2".into()],
                    material: top_mat,
                },
            ];
        }
    }

    let n_dom = p.geometry.len();
    p.ensure_domain_conditions(n_dom);

    // Pick valid opposite boundary IDs: cylinder uses 5(-Z)/6(+Z), boxes use 1(-X)/2(+X).
    let (bnd_a, bnd_b) = match geom_tpl {
        WizardGeometryTemplate::Cylinder => (5_u32, 6_u32),
        _ => (1_u32, 2_u32),
    };

    // Configure physically valid default boundary conditions & sources for the selected physics.
    if cfg.physics.uses_heat() {
        p.physics.heat.domain_sources = (0..n_dom)
            .map(|d| DomainCondition {
                domain: d,
                expression: if d == 0 && !matches!(cfg.physics, PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress) {
                    "2e5".into()
                } else {
                    "0".into()
                },
            })
            .collect();
        p.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: bnd_a,
                selection: None,
                kind: HeatBcKind::Temperature,
                value: "293.15".into(),
                h: "0".into(),
                t_inf: "293.15".into(),
            },
            HeatBc {
                id: 2,
                boundary: bnd_b,
                selection: None,
                kind: HeatBcKind::Convection,
                value: "0".into(),
                h: "25".into(),
                t_inf: "293.15".into(),
            },
        ];
    }

    if cfg.physics == PhysicsKind::Electrostatics {
        p.physics.electro.boundaries = vec![
            ElectroBc { id: 1, boundary: bnd_a, selection: None, kind: ElectroBcKind::Potential, value: "10".into() },
            ElectroBc { id: 2, boundary: bnd_b, selection: None, kind: ElectroBcKind::Ground, value: "0".into() },
        ];
    }

    if matches!(
        cfg.physics,
        PhysicsKind::ElectricCurrents | PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress
    ) {
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: bnd_a, selection: None, kind: CurrentBcKind::Potential, value: "0.05".into() },
            CurrentBc { id: 2, boundary: bnd_b, selection: None, kind: CurrentBcKind::Ground, value: "0".into() },
        ];
    }

    if cfg.physics.is_structural() {
        let mut bcs = vec![SolidBc {
            id: 1,
            boundary: bnd_a,
            selection: None,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true; 3],
        }];
        if study != StudyKind::Eigenfrequency {
            let load_vec = if study == StudyKind::LinearBuckling {
                if geom_tpl == WizardGeometryTemplate::Cylinder {
                    ["0".into(), "0".into(), "-1e6".into()]
                } else {
                    ["-1e6".into(), "0".into(), "0".into()]
                }
            } else {
                ["0".into(), "0".into(), "-1e5".into()]
            };
            bcs.push(SolidBc {
                id: 2,
                boundary: bnd_b,
                selection: None,
                kind: SolidBcKind::BoundaryLoad,
                values: load_vec,
                mask: [true; 3],
            });
        }
        p.physics.solid.boundaries = bcs;
    }

    if cfg.physics.uses_fluid() {
        if cfg.physics == PhysicsKind::ConjugateHeatTransfer {
            p.physics.fluid.fluid_domains = vec![1];
            // Domain 1 boundaries: 7(-X), 8(+X), 9(-Y), 10(+Y), 12(+Z)
            p.physics.fluid.boundaries = vec![
                FluidBc { id: 1, boundary: 7, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.03".into(), "0".into(), "0".into()], pressure: "0".into() },
                FluidBc { id: 2, boundary: 8, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
                FluidBc { id: 3, boundary: 9, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
                FluidBc { id: 4, boundary: 10, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
                FluidBc { id: 5, boundary: 12, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            ];
            p.physics.heat.boundaries = vec![HeatBc {
                id: 1,
                boundary: 7,
                selection: None,
                kind: HeatBcKind::Temperature,
                value: "293.15".into(),
                h: "0".into(),
                t_inf: "293.15".into(),
            }];
        } else {
            p.physics.fluid.fluid_domains.clear();
            let (inlet_v, walls): ([&str; 3], &[u32]) = match geom_tpl {
                WizardGeometryTemplate::Cylinder => (["0", "0", "0.02"], &[1, 2, 3, 4]),
                _ => (["0.02", "0", "0"], &[3, 4, 5, 6]),
            };
            let mut bcs = vec![
                FluidBc {
                    id: 1,
                    boundary: bnd_a,
                    selection: None,
                    kind: FluidBcKind::Inlet,
                    velocity: inlet_v.map(String::from),
                    pressure: "0".into(),
                },
                FluidBc {
                    id: 2,
                    boundary: bnd_b,
                    selection: None,
                    kind: FluidBcKind::Outlet,
                    velocity: ["0".into(), "0".into(), "0".into()],
                    pressure: "0".into(),
                },
            ];
            for (k, &wb) in walls.iter().enumerate() {
                bcs.push(FluidBc {
                    id: (k + 3) as u32,
                    boundary: wb,
                    selection: None,
                    kind: FluidBcKind::Wall,
                    velocity: ["0".into(), "0".into(), "0".into()],
                    pressure: "0".into(),
                });
            }
            p.physics.fluid.boundaries = bcs;
        }
    }

    // Configure sensible study defaults for Parametric sweep (pick first parameter).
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

    p.results.ensure_defaults();
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fem::{run_study_with_mesh, SolverMsg};
    use crate::mesh::generate_mesh;
    use crate::model::evaluate_project_parameters;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc::channel;
    use std::sync::Arc;

    #[test]
    fn all_application_library_models_roundtrip_mesh_and_solve() {
        let entries = application_library();
        assert!(entries.len() >= 8, "expected at least 8 library entries");

        for entry in entries {
            let mut project = (entry.build)();
            assert_eq!(project.physics.kind, entry.physics, "physics mismatch on {}", entry.id);
            assert_eq!(project.study.kind, entry.study, "study mismatch on {}", entry.id);

            // Verify JSON schema roundtrip.
            let json = project.to_json().expect("library model must serialize");
            let reloaded = Project::from_json(&json).expect("library model must deserialize");
            assert_eq!(reloaded.physics.kind, entry.physics);

            // Keep regression test runtime snappy while still exercising real 3D FEM solves.
            project.mesh.preset = MeshPreset::Coarser;
            if project.study.kind == StudyKind::FrequencyDomain {
                project.study.freq_steps = 3;
            }
            if project.study.kind == StudyKind::TopologyOptimization {
                project.study.topo_max_iter = 4;
            }

            let (params, evals) = evaluate_project_parameters(&project);
            for ev in &evals {
                assert!(ev.error.is_none() && ev.value.is_some(), "{}: param failed: {:?}", entry.id, ev.error);
            }
            let mesh = generate_mesh(&project, &params)
                .unwrap_or_else(|e| panic!("{}: mesh failed: {e}", entry.id));
            assert!(!mesh.tets.is_empty(), "{}: empty mesh", entry.id);

            let (tx, rx) = channel();
            let cancel = Arc::new(AtomicBool::new(false));
            run_study_with_mesh(project, Some(mesh), tx, cancel);

            let mut solved_cases = 0usize;
            let mut finished = false;
            for msg in rx {
                match msg {
                    SolverMsg::CaseDone { solution, .. } => {
                        assert!(
                            !solution.result.values.is_empty(),
                            "{}: empty solution values",
                            entry.id
                        );
                        assert!(
                            solution.result.values.iter().all(|v| v.is_finite()),
                            "{}: non-finite values in solution",
                            entry.id
                        );
                        solved_cases += 1;
                    }
                    SolverMsg::Finished { .. } => finished = true,
                    SolverMsg::Failed { message } => {
                        panic!("{}: solve failed: {message}", entry.id);
                    }
                    _ => {}
                }
            }
            assert!(finished && solved_cases > 0, "{}: did not finish cleanly", entry.id);
        }
    }

    #[test]
    fn wizard_builds_valid_meshable_projects_for_all_physics_and_templates() {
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
                let (params, evals) = evaluate_project_parameters(&p);
                for ev in &evals {
                    assert!(ev.error.is_none() && ev.value.is_some(), "{physics:?}/{study:?}: param error {:?}", ev.error);
                }
                let mesh = generate_mesh(&p, &params)
                    .unwrap_or_else(|e| panic!("{physics:?}/{study:?}: mesh failed: {e}"));
                assert!(!mesh.tets.is_empty());
                let json = p.to_json().expect("wizard project must serialize");
                let _ = Project::from_json(&json).expect("wizard project must deserialize");
            }
        }

        // Also verify all 4 starter geometry templates mesh cleanly.
        for &geom in &WizardGeometryTemplate::ALL {
            let cfg = ModelWizardConfig {
                physics: PhysicsKind::HeatTransfer,
                study: StudyKind::Stationary,
                geometry: geom,
                project_name: format!("Wizard-{geom:?}"),
                auto_mesh: true,
            };
            let p = build_wizard_project(&cfg);
            let (params, _) = evaluate_project_parameters(&p);
            let mesh = generate_mesh(&p, &params)
                .unwrap_or_else(|e| panic!("template {geom:?}: mesh failed: {e}"));
            assert!(!mesh.tets.is_empty());
        }
    }
}
