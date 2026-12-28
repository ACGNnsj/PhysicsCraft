//! Elmer FEM integration: write an ElmerSolver case directory (native Elmer
//! mesh + `case.sif` + `ELMERSOLVER_STARTINFO`), run `ElmerSolver` in the
//! background with live residual streaming and cancellation, and read back the
//! ASCII `.vtu` nodal scalar field into `CaseSolution`.
//!
//! The layout follows what a working Elmer install expects:
//! * a native Elmer mesh inside `mesh/` (`mesh.header` / `mesh.nodes` /
//!   `mesh.elements` / `mesh.boundary` / `mesh.names`) rather than a Gmsh file,
//!   so ElmerGrid is not needed; bulk tets carry the domain as body id and type
//!   504, boundary triangles type 303 with parent bulk elements computed via an
//!   O(N) face map;
//! * `case.sif` with the standard `HeatSolve`/`HeatSolver` steady-state setup,
//!   MATC spatial heat sources (`Variable Coordinate`), native Robin convection
//!   (`Heat Transfer Coefficient` + `External Temperature`), and
//!   `ResultOutputSolver` configured for ASCII VTU;
//! * `ELMERSOLVER_STARTINFO` pointing to `case.sif`.
//!
//! Reference for the on-disk formats and the SIF keyword set: the ElmerSolver
//! Manual and ElmerGrid Manual.

use crate::expr::{BinOp, Expr};
use crate::external::{
    spawn_piped_command, spawn_stderr_forwarder, wait_child_cancellable, ChildOutcome,
};
use crate::fem::{CaseSolution, ConvergencePoint, FieldResult, SolveStats, SolverMsg};
use crate::geometry::ResolvedFeature;
use crate::mesh::{boundary_face_outward_normals, coplanar_triangle_overlap, MeshData, UniformGrid3D};
use crate::model::{CurrentBcKind, ElectroBcKind, FluidBcKind, HeatBcKind, PhysicsKind, Project, SolidBcKind};
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// One parsed line of Elmer's `scalar_results` summary: `<name> <value>`.
#[derive(Clone, Debug, PartialEq)]
pub struct ElmerScalar {
    pub name: String,
    pub value: f64,
}

/// The pinned ElmerSolver command, resolved through `ELMER_HOME`, PATH and the
/// usual install folders. Returns the program and a human-readable reason when
/// nothing was found.
pub fn find_elmer_solver() -> Result<String, String> {
    if let Ok(home) = std::env::var("ELMER_HOME") {
        let p = Path::new(&home).join(if cfg!(windows) { "bin\\ElmerSolver.exe" } else { "bin/ElmerSolver" });
        if p.is_file() {
            return Ok(p.to_string_lossy().into_owned());
        }
    }
    // The solver may be installed beside the app or anywhere on PATH; both the
    // Chocolatey shim folder and the usual Elmer install folders are checked.
    let exe = if cfg!(windows) { "ElmerSolver.exe" } else { "ElmerSolver" };
    let roots = [
        std::env::var("ELMER_HOME").unwrap_or_default(),
        std::env::var("ProgramData").unwrap_or_default(),
        std::env::var("ProgramFiles").unwrap_or_else(|_| r"C:\Program Files".into()),
        std::env::var("ProgramFiles(x86)").unwrap_or_default(),
        std::env::var("LOCALAPPDATA").unwrap_or_default(),
    ];
    for root in roots {
        if root.is_empty() {
            continue;
        }
        let root = Path::new(&root);
        let candidates = [
            root.join(exe),
            root.join("bin").join(exe),
            root.join("chocolatey").join("bin").join(exe),
            root.join("Elmer").join("bin").join(exe),
            root.join("Elmer").join("bin").join("ElmerSolver.exe"),
        ];
        for cand in candidates {
            if cand.is_file() {
                return Ok(cand.to_string_lossy().into_owned());
            }
        }
    }
    if let Some(path) = which(exe) {
        return Ok(path);
    }
    Err("未找到 ElmerSolver：请安装 Elmer 并设置 ELMER_HOME，或把它加入 PATH".to_owned())
}

fn which(program: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(program);
        if cand.is_file() {
            return Some(cand.to_string_lossy().into_owned());
        }
    }
    None
}

/// Vacuum permittivity ε₀ [F/m], written to Elmer's `Constants` section.
const EPS0_ELMER: f64 = 8.8541878128e-12;

/// Physics mode for Elmer SIF export and execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ElmerPhysicsMode {
    /// Follow the project's active `PhysicsKind` (`HeatTransfer` → `HeatSolve`,
    /// `Electrostatics` → `StatElecSolve`, `ElectricCurrents` → `StatCurrentSolve`).
    #[default]
    Auto,
    /// Steady or transient solid heat transfer (`HeatSolve` / `HeatSolver`).
    HeatTransfer,
    /// Dielectric electrostatics (`StatElecSolve` / `StatElecSolver`).
    Electrostatics,
    /// Steady conduction currents (`StatCurrentSolve` / `StatCurrentSolver`).
    ElectricCurrents,
    /// Coupled Joule heating (`StatCurrentSolve` + `HeatSolve`, `Joule Heat = Logical True`).
    JouleHeating,
    /// Linear elastic solid mechanics (`StressSolve` / `StressSolver`).
    SolidMechanics,
    /// Coupled thermal stress (`HeatSolve` + `StressSolve`).
    ThermalStress,
    /// Coupled electro-thermal stress (`StatCurrentSolve` + `HeatSolve` + `StressSolve`).
    ElectroThermalStress,
    /// Incompressible steady laminar flow (`FlowSolve` / `FlowSolver`).
    LaminarFlow,
    /// Coupled laminar flow + heat transfer (`FlowSolve` + `HeatSolve` with `Convection = Computed`).
    ConjugateHeatTransfer,
}

impl ElmerPhysicsMode {
    pub const ALL: [ElmerPhysicsMode; 10] = [
        ElmerPhysicsMode::Auto,
        ElmerPhysicsMode::HeatTransfer,
        ElmerPhysicsMode::Electrostatics,
        ElmerPhysicsMode::ElectricCurrents,
        ElmerPhysicsMode::JouleHeating,
        ElmerPhysicsMode::SolidMechanics,
        ElmerPhysicsMode::ThermalStress,
        ElmerPhysicsMode::ElectroThermalStress,
        ElmerPhysicsMode::LaminarFlow,
        ElmerPhysicsMode::ConjugateHeatTransfer,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ElmerPhysicsMode::Auto => "自动（跟随当前物理场）",
            ElmerPhysicsMode::HeatTransfer => "固体传热 (HeatSolve)",
            ElmerPhysicsMode::Electrostatics => "静电场 (StatElecSolve)",
            ElmerPhysicsMode::ElectricCurrents => "静电流场 (StatCurrentSolve)",
            ElmerPhysicsMode::JouleHeating => "焦耳热耦合 (StatCurrent + HeatSolve)",
            ElmerPhysicsMode::SolidMechanics => "固体力学 (StressSolve)",
            ElmerPhysicsMode::ThermalStress => "热应力耦合 (HeatSolve + StressSolve)",
            ElmerPhysicsMode::ElectroThermalStress => "电热力耦合 (StatCurrent + Heat + Stress)",
            ElmerPhysicsMode::LaminarFlow => "层流 (FlowSolve)",
            ElmerPhysicsMode::ConjugateHeatTransfer => "共轭传热 (FlowSolve + HeatSolve)",
        }
    }

    pub fn resolve(self, project_kind: PhysicsKind) -> ResolvedElmerPhysics {
        match self {
            ElmerPhysicsMode::Auto => match project_kind {
                PhysicsKind::HeatTransfer => ResolvedElmerPhysics::HeatTransfer,
                PhysicsKind::Electrostatics => ResolvedElmerPhysics::Electrostatics,
                PhysicsKind::ElectricCurrents => ResolvedElmerPhysics::ElectricCurrents,
                PhysicsKind::JouleHeating => ResolvedElmerPhysics::JouleHeating,
                PhysicsKind::SolidMechanics => ResolvedElmerPhysics::SolidMechanics,
                PhysicsKind::ThermalStress => ResolvedElmerPhysics::ThermalStress,
                PhysicsKind::ElectroThermalStress => ResolvedElmerPhysics::ElectroThermalStress,
                PhysicsKind::LaminarFlow => ResolvedElmerPhysics::LaminarFlow,
                PhysicsKind::ConjugateHeatTransfer => ResolvedElmerPhysics::ConjugateHeatTransfer,
            },
            ElmerPhysicsMode::HeatTransfer => ResolvedElmerPhysics::HeatTransfer,
            ElmerPhysicsMode::Electrostatics => ResolvedElmerPhysics::Electrostatics,
            ElmerPhysicsMode::ElectricCurrents => ResolvedElmerPhysics::ElectricCurrents,
            ElmerPhysicsMode::JouleHeating => ResolvedElmerPhysics::JouleHeating,
            ElmerPhysicsMode::SolidMechanics => ResolvedElmerPhysics::SolidMechanics,
            ElmerPhysicsMode::ThermalStress => ResolvedElmerPhysics::ThermalStress,
            ElmerPhysicsMode::ElectroThermalStress => ResolvedElmerPhysics::ElectroThermalStress,
            ElmerPhysicsMode::LaminarFlow => ResolvedElmerPhysics::LaminarFlow,
            ElmerPhysicsMode::ConjugateHeatTransfer => ResolvedElmerPhysics::ConjugateHeatTransfer,
        }
    }
}

/// Concrete Elmer physics configuration resolved from [`ElmerPhysicsMode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedElmerPhysics {
    HeatTransfer,
    Electrostatics,
    ElectricCurrents,
    JouleHeating,
    SolidMechanics,
    ThermalStress,
    ElectroThermalStress,
    LaminarFlow,
    ConjugateHeatTransfer,
}

impl ResolvedElmerPhysics {
    pub fn uses_heat(self) -> bool {
        matches!(
            self,
            Self::HeatTransfer
                | Self::JouleHeating
                | Self::ThermalStress
                | Self::ElectroThermalStress
                | Self::ConjugateHeatTransfer
        )
    }

    pub fn uses_fluid(self) -> bool {
        matches!(self, Self::LaminarFlow | Self::ConjugateHeatTransfer)
    }

    pub fn uses_electro(self) -> bool {
        matches!(
            self,
            Self::Electrostatics | Self::ElectricCurrents | Self::JouleHeating | Self::ElectroThermalStress
        )
    }

    pub fn uses_current(self) -> bool {
        matches!(
            self,
            Self::ElectricCurrents | Self::JouleHeating | Self::ElectroThermalStress
        )
    }

    pub fn uses_solid(self) -> bool {
        matches!(
            self,
            Self::SolidMechanics | Self::ThermalStress | Self::ElectroThermalStress
        )
    }

    pub fn supports_transient(self) -> bool {
        self.uses_heat()
    }

    /// Primary VTU nodal scalar field name to read back into the 3D viewport.
    pub fn vtu_field_name(self) -> &'static str {
        match self {
            Self::HeatTransfer | Self::JouleHeating | Self::ConjugateHeatTransfer => "temperature",
            Self::Electrostatics | Self::ElectricCurrents => "potential",
            Self::SolidMechanics | Self::ThermalStress | Self::ElectroThermalStress => "displacement",
            Self::LaminarFlow => "velocity",
        }
    }

    /// Matching [`PhysicsKind`] metadata (unit / symbol) for displaying the VTU scalar.
    pub fn display_physics(self) -> PhysicsKind {
        match self {
            Self::HeatTransfer | Self::JouleHeating => PhysicsKind::HeatTransfer,
            Self::Electrostatics => PhysicsKind::Electrostatics,
            Self::ElectricCurrents => PhysicsKind::ElectricCurrents,
            Self::SolidMechanics => PhysicsKind::SolidMechanics,
            Self::ThermalStress => PhysicsKind::ThermalStress,
            Self::ElectroThermalStress => PhysicsKind::ElectroThermalStress,
            Self::LaminarFlow => PhysicsKind::LaminarFlow,
            Self::ConjugateHeatTransfer => PhysicsKind::ConjugateHeatTransfer,
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::HeatTransfer => "固体传热",
            Self::Electrostatics => "静电场",
            Self::ElectricCurrents => "静电流场",
            Self::JouleHeating => "焦耳热耦合",
            Self::SolidMechanics => "固体力学",
            Self::ThermalStress => "热应力耦合",
            Self::ElectroThermalStress => "电热力耦合",
            Self::LaminarFlow => "层流",
            Self::ConjugateHeatTransfer => "共轭传热",
        }
    }
}

/// Time-stepping mode for Elmer SIF export.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ElmerTimeMode {
    #[default]
    SteadyState,
    Transient {
        timestep_size: f64,
        timestep_intervals: u32,
        output_interval: u32,
        bdf_order: u32,
    },
}

/// Complete options for Elmer SIF export and execution.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ElmerExportOptions {
    pub mode: ElmerPhysicsMode,
    pub time: ElmerTimeMode,
}

impl ElmerExportOptions {
    pub fn validate(&self, project_kind: PhysicsKind) -> Result<ResolvedElmerPhysics, String> {
        let resolved = self.mode.resolve(project_kind);
        if let ElmerTimeMode::Transient {
            timestep_size,
            timestep_intervals,
            output_interval,
            bdf_order,
        } = self.time
        {
            if !resolved.supports_transient() {
                return Err(format!(
                    "瞬态时间步仅支持固体传热或焦耳热耦合模式（{}为稳态方程）",
                    resolved.short_label()
                ));
            }
            if !timestep_size.is_finite() || timestep_size <= 0.0 {
                return Err("瞬态时间步长 Δt 必须为大于 0 的有限数值".to_owned());
            }
            if timestep_intervals == 0 {
                return Err("瞬态总步数必须至少为 1".to_owned());
            }
            if output_interval == 0 {
                return Err("瞬态输出间隔必须至少为 1".to_owned());
            }
            if !(1..=5).contains(&bdf_order) {
                return Err("BDF 阶数必须在 1 到 5 之间".to_owned());
            }
        }
        Ok(resolved)
    }

    /// Resolve effective Elmer physics for a given study kind.
    /// Structural eigenfrequency studies on coupled physics (ThermalStress / ElectroThermalStress)
    /// assemble only the elastic stiffness and mass matrices, matching the internal modal solver.
    pub fn resolve_for_study(
        &self,
        project_kind: PhysicsKind,
        study_kind: crate::model::StudyKind,
    ) -> Result<ResolvedElmerPhysics, String> {
        if study_kind == crate::model::StudyKind::LinearBuckling {
            return Err("Elmer SIF 导出暂不支持线性屈曲特征值研究，请使用内置求解器".to_owned());
        }
        if study_kind == crate::model::StudyKind::TopologyOptimization {
            return Err("Elmer SIF 导出暂不支持 SIMP 拓扑优化研究，请使用内置求解器".to_owned());
        }
        if matches!(
            study_kind,
            crate::model::StudyKind::Eigenfrequency | crate::model::StudyKind::FrequencyDomain
        ) {
            let kind_name = if study_kind == crate::model::StudyKind::Eigenfrequency {
                "特征频率模态分析"
            } else {
                "频域谐响应分析"
            };
            let raw = self.mode.resolve(project_kind);
            if !raw.uses_solid() {
                return Err(format!(
                    "{kind_name}仅支持包含固体力学的物理场（当前为{}）",
                    raw.short_label()
                ));
            }
            if matches!(self.time, ElmerTimeMode::Transient { .. }) {
                return Err(format!("{kind_name}不支持瞬态时间步，请切换为稳态模式导出"));
            }
            return Ok(ResolvedElmerPhysics::SolidMechanics);
        }
        self.validate(project_kind)
    }
}

/// Format a mesh coordinate: enough precision to round-trip without exponent noise.
fn fmt(v: f64) -> String {
    format!("{v:.9}")
}

/// Format a physical scalar for SIF keywords, switching to scientific notation
/// for very small or very large magnitudes (e.g. `sigma = 1e-12` or `eps0`) so
/// values never underflow to `0.000000000`.
fn fmt_sif(v: f64) -> String {
    if v == 0.0 {
        "0.0".to_owned()
    } else if v.abs() >= 1e-4 && v.abs() < 1e9 {
        format!("{v:.9}")
    } else {
        format!("{v:.10e}")
    }
}

/// Write `case.sif`, `ELMERSOLVER_STARTINFO`, and the native Elmer mesh into
/// `dir` using default options (auto-detecting the active physics, steady state).
pub fn write_elmer_case(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    dir: &Path,
) -> Result<PathBuf, String> {
    write_elmer_case_with_options(project, params, mesh, dir, &ElmerExportOptions::default())
}

/// Write `case.sif`, `ELMERSOLVER_STARTINFO`, and the native Elmer mesh into
/// `dir` with explicit multiphysics and time-stepping options; returns the path
/// to `case.sif`.
pub fn write_elmer_case_with_options(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    dir: &Path,
    options: &ElmerExportOptions,
) -> Result<PathBuf, String> {
    let resolved = options.resolve_for_study(project.physics.kind, project.study.kind)?;
    if mesh.nodes.is_empty() || mesh.tets.is_empty() {
        return Err("网格为空：请先生成网格再导出 Elmer 案例".to_owned());
    }
    for dom in &mesh.domains {
        if let Some(mat) = project.materials.get(dom.material) {
            let has_ak = project.physics.kind.uses_heat()
                && !mat.k_temp_coeff.trim().is_empty()
                && crate::expr::eval(&mat.k_temp_coeff, params).map(|v| v.abs() > 0.0).unwrap_or(true);
            let has_as = matches!(
                project.physics.kind,
                PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress
            ) && !mat.sigma_temp_coeff.trim().is_empty()
                && crate::expr::eval(&mat.sigma_temp_coeff, params).map(|v| v.abs() > 0.0).unwrap_or(true);
            let has_bmu = project.physics.kind == PhysicsKind::ConjugateHeatTransfer
                && !mat.mu_temp_coeff.trim().is_empty()
                && crate::expr::eval(&mat.mu_temp_coeff, params).map(|v| v.abs() > 0.0).unwrap_or(true);
            if has_ak || has_as || has_bmu {
                return Err(format!(
                    "Elmer SIF 导出暂不支持材料 '{}' 的温度相关非线性物性（α_k/α_σ/β_μ），请改用内置求解器或清空温度系数",
                    mat.name
                ));
            }
            if resolved.uses_solid() && !mat.yield_stress.trim().is_empty() {
                let sy = crate::expr::eval(&mat.yield_stress, params).map_err(|e| {
                    format!("材料 '{}' 的屈服应力 σ_y '{}' 求值失败: {e}", mat.name, mat.yield_stress)
                })?;
                if !sy.is_finite() || sy < 0.0 {
                    return Err(format!(
                        "材料 '{}' 的屈服应力 σ_y 必须为非负有限数值（当前 {sy}）",
                        mat.name
                    ));
                }
                if sy > 0.0 {
                    return Err(format!(
                        "Elmer SIF 导出暂不支持材料 '{}' 的 J2 弹塑性屈服模型（σ_y = {sy} Pa），请改用内置求解器或清空屈服应力",
                        mat.name
                    ));
                }
            }
        }
    }
    for pair in project.active_identity_pairs(&mesh.identity_pairs) {
        if project.physics.kind.uses_heat() && !pair.thermal_conductance.trim().is_empty() {
            return Err(format!(
                "Elmer SIF 导出暂不支持一致对 '{}' 的有限热接触导率 hc（当前仅导出理想连续 Mortar BC），请改用内置求解器",
                pair.name
            ));
        }
        if project.physics.kind.is_structural() && !pair.contact_stiffness.trim().is_empty() {
            return Err(format!(
                "Elmer SIF 导出暂不支持一致对 '{}' 的法向罚接触刚度 kn（当前仅导出绑定连续 Mortar BC），请改用内置求解器",
                pair.name
            ));
        }
    }
    let mortar_plan = plan_elmer_mortar(project, mesh, resolved)?;
    let sif = build_sif_with_plan(project, params, mesh, &mortar_plan, options, resolved)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("无法创建导出目录: {e}"))?;
    write_elmer_mesh(mesh, &mortar_plan, dir)?;
    let sif_path = dir.join("case.sif");
    std::fs::write(&sif_path, sif).map_err(|e| format!("写入 case.sif 失败: {e}"))?;
    std::fs::write(dir.join("ELMERSOLVER_STARTINFO"), "case.sif\n")
        .map_err(|e| format!("写入 ELMERSOLVER_STARTINFO 失败: {e}"))?;
    Ok(sif_path)
}

/// Write the native Elmer mesh under `dir/mesh/`: `mesh.header`, `mesh.nodes`,
/// `mesh.elements`, `mesh.boundary` (with parent bulk elements) and `mesh.names`.
fn write_elmer_mesh(mesh: &MeshData, mortar_plan: &ElmerMortarPlan, dir: &Path) -> Result<(), String> {
    // Faces of a linear tetrahedron (node indices are 0-based here; the writer
    // adds 1).
    let faces = [[0u32, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    // Bulk elements: 1-based ids, body = domain + 1, type 504 (tet, 4 corners).
    let mut bulk = String::with_capacity(mesh.tets.len() * 48);
    let face_of = |tri: [u32; 3]| -> [u32; 3] {
        let mut k = tri;
        k.sort_unstable();
        k
    };
    let mut face_parents: HashMap<[u32; 3], [usize; 2]> = HashMap::with_capacity(mesh.tets.len() * 2);
    for (i, t) in mesh.tets.iter().enumerate() {
        let elem_id = i + 1;
        let domain = mesh.tet_domain.get(i).copied().unwrap_or(0);
        bulk.push_str(&format!(
            "{} {} 504 {} {} {} {}\n",
            elem_id,
            domain + 1,
            t[0] + 1,
            t[1] + 1,
            t[2] + 1,
            t[3] + 1
        ));
        for f in faces.iter() {
            let key = face_of([t[f[0] as usize], t[f[1] as usize], t[f[2] as usize]]);
            let entry = face_parents.entry(key).or_insert([0, 0]);
            if entry[0] == 0 {
                entry[0] = elem_id;
            } else if entry[1] == 0 {
                entry[1] = elem_id;
            }
        }
    }
    // Boundary elements: ids continue after the bulk ones, parents via O(1) map
    // lookup. Node indices are 1-based everywhere in the Elmer mesh format.
    let mut boundary = String::with_capacity(mesh.boundary_faces.len() * 64);
    for (i, f) in mesh.boundary_faces.iter().enumerate() {
        let key = face_of(f.tri);
        let parents = face_parents.get(&key).copied().unwrap_or([0, 0]);
        boundary.push_str(&format!(
            "{} {} {} {} 303 {} {} {}\n",
            mesh.tets.len() as u64 + i as u64 + 1,
            mortar_plan.face_boundary_ids[i],
            parents[0],
            parents[1],
            f.tri[0] + 1,
            f.tri[1] + 1,
            f.tri[2] + 1
        ));
    }
    let n_bulk = mesh.tets.len();
    let n_bnd = mesh.boundary_faces.len();
    let mut nodes = String::with_capacity(mesh.nodes.len() * 48);
    for (i, p) in mesh.nodes.iter().enumerate() {
        nodes.push_str(&format!(
            "{} -1 {} {} {}\n",
            i + 1,
            fmt(p[0]),
            fmt(p[1]),
            fmt(p[2])
        ));
    }
    let mut named = String::from("! ----- names for bodies -----\n");
    for (i, d) in mesh.domains.iter().enumerate() {
        named.push_str(&format!("$ {} = {}\n", d.name, i + 1));
    }
    named.push_str("! ----- names for boundaries -----\n");
    for b in &mesh.boundaries {
        named.push_str(&format!("$ {} = {}\n", b.name, b.id));
    }
    for (bid, name) in &mortar_plan.extra_names {
        named.push_str(&format!("$ {name} = {bid}\n"));
    }
    let header = if n_bnd > 0 {
        format!(
            "{} {} {}\n2\n504 {}\n303 {}\n",
            mesh.nodes.len(),
            n_bulk,
            n_bnd,
            n_bulk,
            n_bnd
        )
    } else {
        format!("{} {} 0\n1\n504 {}\n", mesh.nodes.len(), n_bulk, n_bulk)
    };
    let mesh_dir = dir.join("mesh");
    std::fs::create_dir_all(&mesh_dir).map_err(|e| format!("无法创建 mesh 目录: {e}"))?;
    std::fs::write(mesh_dir.join("mesh.header"), header)
        .map_err(|e| format!("写入 mesh.header 失败: {e}"))?;
    std::fs::write(mesh_dir.join("mesh.nodes"), nodes)
        .map_err(|e| format!("写入 mesh.nodes 失败: {e}"))?;
    std::fs::write(mesh_dir.join("mesh.elements"), bulk)
        .map_err(|e| format!("写入 mesh.elements 失败: {e}"))?;
    std::fs::write(mesh_dir.join("mesh.boundary"), boundary)
        .map_err(|e| format!("写入 mesh.boundary 失败: {e}"))?;
    std::fs::write(mesh_dir.join("mesh.names"), named)
        .map_err(|e| format!("写入 mesh.names 失败: {e}"))?;
    Ok(())
}

/// Returns true if an expression AST references spatial coordinates `x`, `y`, or `z`.
fn uses_spatial_coords(ast: &Expr) -> bool {
    match ast {
        Expr::Num(_) => false,
        Expr::Var(name) => matches!(name.as_str(), "x" | "y" | "z"),
        Expr::Neg(inner) => uses_spatial_coords(inner),
        Expr::Bin(_, a, b) => uses_spatial_coords(a) || uses_spatial_coords(b),
        Expr::Call(_, args) => args.iter().any(uses_spatial_coords),
    }
}

fn fmt_matc_num(v: f64) -> String {
    if v < 0.0 {
        format!("({v})")
    } else {
        format!("{v}")
    }
}

/// Translate an `Expr` AST into an Elmer MATC expression string, substituting
/// model parameters/constants and mapping `x, y, z` to `tx(0), tx(1), tx(2)`.
pub fn expr_to_matc(ast: &Expr, params: &HashMap<String, f64>) -> Result<String, String> {
    match ast {
        Expr::Num(v) => {
            if !v.is_finite() {
                return Err("表达式包含非有限数值".to_owned());
            }
            Ok(fmt_matc_num(*v))
        }
        Expr::Var(name) => match name.as_str() {
            "x" => Ok("tx(0)".to_owned()),
            "y" => Ok("tx(1)".to_owned()),
            "z" => Ok("tx(2)".to_owned()),
            other => {
                if let Some(&v) = params.get(other) {
                    Ok(fmt_matc_num(v))
                } else if let Some(v) = crate::expr::builtin_constant(other) {
                    Ok(fmt_matc_num(v))
                } else {
                    Err(format!("未知参数: {other}"))
                }
            }
        },
        Expr::Neg(inner) => Ok(format!("(-({}))", expr_to_matc(inner, params)?)),
        Expr::Bin(op, a, b) => {
            let ma = expr_to_matc(a, params)?;
            let mb = expr_to_matc(b, params)?;
            let out = match op {
                BinOp::Add => format!("({ma} + {mb})"),
                BinOp::Sub => format!("({ma} - {mb})"),
                BinOp::Mul => format!("({ma} * {mb})"),
                BinOp::Div => format!("({ma} / {mb})"),
                BinOp::Pow => format!("({ma} ^ {mb})"),
                BinOp::Rem => return Err("MATC 空间表达式暂不支持取余运算 (%)".to_owned()),
            };
            Ok(out)
        }
        Expr::Call(name, args) => {
            let mut margs = Vec::with_capacity(args.len());
            for a in args {
                margs.push(expr_to_matc(a, params)?);
            }
            let lname = name.to_ascii_lowercase();
            match lname.as_str() {
                "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh"
                | "exp" | "sqrt" | "abs" | "floor" | "ceil" if margs.len() == 1 => {
                    Ok(format!("{lname}({})", margs[0]))
                }
                // In Elmer MATC, `log(x)` is the natural logarithm (`ln` does not exist).
                // In crate::expr, `ln` is natural log while `log`/`log10` are base-10.
                "ln" if margs.len() == 1 => Ok(format!("log({})", margs[0])),
                "exp2" if margs.len() == 1 => Ok(format!("(2 ^ ({}))", margs[0])),
                "log" | "log10" if margs.len() == 1 => Ok(format!("(log({}) / log(10))", margs[0])),
                "log2" if margs.len() == 1 => Ok(format!("(log({}) / log(2))", margs[0])),
                "pow" if margs.len() == 2 => Ok(format!("(({}) ^ ({}))", margs[0], margs[1])),
                "hypot" if margs.len() == 2 => {
                    Ok(format!("sqrt((({}) ^ 2) + (({}) ^ 2))", margs[0], margs[1]))
                }
                "gauss" if margs.len() == 2 => Ok(format!(
                    "exp((-((({}) ^ 2) / (2 * (({}) ^ 2)))))",
                    margs[0], margs[1]
                )),
                "step" if margs.len() == 1 => Ok(format!("(if ({} >= 0) 1; else 0;)", margs[0])),
                _ => Err(format!("MATC 暂不支持函数 {name}({} args)", margs.len())),
            }
        }
    }
}

/// Format a scalar expression into an Elmer SIF keyword clause, automatically
/// emitting `Variable Coordinate` + `Real MATC "..."` when the expression
/// references `x`, `y`, or `z`. Optional `scale_denom` divides the value (e.g.
/// `rho` to convert volumetric heat source `Q [W/m³]` into specific `W/kg`).
/// Empty, unparseable, or unevaluable expressions return a contextual Chinese
/// error instead of silently substituting defaults.
fn format_scalar_sif_clause(
    keyword: &str,
    expr_str: &str,
    params: &HashMap<String, f64>,
    scale_denom: Option<f64>,
    label: &str,
) -> Result<String, String> {
    let trimmed = expr_str.trim();
    if trimmed.is_empty() {
        return Err(format!("{label}表达式为空"));
    }
    let ast = crate::expr::parse(trimmed).map_err(|e| format!("{label}表达式解析失败: {e}"))?;
    if uses_spatial_coords(&ast) {
        let matc = expr_to_matc(&ast, params)
            .map_err(|e| format!("{label} MATC 转换失败: {e}"))?;
        let final_expr = match scale_denom {
            Some(d) if d.abs() > 0.0 => format!("({matc}) / {}", fmt_sif(d)),
            _ => matc,
        };
        return Ok(format!(
            "  {keyword} = Variable Coordinate\n    Real MATC \"{final_expr}\"\n"
        ));
    }
    let val = crate::expr::eval(trimmed, params)
        .map_err(|e| format!("{label}表达式求值失败: {e}"))?;
    if !val.is_finite() {
        return Err(format!("{label}表达式结果非有限数值"));
    }
    let scaled = match scale_denom {
        Some(d) if d.abs() > 0.0 => val / d,
        _ => val,
    };
    Ok(format!("  {keyword} = Real {}\n", fmt_sif(scaled)))
}

/// Evaluate a positive scalar material property expression, propagating parse,
/// spatial, evaluation, and positivity errors with contextual Chinese messages.
fn eval_material_prop(
    mat_name: &str,
    prop_label: &str,
    expr_str: &str,
    params: &HashMap<String, f64>,
) -> Result<f64, String> {
    let trimmed = expr_str.trim();
    if trimmed.is_empty() {
        return Err(format!("材料「{mat_name}」的{prop_label}表达式为空"));
    }
    let ast = crate::expr::parse(trimmed)
        .map_err(|e| format!("材料「{mat_name}」的{prop_label}表达式解析失败: {e}"))?;
    if uses_spatial_coords(&ast) {
        return Err(format!(
            "材料「{mat_name}」的{prop_label}表达式（{trimmed}）包含空间坐标，当前 Elmer 导出仅支持常数或参数材料物性"
        ));
    }
    let val = crate::expr::eval(trimmed, params)
        .map_err(|e| format!("材料「{mat_name}」的{prop_label}表达式求值失败: {e}"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!(
            "材料「{mat_name}」的{prop_label}必须大于 0（当前为 {val}）"
        ));
    }
    Ok(val)
}

/// Per-face boundary ID remapping for Elmer Mortar BCs so each active FormAssembly identity pair
/// targets only its exact contacting triangles (preserving exposed partial-face triangles and
/// allowing multiple pairs to touch disjoint patches of the same face bin).
struct ElmerMortarPlan {
    face_boundary_ids: Vec<u32>,
    extra_names: Vec<(u32, String)>,
    /// `(pair_id, src_patch_bid, dst_patch_bid)` for every active mortar pair.
    pairs: Vec<(u32, u32, u32)>,
    /// Node pairs from actual coplanar overlapping mortar face pairs for connectivity checks.
    coupled_edges: Vec<(u32, u32)>,
}

fn plan_elmer_mortar(
    project: &Project,
    mesh: &MeshData,
    resolved: ResolvedElmerPhysics,
) -> Result<ElmerMortarPlan, String> {
    let mut face_boundary_ids: Vec<u32> = mesh.boundary_faces.iter().map(|f| f.boundary_id).collect();
    let active = project.active_identity_pairs(&mesh.identity_pairs);
    if active.is_empty() {
        return Ok(ElmerMortarPlan {
            face_boundary_ids,
            extra_names: Vec::new(),
            pairs: Vec::new(),
            coupled_edges: Vec::new(),
        });
    }

    let heat_bnds: std::collections::HashSet<u32> = project
        .physics
        .heat
        .boundaries
        .iter()
        .map(|bc| bc.boundary)
        .collect();
    let electro_bnds: std::collections::HashSet<u32> = project
        .physics
        .electro
        .boundaries
        .iter()
        .map(|bc| bc.boundary)
        .collect();
    let current_bnds: std::collections::HashSet<u32> = project
        .physics
        .current
        .boundaries
        .iter()
        .map(|bc| bc.boundary)
        .collect();
    let solid_bnds: std::collections::HashSet<u32> = project
        .physics
        .solid
        .boundaries
        .iter()
        .map(|bc| bc.boundary)
        .collect();
    let fluid_bnds: std::collections::HashSet<u32> = project
        .physics
        .fluid
        .boundaries
        .iter()
        .map(|bc| bc.boundary)
        .collect();
    let active_fields_count = usize::from(resolved.uses_heat())
        + usize::from(resolved.uses_current())
        + usize::from(resolved.uses_solid())
        + usize::from(resolved.uses_fluid());
    if active_fields_count >= 2 {
        for pair in &active {
            for &bid in pair
                .source_boundaries
                .iter()
                .chain(pair.destination_boundaries.iter())
            {
                let mut present = Vec::new();
                let mut absent = Vec::new();
                if resolved.uses_heat() {
                    if heat_bnds.contains(&bid) { present.push("热学"); } else { absent.push("热学"); }
                }
                if resolved.uses_current() {
                    if current_bnds.contains(&bid) { present.push("电学"); } else { absent.push("电学"); }
                }
                if resolved.uses_solid() {
                    if solid_bnds.contains(&bid) { present.push("结构"); } else { absent.push("结构"); }
                }
                if resolved.uses_fluid() {
                    if fluid_bnds.contains(&bid) { present.push("流体"); } else { absent.push("流体"); }
                }
                if !present.is_empty() && !absent.is_empty() {
                    return Err(format!(
                        "{}模式下，一致对 ap{} 的接触边界 {bid} 仅设置了{}边界条件（未设置{}边界条件）；Elmer 的共享 Mortar BC 无法在单一接触面上仅断开部分物理场而保持其他物理场连续，请移除该接触面上的显式边界条件或禁用此一致对。",
                        resolved.short_label(),
                        pair.id,
                        present.join("/"),
                        absent.join("/"),
                    ));
                }
            }
        }
    }
    let mut explicit_bnds: std::collections::HashSet<u32> = std::collections::HashSet::new();
    if resolved.uses_heat() {
        explicit_bnds.extend(&heat_bnds);
    }
    if resolved == ResolvedElmerPhysics::Electrostatics {
        explicit_bnds.extend(&electro_bnds);
    }
    if resolved.uses_current() {
        explicit_bnds.extend(&current_bnds);
    }
    if resolved.uses_solid() {
        explicit_bnds.extend(&solid_bnds);
    }
    if resolved.uses_fluid() {
        explicit_bnds.extend(&fluid_bnds);
    }
    let normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);
    let tol = mesh.contact_tol;
    let pad = glam::DVec3::splat(tol);

    let mut next_bid = mesh
        .boundaries
        .iter()
        .map(|b| b.id)
        .chain(mesh.boundary_faces.iter().map(|f| f.boundary_id))
        .max()
        .unwrap_or(0)
        + 1;
    let mut claimed_face: Vec<Option<u32>> = vec![None; mesh.boundary_faces.len()];
    let mut extra_names = Vec::new();
    let mut pairs = Vec::new();
    let mut coupled_edges = Vec::new();

    struct FaceItem {
        face_idx: usize,
        pts: [glam::DVec3; 3],
        outward: glam::DVec3,
        mn: glam::DVec3,
        mx: glam::DVec3,
    }

    let collect_side = |dom: usize, bnds: &[u32]| -> Vec<FaceItem> {
        let mut out = Vec::new();
        for (fi, (f, opt_n)) in mesh.boundary_faces.iter().zip(&normals).enumerate() {
            let Some(outward) = *opt_n else {
                continue;
            };
            if f.domain as usize != dom
                || !bnds.contains(&f.boundary_id)
                || explicit_bnds.contains(&f.boundary_id)
            {
                continue;
            }
            let p0 = glam::DVec3::from_array(mesh.nodes[f.tri[0] as usize]);
            let p1 = glam::DVec3::from_array(mesh.nodes[f.tri[1] as usize]);
            let p2 = glam::DVec3::from_array(mesh.nodes[f.tri[2] as usize]);
            out.push(FaceItem {
                face_idx: fi,
                pts: [p0, p1, p2],
                outward,
                mn: p0.min(p1).min(p2),
                mx: p0.max(p1).max(p2),
            });
        }
        out
    };

    for pair in active {
        let src_items = collect_side(pair.domain_a, &pair.source_boundaries);
        let dst_items = collect_side(pair.domain_b, &pair.destination_boundaries);
        if src_items.is_empty() || dst_items.is_empty() {
            continue;
        }
        let mut c_min = glam::DVec3::splat(f64::INFINITY);
        let mut c_max = glam::DVec3::splat(f64::NEG_INFINITY);
        for it in src_items.iter().chain(dst_items.iter()) {
            c_min = c_min.min(it.mn);
            c_max = c_max.max(it.mx);
        }
        let mut grid = UniformGrid3D::new(c_min - pad, c_max + pad, dst_items.len(), 24);
        for (ti, it) in dst_items.iter().enumerate() {
            grid.insert(it.mn - pad, it.mx + pad, ti);
        }
        let mut visited = vec![0u32; dst_items.len()];
        let mut stamp = 0u32;
        let mut src_hits: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut dst_hits: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut pair_edges: Vec<(u32, u32)> = Vec::new();
        for s in &src_items {
            grid.query_unique(s.mn - pad, s.mx + pad, &mut visited, &mut stamp, |ti| {
                let d = &dst_items[ti];
                if s.outward.dot(d.outward) > -0.7 {
                    return false;
                }
                if coplanar_triangle_overlap(s.pts, d.pts, tol).is_some() {
                    src_hits.insert(s.face_idx);
                    dst_hits.insert(d.face_idx);
                    pair_edges.push((
                        mesh.boundary_faces[s.face_idx].tri[0],
                        mesh.boundary_faces[d.face_idx].tri[0],
                    ));
                }
                false
            });
        }
        if src_hits.is_empty() || dst_hits.is_empty() {
            continue;
        }
        for &fi in src_hits.iter().chain(dst_hits.iter()) {
            if let Some(prev_pair) = claimed_face[fi] {
                return Err(format!(
                    "Elmer 导出失败：域 {} 的同一边界三角形同时参与一致对 ap{prev_pair} 与 ap{} 的接触，无法在单一边界 ID 上表示多个 Mortar BC；请细化网格或切换为“形成联合体”。",
                    mesh.boundary_faces[fi].domain + 1,
                    pair.id
                ));
            }
        }
        let dst_bid = next_bid;
        next_bid += 1;
        let src_bid = next_bid;
        next_bid += 1;
        for &fi in &dst_hits {
            claimed_face[fi] = Some(pair.id);
            face_boundary_ids[fi] = dst_bid;
        }
        for &fi in &src_hits {
            claimed_face[fi] = Some(pair.id);
            face_boundary_ids[fi] = src_bid;
        }
        extra_names.push((dst_bid, format!("ap{}_destination", pair.id)));
        extra_names.push((src_bid, format!("ap{}_source", pair.id)));
        pairs.push((pair.id, src_bid, dst_bid));
        coupled_edges.extend(pair_edges);
    }

    Ok(ElmerMortarPlan {
        face_boundary_ids,
        extra_names,
        pairs,
        coupled_edges,
    })
}

/// Build the ElmerSolver input deck using default options (auto physics, steady state).
#[cfg(test)]
fn build_sif(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
) -> Result<String, String> {
    build_sif_with_options(project, params, mesh, &ElmerExportOptions::default())
}

/// Build the ElmerSolver input deck with explicit multiphysics and time options.
#[cfg(test)]
fn build_sif_with_options(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    options: &ElmerExportOptions,
) -> Result<String, String> {
    let resolved = options.resolve_for_study(project.physics.kind, project.study.kind)?;
    let plan = plan_elmer_mortar(project, mesh, resolved)?;
    build_sif_with_plan(project, params, mesh, &plan, options, resolved)
}

#[allow(clippy::too_many_arguments)]
fn emit_linear_solver_block(
    s: &mut String,
    solver_id: u32,
    equation: &str,
    module: &str,
    procedure: &str,
    variable: &str,
    dofs: u8,
    extra_keywords: &str,
    has_mortar: bool,
) {
    let mortar_kw = if has_mortar {
        "  Apply Mortar BCs = Logical True\n"
    } else {
        ""
    };
    s.push_str(&format!(
        "Solver {solver_id}\n  Equation = {equation}\n  Procedure = \"{module}\" \"{procedure}\"\n  Variable = {variable}\n  Variable DOFs = {dofs}\n{extra_keywords}  Steady State Convergence Tolerance = 1.0e-6\n  Linear System Solver = Iterative\n  Linear System Iterative Method = BiCGStab\n  Linear System Max Iterations = 1000\n  Linear System Convergence Tolerance = 1.0e-10\n  Linear System Preconditioning = ILU0\n{mortar_kw}  Exec Solver = Always\nEnd\n\n"
    ));
}

/// Validate and sum one or more scalar/spatial load expressions into a single
/// Elmer SIF keyword clause. Every non-spatial expression is evaluated and
/// checked for finiteness independently before combining with translated
/// spatial MATC terms.
fn format_summed_scalar_sif_clause(
    keyword: &str,
    exprs: &[&str],
    params: &HashMap<String, f64>,
    label: &str,
) -> Result<String, String> {
    let mut scalar_sum = 0.0f64;
    let mut spatial_terms: Vec<String> = Vec::new();
    for raw in exprs {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(format!("{label}表达式为空"));
        }
        let ast = crate::expr::parse(trimmed).map_err(|e| format!("{label}表达式解析失败: {e}"))?;
        if uses_spatial_coords(&ast) {
            let matc = expr_to_matc(&ast, params)
                .map_err(|e| format!("{label} MATC 转换失败: {e}"))?;
            spatial_terms.push(matc);
        } else {
            let val = crate::expr::eval(trimmed, params)
                .map_err(|e| format!("{label}表达式求值失败: {e}"))?;
            if !val.is_finite() {
                return Err(format!("{label}表达式结果非有限数值"));
            }
            scalar_sum += val;
            if !scalar_sum.is_finite() {
                return Err(format!("{label}表达式之和非有限数值"));
            }
        }
    }
    if spatial_terms.is_empty() {
        return Ok(format!("  {keyword} = Real {}\n", fmt_sif(scalar_sum)));
    }
    if scalar_sum != 0.0 {
        spatial_terms.push(fmt_matc_num(scalar_sum));
    }
    let combined = if spatial_terms.len() == 1 {
        spatial_terms.remove(0)
    } else {
        format!("({})", spatial_terms.join(" + "))
    };
    Ok(format!(
        "  {keyword} = Variable Coordinate\n    Real MATC \"{combined}\"\n"
    ))
}

fn format_nonneg_scalar_sif_clause(
    keyword: &str,
    expr_str: &str,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    bid: u32,
    label: &str,
) -> Result<String, String> {
    let trimmed = expr_str.trim();
    if trimmed.is_empty() {
        return Err(format!("{label}表达式为空"));
    }
    let ast = crate::expr::parse(trimmed).map_err(|e| format!("{label}表达式解析失败: {e}"))?;
    if uses_spatial_coords(&ast) {
        for f in mesh.boundary_faces.iter().filter(|f| f.boundary_id == bid) {
            let p0 = mesh.nodes[f.tri[0] as usize];
            let p1 = mesh.nodes[f.tri[1] as usize];
            let p2 = mesh.nodes[f.tri[2] as usize];
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            let cz = (p0[2] + p1[2] + p2[2]) / 3.0;
            let val = crate::expr::eval_ast(&ast, &mut |name| match name {
                "x" => Some(cx),
                "y" => Some(cy),
                "z" => Some(cz),
                other => params
                    .get(other)
                    .copied()
                    .or_else(|| crate::expr::builtin_constant(other)),
            })
            .map_err(|e| format!("{label}空间表达式求值失败: {e}"))?;
            if !val.is_finite() || val < 0.0 {
                return Err(format!(
                    "{label}在边界 {bid} 上出现负数或非有限数值（{val}）"
                ));
            }
        }
        let matc = expr_to_matc(&ast, params)
            .map_err(|e| format!("{label} MATC 转换失败: {e}"))?;
        return Ok(format!(
            "  {keyword} = Variable Coordinate\n    Real MATC \"{matc}\"\n"
        ));
    }
    let val = crate::expr::eval(trimmed, params)
        .map_err(|e| format!("{label}表达式求值失败: {e}"))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!("{label}不能为负数或非有限数值（当前为 {val}）"));
    }
    Ok(format!("  {keyword} = Real {}\n", fmt_sif(val)))
}

fn format_heat_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    bid: u32,
) -> Result<String, String> {
    let applied: Vec<&crate::model::HeatBc> = project
        .physics
        .heat
        .boundaries
        .iter()
        .filter(|bc| bc.boundary == bid)
        .collect();
    if applied.is_empty() {
        return Ok(
            "  ! Default adiabatic face\n  Heat Flux BC = Logical True\n  Heat Flux = Real 0.0\n"
                .to_owned(),
        );
    }
    let temps: Vec<&crate::model::HeatBc> = applied
        .iter()
        .copied()
        .filter(|bc| matches!(bc.kind, HeatBcKind::Temperature))
        .collect();
    if temps.len() > 1 {
        return Err(format!(
            "边界 {bid} 设置了多个固定温度边界条件，Elmer 无法在同一边界上同时施加多个 Dirichlet 温度"
        ));
    }
    if let Some(bc) = temps.first() {
        if applied.len() > 1 {
            return Err(format!(
                "边界 {bid} 同时设置了固定温度与热通量/对流条件，Elmer 无法在同一边界合并这些条件，请只保留一种"
            ));
        }
        return format_scalar_sif_clause(
            "Temperature",
            &bc.value,
            params,
            None,
            &format!("边界 {bid} 温度"),
        );
    }
    let fluxes: Vec<&crate::model::HeatBc> = applied
        .iter()
        .copied()
        .filter(|bc| matches!(bc.kind, HeatBcKind::HeatFlux))
        .collect();
    let convs: Vec<&crate::model::HeatBc> = applied
        .iter()
        .copied()
        .filter(|bc| matches!(bc.kind, HeatBcKind::Convection))
        .collect();
    if convs.len() > 1 {
        return Err(format!(
            "边界 {bid} 设置了多个对流换热条件，Elmer 单边界仅支持一个对流系数/环境温度组合"
        ));
    }
    let mut out = String::new();
    if !fluxes.is_empty() {
        let parts: Vec<&str> = fluxes.iter().map(|bc| bc.value.as_str()).collect();
        let flux = format_summed_scalar_sif_clause(
            "Heat Flux",
            &parts,
            params,
            &format!("边界 {bid} 热通量"),
        )?;
        out.push_str(&format!("  Heat Flux BC = Logical True\n{flux}"));
    }
    if let Some(bc) = convs.first() {
        let h = format_nonneg_scalar_sif_clause(
            "Heat Transfer Coefficient",
            &bc.h,
            params,
            mesh,
            bid,
            &format!("边界 {bid} 对流系数"),
        )?;
        let ti = format_scalar_sif_clause(
            "External Temperature",
            &bc.t_inf,
            params,
            None,
            &format!("边界 {bid} 环境温度"),
        )?;
        out.push_str(&h);
        out.push_str(&ti);
    }
    Ok(out)
}

enum PotentialBcItem<'a> {
    Ground,
    Potential(&'a str),
    Neumann(&'a str),
}

fn eval_expr_on_node(
    ast: &crate::expr::Expr,
    params: &HashMap<String, f64>,
    node: [f64; 3],
    label: &str,
) -> Result<f64, String> {
    let mut lookup = |name: &str| -> Option<f64> {
        match name {
            "x" => Some(node[0]),
            "y" => Some(node[1]),
            "z" => Some(node[2]),
            _ => params
                .get(name)
                .copied()
                .or_else(|| crate::expr::builtin_constant(name)),
        }
    };
    let val = crate::expr::eval_ast(ast, &mut lookup)
        .map_err(|e| format!("{label} 表达式求值失败: {e}"))?;
    if !val.is_finite() {
        return Err(format!("{label} 在节点处得到非有限值 ({val})"));
    }
    Ok(val)
}

/// Mirror the internal FEM solver's shared-node Dirichlet conflict and
/// per-component constraint checks before emitting an Elmer SIF deck.
fn validate_elmer_export_constraints(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    resolved: ResolvedElmerPhysics,
    mortar_plan: &ElmerMortarPlan,
    remaining_bnds: &std::collections::HashSet<u32>,
    time: ElmerTimeMode,
) -> Result<(), String> {
    let n = mesh.nodes.len();
    if n == 0 || mesh.tets.is_empty() {
        return Ok(());
    }

    let mut bnd_nodes: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut bnd_faces: HashMap<u32, Vec<usize>> = HashMap::new();
    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        let bid = mortar_plan
            .face_boundary_ids
            .get(fi)
            .copied()
            .unwrap_or(face.boundary_id);
        bnd_nodes.entry(bid).or_default().extend_from_slice(&face.tri);
        bnd_faces.entry(bid).or_default().push(fi);
    }
    for nodes in bnd_nodes.values_mut() {
        nodes.sort_unstable();
        nodes.dedup();
    }

    let coupled_edges = &mortar_plan.coupled_edges;

    if resolved.uses_electro() {
        let mut is_dir = vec![false; n];
        let mut dir_val = vec![0.0f64; n];
        if resolved == ResolvedElmerPhysics::Electrostatics {
            for bc in &project.physics.electro.boundaries {
                if !remaining_bnds.contains(&bc.boundary) {
                    continue;
                }
                let Some(nodes) = bnd_nodes.get(&bc.boundary) else {
                    continue;
                };
                match bc.kind {
                    ElectroBcKind::Ground => {
                        for &node in nodes {
                            crate::fem::assign_dirichlet(
                                &mut is_dir,
                                &mut dir_val,
                                node,
                                0.0,
                                "Elmer 静电场导出",
                            )?;
                        }
                    }
                    ElectroBcKind::Potential => {
                        let ast = crate::expr::parse(bc.value.trim())
                            .map_err(|e| format!("边界 {} 电势表达式解析失败: {e}", bc.boundary))?;
                        let label = format!("边界 {} 电势", bc.boundary);
                        for &node in nodes {
                            let val = eval_expr_on_node(&ast, params, mesh.nodes[node as usize], &label)?;
                            crate::fem::assign_dirichlet(
                                &mut is_dir,
                                &mut dir_val,
                                node,
                                val,
                                "Elmer 静电场导出",
                            )?;
                        }
                    }
                    ElectroBcKind::SurfaceCharge => {}
                }
            }
        } else {
            for bc in &project.physics.current.boundaries {
                if !remaining_bnds.contains(&bc.boundary) {
                    continue;
                }
                let Some(nodes) = bnd_nodes.get(&bc.boundary) else {
                    continue;
                };
                match bc.kind {
                    CurrentBcKind::Ground => {
                        for &node in nodes {
                            crate::fem::assign_dirichlet(
                                &mut is_dir,
                                &mut dir_val,
                                node,
                                0.0,
                                "Elmer 静电流场导出",
                            )?;
                        }
                    }
                    CurrentBcKind::Potential => {
                        let ast = crate::expr::parse(bc.value.trim())
                            .map_err(|e| format!("边界 {} 电势表达式解析失败: {e}", bc.boundary))?;
                        let label = format!("边界 {} 电势", bc.boundary);
                        for &node in nodes {
                            let val = eval_expr_on_node(&ast, params, mesh.nodes[node as usize], &label)?;
                            crate::fem::assign_dirichlet(
                                &mut is_dir,
                                &mut dir_val,
                                node,
                                val,
                                "Elmer 静电流场导出",
                            )?;
                        }
                    }
                    CurrentBcKind::NormalCurrentDensity => {}
                }
            }
        }
        crate::fem::validate_component_constraints(
            n,
            &mesh.tets,
            coupled_edges,
            &is_dir,
            "静电场/静电流场/焦耳热模式下每个连通域至少需要在一个有效边界上设置接地或固定电势条件，否则电势无唯一解",
        )?;
    }

    if resolved.uses_heat() {
        let mut is_dir = vec![false; n];
        let mut dir_val = vec![0.0f64; n];
        let mut constrained = vec![false; n];
        for bc in &project.physics.heat.boundaries {
            if !remaining_bnds.contains(&bc.boundary) {
                continue;
            }
            let Some(nodes) = bnd_nodes.get(&bc.boundary) else {
                continue;
            };
            match bc.kind {
                HeatBcKind::Temperature => {
                    let ast = crate::expr::parse(bc.value.trim())
                        .map_err(|e| format!("边界 {} 温度表达式解析失败: {e}", bc.boundary))?;
                    let label = format!("边界 {} 温度", bc.boundary);
                    for &node in nodes {
                        let val = eval_expr_on_node(&ast, params, mesh.nodes[node as usize], &label)?;
                        crate::fem::assign_dirichlet(
                            &mut is_dir,
                            &mut dir_val,
                            node,
                            val,
                            "Elmer 传热导出",
                        )?;
                        constrained[node as usize] = true;
                    }
                }
                HeatBcKind::Convection => {
                    let ast = crate::expr::parse(bc.h.trim())
                        .map_err(|e| format!("边界 {} 对流系数表达式解析失败: {e}", bc.boundary))?;
                    let label = format!("边界 {} 对流系数", bc.boundary);
                    if let Some(face_indices) = bnd_faces.get(&bc.boundary) {
                        for &fi in face_indices {
                            let face = &mesh.boundary_faces[fi];
                            let p0 = glam::DVec3::from_array(mesh.nodes[face.tri[0] as usize]);
                            let p1 = glam::DVec3::from_array(mesh.nodes[face.tri[1] as usize]);
                            let p2 = glam::DVec3::from_array(mesh.nodes[face.tri[2] as usize]);
                            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
                            if area < 1e-26 || !area.is_finite() {
                                continue;
                            }
                            let centroid = ((p0 + p1 + p2) / 3.0).to_array();
                            let h = eval_expr_on_node(&ast, params, centroid, &label)?;
                            if h > 0.0 {
                                for &node in &face.tri {
                                    constrained[node as usize] = true;
                                }
                            }
                        }
                    }
                }
                HeatBcKind::HeatFlux => {}
            }
        }
        if matches!(time, ElmerTimeMode::SteadyState) {
            crate::fem::validate_component_constraints(
                n,
                &mesh.tets,
                coupled_edges,
                &constrained,
                "稳态传热模式下每个连通域至少需要一个定温或正对流边界条件，否则温度场无唯一解",
            )?;
        }
    }

    Ok(())
}

fn format_potential_bc_clauses(
    items: &[PotentialBcItem<'_>],
    params: &HashMap<String, f64>,
    bid: u32,
    default_comment: &str,
    neumann_keyword: &str,
    neumann_label: &str,
) -> Result<(String, bool), String> {
    if items.is_empty() {
        return Ok((default_comment.to_owned(), false));
    }
    let dirichlets: Vec<&PotentialBcItem<'_>> = items
        .iter()
        .filter(|b| matches!(b, PotentialBcItem::Ground | PotentialBcItem::Potential(_)))
        .collect();
    let neumanns: Vec<&str> = items
        .iter()
        .filter_map(|b| match b {
            PotentialBcItem::Neumann(v) => Some(*v),
            _ => None,
        })
        .collect();
    if dirichlets.len() > 1 {
        return Err(format!(
            "边界 {bid} 设置了多个接地/固定电势条件，Elmer 无法在同一边界上同时施加多个电势 Dirichlet 条件"
        ));
    }
    if let Some(bc) = dirichlets.first() {
        if !neumanns.is_empty() {
            return Err(format!(
                "边界 {bid} 同时设置了接地/固定电势与{neumann_label}条件，Elmer 无法在同一边界合并这些条件，请只保留一种"
            ));
        }
        let clause = match bc {
            PotentialBcItem::Ground => "  Potential = Real 0.0\n".to_owned(),
            PotentialBcItem::Potential(val) => format_scalar_sif_clause(
                "Potential",
                val,
                params,
                None,
                &format!("边界 {bid} 电势"),
            )?,
            PotentialBcItem::Neumann(_) => unreachable!(),
        };
        return Ok((clause, true));
    }
    let clause = format_summed_scalar_sif_clause(
        neumann_keyword,
        &neumanns,
        params,
        &format!("边界 {bid} {neumann_label}"),
    )?;
    Ok((clause, false))
}

fn format_electro_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    bid: u32,
) -> Result<(String, bool), String> {
    let items: Vec<PotentialBcItem<'_>> = project
        .physics
        .electro
        .boundaries
        .iter()
        .filter(|bc| bc.boundary == bid)
        .map(|bc| match bc.kind {
            ElectroBcKind::Ground => PotentialBcItem::Ground,
            ElectroBcKind::Potential => PotentialBcItem::Potential(bc.value.as_str()),
            ElectroBcKind::SurfaceCharge => PotentialBcItem::Neumann(bc.value.as_str()),
        })
        .collect();
    format_potential_bc_clauses(
        &items,
        params,
        bid,
        "  ! Default zero charge\n",
        "Surface Charge Density",
        "表面电荷密度",
    )
}

fn format_current_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    bid: u32,
) -> Result<(String, bool), String> {
    let items: Vec<PotentialBcItem<'_>> = project
        .physics
        .current
        .boundaries
        .iter()
        .filter(|bc| bc.boundary == bid)
        .map(|bc| match bc.kind {
            CurrentBcKind::Ground => PotentialBcItem::Ground,
            CurrentBcKind::Potential => PotentialBcItem::Potential(bc.value.as_str()),
            CurrentBcKind::NormalCurrentDensity => PotentialBcItem::Neumann(bc.value.as_str()),
        })
        .collect();
    format_potential_bc_clauses(
        &items,
        params,
        bid,
        "  ! Default electric insulation\n",
        "Current Density",
        "法向电流密度",
    )
}

fn build_sif_initial_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    options: &ElmerExportOptions,
    resolved: ResolvedElmerPhysics,
) -> Result<(String, String), String> {
    let init_temp_clause = if !resolved.uses_heat() {
        String::new()
    } else if matches!(options.time, ElmerTimeMode::Transient { .. }) {
        let t0 = crate::expr::eval(&project.study.initial_temp, params)
            .map_err(|e| format!("瞬态初始温度 '{}': {e}", project.study.initial_temp))?;
        if !t0.is_finite() {
            return Err(format!("瞬态初始温度必须为有限数值（当前 {t0}）"));
        }
        format!("  Temperature = Real {}\n", fmt_sif(t0))
    } else {
        match project
            .physics
            .heat
            .boundaries
            .iter()
            .find(|b| matches!(b.kind, HeatBcKind::Temperature))
        {
            Some(bc) => format_scalar_sif_clause(
                "Temperature",
                &bc.value,
                params,
                None,
                &format!("初始温度（来自边界 {}）", bc.boundary),
            )?,
            None => format!("  Temperature = Real {}\n", fmt_sif(293.15)),
        }
    };

    let init_pot_clause = if !resolved.uses_electro() {
        String::new()
    } else {
        let ref_bc = if resolved == ResolvedElmerPhysics::Electrostatics {
            project
                .physics
                .electro
                .boundaries
                .iter()
                .find(|b| matches!(b.kind, ElectroBcKind::Potential))
                .map(|b| (b.boundary, b.value.as_str()))
        } else {
            project
                .physics
                .current
                .boundaries
                .iter()
                .find(|b| matches!(b.kind, CurrentBcKind::Potential))
                .map(|b| (b.boundary, b.value.as_str()))
        };
        match ref_bc {
            Some((bid, expr_str)) => {
                let trimmed = expr_str.trim();
                if crate::expr::parse(trimmed).is_ok_and(|ast| uses_spatial_coords(&ast)) {
                    "  Potential = Real 0.0\n".to_owned()
                } else {
                    format_scalar_sif_clause(
                        "Potential",
                        expr_str,
                        params,
                        None,
                        &format!("初始电势（来自边界 {bid}）"),
                    )?
                }
            }
            None => "  Potential = Real 0.0\n".to_owned(),
        }
    };

    Ok((init_temp_clause, init_pot_clause))
}

fn emit_sif_simulation_and_constants(
    s: &mut String,
    options: &ElmerExportOptions,
    resolved: ResolvedElmerPhysics,
) {
    s.push_str("Header\n  CHECK KEYWORDS Warn\n  Mesh DB \".\" \"mesh\"\nEnd\n\n");
    s.push_str("Simulation\n  Coordinate System = Cartesian\n");
    match options.time {
        ElmerTimeMode::SteadyState => {
            s.push_str(
                "  Simulation Type = Steady state\n  Steady State Max Iterations = 30\n  Output Intervals = 1\n",
            );
        }
        ElmerTimeMode::Transient {
            timestep_size,
            timestep_intervals,
            output_interval,
            bdf_order,
        } => {
            let ss_max = if resolved == ResolvedElmerPhysics::JouleHeating { 30 } else { 1 };
            s.push_str(&format!(
                "  Simulation Type = Transient\n  Timestepping Method = BDF\n  BDF Order = {bdf_order}\n  Timestep Sizes(1) = {}\n  Timestep Intervals(1) = {timestep_intervals}\n  Output Intervals(1) = {output_interval}\n  Steady State Max Iterations = {ss_max}\n",
                fmt_sif(timestep_size)
            ));
        }
    }
    s.push_str("End\n\n");
    if resolved.uses_electro() {
        s.push_str(&format!(
            "Constants\n  Permittivity of Vacuum = Real {}\nEnd\n\n",
            fmt_sif(EPS0_ELMER)
        ));
    }
}

fn domain_material_id(project: &Project, mesh: &MeshData, domain_idx: usize) -> usize {
    mesh.domains
        .get(domain_idx)
        .map(|x| x.material.min(project.materials.len().saturating_sub(1)))
        .unwrap_or(0)
}

fn emit_sif_materials(
    s: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    resolved: ResolvedElmerPhysics,
) -> Result<(Vec<usize>, HashMap<usize, f64>), String> {
    let n_domains = mesh.domains.len().max(1);
    let mut mat_ids: Vec<usize> = Vec::new();
    let mut mat_rho: HashMap<usize, f64> = HashMap::new();
    for d in 0..n_domains {
        let mid = domain_material_id(project, mesh, d);
        if !mat_ids.contains(&mid) {
            mat_ids.push(mid);
        }
    }
    for (i, &mid) in mat_ids.iter().enumerate() {
        let mat = project
            .materials
            .get(mid)
            .ok_or_else(|| format!("缺少材料定义（索引 {mid}）"))?;
        let name = mat.name.as_str();
        s.push_str(&format!("Material {}\n  Name = \"{name}\"\n", i + 1));
        if resolved.uses_heat() {
            let k = eval_material_prop(name, "导热系数 k", &mat.k, params)?;
            let rho = eval_material_prop(name, "密度 ρ", &mat.rho, params)?;
            let cp = eval_material_prop(name, "比热容 Cp", &mat.cp, params)?;
            mat_rho.insert(mid, rho);
            s.push_str(&format!(
                "  Heat Conductivity = Real {}\n  Density = Real {}\n  Specific Heat = Real {}\n",
                fmt_sif(k),
                fmt_sif(rho),
                fmt_sif(cp)
            ));
        }
        if resolved == ResolvedElmerPhysics::Electrostatics {
            let eps_r = eval_material_prop(name, "相对介电常数 εr", &mat.eps_r, params)?;
            s.push_str(&format!("  Relative Permittivity = Real {}\n", fmt_sif(eps_r)));
        }
        if resolved.uses_current() {
            let sigma = eval_material_prop(name, "电导率 σ", &mat.sigma, params)?;
            s.push_str(&format!("  Electric Conductivity = Real {}\n", fmt_sif(sigma)));
        }
        if resolved.uses_fluid() {
            let mu = eval_material_prop(name, "动力粘度 μ", &mat.mu, params)?;
            s.push_str(&format!("  Viscosity = Real {}\n", fmt_sif(mu)));
            if !resolved.uses_heat() {
                let rho = eval_material_prop(name, "密度 ρ", &mat.rho, params)?;
                mat_rho.insert(mid, rho);
                s.push_str(&format!("  Density = Real {}\n", fmt_sif(rho)));
            }
        }
        if resolved.uses_solid() {
            let e_val = eval_material_prop(name, "杨氏模量 E", &mat.youngs_modulus, params)?;
            let nu_ast = crate::expr::parse(&mat.poisson_ratio)
                .map_err(|e| format!("材料 '{name}' 泊松比 ν '{}': {e}", mat.poisson_ratio))?;
            if uses_spatial_coords(&nu_ast) {
                return Err(format!("材料 '{name}' 的泊松比 ν 不支持空间坐标表达式"));
            }
            let nu_val = crate::expr::eval_ast(&nu_ast, &mut |k| params.get(k).copied())
                .map_err(|e| format!("材料 '{name}' 泊松比 ν '{}': {e}", mat.poisson_ratio))?;
            if !(nu_val > -0.99 && nu_val < 0.4999 && nu_val.is_finite()) {
                return Err(format!(
                    "材料 '{name}' 泊松比 ν 必须在 (-0.99, 0.4999) 范围内（当前 {nu_val:.4}）"
                ));
            }
            s.push_str(&format!(
                "  Youngs modulus = Real {}\n  Poisson ratio = Real {}\n",
                fmt_sif(e_val),
                fmt_sif(nu_val),
            ));
            if !resolved.uses_heat() {
                let rho = eval_material_prop(name, "密度 ρ", &mat.rho, params)?;
                mat_rho.insert(mid, rho);
                s.push_str(&format!("  Density = Real {}\n", fmt_sif(rho)));
            } else {
                s.push_str(&format_scalar_sif_clause(
                    "Heat Expansion Coefficient",
                    &mat.thermal_expansion,
                    params,
                    None,
                    &format!("材料「{name}」的热膨胀系数 α"),
                )?);
                s.push_str(&format_scalar_sif_clause(
                    "Reference Temperature",
                    &project.physics.solid.ref_temperature,
                    params,
                    None,
                    "无应力参考温度 T_ref",
                )?);
            }
            if project.study.kind == crate::model::StudyKind::FrequencyDomain {
                let alpha_d = crate::expr::eval(&project.study.damping_alpha, params)
                    .map_err(|e| format!("Rayleigh 阻尼 α '{}': {e}", project.study.damping_alpha))?;
                let beta_d = crate::expr::eval(&project.study.damping_beta, params)
                    .map_err(|e| format!("Rayleigh 阻尼 β '{}': {e}", project.study.damping_beta))?;
                if !alpha_d.is_finite() || alpha_d < 0.0 {
                    return Err(format!("Rayleigh 阻尼 α 必须为非负有限数值（当前 {alpha_d}）"));
                }
                if !beta_d.is_finite() || beta_d < 0.0 {
                    return Err(format!("Rayleigh 阻尼 β 必须为非负有限数值（当前 {beta_d}）"));
                }
                if alpha_d > 0.0 || beta_d > 0.0 {
                    s.push_str(&format!(
                        "  Rayleigh Damping = Logical True\n  Rayleigh Damping Alpha = Real {}\n  Rayleigh Damping Beta = Real {}\n",
                        fmt_sif(alpha_d),
                        fmt_sif(beta_d)
                    ));
                }
            }
        }
        s.push_str("End\n\n");
    }
    Ok((mat_ids, mat_rho))
}

fn collect_current_source_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    n_domains: usize,
    resolved: ResolvedElmerPhysics,
) -> Result<Vec<Option<String>>, String> {
    let mut clauses: Vec<Option<String>> = vec![None; n_domains];
    if !resolved.uses_current() {
        return Ok(clauses);
    }
    for (idx, slot) in clauses.iter_mut().enumerate() {
        if let Some(cond) = project.physics.current.domain_sources.iter().find(|c| c.domain == idx) {
            let clause = format_scalar_sif_clause(
                "Current Source",
                &cond.expression,
                params,
                None,
                &format!("域 {} 体电流源", idx + 1),
            )?;
            if clause != "  Current Source = Real 0.0\n" {
                *slot = Some(clause);
            }
        }
    }
    Ok(clauses)
}

#[allow(clippy::too_many_arguments)]
fn emit_sif_body_forces(
    s: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    resolved: ResolvedElmerPhysics,
    mat_rho: &HashMap<usize, f64>,
    current_source_clauses: &[Option<String>],
) -> Result<(), String> {
    let n_domains = mesh.domains.len().max(1);
    for d in 1..=n_domains {
        let mut bf = String::new();
        let rho = mat_rho.get(&domain_material_id(project, mesh, d - 1)).copied().unwrap_or(1.0);
        if resolved == ResolvedElmerPhysics::Electrostatics {
            match project.physics.electro.domain_sources.iter().find(|c| c.domain == d - 1) {
                Some(cond) => bf.push_str(&format_scalar_sif_clause(
                    "Charge Density",
                    &cond.expression,
                    params,
                    None,
                    &format!("域 {d} 体电荷密度"),
                )?),
                None => bf.push_str("  Charge Density = Real 0.0\n"),
            }
        }
        if resolved.uses_current() {
            if resolved.uses_heat() {
                bf.push_str("  Joule Heat = Logical True\n");
            }
            if let Some(clause) = current_source_clauses.get(d - 1).and_then(|c| c.as_ref()) {
                bf.push_str(clause);
            } else if resolved == ResolvedElmerPhysics::ElectricCurrents {
                bf.push_str("  Current Source = Real 0.0\n");
            }
        }
        if resolved.uses_heat() {
            match project.physics.heat.domain_sources.iter().find(|c| c.domain == d - 1) {
                Some(cond) => {
                    let clause = format_scalar_sif_clause(
                        "Heat Source",
                        &cond.expression,
                        params,
                        Some(rho),
                        &format!("域 {d} 热源"),
                    )?;
                    if !resolved.uses_current() || clause != "  Heat Source = Real 0.0\n" {
                        bf.push_str(&clause);
                    }
                }
                None if !resolved.uses_current() => bf.push_str("  Heat Source = Real 0.0\n"),
                None => {}
            }
        }
        if resolved.uses_fluid() {
            let raw = project.domain_condition_expr(PhysicsKind::LaminarFlow, d - 1);
            let parts = crate::fem::split_vec3_expr(raw, &format!("域 {d} 流体体积力"))?;
            for (axis, part) in parts.iter().enumerate() {
                let kw = format!("Flow BodyForce {}", axis + 1);
                let clause = format_scalar_sif_clause(
                    &kw,
                    part,
                    params,
                    Some(rho),
                    &format!("域 {d} 流体体积力分量 {}", axis + 1),
                )?;
                if clause != format!("  {kw} = Real 0.0\n") {
                    bf.push_str(&clause);
                }
            }
        }
        if resolved.uses_solid() {
            let raw = project.domain_condition_expr(PhysicsKind::SolidMechanics, d - 1);
            let parts = crate::fem::split_vec3_expr(raw, &format!("域 {d} 体积力"))?;
            for (axis, part) in parts.iter().enumerate() {
                let kw = format!("Stress Bodyforce {}", axis + 1);
                let clause = format_scalar_sif_clause(
                    &kw,
                    part,
                    params,
                    None,
                    &format!("域 {d} 体积力分量 {}", axis + 1),
                )?;
                if clause != format!("  {kw} = Real 0.0\n") {
                    bf.push_str(&clause);
                }
            }
        }
        s.push_str(&format!("Body Force {d}\n{bf}End\n\n"));
    }
    Ok(())
}

fn emit_sif_solvers(
    s: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    resolved: ResolvedElmerPhysics,
    time: ElmerTimeMode,
    has_mortar: bool,
) -> Result<(), String> {
    let result_solver_id = match resolved {
        ResolvedElmerPhysics::JouleHeating
        | ResolvedElmerPhysics::ThermalStress
        | ResolvedElmerPhysics::ConjugateHeatTransfer => 3,
        ResolvedElmerPhysics::ElectroThermalStress => 4,
        _ => 2,
    };
    s.push_str(&format!(
        "Solver {result_solver_id}\n  Exec Solver = After Saving\n  Equation = ResultOutput\n  Procedure = \"ResultOutputSolve\" \"ResultOutputSolver\"\n  Output File Name = case\n  Output Format = Vtu\n  Ascii Output = Logical True\n  Binary Output = Logical False\n  Single Precision = Logical False\nEnd\n\n"
    ));
    let es_extra = "  Calculate Electric Field = Logical True\n  Calculate Electric Flux = Logical True\n  Calculate Electric Energy = Logical True\n";
    let ec_extra = "  Calculate Volume Current = Logical True\n  Calculate Joule Heating = Logical True\n";
    let mut stress_extra = "  Calculate Stresses = Logical True\n".to_owned();
    let is_eigen = project.study.kind == crate::model::StudyKind::Eigenfrequency;
    if is_eigen && resolved.uses_solid() {
        let n_modes = project.study.eigen_modes.clamp(1, 20);
        stress_extra.push_str(&format!(
            "  Eigen Analysis = Logical True\n  Eigen System Values = Integer {n_modes}\n  Eigen System Select = Smallest Magnitude\n"
        ));
        let raw_shift = project.study.eigen_shift_hz.trim();
        let shift_expr = if raw_shift.is_empty() { "0.0" } else { raw_shift };
        let shift_ast = crate::expr::parse(shift_expr)
            .map_err(|e| format!("特征频率移位基准 f0 表达式解析失败: {e}"))?;
        if uses_spatial_coords(&shift_ast) {
            return Err("特征频率移位基准 f0 不支持空间坐标表达式".to_owned());
        }
        let shift_hz = crate::expr::eval(shift_expr, params)
            .map_err(|e| format!("特征频率移位基准 f0 表达式求值失败: {e}"))?;
        if !shift_hz.is_finite() || shift_hz < 0.0 {
            return Err(format!(
                "特征频率移位基准 f0 必须为非负有限数值（当前为 {shift_hz}）"
            ));
        }
        if shift_hz > 0.0 {
            let sigma = (2.0 * std::f64::consts::PI * shift_hz).powi(2);
            stress_extra.push_str(&format!("  Eigen System Shift = Real {}\n", fmt_sif(sigma)));
        }
    } else if project.study.kind == crate::model::StudyKind::FrequencyDomain && resolved.uses_solid() {
        if project.study.freq_steps > 1 {
            return Err(format!(
                "Elmer 外部导出当前仅支持单频点谐响应（当前设置了 {} 个频点）；请将频点数设为 1 或改用内置频域求解器执行扫频。",
                project.study.freq_steps
            ));
        }
        let f_hz = crate::expr::eval(&project.study.freq_start_hz, params)
            .map_err(|e| format!("频域起始频率 '{}': {e}", project.study.freq_start_hz))?;
        if !(f_hz > 0.0 && f_hz.is_finite()) {
            return Err(format!("频域起始频率必须为正有限数值（当前 {f_hz}）"));
        }
        stress_extra.push_str(&format!(
            "  Harmonic Analysis = Logical True\n  Frequency = Real {}\n",
            fmt_sif(f_hz)
        ));
    } else if matches!(time, ElmerTimeMode::Transient { .. }) && resolved.uses_solid() {
        stress_extra.push_str("  Quasi Stationary = Logical True\n");
    }
    let flow_extra = "  Stabilize = Logical True\n  Nonlinear System Max Iterations = Integer 25\n  Nonlinear System Convergence Tolerance = Real 1.0e-5\n";
    let se = stress_extra.as_str();
    let specs: Vec<(u32, &str, &str, &str, &str, u8, &str)> = match resolved {
        ResolvedElmerPhysics::HeatTransfer => vec![(1, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, "")],
        ResolvedElmerPhysics::Electrostatics => vec![(1, "Electrostatics", "StatElecSolve", "StatElecSolver", "Potential", 1, es_extra)],
        ResolvedElmerPhysics::ElectricCurrents => vec![(1, "Static Current", "StatCurrentSolve", "StatCurrentSolver", "Potential", 1, ec_extra)],
        ResolvedElmerPhysics::JouleHeating => vec![
            (1, "Static Current", "StatCurrentSolve", "StatCurrentSolver", "Potential", 1, ec_extra),
            (2, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, ""),
        ],
        ResolvedElmerPhysics::SolidMechanics => vec![(1, "Linear elasticity", "StressSolve", "StressSolver", "-dofs 3 Displacement", 3, se)],
        ResolvedElmerPhysics::ThermalStress => vec![
            (1, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, ""),
            (2, "Linear elasticity", "StressSolve", "StressSolver", "-dofs 3 Displacement", 3, se),
        ],
        ResolvedElmerPhysics::ElectroThermalStress => vec![
            (1, "Static Current", "StatCurrentSolve", "StatCurrentSolver", "Potential", 1, ec_extra),
            (2, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, ""),
            (3, "Linear elasticity", "StressSolve", "StressSolver", "-dofs 3 Displacement", 3, se),
        ],
        ResolvedElmerPhysics::LaminarFlow => vec![
            (1, "Navier-Stokes", "FlowSolve", "FlowSolver", "Flow Solution[Velocity:3 Pressure:1]", 4, flow_extra),
        ],
        ResolvedElmerPhysics::ConjugateHeatTransfer => vec![
            (1, "Navier-Stokes", "FlowSolve", "FlowSolver", "Flow Solution[Velocity:3 Pressure:1]", 4, flow_extra),
            (2, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, ""),
        ],
    };
    for (id, eq, module, proc_name, var, dofs, extra) in specs {
        emit_linear_solver_block(s, id, eq, module, proc_name, var, dofs, extra, has_mortar);
    }
    Ok(())
}

fn boundary_axis_aligned_normal(
    mesh: &MeshData,
    face_normals: &[Option<glam::DVec3>],
    boundary_id: u32,
) -> Option<usize> {
    let mut axis_found: Option<usize> = None;
    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        if face.boundary_id != boundary_id {
            continue;
        }
        let nrm = face_normals.get(fi).copied().flatten()?;
        let abs_n = [nrm.x.abs(), nrm.y.abs(), nrm.z.abs()];
        let (ax, _) = abs_n.iter().enumerate().find(|(_, &v)| v > 1.0 - 1e-5)?;
        match axis_found {
            None => axis_found = Some(ax),
            Some(prev) if prev == ax => {}
            Some(_) => return None,
        }
    }
    axis_found
}

fn format_solid_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    face_normals: &[Option<glam::DVec3>],
    boundary_id: u32,
) -> Result<(String, bool), String> {
    let mut disp_clauses: [Option<String>; 3] = [None, None, None];
    let mut load_exprs: [Vec<&str>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut oblique_roller = false;
    let mut has_constraint = false;

    for bc in &project.physics.solid.boundaries {
        if bc.boundary != boundary_id {
            continue;
        }
        match bc.kind {
            SolidBcKind::FixedConstraint => {
                has_constraint = true;
                for (axis, slot) in disp_clauses.iter_mut().enumerate() {
                    let c = format!("  Displacement {} = Real 0.0\n", axis + 1);
                    if let Some(prev) = slot.as_ref() {
                        if prev != &c {
                            return Err(format!("边界 {boundary_id} 位移分量 {} 存在冲突约束", axis + 1));
                        }
                    } else {
                        *slot = Some(c);
                    }
                }
            }
            SolidBcKind::PrescribedDisplacement => {
                for axis in 0..3 {
                    if !bc.mask[axis] {
                        continue;
                    }
                    has_constraint = true;
                    let kw = format!("Displacement {}", axis + 1);
                    let c = format_scalar_sif_clause(
                        &kw,
                        &bc.values[axis],
                        params,
                        None,
                        &format!("边界 {boundary_id} 位移分量 {}", axis + 1),
                    )?;
                    if let Some(prev) = disp_clauses[axis].as_ref() {
                        if prev != &c {
                            return Err(format!("边界 {boundary_id} 位移分量 {} 存在冲突约束", axis + 1));
                        }
                    } else {
                        disp_clauses[axis] = Some(c);
                    }
                }
            }
            SolidBcKind::BoundaryLoad => {
                for axis in 0..3 {
                    load_exprs[axis].push(bc.values[axis].as_str());
                }
            }
            SolidBcKind::Roller => {
                has_constraint = true;
                if let Some(axis) = boundary_axis_aligned_normal(mesh, face_normals, boundary_id) {
                    let c = format!("  Displacement {} = Real 0.0\n", axis + 1);
                    if let Some(prev) = disp_clauses[axis].as_ref() {
                        if prev != &c {
                            return Err(format!("边界 {boundary_id} 辊支承与位移分量 {} 约束冲突", axis + 1));
                        }
                    } else {
                        disp_clauses[axis] = Some(c);
                    }
                } else {
                    oblique_roller = true;
                }
            }
        }
    }

    let has_cartesian_disp = disp_clauses.iter().any(|c| c.is_some());
    let mut clauses = String::new();
    if oblique_roller {
        if has_cartesian_disp {
            return Err(format!(
                "边界 {boundary_id} 同时包含非轴对齐辊支承与笛卡尔指定位移/固定约束，Elmer 无法在同一边界混用两种位移基底"
            ));
        }
        clauses.push_str("  Normal-Tangential Displacement = Logical True\n  Displacement 1 = Real 0.0\n");
    } else {
        for c in disp_clauses.into_iter().flatten() {
            clauses.push_str(&c);
        }
    }
    for (axis, exprs) in load_exprs.iter().enumerate() {
        if exprs.is_empty() {
            continue;
        }
        let kw = format!("Force {}", axis + 1);
        let clause = format_summed_scalar_sif_clause(
            &kw,
            exprs,
            params,
            &format!("边界 {boundary_id} 载荷分量 {}", axis + 1),
        )?;
        if clause != format!("  {kw} = Real 0.0\n") {
            clauses.push_str(&clause);
        }
    }
    Ok((clauses, has_constraint))
}

fn format_fluid_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    face_normals: &[Option<glam::DVec3>],
    boundary_id: u32,
) -> Result<String, String> {
    let mut clauses = String::new();
    for bc in &project.physics.fluid.boundaries {
        if bc.boundary != boundary_id {
            continue;
        }
        match bc.kind {
            FluidBcKind::Wall => {
                clauses.push_str("  Noslip wall BC = Logical True\n");
            }
            FluidBcKind::Inlet => {
                for axis in 0..3 {
                    let kw = format!("Velocity {}", axis + 1);
                    clauses.push_str(&format_scalar_sif_clause(
                        &kw,
                        &bc.velocity[axis],
                        params,
                        None,
                        &format!("边界 {boundary_id} 入口速度分量 {}", axis + 1),
                    )?);
                }
            }
            FluidBcKind::Outlet => {
                clauses.push_str(&format_scalar_sif_clause(
                    "Pressure",
                    &bc.pressure,
                    params,
                    None,
                    &format!("边界 {boundary_id} 出口压力"),
                )?);
            }
            FluidBcKind::Symmetry => {
                if let Some(axis) = boundary_axis_aligned_normal(mesh, face_normals, boundary_id) {
                    clauses.push_str(&format!("  Velocity {} = Real 0.0\n", axis + 1));
                } else {
                    clauses.push_str("  Normal-Tangential Velocity = Logical True\n  Velocity 1 = Real 0.0\n");
                }
            }
        }
    }
    if clauses.is_empty() {
        clauses.push_str("  Noslip wall BC = Logical True\n");
    }
    Ok(clauses)
}

#[allow(clippy::too_many_arguments)]
fn emit_sif_boundaries_and_mortar(
    s: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    mortar_plan: &ElmerMortarPlan,
    options: &ElmerExportOptions,
    resolved: ResolvedElmerPhysics,
) -> Result<(), String> {
    let remaining_bnds: std::collections::HashSet<u32> =
        mortar_plan.face_boundary_ids.iter().copied().collect();
    let mut has_electro_dirichlet = false;
    let mut bc_no = 1u32;
    let face_normals = if resolved.uses_solid() || resolved.uses_fluid() {
        boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces)
    } else {
        Vec::new()
    };
    let mut seen: Vec<u32> = Vec::new();
    for b in &mesh.boundaries {
        if seen.contains(&b.id) || !remaining_bnds.contains(&b.id) {
            continue;
        }
        seen.push(b.id);
        let mut clauses = String::new();
        if resolved == ResolvedElmerPhysics::Electrostatics {
            let (e_clauses, is_dirichlet) = format_electro_bc_clauses(project, params, b.id)?;
            has_electro_dirichlet |= is_dirichlet;
            clauses.push_str(&e_clauses);
        } else if resolved.uses_current() {
            let (c_clauses, is_dirichlet) = format_current_bc_clauses(project, params, b.id)?;
            has_electro_dirichlet |= is_dirichlet;
            clauses.push_str(&c_clauses);
        }
        if resolved.uses_heat() {
            clauses.push_str(&format_heat_bc_clauses(project, params, mesh, b.id)?);
        }
        if resolved.uses_solid() {
            let (s_clauses, _) = format_solid_bc_clauses(project, params, mesh, &face_normals, b.id)?;
            clauses.push_str(&s_clauses);
        }
        if resolved.uses_fluid() {
            clauses.push_str(&format_fluid_bc_clauses(project, params, mesh, &face_normals, b.id)?);
        }
        s.push_str(&format!(
            "Boundary Condition {bc_no}\n  Name = \"{}\"\n  Target Boundaries(1) = {}\n{clauses}End\n\n",
            b.name, b.id
        ));
        bc_no += 1;
    }
    if resolved.uses_electro() && !has_electro_dirichlet {
        return Err(
            "静电场/静电流场/焦耳热模式至少需要在一个有效边界上设置接地或固定电势条件，否则电势无唯一解"
                .to_owned(),
        );
    }
    validate_elmer_export_constraints(project, params, mesh, resolved, mortar_plan, &remaining_bnds, options.time)?;
    for &(pair_id, src_bid, dst_bid) in &mortar_plan.pairs {
        let dest_bc_no = bc_no;
        s.push_str(&format!(
            "Boundary Condition {dest_bc_no}\n  Name = \"ap{pair_id} destination\"\n  Target Boundaries(1) = {dst_bid}\nEnd\n\n"
        ));
        bc_no += 1;
        let src_bc_no = bc_no;
        s.push_str(&format!(
            "Boundary Condition {src_bc_no}\n  Name = \"ap{pair_id} source\"\n  Target Boundaries(1) = {src_bid}\n  Mortar BC = Integer {dest_bc_no}\nEnd\n\n"
        ));
        bc_no += 1;
    }
    Ok(())
}

fn build_sif_with_plan(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    mortar_plan: &ElmerMortarPlan,
    options: &ElmerExportOptions,
    resolved: ResolvedElmerPhysics,
) -> Result<String, String> {
    if project.mesh.element_order == crate::model::ElementOrder::QuadraticP2 && resolved.uses_solid() {
        return Err("Elmer 外部导出当前仅支持一阶 P1 四面体（504 单元）；请先将网格单元阶次切换为「一阶 P1」或改用内置求解器计算二阶 P2。".to_owned());
    }
    let (init_temp_clause, init_pot_clause) =
        build_sif_initial_clauses(project, params, options, resolved)?;

    let mut s = String::new();
    emit_sif_simulation_and_constants(&mut s, options, resolved);
    let (mat_ids, mat_rho) = emit_sif_materials(&mut s, project, params, mesh, resolved)?;

    let n_domains = mesh.domains.len().max(1);
    let fd = &project.physics.fluid.fluid_domains;
    let domain_is_fluid = |dom_idx: usize| fd.is_empty() || fd.contains(&dom_idx);
    let has_mixed_fluid_solid = resolved.uses_fluid()
        && !fd.is_empty()
        && (0..n_domains).any(|d| !domain_is_fluid(d));
    if resolved == ResolvedElmerPhysics::LaminarFlow && has_mixed_fluid_solid {
        return Err("Elmer 外部层流导出不支持包含非流体域（请清空流体域过滤、改用共轭传热模式或使用内置求解器）。".to_owned());
    }
    let current_source_clauses = collect_current_source_clauses(project, params, n_domains, resolved)?;
    let has_body_force = resolved != ResolvedElmerPhysics::ElectricCurrents
        || current_source_clauses.iter().any(|c| c.is_some());
    for d in 1..=n_domains {
        let name = mesh.domains.get(d - 1).map(|x| x.name.as_str()).unwrap_or("body");
        let bf_line = if has_body_force { format!("  Body Force = {d}\n") } else { String::new() };
        let mid = domain_material_id(project, mesh, d - 1);
        let mat_no = mat_ids.iter().position(|m| *m == mid).unwrap_or(0) + 1;
        let eq_no = if resolved == ResolvedElmerPhysics::ConjugateHeatTransfer && has_mixed_fluid_solid && !domain_is_fluid(d - 1) {
            2
        } else {
            1
        };
        s.push_str(&format!(
            "Body {d}\n  Name = \"{name}\"\n  Target Bodies(1) = {d}\n  Equation = {eq_no}\n{bf_line}  Initial Condition = {d}\n  Material = {mat_no}\nEnd\n\n"
        ));
    }

    let eq_block = match resolved {
        ResolvedElmerPhysics::HeatTransfer => "Equation 1\n  Name = \"Heat Equation\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::Electrostatics => "Equation 1\n  Name = \"Electrostatics\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::ElectricCurrents => "Equation 1\n  Name = \"Static Current\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::JouleHeating => "Equation 1\n  Name = \"Joule Heating\"\n  Active Solvers(2) = 1 2\nEnd\n\n",
        ResolvedElmerPhysics::SolidMechanics => "Equation 1\n  Name = \"Linear Elasticity\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::ThermalStress => "Equation 1\n  Name = \"Thermal Stress\"\n  Active Solvers(2) = 1 2\nEnd\n\n",
        ResolvedElmerPhysics::ElectroThermalStress => "Equation 1\n  Name = \"Electro-Thermal Stress\"\n  Active Solvers(3) = 1 2 3\nEnd\n\n",
        ResolvedElmerPhysics::LaminarFlow => "Equation 1\n  Name = \"Navier-Stokes\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::ConjugateHeatTransfer if has_mixed_fluid_solid => {
            "Equation 1\n  Name = \"Conjugate Heat Transfer (Fluid)\"\n  Active Solvers(2) = 1 2\n  Convection = Computed\nEnd\n\nEquation 2\n  Name = \"Solid Heat Conduction\"\n  Active Solvers(1) = 2\nEnd\n\n"
        }
        ResolvedElmerPhysics::ConjugateHeatTransfer => "Equation 1\n  Name = \"Conjugate Heat Transfer\"\n  Active Solvers(2) = 1 2\n  Convection = Computed\nEnd\n\n",
    };
    s.push_str(eq_block);

    if has_body_force {
        emit_sif_body_forces(&mut s, project, params, mesh, resolved, &mat_rho, &current_source_clauses)?;
    }

    for d in 1..=n_domains {
        s.push_str(&format!("Initial Condition {d}\n"));
        if resolved.uses_electro() {
            s.push_str(&init_pot_clause);
        }
        if resolved.uses_heat() {
            s.push_str(&init_temp_clause);
        }
        s.push_str("End\n\n");
    }

    emit_sif_solvers(&mut s, project, params, resolved, options.time, !mortar_plan.pairs.is_empty())?;
    emit_sif_boundaries_and_mortar(&mut s, project, params, mesh, mortar_plan, options, resolved)?;
    Ok(s)
}

/// Parse one line of ElmerSolver's stdout.
///
/// Linear-iteration lines look like `    10   1.23456E-04`: two tokens, an
/// iteration count and the relative residual. Steady-state iterations start
/// with `MAIN: Steady state iteration: N`.
#[derive(Clone, Debug, PartialEq)]
pub enum ElmerLine {
    /// (iteration, relative residual)
    Residual(usize, f64),
    /// Steady-state iteration index.
    Iteration(usize),
    /// Transient time-step banner (`MAIN: Time: ...`).
    TimeStep(String),
    /// Anything else, already trimmed.
    Other(String),
}

pub fn parse_elmer_line(line: &str) -> Option<ElmerLine> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    if let Some(rest) = line.strip_prefix("MAIN:") {
        let rest = rest.trim();
        if let Some(n) = rest.strip_prefix("Steady state iteration:") {
            let n: usize = n.trim().parse().ok()?;
            return Some(ElmerLine::Iteration(n));
        }
        if let Some(t) = rest.strip_prefix("Time:") {
            let t = t.trim();
            if !t.is_empty() {
                return Some(ElmerLine::TimeStep(t.to_owned()));
            }
        }
    }
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() == 2 {
        if let (Ok(iter), Ok(rel)) = (tokens[0].parse::<usize>(), tokens[1].parse::<f64>()) {
            if rel.is_finite() {
                return Some(ElmerLine::Residual(iter, rel));
            }
        }
    }
    Some(ElmerLine::Other(line.to_owned()))
}

/// Pick the newest result file in a case directory. Elmer's VtuOutputSolver
/// names its files `<stem>NNNN.vtu` (`case0002.vtu`), so both that form and the
/// `_tNNNN` spelling are accepted; the highest index wins.
pub fn find_latest_vtu(dir: &Path, stem: &str) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    let entries = std::fs::read_dir(dir).ok()?;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(stem) else {
            continue;
        };
        let rest = rest.strip_prefix("_t").unwrap_or(rest);
        let Some(idx) = rest.strip_suffix(".vtu") else {
            continue;
        };
        if let Ok(n) = idx.parse::<u64>() {
            let p = e.path();
            if best.as_ref().map(|(b, _)| n > *b).unwrap_or(true) {
                best = Some((n, p));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Remove stale `*.vtu` files from a directory before launching a fresh run.
fn clear_stale_vtu(dir: &Path, stem: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with(stem) && name.ends_with(".vtu") {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Read a nodal scalar array out of an **ASCII** `.vtu` written by Elmer's
/// ResultOutputSolver (case-insensitive `Name="..."` match). Node order matches
/// `mesh.nodes` because the mesh is exported in the same order.
pub fn read_vtu_scalar(vtu_path: &Path, field_name: &str, expected_nodes: usize) -> Result<Vec<f64>, String> {
    read_vtu_data_array(vtu_path, field_name, expected_nodes)
}

fn read_vtu_data_array(
    vtu_path: &Path,
    field_name: &str,
    expected_len: usize,
) -> Result<Vec<f64>, String> {
    let text = std::fs::read_to_string(vtu_path)
        .map_err(|e| format!("读取 VTU 失败: {e}"))?;
    let needle_lower = format!("name=\"{}\"", field_name.to_ascii_lowercase());
    let text_lower = text.to_ascii_lowercase();
    let pos = text_lower
        .find(&needle_lower)
        .ok_or_else(|| format!("VTU 中未找到字段 {field_name}"))?;
    let body_start = text[pos..]
        .find('>')
        .map(|i| pos + i + 1)
        .ok_or_else(|| "VTU DataArray 标签格式异常".to_owned())?;
    let body_end = text[body_start..]
        .find("</DataArray>")
        .map(|i| body_start + i)
        .ok_or_else(|| "VTU DataArray 缺少闭合标签".to_owned())?;
    let mut values = Vec::with_capacity(expected_len);
    for tok in text[body_start..body_end].split_whitespace() {
        let v: f64 = tok.parse().map_err(|e| format!("解析数值失败({tok}): {e}"))?;
        values.push(v);
    }
    if values.len() != expected_len {
        return Err(format!(
            "VTU 字段 '{field_name}' 数量不匹配: 期望 {expected_len}, 实际 {}",
            values.len()
        ));
    }
    Ok(values)
}

pub fn read_vtu_vector3(
    vtu_path: &Path,
    field_name: &str,
    expected_nodes: usize,
) -> Result<Vec<[f64; 3]>, String> {
    let flat = read_vtu_data_array(vtu_path, field_name, expected_nodes * 3)?;
    let mut out = Vec::with_capacity(expected_nodes);
    for chunk in flat.chunks_exact(3) {
        out.push([chunk[0], chunk[1], chunk[2]]);
    }
    Ok(out)
}

/// Parse ElmerSolver's `scalar_results` summary (`<name> <value>` lines).
/// Returns None when the file is absent or has no usable lines.
pub fn parse_elmer_scalar_results(path: &Path) -> Option<Vec<ElmerScalar>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut out: Vec<ElmerScalar> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let name = it.next()?.to_owned();
        let value = it.next()?.parse::<f64>().ok()?;
        if let Some(last) = out.last_mut() {
            if last.name == name {
                last.value = value;
                continue;
            }
        }
        out.push(ElmerScalar { name, value });
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

#[derive(Default)]
struct ElmerRunStats {
    iterations: usize,
    initial_residual: f64,
    final_rel_residual: f64,
    convergence: Vec<ConvergencePoint>,
}

/// Spawn `ElmerSolver case.sif` in a background worker thread, streaming stdout
/// residuals into `SolverMsg::Progress`, honoring `cancel`, and reading back
/// the resulting ASCII `.vtu` temperature field as `SolverMsg::CaseDone`.
#[allow(clippy::too_many_arguments)]
fn load_elmer_vtu_result(
    vtu: &Path,
    vtu_field: &str,
    expected_nodes: usize,
    resolved: ResolvedElmerPhysics,
    display_physics: PhysicsKind,
) -> Result<FieldResult, String> {
    if resolved.uses_solid() {
        let disp = read_vtu_vector3(vtu, vtu_field, expected_nodes)?;
        let mag: Vec<f64> = disp
            .iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .collect();
        let mut r = FieldResult::from_values(mag, display_physics)?;
        r.displacement = Some(Arc::new(disp));
        if let Ok(vm) = read_vtu_scalar(vtu, "vonmises", expected_nodes) {
            r.von_mises = Some(Arc::new(vm));
        }
        if resolved.uses_heat() {
            if let Ok(t) = read_vtu_scalar(vtu, "temperature", expected_nodes) {
                r.temperature = Some(Arc::new(t));
            }
        }
        if resolved.uses_current() {
            if let Ok(v) = read_vtu_scalar(vtu, "potential", expected_nodes) {
                r.secondary_values = Some(Arc::new(v));
            }
        }
        return Ok(r);
    }
    if resolved.uses_fluid() {
        let vel = read_vtu_vector3(vtu, "velocity", expected_nodes).ok();
        let pres = read_vtu_scalar(vtu, "pressure", expected_nodes).ok();
        let primary = if resolved == ResolvedElmerPhysics::ConjugateHeatTransfer {
            read_vtu_scalar(vtu, "temperature", expected_nodes)?
        } else {
            let v = vel
                .as_ref()
                .ok_or_else(|| "Elmer VTU 结果缺少 velocity 矢量场".to_owned())?;
            v.iter()
                .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                .collect()
        };
        let mut r = FieldResult::from_values(primary, display_physics)?;
        if let Some(v) = vel {
            r.velocity = Some(Arc::new(v));
        }
        if let Some(p_vec) = pres {
            r.pressure = Some(Arc::new(p_vec));
        }
        return Ok(r);
    }
    let values = read_vtu_scalar(vtu, vtu_field, expected_nodes)?;
    FieldResult::from_values(values, display_physics)
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_elmer_solver(
    solver_path: &str,
    case_dir: &Path,
    mesh: Arc<MeshData>,
    features: Vec<ResolvedFeature>,
    physics: PhysicsKind,
    study_kind: crate::model::StudyKind,
    options: ElmerExportOptions,
    tx: Sender<SolverMsg>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    const ELMER_MAX_ITER: u32 = 1000;
    if matches!(
        study_kind,
        crate::model::StudyKind::Eigenfrequency | crate::model::StudyKind::FrequencyDomain
    ) {
        return Err(
            "Elmer 一键运行暂不支持多阶特征频率/多频点谐响应 VTU 自动回读；请使用「导出 Elmer」生成 case.sif，或使用内置求解器直接计算。"
                .to_owned(),
        );
    }
    let resolved = options.resolve_for_study(physics, study_kind)?;
    let vtu_field = resolved.vtu_field_name();
    let display_physics = resolved.display_physics();
    let time_tag = match options.time {
        ElmerTimeMode::SteadyState => "稳态",
        ElmerTimeMode::Transient { .. } => "瞬态",
    };
    let case_label = format!("ElmerSolver ({}·{time_tag})", resolved.short_label());
    let case_dir: PathBuf = case_dir.to_path_buf();
    clear_stale_vtu(&case_dir, "case");
    clear_stale_vtu(&case_dir.join("mesh"), "case");

    let started = Instant::now();
    let args = vec!["case.sif".to_owned()];
    let (child, stdout, stderr) =
        spawn_piped_command(solver_path, &args, Some(&case_dir), "ElmerSolver")?;

    let stats = Arc::new(Mutex::new(ElmerRunStats::default()));
    let tx_out = tx.clone();
    let stats_out = stats.clone();
    let stdout_handle = std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            let Some(parsed) = parse_elmer_line(&line) else {
                continue;
            };
            match parsed {
                ElmerLine::Residual(iter, rel) => {
                    if let Ok(mut guard) = stats_out.lock() {
                        if guard.convergence.is_empty() {
                            guard.initial_residual = rel;
                        }
                        guard.iterations = iter;
                        guard.final_rel_residual = rel;
                        guard.convergence.push(ConvergencePoint {
                            iter,
                            residual: rel,
                            rel_residual: rel,
                        });
                    }
                    let _ = tx_out.send(SolverMsg::Progress {
                        case: 0,
                        case_count: 1,
                        iter,
                        max_iter: ELMER_MAX_ITER,
                        residual: rel,
                        rel_residual: rel,
                        param_value: None,
                    });
                }
                ElmerLine::Iteration(n) => {
                    let _ = tx_out.send(SolverMsg::Log(format!("[Elmer] 稳态迭代 #{n}")));
                }
                ElmerLine::TimeStep(info) => {
                    let _ = tx_out.send(SolverMsg::Log(format!("[Elmer] 时间步 {info}")));
                }
                ElmerLine::Other(text) => {
                    let _ = tx_out.send(SolverMsg::Log(format!("[Elmer] {text}")));
                }
            }
        }
    });

    let stderr_handle = spawn_stderr_forwarder(stderr, tx.clone(), "[Elmer stderr]");

    let worker = std::thread::spawn(move || {
        let status = match wait_child_cancellable(child, &cancel, stdout_handle, stderr_handle) {
            ChildOutcome::Exited(s) => s,
            ChildOutcome::Cancelled => {
                let _ = tx.send(SolverMsg::Cancelled);
                return;
            }
            ChildOutcome::WaitError(e) => {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!("等待 ElmerSolver 进程失败: {e}"),
                });
                return;
            }
        };
        if !status.success() {
            let _ = tx.send(SolverMsg::Failed {
                message: format!(
                    "ElmerSolver 异常退出（退出码 {}）。请检查上方 [Elmer] / [Elmer stderr] 日志。",
                    status.code().map(|c| c.to_string()).unwrap_or_else(|| "未知".to_owned())
                ),
            });
            return;
        }
        let vtu = match find_latest_vtu(&case_dir, "case")
            .or_else(|| find_latest_vtu(&case_dir.join("mesh"), "case"))
        {
            Some(p) => p,
            None => {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!(
                        "ElmerSolver 已退出，但未在 {} 或其 mesh 子目录中找到 case*.vtu 结果文件",
                        case_dir.display()
                    ),
                });
                return;
            }
        };
        let result = match load_elmer_vtu_result(&vtu, vtu_field, mesh.nodes.len(), resolved, display_physics) {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
        };
        let run_stats = stats
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        let _ = tx.send(SolverMsg::Log(format!(
            "[Elmer] 已回读 VTU 结果: {}（min={:.3} {}, max={:.3} {}）",
            vtu.display(),
            result.min,
            result.unit,
            result.max,
            result.unit
        )));
        let sol = CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features),
            result,
            stats: SolveStats {
                iterations: run_stats.iterations,
                final_rel_residual: run_stats.final_rel_residual,
                initial_residual: run_stats.initial_residual,
                time_ms: started.elapsed().as_secs_f64() * 1000.0,
                dof: mesh.nodes.len(),
                nnz: 0,
                dirichlet_nodes: 0,
                converged: true,
                max_iterations: ELMER_MAX_ITER,
                external: true,
            },
            convergence: run_stats.convergence,
            param_value: None,
            physics: display_physics,
            case_label,
        };
        let _ = tx.send(SolverMsg::CaseDone {
            index: 0,
            solution: Arc::new(sol),
        });
        let _ = tx.send(SolverMsg::Finished { cases: 1 });
    });
    drop(worker);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::generate_mesh;
    use crate::model::{MeshPreset, Project};

    fn demo_case() -> (Project, HashMap<String, f64>, MeshData) {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        let params = project.param_map();
        let mesh = generate_mesh(&project, &params).unwrap();
        (project, params, (*mesh).clone())
    }

    #[test]
    fn elmer_case_exports_sif_and_native_mesh() {
        let (project, params, mesh) = demo_case();
        let dir = std::env::temp_dir().join("physiccraft_elmer_export");
        let _ = std::fs::remove_dir_all(&dir);
        let sif = write_elmer_case(&project, &params, &mesh, &dir).unwrap();
        assert!(sif.exists());
        assert!(dir.join("ELMERSOLVER_STARTINFO").exists());
        let deck = std::fs::read_to_string(&sif).unwrap();
        assert!(deck.contains("Procedure = \"HeatSolve\" \"HeatSolver\""));
        assert!(deck.contains("Equation = Heat"));
        assert!(deck.contains("CHECK KEYWORDS Warn"));
        assert!(deck.contains("Initial Condition = 1"));
        assert!(deck.contains("Heat Conductivity = Real "));
        assert!(deck.contains("Heat Source = Variable Coordinate"));
        assert!(deck.contains("Real MATC \""));
        assert!(deck.contains("tx(0)"));
        assert!(deck.contains("tx(1)"));
        assert!(deck.contains("Heat Transfer Coefficient = Real "));
        assert!(deck.contains("External Temperature = Real "));
        assert!(deck.contains("Boundary Condition"));
        assert!(deck.contains("Target Boundaries(1)"));
        assert!(deck.contains("ResultOutputSolver"));
        assert!(deck.contains("Ascii Output = Logical True"));
        assert!(!deck.contains(" REAL\n"));

        let header = std::fs::read_to_string(dir.join("mesh").join("mesh.header")).unwrap();
        let mut lines = header.lines();
        let first = lines.next().unwrap().split_whitespace().collect::<Vec<_>>();
        assert_eq!(first[0], mesh.nodes.len().to_string());
        assert_eq!(first[1], mesh.tets.len().to_string());
        assert_eq!(lines.next().unwrap().trim(), "2");
        let elements = std::fs::read_to_string(dir.join("mesh").join("mesh.elements")).unwrap();
        assert_eq!(elements.lines().count(), mesh.tets.len());
        assert!(elements.lines().all(|l| l.split_whitespace().nth(2) == Some("504")));
        let boundary = std::fs::read_to_string(dir.join("mesh").join("mesh.boundary")).unwrap();
        assert_eq!(boundary.lines().count(), mesh.boundary_faces.len());
        assert!(boundary.lines().all(|l| l.split_whitespace().nth(4) == Some("303")));
        // Every boundary triangle carries at least one parent bulk element.
        assert!(boundary.lines().all(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            f[2] != "0"
        }));
        assert!(std::fs::read_to_string(dir.join("mesh").join("mesh.names")).unwrap().contains('$'));
    }

    #[test]
    fn spatial_expr_translates_to_matc() {
        let mut params = HashMap::new();
        params.insert("Q0".into(), 4.0e7);
        params.insert("Rq".into(), 0.016);
        let ast = crate::expr::parse("Q0*exp(-(x^2+y^2)/(2*Rq^2))").unwrap();
        assert!(uses_spatial_coords(&ast));
        let matc = expr_to_matc(&ast, &params).unwrap();
        assert!(matc.contains("tx(0)"));
        assert!(matc.contains("tx(1)"));
        assert!(matc.contains("exp("));
        assert!(matc.contains("40000000"));
        assert!(matc.contains("0.016"));

        let ln_ast = crate::expr::parse("ln(x + 1)").unwrap();
        assert_eq!(expr_to_matc(&ln_ast, &params).unwrap(), "log((tx(0) + 1))");

        let log_ast = crate::expr::parse("log(x + 1)").unwrap();
        assert_eq!(
            expr_to_matc(&log_ast, &params).unwrap(),
            "(log((tx(0) + 1)) / log(10))"
        );

        let log2_ast = crate::expr::parse("log2(x + 1)").unwrap();
        assert_eq!(
            expr_to_matc(&log2_ast, &params).unwrap(),
            "(log((tx(0) + 1)) / log(2))"
        );

        let step_ast = crate::expr::parse("step(x)").unwrap();
        assert_eq!(
            expr_to_matc(&step_ast, &params).unwrap(),
            "(if (tx(0) >= 0) 1; else 0;)"
        );
    }

    #[test]
    fn unsupported_spatial_source_returns_error() {
        let (mut project, params, mesh) = demo_case();
        project.physics.heat.domain_sources[0].expression = "min(x, 1)".into();
        let dir = std::env::temp_dir().join("physiccraft_elmer_unsupported_src");
        let err = write_elmer_case(&project, &params, &mesh, &dir).unwrap_err();
        assert!(err.contains("MATC"));
    }

    #[test]
    fn elmer_export_electrostatics_generates_statelec_sif() {
        use crate::model::{DomainCondition, ElectroBc, ElectroBcKind};
        let (mut project, params, mesh) = demo_case();
        project.physics.kind = PhysicsKind::Electrostatics;
        project.physics.electro.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "1e-6 * (1 + x)".into(),
        }];
        project.physics.electro.boundaries = vec![
            ElectroBc {
                id: 1,
                boundary: 1,
                kind: ElectroBcKind::Ground,
                value: "0".into(),
                selection: None,
            },
            ElectroBc {
                id: 2,
                boundary: 2,
                kind: ElectroBcKind::Potential,
                value: "12.5 + 2*y".into(),
                selection: None,
            },
            ElectroBc {
                id: 3,
                boundary: 3,
                kind: ElectroBcKind::SurfaceCharge,
                value: "1e-9".into(),
                selection: None,
            },
        ];
        let dir = std::env::temp_dir().join("physiccraft_elmer_export_es");
        let _ = std::fs::remove_dir_all(&dir);
        let sif_path = write_elmer_case(&project, &params, &mesh, &dir).unwrap();
        let deck = std::fs::read_to_string(&sif_path).unwrap();
        assert!(deck.contains("Constants"));
        assert!(deck.contains("Permittivity of Vacuum = Real 8.8541878128e-12"));
        assert!(deck.contains("Relative Permittivity = Real "));
        assert!(deck.contains("Procedure = \"StatElecSolve\" \"StatElecSolver\""));
        assert!(deck.contains("Variable = Potential"));
        assert!(deck.contains("Calculate Electric Field = Logical True"));
        assert!(deck.contains("Charge Density = Variable Coordinate"));
        let ic_start = deck.find("Initial Condition 1").expect("Initial Condition 1 missing");
        let ic_end = deck[ic_start..].find("
End
").expect("IC End missing") + ic_start;
        let ic_block = &deck[ic_start..ic_end];
        assert!(
            ic_block.contains("Potential = Real 0.0") && !ic_block.contains("Variable Coordinate"),
            "body-wide Initial Condition must use Real 0.0 instead of spatial BC expression: {ic_block}"
        );
        assert!(deck.contains("Potential = Variable Coordinate"));
        assert!(deck.contains("Surface Charge Density = Real 1.0000000000e-9"));
        assert!(deck.contains("! Default zero charge"));
    }

    #[test]
    fn elmer_export_electric_currents_generates_statcurrent_sif() {
        use crate::model::{CurrentBc, CurrentBcKind, DomainCondition};
        let (mut project, params, mesh) = demo_case();
        project.physics.kind = PhysicsKind::ElectricCurrents;
        project.physics.current.boundaries = vec![
            CurrentBc {
                id: 1,
                boundary: 1,
                kind: CurrentBcKind::Ground,
                value: "0".into(),
                selection: None,
            },
            CurrentBc {
                id: 2,
                boundary: 2,
                kind: CurrentBcKind::Potential,
                value: "3.3".into(),
                selection: None,
            },
            CurrentBc {
                id: 3,
                boundary: 3,
                kind: CurrentBcKind::NormalCurrentDensity,
                value: "1.5e4".into(),
                selection: None,
            },
        ];
        // Auto mode with PhysicsKind::ElectricCurrents resolves directly to StatCurrentSolve.
        let deck = build_sif(&project, &params, &mesh).unwrap();
        assert!(deck.contains("Procedure = \"StatCurrentSolve\" \"StatCurrentSolver\""));
        assert!(deck.contains("Electric Conductivity = Real "));
        assert!(deck.contains("Calculate Volume Current = Logical True"));
        assert!(deck.contains("Calculate Joule Heating = Logical True"));
        assert!(deck.contains("Potential = Real 3.300000000"));
        assert!(deck.contains("Current Density = Real 15000.000000000"));
        assert!(!deck.contains("Body Force 1"));

        // Non-zero volumetric current source emits Body Force with Current Source.
        project.physics.current.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "2500".into(),
        }];
        let deck_src = build_sif(&project, &params, &mesh).unwrap();
        assert!(deck_src.contains("Body Force 1"));
        assert!(deck_src.contains("Current Source = Real 2500.000000000"));

        // Conflicting Dirichlet + NormalCurrentDensity on same boundary must be rejected.
        project.physics.current.boundaries.push(CurrentBc {
            id: 4,
            boundary: 2,
            kind: CurrentBcKind::NormalCurrentDensity,
            value: "100".into(),
            selection: None,
        });
        assert!(build_sif(&project, &params, &mesh).is_err());

        // Blank configured volumetric current source must fail loudly.
        project.physics.current.boundaries.pop();
        project.physics.current.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "   ".into(),
        }];
        let blank_err = build_sif(&project, &params, &mesh).unwrap_err();
        assert!(blank_err.contains("体电流源"), "unexpected err: {blank_err}");
        project.physics.current.domain_sources.clear();

        // Conflicting Dirichlet values on adjacent boundaries sharing an edge must be rejected.
        project.physics.current.boundaries = vec![
            CurrentBc {
                id: 1,
                boundary: 1,
                kind: CurrentBcKind::Ground,
                value: "0".into(),
                selection: None,
            },
            CurrentBc {
                id: 2,
                boundary: 3,
                kind: CurrentBcKind::Potential,
                value: "5.0".into(),
                selection: None,
            },
        ];
        let conflict_err = build_sif(&project, &params, &mesh).unwrap_err();
        assert!(conflict_err.contains("冲突"), "unexpected err: {conflict_err}");

        // Electrical export with no Ground/Potential Dirichlet BC must be rejected.
        project.physics.current.boundaries.clear();
        assert!(build_sif(&project, &params, &mesh).is_err());

        // Disconnected two-block model with only one block grounded must be rejected.
        let mut p_disc = Project::demo();
        p_disc.physics.kind = PhysicsKind::ElectricCurrents;
        p_disc.mesh.preset = MeshPreset::Coarser;
        p_disc.geometry = vec![
            crate::model::GeometryFeature {
                name: "块1".into(),
                material: 0,
                kind: crate::model::GeometryKind::Box {
                    width: "0.04".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.0".into(), "0.0".into(), "0.0".into()],
            },
            crate::model::GeometryFeature {
                name: "块2".into(),
                material: 0,
                kind: crate::model::GeometryKind::Box {
                    width: "0.04".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.12".into(), "0.0".into(), "0.0".into()],
            },
        ];
        p_disc.physics.current.domain_sources.clear();
        let params_disc = p_disc.param_map();
        let mesh_disc = generate_mesh(&p_disc, &params_disc).unwrap();
        let b1 = mesh_disc
            .boundaries
            .iter()
            .find(|b| b.domain == 0)
            .unwrap()
            .id;
        p_disc.physics.current.boundaries = vec![CurrentBc {
            id: 1,
            boundary: b1,
            kind: CurrentBcKind::Ground,
            value: "0".into(),
            selection: None,
        }];
        let float_err = build_sif(&p_disc, &params_disc, &mesh_disc).unwrap_err();
        assert!(float_err.contains("连通域"), "unexpected err: {float_err}");
    }

    #[test]
    fn elmer_export_joule_heating_couples_solvers_and_merges_bcs() {
        use crate::model::{CurrentBc, CurrentBcKind, HeatBc, HeatBcKind};
        let (mut project, params, mesh) = demo_case();
        // Boundary 1 carries BOTH electrical ground and thermal convection.
        project.physics.current.boundaries = vec![
            CurrentBc {
                id: 1,
                boundary: 1,
                kind: CurrentBcKind::Ground,
                value: "0".into(),
                selection: None,
            },
            CurrentBc {
                id: 2,
                boundary: 2,
                kind: CurrentBcKind::Potential,
                value: "5.0".into(),
                selection: None,
            },
        ];
        project.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::Convection,
            value: "0".into(),
            h: "25".into(),
            t_inf: "293.15".into(),
            selection: None,
        }];
        let opts = ElmerExportOptions {
            mode: ElmerPhysicsMode::JouleHeating,
            time: ElmerTimeMode::SteadyState,
        };
        let deck = build_sif_with_options(&project, &params, &mesh, &opts).unwrap();
        assert!(deck.contains("Active Solvers(2) = 1 2"));
        assert!(deck.contains("Solver 1\n  Equation = Static Current"));
        assert!(deck.contains("Solver 2\n  Equation = Heat"));
        assert!(deck.contains("Solver 3\n  Exec Solver = After Saving"));
        assert!(deck.contains("Joule Heat = Logical True"));
        assert!(deck.contains("Electric Conductivity = Real "));
        assert!(deck.contains("Heat Conductivity = Real "));
        assert!(deck.contains("Potential = Real 5.000000000\n  Temperature = Real 293.150000000"));

        // Verify boundary 1 merged both Potential = Real 0.0 and Heat Transfer Coefficient in one BC block.
        let bc_pos = deck.find("Target Boundaries(1) = 1\n").expect("boundary 1 BC");
        let bc_end = deck[bc_pos..].find("End\n").unwrap() + bc_pos;
        let bc_block = &deck[bc_pos..bc_end];
        assert!(bc_block.contains("Potential = Real 0.0"));
        assert!(bc_block.contains("Heat Transfer Coefficient = Real 25.000000000"));
        assert!(bc_block.contains("External Temperature = Real 293.150000000"));
    }

    #[test]
    fn elmer_export_transient_bdf_and_validation() {
        let (mut project, params, mesh) = demo_case();
        let transient_heat = ElmerExportOptions {
            mode: ElmerPhysicsMode::HeatTransfer,
            time: ElmerTimeMode::Transient {
                timestep_size: 0.25,
                timestep_intervals: 40,
                output_interval: 2,
                bdf_order: 2,
            },
        };
        let deck = build_sif_with_options(&project, &params, &mesh, &transient_heat).unwrap();
        assert!(deck.contains("Simulation Type = Transient"));
        assert!(deck.contains("Timestepping Method = BDF"));
        assert!(deck.contains("BDF Order = 2"));
        assert!(deck.contains("Timestep Sizes(1) = 0.250000000"));
        assert!(deck.contains("Timestep Intervals(1) = 40"));
        assert!(deck.contains("Output Intervals(1) = 2"));
        assert!(deck.contains("Steady State Max Iterations = 1"));

        // Transient on pure Electrostatics must be rejected.
        let transient_es = ElmerExportOptions {
            mode: ElmerPhysicsMode::Electrostatics,
            time: transient_heat.time,
        };
        assert!(build_sif_with_options(&project, &params, &mesh, &transient_es).is_err());

        // Non-positive dt must be rejected.
        let bad_dt = ElmerExportOptions {
            mode: ElmerPhysicsMode::HeatTransfer,
            time: ElmerTimeMode::Transient {
                timestep_size: 0.0,
                timestep_intervals: 10,
                output_interval: 1,
                bdf_order: 2,
            },
        };
        assert!(build_sif_with_options(&project, &params, &mesh, &bad_dt).is_err());

        // Non-positive sigma in JouleHeating must be rejected.
        let mid = mesh.domains[0].material; project.materials[mid].sigma = "0".into();
        let jh = ElmerExportOptions {
            mode: ElmerPhysicsMode::JouleHeating,
            time: ElmerTimeMode::SteadyState,
        };
        assert!(build_sif_with_options(&project, &params, &mesh, &jh).is_err());
    }

    #[test]
    fn elmer_export_electrostatics_and_joule_mortar_bc() {
        use crate::mesh::generate_mesh;
        use crate::model::{
            ElectroBc, ElectroBcKind, GeometryFeature, GeometryFinalization, GeometryKind,
            HeatBc, HeatBcKind,
        };
        let mut p = Project::demo();
        p.geometry_finalization = GeometryFinalization::FormAssembly;
        p.geometry = vec![
            GeometryFeature {
                name: "左块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.05".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.0".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "右块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.05".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.05".into(), "0.0".into(), "0.0".into()],
            },
        ];
        p.physics.electro.boundaries = vec![
            ElectroBc {
                id: 1,
                boundary: 1,
                kind: ElectroBcKind::Ground,
                value: "0".into(),
                selection: None,
            },
            ElectroBc {
                id: 2,
                boundary: 8,
                kind: ElectroBcKind::Potential,
                value: "10".into(),
                selection: None,
            },
        ];
        p.physics.current.boundaries = vec![
            crate::model::CurrentBc {
                id: 1,
                boundary: 1,
                kind: CurrentBcKind::Ground,
                value: "0".into(),
                selection: None,
            },
            crate::model::CurrentBc {
                id: 2,
                boundary: 8,
                kind: CurrentBcKind::Potential,
                value: "10".into(),
                selection: None,
            },
        ];
        p.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::Temperature,
            value: "300".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
        }];
        p.mesh.preset = MeshPreset::Coarser;
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        assert_eq!(mesh.identity_pairs.len(), 1);
        p.sync_identity_pairs(mesh.identity_pairs.clone());

        let es_sif = build_sif_with_options(
            &p,
            &params,
            mesh.as_ref(),
            &ElmerExportOptions {
                mode: ElmerPhysicsMode::Electrostatics,
                time: ElmerTimeMode::SteadyState,
            },
        )
        .unwrap();
        assert_eq!(es_sif.matches("Apply Mortar BCs = Logical True").count(), 1);
        assert!(es_sif.contains("Mortar BC = Integer "));

        let jh_sif = build_sif_with_options(
            &p,
            &params,
            mesh.as_ref(),
            &ElmerExportOptions {
                mode: ElmerPhysicsMode::JouleHeating,
                time: ElmerTimeMode::SteadyState,
            },
        )
        .unwrap();
        // Both StatCurrentSolver (Solver 1) and HeatSolver (Solver 2) enable Mortar BCs.
        assert_eq!(jh_sif.matches("Apply Mortar BCs = Logical True").count(), 2);
        assert!(jh_sif.contains("Mortar BC = Integer "));

        // Setting a thermal BC on only one field of a JouleHeating contact face must fail loudly.
        let contact_bid = mesh.identity_pairs[0].source_boundaries[0];
        p.physics.heat.boundaries.push(HeatBc {
            id: 2,
            boundary: contact_bid,
            kind: HeatBcKind::Temperature,
            value: "350".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
        });
        assert!(build_sif_with_options(
            &p,
            &params,
            mesh.as_ref(),
            &ElmerExportOptions {
                mode: ElmerPhysicsMode::JouleHeating,
                time: ElmerTimeMode::SteadyState,
            },
        )
        .is_err());
    }

    #[test]
    fn elmer_export_strict_validation_and_multi_bc_merging() {
        use crate::model::{ElectroBc, ElectroBcKind, HeatBc, HeatBcKind};
        let (mut project, params, mesh) = demo_case();

        // 1. Multiple HeatFlux + Convection BCs on the same boundary must all be preserved.
        project.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::Temperature,
                value: "320 + 10*x".into(),
                h: "0".into(),
                t_inf: "293.15".into(),
                selection: None,
            },
            HeatBc {
                id: 2,
                boundary: 2,
                kind: HeatBcKind::HeatFlux,
                value: "100".into(),
                h: "0".into(),
                t_inf: "293.15".into(),
                selection: None,
            },
            HeatBc {
                id: 3,
                boundary: 2,
                kind: HeatBcKind::HeatFlux,
                value: "50".into(),
                h: "0".into(),
                t_inf: "293.15".into(),
                selection: None,
            },
            HeatBc {
                id: 4,
                boundary: 2,
                kind: HeatBcKind::Convection,
                value: "0".into(),
                h: "20".into(),
                t_inf: "300".into(),
                selection: None,
            },
        ];
        let deck = build_sif(&project, &params, &mesh).unwrap();
        // Spatial initial temperature must be preserved via MATC, not substituted with 293.15.
        assert!(deck.contains("Initial Condition 1\n  Temperature = Variable Coordinate"));
        let bc2_pos = deck.find("Target Boundaries(1) = 2\n").unwrap();
        let bc2_end = deck[bc2_pos..].find("End\n").unwrap() + bc2_pos;
        let bc2 = &deck[bc2_pos..bc2_end];
        assert!(bc2.contains("Heat Flux = Real 150.000000000"));
        assert!(bc2.contains("Heat Transfer Coefficient = Real 20.000000000"));

        // 2. Multiple SurfaceCharge BCs on one boundary accumulate in Electrostatics.
        project.physics.kind = PhysicsKind::Electrostatics;
        project.physics.electro.boundaries = vec![
            ElectroBc { id: 1, boundary: 1, kind: ElectroBcKind::Ground, value: "0".into(), selection: None },
            ElectroBc { id: 2, boundary: 2, kind: ElectroBcKind::SurfaceCharge, value: "1e-9".into(), selection: None },
            ElectroBc { id: 3, boundary: 2, kind: ElectroBcKind::SurfaceCharge, value: "2e-9".into(), selection: None },
        ];
        let es_deck = build_sif(&project, &params, &mesh).unwrap();
        assert!(es_deck.contains("Surface Charge Density = Real 3.0000000000e-9"));

        // 3. Spatial material expression must be rejected instead of falling back to 1.0.
        let mid = mesh.domains[0].material;
        project.materials[mid].eps_r = "2 + x".into();
        assert!(build_sif(&project, &params, &mesh).is_err());
        project.materials[mid].eps_r = "1.0".into();

        // 4. Undefined parameter in non-spatial BC must fail instead of falling back to default.
        project.physics.electro.boundaries[1].value = "missing_param".into();
        assert!(build_sif(&project, &params, &mesh).is_err());

        // 5. Spatial remainder (%) must be rejected because MATC lacks a valid inline signed-rem expression.
        let rem_ast = crate::expr::parse("(x - 1) % 2").unwrap();
        assert!(expr_to_matc(&rem_ast, &params).is_err());

        // 6. Negative convection coefficient must be rejected.
        project.physics.kind = PhysicsKind::HeatTransfer;
        project.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::Convection,
            value: "0".into(),
            h: "-10".into(),
            t_inf: "300".into(),
            selection: None,
        }];
        assert!(build_sif(&project, &params, &mesh).is_err());

        // 7. Combining a spatial flux with an unevaluable scalar flux (1 / 0) must be rejected.
        project.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::HeatFlux,
                value: "10*x".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
            },
            HeatBc {
                id: 2,
                boundary: 1,
                kind: HeatBcKind::HeatFlux,
                value: "1 / 0".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
            },
        ];
        assert!(build_sif(&project, &params, &mesh).is_err());

        // 8. Mixing Dirichlet Temperature + HeatFlux on the same boundary must be rejected.
        project.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::Temperature,
                value: "300".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
            },
            HeatBc {
                id: 2,
                boundary: 1,
                kind: HeatBcKind::HeatFlux,
                value: "50".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
            },
        ];
        assert!(build_sif(&project, &params, &mesh).is_err());

        // 9. Spatial convection coefficient with built-in constant (pi) must succeed,
        //    while one evaluating negative on the boundary must be rejected.
        project.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::Convection,
            value: "0".into(),
            h: "10 + sin(pi*x)".into(),
            t_inf: "300".into(),
            selection: None,
        }];
        assert!(build_sif(&project, &params, &mesh).is_ok());

        project.physics.heat.boundaries[0].h = "-10 + 0*x".into();
        assert!(build_sif(&project, &params, &mesh).is_err());

        // 10. Overflowing sum of finite boundary loads must be rejected.
        project.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::HeatFlux,
                value: "1e308".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
            },
            HeatBc {
                id: 2,
                boundary: 1,
                kind: HeatBcKind::HeatFlux,
                value: "1e308".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
            },
        ];
        assert!(build_sif(&project, &params, &mesh).is_err());
    }

    #[test]
    fn scalar_results_are_parsed() {
        let dir = std::env::temp_dir().join("physiccraft_elmer_scalars");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("scalar_results");
        std::fs::write(&p, "Temperature 301.25\nMaxTemperature 344.7\n").unwrap();
        let parsed = parse_elmer_scalar_results(&p).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(
            parsed[0],
            ElmerScalar { name: "Temperature".into(), value: 301.25 }
        );
        assert!(std::fs::remove_file(&p).is_ok());
        assert!(parse_elmer_scalar_results(&p).is_none());
    }

    #[test]
    fn residual_and_iteration_lines_are_parsed() {
        assert_eq!(
            parse_elmer_line("    10   1.23456E-04"),
            Some(ElmerLine::Residual(10, 1.23456e-4))
        );
        assert_eq!(parse_elmer_line("MAIN: Steady state iteration: 3"), Some(ElmerLine::Iteration(3)));
        assert_eq!(
            parse_elmer_line("MAIN: Time:   1/20   1.0000000E-01"),
            Some(ElmerLine::TimeStep("1/20   1.0000000E-01".into()))
        );
        assert!(matches!(parse_elmer_line("random text"), Some(ElmerLine::Other(_))));
        assert_eq!(parse_elmer_line("   "), None);
        assert_eq!(parse_elmer_line("1 2 3"), Some(ElmerLine::Other("1 2 3".into())));
    }

    #[test]
    fn ascii_vtu_scalar_is_read() {
        let dir = std::env::temp_dir().join("physiccraft_vtu");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("case_t0001.vtu");
        std::fs::write(
            &p,
            r#"<VTKFile type="UnstructuredGrid">
 <UnstructuredGrid>
  <Piece NumberOfPoints="3">
   <PointData Scalars="temperature">
    <DataArray Name="Temperature" type="Float64" format="ascii">300.0 310.5 320.25</DataArray>
   </PointData>
  </Piece>
 </UnstructuredGrid>
</VTKFile>"#,
        )
        .unwrap();
        let v = read_vtu_scalar(&p, "temperature", 3).unwrap();
        assert_eq!(v, vec![300.0, 310.5, 320.25]);
        assert!(read_vtu_scalar(&p, "velocity", 3).is_err());
        assert!(read_vtu_scalar(&p, "temperature", 2).is_err());
    }

    #[test]
    fn latest_vtu_is_found() {
        let dir = std::env::temp_dir().join("physiccraft_vtu_pick");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for n in ["case_t0001.vtu", "case_t0010.vtu", "case.sif"] {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        let found = find_latest_vtu(&dir, "case").unwrap();
        assert!(found.to_string_lossy().ends_with("case_t0010.vtu"));
        assert!(find_latest_vtu(&dir, "other").is_none());
    }

    fn require_elmer_solver() -> Option<String> {
        match find_elmer_solver() {
            Ok(s) => Some(s),
            Err(e) => {
                let required = std::env::var("REQUIRE_ELMER")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                if required {
                    panic!("REQUIRE_ELMER is set but ElmerSolver was not found: {e}");
                }
                eprintln!("skip: {e} (set REQUIRE_ELMER=1 to fail instead of skipping)");
                None
            }
        }
    }

    fn run_elmer_and_internal(project: &Project, tag: &str) -> Option<(f64, f64, f64, f64)> {
        let solver = require_elmer_solver()?;
        use crate::fem::solve_case;
        use crate::geometry::resolve_features;
        use crate::mesh::generate_mesh;
        let params = project.param_map();
        let features = resolve_features(project, &params).unwrap();
        let mesh = generate_mesh(project, &params).unwrap();
        let dir = std::env::temp_dir().join(format!("physiccraft_elmer_{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        write_elmer_case(project, &params, mesh.as_ref(), &dir).unwrap();
        let status = std::process::Command::new(&solver)
            .arg("case.sif")
            .current_dir(&dir)
            .output()
            .expect("run ElmerSolver");
        assert!(
            status.status.success(),
            "ElmerSolver failed: {}",
            String::from_utf8_lossy(&status.stderr)
        );
        let vtu = find_latest_vtu(&dir, "case")
            .or_else(|| find_latest_vtu(&dir.join("mesh"), "case"))
            .expect("ResultOutputSolver wrote a VTU");
        let elmer = read_vtu_scalar(&vtu, "temperature", mesh.nodes.len()).expect("read Temperature");
        let internal = solve_case(
            project,
            &params,
            mesh.as_ref(),
            &features,
            &std::sync::atomic::AtomicBool::new(false),
            &mut |_, _, _| {},
        )
        .expect("internal solve");
        let (min_e, max_e) = elmer
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
        Some((min_e, max_e, internal.0.min, internal.0.max))
    }

    /// Run a constant-source case through ElmerSolver and assert tight (< 1e-3 K)
    /// agreement with the internal solver (exact quadrature match on linear tets).
    #[test]
    fn elmer_solver_matches_internal_constant_source() {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        project.physics.heat.domain_sources[0].expression = "Q0 * 0.1".into();
        let Some((min_e, max_e, min_i, max_i)) = run_elmer_and_internal(&project, "const") else {
            return;
        };
        assert!(max_e > min_e + 0.5, "Elmer returned a flat field: {min_e}..{max_e}");
        assert!(
            (min_e - min_i).abs() < 1e-3 && (max_e - max_i).abs() < 1e-3,
            "constant-source min/max differ: elmer {min_e}/{max_e} vs internal {min_i}/{max_i}"
        );
    }

    /// Run the spatial Gaussian demo case through ElmerSolver. Because the
    /// internal solver integrates `Q(x,y,z)` at tet centroids while Elmer uses
    /// higher-order Gauss quadrature, a coarser mesh exhibits a small quadrature
    /// delta on the peak temperature.
    #[test]
    fn elmer_solver_matches_the_internal_solve() {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        let Some((min_e, max_e, min_i, max_i)) = run_elmer_and_internal(&project, "demo") else {
            return;
        };
        let delta_i = (max_i - min_i).max(1.0);
        assert!(max_e > min_e + 0.5, "Elmer returned a flat field: {min_e}..{max_e}");
        assert!(
            (min_e - min_i).abs() < 1e-3 && (max_e - max_i).abs() / delta_i < 0.05,
            "spatial demo min/max differ: elmer {min_e}/{max_e} vs internal {min_i}/{max_i}"
        );
    }

    #[test]
    fn elmer_export_emits_mortar_bc_for_enabled_identity_pair() {
        use crate::mesh::generate_mesh;
        use crate::model::{
            GeometryFeature, GeometryFinalization, GeometryKind, HeatBc, HeatBcKind,
        };
        let mut p = Project::demo();
        p.geometry_finalization = GeometryFinalization::FormAssembly;
        p.geometry = vec![
            GeometryFeature {
                name: "左块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.05".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.0".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "右块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.05".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.05".into(), "0.0".into(), "0.0".into()],
            },
        ];
        p.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                selection: None,
                boundary: 1,
                kind: HeatBcKind::Temperature,
                value: "300".into(),
                h: "0".into(),
                t_inf: "300".into(),
            },
            HeatBc {
                id: 2,
                selection: None,
                boundary: 8,
                kind: HeatBcKind::Temperature,
                value: "400".into(),
                h: "0".into(),
                t_inf: "300".into(),
            },
        ];
        p.mesh.preset = MeshPreset::Coarser;
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        assert_eq!(mesh.identity_pairs.len(), 1);
        p.sync_identity_pairs(mesh.identity_pairs.clone());

        let sif_on = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(sif_on.contains("Apply Mortar BCs = Logical True"));
        assert!(sif_on.contains(r#"Name = "ap1 destination""#));
        assert!(sif_on.contains(r#"Name = "ap1 source""#));
        assert!(sif_on.contains("Mortar BC = Integer "));

        // Disabled pair must emit neither Apply Mortar BCs nor Mortar BC.
        p.identity_pairs[0].enabled = false;
        let sif_off = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(!sif_off.contains("Apply Mortar BCs"));
        assert!(!sif_off.contains("Mortar BC"));
    }

    #[test]
    fn elmer_export_preserves_multiple_contacts_on_shared_boundary() {
        use crate::mesh::generate_mesh;
        use crate::model::{
            GeometryFeature, GeometryFinalization, GeometryKind, HeatBc, HeatBcKind,
        };
        let mut p = Project::demo();
        p.geometry_finalization = GeometryFinalization::FormAssembly;
        // Large block A (+X face = boundary 2) touched by two separated blocks B and C.
        p.geometry = vec![
            GeometryFeature {
                name: "母块A".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.12".into(), height: "0.04".into() },
                position: ["0.0".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "子块B".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.05".into(), "-0.04".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "子块C".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.05".into(), "0.04".into(), "0.0".into()],
            },
        ];
        p.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 1,
                selection: None,
                kind: HeatBcKind::Temperature,
                value: "300".into(),
                h: "0".into(),
                t_inf: "300".into(),
            },
        ];
        p.mesh.preset = MeshPreset::Coarser;
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        assert_eq!(mesh.identity_pairs.len(), 2, "expected 2 pairs sharing A's +X boundary");
        p.sync_identity_pairs(mesh.identity_pairs.clone());

        let sif = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(sif.contains("Apply Mortar BCs = Logical True"));
        assert!(sif.contains(r#"Name = "ap1 destination""#));
        assert!(sif.contains(r#"Name = "ap1 source""#));
        assert!(sif.contains(r#"Name = "ap2 destination""#));
        assert!(sif.contains(r#"Name = "ap2 source""#));
        assert_eq!(sif.matches("Mortar BC = Integer ").count(), 2);
    }

    #[test]
    fn joule_heating_physics_auto_emits_coupled_elmer_solvers() {
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::JouleHeating;
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.current.boundaries = vec![
            crate::model::CurrentBc {
                id: 1,
                boundary: 1,
                selection: None,
                kind: crate::model::CurrentBcKind::Ground,
                value: "0".into(),
            },
            crate::model::CurrentBc {
                id: 2,
                boundary: 2,
                selection: None,
                kind: crate::model::CurrentBcKind::Potential,
                value: "5".into(),
            },
        ];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let sif = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(sif.contains("StatCurrentSolve"), "missing StatCurrentSolve in JouleHeating SIF");
        assert!(sif.contains("HeatSolve"), "missing HeatSolve in JouleHeating SIF");
        assert!(sif.contains("Joule Heating = Logical True"), "missing Joule Heating flag in SIF");

        // Transient export preserves project.study.initial_temp.
        p.study.initial_temp = "315.5".into();
        let trans_opts = ElmerExportOptions {
            mode: ElmerPhysicsMode::Auto,
            time: ElmerTimeMode::Transient {
                timestep_size: 0.5,
                timestep_intervals: 5,
                output_interval: 1,
                bdf_order: 1,
            },
        };
        let trans_sif = build_sif_with_options(&p, &params, mesh.as_ref(), &trans_opts).unwrap();
        assert!(trans_sif.contains("Temperature = Real 315.500000000"), "transient SIF must use study.initial_temp");

        // Scalar variable named `x` must be evaluated as a scalar parameter, not MATC coordinate tx(0).
        p.study.initial_temp = "x".into();
        assert!(build_sif_with_options(&p, &params, mesh.as_ref(), &trans_opts).is_err());
        let mut params_with_x = params.clone();
        params_with_x.insert("x".into(), 315.0);
        let trans_sif_x = build_sif_with_options(&p, &params_with_x, mesh.as_ref(), &trans_opts).unwrap();
        assert!(trans_sif_x.contains("Temperature = Real 315.000000000"));
        assert!(!trans_sif_x.contains("Temperature = Variable Coordinate"));

        // Blank additional heat source in JouleHeating must be rejected like internal FEM.
        p.physics.heat.domain_sources = vec![crate::model::DomainCondition {
            domain: 0,
            expression: "   ".into(),
        }];
        assert!(build_sif(&p, &params, mesh.as_ref()).is_err());
    }

    #[test]
    fn elmer_export_solid_mechanics_generates_stress_solve_sif() {
        use crate::model::{
            DomainCondition, GeometryFeature, GeometryFinalization, GeometryKind, SolidBc,
            SolidBcKind,
        };

        let mk_bc = |id, boundary, kind, values: [&str; 3]| SolidBc {
            id,
            boundary,
            selection: None,
            kind,
            values: [values[0].into(), values[1].into(), values[2].into()],
            mask: [true; 3],
        };

        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![GeometryFeature {
            name: "结构件".into(),
            material: 6,
            kind: GeometryKind::Box { width: "0.10".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        }];
        p.physics.solid.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "0, 0, -1000*(1 + z)".into(),
        }];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bid = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        p.physics.solid.boundaries = vec![
            mk_bc(1, bid("-X"), SolidBcKind::FixedConstraint, ["0", "0", "0"]),
            mk_bc(2, bid("+X"), SolidBcKind::BoundaryLoad, ["0", "0", "-1e6"]),
            mk_bc(3, bid("+X"), SolidBcKind::BoundaryLoad, ["0", "0", "-2e6"]),
            mk_bc(4, bid("-Y"), SolidBcKind::Roller, ["0", "0", "0"]),
        ];

        let deck = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(deck.contains("Procedure = \"StressSolve\" \"StressSolver\""));
        assert!(deck.contains("Variable = -dofs 3 Displacement"));
        assert!(deck.contains("Variable DOFs = 3"));
        assert!(deck.contains("Calculate Stresses = Logical True"));
        assert!(deck.contains("Youngs modulus = Real "));
        assert!(deck.contains("Poisson ratio = Real "));
        assert!(deck.contains("Stress Bodyforce 3 = Variable Coordinate"));
        assert!(deck.contains("Displacement 1 = Real 0.0"));
        assert!(deck.contains("Displacement 2 = Real 0.0"));
        assert!(deck.contains("Force 3 = Real -3000000"));
        assert_eq!(deck.matches("Force 3 =").count(), 1);

        // Zero Poisson ratio (valid in (-0.99, 0.4999)) must succeed, while 0.5 must fail.
        p.materials[6].poisson_ratio = "0.0".into();
        assert!(build_sif(&p, &params, mesh.as_ref()).is_ok());
        p.materials[6].poisson_ratio = "0.5".into();
        assert!(build_sif(&p, &params, mesh.as_ref()).is_err());
        p.materials[6].poisson_ratio = "0.30".into();

        // Malformed body force must fail instead of silently zeroing.
        p.physics.solid.domain_sources[0].expression = "0, bad_param".into();
        assert!(build_sif(&p, &params, mesh.as_ref()).is_err());

        // 3-component VTU displacement parsing.
        let dir = std::env::temp_dir().join("physiccraft_vtu_vec3");
        std::fs::create_dir_all(&dir).unwrap();
        let vp = dir.join("solid_t0001.vtu");
        std::fs::write(
            &vp,
            r#"<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="2"><PointData><DataArray Name="displacement" NumberOfComponents="3" type="Float64" format="ascii">1.0 2.0 3.0 4.0 5.0 6.0</DataArray></PointData></Piece></UnstructuredGrid></VTKFile>"#,
        )
        .unwrap();
        let disp_vtu = read_vtu_vector3(&vp, "displacement", 2).unwrap();
        assert_eq!(disp_vtu, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);

        // FormAssembly solid mechanics Mortar BC + explicit BC exclusion on contact face.
        let mut pa = Project::demo();
        pa.physics.kind = PhysicsKind::SolidMechanics;
        pa.geometry_finalization = GeometryFinalization::FormAssembly;
        pa.mesh.preset = MeshPreset::Coarser;
        pa.geometry = vec![
            GeometryFeature {
                name: "左块".into(),
                material: 6,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.025".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "右块".into(),
                material: 6,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.075".into(), "0.0".into(), "0.0".into()],
            },
        ];
        pa.physics.solid.domain_sources.clear();
        let params_a = pa.param_map();
        let mesh_a = generate_mesh(&pa, &params_a).unwrap();
        pa.sync_identity_pairs(mesh_a.identity_pairs.clone());
        let lx = mesh_a.boundaries.iter().find(|b| b.domain == 0 && b.name.contains("-X")).unwrap().id;
        let rx = mesh_a.boundaries.iter().find(|b| b.domain == 1 && b.name.contains("+X")).unwrap().id;
        pa.physics.solid.boundaries = vec![
            mk_bc(1, lx, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
            mk_bc(2, rx, SolidBcKind::BoundaryLoad, ["1e7", "0", "0"]),
        ];
        let deck_a = build_sif(&pa, &params_a, mesh_a.as_ref()).unwrap();
        assert!(deck_a.contains("Apply Mortar BCs = Logical True"));
        assert!(deck_a.contains("Mortar BC = Integer "));
    }

    #[test]
    fn elmer_export_thermal_stress_electro_thermal_and_eigenfrequency() {
        use crate::model::{CurrentBc, CurrentBcKind, HeatBc, HeatBcKind, SolidBc, SolidBcKind, StudyKind};

        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::ThermalStress;
        p.physics.solid.ref_temperature = "293.15".into();
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = mesh.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
        let bx1 = mesh.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;

        p.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: bx0,
            kind: HeatBcKind::Temperature,
            value: "350".into(),
            h: "10".into(),
            t_inf: "293.15".into(),
            selection: None,
        }];
        p.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: bx0,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
        }];
        let deck_ts = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(deck_ts.contains("Active Solvers(2) = 1 2"));
        assert!(deck_ts.contains("Procedure = \"HeatSolve\" \"HeatSolver\""));
        assert!(deck_ts.contains("Procedure = \"StressSolve\" \"StressSolver\""));
        assert!(deck_ts.contains("Heat Expansion Coefficient = Real "));
        assert!(deck_ts.contains("Reference Temperature = Real 293.15"));
        assert!(deck_ts.contains("Displacement 1 = Real 0.0"));
        assert!(deck_ts.contains("Temperature = Real 350"));

        // ElectroThermalStress (3-way coupling)
        p.physics.kind = PhysicsKind::ElectroThermalStress;
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: bx0, kind: CurrentBcKind::Ground, value: "0".into(), selection: None },
            CurrentBc { id: 2, boundary: bx1, kind: CurrentBcKind::Potential, value: "1.0".into(), selection: None },
        ];
        let deck_ets = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(deck_ets.contains("Active Solvers(3) = 1 2 3"));
        assert!(deck_ets.contains("Procedure = \"StatCurrentSolve\" \"StatCurrentSolver\""));
        assert!(deck_ets.contains("Joule Heat = Logical True"));

        // Eigenfrequency study
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::Eigenfrequency;
        p.study.eigen_modes = 5;
        p.study.eigen_shift_hz = "50.0".into();
        let deck_eig = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(deck_eig.contains("Eigen Analysis = Logical True"));
        assert!(deck_eig.contains("Eigen System Values = Integer 5"));
        assert!(deck_eig.contains("Eigen System Select = Smallest Magnitude"));
        assert!(deck_eig.contains("Eigen System Shift = Real "));
        assert!(!deck_eig.contains("Quasi Stationary = Logical True"));

        // Invalid / negative eigen_shift_hz must fail instead of silently dropping shift
        p.study.eigen_shift_hz = "-10.0".into();
        assert!(build_sif(&p, &params, mesh.as_ref()).is_err());
        p.study.eigen_shift_hz = "undefined_f0".into();
        assert!(build_sif(&p, &params, mesh.as_ref()).is_err());
        p.study.eigen_shift_hz = "0.0".into();
        let deck_eig0 = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(!deck_eig0.contains("Eigen System Shift ="));

        // Coupled ThermalStress in Eigenfrequency resolves to structural-only modal export
        // without requiring heat/current BCs.
        p.physics.kind = PhysicsKind::ThermalStress;
        p.physics.heat.boundaries.clear();
        p.physics.current.boundaries.clear();
        let deck_coupled_eig = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(deck_coupled_eig.contains("Active Solvers(1) = 1"));
        assert!(deck_coupled_eig.contains("Eigen Analysis = Logical True"));
        assert!(!deck_coupled_eig.contains("HeatSolve"));

        // Transient ThermalStress emits Quasi Stationary = Logical True on StressSolver
        p.study.kind = StudyKind::Stationary;
        p.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: bx0,
            kind: HeatBcKind::Temperature,
            value: "350".into(),
            h: "10".into(),
            t_inf: "293.15".into(),
            selection: None,
        }];
        let transient_opts = ElmerExportOptions {
            mode: ElmerPhysicsMode::Auto,
            time: ElmerTimeMode::Transient {
                timestep_size: 1.0,
                timestep_intervals: 5,
                output_interval: 1,
                bdf_order: 2,
            },
        };
        let deck_tr = build_sif_with_options(&p, &params, mesh.as_ref(), &transient_opts).unwrap();
        assert!(deck_tr.contains("Quasi Stationary = Logical True"));

        // Spatial thermal expansion must use Variable Coordinate / MATC even if a global
        // variable shares a coordinate name like `x`.
        let mut params_with_x = params.clone();
        params_with_x.insert("x".into(), 2.0);
        p.materials[mesh.domains[0].material].thermal_expansion = "1e-5*(1 + x)".into();
        let deck_spatial_cte = build_sif(&p, &params_with_x, mesh.as_ref()).unwrap();
        assert!(deck_spatial_cte.contains("Heat Expansion Coefficient = Variable Coordinate"));
    }

    #[test]
    fn elmer_export_laminar_flow_conjugate_heat_and_frequency_domain() {
        use crate::model::{FluidBc, FluidBcKind, HeatBc, HeatBcKind, SolidBc, SolidBcKind, StudyKind};

        let mut p = Project::demo();
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = mesh.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
        let bx1 = mesh.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;

        // 1. LaminarFlow SIF
        p.physics.kind = PhysicsKind::LaminarFlow;
        p.study.kind = StudyKind::Stationary;
        p.physics.fluid.boundaries = vec![
            FluidBc { id: 1, boundary: bx0, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.05".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 2, boundary: bx1, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
        ];
        let deck_flow = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(deck_flow.contains("Procedure = \"FlowSolve\" \"FlowSolver\""));
        assert!(deck_flow.contains("Viscosity = Real "));
        assert!(deck_flow.contains("Velocity 1 = Real 0.05"));
        assert!(deck_flow.contains("Pressure = Real 0"));
        assert!(deck_flow.contains("Noslip wall BC = Logical True"));

        // 2. ConjugateHeatTransfer SIF
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: bx0, selection: None, kind: HeatBcKind::Temperature, value: "350".into(), h: "10".into(), t_inf: "293.15".into() },
        ];
        let deck_cht = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(deck_cht.contains("Active Solvers(2) = 1 2"));
        assert!(deck_cht.contains("Procedure = \"FlowSolve\" \"FlowSolver\""));
        assert!(deck_cht.contains("Procedure = \"HeatSolve\" \"HeatSolver\""));
        assert!(deck_cht.contains("Convection = Computed"));

        // 3. FrequencyDomain SIF (single-frequency supported; multi-frequency rejected; negative damping rejected)
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::FrequencyDomain;
        p.study.freq_start_hz = "120".into();
        p.study.freq_end_hz = "500".into();
        p.study.freq_steps = 5;
        p.study.damping_alpha = "0.5".into();
        p.study.damping_beta = "1e-5".into();
        p.physics.solid.boundaries = vec![
            SolidBc { id: 1, boundary: bx0, selection: None, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true; 3] },
            SolidBc { id: 2, boundary: bx1, selection: None, kind: SolidBcKind::BoundaryLoad, values: ["1e5".into(), "0".into(), "0".into()], mask: [true; 3] },
        ];
        assert!(build_sif(&p, &params, mesh.as_ref()).is_err(), "multi-point freq sweep should error on Elmer export");
        p.study.freq_steps = 1;
        let deck_freq = build_sif(&p, &params, mesh.as_ref()).unwrap();
        assert!(deck_freq.contains("Harmonic Analysis = Logical True"));
        assert!(deck_freq.contains("Frequency = Real 120"));
        assert!(deck_freq.contains("Rayleigh Damping = Logical True"));
        assert!(deck_freq.contains("Rayleigh Damping Alpha = Real 0.5"));
        assert!(deck_freq.contains("Rayleigh Damping Beta = Real 1.0000000000e-5"));

        p.study.damping_alpha = "-0.1".into();
        assert!(build_sif(&p, &params, mesh.as_ref()).is_err(), "negative damping should error");
        p.study.damping_alpha = "0.5".into();

        // 4. QuadraticP2 solid export rejected
        p.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        assert!(build_sif(&p, &params, mesh.as_ref()).is_err(), "QuadraticP2 should error on Elmer export");
    }

    #[test]
    fn elmer_export_rejects_buckling_and_validates_j2_yield_stress() {
        let mut p = Project::demo_cantilever_frf();
        p.mesh.element_order = crate::model::ElementOrder::LinearP1;
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.mesh.preset = crate::model::MeshPreset::Coarser;
        let params = crate::model::evaluate_project_parameters(&p).0;
        let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();
        let tmp = std::env::temp_dir().join("physiccraft_sif_buckling_j2_test");
        let _ = std::fs::remove_dir_all(&tmp);

        // 1. LinearBuckling must be rejected.
        p.study.kind = crate::model::StudyKind::LinearBuckling;
        let err_buck = write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap_err();
        assert!(err_buck.contains("线性屈曲"), "expected buckling rejection, got: {err_buck}");

        let mat_idx = mesh.domains[0].material;

        // 2. Positive yield_stress must be rejected on solid export.
        p.study.kind = crate::model::StudyKind::Stationary;
        p.materials[mat_idx].yield_stress = "250e6".into();
        let err_pos = write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap_err();
        assert!(err_pos.contains("J2 弹塑性"), "expected J2 rejection, got: {err_pos}");

        // 3. Negative yield_stress must be rejected as invalid.
        p.materials[mat_idx].yield_stress = "-1".into();
        let err_neg = write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap_err();
        assert!(err_neg.contains("非负"), "expected negative yield_stress rejection, got: {err_neg}");

        // 4. Zero or blank yield_stress must succeed as linear elasticity.
        p.materials[mat_idx].yield_stress = "0".into();
        write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap();
        p.materials[mat_idx].yield_stress.clear();
        write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
