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
use crate::external::{absolutize_relative_program, spawn_piped_command, spawn_piped_command_with_envs, wait_child_cancellable, ChildOutcome};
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
    find_elmer_solver_with_override("")
}

/// Locate `ElmerSolver` from an explicit override path, managed portable
/// directory, `ELMER_HOME`, common install roots, or `PATH`.
pub fn find_elmer_solver_with_override(override_path: &str) -> Result<String, String> {
    if !override_path.trim().is_empty() {
        return crate::toolchain::resolve_override_path(
            crate::toolchain::ToolchainKind::Elmer,
            override_path,
        );
    }
    if let Some(managed) = crate::toolchain::find_managed_binary(crate::toolchain::ToolchainKind::Elmer) {
        return Ok(managed);
    }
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
    if let Some(common) = crate::toolchain::find_in_common_dirs(crate::toolchain::ToolchainKind::Elmer) {
        return Ok(common);
    }
    Err("未找到 ElmerSolver：请安装 Elmer 并设置 ELMER_HOME，或把它加入 PATH".to_owned())
}

const ENV_ELMER_HOME: &str = "ELMER_HOME";
const ENV_PROGRAM_FILES: &str = "ProgramFiles";
const ENV_PROGRAM_FILES_X86: &str = "ProgramFiles(x86)";
const ENV_LOCALAPPDATA: &str = "LOCALAPPDATA";
const ENV_PROGRAMDATA: &str = "ProgramData";
const ENV_MSMPI_BIN: &str = "MSMPI_BIN";

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        const X_OK: i32 = 1;
        extern "C" {
            fn access(path: *const std::ffi::c_char, amode: i32) -> i32;
        }
        let Ok(c_path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: `c_path` is a valid NUL-terminated C string; `access` only reads it.
        unsafe { access(c_path.as_ptr(), X_OK) == 0 }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn which(program: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(program);
        if is_executable_file(&cand) {
            return Some(crate::toolchain::absolutize(&cand));
        }
    }
    None
}

/// Resolved executables required for local Elmer MPI parallel execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ElmerMpiTools {
    /// Mesh partitioning tool (`ElmerGrid`).
    pub elmer_grid: Option<String>,
    /// MPI launcher (`mpirun` / `mpiexec`).
    pub mpi_launcher: Option<String>,
    /// Parallel Elmer solver binary (`ElmerSolver_mpi`).
    pub elmer_solver_mpi: Option<String>,
}

impl ElmerMpiTools {
    /// Returns `true` when all three MPI parallel components are available.
    pub fn is_ready(&self) -> bool {
        self.elmer_grid.is_some()
            && self.mpi_launcher.is_some()
            && self.elmer_solver_mpi.is_some()
    }

    /// Human-readable list of missing parallel components (empty when [`Self::is_ready`]).
    pub fn missing_components(&self) -> Vec<&'static str> {
        let mut out = Vec::default();
        if self.elmer_grid.is_none() {
            out.push("网格分区工具 (ElmerGrid)");
        }
        if self.mpi_launcher.is_none() {
            out.push("MPI 启动器 (mpirun/mpiexec)");
        }
        if self.elmer_solver_mpi.is_none() {
            out.push("并行求解器 (ElmerSolver_mpi)");
        }
        out
    }
}

fn collect_solver_parent_dirs(elmer_solver_path: Option<&str>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::default();
    if let Some(solver) = elmer_solver_path {
        let p = Path::new(solver.trim());
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                dirs.push(parent.to_path_buf());
            }
        }
        if let Ok(canon) = std::fs::canonicalize(p) {
            if let Some(parent) = canon.parent() {
                if !dirs.iter().any(|d| d == parent) {
                    dirs.push(parent.to_path_buf());
                }
            }
        }
    }
    dirs
}

fn find_first_executable_in_dirs(dirs: &[PathBuf], names: &[&str]) -> Option<String> {
    for dir in dirs {
        for name in names {
            let cand = dir.join(name);
            if is_executable_file(&cand) {
                return Some(crate::toolchain::absolutize(&cand));
            }
        }
    }
    None
}

fn find_elmer_companion_binary(elmer_solver_path: Option<&str>, names: &[&str]) -> Option<String> {
    let mut candidate_dirs = collect_solver_parent_dirs(elmer_solver_path);
    if let Some(managed) = crate::toolchain::find_managed_binary(crate::toolchain::ToolchainKind::Elmer) {
        if let Some(parent) = Path::new(&managed).parent() {
            candidate_dirs.push(parent.to_path_buf());
        }
    }
    if let Ok(home) = std::env::var(ENV_ELMER_HOME) {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            let base = PathBuf::from(trimmed);
            candidate_dirs.push(base.join("bin"));
            candidate_dirs.push(base);
        }
    }
    if let Some(found) = find_first_executable_in_dirs(&candidate_dirs, names) {
        return Some(found);
    }
    for name in names {
        if let Some(found) = which(name) {
            return Some(found);
        }
    }
    let fallback_dirs: Vec<PathBuf> = if cfg!(windows) {
        let roots = [
            std::env::var(ENV_PROGRAM_FILES).unwrap_or_else(|_| r"C:\Program Files".into()),
            std::env::var(ENV_PROGRAM_FILES_X86).unwrap_or_default(),
            std::env::var(ENV_LOCALAPPDATA).unwrap_or_default(),
            std::env::var(ENV_PROGRAMDATA).unwrap_or_default(),
        ];
        let mut out = Vec::default();
        for r in roots.into_iter().filter(|s| !s.is_empty()) {
            let b = PathBuf::from(r);
            out.push(b.join("Elmer").join("bin"));
            out.push(b.join("ElmerFEM").join("bin"));
        }
        out
    } else {
        vec![
            PathBuf::from("/usr/local/bin"),
            PathBuf::from("/usr/bin"),
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/opt/local/bin"),
        ]
    };
    find_first_executable_in_dirs(&fallback_dirs, names)
}

fn find_mpi_launcher_binary(elmer_solver_path: Option<&str>) -> Option<String> {
    let names: &[&str] = if cfg!(windows) {
        &["mpiexec.exe", "mpirun.exe", "mpiexec", "mpirun"]
    } else {
        &["mpirun", "mpiexec"]
    };
    let solver_dirs = collect_solver_parent_dirs(elmer_solver_path);
    if let Some(found) = find_first_executable_in_dirs(&solver_dirs, names) {
        return Some(found);
    }
    for name in names {
        if let Some(found) = which(name) {
            return Some(found);
        }
    }
    let fallback_dirs: Vec<PathBuf> = if cfg!(windows) {
        let mut out = Vec::default();
        if let Ok(msmpi) = std::env::var(ENV_MSMPI_BIN) {
            if !msmpi.trim().is_empty() {
                out.push(PathBuf::from(msmpi.trim()));
            }
        }
        let pf = std::env::var(ENV_PROGRAM_FILES).unwrap_or_else(|_| r"C:\Program Files".into());
        out.push(PathBuf::from(pf).join("Microsoft MPI").join("Bin"));
        out
    } else {
        vec![
            PathBuf::from("/usr/bin"),
            PathBuf::from("/usr/local/bin"),
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/opt/local/bin"),
        ]
    };
    find_first_executable_in_dirs(&fallback_dirs, names)
}

/// Discover Elmer MPI parallel components (`ElmerGrid`, `mpirun`/`mpiexec`, `ElmerSolver_mpi`),
/// preferring binaries co-located with `elmer_solver_path` when supplied.
pub fn find_elmer_mpi_tools(elmer_solver_path: Option<&str>) -> ElmerMpiTools {
    let grid_names: &[&str] = if cfg!(windows) {
        &["ElmerGrid.exe", "ElmerGrid"]
    } else {
        &["ElmerGrid"]
    };
    let mpi_solver_names: &[&str] = if cfg!(windows) {
        &["ElmerSolver_mpi.exe", "ElmerSolver_mpi"]
    } else {
        &["ElmerSolver_mpi"]
    };
    ElmerMpiTools {
        elmer_grid: find_elmer_companion_binary(elmer_solver_path, grid_names),
        mpi_launcher: find_mpi_launcher_binary(elmer_solver_path),
        elmer_solver_mpi: find_elmer_companion_binary(elmer_solver_path, mpi_solver_names),
    }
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
    pub const ALL: [ResolvedElmerPhysics; 9] = [
        Self::HeatTransfer,
        Self::Electrostatics,
        Self::ElectricCurrents,
        Self::JouleHeating,
        Self::SolidMechanics,
        Self::ThermalStress,
        Self::ElectroThermalStress,
        Self::LaminarFlow,
        Self::ConjugateHeatTransfer,
    ];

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

    /// Short labels for every resolved Elmer physics mode where [`Self::supports_transient`] is true.
    pub fn transient_supported_labels() -> Vec<&'static str> {
        Self::ALL
            .into_iter()
            .filter(|p| p.supports_transient())
            .map(|p| p.short_label())
            .collect()
    }

    /// Exact matching [`PhysicsKind`] for capability queries.
    pub fn as_physics_kind(self) -> PhysicsKind {
        match self {
            Self::HeatTransfer => PhysicsKind::HeatTransfer,
            Self::Electrostatics => PhysicsKind::Electrostatics,
            Self::ElectricCurrents => PhysicsKind::ElectricCurrents,
            Self::JouleHeating => PhysicsKind::JouleHeating,
            Self::SolidMechanics => PhysicsKind::SolidMechanics,
            Self::ThermalStress => PhysicsKind::ThermalStress,
            Self::ElectroThermalStress => PhysicsKind::ElectroThermalStress,
            Self::LaminarFlow => PhysicsKind::LaminarFlow,
            Self::ConjugateHeatTransfer => PhysicsKind::ConjugateHeatTransfer,
        }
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

/// Evaluated single segment of a multi-segment Elmer transient schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElmerTimeSegment {
    pub timestep_size: f64,
    pub timestep_intervals: u32,
    pub output_interval: u32,
}

/// Time-stepping mode for Elmer SIF export.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ElmerTimeMode {
    #[default]
    SteadyState,
    Transient {
        timestep_size: f64,
        timestep_intervals: u32,
        output_interval: u32,
        bdf_order: u32,
    },
    TransientMulti {
        segments: Vec<ElmerTimeSegment>,
        bdf_order: u32,
    },
}

impl ElmerTimeMode {
    pub fn is_transient(&self) -> bool {
        !matches!(self, Self::SteadyState)
    }
}

/// Compute the frequency sweep sequence [Hz] for Elmer FrequencyDomain export.
/// Enforces non-empty, strictly positive, finite frequencies matching internal FEM spacing.
pub fn parse_elmer_frequency_sweep(
    project: &Project,
    params: &HashMap<String, f64>,
) -> Result<Vec<f64>, String> {
    let f_start = crate::expr::eval(&project.study.freq_start_hz, params)
        .map_err(|e| format!("频域起始频率 '{}': {e}", project.study.freq_start_hz))?;
    if !f_start.is_finite() || f_start <= 0.0 {
        return Err(format!("频域起始频率必须为正有限数值（当前 {f_start}）"));
    }
    if project.study.freq_steps == 0 {
        return Err("频域扫频步数必须至少为 1".to_owned());
    }
    let steps = (project.study.freq_steps as usize).clamp(1, 200);
    let f_end = if steps == 1 {
        f_start
    } else {
        let v = crate::expr::eval(&project.study.freq_end_hz, params)
            .map_err(|e| format!("频域终止频率 '{}': {e}", project.study.freq_end_hz))?;
        if !v.is_finite() || v <= 0.0 || v < f_start {
            return Err(format!(
                "频域频率范围无效：需满足 0 < f_start ≤ f_end（当前 [{f_start}, {v}] Hz）"
            ));
        }
        v
    };
    let mut freqs = Vec::with_capacity(steps);
    if steps == 1 || (f_end - f_start).abs() < 1e-12 {
        freqs.push(f_start);
    } else if project.study.freq_log_scale {
        let log0 = f_start.ln();
        let log1 = f_end.ln();
        for i in 0..steps {
            let t = i as f64 / (steps - 1) as f64;
            freqs.push((log0 + t * (log1 - log0)).exp());
        }
    } else {
        for i in 0..steps {
            let t = i as f64 / (steps - 1) as f64;
            freqs.push(f_start + t * (f_end - f_start));
        }
    }
    if freqs.is_empty() || freqs.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err("频域扫频频率序列必须非空且全部为正有限数值".to_owned());
    }
    Ok(freqs)
}

/// Upper bound on multi-segment Elmer transient segment count (prevents malformed project DoS).
pub const MAX_ELMER_TRANSIENT_SEGMENTS: usize = 64;

/// Upper bound on total Elmer transient timesteps across all segments (prevents OOM / runaway VTU output).
pub const MAX_ELMER_TRANSIENT_STEPS: u64 = 100_000;

/// Evaluate user-configured `elmer_transient_segments` into `ElmerTimeMode::TransientMulti`.
pub fn eval_elmer_transient_segments(
    segments: &[crate::model::ElmerTransientSegment],
    params: &HashMap<String, f64>,
    bdf_order: u32,
) -> Result<ElmerTimeMode, String> {
    if segments.is_empty() {
        return Err("多段瞬态时间步列表不能为空，请至少添加 1 个时间段或切回统一时间步模式".to_owned());
    }
    if segments.len() > MAX_ELMER_TRANSIENT_SEGMENTS {
        return Err(format!(
            "多段瞬态时间段数超过上限（最多 {MAX_ELMER_TRANSIENT_SEGMENTS} 段，当前 {} 段）",
            segments.len()
        ));
    }
    let mut evaluated = Vec::with_capacity(segments.len());
    let mut total_time = 0.0_f64;
    let mut total_steps: u64 = 0;
    for (idx, seg) in segments.iter().enumerate() {
        let k = idx + 1;
        let dt = crate::expr::eval(seg.timestep_size.trim(), params)
            .map_err(|e| format!("第 {k} 段瞬态时间步长 '{}' 解析失败: {e}", seg.timestep_size))?;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!(
                "第 {k} 段瞬态时间步长 Δt 必须为大于 0 的有限数值（当前 {dt}）"
            ));
        }
        if seg.timestep_intervals == 0 {
            return Err(format!("第 {k} 段瞬态步数必须至少为 1"));
        }
        if seg.output_interval == 0 {
            return Err(format!("第 {k} 段瞬态输出间隔必须至少为 1"));
        }
        total_steps = total_steps.saturating_add(seg.timestep_intervals as u64);
        if total_steps > MAX_ELMER_TRANSIENT_STEPS {
            return Err(format!(
                "多段瞬态累计总步数超过上限（最多 {MAX_ELMER_TRANSIENT_STEPS} 步，第 {k} 段累计 {total_steps} 步）"
            ));
        }
        let seg_dur = dt * seg.timestep_intervals as f64;
        total_time += seg_dur;
        if !seg_dur.is_finite() || !total_time.is_finite() {
            return Err(format!("第 {k} 段瞬态总时长溢出或为非有限数值"));
        }
        evaluated.push(ElmerTimeSegment {
            timestep_size: dt,
            timestep_intervals: seg.timestep_intervals,
            output_interval: seg.output_interval,
        });
    }
    Ok(ElmerTimeMode::TransientMulti {
        segments: evaluated,
        bdf_order,
    })
}

/// Result of statically validating user-supplied Elmer solver keywords.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ElmerKeywordValidation {
    /// Sanitized `Key = Value` lines ready to emit inside a SIF `Solver` block.
    pub valid_lines: Vec<String>,
    /// Blocking syntax/safety errors (empty key, missing `=`, control chars, `End`/section injection).
    pub errors: Vec<String>,
    /// Non-blocking warnings (e.g. overriding built-in solver keywords or duplicate user keys).
    pub warnings: Vec<String>,
}

impl ElmerKeywordValidation {
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

/// Built-in Elmer solver keyword keys emitted by `emit_linear_solver_block` and `emit_sif_solvers`
/// (lowercased with single-space separators) used for non-blocking duplicate-override warnings.
const BUILTIN_ELMER_SOLVER_KEYS: &[&str] = &[
    "equation",
    "procedure",
    "variable",
    "variable dofs",
    "steady state convergence tolerance",
    "linear system solver",
    "linear system iterative method",
    "linear system max iterations",
    "linear system convergence tolerance",
    "linear system preconditioning",
    "linear system abort not converged",
    "apply mortar bcs",
    "exec solver",
    "calculate electric field",
    "calculate electric flux",
    "calculate electric energy",
    "calculate volume current",
    "calculate joule heating",
    "calculate stresses",
    "eigen analysis",
    "eigen system values",
    "eigen system select",
    "eigen system shift",
    "harmonic analysis",
    "frequency",
    "quasi stationary",
    "stabilize",
    "nonlinear system max iterations",
    "nonlinear system convergence tolerance",
];

const FORBIDDEN_SIF_SECTION_KEYS: &[&str] = &[
    "end",
    "header",
    "simulation",
    "constants",
    "material",
    "body",
    "body force",
    "initial condition",
    "boundary condition",
    "solver",
];

fn normalize_sif_key(raw: &str) -> String {
    raw.split_whitespace()
        .map(|part| part.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Returns true if `line` contains an unquoted `;` (Elmer's inline statement separator),
/// ignoring `;` inside `"..."` string literals or trailing `!` comments.
fn contains_unquoted_semicolon(line: &str) -> bool {
    let mut in_quotes = false;
    for ch in line.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '!' if !in_quotes => break,
            ';' if !in_quotes => return true,
            _ => {}
        }
    }
    false
}

const FORBIDDEN_ELMER_OVERRIDE_KEYS: &[&str] = &[
    "procedure",
    "equation",
    "variable",
    "variable dofs",
];

/// Statically validate user-supplied additional Elmer solver keywords (`Key = Value` per line).
///
/// Rejects:
/// - Dangerous control characters (NUL and any control character except tab)
/// - Non-empty, non-comment lines missing `=`
/// - Empty keys (`= value`) or empty values (`Key =`)
/// - Block-closing / section-injecting keywords such as `End`, `End Solver = ...`, or section headers
///
/// Emits non-blocking warnings when a key duplicates a built-in generated solver keyword
/// or repeats an earlier user-supplied key.
pub fn validate_additional_elmer_keywords(raw: &str) -> ElmerKeywordValidation {
    validate_additional_elmer_keywords_with_options(
        raw,
        crate::model::ElmerLinearSolver::Iterative,
        1,
        false,
    )
}

/// Option-aware static validation for user-supplied additional Elmer solver keywords.
/// In addition to [`validate_additional_elmer_keywords`], warns when user keys collide
/// with keywords emitted by the active linear solver (`Umfpack`/`Mumps`), parallel
/// iterative mode (`Optimize Bandwidth`), or Newton line search mode.
pub fn validate_additional_elmer_keywords_with_options(
    raw: &str,
    linear_solver: crate::model::ElmerLinearSolver,
    mpi_procs: u32,
    newton_line_search: bool,
) -> ElmerKeywordValidation {
    let mut out = ElmerKeywordValidation::default();
    let mut seen_keys: std::collections::HashSet<String> = std::collections::HashSet::new();

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        if let Some(ch) = line.chars().find(|c| c.is_control() && *c != '\t') {
            out.errors.push(format!(
                "第 {line_no} 行包含非法控制字符 (U+{:04X})，已拦截",
                ch as u32
            ));
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('!') {
            continue;
        }
        if contains_unquoted_semicolon(trimmed) {
            out.errors.push(format!(
                "第 {line_no} 行包含未加引号的 ';' 多语句分隔符，已拦截以防 SIF 区段注入"
            ));
            continue;
        }
        let norm_whole = normalize_sif_key(trimmed);
        if norm_whole == "end" || norm_whole.starts_with("end ") {
            out.errors.push(format!(
                "第 {line_no} 行禁止包含 'End' 块闭合指令，防止破坏 SIF 结构"
            ));
            continue;
        }
        let Some((raw_key, raw_val)) = trimmed.split_once('=') else {
            out.errors.push(format!(
                "第 {line_no} 行缺少 '=' 分隔符（期望格式：Key = Value）：{trimmed}"
            ));
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();
        if key.is_empty() {
            out.errors.push(format!("第 {line_no} 行键为空（'= {val}'）"));
            continue;
        }
        if val.is_empty() {
            out.errors.push(format!("第 {line_no} 行关键字 '{key}' 的值为空"));
            continue;
        }
        let norm_key = normalize_sif_key(key);
        if norm_key == "end" || norm_key.starts_with("end ") {
            out.errors.push(format!(
                "第 {line_no} 行禁止使用 'End' 关键字（'{key}'），防止闭合 Solver 区块"
            ));
            continue;
        }
        if FORBIDDEN_SIF_SECTION_KEYS.contains(&norm_key.as_str()) {
            out.errors.push(format!(
                "第 {line_no} 行禁止注入 SIF 顶级区块关键字 '{key}'"
            ));
            continue;
        }
        if FORBIDDEN_ELMER_OVERRIDE_KEYS.contains(&norm_key.as_str()) {
            out.errors.push(format!(
                "第 {line_no} 行禁止覆盖核心求解器关键字 '{key}'（可能加载任意外部模块或破坏变量映射）"
            ));
            continue;
        }
        let parallel_iterative =
            mpi_procs > 1 && linear_solver == crate::model::ElmerLinearSolver::Iterative;
        let active_extra_builtin = (matches!(
            linear_solver,
            crate::model::ElmerLinearSolver::Umfpack | crate::model::ElmerLinearSolver::Mumps
        ) && norm_key == "linear system direct method")
            || (parallel_iterative && norm_key == "optimize bandwidth")
            || (newton_line_search
                && matches!(
                    norm_key.as_str(),
                    "nonlinear system newton after iterations"
                        | "nonlinear system newton after tolerance"
                        | "nonlinear system linesearch"
                        | "nonlinear system linesearch iterations"
                ));
        if BUILTIN_ELMER_SOLVER_KEYS.contains(&norm_key.as_str()) || active_extra_builtin {
            out.warnings.push(format!(
                "第 {line_no} 行关键字 '{key}' 与内置生成的求解器关键字重复，可能会覆盖默认行为"
            ));
        } else if !seen_keys.insert(norm_key) {
            out.warnings.push(format!(
                "第 {line_no} 行关键字 '{key}' 在附加关键字中重复出现"
            ));
        }
        out.valid_lines.push(format!("{key} = {val}"));
    }

    out
}

/// Complete options for Elmer SIF export and execution.
#[derive(Clone, Debug, PartialEq)]
pub struct ElmerExportOptions {
    pub mode: ElmerPhysicsMode,
    pub time: ElmerTimeMode,
    /// Emit `Linear System Abort Not Converged = True/False` in generated SIF solver blocks.
    pub abort_not_converged: bool,
    pub binary_vtu: bool,
    /// Optional user-supplied `Key = Value` lines appended to each generated `Solver` section.
    pub additional_keywords: String,
    /// Linear solver strategy (`Iterative` BiCGStab+ILU0 vs serial direct `Umfpack`).
    pub linear_solver: crate::model::ElmerLinearSolver,
    /// Emit Newton-Raphson + line search keywords in generated solver sections.
    pub newton_line_search: bool,
    /// Optional nonlinear convergence tolerance override (`Nonlinear System Convergence Tolerance`).
    pub nonlinear_tol: Option<f64>,
    /// Optional nonlinear max iterations override (`Nonlinear System Max Iterations`).
    pub nonlinear_max_iter: Option<usize>,
    /// Number of MPI processes (1 = serial; >1 enables parallel-safe SIF options & MPI runner).
    pub mpi_procs: u32,
}

impl Default for ElmerExportOptions {
    fn default() -> Self {
        Self {
            mode: ElmerPhysicsMode::default(),
            time: ElmerTimeMode::default(),
            abort_not_converged: true,
            binary_vtu: false,
            additional_keywords: String::default(),
            linear_solver: crate::model::ElmerLinearSolver::Iterative,
            newton_line_search: false,
            nonlinear_tol: None,
            nonlinear_max_iter: None,
            mpi_procs: 1,
        }
    }
}

impl ElmerExportOptions {
    fn validate_transient_mode(&self, resolved: ResolvedElmerPhysics) -> Result<(), String> {
        if !self.time.is_transient() {
            return Ok(());
        }
        if !resolved.supports_transient() {
            let supported = ResolvedElmerPhysics::transient_supported_labels().join("、");
            let alts = crate::external::supporting_backends_for(
                resolved.as_physics_kind(),
                crate::model::StudyKind::Transient,
                Some(crate::external::ExternalBackend::Elmer),
            );
            return Err(crate::external::format_unsupported_error(
                crate::external::ExternalBackend::Elmer,
                &format!(
                    "「{}」的瞬态时间步导出（瞬态时间步仅支持包含传热的模式：{supported}）",
                    resolved.short_label()
                ),
                &alts,
            ));
        }
        match &self.time {
            ElmerTimeMode::SteadyState => Ok(()),
            ElmerTimeMode::Transient {
                timestep_size,
                timestep_intervals,
                output_interval,
                bdf_order,
            } => {
                if !timestep_size.is_finite() || *timestep_size <= 0.0 {
                    return Err("瞬态时间步长 Δt 必须为大于 0 的有限数值".to_owned());
                }
                if *timestep_intervals == 0 {
                    return Err("瞬态总步数必须至少为 1".to_owned());
                }
                if (*timestep_intervals as u64) > MAX_ELMER_TRANSIENT_STEPS {
                    return Err(format!(
                        "瞬态总步数超过上限（最多 {MAX_ELMER_TRANSIENT_STEPS} 步，当前 {timestep_intervals} 步）"
                    ));
                }
                if *output_interval == 0 {
                    return Err("瞬态输出间隔必须至少为 1".to_owned());
                }
                if !(1..=5).contains(bdf_order) {
                    return Err("BDF 阶数必须在 1 到 5 之间".to_owned());
                }
                Ok(())
            }
            ElmerTimeMode::TransientMulti {
                segments,
                bdf_order,
            } => {
                if segments.is_empty() {
                    return Err("多段瞬态时间步列表不能为空".to_owned());
                }
                if segments.len() > MAX_ELMER_TRANSIENT_SEGMENTS {
                    return Err(format!(
                        "多段瞬态时间段数超过上限（最多 {MAX_ELMER_TRANSIENT_SEGMENTS} 段，当前 {} 段）",
                        segments.len()
                    ));
                }
                if !(1..=5).contains(bdf_order) {
                    return Err("BDF 阶数必须在 1 到 5 之间".to_owned());
                }
                let mut total_time = 0.0_f64;
                let mut total_steps: u64 = 0;
                for (idx, seg) in segments.iter().enumerate() {
                    let k = idx + 1;
                    if !seg.timestep_size.is_finite() || seg.timestep_size <= 0.0 {
                        return Err(format!(
                            "第 {k} 段瞬态时间步长 Δt 必须为大于 0 的有限数值（当前 {}）",
                            seg.timestep_size
                        ));
                    }
                    if seg.timestep_intervals == 0 {
                        return Err(format!("第 {k} 段瞬态步数必须至少为 1"));
                    }
                    if seg.output_interval == 0 {
                        return Err(format!("第 {k} 段瞬态输出间隔必须至少为 1"));
                    }
                    total_steps = total_steps.saturating_add(seg.timestep_intervals as u64);
                    if total_steps > MAX_ELMER_TRANSIENT_STEPS {
                        return Err(format!(
                            "多段瞬态累计总步数超过上限（最多 {MAX_ELMER_TRANSIENT_STEPS} 步，第 {k} 段累计 {total_steps} 步）"
                        ));
                    }
                    let seg_dur = seg.timestep_size * seg.timestep_intervals as f64;
                    total_time += seg_dur;
                    if !seg_dur.is_finite() || !total_time.is_finite() {
                        return Err(format!("第 {k} 段瞬态总时长溢出或为非有限数值"));
                    }
                }
                Ok(())
            }
        }
    }

    pub fn validate(&self, project_kind: PhysicsKind) -> Result<ResolvedElmerPhysics, String> {
        let resolved = self.mode.resolve(project_kind);
        self.validate_transient_mode(resolved)?;
        if let Some(tol) = self.nonlinear_tol {
            if !tol.is_finite() || !(1e-15..=1.0).contains(&tol) {
                return Err(format!(
                    "Elmer 非线性收敛容差必须在 1e-15 到 1.0 之间（当前为 {tol}）"
                ));
            }
        }
        if let Some(max_iter) = self.nonlinear_max_iter {
            if !(1..=10_000).contains(&max_iter) {
                return Err(format!(
                    "Elmer 非线性最大迭代次数必须在 1 到 10000 之间（当前为 {max_iter}）"
                ));
            }
        }
        if !(1..=64).contains(&self.mpi_procs) {
            return Err(format!(
                "Elmer MPI 进程数必须在 1 到 64 之间（当前为 {}）",
                self.mpi_procs
            ));
        }
        let kw_check = validate_additional_elmer_keywords_with_options(
            &self.additional_keywords,
            self.linear_solver,
            self.mpi_procs,
            self.newton_line_search,
        );
        if !kw_check.is_ok() {
            return Err(format!(
                "附加 Elmer 求解器关键字校验失败：\n{}",
                kw_check.errors.join("\n")
            ));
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
            let alts = crate::external::supporting_backends_for(
                project_kind,
                study_kind,
                Some(crate::external::ExternalBackend::Elmer),
            );
            return Err(crate::external::format_unsupported_error(
                crate::external::ExternalBackend::Elmer,
                "线性屈曲特征值研究",
                &alts,
            ));
        }
        if study_kind == crate::model::StudyKind::TopologyOptimization {
            let alts = crate::external::supporting_backends_for(
                project_kind,
                study_kind,
                Some(crate::external::ExternalBackend::Elmer),
            );
            return Err(crate::external::format_unsupported_error(
                crate::external::ExternalBackend::Elmer,
                "SIMP 拓扑优化研究",
                &alts,
            ));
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
                let alts = crate::external::supporting_backends_for(
                    raw.as_physics_kind(),
                    study_kind,
                    Some(crate::external::ExternalBackend::Elmer),
                );
                return Err(crate::external::format_unsupported_error(
                    crate::external::ExternalBackend::Elmer,
                    &format!("「{}」的{kind_name}（仅支持包含固体力学的物理场）", raw.short_label()),
                    &alts,
                ));
            }
            if self.time.is_transient() {
                return Err(crate::external::format_unsupported_error(
                    crate::external::ExternalBackend::Elmer,
                    &format!("{kind_name}搭配瞬态时间步（请切换为稳态模式导出）"),
                    &["内置求解器"],
                ));
            }
            if study_kind == crate::model::StudyKind::Eigenfrequency {
                return Ok(ResolvedElmerPhysics::SolidMechanics);
            }
            return Ok(raw);
        }
        self.validate(project_kind)
    }
}

/// Sanitize a body or boundary name for Elmer `mesh.names` (`$ <name> = <id>`),
/// restricting to valid ASCII MATC identifiers (`[A-Za-z_][A-Za-z0-9_]*`) so untrusted
/// project names cannot inject newlines, MATC operators, or invalid numeric-leading tokens.
pub(super) fn sanitize_elmer_mesh_name(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(80));
    let mut prev_sep = false;
    for ch in raw.chars() {
        if out.len() >= 80 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
            prev_sep = ch == '_';
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        return fallback.to_owned();
    }
    if trimmed.as_bytes()[0].is_ascii_digit() {
        let mut prefixed = String::with_capacity((trimmed.len() + 2).min(80));
        prefixed.push_str("n_");
        prefixed.push_str(&trimmed[..trimmed.len().min(78)]);
        prefixed
    } else {
        trimmed.to_owned()
    }
}

/// Allocate a unique MATC-safe identifier across all `mesh.names` entries.
fn alloc_unique_elmer_mesh_name(
    used: &mut std::collections::HashSet<String>,
    raw: &str,
    fallback: &str,
) -> String {
    let base = sanitize_elmer_mesh_name(raw, fallback);
    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 2usize;
    loop {
        let tag = format!("_{suffix}");
        let max_base = 80usize.saturating_sub(tag.len());
        let mut cand = String::with_capacity(base.len().min(max_base) + tag.len());
        cand.push_str(&base[..base.len().min(max_base)]);
        cand.push_str(&tag);
        if used.insert(cand.clone()) {
            return cand;
        }
        suffix += 1;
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

fn elmer_calculix_filtered_alts(project: &Project) -> Vec<&'static str> {
    let calculix_transient_blocked = project.study.kind == crate::model::StudyKind::Transient
        && (project.study.adaptive_time_step
            || project.study.time_stepper != crate::model::TimeStepperKind::Bdf1);
    crate::external::supporting_backends_for(
        project.physics.kind,
        project.study.kind,
        Some(crate::external::ExternalBackend::Elmer),
    )
    .into_iter()
    .filter(|&label| {
        label != crate::external::ExternalBackend::OpenFoam.label()
            && !(calculix_transient_blocked
                && label == crate::external::ExternalBackend::CalculiX.label())
    })
    .collect()
}

fn validate_elmer_materials(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    resolved: ResolvedElmerPhysics,
) -> Result<(), String> {
    for dom in &mesh.domains {
        let Some(mat) = project.materials.get(dom.material) else {
            continue;
        };
        for (active, raw, label) in [
            (resolved.uses_heat(), &mat.k_temp_coeff, "导热温度系数 α_k"),
            (
                resolved.uses_current() && resolved.uses_heat(),
                &mat.sigma_temp_coeff,
                "电阻率温度系数 α_σ",
            ),
            (
                resolved.uses_fluid() && resolved.uses_heat(),
                &mat.mu_temp_coeff,
                "粘度温度系数 β_μ",
            ),
        ] {
            if active && !raw.trim().is_empty() {
                eval_temp_coeff(&mat.name, label, raw, params)?;
            }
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
                let alts = elmer_calculix_filtered_alts(project);
                return Err(crate::external::format_unsupported_error(
                    crate::external::ExternalBackend::Elmer,
                    &format!(
                        "材料 '{}' 的 J2 弹塑性屈服模型（σ_y = {sy} Pa，也可清空屈服应力按线弹性导出）",
                        mat.name
                    ),
                    &alts,
                ));
            }
        }
    }
    Ok(())
}

fn validate_elmer_identity_pairs(project: &Project, mesh: &MeshData) -> Result<(), String> {
    for pair in project.active_identity_pairs(&mesh.identity_pairs) {
        if project.physics.kind.uses_heat() && !pair.thermal_conductance.trim().is_empty() {
            return Err(crate::external::format_unsupported_error(
                crate::external::ExternalBackend::Elmer,
                &format!(
                    "一致对 '{}' 的有限热接触导率 hc（当前仅导出理想连续 Mortar BC）",
                    pair.name
                ),
                &["内置求解器"],
            ));
        }
        if project.physics.kind.is_structural() && !pair.contact_stiffness.trim().is_empty() {
            return Err(crate::external::format_unsupported_error(
                crate::external::ExternalBackend::Elmer,
                &format!(
                    "一致对 '{}' 的法向罚接触刚度 kn（当前仅导出绑定连续 Mortar BC）",
                    pair.name
                ),
                &["内置求解器"],
            ));
        }
    }
    Ok(())
}

fn validate_and_prepare_elmer_case(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    options: &ElmerExportOptions,
) -> Result<(ResolvedElmerPhysics, ElmerMortarPlan, String), String> {
    crate::external::validate_external_backend_preflight(crate::external::ExternalBackend::Elmer, project)?;
    let resolved = options.resolve_for_study(project.physics.kind, project.study.kind)?;
    if (resolved.uses_solid() && project.physics.solid.formulation.is_2d())
        || project.physics.is_axisymmetric_active()
    {
        let alts = elmer_calculix_filtered_alts(project);
        return Err(crate::external::format_unsupported_error(
            crate::external::ExternalBackend::Elmer,
            "2D 平面应力/应变或 2D 轴对称模型导出（当前仅支持 3D 笛卡尔模型）",
            &alts,
        ));
    }
    if mesh.nodes.is_empty() || mesh.tets.is_empty() {
        return Err("网格为空：请先生成网格再导出 Elmer 案例".to_owned());
    }
    let resolved_project = project.with_resolved_selection_bcs_for_kind(resolved.as_physics_kind(), mesh, params)?;
    let project = &resolved_project;
    validate_elmer_materials(project, params, mesh, resolved)?;
    validate_elmer_identity_pairs(project, mesh)?;
    let mortar_plan = plan_elmer_mortar(project, mesh, resolved)?;
    let sif = build_sif_with_plan(project, params, mesh, &mortar_plan, options, resolved)?;
    Ok((resolved, mortar_plan, sif))
}

/// Validate the project/mesh/options and return the generated `case.sif` text
/// without writing files to disk. Reused by both file export and in-app preview.
pub fn build_sif_text_with_options(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    options: &ElmerExportOptions,
) -> Result<String, String> {
    let (_, _, sif) = validate_and_prepare_elmer_case(project, params, mesh, options)?;
    Ok(sif)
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
    let (resolved, mortar_plan, sif) = validate_and_prepare_elmer_case(project, params, mesh, options)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("无法创建导出目录: {e}"))?;
    let use_p2 = resolved.uses_solid() && project.mesh.element_order == crate::model::ElementOrder::QuadraticP2;
    write_elmer_mesh(mesh, &mortar_plan, dir, use_p2)?;
    let sif_path = dir.join("case.sif");
    std::fs::write(&sif_path, sif).map_err(|e| format!("写入 case.sif 失败: {e}"))?;
    std::fs::write(dir.join("ELMERSOLVER_STARTINFO"), "case.sif\n")
        .map_err(|e| format!("写入 ELMERSOLVER_STARTINFO 失败: {e}"))?;
    Ok(sif_path)
}

/// Total node count (corner + unique mid-edge nodes) when `mesh` is exported to
/// Elmer as second-order P2 (`510` 10-node tets / `306` 6-node boundary tris).
pub(super) fn elmer_p2_node_count(mesh: &MeshData) -> usize {
    let mut edges: std::collections::HashSet<(u32, u32)> =
        std::collections::HashSet::with_capacity(mesh.tets.len() * 3);
    let mut add_edge = |a: u32, b: u32| {
        let key = if a < b { (a, b) } else { (b, a) };
        edges.insert(key);
    };
    for t in &mesh.tets {
        add_edge(t[0], t[1]);
        add_edge(t[1], t[2]);
        add_edge(t[2], t[0]);
        add_edge(t[0], t[3]);
        add_edge(t[1], t[3]);
        add_edge(t[2], t[3]);
    }
    for f in &mesh.boundary_faces {
        add_edge(f.tri[0], f.tri[1]);
        add_edge(f.tri[1], f.tri[2]);
        add_edge(f.tri[2], f.tri[0]);
    }
    mesh.nodes.len() + edges.len()
}

/// Write the native Elmer mesh under `dir/mesh/`: `mesh.header`, `mesh.nodes`,
/// `mesh.elements`, `mesh.boundary` (with parent bulk elements) and `mesh.names`.
/// When `use_p2` is true, emits 10-node quadratic tets (`510`) and 6-node
/// quadratic boundary triangles (`306`) with shared mid-edge nodes appended
/// after the corner nodes.
fn write_elmer_mesh(
    mesh: &MeshData,
    mortar_plan: &ElmerMortarPlan,
    dir: &Path,
    use_p2: bool,
) -> Result<(), String> {
    // Faces of a tetrahedron (node indices are 0-based here; the writer adds 1).
    let faces = [[0u32, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let mut bulk = String::with_capacity(mesh.tets.len() * if use_p2 { 88 } else { 48 });
    let face_of = |tri: [u32; 3]| -> [u32; 3] {
        let mut k = tri;
        k.sort_unstable();
        k
    };
    let mut edge_mid: HashMap<(u32, u32), u32> = if use_p2 {
        HashMap::with_capacity(mesh.tets.len() * 3)
    } else {
        HashMap::new()
    };
    let mut extra_nodes: Vec<[f64; 3]> = Vec::new();
    let corner_count = mesh.nodes.len();
    let mut get_or_create_mid = |a: u32, b: u32| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        *edge_mid.entry(key).or_insert_with(|| {
            let pa = mesh.nodes[a as usize];
            let pb = mesh.nodes[b as usize];
            let idx = (corner_count + extra_nodes.len()) as u32;
            extra_nodes.push([
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ]);
            idx
        })
    };
    let mut face_parents: HashMap<[u32; 3], [usize; 2]> = HashMap::with_capacity(mesh.tets.len() * 2);
    for (i, t) in mesh.tets.iter().enumerate() {
        let elem_id = i + 1;
        let domain = mesh.tet_domain.get(i).copied().unwrap_or(0);
        if use_p2 {
            // Ensure positive Jacobian orientation for Elmer 510 quadratic tets:
            // [v0, v1, v2, v3, mid(0,1), mid(1,2), mid(2,0), mid(0,3), mid(1,3), mid(2,3)]
            let p0 = mesh.nodes[t[0] as usize];
            let p1 = mesh.nodes[t[1] as usize];
            let p2 = mesh.nodes[t[2] as usize];
            let p3 = mesh.nodes[t[3] as usize];
            let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let c = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
            let vol6 = (a[1] * b[2] - a[2] * b[1]) * c[0]
                + (a[2] * b[0] - a[0] * b[2]) * c[1]
                + (a[0] * b[1] - a[1] * b[0]) * c[2];
            let [v0, v1, v2, v3] = if vol6 < 0.0 {
                [t[0], t[2], t[1], t[3]]
            } else {
                *t
            };
            let m01 = get_or_create_mid(v0, v1);
            let m12 = get_or_create_mid(v1, v2);
            let m20 = get_or_create_mid(v2, v0);
            let m03 = get_or_create_mid(v0, v3);
            let m13 = get_or_create_mid(v1, v3);
            let m23 = get_or_create_mid(v2, v3);
            bulk.push_str(&format!(
                "{} {} 510 {} {} {} {} {} {} {} {} {} {}\n",
                elem_id,
                domain + 1,
                v0 + 1,
                v1 + 1,
                v2 + 1,
                v3 + 1,
                m01 + 1,
                m12 + 1,
                m20 + 1,
                m03 + 1,
                m13 + 1,
                m23 + 1
            ));
        } else {
            bulk.push_str(&format!(
                "{} {} 504 {} {} {} {}\n",
                elem_id,
                domain + 1,
                t[0] + 1,
                t[1] + 1,
                t[2] + 1,
                t[3] + 1
            ));
        }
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
    let mut boundary = String::with_capacity(mesh.boundary_faces.len() * if use_p2 { 88 } else { 64 });
    for (i, f) in mesh.boundary_faces.iter().enumerate() {
        let key = face_of(f.tri);
        let parents = face_parents.get(&key).copied().unwrap_or([0, 0]);
        if use_p2 {
            let [t0, t1, t2] = f.tri;
            let m01 = get_or_create_mid(t0, t1);
            let m12 = get_or_create_mid(t1, t2);
            let m20 = get_or_create_mid(t2, t0);
            boundary.push_str(&format!(
                "{} {} {} {} 306 {} {} {} {} {} {}\n",
                mesh.tets.len() as u64 + i as u64 + 1,
                mortar_plan.face_boundary_ids[i],
                parents[0],
                parents[1],
                t0 + 1,
                t1 + 1,
                t2 + 1,
                m01 + 1,
                m12 + 1,
                m20 + 1
            ));
        } else {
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
    }
    let n_bulk = mesh.tets.len();
    let n_bnd = mesh.boundary_faces.len();
    let total_nodes = corner_count + extra_nodes.len();
    let mut nodes = String::with_capacity(total_nodes * 48);
    for (i, p) in mesh.nodes.iter().enumerate() {
        nodes.push_str(&format!(
            "{} -1 {} {} {}\n",
            i + 1,
            fmt(p[0]),
            fmt(p[1]),
            fmt(p[2])
        ));
    }
    for (i, p) in extra_nodes.iter().enumerate() {
        nodes.push_str(&format!(
            "{} -1 {} {} {}\n",
            corner_count + i + 1,
            fmt(p[0]),
            fmt(p[1]),
            fmt(p[2])
        ));
    }
    let mut used_mesh_names: std::collections::HashSet<String> = mortar_plan
        .extra_names
        .iter()
        .map(|(_, name)| name.clone())
        .collect();
    let mut named = String::from("! ----- names for bodies -----\n");
    for (i, d) in mesh.domains.iter().enumerate() {
        let safe = alloc_unique_elmer_mesh_name(&mut used_mesh_names, &d.name, &format!("body_{}", i + 1));
        named.push_str(&format!("$ {safe} = {}\n", i + 1));
    }
    named.push_str("! ----- names for boundaries -----\n");
    for b in &mesh.boundaries {
        let safe = alloc_unique_elmer_mesh_name(&mut used_mesh_names, &b.name, &format!("boundary_{}", b.id));
        named.push_str(&format!("$ {safe} = {}\n", b.id));
    }
    for (bid, name) in &mortar_plan.extra_names {
        named.push_str(&format!("$ {name} = {bid}\n"));
    }
    let (bulk_code, bnd_code) = if use_p2 { (510, 306) } else { (504, 303) };
    let header = if n_bnd > 0 {
        format!(
            "{total_nodes} {n_bulk} {n_bnd}\n2\n{bulk_code} {n_bulk}\n{bnd_code} {n_bnd}\n"
        )
    } else {
        format!("{total_nodes} {n_bulk} 0\n1\n{bulk_code} {n_bulk}\n")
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
        Expr::Neg(inner) | Expr::Not(inner) => uses_spatial_coords(inner),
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
const MAX_MATC_EXPR_DEPTH: usize = 128;

pub fn expr_to_matc(ast: &Expr, params: &HashMap<String, f64>) -> Result<String, String> {
    expr_to_matc_inner(ast, params, 0)
}

fn expr_to_matc_inner(
    ast: &Expr,
    params: &HashMap<String, f64>,
    depth: usize,
) -> Result<String, String> {
    if depth > MAX_MATC_EXPR_DEPTH {
        return Err(format!("MATC 表达式嵌套深度超过上限 ({MAX_MATC_EXPR_DEPTH})"));
    }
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
        Expr::Neg(inner) => Ok(format!("(-({}))", expr_to_matc_inner(inner, params, depth + 1)?)),
        Expr::Not(_) => Err("MATC 空间表达式暂不支持逻辑非运算符 (!)".to_owned()),
        Expr::Bin(op, a, b) => {
            let ma = expr_to_matc_inner(a, params, depth + 1)?;
            let mb = expr_to_matc_inner(b, params, depth + 1)?;
            let out = match op {
                BinOp::Add => format!("({ma} + {mb})"),
                BinOp::Sub => format!("({ma} - {mb})"),
                BinOp::Mul => format!("({ma} * {mb})"),
                BinOp::Div => format!("({ma} / {mb})"),
                BinOp::Pow => format!("({ma} ^ {mb})"),
                BinOp::Rem => return Err("MATC 空间表达式暂不支持取余运算 (%)".to_owned()),
                BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::Eq
                | BinOp::Ne
                | BinOp::And
                | BinOp::Or => {
                    return Err("MATC 空间表达式暂不支持关系/逻辑运算符".to_owned())
                }
            };
            Ok(out)
        }
        Expr::Call(name, args) => {
            let mut margs = Vec::with_capacity(args.len());
            for a in args {
                margs.push(expr_to_matc_inner(a, params, depth + 1)?);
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

/// Evaluate an optional temperature-dependent material coefficient (allows any finite real,
/// including 0 for constant properties and negative slopes matching `MaterialDef::eval_*`).
fn eval_temp_coeff(
    mat_name: &str,
    prop_label: &str,
    expr_str: &str,
    params: &HashMap<String, f64>,
) -> Result<f64, String> {
    let trimmed = expr_str.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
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
    if !val.is_finite() {
        return Err(format!(
            "材料「{mat_name}」的{prop_label}必须为有限数值（当前为 {val}）"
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


mod builder;
mod runner;
#[allow(unused_imports)]
use builder::*;
#[allow(unused_imports)]
pub use runner::{
    detect_elmer_non_convergence, find_all_pvtus, find_latest_vtu, parse_elmer_line,
    parse_elmer_scalar_results, read_vtu_scalar, read_vtu_vector3, spawn_elmer_solver,
    spawn_elmer_solver_with_mpi_tools, ElmerLine,
};
pub use runner::{compute_elmer_transient_output_times, summarize_elmer_transient_schedule};
#[cfg(test)]
#[allow(unused_imports)]
use runner::*;

#[cfg(test)]
mod tests;
