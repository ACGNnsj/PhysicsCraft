//! Native OpenFOAM external CFD backend:
//! - Converts PhysicsCraft `MeshData` tetrahedra into valid OpenFOAM `constant/polyMesh`
//!   (`points`, `faces`, `owner`, `neighbour`, `boundary`) with upper-triangular internal
//!   face ordering and verified owner->neighbour / outward boundary face orientations.
//! - Exports complete OpenFOAM case directories (`0/`, `constant/`, `system/`) for:
//!   - `LaminarFlow` (`simpleFoam` steady / `pimpleFoam` transient)
//!   - `ConjugateHeatTransfer` single-region fluid thermal CFD
//!     (`buoyantBoussinesqSimpleFoam` steady / `buoyantBoussinesqPimpleFoam` transient)
//!   - Turbulence models: Laminar, `kOmegaSST`, and `kEpsilon`
//! - Runs OpenFOAM solvers in the background with live time-step/residual progress,
//!   clean cancellation (joining pipe reader threads), and ASCII field readback (`U`, `p`, `T`).

use crate::expr;
use crate::fem::{CaseSolution, ConvergencePoint, FieldResult, SolveStats, SolverMsg, CANCELLED_MSG};
use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{
    FluidBcKind, HeatBcKind, PhysicsKind, Project, StudyKind, TimeStepperKind,
};
use glam::DVec3;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpenFoamTurbulence {
    #[default]
    Laminar,
    KOmegaSst,
    KEpsilon,
}

impl OpenFoamTurbulence {
    pub const ALL: [OpenFoamTurbulence; 3] = [
        OpenFoamTurbulence::Laminar,
        OpenFoamTurbulence::KOmegaSst,
        OpenFoamTurbulence::KEpsilon,
    ];

    pub fn label(self) -> &'static str {
        match self {
            OpenFoamTurbulence::Laminar => "层流 (laminar)",
            OpenFoamTurbulence::KOmegaSst => "RAS k-ω SST",
            OpenFoamTurbulence::KEpsilon => "RAS k-ε",
        }
    }

    pub fn ras_model_name(self) -> Option<&'static str> {
        match self {
            OpenFoamTurbulence::Laminar => None,
            OpenFoamTurbulence::KOmegaSst => Some("kOmegaSST"),
            OpenFoamTurbulence::KEpsilon => Some("kEpsilon"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct OpenFoamOptions {
    pub turbulence: OpenFoamTurbulence,
    pub max_iterations: u32,
    pub bin_dir_override: String,
}

impl Default for OpenFoamOptions {
    fn default() -> Self {
        Self {
            turbulence: OpenFoamTurbulence::Laminar,
            max_iterations: 400,
            bin_dir_override: String::new(),
        }
    }
}

/// Select the OpenFOAM solver executable name for the project's physics & study.
pub fn openfoam_solver_name(physics: PhysicsKind, study: StudyKind) -> Result<&'static str, String> {
    match (physics, study) {
        (PhysicsKind::LaminarFlow, StudyKind::Stationary) => Ok("simpleFoam"),
        (PhysicsKind::LaminarFlow, StudyKind::Transient) => Ok("pimpleFoam"),
        (PhysicsKind::ConjugateHeatTransfer, StudyKind::Stationary) => {
            Ok("buoyantBoussinesqSimpleFoam")
        }
        (PhysicsKind::ConjugateHeatTransfer, StudyKind::Transient) => {
            Ok("buoyantBoussinesqPimpleFoam")
        }
        _ => {
            let alts = crate::external::supporting_backends_for(
                physics,
                study,
                Some(crate::external::ExternalBackend::OpenFoam),
            );
            Err(crate::external::format_unsupported_error(
                crate::external::ExternalBackend::OpenFoam,
                &format!(
                    "「{} / {}」组合（支持层流或流体共轭传热的稳态/瞬态求解）",
                    physics.label(),
                    study.label()
                ),
                &alts,
            ))
        }
    }
}

fn absolutize_exe(p: &Path) -> String {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::fs::canonicalize(p)
            .or_else(|_| std::env::current_dir().map(|cwd| cwd.join(p)))
            .unwrap_or_else(|_| p.to_path_buf())
    };
    abs.to_string_lossy().into_owned()
}

/// Locate an OpenFOAM solver binary from an optional override (executable or bin directory) or `PATH`.
pub fn find_openfoam_solver(solver_name: &str, override_path: &str) -> Result<String, String> {
    let exe_name = if cfg!(windows) {
        format!("{solver_name}.exe")
    } else {
        solver_name.to_owned()
    };
    let trimmed = override_path.trim();
    if !trimmed.is_empty() {
        let p = Path::new(trimmed);
        if p.is_file() {
            return Ok(absolutize_exe(p));
        }
        if p.is_dir() {
            for candidate in [p.join(&exe_name), p.join("bin").join(&exe_name)] {
                if candidate.is_file() {
                    return Ok(absolutize_exe(&candidate));
                }
            }
            return Err(format!(
                "指定目录中未找到 OpenFOAM 求解器 {exe_name}: {trimmed}"
            ));
        }
        return Err(format!("指定的 OpenFOAM 路径不存在: {trimmed}"));
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let full = dir.join(&exe_name);
            if full.is_file() {
                return Ok(absolutize_exe(&full));
            }
        }
    }

    if let Some(common) = crate::toolchain::find_openfoam_in_common_dirs(&exe_name) {
        return Ok(common);
    }
    Err(format!(
        "未在系统 PATH 中找到 OpenFOAM 求解器 ({exe_name})，请先 source OpenFOAM 环境或在下方指定 bin 目录。"
    ))
}

/// Validate project compatibility with OpenFOAM export.
pub fn validate_openfoam_project(project: &Project) -> Result<(), String> {
    crate::external::validate_external_backend_preflight(crate::external::ExternalBackend::OpenFoam, project)?;
    use crate::external::{format_unsupported_error, ExternalBackend};
    let _ = openfoam_solver_name(project.physics.kind, project.study.kind)?;
    if project.study.kind == StudyKind::Transient {
        if project.study.adaptive_time_step {
            return Err(format_unsupported_error(
                ExternalBackend::OpenFoam,
                "瞬态自适应时间步（当前导出使用固定时间步长，也可关闭「自适应时间步」）",
                &["内置求解器"],
            ));
        }
        if project.study.time_stepper != TimeStepperKind::Bdf1 {
            let mut alts = vec!["内置求解器"];
            if project.physics.kind == PhysicsKind::ConjugateHeatTransfer
                && project.study.time_stepper == TimeStepperKind::Bdf2
            {
                alts.push(ExternalBackend::Elmer.label());
            }
            return Err(format_unsupported_error(
                ExternalBackend::OpenFoam,
                &format!(
                    "瞬态「{}」时间积分格式（当前使用一阶隐式 Euler / BDF1，也可切换为 BDF1）",
                    project.study.time_stepper.label()
                ),
                &alts,
            ));
        }
    }
    Ok(())
}

fn eval_f64(expr_str: &str, params: &HashMap<String, f64>, label: &str) -> Result<f64, String> {
    let v = expr::eval(expr_str.trim(), params)
        .map_err(|e| format!("OpenFOAM 导出参数「{label}」求值失败 ('{expr_str}'): {e}"))?;
    if !v.is_finite() {
        return Err(format!("OpenFOAM 导出参数「{label}」不是有限数值: {v}"));
    }
    Ok(v)
}

fn foam_header(class: &str, location: &str, object: &str) -> String {
    format!(
        "FoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       {class};\n    location    \"{location}\";\n    object      {object};\n}}\n// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )
}

fn sorted3(a: u32, b: u32, c: u32) -> [u32; 3] {
    let mut v = [a, b, c];
    v.sort_unstable();
    v
}

#[derive(Clone, Debug)]
pub struct PolyMeshPatch {
    pub name: String,
    pub boundary_id: Option<u32>,
    pub patch_type: &'static str,
    pub bc_kind: Option<FluidBcKind>,
    pub start_face: usize,
    pub n_faces: usize,
    /// Per-face normal distance Δn_i = |(f_i - C_owner) · n_hat_i| [m] in patch face order.
    pub face_normal_dists: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct PolyMeshFiles {
    pub points: String,
    pub faces: String,
    pub owner: String,
    pub neighbour: String,
    pub boundary: String,
    pub patches: Vec<PolyMeshPatch>,
    pub n_cells: usize,
    pub n_internal_faces: usize,
}

/// Convert tetrahedral `MeshData` into OpenFOAM `constant/polyMesh` ASCII files.
pub fn build_polymesh(mesh: &MeshData, project: &Project) -> Result<PolyMeshFiles, String> {
    let n_nodes = mesh.nodes.len();
    let n_cells = mesh.tets.len();
    if n_nodes == 0 || n_cells == 0 {
        return Err("网格为空，无法导出 OpenFOAM polyMesh".to_owned());
    }

    let mut centroids = Vec::with_capacity(n_cells);
    for &t in &mesh.tets {
        let c = (DVec3::from_array(mesh.nodes[t[0] as usize])
            + DVec3::from_array(mesh.nodes[t[1] as usize])
            + DVec3::from_array(mesh.nodes[t[2] as usize])
            + DVec3::from_array(mesh.nodes[t[3] as usize]))
            * 0.25;
        centroids.push(c);
    }

    let mut bnd_lookup: HashMap<[u32; 3], u32> = HashMap::with_capacity(mesh.boundary_faces.len());
    for bf in &mesh.boundary_faces {
        bnd_lookup.insert(sorted3(bf.tri[0], bf.tri[1], bf.tri[2]), bf.boundary_id);
    }

    let mut face_map: HashMap<[u32; 3], Vec<(usize, [u32; 3])>> = HashMap::with_capacity(n_cells * 2);
    for (ci, &t) in mesh.tets.iter().enumerate() {
        let local_faces = [
            [t[0], t[1], t[2]],
            [t[0], t[3], t[1]],
            [t[1], t[3], t[2]],
            [t[2], t[3], t[0]],
        ];
        for f in local_faces {
            face_map.entry(sorted3(f[0], f[1], f[2])).or_default().push((ci, f));
        }
    }

    let mut internal: Vec<(usize, usize, [u32; 3])> = Vec::new();
    let mut boundary_groups: BTreeMap<Option<u32>, Vec<(usize, [u32; 3])>> = BTreeMap::new();

    for (key, inc) in face_map {
        match inc.len() {
            2 => {
                let (c0, f0) = inc[0];
                let (c1, _) = inc[1];
                let (ow, nb) = if c0 < c1 { (c0, c1) } else { (c1, c0) };
                let tri = orient_face_toward(&mesh.nodes, f0, centroids[nb] - centroids[ow]);
                internal.push((ow, nb, tri));
            }
            1 => {
                let (ow, f0) = inc[0];
                let fc = (DVec3::from_array(mesh.nodes[f0[0] as usize])
                    + DVec3::from_array(mesh.nodes[f0[1] as usize])
                    + DVec3::from_array(mesh.nodes[f0[2] as usize]))
                    / 3.0;
                let tri = orient_face_toward(&mesh.nodes, f0, fc - centroids[ow]);
                let bid = bnd_lookup.get(&key).copied();
                boundary_groups.entry(bid).or_default().push((ow, tri));
            }
            other => {
                return Err(format!(
                    "非流形网格面（被 {other} 个四面体共享），无法导出 OpenFOAM polyMesh"
                ));
            }
        }
    }

    internal.sort_unstable_by_key(|&(ow, nb, _)| (ow, nb));

    let n_internal_faces = internal.len();
    let mut all_faces: Vec<[u32; 3]> = Vec::with_capacity(n_internal_faces + mesh.boundary_faces.len());
    let mut owners: Vec<usize> = Vec::with_capacity(all_faces.capacity());
    let mut neighbours: Vec<usize> = Vec::with_capacity(n_internal_faces);

    for (ow, nb, tri) in internal {
        all_faces.push(tri);
        owners.push(ow);
        neighbours.push(nb);
    }

    let mut patches: Vec<PolyMeshPatch> = Vec::new();
    for (bid_opt, mut bfaces) in boundary_groups {
        bfaces.sort_unstable_by_key(|&(ow, _)| ow);
        let start_face = all_faces.len();
        let n_faces = bfaces.len();
        let mut face_normal_dists = Vec::with_capacity(n_faces);
        for (ow, tri) in bfaces {
            let p0 = DVec3::from_array(mesh.nodes[tri[0] as usize]);
            let p1 = DVec3::from_array(mesh.nodes[tri[1] as usize]);
            let p2 = DVec3::from_array(mesh.nodes[tri[2] as usize]);
            let fc = (p0 + p1 + p2) / 3.0;
            let n_vec = (p1 - p0).cross(p2 - p0);
            let n_len = n_vec.length();
            let delta_n = if n_len > 1e-30 {
                ((fc - centroids[ow]).dot(n_vec / n_len)).abs().max(1e-12)
            } else {
                (fc - centroids[ow]).length().max(1e-12)
            };
            face_normal_dists.push(delta_n);
            all_faces.push(tri);
            owners.push(ow);
        }
        let (name, patch_type, bc_kind) = match bid_opt {
            Some(bid) => {
                let kind = project
                    .physics
                    .fluid
                    .boundaries
                    .iter()
                    .find(|b| b.boundary == bid)
                    .map(|b| b.kind);
                let ptype = match kind {
                    Some(FluidBcKind::Inlet | FluidBcKind::Outlet) => "patch",
                    Some(FluidBcKind::Symmetry) => "symmetry",
                    Some(FluidBcKind::Wall) | None => "wall",
                };
                (format!("patch_{bid}"), ptype, kind)
            }
            None => ("defaultWalls".to_owned(), "wall", Some(FluidBcKind::Wall)),
        };
        patches.push(PolyMeshPatch {
            name,
            boundary_id: bid_opt,
            patch_type,
            bc_kind,
            start_face,
            n_faces,
            face_normal_dists,
        });
    }

    let n_faces_total = all_faces.len();

    let mut points = foam_header("vectorField", "constant/polyMesh", "points");
    let _ = writeln!(points, "{n_nodes}\n(");
    for p in &mesh.nodes {
        let _ = writeln!(points, "({:.12e} {:.12e} {:.12e})", p[0], p[1], p[2]);
    }
    points.push_str(")\n");

    let mut faces = foam_header("faceList", "constant/polyMesh", "faces");
    let _ = writeln!(faces, "{n_faces_total}\n(");
    for f in &all_faces {
        let _ = writeln!(faces, "3({} {} {})", f[0], f[1], f[2]);
    }
    faces.push_str(")\n");

    let mut owner = foam_header("labelList", "constant/polyMesh", "owner");
    let _ = writeln!(owner, "{n_faces_total}\n(");
    for ow in &owners {
        let _ = writeln!(owner, "{ow}");
    }
    owner.push_str(")\n");

    let mut neighbour = foam_header("labelList", "constant/polyMesh", "neighbour");
    let _ = writeln!(neighbour, "{n_internal_faces}\n(");
    for nb in &neighbours {
        let _ = writeln!(neighbour, "{nb}");
    }
    neighbour.push_str(")\n");

    let mut boundary = foam_header("polyBoundaryMesh", "constant/polyMesh", "boundary");
    let _ = writeln!(boundary, "{}\n(", patches.len());
    for patch in &patches {
        let _ = writeln!(
            boundary,
            "    {}\n    {{\n        type            {};\n        nFaces          {};\n        startFace       {};\n    }}",
            patch.name, patch.patch_type, patch.n_faces, patch.start_face
        );
    }
    boundary.push_str(")\n");

    Ok(PolyMeshFiles {
        points,
        faces,
        owner,
        neighbour,
        boundary,
        patches,
        n_cells,
        n_internal_faces,
    })
}

fn orient_face_toward(nodes: &[[f64; 3]], tri: [u32; 3], target_dir: DVec3) -> [u32; 3] {
    let p0 = DVec3::from_array(nodes[tri[0] as usize]);
    let p1 = DVec3::from_array(nodes[tri[1] as usize]);
    let p2 = DVec3::from_array(nodes[tri[2] as usize]);
    let n = (p1 - p0).cross(p2 - p0);
    if n.dot(target_dir) < 0.0 {
        [tri[0], tri[2], tri[1]]
    } else {
        tri
    }
}

fn resolve_fluid_properties(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
) -> Result<(f64, f64, f64, f64, f64, f64), String> {
    let max_mat = project.materials.len().saturating_sub(1);
    let mut distinct_mat: Option<usize> = None;
    for d in &mesh.domains {
        let m_idx = project
            .geometry
            .get(d.index)
            .map(|f| f.material)
            .unwrap_or(d.material)
            .min(max_mat);
        if let Some(prev) = distinct_mat {
            if prev != m_idx {
                return Err(
                    "OpenFOAM 单区求解器暂不支持多流体域使用不同材料；请统一所有流体域材料，或使用内置求解器 / Elmer。"
                        .to_owned(),
                );
            }
        } else {
            distinct_mat = Some(m_idx);
        }
    }
    let fluid_dom = project.physics.fluid.fluid_domains.first().copied().unwrap_or(0);
    let mat_idx = distinct_mat.unwrap_or_else(|| {
        project
            .geometry
            .get(fluid_dom)
            .map(|f| f.material)
            .unwrap_or(0)
            .min(max_mat)
    });
    let mat = project
        .materials
        .get(mat_idx)
        .ok_or_else(|| "未找到流体域材料定义".to_owned())?;
    let rho = eval_f64(&mat.rho, params, &format!("{} 密度 ρ", mat.name))?;
    let mu = eval_f64(&mat.mu, params, &format!("{} 动力粘度 μ", mat.name))?;
    if rho <= 0.0 || mu <= 0.0 {
        return Err(format!(
            "流体材料「{}」密度与动力粘度必须为正数 (ρ={rho}, μ={mu})",
            mat.name
        ));
    }
    let nu = mu / rho;
    let cp = eval_f64(&mat.cp, params, &format!("{} 比热容 Cp", mat.name))?.max(1.0);
    let k = eval_f64(&mat.k, params, &format!("{} 导热系数 k", mat.name))?.max(1e-6);
    let beta = if mat.thermal_expansion.trim().is_empty() {
        3e-4
    } else {
        eval_f64(&mat.thermal_expansion, params, &format!("{} 热膨胀系数 β", mat.name))?.max(0.0)
    };
    Ok((rho, mu, nu, cp, k, beta))
}

fn expr_uses_spatial_coords(ast: &crate::expr::Expr) -> bool {
    match ast {
        crate::expr::Expr::Num(_) => false,
        crate::expr::Expr::Var(name) => matches!(name.as_str(), "x" | "y" | "z"),
        crate::expr::Expr::Neg(inner) | crate::expr::Expr::Not(inner) => expr_uses_spatial_coords(inner),
        crate::expr::Expr::Bin(_, a, b) => {
            expr_uses_spatial_coords(a) || expr_uses_spatial_coords(b)
        }
        crate::expr::Expr::Call(_, args) => args.iter().any(expr_uses_spatial_coords),
    }
}

fn resolve_uniform_domain_sources(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
) -> Result<([f64; 3], f64), String> {
    let mut uniform_f: Option<[f64; 3]> = None;
    let mut uniform_q: Option<f64> = None;
    for d in &mesh.domains {
        let dom = d.index;
        let f_raw = project.domain_condition_expr(PhysicsKind::LaminarFlow, dom);
        let f_parts = crate::fem::split_vec3_expr(f_raw, &format!("域 #{} 流体体积力", dom + 1))?;
        let mut f_vec = [0.0f64; 3];
        for (axis, part) in f_parts.iter().enumerate() {
            let ast = crate::expr::parse(part).map_err(|_| {
                format!(
                    "OpenFOAM 导出暂不支持空间分布流体域体积力（域 #{} = '{f_raw}'）；请改用常量体积力或内置求解器。",
                    dom + 1
                )
            })?;
            if expr_uses_spatial_coords(&ast) {
                return Err(format!(
                    "OpenFOAM 导出暂不支持空间分布流体域体积力（域 #{} = '{f_raw}'）；请改用常量体积力或内置求解器。",
                    dom + 1
                ));
            }
            let val = eval_f64(part, params, "").map_err(|_| {
                format!(
                    "OpenFOAM 导出暂不支持空间分布流体域体积力（域 #{} = '{f_raw}'）；请改用常量体积力或内置求解器。",
                    dom + 1
                )
            })?;
            f_vec[axis] = val;
        }
        match uniform_f {
            None => uniform_f = Some(f_vec),
            Some(prev) => {
                if (0..3).any(|k| (prev[k] - f_vec[k]).abs() > 1e-12) {
                    return Err(format!(
                        "OpenFOAM 单区导出暂不支持多流体域设置不同体积力（域 #{} = '{f_raw}'）；请统一体积力或使用内置求解器。",
                        dom + 1
                    ));
                }
            }
        }
        if project.physics.kind == PhysicsKind::ConjugateHeatTransfer {
            let q_raw = project.domain_condition_expr(PhysicsKind::HeatTransfer, dom);
            let q_val = if q_raw.trim().is_empty() {
                0.0
            } else {
                let ast = crate::expr::parse(q_raw).map_err(|_| {
                    format!(
                        "OpenFOAM Boussinesq 导出暂不支持空间分布体积热源（域 #{} = '{q_raw}'）；请改用常量热源或内置求解器/Elmer。",
                        dom + 1
                    )
                })?;
                if expr_uses_spatial_coords(&ast) {
                    return Err(format!(
                        "OpenFOAM Boussinesq 导出暂不支持空间分布体积热源（域 #{} = '{q_raw}'）；请改用常量热源或内置求解器/Elmer。",
                        dom + 1
                    ));
                }
                eval_f64(q_raw, params, "").map_err(|_| {
                    format!(
                        "OpenFOAM Boussinesq 导出暂不支持空间分布体积热源（域 #{} = '{q_raw}'）；请改用常量热源或内置求解器/Elmer。",
                        dom + 1
                    )
                })?
            };
            match uniform_q {
                None => uniform_q = Some(q_val),
                Some(prev) if (prev - q_val).abs() > 1e-12 => {
                    return Err(format!(
                        "OpenFOAM 单区导出暂不支持多流体域设置不同体积热源（域 #{} = '{q_raw}'）；请统一热源或使用内置求解器/Elmer。",
                        dom + 1
                    ));
                }
                _ => {}
            }
        }
    }
    Ok((uniform_f.unwrap_or([0.0; 3]), uniform_q.unwrap_or(0.0)))
}

fn build_fv_options(body_force: [f64; 3], heat_source: f64, rho: f64, cp: f64) -> Option<String> {
    let has_f = body_force.iter().any(|&v| v.abs() > 1e-15);
    let has_q = heat_source.abs() > 1e-15;
    if !has_f && !has_q {
        return None;
    }
    let mut s = foam_header("dictionary", "system", "fvOptions");
    if has_f {
        let ax = body_force[0] / rho;
        let ay = body_force[1] / rho;
        let az = body_force[2] / rho;
        let _ = writeln!(
            s,
            "bodyForceSource
{{
    type            vectorSemiImplicitSource;
    active          true;
    selectionMode   all;
    volumeMode      specific;
    injectionRateSuSp
    {{
        U           (({ax:.8e} {ay:.8e} {az:.8e}) 0);
    }}
}}
"
        );
    }
    if has_q {
        let q_t = heat_source / (rho * cp);
        let _ = writeln!(
            s,
            "heatSource
{{
    type            scalarSemiImplicitSource;
    active          true;
    selectionMode   all;
    volumeMode      specific;
    injectionRateSuSp
    {{
        T           ({q_t:.8e} 0);
    }}
}}"
        );
    }
    Some(s)
}

const OPENFOAM_CASE_MARKER: &str = ".physiccraft_openfoam_case";

/// Remove stale numeric time directories (> 0) ONLY if `case_dir` is already an OpenFOAM case directory.
pub fn clean_old_time_dirs(case_dir: &Path) -> Result<(), String> {
    if !case_dir.is_dir() {
        return Ok(());
    }
    let is_known_case = case_dir.join(OPENFOAM_CASE_MARKER).is_file()
        || (case_dir.join("system").join("controlDict").is_file()
            && case_dir.join("constant").join("polyMesh").is_dir());
    if !is_known_case {
        return Ok(());
    }
    for (_, path) in find_openfoam_time_dirs(case_dir)? {
        std::fs::remove_dir_all(&path)
            .map_err(|e| format!("清理旧 OpenFOAM 时间步目录失败 ({}): {e}", path.display()))?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct OpenFoamCaseSummary {
    pub solver_name: &'static str,
    pub rho: f64,
    pub n_cells: usize,
    pub n_patches: usize,
    pub max_steps: u32,
}

/// Write a complete OpenFOAM case directory (`0/`, `constant/`, `system/`) ready to run.
pub fn write_openfoam_case(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    case_dir: &Path,
    options: &OpenFoamOptions,
) -> Result<OpenFoamCaseSummary, String> {
    validate_openfoam_project(project)?;
    let resolved_project = project.with_resolved_selection_bcs(mesh, params)?;
    let project = &resolved_project;
    let phys = project.physics.kind;
    let study = project.study.kind;
    let solver_name = openfoam_solver_name(phys, study)?;

    // Reject partial fluid_domains subsets (by domain-index membership) for BOTH LaminarFlow and CHT
    if !project.physics.fluid.fluid_domains.is_empty()
        && mesh
            .domains
            .iter()
            .any(|d| !project.physics.fluid.fluid_domains.contains(&d.index))
    {
        return Err(
            "OpenFOAM 导出当前仅支持全部几何域均为流体域；含非流体/固体子域的多域模型请使用内置求解器或 Elmer。"
                .to_owned(),
        );
    }

    let (uniform_body_force, uniform_heat_source) =
        resolve_uniform_domain_sources(project, params, mesh)?;

    let (rho, mu, nu, cp, k_cond, beta) = resolve_fluid_properties(project, params, mesh)?;
    let fv_options = build_fv_options(uniform_body_force, uniform_heat_source, rho, cp);
    let poly = build_polymesh(mesh, project)?;
    let is_cht = phys == PhysicsKind::ConjugateHeatTransfer;
    let is_transient = study == StudyKind::Transient;
    let t_init = if is_cht {
        eval_f64(&project.study.initial_temp, params, "初始温度 T0")?
    } else {
        293.15
    };

    // Validate and build all case files in memory BEFORE touching disk or cleaning old time directories
    let (u_file, p_file, p_rgh_file, t_file, u_ref) =
        build_initial_fields(project, params, &poly.patches, rho, k_cond, is_cht, t_init)?;
    let (control, max_steps) = build_control_dict(
        project,
        params,
        solver_name,
        is_transient,
        options.max_iterations,
    )?;
    let fv_schemes = build_fv_schemes(is_transient, is_cht, options.turbulence);
    let fv_solution = build_fv_solution(is_transient, is_cht, options.turbulence);

    let pr = (mu * cp / k_cond).clamp(1e-3, 1e5);
    let mut transport = foam_header("dictionary", "constant", "transportProperties");
    transport.push_str("transportModel  Newtonian;\n");
    let _ = writeln!(transport, "nu              [0 2 -1 0 0 0 0] {nu:.8e};");
    if is_cht {
        let _ = writeln!(transport, "beta            [0 0 0 -1 0 0 0] {beta:.8e};");
        let _ = writeln!(transport, "TRef            [0 0 0 1 0 0 0] {t_init:.6};");
        let _ = writeln!(transport, "Pr              [0 0 0 0 0 0 0] {pr:.6};");
        transport.push_str("Prt             [0 0 0 0 0 0 0] 0.85;\n");
    }

    let mut turb = foam_header("dictionary", "constant", "turbulenceProperties");
    if let Some(ras_model) = options.turbulence.ras_model_name() {
        let _ = writeln!(
            turb,
            "simulationType  RAS;\n\nRAS\n{{\n    RASModel        {ras_model};\n    turbulence      on;\n    printCoeffs     on;\n}}"
        );
    } else {
        turb.push_str("simulationType  laminar;\n");
    }

    // Refuse to overwrite or mark an existing non-empty directory that is not already an OpenFOAM case
    if case_dir.is_dir() {
        let is_known_case = case_dir.join(OPENFOAM_CASE_MARKER).is_file()
            || (case_dir.join("system").join("controlDict").is_file()
                && case_dir.join("constant").join("polyMesh").is_dir());
        let has_entries = std::fs::read_dir(case_dir)
            .map_err(|e| format!("读取目标目录失败 ({}): {e}", case_dir.display()))?
            .next()
            .is_some();
        if has_entries && !is_known_case {
            return Err(format!(
                "目标目录 {} 已存在且非空（并非 PhysicsCraft/OpenFOAM 案例目录）；为避免覆盖或误删无关文件，请指定空目录或新建子目录。",
                case_dir.display()
            ));
        }
    }

    // Stage all replacement files in a sibling temporary directory first so any I/O failure
    // leaves an existing case directory completely intact.
    let parent_dir = case_dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent_dir)
        .map_err(|e| format!("创建 OpenFOAM 父目录失败 ({}): {e}", parent_dir.display()))?;
    let base_name = case_dir.file_name().and_then(|n| n.to_str()).unwrap_or("openfoam_case");
    struct StageGuard(PathBuf);
    impl Drop for StageGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let stage_guard = StageGuard(parent_dir.join(format!(
        ".{base_name}.stage_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    )));
    let stage_dir = &stage_guard.0;
    let populate_stage = || -> Result<(), String> {
        let dir_0 = stage_dir.join("0");
        let dir_const = stage_dir.join("constant");
        let dir_poly = dir_const.join("polyMesh");
        let dir_sys = stage_dir.join("system");
        for d in [&dir_0, &dir_const, &dir_poly, &dir_sys] {
            std::fs::create_dir_all(d)
                .map_err(|e| format!("创建 OpenFOAM 暂存目录失败 ({}): {e}", d.display()))?;
        }
        write_file(&stage_dir.join(OPENFOAM_CASE_MARKER), "physiccraft-openfoam\n")?;
        write_file(&dir_poly.join("points"), &poly.points)?;
        write_file(&dir_poly.join("faces"), &poly.faces)?;
        write_file(&dir_poly.join("owner"), &poly.owner)?;
        write_file(&dir_poly.join("neighbour"), &poly.neighbour)?;
        write_file(&dir_poly.join("boundary"), &poly.boundary)?;

        write_file(&dir_0.join("U"), &u_file)?;
        write_file(&dir_0.join("p"), &p_file)?;
        if is_cht {
            write_file(&dir_0.join("p_rgh"), &p_rgh_file)?;
            write_file(&dir_0.join("T"), &t_file)?;
            write_alphat_field(&dir_0, &poly.patches, options.turbulence)?;
        }
        if let Some(ras_model) = options.turbulence.ras_model_name() {
            write_turbulence_fields(&dir_0, &poly.patches, u_ref, nu, ras_model)?;
        }
        write_file(&dir_const.join("transportProperties"), &transport)?;
        write_file(&dir_const.join("turbulenceProperties"), &turb)?;
        if is_cht {
            let mut g_file = foam_header("uniformDimensionedVectorField", "constant", "g");
            // When thermal expansion beta == 0, Boussinesq buoyancy vanishes identically;
            // setting g = (0 0 0) avoids needless hydrostatic gh shifts that inject roundoff
            // into p_rgh on stagnant pure-conduction cavities.
            let g_vec = if beta.abs() <= 1e-15 { "(0 0 0)" } else { "(0 0 -9.81)" };
            let _ = writeln!(g_file, "dimensions      [0 1 -2 0 0 0 0];\nvalue           {g_vec};");
            write_file(&dir_const.join("g"), &g_file)?;
        }
        write_file(&dir_sys.join("controlDict"), &control)?;
        write_file(&dir_sys.join("fvSchemes"), &fv_schemes)?;
        write_file(&dir_sys.join("fvSolution"), &fv_solution)?;
        if let Some(ref fvo) = fv_options {
            write_file(&dir_sys.join("fvOptions"), fvo)?;
        }
        Ok(())
    };
    populate_stage()?;

    // All staged files succeeded; now clean old time directories & unmanaged case dirs and swap in staged dirs.
    clean_old_time_dirs(case_dir)?;
    std::fs::create_dir_all(case_dir)
        .map_err(|e| format!("创建 OpenFOAM 目录失败 ({}): {e}", case_dir.display()))?;
    for sub in ["0", "constant", "system"] {
        let dst = case_dir.join(sub);
        if dst.exists() {
            std::fs::remove_dir_all(&dst)
                .map_err(|e| format!("替换旧 OpenFOAM 子目录失败 ({}): {e}", dst.display()))?;
        }
        std::fs::rename(stage_dir.join(sub), &dst)
            .map_err(|e| format!("提交 OpenFOAM 子目录失败 ({}): {e}", dst.display()))?;
    }
    let marker_dst = case_dir.join(OPENFOAM_CASE_MARKER);
    if marker_dst.exists() {
        let _ = std::fs::remove_file(&marker_dst);
    }
    std::fs::rename(stage_dir.join(OPENFOAM_CASE_MARKER), &marker_dst)
        .map_err(|e| format!("提交 OpenFOAM 标记文件失败 ({}): {e}", marker_dst.display()))?;

    Ok(OpenFoamCaseSummary {
        solver_name,
        rho,
        n_cells: poly.n_cells,
        n_patches: poly.patches.len(),
        max_steps,
    })
}

fn write_file(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("写入 OpenFOAM 文件失败 ({}): {e}", path.display()))
}

fn build_initial_fields(
    project: &Project,
    params: &HashMap<String, f64>,
    patches: &[PolyMeshPatch],
    rho: f64,
    k_cond: f64,
    is_cht: bool,
    t_init: f64,
) -> Result<(String, String, String, String, f64), String> {
    let mut u_buf = foam_header("volVectorField", "0", "U");
    u_buf.push_str("dimensions      [0 1 -1 0 0 0 0];\n\ninternalField   uniform (0 0 0);\n\nboundaryField\n{\n");

    let mut p_buf = foam_header("volScalarField", "0", "p");
    p_buf.push_str("dimensions      [0 2 -2 0 0 0 0];\n\ninternalField   uniform 0;\n\nboundaryField\n{\n");

    let mut prgh_buf = foam_header("volScalarField", "0", "p_rgh");
    prgh_buf.push_str("dimensions      [0 2 -2 0 0 0 0];\n\ninternalField   uniform 0;\n\nboundaryField\n{\n");

    let mut t_buf = foam_header("volScalarField", "0", "T");
    let _ = writeln!(
        t_buf,
        "dimensions      [0 0 0 1 0 0 0];\n\ninternalField   uniform {t_init:.6};\n\nboundaryField\n{{"
    );

    let mut u_ref = 1.0_f64;

    for patch in patches {
        let fluid_bc = patch
            .boundary_id
            .and_then(|bid| project.physics.fluid.boundaries.iter().find(|b| b.boundary == bid));
        let heat_bcs: Vec<&crate::model::HeatBc> = patch
            .boundary_id
            .map(|bid| {
                project
                    .physics
                    .heat
                    .boundaries
                    .iter()
                    .filter(|b| b.boundary == bid)
                    .collect()
            })
            .unwrap_or_default();

        match fluid_bc {
            Some(bc) if bc.kind == FluidBcKind::Inlet => {
                let ux = eval_f64(&bc.velocity[0], params, &format!("入口 #{} ux", bc.boundary))?;
                let uy = eval_f64(&bc.velocity[1], params, &format!("入口 #{} uy", bc.boundary))?;
                let uz = eval_f64(&bc.velocity[2], params, &format!("入口 #{} uz", bc.boundary))?;
                let mag = (ux * ux + uy * uy + uz * uz).sqrt();
                if mag > 1e-6 {
                    u_ref = u_ref.max(mag);
                }
                let _ = writeln!(
                    u_buf,
                    "    {}\n    {{\n        type            fixedValue;\n        value           uniform ({ux:.8e} {uy:.8e} {uz:.8e});\n    }}",
                    patch.name
                );
                let _ = writeln!(
                    p_buf,
                    "    {}\n    {{\n        type            zeroGradient;\n    }}",
                    patch.name
                );
                let _ = writeln!(
                    prgh_buf,
                    "    {}\n    {{\n        type            fixedFluxPressure;\n        value           uniform 0;\n    }}",
                    patch.name
                );
            }
            Some(bc) if bc.kind == FluidBcKind::Outlet => {
                let p_pa = eval_f64(&bc.pressure, params, &format!("出口 #{} 压力 p", bc.boundary))?;
                let p_kin = p_pa / rho;
                let _ = writeln!(
                    u_buf,
                    "    {}\n    {{\n        type            zeroGradient;\n    }}",
                    patch.name
                );
                let _ = writeln!(
                    p_buf,
                    "    {}\n    {{\n        type            fixedValue;\n        value           uniform {p_kin:.8e};\n    }}",
                    patch.name
                );
                // Gravity-aware static pressure boundary for p_rgh = p - rhok * (g & h)
                let _ = writeln!(
                    prgh_buf,
                    "    {}\n    {{\n        type            prghPressure;\n        rho             rhok;\n        p               uniform {p_kin:.8e};\n        value           uniform {p_kin:.8e};\n    }}",
                    patch.name
                );
            }
            Some(bc) if bc.kind == FluidBcKind::Symmetry => {
                for buf in [&mut u_buf, &mut p_buf, &mut prgh_buf] {
                    let _ = writeln!(
                        buf,
                        "    {}\n    {{\n        type            symmetry;\n    }}",
                        patch.name
                    );
                }
            }
            _ => {
                let _ = writeln!(
                    u_buf,
                    "    {}\n    {{\n        type            noSlip;\n    }}",
                    patch.name
                );
                let _ = writeln!(
                    p_buf,
                    "    {}\n    {{\n        type            zeroGradient;\n    }}",
                    patch.name
                );
                let _ = writeln!(
                    prgh_buf,
                    "    {}\n    {{\n        type            fixedFluxPressure;\n        value           uniform 0;\n    }}",
                    patch.name
                );
            }
        }

        if is_cht {
            let mut fixed_temp: Option<f64> = None;
            let mut q_total = 0.0_f64;
            let mut has_flux = false;
            let mut h_total = 0.0_f64;
            let mut h_t_inf_sum = 0.0_f64;
            for hbc in &heat_bcs {
                match hbc.kind {
                    HeatBcKind::Temperature => {
                        let tv = eval_f64(&hbc.value, params, &format!("边界 #{} 温度", hbc.boundary))?;
                        if let Some(prev) = fixed_temp {
                            let tol = 1e-9 * (1.0 + prev.abs().max(tv.abs()));
                            if (prev - tv).abs() > tol {
                                return Err(format!(
                                    "OpenFOAM 导出失败：边界 '{}'（#{}）存在冲突的定温条件（{prev} K 与 {tv} K），请移除重复或冲突的温度边界。",
                                    patch.name, hbc.boundary
                                ));
                            }
                        } else {
                            fixed_temp = Some(tv);
                        }
                    }
                    HeatBcKind::HeatFlux => {
                        let qv = eval_f64(&hbc.value, params, &format!("边界 #{} 热通量", hbc.boundary))?;
                        q_total += qv;
                        has_flux = true;
                    }
                    HeatBcKind::Convection => {
                        let hv = eval_f64(&hbc.h, params, &format!("边界 #{} 对流系数 h", hbc.boundary))?;
                        if !hv.is_finite() || hv < 0.0 {
                            return Err(format!(
                                "OpenFOAM 导出边界 #{} 对流系数 h 必须为非负有限数值（当前 {hv}）",
                                hbc.boundary
                            ));
                        }
                        let t_inf = eval_f64(
                            &hbc.t_inf,
                            params,
                            &format!("边界 #{} 环境温度 T∞", hbc.boundary),
                        )?;
                        if !t_inf.is_finite() || t_inf <= 0.0 {
                            return Err(format!(
                                "OpenFOAM 导出边界 #{} 环境温度 T∞ 必须为正的有限开尔文温度（当前 {t_inf} K）",
                                hbc.boundary
                            ));
                        }
                        h_total += hv;
                        h_t_inf_sum += hv * t_inf;
                    }
                }
            }
            if patch.patch_type == "symmetry" {
                if fixed_temp.is_some() || h_total > 0.0 || has_flux {
                    return Err(format!(
                        "OpenFOAM 导出失败：对称边界 '{}'（#{}）不支持叠加显式传热边界条件（对称面在 OpenFOAM 中必须保持 symmetry 约束，请移除该边界上的传热条件或改用壁面）。",
                        patch.name, patch.boundary_id.unwrap_or(0)
                    ));
                }
                let _ = writeln!(
                    t_buf,
                    "    {}\n    {{\n        type            symmetry;\n    }}",
                    patch.name
                );
            } else if let Some(tv) = fixed_temp {
                let _ = writeln!(
                    t_buf,
                    "    {}\n    {{\n        type            fixedValue;\n        value           uniform {tv:.6};\n    }}",
                    patch.name
                );
            } else if h_total > 0.0 {
                // Built-in OpenFOAM `mixed` BC for exact Robin + optional heat-flux condition:
                //   k*(T_f - T_c)/Δn = q - h*(T_f - T_inf)
                // => T_f = w * T_inf + (1 - w) * (T_c + Δn * q/k), w = (h*Δn/k)/(1 + h*Δn/k).
                // Note: uses static laminar `k_cond`; under turbulent RANS (kOmegaSST/kEpsilon),
                // effective wall conductivity k_eff = rho*cp*(alpha + alphat) is not dynamically folded into `valueFraction`.
                let t_inf_eff = h_t_inf_sum / h_total;
                let grad_t = q_total / k_cond;
                let _ = writeln!(
                    t_buf,
                    "    {}\n    {{\n        type            mixed;\n        refValue        uniform {t_inf_eff:.6};\n        refGradient     uniform {grad_t:.8e};\n        valueFraction   nonuniform List<scalar>\n{}\n(",
                    patch.name,
                    patch.face_normal_dists.len()
                );
                for &dn in &patch.face_normal_dists {
                    let bi_local = h_total * dn / k_cond;
                    let w = (bi_local / (1.0 + bi_local)).clamp(0.0, 1.0);
                    let _ = writeln!(t_buf, "{w:.10e}");
                }
                let _ = writeln!(
                    t_buf,
                    ");\n        value           uniform {t_init:.6};\n    }}"
                );
            } else if has_flux {
                let grad_t = q_total / k_cond;
                let _ = writeln!(
                    t_buf,
                    "    {}\n    {{\n        type            fixedGradient;\n        gradient        uniform {grad_t:.8e};\n    }}",
                    patch.name
                );
            } else {
                let t_type = if patch.patch_type == "symmetry" {
                    "symmetry"
                } else {
                    "zeroGradient"
                };
                let _ = writeln!(
                    t_buf,
                    "    {}\n    {{\n        type            {t_type};\n    }}",
                    patch.name
                );
            }
        }
    }

    u_buf.push_str("}\n");
    p_buf.push_str("}\n");
    prgh_buf.push_str("}\n");
    t_buf.push_str("}\n");
    Ok((u_buf, p_buf, prgh_buf, t_buf, u_ref))
}

/// Write `0/alphat` required unconditionally by `buoyantBoussinesqSimpleFoam` / `buoyantBoussinesqPimpleFoam`.
fn write_alphat_field(
    dir_0: &Path,
    patches: &[PolyMeshPatch],
    turb: OpenFoamTurbulence,
) -> Result<(), String> {
    let mut buf = foam_header("volScalarField", "0", "alphat");
    buf.push_str("dimensions      [0 2 -1 0 0 0 0];\n\ninternalField   uniform 0;\n\nboundaryField\n{\n");
    for p in patches {
        let entry = match p.patch_type {
            "symmetry" => "type            symmetry;".to_owned(),
            "wall" if turb != OpenFoamTurbulence::Laminar => {
                "type            alphatJayatillekeWallFunction;\n        Prt             0.85;\n        value           uniform 0;".to_owned()
            }
            _ => "type            calculated;\n        value           uniform 0;".to_owned(),
        };
        let _ = writeln!(buf, "    {}\n    {{\n        {entry}\n    }}", p.name);
    }
    buf.push_str("}\n");
    write_file(&dir_0.join("alphat"), &buf)
}

fn write_turbulence_fields(
    dir_0: &Path,
    patches: &[PolyMeshPatch],
    u_ref: f64,
    nu: f64,
    ras_model: &str,
) -> Result<(), String> {
    let intensity = 0.05_f64;
    let k_init = (1.5 * (u_ref * intensity).powi(2)).max(1e-6);
    let nut_init = (10.0 * nu).max(1e-9);
    let omega_init = (k_init / nut_init).max(1e-3);
    let eps_init = (0.09 * k_init * omega_init).max(1e-6);

    let write_scalar_turb = |name: &str, dims: &str, val: f64, wall_type: &str, is_nut: bool| -> Result<(), String> {
        let mut buf = foam_header("volScalarField", "0", name);
        let _ = writeln!(
            buf,
            "dimensions      {dims};\n\ninternalField   uniform {val:.8e};\n\nboundaryField\n{{"
        );
        for p in patches {
            let entry = if p.patch_type == "symmetry" {
                "type            symmetry;".to_owned()
            } else if p.patch_type == "wall" {
                format!("type            {wall_type};\n        value           uniform {val:.8e};")
            } else if is_nut {
                "type            calculated;\n        value           uniform 0;".to_owned()
            } else if p.bc_kind == Some(FluidBcKind::Outlet) {
                "type            zeroGradient;".to_owned()
            } else {
                format!("type            fixedValue;\n        value           uniform {val:.8e};")
            };
            let _ = writeln!(buf, "    {}\n    {{\n        {entry}\n    }}", p.name);
        }
        buf.push_str("}\n");
        write_file(&dir_0.join(name), &buf)
    };

    write_scalar_turb("k", "[0 2 -2 0 0 0 0]", k_init, "kqRWallFunction", false)?;
    write_scalar_turb("nut", "[0 2 -1 0 0 0 0]", nut_init, "nutkWallFunction", true)?;
    if ras_model == "kOmegaSST" {
        write_scalar_turb("omega", "[0 0 -1 0 0 0 0]", omega_init, "omegaWallFunction", false)?;
    } else {
        write_scalar_turb("epsilon", "[0 2 -3 0 0 0 0]", eps_init, "epsilonWallFunction", false)?;
    }
    Ok(())
}

fn build_control_dict(
    project: &Project,
    params: &HashMap<String, f64>,
    solver_name: &str,
    is_transient: bool,
    max_iter: u32,
) -> Result<(String, u32), String> {
    let (end_time, delta_t, write_interval, max_steps) = if is_transient {
        let dt = eval_f64(&project.study.time_step, params, "时间步长 Δt")?;
        if dt <= 0.0 {
            return Err(format!("瞬态时间步长必须为正数 (Δt={dt})"));
        }
        if project.study.time_steps > 100_000 {
            return Err(format!(
                "瞬态总步数过多（当前 {}，上限 100000），请增大时间步长 Δt 或减少总步数",
                project.study.time_steps
            ));
        }
        let n_steps = project.study.time_steps.max(1);
        let t_end = dt * n_steps as f64;
        if !t_end.is_finite() {
            return Err(format!("瞬态总时长溢出 (Δt={dt}, steps={n_steps})"));
        }
        // Bounded output cadence (~20 snapshots max); OpenFOAM `stopAt endTime` writes the final step.
        let wi = (n_steps / 20).max(1);
        (t_end, dt, wi, n_steps)
    } else {
        let iters = max_iter.clamp(10, 50_000);
        let wi = (iters / 4).max(1);
        (iters as f64, 1.0, wi, iters)
    };

    let mut buf = foam_header("dictionary", "system", "controlDict");
    let _ = writeln!(buf, "application     {solver_name};");
    buf.push_str("startFrom       startTime;\nstartTime       0;\nstopAt          endTime;\n");
    let _ = writeln!(buf, "endTime         {end_time:.8e};");
    let _ = writeln!(buf, "deltaT          {delta_t:.8e};");
    buf.push_str("writeControl    timeStep;\n");
    let _ = writeln!(buf, "writeInterval   {write_interval};");
    buf.push_str("purgeWrite      0;\nwriteFormat     ascii;\nwritePrecision  8;\nwriteCompression off;\ntimeFormat      general;\ntimePrecision   6;\nrunTimeModifiable true;\n");
    Ok((buf, max_steps))
}

fn build_fv_schemes(is_transient: bool, is_cht: bool, turb: OpenFoamTurbulence) -> String {
    let mut buf = foam_header("dictionary", "system", "fvSchemes");
    let ddt = if is_transient { "Euler" } else { "steadyState" };
    let _ = writeln!(buf, "ddtSchemes\n{{\n    default         {ddt};\n}}\n");
    buf.push_str("gradSchemes\n{\n    default         cellLimited Gauss linear 1;\n}\n\ndivSchemes\n{\n    default         none;\n    div(phi,U)      bounded Gauss upwind;\n");
    if is_cht {
        buf.push_str("    div(phi,T)      bounded Gauss upwind;\n");
    }
    if turb == OpenFoamTurbulence::KOmegaSst {
        buf.push_str("    div(phi,k)      bounded Gauss upwind;\n    div(phi,omega)  bounded Gauss upwind;\n");
    } else if turb == OpenFoamTurbulence::KEpsilon {
        buf.push_str("    div(phi,k)      bounded Gauss upwind;\n    div(phi,epsilon) bounded Gauss upwind;\n");
    }
    buf.push_str("    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n\n");
    let non_orth_limit = if is_cht { "0.33" } else { "0.5" };
    let _ = writeln!(
        buf,
        "laplacianSchemes\n{{\n    default         Gauss linear limited {non_orth_limit};\n}}\n\ninterpolationSchemes\n{{\n    default         linear;\n}}\n\nsnGradSchemes\n{{\n    default         limited {non_orth_limit};\n}}"
    );
    if turb == OpenFoamTurbulence::KOmegaSst {
        buf.push_str("\nwallDist\n{\n    method          meshWave;\n}\n");
    }
    buf
}

fn build_fv_solution(is_transient: bool, is_cht: bool, turb: OpenFoamTurbulence) -> String {
    let mut buf = foam_header("dictionary", "system", "fvSolution");
    // Tighten CHT pressure relTol so continuity errors do not amplify div(phi, U)
    // on coarse non-orthogonal tet cavities in buoyantBoussinesqSimpleFoam.
    let p_rel_tol = if is_cht { "0.01" } else { "0.05" };
    let _ = writeln!(
        buf,
        "solvers\n{{\n    \"(p|p_rgh)\"\n    {{\n        solver          PCG;\n        preconditioner  diagonal;\n        tolerance       1e-06;\n        relTol          {p_rel_tol};\n    }}\n    \"(p|p_rgh)Final\"\n    {{\n        solver          PCG;\n        preconditioner  diagonal;\n        tolerance       1e-06;\n        relTol          0;\n    }}\n    \"(U|T|k|omega|epsilon)\"\n    {{\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        tolerance       1e-06;\n        relTol          0.1;\n    }}\n    \"(U|T|k|omega|epsilon)Final\"\n    {{\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        tolerance       1e-06;\n        relTol          0;\n    }}\n}}"
    );
    buf.push('\n');
    if is_transient {
        buf.push_str(
            "PIMPLE\n{\n    nOuterCorrectors 2;\n    nCorrectors     2;\n    nNonOrthogonalCorrectors 1;\n    pRefCell        0;\n    pRefValue       0;\n}\n",
        );
    } else {
        let p_key = if is_cht { "p_rgh" } else { "p" };
        // Standard SIMPLE (`consistent no`) avoids `rAtU = 1/(UEqn.A() - UEqn.H1()) = 1/0`
        // SIGFPE on stagnant / pure-conduction CHT cavities where U=0 and beta=0.
        let consistent = if is_cht { "no" } else { "yes" };
        let _ = writeln!(
            buf,
            "SIMPLE\n{{\n    nNonOrthogonalCorrectors 1;\n    consistent      {consistent};\n    pRefCell        0;\n    pRefValue       0;\n    residualControl\n    {{\n        {p_key}           1e-4;\n        U               1e-4;"
        );
        if is_cht {
            buf.push_str("        T               1e-4;\n");
        }
        let u_relax = if is_cht { "0.3" } else { "0.7" };
        let _ = writeln!(
            buf,
            "    }}\n}}\n\nrelaxationFactors\n{{\n    fields\n    {{\n        p               0.3;\n        p_rgh           0.3;\n    }}\n    equations\n    {{\n        U               {u_relax};\n        T               0.7;"
        );
        if turb != OpenFoamTurbulence::Laminar {
            buf.push_str("        k               0.7;\n        omega           0.7;\n        epsilon         0.7;\n");
        }
        buf.push_str("    }\n}\n");
    }
    buf
}

/// Parse an OpenFOAM ASCII `volScalarField` (`internalField uniform` or `nonuniform List<scalar>`).
pub fn parse_openfoam_scalar_field(text: &str, expected_cells: usize) -> Result<Vec<f64>, String> {
    let pos = text
        .find("internalField")
        .ok_or_else(|| "OpenFOAM 场文件缺少 internalField".to_owned())?;
    let rest = &text[pos + "internalField".len()..];
    let trimmed = rest.trim_start();
    if let Some(after_u) = trimmed.strip_prefix("uniform") {
        let val_str = after_u.split(';').next().unwrap_or("").trim();
        let v: f64 = val_str
            .parse()
            .map_err(|_| format!("无法解析 OpenFOAM uniform 标量值: '{val_str}'"))?;
        return Ok(vec![v; expected_cells]);
    }
    let open = trimmed
        .find('(')
        .ok_or_else(|| "OpenFOAM nonuniform 标量场缺少 '('".to_owned())?;
    let close = trimmed[open + 1..]
        .find(')')
        .ok_or_else(|| "OpenFOAM nonuniform 标量场缺少 ')'".to_owned())?;
    let body = &trimmed[open + 1..open + 1 + close];
    let mut vals = Vec::with_capacity(expected_cells);
    for tok in body.split_whitespace() {
        let v: f64 = tok
            .parse()
            .map_err(|_| format!("无法解析 OpenFOAM 标量值 '{tok}'"))?;
        vals.push(v);
    }
    if vals.len() != expected_cells {
        return Err(format!(
            "OpenFOAM 标量场单元数不匹配（期望 {expected_cells}，实际 {}）",
            vals.len()
        ));
    }
    Ok(vals)
}

/// Parse an OpenFOAM ASCII `volVectorField` (`internalField uniform (x y z)` or `nonuniform List<vector>`).
pub fn parse_openfoam_vector_field(text: &str, expected_cells: usize) -> Result<Vec<[f64; 3]>, String> {
    let pos = text
        .find("internalField")
        .ok_or_else(|| "OpenFOAM 矢量场缺少 internalField".to_owned())?;
    let rest = &text[pos + "internalField".len()..];
    let trimmed = rest.trim_start();
    if let Some(after_u) = trimmed.strip_prefix("uniform") {
        let open = after_u.find('(').ok_or_else(|| "uniform 矢量缺少 '('".to_owned())?;
        let close = after_u[open + 1..]
            .find(')')
            .ok_or_else(|| "uniform 矢量缺少 ')'".to_owned())?;
        let vec3 = parse_vec3_tuple(&after_u[open + 1..open + 1 + close])?;
        return Ok(vec![vec3; expected_cells]);
    }
    let list_open = trimmed
        .find('(')
        .ok_or_else(|| "OpenFOAM nonuniform 矢量场缺少外层 '('".to_owned())?;
    let mut out = Vec::with_capacity(expected_cells);
    let bytes = trimmed.as_bytes();
    let mut i = list_open + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                let start = i + 1;
                let end = trimmed[start..]
                    .find(')')
                    .ok_or_else(|| "OpenFOAM 矢量元素缺少 ')'".to_owned())?;
                out.push(parse_vec3_tuple(&trimmed[start..start + end])?);
                i = start + end + 1;
            }
            b')' => break,
            _ => i += 1,
        }
    }
    if out.len() != expected_cells {
        return Err(format!(
            "OpenFOAM 矢量场单元数不匹配（期望 {expected_cells}，实际 {}）",
            out.len()
        ));
    }
    Ok(out)
}

fn parse_vec3_tuple(s: &str) -> Result<[f64; 3], String> {
    let mut it = s.split_whitespace();
    let x: f64 = it
        .next()
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| format!("无效 OpenFOAM 矢量分量 X: '{s}'"))?;
    let y: f64 = it
        .next()
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| format!("无效 OpenFOAM 矢量分量 Y: '{s}'"))?;
    let z: f64 = it
        .next()
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| format!("无效 OpenFOAM 矢量分量 Z: '{s}'"))?;
    Ok([x, y, z])
}

/// Volume-weighted cell-to-node interpolation from tetrahedral cells to mesh vertices.
pub fn cell_scalar_to_nodes(mesh: &MeshData, cell_vals: &[f64]) -> Vec<f64> {
    let n = mesh.nodes.len();
    let mut accum = vec![0.0_f64; n];
    let mut wsum = vec![0.0_f64; n];
    for (ci, &t) in mesh.tets.iter().enumerate() {
        let vol = tet_volume(&mesh.nodes, t).max(1e-30);
        let v = cell_vals[ci];
        for &ni in &t {
            accum[ni as usize] += v * vol;
            wsum[ni as usize] += vol;
        }
    }
    for i in 0..n {
        if wsum[i] > 0.0 {
            accum[i] /= wsum[i];
        }
    }
    accum
}

pub fn cell_vector_to_nodes(mesh: &MeshData, cell_vals: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let n = mesh.nodes.len();
    let mut accum = vec![[0.0_f64; 3]; n];
    let mut wsum = vec![0.0_f64; n];
    for (ci, &t) in mesh.tets.iter().enumerate() {
        let vol = tet_volume(&mesh.nodes, t).max(1e-30);
        let v = cell_vals[ci];
        for &ni in &t {
            let idx = ni as usize;
            accum[idx][0] += v[0] * vol;
            accum[idx][1] += v[1] * vol;
            accum[idx][2] += v[2] * vol;
            wsum[idx] += vol;
        }
    }
    for i in 0..n {
        if wsum[i] > 0.0 {
            accum[i][0] /= wsum[i];
            accum[i][1] /= wsum[i];
            accum[i][2] /= wsum[i];
        }
    }
    accum
}

fn tet_volume(nodes: &[[f64; 3]], t: [u32; 4]) -> f64 {
    let p0 = DVec3::from_array(nodes[t[0] as usize]);
    let p1 = DVec3::from_array(nodes[t[1] as usize]);
    let p2 = DVec3::from_array(nodes[t[2] as usize]);
    let p3 = DVec3::from_array(nodes[t[3] as usize]);
    ((p1 - p0).dot((p2 - p0).cross(p3 - p0))).abs() / 6.0
}

/// Discover numeric time directories > 0 in an OpenFOAM case folder, sorted ascending.
/// Returns `true` only if `path` looks like an actual OpenFOAM time-step output directory
/// (contains at least one solver field file or `uniform/time`), preventing unrelated numeric
/// folders (such as `2025/`) from ever being parsed or deleted.
fn is_openfoam_time_dir(path: &Path) -> bool {
    path.is_dir()
        && (path.join("U").is_file()
            || path.join("p").is_file()
            || path.join("p_rgh").is_file()
            || path.join("T").is_file()
            || path.join("uniform").join("time").is_file())
}

pub fn find_openfoam_time_dirs(case_dir: &Path) -> Result<Vec<(f64, PathBuf)>, String> {
    let entries = std::fs::read_dir(case_dir)
        .map_err(|e| format!("读取 OpenFOAM 案例目录失败: {e}"))?;
    let mut times = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !is_openfoam_time_dir(&path) {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if let Ok(t) = name.parse::<f64>() {
                if t > 0.0 && t.is_finite() {
                    times.push((t, path));
                }
            }
        }
    }
    times.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(times)
}

/// Read OpenFOAM time-directory results back into `CaseSolution`s.
#[allow(clippy::too_many_arguments)]
pub fn read_openfoam_results(
    case_dir: &Path,
    mesh: &Arc<MeshData>,
    features: &Arc<Vec<ResolvedFeature>>,
    physics: PhysicsKind,
    study: StudyKind,
    rho: f64,
    elapsed_ms: f64,
    verified_converged: bool,
    final_residual: f64,
    step_count: usize,
    max_iterations: usize,
) -> Result<Vec<Arc<CaseSolution>>, String> {
    read_openfoam_results_cancellable(
        case_dir,
        mesh,
        features,
        physics,
        study,
        rho,
        elapsed_ms,
        verified_converged,
        final_residual,
        step_count,
        max_iterations,
        None,
    )?
    .ok_or_else(|| "求解已取消".to_owned())
}

#[allow(clippy::too_many_arguments)]
fn read_openfoam_results_cancellable(
    case_dir: &Path,
    mesh: &Arc<MeshData>,
    features: &Arc<Vec<ResolvedFeature>>,
    physics: PhysicsKind,
    study: StudyKind,
    rho: f64,
    elapsed_ms: f64,
    verified_converged: bool,
    final_residual: f64,
    step_count: usize,
    max_iterations: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Option<Vec<Arc<CaseSolution>>>, String> {
    let mut time_dirs = find_openfoam_time_dirs(case_dir)?;
    if time_dirs.is_empty() {
        return Err("未在 OpenFOAM 案例目录中找到任何已输出的时间步结果目录（> 0）".to_owned());
    }
    if study == StudyKind::Stationary {
        let last = time_dirs.pop().unwrap();
        time_dirs = vec![last];
    } else if time_dirs.len() > 24 {
        // Keep snapshot memory bounded while always preserving the first and final states.
        let total = time_dirs.len();
        let mut sampled = Vec::with_capacity(24);
        for k in 0..23 {
            let idx = k * (total - 1) / 23;
            sampled.push(time_dirs[idx].clone());
        }
        sampled.push(time_dirs[total - 1].clone());
        time_dirs = sampled;
    }

    let n_cells = mesh.tets.len();
    let dof = mesh.nodes.len() * if physics == PhysicsKind::ConjugateHeatTransfer { 5 } else { 4 };
    let n_snapshots = time_dirs.len();
    let mut out = Vec::with_capacity(n_snapshots);

    for (idx, (t_val, tdir)) in time_dirs.into_iter().enumerate() {
        if cancel.is_some_and(crate::external::is_cancel_requested) {
            return Ok(None);
        }
        let u_text = std::fs::read_to_string(tdir.join("U"))
            .map_err(|e| format!("读取 OpenFOAM 速度场 {}/U 失败: {e}", tdir.display()))?;
        let u_cells = parse_openfoam_vector_field(&u_text, n_cells)?;
        let u_nodes = cell_vector_to_nodes(mesh, &u_cells);
        let u_mag: Vec<f64> = u_nodes
            .iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .collect();

        let p_path = if tdir.join("p").is_file() {
            tdir.join("p")
        } else {
            tdir.join("p_rgh")
        };
        let p_nodes = if let Ok(p_text) = std::fs::read_to_string(&p_path) {
            let p_kin = parse_openfoam_scalar_field(&p_text, n_cells)?;
            let p_pa: Vec<f64> = p_kin.into_iter().map(|pk| pk * rho).collect();
            Some(cell_scalar_to_nodes(mesh, &p_pa))
        } else {
            None
        };

        let t_nodes = if physics == PhysicsKind::ConjugateHeatTransfer {
            let t_text = std::fs::read_to_string(tdir.join("T"))
                .map_err(|e| format!("读取 OpenFOAM 温度场 {}/T 失败: {e}", tdir.display()))?;
            let t_cells = parse_openfoam_scalar_field(&t_text, n_cells)?;
            Some(cell_scalar_to_nodes(mesh, &t_cells))
        } else {
            None
        };

        let primary = if let Some(ref tn) = t_nodes {
            tn.clone()
        } else {
            u_mag
        };
        let mut res = FieldResult::from_values(primary, physics)?;
        res.velocity = Some(Arc::new(u_nodes));
        if let Some(pn) = p_nodes {
            res.pressure = Some(Arc::new(pn));
        }
        if let Some(tn) = t_nodes {
            res.temperature = Some(Arc::new(tn));
        }

        let label = if study == StudyKind::Transient {
            format!("t = {t_val:.4e} s (OpenFOAM)")
        } else {
            format!("OpenFOAM 稳态求解 (iter {t_val:.0})")
        };

        let iter_num = if study == StudyKind::Stationary {
            if step_count > 0 {
                step_count
            } else {
                (t_val.round() as usize).max(1)
            }
        } else if step_count > 0 && n_snapshots > 0 {
            ((idx + 1).saturating_mul(step_count) / n_snapshots).max(idx + 1)
        } else {
            idx + 1
        };
        let stats = SolveStats {
            iterations: iter_num,
            final_rel_residual: final_residual,
            initial_residual: final_residual,
            time_ms: elapsed_ms,
            dof,
            nnz: 0,
            dirichlet_nodes: 0,
            converged: verified_converged,
            max_iterations: max_iterations.max(iter_num) as u32,
            external: true,
            ..Default::default()
        };
        out.push(Arc::new(CaseSolution {
            physics,
            param_value: if study == StudyKind::Transient { Some(t_val) } else { None },
            param_values: Vec::new(),
            case_label: label,
            step_index: None,
            step_label: None,
            mesh: Arc::clone(mesh),
            features: Arc::clone(features),
            result: res,
            stats,
            convergence: vec![ConvergencePoint {
                iter: iter_num,
                residual: final_residual,
                rel_residual: final_residual,
            }],
        }));
    }
    Ok(Some(out))
}

/// Locate OpenFOAM's `etc/` directory when `WM_PROJECT_DIR` / `FOAM_ETC` are not set in the
/// parent environment (common when launching a GUI app outside an OpenFOAM-sourced shell).
fn detect_openfoam_project_dir(solver_bin: &str) -> Option<PathBuf> {
    // 1. Resolve symlinks first, then walk ancestors of the solver binary
    //    (handles /usr/local/bin/simpleFoam -> /opt/openfoam*/platforms/.../bin/simpleFoam
    //    and /usr/lib/openfoam/openfoam*/platforms/.../bin/simpleFoam).
    let bin_path = Path::new(solver_bin);
    let canonical = std::fs::canonicalize(bin_path).ok();
    for candidate in canonical.as_deref().into_iter().chain(std::iter::once(bin_path)) {
        for anc in candidate.ancestors().skip(1) {
            if anc.join("etc").join("controlDict").is_file() {
                return Some(anc.to_path_buf());
            }
        }
    }
    // 2. Standard Debian/Ubuntu and ESI/Foundation Linux package locations.
    let fixed_dir = Path::new("/usr/share/openfoam");
    if fixed_dir.join("etc").join("controlDict").is_file() {
        return Some(fixed_dir.to_path_buf());
    }
    for base in ["/usr/lib/openfoam", "/opt"] {
        if let Ok(rd) = std::fs::read_dir(base) {
            let mut dirs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.to_ascii_lowercase().contains("openfoam"))
                        .unwrap_or(false)
                        && p.join("etc").join("controlDict").is_file()
                })
                .collect();
            dirs.sort();
            if let Some(found) = dirs.pop() {
                return Some(found);
            }
        }
    }
    None
}

/// Spawn an OpenFOAM solver binary in the background, streaming time-step/residual progress and loading results.
#[allow(clippy::too_many_arguments)]
pub fn spawn_openfoam_solver(
    solver_bin: &str,
    case_dir: &Path,
    mesh: Arc<MeshData>,
    features: Arc<Vec<ResolvedFeature>>,
    physics: PhysicsKind,
    study: StudyKind,
    rho: f64,
    max_steps: u32,
    tx: Sender<SolverMsg>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    let bin = solver_bin.to_owned();
    let dir = case_dir.to_path_buf();
    let step_budget = max_steps.max(1);

    std::thread::Builder::new()
        .name("openfoam-solver".into())
        .spawn(move || {
            let started = Instant::now();
            #[cfg(unix)]
            let mut cmd = if Path::new("/usr/bin/stdbuf").is_file() {
                let mut c = Command::new("/usr/bin/stdbuf");
                c.args(["-oL", "-eL", "--", &bin]);
                c
            } else {
                Command::new(&bin)
            };
            #[cfg(not(unix))]
            let mut cmd = Command::new(&bin);
            cmd.current_dir(&dir)
                .env("PWD", &dir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let has_foam_etc = std::env::var_os("FOAM_ETC").is_some_and(|v| !v.is_empty());
            let has_wm_dir = std::env::var_os("WM_PROJECT_DIR").is_some_and(|v| !v.is_empty());
            if !has_foam_etc && !has_wm_dir {
                if let Some(proj_dir) = detect_openfoam_project_dir(&bin) {
                    cmd.env("WM_PROJECT_DIR", &proj_dir);
                    cmd.env("FOAM_ETC", proj_dir.join("etc"));
                }
            }
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt as _;
                cmd.process_group(0);
            }
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed {
                        message: format!("启动 OpenFOAM ({bin}) 失败: {e}"),
                    });
                    return;
                }
            };

            let stdout_handle = child.stdout.take().map(|out| {
                let tx_log = tx.clone();
                std::thread::spawn(move || -> (bool, f64, usize, String) {
                    let reader = BufReader::new(out);
                    let mut step_count = 0usize;
                    let mut last_res = 1.0_f64;
                    let mut simple_converged = false;
                    let mut iter_started = false;
                    let mut pre = Vec::new();
                    let mut head = Vec::new();
                    let mut tail = Vec::new();
                    let mut truncated = false;
                    for line in reader.lines().map_while(Result::ok) {
                        if line.contains("SIMPLE solution converged") {
                            simple_converged = true;
                        }
                        if let Some(res) = parse_openfoam_residual_line(&line) {
                            last_res = res;
                        }
                        if let Some(t_val) = parse_openfoam_time_line(&line) {
                            if !iter_started {
                                iter_started = true;
                                let keep = tail.len().saturating_sub(15);
                                pre.extend(tail.drain(keep..));
                                tail.clear();
                            }
                            step_count = step_count.saturating_add(1);
                            let _ = tx_log.send(SolverMsg::Progress {
                                case: 0,
                                case_count: 1,
                                iter: step_count,
                                max_iter: step_budget,
                                residual: last_res,
                                rel_residual: last_res,
                                param_value: Some(t_val),
                            });
                        }
                        if iter_started && head.len() < 25 {
                            head.push(line);
                        } else {
                            if tail.len() >= 30 {
                                tail.remove(0);
                                if iter_started {
                                    truncated = true;
                                }
                            }
                            tail.push(line);
                        }
                    }
                    let mut sections = Vec::new();
                    if !pre.is_empty() {
                        sections.push(pre.join("\n"));
                    }
                    if !head.is_empty() {
                        sections.push(head.join("\n"));
                    }
                    if truncated && !tail.is_empty() {
                        sections.push("... (truncated) ...".to_owned());
                    }
                    if !tail.is_empty() {
                        sections.push(tail.join("\n"));
                    }
                    let log_excerpt = sections.join("\n");
                    (simple_converged, last_res, step_count, log_excerpt)
                })
            });

            let stderr_handle = child.stderr.take().map(|err| {
                std::thread::spawn(move || {
                    let mut tail = Vec::new();
                    for line in BufReader::new(err).lines().map_while(Result::ok) {
                        if tail.len() >= 30 {
                            tail.remove(0);
                        }
                        tail.push(line);
                    }
                    tail.join("\n")
                })
            });

            let exit_status = loop {
                if crate::external::is_cancel_requested(&cancel) {
                    #[cfg(unix)]
                    {
                        let pgid = format!("-{}", child.id());
                        let _ = Command::new("kill").args(["-KILL", "--", &pgid]).status();
                    }
                    #[cfg(windows)]
                    {
                        let pid = child.id().to_string();
                        let _ = Command::new("taskkill").args(["/F", "/T", "/PID", &pid]).status();
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(h) = stdout_handle {
                        let _ = h.join();
                    }
                    if let Some(h) = stderr_handle {
                        let _ = h.join();
                    }
                    let _ = tx.send(SolverMsg::Cancelled);
                    return;
                }
                match child.try_wait() {
                    Ok(Some(st)) => break Ok(st),
                    Ok(None) => std::thread::sleep(Duration::from_millis(60)),
                    Err(e) => break Err(e),
                }
            };

            let (simple_converged, final_res, step_count, stdout_tail) = stdout_handle
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let stderr_tail = stderr_handle.and_then(|h| h.join().ok()).unwrap_or_default();

            match exit_status {
                Ok(st) if st.success() => {}
                Ok(st) => {
                    let mut msg = format!("OpenFOAM 求解器异常退出 (code {:?})", st.code());
                    if !stderr_tail.trim().is_empty() {
                        msg.push_str("\n[stderr]\n");
                        msg.push_str(&stderr_tail);
                    }
                    if !stdout_tail.trim().is_empty() {
                        msg.push_str("\n[stdout]\n");
                        msg.push_str(&stdout_tail);
                    }
                    let _ = tx.send(SolverMsg::Failed { message: msg });
                    return;
                }
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed {
                        message: format!("等待 OpenFOAM 进程失败: {e}"),
                    });
                    return;
                }
            }

            if crate::external::is_cancel_requested(&cancel) {
                let _ = tx.send(SolverMsg::Cancelled);
                return;
            }

            let verified_converged = study == StudyKind::Stationary && simple_converged;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            match read_openfoam_results_cancellable(
                &dir,
                &mesh,
                &features,
                physics,
                study,
                rho,
                elapsed_ms,
                verified_converged,
                final_res,
                step_count,
                step_budget as usize,
                Some(&cancel),
            ) {
                Ok(None) => {
                    let _ = tx.send(SolverMsg::Cancelled);
                    return;
                }
                Ok(Some(cases)) => {
                    if crate::external::is_cancel_requested(&cancel) {
                        let _ = tx.send(SolverMsg::Cancelled);
                        return;
                    }
                    let total = cases.len();
                    for (idx, sol) in cases.into_iter().enumerate() {
                        let _ = tx.send(SolverMsg::CaseDone {
                            index: idx,
                            solution: sol,
                        });
                    }
                    let _ = tx.send(SolverMsg::Finished { cases: total });
                }
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed {
                        message: if e == CANCELLED_MSG {
                            e
                        } else {
                            format!("回读 OpenFOAM 结果失败: {e}")
                        },
                    });
                }
            }
        })
        .map_err(|e| format!("创建 OpenFOAM 求解线程失败: {e}"))?;

    Ok(())
}

fn parse_openfoam_residual_line(line: &str) -> Option<f64> {
    let idx = line.find("Initial residual = ")?;
    let rest = &line[idx + "Initial residual = ".len()..];
    let tok = rest.split([',', ' ', '\t']).next()?;
    tok.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_openfoam_time_line(line: &str) -> Option<f64> {
    let rest = line.trim().strip_prefix("Time = ")?;
    let tok = rest.split_whitespace().next()?;
    tok.parse::<f64>().ok().filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::generate_mesh;
    use crate::model::{DomainCondition, FluidBc, HeatBc, MeshPreset};

    #[test]
    fn openfoam_polymesh_orientation_and_upper_triangular_ordering() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::LaminarFlow;
        p.study.kind = StudyKind::Stationary;
        p.physics.fluid.boundaries = vec![
            FluidBc {
                id: 1,
                boundary: 1,
                kind: FluidBcKind::Inlet,
                velocity: ["0.5".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 2,
                boundary: 2,
                kind: FluidBcKind::Outlet,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "100".into(),
                selection: None,
                named_selection_id: None,
            },
        ];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let poly = build_polymesh(&mesh, &p).unwrap();

        assert_eq!(poly.n_cells, mesh.tets.len());
        assert!(poly.n_internal_faces > 0);
        assert!(poly.points.contains("class       vectorField;"));
        assert!(poly.faces.contains("class       faceList;"));
        assert!(poly.owner.contains("class       labelList;"));
        assert!(poly.neighbour.contains("class       labelList;"));
        assert!(poly.boundary.contains("patch_1"));
        assert!(poly.boundary.contains("patch_2"));

        let ow_lines: Vec<usize> = poly
            .owner
            .lines()
            .filter_map(|l| l.trim().parse::<usize>().ok())
            .skip(1)
            .collect();
        let nb_lines: Vec<usize> = poly
            .neighbour
            .lines()
            .filter_map(|l| l.trim().parse::<usize>().ok())
            .skip(1)
            .collect();
        assert_eq!(nb_lines.len(), poly.n_internal_faces);
        for i in 0..poly.n_internal_faces {
            assert!(ow_lines[i] < nb_lines[i], "owner must be < neighbour");
            if i > 0 {
                assert!(
                    (ow_lines[i - 1], nb_lines[i - 1]) < (ow_lines[i], nb_lines[i]),
                    "internal faces must be sorted in upper-triangular order"
                );
            }
        }
    }

    #[test]
    fn openfoam_export_laminar_turbulent_and_cht_cases() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::LaminarFlow;
        p.study.kind = StudyKind::Stationary;
        p.physics.fluid.boundaries = vec![
            FluidBc {
                id: 1,
                boundary: 1,
                kind: FluidBcKind::Inlet,
                velocity: ["2.0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 2,
                boundary: 2,
                kind: FluidBcKind::Outlet,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
        ];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();

        let tmp = std::env::temp_dir().join(format!("physiccraft_of_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        // Seed a stale time directory > 0 to verify export cleans it
        std::fs::create_dir_all(tmp.join("400")).unwrap();
        std::fs::write(tmp.join("400").join("U"), "dummy").unwrap();
        std::fs::write(tmp.join(OPENFOAM_CASE_MARKER), "ok").unwrap();

        // 1. k-omega SST steady LaminarFlow -> simpleFoam + outlet zeroGradient + nut calculated + pRefCell
        let opts = OpenFoamOptions {
            turbulence: OpenFoamTurbulence::KOmegaSst,
            max_iterations: 200,
            bin_dir_override: String::new(),
        };
        let sum = write_openfoam_case(&p, &params, &mesh, &tmp, &opts).unwrap();
        assert_eq!(sum.solver_name, "simpleFoam");
        assert!(!tmp.join("400").exists(), "stale time dir must be cleaned on export");
        assert!(tmp.join("0/k").is_file());
        assert!(tmp.join("0/omega").is_file());
        assert!(tmp.join("0/nut").is_file());
        let k_txt = std::fs::read_to_string(tmp.join("0/k")).unwrap();
        assert!(k_txt.contains("zeroGradient;"), "outlet k must use zeroGradient");
        let nut_txt = std::fs::read_to_string(tmp.join("0/nut")).unwrap();
        assert!(nut_txt.contains("calculated;"), "inlet/outlet nut must use calculated");
        let fv_sol = std::fs::read_to_string(tmp.join("system/fvSolution")).unwrap();
        assert!(fv_sol.contains("\"(p|p_rgh)Final\""));
        assert!(fv_sol.contains("\"(U|T|k|omega|epsilon)Final\""));
        assert!(fv_sol.contains("pRefCell        0;"));

        // 2. Single-region CHT transient -> buoyantBoussinesqPimpleFoam + 0/alphat + gravity-aware p_rgh + exact writeInterval divisor
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.study.kind = StudyKind::Transient;
        p.study.time_steps = 41; // prime -> writeInterval must divide 41 (1)
        p.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::Temperature,
            value: "350".into(),
            h: "10".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        }];
        let tmp_cht = tmp.join("cht");
        // Demo's default spatial heat source must be rejected for Boussinesq CHT
        assert!(write_openfoam_case(&p, &params, &mesh, &tmp_cht, &OpenFoamOptions::default()).is_err());
        p.physics.heat.domain_sources.clear();
        let sum_cht = write_openfoam_case(
            &p,
            &params,
            &mesh,
            &tmp_cht,
            &OpenFoamOptions::default(),
        )
        .unwrap();
        assert_eq!(sum_cht.solver_name, "buoyantBoussinesqPimpleFoam");
        assert!(tmp_cht.join("0/T").is_file());
        assert!(tmp_cht.join("0/alphat").is_file());
        assert!(tmp_cht.join("constant/g").is_file());
        let prgh_txt = std::fs::read_to_string(tmp_cht.join("0/p_rgh")).unwrap();
        assert!(prgh_txt.contains("fixedFluxPressure;"));
        assert!(prgh_txt.contains("prghPressure;"));
        assert!(prgh_txt.contains("rho             rhok;"));
        let ctrl_txt = std::fs::read_to_string(tmp_cht.join("system/controlDict")).unwrap();
        assert!(ctrl_txt.contains("writeInterval   2;"));

        // 3. Accept Convection BC in CHT; reject nonzero body force, adaptive stepping, and unsupported physics
        p.physics.heat.boundaries[0].kind = HeatBcKind::Convection;
        assert!(validate_openfoam_project(&p).is_ok());
        p.physics.heat.boundaries[0].kind = HeatBcKind::Temperature;

        p.physics.fluid.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "10*x, 0, 0".into(),
        }];
        assert!(write_openfoam_case(&p, &params, &mesh, &tmp_cht, &OpenFoamOptions::default()).is_err());
        p.physics.fluid.domain_sources.clear();

        p.study.adaptive_time_step = true;
        assert!(validate_openfoam_project(&p).is_err());
        p.study.adaptive_time_step = false;
        p.physics.kind = PhysicsKind::SolidMechanics;
        assert!(validate_openfoam_project(&p).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn openfoam_ascii_field_parser_and_cell_to_node_roundtrip() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let n_cells = mesh.tets.len();

        let tmp = std::env::temp_dir().join(format!("physiccraft_of_read_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let t1 = tmp.join("100");
        std::fs::create_dir_all(&t1).unwrap();

        let mut u_txt = foam_header("volVectorField", "100", "U");
        let _ = writeln!(u_txt, "internalField nonuniform List<vector>\n{n_cells}\n(");
        for _ in 0..n_cells {
            u_txt.push_str("(3.0 4.0 0.0)\n");
        }
        u_txt.push_str(");\n");
        std::fs::write(t1.join("U"), u_txt).unwrap();

        let p_txt = format!(
            "{}internalField uniform 2.5;\n",
            foam_header("volScalarField", "100", "p")
        );
        std::fs::write(t1.join("p"), p_txt).unwrap();

        let feats = Arc::new(Vec::new());
        let cases = read_openfoam_results(
            &tmp,
            &mesh,
            &feats,
            PhysicsKind::LaminarFlow,
            StudyKind::Stationary,
            1000.0,
            12.0,
            false,
            1e-3,
            100,
            400,
        )
        .unwrap();
        assert_eq!(cases[0].stats.iterations, 100);
        assert_eq!(cases[0].stats.max_iterations, 400);
        assert_eq!(cases.len(), 1);
        assert!(!cases[0].stats.converged);
        let res = &cases[0].result;
        assert!((res.values[0] - 5.0).abs() < 1e-9);
        let press = res.pressure.as_ref().unwrap();
        assert!((press[0] - 2500.0).abs() < 1e-9);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn openfoam_clean_old_time_dirs_preserves_unrelated_dirs_and_validates_before_touching_disk() {
        let tmp = std::env::temp_dir().join(format!("physiccraft_of_safe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let unrelated = tmp.join("2025");
        std::fs::create_dir_all(&unrelated).unwrap();
        std::fs::write(unrelated.join("keep.txt"), "important").unwrap();

        // Not an OpenFOAM case -> clean_old_time_dirs & find_openfoam_time_dirs must ignore 2025/
        clean_old_time_dirs(&tmp).unwrap();
        assert!(find_openfoam_time_dirs(&tmp).unwrap().is_empty());
        assert!(unrelated.join("keep.txt").is_file());

        // Exporting into a non-empty unrelated directory must be rejected without writing marker or deleting 2025/
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::LaminarFlow;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = MeshPreset::Coarser;
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        assert!(write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).is_err());
        assert!(!tmp.join(OPENFOAM_CASE_MARKER).exists());
        assert!(unrelated.join("keep.txt").is_file());

        // Failed export (dt <= 0) must not create or delete anything in an existing case dir
        p.study.kind = StudyKind::Transient;
        p.study.time_step = "-0.1".into();
        let existing_case = tmp.join("existing_case");
        std::fs::create_dir_all(existing_case.join("10")).unwrap();
        std::fs::write(existing_case.join("10").join("U"), "dummy").unwrap();
        std::fs::write(existing_case.join(OPENFOAM_CASE_MARKER), "ok").unwrap();
        assert!(write_openfoam_case(&p, &params, &mesh, &existing_case, &OpenFoamOptions::default()).is_err());
        assert!(existing_case.join("10").is_dir(), "failed export must not delete old time dirs");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn openfoam_exports_fv_options_for_uniform_body_force_and_cht_heat_source() {
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.heat.boundaries.clear();
        p.physics.fluid.domain_sources = vec![crate::model::DomainCondition { domain: 0, expression: "0, 0, -9810".into() }];
        p.physics.heat.domain_sources = vec![crate::model::DomainCondition {
            domain: 0,
            expression: "50000".into(),
        }];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();

        let tmp = PathBuf::from(
            std::env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| "target".into()),
        )
        .join(format!("physiccraft_of_fvopt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).unwrap();

        let fv_opt = std::fs::read_to_string(tmp.join("system").join("fvOptions")).unwrap();
        assert!(fv_opt.contains("vectorSemiImplicitSource"), "missing momentum source:\n{fv_opt}");
        assert!(fv_opt.contains("bodyForceSource"), "missing momentum block");
        assert!(fv_opt.contains("scalarSemiImplicitSource"), "missing thermal source:\n{fv_opt}");
        assert!(fv_opt.contains("heatSource"), "missing thermal block");

        // Spatial body force must still be rejected cleanly
        p.physics.fluid.domain_sources = vec![crate::model::DomainCondition { domain: 0, expression: "100*x, 0, 0".into() }];
        let err = write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).unwrap_err();
        assert!(err.contains("空间分布"), "unexpected err: {err}");

        // Spatial body force must still be rejected even when a project variable `x` exists
        let mut params_with_x = params.clone();
        params_with_x.insert("x".into(), 1.0);
        let err_x = write_openfoam_case(&p, &params_with_x, &mesh, &tmp, &OpenFoamOptions::default()).unwrap_err();
        assert!(err_x.contains("空间分布"), "unexpected err_x: {err_x}");

        // Spatial heat source must still be rejected cleanly (even with variable `x` in params)
        p.physics.fluid.domain_sources = vec![crate::model::DomainCondition { domain: 0, expression: "0, 0, 0".into() }];
        p.physics.heat.domain_sources[0].expression = "1000*x".into();
        let err2 = write_openfoam_case(&p, &params_with_x, &mesh, &tmp, &OpenFoamOptions::default()).unwrap_err();
        assert!(err2.contains("空间分布"), "unexpected err2: {err2}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn openfoam_control_dict_rejects_transient_t_end_overflow() {
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::LaminarFlow;
        p.study.kind = StudyKind::Transient;
        p.study.time_step = "0.01".into();
        p.study.time_steps = 200_000;
        let params = p.param_map();
        let err_steps = build_control_dict(&p, &params, "pimpleFoam", true, 400).unwrap_err();
        assert!(err_steps.contains("步数"), "expected excessive time_steps error, got: {err_steps}");

        p.study.time_step = "1e305".into();
        p.study.time_steps = 10_000;
        let err = build_control_dict(&p, &params, "pimpleFoam", true, 400).unwrap_err();
        assert!(err.contains("溢出"), "expected transient t_end overflow error, got: {err}");
    }

    #[test]
    fn openfoam_cht_robin_convection_exports_valid_patch_and_kappa_reader() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.study.kind = StudyKind::Stationary;
        p.study.initial_temp = "300".into();
        p.physics.heat.domain_sources.clear();
        p.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::Temperature,
                value: "360".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
                named_selection_id: None,
            },
            HeatBc {
                id: 2,
                boundary: 2,
                kind: HeatBcKind::Convection,
                value: "0".into(),
                h: "42.5".into(),
                t_inf: "295.15".into(),
                selection: None,
                named_selection_id: None,
            },
        ];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let tmp = std::env::temp_dir().join(format!(
            "physiccraft_of_robin_{}_{}",
            std::process::id(),
            nonce
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        let sum = write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).unwrap();
        assert_eq!(sum.solver_name, "buoyantBoussinesqSimpleFoam");

        let t_txt = std::fs::read_to_string(tmp.join("0/T")).unwrap();
        assert!(t_txt.contains("type            mixed;"), "0/T missing mixed Robin BC:\n{t_txt}");
        assert!(t_txt.contains("refValue        uniform 295.150000;"), "0/T missing exact T_inf:\n{t_txt}");
        assert!(t_txt.contains("valueFraction   nonuniform List<scalar>"), "0/T missing per-face valueFraction:\n{t_txt}");
        assert!(t_txt.contains("value           uniform 300.000000;"), "0/T missing initial value:\n{t_txt}");
        assert!(!tmp.join("0/kappa").exists(), "0/kappa must not be generated for built-in mixed BC");

        let ctrl_txt = std::fs::read_to_string(tmp.join("system/controlDict")).unwrap();
        assert!(!ctrl_txt.contains("readKappa"), "controlDict must not use v1912-crashing readFields");
        let g_pos = std::fs::read_to_string(tmp.join("constant/g")).unwrap();
        assert!(g_pos.contains("(0 0 -9.81)"), "beta > 0 must keep standard gravity in constant/g:\n{g_pos}");

        // Zero thermal expansion (beta = 0) sets constant/g to (0 0 0) to avoid stagnant hydrostatic roundoff.
        let orig_betas: Vec<String> = p.materials.iter().map(|m| m.thermal_expansion.clone()).collect();
        for m in &mut p.materials {
            m.thermal_expansion = "0".into();
        }
        write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).unwrap();
        let g_zero = std::fs::read_to_string(tmp.join("constant/g")).unwrap();
        assert!(g_zero.contains("(0 0 0)"), "beta = 0 must emit zero gravity in constant/g:\n{g_zero}");
        for (m, orig) in p.materials.iter_mut().zip(orig_betas) {
            m.thermal_expansion = orig;
        }

        // Zero convection (h = 0) exports as insulated zeroGradient (no 0/0 NaN).
        p.physics.heat.boundaries[1].h = "0".into();
        write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).unwrap();
        let t_zero = std::fs::read_to_string(tmp.join("0/T")).unwrap();
        assert!(!t_zero.contains("type            mixed;"), "h=0 should export zeroGradient, not mixed");
        assert!(t_zero.contains("zeroGradient;"));

        // Combined HeatFlux + Convection on the same boundary preserves both via refGradient != 0.
        p.physics.heat.boundaries[1].h = "42.5".into();
        p.physics.heat.boundaries.push(HeatBc {
            id: 3,
            boundary: 2,
            kind: HeatBcKind::HeatFlux,
            value: "500.0".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        });
        write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).unwrap();
        let t_comb = std::fs::read_to_string(tmp.join("0/T")).unwrap();
        assert!(t_comb.contains("type            mixed;"));
        assert!(!t_comb.contains("refGradient     uniform 0.00000000e0;"), "combined flux+convection must emit non-zero refGradient");

        // Heat BC on a symmetry patch must be rejected rather than emitting invalid non-symmetry T type.
        p.physics.fluid.boundaries = vec![crate::model::FluidBc {
            id: 10,
            boundary: 2,
            kind: crate::model::FluidBcKind::Symmetry,
            velocity: ["0".into(), "0".into(), "0".into()],
            pressure: "0".into(),
            selection: None,
            named_selection_id: None,
        }];
        let sym_err = write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).unwrap_err();
        assert!(sym_err.contains("对称边界"), "expected symmetry conflict error, got: {sym_err}");

        // Conflicting fixed temperatures on the same boundary must be rejected (matching internal FEM).
        p.physics.fluid.boundaries.clear();
        p.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: 1, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "300".into(), selection: None, named_selection_id: None },
            HeatBc { id: 2, boundary: 1, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "300".into(), selection: None, named_selection_id: None },
        ];
        let dup_err = write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default()).unwrap_err();
        assert!(dup_err.contains("冲突的定温条件"), "expected conflicting Temperature error, got: {dup_err}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn openfoam_cht_robin_convection_rejects_invalid_params_before_touching_disk() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.study.kind = StudyKind::Stationary;
        p.study.initial_temp = "300".into();
        p.physics.heat.domain_sources.clear();
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let tmp = std::env::temp_dir().join(format!(
            "physiccraft_of_robin_bad_{}_{}",
            std::process::id(),
            nonce
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        let bad_cases = [
            ("-5.0", "300", "非负"),
            ("1/0", "300", "除数为零"),
            ("1e308*10", "300", "有限"),
            ("10", "1e308*10", "有限"),
            ("10", "0", "正的有限开尔文温度"),
            ("10", "-10", "正的有限开尔文温度"),
            ("bad_expr(", "300", "求值失败"),
            ("10", "bad_expr(", "求值失败"),
        ];
        for (h_expr, t_expr, expected_substr) in bad_cases {
            p.physics.heat.boundaries = vec![HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::Convection,
                value: "0".into(),
                h: h_expr.into(),
                t_inf: t_expr.into(),
                selection: None,
                named_selection_id: None,
            }];
            let err = write_openfoam_case(&p, &params, &mesh, &tmp, &OpenFoamOptions::default())
                .unwrap_err();
            assert!(
                err.contains(expected_substr),
                "case (h={h_expr}, T_inf={t_expr}) expected '{expected_substr}', got: {err}"
            );
            assert!(
                !tmp.exists(),
                "invalid case (h={h_expr}, T_inf={t_expr}) must not create directory on disk"
            );
        }
    }
}
