//! CalculiX (`ccx`) external structural & thermomechanical FEM backend.
//!
//! Exports Abaqus/CalculiX `.inp` input decks (3D `C3D4`/`C3D10`, 2D `CPS3`/`CPS6` &
//! `CPE3`/`CPE6`, and Axisymmetric `CAX3`/`CAX6`,
//! steady/transient heat transfer, linear/nonlinear solid mechanics with J2
//! plasticity, coupled thermal-stress, modal `*FREQUENCY`, harmonic
//! `*STEADY STATE DYNAMICS`, linear `*BUCKLE`, and FormAssembly `*TIE` /
//! `*CONTACT PAIR`), invokes `ccx`, and parses ASCII `.frd` / `.dat` results
//! directly back into `CaseSolution` with zero external crate dependencies.

use crate::expr;
use crate::fem::{CaseSolution, ConvergencePoint, FieldResult, SolveStats, SolverMsg};
use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{
    ElementOrder, HeatBcKind, MaterialDef, PhysicsKind, Project, SolidBcKind, SolidFormulation,
    StudyKind, TimeStepperKind,
};
use std::f64::consts::TAU;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Configuration options for CalculiX export and execution.
#[derive(Clone, Debug, Default)]
pub struct CalculixOptions {
    /// Enable geometric nonlinearity (`*STEP, NLGEOM`) for static/transient/coupled steps.
    pub nlgeom: bool,
    /// Optional explicit path to the `ccx` binary (empty = auto-discover on `PATH`).
    pub solver_path: String,
}

/// Locate a CalculiX (`ccx`) executable from an optional user override or `PATH`.
fn absolutize_executable(p: &Path) -> String {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::fs::canonicalize(p)
            .or_else(|_| std::env::current_dir().map(|cwd| cwd.join(p)))
            .unwrap_or_else(|_| p.to_path_buf())
    };
    abs.to_string_lossy().into_owned()
}

pub fn find_calculix_solver(override_path: &str) -> Result<String, String> {
    if !override_path.trim().is_empty() {
        return crate::toolchain::resolve_override_path(
            crate::toolchain::ToolchainKind::CalculiX,
            override_path,
        );
    }
    if let Some(managed) = crate::toolchain::find_managed_binary(crate::toolchain::ToolchainKind::CalculiX) {
        return Ok(managed);
    }
    let candidates = if cfg!(windows) {
        vec![
            "ccx.exe",
            "ccx_static.exe",
            "ccx_2.22.exe",
            "ccx_2.21.exe",
            "ccx_2.20.exe",
        ]
    } else {
        vec!["ccx", "ccx_static", "ccx_2.22", "ccx_2.21", "ccx_2.20"]
    };
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in &candidates {
                let full = dir.join(name);
                if full.is_file() {
                    return Ok(absolutize_executable(&full));
                }
            }
        }
    }
    if let Some(common) = crate::toolchain::find_in_common_dirs(crate::toolchain::ToolchainKind::CalculiX) {
        return Ok(common);
    }
    Err("未在系统 PATH 中找到 CalculiX (ccx)，请安装 CalculiX 或在下方手动指定 ccx 可执行文件路径。".to_owned())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CalculixDimMode {
    Solid3D,
    PlaneStress,
    PlaneStrain,
    Axisymmetric,
}

fn calculix_dim_mode(project: &Project) -> CalculixDimMode {
    if project.physics.kind.is_structural() {
        match project.physics.solid.formulation {
            SolidFormulation::Full3D => CalculixDimMode::Solid3D,
            SolidFormulation::PlaneStress => CalculixDimMode::PlaneStress,
            SolidFormulation::PlaneStrain => CalculixDimMode::PlaneStrain,
            SolidFormulation::Axisymmetric2D => CalculixDimMode::Axisymmetric,
        }
    } else if project.physics.is_axisymmetric_active() {
        CalculixDimMode::Axisymmetric
    } else {
        CalculixDimMode::Solid3D
    }
}

/// Validate that the project's physics and study type are supported by CalculiX.
pub fn validate_calculix_project(project: &Project) -> Result<(), String> {
    crate::external::validate_external_backend_preflight(crate::external::ExternalBackend::CalculiX, project)?;
    use crate::external::{format_unsupported_error, supporting_backends_for, ExternalBackend};
    match project.physics.kind {
        PhysicsKind::HeatTransfer | PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress => {}
        other => {
            let alts = supporting_backends_for(
                other,
                project.study.kind,
                Some(ExternalBackend::CalculiX),
            );
            return Err(format_unsupported_error(
                ExternalBackend::CalculiX,
                &format!("「{}」物理场（适用于固体力学、传热与热-结构耦合）", other.label()),
                &alts,
            ));
        }
    }
    match project.study.kind {
        StudyKind::Stationary => Ok(()),
        StudyKind::Transient => {
            if project.study.adaptive_time_step {
                return Err(format_unsupported_error(
                    ExternalBackend::CalculiX,
                    "瞬态自适应时间步（当前导出采用固定步长 DIRECT，也可关闭「自适应时间步」）",
                    &["内置求解器"],
                ));
            }
            if project.study.time_stepper != TimeStepperKind::Bdf1 {
                let mut alts = vec!["内置求解器"];
                if project.physics.kind.uses_heat()
                    && project.study.time_stepper == TimeStepperKind::Bdf2
                {
                    alts.push(ExternalBackend::Elmer.label());
                }
                return Err(format_unsupported_error(
                    ExternalBackend::CalculiX,
                    &format!(
                        "瞬态「{}」时间积分格式（仅支持默认 BDF1 固定步长，也可切换为 BDF1）",
                        project.study.time_stepper.label()
                    ),
                    &alts,
                ));
            }
            Ok(())
        }
        StudyKind::Eigenfrequency | StudyKind::FrequencyDomain | StudyKind::LinearBuckling => {
            if project.physics.kind != PhysicsKind::SolidMechanics {
                let alts = supporting_backends_for(
                    project.physics.kind,
                    project.study.kind,
                    Some(ExternalBackend::CalculiX),
                );
                return Err(format_unsupported_error(
                    ExternalBackend::CalculiX,
                    &format!(
                        "「{}」的「{}」研究（目前仅支持固体力学）",
                        project.physics.kind.label(),
                        project.study.kind.label()
                    ),
                    &alts,
                ));
            }
            Ok(())
        }
        StudyKind::Parametric => {
            let alts = supporting_backends_for(
                project.physics.kind,
                project.study.kind,
                Some(ExternalBackend::CalculiX),
            );
            Err(format_unsupported_error(
                ExternalBackend::CalculiX,
                "参数扫描研究（导出针对单个工况，也可先切换为稳态研究导出单工况 .inp）",
                &alts,
            ))
        }
        StudyKind::TopologyOptimization => {
            let alts = supporting_backends_for(
                project.physics.kind,
                project.study.kind,
                Some(ExternalBackend::CalculiX),
            );
            Err(format_unsupported_error(
                ExternalBackend::CalculiX,
                "SIMP 拓扑优化研究",
                &alts,
            ))
        }
    }
}

fn eval_f64(expr_str: &str, params: &HashMap<String, f64>, label: &str) -> Result<f64, String> {
    let v = expr::eval(expr_str.trim(), params)
        .map_err(|e| format!("CalculiX 导出参数「{label}」求值失败 ('{expr_str}'): {e}"))?;
    if !v.is_finite() {
        return Err(format!("CalculiX 导出参数「{label}」不是有限数值: {v}"));
    }
    Ok(v)
}

fn eval_vec3_expr(raw: &str, params: &HashMap<String, f64>, label: &str) -> Result<[f64; 3], String> {
    let parts = crate::fem::split_vec3_expr(raw, label)?;
    Ok([
        eval_f64(parts[0], params, &format!("{label} X"))?,
        eval_f64(parts[1], params, &format!("{label} Y"))?,
        eval_f64(parts[2], params, &format!("{label} Z"))?,
    ])
}

fn sorted3(a: u32, b: u32, c: u32) -> [u32; 3] {
    let mut v = [a, b, c];
    v.sort_unstable();
    v
}

/// Write a list of 1-based IDs wrapped at 10 entries per line (CalculiX `.inp` convention).
fn write_id_list(buf: &mut String, ids: &[usize]) {
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            if i % 10 == 0 {
                buf.push_str(",\n");
            } else {
                buf.push_str(", ");
            }
        }
        let _ = write!(buf, "{id}");
    }
    if !ids.is_empty() {
        buf.push('\n');
    }
}

#[derive(Clone, Copy, Debug)]
struct Edge2D {
    n0: u32,
    n1: u32,
    elem_1based: usize,
    stag: &'static str,
}

struct Calculix2DMesh {
    /// 2D corner node coordinates `(u, v)` in CalculiX XY plane:
    /// - `PlaneStress` / `PlaneStrain`: `(x, y)`
    /// - `Axisymmetric`: `(r = x, z)`
    nodes_2d: Vec<[f64; 2]>,
    /// CCW-oriented 2D triangles referencing `0..nodes_2d.len()`.
    tris: Vec<[u32; 3]>,
    /// Domain index per 2D triangle.
    tri_domain: Vec<u32>,
    /// Mapping from 3D `mesh.nodes` index -> 2D column index (`0..nodes_2d.len()`).
    col_of_3d_node: Vec<usize>,
    /// Extrusion thickness along the virtual axis (`z_max - z_min` or `y_max - y_min`).
    thickness: f64,
    /// Virtual-axis extrusion bounds `[w_min, w_max]` (for through-thickness source quadrature).
    w_min: f64,
    w_max: f64,
    /// Deduplicated 2D lateral boundary edges grouped by `boundary_id`.
    bnd_edges: BTreeMap<u32, Vec<Edge2D>>,
    /// Boundary IDs that contain at least one face on the front/back extrusion planes (`w == w_min` or `w == w_max`).
    extrusion_plane_bnds: BTreeSet<u32>,
}

/// 6-point degree-4 Dunavant quadrature rule on a reference triangle (exact for degree-3 `N_i * r`).
const TRI_DUNAVANT6: [([f64; 3], f64); 6] = [
    ([0.816847572980459, 0.091576213509771, 0.091576213509771], 0.109951743655322),
    ([0.091576213509771, 0.816847572980459, 0.091576213509771], 0.109951743655322),
    ([0.091576213509771, 0.091576213509771, 0.816847572980459], 0.109951743655322),
    ([0.108103018168070, 0.445948490915965, 0.445948490915965], 0.223381589678011),
    ([0.445948490915965, 0.108103018168070, 0.445948490915965], 0.223381589678011),
    ([0.445948490915965, 0.445948490915965, 0.108103018168070], 0.223381589678011),
];

fn extract_calculix_2d_mesh(mesh: &MeshData, dim_mode: CalculixDimMode) -> Result<Calculix2DMesh, String> {
    if mesh.nodes.is_empty() || mesh.tets.is_empty() {
        return Err("网格为空，无法提取 2D/轴对称 CalculiX 网格".to_owned());
    }
    let w_axis = match dim_mode {
        CalculixDimMode::Axisymmetric => 1usize,
        CalculixDimMode::PlaneStress | CalculixDimMode::PlaneStrain => 2usize,
        CalculixDimMode::Solid3D => unreachable!(),
    };

    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    for p in &mesh.nodes {
        for k in 0..3 {
            if !p[k].is_finite() {
                return Err(format!("网格包含非有限坐标值: {:?}", p));
            }
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
        if dim_mode == CalculixDimMode::Axisymmetric && p[0] < -1e-7 {
            return Err(format!(
                "2D 轴对称 CalculiX 导出要求径向坐标 r = X >= 0（检测到 X = {:.4e} m）",
                p[0]
            ));
        }
    }

    let w_min = min_p[w_axis];
    let w_max = max_p[w_axis];
    let thickness = w_max - w_min;
    let diag = ((max_p[0] - min_p[0]).powi(2)
        + (max_p[1] - min_p[1]).powi(2)
        + (max_p[2] - min_p[2]).powi(2))
    .sqrt();
    if !(thickness > 1e-12 && diag > 1e-12) {
        return Err("2D/轴对称 CalculiX 导出要求沿虚拟拉伸方向具有正厚度".to_owned());
    }
    let eps = (diag * 1e-6).max(1e-11);
    let w_scale = w_min.abs().max(w_max.abs()).max(1.0);
    let w_tol = (thickness * 1e-4).max(1e-14 * w_scale).min(thickness * 0.1);
    if !(w_tol > 0.0 && w_tol < 0.25 * thickness) {
        return Err("2D/轴对称 CalculiX 导出无法在虚拟拉伸厚度方向区分前后面，请增大虚拟拉伸厚度".to_owned());
    }

    // Track per-node domain membership & per-domain extrusion bounds.
    let n = mesh.nodes.len();
    let mut node_doms: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut dom_w_bounds: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    let mut vol_3d = 0.0f64;
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0);
        let bnd = dom_w_bounds.entry(dom).or_insert((f64::INFINITY, f64::NEG_INFINITY));
        let p0 = DVec3::from_array(mesh.nodes[tet[0] as usize]);
        let p1 = DVec3::from_array(mesh.nodes[tet[1] as usize]);
        let p2 = DVec3::from_array(mesh.nodes[tet[2] as usize]);
        let p3 = DVec3::from_array(mesh.nodes[tet[3] as usize]);
        vol_3d += ((p1 - p0).dot((p2 - p0).cross(p3 - p0))).abs() / 6.0;
        for &ni in &tet {
            let list = &mut node_doms[ni as usize];
            if !list.contains(&dom) {
                list.push(dom);
            }
            let w = mesh.nodes[ni as usize][w_axis];
            bnd.0 = bnd.0.min(w);
            bnd.1 = bnd.1.max(w);
        }
    }
    for (&dom, &(dw_min, dw_max)) in &dom_w_bounds {
        if (dw_min - w_min).abs() > w_tol || (dw_max - w_max).abs() > w_tol {
            return Err(format!(
                "2D/轴对称 CalculiX 导出要求所有域沿虚拟拉伸方向共享相同厚度区间 [{w_min:.4e}, {w_max:.4e}]（域 #{} 为 [{dw_min:.4e}, {dw_max:.4e}]）",
                dom + 1
            ));
        }
    }
    for list in &mut node_doms {
        list.sort_unstable();
    }

    // Group 3D nodes into 2D extrusion columns keyed by (in-plane coords, domain membership).
    let mut cols: Vec<([f64; 2], Vec<u32>)> = Vec::with_capacity(n / 2 + 1);
    let mut col_counts: Vec<usize> = Vec::with_capacity(n / 2 + 1);
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut col_of_3d_node = vec![0usize; n];

    for (i, pos) in mesh.nodes.iter().enumerate() {
        let (u, v) = match dim_mode {
            CalculixDimMode::Axisymmetric => (pos[0].max(0.0), pos[2]),
            CalculixDimMode::PlaneStress | CalculixDimMode::PlaneStrain => (pos[0], pos[1]),
            CalculixDimMode::Solid3D => unreachable!(),
        };
        let qu = (u / eps).floor() as i64;
        let qv = (v / eps).floor() as i64;
        let mut found = None;
        'search: for du in -1i64..=1 {
            for dv in -1i64..=1 {
                if let Some(bucket) = grid.get(&(qu.saturating_add(du), qv.saturating_add(dv))) {
                    for &ci in bucket {
                        if cols[ci].1 == node_doms[i]
                            && (u - cols[ci].0[0]).hypot(v - cols[ci].0[1]) <= eps
                        {
                            found = Some(ci);
                            break 'search;
                        }
                    }
                }
            }
        }
        let ci = if let Some(ci) = found {
            col_counts[ci] += 1;
            ci
        } else {
            let ci = cols.len();
            cols.push(([u, v], std::mem::take(&mut node_doms[i])));
            col_counts.push(1);
            grid.entry((qu, qv)).or_default().push(ci);
            ci
        };
        col_of_3d_node[i] = ci;
    }

    let unmatched = col_counts.iter().filter(|&&c| c < 2).count();
    if cols.len() >= n || unmatched > 0 {
        return Err(format!(
            "2D/轴对称 CalculiX 导出要求网格沿虚拟拉伸方向逐层节点成对对齐（检测到 {unmatched} 个未配对节点；非拉伸 3D 网格请切换为 3D 实体模式）"
        ));
    }

    let nodes_2d: Vec<[f64; 2]> = cols.into_iter().map(|(xy, _)| xy).collect();
    let n_cols = nodes_2d.len();

    // Extract CCW 2D triangles from boundary faces lying on the front extrusion plane (w == w_min).
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut tri_domain: Vec<u32> = Vec::new();
    let mut seen_tris: HashMap<(u32, [u32; 3]), ()> = HashMap::new();
    let mut col_used = vec![false; n_cols];
    let mut area_2d = 0.0f64;

    for bf in &mesh.boundary_faces {
        let on_front = bf
            .tri
            .iter()
            .all(|&vi| (mesh.nodes[vi as usize][w_axis] - w_min).abs() <= w_tol);
        if !on_front {
            continue;
        }
        let c0 = col_of_3d_node[bf.tri[0] as usize] as u32;
        let mut c1 = col_of_3d_node[bf.tri[1] as usize] as u32;
        let mut c2 = col_of_3d_node[bf.tri[2] as usize] as u32;
        if c0 == c1 || c1 == c2 || c2 == c0 {
            continue;
        }
        let key = (bf.domain, sorted3(c0, c1, c2));
        if seen_tris.contains_key(&key) {
            continue;
        }
        let p0 = nodes_2d[c0 as usize];
        let p1 = nodes_2d[c1 as usize];
        let p2 = nodes_2d[c2 as usize];
        let cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        let area_tol = (eps * eps).min(1e-18);
        if cross.abs() <= area_tol {
            continue;
        }
        if cross < 0.0 {
            std::mem::swap(&mut c1, &mut c2);
        }
        seen_tris.insert(key, ());
        area_2d += 0.5 * cross.abs();
        col_used[c0 as usize] = true;
        col_used[c1 as usize] = true;
        col_used[c2 as usize] = true;
        tris.push([c0, c1, c2]);
        tri_domain.push(bf.domain);
    }

    if tris.is_empty() {
        return Err("2D/轴对称 CalculiX 导出未在前拉伸平面找到有效三角形单元（请使用结构化拉伸 2D 网格）".to_owned());
    }
    if col_used.iter().any(|&u| !u) {
        return Err(
            "2D/轴对称 CalculiX 导出检测到未落入前拉伸平面三角形的孤立节点列（请使用结构化拉伸 2D 网格或切换为 3D 模式）"
                .to_owned(),
        );
    }
    for &dom in dom_w_bounds.keys() {
        if !tri_domain.contains(&dom) {
            return Err(format!(
                "2D/轴对称 CalculiX 导出未在前拉伸平面找到域 #{} 的有效单元",
                dom + 1
            ));
        }
    }
    let vol_prism = area_2d * thickness;
    if vol_3d <= 0.0 || (vol_prism - vol_3d).abs() > 1e-3 * vol_3d {
        return Err(format!(
            "2D/轴对称 CalculiX 导出要求棱柱拉伸网格（二维截面积×厚度={vol_prism:.4e} 与三维体积={vol_3d:.4e} 不一致）"
        ));
    }

    // CalculiX 2D triangle edge numbering (verified with ccx):
    // S1/F1 = (n1, n2), S2/F2 = (n2, n3), S3/F3 = (n3, n1)
    let mut edge_owner: HashMap<(u32, u32, u32), (usize, &'static str)> =
        HashMap::with_capacity(tris.len() * 3);
    for (ei, &t) in tris.iter().enumerate() {
        let dom = tri_domain[ei];
        let eid = ei + 1;
        for (a, b, stag) in [(t[0], t[1], "S1"), (t[1], t[2], "S2"), (t[2], t[0], "S3")] {
            let (u, v) = if a < b { (a, b) } else { (b, a) };
            edge_owner.insert((dom, u, v), (eid, stag));
        }
    }

    // Extract deduplicated 2D lateral boundary edges, tracking virtual front/back extrusion planes.
    let mut bnd_edges: BTreeMap<u32, Vec<Edge2D>> = BTreeMap::new();
    let mut extrusion_plane_bnds: BTreeSet<u32> = BTreeSet::new();
    let mut seen_edges: HashMap<(u32, u32, u32, u32), ()> = HashMap::new();
    for bf in &mesh.boundary_faces {
        let on_front = bf
            .tri
            .iter()
            .all(|&vi| (mesh.nodes[vi as usize][w_axis] - w_min).abs() <= w_tol);
        let on_back = bf
            .tri
            .iter()
            .all(|&vi| (mesh.nodes[vi as usize][w_axis] - w_max).abs() <= w_tol);
        if on_front || on_back {
            extrusion_plane_bnds.insert(bf.boundary_id);
            continue;
        }
        let mut uniq = Vec::with_capacity(3);
        for &vi in &bf.tri {
            let c = col_of_3d_node[vi as usize] as u32;
            if !uniq.contains(&c) {
                uniq.push(c);
            }
        }
        if uniq.len() != 2 {
            return Err(format!(
                "2D/轴对称 CalculiX 导出检测到沿虚拟厚度方向倾斜的边界面 (边界 #{})，请使用结构化拉伸 2D 网格",
                bf.boundary_id
            ));
        }
        let (ca, cb) = if uniq[0] < uniq[1] {
            (uniq[0], uniq[1])
        } else {
            (uniq[1], uniq[0])
        };
        let ekey = (bf.boundary_id, bf.domain, ca, cb);
        if seen_edges.contains_key(&ekey) {
            continue;
        }
        let &(elem_1based, stag) = edge_owner.get(&(bf.domain, ca, cb)).ok_or_else(|| {
            format!(
                "2D/轴对称 CalculiX 导出无法将侧边界面 (边界 #{}) 映射到前平面二维单元边",
                bf.boundary_id
            )
        })?;
        seen_edges.insert(ekey, ());
        bnd_edges.entry(bf.boundary_id).or_default().push(Edge2D {
            n0: ca,
            n1: cb,
            elem_1based,
            stag,
        });
    }

    Ok(Calculix2DMesh {
        nodes_2d,
        tris,
        tri_domain,
        col_of_3d_node,
        thickness,
        w_min,
        w_max,
        bnd_edges,
        extrusion_plane_bnds,
    })
}

fn detect_calculix_inp_dim_mode(inp_path: &Path) -> CalculixDimMode {
    let Ok(text) = std::fs::read_to_string(inp_path) else {
        return CalculixDimMode::Solid3D;
    };
    for line in text.lines() {
        let up = line.trim().to_ascii_uppercase();
        if up.starts_with("*ELEMENT") {
            if up.contains("TYPE=CPS3") || up.contains("TYPE=CPS6") {
                return CalculixDimMode::PlaneStress;
            }
            if up.contains("TYPE=CPE3") || up.contains("TYPE=CPE6") {
                return CalculixDimMode::PlaneStrain;
            }
            if up.contains("TYPE=CAX3") || up.contains("TYPE=CAX6") {
                return CalculixDimMode::Axisymmetric;
            }
        }
    }
    CalculixDimMode::Solid3D
}

fn lift_frd_steps_2d_to_3d(
    steps: Vec<FrdStepData>,
    col_of_3d_node: &[usize],
    dim_mode: CalculixDimMode,
) -> Vec<FrdStepData> {
    let lift_vec = |v2d: &[[f64; 3]]| -> Vec<[f64; 3]> {
        col_of_3d_node
            .iter()
            .map(|&col| {
                let u = v2d[col];
                match dim_mode {
                    CalculixDimMode::Axisymmetric => [u[0], 0.0, u[1]],
                    CalculixDimMode::PlaneStress | CalculixDimMode::PlaneStrain => [u[0], u[1], 0.0],
                    CalculixDimMode::Solid3D => u,
                }
            })
            .collect()
    };
    let lift_scalar = |s2d: &[f64]| -> Vec<f64> {
        col_of_3d_node.iter().map(|&col| s2d[col]).collect()
    };
    steps
        .into_iter()
        .map(|st| FrdStepData {
            step_index: st.step_index,
            step_value: st.step_value,
            displacement: st.displacement.as_deref().map(lift_vec),
            displacement_imag: st.displacement_imag.as_deref().map(lift_vec),
            temperature: st.temperature.as_deref().map(lift_scalar),
            von_mises: st.von_mises.as_deref().map(lift_scalar),
            plastic_strain: st.plastic_strain.as_deref().map(lift_scalar),
        })
        .collect()
}

/// Build the complete CalculiX `.inp` input deck string for the project and mesh.
pub fn build_calculix_inp(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    options: &CalculixOptions,
) -> Result<String, String> {
    validate_calculix_project(project)?;
    let resolved_project = project.with_resolved_selection_bcs(mesh, params)?;
    let project = &resolved_project;
    let n_corner = mesh.nodes.len();
    let n_tets = mesh.tets.len();
    if n_corner == 0 || n_tets == 0 {
        return Err("网格为空，无法导出 CalculiX .inp 文件".to_owned());
    }

    let use_p2 = project.mesh.element_order == ElementOrder::QuadraticP2;
    let phys = project.physics.kind;
    let study = project.study.kind;
    let dim_mode = calculix_dim_mode(project);

    let mut nodes: Vec<[f64; 3]>;
    let mut oriented_tets: Vec<[u32; 4]> = Vec::new();
    let mut c3d10_tets: Vec<[u32; 10]> = Vec::new();
    let mut tri6_elems: Vec<[u32; 6]> = Vec::new();
    let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut bnd_nodes: BTreeMap<u32, BTreeSet<usize>> = BTreeMap::new();
    let mut bnd_surf_faces: BTreeMap<u32, Vec<(usize, &'static str)>> = BTreeMap::new();
    let mut dom_elems: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut mesh2d: Option<Calculix2DMesh> = None;
    let mut axi_axis_nodes: BTreeSet<usize> = BTreeSet::new();

    if dim_mode == CalculixDimMode::Solid3D {
        // 1. Orient tetrahedra positively & optionally generate P2 edge midpoints (C3D10).
        nodes = mesh.nodes.clone();
        oriented_tets.reserve(n_tets);
        for &tet in &mesh.tets {
            let p0 = DVec3::from_array(mesh.nodes[tet[0] as usize]);
            let p1 = DVec3::from_array(mesh.nodes[tet[1] as usize]);
            let p2 = DVec3::from_array(mesh.nodes[tet[2] as usize]);
            let p3 = DVec3::from_array(mesh.nodes[tet[3] as usize]);
            let vol6 = (p1 - p0).dot((p2 - p0).cross(p3 - p0));
            if vol6 < 0.0 {
                oriented_tets.push([tet[0], tet[2], tet[1], tet[3]]);
            } else {
                oriented_tets.push(tet);
            }
        }

        let mut get_mid = |a: u32, b: u32, nodes: &mut Vec<[f64; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&id) = edge_mid.get(&key) {
                return id;
            }
            let pa = nodes[a as usize];
            let pb = nodes[b as usize];
            let id = nodes.len() as u32;
            nodes.push([
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ]);
            edge_mid.insert(key, id);
            id
        };

        // Abaqus/CalculiX C3D10 node ordering:
        // corners: 1=n0, 2=n1, 3=n2, 4=n3
        // mids:    5=mid(0,1), 6=mid(1,2), 7=mid(2,0), 8=mid(0,3), 9=mid(1,3), 10=mid(2,3)
        if use_p2 {
            c3d10_tets.reserve(n_tets);
            for &t in &oriented_tets {
                let m01 = get_mid(t[0], t[1], &mut nodes);
                let m12 = get_mid(t[1], t[2], &mut nodes);
                let m20 = get_mid(t[2], t[0], &mut nodes);
                let m03 = get_mid(t[0], t[3], &mut nodes);
                let m13 = get_mid(t[1], t[3], &mut nodes);
                let m23 = get_mid(t[2], t[3], &mut nodes);
                c3d10_tets.push([t[0], t[1], t[2], t[3], m01, m12, m20, m03, m13, m23]);
            }
        }

        // Map sorted corner face -> (1-based elem_id, Abaqus face tag S1..S4)
        // CalculiX C3D4 / C3D10 face numbering:
        // S1: (1,2,3) -> (0,1,2), S2: (1,2,4) -> (0,1,3), S3: (2,3,4) -> (1,2,3), S4: (1,3,4) -> (0,2,3)
        let mut face_owner: HashMap<(usize, [u32; 3]), (usize, &'static str)> =
            HashMap::with_capacity(n_tets * 4);
        for (ei, &t) in oriented_tets.iter().enumerate() {
            let dom = mesh.tet_domain.get(ei).copied().unwrap_or(0) as usize;
            let eid = ei + 1;
            face_owner.insert((dom, sorted3(t[0], t[1], t[2])), (eid, "S1"));
            face_owner.insert((dom, sorted3(t[0], t[1], t[3])), (eid, "S2"));
            face_owner.insert((dom, sorted3(t[1], t[2], t[3])), (eid, "S3"));
            face_owner.insert((dom, sorted3(t[0], t[2], t[3])), (eid, "S4"));
        }

        for bf in &mesh.boundary_faces {
            let entry = bnd_nodes.entry(bf.boundary_id).or_default();
            for &ni in &bf.tri {
                entry.insert(ni as usize + 1);
            }
            if use_p2 {
                for (u, v) in [
                    (bf.tri[0], bf.tri[1]),
                    (bf.tri[1], bf.tri[2]),
                    (bf.tri[2], bf.tri[0]),
                ] {
                    let key = if u < v { (u, v) } else { (v, u) };
                    if let Some(&mid) = edge_mid.get(&key) {
                        entry.insert(mid as usize + 1);
                    }
                }
            }
            let fkey = (bf.domain as usize, sorted3(bf.tri[0], bf.tri[1], bf.tri[2]));
            if let Some(&owner) = face_owner.get(&fkey) {
                bnd_surf_faces.entry(bf.boundary_id).or_default().push(owner);
            }
        }

        for (ei, &dom) in mesh.tet_domain.iter().enumerate() {
            dom_elems.entry(dom as usize).or_default().push(ei);
        }
    } else {
        // 2D PlaneStress / PlaneStrain / Axisymmetric extruded slab reduction.
        let m2d = extract_calculix_2d_mesh(mesh, dim_mode)?;
        nodes = m2d.nodes_2d.iter().map(|&[u, v]| [u, v, 0.0]).collect();

        let mut get_mid = |a: u32, b: u32, nodes: &mut Vec<[f64; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&id) = edge_mid.get(&key) {
                return id;
            }
            let pa = nodes[a as usize];
            let pb = nodes[b as usize];
            let id = nodes.len() as u32;
            nodes.push([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.0]);
            edge_mid.insert(key, id);
            id
        };

        // CalculiX CPS6 / CPE6 / CAX6 node ordering:
        // corners: 1=n0, 2=n1, 3=n2; mids: 4=mid(0,1), 5=mid(1,2), 6=mid(2,0)
        if use_p2 {
            tri6_elems.reserve(m2d.tris.len());
            for &t in &m2d.tris {
                let m01 = get_mid(t[0], t[1], &mut nodes);
                let m12 = get_mid(t[1], t[2], &mut nodes);
                let m20 = get_mid(t[2], t[0], &mut nodes);
                tri6_elems.push([t[0], t[1], t[2], m01, m12, m20]);
            }
        }

        for (&bid, edges) in &m2d.bnd_edges {
            let nset = bnd_nodes.entry(bid).or_default();
            let sfaces = bnd_surf_faces.entry(bid).or_default();
            for e in edges {
                nset.insert(e.n0 as usize + 1);
                nset.insert(e.n1 as usize + 1);
                if use_p2 {
                    let key = if e.n0 < e.n1 { (e.n0, e.n1) } else { (e.n1, e.n0) };
                    if let Some(&mid) = edge_mid.get(&key) {
                        nset.insert(mid as usize + 1);
                    }
                }
                sfaces.push((e.elem_1based, e.stag));
            }
        }

        for (ei, &dom) in m2d.tri_domain.iter().enumerate() {
            dom_elems.entry(dom as usize).or_default().push(ei);
        }

        if dim_mode == CalculixDimMode::Axisymmetric && phys.is_structural() {
            for (i, p) in nodes.iter().enumerate() {
                if p[0] <= 1e-7 {
                    axi_axis_nodes.insert(i + 1);
                }
            }
        }

        mesh2d = Some(m2d);
    }

    let n_elems_out = mesh2d.as_ref().map_or(n_tets, |m| m.tris.len());
    let mut inp = String::with_capacity(nodes.len() * 48 + n_elems_out * 48);
    let _ = writeln!(inp, "** Generated by PhysicsCraft (CalculiX ccx input deck)");
    let _ = writeln!(inp, "** Physics: {}, Study: {}", phys.label(), study.label());
    let _ = writeln!(inp, "*HEADING");
    let _ = writeln!(inp, "PhysicsCraft CalculiX Case");

    // Nodes
    let _ = writeln!(inp, "*NODE, NSET=NALL");
    for (i, p) in nodes.iter().enumerate() {
        let _ = writeln!(inp, "{}, {}, {}, {}", i + 1, p[0], p[1], p[2]);
    }

    // Elements grouped by domain
    let elem_type = match (dim_mode, use_p2) {
        (CalculixDimMode::Solid3D, false) => "C3D4",
        (CalculixDimMode::Solid3D, true) => "C3D10",
        (CalculixDimMode::PlaneStress, false) => "CPS3",
        (CalculixDimMode::PlaneStress, true) => "CPS6",
        (CalculixDimMode::PlaneStrain, false) => "CPE3",
        (CalculixDimMode::PlaneStrain, true) => "CPE6",
        (CalculixDimMode::Axisymmetric, false) => "CAX3",
        (CalculixDimMode::Axisymmetric, true) => "CAX6",
    };
    for (&dom, eids) in &dom_elems {
        let _ = writeln!(inp, "*ELEMENT, TYPE={elem_type}, ELSET=DOM_{dom}");
        if let Some(ref m2d) = mesh2d {
            if use_p2 {
                for &ei in eids {
                    let t = tri6_elems[ei];
                    let _ = writeln!(
                        inp,
                        "{}, {}, {}, {}, {}, {}, {}",
                        ei + 1,
                        t[0] + 1,
                        t[1] + 1,
                        t[2] + 1,
                        t[3] + 1,
                        t[4] + 1,
                        t[5] + 1
                    );
                }
            } else {
                for &ei in eids {
                    let t = m2d.tris[ei];
                    let _ = writeln!(inp, "{}, {}, {}, {}", ei + 1, t[0] + 1, t[1] + 1, t[2] + 1);
                }
            }
        } else if use_p2 {
            for &ei in eids {
                let t = c3d10_tets[ei];
                let _ = writeln!(
                    inp,
                    "{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}",
                    ei + 1,
                    t[0] + 1,
                    t[1] + 1,
                    t[2] + 1,
                    t[3] + 1,
                    t[4] + 1,
                    t[5] + 1,
                    t[6] + 1,
                    t[7] + 1,
                    t[8] + 1,
                    t[9] + 1
                );
            }
        } else {
            for &ei in eids {
                let t = oriented_tets[ei];
                let _ = writeln!(
                    inp,
                    "{}, {}, {}, {}, {}",
                    ei + 1,
                    t[0] + 1,
                    t[1] + 1,
                    t[2] + 1,
                    t[3] + 1
                );
            }
        }
    }

    // Boundary node sets and surfaces
    for (&bid, nset) in &bnd_nodes {
        let _ = writeln!(inp, "*NSET, NSET=BND_{bid}");
        let ids: Vec<usize> = nset.iter().copied().collect();
        write_id_list(&mut inp, &ids);
    }
    if !axi_axis_nodes.is_empty() {
        let _ = writeln!(inp, "*NSET, NSET=AXI_AXIS");
        let ids: Vec<usize> = axi_axis_nodes.iter().copied().collect();
        write_id_list(&mut inp, &ids);
    }
    for (&bid, faces) in &bnd_surf_faces {
        if !faces.is_empty() {
            let _ = writeln!(inp, "*SURFACE, NAME=SURF_{bid}, TYPE=ELEMENT");
            for &(eid, stag) in faces {
                let _ = writeln!(inp, "{eid}, {stag}");
            }
        }
    }

    // Materials and solid sections
    let mut has_any_plasticity = false;
    let t_ref_global = if phys == PhysicsKind::ThermalStress {
        eval_f64(&project.physics.solid.ref_temperature, params, "热膨胀参考温度 T_ref")?
    } else {
        293.15
    };
    for &dom in dom_elems.keys() {
        let mat_idx = project
            .geometry
            .get(dom)
            .map(|f| f.material)
            .or_else(|| mesh.domains.iter().find(|d| d.index == dom).map(|d| d.material))
            .unwrap_or(0)
            .min(project.materials.len().saturating_sub(1));
        let mat = project
            .materials
            .get(mat_idx)
            .ok_or_else(|| format!("域 #{dom} 未找到材料定义"))?;

        let _ = writeln!(inp, "*MATERIAL, NAME=MAT_{dom}");
        if matches!(phys, PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress) {
            let e_mod = eval_f64(&mat.youngs_modulus, params, &format!("{} 杨氏模量 E", mat.name))?;
            let nu = eval_f64(&mat.poisson_ratio, params, &format!("{} 泊松比 ν", mat.name))?;
            if !(e_mod > 0.0 && nu > -1.0 && nu < 0.5) {
                return Err(format!("材料「{}」的弹性参数无效 (E={e_mod}, ν={nu})", mat.name));
            }
            let _ = writeln!(inp, "*ELASTIC");
            let _ = writeln!(inp, "{e_mod:.8e}, {nu:.6}");
            if !mat.yield_stress.trim().is_empty() {
                let sy = eval_f64(&mat.yield_stress, params, &format!("{} 屈服应力 σ_y", mat.name))?;
                if sy > 0.0 {
                    has_any_plasticity = true;
                    let h_mod = if mat.hardening_modulus.trim().is_empty() {
                        0.0
                    } else {
                        eval_f64(&mat.hardening_modulus, params, &format!("{} 硬化模量 H", mat.name))?.max(0.0)
                    };
                    let _ = writeln!(inp, "*PLASTIC");
                    let _ = writeln!(inp, "{sy:.8e}, 0.0");
                    if h_mod > 0.0 {
                        let sy_hi = sy + h_mod * 10.0;
                        let _ = writeln!(inp, "{sy_hi:.8e}, 10.0");
                    }
                }
            }
        }
        let rho = eval_f64(&mat.rho, params, &format!("{} 密度 ρ", mat.name))?;
        if rho > 0.0 {
            let _ = writeln!(inp, "*DENSITY");
            let _ = writeln!(inp, "{rho:.8e}");
        }
        if matches!(phys, PhysicsKind::HeatTransfer | PhysicsKind::ThermalStress) {
            let k_val = eval_f64(&mat.k, params, &format!("{} 导热系数 k", mat.name))?;
            if k_val <= 0.0 {
                return Err(format!("材料「{}」导热系数必须为正数 (k={k_val})", mat.name));
            }
            let alpha_k = if mat.k_temp_coeff.trim().is_empty() {
                0.0
            } else {
                eval_f64(&mat.k_temp_coeff, params, &format!("{} 导热温度系数 α_k", mat.name))?
            };
            let _ = writeln!(inp, "*CONDUCTIVITY");
            if alpha_k.abs() <= 1e-15 {
                let _ = writeln!(inp, "{k_val:.8e}");
            } else {
                let t_ref_k = if mat.ref_temp.trim().is_empty() {
                    293.15
                } else {
                    eval_f64(&mat.ref_temp, params, &format!("{} 物性参考温度 T_ref", mat.name))?
                };
                let t1 = t_ref_k + (0.05 - 1.0) / alpha_k;
                let t2 = t_ref_k + (20.0 - 1.0) / alpha_k;
                let (t_lo, t_hi) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
                let k_lo = MaterialDef::eval_k(k_val, alpha_k, t_lo, t_ref_k);
                let k_hi = MaterialDef::eval_k(k_val, alpha_k, t_hi, t_ref_k);
                let separated = (t_ref_k - t_lo) >= 1e-6 && (t_hi - t_ref_k) >= 1e-6;
                if separated
                    && t_lo.is_finite()
                    && t_ref_k.is_finite()
                    && t_hi.is_finite()
                    && k_lo.is_finite()
                    && k_hi.is_finite()
                {
                    let _ = writeln!(inp, "{k_lo:.8e}, {t_lo:.6}");
                    let _ = writeln!(inp, "{k_val:.8e}, {t_ref_k:.6}");
                    let _ = writeln!(inp, "{k_hi:.8e}, {t_hi:.6}");
                } else {
                    let _ = writeln!(inp, "{k_val:.8e}");
                }
            }
            let cp = eval_f64(&mat.cp, params, &format!("{} 比热容 Cp", mat.name))?;
            if cp > 0.0 {
                let _ = writeln!(inp, "*SPECIFIC HEAT");
                let _ = writeln!(inp, "{cp:.8e}");
            }
        }
        if phys == PhysicsKind::ThermalStress {
            let alpha = eval_f64(&mat.thermal_expansion, params, &format!("{} 热膨胀系数 α", mat.name))?;
            let _ = writeln!(inp, "*EXPANSION, ZERO={t_ref_global:.6}");
            let _ = writeln!(inp, "{alpha:.8e}");
        }
        let _ = writeln!(inp, "*SOLID SECTION, ELSET=DOM_{dom}, MATERIAL=MAT_{dom}");
        if matches!(dim_mode, CalculixDimMode::PlaneStress | CalculixDimMode::PlaneStrain) {
            if let Some(ref m2d) = mesh2d {
                let _ = writeln!(inp, "{:.8e}", m2d.thickness);
            }
        }
    }

    // FormAssembly Identity Pairs -> *TIE or *CONTACT PAIR
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    for (pi, pair) in active_pairs.iter().enumerate() {
        let src_faces: Vec<(usize, &'static str)> = pair
            .source_boundaries
            .iter()
            .filter_map(|bid| bnd_surf_faces.get(bid))
            .flat_map(|v| v.iter().copied())
            .collect();
        let dst_faces: Vec<(usize, &'static str)> = pair
            .destination_boundaries
            .iter()
            .filter_map(|bid| bnd_surf_faces.get(bid))
            .flat_map(|v| v.iter().copied())
            .collect();
        if src_faces.is_empty() || dst_faces.is_empty() {
            continue;
        }
        let src_name = format!("PAIR_SRC_{pi}");
        let dst_name = format!("PAIR_DST_{pi}");
        let _ = writeln!(inp, "*SURFACE, NAME={src_name}, TYPE=ELEMENT");
        for &(eid, stag) in &src_faces {
            let _ = writeln!(inp, "{eid}, {stag}");
        }
        let _ = writeln!(inp, "*SURFACE, NAME={dst_name}, TYPE=ELEMENT");
        for &(eid, stag) in &dst_faces {
            let _ = writeln!(inp, "{eid}, {stag}");
        }
        let kn = if pair.contact_stiffness.trim().is_empty() {
            0.0
        } else {
            eval_f64(&pair.contact_stiffness, params, &format!("{} 接触刚度", pair.name))?.max(0.0)
        };
        let hc = if pair.thermal_conductance.trim().is_empty() {
            0.0
        } else {
            eval_f64(&pair.thermal_conductance, params, &format!("{} 接触热导", pair.name))?.max(0.0)
        };
        if kn == 0.0 && hc > 0.0 {
            return Err(format!(
                "CalculiX 接触对「{}」设置了有限接触热导 (hc={hc:.3e})，但接触刚度为 0；CalculiX 需同时设置正的接触刚度以生成 *SURFACE BEHAVIOR 与 *GAP CONDUCTANCE。",
                pair.name
            ));
        }
        if kn > 0.0 && hc == 0.0 && matches!(phys, PhysicsKind::HeatTransfer | PhysicsKind::ThermalStress) {
            return Err(format!(
                "CalculiX 接触对「{}」在传热/热应力物理场下设置了接触刚度 (kn={kn:.3e}) 但接触热导为 0；请同时设置正的接触热导以建立热传递路径，或清空两者以使用 *TIE 绑定。",
                pair.name
            ));
        }
        if kn > 0.0 {
            let _ = writeln!(inp, "*SURFACE INTERACTION, NAME=INT_{pi}");
            let _ = writeln!(inp, "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR");
            let _ = writeln!(inp, "{kn:.8e}");
            if hc > 0.0 && matches!(phys, PhysicsKind::HeatTransfer | PhysicsKind::ThermalStress) {
                let _ = writeln!(inp, "*GAP CONDUCTANCE");
                let _ = writeln!(inp, "{hc:.8e}");
            }
            let _ = writeln!(
                inp,
                "*CONTACT PAIR, INTERACTION=INT_{pi}, TYPE=SURFACE TO SURFACE"
            );
            let _ = writeln!(inp, "{dst_name}, {src_name}");
        } else {
            let _ = writeln!(inp, "*TIE, NAME=PAIR_{pi}");
            let _ = writeln!(inp, "{dst_name}, {src_name}");
        }
    }

    // Initial temperature for ThermalStress or Transient HeatTransfer
    if phys == PhysicsKind::ThermalStress
        || (phys == PhysicsKind::HeatTransfer && study == StudyKind::Transient)
    {
        let t0 = if study == StudyKind::Transient {
            let t_init = eval_f64(&project.study.initial_temp, params, "初始温度 T0")?;
            if phys == PhysicsKind::ThermalStress && (t_init - t_ref_global).abs() > 1e-9 {
                return Err(format!(
                    "CalculiX 瞬态热-结构耦合对常数 *EXPANSION 以初始温度 T0={t_init} K 为零热应变基准，要求初始温度与参考温度 T_ref={t_ref_global} K 一致；如需不同初始温度请使用内置求解器。"
                ));
            }
            t_init
        } else {
            t_ref_global
        };
        let _ = writeln!(inp, "*INITIAL CONDITIONS, TYPE=TEMPERATURE");
        let _ = writeln!(inp, "NALL, {t0:.6}");
    }

    // Classify Roller boundaries as axis-aligned (global DOF) or planar oblique (*TRANSFORM).
    let mut roller_axis_dof: HashMap<u32, usize> = HashMap::new();
    let mut oblique_roller_transforms: BTreeMap<u32, (DVec3, DVec3)> = BTreeMap::new();
    let mut oblique_nodes: HashMap<usize, u32> = HashMap::new();
    if matches!(phys, PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress) {
        for bc in &project.physics.solid.boundaries {
            if bc.kind != SolidBcKind::Roller || !bnd_nodes.contains_key(&bc.boundary) {
                continue;
            }
            if let Some(ref m2d) = mesh2d {
                let Some(edges) = m2d.bnd_edges.get(&bc.boundary) else {
                    continue;
                };
                let mut n_ref: Option<DVec3> = None;
                let mut edge_count = 0usize;
                let mut all_1 = true;
                let mut all_2 = true;
                for e in edges {
                    let pa = m2d.nodes_2d[e.n0 as usize];
                    let pb = m2d.nodes_2d[e.n1 as usize];
                    let dx = pb[0] - pa[0];
                    let dy = pb[1] - pa[1];
                    let len = dx.hypot(dy);
                    if len <= 1e-18 {
                        continue;
                    }
                    edge_count += 1;
                    let unit = DVec3::new(-dy / len, dx / len, 0.0);
                    let u = unit.abs();
                    all_1 &= u.x >= 1.0 - 1e-3 && u.y <= 1e-3;
                    all_2 &= u.y >= 1.0 - 1e-3 && u.x <= 1e-3;
                    match n_ref {
                        None => n_ref = Some(unit),
                        Some(prev) => {
                            if prev.dot(unit).abs() < 1.0 - 1e-6 {
                                return Err(format!(
                                    "CalculiX 导出暂不支持曲面或多法向辊支承边界 (边界 #{})，请改用平面辊支承或内置求解器。",
                                    bc.boundary
                                ));
                            }
                        }
                    }
                }
                let unit = n_ref.ok_or_else(|| {
                    format!(
                        "CalculiX 导出失败: 辊支承边界 #{} 无有效边界边 (edge_count={edge_count})。",
                        bc.boundary
                    )
                })?;
                if all_1 {
                    roller_axis_dof.insert(bc.boundary, 1);
                } else if all_2 {
                    roller_axis_dof.insert(bc.boundary, 2);
                } else {
                    let t1 = DVec3::new(-unit.y, unit.x, 0.0);
                    if let Some(nodes_on_bnd) = bnd_nodes.get(&bc.boundary) {
                        for &nid in nodes_on_bnd {
                            if axi_axis_nodes.contains(&nid) {
                                return Err(format!(
                                    "CalculiX 导出暂不支持与轴对称中心轴 (r=0) 共享节点的倾斜辊支承边界 #{}，请改用内置求解器。",
                                    bc.boundary
                                ));
                            }
                            if let Some(&prev_bnd) = oblique_nodes.get(&nid) {
                                if prev_bnd != bc.boundary {
                                    return Err(format!(
                                        "CalculiX 导出暂不支持共享节点的多个倾斜辊支承边界 (边界 #{prev_bnd} 与 #{})，请改用内置求解器。",
                                        bc.boundary
                                    ));
                                }
                            }
                            oblique_nodes.insert(nid, bc.boundary);
                        }
                    }
                    oblique_roller_transforms.insert(bc.boundary, (unit, t1));
                }
            } else {
                let mut n_ref: Option<DVec3> = None;
                let mut face_count = 0usize;
                let mut all_x = true;
                let mut all_y = true;
                let mut all_z = true;
                for bf in mesh.boundary_faces.iter().filter(|f| f.boundary_id == bc.boundary) {
                    let pa = DVec3::from_array(mesh.nodes[bf.tri[0] as usize]);
                    let pb = DVec3::from_array(mesh.nodes[bf.tri[1] as usize]);
                    let pc = DVec3::from_array(mesh.nodes[bf.tri[2] as usize]);
                    let n = (pb - pa).cross(pc - pa);
                    let len = n.length();
                    if len <= 1e-18 {
                        continue;
                    }
                    face_count += 1;
                    let unit = n / len;
                    let u = unit.abs();
                    all_x &= u.x >= 1.0 - 1e-3 && u.y <= 1e-3 && u.z <= 1e-3;
                    all_y &= u.y >= 1.0 - 1e-3 && u.x <= 1e-3 && u.z <= 1e-3;
                    all_z &= u.z >= 1.0 - 1e-3 && u.x <= 1e-3 && u.y <= 1e-3;
                    match n_ref {
                        None => n_ref = Some(unit),
                        Some(prev) => {
                            if prev.dot(unit).abs() < 1.0 - 1e-6 {
                                return Err(format!(
                                    "CalculiX 导出暂不支持曲面或多法向辊支承边界 (边界 #{})，请改用平面辊支承或内置求解器。",
                                    bc.boundary
                                ));
                            }
                        }
                    }
                }
                let unit = n_ref.ok_or_else(|| {
                    format!(
                        "CalculiX 导出失败: 辊支承边界 #{} 无有效面片 (face_count={face_count})。",
                        bc.boundary
                    )
                })?;
                if all_x {
                    roller_axis_dof.insert(bc.boundary, 1);
                } else if all_y {
                    roller_axis_dof.insert(bc.boundary, 2);
                } else if all_z {
                    roller_axis_dof.insert(bc.boundary, 3);
                } else {
                    let ref_axis = if unit.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
                    let t1 = unit.cross(ref_axis).normalize();
                    if let Some(nodes_on_bnd) = bnd_nodes.get(&bc.boundary) {
                        for &nid in nodes_on_bnd {
                            if let Some(&prev_bnd) = oblique_nodes.get(&nid) {
                                if prev_bnd != bc.boundary {
                                    return Err(format!(
                                        "CalculiX 导出暂不支持共享节点的多个倾斜辊支承边界 (边界 #{prev_bnd} 与 #{})，请改用内置求解器。",
                                        bc.boundary
                                    ));
                                }
                            }
                            oblique_nodes.insert(nid, bc.boundary);
                        }
                    }
                    oblique_roller_transforms.insert(bc.boundary, (unit, t1));
                }
            }
        }
        // Reject nodes shared between an oblique *TRANSFORM roller and any global single-DOF/prescribed BC.
        if !oblique_nodes.is_empty() {
            for bc in &project.physics.solid.boundaries {
                if bc.kind == SolidBcKind::PrescribedDisplacement {
                    if let Some(nodes_on_bnd) = bnd_nodes.get(&bc.boundary) {
                        if let Some(&ob_bnd) = nodes_on_bnd.iter().find_map(|nid| oblique_nodes.get(nid)) {
                            return Err(format!(
                                "CalculiX 导出暂不支持与倾斜辊支承边界 #{ob_bnd} 共享节点的指定全局位移边界 #{}，请改用内置求解器。",
                                bc.boundary
                            ));
                        }
                    }
                } else if bc.kind == SolidBcKind::Roller && roller_axis_dof.contains_key(&bc.boundary) {
                    if let Some(nodes_on_bnd) = bnd_nodes.get(&bc.boundary) {
                        if let Some(&ob_bnd) = nodes_on_bnd.iter().find_map(|nid| oblique_nodes.get(nid)) {
                            return Err(format!(
                                "CalculiX 导出暂不支持与倾斜辊支承边界 #{ob_bnd} 共享节点的轴对齐辊支承边界 #{}，请改用内置求解器。",
                                bc.boundary
                            ));
                        }
                    }
                }
            }
        }
        for (&bid, &(n_dir, t1_dir)) in &oblique_roller_transforms {
            let _ = writeln!(inp, "*TRANSFORM, NSET=BND_{bid}, TYPE=R");
            let _ = writeln!(
                inp,
                "{:.8e}, {:.8e}, {:.8e}, {:.8e}, {:.8e}, {:.8e}",
                n_dir.x, n_dir.y, n_dir.z, t1_dir.x, t1_dir.y, t1_dir.z
            );
        }
    }

    // Helper closures to emit BCs and loads inside a *STEP
    let emit_thermal_bcs = |buf: &mut String| -> Result<(), String> {
        let mut dirichlet_lines = Vec::new();
        let mut dflux_lines = Vec::new();
        let mut film_lines = Vec::new();

        for bc in &project.physics.heat.boundaries {
            if matches!(dim_mode, CalculixDimMode::PlaneStress | CalculixDimMode::PlaneStrain) {
                if let Some(ref m2d) = mesh2d {
                    if m2d.extrusion_plane_bnds.contains(&bc.boundary) {
                        match bc.kind {
                            HeatBcKind::Temperature => {
                                return Err(format!(
                                    "2D 平面应力/应变 CalculiX 导出不支持在包含 ±Z 拉伸平面的边界施加固定温度 (边界 #{})，请在纯侧边施加或切换为 3D 模式",
                                    bc.boundary
                                ));
                            }
                            HeatBcKind::HeatFlux => {
                                let q_val = eval_f64(&bc.value, params, &format!("边界 #{} 热通量", bc.boundary))?;
                                if q_val.abs() > 1e-12 {
                                    return Err(format!(
                                        "2D 平面应力/应变 CalculiX 导出不支持在包含 ±Z 拉伸平面的边界施加非零热通量 (边界 #{}, q={q_val:.4e})，请切换为 3D 模式",
                                        bc.boundary
                                    ));
                                }
                            }
                            HeatBcKind::Convection => {
                                let h_val = eval_f64(&bc.h, params, &format!("边界 #{} 对流系数 h", bc.boundary))?;
                                if h_val.abs() > 1e-12 {
                                    return Err(format!(
                                        "2D 平面应力/应变 CalculiX 导出不支持在包含 ±Z 拉伸平面的边界施加非零对流换热 (边界 #{}, h={h_val:.4e})，请切换为 3D 模式",
                                        bc.boundary
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            if !bnd_nodes.contains_key(&bc.boundary) {
                continue;
            }
            match bc.kind {
                HeatBcKind::Temperature => {
                    let t_val = eval_f64(&bc.value, params, &format!("边界 #{} 固定温度", bc.boundary))?;
                    dirichlet_lines.push(format!("BND_{}, 11, 11, {t_val:.8e}", bc.boundary));
                }
                HeatBcKind::HeatFlux => {
                    let q_val = eval_f64(&bc.value, params, &format!("边界 #{} 热通量", bc.boundary))?;
                    if let Some(faces) = bnd_surf_faces.get(&bc.boundary) {
                        for &(eid, stag) in faces {
                            dflux_lines.push(format!("{eid}, {stag}, {q_val:.8e}"));
                        }
                    }
                }
                HeatBcKind::Convection => {
                    let h_val = eval_f64(&bc.h, params, &format!("边界 #{} 对流系数 h", bc.boundary))?;
                    let t_inf = eval_f64(&bc.t_inf, params, &format!("边界 #{} 环境温度 T_inf", bc.boundary))?;
                    if let Some(faces) = bnd_surf_faces.get(&bc.boundary) {
                        for &(eid, stag) in faces {
                            let ftag = stag.replacen('S', "F", 1);
                            film_lines.push(format!("{eid}, {ftag}, {t_inf:.8e}, {h_val:.8e}"));
                        }
                    }
                }
            }
        }
        for (&dom, eids) in &dom_elems {
            let raw = project.domain_condition_expr(PhysicsKind::HeatTransfer, dom);
            if raw.trim().is_empty() {
                continue;
            }
            if let Ok(q_const) = eval_f64(raw, params, &format!("域 #{} 热源", dom + 1)) {
                if q_const.abs() > 0.0 {
                    dflux_lines.push(format!("DOM_{dom}, BF, {q_const:.8e}"));
                }
            } else {
                // Spatial expression Q(x, y, z): evaluate at each element centroid
                // (using 3-point Gauss-Legendre thickness averaging along the removed axis in 2D).
                const GL3_XI: [f64; 3] = [-0.7745966692414834, 0.0, 0.7745966692414834];
                const GL3_W: [f64; 3] = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
                let mut local_params = params.clone();
                for &ei in eids {
                    let q_e = if let Some(ref m2d) = mesh2d {
                        let t = m2d.tris[ei];
                        let p0 = m2d.nodes_2d[t[0] as usize];
                        let p1 = m2d.nodes_2d[t[1] as usize];
                        let p2 = m2d.nodes_2d[t[2] as usize];
                        let cu = (p0[0] + p1[0] + p2[0]) / 3.0;
                        let cv = (p0[1] + p1[1] + p2[1]) / 3.0;
                        let w_mid = 0.5 * (m2d.w_min + m2d.w_max);
                        let w_half = 0.5 * (m2d.w_max - m2d.w_min);
                        let mut q_avg = 0.0;
                        for (xi, wq) in GL3_XI.iter().zip(GL3_W.iter()) {
                            let w_pt = w_mid + w_half * xi;
                            let (cx, cy, cz) = match dim_mode {
                                CalculixDimMode::Axisymmetric => (cu, w_pt, cv),
                                CalculixDimMode::PlaneStress | CalculixDimMode::PlaneStrain => {
                                    (cu, cv, w_pt)
                                }
                                CalculixDimMode::Solid3D => unreachable!(),
                            };
                            local_params.insert("x".to_owned(), cx);
                            local_params.insert("y".to_owned(), cy);
                            local_params.insert("z".to_owned(), cz);
                            q_avg += wq * eval_f64(raw, &local_params, &format!("域 #{} 空间热源", dom + 1))?;
                        }
                        q_avg
                    } else {
                        let t = oriented_tets[ei];
                        let c = (DVec3::from_array(mesh.nodes[t[0] as usize])
                            + DVec3::from_array(mesh.nodes[t[1] as usize])
                            + DVec3::from_array(mesh.nodes[t[2] as usize])
                            + DVec3::from_array(mesh.nodes[t[3] as usize]))
                            * 0.25;
                        local_params.insert("x".to_owned(), c.x);
                        local_params.insert("y".to_owned(), c.y);
                        local_params.insert("z".to_owned(), c.z);
                        eval_f64(raw, &local_params, &format!("域 #{} 空间热源", dom + 1))?
                    };
                    if q_e.abs() > 0.0 {
                        dflux_lines.push(format!("{}, BF, {q_e:.8e}", ei + 1));
                    }
                }
            }
        }
        if !dirichlet_lines.is_empty() {
            let _ = writeln!(buf, "*BOUNDARY");
            for l in dirichlet_lines {
                let _ = writeln!(buf, "{l}");
            }
        }
        if !dflux_lines.is_empty() {
            let _ = writeln!(buf, "*DFLUX");
            for l in dflux_lines {
                let _ = writeln!(buf, "{l}");
            }
        }
        if !film_lines.is_empty() {
            let _ = writeln!(buf, "*FILM");
            for l in film_lines {
                let _ = writeln!(buf, "{l}");
            }
        }
        Ok(())
    };

    let emit_solid_bcs_and_loads = |buf: &mut String, include_loads: bool| -> Result<(), String> {
        let mut bc_lines = Vec::new();
        let mut nodal_forces: BTreeMap<usize, [f64; 3]> = BTreeMap::new();

        if !axi_axis_nodes.is_empty() {
            bc_lines.push("AXI_AXIS, 1, 1, 0.0".to_owned());
        }

        let (comp0, comp1, out_comp) = match dim_mode {
            CalculixDimMode::Axisymmetric => (0usize, 2usize, 1usize),
            CalculixDimMode::PlaneStress | CalculixDimMode::PlaneStrain => (0usize, 1usize, 2usize),
            CalculixDimMode::Solid3D => (0usize, 1usize, 2usize),
        };

        for bc in &project.physics.solid.boundaries {
            if matches!(dim_mode, CalculixDimMode::PlaneStress | CalculixDimMode::PlaneStrain) {
                if let Some(ref m2d) = mesh2d {
                    if m2d.extrusion_plane_bnds.contains(&bc.boundary) {
                        match bc.kind {
                            SolidBcKind::Roller => {}
                            SolidBcKind::FixedConstraint => {
                                return Err(format!(
                                    "2D 平面应力/应变 CalculiX 导出不支持在包含 ±Z 拉伸平面的边界施加固定约束 (边界 #{})，请在纯侧边施加约束或切换为 3D 模式",
                                    bc.boundary
                                ));
                            }
                            SolidBcKind::PrescribedDisplacement => {
                                if bc.mask[comp0] || bc.mask[comp1] {
                                    return Err(format!(
                                        "2D 平面应力/应变 CalculiX 导出不支持在包含 ±Z 拉伸平面的边界施加面内位移约束 (边界 #{})，请在纯侧边施加或切换为 3D 模式",
                                        bc.boundary
                                    ));
                                }
                                if bc.mask[out_comp] {
                                    let v_out = eval_f64(
                                        &bc.values[out_comp],
                                        params,
                                        &format!("边界 #{} 面外位移分量", bc.boundary),
                                    )?;
                                    if v_out.abs() > 1e-12 {
                                        return Err(format!(
                                            "2D 平面应力/应变 CalculiX 导出不支持在包含 ±Z 拉伸平面的边界施加非零面外位移 (边界 #{}, u_z={v_out:.4e})",
                                            bc.boundary
                                        ));
                                    }
                                }
                            }
                            SolidBcKind::BoundaryLoad if include_loads => {
                                let tx = eval_f64(&bc.values[0], params, &format!("边界 #{} 载荷 X", bc.boundary))?;
                                let ty = eval_f64(&bc.values[1], params, &format!("边界 #{} 载荷 Y", bc.boundary))?;
                                let tz = eval_f64(&bc.values[2], params, &format!("边界 #{} 载荷 Z", bc.boundary))?;
                                if tx.abs() > 1e-12 || ty.abs() > 1e-12 || tz.abs() > 1e-12 {
                                    return Err(format!(
                                        "2D 平面应力/应变 CalculiX 导出不支持在包含 ±Z 拉伸平面的边界施加非零面载荷 (边界 #{})，请改用体积力或切换为 3D 模式",
                                        bc.boundary
                                    ));
                                }
                            }
                            SolidBcKind::BoundaryLoad => {}
                        }
                    }
                }
            }
            if !bnd_nodes.contains_key(&bc.boundary) {
                continue;
            }
            match bc.kind {
                SolidBcKind::FixedConstraint => {
                    if mesh2d.is_some() {
                        bc_lines.push(format!("BND_{}, 1, 2, 0.0", bc.boundary));
                    } else {
                        bc_lines.push(format!("BND_{}, 1, 3, 0.0", bc.boundary));
                    }
                }
                SolidBcKind::PrescribedDisplacement => {
                    if mesh2d.is_some() {
                        if bc.mask[out_comp] {
                            let v_out = eval_f64(
                                &bc.values[out_comp],
                                params,
                                &format!("边界 #{} 面外位移分量", bc.boundary),
                            )?;
                            if v_out.abs() > 1e-12 {
                                return Err(format!(
                                    "2D/轴对称 CalculiX 导出不支持非零面外指定位移 (边界 #{}, 值={v_out:.4e})",
                                    bc.boundary
                                ));
                            }
                        }
                        if bc.mask[comp0] {
                            let v0 = eval_f64(
                                &bc.values[comp0],
                                params,
                                &format!("边界 #{} 面内位移分量 1", bc.boundary),
                            )?;
                            if dim_mode == CalculixDimMode::Axisymmetric
                                && v0.abs() > 1e-12
                                && bnd_nodes
                                    .get(&bc.boundary)
                                    .is_some_and(|ns| ns.iter().any(|nid| axi_axis_nodes.contains(nid)))
                            {
                                return Err(format!(
                                    "2D 轴对称 CalculiX 导出不允许在对称轴 (r=0) 上施加非零径向位移 (边界 #{}, u_r={v0:.4e})",
                                    bc.boundary
                                ));
                            }
                            bc_lines.push(format!("BND_{}, 1, 1, {v0:.8e}", bc.boundary));
                        }
                        if bc.mask[comp1] {
                            let v1 = eval_f64(
                                &bc.values[comp1],
                                params,
                                &format!("边界 #{} 面内位移分量 2", bc.boundary),
                            )?;
                            bc_lines.push(format!("BND_{}, 2, 2, {v1:.8e}", bc.boundary));
                        }
                    } else {
                        for (axis, (&enabled, expr_s)) in bc.mask.iter().zip(bc.values.iter()).enumerate() {
                            if enabled {
                                let v = eval_f64(expr_s, params, &format!("边界 #{} 位移分量 {}", bc.boundary, axis + 1))?;
                                let dof = axis + 1;
                                bc_lines.push(format!("BND_{}, {dof}, {dof}, {v:.8e}", bc.boundary));
                            }
                        }
                    }
                }
                SolidBcKind::Roller => {
                    if let Some(&dof) = roller_axis_dof.get(&bc.boundary) {
                        bc_lines.push(format!("BND_{}, {dof}, {dof}, 0.0", bc.boundary));
                    } else if oblique_roller_transforms.contains_key(&bc.boundary) {
                        // Local axis 1 of *TRANSFORM is aligned with the planar boundary normal.
                        bc_lines.push(format!("BND_{}, 1, 1, 0.0", bc.boundary));
                    } else {
                        return Err(format!(
                            "CalculiX 导出失败: 辊支承边界 #{} 无有效面片。",
                            bc.boundary
                        ));
                    }
                }
                SolidBcKind::BoundaryLoad if include_loads => {
                    let tx = eval_f64(&bc.values[0], params, &format!("边界 #{} 载荷 X", bc.boundary))?;
                    let ty = eval_f64(&bc.values[1], params, &format!("边界 #{} 载荷 Y", bc.boundary))?;
                    let tz = eval_f64(&bc.values[2], params, &format!("边界 #{} 载荷 Z", bc.boundary))?;
                    let t_vec = [tx, ty, tz];
                    if let Some(ref m2d) = mesh2d {
                        if t_vec[out_comp].abs() > 1e-12 {
                            return Err(format!(
                                "2D/轴对称 CalculiX 导出不支持非零面外边界载荷 (边界 #{}, 值={:.4e})",
                                bc.boundary, t_vec[out_comp]
                            ));
                        }
                        let (t1, t2) = (t_vec[comp0], t_vec[comp1]);
                        if t1 != 0.0 || t2 != 0.0 {
                            if let Some(edges) = m2d.bnd_edges.get(&bc.boundary) {
                                for e in edges {
                                    let pa = m2d.nodes_2d[e.n0 as usize];
                                    let pb = m2d.nodes_2d[e.n1 as usize];
                                    let len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
                                    if use_p2 {
                                        let key = if e.n0 < e.n1 { (e.n0, e.n1) } else { (e.n1, e.n0) };
                                        let Some(&mid) = edge_mid.get(&key) else {
                                            continue;
                                        };
                                        let (w0, w1, wm) = if dim_mode == CalculixDimMode::Axisymmetric {
                                            let (r0, r1) = (pa[0], pb[0]);
                                            (
                                                TAU * len * r0 / 6.0,
                                                TAU * len * r1 / 6.0,
                                                TAU * len * (r0 + r1) / 3.0,
                                            )
                                        } else {
                                            let lt = len * m2d.thickness;
                                            (lt / 6.0, lt / 6.0, 2.0 * lt / 3.0)
                                        };
                                        for (ni, w) in [(e.n0, w0), (e.n1, w1), (mid, wm)] {
                                            let ent = nodal_forces.entry(ni as usize + 1).or_insert([0.0; 3]);
                                            ent[0] += t1 * w;
                                            ent[1] += t2 * w;
                                        }
                                    } else {
                                        let (w0, w1) = if dim_mode == CalculixDimMode::Axisymmetric {
                                            let (r0, r1) = (pa[0], pb[0]);
                                            (
                                                TAU * len * (2.0 * r0 + r1) / 6.0,
                                                TAU * len * (r0 + 2.0 * r1) / 6.0,
                                            )
                                        } else {
                                            let half = 0.5 * len * m2d.thickness;
                                            (half, half)
                                        };
                                        for (ni, w) in [(e.n0, w0), (e.n1, w1)] {
                                            let ent = nodal_forces.entry(ni as usize + 1).or_insert([0.0; 3]);
                                            ent[0] += t1 * w;
                                            ent[1] += t2 * w;
                                        }
                                    }
                                }
                            }
                        }
                    } else if tx != 0.0 || ty != 0.0 || tz != 0.0 {
                        for bf in mesh.boundary_faces.iter().filter(|f| f.boundary_id == bc.boundary) {
                            let pa = DVec3::from_array(mesh.nodes[bf.tri[0] as usize]);
                            let pb = DVec3::from_array(mesh.nodes[bf.tri[1] as usize]);
                            let pc = DVec3::from_array(mesh.nodes[bf.tri[2] as usize]);
                            let area = (pb - pa).cross(pc - pa).length() * 0.5;
                            if use_p2 {
                                // Consistent P2 6-node triangle weights: corners = 0, edge mids = area / 3
                                for (u, v) in [
                                    (bf.tri[0], bf.tri[1]),
                                    (bf.tri[1], bf.tri[2]),
                                    (bf.tri[2], bf.tri[0]),
                                ] {
                                    let key = if u < v { (u, v) } else { (v, u) };
                                    if let Some(&mid) = edge_mid.get(&key) {
                                        let w = area / 3.0;
                                        let e = nodal_forces.entry(mid as usize + 1).or_insert([0.0; 3]);
                                        e[0] += tx * w;
                                        e[1] += ty * w;
                                        e[2] += tz * w;
                                    }
                                }
                            } else {
                                let w = area / 3.0;
                                for &ni in &bf.tri {
                                    let e = nodal_forces.entry(ni as usize + 1).or_insert([0.0; 3]);
                                    e[0] += tx * w;
                                    e[1] += ty * w;
                                    e[2] += tz * w;
                                }
                            }
                        }
                    }
                }
                SolidBcKind::BoundaryLoad => {}
            }
        }

        if include_loads {
            for &dom in dom_elems.keys() {
                let raw = project.domain_condition_expr(PhysicsKind::SolidMechanics, dom);
                let fv = eval_vec3_expr(raw, params, &format!("域 #{} 体积力", dom + 1))?;
                if let Some(ref m2d) = mesh2d {
                    if fv[out_comp].abs() > 1e-12 {
                        return Err(format!(
                            "2D/轴对称 CalculiX 导出不支持非零面外体积力 (域 #{}, 值={:.4e})",
                            dom + 1, fv[out_comp]
                        ));
                    }
                    let (f1, f2) = (fv[comp0], fv[comp1]);
                    if f1 != 0.0 || f2 != 0.0 {
                        for &ei in &dom_elems[&dom] {
                            let t = m2d.tris[ei];
                            let p0 = m2d.nodes_2d[t[0] as usize];
                            let p1 = m2d.nodes_2d[t[1] as usize];
                            let p2 = m2d.nodes_2d[t[2] as usize];
                            let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
                            if use_p2 {
                                let t6 = tri6_elems[ei];
                                if dim_mode == CalculixDimMode::Axisymmetric {
                                    let (r0, r1, r2) = (p0[0], p1[0], p2[0]);
                                    for &(l, wq) in &TRI_DUNAVANT6 {
                                        let r_q = l[0] * r0 + l[1] * r1 + l[2] * r2;
                                        let wt = wq * area * TAU * r_q;
                                        let shapes = [
                                            l[0] * (2.0 * l[0] - 1.0),
                                            l[1] * (2.0 * l[1] - 1.0),
                                            l[2] * (2.0 * l[2] - 1.0),
                                            4.0 * l[0] * l[1],
                                            4.0 * l[1] * l[2],
                                            4.0 * l[2] * l[0],
                                        ];
                                        for (k, &nk) in shapes.iter().enumerate() {
                                            let w = wt * nk;
                                            let ent = nodal_forces.entry(t6[k] as usize + 1).or_insert([0.0; 3]);
                                            ent[0] += f1 * w;
                                            ent[1] += f2 * w;
                                        }
                                    }
                                } else {
                                    let w = area * m2d.thickness / 3.0;
                                    for &ni in &t6[3..6] {
                                        let ent = nodal_forces.entry(ni as usize + 1).or_insert([0.0; 3]);
                                        ent[0] += f1 * w;
                                        ent[1] += f2 * w;
                                    }
                                }
                            } else if dim_mode == CalculixDimMode::Axisymmetric {
                                let (r0, r1, r2) = (p0[0], p1[0], p2[0]);
                                let r_sum = r0 + r1 + r2;
                                for (k, &ri) in [r0, r1, r2].iter().enumerate() {
                                    let w = TAU * area * (r_sum + ri) / 12.0;
                                    let ent = nodal_forces.entry(t[k] as usize + 1).or_insert([0.0; 3]);
                                    ent[0] += f1 * w;
                                    ent[1] += f2 * w;
                                }
                            } else {
                                let w = area * m2d.thickness / 3.0;
                                for &ni in &t {
                                    let ent = nodal_forces.entry(ni as usize + 1).or_insert([0.0; 3]);
                                    ent[0] += f1 * w;
                                    ent[1] += f2 * w;
                                }
                            }
                        }
                    }
                } else if fv[0] != 0.0 || fv[1] != 0.0 || fv[2] != 0.0 {
                    for &ei in &dom_elems[&dom] {
                        let t = oriented_tets[ei];
                        let p0 = DVec3::from_array(mesh.nodes[t[0] as usize]);
                        let p1 = DVec3::from_array(mesh.nodes[t[1] as usize]);
                        let p2 = DVec3::from_array(mesh.nodes[t[2] as usize]);
                        let p3 = DVec3::from_array(mesh.nodes[t[3] as usize]);
                        let vol = ((p1 - p0).dot((p2 - p0).cross(p3 - p0))).abs() / 6.0;
                        if use_p2 {
                            // Consistent P2 10-node tet weights: corners = -vol/20, mids = +vol/5
                            let t10 = c3d10_tets[ei];
                            for &ni in &t10[0..4] {
                                let w = -vol / 20.0;
                                let e = nodal_forces.entry(ni as usize + 1).or_insert([0.0; 3]);
                                e[0] += fv[0] * w;
                                e[1] += fv[1] * w;
                                e[2] += fv[2] * w;
                            }
                            for &ni in &t10[4..10] {
                                let w = vol / 5.0;
                                let e = nodal_forces.entry(ni as usize + 1).or_insert([0.0; 3]);
                                e[0] += fv[0] * w;
                                e[1] += fv[1] * w;
                                e[2] += fv[2] * w;
                            }
                        } else {
                            let w = vol * 0.25;
                            for &ni in &t {
                                let e = nodal_forces.entry(ni as usize + 1).or_insert([0.0; 3]);
                                e[0] += fv[0] * w;
                                e[1] += fv[1] * w;
                                e[2] += fv[2] * w;
                            }
                        }
                    }
                }
            }
        }

        if !bc_lines.is_empty() {
            let _ = writeln!(buf, "*BOUNDARY");
            for l in bc_lines {
                let _ = writeln!(buf, "{l}");
            }
        }
        if !nodal_forces.is_empty() {
            let _ = writeln!(buf, "*CLOAD");
            let max_dof = if mesh2d.is_some() { 2 } else { 3 };
            for (nid, f) in nodal_forces {
                let f_out = if let Some(&ob_bid) = oblique_nodes.get(&nid) {
                    let (n_dir, t1_dir) = oblique_roller_transforms[&ob_bid];
                    let t2_dir = n_dir.cross(t1_dir);
                    let fv = DVec3::from_array(f);
                    [fv.dot(n_dir), fv.dot(t1_dir), fv.dot(t2_dir)]
                } else {
                    f
                };
                for (dof_i, &val) in f_out.iter().take(max_dof).enumerate() {
                    if val.abs() > 1e-20 {
                        let _ = writeln!(buf, "{nid}, {}, {val:.8e}", dof_i + 1);
                    }
                }
            }
        }
        Ok(())
    };

    // Emit *STEP(s)
    let nlgeom_tag = if options.nlgeom { ", NLGEOM" } else { "" };
    match study {
        StudyKind::Stationary | StudyKind::Transient => {
            let is_transient = project.study.kind == StudyKind::Transient;
            let (step_header, time_line) = if is_transient {
                let dt = eval_f64(&project.study.time_step, params, "时间步长 Δt")?;
                if project.study.time_steps > 100_000 {
                    return Err(format!(
                        "瞬态总步数过多（当前 {}，上限 100000），请增大时间步长 Δt 或减少总步数",
                        project.study.time_steps
                    ));
                }
                let n_steps = project.study.time_steps.max(1);
                if dt <= 0.0 {
                    return Err(format!("瞬态时间步长必须为正数 (Δt={dt})"));
                }
                let t_end = dt * n_steps as f64;
                if !t_end.is_finite() {
                    return Err(format!("瞬态总时长溢出 (Δt={dt}, steps={n_steps})"));
                }
                (
                    format!("*STEP{nlgeom_tag}, INC={}", n_steps.saturating_mul(10).max(100)),
                    Some(format!("{dt:.8e}, {t_end:.8e}")),
                )
            } else {
                (format!("*STEP{nlgeom_tag}"), None)
            };
            let _ = writeln!(inp, "{step_header}");
            let el_stress_vars = if has_any_plasticity { "S, PEEQ" } else { "S" };
            match phys {
                PhysicsKind::HeatTransfer => {
                    let _ = writeln!(
                        inp,
                        "{}",
                        if is_transient { "*HEAT TRANSFER, DIRECT" } else { "*HEAT TRANSFER, STEADY STATE" }
                    );
                    let _ = writeln!(inp, "{}", time_line.as_deref().unwrap_or("1.0, 1.0"));
                    emit_thermal_bcs(&mut inp)?;
                    let _ = writeln!(inp, "*NODE FILE\nNT");
                }
                PhysicsKind::SolidMechanics => {
                    if let Some(ref tl) = time_line {
                        let _ = writeln!(inp, "*DYNAMIC, DIRECT\n{tl}");
                    } else {
                        let _ = writeln!(inp, "*STATIC");
                    }
                    emit_solid_bcs_and_loads(&mut inp, true)?;
                    let _ = writeln!(inp, "*NODE FILE\nU\n*EL FILE\n{el_stress_vars}");
                }
                PhysicsKind::ThermalStress => {
                    let _ = writeln!(
                        inp,
                        "{}",
                        if is_transient {
                            "*COUPLED TEMPERATURE-DISPLACEMENT, DIRECT"
                        } else {
                            "*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE"
                        }
                    );
                    let _ = writeln!(inp, "{}", time_line.as_deref().unwrap_or("1.0, 1.0"));
                    emit_thermal_bcs(&mut inp)?;
                    emit_solid_bcs_and_loads(&mut inp, true)?;
                    let _ = writeln!(inp, "*NODE FILE\nU, NT\n*EL FILE\n{el_stress_vars}");
                }
                _ => unreachable!(),
            }
            let _ = writeln!(inp, "*END STEP");
        }
        StudyKind::Eigenfrequency => {
            let modes = project.study.eigen_modes.clamp(1, 50);
            let _ = writeln!(inp, "*STEP");
            let _ = writeln!(inp, "*FREQUENCY");
            let _ = writeln!(inp, "{modes}");
            emit_solid_bcs_and_loads(&mut inp, false)?;
            let _ = writeln!(inp, "*NODE FILE");
            let _ = writeln!(inp, "U");
            let _ = writeln!(inp, "*END STEP");
        }
        StudyKind::LinearBuckling => {
            let modes = project.study.buckling_modes.clamp(1, 20);
            // CalculiX *BUCKLE clears prior loads upon entry and computes the internal
            // preload from the BCs and reference loads defined inside the *BUCKLE step.
            let _ = writeln!(inp, "*STEP{nlgeom_tag}");
            let _ = writeln!(inp, "*BUCKLE");
            let _ = writeln!(inp, "{modes}");
            emit_solid_bcs_and_loads(&mut inp, true)?;
            let _ = writeln!(inp, "*NODE FILE");
            let _ = writeln!(inp, "U");
            let _ = writeln!(inp, "*END STEP");
        }
        StudyKind::FrequencyDomain => {
            let (freqs, alpha_d, beta_d) = crate::fem::parse_frequency_sweep(project, params)?;
            let modes = project.study.eigen_modes.clamp(6, 50);

            // Step 1: Extract eigenmodes with STORAGE=YES
            let _ = writeln!(inp, "*STEP");
            let _ = writeln!(inp, "*FREQUENCY, STORAGE=YES");
            let _ = writeln!(inp, "{modes}");
            emit_solid_bcs_and_loads(&mut inp, false)?;
            let _ = writeln!(inp, "*END STEP");

            // Subsequent steps: evaluate each exact requested frequency point so
            // linear, logarithmic, and single-point sweeps match the native solver.
            let mut harmonic_bcs = String::new();
            emit_solid_bcs_and_loads(&mut harmonic_bcs, true)?;
            for (fi, f) in freqs.into_iter().enumerate() {
                let _ = writeln!(inp, "*STEP");
                let _ = writeln!(inp, "*STEADY STATE DYNAMICS");
                let _ = writeln!(inp, "{f:.8e}, {f:.8e}");
                if alpha_d > 0.0 || beta_d > 0.0 {
                    let _ = writeln!(inp, "*MODAL DAMPING, RAYLEIGH");
                    let _ = writeln!(inp, "1, {modes}, {alpha_d:.8e}, {beta_d:.8e}");
                }
                // CalculiX defaults to OP=MOD, so emitting harmonic BCs/loads once avoids
                // duplicating large *CLOAD blocks across every frequency step.
                if fi == 0 {
                    inp.push_str(&harmonic_bcs);
                }
                let _ = writeln!(inp, "*NODE FILE\nU\n*END STEP");
            }
        }
        StudyKind::Parametric | StudyKind::TopologyOptimization => unreachable!(),
    }

    Ok(inp)
}

/// Write `case.inp` into `out_dir` and return its path.
pub fn write_calculix_case(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    out_dir: &Path,
    options: &CalculixOptions,
) -> Result<PathBuf, String> {
    let inp_text = build_calculix_inp(project, params, mesh, options)?;
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("创建 CalculiX 导出目录失败 ({}): {e}", out_dir.display()))?;
    let inp_path = out_dir.join("case.inp");
    std::fs::write(&inp_path, inp_text)
        .map_err(|e| format!("写入 CalculiX .inp 文件失败 ({}): {e}", inp_path.display()))?;
    Ok(inp_path)
}

/// Parsed nodal results for a single step/mode in a CalculiX ASCII `.frd` file.
#[derive(Clone, Debug, Default)]
pub struct FrdStepData {
    pub step_index: usize,
    pub step_value: f64,
    pub displacement: Option<Vec<[f64; 3]>>,
    pub displacement_imag: Option<Vec<[f64; 3]>>,
    pub temperature: Option<Vec<f64>>,
    pub von_mises: Option<Vec<f64>>,
    pub plastic_strain: Option<Vec<f64>>,
}

/// Parse fixed-width 12-character floats from a CalculiX `.frd` `-1` nodal line,
/// falling back to whitespace splitting if the line is shorter or non-standard.
fn parse_frd_node_line(line: &str, n_vals: usize) -> Option<(usize, Vec<f64>)> {
    if !line.starts_with(" -1") {
        return None;
    }
    let rest = &line[3..];
    // Standard CalculiX ASCII .frd format: 10-char node ID + n_vals * 12-char floats
    if rest.len() >= 10 + 12 * n_vals {
        if let Ok(nid) = rest[..10].trim().parse::<usize>() {
            let mut vals = Vec::with_capacity(n_vals);
            let mut ok = true;
            for k in 0..n_vals {
                let s = 10 + k * 12;
                let e = s + 12;
                if let Ok(v) = rest[s..e].trim().parse::<f64>() {
                    vals.push(v);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Some((nid, vals));
            }
        }
    }
    let mut parts = rest.split_whitespace();
    let nid = parts.next()?.parse::<usize>().ok()?;
    let mut vals = Vec::with_capacity(n_vals);
    for _ in 0..n_vals {
        vals.push(parts.next()?.parse::<f64>().ok()?);
    }
    Some((nid, vals))
}

fn von_mises_from_6(s: &[f64]) -> f64 {
    let (sxx, syy, szz, sxy, syz, sxz) = (s[0], s[1], s[2], s[3], s[4], s[5]);
    (0.5 * ((sxx - syy).powi(2)
        + (syy - szz).powi(2)
        + (szz - sxx).powi(2)
        + 6.0 * (sxy * sxy + syz * syz + sxz * sxz)))
        .max(0.0)
        .sqrt()
}

/// Parse a CalculiX ASCII `.frd` file and extract all result steps for the
/// `expected_corner_nodes` corner nodes (`1..=expected_corner_nodes`).
pub fn read_calculix_frd(path: &Path, expected_corner_nodes: usize) -> Result<Vec<FrdStepData>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("读取 CalculiX 结果文件失败 ({}): {e}", path.display()))?;
    parse_calculix_frd_str(&text, expected_corner_nodes)
}

/// Parse CalculiX ASCII `.frd` content from a string.
pub fn parse_calculix_frd_str(text: &str, expected_corner_nodes: usize) -> Result<Vec<FrdStepData>, String> {
    if expected_corner_nodes == 0 {
        return Err("期望节点数为 0，无法解析 .frd".to_owned());
    }
    let mut steps: Vec<FrdStepData> = Vec::new();
    let mut current_block: Option<&'static str> = None;
    let mut cur_step_val = 0.0f64;

    for line in text.lines() {
        if line.starts_with("  100CL") || line.starts_with(" 100CL") {
            // Header format: "  100CL  101 1.000000000..."
            let toks: Vec<&str> = line.split_whitespace().collect();
            cur_step_val = toks
                .get(2)
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(steps.len() as f64 + 1.0);
            current_block = None;
            continue;
        }
        if line.starts_with(" -4") {
            let name = line[3..].split_whitespace().next().unwrap_or("");
            let block_kind = match name {
                "DISP" => Some("DISP"),
                "DISPI" => Some("DISPI"),
                "NDTEMP" => Some("NDTEMP"),
                "STRESS" => Some("STRESS"),
                "PE" | "PEEQ" => Some("PEEQ"),
                _ => None,
            };
            current_block = block_kind;
            if let Some(bk) = block_kind {
                // Attach to last step if its step_value matches and it doesn't already have this field;
                // otherwise start a new FrdStepData.
                let need_new = match steps.last() {
                    None => true,
                    Some(last) => {
                        let same_val = (last.step_value - cur_step_val).abs() <= 1e-12 * cur_step_val.abs().max(1.0);
                        let occupied = match bk {
                            "DISP" => last.displacement.is_some(),
                            "DISPI" => last.displacement_imag.is_some(),
                            "NDTEMP" => last.temperature.is_some(),
                            "STRESS" => last.von_mises.is_some(),
                            "PEEQ" => last.plastic_strain.is_some(),
                            _ => true,
                        };
                        !same_val || occupied
                    }
                };
                if need_new {
                    let idx = steps.len() + 1;
                    steps.push(FrdStepData {
                        step_index: idx,
                        step_value: cur_step_val,
                        ..FrdStepData::default()
                    });
                }
                let st = steps.last_mut().unwrap();
                match bk {
                    "DISP" => st.displacement = Some(vec![[0.0; 3]; expected_corner_nodes]),
                    "DISPI" => st.displacement_imag = Some(vec![[0.0; 3]; expected_corner_nodes]),
                    "NDTEMP" => st.temperature = Some(vec![0.0; expected_corner_nodes]),
                    "STRESS" => st.von_mises = Some(vec![0.0; expected_corner_nodes]),
                    "PEEQ" => st.plastic_strain = Some(vec![0.0; expected_corner_nodes]),
                    _ => {}
                }
            }
            continue;
        }
        if line.starts_with(" -3") {
            current_block = None;
            continue;
        }
        if let Some(bk) = current_block {
            if line.starts_with(" -1") {
                let st = steps.last_mut().unwrap();
                match bk {
                    "DISP" => {
                        if let Some((nid, vals)) = parse_frd_node_line(line, 3) {
                            if nid >= 1 && nid <= expected_corner_nodes {
                                if let Some(arr) = st.displacement.as_mut() {
                                    arr[nid - 1] = [vals[0], vals[1], vals[2]];
                                }
                            }
                        }
                    }
                    "DISPI" => {
                        if let Some((nid, vals)) = parse_frd_node_line(line, 3) {
                            if nid >= 1 && nid <= expected_corner_nodes {
                                if let Some(arr) = st.displacement_imag.as_mut() {
                                    arr[nid - 1] = [vals[0], vals[1], vals[2]];
                                }
                            }
                        }
                    }
                    "NDTEMP" => {
                        if let Some((nid, vals)) = parse_frd_node_line(line, 1) {
                            if nid >= 1 && nid <= expected_corner_nodes {
                                if let Some(arr) = st.temperature.as_mut() {
                                    arr[nid - 1] = vals[0];
                                }
                            }
                        }
                    }
                    "STRESS" => {
                        if let Some((nid, vals)) = parse_frd_node_line(line, 6) {
                            if nid >= 1 && nid <= expected_corner_nodes {
                                if let Some(arr) = st.von_mises.as_mut() {
                                    arr[nid - 1] = von_mises_from_6(&vals);
                                }
                            }
                        }
                    }
                    "PEEQ" => {
                        if let Some((nid, vals)) = parse_frd_node_line(line, 1) {
                            if nid >= 1 && nid <= expected_corner_nodes {
                                if let Some(arr) = st.plastic_strain.as_mut() {
                                    arr[nid - 1] = vals[0];
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if steps.is_empty() {
        return Err("CalculiX .frd 文件中未找到可识别的节点场结果 (DISP / NDTEMP / STRESS)".to_owned());
    }
    Ok(steps)
}

/// Parse eigenfrequencies [Hz] or buckling load factors from a CalculiX `.dat` file.
pub fn parse_calculix_dat_factors(text: &str) -> (Vec<f64>, Vec<f64>) {
    let mut eigen_hz = Vec::new();
    let mut buckling_factors = Vec::new();
    let mut mode = 0u8; // 1 = eigen, 2 = buckling

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.contains("E I G E N V A L U E") {
            mode = 1;
            continue;
        }
        if trimmed.contains("B U C K L I N G") {
            mode = 2;
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with("MODE") || trimmed.starts_with("NO.") {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if mode == 1 && cols.len() >= 4 {
            // MODE NO | EIGENVALUE | REAL PART (rad/time) | REAL PART (cycles/time = Hz)
            if cols[0].parse::<usize>().is_ok() {
                if let Ok(hz) = cols[3].parse::<f64>() {
                    if hz.is_finite() {
                        eigen_hz.push(hz);
                    }
                }
            }
        } else if mode == 2 && cols.len() >= 2 {
            // MODE NO | BUCKLING FACTOR
            if cols[0].parse::<usize>().is_ok() {
                if let Ok(fac) = cols[1].parse::<f64>() {
                    if fac.is_finite() {
                        buckling_factors.push(fac);
                    }
                }
            }
        }
    }
    (eigen_hz, buckling_factors)
}

/// Convert parsed `.frd` steps (+ optional `.dat` factors) into `CaseSolution`s.
#[allow(clippy::too_many_arguments)]
pub fn build_solutions_from_frd(
    steps: Vec<FrdStepData>,
    eigen_hz: &[f64],
    buckling_factors: &[f64],
    mesh: &Arc<MeshData>,
    features: &Arc<Vec<ResolvedFeature>>,
    physics: PhysicsKind,
    study: StudyKind,
    is_p2: bool,
    elapsed_ms: f64,
) -> Result<Vec<Arc<CaseSolution>>, String> {
    let n_nodes = mesh.nodes.len();
    let dof = match physics {
        PhysicsKind::HeatTransfer => n_nodes,
        PhysicsKind::SolidMechanics => 3 * n_nodes,
        PhysicsKind::ThermalStress => 4 * n_nodes,
        _ => n_nodes,
    };
    let mut steps = steps;
    if study == StudyKind::LinearBuckling {
        if buckling_factors.is_empty() {
            return Err(
                "CalculiX 线性屈曲缺少 .dat 屈曲因子数据 (BUCKLING FACTOR OUTPUT)，无法区分预载荷与屈曲模态"
                    .to_owned(),
            );
        }
        if steps.len() == buckling_factors.len() + 1 {
            // CalculiX *BUCKLE writes 1 static preload displacement field before the N buckling modes.
            steps.remove(0);
        } else if steps.len() != buckling_factors.len() {
            return Err(format!(
                "CalculiX 线性屈曲 .frd 步数 ({}) 与 .dat 屈曲因子数 ({}) 不匹配",
                steps.len(),
                buckling_factors.len()
            ));
        }
    }
    let mut out = Vec::with_capacity(steps.len());
    for (idx, st) in steps.into_iter().enumerate() {
        let primary_values = match physics {
            PhysicsKind::HeatTransfer => st
                .temperature
                .clone()
                .ok_or_else(|| "CalculiX .frd 缺少温度场 (NDTEMP)".to_owned())?,
            PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress => {
                if let Some(disp) = &st.displacement {
                    if let Some(disp_im) = &st.displacement_imag {
                        disp.iter()
                            .zip(disp_im.iter())
                            .map(|(re, im)| {
                                (re[0] * re[0]
                                    + re[1] * re[1]
                                    + re[2] * re[2]
                                    + im[0] * im[0]
                                    + im[1] * im[1]
                                    + im[2] * im[2])
                                    .sqrt()
                            })
                            .collect()
                    } else {
                        disp.iter()
                            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                            .collect()
                    }
                } else if let Some(temp) = &st.temperature {
                    temp.clone()
                } else {
                    return Err("CalculiX .frd 缺少位移场 (DISP)".to_owned());
                }
            }
            _ => return Err("不支持的 CalculiX 物理场".to_owned()),
        };

        let mut field_res = FieldResult::from_values(primary_values, physics)?;
        field_res.is_p2 = is_p2;
        if let Some(disp) = st.displacement {
            field_res.displacement = Some(Arc::new(disp));
        }
        if let Some(disp_im) = st.displacement_imag {
            field_res.displacement_imag = Some(Arc::new(disp_im));
        }
        if let Some(temp) = st.temperature {
            field_res.temperature = Some(Arc::new(temp));
        }
        if let Some(vm) = st.von_mises {
            field_res.von_mises = Some(Arc::new(vm));
        }
        if let Some(ep) = st.plastic_strain {
            field_res.plastic_strain = Some(Arc::new(ep));
        }

        let (label, param_val) = match study {
            StudyKind::Eigenfrequency => {
                let hz = eigen_hz.get(idx).copied().unwrap_or(st.step_value);
                field_res.eigenfrequency_hz = Some(hz);
                (format!("CalculiX 模态 #{} (f = {hz:.3} Hz)", idx + 1), Some(hz))
            }
            StudyKind::LinearBuckling => {
                let fac = buckling_factors.get(idx).copied().unwrap_or(st.step_value);
                field_res.buckling_factor = Some(fac);
                (format!("CalculiX 屈曲模态 #{} (λ = {fac:.4})", idx + 1), Some(fac))
            }
            StudyKind::FrequencyDomain => {
                let hz = st.step_value;
                field_res.frequency_hz = Some(hz);
                (format!("CalculiX 频响 f = {hz:.3} Hz"), Some(hz))
            }
            StudyKind::Transient => (
                format!("CalculiX t = {:.4e} s", st.step_value),
                Some(st.step_value),
            ),
            _ => ("CalculiX 稳态求解".to_owned(), Some(st.step_value)),
        };

        let stats = SolveStats {
            iterations: idx + 1,
            final_rel_residual: 0.0,
            initial_residual: 0.0,
            time_ms: elapsed_ms,
            dof,
            nnz: 0,
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 1,
            external: true,
            ..Default::default()
        };
        out.push(Arc::new(CaseSolution {
            physics,
            param_value: param_val,
            param_values: Vec::new(),
            case_label: label,
            step_index: None,
            step_label: None,
            mesh: Arc::clone(mesh),
            features: Arc::clone(features),
            result: field_res,
            stats,
            convergence: vec![ConvergencePoint {
                iter: 1,
                residual: 0.0,
                rel_residual: 0.0,
            }],
        }));
    }
    Ok(out)
}

/// Spawn `ccx -i case` in a background thread, stream logs/progress, honor
/// cancellation, and return parsed `CaseSolution`s via `Sender<SolverMsg>`.
#[allow(clippy::too_many_arguments)]
pub fn spawn_calculix_solver(
    solver_bin: &str,
    work_dir: &Path,
    mesh: Arc<MeshData>,
    features: Arc<Vec<ResolvedFeature>>,
    physics: PhysicsKind,
    study: StudyKind,
    is_p2: bool,
    tx: Sender<SolverMsg>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    let bin = solver_bin.to_owned();
    let dir = work_dir.to_path_buf();
    std::thread::Builder::new()
        .name("calculix-solver".to_owned())
        .spawn(move || {
            let start = Instant::now();
            let _ = std::fs::remove_file(dir.join("case.frd"));
            let _ = std::fs::remove_file(dir.join("case.dat"));
            let mut child = match Command::new(&bin)
                .arg("-i")
                .arg("case")
                .current_dir(&dir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed {
                        message: format!("无法启动 CalculiX ({bin}): {e}"),
                    });
                    return;
                }
            };

            // Drain stdout in a helper thread to prevent pipe deadlock.
            let tx_log = tx.clone();
            let stdout_handle = child.stdout.take().map(|out| {
                std::thread::spawn(move || {
                    let mut step_iter = 0usize;
                    for line in BufReader::new(out).lines().map_while(Result::ok) {
                        let t = line.trim();
                        if t.is_empty() {
                            continue;
                        }
                        if t.starts_with("increment") || t.starts_with("iteration") || t.contains("ERROR") {
                            step_iter += 1;
                            let _ = tx_log.send(SolverMsg::Progress {
                                case: 0,
                                case_count: 1,
                                iter: step_iter,
                                max_iter: 100,
                                residual: 0.0,
                                rel_residual: 0.0,
                                param_value: None,
                            });
                            let _ = tx_log.send(SolverMsg::Log(format!("[ccx] {t}")));
                        }
                    }
                })
            });

            // Drain stderr concurrently to avoid pipe deadlock and capture error diagnostics.
            let stderr_handle = child.stderr.take().map(|err_pipe| {
                std::thread::spawn(move || -> Vec<String> {
                    let mut tail = Vec::new();
                    for line in BufReader::new(err_pipe).lines().map_while(Result::ok) {
                        let t = line.trim().to_owned();
                        if !t.is_empty() {
                            if tail.len() >= 10 {
                                tail.remove(0);
                            }
                            tail.push(t);
                        }
                    }
                    tail
                })
            });

            let status = loop {
                if crate::external::is_cancel_requested(&cancel) {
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
                    Ok(Some(st)) => break st,
                    Ok(None) => std::thread::sleep(Duration::from_millis(80)),
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed {
                            message: format!("等待 CalculiX 进程失败: {e}"),
                        });
                        return;
                    }
                }
            };
            if let Some(h) = stdout_handle {
                let _ = h.join();
            }
            let stderr_tail = stderr_handle
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            if crate::external::is_cancel_requested(&cancel) {
                let _ = tx.send(SolverMsg::Cancelled);
                return;
            }
            if !status.success() {
                let detail = if stderr_tail.is_empty() {
                    String::default()
                } else {
                    format!(" | {}", stderr_tail.join(" ; "))
                };
                let _ = tx.send(SolverMsg::Failed {
                    message: format!("CalculiX 退出码异常: {status}{detail}"),
                });
                return;
            }

            let frd_path = dir.join("case.frd");
            let dat_path = dir.join("case.dat");
            let dim_mode = detect_calculix_inp_dim_mode(&dir.join("case.inp"));
            let steps = if dim_mode == CalculixDimMode::Solid3D {
                match read_calculix_frd(&frd_path, mesh.nodes.len()) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed { message: e });
                        return;
                    }
                }
            } else {
                let m2d = match extract_calculix_2d_mesh(&mesh, dim_mode) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed { message: e });
                        return;
                    }
                };
                match read_calculix_frd(&frd_path, m2d.nodes_2d.len()) {
                    Ok(s) => lift_frd_steps_2d_to_3d(s, &m2d.col_of_3d_node, dim_mode),
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed { message: e });
                        return;
                    }
                }
            };
            let (eigen_hz, buckling_factors) = std::fs::read_to_string(&dat_path)
                .map(|s| parse_calculix_dat_factors(&s))
                .unwrap_or_default();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            let cases = match build_solutions_from_frd(
                steps,
                &eigen_hz,
                &buckling_factors,
                &mesh,
                &features,
                physics,
                study,
                is_p2,
                elapsed_ms,
            ) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
            };
            if crate::external::is_cancel_requested(&cancel) {
                let _ = tx.send(SolverMsg::Cancelled);
                return;
            }
            let total = cases.len();
            for (ci, case) in cases.into_iter().enumerate() {
                let _ = tx.send(SolverMsg::CaseDone {
                    index: ci,
                    solution: case,
                });
            }
            let _ = tx.send(SolverMsg::Finished { cases: total });
        })
        .map_err(|e| format!("创建 CalculiX 后台线程失败: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::generate_mesh;
    use crate::model::{ElementOrder, MeshPreset, PhysicsKind, Project, SolidBc, SolidBcKind, StudyKind};

    #[test]
    fn calculix_export_solid_p1_p2_and_plasticity() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::Stationary;
        let m_idx = p.geometry[0].material;
        p.materials[m_idx].yield_stress = "2.5e8".to_owned();
        p.materials[m_idx].hardening_modulus = "1e9".to_owned();
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: 1,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: 2,
                kind: SolidBcKind::BoundaryLoad,
                values: ["1e6".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();

        let opts = CalculixOptions { nlgeom: true, solver_path: String::new() };
        let inp_p1 = build_calculix_inp(&p, &params, &mesh, &opts).unwrap();
        assert!(inp_p1.contains("*ELEMENT, TYPE=C3D4, ELSET=DOM_0"));
        assert!(inp_p1.contains("*ELASTIC"));
        assert!(inp_p1.contains("*PLASTIC"));
        assert!(inp_p1.contains("*STEP, NLGEOM"));
        assert!(inp_p1.contains("*STATIC"));
        assert!(inp_p1.contains("*BOUNDARY"));
        assert!(inp_p1.contains("*CLOAD"));
        assert!(inp_p1.contains("S, PEEQ"));

        p.mesh.element_order = ElementOrder::QuadraticP2;
        let inp_p2 = build_calculix_inp(&p, &params, &mesh, &opts).unwrap();
        assert!(inp_p2.contains("*ELEMENT, TYPE=C3D10, ELSET=DOM_0"));
    }

    #[test]
    fn calculix_export_buckling_eigen_frequency_and_thermal_stress() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: 1,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: 2,
                kind: SolidBcKind::BoundaryLoad,
                values: ["-1e5".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let opts = CalculixOptions::default();

        p.study.kind = StudyKind::LinearBuckling;
        let inp_buck = build_calculix_inp(&p, &params, &mesh, &opts).unwrap();
        assert!(inp_buck.contains("*BUCKLE"));
        let buckle_pos = inp_buck.find("*BUCKLE").unwrap();
        assert!(inp_buck[buckle_pos..].contains("*CLOAD"));

        p.study.kind = StudyKind::Eigenfrequency;
        let inp_eig = build_calculix_inp(&p, &params, &mesh, &opts).unwrap();
        assert!(inp_eig.contains("*FREQUENCY"));

        p.study.kind = StudyKind::FrequencyDomain;
        let inp_freq = build_calculix_inp(&p, &params, &mesh, &opts).unwrap();
        assert!(inp_freq.contains("*FREQUENCY, STORAGE=YES"));
        assert!(inp_freq.contains("*STEADY STATE DYNAMICS"));

        p.physics.kind = PhysicsKind::ThermalStress;
        p.study.kind = StudyKind::Stationary;
        let inp_ts = build_calculix_inp(&p, &params, &mesh, &opts).unwrap();
        assert!(inp_ts.contains("*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE"));
        assert!(inp_ts.contains("*EXPANSION, ZERO="));
        assert!(inp_ts.contains("U, NT"));
    }

    #[test]
    fn calculix_export_rejects_unsupported_physics_and_studies() {
        let mut p = Project::demo();
        for bad_phys in [
            PhysicsKind::Electrostatics,
            PhysicsKind::ElectricCurrents,
            PhysicsKind::JouleHeating,
            PhysicsKind::ElectroThermalStress,
            PhysicsKind::LaminarFlow,
            PhysicsKind::ConjugateHeatTransfer,
        ] {
            p.physics.kind = bad_phys;
            assert!(validate_calculix_project(&p).is_err());
        }
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::TopologyOptimization;
        assert!(validate_calculix_project(&p).is_err());
        p.physics.kind = PhysicsKind::HeatTransfer;
        p.study.kind = StudyKind::LinearBuckling;
        assert!(validate_calculix_project(&p).is_err());

        // ThermalStress is rejected for Eigenfrequency / FrequencyDomain / LinearBuckling
        p.physics.kind = PhysicsKind::ThermalStress;
        for unsupported in [
            StudyKind::Eigenfrequency,
            StudyKind::FrequencyDomain,
            StudyKind::LinearBuckling,
        ] {
            p.study.kind = unsupported;
            assert!(validate_calculix_project(&p).is_err());
        }

        // Transient adaptive stepping and non-BDF1 time steppers are rejected
        p.physics.kind = PhysicsKind::HeatTransfer;
        p.study.kind = StudyKind::Transient;
        p.study.adaptive_time_step = true;
        assert!(validate_calculix_project(&p).is_err());
        p.study.adaptive_time_step = false;
        p.study.time_stepper = TimeStepperKind::Bdf2;
        assert!(validate_calculix_project(&p).is_err());
        p.study.time_stepper = TimeStepperKind::Bdf1;
        assert!(validate_calculix_project(&p).is_ok());

        // FrequencyDomain supports both linear and log scale via explicit single-frequency steps
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::FrequencyDomain;
        p.study.freq_log_scale = true;
        assert!(validate_calculix_project(&p).is_ok());
    }

    #[test]
    fn calculix_frd_and_dat_parser_roundtrip() {
        // Synthetic CalculiX ASCII .frd with tightly packed negative scientific notation
        let frd = "\
  100CL  101 1.000000000         2                     0    1           1
 -4  DISP        4    1
 -5  D1          1    2    1    0
 -5  D2          1    2    2    0
 -5  D3          1    2    3    0
 -5  ALL         1    2    0    0    1ALL
 -1         1 1.00000E-03-2.00000E-03 3.00000E-03
 -1         2-4.00000E-03 5.00000E-03-6.00000E-03
 -3
 -4  DISPI       4    1
 -1         1 4.00000E-03 0.00000E+00 0.00000E+00
 -1         2 0.00000E+00 0.00000E+00 0.00000E+00
 -3
 -4  STRESS      6    1
 -1         1 1.00000E+08 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00
 -1         2 2.00000E+08 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00
 -3
 -4  NDTEMP      1    1
 -1         1 3.50000E+02
 -1         2 4.00000E+02
 -3
 -4  PEEQ        1    1
 -1         1 0.00000E+00
 -1         2 1.50000E-02
 -3
";
        let steps = parse_calculix_frd_str(frd, 2).unwrap();
        assert_eq!(steps.len(), 1);
        let s0 = &steps[0];
        let disp = s0.displacement.as_ref().unwrap();
        assert!((disp[0][0] - 1e-3).abs() < 1e-12);
        assert!((disp[0][1] + 2e-3).abs() < 1e-12);
        assert!((disp[1][2] + 6e-3).abs() < 1e-12);
        let disp_im = s0.displacement_imag.as_ref().unwrap();
        assert!((disp_im[0][0] - 4e-3).abs() < 1e-12);
        assert!((disp_im[1][0]).abs() < 1e-12);
        let vm = s0.von_mises.as_ref().unwrap();
        assert!((vm[0] - 1e8).abs() < 1e-3);
        assert!((vm[1] - 2e8).abs() < 1e-3);
        let temp = s0.temperature.as_ref().unwrap();
        assert!((temp[0] - 350.0).abs() < 1e-9);
        assert!((temp[1] - 400.0).abs() < 1e-9);
        let peeq = s0.plastic_strain.as_ref().unwrap();
        assert!((peeq[1] - 0.015).abs() < 1e-12);

        let dat = "\
     E I G E N V A L U E   O U T P U T

 MODE NO      EIGENVALUE           FREQUENCY
                           REAL PART          IMAGINARY PART
                           (RAD/TIME)          (CYCLES/TIME)
       1   3.9478418E+05   6.2831853E+02   1.0000000E+02
       2   1.5791367E+06   1.2566371E+03   2.0000000E+02

     B U C K L I N G   F A C T O R   O U T P U T

 MODE NO       BUCKLING
                FACTOR
       1   2.4567890E+00
       2   5.1234560E+00
";
        let (eig, buck) = parse_calculix_dat_factors(dat);
        assert_eq!(eig.len(), 2);
        assert!((eig[0] - 100.0).abs() < 1e-9);
        assert!((eig[1] - 200.0).abs() < 1e-9);
        assert_eq!(buck.len(), 2);
        assert!((buck[0] - 2.456789).abs() < 1e-6);
        assert!((buck[1] - 5.123456).abs() < 1e-6);
    }

    #[test]
    fn calculix_rejects_oblique_roller_and_invalid_contact_pairs() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::Stationary;
        let params = p.param_map();
        let mut mesh = (*generate_mesh(&p, &params).unwrap()).clone();
        // Tilt one boundary face normal on boundary 1 so it is no longer axis-aligned
        if let Some(bf) = mesh.boundary_faces.iter().find(|f| f.boundary_id == 1) {
            let n0 = bf.tri[0] as usize;
            mesh.nodes[n0][0] += 0.17;
            mesh.nodes[n0][1] += 0.13;
            mesh.nodes[n0][2] += 0.11;
        }
        p.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: 1,
            kind: SolidBcKind::Roller,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        let err = build_calculix_inp(&p, &params, &mesh, &CalculixOptions::default()).unwrap_err();
        assert!(err.contains("辊支承"), "unexpected err: {err}");

        // A genuinely planar oblique roller (45-degree rotated mesh) must export via *TRANSFORM.
        let mut p_ob = Project::demo();
        p_ob.mesh.preset = MeshPreset::Coarser;
        p_ob.physics.kind = PhysicsKind::SolidMechanics;
        p_ob.study.kind = StudyKind::Stationary;
        let mut mesh_ob = (*generate_mesh(&p_ob, &params).unwrap()).clone();
        let c45 = std::f64::consts::FRAC_1_SQRT_2;
        for node in &mut mesh_ob.nodes {
            let (x, y) = (node[0], node[1]);
            node[0] = c45 * x - c45 * y;
            node[1] = c45 * x + c45 * y;
        }
        p_ob.physics.solid.domain_sources = vec![crate::model::DomainCondition {
            domain: 0,
            expression: "1000, 0, 0".into(),
        }];
        p_ob.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: 1,
            kind: SolidBcKind::Roller,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        let inp_ob = build_calculix_inp(&p_ob, &params, &mesh_ob, &CalculixOptions::default())
            .expect("planar oblique roller should export via *TRANSFORM");
        assert!(inp_ob.contains("*TRANSFORM, NSET=BND_1, TYPE=R"), "missing *TRANSFORM:
{inp_ob}");
        assert!(inp_ob.contains("BND_1, 1, 1, 0.0"), "missing local DOF-1 roller BC:
{inp_ob}");
        // Global X body force on 45-degree rotated boundary 1 must project into both local DOF 1 and DOF 2.
        let ob_nid = mesh_ob
            .boundary_faces
            .iter()
            .find(|f| f.boundary_id == 1)
            .unwrap()
            .tri[0] as usize
            + 1;
        let cload_section = inp_ob.split("*CLOAD
").nth(1).expect("missing *CLOAD");
        let has_dof1 = cload_section.lines().any(|l| l.starts_with(&format!("{ob_nid}, 1,")));
        let has_dof2 = cload_section.lines().any(|l| l.starts_with(&format!("{ob_nid}, 2,")));
        assert!(
            has_dof1 && has_dof2,
            "oblique roller node {ob_nid} must have projected local DOF 1 & 2 forces:
{cload_section}"
        );

        // Sharing nodes between an oblique roller (bnd 1) and an axis-aligned Z roller (bnd 5) must be rejected.
        p_ob.physics.solid.boundaries.push(SolidBc {
            id: 2,
            boundary: 5,
            kind: SolidBcKind::Roller,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        });
        let err_shared = build_calculix_inp(&p_ob, &params, &mesh_ob, &CalculixOptions::default()).unwrap_err();
        assert!(err_shared.contains("轴对齐辊支承"), "unexpected shared-roller err: {err_shared}");

        // Invalid IdentityPair combinations: hc > 0 with kn == 0, and kn > 0 with hc == 0 in ThermalStress
        let mut p2 = Project::demo();
        p2.mesh.preset = MeshPreset::Coarser;
        p2.physics.kind = PhysicsKind::ThermalStress;
        p2.study.kind = StudyKind::Stationary;
        p2.geometry_finalization = crate::model::GeometryFinalization::FormAssembly;
        p2.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: 1,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        let mut mesh2 = (*generate_mesh(&p2, &params).unwrap()).clone();
        p2.identity_pairs = vec![crate::model::IdentityPair {
            id: 1,
            key: "0-0".to_owned(),
            name: "Pair 1".to_owned(),
            enabled: true,
            domain_a: 0,
            domain_b: 0,
            source_boundaries: vec![1],
            destination_boundaries: vec![2],
            contact_stiffness: "0".to_owned(),
            thermal_conductance: "1e4".to_owned(),
        }];
        mesh2.identity_pairs = p2.identity_pairs.clone();
        let err_hc = build_calculix_inp(&p2, &params, &mesh2, &CalculixOptions::default()).unwrap_err();
        assert!(err_hc.contains("接触刚度"), "unexpected err: {err_hc}");

        p2.identity_pairs[0].contact_stiffness = "1e10".to_owned();
        p2.identity_pairs[0].thermal_conductance = "0".to_owned();
        let err_kn = build_calculix_inp(&p2, &params, &mesh2, &CalculixOptions::default()).unwrap_err();
        assert!(err_kn.contains("接触热导"), "unexpected err: {err_kn}");
    }

    #[test]
    fn calculix_regressions_buckle_preload_vec3_ktemp_material_and_transient_t0() {
        // 1. LinearBuckling FRD with 1 static preload step + 2 buckling modes aligns with 2 .dat factors
        let frd_buckle = "\
  100CL  101 1.000000000         2                     0    1           1
 -4  DISP        4    1
 -1         1 1.00000E-04 0.00000E+00 0.00000E+00
 -1         2 2.00000E-04 0.00000E+00 0.00000E+00
 -3
  100CL  102 2.456789000         2                     0    1           1
 -4  DISP        4    1
 -1         1 1.00000E-02 0.00000E+00 0.00000E+00
 -1         2 2.00000E-02 0.00000E+00 0.00000E+00
 -3
  100CL  103 5.123456000         2                     0    1           1
 -4  DISP        4    1
 -1         1 3.00000E-02 0.00000E+00 0.00000E+00
 -1         2 4.00000E-02 0.00000E+00 0.00000E+00
 -3
";
        let steps = parse_calculix_frd_str(frd_buckle, 2).unwrap();
        assert_eq!(steps.len(), 3);
        let mut p_demo = Project::demo();
        p_demo.mesh.preset = MeshPreset::Coarser;
        let params_demo = p_demo.param_map();
        let mesh_demo = generate_mesh(&p_demo, &params_demo).unwrap();
        let feats_demo = Arc::new(Vec::new());
        let cases = build_solutions_from_frd(
            steps,
            &[],
            &[2.456789, 5.123456],
            &mesh_demo,
            &feats_demo,
            PhysicsKind::SolidMechanics,
            StudyKind::LinearBuckling,
            true,
            10.0,
        )
        .unwrap();
        assert_eq!(cases.len(), 2);
        assert!(cases[0].result.is_p2 && cases[1].result.is_p2);
        assert!((cases[0].result.buckling_factor.unwrap() - 2.456789).abs() < 1e-6);
        assert!((cases[0].result.values[0] - 1e-2).abs() < 1e-9);
        assert!((cases[1].result.buckling_factor.unwrap() - 5.123456).abs() < 1e-6);
        assert!((cases[1].result.values[0] - 3e-2).abs() < 1e-9);
        // Empty .dat buckling factors must be rejected rather than fabricating factors
        let steps_missing = parse_calculix_frd_str(frd_buckle, 2).unwrap();
        assert!(build_solutions_from_frd(
            steps_missing,
            &[],
            &[],
            &mesh_demo,
            &feats_demo,
            PhysicsKind::SolidMechanics,
            StudyKind::LinearBuckling,
            false,
            10.0,
        )
        .is_err());

        // 2. Body force with multi-argument function max(...) + exact frequency grid + hardening 10.0
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::FrequencyDomain;
        p.study.freq_start_hz = "10".into();
        p.study.freq_end_hz = "100".into();
        p.study.freq_steps = 3;
        p.study.freq_log_scale = true;
        p.physics.solid.domain_sources = vec![crate::model::DomainCondition { domain: 0, expression: "max(5, 10), 0, 0".into() }];
        p.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: 1,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let inp_freq = build_calculix_inp(&p, &params, &mesh, &CalculixOptions::default()).unwrap();
        assert_eq!(inp_freq.matches("*STEADY STATE DYNAMICS").count(), 3);
        assert!(inp_freq.contains("1.00000000e1, 1.00000000e1"));
        assert!(inp_freq.contains("1.00000000e2, 1.00000000e2"));

        // 3. Reassigned material on project.geometry overrides stale mesh.domains[0].material,
        //    and nonzero k_temp_coeff emits tabular *CONDUCTIVITY.
        let mut p_heat = Project::demo();
        p_heat.mesh.preset = MeshPreset::Coarser;
        p_heat.physics.kind = PhysicsKind::ThermalStress;
        p_heat.study.kind = StudyKind::Stationary;
        let mesh_h = generate_mesh(&p_heat, &params).unwrap();
        assert!(p_heat.materials.len() >= 2);
        let new_mat = if mesh_h.domains[0].material == 0 { 1 } else { 0 };
        p_heat.geometry[0].material = new_mat;
        p_heat.materials[new_mat].k = "123.4".into();
        p_heat.materials[new_mat].k_temp_coeff = "0.01".into();
        p_heat.materials[new_mat].ref_temp = "300".into();
        p_heat.materials[new_mat].yield_stress = "250e6".into();
        p_heat.materials[new_mat].hardening_modulus = "1e9".into();
        let inp_h = build_calculix_inp(&p_heat, &params, &mesh_h, &CalculixOptions::default()).unwrap();
        assert!(inp_h.contains("1.23400000e2, 300.000000"), "expected tabular k(T) from reassigned material");
        assert!(inp_h.contains(", 10.0\n"), "expected extended *PLASTIC hardening endpoint");

        // 4. Transient ThermalStress rejects initial_temp != ref_temperature
        p_heat.study.kind = StudyKind::Transient;
        p_heat.study.initial_temp = "400".into();
        p_heat.physics.solid.ref_temperature = "300".into();
        let err_t0 = build_calculix_inp(&p_heat, &params, &mesh_h, &CalculixOptions::default()).unwrap_err();
        assert!(err_t0.contains("初始温度"), "unexpected err: {err_t0}");
    }

    #[test]
    fn calculix_export_guards_extreme_ktemp_and_transient_overflow() {
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::HeatTransfer;
        let mat_idx = p.geometry[0].material;
        p.materials[mat_idx].k_temp_coeff = "1e-14".into();
        p.materials[mat_idx].ref_temp = "1e308".into();
        let params = p.param_map();
        let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();
        let inp = build_calculix_inp(&p, &params, &mesh, &CalculixOptions::default()).unwrap();
        assert!(!inp.contains("inf"), "extreme T_ref k(T) must fall back to constant k without inf:\n{inp}");
        let cond_rows: Vec<&str> = inp
            .lines()
            .skip_while(|l| l.trim() != "*CONDUCTIVITY")
            .skip(1)
            .take_while(|l| !l.trim().starts_with('*'))
            .collect();
        assert_eq!(
            cond_rows.len(),
            1,
            "collapsed extreme-T_ref *CONDUCTIVITY table must fall back to a single constant row: {cond_rows:?}"
        );
        assert!(
            !cond_rows[0].contains(','),
            "constant-k fallback row must not carry a temperature column: {:?}",
            cond_rows[0]
        );

        p.materials[mat_idx].k_temp_coeff = "0".into();
        p.materials[mat_idx].ref_temp = "293.15".into();
        p.study.kind = StudyKind::Transient;
        p.study.time_step = "0.01".into();
        p.study.time_steps = 200_000;
        let err_steps = build_calculix_inp(&p, &params, &mesh, &CalculixOptions::default()).unwrap_err();
        assert!(err_steps.contains("步数"), "excessive time_steps must be rejected, got: {err_steps}");

        p.study.time_step = "1e305".into();
        p.study.time_steps = 10_000;
        let err = build_calculix_inp(&p, &params, &mesh, &CalculixOptions::default()).unwrap_err();
        assert!(err.contains("溢出"), "transient t_end overflow must be rejected, got: {err}");
    }

    #[test]
    fn calculix_export_2d_plane_stress_strain_and_axisymmetric_decks() {
        use crate::model::{GeometryFeature, GeometryKind, HeatBc};

        let make_slab = |w: &str, d: &str, h: &str, ox: &str, oy: &str, oz: &str| {
            let mut p = Project::demo();
            p.mesh.preset = MeshPreset::Coarser;
            p.geometry = vec![GeometryFeature {
                name: "Slab".into(),
                kind: GeometryKind::Box {
                    width: w.into(),
                    depth: d.into(),
                    height: h.into(),
                },
                position: [ox.into(), oy.into(), oz.into()],
                material: 0,
            }];
            p
        };

        // 1. PlaneStress P1 (CPS3) and P2 (CPS6)
        let mut p_ps = make_slab("0.10", "0.04", "0.005", "0", "0", "0");
        p_ps.physics.kind = PhysicsKind::SolidMechanics;
        p_ps.physics.solid.formulation = SolidFormulation::PlaneStress;
        let params = p_ps.param_map();
        let mesh_ps = generate_mesh(&p_ps, &params).unwrap();
        let b_xmin = mesh_ps.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
        let b_xmax = mesh_ps.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;
        let b_zmin = mesh_ps.boundaries.iter().find(|b| b.name.contains("-Z")).unwrap().id;
        p_ps.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: b_xmin,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: b_xmax,
                kind: SolidBcKind::BoundaryLoad,
                values: ["1e7".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            // -Z Roller (u_z = 0) is already satisfied by 2D plane assumption and ignored cleanly
            SolidBc {
                id: 3,
                boundary: b_zmin,
                kind: SolidBcKind::Roller,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [false, false, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let opts = CalculixOptions::default();
        let inp_cps3 = build_calculix_inp(&p_ps, &params, &mesh_ps, &opts).unwrap();
        assert!(inp_cps3.contains("*ELEMENT, TYPE=CPS3, ELSET=DOM_0"));
        assert!(inp_cps3.contains("*SOLID SECTION, ELSET=DOM_0, MATERIAL=MAT_0\n5.00000000e-3\n"));
        assert!(inp_cps3.contains(&format!("BND_{b_xmin}, 1, 2, 0.0")));
        assert!(!inp_cps3.contains(&format!("BND_{b_zmin}")));

        p_ps.mesh.element_order = ElementOrder::QuadraticP2;
        let inp_cps6 = build_calculix_inp(&p_ps, &params, &mesh_ps, &opts).unwrap();
        assert!(inp_cps6.contains("*ELEMENT, TYPE=CPS6, ELSET=DOM_0"));

        // 2. PlaneStrain P1 (CPE3) and P2 (CPE6)
        p_ps.physics.solid.formulation = SolidFormulation::PlaneStrain;
        p_ps.mesh.element_order = ElementOrder::LinearP1;
        let inp_cpe3 = build_calculix_inp(&p_ps, &params, &mesh_ps, &opts).unwrap();
        assert!(inp_cpe3.contains("*ELEMENT, TYPE=CPE3, ELSET=DOM_0"));
        p_ps.mesh.element_order = ElementOrder::QuadraticP2;
        let inp_cpe6 = build_calculix_inp(&p_ps, &params, &mesh_ps, &opts).unwrap();
        assert!(inp_cpe6.contains("*ELEMENT, TYPE=CPE6, ELSET=DOM_0"));

        // 3. Axisymmetric Solid (CAX3) touching r = 0 emits AXI_AXIS u_r = 0 and omits thickness line
        let mut p_axi = make_slab("0.05", "0.005", "0.04", "0.025", "0", "0");
        p_axi.physics.kind = PhysicsKind::SolidMechanics;
        p_axi.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
        let params_axi = p_axi.param_map();
        let mesh_axi = generate_mesh(&p_axi, &params_axi).unwrap();
        let b_zmin_axi = mesh_axi.boundaries.iter().find(|b| b.name.contains("-Z")).unwrap().id;
        let b_xmax_axi = mesh_axi.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;
        p_axi.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: b_zmin_axi,
                kind: SolidBcKind::Roller,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [false, false, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: b_xmax_axi,
                kind: SolidBcKind::BoundaryLoad,
                values: ["1e6".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let inp_cax3 = build_calculix_inp(&p_axi, &params_axi, &mesh_axi, &opts).unwrap();
        assert!(inp_cax3.contains("*ELEMENT, TYPE=CAX3, ELSET=DOM_0"));
        assert!(inp_cax3.contains("*NSET, NSET=AXI_AXIS"));
        assert!(inp_cax3.contains("AXI_AXIS, 1, 1, 0.0"));
        assert!(!inp_cax3.contains("*SOLID SECTION, ELSET=DOM_0, MATERIAL=MAT_0\n5.00000000e-3"));

        // 4. Axisymmetric HeatTransfer (CAX3) uses S1..S3 and F1..F3 (never S4/F4)
        let mut p_heat = make_slab("0.05", "0.005", "0.04", "0.075", "0", "0");
        p_heat.physics.kind = PhysicsKind::HeatTransfer;
        p_heat.physics.heat.axisymmetric = true;
        let params_h = p_heat.param_map();
        let mesh_h = generate_mesh(&p_heat, &params_h).unwrap();
        let b_xmin_h = mesh_h.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
        let b_xmax_h = mesh_h.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;
        let b_zmax_h = mesh_h.boundaries.iter().find(|b| b.name.contains("+Z")).unwrap().id;
        p_heat.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: b_xmin_h,
                kind: HeatBcKind::Temperature,
                value: "400".into(),
                h: "0".into(),
                t_inf: "293.15".into(),
                selection: None,
                named_selection_id: None,
            },
            HeatBc {
                id: 2,
                boundary: b_xmax_h,
                kind: HeatBcKind::Convection,
                value: "0".into(),
                h: "25".into(),
                t_inf: "300".into(),
                selection: None,
                named_selection_id: None,
            },
            HeatBc {
                id: 3,
                boundary: b_zmax_h,
                kind: HeatBcKind::HeatFlux,
                value: "500".into(),
                h: "0".into(),
                t_inf: "293.15".into(),
                selection: None,
                named_selection_id: None,
            },
        ];
        let inp_heat = build_calculix_inp(&p_heat, &params_h, &mesh_h, &opts).unwrap();
        assert!(inp_heat.contains("*ELEMENT, TYPE=CAX3, ELSET=DOM_0"));
        assert!(inp_heat.contains("*HEAT TRANSFER, STEADY STATE"));
        assert!(inp_heat.contains("*FILM"));
        assert!(inp_heat.contains("*DFLUX"));
        assert!(!inp_heat.contains(", S4") && !inp_heat.contains(", F4"));
    }

    #[test]
    fn calculix_2d_rejects_out_of_plane_bcs_negative_radius_and_non_extruded_mesh() {
        use crate::model::{GeometryFeature, GeometryKind};

        // 1. Out-of-plane prescribed displacement and load rejected in PlaneStress
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.physics.solid.formulation = SolidFormulation::PlaneStress;
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let b_xmax = mesh.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;
        let opts = CalculixOptions::default();

        p.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: b_xmax,
            kind: SolidBcKind::PrescribedDisplacement,
            values: ["0".into(), "0".into(), "1e-4".into()],
            mask: [false, false, true],
            selection: None,
            named_selection_id: None,
        }];
        assert!(build_calculix_inp(&p, &params, &mesh, &opts).is_err());

        p.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: b_xmax,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "0".into(), "1e5".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        assert!(build_calculix_inp(&p, &params, &mesh, &opts).is_err());

        // 2. Negative radius rejected in Axisymmetric
        p.physics.solid.boundaries.clear();
        p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
        assert!(build_calculix_inp(&p, &params, &mesh, &opts).is_err());

        // 3. Non-extruded 3D sphere mesh rejected in PlaneStress
        let mut p_sph = Project::demo();
        p_sph.mesh.preset = MeshPreset::Coarser;
        p_sph.physics.kind = PhysicsKind::SolidMechanics;
        p_sph.physics.solid.formulation = SolidFormulation::PlaneStress;
        p_sph.geometry = vec![GeometryFeature {
            name: "Sphere".into(),
            kind: GeometryKind::Sphere {
                radius: "0.05".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        let params_s = p_sph.param_map();
        let mesh_s = generate_mesh(&p_sph, &params_s).unwrap();
        assert!(build_calculix_inp(&p_sph, &params_s, &mesh_s, &opts).is_err());

        // 4. PlaneStress ±Z FixedConstraint, ±Z nonzero BoundaryLoad, and ±Z nonzero HeatFlux rejected
        let b_zmin = mesh.boundaries.iter().find(|b| b.name.contains("-Z")).unwrap().id;
        let b_zmax = mesh.boundaries.iter().find(|b| b.name.contains("+Z")).unwrap().id;
        p.physics.solid.formulation = SolidFormulation::PlaneStress;
        p.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: b_zmin,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        assert!(build_calculix_inp(&p, &params, &mesh, &opts).is_err());

        p.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: b_zmax,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "0".into(), "1e5".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        assert!(build_calculix_inp(&p, &params, &mesh, &opts).is_err());

        p.physics.kind = PhysicsKind::ThermalStress;
        p.physics.solid.boundaries.clear();
        p.physics.heat.boundaries = vec![crate::model::HeatBc {
            id: 1,
            boundary: b_zmax,
            kind: HeatBcKind::HeatFlux,
            value: "500".into(),
            h: "0".into(),
            t_inf: "293.15".into(),
            selection: None,
            named_selection_id: None,
        }];
        assert!(build_calculix_inp(&p, &params, &mesh, &opts).is_err());

        // 5. Through-thickness z^2 heat source produces nonzero thickness-averaged BF (not zero at z=0)
        p.physics.heat.boundaries.clear();
        p.physics.heat.domain_sources = vec![crate::model::DomainCondition { domain: 0, expression: "1e12*z*z".into() }];
        let inp_z2 = build_calculix_inp(&p, &params, &mesh, &opts).unwrap();
        assert!(inp_z2.contains("*DFLUX") && inp_z2.contains(", BF, "), "z^2 source must not vanish at z=0");

        // 6. Ultra-thin slab (thickness 1e-8 << diag 0.1) still distinguishes lateral boundaries
        let mut p_thin = Project::demo();
        p_thin.mesh.preset = MeshPreset::Coarser;
        p_thin.physics.kind = PhysicsKind::SolidMechanics;
        p_thin.physics.solid.formulation = SolidFormulation::PlaneStress;
        p_thin.geometry = vec![GeometryFeature {
            name: "ThinSlab".into(),
            kind: GeometryKind::Box {
                width: "0.10".into(),
                depth: "0.04".into(),
                height: "1e-8".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        let params_t = p_thin.param_map();
        let mesh_t = generate_mesh(&p_thin, &params_t).unwrap();
        let b_xmin_t = mesh_t.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
        p_thin.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: b_xmin_t,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        let inp_thin = build_calculix_inp(&p_thin, &params_t, &mesh_t, &opts).unwrap();
        assert!(inp_thin.contains(&format!("*NSET, NSET=BND_{b_xmin_t}")));

        // 7. Mixed boundary group spanning both +Z extrusion face and +X lateral face must still be rejected
        let mut mixed_mesh = (*mesh).clone();
        for bf in &mut mixed_mesh.boundary_faces {
            if bf.boundary_id == b_zmax {
                bf.boundary_id = b_xmax;
            }
        }
        p.physics.kind = PhysicsKind::ThermalStress;
        p.physics.solid.formulation = SolidFormulation::PlaneStress;
        p.physics.heat.domain_sources.clear();
        p.physics.solid.boundaries.clear();
        p.physics.heat.boundaries = vec![crate::model::HeatBc {
            id: 1,
            boundary: b_xmax,
            kind: HeatBcKind::HeatFlux,
            value: "500".into(),
            h: "0".into(),
            t_inf: "293.15".into(),
            selection: None,
            named_selection_id: None,
        }];
        assert!(build_calculix_inp(&p, &params, &mixed_mesh, &opts).is_err());

        p.physics.heat.boundaries.clear();
        p.physics.solid.boundaries = vec![SolidBc {
            id: 1,
            boundary: b_xmax,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        }];
        assert!(build_calculix_inp(&p, &params, &mixed_mesh, &opts).is_err());
    }
}
