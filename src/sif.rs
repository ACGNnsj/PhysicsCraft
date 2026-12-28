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
use crate::model::{HeatBcKind, HeatPhysics, PhysicsKind, Project};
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

/// Format a value for the mesh and SIF text: enough precision to round-trip a
/// coordinate, without exponent noise.
fn fmt(v: f64) -> String {
    format!("{v:.9}")
}

/// Write `case.sif`, `ELMERSOLVER_STARTINFO`, and the native Elmer mesh into
/// `dir`; returns the path to `case.sif`.
pub fn write_elmer_case(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    dir: &Path,
) -> Result<PathBuf, String> {
    if project.physics.kind != PhysicsKind::HeatTransfer {
        return Err(format!(
            "Elmer 导出目前只支持固体传热（当前物理场为 {}）",
            physics_label(project.physics.kind)
        ));
    }
    if mesh.nodes.is_empty() || mesh.tets.is_empty() {
        return Err("网格为空：请先生成网格再导出 Elmer 案例".to_owned());
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("无法创建导出目录: {e}"))?;
    let mortar_plan = plan_elmer_mortar(project, mesh)?;
    write_elmer_mesh(mesh, &mortar_plan, dir)?;
    let sif = build_sif_with_plan(project, params, mesh, &mortar_plan)?;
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
                BinOp::Rem => format!("({ma} - floor({ma} / {mb}) * {mb})"),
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

/// Format a volumetric heat source expression `Q` [W/m³] into an Elmer SIF
/// `Heat Source` clause (specific per-mass source `Q / rho` [W/kg]).
fn format_heat_source_sif(
    expr_str: &str,
    params: &HashMap<String, f64>,
    rho: f64,
) -> Result<String, String> {
    let trimmed = expr_str.trim();
    if trimmed.is_empty() {
        return Ok("  Heat Source = Real 0.0\n".to_owned());
    }
    let ast = crate::expr::parse(trimmed).map_err(|e| format!("热源表达式解析失败: {e}"))?;
    if uses_spatial_coords(&ast) {
        let matc = expr_to_matc(&ast, params)?;
        let scaled = if rho.abs() > 0.0 {
            format!("({matc}) / {}", fmt(rho))
        } else {
            matc
        };
        return Ok(format!(
            "  Heat Source = Variable Coordinate\n    Real MATC \"{scaled}\"\n"
        ));
    }
    let q = eval_or(params, trimmed, 0.0);
    let q_mass = if rho.abs() > 0.0 { q / rho } else { q };
    Ok(format!("  Heat Source = Real {}\n", fmt(q_mass)))
}

/// Per-face boundary ID remapping for Elmer Mortar BCs so each active FormAssembly identity pair
/// targets only its exact contacting triangles (preserving exposed partial-face triangles and
/// allowing multiple pairs to touch disjoint patches of the same face bin).
struct ElmerMortarPlan {
    face_boundary_ids: Vec<u32>,
    extra_names: Vec<(u32, String)>,
    /// `(pair_id, src_patch_bid, dst_patch_bid)` for every active mortar pair.
    pairs: Vec<(u32, u32, u32)>,
}

fn plan_elmer_mortar(project: &Project, mesh: &MeshData) -> Result<ElmerMortarPlan, String> {
    let mut face_boundary_ids: Vec<u32> = mesh.boundary_faces.iter().map(|f| f.boundary_id).collect();
    let active = project.active_identity_pairs(&mesh.identity_pairs);
    if active.is_empty() {
        return Ok(ElmerMortarPlan {
            face_boundary_ids,
            extra_names: Vec::new(),
            pairs: Vec::new(),
        });
    }

    let explicit_bnds: std::collections::HashSet<u32> = project
        .physics
        .heat
        .boundaries
        .iter()
        .map(|bc| bc.boundary)
        .collect();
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
        for s in &src_items {
            grid.query_unique(s.mn - pad, s.mx + pad, &mut visited, &mut stamp, |ti| {
                let d = &dst_items[ti];
                if s.outward.dot(d.outward) > -0.7 {
                    return false;
                }
                if coplanar_triangle_overlap(s.pts, d.pts, tol).is_some() {
                    src_hits.insert(s.face_idx);
                    dst_hits.insert(d.face_idx);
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
    }

    Ok(ElmerMortarPlan {
        face_boundary_ids,
        extra_names,
        pairs,
    })
}

/// Build the ElmerSolver input deck for a steady heat-transfer project.
fn build_sif(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
) -> Result<String, String> {
    let plan = plan_elmer_mortar(project, mesh)?;
    build_sif_with_plan(project, params, mesh, &plan)
}

fn build_sif_with_plan(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    mortar_plan: &ElmerMortarPlan,
) -> Result<String, String> {
    let heat: &HeatPhysics = &project.physics.heat;
    let t0 = eval_or(
        params,
        &heat
            .boundaries
            .iter()
            .find(|b| matches!(b.kind, HeatBcKind::Temperature))
            .map(|b| b.value.clone())
            .unwrap_or_else(|| "293.15".into()),
        293.15,
    );
    let mut s = String::new();
    s.push_str("Header\n  CHECK KEYWORDS Warn\n  Mesh DB \".\" \"mesh\"\nEnd\n\n");
    s.push_str("Simulation\n");
    s.push_str("  Coordinate System = Cartesian\n  Simulation Type = Steady state\n");
    s.push_str("  Steady State Max Iterations = 30\n  Output Intervals = 1\nEnd\n\n");
    let n_domains = mesh.domains.len().max(1);
    let material_of = |d: usize| -> usize {
        mesh.domains
            .get(d)
            .map(|x| x.material.min(project.materials.len().saturating_sub(1)))
            .unwrap_or(0)
    };
    // Materials are emitted per *distinct* material id (Elmer validates the
    // `Material = n` reference against the number of Material sections), while
    // Body / Body Force / Initial Condition sections stay 1-based over domains.
    let mut mats = String::new();
    let mut mat_ids: Vec<usize> = Vec::new();
    for d in 0..n_domains {
        let mid = material_of(d);
        if !mat_ids.contains(&mid) {
            mat_ids.push(mid);
        }
    }
    let material_number = |d: usize| -> usize {
        mat_ids
            .iter()
            .position(|m| *m == material_of(d))
            .unwrap_or(0)
            + 1
    };
    for (i, mid) in mat_ids.iter().enumerate() {
        let mat = project.materials.get(*mid);
        let name = mat.map(|x| x.name.as_str()).unwrap_or("solid");
        let k = mat.map(|x| eval_or(params, &x.k, 1.0)).unwrap_or(1.0);
        let rho = mat.map(|x| eval_or(params, &x.rho, 1.0)).unwrap_or(1.0);
        let cp = mat.map(|x| eval_or(params, &x.cp, 1.0)).unwrap_or(1.0);
        mats.push_str(&format!(
            "Material {}\n  Name = \"{name}\"\n  Heat Conductivity = Real {}\n  Density = Real {}\n  Specific Heat = Real {}\nEnd\n\n",
            i + 1,
            fmt(k),
            fmt(rho),
            fmt(cp)
        ));
    }
    s.push_str(&mats);
    for d in 1..=n_domains {
        let name = mesh.domains.get(d - 1).map(|x| x.name.as_str()).unwrap_or("body");
        s.push_str(&format!(
            "Body {}\n  Name = \"{name}\"\n  Target Bodies(1) = {}\n  Equation = 1\n  Body Force = {}\n  Initial Condition = {}\n  Material = {}\nEnd\n\n",
            d,
            d,
            d,
            d,
            material_number(d - 1)
        ));
    }
    s.push_str("Equation 1\n  Name = \"Heat Equation\"\n  Active Solvers(1) = 1\nEnd\n\n");
    for d in 1..=n_domains {
        let expr_str = heat
            .domain_sources
            .iter()
            .find(|c| c.domain == d - 1)
            .map(|c| c.expression.as_str())
            .unwrap_or("0");
        let rho = project
            .materials
            .get(material_of(d - 1))
            .map(|m| eval_or(params, &m.rho, 1.0))
            .unwrap_or(1.0);
        // Elmer's `Heat Source` is a specific (per-mass) source: the equation's
        // right-hand side is rho * Heat Source, so a volumetric source Q [W/m³]
        // must be divided by the density to match the internal solver.
        let hs = format_heat_source_sif(expr_str, params, rho)?;
        s.push_str(&format!("Body Force {d}\n{hs}End\n\n"));
    }
    for d in 1..=n_domains {
        s.push_str(&format!(
            "Initial Condition {d}\n  Temperature = Real {}\nEnd\n\n",
            fmt(t0)
        ));
    }
    // ResultOutputSolver writes an ASCII VTU so the nodal field can be read
    // back without a VTK dependency.
    s.push_str(
        "Solver 2\n  Exec Solver = After Saving\n  Equation = ResultOutput\n  Procedure = \"ResultOutputSolve\" \"ResultOutputSolver\"\n  Output File Name = case\n  Output Format = Vtu\n  Ascii Output = Logical True\n  Binary Output = Logical False\n  Single Precision = Logical False\nEnd\n\n",
    );
    let remaining_bnds: std::collections::HashSet<u32> =
        mortar_plan.face_boundary_ids.iter().copied().collect();
    let mortar_solver_kw = if mortar_plan.pairs.is_empty() {
        ""
    } else {
        "  Apply Mortar BCs = Logical True\n"
    };
    s.push_str(&format!(
        "Solver 1\n  Equation = Heat\n  Procedure = \"HeatSolve\" \"HeatSolver\"\n  Variable = Temperature\n  Variable DOFs = 1\n  Steady State Convergence Tolerance = 1.0e-6\n  Linear System Solver = Iterative\n  Linear System Iterative Method = BiCGStab\n  Linear System Max Iterations = 1000\n  Linear System Convergence Tolerance = 1.0e-10\n  Linear System Preconditioning = ILU0\n{mortar_solver_kw}  Exec Solver = Always\nEnd\n\n"
    ));
    let mut bc_no = 1u32;
    let mut seen: Vec<u32> = Vec::new();
    for b in &mesh.boundaries {
        if seen.contains(&b.id) || !remaining_bnds.contains(&b.id) {
            continue;
        }
        seen.push(b.id);
        let name = b.name.clone();
        let applied: Vec<&crate::model::HeatBc> =
            heat.boundaries.iter().filter(|bc| bc.boundary == b.id).collect();
        let (body, comment) = match applied.first().map(|bc| &bc.kind) {
            Some(HeatBcKind::Temperature) => {
                let v = applied.first().map(|bc| eval_or(params, &bc.value, t0)).unwrap_or(t0);
                (format!("  Temperature = Real {}\n", fmt(v)), String::new())
            }
            Some(HeatBcKind::HeatFlux) => {
                let v = applied.first().map(|bc| eval_or(params, &bc.value, 0.0)).unwrap_or(0.0);
                (
                    format!("  Heat Flux BC = Logical True\n  Heat Flux = Real {}\n", fmt(v)),
                    String::new(),
                )
            }
            Some(HeatBcKind::Convection) => {
                let h = applied.first().map(|bc| eval_or(params, &bc.h, 0.0)).unwrap_or(0.0);
                let ti = applied.first().map(|bc| eval_or(params, &bc.t_inf, t0)).unwrap_or(t0);
                (
                    format!(
                        "  Heat Transfer Coefficient = Real {}\n  External Temperature = Real {}\n",
                        fmt(h),
                        fmt(ti)
                    ),
                    String::new(),
                )
            }
            None => (
                "  Heat Flux BC = Logical True\n  Heat Flux = Real 0.0\n".to_owned(),
                "  ! Default adiabatic face\n".to_owned(),
            ),
        };
        s.push_str(&format!(
            "Boundary Condition {bc_no}\n  Name = \"{name}\"\n  Target Boundaries(1) = {}\n{comment}{body}End\n\n",
            b.id
        ));
        bc_no += 1;
    }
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
    Ok(s)
}

fn eval_or(params: &HashMap<String, f64>, expr: &str, default: f64) -> f64 {
    crate::expr::eval(expr, params).unwrap_or(default)
}

fn physics_label(kind: PhysicsKind) -> &'static str {
    match kind {
        PhysicsKind::HeatTransfer => "固体传热",
        PhysicsKind::Electrostatics => "静电场",
    }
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
    let mut values = Vec::with_capacity(expected_nodes);
    for tok in text[body_start..body_end].split_whitespace() {
        let v: f64 = tok.parse().map_err(|e| format!("解析数值失败({tok}): {e}"))?;
        values.push(v);
    }
    if values.len() != expected_nodes {
        return Err(format!(
            "VTU 节点数不匹配: 期望 {expected_nodes}, 实际 {}",
            values.len()
        ));
    }
    Ok(values)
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
pub fn spawn_elmer_solver(
    solver_path: &str,
    case_dir: &Path,
    mesh: Arc<MeshData>,
    features: Vec<ResolvedFeature>,
    physics: PhysicsKind,
    tx: Sender<SolverMsg>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    const ELMER_MAX_ITER: u32 = 1000;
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
        let values = match read_vtu_scalar(&vtu, "temperature", mesh.nodes.len()) {
            Ok(v) => v,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
        };
        let result = match FieldResult::from_values(values, physics) {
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
            features,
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
            physics,
            case_label: "ElmerSolver (稳态)".to_owned(),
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
    fn elmer_export_rejects_non_heat_physics() {
        let (mut project, params, mesh) = demo_case();
        project.physics.kind = PhysicsKind::Electrostatics;
        let dir = std::env::temp_dir().join("physiccraft_elmer_export_es");
        assert!(write_elmer_case(&project, &params, &mesh, &dir).is_err());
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
}
