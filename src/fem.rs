//! Zero-dependency 3D finite-element solver for steady heat transfer and
//! electrostatics using linear tetrahedra, CSR sparse matrices and a
//! Jacobi-preconditioned conjugate gradient solver.

use crate::expr::{self, Expr};
use crate::geometry::{resolve_features, ResolvedFeature};
use crate::mesh::{boundary_face_outward_normals, coplanar_triangle_overlap, generate_mesh, triangle_barycentric, MeshData, UniformGrid3D};
use crate::model::{
    evaluate_project_parameters, parse_sweep_values, CurrentBcKind, ElectroBcKind, HeatBcKind,
    PhysicsKind, Project, SolidBcKind, EPS0,
};
use glam::DVec3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

pub const CANCELLED_MSG: &str = "已取消求解";

#[derive(Clone, Debug)]
pub struct FieldResult {
    pub values: Vec<f64>,
    /// Secondary coupled field (e.g. electric potential V [V] in JouleHeating mode).
    pub secondary_values: Option<Arc<Vec<f64>>>,
    /// Nodal 3D displacement vector [u_x, u_y, u_z] [m] in SolidMechanics mode.
    pub displacement: Option<Arc<Vec<[f64; 3]>>>,
    /// Nodal volume-averaged von Mises stress [Pa] in SolidMechanics mode.
    pub von_mises: Option<Arc<Vec<f64>>>,
    pub field: String,
    pub field_name: String,
    pub unit: String,
    pub min: f64,
    pub max: f64,
    pub avg: f64,
    pub argmax_node: usize,
}

impl FieldResult {
    pub fn from_values(values: Vec<f64>, physics: PhysicsKind) -> Result<Self, String> {
        if values.is_empty() {
            return Err("求解结果为空".to_owned());
        }
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut sum = 0.0;
        let mut argmax = 0usize;
        for (i, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err("求解结果中出现非有限数值（NaN/Inf）".to_owned());
            }
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
                argmax = i;
            }
            sum += v;
        }
        let avg = sum / values.len() as f64;
        Ok(Self {
            values,
            secondary_values: None,
            displacement: None,
            von_mises: None,
            field: physics.field_symbol().to_owned(),
            field_name: physics.field_name().to_owned(),
            unit: physics.unit().to_owned(),
            min,
            max,
            avg,
            argmax_node: argmax,
        })
    }

    pub fn label_with_unit(&self) -> String {
        format!("{} {} [{}]", self.field_name, self.field, self.unit)
    }
}

#[derive(Clone, Debug)]
pub struct SolveStats {
    pub iterations: usize,
    pub final_rel_residual: f64,
    pub initial_residual: f64,
    pub time_ms: f64,
    pub dof: usize,
    pub nnz: usize,
    pub dirichlet_nodes: usize,
    pub converged: bool,
    pub max_iterations: u32,
    pub external: bool,
}

#[derive(Clone, Debug)]
pub struct ConvergencePoint {
    pub iter: usize,
    pub residual: f64,
    pub rel_residual: f64,
}

#[derive(Clone, Debug)]
pub struct CaseSolution {
    pub mesh: Arc<MeshData>,
    pub features: Arc<Vec<ResolvedFeature>>,
    pub result: FieldResult,
    pub stats: SolveStats,
    pub convergence: Vec<ConvergencePoint>,
    pub param_value: Option<f64>,
    pub physics: PhysicsKind,
    pub case_label: String,
}

#[derive(Debug)]
pub enum SolverMsg {
    Log(String),
    Progress {
        case: usize,
        case_count: usize,
        iter: usize,
        max_iter: u32,
        residual: f64,
        rel_residual: f64,
        param_value: Option<f64>,
    },
    CaseDone {
        index: usize,
        solution: Arc<CaseSolution>,
    },
    Finished {
        cases: usize,
    },
    Failed {
        message: String,
    },
    Cancelled,
}

// ---------------------------------------------------------------------------
// CSR sparse matrix
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Csr {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    values: Vec<f64>,
    diag: Vec<usize>,
}

impl Csr {
    fn from_triplets(n: usize, mut triplets: Vec<(u32, u32, f64)>) -> Result<Self, String> {
        triplets.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        let mut merged: Vec<(u32, u32, f64)> = Vec::with_capacity(triplets.len());
        let mut i = 0usize;
        while i < triplets.len() {
            let (r, c, v) = triplets[i];
            let mut sum = v;
            i += 1;
            while i < triplets.len() && triplets[i].0 == r && triplets[i].1 == c {
                sum += triplets[i].2;
                i += 1;
            }
            if sum.abs() > 1e-300 || r == c {
                merged.push((r, c, sum));
            }
        }
        let mut counts = vec![0usize; n];
        for (r, _, _) in &merged {
            if (*r as usize) < n {
                counts[*r as usize] += 1;
            }
        }
        let mut row_ptr = vec![0usize; n + 1];
        for r in 0..n {
            row_ptr[r + 1] = row_ptr[r] + counts[r];
        }
        let mut col_idx = Vec::with_capacity(merged.len());
        let mut values = Vec::with_capacity(merged.len());
        let mut diag = vec![usize::MAX; n];
        for (r, c, v) in merged {
            col_idx.push(c);
            values.push(v);
            if r == c {
                diag[r as usize] = col_idx.len() - 1;
            }
        }
        for r in 0..n {
            if diag[r] == usize::MAX {
                return Err(format!("内部错误：节点 {r} 在刚度矩阵中没有对角元"));
            }
        }
        Ok(Self { n, row_ptr, col_idx, values, diag })
    }

    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        for i in 0..self.n {
            let mut sum = 0.0;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum += self.values[k] * x[self.col_idx[k] as usize];
            }
            y[i] = sum;
        }
    }

    fn diag_values(&self) -> Vec<f64> {
        self.diag
            .iter()
            .map(|&idx| {
                let d = self.values[idx];
                if d.abs() > 1e-300 { d } else { 1.0 }
            })
            .collect()
    }

    /// Symmetric elimination of Dirichlet degrees of freedom.
    fn apply_dirichlet(&mut self, is_dir: &[bool], g: &[f64], rhs: &mut [f64]) {
        for i in 0..self.n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            if is_dir[i] {
                for k in start..end {
                    self.values[k] = if self.col_idx[k] as usize == i { 1.0 } else { 0.0 };
                }
                rhs[i] = g[i];
            } else {
                let mut acc = 0.0;
                for k in start..end {
                    let c = self.col_idx[k] as usize;
                    if is_dir[c] {
                        acc += self.values[k] * g[c];
                        self.values[k] = 0.0;
                    }
                }
                rhs[i] -= acc;
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    for &v in a {
        let av = v.abs();
        if av.is_nan() {
            return f64::NAN;
        }
        if av > scale {
            scale = av;
        }
    }
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let sum_sq: f64 = a
        .iter()
        .map(|&v| {
            let scaled = v / scale;
            scaled * scaled
        })
        .sum();
    scale * sum_sq.sqrt()
}

fn solve_cg(
    a: &Csr,
    rhs: &[f64],
    is_dir: &[bool],
    dir_value: &[f64],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(Vec<f64>, Vec<ConvergencePoint>, bool), String> {
    let n = a.n;
    let mut x = vec![0.0f64; n];
    let mut r = vec![0.0f64; n];
    for i in 0..n {
        if is_dir[i] {
            x[i] = dir_value[i];
            r[i] = 0.0;
        } else {
            r[i] = rhs[i];
        }
    }
    let b_norm = norm(&r);
    if b_norm < 1e-300 {
        let conv = vec![ConvergencePoint { iter: 0, residual: 0.0, rel_residual: 0.0 }];
        progress(0, 0.0, 0.0);
        return Ok((x, conv, true));
    }
    let inv_diag: Vec<f64> = a.diag_values().into_iter().map(|d| 1.0 / d).collect();
    let mut z = vec![0.0f64; n];
    for i in 0..n {
        z[i] = inv_diag[i] * r[i];
    }
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0f64; n];
    let mut conv = Vec::with_capacity(max_iter as usize + 1);
    conv.push(ConvergencePoint { iter: 0, residual: b_norm, rel_residual: 1.0 });
    progress(0, b_norm, 1.0);
    let mut converged = false;
    let mut last_rel = 1.0f64;
    for iter in 1..=max_iter as usize {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        a.matvec(&p, &mut ap);
        let pap = dot(&p, &ap);
        if !(pap > 0.0) || !pap.is_finite() {
            return Err(format!(
                "共轭梯度法在第 {iter} 步遇到非正定方向（p·Ap = {pap:.3e}），请检查材料属性或边界条件"
            ));
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let r_norm = norm(&r);
        let rel = r_norm / b_norm;
        last_rel = rel;
        conv.push(ConvergencePoint { iter, residual: r_norm, rel_residual: rel });
        progress(iter, r_norm, rel);
        if rel <= tol {
            converged = true;
            break;
        }
        for i in 0..n {
            z[i] = inv_diag[i] * r[i];
        }
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new.abs() < 1e-300 {
            if rel <= tol * 10.0 {
                converged = true;
            }
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    let _ = last_rel;
    Ok((x, conv, converged))
}

// ---------------------------------------------------------------------------
// Assembly and solve
// ---------------------------------------------------------------------------

enum ParsedHeatBc {
    Temperature { boundary: u32, value: Expr },
    HeatFlux { boundary: u32, value: Expr },
    Convection { boundary: u32, h: Expr, t_inf: Expr },
}

enum ParsedElectroBc {
    Ground { boundary: u32 },
    Potential { boundary: u32, value: Expr },
    SurfaceCharge { boundary: u32, value: Expr },
}

enum ParsedCurrentBc {
    Ground { boundary: u32 },
    Potential { boundary: u32, value: Expr },
    NormalCurrentDensity { boundary: u32, value: Expr },
}

fn parse_ctx(text: &str, ctx: &str) -> Result<Expr, String> {
    if text.trim().is_empty() {
        return Err(format!("{ctx} 的表达式为空"));
    }
    expr::parse(text).map_err(|e| format!("{ctx} '{}': {e}", text.trim()))
}

fn eval_spatial(ast: &Expr, params: &HashMap<String, f64>, p: DVec3) -> Result<f64, String> {
    let mut lookup = |name: &str| -> Option<f64> {
        match name {
            "x" => Some(p.x),
            "y" => Some(p.y),
            "z" => Some(p.z),
            _ => params.get(name).copied().or_else(|| expr::builtin_constant(name)),
        }
    };
    expr::eval_ast(ast, &mut lookup)
}

pub(crate) fn assign_dirichlet(
    is_dirichlet: &mut [bool],
    dir_value: &mut [f64],
    node: u32,
    val: f64,
    ctx: &str,
) -> Result<(), String> {
    let idx = node as usize;
    if is_dirichlet[idx] {
        let prev = dir_value[idx];
        let tol = 1e-9 * (1.0 + prev.abs().max(val.abs()));
        if (prev - val).abs() > tol {
            return Err(format!(
                "{ctx}：共享节点 {node} 上存在冲突的 Dirichlet 边界值（{prev:.6e} 与 {val:.6e}）"
            ));
        }
    }
    is_dirichlet[idx] = true;
    dir_value[idx] = val;
    Ok(())
}

pub(crate) fn validate_component_constraints(
    n: usize,
    tets: &[[u32; 4]],
    coupled_edges: &[(u32, u32)],
    constrained: &[bool],
    err_msg: &str,
) -> Result<(), String> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut union = |a: usize, b: usize| {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[ra] = rb;
        }
    };
    let mut active = vec![false; n];
    for t in tets {
        let a = t[0] as usize;
        active[a] = true;
        for &v in &t[1..] {
            let b = v as usize;
            active[b] = true;
            union(a, b);
        }
    }
    for &(u, v) in coupled_edges {
        let a = u as usize;
        let b = v as usize;
        if a < n && b < n {
            union(a, b);
        }
    }
    let mut comp_constrained: HashMap<usize, bool> = HashMap::new();
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let r = find(&mut parent, i);
        let entry = comp_constrained.entry(r).or_insert(false);
        if constrained[i] {
            *entry = true;
        }
    }
    if comp_constrained.values().any(|&ok| !ok) {
        return Err(err_msg.to_owned());
    }
    Ok(())
}

struct AssembledSystem {
    triplets: Vec<(u32, u32, f64)>,
    rhs: Vec<f64>,
    is_dirichlet: Vec<bool>,
    dir_value: Vec<f64>,
    is_robin: Vec<bool>,
    coupled_edges: Vec<(u32, u32)>,
}

fn compute_joule_heating_per_tet(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    v_values: &[f64],
) -> Result<Vec<f64>, String> {
    let mut sigma_asts: HashMap<usize, Expr> = HashMap::new();
    for feat in features {
        let mi = feat.material;
        if sigma_asts.contains_key(&mi) {
            continue;
        }
        let mat = project
            .materials
            .get(mi)
            .ok_or_else(|| format!("域 {} 引用了不存在的材料", feat.index + 1))?;
        let ast = parse_ctx(&mat.sigma, &format!("材料 '{}' 的电导率 σ", mat.name))?;
        sigma_asts.insert(mi, ast);
    }
    let mut q_joule = vec![0.0f64; mesh.tets.len()];
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let p = [
            mesh.node_vec(tet[0]),
            mesh.node_vec(tet[1]),
            mesh.node_vec(tet[2]),
            mesh.node_vec(tet[3]),
        ];
        let j = glam::DMat3::from_cols(p[1] - p[0], p[2] - p[0], p[3] - p[0]);
        let det = j.determinant();
        if det.abs() < 1e-26 || !det.is_finite() {
            continue;
        }
        let inv_t = j.inverse().transpose();
        let g1 = inv_t.x_axis;
        let g2 = inv_t.y_axis;
        let g3 = inv_t.z_axis;
        let g0 = -(g1 + g2 + g3);
        let grad_v = g0 * v_values[tet[0] as usize]
            + g1 * v_values[tet[1] as usize]
            + g2 * v_values[tet[2] as usize]
            + g3 * v_values[tet[3] as usize];
        let domain = mesh.tet_domain[ti] as usize;
        let feat = features
            .get(domain)
            .ok_or_else(|| format!("网格单元引用了不存在的域 {domain}"))?;
        let ast = sigma_asts
            .get(&feat.material)
            .ok_or_else(|| format!("域 {} 缺少电导率 σ", domain + 1))?;
        let centroid = (p[0] + p[1] + p[2] + p[3]) * 0.25;
        let sigma = eval_spatial(ast, params, centroid)
            .map_err(|e| format!("域 {} 电导率 σ 求值失败: {e}", domain + 1))?;
        if !(sigma > 0.0) || !sigma.is_finite() {
            return Err(format!("域 {} 电导率 σ 必须为正数（当前 {sigma:.4e}）", domain + 1));
        }
        q_joule[ti] = sigma * grad_v.length_squared();
    }
    Ok(q_joule)
}

enum ParsedPhysicsBcs {
    Heat(Vec<ParsedHeatBc>),
    Electro(Vec<ParsedElectroBc>),
    Current(Vec<ParsedCurrentBc>),
}

struct BoundaryAssemblyState<'a> {
    triplets: &'a mut Vec<(u32, u32, f64)>,
    rhs: &'a mut [f64],
    is_dirichlet: &'a mut [bool],
    dir_value: &'a mut [f64],
    is_robin: &'a mut [bool],
}

fn parse_domain_sources_and_materials(
    project: &Project,
    features: &[ResolvedFeature],
    kind: PhysicsKind,
) -> Result<(Vec<Expr>, HashMap<usize, Expr>), String> {
    let mut source_asts: Vec<Expr> = Vec::with_capacity(features.len());
    for d in 0..features.len() {
        let src = project.domain_condition_expr(kind, d);
        source_asts.push(parse_ctx(src, &format!("域 {} 的{}", d + 1, kind.source_label()))?);
    }

    let mut mat_asts: HashMap<usize, Expr> = HashMap::new();
    for feat in features {
        let mi = feat.material;
        if mat_asts.contains_key(&mi) {
            continue;
        }
        let mat = project
            .materials
            .get(mi)
            .ok_or_else(|| format!("域 {} 引用了不存在的材料", feat.index + 1))?;
        let (text, what) = match kind {
            PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating => (&mat.k, "导热系数 k"),
            PhysicsKind::Electrostatics => (&mat.eps_r, "相对介电常数 εr"),
            PhysicsKind::ElectricCurrents => (&mat.sigma, "电导率 σ"),
            PhysicsKind::SolidMechanics => (&mat.youngs_modulus, "杨氏模量 E"),
        };
        let ast = parse_ctx(text, &format!("材料 '{}' 的{what}", mat.name))?;
        mat_asts.insert(mi, ast);
    }
    Ok((source_asts, mat_asts))
}

fn parse_physics_bcs(project: &Project, kind: PhysicsKind) -> Result<ParsedPhysicsBcs, String> {
    match kind {
        PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating => {
            let mut bcs = Vec::new();
            for bc in &project.physics.heat.boundaries {
                let ctx = format!("热边界条件 #{} (边界 {})", bc.id, bc.boundary);
                match bc.kind {
                    HeatBcKind::Temperature => bcs.push(ParsedHeatBc::Temperature {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 温度"))?,
                    }),
                    HeatBcKind::HeatFlux => bcs.push(ParsedHeatBc::HeatFlux {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 热通量"))?,
                    }),
                    HeatBcKind::Convection => bcs.push(ParsedHeatBc::Convection {
                        boundary: bc.boundary,
                        h: parse_ctx(&bc.h, &format!("{ctx} 换热系数 h"))?,
                        t_inf: parse_ctx(&bc.t_inf, &format!("{ctx} 环境温度 T_inf"))?,
                    }),
                }
            }
            Ok(ParsedPhysicsBcs::Heat(bcs))
        }
        PhysicsKind::Electrostatics => {
            let mut bcs = Vec::new();
            for bc in &project.physics.electro.boundaries {
                let ctx = format!("静电边界条件 #{} (边界 {})", bc.id, bc.boundary);
                match bc.kind {
                    ElectroBcKind::Ground => bcs.push(ParsedElectroBc::Ground { boundary: bc.boundary }),
                    ElectroBcKind::Potential => bcs.push(ParsedElectroBc::Potential {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 电势"))?,
                    }),
                    ElectroBcKind::SurfaceCharge => bcs.push(ParsedElectroBc::SurfaceCharge {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 表面电荷密度"))?,
                    }),
                }
            }
            Ok(ParsedPhysicsBcs::Electro(bcs))
        }
        PhysicsKind::ElectricCurrents => {
            let mut bcs = Vec::new();
            for bc in &project.physics.current.boundaries {
                let ctx = format!("静电流边界条件 #{} (边界 {})", bc.id, bc.boundary);
                match bc.kind {
                    CurrentBcKind::Ground => bcs.push(ParsedCurrentBc::Ground { boundary: bc.boundary }),
                    CurrentBcKind::Potential => bcs.push(ParsedCurrentBc::Potential {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 电势"))?,
                    }),
                    CurrentBcKind::NormalCurrentDensity => bcs.push(ParsedCurrentBc::NormalCurrentDensity {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 法向电流密度"))?,
                    }),
                }
            }
            Ok(ParsedPhysicsBcs::Current(bcs))
        }
        PhysicsKind::SolidMechanics => Err("固体力学请使用矢量弹性求解器".to_owned()),
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_volume_terms(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    params: &HashMap<String, f64>,
    kind: PhysicsKind,
    source_asts: &[Expr],
    mat_asts: &HashMap<usize, Expr>,
    extra_tet_source: Option<&[f64]>,
    cancel: &AtomicBool,
    triplets: &mut Vec<(u32, u32, f64)>,
    rhs: &mut [f64],
) -> Result<Vec<f64>, String> {
    const QA: f64 = 0.585_410_196_624_968_5;
    const QB: f64 = 0.138_196_601_125_010_5;
    let qpts = [
        [QA, QB, QB, QB],
        [QB, QA, QB, QB],
        [QB, QB, QA, QB],
        [QB, QB, QB, QA],
    ];

    let mut dom_diff_sum = vec![0.0f64; features.len().max(1)];
    let mut dom_diff_cnt = vec![0usize; features.len().max(1)];

    for (ti, tet) in mesh.tets.iter().enumerate() {
        if ti % 512 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let p = [
            mesh.node_vec(tet[0]),
            mesh.node_vec(tet[1]),
            mesh.node_vec(tet[2]),
            mesh.node_vec(tet[3]),
        ];
        let j = glam::DMat3::from_cols(p[1] - p[0], p[2] - p[0], p[3] - p[0]);
        let vol = j.determinant().abs() / 6.0;
        if vol < 1e-26 || !vol.is_finite() {
            continue;
        }
        let inv_t = j.inverse().transpose();
        let g1 = inv_t.x_axis;
        let g2 = inv_t.y_axis;
        let g3 = inv_t.z_axis;
        let grads = [-(g1 + g2 + g3), g1, g2, g3];

        let domain = mesh.tet_domain[ti] as usize;
        let feat = features
            .get(domain)
            .ok_or_else(|| format!("网格单元引用了不存在的域 {domain}"))?;
        let mat_ast = mat_asts
            .get(&feat.material)
            .ok_or_else(|| format!("域 {} 缺少材料属性", domain + 1))?;
        let centroid = (p[0] + p[1] + p[2] + p[3]) * 0.25;
        let coeff = eval_spatial(mat_ast, params, centroid)
            .map_err(|e| format!("域 {} 材料属性求值失败: {e}", domain + 1))?;
        if !(coeff > 0.0) || !coeff.is_finite() {
            return Err(format!(
                "域 {} 的材料属性必须为正数（当前计算值 {coeff:.4e}）",
                domain + 1
            ));
        }
        if domain < dom_diff_sum.len() {
            dom_diff_sum[domain] += coeff;
            dom_diff_cnt[domain] += 1;
        }
        let factor = coeff * vol;
        for a in 0..4 {
            for b in 0..4 {
                let val = factor * grads[a].dot(grads[b]);
                if val != 0.0 {
                    triplets.push((tet[a], tet[b], val));
                }
            }
        }
        let src = source_asts
            .get(domain)
            .ok_or_else(|| format!("域 {} 缺少源项表达式", domain + 1))?;
        for bary in &qpts {
            let x = p[0] * bary[0] + p[1] * bary[1] + p[2] * bary[2] + p[3] * bary[3];
            let q = eval_spatial(src, params, x)
                .map_err(|e| format!("域 {} 的{}求值失败: {e}", domain + 1, kind.source_label()))?;
            if q != 0.0 {
                let q_scaled = if kind == PhysicsKind::Electrostatics { q / EPS0 } else { q };
                let w = vol * 0.25 * q_scaled;
                for a in 0..4 {
                    rhs[tet[a] as usize] += w * bary[a];
                }
            }
        }
        if let Some(qe) = extra_tet_source.and_then(|extra| extra.get(ti).copied()) {
            if qe != 0.0 {
                let w = vol * 0.25 * qe;
                for &node in tet {
                    rhs[node as usize] += w;
                }
            }
        }
    }

    Ok(dom_diff_sum
        .iter()
        .zip(&dom_diff_cnt)
        .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 1.0 })
        .collect())
}

fn apply_heat_bc_face(
    heat_bcs: &[ParsedHeatBc],
    bid: u32,
    nodes: [u32; 3],
    pos: [glam::DVec3; 3],
    centroid: glam::DVec3,
    area: f64,
    params: &HashMap<String, f64>,
    state: &mut BoundaryAssemblyState<'_>,
) -> Result<(), String> {
    for bc in heat_bcs {
        match bc {
            ParsedHeatBc::Temperature { boundary, value } if *boundary == bid => {
                for (node, p) in nodes.into_iter().zip(pos) {
                    let v = eval_spatial(value, params, p)
                        .map_err(|e| format!("固定温度边界 {bid} 求值失败: {e}"))?;
                    assign_dirichlet(state.is_dirichlet, state.dir_value, node, v, &format!("固定温度边界 {bid}"))?;
                }
            }
            ParsedHeatBc::HeatFlux { boundary, value } if *boundary == bid => {
                let q = eval_spatial(value, params, centroid)
                    .map_err(|e| format!("热通量边界 {bid} 求值失败: {e}"))?;
                for node in nodes {
                    state.rhs[node as usize] += q * area / 3.0;
                }
            }
            ParsedHeatBc::Convection { boundary, h, t_inf } if *boundary == bid => {
                let hv = eval_spatial(h, params, centroid)
                    .map_err(|e| format!("对流边界 {bid} 的 h 求值失败: {e}"))?;
                let tv = eval_spatial(t_inf, params, centroid)
                    .map_err(|e| format!("对流边界 {bid} 的 T_inf 求值失败: {e}"))?;
                if hv < 0.0 {
                    return Err(format!("对流换热系数 h 不能为负数（边界 {bid}: {hv}）"));
                }
                if hv > 0.0 {
                    for node in nodes {
                        state.is_robin[node as usize] = true;
                    }
                    for a in 0..3 {
                        for b in 0..3 {
                            let m = if a == b { area / 6.0 } else { area / 12.0 };
                            state.triplets.push((nodes[a], nodes[b], hv * m));
                        }
                        state.rhs[nodes[a] as usize] += hv * tv * area / 3.0;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn apply_electro_bc_face(
    electro_bcs: &[ParsedElectroBc],
    bid: u32,
    nodes: [u32; 3],
    pos: [glam::DVec3; 3],
    centroid: glam::DVec3,
    area: f64,
    params: &HashMap<String, f64>,
    state: &mut BoundaryAssemblyState<'_>,
) -> Result<(), String> {
    for bc in electro_bcs {
        match bc {
            ParsedElectroBc::Ground { boundary } if *boundary == bid => {
                for node in nodes {
                    assign_dirichlet(state.is_dirichlet, state.dir_value, node, 0.0, &format!("接地边界 {bid}"))?;
                }
            }
            ParsedElectroBc::Potential { boundary, value } if *boundary == bid => {
                for (node, p) in nodes.into_iter().zip(pos) {
                    let v = eval_spatial(value, params, p)
                        .map_err(|e| format!("固定电势边界 {bid} 求值失败: {e}"))?;
                    assign_dirichlet(state.is_dirichlet, state.dir_value, node, v, &format!("固定电势边界 {bid}"))?;
                }
            }
            ParsedElectroBc::SurfaceCharge { boundary, value } if *boundary == bid => {
                let sigma = eval_spatial(value, params, centroid)
                    .map_err(|e| format!("表面电荷边界 {bid} 求值失败: {e}"))?;
                let sigma_scaled = sigma / EPS0;
                for node in nodes {
                    state.rhs[node as usize] += sigma_scaled * area / 3.0;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn apply_current_bc_face(
    current_bcs: &[ParsedCurrentBc],
    bid: u32,
    nodes: [u32; 3],
    pos: [glam::DVec3; 3],
    centroid: glam::DVec3,
    area: f64,
    params: &HashMap<String, f64>,
    state: &mut BoundaryAssemblyState<'_>,
) -> Result<(), String> {
    for bc in current_bcs {
        match bc {
            ParsedCurrentBc::Ground { boundary } if *boundary == bid => {
                for node in nodes {
                    assign_dirichlet(state.is_dirichlet, state.dir_value, node, 0.0, &format!("接地边界 {bid}"))?;
                }
            }
            ParsedCurrentBc::Potential { boundary, value } if *boundary == bid => {
                for (node, p) in nodes.into_iter().zip(pos) {
                    let v = eval_spatial(value, params, p)
                        .map_err(|e| format!("固定电势边界 {bid} 求值失败: {e}"))?;
                    assign_dirichlet(state.is_dirichlet, state.dir_value, node, v, &format!("固定电势边界 {bid}"))?;
                }
            }
            ParsedCurrentBc::NormalCurrentDensity { boundary, value } if *boundary == bid => {
                let jn = eval_spatial(value, params, centroid)
                    .map_err(|e| format!("法向电流密度边界 {bid} 求值失败: {e}"))?;
                for node in nodes {
                    state.rhs[node as usize] += jn * area / 3.0;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn assemble_boundary_terms(
    mesh: &MeshData,
    bcs: &ParsedPhysicsBcs,
    params: &HashMap<String, f64>,
    state: &mut BoundaryAssemblyState<'_>,
) -> Result<(), String> {
    for face in &mesh.boundary_faces {
        let nodes = face.tri;
        let pos = [mesh.node_vec(nodes[0]), mesh.node_vec(nodes[1]), mesh.node_vec(nodes[2])];
        let area = (pos[1] - pos[0]).cross(pos[2] - pos[0]).length() * 0.5;
        if area < 1e-26 || !area.is_finite() {
            continue;
        }
        let centroid = (pos[0] + pos[1] + pos[2]) / 3.0;
        let bid = face.boundary_id;
        match bcs {
            ParsedPhysicsBcs::Heat(list) => apply_heat_bc_face(list, bid, nodes, pos, centroid, area, params, state)?,
            ParsedPhysicsBcs::Electro(list) => apply_electro_bc_face(list, bid, nodes, pos, centroid, area, params, state)?,
            ParsedPhysicsBcs::Current(list) => apply_current_bc_face(list, bid, nodes, pos, centroid, area, params, state)?,
        }
    }
    Ok(())
}

fn collect_explicit_bc_boundaries(project: &Project, kind: PhysicsKind) -> std::collections::HashSet<u32> {
    match kind {
        PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating => {
            project.physics.heat.boundaries.iter().map(|bc| bc.boundary).collect()
        }
        PhysicsKind::Electrostatics => {
            project.physics.electro.boundaries.iter().map(|bc| bc.boundary).collect()
        }
        PhysicsKind::ElectricCurrents => {
            project.physics.current.boundaries.iter().map(|bc| bc.boundary).collect()
        }
        PhysicsKind::SolidMechanics => {
            project.physics.solid.boundaries.iter().map(|bc| bc.boundary).collect()
        }
    }
}

fn assemble_scalar_system(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    kind: PhysicsKind,
    extra_tet_source: Option<&[f64]>,
    cancel: &AtomicBool,
) -> Result<AssembledSystem, String> {
    let n = mesh.nodes.len();
    if n == 0 || mesh.tets.is_empty() {
        return Err("网格为空，无法求解".to_owned());
    }

    let (source_asts, mat_asts) = parse_domain_sources_and_materials(project, features, kind)?;
    let parsed_bcs = parse_physics_bcs(project, kind)?;

    let mut triplets: Vec<(u32, u32, f64)> =
        Vec::with_capacity(mesh.tets.len() * 16 + mesh.boundary_faces.len() * 9);
    let mut rhs = vec![0.0f64; n];
    let mut is_dirichlet = vec![false; n];
    let mut dir_value = vec![0.0f64; n];
    let mut is_robin = vec![false; n];

    let dom_k = assemble_volume_terms(
        mesh,
        features,
        params,
        kind,
        &source_asts,
        &mat_asts,
        extra_tet_source,
        cancel,
        &mut triplets,
        &mut rhs,
    )?;

    let mut bc_state = BoundaryAssemblyState {
        triplets: &mut triplets,
        rhs: &mut rhs,
        is_dirichlet: &mut is_dirichlet,
        dir_value: &mut dir_value,
        is_robin: &mut is_robin,
    };
    assemble_boundary_terms(mesh, &parsed_bcs, params, &mut bc_state)?;

    let mut coupled_edges: Vec<(u32, u32)> = Vec::new();
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        let explicit_bcs = collect_explicit_bc_boundaries(project, kind);
        assemble_identity_pairs(
            mesh,
            &active_pairs,
            &explicit_bcs,
            &dom_k,
            1,
            &mut triplets,
            &mut coupled_edges,
        );
    }

    Ok(AssembledSystem {
        triplets,
        rhs,
        is_dirichlet,
        dir_value,
        is_robin,
        coupled_edges,
    })
}

fn solve_single_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    kind: PhysicsKind,
    extra_tet_source: Option<&[f64]>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let n = mesh.nodes.len();
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let max_iter = project.study.max_iterations.clamp(10, 50_000);

    let mut sys = assemble_scalar_system(project, params, mesh, features, kind, extra_tet_source, cancel)?;
    let dirichlet_nodes = sys.is_dirichlet.iter().filter(|b| **b).count();
    match kind {
        PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating => {
            let constrained: Vec<bool> = sys
                .is_dirichlet
                .iter()
                .zip(&sys.is_robin)
                .map(|(&d, &r)| d || r)
                .collect();
            validate_component_constraints(
                n,
                &mesh.tets,
                &sys.coupled_edges,
                &constrained,
                "稳态传热问题缺少约束：每个独立连通域至少需要设置一个固定温度边界或对流换热边界条件。",
            )?;
        }
        PhysicsKind::Electrostatics => {
            validate_component_constraints(
                n,
                &mesh.tets,
                &sys.coupled_edges,
                &sys.is_dirichlet,
                "静电场问题缺少约束：每个独立连通域至少需要设置一个接地或固定电势边界条件。",
            )?;
        }
        PhysicsKind::ElectricCurrents => {
            validate_component_constraints(
                n,
                &mesh.tets,
                &sys.coupled_edges,
                &sys.is_dirichlet,
                "静电流场问题缺少约束：每个独立连通域至少需要设置一个接地或固定电势边界条件。",
            )?;
        }
        PhysicsKind::SolidMechanics => {
            return Err("固体力学请通过 solve_case 入口调用矢量弹性求解器".to_owned());
        }
    }

    let mut matrix = Csr::from_triplets(n, sys.triplets)?;
    let nnz = matrix.values.len();
    matrix.apply_dirichlet(&sys.is_dirichlet, &sys.dir_value, &mut sys.rhs);

    let (values, convergence, converged) = solve_cg(
        &matrix,
        &sys.rhs,
        &sys.is_dirichlet,
        &sys.dir_value,
        tol,
        max_iter,
        cancel,
        progress,
    )?;
    let result = FieldResult::from_values(values, kind)?;
    let stats = SolveStats {
        iterations: convergence.last().map(|c| c.iter).unwrap_or(0),
        final_rel_residual: convergence.last().map(|c| c.rel_residual).unwrap_or(0.0),
        initial_residual: convergence.first().map(|c| c.residual).unwrap_or(0.0),
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof: n,
        nnz,
        dirichlet_nodes,
        converged,
        max_iterations: max_iter,
        external: false,
    };
    Ok((result, stats, convergence))
}

/// Solve one steady-state case on an existing mesh (supports HeatTransfer,
/// Electrostatics, ElectricCurrents, and coupled JouleHeating).
pub fn solve_case(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    if project.physics.kind == PhysicsKind::SolidMechanics {
        return solve_solid_steady(project, params, mesh, features, cancel, progress);
    }
    if project.physics.kind == PhysicsKind::JouleHeating {
        let start = Instant::now();
        let (v_res, v_stats, _) = solve_single_steady(
            project,
            params,
            mesh,
            features,
            PhysicsKind::ElectricCurrents,
            None,
            cancel,
            &mut |_, _, _| {},
        )?;
        let q_joule = compute_joule_heating_per_tet(project, params, mesh, features, &v_res.values)?;
        let (mut t_res, mut t_stats, t_conv) = solve_single_steady(
            project,
            params,
            mesh,
            features,
            PhysicsKind::HeatTransfer,
            Some(&q_joule),
            cancel,
            progress,
        )?;
        t_res.secondary_values = Some(Arc::new(v_res.values));
        t_stats.iterations += v_stats.iterations;
        t_stats.converged = t_stats.converged && v_stats.converged;
        t_stats.time_ms = start.elapsed().as_secs_f64() * 1000.0;
        return Ok((t_res, t_stats, t_conv));
    }
    solve_single_steady(
        project,
        params,
        mesh,
        features,
        project.physics.kind,
        None,
        cancel,
        progress,
    )
}

/// Solve a transient Backward-Euler (BDF1) thermal or Joule-heating sequence on an
/// existing mesh, returning `(t = 0, t = dt, ..., t = N*dt)` results.
struct TransientConfig {
    kind: PhysicsKind,
    dt: f64,
    steps: usize,
    t0: f64,
    tol: f64,
    max_iter: u32,
    dof: usize,
}

fn parse_transient_config(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
) -> Result<TransientConfig, String> {
    let kind = project.physics.kind;
    if !matches!(kind, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating) {
        return Err("瞬态求解仅支持“固体传热”或“焦耳热”物理场（静电场/静电流场为稳态方程）。".to_owned());
    }
    let dt = expr::eval(&project.study.time_step, params)
        .map_err(|e| format!("时间步长 '{}': {e}", project.study.time_step))?;
    if !(dt > 0.0) || !dt.is_finite() {
        return Err(format!("时间步长必须为正有限数值（当前 {dt}）"));
    }
    let t0 = expr::eval(&project.study.initial_temp, params)
        .map_err(|e| format!("初始温度 '{}': {e}", project.study.initial_temp))?;
    if !t0.is_finite() {
        return Err(format!("初始温度必须为有限数值（当前 {t0}）"));
    }
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let dof = mesh.nodes.len();
    if dof == 0 || mesh.tets.is_empty() {
        return Err("网格为空，无法求解".to_owned());
    }
    Ok(TransientConfig {
        kind,
        dt,
        steps: project.study.time_steps.clamp(1, 2000) as usize,
        t0,
        tol,
        max_iter: project.study.max_iterations.clamp(10, 50_000),
        dof,
    })
}

fn solve_transient_electric_presolve(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
) -> Result<(Option<Arc<Vec<f64>>>, Option<Vec<f64>>, bool, f64), String> {
    if project.physics.kind != PhysicsKind::JouleHeating {
        return Ok((None, None, true, 0.0));
    }
    let (v_res, ec_stats, _) = solve_single_steady(
        project,
        params,
        mesh,
        features,
        PhysicsKind::ElectricCurrents,
        None,
        cancel,
        &mut |_, _, _| {},
    )?;
    let qj = compute_joule_heating_per_tet(project, params, mesh, features, &v_res.values)?;
    Ok((
        Some(Arc::new(v_res.values)),
        Some(qj),
        ec_stats.converged,
        ec_stats.final_rel_residual,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_transient_case(
    mesh: &Arc<MeshData>,
    shared_features: &Arc<Vec<ResolvedFeature>>,
    values: Vec<f64>,
    v_values: &Option<Arc<Vec<f64>>>,
    kind: PhysicsKind,
    stats: SolveStats,
    convergence: Vec<ConvergencePoint>,
    t_now: f64,
    case_label: String,
) -> Result<Arc<CaseSolution>, String> {
    let mut res = FieldResult::from_values(values, kind)?;
    res.secondary_values = v_values.clone();
    Ok(Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: shared_features.clone(),
        result: res,
        stats,
        convergence,
        param_value: Some(t_now),
        physics: kind,
        case_label,
    }))
}

pub fn solve_transient_cases(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    mut on_step: impl FnMut(usize, usize, Arc<CaseSolution>),
    mut progress: impl FnMut(usize, usize, usize, f64, f64, f64),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    let cfg = parse_transient_config(project, params, mesh)?;
    let (v_values, q_joule, ec_converged, ec_rel_res) =
        solve_transient_electric_presolve(project, params, mesh, features, cancel)?;

    let sys = assemble_scalar_system(
        project,
        params,
        mesh,
        features,
        PhysicsKind::HeatTransfer,
        q_joule.as_deref(),
        cancel,
    )?;

    let mass_triplets = assemble_thermal_mass_triplets(project, params, mesh, features)?;
    let mass_csr = Csr::from_triplets(cfg.dof, mass_triplets.clone())?;
    let inv_dt = 1.0 / cfg.dt;
    let mut a_triplets = sys.triplets;
    a_triplets.reserve(mass_triplets.len());
    for (r, c, v) in mass_triplets {
        a_triplets.push((r, c, v * inv_dt));
    }
    let mut a_mat = Csr::from_triplets(cfg.dof, a_triplets)?;
    let nnz = a_mat.values.len();
    let dirichlet_nodes = sys.is_dirichlet.iter().filter(|b| **b).count();

    let mut base_rhs = sys.rhs;
    a_mat.apply_dirichlet(&sys.is_dirichlet, &sys.dir_value, &mut base_rhs);

    let shared_features = Arc::new(features.to_vec());
    let total_cases = cfg.steps + 1;
    let mut out = Vec::with_capacity(total_cases);

    let mut t_prev = vec![cfg.t0; cfg.dof];
    let stats0 = SolveStats {
        iterations: 0,
        final_rel_residual: if ec_converged { 0.0 } else { ec_rel_res },
        initial_residual: 0.0,
        time_ms: 0.0,
        dof: cfg.dof,
        nnz,
        dirichlet_nodes,
        converged: ec_converged,
        max_iterations: cfg.max_iter,
        external: false,
    };
    let case0 = build_transient_case(
        mesh,
        &shared_features,
        t_prev.clone(),
        &v_values,
        cfg.kind,
        stats0,
        Vec::new(),
        0.0,
        "t = 0 s".to_owned(),
    )?;
    on_step(0, total_cases, case0.clone());
    out.push(case0);

    let mut m_prev = vec![0.0f64; cfg.dof];
    let mut step_rhs = vec![0.0f64; cfg.dof];
    for step in 1..=cfg.steps {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let step_start = Instant::now();
        let t_now = step as f64 * cfg.dt;
        mass_csr.matvec(&t_prev, &mut m_prev);
        for i in 0..cfg.dof {
            step_rhs[i] = if sys.is_dirichlet[i] {
                sys.dir_value[i]
            } else {
                base_rhs[i] + m_prev[i] * inv_dt
            };
        }
        let mut step_cb = |iter: usize, residual: f64, rel: f64| {
            progress(step, total_cases, iter, residual, rel, t_now);
        };
        let (t_next, conv, step_converged) = solve_cg(
            &a_mat,
            &step_rhs,
            &sys.is_dirichlet,
            &sys.dir_value,
            cfg.tol,
            cfg.max_iter,
            cancel,
            &mut step_cb,
        )?;
        let stats = SolveStats {
            iterations: conv.last().map(|c| c.iter).unwrap_or(0),
            final_rel_residual: conv.last().map(|c| c.rel_residual).unwrap_or(0.0),
            initial_residual: conv.first().map(|c| c.residual).unwrap_or(0.0),
            time_ms: step_start.elapsed().as_secs_f64() * 1000.0,
            dof: cfg.dof,
            nnz,
            dirichlet_nodes,
            converged: ec_converged && step_converged,
            max_iterations: cfg.max_iter,
            external: false,
        };
        let case = build_transient_case(
            mesh,
            &shared_features,
            t_next.clone(),
            &v_values,
            cfg.kind,
            stats,
            conv,
            t_now,
            format!("t = {} s", fmt_num(t_now)),
        )?;
        on_step(step, total_cases, case.clone());
        out.push(case);
        t_prev = t_next;
    }

    Ok(out)
}

fn assemble_thermal_mass_triplets(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
) -> Result<Vec<(u32, u32, f64)>, String> {
    let mut rho_cp_asts: HashMap<usize, (Expr, Expr)> = HashMap::new();
    for feat in features {
        let mi = feat.material;
        if rho_cp_asts.contains_key(&mi) {
            continue;
        }
        let mat = project
            .materials
            .get(mi)
            .ok_or_else(|| format!("域 {} 引用了不存在的材料", feat.index + 1))?;
        let rho_ast = parse_ctx(&mat.rho, &format!("材料 '{}' 的密度 ρ", mat.name))?;
        let cp_ast = parse_ctx(&mat.cp, &format!("材料 '{}' 的比热容 Cp", mat.name))?;
        rho_cp_asts.insert(mi, (rho_ast, cp_ast));
    }

    let mut mass_triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 16);
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let p = [
            mesh.node_vec(tet[0]),
            mesh.node_vec(tet[1]),
            mesh.node_vec(tet[2]),
            mesh.node_vec(tet[3]),
        ];
        let vol = (p[1] - p[0]).dot((p[2] - p[0]).cross(p[3] - p[0])).abs() / 6.0;
        if vol < 1e-26 || !vol.is_finite() {
            continue;
        }
        let domain = mesh.tet_domain[ti] as usize;
        let feat = features
            .get(domain)
            .ok_or_else(|| format!("网格单元引用了不存在的域 {domain}"))?;
        let (rho_ast, cp_ast) = rho_cp_asts
            .get(&feat.material)
            .ok_or_else(|| format!("域 {} 缺少密度/比热容", domain + 1))?;
        let centroid = (p[0] + p[1] + p[2] + p[3]) * 0.25;
        let rho = eval_spatial(rho_ast, params, centroid)
            .map_err(|e| format!("域 {} 密度 ρ 求值失败: {e}", domain + 1))?;
        let cp = eval_spatial(cp_ast, params, centroid)
            .map_err(|e| format!("域 {} 比热容 Cp 求值失败: {e}", domain + 1))?;
        let cap = rho * cp;
        if !(cap > 0.0) || !cap.is_finite() {
            return Err(format!(
                "域 {} 热容 ρ·Cp 必须为正有限数值（当前 {cap:.4e}）",
                domain + 1
            ));
        }
        let m_base = cap * vol / 20.0;
        for a in 0..4 {
            for b in 0..4 {
                let val = if a == b { 2.0 * m_base } else { m_base };
                mass_triplets.push((tet[a], tet[b], val));
            }
        }
    }
    Ok(mass_triplets)
}

fn fmt_num(v: f64) -> String {
    if v.abs() >= 1e5 || (v.abs() > 0.0 && v.abs() < 1e-3) {
        format!("{v:.4e}")
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Enforce field continuity across enabled FormAssembly Identity Pairs using symmetric
/// 3-point Gauss penalty quadrature integrated over the exact 2D clipped overlap polygon of
/// opposing contact triangles (exact on narrow partial-face strips and non-conforming meshes).
fn assemble_identity_pairs(
    mesh: &MeshData,
    pairs: &[crate::model::IdentityPair],
    explicit_bcs: &std::collections::HashSet<u32>,
    dom_k: &[f64],
    dof_stride: u32,
    triplets: &mut Vec<(u32, u32, f64)>,
    coupled_edges: &mut Vec<(u32, u32)>,
) {
    let normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);
    let tol = mesh.contact_tol;
    let pad = DVec3::splat(tol);

    struct TriRec {
        nodes: [u32; 3],
        pts: [DVec3; 3],
        outward: DVec3,
        mn: DVec3,
        mx: DVec3,
    }

    let build_tris = |dom: usize, bnds: &[u32]| -> Vec<TriRec> {
        let mut out = Vec::new();
        for (f, opt_n) in mesh.boundary_faces.iter().zip(&normals) {
            let Some(outward) = *opt_n else {
                continue;
            };
            if f.domain as usize != dom
                || !bnds.contains(&f.boundary_id)
                || explicit_bcs.contains(&f.boundary_id)
            {
                continue;
            }
            let p0 = mesh.node_vec(f.tri[0]);
            let p1 = mesh.node_vec(f.tri[1]);
            let p2 = mesh.node_vec(f.tri[2]);
            out.push(TriRec {
                nodes: f.tri,
                pts: [p0, p1, p2],
                outward,
                mn: p0.min(p1).min(p2),
                mx: p0.max(p1).max(p2),
            });
        }
        out
    };

    // 3-point Gauss rule on each overlap sub-triangle (edge midpoints, exact for degree 2).
    const TRI_Q: [[f64; 3]; 3] = [
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
    ];

    for pair in pairs {
        let src_tris = build_tris(pair.domain_a, &pair.source_boundaries);
        let dst_tris = build_tris(pair.domain_b, &pair.destination_boundaries);
        if src_tris.is_empty() || dst_tris.is_empty() {
            continue;
        }
        let mut h_sum = 0.0;
        let mut h_cnt = 0usize;
        let mut c_min = DVec3::splat(f64::INFINITY);
        let mut c_max = DVec3::splat(f64::NEG_INFINITY);
        for t in src_tris.iter().chain(dst_tris.iter()) {
            h_sum += (t.pts[1] - t.pts[0]).length()
                + (t.pts[2] - t.pts[1]).length()
                + (t.pts[0] - t.pts[2]).length();
            h_cnt += 3;
            c_min = c_min.min(t.mn);
            c_max = c_max.max(t.mx);
        }
        let h_avg = (h_sum / h_cnt.max(1) as f64).max(1e-9);
        let ka = dom_k.get(pair.domain_a).copied().unwrap_or(1.0);
        let kb = dom_k.get(pair.domain_b).copied().unwrap_or(1.0);
        let k_pair = (0.5 * (ka + kb)).max(1e-30);
        let gamma = 2.0e3 * k_pair / h_avg;

        let mut grid = UniformGrid3D::new(c_min - pad, c_max + pad, dst_tris.len(), 24);
        for (ti, t) in dst_tris.iter().enumerate() {
            grid.insert(t.mn - pad, t.mx + pad, ti);
        }
        let mut visited = vec![0u32; dst_tris.len()];
        let mut stamp = 0u32;

        for st in &src_tris {
            grid.query_unique(st.mn - pad, st.mx + pad, &mut visited, &mut stamp, |ti| {
                let dt = &dst_tris[ti];
                if st.outward.dot(dt.outward) > -0.7 {
                    return false;
                }
                let Some(poly) = coplanar_triangle_overlap(st.pts, dt.pts, tol) else {
                    return false;
                };
                coupled_edges.push((st.nodes[0], dt.nodes[0]));
                let idx6 = [
                    st.nodes[0], st.nodes[1], st.nodes[2],
                    dt.nodes[0], dt.nodes[1], dt.nodes[2],
                ];
                for k in 1..(poly.len() - 1) {
                    let v0 = poly[0];
                    let v1 = poly[k];
                    let v2 = poly[k + 1];
                    let sub_area = (v1 - v0).cross(v2 - v0).length() * 0.5;
                    if sub_area <= 0.0 {
                        continue;
                    }
                    let scale = (sub_area / 3.0) * gamma;
                    for &q in &TRI_Q {
                        let qp = v0 * q[0] + v1 * q[1] + v2 * q[2];
                        let Some(bs) = triangle_barycentric(qp, st.pts[0], st.pts[1], st.pts[2]) else {
                            continue;
                        };
                        let Some(bd) = triangle_barycentric(qp, dt.pts[0], dt.pts[1], dt.pts[2]) else {
                            continue;
                        };
                        let c6 = [bs[0], bs[1], bs[2], -bd[0], -bd[1], -bd[2]];
                        for a in 0..6 {
                            let ca = c6[a];
                            if ca == 0.0 {
                                continue;
                            }
                            for b in 0..6 {
                                let cb = c6[b];
                                if cb == 0.0 {
                                    continue;
                                }
                                for comp in 0..dof_stride {
                                    triplets.push((
                                        idx6[a] * dof_stride + comp,
                                        idx6[b] * dof_stride + comp,
                                        scale * ca * cb,
                                    ));
                                }
                            }
                        }
                    }
                }
                false
            });
        }
    }
}

fn prepare_mesh_for_study(
    project: &Project,
    params: &HashMap<String, f64>,
    label: &str,
    tx: &Sender<SolverMsg>,
) -> Option<(Vec<ResolvedFeature>, Arc<MeshData>)> {
    let features = match resolve_features(project, params) {
        Ok(f) => f,
        Err(e) => {
            let _ = tx.send(SolverMsg::Failed { message: format!("几何解析失败: {e}") });
            return None;
        }
    };
    let mesh = match generate_mesh(project, params) {
        Ok(m) => m,
        Err(e) => {
            let _ = tx.send(SolverMsg::Failed { message: format!("网格生成失败: {e}") });
            return None;
        }
    };
    let _ = tx.send(SolverMsg::Log(format!(
        "{label}：{} 节点，{} 四面体单元，{} 边界面（{:.1} ms）",
        mesh.nodes.len(),
        mesh.tets.len(),
        mesh.boundary_faces.len(),
        mesh.generation_ms
    )));
    Some((features, mesh))
}

/// Run a stationary or single-parameter-sweep study on a background thread.
pub fn run_study(project: Project, tx: Sender<SolverMsg>, cancel: Arc<AtomicBool>) {
    let (params, evals) = evaluate_project_parameters(&project);
    if let Some((i, e)) = evals
        .iter()
        .enumerate()
        .find_map(|(i, ev)| ev.error.as_ref().map(|msg| (i, msg.clone())))
    {
        let name = project.parameters.get(i).map(|p| p.name.as_str()).unwrap_or("?");
        let _ = tx.send(SolverMsg::Failed {
            message: format!("参数表存在错误：参数 '{name}' — {e}"),
        });
        return;
    }
    let mut cases: Vec<(Option<f64>, HashMap<String, f64>, String)> = Vec::new();
    if project.study.kind == crate::model::StudyKind::Transient {
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &params, "瞬态求解网格", &tx) else {
            return;
        };
        let max_iter = project.study.max_iterations.clamp(10, 50_000);
        let mut ec_unconverged = false;
        let mut unconverged_steps: Vec<String> = Vec::new();
        let res = solve_transient_cases(
            &project,
            &params,
            &mesh,
            &features,
            &cancel,
            |idx, total, sol| {
                let conv_note = if sol.stats.converged {
                    ""
                } else if idx == 0 {
                    ec_unconverged = true;
                    " [电学预求解未完全收敛]"
                } else {
                    unconverged_steps.push(sol.case_label.clone());
                    " [未完全收敛]"
                };
                let step_prefix = if idx == 0 {
                    format!("初始态（{}）", sol.case_label)
                } else {
                    let total_steps = total.saturating_sub(1);
                    format!("时间步 {idx}/{total_steps}（{}）", sol.case_label)
                };
                let _ = tx.send(SolverMsg::Log(format!(
                    "{step_prefix}：范围 [{:.4}, {:.4}] {}{conv_note}",
                    sol.result.min,
                    sol.result.max,
                    sol.result.unit
                )));
                let _ = tx.send(SolverMsg::CaseDone { index: idx, solution: sol });
            },
            |step, total, iter, residual, rel, t_now| {
                let _ = tx.send(SolverMsg::Progress {
                    case: step,
                    case_count: total,
                    iter,
                    max_iter,
                    residual,
                    rel_residual: rel,
                    param_value: Some(t_now),
                });
            },
        );
        match res {
            Ok(solved_cases) => {
                if ec_unconverged {
                    let _ = tx.send(SolverMsg::Log(
                        "警告：瞬态焦耳热的稳态电学预求解未完全收敛，后续焦耳热源可能存在偏差。".to_owned(),
                    ));
                }
                if !unconverged_steps.is_empty() {
                    let _ = tx.send(SolverMsg::Log(format!(
                        "警告：瞬态求解中共有 {} 个时间步未完全收敛（首个：{}），建议增大最大迭代次数或减小时间步长。",
                        unconverged_steps.len(),
                        unconverged_steps[0]
                    )));
                }
                let _ = tx.send(SolverMsg::Finished { cases: solved_cases.len() });
            }
            Err(e) if e == CANCELLED_MSG => {
                let _ = tx.send(SolverMsg::Cancelled);
            }
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
            }
        }
        return;
    }
    match project.study.kind {
        crate::model::StudyKind::Stationary => {
            cases.push((None, params.clone(), "稳态".to_owned()));
        }
        crate::model::StudyKind::Transient => unreachable!(),
        crate::model::StudyKind::Parametric => {
            let pname = project.study.sweep_parameter.trim().to_owned();
            if pname.is_empty() {
                let _ = tx.send(SolverMsg::Failed { message: "请选择要扫描的参数".to_owned() });
                return;
            }
            if !params.contains_key(&pname) {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!("扫描参数 '{pname}' 不存在或无法求值"),
                });
                return;
            }
            let values = match parse_sweep_values(&project.study.sweep_values, &params) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: format!("参数扫描取值无效: {e}") });
                    return;
                }
            };
            for v in values {
                let mut case_params = params.clone();
                case_params.insert(pname.clone(), v);
                cases.push((Some(v), case_params, format!("{pname} = {}", fmt_num(v))));
            }
        }
    }
    let total = cases.len();
    for (idx, (param_value, case_params, case_label)) in cases.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            let _ = tx.send(SolverMsg::Cancelled);
            return;
        }
        let _ = tx.send(SolverMsg::Log(format!(
            "── 工况 {}/{}：{} ──",
            idx + 1,
            total,
            case_label
        )));
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &case_params, "网格", &tx) else {
            return;
        };
        let max_iter = project.study.max_iterations.clamp(10, 50_000);
        let mut progress_cb = |iter: usize, residual: f64, rel: f64| {
            let _ = tx.send(SolverMsg::Progress {
                case: idx,
                case_count: total,
                iter,
                max_iter,
                residual,
                rel_residual: rel,
                param_value,
            });
        };
        let solved = solve_case(&project, &case_params, &mesh, &features, &cancel, &mut progress_cb);
        match solved {
            Ok((result, stats, convergence)) => {
                let _ = tx.send(SolverMsg::Log(format!(
                    "求解完成：{} 次 CG 迭代，相对残差 {:.3e}，{}，自由度 {}，非零元 {}，耗时 {:.1} ms",
                    stats.iterations,
                    stats.final_rel_residual,
                    if stats.converged { "已收敛" } else { "达到最大迭代次数" },
                    stats.dof,
                    stats.nnz,
                    stats.time_ms
                )));
                let _ = tx.send(SolverMsg::Log(format!(
                    "{} 范围：{:.4} … {} {}（平均 {:.4}）",
                    result.field_name, result.min, fmt_num(result.max), result.unit, result.avg
                )));
                let solution = CaseSolution {
                    mesh,
                    features: Arc::new(features),
                    result,
                    stats,
                    convergence,
                    param_value,
                    physics: project.physics.kind,
                    case_label,
                };
                let _ = tx.send(SolverMsg::CaseDone { index: idx, solution: Arc::new(solution) });
            }
            Err(e) => {
                if e == CANCELLED_MSG {
                    let _ = tx.send(SolverMsg::Cancelled);
                } else {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                }
                return;
            }
        }
    }
    let _ = tx.send(SolverMsg::Finished { cases: total });
}


// ---------------------------------------------------------------------------
// 3D Linear Elastic Solid Mechanics (P1 Tetrahedra, 3 DOFs/node)
// ---------------------------------------------------------------------------

pub(crate) fn split_vec3_expr<'a>(raw: &'a str, label: &str) -> Result<[&'a str; 3], String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return Ok(["0", "0", "0"]);
    }
    let mut parts = Vec::with_capacity(3);
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(trimmed[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(trimmed[start..].trim());
    if parts.len() != 3 || parts.iter().any(|s| s.is_empty()) {
        return Err(format!(
            "{label} 格式应为逗号分隔的三维分量 \"fx, fy, fz\"（当前为 '{raw}'）"
        ));
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn parse_vec3_expr(raw: &str, label: &str) -> Result<[Expr; 3], String> {
    let parts = split_vec3_expr(raw, label)?;
    Ok([
        expr::parse(parts[0]).map_err(|e| format!("{label} X 分量 '{}': {e}", parts[0]))?,
        expr::parse(parts[1]).map_err(|e| format!("{label} Y 分量 '{}': {e}", parts[1]))?,
        expr::parse(parts[2]).map_err(|e| format!("{label} Z 分量 '{}': {e}", parts[2]))?,
    ])
}

pub(crate) fn lame_elasticity_matrix(e: f64, nu: f64) -> Result<[[f64; 6]; 6], String> {
    if !(e > 0.0 && e.is_finite()) {
        return Err(format!("杨氏模量 E 必须为正有限数（当前 {e:.3e} Pa）"));
    }
    if !(nu > -0.99 && nu < 0.4999 && nu.is_finite()) {
        return Err(format!("泊松比 ν 必须在 (-0.99, 0.4999) 范围内（当前 {nu:.4}）"));
    }
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e / (2.0 * (1.0 + nu));
    let c11 = lam + 2.0 * mu;
    let mut d = [[0.0f64; 6]; 6];
    d[0][0] = c11;
    d[1][1] = c11;
    d[2][2] = c11;
    d[0][1] = lam;
    d[0][2] = lam;
    d[1][0] = lam;
    d[1][2] = lam;
    d[2][0] = lam;
    d[2][1] = lam;
    d[3][3] = mu;
    d[4][4] = mu;
    d[5][5] = mu;
    Ok(d)
}

fn tet_b_matrix(grads: &[DVec3; 4]) -> [[f64; 12]; 6] {
    let mut b = [[0.0f64; 12]; 6];
    for (a, g) in grads.iter().enumerate() {
        let c = 3 * a;
        b[0][c] = g.x;
        b[1][c + 1] = g.y;
        b[2][c + 2] = g.z;
        b[3][c] = g.y;
        b[3][c + 1] = g.x;
        b[4][c + 1] = g.z;
        b[4][c + 2] = g.y;
        b[5][c] = g.z;
        b[5][c + 2] = g.x;
    }
    b
}

fn tet_elasticity_ke(grads: &[DVec3; 4], d_mat: &[[f64; 6]; 6], vol: f64) -> [[f64; 12]; 12] {
    let b = tet_b_matrix(grads);
    let mut db = [[0.0f64; 12]; 6];
    for i in 0..6 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..6 {
                s += d_mat[i][k] * b[k][j];
            }
            db[i][j] = s;
        }
    }
    let mut ke = [[0.0f64; 12]; 12];
    for i in 0..12 {
        for j in i..12 {
            let mut s = 0.0;
            for k in 0..6 {
                s += b[k][i] * db[k][j];
            }
            let val = s * vol;
            ke[i][j] = val;
            ke[j][i] = val;
        }
    }
    ke
}

pub(crate) fn parse_solid_materials(project: &Project) -> Result<Vec<(Expr, Expr)>, String> {
    let mut out = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let e_expr = expr::parse(&mat.youngs_modulus)
            .map_err(|e| format!("材料 '{}' 杨氏模量 E '{}': {e}", mat.name, mat.youngs_modulus))?;
        let nu_expr = expr::parse(&mat.poisson_ratio)
            .map_err(|e| format!("材料 '{}' 泊松比 ν '{}': {e}", mat.name, mat.poisson_ratio))?;
        out.push((e_expr, nu_expr));
    }
    if out.is_empty() {
        return Err("至少需要定义一个材料以求解固体力学".to_owned());
    }
    Ok(out)
}

fn eval_solid_body_loads(
    project: &Project,
    features: &[ResolvedFeature],
) -> Result<Vec<[Expr; 3]>, String> {
    let mut dom_loads = Vec::with_capacity(features.len());
    for d in 0..features.len() {
        let raw = project.domain_condition_expr(PhysicsKind::SolidMechanics, d);
        dom_loads.push(parse_vec3_expr(raw, &format!("域 #{} 体积力", d + 1))?);
    }
    Ok(dom_loads)
}

struct SolidAssembly {
    triplets: Vec<(u32, u32, f64)>,
    rhs: Vec<f64>,
    is_dirichlet: Vec<bool>,
    dir_value: Vec<f64>,
    oblique_rollers: Vec<(u32, DVec3)>,
    coupled_edges: Vec<(u32, u32)>,
}

pub(crate) fn eval_tet_elasticity(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    params: &HashMap<String, f64>,
    ti: usize,
    centroid: DVec3,
) -> Result<(f64, [[f64; 6]; 6]), String> {
    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
    let mat_idx = features
        .get(dom)
        .map(|f| f.material)
        .unwrap_or(0)
        .min(mat_exprs.len() - 1);
    let e_val = eval_spatial(&mat_exprs[mat_idx].0, params, centroid)
        .map_err(|e| format!("杨氏模量求值失败: {e}"))?;
    let nu_val = eval_spatial(&mat_exprs[mat_idx].1, params, centroid)
        .map_err(|e| format!("泊松比求值失败: {e}"))?;
    let d_mat = lame_elasticity_matrix(e_val, nu_val)?;
    Ok((e_val, d_mat))
}

fn assemble_solid_volume(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    dom_loads: &[[Expr; 3]],
    params: &HashMap<String, f64>,
    cancel: &AtomicBool,
) -> Result<(Vec<(u32, u32, f64)>, Vec<f64>, Vec<f64>), String> {
    let n = mesh.nodes.len();
    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 144);
    let mut rhs = vec![0.0f64; 3 * n];
    let mut dom_e = vec![0.0f64; features.len().max(1)];

    for (ti, tet) in mesh.tets.iter().enumerate() {
        if ti % 2048 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let p0 = mesh.node_vec(tet[0]);
        let p1 = mesh.node_vec(tet[1]);
        let p2 = mesh.node_vec(tet[2]);
        let p3 = mesh.node_vec(tet[3]);
        let j = glam::DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
        let det = j.determinant();
        let vol = det.abs() / 6.0;
        if vol < 1e-24 || !vol.is_finite() {
            continue;
        }
        let inv_t = j.inverse().transpose();
        let g1 = inv_t.x_axis;
        let g2 = inv_t.y_axis;
        let g3 = inv_t.z_axis;
        let g0 = -(g1 + g2 + g3);
        let grads = [g0, g1, g2, g3];

        let centroid = (p0 + p1 + p2 + p3) * 0.25;
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        let (e_val, d_mat) = eval_tet_elasticity(mesh, features, mat_exprs, params, ti, centroid)?;
        if let Some(slot) = dom_e.get_mut(dom) {
            *slot = slot.max(e_val);
        }

        let ke = tet_elasticity_ke(&grads, &d_mat, vol);
        let dofs: [u32; 12] = [
            tet[0] * 3, tet[0] * 3 + 1, tet[0] * 3 + 2,
            tet[1] * 3, tet[1] * 3 + 1, tet[1] * 3 + 2,
            tet[2] * 3, tet[2] * 3 + 1, tet[2] * 3 + 2,
            tet[3] * 3, tet[3] * 3 + 1, tet[3] * 3 + 2,
        ];
        for a in 0..12 {
            for b in 0..12 {
                let v = ke[a][b];
                if v != 0.0 {
                    triplets.push((dofs[a], dofs[b], v));
                }
            }
        }

        if let Some(load_exprs) = dom_loads.get(dom) {
            let mut fvec = [0.0f64; 3];
            for c in 0..3 {
                fvec[c] = eval_spatial(&load_exprs[c], params, centroid)
                    .map_err(|e| format!("域 #{} 体积力求值失败: {e}", dom + 1))?;
            }
            for &ni in tet {
                for (c, &fc) in fvec.iter().enumerate() {
                    rhs[ni as usize * 3 + c] += 0.25 * vol * fc;
                }
            }
        }
    }
    Ok((triplets, rhs, dom_e))
}

enum ParsedSolidBc {
    Fixed,
    Prescribed([Option<Expr>; 3]),
    Load([Expr; 3]),
    Roller,
}

fn assign_solid_dirichlet(
    is_dirichlet: &mut [bool],
    dir_value: &mut [f64],
    node: u32,
    axis: usize,
    value: f64,
    label: &str,
) -> Result<(), String> {
    if !value.is_finite() {
        return Err(format!("节点 #{node} 的位移约束非有限数值（{label}）"));
    }
    let dof = node as usize * 3 + axis;
    if is_dirichlet[dof] {
        let prev = dir_value[dof];
        let tol = 1e-9 * (1.0 + prev.abs().max(value.abs()));
        if (prev - value).abs() > tol {
            let ax = ["X", "Y", "Z"][axis];
            return Err(format!(
                "节点 #{node} 的 {ax} 位移约束冲突（{label}）：已指定 {prev:.4e} 与新值 {value:.4e} 不一致"
            ));
        }
        return Ok(());
    }
    is_dirichlet[dof] = true;
    dir_value[dof] = value;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn assemble_solid_bcs(
    project: &Project,
    mesh: &MeshData,
    params: &HashMap<String, f64>,
    dom_e: &[f64],
    triplets: &mut Vec<(u32, u32, f64)>,
    rhs: &mut [f64],
    is_dirichlet: &mut [bool],
    dir_value: &mut [f64],
) -> Result<Vec<(u32, DVec3)>, String> {
    let axes = ["X", "Y", "Z"];
    let mut parsed_bcs: HashMap<u32, Vec<ParsedSolidBc>> = HashMap::new();
    for bc in &project.physics.solid.boundaries {
        let parsed = match bc.kind {
            SolidBcKind::FixedConstraint => ParsedSolidBc::Fixed,
            SolidBcKind::Roller => ParsedSolidBc::Roller,
            SolidBcKind::PrescribedDisplacement => {
                let mut arr: [Option<Expr>; 3] = [None, None, None];
                for c in 0..3 {
                    if bc.mask[c] {
                        arr[c] = Some(expr::parse(&bc.values[c]).map_err(|e| {
                            format!("固体力学边界 #{} {} 位移 '{}': {e}", bc.boundary, axes[c], bc.values[c])
                        })?);
                    }
                }
                ParsedSolidBc::Prescribed(arr)
            }
            SolidBcKind::BoundaryLoad => {
                let e0 = expr::parse(&bc.values[0])
                    .map_err(|e| format!("固体力学边界 #{} X 载荷 '{}': {e}", bc.boundary, bc.values[0]))?;
                let e1 = expr::parse(&bc.values[1])
                    .map_err(|e| format!("固体力学边界 #{} Y 载荷 '{}': {e}", bc.boundary, bc.values[1]))?;
                let e2 = expr::parse(&bc.values[2])
                    .map_err(|e| format!("固体力学边界 #{} Z 载荷 '{}': {e}", bc.boundary, bc.values[2]))?;
                ParsedSolidBc::Load([e0, e1, e2])
            }
        };
        parsed_bcs.entry(bc.boundary).or_default().push(parsed);
    }

    let face_normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);
    let mut roller_normals: HashMap<(u32, u32), DVec3> = HashMap::new();

    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        let Some(bcs) = parsed_bcs.get(&face.boundary_id) else {
            continue;
        };
        let p0 = mesh.node_vec(face.tri[0]);
        let p1 = mesh.node_vec(face.tri[1]);
        let p2 = mesh.node_vec(face.tri[2]);
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        let fc = (p0 + p1 + p2) / 3.0;

        for bc in bcs {
            match bc {
                ParsedSolidBc::Fixed => {
                    for &ni in &face.tri {
                        for c in 0..3 {
                            assign_solid_dirichlet(
                                is_dirichlet,
                                dir_value,
                                ni,
                                c,
                                0.0,
                                &format!("边界 #{} 固定约束", face.boundary_id),
                            )?;
                        }
                    }
                }
                ParsedSolidBc::Prescribed(exprs) => {
                    for &ni in &face.tri {
                        let pn = mesh.node_vec(ni);
                        for (c, maybe_e) in exprs.iter().enumerate() {
                            if let Some(e) = maybe_e {
                                let v = eval_spatial(e, params, pn)
                                    .map_err(|err| format!("指定位移求值失败: {err}"))?;
                                assign_solid_dirichlet(
                                    is_dirichlet,
                                    dir_value,
                                    ni,
                                    c,
                                    v,
                                    &format!("边界 #{} 指定位移", face.boundary_id),
                                )?;
                            }
                        }
                    }
                }
                ParsedSolidBc::Load(exprs) => {
                    if area < 1e-24 || !area.is_finite() {
                        continue;
                    }
                    let mut tvec = [0.0f64; 3];
                    for c in 0..3 {
                        tvec[c] = eval_spatial(&exprs[c], params, fc)
                            .map_err(|err| format!("边界载荷求值失败: {err}"))?;
                    }
                    for &ni in &face.tri {
                        for (c, &tc) in tvec.iter().enumerate() {
                            rhs[ni as usize * 3 + c] += (area / 3.0) * tc;
                        }
                    }
                }
                ParsedSolidBc::Roller => {
                    if let Some(nrm) = face_normals.get(fi).copied().flatten() {
                        let abs_n = [nrm.x.abs(), nrm.y.abs(), nrm.z.abs()];
                        if let Some((axis, _)) = abs_n.iter().enumerate().find(|(_, &v)| v > 1.0 - 1e-5) {
                            for &ni in &face.tri {
                                assign_solid_dirichlet(
                                    is_dirichlet,
                                    dir_value,
                                    ni,
                                    axis,
                                    0.0,
                                    &format!("边界 #{} 辊支承", face.boundary_id),
                                )?;
                            }
                        } else {
                            for &ni in &face.tri {
                                *roller_normals.entry((face.boundary_id, ni)).or_insert(DVec3::ZERO) +=
                                    nrm * area.max(1e-12);
                            }
                        }
                    }
                }
            }
        }
    }

    let max_e = dom_e.iter().copied().fold(1.0e9_f64, f64::max);
    let diag_len = (mesh.bbox.max - mesh.bbox.min).length().max(1e-6);
    let roller_penalty = 1.0e4 * max_e * diag_len;
    let mut oblique_rollers = Vec::new();
    for ((bid, ni), nsum) in roller_normals {
        if nsum.length_squared() <= 1e-24 {
            continue;
        }
        let nrm = nsum.normalize();
        let abs_n = [nrm.x.abs(), nrm.y.abs(), nrm.z.abs()];
        if let Some((axis, _)) = abs_n.iter().enumerate().find(|(_, &v)| v > 1.0 - 1e-5) {
            assign_solid_dirichlet(
                is_dirichlet,
                dir_value,
                ni,
                axis,
                0.0,
                &format!("边界 #{bid} 辊支承"),
            )?;
        } else {
            oblique_rollers.push((ni, nrm));
            let nv = [nrm.x, nrm.y, nrm.z];
            for a in 0..3 {
                for b in 0..3 {
                    triplets.push((ni * 3 + a as u32, ni * 3 + b as u32, roller_penalty * nv[a] * nv[b]));
                }
            }
        }
    }
    Ok(oblique_rollers)
}

fn invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-300 || !det.is_finite() {
        return [
            [if m[0][0].abs() > 1e-30 { 1.0 / m[0][0] } else { 1.0 }, 0.0, 0.0],
            [0.0, if m[1][1].abs() > 1e-30 { 1.0 / m[1][1] } else { 1.0 }, 0.0],
            [0.0, 0.0, if m[2][2].abs() > 1e-30 { 1.0 / m[2][2] } else { 1.0 }],
        ];
    }
    let inv = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

fn extract_block3_inv(a: &Csr, num_nodes: usize) -> Vec<[[f64; 3]; 3]> {
    let mut blocks = vec![[[0.0f64; 3]; 3]; num_nodes];
    for (node, blk) in blocks.iter_mut().enumerate() {
        let base = node * 3;
        for r in 0..3 {
            let row = base + r;
            for idx in a.row_ptr[row]..a.row_ptr[row + 1] {
                let col = a.col_idx[idx] as usize;
                if col >= base && col < base + 3 {
                    blk[r][col - base] = a.values[idx];
                }
            }
        }
        *blk = invert_3x3(*blk);
    }
    blocks
}

fn apply_block3_precond(blocks: &[[[f64; 3]; 3]], r: &[f64], z: &mut [f64]) {
    for (node, blk) in blocks.iter().enumerate() {
        let base = node * 3;
        let r0 = r[base];
        let r1 = r[base + 1];
        let r2 = r[base + 2];
        z[base] = blk[0][0] * r0 + blk[0][1] * r1 + blk[0][2] * r2;
        z[base + 1] = blk[1][0] * r0 + blk[1][1] * r1 + blk[1][2] * r2;
        z[base + 2] = blk[2][0] * r0 + blk[2][1] * r1 + blk[2][2] * r2;
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_cg_block3(
    a: &Csr,
    rhs: &[f64],
    is_dir: &[bool],
    dir_value: &[f64],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(Vec<f64>, Vec<ConvergencePoint>, bool), String> {
    let n = a.n;
    let num_nodes = n / 3;
    let mut x = vec![0.0f64; n];
    let mut r = vec![0.0f64; n];
    for i in 0..n {
        if is_dir[i] {
            x[i] = dir_value[i];
            r[i] = 0.0;
        } else {
            r[i] = rhs[i];
        }
    }
    let b_norm = norm(&r);
    if b_norm < 1e-300 {
        let conv = vec![ConvergencePoint { iter: 0, residual: 0.0, rel_residual: 0.0 }];
        progress(0, 0.0, 0.0);
        return Ok((x, conv, true));
    }
    let inv_blocks = extract_block3_inv(a, num_nodes);
    let mut z = vec![0.0f64; n];
    apply_block3_precond(&inv_blocks, &r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0f64; n];
    let mut conv = Vec::with_capacity(max_iter as usize + 1);
    conv.push(ConvergencePoint { iter: 0, residual: b_norm, rel_residual: 1.0 });
    progress(0, b_norm, 1.0);
    let mut converged = false;
    let mut last_rel = 1.0f64;

    for iter in 1..=max_iter as usize {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        a.matvec(&p, &mut ap);
        let pap = dot(&p, &ap);
        if !(pap > 0.0) || !pap.is_finite() {
            return Err(format!(
                "固体力学共轭梯度法在第 {iter} 步遇到非正定方向（p·Ap = {pap:.3e}），请检查约束是否消除刚体位移"
            ));
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let r_norm = norm(&r);
        let rel = r_norm / b_norm;
        last_rel = rel;
        conv.push(ConvergencePoint { iter, residual: r_norm, rel_residual: rel });
        progress(iter, r_norm, rel);
        if rel <= tol {
            converged = true;
            break;
        }
        apply_block3_precond(&inv_blocks, &r, &mut z);
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new.abs() < 1e-300 {
            if rel <= tol * 10.0 {
                converged = true;
            }
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    if !converged && last_rel > tol * 1e4 {
        return Err(format!(
            "固体力学求解未收敛（最终相对残差 {last_rel:.3e}，最大迭代 {max_iter} 步），请检查刚体约束或提高最大迭代次数"
        ));
    }
    Ok((x, conv, converged))
}

fn compute_solid_von_mises(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    mat_exprs: &[(Expr, Expr)],
    features: &[ResolvedFeature],
    params: &HashMap<String, f64>,
) -> Result<Vec<f64>, String> {
    let n = mesh.nodes.len();
    let mut accum = vec![0.0f64; n];
    let mut weight = vec![0.0f64; n];

    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let centroid = (mesh.node_vec(tet[0])
            + mesh.node_vec(tet[1])
            + mesh.node_vec(tet[2])
            + mesh.node_vec(tet[3]))
            * 0.25;
        let (_, d_mat) = eval_tet_elasticity(mesh, features, mat_exprs, params, ti, centroid)?;
        let Some((vol, stress)) = tet_stress_voigt(mesh, disp, tet, &d_mat) else {
            continue;
        };
        let d01 = stress[0] - stress[1];
        let d12 = stress[1] - stress[2];
        let d20 = stress[2] - stress[0];
        let vm = (0.5 * (d01 * d01 + d12 * d12 + d20 * d20)
            + 3.0 * (stress[3] * stress[3] + stress[4] * stress[4] + stress[5] * stress[5]))
            .max(0.0)
            .sqrt();
        for ni in tet {
            let idx = ni as usize;
            accum[idx] += vm * vol;
            weight[idx] += vol;
        }
    }
    Ok(accum
        .into_iter()
        .zip(weight)
        .map(|(a, w)| if w > 0.0 { a / w } else { 0.0 })
        .collect())
}

pub(crate) fn tet_stress_voigt(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    tet: [u32; 4],
    d_mat: &[[f64; 6]; 6],
) -> Option<(f64, [f64; 6])> {
    let p0 = mesh.node_vec(tet[0]);
    let p1 = mesh.node_vec(tet[1]);
    let p2 = mesh.node_vec(tet[2]);
    let p3 = mesh.node_vec(tet[3]);
    let j = glam::DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
    let vol = j.determinant().abs() / 6.0;
    if vol < 1e-24 || !vol.is_finite() {
        return None;
    }
    let inv_t = j.inverse().transpose();
    let g1 = inv_t.x_axis;
    let g2 = inv_t.y_axis;
    let g3 = inv_t.z_axis;
    let grads = [-(g1 + g2 + g3), g1, g2, g3];
    let b = tet_b_matrix(&grads);
    let mut u_loc = [0.0f64; 12];
    for a in 0..4 {
        let u = disp[tet[a] as usize];
        u_loc[3 * a] = u[0];
        u_loc[3 * a + 1] = u[1];
        u_loc[3 * a + 2] = u[2];
    }
    let mut strain = [0.0f64; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for k in 0..12 {
            s += b[i][k] * u_loc[k];
        }
        strain[i] = s;
    }
    let mut stress = [0.0f64; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for k in 0..6 {
            s += d_mat[i][k] * strain[k];
        }
        stress[i] = s;
    }
    Some((vol, stress))
}

fn gram6_is_full_rank(mut g: [[f64; 6]; 6]) -> bool {
    let max_diag = (0..6).map(|i| g[i][i].abs()).fold(0.0f64, f64::max);
    if max_diag <= 1e-18 || !max_diag.is_finite() {
        return false;
    }
    let eps = max_diag * 1e-8;
    for col in 0..6 {
        let mut piv = col;
        let mut piv_val = g[col][col].abs();
        for r in (col + 1)..6 {
            let v = g[r][col].abs();
            if v > piv_val {
                piv_val = v;
                piv = r;
            }
        }
        if piv_val <= eps || !piv_val.is_finite() {
            return false;
        }
        if piv != col {
            g.swap(col, piv);
        }
        let diag = g[col][col];
        for r in (col + 1)..6 {
            let f = g[r][col] / diag;
            for c in col..6 {
                g[r][c] -= f * g[col][c];
            }
        }
    }
    true
}

fn validate_solid_rigid_body_constraints(
    mesh: &MeshData,
    coupled_edges: &[(u32, u32)],
    is_dirichlet: &[bool],
    oblique_rollers: &[(u32, DVec3)],
) -> Result<(), String> {
    let n = mesh.nodes.len();
    if n == 0 {
        return Ok(());
    }
    let mut parent: Vec<usize> = (0..n).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let mut unite = |a: usize, b: usize| {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[ra] = rb;
        }
    };
    for tet in &mesh.tets {
        let r0 = tet[0] as usize;
        for &ni in &tet[1..] {
            unite(r0, ni as usize);
        }
    }
    for &(a, b) in coupled_edges {
        unite(a as usize, b as usize);
    }

    let mut comp_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        comp_nodes.entry(r).or_default().push(i);
    }
    let mut oblique_by_node: HashMap<usize, Vec<DVec3>> = HashMap::new();
    for &(ni, nrm) in oblique_rollers {
        oblique_by_node.entry(ni as usize).or_default().push(nrm);
    }

    let basis = [DVec3::X, DVec3::Y, DVec3::Z];
    for nodes in comp_nodes.values() {
        let inv_cnt = 1.0 / (nodes.len() as f64);
        let centroid = nodes.iter().fold(DVec3::ZERO, |acc, &i| acc + mesh.node_vec(i as u32)) * inv_cnt;
        let scale = nodes
            .iter()
            .map(|&i| (mesh.node_vec(i as u32) - centroid).length())
            .fold(0.0f64, f64::max)
            .max(1e-6);
        let mut gram = [[0.0f64; 6]; 6];
        let mut add_constraint = |p: DVec3, dir: DVec3| {
            let d = (p - centroid) / scale;
            let rot = d.cross(dir);
            let row = [dir.x, dir.y, dir.z, rot.x, rot.y, rot.z];
            for a in 0..6 {
                for b in 0..6 {
                    gram[a][b] += row[a] * row[b];
                }
            }
        };
        for &i in nodes {
            let p = mesh.node_vec(i as u32);
            for (c, &dir) in basis.iter().enumerate() {
                if is_dirichlet[3 * i + c] {
                    add_constraint(p, dir);
                }
            }
            if let Some(nrms) = oblique_by_node.get(&i) {
                for &nrm in nrms {
                    add_constraint(p, nrm);
                }
            }
        }
        if !gram6_is_full_rank(gram) {
            return Err(
                "固体力学约束不足：存在未消除的刚体平动或转动自由度（每个连通域需约束全部 6 个刚体模态，例如设置固定约束或三向正交辊支承）。"
                    .to_owned(),
            );
        }
    }
    Ok(())
}

fn assemble_solid_system(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    cancel: &AtomicBool,
) -> Result<SolidAssembly, String> {
    let n = mesh.nodes.len();
    let dom_loads = eval_solid_body_loads(project, features)?;
    let (mut triplets, mut rhs, dom_e) =
        assemble_solid_volume(mesh, features, mat_exprs, &dom_loads, params, cancel)?;

    let mut is_dirichlet = vec![false; 3 * n];
    let mut dir_value = vec![0.0f64; 3 * n];
    let oblique_rollers = assemble_solid_bcs(
        project,
        mesh,
        params,
        &dom_e,
        &mut triplets,
        &mut rhs,
        &mut is_dirichlet,
        &mut dir_value,
    )?;

    let mut coupled_edges = Vec::new();
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        let explicit_bcs = collect_explicit_bc_boundaries(project, PhysicsKind::SolidMechanics);
        assemble_identity_pairs(
            mesh,
            &active_pairs,
            &explicit_bcs,
            &dom_e,
            3,
            &mut triplets,
            &mut coupled_edges,
        );
    }

    Ok(SolidAssembly {
        triplets,
        rhs,
        is_dirichlet,
        dir_value,
        oblique_rollers,
        coupled_edges,
    })
}

fn solve_solid_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let n = mesh.nodes.len();
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let max_iter = project.study.max_iterations.clamp(10, 50_000);
    let mat_exprs = parse_solid_materials(project)?;

    let mut sys = assemble_solid_system(project, params, mesh, features, &mat_exprs, cancel)?;
    validate_solid_rigid_body_constraints(
        mesh,
        &sys.coupled_edges,
        &sys.is_dirichlet,
        &sys.oblique_rollers,
    )?;

    let dirichlet_dofs = sys.is_dirichlet.iter().filter(|b| **b).count();
    let mut matrix = Csr::from_triplets(3 * n, sys.triplets)?;
    let nnz = matrix.values.len();
    matrix.apply_dirichlet(&sys.is_dirichlet, &sys.dir_value, &mut sys.rhs);

    let (u_flat, convergence, converged) = solve_cg_block3(
        &matrix,
        &sys.rhs,
        &sys.is_dirichlet,
        &sys.dir_value,
        tol,
        max_iter,
        cancel,
        progress,
    )?;

    let mut disp = Vec::with_capacity(n);
    let mut mag = Vec::with_capacity(n);
    for i in 0..n {
        let u = [u_flat[3 * i], u_flat[3 * i + 1], u_flat[3 * i + 2]];
        mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
        disp.push(u);
    }
    let vm = compute_solid_von_mises(mesh, &disp, &mat_exprs, features, params)?;
    let mut result = FieldResult::from_values(mag, PhysicsKind::SolidMechanics)?;
    result.displacement = Some(Arc::new(disp));
    result.von_mises = Some(Arc::new(vm));

    let stats = SolveStats {
        iterations: convergence.last().map(|c| c.iter).unwrap_or(0),
        final_rel_residual: convergence.last().map(|c| c.rel_residual).unwrap_or(0.0),
        initial_residual: convergence.first().map(|c| c.residual).unwrap_or(0.0),
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof: 3 * n,
        nnz,
        dirichlet_nodes: dirichlet_dofs,
        converged,
        max_iterations: max_iter,
        external: false,
    };
    Ok((result, stats, convergence))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{MeshPreset, PhysicsKind};

    fn quiet_cancel() -> AtomicBool {
        AtomicBool::new(false)
    }

    #[test]
    fn demo_heat_solve_converges() {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        let params = project.param_map();
        let features = resolve_features(&project, &params).unwrap();
        let mesh = generate_mesh(&project, &params).unwrap();
        let cancel = quiet_cancel();
        let mut points = Vec::new();
        let (res, stats, conv) = solve_case(&project, &params, &mesh, &features, &cancel, &mut |it, r, rel| {
            points.push((it, r, rel));
        })
        .unwrap();
        assert!(stats.converged, "CG did not converge: {stats:?}");
        assert!(stats.iterations > 5);
        assert!(conv.len() >= 2);
        assert!(conv.last().unwrap().rel_residual < 1e-7);
        assert!(res.max > 293.15 + 5.0, "max={} min={} avg={}", res.max, res.min, res.avg);
        assert!(res.min >= 293.15 - 1e-6, "min={}", res.min);
        assert!(res.max < 2000.0, "max too hot: {}", res.max);
        println!(
            "demo heat: min={:.3} max={:.3} avg={:.3} iters={} rel={:.2e} time={:.1}ms",
            res.min, res.max, res.avg, stats.iterations, stats.final_rel_residual, stats.time_ms
        );
    }

    #[test]
    fn parametric_sweep_runs_all_cases() {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        project.study.kind = crate::model::StudyKind::Parametric;
        project.study.sweep_parameter = "h_conv".into();
        project.study.sweep_values = "10, 25, 50, 100".into();
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        run_study(project, tx, cancel);
        let mut cases = 0usize;
        let mut finished = false;
        let mut maxes = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            match msg {
                SolverMsg::CaseDone { index, solution } => {
                    assert_eq!(index, cases);
                    cases += 1;
                    maxes.push(solution.result.max);
                }
                SolverMsg::Finished { cases: n } => {
                    assert_eq!(n, 4);
                    finished = true;
                }
                SolverMsg::Failed { message } => panic!("sweep failed: {message}"),
                _ => {}
            }
        }
        assert_eq!(cases, 4);
        assert!(finished);
        // Stronger cooling (higher h) must lower the peak temperature.
        assert!(maxes[0] > maxes[1], "maxima should decrease with h: {maxes:?}");
        assert!(maxes[1] > maxes[2], "maxima should decrease with h: {maxes:?}");
        assert!(maxes[2] > maxes[3], "maxima should decrease with h: {maxes:?}");
    }

    #[test]
    fn electrostatics_solve() {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        project.physics.kind = PhysicsKind::Electrostatics;
        let params = project.param_map();
        let features = resolve_features(&project, &params).unwrap();
        let mesh = generate_mesh(&project, &params).unwrap();
        let cancel = quiet_cancel();
        let (res, stats, _) = solve_case(&project, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        assert!((res.min - 0.0).abs() < 1e-5, "min={}", res.min);
        assert!((res.max - 10.0).abs() < 1e-3, "max={}", res.max);
        println!("electro: min={:.4} max={:.4} iters={}", res.min, res.max, stats.iterations);
    }

    #[test]
    fn form_assembly_identity_pair_continuity_and_disabled_control() {
        use crate::model::{
            GeometryFeature, GeometryFinalization, GeometryKind, HeatBc, HeatBcKind, MeshPreset,
        };
        let mut p = Project::demo();
        p.geometry_finalization = GeometryFinalization::FormAssembly;
        // Two touching blocks in series along X: [-0.05, 0.05] and [0.05, 0.15] (total length 0.20 m),
        // with different depths on the second block's mesh or matching cross-section [0.04 x 0.04].
        // Using widths 0.08 and 0.12 gives distinct X subdivisions while touching at x = 0.08.
        p.geometry = vec![
            GeometryFeature {
                name: "左块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.08".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.04".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "右块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.12".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.14".into(), "0.0".into(), "0.0".into()],
            },
        ];
        p.physics.heat.domain_sources.clear();
        // Domain 0 -X face is boundary 1 (x = 0.0), Domain 1 +X face is boundary 8 (x = 0.20).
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
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        assert_eq!(mesh.identity_pairs.len(), 1);
        p.sync_identity_pairs(mesh.identity_pairs.clone());

        // 1. Enabled identity pair: temperature must be continuous linear profile T(x) = 300 + 500 * x.
        let (res_on, stats_on, _) = solve_case(
            &p,
            &params,
            mesh.as_ref(),
            &features,
            &AtomicBool::new(false),
            &mut |_, _, _| {},
        )
        .unwrap();
        assert!(stats_on.converged, "identity-pair solve did not converge");
        let mut max_err = 0.0f64;
        for (i, &pt) in mesh.nodes.iter().enumerate() {
            let exact = 300.0 + 100.0 * (pt[0] / 0.20);
            max_err = max_err.max((res_on.values[i] - exact).abs());
        }
        assert!(
            max_err < 0.5,
            "expected continuous linear T(x) across enabled identity pair, max error = {max_err:.4} K"
        );

        // 2. Disabled identity pair control: both blocks must remain thermally disconnected (300 K vs 400 K).
        p.identity_pairs[0].enabled = false;
        let (res_off, stats_off, _) = solve_case(
            &p,
            &params,
            mesh.as_ref(),
            &features,
            &AtomicBool::new(false),
            &mut |_, _, _| {},
        )
        .unwrap();
        assert!(stats_off.converged, "disabled-pair solve did not converge");
        for &ni in &mesh.domains[0].nodes {
            assert!(
                (res_off.values[ni as usize] - 300.0).abs() < 1e-3,
                "left block should stay at 300 K when pair is disabled, got {}",
                res_off.values[ni as usize]
            );
        }
        for &ni in &mesh.domains[1].nodes {
            assert!(
                (res_off.values[ni as usize] - 400.0).abs() < 1e-3,
                "right block should stay at 400 K when pair is disabled, got {}",
                res_off.values[ni as usize]
            );
        }
    }

    #[test]
    fn form_assembly_electrostatics_identity_pair_continuity() {
        use crate::model::{
            ElectroBc, ElectroBcKind, GeometryFeature, GeometryFinalization, GeometryKind, MeshPreset,
        };
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::Electrostatics;
        p.geometry_finalization = GeometryFinalization::FormAssembly;
        p.materials[0].eps_r = "1".into();
        p.geometry = vec![
            GeometryFeature {
                name: "左介质".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.025".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "右介质".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.075".into(), "0.0".into(), "0.0".into()],
            },
        ];
        p.physics.electro.domain_sources.clear();
        p.physics.electro.boundaries = vec![
            ElectroBc {
                id: 1,
                boundary: 1,
                selection: None,
                kind: ElectroBcKind::Ground,
                value: "0".into(),
            },
            ElectroBc {
                id: 2,
                boundary: 8,
                selection: None,
                kind: ElectroBcKind::Potential,
                value: "10".into(),
            },
        ];
        p.mesh.preset = MeshPreset::Coarser;
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        assert_eq!(mesh.identity_pairs.len(), 1);
        p.sync_identity_pairs(mesh.identity_pairs.clone());

        let (res, stats, _) = solve_case(
            &p,
            &params,
            mesh.as_ref(),
            &features,
            &AtomicBool::new(false),
            &mut |_, _, _| {},
        )
        .unwrap();
        assert!(stats.converged, "electrostatic identity-pair solve must converge");
        let mut max_err = 0.0f64;
        for (i, &pt) in mesh.nodes.iter().enumerate() {
            let exact = 10.0 * (pt[0] / 0.10);
            max_err = max_err.max((res.values[i] - exact).abs());
        }
        assert!(
            max_err < 0.05,
            "expected continuous linear electrostatic potential V(x) = 100*x, max error = {max_err:.5} V"
        );
    }

    #[test]
    fn electric_currents_solve_dirichlet_and_neumann() {
        use crate::model::{CurrentBc, CurrentBcKind, GeometryFeature, GeometryKind};
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::ElectricCurrents;
        p.mesh.preset = MeshPreset::Coarser;
        // Single copper block [0, 0.1] x [-0.02, 0.02] x [-0.02, 0.02], sigma = 5.96e7 S/m.
        p.geometry = vec![GeometryFeature {
            name: "铜导体".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.1".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        }];
        p.physics.current.domain_sources.clear();
        // 1. Dirichlet V(0) = 0, V(0.1) = 10 V -> linear V(x) = 100 * x.
        p.physics.current.boundaries = vec![
            CurrentBc {
                id: 1,
                boundary: 1,
                selection: None,
                kind: CurrentBcKind::Ground,
                value: "0".into(),
            },
            CurrentBc {
                id: 2,
                boundary: 2,
                selection: None,
                kind: CurrentBcKind::Potential,
                value: "10".into(),
            },
        ];
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "electric currents Dirichlet solve failed: {stats:?}");
        for (i, &pt) in mesh.nodes.iter().enumerate() {
            let exact = 100.0 * pt[0];
            assert!((res.values[i] - exact).abs() < 1e-3, "x={} got {} exact {}", pt[0], res.values[i], exact);
        }

        // 2. Neumann inward current density J_n = 5.96e7 A/m^2 at x = 0.1 -> dV/dx = J_n / sigma = 1 V/m, V(0.1) = 0.1 V.
        p.physics.current.boundaries[1] = CurrentBc {
            id: 2,
            boundary: 2,
            selection: None,
            kind: CurrentBcKind::NormalCurrentDensity,
            value: "5.96e7".into(),
        };
        let (res2, stats2, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats2.converged, "electric currents Neumann solve failed: {stats2:?}");
        for (i, &pt) in mesh.nodes.iter().enumerate() {
            let exact = pt[0];
            assert!((res2.values[i] - exact).abs() < 1e-3, "Neumann x={} got {} exact {}", pt[0], res2.values[i], exact);
        }
    }

    #[test]
    fn form_assembly_electric_currents_identity_pair_continuity() {
        use crate::model::{
            CurrentBc, CurrentBcKind, GeometryFeature, GeometryFinalization, GeometryKind,
        };
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::ElectricCurrents;
        p.geometry_finalization = GeometryFinalization::FormAssembly;
        p.geometry = vec![
            GeometryFeature {
                name: "左导体".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.025".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "右导体".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.075".into(), "0.0".into(), "0.0".into()],
            },
        ];
        p.physics.current.domain_sources.clear();
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into() },
            CurrentBc { id: 2, boundary: 8, selection: None, kind: CurrentBcKind::Potential, value: "12".into() },
        ];
        p.mesh.preset = MeshPreset::Coarser;
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        assert_eq!(mesh.identity_pairs.len(), 1);
        p.sync_identity_pairs(mesh.identity_pairs.clone());

        let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "electric currents identity-pair solve must converge");
        let mut max_err = 0.0f64;
        for (i, &pt) in mesh.nodes.iter().enumerate() {
            let exact = 12.0 * (pt[0] / 0.10);
            max_err = max_err.max((res.values[i] - exact).abs());
        }
        assert!(max_err < 0.05, "expected continuous linear V(x) = 120*x, max error = {max_err:.5} V");
    }

    #[test]
    fn electric_currents_low_sigma_convergence_and_constraint_validation() {
        use crate::model::{CurrentBc, CurrentBcKind, GeometryFeature, GeometryKind};
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::ElectricCurrents;
        p.mesh.preset = MeshPreset::Coarser;
        // Air-like very low conductivity sigma = 1e-12 S/m must still converge to exact V(x) = 100*x.
        p.materials[0].sigma = "1e-12".into();
        p.geometry = vec![GeometryFeature {
            name: "低电导块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.1".into(),
                depth: "0.025".into(),
                height: "0.025".into(),
            },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        }];
        p.physics.current.domain_sources.clear();
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into() },
            CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Potential, value: "10".into() },
        ];
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "low-sigma solve must converge: {stats:?}");
        let max_err = mesh
            .nodes
            .iter()
            .enumerate()
            .map(|(i, pt)| (res.values[i] - 100.0 * pt[0]).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-3, "low-sigma max_err = {max_err}");

        // Conflicting Dirichlet values on adjacent touching faces (bid 1 = 0 V, bid 3 = 5 V) must be rejected.
        p.physics.current.boundaries.push(CurrentBc {
            id: 3,
            boundary: 3,
            selection: None,
            kind: CurrentBcKind::Potential,
            value: "5".into(),
        });
        assert!(solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).is_err());

        // Two disconnected blocks where only block 0 has a Ground BC must be rejected.
        p.geometry.push(GeometryFeature {
            name: "浮空块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.05".into(),
                depth: "0.025".into(),
                height: "0.025".into(),
            },
            position: ["0.25".into(), "0.0".into(), "0.0".into()],
        });
        p.physics.current.boundaries.pop();
        let features2 = resolve_features(&p, &params).unwrap();
        let mesh2 = generate_mesh(&p, &params).unwrap();
        assert!(solve_case(&p, &params, &mesh2, &features2, &quiet_cancel(), &mut |_, _, _| {}).is_err());
    }

    #[test]
    fn joule_heating_coupled_solve_matches_analytical() {
        use crate::model::{CurrentBc, CurrentBcKind, GeometryFeature, GeometryKind, HeatBc, HeatBcKind};

        // 1D copper bar: L = 0.1 m, V(0)=0, V(L)=0.5 V, T(0)=T(L)=300 K, k=400, sigma=5.96e7.
        // Exact peak temperature at x = L/2: T_max = T0 + sigma * V0^2 / (8 * k).
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::JouleHeating;
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![GeometryFeature {
            name: "铜棒".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.1".into(),
                depth: "0.02".into(),
                height: "0.02".into(),
            },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        }];
        p.physics.heat.domain_sources.clear();
        p.physics.current.domain_sources.clear();
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into() },
            CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Potential, value: "0.5".into() },
        ];
        p.physics.heat.boundaries = vec![
            HeatBc { id: 3, boundary: 1, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into() },
            HeatBc { id: 4, boundary: 2, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into() },
        ];
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        assert!(res.secondary_values.is_some());
        let expected_tmax = 300.0 + 5.96e7 * 0.25 / (8.0 * 400.0);
        let rel_err = (res.max - expected_tmax).abs() / (expected_tmax - 300.0);
        assert!(
            rel_err < 0.03,
            "Joule peak T = {:.4} K, expected {:.4} K (rel err {:.4})",
            res.max,
            expected_tmax,
            rel_err
        );
    }

    #[test]
    fn transient_heat_adiabatic_matches_analytical() {
        use crate::model::{DomainCondition, GeometryFeature, GeometryKind, StudyKind};

        // Adiabatic copper cube with uniform heat source Q = 1e6 W/m^3: T(t) = T0 + (Q / (rho*cp)) * t.
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::HeatTransfer;
        p.study.kind = StudyKind::Transient;
        p.study.time_step = "2.0".into();
        p.study.time_steps = 5;
        p.study.initial_temp = "300.0".into();
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![GeometryFeature {
            name: "绝热铜块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.04".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.0".into(), "0.0".into(), "0.0".into()],
        }];
        p.physics.heat.boundaries.clear();
        p.physics.heat.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "1e6".into(),
        }];
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cases = solve_transient_cases(
            &p,
            &params,
            &mesh,
            &features,
            &quiet_cancel(),
            |_, _, _| {},
            |_, _, _, _, _, _| {},
        )
        .unwrap();
        assert_eq!(cases.len(), 6);
        let rate = 1e6 / (8960.0 * 385.0);
        for (step, c) in cases.iter().enumerate() {
            let t = step as f64 * 2.0;
            let expected = 300.0 + rate * t;
            assert!(
                (c.result.avg - expected).abs() < 1e-4,
                "step {step} (t={t}): avg = {}, expected = {expected}",
                c.result.avg
            );
        }
    }

    fn solid_steel_box_project(w: &str, d: &str, h: &str, pos: [&str; 3]) -> Project {
        use crate::model::{GeometryFeature, GeometryKind};
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![GeometryFeature {
            name: "钢块".into(),
            material: 6,
            kind: GeometryKind::Box { width: w.into(), depth: d.into(), height: h.into() },
            position: [pos[0].into(), pos[1].into(), pos[2].into()],
        }];
        p.physics.solid.domain_sources.clear();
        p
    }

    fn mk_solid_bc(id: u32, boundary: u32, kind: crate::model::SolidBcKind, values: [&str; 3]) -> crate::model::SolidBc {
        crate::model::SolidBc {
            id,
            boundary,
            selection: None,
            kind,
            values: [values[0].into(), values[1].into(), values[2].into()],
            mask: [true; 3],
        }
    }

    #[test]
    fn solid_mechanics_uniaxial_tension_matches_analytical() {
        use crate::model::SolidBcKind;
        let mut p = solid_steel_box_project("0.1", "0.04", "0.04", ["0.05", "0.02", "0.02"]);
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bid = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        p.physics.solid.boundaries = vec![
            mk_solid_bc(1, bid("-X"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(2, bid("-Y"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(3, bid("-Z"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(4, bid("+X"), SolidBcKind::BoundaryLoad, ["1e8", "0", "0"]),
        ];

        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "solid uniaxial CG did not converge: {stats:?}");
        let disp = res.displacement.as_ref().unwrap();
        let vm = res.von_mises.as_ref().unwrap();

        let eps_x = 1.0e8_f64 / 2.0e11_f64;
        let eps_lat = -0.30_f64 * eps_x;
        let max_u_err = mesh
            .nodes
            .iter()
            .enumerate()
            .map(|(i, pt)| {
                (disp[i][0] - eps_x * pt[0])
                    .abs()
                    .max((disp[i][1] - eps_lat * pt[1]).abs())
                    .max((disp[i][2] - eps_lat * pt[2]).abs())
            })
            .fold(0.0_f64, f64::max);
        assert!(max_u_err / (eps_x * 0.1) < 1e-3, "max_u_err={max_u_err:.3e}");
        let max_vm_err = vm.iter().map(|&s| (s - 1.0e8).abs() / 1.0e8).fold(0.0_f64, f64::max);
        assert!(max_vm_err < 1e-3, "max_vm_err={max_vm_err:.3e}");
    }

    #[test]
    fn solid_mechanics_cantilever_constraints_and_form_assembly() {
        use crate::model::{GeometryFeature, GeometryFinalization, GeometryKind, SolidBcKind};

        let mut p = solid_steel_box_project("0.12", "0.02", "0.02", ["0.06", "0.0", "0.0"]);
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bid = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;

        // 1. Single roller with zero load must be rejected (unconstrained rigid-body modes).
        p.physics.solid.boundaries = vec![mk_solid_bc(1, bid("-X"), SolidBcKind::Roller, ["0", "0", "0"])];
        assert!(solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).is_err());

        // 2. Conflicting FixedConstraint on -X and nonzero PrescribedDisplacement on adjacent +Y must be rejected.
        p.physics.solid.boundaries = vec![
            mk_solid_bc(1, bid("-X"), SolidBcKind::FixedConstraint, ["1+", "bad", "ignored"]),
            mk_solid_bc(2, bid("+Y"), SolidBcKind::PrescribedDisplacement, ["0", "0", "0.001"]),
        ];
        assert!(solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).is_err());

        // 3. Valid cantilever with invalid text in disabled/hidden fields must still solve.
        let mut presc_disabled = mk_solid_bc(3, bid("+Y"), SolidBcKind::PrescribedDisplacement, ["1+", "2*", "3/"]);
        presc_disabled.mask = [false, false, false];
        p.physics.solid.boundaries = vec![
            mk_solid_bc(1, bid("-X"), SolidBcKind::FixedConstraint, ["1+", "bad", "ignored"]),
            mk_solid_bc(2, bid("+X"), SolidBcKind::BoundaryLoad, ["0", "0", "-1e6"]),
            presc_disabled,
        ];
        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        let disp = res.displacement.as_ref().unwrap();
        assert!(disp.iter().map(|u| u[2]).fold(f64::INFINITY, f64::min) < -1e-6);
        assert!(res.von_mises.as_ref().unwrap().iter().copied().fold(0.0_f64, f64::max) > 1e6);

        // 4. FormAssembly two touching blocks with enabled Identity Pair under axial tension.
        let mut pa = solid_steel_box_project("0.05", "0.04", "0.04", ["0.025", "0.02", "0.02"]);
        pa.geometry_finalization = GeometryFinalization::FormAssembly;
        pa.geometry.push(GeometryFeature {
            name: "右块".into(),
            material: 6,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.075".into(), "0.02".into(), "0.02".into()],
        });
        let params_a = pa.param_map();
        let features_a = resolve_features(&pa, &params_a).unwrap();
        let mesh_a = generate_mesh(&pa, &params_a).unwrap();
        pa.sync_identity_pairs(mesh_a.identity_pairs.clone());
        let lx = mesh_a.boundaries.iter().find(|b| b.domain == 0 && b.name.contains("-X")).unwrap().id;
        let rx = mesh_a.boundaries.iter().find(|b| b.domain == 1 && b.name.contains("+X")).unwrap().id;
        pa.physics.solid.boundaries = vec![
            mk_solid_bc(1, lx, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
            mk_solid_bc(2, rx, SolidBcKind::BoundaryLoad, ["5e7", "0", "0"]),
        ];
        let (res_a, stats_a, _) =
            solve_case(&pa, &params_a, &mesh_a, &features_a, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats_a.converged);
        let disp_a = res_a.displacement.as_ref().unwrap();
        let avg_ux = |d: usize| {
            let ns = &mesh_a.domains[d].nodes;
            ns.iter().map(|&n| disp_a[n as usize][0]).sum::<f64>() / ns.len() as f64
        };
        assert!(avg_ux(0) > 1e-6 && avg_ux(1) > avg_ux(0) * 1.5);
    }
}
