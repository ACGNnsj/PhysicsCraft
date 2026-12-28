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

pub mod buckling;
mod fluid;
mod freq;
mod p2;
pub mod plasticity;
mod solver;


pub const CANCELLED_MSG: &str = "已取消求解";

#[derive(Clone, Debug)]
pub struct FieldResult {
    pub values: Vec<f64>,
    /// Secondary coupled field (e.g. electric potential V [V] in JouleHeating mode).
    pub secondary_values: Option<Arc<Vec<f64>>>,
    /// Nodal 3D displacement vector [u_x, u_y, u_z] [m] in SolidMechanics mode.
    pub displacement: Option<Arc<Vec<[f64; 3]>>>,
    /// Nodal volume-averaged von Mises stress [Pa] in structural modes.
    pub von_mises: Option<Arc<Vec<f64>>>,
    /// Coupled nodal temperature T [K] in ThermalStress / ElectroThermalStress modes.
    pub temperature: Option<Arc<Vec<f64>>>,
    /// Modal eigenfrequency f [Hz] when produced by an Eigenfrequency study.
    pub eigenfrequency_hz: Option<f64>,
    /// Nodal 3D velocity vector [u, v, w] [m/s] in LaminarFlow / ConjugateHeatTransfer modes.
    pub velocity: Option<Arc<Vec<[f64; 3]>>>,
    /// Nodal pressure p [Pa] in LaminarFlow / ConjugateHeatTransfer modes.
    pub pressure: Option<Arc<Vec<f64>>>,
    /// Imaginary part of nodal complex harmonic displacement [m] in FrequencyDomain studies.
    pub displacement_imag: Option<Arc<Vec<[f64; 3]>>>,
    /// Driving frequency f [Hz] in FrequencyDomain studies.
    pub frequency_hz: Option<f64>,
    /// Nodal volume-averaged equivalent plastic strain ε̄_p [-] in J2 elastoplastic solves.
    pub plastic_strain: Option<Arc<Vec<f64>>>,
    /// Critical buckling load factor λ_cr [-] when produced by a LinearBuckling study.
    pub buckling_factor: Option<f64>,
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
            temperature: None,
            eigenfrequency_hz: None,
            velocity: None,
            pressure: None,
            displacement_imag: None,
            frequency_hz: None,
            plastic_strain: None,
            buckling_factor: None,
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
        let n_threads = if self.values.len() >= 1_000_000 {
            solver::cached_spmv_threads().min((self.n / 2048).max(1))
        } else {
            1
        };
        self.matvec_with_threads(x, y, n_threads);
    }

    fn matvec_with_threads(&self, x: &[f64], y: &mut [f64], n_threads: usize) {
        solver::parallel_spmv(self, x, y, n_threads);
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

#[allow(clippy::too_many_arguments)]
fn solve_cg_with_precond(
    a: &Csr,
    rhs: &[f64],
    is_dir: &[bool],
    dir_value: &[f64],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
    mut apply_precond: impl FnMut(&[f64], &mut [f64]),
    strict_converge: bool,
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
    let mut z = vec![0.0f64; n];
    apply_precond(&r, &mut z);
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
        apply_precond(&r, &mut z);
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
    if strict_converge && !converged && last_rel > tol * 1e4 {
        return Err(format!(
            "固体力学求解未收敛（最终相对残差 {last_rel:.3e}，最大迭代 {max_iter} 步），请检查刚体约束或提高最大迭代次数"
        ));
    }
    Ok((x, conv, converged))
}

#[allow(clippy::too_many_arguments)]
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
    let inv_diag: Vec<f64> = a.diag_values().into_iter().map(|d| 1.0 / d).collect();
    solve_cg_with_precond(
        a,
        rhs,
        is_dir,
        dir_value,
        tol,
        max_iter,
        cancel,
        progress,
        |r, z| {
            for i in 0..r.len() {
                z[i] = inv_diag[i] * r[i];
            }
        },
        false,
    )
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

#[derive(Clone, Copy, Debug)]
pub(super) struct TempCoeffEntry {
    pub alpha_k: f64,
    pub alpha_sigma: f64,
    pub beta_mu: f64,
    pub t_ref: f64,
}

pub(super) fn parse_temp_coeffs_for_kind(
    project: &Project,
    params: &HashMap<String, f64>,
    kind: PhysicsKind,
) -> Result<HashMap<usize, TempCoeffEntry>, String> {
    let use_k = matches!(
        kind,
        PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress
            | PhysicsKind::ConjugateHeatTransfer
    );
    let use_sigma = matches!(
        kind,
        PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress
    );
    let use_mu = kind == PhysicsKind::ConjugateHeatTransfer;
    if !use_k && !use_sigma && !use_mu {
        return Ok(HashMap::new());
    }
    let mut out = HashMap::new();
    for (mi, mat) in project.materials.iter().enumerate() {
        let ak = if use_k && !mat.k_temp_coeff.trim().is_empty() {
            expr::eval(&mat.k_temp_coeff, params)
                .map_err(|e| format!("材料 '{}' 的导热温度系数 α_k: {e}", mat.name))?
        } else {
            0.0
        };
        let asig = if use_sigma && !mat.sigma_temp_coeff.trim().is_empty() {
            expr::eval(&mat.sigma_temp_coeff, params)
                .map_err(|e| format!("材料 '{}' 的电阻率温度系数 α_σ: {e}", mat.name))?
        } else {
            0.0
        };
        let bmu = if use_mu && !mat.mu_temp_coeff.trim().is_empty() {
            expr::eval(&mat.mu_temp_coeff, params)
                .map_err(|e| format!("材料 '{}' 的粘度温度系数 β_μ: {e}", mat.name))?
        } else {
            0.0
        };
        if ak.abs() > 0.0 || asig.abs() > 0.0 || bmu.abs() > 0.0 {
            let t_ref = if mat.ref_temp.trim().is_empty() {
                293.15
            } else {
                expr::eval(&mat.ref_temp, params)
                    .map_err(|e| format!("材料 '{}' 的参考温度 T_ref: {e}", mat.name))?
            };
            out.insert(
                mi,
                TempCoeffEntry {
                    alpha_k: ak,
                    alpha_sigma: asig,
                    beta_mu: bmu,
                    t_ref,
                },
            );
        }
    }
    Ok(out)
}

fn has_nonlinear_coeffs(coeffs: &HashMap<usize, TempCoeffEntry>, kind: PhysicsKind) -> bool {
    match kind {
        PhysicsKind::HeatTransfer | PhysicsKind::ThermalStress => {
            coeffs.values().any(|c| c.alpha_k.abs() > 0.0)
        }
        PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress => {
            coeffs.values().any(|c| c.alpha_k.abs() > 0.0 || c.alpha_sigma.abs() > 0.0)
        }
        _ => false,
    }
}

fn compute_joule_heating_per_tet(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    v_values: &[f64],
    temp_nl: Option<(&HashMap<usize, TempCoeffEntry>, &[f64])>,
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
        let mut sigma = eval_spatial(ast, params, centroid)
            .map_err(|e| format!("域 {} 电导率 σ 求值失败: {e}", domain + 1))?;
        if !(sigma > 0.0) || !sigma.is_finite() {
            return Err(format!("域 {} 电导率 σ 必须为正数（当前 {sigma:.4e}）", domain + 1));
        }
        if let Some((coeffs, t_vals)) = temp_nl {
            if let Some(c) = coeffs.get(&feat.material) {
                if c.alpha_sigma.abs() > 0.0 && t_vals.len() == mesh.nodes.len() {
                    let te = 0.25 * (t_vals[tet[0] as usize] + t_vals[tet[1] as usize]
                        + t_vals[tet[2] as usize] + t_vals[tet[3] as usize]);
                    sigma = crate::model::MaterialDef::eval_sigma(sigma, c.alpha_sigma, te, c.t_ref);
                }
            }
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
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => (&mat.k, "导热系数 k"),
            PhysicsKind::Electrostatics => (&mat.eps_r, "相对介电常数 εr"),
            PhysicsKind::ElectricCurrents => (&mat.sigma, "电导率 σ"),
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => (&mat.youngs_modulus, "杨氏模量 E"),
            PhysicsKind::LaminarFlow => (&mat.mu, "动力粘度 μ"),
        };
        let ast = parse_ctx(text, &format!("材料 '{}' 的{what}", mat.name))?;
        mat_asts.insert(mi, ast);
    }
    Ok((source_asts, mat_asts))
}

fn parse_physics_bcs(project: &Project, kind: PhysicsKind) -> Result<ParsedPhysicsBcs, String> {
    match kind {
        PhysicsKind::HeatTransfer
        | PhysicsKind::JouleHeating
        | PhysicsKind::ConjugateHeatTransfer => {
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
        PhysicsKind::SolidMechanics
        | PhysicsKind::ThermalStress
        | PhysicsKind::ElectroThermalStress => Err("结构力学请使用矢量弹性求解器".to_owned()),
        PhysicsKind::LaminarFlow => Err("层流请使用流体求解器".to_owned()),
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
    temp_nl: Option<(&HashMap<usize, TempCoeffEntry>, &[f64])>,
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
        let mut coeff = eval_spatial(mat_ast, params, centroid)
            .map_err(|e| format!("域 {} 材料属性求值失败: {e}", domain + 1))?;
        if let Some((coeffs, t_vals)) = temp_nl {
            if let Some(c) = coeffs.get(&feat.material) {
                if t_vals.len() == mesh.nodes.len() {
                    let te = 0.25 * (t_vals[tet[0] as usize] + t_vals[tet[1] as usize]
                        + t_vals[tet[2] as usize] + t_vals[tet[3] as usize]);
                    match kind {
                        PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer
                            if c.alpha_k.abs() > 0.0 =>
                        {
                            coeff = crate::model::MaterialDef::eval_k(coeff, c.alpha_k, te, c.t_ref);
                        }
                        PhysicsKind::ElectricCurrents if c.alpha_sigma.abs() > 0.0 => {
                            coeff = crate::model::MaterialDef::eval_sigma(coeff, c.alpha_sigma, te, c.t_ref);
                        }
                        _ => {}
                    }
                }
            }
        }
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
        PhysicsKind::HeatTransfer
        | PhysicsKind::JouleHeating
        | PhysicsKind::ConjugateHeatTransfer => {
            project.physics.heat.boundaries.iter().map(|bc| bc.boundary).collect()
        }
        PhysicsKind::Electrostatics => {
            project.physics.electro.boundaries.iter().map(|bc| bc.boundary).collect()
        }
        PhysicsKind::ElectricCurrents => {
            project.physics.current.boundaries.iter().map(|bc| bc.boundary).collect()
        }
        PhysicsKind::SolidMechanics
        | PhysicsKind::ThermalStress
        | PhysicsKind::ElectroThermalStress => {
            project.physics.solid.boundaries.iter().map(|bc| bc.boundary).collect()
        }
        PhysicsKind::LaminarFlow => {
            project.physics.fluid.boundaries.iter().map(|bc| bc.boundary).collect()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_scalar_system(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    kind: PhysicsKind,
    extra_tet_source: Option<&[f64]>,
    temp_nl: Option<(&HashMap<usize, TempCoeffEntry>, &[f64])>,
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
        temp_nl,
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
            kind.uses_heat(),
            params,
            &mut triplets,
            &mut coupled_edges,
        )?;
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

#[allow(clippy::too_many_arguments)]
fn solve_single_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    kind: PhysicsKind,
    extra_tet_source: Option<&[f64]>,
    temp_nl: Option<(&HashMap<usize, TempCoeffEntry>, &[f64])>,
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

    let mut sys = assemble_scalar_system(project, params, mesh, features, kind, extra_tet_source, temp_nl, cancel)?;
    let dirichlet_nodes = sys.is_dirichlet.iter().filter(|b| **b).count();
    match kind {
        PhysicsKind::HeatTransfer
        | PhysicsKind::JouleHeating
        | PhysicsKind::ConjugateHeatTransfer => {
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
        PhysicsKind::SolidMechanics
        | PhysicsKind::ThermalStress
        | PhysicsKind::ElectroThermalStress => {
            return Err("结构力学请通过 solve_case 入口调用矢量弹性求解器".to_owned());
        }
        PhysicsKind::LaminarFlow => {
            return Err("层流请通过 solve_case 入口调用流体求解器".to_owned());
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

#[allow(clippy::too_many_arguments)]
fn solve_heat_nonlinear_picard(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    extra_tet_source: Option<&[f64]>,
    coeffs: &HashMap<usize, TempCoeffEntry>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let nl_tol = expr::eval(&project.study.tolerance, params).unwrap_or(1e-6).clamp(1e-8, 1e-3);
    let (mut t_res, mut last_stats, _) = solve_single_steady(
        project, params, mesh, features, PhysicsKind::HeatTransfer, extra_tet_source, None, cancel, &mut |_, _, _| {},
    )?;
    let mut t_cur = t_res.values.clone();
    let mut total_iters = last_stats.iterations;
    let mut nl_conv = Vec::new();
    let mut converged = false;

    for iter in 1..=25usize {
        let (next_res, st, _) = solve_single_steady(
            project,
            params,
            mesh,
            features,
            PhysicsKind::HeatTransfer,
            extra_tet_source,
            Some((coeffs, &t_cur)),
            cancel,
            &mut |_, _, _| {},
        )?;
        total_iters += st.iterations;
        last_stats = st;

        let mut max_diff = 0.0f64;
        let mut max_mag = 1.0f64;
        for (cur, &nxt) in t_cur.iter_mut().zip(&next_res.values) {
            max_diff = max_diff.max((nxt - *cur).abs());
            max_mag = max_mag.max(nxt.abs());
            *cur = 0.3 * *cur + 0.7 * nxt;
        }
        let rel = max_diff / max_mag;
        nl_conv.push(ConvergencePoint { iter, residual: max_diff, rel_residual: rel });
        progress(iter, max_diff, rel);
        if rel <= nl_tol {
            converged = true;
            break;
        }
    }
    t_res = FieldResult::from_values(t_cur, PhysicsKind::HeatTransfer)?;
    last_stats.iterations = total_iters;
    last_stats.converged = last_stats.converged && converged;
    last_stats.final_rel_residual = nl_conv.last().map(|c| c.rel_residual).unwrap_or(0.0);
    last_stats.time_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((t_res, last_stats, nl_conv))
}

fn solve_joule_nonlinear_picard(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    coeffs: &HashMap<usize, TempCoeffEntry>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let nl_tol = expr::eval(&project.study.tolerance, params).unwrap_or(1e-6).clamp(1e-8, 1e-3);
    let (mut v_res, mut v_stats, _) = solve_single_steady(
        project, params, mesh, features, PhysicsKind::ElectricCurrents, None, None, cancel, &mut |_, _, _| {},
    )?;
    let q0 = compute_joule_heating_per_tet(project, params, mesh, features, &v_res.values, None)?;
    let (t0_res, mut last_stats, _) = solve_single_steady(
        project, params, mesh, features, PhysicsKind::HeatTransfer, Some(&q0), None, cancel, &mut |_, _, _| {},
    )?;
    let mut t_cur = t0_res.values;
    let mut total_iters = v_stats.iterations + last_stats.iterations;
    let mut nl_conv = Vec::new();
    let mut converged = false;

    for iter in 1..=25usize {
        let (vr, vs, _) = solve_single_steady(
            project,
            params,
            mesh,
            features,
            PhysicsKind::ElectricCurrents,
            None,
            Some((coeffs, &t_cur)),
            cancel,
            &mut |_, _, _| {},
        )?;
        let q = compute_joule_heating_per_tet(
            project, params, mesh, features, &vr.values, Some((coeffs, &t_cur)),
        )?;
        let (tr, ts, _) = solve_single_steady(
            project,
            params,
            mesh,
            features,
            PhysicsKind::HeatTransfer,
            Some(&q),
            Some((coeffs, &t_cur)),
            cancel,
            &mut |_, _, _| {},
        )?;
        v_res = vr;
        v_stats = vs;
        last_stats = ts;
        total_iters += v_stats.iterations + last_stats.iterations;

        let mut max_diff = 0.0f64;
        let mut max_mag = 1.0f64;
        for (cur, &nxt) in t_cur.iter_mut().zip(&tr.values) {
            max_diff = max_diff.max((nxt - *cur).abs());
            max_mag = max_mag.max(nxt.abs());
            *cur = 0.3 * *cur + 0.7 * nxt;
        }
        let rel = max_diff / max_mag;
        nl_conv.push(ConvergencePoint { iter, residual: max_diff, rel_residual: rel });
        progress(iter, max_diff, rel);
        if rel <= nl_tol {
            converged = true;
            break;
        }
    }
    let mut t_res = FieldResult::from_values(t_cur, PhysicsKind::JouleHeating)?;
    t_res.secondary_values = Some(Arc::new(v_res.values));
    last_stats.iterations = total_iters;
    last_stats.converged = last_stats.converged && v_stats.converged && converged;
    last_stats.final_rel_residual = nl_conv.last().map(|c| c.rel_residual).unwrap_or(0.0);
    last_stats.time_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((t_res, last_stats, nl_conv))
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
    if project.physics.kind == PhysicsKind::LaminarFlow {
        return fluid::solve_laminar_flow_steady(project, params, mesh, features, cancel, progress);
    }
    if project.physics.kind == PhysicsKind::ConjugateHeatTransfer {
        return fluid::solve_conjugate_heat_steady(project, params, mesh, features, cancel, progress);
    }
    if project.physics.kind == PhysicsKind::SolidMechanics {
        return solve_solid_steady(project, params, mesh, features, None, None, cancel, progress);
    }
    if matches!(
        project.physics.kind,
        PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress
    ) {
        return solve_thermo_mechanical_steady(project, params, mesh, features, cancel, progress);
    }
    let nl_coeffs = parse_temp_coeffs_for_kind(project, params, project.physics.kind)?;
    if project.physics.kind == PhysicsKind::JouleHeating {
        if has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::JouleHeating) {
            return solve_joule_nonlinear_picard(project, params, mesh, features, &nl_coeffs, cancel, progress);
        }
        let start = Instant::now();
        let (v_res, v_stats, _) = solve_single_steady(
            project,
            params,
            mesh,
            features,
            PhysicsKind::ElectricCurrents,
            None,
            None,
            cancel,
            &mut |_, _, _| {},
        )?;
        let q_joule = compute_joule_heating_per_tet(project, params, mesh, features, &v_res.values, None)?;
        let (mut t_res, mut t_stats, t_conv) = solve_single_steady(
            project,
            params,
            mesh,
            features,
            PhysicsKind::HeatTransfer,
            Some(&q_joule),
            None,
            cancel,
            progress,
        )?;
        t_res.secondary_values = Some(Arc::new(v_res.values));
        t_stats.iterations += v_stats.iterations;
        t_stats.converged = t_stats.converged && v_stats.converged;
        t_stats.time_ms = start.elapsed().as_secs_f64() * 1000.0;
        return Ok((t_res, t_stats, t_conv));
    }
    if project.physics.kind == PhysicsKind::HeatTransfer && has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::HeatTransfer) {
        return solve_heat_nonlinear_picard(project, params, mesh, features, None, &nl_coeffs, cancel, progress);
    }
    solve_single_steady(
        project,
        params,
        mesh,
        features,
        project.physics.kind,
        None,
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
    if !kind.uses_heat() && !kind.uses_fluid() {
        return Err("瞬态求解支持固体传热、焦耳热、热应力、电热力耦合、层流与共轭传热。".to_owned());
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
    if !project.physics.kind.uses_current() {
        return Ok((None, None, true, 0.0));
    }
    let (v_res, ec_stats, _) = solve_single_steady(
        project,
        params,
        mesh,
        features,
        PhysicsKind::ElectricCurrents,
        None,
        None,
        cancel,
        &mut |_, _, _| {},
    )?;
    let qj = compute_joule_heating_per_tet(project, params, mesh, features, &v_res.values, None)?;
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

#[allow(clippy::too_many_arguments)]
fn build_transient_step_solution(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    shared_features: &Arc<Vec<ResolvedFeature>>,
    temp: Vec<f64>,
    v_values: &Option<Arc<Vec<f64>>>,
    kind: PhysicsKind,
    stats: SolveStats,
    conv: Vec<ConvergencePoint>,
    t_now: f64,
    case_label: String,
    cancel: &AtomicBool,
) -> Result<Arc<CaseSolution>, String> {
    if kind.is_structural() {
        let (mut s_res, mut s_stats, s_conv) = solve_solid_steady(
            project,
            params,
            mesh,
            features,
            Some(&temp),
            v_values.clone(),
            cancel,
            &mut |_, _, _| {},
        )?;
        s_res.temperature = Some(Arc::new(temp));
        s_stats.iterations += stats.iterations;
        s_stats.converged = stats.converged && s_stats.converged;
        s_stats.time_ms += stats.time_ms;
        return Ok(Arc::new(CaseSolution {
            mesh: mesh.clone(),
            features: shared_features.clone(),
            result: s_res,
            stats: s_stats,
            convergence: s_conv,
            param_value: Some(t_now),
            physics: kind,
            case_label,
        }));
    }
    build_transient_case(mesh, shared_features, temp, v_values, kind, stats, conv, t_now, case_label)
}

struct TransientMatrixCache {
    k_scale: f64,
    m_scale: f64,
    mat: Csr,
    dir_rhs_shift: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn solve_transient_thermal_step(
    dof: usize,
    k_triplets: &[(u32, u32, f64)],
    k_csr: &Csr,
    mass_triplets: &[(u32, u32, f64)],
    mass_csr: &Csr,
    raw_rhs: &[f64],
    is_dirichlet: &[bool],
    dir_value: &[f64],
    stepper: crate::model::TimeStepperKind,
    dt: f64,
    prev_dt: Option<f64>,
    t_prev: &[f64],
    t_prev2: Option<&[f64]>,
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    cache: &mut Option<TransientMatrixCache>,
    progress_cb: &mut dyn FnMut(usize, f64, f64),
) -> Result<(Vec<f64>, Vec<ConvergencePoint>, bool, usize), String> {
    let inv_dt = 1.0 / dt;
    let mut m_prev = vec![0.0f64; dof];
    mass_csr.matvec(t_prev, &mut m_prev);

    let (k_scale, m_scale, rhs_vec) = match stepper {
        crate::model::TimeStepperKind::Bdf1 => {
            let mut rhs = raw_rhs.to_vec();
            for i in 0..dof {
                rhs[i] += m_prev[i] * inv_dt;
            }
            (1.0, inv_dt, rhs)
        }
        crate::model::TimeStepperKind::CrankNicolson => {
            if t_prev2.is_none() {
                // Rannacher startup: two half-steps of BDF1 damp initial discontinuity oscillations.
                let half_dt = 0.5 * dt;
                let (t_mid, _, ok1, _) = solve_transient_thermal_step(
                    dof, k_triplets, k_csr, mass_triplets, mass_csr, raw_rhs,
                    is_dirichlet, dir_value, crate::model::TimeStepperKind::Bdf1,
                    half_dt, None, t_prev, None, tol, max_iter, cancel, cache, &mut |_, _, _| {},
                )?;
                let (t_end, conv2, ok2, nnz) = solve_transient_thermal_step(
                    dof, k_triplets, k_csr, mass_triplets, mass_csr, raw_rhs,
                    is_dirichlet, dir_value, crate::model::TimeStepperKind::Bdf1,
                    half_dt, None, &t_mid, None, tol, max_iter, cancel, cache, progress_cb,
                )?;
                return Ok((t_end, conv2, ok1 && ok2, nnz));
            }
            let mut k_prev = vec![0.0f64; dof];
            k_csr.matvec(t_prev, &mut k_prev);
            let mut rhs = raw_rhs.to_vec();
            for i in 0..dof {
                rhs[i] += m_prev[i] * inv_dt - 0.5 * k_prev[i];
            }
            (0.5, inv_dt, rhs)
        }
        crate::model::TimeStepperKind::Bdf2 => {
            if let (Some(dt_old), Some(tp2)) = (prev_dt, t_prev2) {
                // Exact variable-step BDF2:
                //   r = dt / dt_old
                //   a0 = (1 + 2r)/(1 + r), a1 = -(1 + r), a2 = r^2 / (1 + r)
                //   ((a0 / dt) M + K) T^{n+1} = f - (a1 / dt) M T^n - (a2 / dt) M T^{n-1}
                let r = dt / dt_old;
                let a0 = (1.0 + 2.0 * r) / (1.0 + r);
                let a1 = -(1.0 + r);
                let a2 = (r * r) / (1.0 + r);
                let mut m_prev2 = vec![0.0f64; dof];
                mass_csr.matvec(tp2, &mut m_prev2);
                let mut rhs = raw_rhs.to_vec();
                for i in 0..dof {
                    rhs[i] += (-a1 * m_prev[i] - a2 * m_prev2[i]) * inv_dt;
                }
                (1.0, a0 * inv_dt, rhs)
            } else {
                // First step startup using BDF1.
                let mut rhs = raw_rhs.to_vec();
                for i in 0..dof {
                    rhs[i] += m_prev[i] * inv_dt;
                }
                (1.0, inv_dt, rhs)
            }
        }
    };

    let cache_hit = cache.as_ref().is_some_and(|c| {
        (c.k_scale - k_scale).abs() <= 1e-14 * k_scale.abs().max(1.0)
            && (c.m_scale - m_scale).abs() <= 1e-14 * m_scale.abs().max(1.0)
    });
    if !cache_hit {
        let mut a_trip = Vec::with_capacity(k_triplets.len() + mass_triplets.len());
        for &(r, c, v) in k_triplets {
            a_trip.push((r, c, v * k_scale));
        }
        for &(r, c, v) in mass_triplets {
            a_trip.push((r, c, v * m_scale));
        }
        let mut a_mat = Csr::from_triplets(dof, a_trip)?;
        let mut dir_rhs_shift = vec![0.0f64; dof];
        a_mat.apply_dirichlet(is_dirichlet, dir_value, &mut dir_rhs_shift);
        *cache = Some(TransientMatrixCache {
            k_scale,
            m_scale,
            mat: a_mat,
            dir_rhs_shift,
        });
    }
    let cached = cache.as_ref().unwrap();
    let nnz = cached.mat.values.len();
    let mut step_rhs = rhs_vec;
    for i in 0..dof {
        if is_dirichlet[i] {
            step_rhs[i] = dir_value[i];
        } else {
            step_rhs[i] += cached.dir_rhs_shift[i];
        }
    }

    let (t_next, conv, ok) = solve_cg(
        &cached.mat,
        &step_rhs,
        is_dirichlet,
        dir_value,
        tol,
        max_iter,
        cancel,
        progress_cb,
    )?;
    Ok((t_next, conv, ok, nnz))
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
    if cfg.kind.uses_fluid() {
        if project.study.time_stepper != crate::model::TimeStepperKind::Bdf1
            || project.study.adaptive_time_step
        {
            return Err(
                "流体瞬态求解目前仅支持固定步长 BDF1（一阶隐式欧拉）；请切换时间积分格式为 BDF1 并关闭自适应步长"
                    .to_owned(),
            );
        }
        return fluid::solve_fluid_transient_cases(
            project,
            params,
            mesh,
            features,
            cfg.dt,
            cfg.steps,
            cfg.t0,
            cancel,
            on_step,
            progress,
        );
    }
    if cfg.kind.is_structural() && plasticity::has_plasticity(project, features, params)? {
        return Err(
            "瞬态热应力/电热力暂不支持 J2 弹塑性历史累积（请将屈服强度 σ_y 留空或设为 0，或改用稳态/参数化扫描进行弹塑性分析）"
                .to_owned(),
        );
    }
    let stepper = project.study.time_stepper;
    let adaptive = project.study.adaptive_time_step;
    let time_tol = if adaptive {
        let v = expr::eval(&project.study.time_tol, params)
            .map_err(|e| format!("时间步误差容差 '{}': {e}", project.study.time_tol))?;
        if !(v > 0.0 && v <= 0.5) {
            return Err(format!("时间步误差容差必须在 (0, 0.5] 范围内（当前 {v}）"));
        }
        v
    } else {
        1e-3
    };

    let nl_coeffs = parse_temp_coeffs_for_kind(project, params, cfg.kind)?;
    let is_nl_transient = has_nonlinear_coeffs(&nl_coeffs, cfg.kind);
    let (mut v_values, q_joule, ec_converged, ec_rel_res) =
        solve_transient_electric_presolve(project, params, mesh, features, cancel)?;

    let sys = assemble_scalar_system(
        project,
        params,
        mesh,
        features,
        PhysicsKind::HeatTransfer,
        q_joule.as_deref(),
        None,
        cancel,
    )?;
    let mass_triplets = assemble_thermal_mass_triplets(project, params, mesh, features)?;
    let mass_csr = Csr::from_triplets(cfg.dof, mass_triplets.clone())?;
    let mut k_triplets = sys.triplets;
    let mut k_csr = Csr::from_triplets(cfg.dof, k_triplets.clone())?;
    let mut raw_rhs = sys.rhs;
    let dirichlet_nodes = sys.is_dirichlet.iter().filter(|b| **b).count();

    let shared_features = Arc::new(features.to_vec());
    let total_cases = cfg.steps + 1;
    let mut out = Vec::with_capacity(total_cases);

    let mut t_prev = vec![cfg.t0; cfg.dof];
    let mut t_prev2: Option<Vec<f64>> = None;
    let mut prev_dt: Option<f64> = None;

    let stats0 = SolveStats {
        iterations: 0,
        final_rel_residual: if ec_converged { 0.0 } else { ec_rel_res },
        initial_residual: 0.0,
        time_ms: 0.0,
        dof: cfg.dof,
        nnz: k_csr.values.len(),
        dirichlet_nodes,
        converged: ec_converged,
        max_iterations: cfg.max_iter,
        external: false,
    };
    let case0 = build_transient_step_solution(
        project,
        params,
        mesh,
        features,
        &shared_features,
        t_prev.clone(),
        &v_values,
        cfg.kind,
        stats0,
        Vec::new(),
        0.0,
        "t = 0 s".to_owned(),
        cancel,
    )?;
    on_step(0, total_cases, case0.clone());
    out.push(case0);

    let t_end = cfg.steps as f64 * cfg.dt;
    let dt_min = (cfg.dt * 1e-3).min(cfg.dt * 0.5);
    let dt_max = cfg.dt * 4.0;
    let max_adaptive_steps = (cfg.steps.saturating_mul(4)).min(2000).max(cfg.steps);

    let mut t_cur = 0.0f64;
    let mut dt_cur = cfg.dt;
    let mut step_idx = 0usize;
    let mut mat_cache: Option<TransientMatrixCache> = None;

    while if adaptive {
        t_cur < t_end - 1e-12 * t_end.max(1.0) && step_idx < max_adaptive_steps
    } else {
        step_idx < cfg.steps
    } {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let step_start = Instant::now();
        let dt_try = if adaptive {
            dt_cur.min(t_end - t_cur).max(dt_min.min(t_end - t_cur))
        } else {
            cfg.dt
        };
        let t_next_time = if adaptive {
            (t_cur + dt_try).min(t_end)
        } else {
            (step_idx + 1) as f64 * cfg.dt
        };

        if is_nl_transient {
            let step_q = if matches!(cfg.kind, PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress) {
                let (vr, _, _) = solve_single_steady(
                    project,
                    params,
                    mesh,
                    features,
                    PhysicsKind::ElectricCurrents,
                    None,
                    Some((&nl_coeffs, &t_prev)),
                    cancel,
                    &mut |_, _, _| {},
                )?;
                let q = compute_joule_heating_per_tet(
                    project,
                    params,
                    mesh,
                    features,
                    &vr.values,
                    Some((&nl_coeffs, &t_prev)),
                )?;
                v_values = Some(Arc::new(vr.values));
                Some(q)
            } else {
                None
            };
            let nl_sys = assemble_scalar_system(
                project,
                params,
                mesh,
                features,
                PhysicsKind::HeatTransfer,
                step_q.as_deref(),
                Some((&nl_coeffs, &t_prev)),
                cancel,
            )?;
            k_triplets = nl_sys.triplets;
            k_csr = Csr::from_triplets(cfg.dof, k_triplets.clone())?;
            raw_rhs = nl_sys.rhs;
            mat_cache = None;
        }

        let mut step_cb = |iter: usize, residual: f64, rel: f64| {
            progress(step_idx + 1, total_cases, iter, residual, rel, t_next_time);
        };
        let (t_next, conv, mut step_converged, nnz) = solve_transient_thermal_step(
            cfg.dof,
            &k_triplets,
            &k_csr,
            &mass_triplets,
            &mass_csr,
            &raw_rhs,
            &sys.is_dirichlet,
            &sys.dir_value,
            stepper,
            dt_try,
            prev_dt,
            &t_prev,
            t_prev2.as_deref(),
            cfg.tol,
            cfg.max_iter,
            cancel,
            &mut mat_cache,
            &mut step_cb,
        )?;

        let mut time_tol_met = true;
        if adaptive {
            // Embedded error estimate: use two half-steps of BDF1 for BDF1 and for BDF2's first
            // startup step (where BDF2 itself reduces to BDF1); otherwise compare against BDF1.
            let use_half_steps = matches!(stepper, crate::model::TimeStepperKind::Bdf1)
                || (matches!(stepper, crate::model::TimeStepperKind::Bdf2) && prev_dt.is_none());
            let (err_ref, ref_ok) = if use_half_steps {
                let half = 0.5 * dt_try;
                let (t_mid, _, ok1, _) = solve_transient_thermal_step(
                    cfg.dof, &k_triplets, &k_csr, &mass_triplets, &mass_csr, &raw_rhs,
                    &sys.is_dirichlet, &sys.dir_value, crate::model::TimeStepperKind::Bdf1,
                    half, None, &t_prev, None, cfg.tol, cfg.max_iter, cancel, &mut mat_cache, &mut |_, _, _| {},
                )?;
                let (t_fine, _, ok2, _) = solve_transient_thermal_step(
                    cfg.dof, &k_triplets, &k_csr, &mass_triplets, &mass_csr, &raw_rhs,
                    &sys.is_dirichlet, &sys.dir_value, crate::model::TimeStepperKind::Bdf1,
                    half, None, &t_mid, None, cfg.tol, cfg.max_iter, cancel, &mut mat_cache, &mut |_, _, _| {},
                )?;
                (t_fine, ok1 && ok2)
            } else {
                let (t_low, _, ok_low, _) = solve_transient_thermal_step(
                    cfg.dof, &k_triplets, &k_csr, &mass_triplets, &mass_csr, &raw_rhs,
                    &sys.is_dirichlet, &sys.dir_value, crate::model::TimeStepperKind::Bdf1,
                    dt_try, None, &t_prev, None, cfg.tol, cfg.max_iter, cancel, &mut mat_cache, &mut |_, _, _| {},
                )?;
                (t_low, ok_low)
            };
            step_converged = step_converged && ref_ok;
            let diff_sq: f64 = t_next.iter().zip(err_ref.iter()).map(|(a, b)| (a - b).powi(2)).sum();
            let norm_sq: f64 = t_next.iter().map(|a| a * a).sum();
            let rel_err = diff_sq.sqrt() / norm_sq.sqrt().max(1.0);
            if rel_err > time_tol {
                if dt_try > dt_min * 1.05 {
                    let factor = (0.85 * (time_tol / rel_err).sqrt()).clamp(0.25, 0.5);
                    dt_cur = (dt_try * factor).max(dt_min);
                    continue;
                }
                time_tol_met = false;
            }
            let grow = if rel_err <= 1e-14 {
                2.0
            } else {
                (0.9 * (time_tol / rel_err).sqrt()).clamp(0.5, 2.0)
            };
            dt_cur = (dt_try * grow).clamp(dt_min, dt_max);
        }

        step_idx += 1;
        t_cur = t_next_time;
        let stats = SolveStats {
            iterations: conv.last().map(|c| c.iter).unwrap_or(0),
            final_rel_residual: conv.last().map(|c| c.rel_residual).unwrap_or(0.0),
            initial_residual: conv.first().map(|c| c.residual).unwrap_or(0.0),
            time_ms: step_start.elapsed().as_secs_f64() * 1000.0,
            dof: cfg.dof,
            nnz,
            dirichlet_nodes,
            converged: ec_converged && step_converged && time_tol_met,
            max_iterations: cfg.max_iter,
            external: false,
        };
        let case = build_transient_step_solution(
            project,
            params,
            mesh,
            features,
            &shared_features,
            t_next.clone(),
            &v_values,
            cfg.kind,
            stats,
            conv,
            t_cur,
            format!("t = {} s", fmt_num(t_cur)),
            cancel,
        )?;
        on_step(step_idx, total_cases.max(step_idx + 1), case.clone());
        out.push(case);
        t_prev2 = Some(t_prev);
        prev_dt = Some(dt_try);
        t_prev = t_next;
    }

    if adaptive && t_cur < t_end - 1e-9 * t_end.max(1.0) {
        return Err(format!(
            "自适应时间步在达到最大步数上限 ({max_adaptive_steps}) 前仅推进至 t = {} s（目标 {} s），请增大时间步长 Δt 或放宽容差",
            fmt_num(t_cur),
            fmt_num(t_end)
        ));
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
#[allow(clippy::too_many_arguments)]
fn assemble_identity_pairs(
    mesh: &MeshData,
    pairs: &[crate::model::IdentityPair],
    explicit_bcs: &std::collections::HashSet<u32>,
    dom_k: &[f64],
    dof_stride: u32,
    is_thermal: bool,
    params: &HashMap<String, f64>,
    triplets: &mut Vec<(u32, u32, f64)>,
    coupled_edges: &mut Vec<(u32, u32)>,
) -> Result<(), String> {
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
        let mut gamma = 2.0e3 * k_pair / h_avg;
        let mut normal_only_kn: Option<f64> = None;
        if dof_stride == 1 && is_thermal && !pair.thermal_conductance.trim().is_empty() {
            let hc = expr::eval(&pair.thermal_conductance, params)
                .map_err(|e| format!("一致对 '{}' 的热接触导率 hc '{}': {e}", pair.name, pair.thermal_conductance))?;
            if !(hc.is_finite() && hc > 0.0) {
                return Err(format!("一致对 '{}' 的热接触导率 hc 必须为正数（当前 {hc}）", pair.name));
            }
            gamma = hc;
        } else if dof_stride == 3 && !pair.contact_stiffness.trim().is_empty() {
            let kn = expr::eval(&pair.contact_stiffness, params)
                .map_err(|e| format!("一致对 '{}' 的法向接触刚度 kn '{}': {e}", pair.name, pair.contact_stiffness))?;
            if !(kn.is_finite() && kn > 0.0) {
                return Err(format!("一致对 '{}' 的法向接触刚度 kn 必须为正数（当前 {kn}）", pair.name));
            }
            normal_only_kn = Some(kn);
        }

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
                    let eff_gamma = normal_only_kn.unwrap_or(gamma);
                    let scale = (sub_area / 3.0) * eff_gamma;
                    let n_vec = [st.outward.x, st.outward.y, st.outward.z];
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
                                if normal_only_kn.is_some() {
                                    for d1 in 0..3u32 {
                                        for d2 in 0..3u32 {
                                            let nn = n_vec[d1 as usize] * n_vec[d2 as usize];
                                            if nn.abs() > 1e-18 {
                                                triplets.push((
                                                    idx6[a] * 3 + d1,
                                                    idx6[b] * 3 + d2,
                                                    scale * ca * cb * nn,
                                                ));
                                            }
                                        }
                                    }
                                } else {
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
                }
                false
            });
        }
    }
    Ok(())
}

fn prepare_mesh_for_study(
    project: &Project,
    params: &HashMap<String, f64>,
    label: &str,
    override_mesh: Option<&Arc<MeshData>>,
    tx: &Sender<SolverMsg>,
) -> Option<(Vec<ResolvedFeature>, Arc<MeshData>)> {
    let has_import = !project.mesh.imported_mesh_path.trim().is_empty();
    let mut features = if has_import && project.geometry.is_empty() {
        Vec::new()
    } else {
        match resolve_features(project, params) {
            Ok(f) => f,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: format!("几何解析失败: {e}") });
                return None;
            }
        }
    };
    let (mesh, reused_amr) = if let Some(m) = override_mesh {
        (Arc::clone(m), true)
    } else {
        match generate_mesh(project, params) {
            Ok(m) => (m, false),
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: format!("网格生成失败: {e}") });
                return None;
            }
        }
    };
    if has_import && features.len() < mesh.domains.len() {
        for dom in &mesh.domains[features.len()..] {
            let ext = dom.bbox.extents().max(glam::DVec3::splat(1e-6));
            let center = (dom.bbox.min + dom.bbox.max) * 0.5;
            features.push(ResolvedFeature {
                index: dom.index,
                name: dom.name.clone(),
                center,
                shape: crate::geometry::Shape::Box { half: ext * 0.5 },
                material: dom.material,
                color: [0.55, 0.65, 0.78],
                bbox: dom.bbox,
            });
        }
    }
    if reused_amr {
        let _ = tx.send(SolverMsg::Log(format!(
            "{label}（复用 AMR 加密网格）：{} 节点，{} 四面体单元，{} 边界面",
            mesh.nodes.len(),
            mesh.tets.len(),
            mesh.boundary_faces.len(),
        )));
    } else {
        let _ = tx.send(SolverMsg::Log(format!(
            "{label}：{} 节点，{} 四面体单元，{} 边界面（{:.1} ms）",
            mesh.nodes.len(),
            mesh.tets.len(),
            mesh.boundary_faces.len(),
            mesh.generation_ms
        )));
    }
    Some((features, mesh))
}

/// Run a stationary or single-parameter-sweep study on a background thread.
pub fn run_study(project: Project, tx: Sender<SolverMsg>, cancel: Arc<AtomicBool>) {
    run_study_with_mesh(project, None, tx, cancel);
}

/// Run a study on a background thread, optionally reusing an existing (e.g. AMR-refined) mesh.
pub fn run_study_with_mesh(
    project: Project,
    initial_mesh: Option<Arc<MeshData>>,
    tx: Sender<SolverMsg>,
    cancel: Arc<AtomicBool>,
) {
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
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &params, "瞬态求解网格", initial_mesh.as_ref(), &tx) else {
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
    if project.study.kind == crate::model::StudyKind::Eigenfrequency {
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &params, "特征频率网格", initial_mesh.as_ref(), &tx) else {
            return;
        };
        match solve_eigenfrequency_cases(&project, &params, &mesh, &features, &cancel, |idx, _total, sol| {
            let f_hz = sol.result.eigenfrequency_hz.unwrap_or(0.0);
            let _ = tx.send(SolverMsg::Log(format!(
                "模态 {}：f = {:.3} Hz（相对残差 {:.2e}，{}）",
                idx + 1,
                f_hz,
                sol.stats.final_rel_residual,
                if sol.stats.converged { "已收敛" } else { "未完全收敛" }
            )));
            let _ = tx.send(SolverMsg::CaseDone { index: idx, solution: sol });
        }) {
            Ok(modes) => {
                let _ = tx.send(SolverMsg::Finished { cases: modes.len() });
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
    if project.study.kind == crate::model::StudyKind::FrequencyDomain {
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &params, "频域扫频网格", initial_mesh.as_ref(), &tx) else {
            return;
        };
        match freq::solve_frequency_domain_cases(&project, &params, &mesh, &features, &cancel, |idx, total, sol| {
            let f_hz = sol.result.frequency_hz.unwrap_or(0.0);
            let _ = tx.send(SolverMsg::Log(format!(
                "频点 {}/{}：f = {:.3} Hz，最大幅值 {:.3e} m（{}，{} 次迭代）",
                idx + 1,
                total,
                f_hz,
                sol.result.max,
                if sol.stats.converged { "已收敛" } else { "未完全收敛" },
                sol.stats.iterations
            )));
            let _ = tx.send(SolverMsg::CaseDone { index: idx, solution: sol });
        }) {
            Ok(solved) => {
                let _ = tx.send(SolverMsg::Finished { cases: solved.len() });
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
    if project.study.kind == crate::model::StudyKind::LinearBuckling {
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &params, "线性屈曲网格", initial_mesh.as_ref(), &tx) else {
            return;
        };
        match buckling::solve_linear_buckling_cases(&project, &params, &mesh, &features, &cancel, |idx, total, sol| {
            let lam = sol.result.buckling_factor.unwrap_or(0.0);
            let _ = tx.send(SolverMsg::Log(format!(
                "屈曲模态 {}/{}：λ = {:.4}（相对残差 {:.2e}，{}）",
                idx + 1,
                total,
                lam,
                sol.stats.final_rel_residual,
                if sol.stats.converged { "已收敛" } else { "未完全收敛" }
            )));
            let _ = tx.send(SolverMsg::CaseDone { index: idx, solution: sol });
        }) {
            Ok(modes) => {
                let _ = tx.send(SolverMsg::Finished { cases: modes.len() });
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
        crate::model::StudyKind::Transient
        | crate::model::StudyKind::Eigenfrequency
        | crate::model::StudyKind::FrequencyDomain
        | crate::model::StudyKind::LinearBuckling => unreachable!(),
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
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &case_params, "网格", if project.study.kind == crate::model::StudyKind::Stationary { initial_mesh.as_ref() } else { None }, &tx) else {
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
        let mut cur_mesh = mesh;
        let mut solved = solve_case(&project, &case_params, &cur_mesh, &features, &cancel, &mut progress_cb);
        if project.mesh.amr_enabled {
            let max_passes = project.mesh.amr_max_passes.clamp(1, 3);
            for pass in 1..=max_passes {
                let Ok((ref cur_res, _, _)) = solved else { break };
                let indicators = crate::amr::compute_element_error_indicators(&cur_mesh, cur_res);
                match crate::amr::refine_mesh_adaptive(
                    &cur_mesh,
                    &indicators,
                    project.mesh.amr_refine_fraction,
                    100_000,
                ) {
                    Ok((refined_mesh, amr_stats)) => {
                        let _ = tx.send(SolverMsg::Log(format!(
                            "AMR 第 {}/{} 轮：单元 {} → {}，节点 {} → {}，最大误差指示子 {:.3e}",
                            pass,
                            max_passes,
                            amr_stats.tets_before,
                            amr_stats.tets_after,
                            amr_stats.nodes_before,
                            amr_stats.nodes_after,
                            amr_stats.max_indicator
                        )));
                        cur_mesh = refined_mesh;
                        solved = solve_case(&project, &case_params, &cur_mesh, &features, &cancel, &mut progress_cb);
                    }
                    Err(msg) => {
                        let _ = tx.send(SolverMsg::Log(format!("AMR 第 {pass} 轮停止：{msg}")));
                        break;
                    }
                }
            }
        }
        match solved {
            Ok((result, stats, convergence)) => {
                let _ = tx.send(SolverMsg::Log(format!(
                    "求解完成：{} 次迭代，相对残差 {:.3e}，{}，自由度 {}，非零元 {}，耗时 {:.1} ms",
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
                    mesh: cur_mesh,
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

fn tet_shape_grads(pts: [DVec3; 4]) -> Option<(f64, [DVec3; 4])> {
    let e1 = pts[1] - pts[0];
    let e2 = pts[2] - pts[0];
    let e3 = pts[3] - pts[0];
    let det = glam::DMat3::from_cols(e1, e2, e3).determinant();
    let vol = det.abs() / 6.0;
    if !(vol > 1e-24 && vol.is_finite()) {
        return None;
    }
    let inv_t = glam::DMat3::from_cols(e1, e2, e3).inverse().transpose();
    let g1 = inv_t.x_axis;
    let g2 = inv_t.y_axis;
    let g3 = inv_t.z_axis;
    let g0 = -(g1 + g2 + g3);
    Some((vol, [g0, g1, g2, g3]))
}

fn dominant_axis_index(n: DVec3) -> usize {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if ax >= ay && ax >= az {
        0
    } else if ay >= az {
        1
    } else {
        2
    }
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

pub(crate) fn parse_solid_cte(project: &Project) -> Result<Vec<Expr>, String> {
    let mut out = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let a = expr::parse(&mat.thermal_expansion)
            .map_err(|e| format!("材料 '{}' 热膨胀系数 α '{}': {e}", mat.name, mat.thermal_expansion))?;
        out.push(a);
    }
    if out.is_empty() {
        return Err("至少需要定义一个材料以求解热应力".to_owned());
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_tet_thermal_strain(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    alpha_exprs: &[Expr],
    params: &HashMap<String, f64>,
    ti: usize,
    tet: [u32; 4],
    centroid: DVec3,
    temp: &[f64],
    t_ref: f64,
) -> Result<f64, String> {
    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
    let mat_idx = features
        .get(dom)
        .map(|f| f.material)
        .unwrap_or(0)
        .min(alpha_exprs.len() - 1);
    let alpha = eval_spatial(&alpha_exprs[mat_idx], params, centroid)
        .map_err(|e| format!("热膨胀系数 α 求值失败: {e}"))?;
    if !alpha.is_finite() {
        return Err(format!("热膨胀系数 α 必须为有限数值（当前 {alpha}）"));
    }
    let t_e = 0.25 * (temp[tet[0] as usize] + temp[tet[1] as usize] + temp[tet[2] as usize] + temp[tet[3] as usize]);
    Ok(alpha * (t_e - t_ref))
}

#[allow(clippy::too_many_arguments)]
fn assemble_solid_volume(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    dom_loads: &[[Expr; 3]],
    thermal: Option<(&[f64], f64, &[Expr])>,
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

        if let Some((temp, t_ref, alpha_exprs)) = thermal {
            let eps_th = eval_tet_thermal_strain(mesh, features, alpha_exprs, params, ti, *tet, centroid, temp, t_ref)?;
            let sigma_th_iso = (d_mat[0][0] + d_mat[0][1] + d_mat[0][2]) * eps_th;
            if sigma_th_iso != 0.0 {
                for (a, &ni) in tet.iter().enumerate() {
                    let g = grads[a];
                    let base = ni as usize * 3;
                    rhs[base] += vol * sigma_th_iso * g.x;
                    rhs[base + 1] += vol * sigma_th_iso * g.y;
                    rhs[base + 2] += vol * sigma_th_iso * g.z;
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
    let inv_blocks = extract_block3_inv(a, a.n / 3);
    solve_cg_with_precond(
        a,
        rhs,
        is_dir,
        dir_value,
        tol,
        max_iter,
        cancel,
        progress,
        |r, z| apply_block3_precond(&inv_blocks, r, z),
        true,
    )
}

fn compute_solid_von_mises(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    mat_exprs: &[(Expr, Expr)],
    thermal: Option<(&[f64], f64, &[Expr])>,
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
        let eps_th = if let Some((temp, t_ref, alpha_exprs)) = thermal {
            eval_tet_thermal_strain(mesh, features, alpha_exprs, params, ti, tet, centroid, temp, t_ref)?
        } else {
            0.0
        };
        let Some((vol, stress)) = tet_stress_voigt(mesh, disp, tet, &d_mat, eps_th) else {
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
    eps_th_iso: f64,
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
    strain[0] -= eps_th_iso;
    strain[1] -= eps_th_iso;
    strain[2] -= eps_th_iso;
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

#[allow(clippy::too_many_arguments)]
fn assemble_solid_system(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    thermal: Option<(&[f64], f64, &[Expr])>,
    cancel: &AtomicBool,
) -> Result<SolidAssembly, String> {
    let n = mesh.nodes.len();
    let dom_loads = eval_solid_body_loads(project, features)?;
    let (mut triplets, mut rhs, dom_e) =
        assemble_solid_volume(mesh, features, mat_exprs, &dom_loads, thermal, params, cancel)?;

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
            false,
            params,
            &mut triplets,
            &mut coupled_edges,
        )?;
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

#[allow(clippy::too_many_arguments)]
fn solve_solid_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    temperature: Option<&[f64]>,
    potential: Option<Arc<Vec<f64>>>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    if plasticity::has_plasticity(project, features, params)? {
        if p2::uses_p2(project) {
            return Err("J2 弹塑性非线性求解当前仅支持一阶 P1 单元，请在网格设置中切换为一阶线性单元".to_owned());
        }
        return plasticity::solve_solid_elastoplastic(
            project,
            params,
            mesh,
            features,
            temperature,
            potential,
            cancel,
            progress,
        );
    }
    if p2::uses_p2(project) {
        return p2::solve_solid_p2_steady(
            project,
            params,
            mesh,
            features,
            temperature,
            potential,
            cancel,
            progress,
        );
    }
    let start = Instant::now();
    let n = mesh.nodes.len();
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let max_iter = project.study.max_iterations.clamp(10, 50_000);
    let mat_exprs = parse_solid_materials(project)?;

    let thermal_owned = if let Some(temp) = temperature {
        if temp.len() != n {
            return Err("耦合温度场节点数与网格不匹配".to_owned());
        }
        let t_ref = expr::eval(&project.physics.solid.ref_temperature, params)
            .map_err(|e| format!("参考温度 T_ref '{}': {e}", project.physics.solid.ref_temperature))?;
        if !t_ref.is_finite() {
            return Err(format!("参考温度 T_ref 必须为有限数值（当前 {t_ref}）"));
        }
        let alpha_exprs = parse_solid_cte(project)?;
        Some((temp, t_ref, alpha_exprs))
    } else {
        None
    };
    let thermal_ref = thermal_owned
        .as_ref()
        .map(|(t, tr, a)| (*t, *tr, a.as_slice()));

    let mut sys = assemble_solid_system(project, params, mesh, features, &mat_exprs, thermal_ref, cancel)?;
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
    let vm = compute_solid_von_mises(mesh, &disp, &mat_exprs, thermal_ref, features, params)?;
    let mut result = FieldResult::from_values(mag, project.physics.kind)?;
    result.displacement = Some(Arc::new(disp));
    result.von_mises = Some(Arc::new(vm));
    result.secondary_values = potential;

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

fn solve_thermo_mechanical_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let mut extra_iters = 0usize;
    let mut pre_converged = true;

    let nl_coeffs = parse_temp_coeffs_for_kind(project, params, project.physics.kind)?;
    let (v_arc, t_res, t_stats) = if project.physics.kind == PhysicsKind::ElectroThermalStress
        && has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::ElectroThermalStress)
    {
        let (tr, ts, _) = solve_joule_nonlinear_picard(
            project, params, mesh, features, &nl_coeffs, cancel, &mut |_, _, _| {},
        )?;
        let v_a = tr.secondary_values.clone();
        (v_a, tr, ts)
    } else {
        let (v_arc, q_joule) = if project.physics.kind == PhysicsKind::ElectroThermalStress {
            let (v_res, v_stats, _) = solve_single_steady(
                project,
                params,
                mesh,
                features,
                PhysicsKind::ElectricCurrents,
                None,
                None,
                cancel,
                &mut |_, _, _| {},
            )?;
            extra_iters += v_stats.iterations;
            pre_converged &= v_stats.converged;
            let q = compute_joule_heating_per_tet(project, params, mesh, features, &v_res.values, None)?;
            (Some(Arc::new(v_res.values)), Some(q))
        } else {
            (None, None)
        };
        let (tr, ts, _) = if has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::HeatTransfer) {
            solve_heat_nonlinear_picard(
                project, params, mesh, features, q_joule.as_deref(), &nl_coeffs, cancel, &mut |_, _, _| {},
            )?
        } else {
            solve_single_steady(
                project,
                params,
                mesh,
                features,
                PhysicsKind::HeatTransfer,
                q_joule.as_deref(),
                None,
                cancel,
                &mut |_, _, _| {},
            )?
        };
        (v_arc, tr, ts)
    };
    extra_iters += t_stats.iterations;
    pre_converged &= t_stats.converged;

    let (mut u_res, mut u_stats, u_conv) = solve_solid_steady(
        project,
        params,
        mesh,
        features,
        Some(&t_res.values),
        v_arc,
        cancel,
        progress,
    )?;
    u_res.temperature = Some(Arc::new(t_res.values));
    u_stats.iterations += extra_iters;
    u_stats.converged = u_stats.converged && pre_converged;
    u_stats.time_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((u_res, u_stats, u_conv))
}

// ---------------------------------------------------------------------------
// Structural Eigenfrequency / Modal Analysis (Shift-and-Invert Subspace Iteration)
// ---------------------------------------------------------------------------

fn assemble_solid_mass_triplets(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
) -> Result<Vec<(u32, u32, f64)>, String> {
    let mut rho_exprs = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let r = expr::parse(&mat.rho)
            .map_err(|e| format!("材料 '{}' 密度 ρ '{}': {e}", mat.name, mat.rho))?;
        rho_exprs.push(r);
    }
    if rho_exprs.is_empty() {
        return Err("至少需要定义一个材料以求解特征频率".to_owned());
    }
    let mut triplets = Vec::with_capacity(mesh.tets.len() * 48);
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let p0 = mesh.node_vec(tet[0]);
        let p1 = mesh.node_vec(tet[1]);
        let p2 = mesh.node_vec(tet[2]);
        let p3 = mesh.node_vec(tet[3]);
        let vol = glam::DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0).determinant().abs() / 6.0;
        if vol < 1e-24 || !vol.is_finite() {
            continue;
        }
        let centroid = (p0 + p1 + p2 + p3) * 0.25;
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        let mat_idx = features
            .get(dom)
            .map(|f| f.material)
            .unwrap_or(0)
            .min(rho_exprs.len() - 1);
        let rho = eval_spatial(&rho_exprs[mat_idx], params, centroid)
            .map_err(|e| format!("密度 ρ 求值失败: {e}"))?;
        if !(rho > 0.0 && rho.is_finite()) {
            return Err(format!("特征频率分析要求密度 ρ > 0（当前 {rho}）"));
        }
        let factor = rho * vol / 20.0;
        for a in 0..4 {
            for b in 0..4 {
                let m_ab = if a == b { 2.0 * factor } else { factor };
                for c in 0..3u32 {
                    triplets.push((tet[a] * 3 + c, tet[b] * 3 + c, m_ab));
                }
            }
        }
    }
    Ok(triplets)
}

/// Symmetric indefinite MINRES solver on free DOFs (for shifted `(K - σM) y = b`).
fn solve_minres_free(
    a: &Csr,
    rhs: &[f64],
    is_dir: &[bool],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
) -> Result<Vec<f64>, String> {
    let n = a.n;
    let mut x = vec![0.0f64; n];
    let mut v_prev = vec![0.0f64; n];
    let mut v_curr = vec![0.0f64; n];
    let mut w_prev = vec![0.0f64; n];
    let mut w_curr = vec![0.0f64; n];
    let mut av = vec![0.0f64; n];

    let mut b_norm2 = 0.0;
    for i in 0..n {
        if !is_dir[i] {
            v_curr[i] = rhs[i];
            b_norm2 += rhs[i] * rhs[i];
        }
    }
    let beta1 = b_norm2.sqrt();
    if beta1 < 1e-30 {
        return Ok(x);
    }
    for v in &mut v_curr {
        *v /= beta1;
    }

    let mut beta_prev = 0.0;
    let mut cs_prev = 1.0;
    let mut sn_prev = 0.0;
    let mut cs_curr = 1.0;
    let mut sn_curr = 0.0;
    let mut phi_bar = beta1;

    for iter in 0..max_iter {
        if iter % 64 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        a.matvec(&v_curr, &mut av);
        let mut alpha = 0.0;
        for i in 0..n {
            if is_dir[i] {
                av[i] = 0.0;
            } else {
                alpha += v_curr[i] * av[i];
            }
        }
        let mut beta_next2 = 0.0;
        for i in 0..n {
            if !is_dir[i] {
                av[i] -= alpha * v_curr[i] + beta_prev * v_prev[i];
                beta_next2 += av[i] * av[i];
            }
        }
        let beta_next = beta_next2.sqrt();

        let eps = sn_prev * beta_prev;
        let delta1 = cs_prev * beta_prev;
        let delta2 = cs_curr * delta1 + sn_curr * alpha;
        let gamma1 = -sn_curr * delta1 + cs_curr * alpha;

        let gamma2 = gamma1.hypot(beta_next);
        if gamma2 < 1e-30 {
            break;
        }
        let cs_new = gamma1 / gamma2;
        let sn_new = beta_next / gamma2;

        let tau = cs_new * phi_bar;
        phi_bar = -sn_new * phi_bar;

        let mut w_next = vec![0.0f64; n];
        let inv_g2 = 1.0 / gamma2;
        for i in 0..n {
            if !is_dir[i] {
                let wn = (v_curr[i] - delta2 * w_curr[i] - eps * w_prev[i]) * inv_g2;
                w_next[i] = wn;
                x[i] += tau * wn;
            }
        }

        if phi_bar.abs() <= tol * beta1 || beta_next < 1e-30 {
            break;
        }

        v_prev.copy_from_slice(&v_curr);
        let inv_bn = 1.0 / beta_next;
        for i in 0..n {
            v_curr[i] = if is_dir[i] { 0.0 } else { av[i] * inv_bn };
        }
        w_prev = w_curr;
        w_curr = w_next;
        beta_prev = beta_next;
        cs_prev = cs_curr;
        sn_prev = sn_curr;
        cs_curr = cs_new;
        sn_curr = sn_new;
    }
    Ok(x)
}

fn dot_free(a: &[f64], b: &[f64], is_dir: &[bool]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        if !is_dir[i] {
            s += a[i] * b[i];
        }
    }
    s
}

fn m_orthonormalize(basis: &mut [Vec<f64>], m: &Csr, is_dir: &[bool]) -> Result<(), String> {
    let n = m.n;
    let mut mv = vec![0.0f64; n];
    for j in 0..basis.len() {
        for _pass in 0..2 {
            m.matvec(&basis[j], &mut mv);
            for i in 0..j {
                let proj = dot_free(&basis[i], &mv, is_dir);
                let bi = basis[i].clone();
                let bj = &mut basis[j];
                for k in 0..n {
                    if !is_dir[k] {
                        bj[k] -= proj * bi[k];
                    }
                }
            }
        }
        m.matvec(&basis[j], &mut mv);
        let norm_m = dot_free(&basis[j], &mv, is_dir);
        if norm_m <= 1e-30 || !norm_m.is_finite() {
            return Err("特征频率子空间正交化退化（可能自由度不足或质量矩阵奇异）".to_owned());
        }
        let inv = 1.0 / norm_m.sqrt();
        for k in 0..n {
            basis[j][k] = if is_dir[k] { 0.0 } else { basis[j][k] * inv };
        }
    }
    Ok(())
}

/// Jacobi symmetric eigensolver for small dense `p x p` matrix `a`.
fn jacobi_symmetric_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let p = a.len();
    let mut v = vec![vec![0.0f64; p]; p];
    for i in 0..p {
        v[i][i] = 1.0;
    }
    let max_rot = (20 * p * p).max(120);
    for _rot in 0..max_rot {
        let mut max_off = 0.0f64;
        let mut pi = 0usize;
        let mut qi = 0usize;
        for i in 0..p {
            for j in (i + 1)..p {
                let val = a[i][j].abs();
                if val > max_off {
                    max_off = val;
                    pi = i;
                    qi = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[pi][pi];
        let aqq = a[qi][qi];
        let apq = a[pi][qi];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[pi][pi] = app - t * apq;
        a[qi][qi] = aqq + t * apq;
        a[pi][qi] = 0.0;
        a[qi][pi] = 0.0;
        for r in 0..p {
            if r != pi && r != qi {
                let arp = a[r][pi];
                let arq = a[r][qi];
                a[r][pi] = c * arp - s * arq;
                a[pi][r] = a[r][pi];
                a[r][qi] = s * arp + c * arq;
                a[qi][r] = a[r][qi];
            }
        }
        for r in 0..p {
            let vrp = v[pi][r];
            let vrq = v[qi][r];
            v[pi][r] = c * vrp - s * vrq;
            v[qi][r] = s * vrp + c * vrq;
        }
    }
    let evals = (0..p).map(|i| a[i][i]).collect();
    (evals, v)
}

pub fn solve_eigenfrequency_cases(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    mut on_mode: impl FnMut(usize, usize, Arc<CaseSolution>),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    if !project.physics.kind.is_structural() {
        return Err("特征频率分析仅支持结构力学类物理场（固体力学、热应力、焦耳热应力）。".to_owned());
    }
    let start = Instant::now();
    let n = mesh.nodes.len();
    if n == 0 || mesh.tets.is_empty() {
        return Err("网格为空，无法求解特征频率".to_owned());
    }
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let shift_hz = expr::eval(&project.study.eigen_shift_hz, params)
        .map_err(|e| format!("移频 f₀ '{}': {e}", project.study.eigen_shift_hz))?;
    if !(shift_hz >= 0.0 && shift_hz.is_finite()) {
        return Err(format!("移频 f₀ 必须为非负有限数值（当前 {shift_hz}）"));
    }
    let sigma = (2.0 * std::f64::consts::PI * shift_hz).powi(2);
    let max_iter = project.study.max_iterations.clamp(50, 50_000);
    let mat_exprs = parse_solid_materials(project)?;

    let use_p2 = p2::uses_p2(project);
    let (p2_mesh_opt, sys, mass_triplets) = if use_p2 {
        let (p2_mesh, p2_sys) = p2::assemble_solid_p2_system(
            project, params, mesh, features, &mat_exprs, None, None, cancel,
        )?;
        if sigma == 0.0 {
            p2::validate_p2_rigid_body_constraints(mesh, &p2_sys)
                .map_err(|e| format!("{e}（也可设置正移频 f₀ > 0 进行自由模态分析）"))?;
        }
        let p2_mass = p2::assemble_solid_p2_mass_triplets(project, params, mesh, features, &p2_mesh, cancel)?;
        (Some(p2_mesh), p2_sys, p2_mass)
    } else {
        let p1_sys = assemble_solid_system(project, params, mesh, features, &mat_exprs, None, cancel)?;
        if sigma == 0.0 {
            validate_solid_rigid_body_constraints(
                mesh,
                &p1_sys.coupled_edges,
                &p1_sys.is_dirichlet,
                &p1_sys.oblique_rollers,
            )
            .map_err(|e| format!("{e}（也可设置正移频 f₀ > 0 进行自由模态分析）"))?;
        }
        let p1_mass = assemble_solid_mass_triplets(project, params, mesh, features)?;
        (None, p1_sys, p1_mass)
    };

    let n_total_nodes = p2_mesh_opt.as_ref().map(|m| m.nodes.len()).unwrap_or(n);
    let dof = 3 * n_total_nodes;
    let free_dofs = sys.is_dirichlet.iter().filter(|&&d| !d).count();
    if free_dofs == 0 {
        return Err("所有位移自由度均已被约束，无法求解特征频率".to_owned());
    }
    let n_modes = (project.study.eigen_modes.clamp(1, 20) as usize).min(free_dofs);
    let sub_dim = if sigma > 0.0 {
        (n_modes + 6).max(n_modes * 2 + 2).min(free_dofs).min(n_modes + 14)
    } else {
        (n_modes + 4).max(n_modes * 2).min(free_dofs).min(n_modes + 10)
    };
    let dir_zero = vec![0.0f64; dof];

    let m_mat = Csr::from_triplets(dof, mass_triplets.clone())?;

    let mut k_mat = Csr::from_triplets(dof, sys.triplets.clone())?;
    let nnz = k_mat.values.len();
    let mut dummy_rhs = vec![0.0f64; dof];
    k_mat.apply_dirichlet(&sys.is_dirichlet, &dir_zero, &mut dummy_rhs);

    let inv_blocks = if sigma == 0.0 {
        Some(extract_block3_inv(&k_mat, n_total_nodes))
    } else {
        None
    };
    let a_shifted = if sigma > 0.0 {
        let mut sh_triplets = sys.triplets;
        sh_triplets.reserve(mass_triplets.len());
        for (r, c, v) in mass_triplets {
            sh_triplets.push((r, c, -sigma * v));
        }
        let mut sh = Csr::from_triplets(dof, sh_triplets)?;
        sh.apply_dirichlet(&sys.is_dirichlet, &dir_zero, &mut dummy_rhs);
        Some(sh)
    } else {
        None
    };

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut basis: Vec<Vec<f64>> = (0..sub_dim)
        .map(|_| {
            (0..dof)
                .map(|i| {
                    if sys.is_dirichlet[i] {
                        0.0
                    } else {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        ((seed >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
                    }
                })
                .collect()
        })
        .collect();
    m_orthonormalize(&mut basis, &m_mat, &sys.is_dirichlet)?;

    let inner_tol = (tol * 0.1).clamp(1e-11, 1e-7);
    let eig_tol = tol.clamp(1e-6, 1e-3);
    let mut lambdas = vec![0.0f64; sub_dim];
    let mut mode_residuals = vec![1.0f64; n_modes];
    let mut subspace_iters = 0usize;

    let mut mv = vec![0.0f64; dof];
    let mut kv = vec![0.0f64; dof];
    for outer in 1..=45 {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        subspace_iters = outer;
        let mut y_basis = Vec::with_capacity(sub_dim);
        for v in &basis {
            m_mat.matvec(v, &mut mv);
            for i in 0..dof {
                if sys.is_dirichlet[i] {
                    mv[i] = 0.0;
                }
            }
            let mut y = if let Some(blocks) = &inv_blocks {
                let (sol, _, _) = solve_cg_with_precond(
                    &k_mat,
                    &mv,
                    &sys.is_dirichlet,
                    &dir_zero,
                    inner_tol,
                    max_iter,
                    cancel,
                    &mut |_, _, _| {},
                    |r, z| apply_block3_precond(blocks, r, z),
                    true,
                )?;
                sol
            } else {
                solve_minres_free(
                    a_shifted.as_ref().unwrap(),
                    &mv,
                    &sys.is_dirichlet,
                    inner_tol,
                    max_iter,
                    cancel,
                )?
            };
            for i in 0..dof {
                if sys.is_dirichlet[i] {
                    y[i] = 0.0;
                }
            }
            y_basis.push(y);
        }
        m_orthonormalize(&mut y_basis, &m_mat, &sys.is_dirichlet)?;

        let mut h_mat = vec![vec![0.0f64; sub_dim]; sub_dim];
        for j in 0..sub_dim {
            k_mat.matvec(&y_basis[j], &mut kv);
            for i in 0..=j {
                let val = dot_free(&y_basis[i], &kv, &sys.is_dirichlet);
                h_mat[i][j] = val;
                h_mat[j][i] = val;
            }
        }
        let (evals, evecs) = jacobi_symmetric_eigen(h_mat);
        let mut order: Vec<usize> = (0..sub_dim).collect();
        if sigma == 0.0 {
            order.sort_by(|&a, &b| evals[a].total_cmp(&evals[b]));
        } else {
            let two_pi = 2.0 * std::f64::consts::PI;
            order.sort_by(|&a, &b| {
                let fa = evals[a].max(0.0).sqrt() / two_pi;
                let fb = evals[b].max(0.0).sqrt() / two_pi;
                (fa - shift_hz).abs().total_cmp(&(fb - shift_hz).abs())
            });
        }

        let mut next_basis = vec![vec![0.0f64; dof]; sub_dim];
        for (dst, &src_col) in order.iter().enumerate() {
            lambdas[dst] = evals[src_col];
            for r in 0..sub_dim {
                let coeff = evecs[src_col][r];
                if coeff != 0.0 {
                    for k in 0..dof {
                        next_basis[dst][k] += coeff * y_basis[r][k];
                    }
                }
            }
        }
        basis = next_basis;

        let mut residuals_ok = true;
        for m_idx in 0..n_modes {
            let lam = lambdas[m_idx];
            k_mat.matvec(&basis[m_idx], &mut kv);
            m_mat.matvec(&basis[m_idx], &mut mv);
            let mut res2 = 0.0;
            let mut kv2 = 0.0;
            let mut mv2 = 0.0;
            for i in 0..dof {
                if !sys.is_dirichlet[i] {
                    let r = kv[i] - lam * mv[i];
                    res2 += r * r;
                    kv2 += kv[i] * kv[i];
                    mv2 += mv[i] * mv[i];
                }
            }
            let rel_res = res2.sqrt() / (kv2.sqrt() + lam.abs() * mv2.sqrt() + 1e-30);
            mode_residuals[m_idx] = rel_res;
            if rel_res > eig_tol {
                residuals_ok = false;
            }
        }
        if residuals_ok && outer >= 2 {
            break;
        }
    }

    let dirichlet_dofs = dof - free_dofs;
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let shared_features = Arc::new(features.to_vec());
    let mut out = Vec::with_capacity(n_modes);

    for m_idx in 0..n_modes {
        let lam = lambdas[m_idx].max(0.0);
        let freq_hz = lam.sqrt() / (2.0 * std::f64::consts::PI);
        let vec_m = &basis[m_idx];
        let mut max_disp = 0.0f64;
        for i in 0..n {
            let u = [vec_m[3 * i], vec_m[3 * i + 1], vec_m[3 * i + 2]];
            let m = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            if m > max_disp {
                max_disp = m;
            }
        }
        let inv_max = if max_disp > 1e-30 { 1.0 / max_disp } else { 1.0 };
        let mut disp = Vec::with_capacity(n);
        let mut mag = Vec::with_capacity(n);
        for i in 0..n {
            let u = [
                vec_m[3 * i] * inv_max,
                vec_m[3 * i + 1] * inv_max,
                vec_m[3 * i + 2] * inv_max,
            ];
            mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
            disp.push(u);
        }
        let vm = if let Some(ref p2_mesh) = p2_mesh_opt {
            let scaled_u: Vec<f64> = vec_m.iter().map(|&v| v * inv_max).collect();
            p2::compute_solid_p2_von_mises(mesh, p2_mesh, &scaled_u, &mat_exprs, None, features, params)?
        } else {
            compute_solid_von_mises(mesh, &disp, &mat_exprs, None, features, params)?
        };
        let mut result = FieldResult::from_values(mag, project.physics.kind)?;
        result.displacement = Some(Arc::new(disp));
        result.von_mises = Some(Arc::new(vm));
        result.eigenfrequency_hz = Some(freq_hz);

        let stats = SolveStats {
            iterations: subspace_iters,
            final_rel_residual: mode_residuals[m_idx],
            initial_residual: mode_residuals[m_idx],
            time_ms: total_ms,
            dof,
            nnz,
            dirichlet_nodes: dirichlet_dofs,
            converged: mode_residuals[m_idx] <= eig_tol,
            max_iterations: 45,
            external: false,
        };
        let sol = Arc::new(CaseSolution {
            mesh: mesh.clone(),
            features: shared_features.clone(),
            result,
            stats,
            convergence: Vec::new(),
            param_value: Some(freq_hz),
            physics: project.physics.kind,
            case_label: format!("模态 {} ({:.2} Hz)", m_idx + 1, freq_hz),
        });
        on_mode(m_idx, n_modes, sol.clone());
        out.push(sol);
    }
    Ok(out)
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

    fn make_box_project(
        name: &str,
        w: &str,
        d: &str,
        h: &str,
        kind: PhysicsKind,
        preset: MeshPreset,
    ) -> Project {
        use crate::model::{ElementOrder, GeometryFeature, GeometryKind, StudyKind};
        let mut p = Project::demo();
        p.physics.kind = kind;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = preset;
        p.mesh.element_order = ElementOrder::LinearP1;
        p.geometry = vec![GeometryFeature {
            name: name.into(),
            kind: GeometryKind::Box { width: w.into(), depth: d.into(), height: h.into() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p.materials[0].youngs_modulus = "2e11".into();
        p.materials[0].poisson_ratio = "0.0".into();
        p.materials[0].rho = "7850".into();
        p.materials[0].thermal_expansion = "1e-5".into();
        p.physics.solid.domain_sources.clear();
        p.physics.fluid.domain_sources.clear();
        p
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

    #[test]
    fn thermal_stress_free_expansion_and_constrained_bar_match_analytical() {
        use crate::model::{DerivedValueDef, DerivedValueKind, HeatBc, HeatBcKind, SolidBcKind};

        // Steel bar [0, 0.1] x [0, 0.04] x [0, 0.04], E = 2e11 Pa, nu = 0.30, alpha = 1.2e-5 /K
        let mut p = solid_steel_box_project("0.1", "0.04", "0.04", ["0.05", "0.02", "0.02"]);
        p.physics.kind = PhysicsKind::ThermalStress;
        p.physics.solid.ref_temperature = "293.15".into();
        p.physics.heat.domain_sources.clear();

        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        let (bx0, bx1, by0, bz0) = (find_b("-X"), find_b("+X"), find_b("-Y"), find_b("-Z"));

        // Uniform temperature T = 393.15 K (ΔT = +100 K)
        p.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: bx0,
            kind: HeatBcKind::Temperature,
            value: "393.15".into(),
            h: "10".into(),
            t_inf: "293.15".into(),
            selection: None,
        }];

        // Part A: Free thermal expansion (rollers on -X, -Y, -Z -> zero stress)
        p.physics.solid.boundaries = vec![
            mk_solid_bc(1, bx0, SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(2, by0, SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(3, bz0, SolidBcKind::Roller, ["0", "0", "0"]),
        ];
        let (res_free, stats_free, _) =
            solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats_free.converged);
        let disp_free = res_free.displacement.as_ref().unwrap();
        let vm_free = res_free.von_mises.as_ref().unwrap();
        let temp = res_free.temperature.as_ref().unwrap();
        assert!(temp.iter().all(|&t| (t - 393.15).abs() < 1e-4));

        let alpha_dt = 1.2e-5 * 100.0;
        let mut max_u_err = 0.0f64;
        for (i, pos) in mesh.nodes.iter().enumerate() {
            let ex = alpha_dt * pos[0] as f64;
            let ey = alpha_dt * pos[1] as f64;
            let ez = alpha_dt * pos[2] as f64;
            let err = ((disp_free[i][0] - ex).powi(2)
                + (disp_free[i][1] - ey).powi(2)
                + (disp_free[i][2] - ez).powi(2))
            .sqrt();
            max_u_err = max_u_err.max(err);
        }
        assert!(max_u_err < 1e-9, "free thermal expansion displacement error too large: {max_u_err:.3e}");
        let max_vm_free = vm_free.iter().copied().fold(0.0f64, f64::max);
        assert!(max_vm_free < 100.0, "free thermal expansion should be stress-free (<5e-7 rel), got {max_vm_free:.3e} Pa");

        // Part B: Axially constrained bar (rollers on -X, +X, -Y, -Z) -> σ_xx = -E*α*ΔT
        p.physics.solid.boundaries.push(mk_solid_bc(4, bx1, SolidBcKind::Roller, ["0", "0", "0"]));
        let (res_c, stats_c, _) =
            solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats_c.converged);
        let vm_c = res_c.von_mises.as_ref().unwrap();
        let expected_stress = 2.0e11 * alpha_dt; // 2.4e8 Pa
        let avg_vm = vm_c.iter().sum::<f64>() / vm_c.len() as f64;
        assert!(
            ((avg_vm - expected_stress) / expected_stress).abs() < 1e-4,
            "constrained thermal stress mismatch: avg_vm={avg_vm:.3e} expected={expected_stress:.3e}"
        );

        // Verify derived surface normal force integral on +X equals -E*α*ΔT*A (compressive)
        let case = CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features.clone()),
            result: res_c,
            stats: stats_c,
            convergence: Vec::new(),
            param_value: None,
            physics: PhysicsKind::ThermalStress,
            case_label: "稳态".into(),
        };
        let dv = DerivedValueDef {
            id: "dv1".into(),
            name: "端面法向力".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(bx1),
            point: ["0".into(), "0".into(), "0".into()],
        };
        let evals = crate::results::evaluate_derived_values(&[dv], &p, &params, &case);
        let f_n = evals[0].value.expect("surface force should evaluate");
        let expected_fn = -expected_stress * (0.04 * 0.04);
        assert!(
            ((f_n - expected_fn) / expected_fn.abs()).abs() < 1e-3,
            "thermal reaction force mismatch: f_n={f_n:.3e} expected={expected_fn:.3e}"
        );
    }

    #[test]
    fn electro_thermal_stress_three_way_coupling_works() {
        use crate::model::{CurrentBc, CurrentBcKind, HeatBc, HeatBcKind, PlotQuantity, SolidBcKind};

        let mut p = solid_steel_box_project("0.1", "0.02", "0.02", ["0.05", "0.01", "0.01"]);
        p.physics.kind = PhysicsKind::ElectroThermalStress;
        p.physics.solid.ref_temperature = "293.15".into();
        p.physics.heat.domain_sources.clear();
        p.physics.current.domain_sources.clear();

        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        let (bx0, bx1) = (find_b("-X"), find_b("+X"));

        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: bx0, kind: CurrentBcKind::Ground, value: "0".into(), selection: None },
            CurrentBc { id: 2, boundary: bx1, kind: CurrentBcKind::Potential, value: "0.2".into(), selection: None },
        ];
        p.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "10".into(), t_inf: "293.15".into(), selection: None },
            HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "10".into(), t_inf: "293.15".into(), selection: None },
        ];
        p.physics.solid.boundaries = vec![mk_solid_bc(1, bx0, SolidBcKind::FixedConstraint, ["0", "0", "0"])];

        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        let v = res.secondary_values.as_ref().expect("potential field present");
        let t = res.temperature.as_ref().expect("temperature field present");
        let disp = res.displacement.as_ref().expect("displacement field present");
        let max_t = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(max_t > 293.15 + 1.0, "Joule heating should raise temperature: max_t={max_t}");
        let max_v = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!((max_v - 0.2).abs() < 1e-4);
        let max_ux = disp.iter().map(|u| u[0]).fold(0.0f64, f64::max);
        assert!(max_ux > 1e-7, "bar should expand along +X due to Joule heating: max_ux={max_ux:.3e}");

        // Check PlotQuantity::Temperature & ElectricPotential lookup
        let case = CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features),
            result: res,
            stats,
            convergence: Vec::new(),
            param_value: None,
            physics: PhysicsKind::ElectroThermalStress,
            case_label: "稳态".into(),
        };
        let (t_vals, _, t_unit) =
            crate::results::compute_plot_nodal_values(&case, &p, &params, PlotQuantity::Temperature).unwrap();
        assert_eq!(t_unit, "K");
        assert_eq!(t_vals.len(), mesh.nodes.len());
        let (v_vals, _, v_unit) =
            crate::results::compute_plot_nodal_values(&case, &p, &params, PlotQuantity::ElectricPotential).unwrap();
        assert_eq!(v_unit, "V");
        assert_eq!(v_vals.len(), mesh.nodes.len());
    }

    #[test]
    fn eigenfrequency_cantilever_beam_matches_euler_bernoulli() {
        use crate::model::{SolidBcKind, StudyKind};

        // 1D axial vibration of a steel rod [0, 0.5] x [0, 0.08] x [0, 0.08]:
        // Fixed at -X, laterally guided (rollers on ±Y, ±Z) so longitudinal wave speed is
        // c_p = sqrt(E*(1-nu) / (rho*(1+nu)*(1-2*nu))) and f_n = (2n-1) * c_p / (4L).
        let mut p = solid_steel_box_project("0.5", "0.08", "0.08", ["0.25", "0.04", "0.04"]);
        p.mesh.preset = MeshPreset::Coarser;
        p.study.kind = StudyKind::Eigenfrequency;
        p.study.eigen_modes = 3;
        p.study.eigen_shift_hz = "0.0".into();

        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        p.physics.solid.boundaries = vec![
            mk_solid_bc(1, find_b("-X"), SolidBcKind::FixedConstraint, ["0", "0", "0"]),
            mk_solid_bc(2, find_b("-Y"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(3, find_b("+Y"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(4, find_b("-Z"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(5, find_b("+Z"), SolidBcKind::Roller, ["0", "0", "0"]),
        ];

        let modes = solve_eigenfrequency_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
        assert_eq!(modes.len(), 3);
        let freqs: Vec<f64> = modes.iter().map(|m| m.result.eigenfrequency_hz.unwrap()).collect();
        assert!(freqs[0] > 100.0 && freqs[0] < freqs[1] && freqs[1] < freqs[2], "freqs={freqs:?}");
        for m in &modes {
            assert!(
                m.stats.final_rel_residual < 1e-2,
                "mode {} residual too high: {:.3e}",
                m.case_label,
                m.stats.final_rel_residual
            );
            assert!(m.result.displacement.is_some());
            assert!(m.result.von_mises.is_some());
        }

        // Analytical 1st & 2nd longitudinal eigenfrequencies (1:3 ratio, zero shear locking)
        let (e, nu, rho, l) = (2.0e11f64, 0.30f64, 7850.0f64, 0.5f64);
        let c_p = (e * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))).sqrt();
        let f1_exact = c_p / (4.0 * l);
        assert!(
            ((freqs[0] - f1_exact) / f1_exact).abs() < 0.03,
            "1st axial mode f1={:.2} Hz vs exact {:.2} Hz",
            freqs[0],
            f1_exact
        );
        let ratio = freqs[1] / freqs[0];
        assert!(
            (ratio - 3.0).abs() < 0.15,
            "2nd/1st axial frequency ratio={ratio:.3} expected ~3.0 (freqs={freqs:?})"
        );

        // Verify shifted eigenfrequency search (MINRES path with f0 > 0)
        p.study.eigen_modes = 1;
        p.study.eigen_shift_hz = format!("{:.2}", freqs[0] * 0.9);
        let shifted = solve_eigenfrequency_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
        assert_eq!(shifted.len(), 1);
        let f_sh = shifted[0].result.eigenfrequency_hz.unwrap();
        assert!(
            ((f_sh - freqs[0]) / freqs[0]).abs() < 0.05,
            "shifted mode f_sh={f_sh:.2} Hz should match f1={:.2} Hz",
            freqs[0]
        );
    }

    #[test]
    fn p2_cantilever_bending_and_eigenfrequency_beat_p1_shear_locking() {
        use crate::model::{ElementOrder, MeshPreset, SolidBcKind, StudyKind};

        let mut p = make_box_project("Beam", "1.0", "0.1", "0.1", PhysicsKind::SolidMechanics, MeshPreset::Coarser);

        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        let bx0 = find_b("-X");
        let bx1 = find_b("+X");
        // Tip traction t_z = -1e5 N/m^2 over A = 0.01 m^2 => F = -1000 N
        p.physics.solid.boundaries = vec![
            mk_solid_bc(1, bx0, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
            mk_solid_bc(2, bx1, SolidBcKind::BoundaryLoad, ["0", "0", "-1e5"]),
        ];

        // Analytical Euler-Bernoulli cantilever deflection: delta = F L^3 / (3 E I)
        let (e, l, w, h, f_total) = (2e11f64, 1.0f64, 0.1f64, 0.1f64, 1e5 * 0.01);
        let i_y = w * h.powi(3) / 12.0;
        let delta_eb = f_total * l.powi(3) / (3.0 * e * i_y);

        // P1 solve
        p.mesh.element_order = ElementOrder::LinearP1;
        let (res_p1, _, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        let disp_p1 = res_p1.displacement.as_ref().unwrap();
        let tip_p1 = mesh.nodes.iter().enumerate()
            .filter(|(_, pt)| (pt[0] - 0.5 * l).abs() < 1e-4)
            .map(|(i, _)| -disp_p1[i][2])
            .fold(0.0f64, f64::max);

        // P2 solve
        p.mesh.element_order = ElementOrder::QuadraticP2;
        let (res_p2, stats_p2, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats_p2.converged, "P2 CG did not converge: rel={:.3e}", stats_p2.final_rel_residual);
        let disp_p2 = res_p2.displacement.as_ref().unwrap();
        let tip_p2 = mesh.nodes.iter().enumerate()
            .filter(|(_, pt)| (pt[0] - 0.5 * l).abs() < 1e-4)
            .map(|(i, _)| -disp_p2[i][2])
            .fold(0.0f64, f64::max);

        let err_p1 = ((tip_p1 - delta_eb) / delta_eb).abs();
        let err_p2 = ((tip_p2 - delta_eb) / delta_eb).abs();
        assert!(
            err_p2 < 0.12 && err_p2 < err_p1 * 0.4,
            "P2 should dramatically beat P1 shear locking: tip_p1={tip_p1:.4e} (err={err_p1:.2}), tip_p2={tip_p2:.4e} (err={err_p2:.2}), exact={delta_eb:.4e}"
        );

        // P2 fundamental bending eigenfrequency vs Euler-Bernoulli: f1 = 1.8751^2 / (2 pi L^2) * sqrt(E I / (rho A))
        p.study.kind = StudyKind::Eigenfrequency;
        p.study.eigen_modes = 2;
        p.study.eigen_shift_hz = "0".into();
        let modes_p2 = solve_eigenfrequency_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
        let f1_p2 = modes_p2[0].result.eigenfrequency_hz.unwrap();
        let f1_eb = (1.8751f64.powi(2) / (2.0 * std::f64::consts::PI * l * l))
            * (e * i_y / (7850.0 * w * h)).sqrt();
        assert!(
            ((f1_p2 - f1_eb) / f1_eb).abs() < 0.10,
            "P2 1st bending eigenfrequency f1_p2={f1_p2:.2} Hz vs Euler-Bernoulli {f1_eb:.2} Hz"
        );
    }

    #[test]
    fn frequency_domain_static_limit_and_damped_resonance() {
        use crate::model::{MeshPreset, SolidBcKind, StudyKind};

        let mut p = make_box_project("Rod", "0.5", "0.08", "0.08", PhysicsKind::SolidMechanics, MeshPreset::Coarser);

        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        p.physics.solid.boundaries = vec![
            mk_solid_bc(1, find_b("-X"), SolidBcKind::FixedConstraint, ["0", "0", "0"]),
            mk_solid_bc(2, find_b("+X"), SolidBcKind::BoundaryLoad, ["1e6", "0", "0"]),
            mk_solid_bc(3, find_b("-Y"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(4, find_b("+Y"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(5, find_b("-Z"), SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(6, find_b("+Z"), SolidBcKind::Roller, ["0", "0", "0"]),
        ];

        // Static reference
        p.study.kind = StudyKind::Stationary;
        let (res_st, _, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        let u_static = res_st.max;

        // First axial eigenfrequency
        p.study.kind = StudyKind::Eigenfrequency;
        p.study.eigen_modes = 1;
        p.study.eigen_shift_hz = "0".into();
        let modes = solve_eigenfrequency_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
        let f1 = modes[0].result.eigenfrequency_hz.unwrap();
        let omega1 = 2.0 * std::f64::consts::PI * f1;

        // Frequency-domain sweep: low (0.05 f1) and resonance (f1) with zeta = 0.05
        p.study.kind = StudyKind::FrequencyDomain;
        p.study.freq_start_hz = format!("{:.2}", f1 * 0.05);
        p.study.freq_end_hz = format!("{:.2}", f1);
        p.study.freq_steps = 2;
        p.study.freq_log_scale = false;
        p.study.damping_alpha = "0".into();
        p.study.damping_beta = format!("{:.6e}", 2.0 * 0.05 / omega1);

        let cases = freq::solve_frequency_domain_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
        assert_eq!(cases.len(), 2);

        let amp_low = cases[0].result.max;
        let amp_res = cases[1].result.max;
        assert!(
            ((amp_low - u_static) / u_static).abs() < 0.05,
            "low-freq amplitude {amp_low:.4e} should match static {u_static:.4e}"
        );
        assert!(
            amp_res > u_static * 4.0,
            "resonance amplitude {amp_res:.4e} should strongly amplify static {u_static:.4e}"
        );
        let imag_res = cases[1].result.displacement_imag.as_ref().expect("displacement_imag populated");
        let max_imag = imag_res.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).fold(0.0f64, f64::max);
        assert!(max_imag > u_static * 2.0, "resonance should show strong quadrature phase lag, max_imag={max_imag:.4e}");
        assert!(cases[1].result.frequency_hz.is_some());
    }

    #[test]
    fn laminar_flow_channel_poiseuille_and_conjugate_heat_transfer() {
        use crate::model::{FluidBc, FluidBcKind, HeatBc, HeatBcKind, MeshPreset};

        let mut p = make_box_project("Channel", "0.2", "0.04", "0.04", PhysicsKind::LaminarFlow, MeshPreset::Normal);
        // Laminar fluid (Re = rho * U * D / mu = 1000 * 0.02 * 0.04 / 0.1 = 8)
        p.materials[0].rho = "1000".into();
        p.materials[0].mu = "0.1".into();
        p.materials[0].k = "0.6".into();
        p.materials[0].cp = "4180".into();

        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        let bx0 = find_b("-X");
        let bx1 = find_b("+X");
        p.physics.fluid.boundaries = vec![
            FluidBc { id: 1, boundary: bx0, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 2, boundary: bx1, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 3, boundary: find_b("-Y"), selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 4, boundary: find_b("+Y"), selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 5, boundary: find_b("-Z"), selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 6, boundary: find_b("+Z"), selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
        ];

        let (res_f, stats_f, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats_f.converged, "laminar flow did not converge: rel={:.3e}", stats_f.final_rel_residual);
        let vel = res_f.velocity.as_ref().expect("velocity populated");
        let pres = res_f.pressure.as_ref().expect("pressure populated");
        assert_eq!(vel.len(), mesh.nodes.len());
        assert_eq!(pres.len(), mesh.nodes.len());

        // Average pressure at inlet (x=0) must exceed outlet (x=L) => positive pressure drop
        let mut p_in_sum = 0.0;
        let mut p_in_cnt = 0usize;
        let mut p_out_sum = 0.0;
        let mut p_out_cnt = 0usize;
        for (i, pt) in mesh.nodes.iter().enumerate() {
            if (pt[0] + 0.1).abs() < 1e-4 {
                p_in_sum += pres[i];
                p_in_cnt += 1;
            } else if (pt[0] - 0.1).abs() < 1e-4 {
                p_out_sum += pres[i];
                p_out_cnt += 1;
            }
        }
        let dp = p_in_sum / p_in_cnt.max(1) as f64 - p_out_sum / p_out_cnt.max(1) as f64;
        assert!(dp > 0.0, "channel flow must have positive pressure drop dp={dp:.4e}");

        // Conjugate Heat Transfer: hot inlet (350 K) + cold outlet (300 K) => advection pushes mid-channel T > 325 K
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.physics.heat.domain_sources.clear();
        p.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: bx0, selection: None, kind: HeatBcKind::Temperature, value: "350".into(), h: "10".into(), t_inf: "293.15".into() },
            HeatBc { id: 2, boundary: bx1, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "10".into(), t_inf: "293.15".into() },
        ];
        let (res_cht, stats_cht, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats_cht.converged, "CHT did not converge: iters={} rel={:.3e}", stats_cht.iterations, stats_cht.final_rel_residual);
        assert!(res_cht.velocity.is_some() && res_cht.pressure.is_some());
        // Mid-channel (x ~ 0.1) temperature should be advected well above pure-conduction linear 325 K
        let mut mid_t_sum = 0.0;
        let mut mid_cnt = 0usize;
        for (i, pt) in mesh.nodes.iter().enumerate() {
            if pt[0].abs() < 0.025 && pt[1].abs() < 0.015 && pt[2].abs() < 0.015 {
                mid_t_sum += res_cht.values[i];
                mid_cnt += 1;
            }
        }
        assert!(mid_cnt > 0);
        let mid_t = mid_t_sum / mid_cnt as f64;
        assert!(mid_t > 330.0 && mid_t <= 355.0, "CHT advection should elevate mid-channel T above 325 K, got {mid_t:.2} K");
    }

    #[test]
    fn parallel_csr_matvec_matches_serial() {
        let n = 4500usize;
        let mut triplets = Vec::with_capacity(n * 3);
        for i in 0..n {
            triplets.push((i as u32, i as u32, 4.0 + (i % 7) as f64));
            if i > 0 {
                triplets.push((i as u32, (i - 1) as u32, -1.0));
            }
            if i + 1 < n {
                triplets.push((i as u32, (i + 1) as u32, -0.5));
            }
        }
        let csr = Csr::from_triplets(n, triplets).unwrap();
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let mut y_par = vec![0.0; n];
        csr.matvec_with_threads(&x, &mut y_par, 4);
        for i in 0..n {
            let mut expected = (4.0 + (i % 7) as f64) * x[i];
            if i > 0 {
                expected -= x[i - 1];
            }
            if i + 1 < n {
                expected -= 0.5 * x[i + 1];
            }
            assert!((y_par[i] - expected).abs() < 1e-12, "row {i}: got {}, expected {expected}", y_par[i]);
        }
    }

    #[test]
    fn ilu0_preconditioner_accelerates_nonsymmetric_bicgstab() {
        let n = 80usize;
        let mut triplets = Vec::new();
        let mut rhs = vec![1.0f64; n];
        for i in 0..n {
            triplets.push((i as u32, i as u32, 4.0));
            if i + 1 < n {
                triplets.push((i as u32, (i + 1) as u32, -1.6));
            }
            if i > 0 {
                triplets.push((i as u32, (i - 1) as u32, -0.4));
            }
        }
        rhs[0] = 0.0;
        let a = Csr::from_triplets(n, triplets).unwrap();
        let diag = a.diag_values();
        let ilu = solver::Ilu0Precond::factorize(&a).expect("ILU(0) should succeed");
        let (x_jac, it_jac, _, ok_jac) =
            fluid::solve_bicgstab(&a, &rhs, None, 1e-10, 500, &quiet_cancel(), |r, z| {
                for i in 0..n {
                    z[i] = r[i] / diag[i];
                }
            })
            .unwrap();
        let (x_ilu, it_ilu, _, ok_ilu) =
            fluid::solve_bicgstab(&a, &rhs, None, 1e-10, 500, &quiet_cancel(), |r, z| {
                ilu.apply(r, z);
            })
            .unwrap();
        assert!(ok_jac && ok_ilu);
        assert!(it_ilu <= it_jac, "ILU(0) ({it_ilu}) should converge no slower than Jacobi ({it_jac})");
        for i in 0..n {
            assert!((x_jac[i] - x_ilu[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn transient_laminar_flow_and_cht_advance_in_time() {
        use crate::model::StudyKind;

        let mut p = Project::demo_poiseuille_channel();
        p.mesh.preset = MeshPreset::Coarser;
        p.study.kind = StudyKind::Transient;
        p.study.time_step = "0.05".into();
        p.study.time_steps = 3;
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cases = solve_transient_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
        assert_eq!(cases.len(), 4);
        assert_eq!(cases[0].result.max, 0.0);
        assert!(cases[3].result.max > 0.015, "flow should accelerate from rest, got {}", cases[3].result.max);
        assert!(cases[3].stats.converged);

        let mut pc = Project::demo_heatsink_cht();
        pc.study.kind = StudyKind::Transient;
        pc.study.time_step = "0.5".into();
        pc.study.time_steps = 2;
        pc.study.initial_temp = "293.15".into();
        let params_c = pc.param_map();
        let feats_c = resolve_features(&pc, &params_c).unwrap();
        let mesh_c = generate_mesh(&pc, &params_c).unwrap();
        let cht_cases = solve_transient_cases(&pc, &params_c, &mesh_c, &feats_c, &quiet_cancel(), |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
        assert_eq!(cht_cases.len(), 3);
        assert!(cht_cases[2].result.max > 293.15, "heated solid block should warm up in transient CHT");
        assert!(cht_cases[2].stats.converged);
    }

    #[test]
    fn local_mesh_refinement_templates_and_html_report_export() {
        let mut p = Project::demo_heatsink_cht();
        let params = p.param_map();
        let m_coarse = generate_mesh(&p, &params).unwrap();
        p.mesh.set_domain_factor(1, 0.5);
        let m_fine = generate_mesh(&p, &params).unwrap();
        assert!(
            m_fine.tets.len() > m_coarse.tets.len(),
            "local 0.5x factor should refine mesh: {} vs {}",
            m_fine.tets.len(),
            m_coarse.tets.len()
        );
        p.remove_domain(0);
        assert_eq!(p.physics.fluid.fluid_domains, vec![0]);
        assert!((p.mesh.domain_factor(0) - 0.5).abs() < 1e-9);

        let pf = Project::demo_poiseuille_channel();
        let prm = pf.param_map();
        let feats = resolve_features(&pf, &prm).unwrap();
        let mesh = generate_mesh(&pf, &prm).unwrap();
        let (res, stats, conv) = solve_case(&pf, &prm, &mesh, &feats, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        let case = CaseSolution {
            param_value: None,
            case_label: "稳态".into(),
            mesh: Arc::clone(&mesh),
            features: Arc::new(feats),
            result: res,
            stats,
            convergence: conv,
            physics: pf.physics.kind,
        };
        let tmp = std::env::temp_dir().join("physiccraft_pr13_test");
        let _ = std::fs::create_dir_all(&tmp);
        let vtk_path = tmp.join("out.vtk");
        let html_path = tmp.join("report.html");
        crate::results::export_vtk(&vtk_path, &mesh, &case.result).unwrap();
        crate::results::export_html_report(&html_path, &pf, &case).unwrap();
        let vtk_txt = std::fs::read_to_string(&vtk_path).unwrap();
        let html_txt = std::fs::read_to_string(&html_path).unwrap();
        assert!(vtk_txt.contains("VECTORS velocity double"));
        assert!(vtk_txt.contains("SCALARS pressure double 1"));
        assert!(html_txt.contains("PhysicsCraft 仿真报告"));
        assert!(html_txt.contains("场量统计"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nonlinear_temp_dependent_k_matches_analytical_midpoint() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.physics.heat.domain_sources.clear();
        let mk_t = |id, boundary, val: &str| crate::model::HeatBc {
            id,
            selection: None,
            boundary,
            kind: HeatBcKind::Temperature,
            value: val.to_owned(),
            h: "0".to_owned(),
            t_inf: "293.15".to_owned(),
        };
        p.physics.heat.boundaries = vec![mk_t(1, 2, "300"), mk_t(2, 1, "400")];
        // k(T) = 100 * (1 + 0.01 * (T - 300)): doubles from x=0 to x=L.
        // Analytical midpoint T_mid = 300 + (-1 + sqrt(2.5)) / 0.01 ≈ 358.1139 K (linear = 350 K).
        p.materials[1].k = "100".to_owned();
        p.materials[1].k_temp_coeff = "0.01".to_owned();
        p.materials[1].ref_temp = "300".to_owned();

        let params = p.param_map();
        let features = crate::geometry::resolve_features(&p, &params).unwrap();
        let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();
        let mut progress_hits = 0usize;
        let (res, stats, conv) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {
            progress_hits += 1;
        })
        .unwrap();
        assert!(stats.converged, "nonlinear Picard heat solve should converge");
        assert!(progress_hits >= 2 && !conv.is_empty());

        let mid = glam::DVec3::new(
            0.5 * (mesh.bbox.min.x + mesh.bbox.max.x),
            0.5 * (mesh.bbox.min.y + mesh.bbox.max.y),
            0.5 * (mesh.bbox.min.z + mesh.bbox.max.z),
        );
        let t_mid = mesh.interpolate(&res.values, mid).unwrap();
        let exact = 300.0 + (-1.0 + 2.5_f64.sqrt()) / 0.01;
        assert!(
            (t_mid - exact).abs() < 1.5,
            "nonlinear midpoint T={t_mid:.2} K should match analytical {exact:.2} K (linear=350)"
        );
    }

    #[test]
    fn assembly_thermal_contact_resistance_and_normal_penalty_contact() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry_finalization = crate::model::GeometryFinalization::FormAssembly;
        p.geometry[0].kind = crate::model::GeometryKind::Box {
            width: "0.1".to_owned(),
            depth: "0.05".to_owned(),
            height: "0.05".to_owned(),
        };
        p.geometry[0].position = ["0".to_owned(), "0".to_owned(), "0".to_owned()];
        let mut b2 = p.geometry[0].clone();
        b2.name = "右块".to_owned();
        b2.position = ["0.1".to_owned(), "0".to_owned(), "0".to_owned()];
        p.geometry.push(b2);
        p.materials[1].k = "100".to_owned();
        p.physics.heat.domain_sources.clear();

        let params = p.param_map();
        let features = crate::geometry::resolve_features(&p, &params).unwrap();
        let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();
        assert_eq!(mesh.identity_pairs.len(), 1);
        p.sync_identity_pairs(mesh.identity_pairs.clone());
        p.identity_pairs_initialized = true;
        p.identity_pairs[0].enabled = true;
        // Slab R = L/k = 0.001 each; h_c = 500 => R_c = 0.002 => total R = 0.004.
        // Interface jump = 100 * (0.002/0.004) = 50 K; across x=0.095..0.105 add 2.5 K => 52.5 K.
        p.identity_pairs[0].thermal_conductance = "500".to_owned();
        let mk_t = |id, boundary, val: &str| crate::model::HeatBc {
            id,
            selection: None,
            boundary,
            kind: HeatBcKind::Temperature,
            value: val.to_owned(),
            h: "0".to_owned(),
            t_inf: "293.15".to_owned(),
        };
        p.physics.heat.boundaries = vec![mk_t(1, 1, "400"), mk_t(2, 8, "300")];

        let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        let t_left = mesh.interpolate(&res.values, glam::DVec3::new(0.045, 0.0, 0.025)).unwrap();
        let t_right = mesh.interpolate(&res.values, glam::DVec3::new(0.055, 0.0, 0.025)).unwrap();
        let jump = t_left - t_right;
        assert!(
            (jump - 52.5).abs() < 4.0,
            "thermal contact jump should match analytical ~52.5 K across x=0.095..0.105 (got {jump:.2} K)"
        );

        // Normal-only mechanical penalty contact in SolidMechanics.
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.identity_pairs[0].contact_stiffness = "1e13".to_owned();
        p.physics.solid.boundaries = vec![
            mk_solid_bc(1, 1, crate::model::SolidBcKind::FixedConstraint, ["0", "0", "0"]),
            mk_solid_bc(2, 8, crate::model::SolidBcKind::BoundaryLoad, ["-1e6", "0", "0"]),
            mk_solid_bc(3, 9, crate::model::SolidBcKind::Roller, ["0", "0", "0"]),
            mk_solid_bc(4, 11, crate::model::SolidBcKind::Roller, ["0", "0", "0"]),
        ];
        let (sres, sstats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(sstats.converged, "normal penalty contact solid solve should converge");
        let disp = sres.displacement.as_ref().unwrap();
        let u_right = mesh.interpolate_vec3(disp, glam::DVec3::new(0.10, 0.0, 0.025)).unwrap();
        assert!(u_right.x < 0.0, "axial compression should transmit across normal contact interface");
    }

    #[test]
    fn linear_buckling_cantilever_column_yields_positive_critical_factor() {
        let mut p = Project::demo_cantilever_frf();
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = crate::model::StudyKind::LinearBuckling;
        p.study.buckling_modes = 2;
        p.mesh.preset = crate::model::MeshPreset::Coarser;
        p.mesh.element_order = crate::model::ElementOrder::LinearP1;
        p.geometry = vec![crate::model::GeometryFeature {
            name: "压杆".into(),
            kind: crate::model::GeometryKind::Box {
                width: "0.4".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.2".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p.materials[0].youngs_modulus = "200e9".into();
        p.materials[0].poisson_ratio = "0.3".into();
        p.physics.solid.boundaries = vec![
            crate::model::SolidBc {
                id: 1,
                boundary: 1,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
            },
            crate::model::SolidBc {
                id: 2,
                boundary: 2,
                kind: SolidBcKind::BoundaryLoad,
                values: ["-1e6".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
            },
        ];
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let modes = buckling::solve_linear_buckling_cases(
            &p,
            &params,
            &mesh,
            &features,
            &cancel,
            |_, _, _| {},
        )
        .unwrap();
        assert!(!modes.is_empty(), "should compute at least 1 buckling mode");
        let lam1 = modes[0].result.buckling_factor.unwrap();
        assert!(
            lam1 > 0.0 && lam1.is_finite(),
            "compressive column must yield positive critical buckling factor, got {lam1}"
        );
        assert!(
            lam1 > 100.0 && lam1 < 3000.0,
            "critical buckling factor λ₁ = {lam1} out of expected Euler range"
        );
    }

    #[test]
    fn elastoplastic_3d_bar_yields_and_produces_plastic_strain() {
        let mut p = Project::demo_cantilever_frf();
        p.mesh.element_order = crate::model::ElementOrder::LinearP1;
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = crate::model::StudyKind::Stationary;
        p.mesh.preset = crate::model::MeshPreset::Coarser;
        p.geometry = vec![crate::model::GeometryFeature {
            name: "拉杆".into(),
            kind: crate::model::GeometryKind::Box {
                width: "0.1".into(),
                depth: "0.02".into(),
                height: "0.02".into(),
            },
            position: ["0.05".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p.materials[0].youngs_modulus = "200e9".into();
        p.materials[0].poisson_ratio = "0.3".into();
        p.materials[0].yield_stress = "250e6".into();
        p.materials[0].hardening_modulus = "10e9".into();
        p.physics.solid.boundaries = vec![
            crate::model::SolidBc {
                id: 1,
                boundary: 1,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
            },
            crate::model::SolidBc {
                id: 2,
                boundary: 2,
                kind: SolidBcKind::BoundaryLoad,
                values: ["300e6".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
            },
        ];
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "J2 elastoplastic Newton-Raphson should converge");
        let ep = res.plastic_strain.as_ref().expect("plastic_strain field should be populated");
        let max_ep = ep.iter().copied().fold(0.0f64, f64::max);
        assert!(
            max_ep > 1e-3,
            "bar loaded at 300 MPa > 250 MPa yield should develop significant plastic strain, got {max_ep}"
        );
        let vm = res.von_mises.as_ref().unwrap();
        let max_vm = vm.iter().copied().fold(0.0f64, f64::max);
        assert!(
            max_vm > 250e6 && max_vm < 400e6,
            "hardened von Mises stress should exceed 250 MPa yield, got {max_vm}"
        );
    }

    #[test]
    fn transient_bdf2_crank_nicolson_and_adaptive_stepping() {
        let mut p = Project::demo_heatsink_cht();
        p.physics.kind = PhysicsKind::HeatTransfer;
        p.study.kind = crate::model::StudyKind::Transient;
        p.study.time_step = "2.0".into();
        p.study.time_steps = 5;
        p.study.initial_temp = "400.0".into();
        p.mesh.preset = crate::model::MeshPreset::Coarser;
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);

        let mut p_ref = p.clone();
        p_ref.study.time_step = "0.1".into();
        p_ref.study.time_steps = 100;
        let ref_cases = solve_transient_cases(&p_ref, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
        let t_ref = ref_cases.last().unwrap().result.avg;

        let mut p_bdf1 = p.clone();
        p_bdf1.study.time_stepper = crate::model::TimeStepperKind::Bdf1;
        let c_bdf1 = solve_transient_cases(&p_bdf1, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
        let err_bdf1 = (c_bdf1.last().unwrap().result.avg - t_ref).abs();

        let mut p_bdf2 = p.clone();
        p_bdf2.study.time_stepper = crate::model::TimeStepperKind::Bdf2;
        let c_bdf2 = solve_transient_cases(&p_bdf2, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
        let err_bdf2 = (c_bdf2.last().unwrap().result.avg - t_ref).abs();

        let mut p_cn = p.clone();
        p_cn.study.time_stepper = crate::model::TimeStepperKind::CrankNicolson;
        let c_cn = solve_transient_cases(&p_cn, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
        let err_cn = (c_cn.last().unwrap().result.avg - t_ref).abs();

        assert!(
            err_bdf2 < err_bdf1,
            "BDF2 error ({err_bdf2}) should be smaller than BDF1 error ({err_bdf1})"
        );
        assert!(
            err_cn < err_bdf1,
            "Crank-Nicolson error ({err_cn}) should be smaller than BDF1 error ({err_bdf1})"
        );

        let mut p_adapt = p_bdf2.clone();
        p_adapt.study.adaptive_time_step = true;
        p_adapt.study.time_tol = "1e-3".into();
        let c_adapt = solve_transient_cases(&p_adapt, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
        let last_t = c_adapt.last().unwrap().param_value.unwrap_or(0.0);
        assert!((last_t - 10.0).abs() < 1e-6, "adaptive solver should reach t_end = 10 s, got {last_t}");
        let err_adapt = (c_adapt.last().unwrap().result.avg - t_ref).abs();
        assert!(err_adapt < err_bdf1, "adaptive BDF2 error ({err_adapt}) should beat coarse BDF1 ({err_bdf1})");
    }

    #[test]
    fn transient_over_400_steps_does_not_panic() {
        let mut p = Project::demo_heatsink_cht();
        p.physics.kind = PhysicsKind::HeatTransfer;
        p.study.kind = crate::model::StudyKind::Transient;
        p.study.time_step = "0.01".into();
        p.study.time_steps = 405;
        p.study.adaptive_time_step = false;
        p.study.initial_temp = "300.0".into();
        p.mesh.preset = crate::model::MeshPreset::Coarser;
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let cases = solve_transient_cases(&p, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
        assert_eq!(cases.len(), 406);
    }
}
