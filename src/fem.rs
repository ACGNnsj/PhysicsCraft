//! Zero-dependency 3D finite-element solver for steady heat transfer and
//! electrostatics using linear tetrahedra, CSR sparse matrices and a
//! Jacobi-preconditioned conjugate gradient solver.

use crate::expr::{self, Expr};
use crate::geometry::{resolve_features, ResolvedFeature};
use crate::mesh::{boundary_face_outward_normals, coplanar_triangle_overlap, generate_mesh, triangle_barycentric, MeshData, UniformGrid3D};
use crate::model::{
    CouplingStrategy, NonlinearSolverKind, SolidFormulation,
    evaluate_project_parameters, expand_sweep_combinations, format_param_tuple_label, CurrentBcKind, ElectroBcKind, HeatBcKind,
    PhysicsKind, Project, SolidBcKind, EPS0,
};
use glam::DVec3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

pub mod buckling;
mod continuation;
pub(crate) use continuation::MIN_AUX_STEP_RATIO;
mod multistep;
pub mod direct;
pub mod topology;
pub mod transient;
mod fluid;
mod freq;
mod newton;
pub(crate) use freq::parse_frequency_sweep;
pub(crate) mod p2;
pub mod plasticity;
mod solid;
mod solid_2d;
mod solver;
pub use solid::solve_eigenfrequency_cases;
#[allow(unused_imports)]
pub(crate) use solid::*;
pub(crate) use solid_2d::tet_stress_voigt_for_formulation;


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
    /// Nodal density field ρ ∈ [0, 1] when produced by a SIMP TopologyOptimization study.
    pub topology_density: Option<Arc<Vec<f64>>>,
    /// Per-tetrahedron SIMP stiffness scale `E_min/E_0 + (1 - E_min/E_0) * ρ_e^p` for exact traction recovery.
    pub topology_elem_scale: Option<Arc<Vec<f64>>>,
    /// Converged per-tetrahedron Cauchy stress tensor [σ_xx, σ_yy, σ_zz, σ_xy, σ_yz, σ_xz] [Pa]
    /// stored by nonlinear constitutive solvers (e.g. J2 elastoplasticity) for exact surface-traction recovery.
    pub element_stress_voigt: Option<Arc<Vec<[f64; 6]>>>,
    /// Full quadratic P2 (tet10) nodal displacement field [m] (corners + edge midpoints) for exact P2 traction recovery.
    pub p2_displacement: Option<Arc<Vec<[f64; 3]>>>,
    /// True when produced by a quadratic P2 (tet10) structural solve.
    pub is_p2: bool,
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
            topology_density: None,
            topology_elem_scale: None,
            element_stress_voigt: None,
            p2_displacement: None,
            is_p2: false,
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

#[derive(Clone, Debug, Default)]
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
    pub linear_solver_used: Option<String>,
    pub solver_diagnostic: Option<String>,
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
    /// Full parameter tuple for multi-parameter sweeps (empty for non-parametric studies or legacy cases).
    pub param_values: Vec<(String, f64)>,
    pub physics: PhysicsKind,
    pub case_label: String,
    /// Optional 0-based multi-step study index (None for legacy single-step studies).
    pub step_index: Option<usize>,
    /// Optional multi-step study display label.
    pub step_label: Option<String>,
}

impl CaseSolution {
    /// Effective parameter overrides for this case (tuple or legacy single parameter).
    pub fn effective_param_overrides(&self, legacy_sweep_param: Option<&str>) -> Vec<(String, f64)> {
        if !self.param_values.is_empty() {
            self.param_values.clone()
        } else if let (Some(name), Some(val)) = (legacy_sweep_param, self.param_value) {
            if !name.is_empty() {
                vec![(name.to_owned(), val)]
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    }

    /// Return `base` overridden by this case's parameter tuple (or legacy single `sweep_parameter` + `param_value`).
    pub fn apply_params(
        &self,
        base: &HashMap<String, f64>,
        legacy_sweep_param: Option<&str>,
    ) -> HashMap<String, f64> {
        let mut eff = base.clone();
        for (k, v) in self.effective_param_overrides(legacy_sweep_param) {
            eff.insert(k, v);
        }
        eff
    }

    /// Return `base` updated by re-evaluating the project's full parameter dependency graph
    /// and user variables with this case's swept parameter overrides applied.
    pub fn apply_params_for_project(
        &self,
        project: &Project,
        base: &HashMap<String, f64>,
        legacy_sweep_param: Option<&str>,
    ) -> HashMap<String, f64> {
        let overrides = self.effective_param_overrides(legacy_sweep_param);
        if overrides.is_empty() {
            return base.clone();
        }
        let mut eff = base.clone();
        for p in &project.parameters {
            let name = p.name.trim();
            if !name.is_empty() {
                eff.remove(name);
            }
        }
        for v in &project.variables {
            let name = v.name.trim();
            if !name.is_empty() {
                eff.remove(name);
            }
        }
        let (re_eval, _) =
            crate::model::evaluate_project_parameters_with_overrides(project, &overrides);
        for (k, v) in re_eval {
            eff.insert(k, v);
        }
        eff
    }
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
    let mut eval_params = if temp_nl.is_some() { Some(params.clone()) } else { None };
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
        let te_opt = temp_nl.and_then(|(_, t_vals)| {
            (t_vals.len() == mesh.nodes.len()).then(|| {
                0.25 * (t_vals[tet[0] as usize]
                    + t_vals[tet[1] as usize]
                    + t_vals[tet[2] as usize]
                    + t_vals[tet[3] as usize])
            })
        });
        let cur_params: &HashMap<String, f64> = if let (Some(te), Some(ep)) = (te_opt, eval_params.as_mut()) {
            ep.insert("T".to_owned(), te);
            ep
        } else {
            params
        };
        let mut sigma = eval_spatial(ast, cur_params, centroid)
            .map_err(|e| format!("域 {} 电导率 σ 求值失败: {e}", domain + 1))?;
        if !(sigma > 0.0) || !sigma.is_finite() {
            return Err(format!("域 {} 电导率 σ 必须为正数（当前 {sigma:.4e}）", domain + 1));
        }
        if let (Some((coeffs, _)), Some(te)) = (temp_nl, te_opt) {
            if let Some(c) = coeffs.get(&feat.material) {
                if c.alpha_sigma.abs() > 0.0 {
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
    axisymmetric: bool,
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

    let mut eval_params = if temp_nl.is_some() { Some(params.clone()) } else { None };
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
        if axisymmetric {
            for pt in &p {
                if pt.x < -1e-7 {
                    return Err(format!(
                        "2D 轴对称网格节点径向坐标 r = X 必须 >= 0（检测到 X = {:.4e} m）",
                        pt.x
                    ));
                }
            }
        }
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
        let te_opt = temp_nl.and_then(|(_, t_vals)| {
            (t_vals.len() == mesh.nodes.len()).then(|| {
                0.25 * (t_vals[tet[0] as usize]
                    + t_vals[tet[1] as usize]
                    + t_vals[tet[2] as usize]
                    + t_vals[tet[3] as usize])
            })
        });
        let cur_params: &HashMap<String, f64> = if let (Some(te), Some(ep)) = (te_opt, eval_params.as_mut()) {
            ep.insert("T".to_owned(), te);
            ep
        } else {
            params
        };
        let mut coeff = eval_spatial(mat_ast, cur_params, centroid)
            .map_err(|e| format!("域 {} 材料属性求值失败: {e}", domain + 1))?;
        if let (Some((coeffs, _)), Some(te)) = (temp_nl, te_opt) {
            if let Some(c) = coeffs.get(&feat.material) {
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
        let axi_scale = if axisymmetric {
            std::f64::consts::TAU * centroid.x.max(1e-12)
        } else {
            1.0
        };
        let factor = coeff * vol * axi_scale;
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
            let q = eval_spatial(src, cur_params, x)
                .map_err(|e| format!("域 {} 的{}求值失败: {e}", domain + 1, kind.source_label()))?;
            if q != 0.0 {
                let q_scaled = if kind == PhysicsKind::Electrostatics { q / EPS0 } else { q };
                let q_weight = if axisymmetric {
                    std::f64::consts::TAU * x.x.max(0.0)
                } else {
                    1.0
                };
                let w = vol * 0.25 * q_scaled * q_weight;
                for a in 0..4 {
                    rhs[tet[a] as usize] += w * bary[a];
                }
            }
        }
        if let Some(qe) = extra_tet_source.and_then(|extra| extra.get(ti).copied()) {
            if qe != 0.0 {
                if axisymmetric {
                    let r = [p[0].x.max(0.0), p[1].x.max(0.0), p[2].x.max(0.0), p[3].x.max(0.0)];
                    let r_sum = r[0] + r[1] + r[2] + r[3];
                    let base = std::f64::consts::TAU * qe * vol / 20.0;
                    for a in 0..4 {
                        rhs[tet[a] as usize] += base * (r[a] + r_sum);
                    }
                } else {
                    let w = vol * 0.25 * qe;
                    for &node in tet {
                        rhs[node as usize] += w;
                    }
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

#[allow(clippy::too_many_arguments)]
fn apply_heat_bc_face(
    heat_bcs: &[ParsedHeatBc],
    bid: u32,
    nodes: [u32; 3],
    pos: [glam::DVec3; 3],
    centroid: glam::DVec3,
    area: f64,
    axisymmetric: bool,
    params: &HashMap<String, f64>,
    state: &mut BoundaryAssemblyState<'_>,
) -> Result<(), String> {
    let r = [pos[0].x.max(0.0), pos[1].x.max(0.0), pos[2].x.max(0.0)];
    let r_sum = r[0] + r[1] + r[2];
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
                if axisymmetric {
                    let base = q * std::f64::consts::TAU * area / 12.0;
                    for a in 0..3 {
                        state.rhs[nodes[a] as usize] += base * (r[a] + r_sum);
                    }
                } else {
                    for node in nodes {
                        state.rhs[node as usize] += q * area / 3.0;
                    }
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
                    if axisymmetric && r_sum <= 1e-12 {
                        continue;
                    }
                    for node in nodes {
                        state.is_robin[node as usize] = true;
                    }
                    for a in 0..3 {
                        for b in 0..3 {
                            let m = if axisymmetric {
                                let tau_area = std::f64::consts::TAU * area;
                                if a == b {
                                    tau_area / 30.0 * (2.0 * r[a] + r_sum)
                                } else {
                                    tau_area / 60.0 * (r[a] + r[b] + r_sum)
                                }
                            } else if a == b {
                                area / 6.0
                            } else {
                                area / 12.0
                            };
                            state.triplets.push((nodes[a], nodes[b], hv * m));
                        }
                        let rhs_a = if axisymmetric {
                            hv * tv * std::f64::consts::TAU * area / 12.0 * (r[a] + r_sum)
                        } else {
                            hv * tv * area / 3.0
                        };
                        state.rhs[nodes[a] as usize] += rhs_a;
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

#[allow(clippy::too_many_arguments)]
fn apply_current_bc_face(
    current_bcs: &[ParsedCurrentBc],
    bid: u32,
    nodes: [u32; 3],
    pos: [glam::DVec3; 3],
    centroid: glam::DVec3,
    area: f64,
    axisymmetric: bool,
    params: &HashMap<String, f64>,
    state: &mut BoundaryAssemblyState<'_>,
) -> Result<(), String> {
    let r = [pos[0].x.max(0.0), pos[1].x.max(0.0), pos[2].x.max(0.0)];
    let r_sum = r[0] + r[1] + r[2];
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
                if axisymmetric {
                    let base = jn * std::f64::consts::TAU * area / 12.0;
                    for a in 0..3 {
                        state.rhs[nodes[a] as usize] += base * (r[a] + r_sum);
                    }
                } else {
                    for node in nodes {
                        state.rhs[node as usize] += jn * area / 3.0;
                    }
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
    axisymmetric: bool,
    params: &HashMap<String, f64>,
    state: &mut BoundaryAssemblyState<'_>,
) -> Result<(), String> {
    for face in &mesh.boundary_faces {
        let nodes = face.tri;
        let pos = [mesh.node_vec(nodes[0]), mesh.node_vec(nodes[1]), mesh.node_vec(nodes[2])];
        let cross = (pos[1] - pos[0]).cross(pos[2] - pos[0]);
        let n_len = cross.length();
        let area = n_len * 0.5;
        if area < 1e-26 || !area.is_finite() {
            continue;
        }
        // In 2D axisymmetric (r-z) slabs, ±Y faces are virtual extrusion planes, not physical boundaries.
        if axisymmetric && (cross.y.abs() / n_len) > 0.5 {
            continue;
        }
        let centroid = (pos[0] + pos[1] + pos[2]) / 3.0;
        let bid = face.boundary_id;
        match bcs {
            ParsedPhysicsBcs::Heat(list) => {
                apply_heat_bc_face(list, bid, nodes, pos, centroid, area, axisymmetric, params, state)?
            }
            ParsedPhysicsBcs::Electro(list) => apply_electro_bc_face(list, bid, nodes, pos, centroid, area, params, state)?,
            ParsedPhysicsBcs::Current(list) => {
                apply_current_bc_face(list, bid, nodes, pos, centroid, area, axisymmetric, params, state)?
            }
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

    let axisymmetric = project.physics.is_axisymmetric_active();
    let dom_k = assemble_volume_terms(
        mesh,
        features,
        params,
        kind,
        axisymmetric,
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
    assemble_boundary_terms(mesh, &parsed_bcs, axisymmetric, params, &mut bc_state)?;

    let mut coupled_edges: Vec<(u32, u32)> = Vec::new();
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        let explicit_bcs = collect_explicit_bc_boundaries(project, kind);
        assemble_identity_pairs_with_measure(
            mesh,
            &active_pairs,
            &explicit_bcs,
            &dom_k,
            1,
            kind.uses_heat(),
            axisymmetric,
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

    let solved = solve_linear_symmetric(
        project,
        &matrix,
        &sys.rhs,
        &sys.is_dirichlet,
        &sys.dir_value,
        tol,
        max_iter,
        cancel,
        progress,
    )?;
    let values = solved.x;
    let convergence = solved.convergence;
    let converged = solved.converged;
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
        linear_solver_used: Some(solved.solver_used.to_owned()),
        solver_diagnostic: solved.diagnostic,
    };
    Ok((result, stats, convergence))
}

#[allow(clippy::too_many_arguments)]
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
    solve_heat_nonlinear_picard_with_init(
        project, params, mesh, features, extra_tet_source, coeffs, None, cancel, progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_heat_nonlinear_picard_with_init(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    extra_tet_source: Option<&[f64]>,
    coeffs: &HashMap<usize, TempCoeffEntry>,
    init_t: Option<&[f64]>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let nl_cfg = &project.study.nonlinear;
    let max_nl = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let default_nl_tol = crate::model::NonlinearSolverConfig::default().rel_tol;
    let nl_tol = if (nl_cfg.rel_tol - default_nl_tol).abs() > 1e-15 {
        nl_cfg.rel_tol.clamp(1e-12, 1e-2)
    } else {
        expr::eval(&project.study.tolerance, params).unwrap_or(1e-6).clamp(1e-8, 1e-3)
    };
    let n_nodes = mesh.nodes.len();
    let (mut last_stats, mut t_cur, mut total_iters) =
        if let Some(t0) = init_t.filter(|v| v.len() == n_nodes) {
            (SolveStats::default(), t0.to_vec(), 0usize)
        } else {
            let ws_params = newton::warm_start_params(params, true);
            let (tr, ts, _) = solve_single_steady(
                project, &ws_params, mesh, features, PhysicsKind::HeatTransfer, extra_tet_source, None, cancel, &mut |_, _, _| {},
            )?;
            let it = ts.iterations;
            (ts, tr.values, it)
        };
    let t_res;
    let mut nl_conv = Vec::new();
    let mut converged = false;

    for iter in 1..=max_nl {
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
    last_stats.max_iterations = max_nl as u32;
    last_stats.final_rel_residual = nl_conv.last().map(|c| c.rel_residual).unwrap_or(0.0);
    if !converged && last_stats.solver_diagnostic.is_none() {
        last_stats.solver_diagnostic = Some(format!(
            "非线性传热 Picard 在 {max_nl} 次迭代后未收敛（相对残差 {:.3e} > {:.3e}）",
            last_stats.final_rel_residual, nl_tol
        ));
    }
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
    solve_joule_nonlinear_picard_with_init(
        project, params, mesh, features, coeffs, None, cancel, progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_joule_nonlinear_picard_with_init(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    coeffs: &HashMap<usize, TempCoeffEntry>,
    init_vt: Option<(&[f64], &[f64])>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let nl_cfg = &project.study.nonlinear;
    let max_nl = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let default_nl_tol = crate::model::NonlinearSolverConfig::default().rel_tol;
    let nl_tol = if (nl_cfg.rel_tol - default_nl_tol).abs() > 1e-15 {
        nl_cfg.rel_tol.clamp(1e-12, 1e-2)
    } else {
        expr::eval(&project.study.tolerance, params).unwrap_or(1e-6).clamp(1e-8, 1e-3)
    };
    let n_nodes = mesh.nodes.len();
    let (mut v_res, mut v_stats, mut last_stats, mut t_cur, mut total_iters) =
        if let Some((v0, t0)) = init_vt.filter(|(v, t)| v.len() == n_nodes && t.len() == n_nodes) {
            let vr = FieldResult::from_values(v0.to_vec(), PhysicsKind::ElectricCurrents)?;
            (vr, SolveStats::default(), SolveStats::default(), t0.to_vec(), 0usize)
        } else {
            let ws_params = newton::warm_start_params(params, true);
            let (vr, vs, _) = solve_single_steady(
                project, &ws_params, mesh, features, PhysicsKind::ElectricCurrents, None, None, cancel, &mut |_, _, _| {},
            )?;
            let q0 = compute_joule_heating_per_tet(project, &ws_params, mesh, features, &vr.values, None)?;
            let (t0_res, ls, _) = solve_single_steady(
                project, &ws_params, mesh, features, PhysicsKind::HeatTransfer, Some(&q0), None, cancel, &mut |_, _, _| {},
            )?;
            let it = vs.iterations + ls.iterations;
            (vr, vs, ls, t0_res.values, it)
        };
    let use_newton_thermal = nl_cfg.kind == NonlinearSolverKind::DampedNewton
        && (has_nonlinear_coeffs(coeffs, PhysicsKind::HeatTransfer)
            || newton::heat_expr_has_temp_dependence(project, features));
    let mut nl_conv = Vec::new();
    let mut converged = false;

    for iter in 1..=max_nl {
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
        let (tr, ts, _) = if use_newton_thermal {
            newton::solve_heat_nonlinear_newton(
                project,
                params,
                mesh,
                features,
                Some(&q),
                coeffs,
                cancel,
                &mut |_, _, _| {},
            )?
        } else {
            solve_single_steady(
                project,
                params,
                mesh,
                features,
                PhysicsKind::HeatTransfer,
                Some(&q),
                Some((coeffs, &t_cur)),
                cancel,
                &mut |_, _, _| {},
            )?
        };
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
    last_stats.max_iterations = max_nl as u32;
    last_stats.final_rel_residual = nl_conv.last().map(|c| c.rel_residual).unwrap_or(0.0);
    if !converged && last_stats.solver_diagnostic.is_none() {
        last_stats.solver_diagnostic = Some(format!(
            "焦耳热分离式 Picard 在 {max_nl} 次迭代后未收敛（相对残差 {:.3e} > {:.3e}）",
            last_stats.final_rel_residual, nl_tol
        ));
    }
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
    solve_case_with_initial(project, params, mesh, features, None, None, cancel, progress)
}

/// Solve a single steady-state case with optional warm-start initial field and plastic history.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_case_with_initial(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    init: Option<&FieldResult>,
    plastic_history: Option<&mut Option<plasticity::PlasticHistory>>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let resolved_project = project.with_resolved_selection_bcs(mesh, params)?;
    let project = &resolved_project;
    let n_nodes = mesh.nodes.len();
    if project.physics.kind == PhysicsKind::LaminarFlow {
        let init_flow = init.and_then(|r| fluid::pack_flow_state(r, n_nodes));
        return fluid::solve_laminar_flow_steady_with_init(
            project,
            params,
            mesh,
            features,
            init_flow.as_deref(),
            cancel,
            progress,
        );
    }
    if project.physics.kind == PhysicsKind::ConjugateHeatTransfer {
        let init_flow = init.and_then(|r| fluid::pack_flow_state(r, n_nodes));
        let init_temp = init.and_then(|r| {
            r.temperature
                .as_deref()
                .filter(|t| t.len() == n_nodes)
                .map(|t| t.as_slice())
                .or_else(|| (r.values.len() == n_nodes && r.unit == "K").then_some(r.values.as_slice()))
        });
        return fluid::solve_conjugate_heat_steady_with_init(
            project,
            params,
            mesh,
            features,
            init_flow.as_deref(),
            init_temp,
            cancel,
            progress,
        );
    }
    if project.physics.kind == PhysicsKind::SolidMechanics {
        return solve_solid_steady_with_history(
            project,
            params,
            mesh,
            features,
            None,
            None,
            plastic_history,
            cancel,
            progress,
        );
    }
    if matches!(
        project.physics.kind,
        PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress
    ) {
        return solve_thermo_mechanical_steady_with_history(
            project, params, mesh, features, plastic_history, cancel, progress,
        );
    }
    let nl_coeffs = parse_temp_coeffs_for_kind(project, params, project.physics.kind)?;
    if project.physics.kind == PhysicsKind::JouleHeating {
        if project.study.nonlinear.coupling == CouplingStrategy::FullyCoupled {
            if project.study.nonlinear.kind != NonlinearSolverKind::DampedNewton {
                return Err(
                    "焦耳热全耦合求解 (FullyCoupled) 需要使用阻尼牛顿法 (DampedNewton)；请将非线性求解器切换为阻尼牛顿法，或将耦合策略切换为分离式 (Segregated)"
                        .to_owned(),
                );
            }
            let init_vt = init.and_then(|r| {
                let v0 = r.secondary_values.as_deref()?;
                if v0.len() == n_nodes && r.values.len() == n_nodes {
                    Some((v0.as_slice(), r.values.as_slice()))
                } else {
                    None
                }
            });
            return newton::solve_joule_fully_coupled_newton_with_init(
                project, params, mesh, features, &nl_coeffs, init_vt, cancel, progress,
            );
        }
        if has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::JouleHeating)
            || newton::joule_expr_has_temp_dependence(project, features)
        {
            let init_vt = init.and_then(|r| {
                let v0 = r.secondary_values.as_deref()?;
                if v0.len() == n_nodes && r.values.len() == n_nodes {
                    Some((v0.as_slice(), r.values.as_slice()))
                } else {
                    None
                }
            });
            return solve_joule_nonlinear_picard_with_init(
                project, params, mesh, features, &nl_coeffs, init_vt, cancel, progress,
            );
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
    if project.physics.kind == PhysicsKind::HeatTransfer
        && (has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::HeatTransfer)
            || newton::heat_expr_has_temp_dependence(project, features))
    {
        if project.study.nonlinear.kind == NonlinearSolverKind::DampedNewton {
            let init_t = init.and_then(|r| (r.values.len() == n_nodes).then_some(r.values.as_slice()));
            return newton::solve_heat_nonlinear_newton_with_init(
                project, params, mesh, features, None, &nl_coeffs, init_t, cancel, progress,
            );
        }
        let init_t = init.and_then(|r| (r.values.len() == n_nodes).then_some(r.values.as_slice()));
        return solve_heat_nonlinear_picard_with_init(
            project, params, mesh, features, None, &nl_coeffs, init_t, cancel, progress,
        );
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
pub use transient::solve_transient_cases;

pub(super) struct SymSolveResult {
    pub x: Vec<f64>,
    pub convergence: Vec<ConvergencePoint>,
    pub converged: bool,
    pub solver_used: &'static str,
    pub diagnostic: Option<String>,
}

pub(super) fn gmres_precond_solver_label(precond_label: &str) -> &'static str {
    match precond_label {
        "ILUT" => "GMRES(ILUT)",
        "ILU0" => "GMRES(ILU0)",
        _ => "GMRES(Jacobi)",
    }
}

pub(self) fn solve_linear_symmetric(
    project: &Project,
    a: &Csr,
    rhs: &[f64],
    is_dirichlet: &[bool],
    dir_value: &[f64],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<SymSolveResult, String> {
    let mut fallback_diag = None;
    match project.study.linear_solver {
        crate::model::LinearSolverKind::DirectLu => {
            let x = direct::solve_direct_lu(a, rhs, is_dirichlet, dir_value, cancel)
                .map_err(|e| e.to_string())?;
            let (res, rel) = compute_masked_residual(a, &x, rhs, is_dirichlet);
            progress(1, res, rel);
            return Ok(SymSolveResult {
                x,
                convergence: vec![ConvergencePoint {
                    iter: 1,
                    residual: res,
                    rel_residual: rel,
                }],
                converged: rel.is_finite() && rel <= tol,
                solver_used: "DirectLU",
                diagnostic: None,
            });
        }
        crate::model::LinearSolverKind::Gmres => {
            let (x, iters, res, true_rel, ok, precond_label) = solver::solve_gmres_dirichlet_reduced(
                a,
                rhs,
                is_dirichlet,
                dir_value,
                None,
                tol,
                max_iter as usize,
                cancel,
            )?;
            progress(iters.max(1), res, true_rel);
            let solver_used = gmres_precond_solver_label(precond_label);
            let diagnostic = if precond_label != "ILUT" {
                Some(format!("GMRES 预条件已自动降级为 {precond_label}"))
            } else {
                None
            };
            return Ok(SymSolveResult {
                x,
                convergence: vec![ConvergencePoint {
                    iter: iters.max(1),
                    residual: res,
                    rel_residual: true_rel,
                }],
                converged: ok,
                solver_used,
                diagnostic,
            });
        }
        crate::model::LinearSolverKind::DirectLdlt => {
            let x = direct::solve_direct_ldlt(a, rhs, is_dirichlet, dir_value, cancel)?;
            let (res, rel) = compute_masked_residual(a, &x, rhs, is_dirichlet);
            progress(1, res, rel);
            return Ok(SymSolveResult {
                x,
                convergence: vec![ConvergencePoint {
                    iter: 1,
                    residual: res,
                    rel_residual: rel,
                }],
                converged: rel.is_finite() && rel <= tol,
                solver_used: "DirectLDLT",
                diagnostic: None,
            });
        }
        crate::model::LinearSolverKind::Auto if a.n <= 2500 => {
            match direct::solve_direct_ldlt(a, rhs, is_dirichlet, dir_value, cancel) {
                Ok(x) => {
                    let (res, rel) = compute_masked_residual(a, &x, rhs, is_dirichlet);
                    progress(1, res, rel);
                    return Ok(SymSolveResult {
                        x,
                        convergence: vec![ConvergencePoint {
                            iter: 1,
                            residual: res,
                            rel_residual: rel,
                        }],
                        converged: rel.is_finite() && rel <= tol,
                        solver_used: "DirectLDLT",
                        diagnostic: None,
                    });
                }
                Err(e) => {
                    if e == CANCELLED_MSG {
                        return Err(e);
                    }
                    fallback_diag = Some(format!("Auto 模式 DirectLDLT 回退至 CG：{e}"));
                }
            }
        }
        crate::model::LinearSolverKind::Auto | crate::model::LinearSolverKind::IterativeCg => {}
    }
    let (x, convergence, converged) =
        solve_cg(a, rhs, is_dirichlet, dir_value, tol, max_iter, cancel, progress)?;
    Ok(SymSolveResult {
        x,
        convergence,
        converged,
        solver_used: "CG",
        diagnostic: fallback_diag,
    })
}

pub(self) fn compute_masked_residual(
    a: &Csr,
    x: &[f64],
    rhs: &[f64],
    is_dirichlet: &[bool],
) -> (f64, f64) {
    let mut ax = vec![0.0; a.n];
    a.matvec(x, &mut ax);
    let mut r_sq = 0.0;
    let mut b_sq = 0.0;
    for i in 0..a.n {
        if !is_dirichlet[i] {
            let ri = rhs[i] - ax[i];
            r_sq += ri * ri;
            b_sq += rhs[i] * rhs[i];
        }
    }
    let res = r_sq.sqrt();
    let rel = res / b_sq.sqrt().max(1e-30);
    (res, rel)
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
    assemble_identity_pairs_with_measure(
        mesh,
        pairs,
        explicit_bcs,
        dom_k,
        dof_stride,
        is_thermal,
        false,
        params,
        triplets,
        coupled_edges,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_identity_pairs_with_measure(
    mesh: &MeshData,
    pairs: &[crate::model::IdentityPair],
    explicit_bcs: &std::collections::HashSet<u32>,
    dom_k: &[f64],
    dof_stride: u32,
    is_thermal: bool,
    axisymmetric: bool,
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
                    let n_vec = [st.outward.x, st.outward.y, st.outward.z];
                    // Degree-3 4-point Dunavant rule for axisymmetric r(ξ) N_a N_b; degree-2 3-point for Cartesian.
                    const TRI_Q4_AXI: [([f64; 3], f64); 4] = [
                        ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], -27.0 / 48.0),
                        ([0.6, 0.2, 0.2], 25.0 / 48.0),
                        ([0.2, 0.6, 0.2], 25.0 / 48.0),
                        ([0.2, 0.2, 0.6], 25.0 / 48.0),
                    ];
                    const TRI_Q3_CART: [([f64; 3], f64); 3] = [
                        (TRI_Q[0], 1.0 / 3.0),
                        (TRI_Q[1], 1.0 / 3.0),
                        (TRI_Q[2], 1.0 / 3.0),
                    ];
                    let q_rule: &[([f64; 3], f64)] = if axisymmetric { &TRI_Q4_AXI } else { &TRI_Q3_CART };
                    for &(q, w_q) in q_rule {
                        let qp = v0 * q[0] + v1 * q[1] + v2 * q[2];
                        let Some(bs) = triangle_barycentric(qp, st.pts[0], st.pts[1], st.pts[2]) else {
                            continue;
                        };
                        let Some(bd) = triangle_barycentric(qp, dt.pts[0], dt.pts[1], dt.pts[2]) else {
                            continue;
                        };
                        let q_scale = if axisymmetric {
                            sub_area * w_q * eff_gamma * std::f64::consts::TAU * qp.x.max(0.0)
                        } else {
                            sub_area * w_q * eff_gamma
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
                                                    q_scale * ca * cb * nn,
                                                ));
                                            }
                                        }
                                    }
                                } else {
                                    for comp in 0..dof_stride {
                                        triplets.push((
                                            idx6[a] * dof_stride + comp,
                                            idx6[b] * dof_stride + comp,
                                            q_scale * ca * cb,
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
    if !project.study.steps.is_empty() {
        if project.study.kind == crate::model::StudyKind::Parametric {
            let _ = tx.send(SolverMsg::Failed {
                message: "多研究步串联暂不支持与外层参数扫描（Parametric）同时启用；请将全局研究类型切换为非参数扫描，或在具体稳态研究步内使用辅助延拓".to_owned(),
            });
            return;
        }
        if project.mesh.amr_enabled {
            let _ = tx.send(SolverMsg::Failed {
                message: "多研究步串联需要共享网格进行跨步场传递，当前不支持同时启用自适应网格加密（AMR）；请关闭 AMR 后重试".to_owned(),
            });
            return;
        }
        multistep::run_multi_step_study(&project, &params, initial_mesh.as_ref(), &tx, &cancel);
        return;
    }
    let mut cases: Vec<(Option<f64>, Vec<(String, f64)>, HashMap<String, f64>, String)> = Vec::new();
    if project.study.kind == crate::model::StudyKind::Transient {
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &params, "瞬态求解网格", initial_mesh.as_ref(), &tx) else {
            return;
        };
        let project = match project.with_resolved_selection_bcs(&mesh, &params) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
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
        let project = match project.with_resolved_selection_bcs(&mesh, &params) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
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
        let project = match project.with_resolved_selection_bcs(&mesh, &params) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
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
        let project = match project.with_resolved_selection_bcs(&mesh, &params) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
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
    if project.study.kind == crate::model::StudyKind::TopologyOptimization {
        let Some((features, mesh)) = prepare_mesh_for_study(&project, &params, "拓扑优化网格", initial_mesh.as_ref(), &tx) else {
            return;
        };
        let project = match project.with_resolved_selection_bcs(&mesh, &params) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
        };
        let max_opt = project.study.topo_max_iter.clamp(3, 100);
        match topology::solve_topology_optimization(
            &project,
            &params,
            &mesh,
            &features,
            &cancel,
            |iter, total, comp, vf, chg| {
                let _ = tx.send(SolverMsg::Progress {
                    case: 0,
                    case_count: 1,
                    iter,
                    max_iter: max_opt,
                    residual: comp,
                    rel_residual: chg,
                    param_value: Some(vf),
                });
                let _ = tx.send(SolverMsg::Log(format!(
                    "拓扑优化迭代 {iter}/{total}：柔度 c = {comp:.4e} J，体积分数 = {:.1}%，最大密度变化 = {chg:.4}",
                    vf * 100.0
                )));
            },
        ) {
            Ok(cases) => {
                for (idx, sol) in cases.iter().enumerate() {
                    let _ = tx.send(SolverMsg::CaseDone {
                        index: idx,
                        solution: sol.clone(),
                    });
                }
                let _ = tx.send(SolverMsg::Finished { cases: cases.len() });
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
            cases.push((None, Vec::new(), params.clone(), "稳态".to_owned()));
        }
        crate::model::StudyKind::Transient
        | crate::model::StudyKind::Eigenfrequency
        | crate::model::StudyKind::FrequencyDomain
        | crate::model::StudyKind::LinearBuckling
        | crate::model::StudyKind::TopologyOptimization => unreachable!(),
        crate::model::StudyKind::Parametric => {
            let combos = match expand_sweep_combinations(&project.study, &params) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
            };
            for tuple in combos {
                let label = format_param_tuple_label(&tuple);
                let (case_params, evals) =
                    crate::model::evaluate_project_parameters_with_overrides(&project, &tuple);
                if let Err(e) = crate::model::validate_sweep_param_evals(&project, &case_params, &evals, &label) {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
                let param_value = tuple.first().map(|(_, v)| *v);
                cases.push((param_value, tuple, case_params, label));
            }
        }
    }
    let outer_param_names: Vec<String> = cases
        .first()
        .map(|(_, pv, _, _)| pv.iter().map(|(k, _)| k.clone()).collect())
        .unwrap_or_default();
    if project.study.aux_sweep.enabled {
        if project.mesh.amr_enabled {
            let _ = tx.send(SolverMsg::Failed {
                message: "非线性辅助扫描（载荷延拓）需要在同一网格上传递热启动初值与塑性历史，当前不支持同时启用自适应网格加密（AMR）；请关闭 AMR 后重试".to_owned(),
            });
            return;
        }
        if let Err(e) = continuation::validate_auxiliary_sweep(&project, &params, &outer_param_names) {
            let _ = tx.send(SolverMsg::Failed { message: e });
            return;
        }
    }

    let total = cases.len();
    let mut emitted_cases = 0usize;
    for (idx, (param_value, param_values, case_params, case_label)) in cases.into_iter().enumerate() {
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
        if project.study.aux_sweep.enabled {
            let spec = match continuation::validate_auxiliary_sweep(
                &project,
                &case_params,
                &outer_param_names,
            ) {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
            };
            let mut log_cb = |msg: String| {
                let _ = tx.send(SolverMsg::Log(msg));
            };
            match continuation::run_auxiliary_continuation(
                &project,
                &param_values,
                &spec,
                &cur_mesh,
                &features,
                None,
                &cancel,
                &mut log_cb,
                &mut progress_cb,
            ) {
                Ok(mut step_outputs) => {
                    let features_arc = Arc::new(features);
                    let to_emit: Vec<continuation::ContinuationStepOutput> =
                        if spec.keep_intermediate_steps {
                            step_outputs
                        } else {
                            step_outputs.pop().into_iter().collect()
                        };
                    for step_out in to_emit {
                        let mut out_pv = param_values.clone();
                        out_pv.push((step_out.param_name.clone(), step_out.param_value));
                        let out_label = if param_values.is_empty() {
                            format!("{} = {}", step_out.param_name, fmt_num(step_out.param_value))
                        } else {
                            format!(
                                "{}, {} = {}",
                                case_label,
                                step_out.param_name,
                                fmt_num(step_out.param_value)
                            )
                        };
                        let out_pv_scalar = param_value.or(Some(step_out.param_value));
                        let solution = CaseSolution {
                            mesh: cur_mesh.clone(),
                            features: features_arc.clone(),
                            result: step_out.result,
                            stats: step_out.stats,
                            convergence: step_out.convergence,
                            param_value: out_pv_scalar,
                            param_values: out_pv,
                            physics: project.physics.kind,
                            case_label: out_label,
                            step_index: None,
                            step_label: None,
                        };
                        let _ = tx.send(SolverMsg::CaseDone {
                            index: emitted_cases,
                            solution: Arc::new(solution),
                        });
                        emitted_cases += 1;
                    }
                    continue;
                }
                Err(e) if e == CANCELLED_MSG => {
                    let _ = tx.send(SolverMsg::Cancelled);
                    return;
                }
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
            }
        }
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
                    param_values,
                    physics: project.physics.kind,
                    case_label,
                    step_index: None,
                    step_label: None,
                };
                let _ = tx.send(SolverMsg::CaseDone { index: emitted_cases, solution: Arc::new(solution) });
                emitted_cases += 1;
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
    let _ = tx.send(SolverMsg::Finished { cases: emitted_cases });
}



#[cfg(test)]
pub(crate) mod benchmarks;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod wave3_tests;
