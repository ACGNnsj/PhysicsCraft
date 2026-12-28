//! Zero-dependency 3D finite-element solver for steady heat transfer and
//! electrostatics using linear tetrahedra, CSR sparse matrices and a
//! Jacobi-preconditioned conjugate gradient solver.

use crate::expr::{self, Expr};
use crate::geometry::{resolve_features, ResolvedFeature};
use crate::mesh::{generate_mesh, point_to_triangle_barycentric, MeshData};
use crate::model::{
    evaluate_project_parameters, parse_sweep_values, ElectroBcKind, HeatBcKind, PhysicsKind, Project, EPS0,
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
    pub features: Vec<ResolvedFeature>,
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
    dot(a, a).sqrt()
}

fn solve_cg(
    a: &Csr,
    rhs: &[f64],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(Vec<f64>, Vec<ConvergencePoint>, bool), String> {
    let n = a.n;
    let mut x = vec![0.0f64; n];
    let mut r = rhs.to_vec();
    let b_norm = norm(rhs);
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

/// Solve one steady-state case on an existing mesh.
pub fn solve_case(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let kind = project.physics.kind;
    let n = mesh.nodes.len();
    if n == 0 || mesh.tets.is_empty() {
        return Err("网格为空，无法求解".to_owned());
    }
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let max_iter = project.study.max_iterations.clamp(10, 50_000);

    // Parse source expressions per domain.
    let mut source_asts: Vec<Expr> = Vec::with_capacity(features.len());
    for d in 0..features.len() {
        let src = project.domain_condition_expr(kind, d);
        source_asts.push(parse_ctx(src, &format!("域 {} 的{}", d + 1, kind.source_label()))?);
    }

    // Parse the active material property for each used material.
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
            PhysicsKind::HeatTransfer => (&mat.k, "导热系数 k"),
            PhysicsKind::Electrostatics => (&mat.eps_r, "相对介电常数 εr"),
        };
        let ast = parse_ctx(text, &format!("材料 '{}' 的{what}", mat.name))?;
        mat_asts.insert(mi, ast);
    }

    // Parse boundary conditions.
    let mut heat_bcs: Vec<ParsedHeatBc> = Vec::new();
    let mut electro_bcs: Vec<ParsedElectroBc> = Vec::new();
    match kind {
        PhysicsKind::HeatTransfer => {
            for bc in &project.physics.heat.boundaries {
                let ctx = format!("热边界条件 #{} (边界 {})", bc.id, bc.boundary);
                match bc.kind {
                    HeatBcKind::Temperature => heat_bcs.push(ParsedHeatBc::Temperature {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 温度"))?,
                    }),
                    HeatBcKind::HeatFlux => heat_bcs.push(ParsedHeatBc::HeatFlux {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 热通量"))?,
                    }),
                    HeatBcKind::Convection => heat_bcs.push(ParsedHeatBc::Convection {
                        boundary: bc.boundary,
                        h: parse_ctx(&bc.h, &format!("{ctx} 换热系数 h"))?,
                        t_inf: parse_ctx(&bc.t_inf, &format!("{ctx} 环境温度 T_inf"))?,
                    }),
                }
            }
        }
        PhysicsKind::Electrostatics => {
            for bc in &project.physics.electro.boundaries {
                let ctx = format!("静电边界条件 #{} (边界 {})", bc.id, bc.boundary);
                match bc.kind {
                    ElectroBcKind::Ground => electro_bcs.push(ParsedElectroBc::Ground { boundary: bc.boundary }),
                    ElectroBcKind::Potential => electro_bcs.push(ParsedElectroBc::Potential {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 电势"))?,
                    }),
                    ElectroBcKind::SurfaceCharge => electro_bcs.push(ParsedElectroBc::SurfaceCharge {
                        boundary: bc.boundary,
                        value: parse_ctx(&bc.value, &format!("{ctx} 表面电荷密度"))?,
                    }),
                }
            }
        }
    }

    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 16 + mesh.boundary_faces.len() * 9);
    let mut rhs = vec![0.0f64; n];
    let mut is_dirichlet = vec![false; n];
    let mut dir_value = vec![0.0f64; n];
    let mut has_robin = false;

    // Quadrature data for linear tetrahedra (4-point rule, exact for degree 2).
    const QA: f64 = 0.585_410_196_624_968_5;
    const QB: f64 = 0.138_196_601_125_010_5;
    let qpts = [
        [QA, QB, QB, QB],
        [QB, QA, QB, QB],
        [QB, QB, QA, QB],
        [QB, QB, QB, QA],
    ];

    // Track characteristic diffusivity per domain for identity-pair penalty scaling.
    let mut dom_diff_sum = vec![0.0f64; features.len().max(1)];
    let mut dom_diff_cnt = vec![0usize; features.len().max(1)];

    // Volume assembly.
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
        let det = j.determinant();
        let vol = det.abs() / 6.0;
        if vol < 1e-26 || !vol.is_finite() {
            continue;
        }
        let inv_t = j.inverse().transpose();
        let g1 = inv_t.x_axis;
        let g2 = inv_t.y_axis;
        let g3 = inv_t.z_axis;
        let g0 = -(g1 + g2 + g3);
        let grads = [g0, g1, g2, g3];

        let domain = mesh.tet_domain[ti] as usize;
        let feat = features
            .get(domain)
            .ok_or_else(|| format!("网格单元引用了不存在的域 {domain}"))?;
        let mat_ast = mat_asts
            .get(&feat.material)
            .ok_or_else(|| format!("域 {} 缺少材料属性", domain + 1))?;
        let centroid = (p[0] + p[1] + p[2] + p[3]) * 0.25;
        let raw = eval_spatial(mat_ast, params, centroid)
            .map_err(|e| format!("域 {} 材料属性求值失败: {e}", domain + 1))?;
        let coeff = match kind {
            PhysicsKind::HeatTransfer => raw,
            PhysicsKind::Electrostatics => raw * EPS0,
        };
        if !(coeff > 0.0) || !coeff.is_finite() {
            return Err(format!(
                "域 {} 的材料属性必须为正数（当前计算值 {raw:.4e}）",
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
        // Source term via 4-point quadrature.
        let src = source_asts
            .get(domain)
            .ok_or_else(|| format!("域 {} 缺少源项表达式", domain + 1))?;
        for bary in &qpts {
            let x = p[0] * bary[0] + p[1] * bary[1] + p[2] * bary[2] + p[3] * bary[3];
            let q = eval_spatial(src, params, x)
                .map_err(|e| format!("域 {} 的{}求值失败: {e}", domain + 1, kind.source_label()))?;
            if q != 0.0 {
                let w = vol * 0.25 * q;
                for a in 0..4 {
                    rhs[tet[a] as usize] += w * bary[a];
                }
            }
        }
    }

    // Boundary assembly.
    for face in &mesh.boundary_faces {
        let [ia, ib, ic] = face.tri;
        let pa = mesh.node_vec(ia);
        let pb = mesh.node_vec(ib);
        let pc = mesh.node_vec(ic);
        let area = (pb - pa).cross(pc - pa).length() * 0.5;
        if area < 1e-26 || !area.is_finite() {
            continue;
        }
        let centroid = (pa + pb + pc) / 3.0;
        let bid = face.boundary_id;
        match kind {
            PhysicsKind::HeatTransfer => {
                for bc in &heat_bcs {
                    match bc {
                        ParsedHeatBc::Temperature { boundary, value } if *boundary == bid => {
                            for (node, pos) in [(ia, pa), (ib, pb), (ic, pc)] {
                                let v = eval_spatial(value, params, pos)
                                    .map_err(|e| format!("固定温度边界 {bid} 求值失败: {e}"))?;
                                is_dirichlet[node as usize] = true;
                                dir_value[node as usize] = v;
                            }
                        }
                        ParsedHeatBc::HeatFlux { boundary, value } if *boundary == bid => {
                            let q = eval_spatial(value, params, centroid)
                                .map_err(|e| format!("热通量边界 {bid} 求值失败: {e}"))?;
                            for node in [ia, ib, ic] {
                                rhs[node as usize] += q * area / 3.0;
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
                                has_robin = true;
                                let nodes = [ia, ib, ic];
                                for a in 0..3 {
                                    for b in 0..3 {
                                        let m = if a == b { area / 6.0 } else { area / 12.0 };
                                        triplets.push((nodes[a], nodes[b], hv * m));
                                    }
                                    rhs[nodes[a] as usize] += hv * tv * area / 3.0;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            PhysicsKind::Electrostatics => {
                for bc in &electro_bcs {
                    match bc {
                        ParsedElectroBc::Ground { boundary } if *boundary == bid => {
                            for node in [ia, ib, ic] {
                                is_dirichlet[node as usize] = true;
                                dir_value[node as usize] = 0.0;
                            }
                        }
                        ParsedElectroBc::Potential { boundary, value } if *boundary == bid => {
                            for (node, pos) in [(ia, pa), (ib, pb), (ic, pc)] {
                                let v = eval_spatial(value, params, pos)
                                    .map_err(|e| format!("固定电势边界 {bid} 求值失败: {e}"))?;
                                is_dirichlet[node as usize] = true;
                                dir_value[node as usize] = v;
                            }
                        }
                        ParsedElectroBc::SurfaceCharge { boundary, value } if *boundary == bid => {
                            let sigma = eval_spatial(value, params, centroid)
                                .map_err(|e| format!("表面电荷边界 {bid} 求值失败: {e}"))?;
                            for node in [ia, ib, ic] {
                                rhs[node as usize] += sigma * area / 3.0;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Assembly Identity Pairs: enforce field continuity across enabled touching interfaces
    // via symmetric consistent mortar/penalty quadrature (works for both conforming and non-conforming meshes).
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        let mut explicit_bcs: std::collections::HashSet<u32> = std::collections::HashSet::new();
        match kind {
            PhysicsKind::HeatTransfer => {
                for bc in &project.physics.heat.boundaries {
                    explicit_bcs.insert(bc.boundary);
                }
            }
            PhysicsKind::Electrostatics => {
                for bc in &project.physics.electro.boundaries {
                    explicit_bcs.insert(bc.boundary);
                }
            }
        }
        let dom_k: Vec<f64> = dom_diff_sum
            .iter()
            .zip(&dom_diff_cnt)
            .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 1.0 })
            .collect();
        assemble_identity_pairs(mesh, &active_pairs, &explicit_bcs, &dom_k, &mut triplets);
    }

    let dirichlet_nodes = is_dirichlet.iter().filter(|b| **b).count();
    match kind {
        PhysicsKind::HeatTransfer => {
            if dirichlet_nodes == 0 && !has_robin {
                return Err(
                    "稳态传热问题缺少约束：请至少设置一个固定温度边界或对流换热边界条件。"
                        .to_owned(),
                );
            }
        }
        PhysicsKind::Electrostatics => {
            if dirichlet_nodes == 0 {
                return Err("静电场问题需要至少一个接地或固定电势边界条件。".to_owned());
            }
        }
    }

    let mut matrix = Csr::from_triplets(n, triplets)?;
    let nnz = matrix.values.len();
    matrix.apply_dirichlet(&is_dirichlet, &dir_value, &mut rhs);

    let (values, convergence, converged) = solve_cg(&matrix, &rhs, tol, max_iter, cancel, progress)?;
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

fn fmt_num(v: f64) -> String {
    if v.abs() >= 1e5 || (v.abs() > 0.0 && v.abs() < 1e-3) {
        format!("{v:.4e}")
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Run a stationary or single-parameter-sweep study on a background thread.
/// Enforce field continuity across enabled FormAssembly Identity Pairs using symmetric
/// consistent penalty quadrature on the touching interface triangles.
fn assemble_identity_pairs(
    mesh: &MeshData,
    pairs: &[crate::model::IdentityPair],
    explicit_bcs: &std::collections::HashSet<u32>,
    dom_k: &[f64],
    triplets: &mut Vec<(u32, u32, f64)>,
) {
    struct TriRec {
        nodes: [u32; 3],
        pts: [DVec3; 3],
        normal: DVec3,
        area: f64,
        mn: DVec3,
        mx: DVec3,
    }

    let build_tris = |dom: usize, bnds: &[u32]| -> Vec<TriRec> {
        let mut out = Vec::new();
        for f in &mesh.boundary_faces {
            if f.domain as usize != dom
                || !bnds.contains(&f.boundary_id)
                || explicit_bcs.contains(&f.boundary_id)
            {
                continue;
            }
            let p0 = mesh.node_vec(f.tri[0]);
            let p1 = mesh.node_vec(f.tri[1]);
            let p2 = mesh.node_vec(f.tri[2]);
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let cross = e1.cross(e2);
            let len2 = cross.length_squared();
            let scale2 = e1.length_squared() * e2.length_squared();
            if scale2 == 0.0 || len2 <= 1e-18 * scale2 {
                continue;
            }
            let len = len2.sqrt();
            out.push(TriRec {
                nodes: f.tri,
                pts: [p0, p1, p2],
                normal: cross / len,
                area: len * 0.5,
                mn: p0.min(p1).min(p2),
                mx: p0.max(p1).max(p2),
            });
        }
        out
    };

    // 3-point Gauss rule on triangle (edge midpoints, exact for degree 2).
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
        let tol = (h_avg * 1e-2).max(1e-6);
        let ka = dom_k.get(pair.domain_a).copied().unwrap_or(1.0);
        let kb = dom_k.get(pair.domain_b).copied().unwrap_or(1.0);
        let k_pair = (0.5 * (ka + kb)).max(1e-30);
        let gamma = 2.0e3 * k_pair / h_avg;

        let couple_one_way = |queries: &[TriRec], targets: &[TriRec], triplets: &mut Vec<(u32, u32, f64)>| {
            let pad = DVec3::splat(tol);
            let gmin = c_min - pad;
            let gmax = c_max + pad;
            let extent = (gmax - gmin).max(DVec3::splat(tol));
            let max_ext = extent.max_element();
            let base_n = (targets.len() as f64 / 4.0).cbrt().ceil().clamp(2.0, 24.0);
            let nx = ((extent.x / max_ext) * base_n).ceil().clamp(1.0, 24.0) as usize;
            let ny = ((extent.y / max_ext) * base_n).ceil().clamp(1.0, 24.0) as usize;
            let nz = ((extent.z / max_ext) * base_n).ceil().clamp(1.0, 24.0) as usize;
            let cell_range = |mn: DVec3, mx: DVec3| -> ((usize, usize), (usize, usize), (usize, usize)) {
                let axis_rng = |lo: f64, hi: f64, origin: f64, span: f64, n: usize| -> (usize, usize) {
                    let c0 = (((lo - origin) / span) * n as f64).floor() as isize;
                    let c1 = (((hi - origin) / span) * n as f64).floor() as isize;
                    (
                        c0.clamp(0, n as isize - 1) as usize,
                        c1.clamp(0, n as isize - 1) as usize,
                    )
                };
                (
                    axis_rng(mn.x, mx.x, gmin.x, extent.x, nx),
                    axis_rng(mn.y, mx.y, gmin.y, extent.y, ny),
                    axis_rng(mn.z, mx.z, gmin.z, extent.z, nz),
                )
            };
            let mut grid: Vec<Vec<usize>> = vec![Vec::new(); nx * ny * nz];
            for (ti, t) in targets.iter().enumerate() {
                let ((x0, x1), (y0, y1), (z0, z1)) = cell_range(t.mn - pad, t.mx + pad);
                for iz in z0..=z1 {
                    for iy in y0..=y1 {
                        for ix in x0..=x1 {
                            grid[(iz * ny + iy) * nx + ix].push(ti);
                        }
                    }
                }
            }
            for qt in queries {
                // Half-weight per direction so the two-way pass integrates once over the contact area.
                let w_q = 0.5 * qt.area / 3.0;
                for &bary_q in &TRI_Q {
                    let qp = qt.pts[0] * bary_q[0] + qt.pts[1] * bary_q[1] + qt.pts[2] * bary_q[2];
                    let ((x0, x1), (y0, y1), (z0, z1)) = cell_range(qp - pad, qp + pad);
                    let mut best: Option<(f64, usize, [f64; 3])> = None;
                    for iz in z0..=z1 {
                        for iy in y0..=y1 {
                            for ix in x0..=x1 {
                                for &ti in &grid[(iz * ny + iy) * nx + ix] {
                                    let tt = &targets[ti];
                                    if qt.normal.dot(tt.normal).abs() < 0.7 {
                                        continue;
                                    }
                                    if let Some((dist, bary_t)) = point_to_triangle_barycentric(
                                        qp, tt.pts[0], tt.pts[1], tt.pts[2], tol,
                                    ) {
                                        if best.map(|(bd, _, _)| dist < bd).unwrap_or(true) {
                                            best = Some((dist, ti, bary_t));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some((_, ti, bary_t)) = best {
                        let tt = &targets[ti];
                        let idx6 = [
                            qt.nodes[0], qt.nodes[1], qt.nodes[2],
                            tt.nodes[0], tt.nodes[1], tt.nodes[2],
                        ];
                        let c6 = [
                            bary_q[0], bary_q[1], bary_q[2],
                            -bary_t[0], -bary_t[1], -bary_t[2],
                        ];
                        let scale = w_q * gamma;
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
                                triplets.push((idx6[a], idx6[b], scale * ca * cb));
                            }
                        }
                    }
                }
            }
        };

        couple_one_way(&src_tris, &dst_tris, triplets);
        couple_one_way(&dst_tris, &src_tris, triplets);
    }
}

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
    match project.study.kind {
        crate::model::StudyKind::Stationary => {
            cases.push((None, params.clone(), "稳态".to_owned()));
        }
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
        let features = match resolve_features(&project, &case_params) {
            Ok(f) => f,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: format!("几何解析失败: {e}") });
                return;
            }
        };
        let mesh = match generate_mesh(&project, &case_params) {
            Ok(m) => m,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: format!("网格生成失败: {e}") });
                return;
            }
        };
        let _ = tx.send(SolverMsg::Log(format!(
            "网格：{} 节点，{} 四面体单元，{} 边界面（{:.1} ms）",
            mesh.nodes.len(),
            mesh.tets.len(),
            mesh.boundary_faces.len(),
            mesh.generation_ms
        )));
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
                    features,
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
}
