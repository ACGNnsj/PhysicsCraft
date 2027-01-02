//! Damped Newton-Raphson nonlinear solvers with Armijo backtracking line search
//! and analytical-first / finite-difference-fallback tangent Jacobians.
//! Pure Rust, zero unsafe, zero external crates.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;

use crate::expr::Expr;
use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{MaterialDef, PhysicsKind, Project};

use super::{
    apply_current_bc_face, apply_heat_bc_face, assemble_identity_pairs_with_measure,
    compute_joule_heating_per_tet, eval_spatial, parse_domain_sources_and_materials,
    parse_physics_bcs, solve_single_steady, validate_component_constraints,
    BoundaryAssemblyState, ConvergencePoint, Csr, FieldResult, ParsedPhysicsBcs, SolveStats,
    TempCoeffEntry, CANCELLED_MSG,
};

const TET_QUAD4: [[f64; 4]; 4] = {
    let a = 0.5854101966249685_f64;
    let b = 0.1381966011250105_f64;
    [
        [a, b, b, b],
        [b, a, b, b],
        [b, b, a, b],
        [b, b, b, a],
    ]
};

/// Return true if an expression string likely references the nodal temperature variable `T`.
pub(super) fn expr_uses_temp(src: &str) -> bool {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'T' {
            let prev_ok = i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let next_ok = i + 1 == bytes.len()
                || !(bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_');
            if prev_ok && next_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Evaluate a scalar expression at `(pos, T)`.
fn eval_spatial_t(
    ast: &Expr,
    params: &HashMap<String, f64>,
    pos: DVec3,
    t_val: f64,
    uses_t: bool,
) -> Result<f64, String> {
    if !uses_t {
        return eval_spatial(ast, params, pos);
    }
    let mut p = params.clone();
    p.insert("T".to_owned(), t_val);
    eval_spatial(ast, &p, pos)
}

/// Evaluate thermal conductivity `k(T)` and `dk/dT` (analytical for built-in `alpha_k`,
/// centered finite-difference fallback for arbitrary `T`-dependent expressions).
fn eval_k_and_deriv(
    ast: &Expr,
    uses_t: bool,
    coeff: Option<&TempCoeffEntry>,
    params: &HashMap<String, f64>,
    pos: DVec3,
    t_val: f64,
) -> Result<(f64, f64), String> {
    if uses_t {
        let k0 = eval_spatial_t(ast, params, pos, t_val, true)?;
        let h = (1e-6 * t_val.abs().max(1.0)).max(1e-6);
        let kp = eval_spatial_t(ast, params, pos, t_val + h, true)?;
        let km = eval_spatial_t(ast, params, pos, t_val - h, true)?;
        let mut k = k0.max(1e-9);
        let mut dk = (kp - km) / (2.0 * h);
        if let Some(c) = coeff {
            if c.alpha_k.abs() > 0.0 {
                let (kc, dkc) = MaterialDef::eval_k_and_dk(k, c.alpha_k, t_val, c.t_ref);
                let factor = kc / k;
                dk = dk * factor + dkc;
                k = kc;
            }
        }
        if !k.is_finite() || !dk.is_finite() {
            return Err(format!("导热系数 k(T) 计算得到非有限值: k={k}, dk/dT={dk}"));
        }
        return Ok((k, dk));
    }
    let k0 = eval_spatial(ast, params, pos)?;
    if k0 <= 0.0 || !k0.is_finite() {
        return Err(format!("导热系数必须为正有限值，当前为 {k0}"));
    }
    if let Some(c) = coeff {
        if c.alpha_k.abs() > 0.0 {
            return Ok(MaterialDef::eval_k_and_dk(k0, c.alpha_k, t_val, c.t_ref));
        }
    }
    Ok((k0, 0.0))
}

/// Evaluate electrical conductivity `sigma(T)` and `dsigma/dT`.
fn eval_sigma_and_deriv(
    ast: &Expr,
    uses_t: bool,
    coeff: Option<&TempCoeffEntry>,
    params: &HashMap<String, f64>,
    pos: DVec3,
    t_val: f64,
) -> Result<(f64, f64), String> {
    if uses_t {
        let s0 = eval_spatial_t(ast, params, pos, t_val, true)?;
        let h = (1e-6 * t_val.abs().max(1.0)).max(1e-6);
        let sp = eval_spatial_t(ast, params, pos, t_val + h, true)?;
        let sm = eval_spatial_t(ast, params, pos, t_val - h, true)?;
        let mut s = s0.max(1e-12);
        let mut ds = (sp - sm) / (2.0 * h);
        if let Some(c) = coeff {
            if c.alpha_sigma.abs() > 0.0 {
                let (sc, dsc) = MaterialDef::eval_sigma_and_dsigma(s, c.alpha_sigma, t_val, c.t_ref);
                let factor = sc / s;
                ds = ds * factor + dsc;
                s = sc;
            }
        }
        if !s.is_finite() || !ds.is_finite() {
            return Err(format!("电导率 σ(T) 计算得到非有限值: σ={s}, dσ/dT={ds}"));
        }
        return Ok((s, ds));
    }
    let s0 = eval_spatial(ast, params, pos)?;
    if s0 <= 0.0 || !s0.is_finite() {
        return Err(format!("电导率必须为正有限值，当前为 {s0}"));
    }
    if let Some(c) = coeff {
        if c.alpha_sigma.abs() > 0.0 {
            return Ok(MaterialDef::eval_sigma_and_dsigma(s0, c.alpha_sigma, t_val, c.t_ref));
        }
    }
    Ok((s0, 0.0))
}

/// Evaluate heat/current source `q(T)` and `dq/dT` (centered FD when `q` references `T`).
fn eval_source_and_deriv(
    ast: &Expr,
    uses_t: bool,
    params: &HashMap<String, f64>,
    pos: DVec3,
    t_val: f64,
) -> Result<(f64, f64), String> {
    if !uses_t {
        let q = eval_spatial(ast, params, pos)?;
        return Ok((q, 0.0));
    }
    let q0 = eval_spatial_t(ast, params, pos, t_val, true)?;
    let h = (1e-6 * t_val.abs().max(1.0)).max(1e-6);
    let qp = eval_spatial_t(ast, params, pos, t_val + h, true)?;
    let qm = eval_spatial_t(ast, params, pos, t_val - h, true)?;
    let dq = (qp - qm) / (2.0 * h);
    if !q0.is_finite() || !dq.is_finite() {
        return Err(format!("热源项 q(T) 计算得到非有限值: q={q0}, dq/dT={dq}"));
    }
    Ok((q0, dq))
}

/// Integrate volumetric source `q(x, T) * N_a` over a tetrahedron using 4-point Gauss quadrature
/// (matching `src/fem.rs`) and return `(nodal_load[4], nodal_dq_dt[4][4])`.
fn integrate_tet_source_4pt(
    tg: &TetGeom,
    ast: &Expr,
    uses_t: bool,
    params: &HashMap<String, f64>,
    t_vec: Option<&[f64]>,
    axisymmetric: bool,
    need_jac: bool,
) -> Result<([f64; 4], [[f64; 4]; 4]), String> {
    let mut load = [0.0f64; 4];
    let mut dload_dt = [[0.0f64; 4]; 4];
    for bary in &TET_QUAD4 {
        let x = tg.pts[0] * bary[0]
            + tg.pts[1] * bary[1]
            + tg.pts[2] * bary[2]
            + tg.pts[3] * bary[3];
        let t_gp = match t_vec {
            Some(tv) => {
                tv[tg.nodes[0] as usize] * bary[0]
                    + tv[tg.nodes[1] as usize] * bary[1]
                    + tv[tg.nodes[2] as usize] * bary[2]
                    + tv[tg.nodes[3] as usize] * bary[3]
            }
            None => 293.15,
        };
        let (q, dq_dt) = eval_source_and_deriv(ast, uses_t, params, x, t_gp)?;
        let q_weight = if axisymmetric {
            std::f64::consts::TAU * x.x.max(0.0)
        } else {
            1.0
        };
        let w = tg.vol * 0.25 * q_weight;
        if q != 0.0 {
            for a in 0..4 {
                load[a] += w * q * bary[a];
            }
        }
        if need_jac && uses_t && dq_dt != 0.0 {
            for a in 0..4 {
                for b in 0..4 {
                    dload_dt[a][b] += w * dq_dt * bary[a] * bary[b];
                }
            }
        }
    }
    Ok((load, dload_dt))
}

struct TetGeom {
    orig_ti: usize,
    nodes: [u32; 4],
    pts: [DVec3; 4],
    vol: f64,
    grads: [DVec3; 4],
    centroid: DVec3,
    domain: usize,
    mat_idx: usize,
    axi_scale: f64,
    /// Nodal volume weights for integrating element-constant source `q` (sums to `vol * axi_scale`).
    nodal_w: [f64; 4],
}

fn precompute_tets(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    axisymmetric: bool,
) -> Result<Vec<TetGeom>, String> {
    let mut out = Vec::with_capacity(mesh.tets.len());
    for (ti, &tet) in mesh.tets.iter().enumerate() {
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
        let centroid = (p[0] + p[1] + p[2] + p[3]) * 0.25;
        let domain = mesh.tet_domain[ti] as usize;
        let feat = features
            .get(domain)
            .ok_or_else(|| format!("网格单元引用了不存在的域 {domain}"))?;
        let axi_scale = if axisymmetric {
            std::f64::consts::TAU * centroid.x.max(1e-12)
        } else {
            1.0
        };
        let nodal_w = if axisymmetric {
            let r = [p[0].x.max(0.0), p[1].x.max(0.0), p[2].x.max(0.0), p[3].x.max(0.0)];
            let r_sum = r[0] + r[1] + r[2] + r[3];
            let base = std::f64::consts::TAU * vol / 20.0;
            [
                base * (r[0] + r_sum),
                base * (r[1] + r_sum),
                base * (r[2] + r_sum),
                base * (r[3] + r_sum),
            ]
        } else {
            [0.25 * vol; 4]
        };
        out.push(TetGeom {
            orig_ti: ti,
            nodes: tet,
            pts: p,
            vol,
            grads,
            centroid,
            domain,
            mat_idx: feat.material,
            axi_scale,
            nodal_w,
        });
    }
    Ok(out)
}

fn l2_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0f64;
    for &x in v {
        max_abs = max_abs.max(x.abs());
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let sum: f64 = v.iter().map(|&x| (x * inv) * (x * inv)).sum();
    max_abs * sum.sqrt()
}

struct ScalarBcData {
    triplets: Vec<(u32, u32, f64)>,
    rhs: Vec<f64>,
    is_dir: Vec<bool>,
    dir_val: Vec<f64>,
    is_robin: Vec<bool>,
    explicit_bnds: HashSet<u32>,
}

/// Assemble scalar boundary conditions (heat or electric currents), skipping virtual
/// extrusion ±Y faces in 2D axisymmetric slabs and validating component constraints.
fn assemble_scalar_bcs(
    project: &Project,
    kind: PhysicsKind,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    axisymmetric: bool,
    params: &HashMap<String, f64>,
) -> Result<ScalarBcData, String> {
    let n = mesh.nodes.len();
    let parsed = parse_physics_bcs(project, kind)?;
    let mut triplets = Vec::new();
    let mut rhs = vec![0.0f64; n];
    let mut is_dir = vec![false; n];
    let mut dir_val = vec![0.0f64; n];
    let mut is_robin = vec![false; n];
    {
        let mut st = BoundaryAssemblyState {
            triplets: &mut triplets,
            rhs: &mut rhs,
            is_dirichlet: &mut is_dir,
            dir_value: &mut dir_val,
            is_robin: &mut is_robin,
        };
        for face in &mesh.boundary_faces {
            let p0 = mesh.node_vec(face.tri[0]);
            let p1 = mesh.node_vec(face.tri[1]);
            let p2 = mesh.node_vec(face.tri[2]);
            let cross = (p1 - p0).cross(p2 - p0);
            let n_len = cross.length();
            let area = 0.5 * n_len;
            if area < 1e-26 || !area.is_finite() {
                continue;
            }
            if axisymmetric && (cross.y.abs() / n_len) > 0.5 {
                continue;
            }
            let centroid = (p0 + p1 + p2) / 3.0;
            match &parsed {
                ParsedPhysicsBcs::Heat(list) => apply_heat_bc_face(
                    list,
                    face.boundary_id,
                    face.tri,
                    [p0, p1, p2],
                    centroid,
                    area,
                    axisymmetric,
                    params,
                    &mut st,
                )?,
                ParsedPhysicsBcs::Current(list) => apply_current_bc_face(
                    list,
                    face.boundary_id,
                    face.tri,
                    [p0, p1, p2],
                    centroid,
                    area,
                    axisymmetric,
                    params,
                    &mut st,
                )?,
                _ => return Err(format!("内部错误：不支持的标量牛顿边界类型 {kind:?}")),
            }
        }
    }
    let explicit_bnds: HashSet<u32> = match kind {
        PhysicsKind::HeatTransfer => project.physics.heat.boundaries.iter().map(|b| b.boundary).collect(),
        PhysicsKind::ElectricCurrents => {
            project.physics.current.boundaries.iter().map(|b| b.boundary).collect()
        }
        _ => HashSet::new(),
    };
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    let mut coupled_edges = Vec::new();
    if !active_pairs.is_empty() {
        let unit_k = vec![1.0f64; features.len().max(1)];
        let mut dummy_trip = Vec::new();
        assemble_identity_pairs_with_measure(
            mesh,
            &active_pairs,
            &explicit_bnds,
            &unit_k,
            1,
            kind == PhysicsKind::HeatTransfer,
            axisymmetric,
            params,
            &mut dummy_trip,
            &mut coupled_edges,
        )?;
    }
    match kind {
        PhysicsKind::HeatTransfer => {
            let constrained: Vec<bool> = is_dir.iter().zip(&is_robin).map(|(&d, &r)| d || r).collect();
            validate_component_constraints(
                n,
                &mesh.tets,
                &coupled_edges,
                &constrained,
                "稳态传热问题缺少约束：每个独立连通域至少需要设置一个固定温度边界或对流换热边界条件。",
            )?;
        }
        PhysicsKind::ElectricCurrents => {
            validate_component_constraints(
                n,
                &mesh.tets,
                &coupled_edges,
                &is_dir,
                "稳态电流场问题缺少约束：每个独立连通域至少需要设置一个接地或固定电势边界条件。",
            )?;
        }
        _ => {}
    }
    Ok(ScalarBcData {
        triplets,
        rhs,
        is_dir,
        dir_val,
        is_robin,
        explicit_bnds,
    })
}

/// Build parameter map for linear warm-start: injects reference `T = 293.15` when expressions
/// reference `T` and `T` is not already defined as a global parameter.
pub(super) fn warm_start_params(params: &HashMap<String, f64>, inject_t: bool) -> HashMap<String, f64> {
    let mut out = params.clone();
    if inject_t && !out.contains_key("T") {
        out.insert("T".to_owned(), 293.15);
    }
    out
}

/// Returns true if any material conductivity or domain heat source references `T`.
pub(super) fn heat_expr_has_temp_dependence(project: &Project, features: &[ResolvedFeature]) -> bool {
    for feat in features {
        if let Some(mat) = project.materials.get(feat.material) {
            if expr_uses_temp(&mat.k) {
                return true;
            }
        }
        let src = project.domain_condition_expr(PhysicsKind::HeatTransfer, feat.index);
        if expr_uses_temp(src) {
            return true;
        }
    }
    false
}

/// Returns true if any Joule heating material property (`k`, `sigma`) or source references `T`.
pub(super) fn joule_expr_has_temp_dependence(project: &Project, features: &[ResolvedFeature]) -> bool {
    if heat_expr_has_temp_dependence(project, features) {
        return true;
    }
    for feat in features {
        if let Some(mat) = project.materials.get(feat.material) {
            if expr_uses_temp(&mat.sigma) {
                return true;
            }
        }
        let src = project.domain_condition_expr(PhysicsKind::ElectricCurrents, feat.index);
        if expr_uses_temp(src) {
            return true;
        }
    }
    false
}

struct HeatNewtonCtx<'a> {
    mesh: &'a MeshData,
    features: &'a [ResolvedFeature],
    tets: &'a [TetGeom],
    params: &'a HashMap<String, f64>,
    mat_asts: &'a HashMap<usize, Expr>,
    k_uses_t: &'a HashMap<usize, bool>,
    source_asts: &'a [Expr],
    src_uses_t: &'a [bool],
    extra_tet_source: Option<&'a [f64]>,
    coeffs: &'a HashMap<usize, TempCoeffEntry>,
    bc: &'a ScalarBcData,
    active_pairs: &'a [crate::model::IdentityPair],
    axisymmetric: bool,
}

fn assemble_heat_newton_system(
    ctx: &HeatNewtonCtx<'_>,
    t_vec: &[f64],
    need_jac: bool,
) -> Result<(Vec<f64>, Option<Csr>, f64), String> {
    let n = ctx.mesh.nodes.len();
    let mut res = vec![0.0f64; n];
    let mut f_ref_sq = 0.0f64;
    let mut jac_triplets = if need_jac {
        Vec::with_capacity(ctx.tets.len() * 16 + ctx.bc.triplets.len())
    } else {
        Vec::new()
    };
    let mut dom_k_sum = vec![0.0f64; ctx.features.len()];
    let mut dom_k_cnt = vec![0usize; ctx.features.len()];

    for tg in ctx.tets {
        let te = 0.25
            * (t_vec[tg.nodes[0] as usize]
                + t_vec[tg.nodes[1] as usize]
                + t_vec[tg.nodes[2] as usize]
                + t_vec[tg.nodes[3] as usize]);
        let mat_ast = ctx
            .mat_asts
            .get(&tg.mat_idx)
            .ok_or_else(|| format!("域 {} 缺少材料属性", tg.domain + 1))?;
        let uses_kt = *ctx.k_uses_t.get(&tg.mat_idx).unwrap_or(&false);
        let (k_val, dk_dt) = eval_k_and_deriv(
            mat_ast,
            uses_kt,
            ctx.coeffs.get(&tg.mat_idx),
            ctx.params,
            tg.centroid,
            te,
        )?;
        if tg.domain < dom_k_sum.len() {
            dom_k_sum[tg.domain] += k_val;
            dom_k_cnt[tg.domain] += 1;
        }
        let grad_t = tg.grads[0] * t_vec[tg.nodes[0] as usize]
            + tg.grads[1] * t_vec[tg.nodes[1] as usize]
            + tg.grads[2] * t_vec[tg.nodes[2] as usize]
            + tg.grads[3] * t_vec[tg.nodes[3] as usize];
        let factor = k_val * tg.vol * tg.axi_scale;
        let dfactor = 0.25 * dk_dt * tg.vol * tg.axi_scale;

        let (q_load, dq_load) = integrate_tet_source_4pt(
            tg,
            &ctx.source_asts[tg.domain],
            ctx.src_uses_t[tg.domain],
            ctx.params,
            Some(t_vec),
            ctx.axisymmetric,
            need_jac,
        )?;
        let extra_q = ctx
            .extra_tet_source
            .and_then(|ex| ex.get(tg.orig_ti).copied())
            .unwrap_or(0.0);

        for a in 0..4 {
            let na = tg.nodes[a] as usize;
            let ga = tg.grads[a];
            let ga_dot_gt = ga.dot(grad_t);
            let fa = q_load[a] + tg.nodal_w[a] * extra_q;
            res[na] += factor * ga_dot_gt - fa;
            if !ctx.bc.is_dir[na] {
                f_ref_sq += fa * fa;
            }
            if need_jac {
                for b in 0..4 {
                    let val = factor * ga.dot(tg.grads[b]) + dfactor * ga_dot_gt - dq_load[a][b];
                    if val != 0.0 {
                        jac_triplets.push((tg.nodes[a], tg.nodes[b], val));
                    }
                }
            }
        }
    }

    for &(r, c, v) in &ctx.bc.triplets {
        res[r as usize] += v * t_vec[c as usize];
    }
    for i in 0..n {
        res[i] -= ctx.bc.rhs[i];
        if !ctx.bc.is_dir[i] {
            f_ref_sq += ctx.bc.rhs[i] * ctx.bc.rhs[i];
        }
    }
    if need_jac {
        jac_triplets.extend_from_slice(&ctx.bc.triplets);
    }

    if !ctx.active_pairs.is_empty() {
        let dom_k: Vec<f64> = dom_k_sum
            .iter()
            .zip(&dom_k_cnt)
            .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 1.0 })
            .collect();
        let mut pair_triplets = Vec::new();
        let mut coupled_edges = Vec::new();
        assemble_identity_pairs_with_measure(
            ctx.mesh,
            ctx.active_pairs,
            &ctx.bc.explicit_bnds,
            &dom_k,
            1,
            true,
            ctx.axisymmetric,
            ctx.params,
            &mut pair_triplets,
            &mut coupled_edges,
        )?;
        for &(r, c, v) in &pair_triplets {
            res[r as usize] += v * t_vec[c as usize];
        }
        if need_jac {
            jac_triplets.extend(pair_triplets);
        }
    }

    for i in 0..n {
        if ctx.bc.is_dir[i] {
            res[i] = 0.0;
        }
    }
    let jac = if need_jac {
        Some(Csr::from_triplets(n, jac_triplets)?)
    } else {
        None
    };
    Ok((res, jac, f_ref_sq.sqrt()))
}

/// Damped Newton-Raphson solver for nonlinear steady heat conduction with Armijo backtracking.
/// Uses analytical tangent Jacobians for built-in `alpha_k` temperature coefficients and
/// centered finite-difference tangent fallback for arbitrary `T`-dependent `k(T)` / `q(T)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_heat_nonlinear_newton(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    extra_tet_source: Option<&[f64]>,
    coeffs: &HashMap<usize, TempCoeffEntry>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    solve_heat_nonlinear_newton_with_init(
        project, params, mesh, features, extra_tet_source, coeffs, None, cancel, progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_heat_nonlinear_newton_with_init(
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
    let n = mesh.nodes.len();
    let nl_cfg = &project.study.nonlinear;
    let max_nl = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let nl_tol = nl_cfg.rel_tol.clamp(1e-12, 1e-2);
    let init_alpha = nl_cfg.initial_damping.clamp(1e-4, 1.0);
    let min_alpha = nl_cfg.min_damping.clamp(1e-8, init_alpha);
    let armijo_c = nl_cfg.armijo_c.clamp(1e-6, 0.5);
    let lin_tol = (nl_tol * 1e-2).clamp(1e-12, 1e-6);
    let max_lin_iter = project.study.max_iterations.clamp(100, 100_000) as usize;
    let axisymmetric = project.physics.is_axisymmetric_active();

    let tets = precompute_tets(mesh, features, axisymmetric)?;
    let (source_asts, mat_asts) =
        parse_domain_sources_and_materials(project, features, PhysicsKind::HeatTransfer)?;
    let k_uses_t: HashMap<usize, bool> = project
        .materials
        .iter()
        .enumerate()
        .map(|(idx, m)| (idx, expr_uses_temp(&m.k)))
        .collect();
    let src_uses_t: Vec<bool> = features
        .iter()
        .map(|f| expr_uses_temp(project.domain_condition_expr(PhysicsKind::HeatTransfer, f.index)))
        .collect();

    let bc = assemble_scalar_bcs(
        project,
        PhysicsKind::HeatTransfer,
        mesh,
        features,
        axisymmetric,
        params,
    )?;
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    let dir_count = bc.is_dir.iter().filter(|&&d| d).count();
    let zero_dir = vec![0.0f64; n];

    let has_t_expr = k_uses_t.values().any(|&v| v) || src_uses_t.iter().any(|&v| v);
    let warm_p = warm_start_params(params, has_t_expr);
    let mut t_cur = if let Some(t0) = init_t.filter(|v| v.len() == n) {
        t0.to_vec()
    } else {
        match solve_single_steady(
            project,
            &warm_p,
            mesh,
            features,
            PhysicsKind::HeatTransfer,
            extra_tet_source,
            None,
            cancel,
            &mut |_, _, _| {},
        ) {
            Ok((t0, _, _)) => t0.values,
            Err(e) if e == CANCELLED_MSG => return Err(e),
            Err(_) => vec![293.15; n],
        }
    };
    for i in 0..n {
        if bc.is_dir[i] {
            t_cur[i] = bc.dir_val[i];
        }
    }

    let ctx = HeatNewtonCtx {
        mesh,
        features,
        tets: &tets,
        params,
        mat_asts: &mat_asts,
        k_uses_t: &k_uses_t,
        source_asts: &source_asts,
        src_uses_t: &src_uses_t,
        extra_tet_source,
        coeffs,
        bc: &bc,
        active_pairs: &active_pairs,
        axisymmetric,
    };

    let mut nl_conv = Vec::new();
    let mut total_lin_iters = 0usize;
    let mut last_nnz = 0usize;
    let mut last_solver_used: Option<String> = None;
    let mut solver_diag: Option<String> = None;
    let mut converged = false;
    let mut init_res_norm = 0.0f64;
    let mut last_rel = 1.0f64;

    for iter in 1..=max_nl {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let (res, jac_opt, f_ref) = assemble_heat_newton_system(&ctx, &t_cur, true)?;
        let res_norm = l2_norm(&res);
        if iter == 1 {
            init_res_norm = res_norm.max(1e-30);
        }
        let scale = f_ref.max(init_res_norm).max(1e-12);
        let rel_res = res_norm / scale;
        last_rel = rel_res;
        nl_conv.push(ConvergencePoint {
            iter,
            residual: res_norm,
            rel_residual: rel_res,
        });
        progress(iter, res_norm, rel_res);

        if rel_res <= nl_tol {
            converged = true;
            break;
        }

        let j_mat = jac_opt.expect("tangent Jacobian requested");
        last_nnz = j_mat.values.len();
        let neg_r: Vec<f64> = res.iter().map(|&v| -v).collect();
        let solved = super::solver::solve_linear_nonsymmetric(
            project.study.linear_solver,
            &j_mat,
            &neg_r,
            Some(&bc.is_dir),
            Some(&zero_dir),
            None,
            lin_tol,
            max_lin_iter,
            cancel,
        )?;
        total_lin_iters += solved.iterations;
        last_solver_used = Some(solved.solver_used.to_owned());
        if solver_diag.is_none() {
            solver_diag = solved.diagnostic;
        }
        let dt = solved.x;
        if !solved.converged && solved.rel_residual > 1e-2 {
            solver_diag = Some(format!(
                "阻尼牛顿第 {iter} 步线性切线方程未收敛（求解器 {}，相对残差 {:.3e}）",
                solved.solver_used, solved.rel_residual
            ));
            converged = false;
            break;
        }

        let mut alpha = init_alpha;
        let mut accepted = false;
        let mut t_trial = vec![0.0f64; n];
        while alpha >= min_alpha {
            for i in 0..n {
                t_trial[i] = if bc.is_dir[i] {
                    bc.dir_val[i]
                } else {
                    t_cur[i] + alpha * dt[i]
                };
            }
            if let Ok((r_trial, _, f_ref_tr)) = assemble_heat_newton_system(&ctx, &t_trial, false) {
                let rn_trial = l2_norm(&r_trial);
                let rel_trial = rn_trial / f_ref_tr.max(init_res_norm).max(1e-12);
                if rn_trial.is_finite()
                    && (rn_trial <= (1.0 - armijo_c * alpha) * res_norm || rel_trial <= nl_tol)
                {
                    t_cur = t_trial;
                    last_rel = rel_trial;
                    if rel_trial <= nl_tol {
                        nl_conv.push(ConvergencePoint {
                            iter: iter + 1,
                            residual: rn_trial,
                            rel_residual: rel_trial,
                        });
                        progress(iter + 1, rn_trial, rel_trial);
                        converged = true;
                    }
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if converged {
            break;
        }
        if !accepted {
            solver_diag = Some(format!(
                "阻尼牛顿第 {iter} 步 Armijo 回溯线搜索阻尼跌破下限 (min_damping={min_alpha:.2e})，相对残差 {last_rel:.3e}"
            ));
            converged = false;
            break;
        }
    }

    if !converged && solver_diag.is_none() {
        solver_diag = Some(format!(
            "阻尼牛顿在达到最大迭代数 ({max_nl}) 后仍未收敛，最终相对残差 {last_rel:.3e} > 容差 {nl_tol:.3e}"
        ));
    }

    let t_res = FieldResult::from_values(t_cur, PhysicsKind::HeatTransfer)?;
    let stats = SolveStats {
        iterations: total_lin_iters.max(nl_conv.len()),
        final_rel_residual: last_rel,
        initial_residual: init_res_norm,
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof: n,
        nnz: last_nnz,
        dirichlet_nodes: dir_count,
        converged,
        max_iterations: max_nl as u32,
        external: false,
        linear_solver_used: last_solver_used,
        solver_diagnostic: solver_diag,
    };
    Ok((t_res, stats, nl_conv))
}

struct JouleNewtonCtx<'a> {
    mesh: &'a MeshData,
    features: &'a [ResolvedFeature],
    tets: &'a [TetGeom],
    params: &'a HashMap<String, f64>,
    sigma_asts: &'a HashMap<usize, Expr>,
    k_asts: &'a HashMap<usize, Expr>,
    s_uses_t: &'a HashMap<usize, bool>,
    k_uses_t: &'a HashMap<usize, bool>,
    curr_src_asts: &'a [Expr],
    curr_src_uses_t: &'a [bool],
    heat_src_asts: &'a [Expr],
    heat_src_uses_t: &'a [bool],
    coeffs: &'a HashMap<usize, TempCoeffEntry>,
    bc_v: &'a ScalarBcData,
    bc_t: &'a ScalarBcData,
    is_dir_all: &'a [bool],
    active_pairs: &'a [crate::model::IdentityPair],
    axisymmetric: bool,
}

fn assemble_joule_newton_system(
    ctx: &JouleNewtonCtx<'_>,
    x: &[f64],
    need_jac: bool,
) -> Result<(Vec<f64>, Option<Csr>, f64, f64), String> {
    let n = ctx.mesh.nodes.len();
    let dof = 2 * n;
    let v_vec = &x[..n];
    let t_vec = &x[n..];
    let mut res = vec![0.0f64; dof];
    let mut ref_v_sq = 0.0f64;
    let mut ref_t_sq = 0.0f64;
    let mut jac_triplets = if need_jac {
        Vec::with_capacity(ctx.tets.len() * 64 + ctx.bc_v.triplets.len() + ctx.bc_t.triplets.len())
    } else {
        Vec::new()
    };
    let mut dom_s_sum = vec![0.0f64; ctx.features.len()];
    let mut dom_k_sum = vec![0.0f64; ctx.features.len()];
    let mut dom_cnt = vec![0usize; ctx.features.len()];

    for tg in ctx.tets {
        let te = 0.25
            * (t_vec[tg.nodes[0] as usize]
                + t_vec[tg.nodes[1] as usize]
                + t_vec[tg.nodes[2] as usize]
                + t_vec[tg.nodes[3] as usize]);
        let (sigma, dsigma_dt) = eval_sigma_and_deriv(
            ctx.sigma_asts
                .get(&tg.mat_idx)
                .ok_or_else(|| format!("域 {} 缺少电导率 σ", tg.domain + 1))?,
            *ctx.s_uses_t.get(&tg.mat_idx).unwrap_or(&false),
            ctx.coeffs.get(&tg.mat_idx),
            ctx.params,
            tg.centroid,
            te,
        )?;
        let (k_val, dk_dt) = eval_k_and_deriv(
            ctx.k_asts
                .get(&tg.mat_idx)
                .ok_or_else(|| format!("域 {} 缺少导热系数 k", tg.domain + 1))?,
            *ctx.k_uses_t.get(&tg.mat_idx).unwrap_or(&false),
            ctx.coeffs.get(&tg.mat_idx),
            ctx.params,
            tg.centroid,
            te,
        )?;
        if tg.domain < dom_cnt.len() {
            dom_s_sum[tg.domain] += sigma;
            dom_k_sum[tg.domain] += k_val;
            dom_cnt[tg.domain] += 1;
        }
        let grad_v = tg.grads[0] * v_vec[tg.nodes[0] as usize]
            + tg.grads[1] * v_vec[tg.nodes[1] as usize]
            + tg.grads[2] * v_vec[tg.nodes[2] as usize]
            + tg.grads[3] * v_vec[tg.nodes[3] as usize];
        let grad_t = tg.grads[0] * t_vec[tg.nodes[0] as usize]
            + tg.grads[1] * t_vec[tg.nodes[1] as usize]
            + tg.grads[2] * t_vec[tg.nodes[2] as usize]
            + tg.grads[3] * t_vec[tg.nodes[3] as usize];
        let gv2 = grad_v.length_squared();
        let q_joule = sigma * gv2;

        let (qv_load, dqv_load) = integrate_tet_source_4pt(
            tg,
            &ctx.curr_src_asts[tg.domain],
            ctx.curr_src_uses_t[tg.domain],
            ctx.params,
            Some(t_vec),
            ctx.axisymmetric,
            need_jac,
        )?;
        let (qh_load, dqh_load) = integrate_tet_source_4pt(
            tg,
            &ctx.heat_src_asts[tg.domain],
            ctx.heat_src_uses_t[tg.domain],
            ctx.params,
            Some(t_vec),
            ctx.axisymmetric,
            need_jac,
        )?;
        let s_fac = sigma * tg.vol * tg.axi_scale;
        let ds_fac = 0.25 * dsigma_dt * tg.vol * tg.axi_scale;
        let k_fac = k_val * tg.vol * tg.axi_scale;
        let dk_fac = 0.25 * dk_dt * tg.vol * tg.axi_scale;

        for a in 0..4 {
            let na = tg.nodes[a] as usize;
            let ga = tg.grads[a];
            let ga_dot_gv = ga.dot(grad_v);
            let ga_dot_gt = ga.dot(grad_t);
            let fv = qv_load[a];
            let ft = qh_load[a] + tg.nodal_w[a] * q_joule;
            res[na] += s_fac * ga_dot_gv - fv;
            res[n + na] += k_fac * ga_dot_gt - ft;
            if !ctx.bc_v.is_dir[na] {
                ref_v_sq += (s_fac * ga_dot_gv).abs().max(fv.abs()).powi(2);
            }
            if !ctx.bc_t.is_dir[na] {
                ref_t_sq += (k_fac * ga_dot_gt).abs().max(ft.abs()).powi(2);
            }
            if need_jac {
                let row_v = tg.nodes[a];
                let row_t = (n + na) as u32;
                let wa = tg.nodal_w[a];
                let dqj_dt = 0.25 * wa * dsigma_dt * gv2;
                for b in 0..4 {
                    let nb = tg.nodes[b];
                    let col_t = (n + nb as usize) as u32;
                    let gb = tg.grads[b];
                    let g_dot = ga.dot(gb);
                    let j_vv = s_fac * g_dot;
                    if j_vv != 0.0 {
                        jac_triplets.push((row_v, nb, j_vv));
                    }
                    let j_vt = ds_fac * ga_dot_gv - dqv_load[a][b];
                    if j_vt != 0.0 {
                        jac_triplets.push((row_v, col_t, j_vt));
                    }
                    let j_tv = -2.0 * sigma * wa * grad_v.dot(gb);
                    if j_tv != 0.0 {
                        jac_triplets.push((row_t, nb, j_tv));
                    }
                    let j_tt = k_fac * g_dot + dk_fac * ga_dot_gt - dqh_load[a][b] - dqj_dt;
                    if j_tt != 0.0 {
                        jac_triplets.push((row_t, col_t, j_tt));
                    }
                }
            }
        }
    }

    for &(r, c, v) in &ctx.bc_v.triplets {
        res[r as usize] += v * v_vec[c as usize];
    }
    for &(r, c, v) in &ctx.bc_t.triplets {
        res[n + r as usize] += v * t_vec[c as usize];
    }
    for i in 0..n {
        res[i] -= ctx.bc_v.rhs[i];
        res[n + i] -= ctx.bc_t.rhs[i];
        if !ctx.bc_v.is_dir[i] {
            ref_v_sq += ctx.bc_v.rhs[i] * ctx.bc_v.rhs[i];
        }
        if !ctx.bc_t.is_dir[i] {
            ref_t_sq += ctx.bc_t.rhs[i] * ctx.bc_t.rhs[i];
        }
    }
    if need_jac {
        jac_triplets.extend_from_slice(&ctx.bc_v.triplets);
        for &(r, c, v) in &ctx.bc_t.triplets {
            jac_triplets.push((r + n as u32, c + n as u32, v));
        }
    }

    if !ctx.active_pairs.is_empty() {
        let dom_s: Vec<f64> = dom_s_sum
            .iter()
            .zip(&dom_cnt)
            .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 1.0 })
            .collect();
        let dom_k: Vec<f64> = dom_k_sum
            .iter()
            .zip(&dom_cnt)
            .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 1.0 })
            .collect();
        let mut pv_trip = Vec::new();
        let mut pt_trip = Vec::new();
        let mut ce = Vec::new();
        assemble_identity_pairs_with_measure(
            ctx.mesh,
            ctx.active_pairs,
            &ctx.bc_v.explicit_bnds,
            &dom_s,
            1,
            false,
            ctx.axisymmetric,
            ctx.params,
            &mut pv_trip,
            &mut ce,
        )?;
        assemble_identity_pairs_with_measure(
            ctx.mesh,
            ctx.active_pairs,
            &ctx.bc_t.explicit_bnds,
            &dom_k,
            1,
            true,
            ctx.axisymmetric,
            ctx.params,
            &mut pt_trip,
            &mut ce,
        )?;
        for &(r, c, v) in &pv_trip {
            res[r as usize] += v * v_vec[c as usize];
        }
        for &(r, c, v) in &pt_trip {
            res[n + r as usize] += v * t_vec[c as usize];
        }
        if need_jac {
            jac_triplets.extend(pv_trip);
            for (r, c, v) in pt_trip {
                jac_triplets.push((r + n as u32, c + n as u32, v));
            }
        }
    }

    for i in 0..dof {
        if ctx.is_dir_all[i] {
            res[i] = 0.0;
        }
    }
    let jac = if need_jac {
        Some(Csr::from_triplets(dof, jac_triplets)?)
    } else {
        None
    };
    Ok((res, jac, ref_v_sq.sqrt(), ref_t_sq.sqrt()))
}

/// Monolithic fully-coupled Newton-Raphson solver for Joule Heating (`[V_0..V_{n-1}, T_0..T_{n-1}]`).
/// Assembles the exact 2N x 2N coupled block tangent Jacobian:
///   dR_V/dV = K_e(T),  dR_V/dT = (dK_e/dT) V
///   dR_T/dV = -dQ_joule/dV,  dR_T/dT = K_t(T) + (dK_t/dT) T - dQ_joule/dT
/// solved via `solve_linear_nonsymmetric` with Armijo backtracking line search.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_joule_fully_coupled_newton(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    coeffs: &HashMap<usize, TempCoeffEntry>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    solve_joule_fully_coupled_newton_with_init(
        project, params, mesh, features, coeffs, None, cancel, progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_joule_fully_coupled_newton_with_init(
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
    let n = mesh.nodes.len();
    let dof = 2 * n;
    let nl_cfg = &project.study.nonlinear;
    let max_nl = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let nl_tol = nl_cfg.rel_tol.clamp(1e-12, 1e-2);
    let init_alpha = nl_cfg.initial_damping.clamp(1e-4, 1.0);
    let min_alpha = nl_cfg.min_damping.clamp(1e-8, init_alpha);
    let armijo_c = nl_cfg.armijo_c.clamp(1e-6, 0.5);
    let lin_tol = (nl_tol * 1e-2).clamp(1e-12, 1e-6);
    let max_lin_iter = project.study.max_iterations.clamp(100, 100_000) as usize;
    let axisymmetric = project.physics.is_axisymmetric_active();

    let tets = precompute_tets(mesh, features, axisymmetric)?;
    let (curr_src_asts, sigma_asts) =
        parse_domain_sources_and_materials(project, features, PhysicsKind::ElectricCurrents)?;
    let (heat_src_asts, k_asts) =
        parse_domain_sources_and_materials(project, features, PhysicsKind::HeatTransfer)?;
    let s_uses_t: HashMap<usize, bool> = project
        .materials
        .iter()
        .enumerate()
        .map(|(i, m)| (i, expr_uses_temp(&m.sigma)))
        .collect();
    let k_uses_t: HashMap<usize, bool> = project
        .materials
        .iter()
        .enumerate()
        .map(|(i, m)| (i, expr_uses_temp(&m.k)))
        .collect();
    let curr_src_uses_t: Vec<bool> = features
        .iter()
        .map(|f| expr_uses_temp(project.domain_condition_expr(PhysicsKind::ElectricCurrents, f.index)))
        .collect();
    let heat_src_uses_t: Vec<bool> = features
        .iter()
        .map(|f| expr_uses_temp(project.domain_condition_expr(PhysicsKind::HeatTransfer, f.index)))
        .collect();

    let bc_v = assemble_scalar_bcs(
        project,
        PhysicsKind::ElectricCurrents,
        mesh,
        features,
        axisymmetric,
        params,
    )?;
    let bc_t = assemble_scalar_bcs(
        project,
        PhysicsKind::HeatTransfer,
        mesh,
        features,
        axisymmetric,
        params,
    )?;
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);

    let mut is_dir_all = vec![false; dof];
    let mut dir_val_all = vec![0.0f64; dof];
    for i in 0..n {
        is_dir_all[i] = bc_v.is_dir[i];
        dir_val_all[i] = bc_v.dir_val[i];
        is_dir_all[n + i] = bc_t.is_dir[i];
        dir_val_all[n + i] = bc_t.dir_val[i];
    }
    let dir_count = is_dir_all.iter().filter(|&&d| d).count();
    let zero_dir = vec![0.0f64; dof];

    let has_t_expr = s_uses_t.values().any(|&v| v)
        || k_uses_t.values().any(|&v| v)
        || curr_src_uses_t.iter().any(|&v| v)
        || heat_src_uses_t.iter().any(|&v| v);
    let warm_p = warm_start_params(params, has_t_expr);
    let mut state = vec![0.0f64; dof];
    let mut total_lin_iters = 0usize;
    if let Some((v0, t0)) = init_vt.filter(|(v, t)| v.len() == n && t.len() == n) {
        for i in 0..n {
            state[i] = if bc_v.is_dir[i] { bc_v.dir_val[i] } else { v0[i] };
            state[n + i] = if bc_t.is_dir[i] { bc_t.dir_val[i] } else { t0[i] };
        }
    } else {
    match solve_single_steady(
        project,
        &warm_p,
        mesh,
        features,
        PhysicsKind::ElectricCurrents,
        None,
        None,
        cancel,
        &mut |_, _, _| {},
    ) {
        Ok((v0_res, v0_stats, _)) => {
            total_lin_iters += v0_stats.iterations;
            let q0 = compute_joule_heating_per_tet(
                project,
                &warm_p,
                mesh,
                features,
                &v0_res.values,
                None,
            )?;
            match solve_single_steady(
                project,
                &warm_p,
                mesh,
                features,
                PhysicsKind::HeatTransfer,
                Some(&q0),
                None,
                cancel,
                &mut |_, _, _| {},
            ) {
                Ok((t0_res, t0_stats, _)) => {
                    total_lin_iters += t0_stats.iterations;
                    for i in 0..n {
                        state[i] = if bc_v.is_dir[i] { bc_v.dir_val[i] } else { v0_res.values[i] };
                        state[n + i] =
                            if bc_t.is_dir[i] { bc_t.dir_val[i] } else { t0_res.values[i] };
                    }
                }
                Err(e) if e == CANCELLED_MSG => return Err(e),
                Err(_) => {
                    for i in 0..n {
                        state[i] = if bc_v.is_dir[i] { bc_v.dir_val[i] } else { v0_res.values[i] };
                        state[n + i] = if bc_t.is_dir[i] { bc_t.dir_val[i] } else { 293.15 };
                    }
                }
            }
        }
        Err(e) if e == CANCELLED_MSG => return Err(e),
        Err(_) => {
            for i in 0..n {
                state[i] = if bc_v.is_dir[i] { bc_v.dir_val[i] } else { 0.0 };
                state[n + i] = if bc_t.is_dir[i] { bc_t.dir_val[i] } else { 293.15 };
            }
        }
    }
    }

    let ctx = JouleNewtonCtx {
        mesh,
        features,
        tets: &tets,
        params,
        sigma_asts: &sigma_asts,
        k_asts: &k_asts,
        s_uses_t: &s_uses_t,
        k_uses_t: &k_uses_t,
        curr_src_asts: &curr_src_asts,
        curr_src_uses_t: &curr_src_uses_t,
        heat_src_asts: &heat_src_asts,
        heat_src_uses_t: &heat_src_uses_t,
        coeffs,
        bc_v: &bc_v,
        bc_t: &bc_t,
        is_dir_all: &is_dir_all,
        active_pairs: &active_pairs,
        axisymmetric,
    };

    let mut nl_conv = Vec::new();
    let mut last_nnz = 0usize;
    let mut last_solver_used: Option<String> = None;
    let mut solver_diag: Option<String> = None;
    let mut converged = false;
    let mut scale_v = 1.0f64;
    let mut scale_t = 1.0f64;
    let mut init_res_norm = 0.0f64;
    let mut last_rel = 1.0f64;

    for iter in 1..=max_nl {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let (res, jac_opt, ref_v, ref_t) = assemble_joule_newton_system(&ctx, &state, true)?;
        let rv_norm = l2_norm(&res[..n]);
        let rt_norm = l2_norm(&res[n..]);
        if iter == 1 {
            scale_v = ref_v.max(rv_norm).max(1e-12);
            scale_t = ref_t.max(rt_norm).max(1e-12);
            init_res_norm = (rv_norm * rv_norm + rt_norm * rt_norm).sqrt().max(1e-30);
        }
        let rel_v = rv_norm / scale_v;
        let rel_t = rt_norm / scale_t;
        let rel_res = (rel_v * rel_v + rel_t * rel_t).sqrt();
        let raw_res = (rv_norm * rv_norm + rt_norm * rt_norm).sqrt();
        last_rel = rel_res;
        nl_conv.push(ConvergencePoint {
            iter,
            residual: raw_res,
            rel_residual: rel_res,
        });
        progress(iter, raw_res, rel_res);

        if rel_res <= nl_tol {
            converged = true;
            break;
        }

        let j_mat = jac_opt.expect("coupled tangent Jacobian requested");
        last_nnz = j_mat.values.len();
        let neg_r: Vec<f64> = res.iter().map(|&v| -v).collect();
        let solved = super::solver::solve_linear_nonsymmetric(
            project.study.linear_solver,
            &j_mat,
            &neg_r,
            Some(&is_dir_all),
            Some(&zero_dir),
            None,
            lin_tol,
            max_lin_iter,
            cancel,
        )?;
        total_lin_iters += solved.iterations;
        last_solver_used = Some(solved.solver_used.to_owned());
        if solver_diag.is_none() {
            solver_diag = solved.diagnostic;
        }
        let dx = solved.x;
        if !solved.converged && solved.rel_residual > 1e-2 {
            solver_diag = Some(format!(
                "焦耳热全耦合牛顿第 {iter} 步线性求解未收敛（求解器 {}，相对残差 {:.3e}）",
                solved.solver_used, solved.rel_residual
            ));
            converged = false;
            break;
        }

        let mut alpha = init_alpha;
        let mut accepted = false;
        let mut x_trial = vec![0.0f64; dof];
        while alpha >= min_alpha {
            for i in 0..dof {
                x_trial[i] = if is_dir_all[i] {
                    dir_val_all[i]
                } else {
                    state[i] + alpha * dx[i]
                };
            }
            if let Ok((r_tr, _, _, _)) = assemble_joule_newton_system(&ctx, &x_trial, false) {
                let rv_tr = l2_norm(&r_tr[..n]) / scale_v;
                let rt_tr = l2_norm(&r_tr[n..]) / scale_t;
                let rel_tr = (rv_tr * rv_tr + rt_tr * rt_tr).sqrt();
                if rel_tr.is_finite()
                    && (rel_tr <= (1.0 - armijo_c * alpha) * rel_res || rel_tr <= nl_tol)
                {
                    state = x_trial;
                    last_rel = rel_tr;
                    if rel_tr <= nl_tol {
                        let raw_tr = l2_norm(&r_tr);
                        nl_conv.push(ConvergencePoint {
                            iter: iter + 1,
                            residual: raw_tr,
                            rel_residual: rel_tr,
                        });
                        progress(iter + 1, raw_tr, rel_tr);
                        converged = true;
                    }
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if converged {
            break;
        }
        if !accepted {
            solver_diag = Some(format!(
                "焦耳热全耦合牛顿第 {iter} 步 Armijo 回溯阻尼跌破下限 (min_damping={min_alpha:.2e})，相对残差 {last_rel:.3e}"
            ));
            converged = false;
            break;
        }
    }

    if !converged && solver_diag.is_none() {
        solver_diag = Some(format!(
            "焦耳热全耦合牛顿在达到最大迭代数 ({max_nl}) 后仍未收敛，最终相对残差 {last_rel:.3e} > 容差 {nl_tol:.3e}"
        ));
    }

    let v_vals = state[..n].to_vec();
    let t_vals = state[n..].to_vec();
    let mut t_res = FieldResult::from_values(t_vals, PhysicsKind::JouleHeating)?;
    t_res.secondary_values = Some(Arc::new(v_vals));
    let stats = SolveStats {
        iterations: total_lin_iters.max(nl_conv.len()),
        final_rel_residual: last_rel,
        initial_residual: init_res_norm,
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof,
        nnz: last_nnz,
        dirichlet_nodes: dir_count,
        converged,
        max_iterations: max_nl as u32,
        external: false,
        linear_solver_used: last_solver_used,
        solver_diagnostic: solver_diag,
    };
    Ok((t_res, stats, nl_conv))
}

#[cfg(test)]
mod tests {
    use super::super::{generate_mesh, resolve_features, solve_case};
    use crate::model::{
        evaluate_project_parameters, CouplingStrategy, CurrentBc, CurrentBcKind, FluidBc,
        FluidBcKind, GeometryFeature, GeometryKind, HeatBc, HeatBcKind, LinearSolverKind,
        MeshPreset, NonlinearSolverKind, PhysicsKind, Project,
    };
    use std::sync::atomic::AtomicBool;

    fn make_box(wx: &str, wy: &str, wz: &str, physics: PhysicsKind, preset: MeshPreset) -> Project {
        let mut p = Project::blank();
        p.physics.kind = physics;
        p.mesh.preset = preset;
        p.geometry = vec![GeometryFeature {
            name: "Block".into(),
            kind: GeometryKind::Box {
                width: wx.into(),
                depth: wy.into(),
                height: wz.into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p
    }

    fn bnd_by_tag(mesh: &crate::mesh::MeshData, tag: &str) -> u32 {
        mesh.boundaries
            .iter()
            .find(|b| b.name.contains(tag))
            .map(|b| b.id)
            .unwrap_or_else(|| panic!("missing boundary with tag {tag}"))
    }

    fn heat_bc_temp(id: u32, bid: u32, val: &str) -> HeatBc {
        HeatBc {
            id,
            boundary: bid,
            kind: HeatBcKind::Temperature,
            value: val.into(),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        }
    }

    /// Exact Kirchhoff analytical solution for 1D slab with k(T) = k0 * (1 + alpha * (T - T_ref)).
    fn kirchhoff_exact_temp(xi: f64, l: f64, t0: f64, t1: f64, alpha: f64, t_ref: f64) -> f64 {
        let phi0 = (t0 - t_ref) + 0.5 * alpha * (t0 - t_ref).powi(2);
        let phi1 = (t1 - t_ref) + 0.5 * alpha * (t1 - t_ref).powi(2);
        let phi = phi0 + (phi1 - phi0) * (xi / l);
        let dt = (-1.0 + (1.0 + 2.0 * alpha * phi).sqrt()) / alpha;
        t_ref + dt
    }

    #[test]
    fn nonlinear_heat_damped_newton_matches_analytical_and_beats_picard() {
        let l = 0.20f64;
        let t0 = 300.0f64;
        let t1 = 500.0f64;
        let alpha_k = 0.015f64; // k increases 4x from 300 K to 500 K
        let t_ref = 300.0f64;

        let mut base = make_box("0.20", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
        base.materials[0].k = "20".into();
        base.materials[0].k_temp_coeff = format!("{alpha_k}");
        base.materials[0].ref_temp = format!("{t_ref}");
        base.physics.heat.domain_sources[0].expression = "0".into();
        base.study.linear_solver = LinearSolverKind::Auto;
        base.study.tolerance = "1e-9".into();

        let params = evaluate_project_parameters(&base).0;
        let features = resolve_features(&base, &params).unwrap();
        let mesh = generate_mesh(&base, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        base.physics.heat.boundaries = vec![
            heat_bc_temp(1, bx0, &format!("{t0}")),
            heat_bc_temp(2, bx1, &format!("{t1}")),
        ];

        let mut p_newton = base.clone();
        p_newton.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p_newton.study.nonlinear.rel_tol = 1e-8;
        p_newton.study.nonlinear.max_iterations = 25;

        let mut p_picard = base.clone();
        p_picard.study.nonlinear.kind = NonlinearSolverKind::Picard;
        p_picard.study.nonlinear.rel_tol = 1e-8;
        p_picard.study.nonlinear.max_iterations = 60;

        let cancel = AtomicBool::new(false);
        let (res_n, stats_n, conv_n) =
            solve_case(&p_newton, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let (res_p, stats_p, conv_p) =
            solve_case(&p_picard, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();

        assert!(stats_n.converged, "DampedNewton failed: {:?}", stats_n.solver_diagnostic);
        assert!(stats_p.converged, "Picard failed: {:?}", stats_p.solver_diagnostic);
        assert!(
            conv_n.len() < conv_p.len(),
            "Expected DampedNewton ({} nl iters) < Picard ({} nl iters)",
            conv_n.len(),
            conv_p.len()
        );

        let mut max_err = 0.0f64;
        for (i, pt) in mesh.nodes.iter().enumerate() {
            let te = kirchhoff_exact_temp(pt[0] + 0.5 * l, l, t0, t1, alpha_k, t_ref);
            let err = (res_n.values[i] - te).abs() / (t1 - t0);
            max_err = max_err.max(err);
        }
        eprintln!(
            "Kirchhoff NL heat (Coarser P1, 4x k(T)): Newton={} iters (max_rel_err={max_err:.4e}), Picard={} iters",
            conv_n.len(),
            conv_p.len()
        );
        assert!(
            max_err < 5e-3,
            "DampedNewton Kirchhoff max rel error {max_err:.4e} exceeds 5e-3"
        );
        // Cross-check Picard vs DampedNewton agreement
        let max_diff = res_n
            .values
            .iter()
            .zip(&res_p.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-3,
            "Newton vs Picard max diff {max_diff:.4e} too large"
        );
    }

    #[test]
    fn nonlinear_heat_arbitrary_expr_fd_tangent_fallback_converges() {
        let l = 0.20f64;
        let t0 = 300.0f64;
        let t1 = 450.0f64;
        let alpha = 0.01f64;
        let t_ref = 300.0f64;

        let mut p = make_box("0.20", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
        p.materials[0].k = format!("20 * (1 + {alpha} * (T - {t_ref}))");
        p.materials[0].k_temp_coeff = String::new(); // force FD tangent fallback
        p.physics.heat.domain_sources[0].expression = "0".into();
        p.study.linear_solver = LinearSolverKind::Auto;
        p.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p.study.nonlinear.rel_tol = 1e-8;
        p.study.nonlinear.max_iterations = 25;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.heat.boundaries = vec![
            heat_bc_temp(1, bx0, &format!("{t0}")),
            heat_bc_temp(2, bx1, &format!("{t1}")),
        ];

        let cancel = AtomicBool::new(false);
        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "FD-tangent Newton failed: {:?}", stats.solver_diagnostic);

        let mut max_err = 0.0f64;
        for (i, pt) in mesh.nodes.iter().enumerate() {
            let te = kirchhoff_exact_temp(pt[0] + 0.5 * l, l, t0, t1, alpha, t_ref);
            max_err = max_err.max((res.values[i] - te).abs() / (t1 - t0));
        }
        assert!(max_err < 1e-3, "FD-tangent Newton Kirchhoff error {max_err:.4e}");
    }

    #[test]
    fn joule_heating_fully_coupled_matches_segregated_and_converges_faster() {
        let mut base = make_box("0.10", "0.02", "0.02", PhysicsKind::JouleHeating, MeshPreset::Coarser);
        base.materials[0].k = "15".into();
        base.materials[0].sigma = "1e5".into();
        base.materials[0].sigma_temp_coeff = "0.015".into();
        base.materials[0].k_temp_coeff = "0.002".into();
        base.materials[0].ref_temp = "300".into();
        base.physics.heat.domain_sources[0].expression = "0".into();
        base.study.linear_solver = LinearSolverKind::Auto;
        base.study.tolerance = "1e-9".into();

        let params = evaluate_project_parameters(&base).0;
        let features = resolve_features(&base, &params).unwrap();
        let mesh = generate_mesh(&base, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        base.physics.heat.boundaries = vec![
            heat_bc_temp(1, bx0, "300"),
            heat_bc_temp(2, bx1, "300"),
        ];
        base.physics.current.boundaries = vec![
            CurrentBc {
                id: 3,
                boundary: bx0,
                kind: CurrentBcKind::Ground,
                value: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            CurrentBc {
                id: 4,
                boundary: bx1,
                kind: CurrentBcKind::Potential,
                value: "1.5".into(),
                selection: None,
                named_selection_id: None,
            },
        ];

        let mut p_coupled = base.clone();
        p_coupled.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
        p_coupled.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p_coupled.study.nonlinear.rel_tol = 1e-8;
        p_coupled.study.nonlinear.max_iterations = 25;

        let mut p_seg = base.clone();
        p_seg.study.nonlinear.coupling = CouplingStrategy::Segregated;
        p_seg.study.nonlinear.kind = NonlinearSolverKind::Picard;
        p_seg.study.nonlinear.rel_tol = 1e-8;
        p_seg.study.nonlinear.max_iterations = 60;

        let cancel = AtomicBool::new(false);
        let (res_c, stats_c, conv_c) =
            solve_case(&p_coupled, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let (res_s, stats_s, conv_s) =
            solve_case(&p_seg, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();

        assert!(stats_c.converged, "FullyCoupled Joule failed: {:?}", stats_c.solver_diagnostic);
        assert!(stats_s.converged, "Segregated Joule failed: {:?}", stats_s.solver_diagnostic);
        assert!(
            conv_c.len() <= conv_s.len(),
            "Expected FullyCoupled ({} iters) <= Segregated ({} iters)",
            conv_c.len(),
            conv_s.len()
        );

        let max_t_diff = res_c
            .values
            .iter()
            .zip(&res_s.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let t_span = res_c
            .values
            .iter()
            .fold(0.0f64, |acc, &v| acc.max((v - 300.0).abs()))
            .max(1.0);
        assert!(
            max_t_diff / t_span < 1e-3,
            "Joule T mismatch: max_diff={max_t_diff:.4e}, span={t_span:.4e}"
        );

        let v_c = res_c.secondary_values.as_ref().unwrap();
        let v_s = res_s.secondary_values.as_ref().unwrap();
        let max_v_diff = v_c
            .iter()
            .zip(v_s.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_v_diff < 1e-3, "Joule V mismatch: {max_v_diff:.4e}");
    }

    #[test]
    fn laminar_flow_and_cht_coupled_match_segregated() {
        let mut p = make_box("0.10", "0.04", "0.04", PhysicsKind::LaminarFlow, MeshPreset::ExtremelyCoarse);
        p.materials[0].rho = "1.0".into();
        p.materials[0].mu = "0.02".into();
        p.materials[0].k = "1.0".into();
        p.materials[0].cp = "100.0".into();
        p.study.linear_solver = LinearSolverKind::Auto;
        p.study.tolerance = "1e-8".into();

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.fluid.boundaries = vec![
            FluidBc {
                id: 1,
                boundary: bx0,
                kind: FluidBcKind::Inlet,
                velocity: ["0.2".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 2,
                boundary: bx1,
                kind: FluidBcKind::Outlet,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
        ];

        let cancel = AtomicBool::new(false);
        let mut p_fl_pic = p.clone();
        p_fl_pic.study.nonlinear.kind = NonlinearSolverKind::Picard;
        p_fl_pic.study.nonlinear.rel_tol = 1e-6;
        p_fl_pic.study.nonlinear.max_iterations = 30;
        let mut p_fl_newt = p.clone();
        p_fl_newt.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p_fl_newt.study.nonlinear.rel_tol = 1e-6;
        p_fl_newt.study.nonlinear.max_iterations = 25;

        let (rf_p, sf_p, _) =
            solve_case(&p_fl_pic, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let (rf_n, sf_n, _) =
            solve_case(&p_fl_newt, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(sf_p.converged, "Laminar Picard failed: {:?}", sf_p.solver_diagnostic);
        assert!(sf_n.converged, "Laminar DampedNewton failed: {:?}", sf_n.solver_diagnostic);
        let max_u_diff = rf_p
            .values
            .iter()
            .zip(&rf_n.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_u_diff < 1e-3,
            "Laminar flow Picard vs DampedNewton max |u| diff {max_u_diff:.4e}"
        );

        // CHT cross-check: Segregated vs FullyCoupled
        let mut p_cht = p.clone();
        p_cht.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p_cht.physics.heat.boundaries = vec![
            heat_bc_temp(3, bx0, "300"),
            heat_bc_temp(4, bx1, "350"),
        ];
        p_cht.physics.heat.domain_sources[0].expression = "0".into();

        let mut p_cht_seg = p_cht.clone();
        p_cht_seg.study.nonlinear.coupling = CouplingStrategy::Segregated;
        p_cht_seg.study.nonlinear.kind = NonlinearSolverKind::Picard;
        p_cht_seg.study.nonlinear.max_iterations = 25;

        let mut p_cht_fc = p_cht.clone();
        p_cht_fc.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
        p_cht_fc.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p_cht_fc.study.nonlinear.rel_tol = 1e-6;
        p_cht_fc.study.nonlinear.max_iterations = 25;

        let (rc_s, sc_s, _) =
            solve_case(&p_cht_seg, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let (rc_f, sc_f, _) =
            solve_case(&p_cht_fc, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(sc_s.converged, "CHT Segregated failed: {:?}", sc_s.solver_diagnostic);
        assert!(sc_f.converged, "CHT FullyCoupled failed: {:?}", sc_f.solver_diagnostic);

        let max_cht_t_diff = rc_s
            .values
            .iter()
            .zip(&rc_f.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_cht_t_diff < 1e-2,
            "CHT Segregated vs FullyCoupled max T diff {max_cht_t_diff:.4e}"
        );
    }

    #[test]
    fn nonlinear_heat_fail_closed_when_max_iterations_tiny() {
        let mut p = make_box("0.20", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
        p.materials[0].k = "20".into();
        p.materials[0].k_temp_coeff = "0.02".into();
        p.materials[0].ref_temp = "300".into();
        p.physics.heat.domain_sources[0].expression = "0".into();
        p.study.linear_solver = LinearSolverKind::Auto;
        p.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p.study.nonlinear.max_iterations = 1;
        p.study.nonlinear.rel_tol = 1e-12;
        p.study.nonlinear.initial_damping = 0.01; // force step too small to converge in 1 iter
        p.study.nonlinear.min_damping = 1e-4;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.heat.boundaries = vec![
            heat_bc_temp(1, bx0, "300"),
            heat_bc_temp(2, bx1, "600"),
        ];

        let cancel = AtomicBool::new(false);
        let (_, stats, _) =
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(!stats.converged, "expected fail-closed non-convergence");
        assert!(
            stats.solver_diagnostic.is_some(),
            "expected explicit solver_diagnostic on non-convergence"
        );
    }

    #[test]
    fn joule_fully_coupled_temp_expr_warm_start_and_strategy_guards() {
        let mut p = make_box("0.10", "0.02", "0.02", PhysicsKind::JouleHeating, MeshPreset::Coarser);
        p.materials[0].k = "100".into();
        p.materials[0].k_temp_coeff = "0".into();
        p.materials[0].sigma = "1e6 / (1 + 0.002 * (T - 293.15))".into();
        p.materials[0].sigma_temp_coeff = "0".into();
        p.physics.heat.domain_sources[0].expression = "0".into();
        p.study.linear_solver = LinearSolverKind::Auto;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.heat.boundaries = vec![
            heat_bc_temp(1, bx0, "300"),
            heat_bc_temp(2, bx1, "300"),
        ];
        p.physics.current.boundaries = vec![
            CurrentBc {
                id: 10,
                boundary: bx0,
                kind: CurrentBcKind::Ground,
                value: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            CurrentBc {
                id: 11,
                boundary: bx1,
                kind: CurrentBcKind::Potential,
                value: "1.5".into(),
                selection: None,
                named_selection_id: None,
            },
        ];

        let cancel = AtomicBool::new(false);

        // FullyCoupled + Picard must fail closed
        let mut p_bad = p.clone();
        p_bad.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
        p_bad.study.nonlinear.kind = NonlinearSolverKind::Picard;
        let err_fc_pic = solve_case(&p_bad, &params, &mesh, &features, &cancel, &mut |_, _, _| {})
            .expect_err("FullyCoupled + Picard must be rejected");
        assert!(err_fc_pic.contains("FullyCoupled"), "unexpected err: {err_fc_pic}");

        // FullyCoupled + DampedNewton must warm-start and converge with T-dependent sigma(T)
        let mut p_fc = p.clone();
        p_fc.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
        p_fc.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p_fc.study.nonlinear.rel_tol = 1e-6;
        p_fc.study.nonlinear.max_iterations = 25;
        let (r_fc, s_fc, _) =
            solve_case(&p_fc, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_fc.converged, "Joule FullyCoupled T-expr failed: {:?}", s_fc.solver_diagnostic);

        // Segregated + Picard must also handle T-dependent sigma(T) and match FullyCoupled
        let mut p_seg = p.clone();
        p_seg.study.nonlinear.coupling = CouplingStrategy::Segregated;
        p_seg.study.nonlinear.kind = NonlinearSolverKind::Picard;
        p_seg.study.nonlinear.rel_tol = 1e-6;
        p_seg.study.nonlinear.max_iterations = 25;
        let (r_seg, s_seg, _) =
            solve_case(&p_seg, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_seg.converged, "Joule Segregated T-expr failed: {:?}", s_seg.solver_diagnostic);
        let max_diff = r_fc
            .values
            .iter()
            .zip(&r_seg.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-2, "Joule T-expr FC vs Seg diff {max_diff:.4e}");

        // Transient + FullyCoupled must fail closed
        let mut p_tr = p_fc.clone();
        p_tr.study.kind = crate::model::StudyKind::Transient;
        p_tr.study.time_step = "0.05".into();
        p_tr.study.time_steps = 2;
        let mesh_arc = std::sync::Arc::new(mesh);
        let err_tr = crate::fem::solve_transient_cases(
            &p_tr,
            &params,
            &mesh_arc,
            &features,
            &cancel,
            |_, _, _| {},
            |_, _, _, _, _, _| {},
        )
        .expect_err("Transient + FullyCoupled must be rejected");
        assert!(err_tr.contains("Segregated"), "unexpected transient err: {err_tr}");
    }

    #[test]
    fn unconstrained_thermal_heat_and_cht_fail_closed() {
        let mut p = make_box("0.10", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
        p.materials[0].k = "20".into();
        p.materials[0].k_temp_coeff = "0.005".into();
        p.physics.heat.domain_sources[0].expression = "0".into();
        p.physics.heat.boundaries.clear();
        p.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);

        assert!(
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).is_err(),
            "unconstrained nonlinear heat must fail closed"
        );

        let mut p_cht = p.clone();
        p_cht.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p_cht.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
        p_cht.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        assert!(
            solve_case(&p_cht, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).is_err(),
            "unconstrained CHT FullyCoupled must fail closed"
        );

        p_cht.study.nonlinear.kind = NonlinearSolverKind::Picard;
        let err = solve_case(&p_cht, &params, &mesh, &features, &cancel, &mut |_, _, _| {})
            .expect_err("CHT FullyCoupled + Picard must be rejected");
        assert!(err.contains("FullyCoupled"), "unexpected CHT err: {err}");
    }

    #[test]
    fn cht_fully_coupled_closed_cavity_solid_zero_mu_and_noslip_interface() {
        let mut p = make_box("0.06", "0.04", "0.04", PhysicsKind::ConjugateHeatTransfer, MeshPreset::Coarser);
        // Domain 0: solid with mu = "0"; Domain 1: fluid cavity adjacent in +X
        let mut solid_mat = p.materials[0].clone();
        solid_mat.name = "SolidZeroMu".into();
        solid_mat.k = "50".into();
        solid_mat.rho = "2700".into();
        solid_mat.cp = "900".into();
        solid_mat.mu = "0".into();

        let mut fluid_mat = p.materials[0].clone();
        fluid_mat.name = "FluidOil".into();
        fluid_mat.k = "0.6".into();
        fluid_mat.rho = "1000".into();
        fluid_mat.cp = "4180".into();
        fluid_mat.mu = "0.05".into();

        p.materials = vec![solid_mat, fluid_mat];
        p.geometry[0].material = 0;
        p.geometry.push(GeometryFeature {
            name: "FluidBox".into(),
            kind: GeometryKind::Box {
                width: "0.06".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.06".into(), "0".into(), "0".into()],
            material: 1,
        });
        p.physics.fluid.fluid_domains = vec![1];
        let mut ds0 = p.physics.heat.domain_sources[0].clone();
        ds0.domain = 0;
        ds0.expression = "0".into();
        let mut ds1 = ds0.clone();
        ds1.domain = 1;
        p.physics.heat.domain_sources = vec![ds0, ds1];
        p.study.linear_solver = LinearSolverKind::Auto;
        p.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
        p.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p.study.nonlinear.rel_tol = 1e-5;
        p.study.nonlinear.max_iterations = 20;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();

        // Find outermost -X and +X boundaries via boundary face centroids; no Outlet pressure BC (closed cavity!)
        let mut bnd_x_sum: std::collections::HashMap<u32, (f64, usize)> = std::collections::HashMap::new();
        for f in &mesh.boundary_faces {
            let cx = (mesh.nodes[f.tri[0] as usize][0]
                + mesh.nodes[f.tri[1] as usize][0]
                + mesh.nodes[f.tri[2] as usize][0])
                / 3.0;
            let e = bnd_x_sum.entry(f.boundary_id).or_insert((0.0, 0));
            e.0 += cx;
            e.1 += 1;
        }
        let mut min_bx = (0u32, f64::INFINITY);
        let mut max_bx = (0u32, f64::NEG_INFINITY);
        let mut all_ext_bnds = Vec::new();
        for b in &mesh.boundaries {
            if b.name.contains("内部") || b.name.contains("界面") {
                continue;
            }
            all_ext_bnds.push(b.id);
            if let Some(&(sx, cnt)) = bnd_x_sum.get(&b.id) {
                let cx = sx / cnt as f64;
                if cx < min_bx.1 {
                    min_bx = (b.id, cx);
                }
                if cx > max_bx.1 {
                    max_bx = (b.id, cx);
                }
            }
        }
        p.physics.fluid.boundaries = all_ext_bnds
            .iter()
            .enumerate()
            .map(|(idx, &bid)| FluidBc {
                id: 20 + idx as u32,
                boundary: bid,
                kind: FluidBcKind::Wall,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            })
            .collect();
        p.physics.heat.boundaries = vec![
            heat_bc_temp(1, min_bx.0, "320"),
            heat_bc_temp(2, max_bx.0, "300"),
        ];

        let cancel = AtomicBool::new(false);
        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "Closed-cavity CHT FullyCoupled failed: {:?}", stats.solver_diagnostic);

        // Verify shared solid-fluid interface nodes have zero velocity (no-slip)
        let mut in_solid = vec![false; mesh.nodes.len()];
        let mut in_fluid = vec![false; mesh.nodes.len()];
        for (ti, t) in mesh.tets.iter().enumerate() {
            let d = mesh.tet_domain[ti] as usize;
            for &nid in t {
                if d == 1 {
                    in_fluid[nid as usize] = true;
                } else {
                    in_solid[nid as usize] = true;
                }
            }
        }
        let vel = res.velocity.as_ref().expect("CHT result must contain velocity");
        let mut shared_count = 0usize;
        for i in 0..mesh.nodes.len() {
            if in_solid[i] && in_fluid[i] {
                shared_count += 1;
                let v = vel[i];
                let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                assert!(speed < 1e-10, "interface node {i} must satisfy no-slip, got |u|={speed:.3e}");
            }
        }
        assert!(shared_count > 0, "expected shared solid-fluid interface nodes");
    }

    #[test]
    fn axisymmetric_heat_newton_excludes_virtual_y_faces_and_matches_picard() {
        let mut p = make_box("0.10", "0.01", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
        // Shift box center to x = 0.10 so r = x in [0.05, 0.15] for valid 2D axisymmetric slab
        p.geometry[0].position = ["0.10".into(), "0".into(), "0".into()];
        p.physics.heat.axisymmetric = true;
        p.materials[0].k = "25".into();
        p.materials[0].k_temp_coeff = "0.004".into();
        p.materials[0].ref_temp = "300".into();
        p.physics.heat.domain_sources[0].expression = "0".into();
        p.study.linear_solver = LinearSolverKind::Auto;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        let by0 = bnd_by_tag(&mesh, "-Y");
        let by1 = bnd_by_tag(&mesh, "+Y");
        // Put strong convection on virtual ±Y faces — both Picard and Newton must ignore ±Y!
        p.physics.heat.boundaries = vec![
            heat_bc_temp(1, bx0, "300"),
            heat_bc_temp(2, bx1, "400"),
            HeatBc {
                id: 3,
                boundary: by0,
                kind: HeatBcKind::Convection,
                value: "0".into(),
                h: "1e5".into(),
                t_inf: "100".into(),
                selection: None,
                named_selection_id: None,
            },
            HeatBc {
                id: 4,
                boundary: by1,
                kind: HeatBcKind::Convection,
                value: "0".into(),
                h: "1e5".into(),
                t_inf: "100".into(),
                selection: None,
                named_selection_id: None,
            },
        ];

        let cancel = AtomicBool::new(false);
        let mut p_pic = p.clone();
        p_pic.study.nonlinear.kind = NonlinearSolverKind::Picard;
        p_pic.study.nonlinear.rel_tol = 1e-7;
        p_pic.study.nonlinear.max_iterations = 30;
        let (r_pic, s_pic, _) =
            solve_case(&p_pic, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_pic.converged, "Axi Picard failed: {:?}", s_pic.solver_diagnostic);

        let mut p_newt = p.clone();
        p_newt.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p_newt.study.nonlinear.rel_tol = 1e-7;
        p_newt.study.nonlinear.max_iterations = 30;
        let (r_newt, s_newt, _) =
            solve_case(&p_newt, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_newt.converged, "Axi Newton failed: {:?}", s_newt.solver_diagnostic);

        let max_diff = r_pic
            .values
            .iter()
            .zip(&r_newt.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-3, "Axi Picard vs Newton diff {max_diff:.4e}");
        // Temperature must stay strictly between 300 and 400 (virtual ±Y convection to 100K excluded)
        let min_t = r_newt.values.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(min_t >= 299.9, "virtual ±Y face leaked into axisymmetric Newton: min_t={min_t}");
    }

    #[test]
    fn plasticity_max_iter_one_elastic_converges_cleanly() {
        use crate::model::{SolidBc, SolidBcKind};

        let mut p = make_box("0.10", "0.02", "0.02", PhysicsKind::SolidMechanics, MeshPreset::Coarser);
        p.materials[0].youngs_modulus = "200e9".into();
        p.materials[0].poisson_ratio = "0.3".into();
        p.materials[0].yield_stress = "250e6".into();
        p.materials[0].hardening_modulus = "2e9".into();
        p.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p.study.nonlinear.max_iterations = 1;
        p.study.nonlinear.rel_tol = 1e-6;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: bx0,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: bx1,
                kind: SolidBcKind::BoundaryLoad,
                values: ["1e6".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];

        let cancel = AtomicBool::new(false);
        let (_, stats, _) =
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "elastic step with max_iterations=1 must converge");
        assert!(
            stats.solver_diagnostic.is_none(),
            "converged plasticity step should not carry stale solver_diagnostic: {:?}",
            stats.solver_diagnostic
        );
    }

    #[test]
    fn transient_laminar_damped_newton_millimeter_scale_evolves() {
        // Millimeter-scale channel where weak-form residual norm is ~1e-8..1e-7 N:
        // init_res_norm must NOT clamp to 1.0 (which would falsely converge on iter 1 with u=0).
        let mut p = make_box("0.002", "0.001", "0.001", PhysicsKind::LaminarFlow, MeshPreset::Coarser);
        p.materials[0].rho = "1000".into();
        p.materials[0].mu = "0.001".into();
        p.study.kind = crate::model::StudyKind::Transient;
        p.study.time_step = "0.01".into();
        p.study.time_steps = 2;
        p.study.linear_solver = LinearSolverKind::Auto;
        p.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p.study.nonlinear.rel_tol = 1e-6;
        p.study.nonlinear.max_iterations = 20;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = std::sync::Arc::new(generate_mesh(&p, &params).unwrap());
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.fluid.boundaries = vec![
            FluidBc {
                id: 1,
                boundary: bx0,
                kind: FluidBcKind::Inlet,
                velocity: ["0.01".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 2,
                boundary: bx1,
                kind: FluidBcKind::Outlet,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
        ];

        let cancel = AtomicBool::new(false);
        let sols = crate::fem::solve_transient_cases(
            &p,
            &params,
            &mesh,
            &features,
            &cancel,
            |_, _, _| {},
            |_, _, _, _, _, _| {},
        )
        .unwrap();
        assert!(sols.len() >= 2, "expected initial + transient steps");
        let last = sols.last().unwrap();
        assert!(last.stats.converged, "micro-scale transient laminar Newton failed: {:?}", last.stats.solver_diagnostic);
        // Check that interior velocity nodes evolved away from 0
        let mut interior_max_u = 0.0f64;
        for (i, pt) in mesh.nodes.iter().enumerate() {
            if pt[0] > -0.0008 && pt[0] < 0.0008 && pt[1].abs() < 0.0004 && pt[2].abs() < 0.0004 {
                interior_max_u = interior_max_u.max(last.result.values[i]);
            }
        }
        assert!(
            interior_max_u > 1e-4,
            "millimeter-scale transient laminar flow stayed frozen at interior_max_u={interior_max_u:.3e}"
        );
    }

    #[test]
    fn joule_fully_coupled_temp_dependent_current_source_converges() {
        let mut p = make_box("0.10", "0.02", "0.02", PhysicsKind::JouleHeating, MeshPreset::Coarser);
        p.materials[0].k = "100".into();
        p.materials[0].k_temp_coeff = "0".into();
        p.materials[0].sigma = "1e5".into();
        p.materials[0].sigma_temp_coeff = "0".into();
        p.physics.heat.domain_sources[0].expression = "0".into();
        p.physics.current.domain_sources[0].expression = "1e3 * (T - 293.15)".into();
        p.study.linear_solver = LinearSolverKind::Auto;

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.heat.boundaries = vec![
            heat_bc_temp(1, bx0, "300"),
            heat_bc_temp(2, bx1, "320"),
        ];
        p.physics.current.boundaries = vec![
            CurrentBc {
                id: 10,
                boundary: bx0,
                kind: CurrentBcKind::Ground,
                value: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            CurrentBc {
                id: 11,
                boundary: bx1,
                kind: CurrentBcKind::Potential,
                value: "1.0".into(),
                selection: None,
                named_selection_id: None,
            },
        ];

        let cancel = AtomicBool::new(false);
        let mut p_fc = p.clone();
        p_fc.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
        p_fc.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
        p_fc.study.nonlinear.rel_tol = 1e-6;
        p_fc.study.nonlinear.max_iterations = 25;
        let (r_fc, s_fc, _) =
            solve_case(&p_fc, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_fc.converged, "Joule FC with T-dependent current source failed: {:?}", s_fc.solver_diagnostic);

        let mut p_seg = p.clone();
        p_seg.study.nonlinear.coupling = CouplingStrategy::Segregated;
        p_seg.study.nonlinear.kind = NonlinearSolverKind::Picard;
        p_seg.study.nonlinear.rel_tol = 1e-6;
        p_seg.study.nonlinear.max_iterations = 25;
        let (r_seg, s_seg, _) =
            solve_case(&p_seg, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_seg.converged, "Joule Seg with T-dependent current source failed: {:?}", s_seg.solver_diagnostic);

        let max_t_diff = r_fc
            .values
            .iter()
            .zip(&r_seg.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_t_diff < 1e-2, "T-dependent current source FC vs Seg T diff {max_t_diff:.4e}");
    }
}
