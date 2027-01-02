//! Damped Newton-Raphson nonlinear solvers with Armijo backtracking line search
//! and analytical-first / finite-difference-fallback tangent Jacobians.
//! Pure Rust, zero unsafe, zero external crates.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;

use crate::expr::{self, Expr};
use crate::geometry::ResolvedFeature;
use crate::mesh::{boundary_face_outward_normals, MeshData};
use crate::model::{MaterialDef, PhysicsKind, Project};

use super::fluid::apply_dirichlet_nonsym;
use super::{
    apply_current_bc_face, apply_heat_bc_face, assemble_identity_pairs, compute_joule_heating_per_tet,
    eval_spatial, parse_domain_sources_and_materials, parse_physics_bcs,
    parse_temp_coeffs_for_kind, solve_single_steady, BoundaryAssemblyState, ConvergencePoint, Csr,
    FieldResult, ParsedPhysicsBcs, SolveStats, TempCoeffEntry, CANCELLED_MSG,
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
    if !(k0 > 0.0) || !k0.is_finite() {
        return Err(format!("导热系数 k 必须为正数（当前 {k0:.4e}）"));
    }
    if let Some(c) = coeff {
        if c.alpha_k.abs() > 0.0 {
            return Ok(MaterialDef::eval_k_and_dk(k0, c.alpha_k, t_val, c.t_ref));
        }
    }
    Ok((k0, 0.0))
}

/// Evaluate electrical conductivity `sigma(T)` and `dsigma/dT` (analytical for built-in
/// `alpha_sigma`, centered finite-difference fallback for arbitrary `T`-dependent expressions).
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
        let mut s = s0.max(1e-18);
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
    if !(s0 > 0.0) || !s0.is_finite() {
        return Err(format!("电导率 σ 必须为正数（当前 {s0:.4e}）"));
    }
    if let Some(c) = coeff {
        if c.alpha_sigma.abs() > 0.0 {
            return Ok(MaterialDef::eval_sigma_and_dsigma(s0, c.alpha_sigma, t_val, c.t_ref));
        }
    }
    Ok((s0, 0.0))
}

/// Evaluate heat source `q(T)` and `dq/dT` (centered FD when `q` references `T`).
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

struct TetGeom {
    nodes: [u32; 4],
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
            nodes: tet,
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
    let start = Instant::now();
    let n = mesh.nodes.len();
    let nl_cfg = &project.study.nonlinear;
    let max_nl = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let nl_tol = nl_cfg.rel_tol.clamp(1e-12, 1e-2);
    let init_alpha = nl_cfg.initial_damping.clamp(1e-4, 1.0);
    let min_alpha = nl_cfg.min_damping.clamp(1e-8, init_alpha);
    let armijo_c = nl_cfg.armijo_c.clamp(1e-6, 0.5);
    let lin_tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-8)
        .clamp(1e-12, 1e-4)
        .min(nl_tol * 0.05);
    let max_lin_iter = project.study.max_iterations.clamp(200, 30_000) as usize;
    let axisymmetric = project.physics.is_axisymmetric_active();

    let tets = precompute_tets(mesh, features, axisymmetric)?;
    let (source_asts, mat_asts) =
        parse_domain_sources_and_materials(project, features, PhysicsKind::HeatTransfer)?;
    let mut k_uses_t: HashMap<usize, bool> = HashMap::new();
    for feat in features {
        let mi = feat.material;
        if let Some(mat) = project.materials.get(mi) {
            k_uses_t.insert(mi, expr_uses_temp(&mat.k));
        }
    }
    let src_uses_t: Vec<bool> = (0..features.len())
        .map(|d| expr_uses_temp(project.domain_condition_expr(PhysicsKind::HeatTransfer, d)))
        .collect();

    // Assemble boundary conditions (Dirichlet, HeatFlux, Convection) once.
    let ParsedPhysicsBcs::Heat(heat_bcs) = parse_physics_bcs(project, PhysicsKind::HeatTransfer)? else {
        return Err("内部错误：期望传热边界条件".to_owned());
    };
    let mut bc_triplets: Vec<(u32, u32, f64)> = Vec::new();
    let mut f_bc = vec![0.0f64; n];
    let mut is_dir = vec![false; n];
    let mut dir_val = vec![0.0f64; n];
    let mut is_robin = vec![false; n];
    let mut bc_state = BoundaryAssemblyState {
        triplets: &mut bc_triplets,
        rhs: &mut f_bc,
        is_dirichlet: &mut is_dir,
        dir_value: &mut dir_val,
        is_robin: &mut is_robin,
    };
    for face in &mesh.boundary_faces {
        let p0 = mesh.node_vec(face.tri[0]);
        let p1 = mesh.node_vec(face.tri[1]);
        let p2 = mesh.node_vec(face.tri[2]);
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        if area < 1e-24 {
            continue;
        }
        let centroid = (p0 + p1 + p2) / 3.0;
        apply_heat_bc_face(
            &heat_bcs,
            face.boundary_id,
            face.tri,
            [p0, p1, p2],
            centroid,
            area,
            axisymmetric,
            params,
            &mut bc_state,
        )?;
    }
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    let explicit_heat_bnds: std::collections::HashSet<u32> =
        project.physics.heat.boundaries.iter().map(|b| b.boundary).collect();
    let dir_count = is_dir.iter().filter(|&&d| d).count();
    let zero_dir = vec![0.0f64; n];

    // Linear warm start (T = T_ref or linear solve ignoring T-dependence).
    let mut t_cur = if let Ok((t0, _, _)) = solve_single_steady(
        project,
        params,
        mesh,
        features,
        PhysicsKind::HeatTransfer,
        extra_tet_source,
        None,
        cancel,
        &mut |_, _, _| {},
    ) {
        t0.values
    } else {
        vec![293.15; n]
    };
    for i in 0..n {
        if is_dir[i] {
            t_cur[i] = dir_val[i];
        }
    }

    let eval_residual = |t_vec: &[f64], need_jac: bool| -> Result<(Vec<f64>, Option<Csr>, f64), String> {
        let mut res = vec![0.0f64; n];
        let mut f_ref_sq = 0.0f64;
        let mut jac_triplets = if need_jac {
            Vec::with_capacity(tets.len() * 16 + bc_triplets.len())
        } else {
            Vec::new()
        };
        let mut dom_k_sum = vec![0.0f64; features.len()];
        let mut dom_k_cnt = vec![0usize; features.len()];

        for (ti, tg) in tets.iter().enumerate() {
            let te = 0.25
                * (t_vec[tg.nodes[0] as usize]
                    + t_vec[tg.nodes[1] as usize]
                    + t_vec[tg.nodes[2] as usize]
                    + t_vec[tg.nodes[3] as usize]);
            let mat_ast = mat_asts
                .get(&tg.mat_idx)
                .ok_or_else(|| format!("域 {} 缺少材料属性", tg.domain + 1))?;
            let uses_kt = *k_uses_t.get(&tg.mat_idx).unwrap_or(&false);
            let (k_val, dk_dt) = eval_k_and_deriv(
                mat_ast,
                uses_kt,
                coeffs.get(&tg.mat_idx),
                params,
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

            let src_ast = &source_asts[tg.domain];
            let (q_val, dq_dt) = eval_source_and_deriv(
                src_ast,
                src_uses_t[tg.domain],
                params,
                tg.centroid,
                te,
            )?;
            let extra_q = extra_tet_source.and_then(|ex| ex.get(ti).copied()).unwrap_or(0.0);
            let q_tot = q_val + extra_q;

            for a in 0..4 {
                let na = tg.nodes[a] as usize;
                let ga = tg.grads[a];
                let ga_dot_gt = ga.dot(grad_t);
                let fa = tg.nodal_w[a] * q_tot;
                let ka_t = factor * ga_dot_gt;
                res[na] += ka_t - fa;
                if !is_dir[na] {
                    f_ref_sq += fa * fa;
                }
                if need_jac {
                    let dfa = 0.25 * tg.nodal_w[a] * dq_dt;
                    for b in 0..4 {
                        let nb = tg.nodes[b];
                        let val = factor * ga.dot(tg.grads[b]) + dfactor * ga_dot_gt - dfa;
                        if val != 0.0 {
                            jac_triplets.push((tg.nodes[a], nb, val));
                        }
                    }
                }
            }
        }

        // Add Robin convection K_bc * T - F_bc
        for &(r, c, v) in &bc_triplets {
            res[r as usize] += v * t_vec[c as usize];
        }
        for i in 0..n {
            res[i] -= f_bc[i];
            if !is_dir[i] {
                f_ref_sq += f_bc[i] * f_bc[i];
            }
        }
        if need_jac {
            jac_triplets.extend_from_slice(&bc_triplets);
        }

        // Identity pair penalty continuity
        if !active_pairs.is_empty() {
            let dom_k: Vec<f64> = dom_k_sum
                .iter()
                .zip(&dom_k_cnt)
                .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 1.0 })
                .collect();
            let mut pair_triplets = Vec::new();
            let mut coupled_edges = Vec::new();
            assemble_identity_pairs(
                mesh,
                &active_pairs,
                &explicit_heat_bnds,
                &dom_k,
                1,
                axisymmetric,
                params,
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
            if is_dir[i] {
                res[i] = 0.0;
            }
        }
        let jac = if need_jac {
            Some(Csr::from_triplets(n, jac_triplets)?)
        } else {
            None
        };
        Ok((res, jac, f_ref_sq.sqrt()))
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
        let (res, jac_opt, f_ref) = eval_residual(&t_cur, true)?;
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

        let mut j_mat = jac_opt.expect("tangent Jacobian requested");
        last_nnz = j_mat.values.len();
        let mut neg_r: Vec<f64> = res.iter().map(|&v| -v).collect();
        apply_dirichlet_nonsym(&mut j_mat, &is_dir, &zero_dir, &mut neg_r);

        let solved = super::solver::solve_linear_nonsymmetric(
            project.study.linear_solver,
            &j_mat,
            &neg_r,
            None,
            None,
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

        // Armijo backtracking line search
        let mut alpha = init_alpha;
        let mut accepted = false;
        let mut t_trial = vec![0.0f64; n];
        while alpha >= min_alpha {
            for i in 0..n {
                t_trial[i] = if is_dir[i] {
                    dir_val[i]
                } else {
                    t_cur[i] + alpha * dt[i]
                };
            }
            let trial_eval = eval_residual(&t_trial, false);
            if let Ok((r_trial, _, f_ref_tr)) = trial_eval {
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
    let start = Instant::now();
    let n = mesh.nodes.len();
    let dof = 2 * n;
    let nl_cfg = &project.study.nonlinear;
    let max_nl = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let nl_tol = nl_cfg.rel_tol.clamp(1e-12, 1e-2);
    let init_alpha = nl_cfg.initial_damping.clamp(1e-4, 1.0);
    let min_alpha = nl_cfg.min_damping.clamp(1e-8, init_alpha);
    let armijo_c = nl_cfg.armijo_c.clamp(1e-6, 0.5);
    let lin_tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-8)
        .clamp(1e-12, 1e-4)
        .min(nl_tol * 0.05);
    let max_lin_iter = project.study.max_iterations.clamp(200, 30_000) as usize;
    let axisymmetric = project.physics.is_axisymmetric_active();

    let tets = precompute_tets(mesh, features, axisymmetric)?;
    let (heat_src_asts, k_asts) =
        parse_domain_sources_and_materials(project, features, PhysicsKind::HeatTransfer)?;
    let (curr_src_asts, sigma_asts) =
        parse_domain_sources_and_materials(project, features, PhysicsKind::ElectricCurrents)?;

    let mut k_uses_t: HashMap<usize, bool> = HashMap::new();
    let mut s_uses_t: HashMap<usize, bool> = HashMap::new();
    for feat in features {
        let mi = feat.material;
        if let Some(mat) = project.materials.get(mi) {
            k_uses_t.insert(mi, expr_uses_temp(&mat.k));
            s_uses_t.insert(mi, expr_uses_temp(&mat.sigma));
        }
    }
    let heat_src_uses_t: Vec<bool> = (0..features.len())
        .map(|d| expr_uses_temp(project.domain_condition_expr(PhysicsKind::HeatTransfer, d)))
        .collect();

    // Boundary conditions for V (ElectricCurrents) and T (HeatTransfer)
    let ParsedPhysicsBcs::Current(curr_bcs) =
        parse_physics_bcs(project, PhysicsKind::ElectricCurrents)?
    else {
        return Err("内部错误：期望电流边界条件".to_owned());
    };
    let mut cv_triplets: Vec<(u32, u32, f64)> = Vec::new();
    let mut f_v_bc = vec![0.0f64; n];
    let mut is_dir_v = vec![false; n];
    let mut dir_val_v = vec![0.0f64; n];
    let mut is_robin_v = vec![false; n];
    {
        let mut st = BoundaryAssemblyState {
            triplets: &mut cv_triplets,
            rhs: &mut f_v_bc,
            is_dirichlet: &mut is_dir_v,
            dir_value: &mut dir_val_v,
            is_robin: &mut is_robin_v,
        };
        for face in &mesh.boundary_faces {
            let p0 = mesh.node_vec(face.tri[0]);
            let p1 = mesh.node_vec(face.tri[1]);
            let p2 = mesh.node_vec(face.tri[2]);
            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
            if area < 1e-24 {
                continue;
            }
            let centroid = (p0 + p1 + p2) / 3.0;
            apply_current_bc_face(
                &curr_bcs,
                face.boundary_id,
                face.tri,
                [p0, p1, p2],
                centroid,
                area,
                axisymmetric,
                params,
                &mut st,
            )?;
        }
    }
    let ParsedPhysicsBcs::Heat(heat_bcs) = parse_physics_bcs(project, PhysicsKind::HeatTransfer)? else {
        return Err("内部错误：期望传热边界条件".to_owned());
    };
    let mut ht_triplets: Vec<(u32, u32, f64)> = Vec::new();
    let mut f_t_bc = vec![0.0f64; n];
    let mut is_dir_t = vec![false; n];
    let mut dir_val_t = vec![0.0f64; n];
    let mut is_robin_t = vec![false; n];
    {
        let mut st = BoundaryAssemblyState {
            triplets: &mut ht_triplets,
            rhs: &mut f_t_bc,
            is_dirichlet: &mut is_dir_t,
            dir_value: &mut dir_val_t,
            is_robin: &mut is_robin_t,
        };
        for face in &mesh.boundary_faces {
            let p0 = mesh.node_vec(face.tri[0]);
            let p1 = mesh.node_vec(face.tri[1]);
            let p2 = mesh.node_vec(face.tri[2]);
            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
            if area < 1e-24 {
                continue;
            }
            let centroid = (p0 + p1 + p2) / 3.0;
            apply_heat_bc_face(
                &heat_bcs,
                face.boundary_id,
                face.tri,
                [p0, p1, p2],
                centroid,
                area,
                axisymmetric,
                params,
                &mut st,
            )?;
        }
    }
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    let explicit_curr_bnds: std::collections::HashSet<u32> =
        project.physics.current.boundaries.iter().map(|b| b.boundary).collect();
    let explicit_heat_bnds: std::collections::HashSet<u32> =
        project.physics.heat.boundaries.iter().map(|b| b.boundary).collect();

    let mut is_dir_all = vec![false; dof];
    let mut dir_val_all = vec![0.0f64; dof];
    for i in 0..n {
        is_dir_all[i] = is_dir_v[i];
        dir_val_all[i] = dir_val_v[i];
        is_dir_all[n + i] = is_dir_t[i];
        dir_val_all[n + i] = dir_val_t[i];
    }
    let dir_count = is_dir_all.iter().filter(|&&d| d).count();
    let zero_dir = vec![0.0f64; dof];

    // Decoupled linear warm start for (V, T)
    let (v0_res, v0_stats, _) = solve_single_steady(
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
    let q0 = compute_joule_heating_per_tet(project, params, mesh, features, &v0_res.values, None)?;
    let (t0_res, t0_stats, _) = solve_single_steady(
        project,
        params,
        mesh,
        features,
        PhysicsKind::HeatTransfer,
        Some(&q0),
        None,
        cancel,
        &mut |_, _, _| {},
    )?;
    let mut state = vec![0.0f64; dof];
    for i in 0..n {
        state[i] = if is_dir_v[i] { dir_val_v[i] } else { v0_res.values[i] };
        state[n + i] = if is_dir_t[i] { dir_val_t[i] } else { t0_res.values[i] };
    }
    let mut total_lin_iters = v0_stats.iterations + t0_stats.iterations;

    let eval_system = |x: &[f64], need_jac: bool| -> Result<(Vec<f64>, Option<Csr>, f64, f64), String> {
        let v_vec = &x[..n];
        let t_vec = &x[n..];
        let mut res = vec![0.0f64; dof];
        let mut ref_v_sq = 0.0f64;
        let mut ref_t_sq = 0.0f64;
        let mut jac_triplets = if need_jac {
            Vec::with_capacity(tets.len() * 64 + cv_triplets.len() + ht_triplets.len())
        } else {
            Vec::new()
        };
        let mut dom_s_sum = vec![0.0f64; features.len()];
        let mut dom_k_sum = vec![0.0f64; features.len()];
        let mut dom_cnt = vec![0usize; features.len()];

        for tg in &tets {
            let te = 0.25
                * (t_vec[tg.nodes[0] as usize]
                    + t_vec[tg.nodes[1] as usize]
                    + t_vec[tg.nodes[2] as usize]
                    + t_vec[tg.nodes[3] as usize]);
            let (sigma, dsigma_dt) = eval_sigma_and_deriv(
                sigma_asts
                    .get(&tg.mat_idx)
                    .ok_or_else(|| format!("域 {} 缺少电导率 σ", tg.domain + 1))?,
                *s_uses_t.get(&tg.mat_idx).unwrap_or(&false),
                coeffs.get(&tg.mat_idx),
                params,
                tg.centroid,
                te,
            )?;
            let (k_val, dk_dt) = eval_k_and_deriv(
                k_asts
                    .get(&tg.mat_idx)
                    .ok_or_else(|| format!("域 {} 缺少导热系数 k", tg.domain + 1))?,
                *k_uses_t.get(&tg.mat_idx).unwrap_or(&false),
                coeffs.get(&tg.mat_idx),
                params,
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

            let q_curr = eval_spatial(&curr_src_asts[tg.domain], params, tg.centroid)?;
            let (q_heat, dq_heat_dt) = eval_source_and_deriv(
                &heat_src_asts[tg.domain],
                heat_src_uses_t[tg.domain],
                params,
                tg.centroid,
                te,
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
                let fv = tg.nodal_w[a] * q_curr;
                let ft = tg.nodal_w[a] * (q_heat + q_joule);
                let rv_a = s_fac * ga_dot_gv - fv;
                let rt_a = k_fac * ga_dot_gt - ft;
                res[na] += rv_a;
                res[n + na] += rt_a;
                if !is_dir_v[na] {
                    ref_v_sq += (s_fac * ga_dot_gv).abs().max(fv.abs()).powi(2);
                }
                if !is_dir_t[na] {
                    ref_t_sq += (k_fac * ga_dot_gt).abs().max(ft.abs()).powi(2);
                }

                if need_jac {
                    let row_v = tg.nodes[a];
                    let row_t = (n + na) as u32;
                    let wa = tg.nodal_w[a];
                    let dft_dt = 0.25 * wa * (dq_heat_dt + dsigma_dt * gv2);
                    for b in 0..4 {
                        let nb = tg.nodes[b];
                        let col_v = nb;
                        let col_t = (n + nb as usize) as u32;
                        let gb = tg.grads[b];
                        let g_dot = ga.dot(gb);
                        // dR_V / dV
                        let j_vv = s_fac * g_dot;
                        if j_vv != 0.0 {
                            jac_triplets.push((row_v, col_v, j_vv));
                        }
                        // dR_V / dT
                        let j_vt = ds_fac * ga_dot_gv;
                        if j_vt != 0.0 {
                            jac_triplets.push((row_v, col_t, j_vt));
                        }
                        // dR_T / dV = -2 * sigma * w_a * (grad_V . grad N_b)
                        let j_tv = -2.0 * sigma * wa * grad_v.dot(gb);
                        if j_tv != 0.0 {
                            jac_triplets.push((row_t, col_v, j_tv));
                        }
                        // dR_T / dT
                        let j_tt = k_fac * g_dot + dk_fac * ga_dot_gt - dft_dt;
                        if j_tt != 0.0 {
                            jac_triplets.push((row_t, col_t, j_tt));
                        }
                    }
                }
            }
        }

        for &(r, c, v) in &cv_triplets {
            res[r as usize] += v * v_vec[c as usize];
        }
        for &(r, c, v) in &ht_triplets {
            res[n + r as usize] += v * t_vec[c as usize];
        }
        for i in 0..n {
            res[i] -= f_v_bc[i];
            res[n + i] -= f_t_bc[i];
            if !is_dir_v[i] {
                ref_v_sq += f_v_bc[i] * f_v_bc[i];
            }
            if !is_dir_t[i] {
                ref_t_sq += f_t_bc[i] * f_t_bc[i];
            }
        }
        if need_jac {
            jac_triplets.extend_from_slice(&cv_triplets);
            for &(r, c, v) in &ht_triplets {
                jac_triplets.push((r + n as u32, c + n as u32, v));
            }
        }

        if !active_pairs.is_empty() {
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
            assemble_identity_pairs(
                mesh,
                &active_pairs,
                &explicit_curr_bnds,
                &dom_s,
                1,
                axisymmetric,
                params,
                &mut pv_trip,
                &mut ce,
            )?;
            assemble_identity_pairs(
                mesh,
                &active_pairs,
                &explicit_heat_bnds,
                &dom_k,
                1,
                axisymmetric,
                params,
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
            if is_dir_all[i] {
                res[i] = 0.0;
            }
        }
        let jac = if need_jac {
            Some(Csr::from_triplets(dof, jac_triplets)?)
        } else {
            None
        };
        Ok((res, jac, ref_v_sq.sqrt(), ref_t_sq.sqrt()))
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
        let (res, jac_opt, ref_v, ref_t) = eval_system(&state, true)?;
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

        let mut j_mat = jac_opt.expect("coupled tangent Jacobian requested");
        last_nnz = j_mat.values.len();
        let mut neg_r: Vec<f64> = res.iter().map(|&v| -v).collect();
        apply_dirichlet_nonsym(&mut j_mat, &is_dir_all, &zero_dir, &mut neg_r);

        let solved = super::solver::solve_linear_nonsymmetric(
            project.study.linear_solver,
            &j_mat,
            &neg_r,
            None,
            None,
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

        // Armijo backtracking on scaled coupled residual norm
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
            if let Ok((r_tr, _, _, _)) = eval_system(&x_trial, false) {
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

/// Silence unused import warnings if `boundary_face_outward_normals` is needed later.
#[allow(dead_code)]
fn _keep_imports() {
    let _ = boundary_face_outward_normals;
    let _ = parse_temp_coeffs_for_kind;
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
}
