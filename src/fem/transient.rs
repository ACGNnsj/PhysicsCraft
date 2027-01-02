//! Transient thermal and coupled-physics time-stepping solvers
//! (BDF1, variable-step BDF2, Rannacher Crank-Nicolson, and adaptive time-step control).

use super::{
    assemble_scalar_system, compute_joule_heating_per_tet, eval_spatial, fluid, fmt_num,
    has_nonlinear_coeffs, parse_ctx, parse_temp_coeffs_for_kind, plasticity, 
    solve_single_steady, solve_solid_steady_with_history, CaseSolution, ConvergencePoint, Csr, FieldResult,
    SolveStats, CANCELLED_MSG,
};
use crate::expr::{self, Expr};
use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{PhysicsKind, Project};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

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
        param_values: Vec::new(),
        physics: kind,
        case_label,
        step_index: None,
        step_label: None,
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
    plastic_history: &mut Option<plasticity::PlasticHistory>,
    cancel: &AtomicBool,
) -> Result<Arc<CaseSolution>, String> {
    if kind.is_structural() {
        let (mut s_res, mut s_stats, s_conv) = solve_solid_steady_with_history(
            project,
            params,
            mesh,
            features,
            Some(&temp),
            v_values.clone(),
            Some(plastic_history),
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
            param_values: Vec::new(),
            physics: kind,
            case_label,
            step_index: None,
            step_label: None,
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
    project: &Project,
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
) -> Result<(Vec<f64>, Vec<ConvergencePoint>, bool, usize, &'static str, Option<String>), String> {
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
                let (t_mid, _, ok1, _, _, diag1) = solve_transient_thermal_step(
                    project,
                    dof, k_triplets, k_csr, mass_triplets, mass_csr, raw_rhs,
                    is_dirichlet, dir_value, crate::model::TimeStepperKind::Bdf1,
                    half_dt, None, t_prev, None, tol, max_iter, cancel, cache, &mut |_, _, _| {},
                )?;
                let (t_end, conv2, ok2, nnz, solver2, diag2) = solve_transient_thermal_step(
                    project,
                    dof, k_triplets, k_csr, mass_triplets, mass_csr, raw_rhs,
                    is_dirichlet, dir_value, crate::model::TimeStepperKind::Bdf1,
                    half_dt, None, &t_mid, None, tol, max_iter, cancel, cache, progress_cb,
                )?;
                return Ok((t_end, conv2, ok1 && ok2, nnz, solver2, diag1.or(diag2)));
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

    let solved = super::solve_linear_symmetric(
        project,
        &cached.mat,
        &step_rhs,
        is_dirichlet,
        dir_value,
        tol,
        max_iter,
        cancel,
        progress_cb,
    )?;
    let t_next = solved.x;
    let conv = solved.convergence;
    let ok = solved.converged;
    Ok((t_next, conv, ok, nnz, solved.solver_used, solved.diagnostic))
}

pub fn solve_transient_cases(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    on_step: impl FnMut(usize, usize, Arc<CaseSolution>),
    progress: impl FnMut(usize, usize, usize, f64, f64, f64),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    solve_transient_cases_with_initial(project, params, mesh, features, None, cancel, on_step, progress)
}

/// Solve a Transient study, optionally using a non-uniform `t = 0` initial field from a
/// preceding `Stationary` step (`Stationary -> Transient`).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_transient_cases_with_initial(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    init_field: Option<&FieldResult>,
    cancel: &AtomicBool,
    mut on_step: impl FnMut(usize, usize, Arc<CaseSolution>),
    mut progress: impl FnMut(usize, usize, usize, f64, f64, f64),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    let cfg = parse_transient_config(project, params, mesh)?;
    if project.study.nonlinear.coupling == crate::model::CouplingStrategy::FullyCoupled {
        return Err(
            "瞬态求解目前仅支持分离式耦合 (Segregated)；请将耦合策略切换为分离式，或使用稳态研究执行全耦合求解"
                .to_owned(),
        );
    }
    if cfg.kind.uses_fluid() {
        if project.study.time_stepper != crate::model::TimeStepperKind::Bdf1
            || project.study.adaptive_time_step
        {
            return Err(
                "流体瞬态求解目前仅支持固定步长 BDF1（一阶隐式欧拉）；请切换时间积分格式为 BDF1 并关闭自适应步长"
                    .to_owned(),
            );
        }
        return fluid::solve_fluid_transient_cases_with_initial(
            project,
            params,
            mesh,
            features,
            cfg.dt,
            cfg.steps,
            cfg.t0,
            init_field,
            cancel,
            on_step,
            progress,
        );
    }
    if cfg.kind.is_structural()
        && plasticity::has_plasticity(project, features, params)?
        && super::p2::uses_p2(project)
    {
        return Err("J2 弹塑性非线性求解当前仅支持一阶 P1 单元，请在网格设置中切换为一阶线性单元".to_owned());
    }
    let mut plastic_history: Option<plasticity::PlasticHistory> = None;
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

    let mut t_prev = if let Some(f) = init_field {
        let mut init_t = if let Some(t) = f.temperature.as_deref().filter(|t| t.len() == cfg.dof) {
            t.to_vec()
        } else if f.unit == "K" && f.values.len() == cfg.dof {
            f.values.clone()
        } else {
            return Err(format!(
                "瞬态传热研究步无法继承前步非温度场（{}，单位 '{}'，节点数 {} != {}）；请关闭该步的“继承前步场”或使用兼容的传热稳态前步",
                f.field_name,
                f.unit,
                f.values.len(),
                cfg.dof
            ));
        };
        for i in 0..cfg.dof {
            if sys.is_dirichlet[i] {
                init_t[i] = sys.dir_value[i];
            }
        }
        init_t
    } else {
        vec![cfg.t0; cfg.dof]
    };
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
        ..Default::default()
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
        &mut plastic_history,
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
        let (t_next, conv, mut step_converged, nnz, step_solver_used, step_solver_diag) = solve_transient_thermal_step(
            project,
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
                let (t_mid, _, ok1, _, _, _) = solve_transient_thermal_step(
                    project,
                    cfg.dof, &k_triplets, &k_csr, &mass_triplets, &mass_csr, &raw_rhs,
                    &sys.is_dirichlet, &sys.dir_value, crate::model::TimeStepperKind::Bdf1,
                    half, None, &t_prev, None, cfg.tol, cfg.max_iter, cancel, &mut mat_cache, &mut |_, _, _| {},
                )?;
                let (t_fine, _, ok2, _, _, _) = solve_transient_thermal_step(
                    project,
                    cfg.dof, &k_triplets, &k_csr, &mass_triplets, &mass_csr, &raw_rhs,
                    &sys.is_dirichlet, &sys.dir_value, crate::model::TimeStepperKind::Bdf1,
                    half, None, &t_mid, None, cfg.tol, cfg.max_iter, cancel, &mut mat_cache, &mut |_, _, _| {},
                )?;
                (t_fine, ok1 && ok2)
            } else {
                let (t_low, _, ok_low, _, _, _) = solve_transient_thermal_step(
                    project,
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
            linear_solver_used: Some(step_solver_used.to_owned()),
            solver_diagnostic: step_solver_diag,
            ..Default::default()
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
            &mut plastic_history,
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

    let axisymmetric = project.physics.is_axisymmetric_active();
    let mut mass_triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 16);
    for (ti, tet) in mesh.tets.iter().enumerate() {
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
        if axisymmetric {
            let r = [p[0].x.max(0.0), p[1].x.max(0.0), p[2].x.max(0.0), p[3].x.max(0.0)];
            let r_sum = r[0] + r[1] + r[2] + r[3];
            let base = cap * std::f64::consts::TAU * vol;
            for a in 0..4 {
                for b in 0..4 {
                    let val = if a == b {
                        base / 60.0 * (2.0 * r[a] + r_sum)
                    } else {
                        base / 120.0 * (r[a] + r[b] + r_sum)
                    };
                    mass_triplets.push((tet[a], tet[b], val));
                }
            }
        } else {
            let m_base = cap * vol / 20.0;
            for a in 0..4 {
                for b in 0..4 {
                    let val = if a == b { 2.0 * m_base } else { m_base };
                    mass_triplets.push((tet[a], tet[b], val));
                }
            }
        }
    }
    Ok(mass_triplets)
}

