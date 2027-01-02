//! Multi-Step Study sequential execution and inter-step field transfer (#94).
//!
//! Supports ordered `StudyStepConfig` chains with fail-closed error handling and four
//! first-wave field transfer paths:
//! 1. `Stationary -> Eigenfrequency`: prestressed modal analysis `(K_0 + K_G(sigma_0)) phi = omega^2 M phi`
//! 2. `Stationary -> Transient`: steady-state field as non-uniform `t = 0` initial condition
//! 3. `Stationary -> LinearBuckling`: static / thermal-structural preload into geometric stiffness `K_G(sigma_0)`
//! 4. `Stationary -> Stationary`: cross-physics (`Heat -> Solid`, `Flow -> Heat`) or same-physics warm-start

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{
    evaluate_project_parameters_with_overrides, validate_sweep_param_evals, PhysicsKind, Project,
    StudyKind, StudyStepConfig,
};

use super::{
    buckling, continuation, fmt_num, freq, fluid, has_nonlinear_coeffs, newton,
    parse_temp_coeffs_for_kind, prepare_mesh_for_study, solid, solve_case, solve_case_with_initial,
    topology, transient, CaseSolution, ConvergencePoint, FieldResult, SolveStats, SolverMsg,
    CANCELLED_MSG,
};

struct StepExecContext<'a> {
    mesh: &'a Arc<MeshData>,
    features: &'a [ResolvedFeature],
    features_arc: &'a Arc<Vec<ResolvedFeature>>,
    tx: &'a Sender<SolverMsg>,
    cancel: &'a AtomicBool,
    total_steps: usize,
    emitted_index: &'a mut usize,
}

struct StepOutcome {
    last_sol: Option<Arc<CaseSolution>>,
    param_override: Option<(String, f64)>,
}

fn tag_solution(sol: &CaseSolution, step_idx: usize, step_label: &str) -> Arc<CaseSolution> {
    let mut tagged = sol.clone();
    tagged.step_index = Some(step_idx);
    tagged.step_label = Some(step_label.to_owned());
    Arc::new(tagged)
}

fn emit_failed(tx: &Sender<SolverMsg>, msg: String) {
    let _ = tx.send(SolverMsg::Failed { message: msg });
}

fn handle_step_err(tx: &Sender<SolverMsg>, step_label: &str, err: String) {
    if err == CANCELLED_MSG {
        let _ = tx.send(SolverMsg::Cancelled);
    } else {
        emit_failed(tx, format!("研究步 {} 失败（后续步骤已终止）：{}", step_label, err));
    }
}

/// Execute all enabled steps in `project.study.steps` sequentially, passing converged fields
/// between compatible steps and aborting fail-closed on any step failure or non-convergence.
pub(super) fn run_multi_step_study(
    project: &Project,
    base_params: &HashMap<String, f64>,
    initial_mesh: Option<&Arc<MeshData>>,
    tx: &Sender<SolverMsg>,
    cancel: &AtomicBool,
) {
    let enabled_steps = project.study.enabled_steps();
    if enabled_steps.is_empty() {
        emit_failed(tx, "多研究步列表已配置，但未启用任何研究步".to_owned());
        return;
    }

    let Some((features, mesh)) =
        prepare_mesh_for_study(project, base_params, "多研究步共享网格", initial_mesh, tx)
    else {
        return;
    };
    let features_arc = Arc::new(features.clone());

    let total_steps = enabled_steps.len();
    let mut emitted_index = 0usize;
    let mut prev_step: Option<(StudyKind, PhysicsKind, Arc<CaseSolution>)> = None;
    let mut active_overrides: Vec<(String, f64)> = Vec::new();
    let mut cur_params = base_params.clone();

    for (step_idx, step_cfg) in enabled_steps.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            let _ = tx.send(SolverMsg::Cancelled);
            return;
        }
        let step_label = if step_cfg.name.trim().is_empty() {
            format!("步骤 {}：{}", step_idx + 1, step_cfg.kind.label())
        } else {
            step_cfg.name.trim().to_owned()
        };
        let base_step_project = step_cfg.apply_to_project(project);
        let _ = tx.send(SolverMsg::Log(format!(
            "══ 研究步 {}/{}：{}（{} · {}）══",
            step_idx + 1,
            total_steps,
            step_label,
            step_cfg.kind.label(),
            base_step_project.physics.kind.label()
        )));

        let prev_ref = if step_cfg.inherit_prev_step {
            prev_step.as_ref()
        } else {
            None
        };
        let mut ctx = StepExecContext {
            mesh: &mesh,
            features: &features,
            features_arc: &features_arc,
            tx,
            cancel,
            total_steps,
            emitted_index: &mut emitted_index,
        };

        let step_res = dispatch_step(
            step_idx,
            &step_label,
            step_cfg,
            &base_step_project,
            &cur_params,
            &active_overrides,
            prev_ref,
            &mut ctx,
        );

        let outcome = match step_res {
            Ok(o) => o,
            Err(err) => {
                handle_step_err(tx, &step_label, err);
                return;
            }
        };

        if let Some((pname, pval)) = outcome.param_override {
            if let Some(slot) = active_overrides.iter_mut().find(|(k, _)| k == &pname) {
                slot.1 = pval;
            } else {
                active_overrides.push((pname, pval));
            }
            let (next_params, evals) =
                evaluate_project_parameters_with_overrides(project, &active_overrides);
            if let Err(e) = validate_sweep_param_evals(project, &next_params, &evals, &step_label) {
                emit_failed(tx, format!("研究步 {} 参数传递校验失败：{}", step_label, e));
                return;
            }
            cur_params = next_params;
        }

        if let Some(last_sol) = outcome.last_sol {
            prev_step = Some((step_cfg.kind, base_step_project.physics.kind, last_sol));
        }
    }

    let _ = tx.send(SolverMsg::Finished {
        cases: emitted_index,
    });
}

#[allow(clippy::too_many_arguments)]
fn dispatch_step(
    step_idx: usize,
    step_label: &str,
    step_cfg: &StudyStepConfig,
    base_step_project: &Project,
    params: &HashMap<String, f64>,
    active_overrides: &[(String, f64)],
    prev_ref: Option<&(StudyKind, PhysicsKind, Arc<CaseSolution>)>,
    ctx: &mut StepExecContext<'_>,
) -> Result<StepOutcome, String> {
    match step_cfg.kind {
        StudyKind::Stationary => run_step_stationary(
            step_idx,
            step_label,
            base_step_project,
            params,
            active_overrides,
            prev_ref,
            ctx,
        ),
        StudyKind::Eigenfrequency => run_step_eigenfrequency(
            step_idx,
            step_label,
            base_step_project,
            params,
            prev_ref,
            ctx,
        ),
        StudyKind::LinearBuckling => run_step_buckling(
            step_idx,
            step_label,
            base_step_project,
            params,
            prev_ref,
            ctx,
        ),
        StudyKind::Transient => run_step_transient(
            step_idx,
            step_label,
            base_step_project,
            params,
            prev_ref,
            ctx,
        ),
        StudyKind::FrequencyDomain => {
            run_step_freq_domain(step_idx, step_label, base_step_project, params, ctx)
        }
        StudyKind::TopologyOptimization => {
            run_step_topology(step_idx, step_label, base_step_project, params, ctx)
        }
        StudyKind::Parametric => Err(
            "参数扫描暂不支持作为多研究步串联的子步，请将辅助延拓配置在稳态步骤内".to_owned(),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_step_stationary(
    step_idx: usize,
    step_label: &str,
    base_step_project: &Project,
    params: &HashMap<String, f64>,
    active_overrides: &[(String, f64)],
    prev_ref: Option<&(StudyKind, PhysicsKind, Arc<CaseSolution>)>,
    ctx: &mut StepExecContext<'_>,
) -> Result<StepOutcome, String> {
    let max_iter = base_step_project.study.max_iterations.clamp(10, 50_000);
    if base_step_project.study.aux_sweep.enabled {
        // Keep base_step_project unexpanded so named_selection_id resolves per trial parameter map.
        let initial_field = match prev_ref {
            Some((_, prev_phys, prev_sol)) if *prev_phys == base_step_project.physics.kind => {
                Some(&prev_sol.result)
            }
            Some((_, prev_phys, _)) => {
                return Err(format!(
                    "跨物理场传递（{} → {}）暂不支持与当前步骤辅助延拓同时启用；请关闭该步辅助延拓或关闭继承前步场",
                    prev_phys.label(),
                    base_step_project.physics.kind.label()
                ));
            }
            None => None,
        };
        let spec = continuation::validate_auxiliary_sweep(base_step_project, params, &[])?;
        let mut log_cb = |msg: String| {
            let _ = ctx.tx.send(SolverMsg::Log(msg));
        };
        let mut prog_cb = |iter: usize, residual: f64, rel: f64| {
            let _ = ctx.tx.send(SolverMsg::Progress {
                case: step_idx,
                case_count: ctx.total_steps,
                iter,
                max_iter,
                residual,
                rel_residual: rel,
                param_value: None,
            });
        };
        let mut step_outputs = continuation::run_auxiliary_continuation(
            base_step_project,
            active_overrides,
            &spec,
            ctx.mesh,
            ctx.features,
            initial_field,
            ctx.cancel,
            &mut log_cb,
            &mut prog_cb,
        )?;
        let final_override = step_outputs
            .last()
            .map(|o| (o.param_name.clone(), o.param_value));
        let to_emit: Vec<continuation::ContinuationStepOutput> = if spec.keep_intermediate_steps {
            step_outputs
        } else {
            step_outputs.pop().into_iter().collect()
        };
        let mut last_sol = None;
        for out in to_emit {
            let label = format!(
                "{} ({} = {})",
                step_label,
                out.param_name,
                fmt_num(out.param_value)
            );
            let sol = Arc::new(CaseSolution {
                mesh: Arc::clone(ctx.mesh),
                features: Arc::clone(ctx.features_arc),
                result: out.result,
                stats: out.stats,
                convergence: out.convergence,
                param_value: Some(out.param_value),
                param_values: vec![(out.param_name, out.param_value)],
                physics: base_step_project.physics.kind,
                case_label: label,
                step_index: Some(step_idx),
                step_label: Some(step_label.to_owned()),
            });
            let _ = ctx.tx.send(SolverMsg::CaseDone {
                index: *ctx.emitted_index,
                solution: Arc::clone(&sol),
            });
            *ctx.emitted_index += 1;
            last_sol = Some(sol);
        }
        return Ok(StepOutcome {
            last_sol,
            param_override: final_override,
        });
    }

    let step_project = base_step_project.with_resolved_selection_bcs(ctx.mesh, params)?;
    let mut prog_cb = |iter: usize, residual: f64, rel: f64| {
        let _ = ctx.tx.send(SolverMsg::Progress {
            case: step_idx,
            case_count: ctx.total_steps,
            iter,
            max_iter,
            residual,
            rel_residual: rel,
            param_value: None,
        });
    };
    let (result, stats, convergence) = solve_stationary_with_transfer(
        &step_project,
        params,
        ctx.mesh,
        ctx.features,
        prev_ref,
        ctx.tx,
        ctx.cancel,
        &mut prog_cb,
    )?;

    if !stats.converged {
        return Err(format!(
            "未收敛（迭代 {} 次，残差 {:.3e}）",
            stats.iterations, stats.final_rel_residual
        ));
    }
    let _ = ctx.tx.send(SolverMsg::Log(format!(
        "研究步 {} 完成：{} 次迭代，相对残差 {:.3e}，{} 范围 {:.4} … {} {}",
        step_label,
        stats.iterations,
        stats.final_rel_residual,
        result.field_name,
        result.min,
        fmt_num(result.max),
        result.unit
    )));
    let sol = Arc::new(CaseSolution {
        mesh: Arc::clone(ctx.mesh),
        features: Arc::clone(ctx.features_arc),
        result,
        stats,
        convergence,
        param_value: None,
        param_values: Vec::new(),
        physics: step_project.physics.kind,
        case_label: step_label.to_owned(),
        step_index: Some(step_idx),
        step_label: Some(step_label.to_owned()),
    });
    let _ = ctx.tx.send(SolverMsg::CaseDone {
        index: *ctx.emitted_index,
        solution: Arc::clone(&sol),
    });
    *ctx.emitted_index += 1;
    Ok(StepOutcome {
        last_sol: Some(sol),
        param_override: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_stationary_with_transfer(
    step_project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    prev_ref: Option<&(StudyKind, PhysicsKind, Arc<CaseSolution>)>,
    tx: &Sender<SolverMsg>,
    cancel: &AtomicBool,
    prog_cb: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    match prev_ref {
        // Heat -> Solid sequential transfer (preserve temperature on structural result for downstream prestress)
        Some((_, prev_phys, prev_sol))
            if matches!(
                prev_phys,
                PhysicsKind::HeatTransfer
                    | PhysicsKind::JouleHeating
                    | PhysicsKind::ConjugateHeatTransfer
            ) && step_project.physics.kind.is_structural() =>
        {
            let temp = prev_sol
                .result
                .temperature
                .as_deref()
                .map(|t| t.as_slice())
                .unwrap_or_else(|| prev_sol.result.values.as_slice());
            if temp.len() != mesh.nodes.len() {
                return Err(format!(
                    "前步温度场节点数（{}）与当前网格（{}）不匹配",
                    temp.len(),
                    mesh.nodes.len()
                ));
            }
            let _ = tx.send(SolverMsg::Log(format!(
                "场传递：将前步温度场（{} 节点）传递至结构力学求解",
                temp.len()
            )));
            let (mut res, stats, conv) = solid::solve_solid_steady(
                step_project,
                params,
                mesh,
                features,
                Some(temp),
                prev_sol.result.secondary_values.clone(),
                cancel,
                prog_cb,
            )?;
            res.temperature = Some(Arc::new(temp.to_vec()));
            Ok((res, stats, conv))
        }
        // Flow -> Heat sequential transfer (honoring nonlinear k(T) when present)
        Some((_, PhysicsKind::LaminarFlow, prev_sol))
            if matches!(
                step_project.physics.kind,
                PhysicsKind::HeatTransfer | PhysicsKind::ConjugateHeatTransfer
            ) =>
        {
            let vel = prev_sol
                .result
                .velocity
                .clone()
                .ok_or_else(|| "前步层流结果缺少速度场，无法传递至传热步骤".to_owned())?;
            let pres = prev_sol.result.pressure.clone();
            let _ = tx.send(SolverMsg::Log(format!(
                "场传递：将前步层流速度场（{} 节点）传递至传热能量方程",
                vel.len()
            )));
            solve_flow_to_heat_energy(step_project, params, mesh, features, vel, pres, cancel)
        }
        // Same-physics warm-start
        Some((_, prev_phys, prev_sol)) if *prev_phys == step_project.physics.kind => {
            let _ = tx.send(SolverMsg::Log(
                "场传递：复用前步同物理场收敛解作为热启动初值".to_owned(),
            ));
            solve_case_with_initial(
                step_project,
                params,
                mesh,
                features,
                Some(&prev_sol.result),
                None,
                cancel,
                prog_cb,
            )
        }
        _ => solve_case(step_project, params, mesh, features, cancel, prog_cb),
    }
}

fn solve_flow_to_heat_energy(
    step_project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    vel: Arc<Vec<[f64; 3]>>,
    pres: Option<Arc<Vec<f64>>>,
    cancel: &AtomicBool,
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let nl_coeffs = parse_temp_coeffs_for_kind(step_project, params, PhysicsKind::HeatTransfer)?;
    let has_nl = has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::HeatTransfer)
        || newton::heat_expr_has_temp_dependence(step_project, features);
    let (mut res, mut stats) = fluid::solve_cht_energy_step(
        step_project,
        params,
        mesh,
        features,
        Arc::clone(&vel),
        pres.clone(),
        None,
        0.0,
        None,
        cancel,
    )?;
    if !has_nl {
        return Ok((res, stats, Vec::new()));
    }
    let nl_cfg = &step_project.study.nonlinear;
    let max_nl = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let nl_tol = nl_cfg.rel_tol.clamp(1e-12, 1e-2);
    let mut t_cur = res.values.clone();
    let mut total_iters = stats.iterations;
    let mut converged = false;
    for _ in 1..=max_nl {
        let (tr, ts) = fluid::solve_cht_energy_step(
            step_project,
            params,
            mesh,
            features,
            Arc::clone(&vel),
            pres.clone(),
            None,
            0.0,
            Some((&nl_coeffs, &t_cur)),
            cancel,
        )?;
        total_iters += ts.iterations;
        let max_diff = tr
            .values
            .iter()
            .zip(t_cur.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_mag = tr
            .values
            .iter()
            .map(|v| v.abs())
            .fold(1.0f64, f64::max);
        let rel = max_diff / max_mag;
        t_cur = tr.values.clone();
        res = tr;
        stats = ts;
        stats.final_rel_residual = rel;
        if rel <= nl_tol {
            converged = true;
            break;
        }
    }
    stats.iterations = total_iters;
    stats.converged = converged;
    Ok((res, stats, Vec::new()))
}

fn run_step_eigenfrequency(
    step_idx: usize,
    step_label: &str,
    base_step_project: &Project,
    params: &HashMap<String, f64>,
    prev_ref: Option<&(StudyKind, PhysicsKind, Arc<CaseSolution>)>,
    ctx: &mut StepExecContext<'_>,
) -> Result<StepOutcome, String> {
    let step_project = base_step_project.with_resolved_selection_bcs(ctx.mesh, params)?;
    let prestress_owned = match prev_ref {
        Some((StudyKind::Stationary, _, prev_sol)) => {
            let disp = prev_sol.result.displacement.as_ref().ok_or_else(|| {
                "预应力特征频率研究步需要前步结构静力位移场，但前步结果缺少位移数据；请确认前步为结构力学稳态或关闭“继承前步场”"
                    .to_owned()
            })?;
            if disp.len() != ctx.mesh.nodes.len() {
                return Err(format!(
                    "前步预应力位移场节点数（{}）与当前网格（{}）不匹配",
                    disp.len(),
                    ctx.mesh.nodes.len()
                ));
            }
            let _ = ctx.tx.send(SolverMsg::Log(format!(
                "场传递：将前步静力预应力场（{} 节点）组装几何刚度 K_G(σ₀) 注入模态求解",
                disp.len()
            )));
            Some((Arc::clone(disp), prev_sol.result.temperature.clone()))
        }
        Some((other_kind, _, _)) => {
            return Err(format!(
                "特征频率研究步仅支持继承稳态（Stationary）静力预应力场，前步为「{}」；请关闭“继承前步场”或调整研究步顺序",
                other_kind.label()
            ));
        }
        None => None,
    };
    let prestress_arg = prestress_owned
        .as_ref()
        .map(|(d, t)| (d.as_slice(), t.as_deref().map(|v| v.as_slice())));

    let modes = solid::solve_eigenfrequency_cases_with_prestress(
        &step_project,
        params,
        ctx.mesh,
        ctx.features,
        prestress_arg,
        ctx.cancel,
        |_, _, _| {},
    )?;
    emit_and_verify_cases(modes, step_idx, step_label, "模态", ctx)
}

fn run_step_buckling(
    step_idx: usize,
    step_label: &str,
    base_step_project: &Project,
    params: &HashMap<String, f64>,
    prev_ref: Option<&(StudyKind, PhysicsKind, Arc<CaseSolution>)>,
    ctx: &mut StepExecContext<'_>,
) -> Result<StepOutcome, String> {
    let step_project = base_step_project.with_resolved_selection_bcs(ctx.mesh, params)?;
    let preload_owned = match prev_ref {
        Some((StudyKind::Stationary, _, prev_sol)) => {
            let disp = prev_sol.result.displacement.as_ref().ok_or_else(|| {
                "线性屈曲研究步需要前步静力预载位移场，但前步结果缺少位移数据；请确认前步为结构力学稳态或关闭“继承前步场”"
                    .to_owned()
            })?;
            if disp.len() != ctx.mesh.nodes.len() {
                return Err(format!(
                    "前步预载位移场节点数（{}）与当前网格（{}）不匹配",
                    disp.len(),
                    ctx.mesh.nodes.len()
                ));
            }
            let _ = ctx.tx.send(SolverMsg::Log(format!(
                "场传递：将前步静力/热结构预载场（{} 节点）传递至线性屈曲 K_G(σ₀)",
                disp.len()
            )));
            Some((
                Arc::clone(disp),
                prev_sol.result.temperature.clone(),
                prev_sol.result.secondary_values.clone(),
            ))
        }
        Some((other_kind, _, _)) => {
            return Err(format!(
                "线性屈曲研究步仅支持继承稳态（Stationary）静力/热结构预载场，前步为「{}」；请关闭“继承前步场”或调整研究步顺序",
                other_kind.label()
            ));
        }
        None => None,
    };
    let preload_arg = preload_owned
        .as_ref()
        .map(|(d, t, p)| (d.as_slice(), t.as_deref().map(|v| v.as_slice()), p.clone()));

    let modes = buckling::solve_linear_buckling_cases_with_preload(
        &step_project,
        params,
        ctx.mesh,
        ctx.features,
        preload_arg,
        ctx.cancel,
        |_, _, _| {},
    )?;
    emit_and_verify_cases(modes, step_idx, step_label, "屈曲模态", ctx)
}

fn run_step_transient(
    step_idx: usize,
    step_label: &str,
    base_step_project: &Project,
    params: &HashMap<String, f64>,
    prev_ref: Option<&(StudyKind, PhysicsKind, Arc<CaseSolution>)>,
    ctx: &mut StepExecContext<'_>,
) -> Result<StepOutcome, String> {
    let step_project = base_step_project.with_resolved_selection_bcs(ctx.mesh, params)?;
    let max_iter = step_project.study.max_iterations.clamp(10, 50_000);
    let init_field = prev_ref.map(|(_, _, s)| {
        let _ = ctx.tx.send(SolverMsg::Log(
            "场传递：将前步稳态解作为瞬态 t = 0 非均匀初始场".to_owned(),
        ));
        &s.result
    });
    let cases = transient::solve_transient_cases_with_initial(
        &step_project,
        params,
        ctx.mesh,
        ctx.features,
        init_field,
        ctx.cancel,
        |_, _, _| {},
        |case, case_count, iter, residual, rel_residual, t_cur| {
            let _ = ctx.tx.send(SolverMsg::Progress {
                case,
                case_count,
                iter,
                max_iter,
                residual,
                rel_residual,
                param_value: Some(t_cur),
            });
        },
    )?;
    emit_and_verify_cases(cases, step_idx, step_label, "时间步", ctx)
}

fn run_step_freq_domain(
    step_idx: usize,
    step_label: &str,
    base_step_project: &Project,
    params: &HashMap<String, f64>,
    ctx: &mut StepExecContext<'_>,
) -> Result<StepOutcome, String> {
    let step_project = base_step_project.with_resolved_selection_bcs(ctx.mesh, params)?;
    let cases = freq::solve_frequency_domain_cases(
        &step_project,
        params,
        ctx.mesh,
        ctx.features,
        ctx.cancel,
        |_, _, _| {},
    )?;
    emit_and_verify_cases(cases, step_idx, step_label, "频点", ctx)
}

fn run_step_topology(
    step_idx: usize,
    step_label: &str,
    base_step_project: &Project,
    params: &HashMap<String, f64>,
    ctx: &mut StepExecContext<'_>,
) -> Result<StepOutcome, String> {
    let step_project = base_step_project.with_resolved_selection_bcs(ctx.mesh, params)?;
    let cases = topology::solve_topology_optimization(
        &step_project,
        params,
        ctx.mesh,
        ctx.features,
        ctx.cancel,
        |iter, total, comp, vf, chg| {
            let _ = ctx.tx.send(SolverMsg::Progress {
                case: step_idx,
                case_count: ctx.total_steps,
                iter,
                max_iter: total as u32,
                residual: comp,
                rel_residual: chg,
                param_value: Some(vf),
            });
        },
    )?;
    emit_and_verify_cases(cases, step_idx, step_label, "拓扑迭代", ctx)
}

/// Verify every case produced by a step converged (fail-closed) before emitting `CaseDone`
/// and advancing the multi-step chain.
fn emit_and_verify_cases(
    cases: Vec<Arc<CaseSolution>>,
    step_idx: usize,
    step_label: &str,
    item_kind: &str,
    ctx: &mut StepExecContext<'_>,
) -> Result<StepOutcome, String> {
    if let Some((bad_idx, bad)) = cases.iter().enumerate().find(|(_, c)| !c.stats.converged) {
        return Err(format!(
            "{} {}/{}（{}）未收敛（迭代 {} 次，相对残差 {:.3e}）",
            item_kind,
            bad_idx + 1,
            cases.len(),
            bad.case_label,
            bad.stats.iterations,
            bad.stats.final_rel_residual
        ));
    }
    let total = cases.len();
    let mut last_sol = None;
    for (i, sol) in cases.iter().enumerate() {
        let tagged = tag_solution(sol, step_idx, step_label);
        let _ = ctx.tx.send(SolverMsg::Log(format!(
            "[{}] {} {}/{}：{}",
            step_label,
            item_kind,
            i + 1,
            total,
            tagged.case_label
        )));
        let _ = ctx.tx.send(SolverMsg::CaseDone {
            index: *ctx.emitted_index,
            solution: Arc::clone(&tagged),
        });
        *ctx.emitted_index += 1;
        last_sol = Some(tagged);
    }
    Ok(StepOutcome {
        last_sol,
        param_override: None,
    })
}
