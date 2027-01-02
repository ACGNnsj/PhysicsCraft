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

use crate::mesh::MeshData;
use crate::model::{PhysicsKind, Project, StudyKind};

use super::{
    buckling, continuation, fmt_num, freq, fluid, prepare_mesh_for_study, solid,
    solve_case, solve_case_with_initial, topology, transient, CaseSolution, SolverMsg,
    CANCELLED_MSG,
};

fn tag_solution(sol: &CaseSolution, step_idx: usize, step_label: &str) -> Arc<CaseSolution> {
    let mut tagged = sol.clone();
    tagged.step_index = Some(step_idx);
    tagged.step_label = Some(step_label.to_owned());
    Arc::new(tagged)
}

/// Execute all enabled steps in `project.study.steps` sequentially, passing converged fields
/// between compatible steps and aborting fail-closed on any step failure.
pub(super) fn run_multi_step_study(
    project: &Project,
    params: &HashMap<String, f64>,
    initial_mesh: Option<&Arc<MeshData>>,
    tx: &Sender<SolverMsg>,
    cancel: &AtomicBool,
) {
    let enabled_steps = project.study.enabled_steps();
    if enabled_steps.is_empty() {
        let _ = tx.send(SolverMsg::Failed {
            message: "多研究步列表已配置，但未启用任何研究步".to_owned(),
        });
        return;
    }

    let Some((features, mesh)) =
        prepare_mesh_for_study(project, params, "多研究步共享网格", initial_mesh, tx)
    else {
        return;
    };
    let features_arc = Arc::new(features.clone());

    let total_steps = enabled_steps.len();
    let mut emitted_index = 0usize;
    let mut prev_step: Option<(StudyKind, PhysicsKind, Arc<CaseSolution>)> = None;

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
        let step_project = match base_step_project.with_resolved_selection_bcs(&mesh, params) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!("研究步 {}/{}（{}）边界条件解析失败：{}", step_idx + 1, total_steps, step_label, e),
                });
                return;
            }
        };

        let _ = tx.send(SolverMsg::Log(format!(
            "══ 研究步 {}/{}：{}（{} · {}）══",
            step_idx + 1,
            total_steps,
            step_label,
            step_cfg.kind.label(),
            step_project.physics.kind.label()
        )));

        let inherit = step_cfg.inherit_prev_step;
        let prev_ref = if inherit { prev_step.as_ref() } else { None };
        let max_iter = step_project.study.max_iterations.clamp(10, 50_000);
        let mut step_last_sol: Option<Arc<CaseSolution>> = None;

        match step_cfg.kind {
            StudyKind::Stationary => {
                if step_project.study.aux_sweep.enabled {
                    let spec = match continuation::validate_auxiliary_sweep(&step_project, params, &[]) {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = tx.send(SolverMsg::Failed {
                                message: format!("研究步 {} 辅助延拓配置无效：{}", step_label, e),
                            });
                            return;
                        }
                    };
                    let mut log_cb = |msg: String| {
                        let _ = tx.send(SolverMsg::Log(msg));
                    };
                    let mut prog_cb = |iter: usize, residual: f64, rel: f64| {
                        let _ = tx.send(SolverMsg::Progress {
                            case: step_idx,
                            case_count: total_steps,
                            iter,
                            max_iter,
                            residual,
                            rel_residual: rel,
                            param_value: None,
                        });
                    };
                    match continuation::run_auxiliary_continuation(
                        &step_project,
                        &[],
                        &spec,
                        &mesh,
                        &features,
                        cancel,
                        &mut log_cb,
                        &mut prog_cb,
                    ) {
                        Ok(mut step_outputs) => {
                            let to_emit: Vec<continuation::ContinuationStepOutput> =
                                if spec.keep_intermediate_steps {
                                    step_outputs
                                } else {
                                    step_outputs.pop().into_iter().collect()
                                };
                            for out in to_emit {
                                let label = format!(
                                    "{} ({} = {})",
                                    step_label,
                                    out.param_name,
                                    fmt_num(out.param_value)
                                );
                                let sol = Arc::new(CaseSolution {
                                    mesh: Arc::clone(&mesh),
                                    features: Arc::clone(&features_arc),
                                    result: out.result,
                                    stats: out.stats,
                                    convergence: out.convergence,
                                    param_value: Some(out.param_value),
                                    param_values: vec![(out.param_name, out.param_value)],
                                    physics: step_project.physics.kind,
                                    case_label: label,
                                    step_index: Some(step_idx),
                                    step_label: Some(step_label.clone()),
                                });
                                let _ = tx.send(SolverMsg::CaseDone {
                                    index: emitted_index,
                                    solution: Arc::clone(&sol),
                                });
                                emitted_index += 1;
                                step_last_sol = Some(sol);
                            }
                        }
                        Err(e) if e == CANCELLED_MSG => {
                            let _ = tx.send(SolverMsg::Cancelled);
                            return;
                        }
                        Err(e) => {
                            let _ = tx.send(SolverMsg::Failed {
                                message: format!("研究步 {} 失败（后续步骤已终止）：{}", step_label, e),
                            });
                            return;
                        }
                    }
                } else {
                    let mut prog_cb = |iter: usize, residual: f64, rel: f64| {
                        let _ = tx.send(SolverMsg::Progress {
                            case: step_idx,
                            case_count: total_steps,
                            iter,
                            max_iter,
                            residual,
                            rel_residual: rel,
                            param_value: None,
                        });
                    };
                    let solved = match prev_ref {
                        // Heat -> Solid sequential transfer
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
                                .unwrap_or(prev_sol.result.values.as_slice());
                            let _ = tx.send(SolverMsg::Log(format!(
                                "场传递：将前步温度场（{} 节点）传递至结构力学求解",
                                temp.len()
                            )));
                            solid::solve_solid_steady(
                                &step_project,
                                params,
                                &mesh,
                                &features,
                                Some(temp),
                                prev_sol.result.secondary_values.clone(),
                                cancel,
                                &mut prog_cb,
                            )
                        }
                        // Flow -> Heat sequential transfer
                        Some((_, PhysicsKind::LaminarFlow, prev_sol))
                            if matches!(
                                step_project.physics.kind,
                                PhysicsKind::HeatTransfer | PhysicsKind::ConjugateHeatTransfer
                            ) =>
                        {
                            match prev_sol.result.velocity.clone() {
                                Some(vel) => {
                                    let _ = tx.send(SolverMsg::Log(format!(
                                        "场传递：将前步层流速度场（{} 节点）传递至传热能量方程",
                                        vel.len()
                                    )));
                                    fluid::solve_cht_energy_step(
                                        &step_project,
                                        params,
                                        &mesh,
                                        &features,
                                        vel,
                                        prev_sol.result.pressure.clone(),
                                        None,
                                        0.0,
                                        None,
                                        cancel,
                                    )
                                    .map(|(res, stats)| (res, stats, Vec::new()))
                                }
                                None => Err("前步层流结果缺少速度场，无法传递至传热步骤".to_owned()),
                            }
                        }
                        // Same-physics warm-start
                        Some((_, prev_phys, prev_sol)) if *prev_phys == step_project.physics.kind => {
                            let _ = tx.send(SolverMsg::Log(
                                "场传递：复用前步同物理场收敛解作为热启动初值".to_owned(),
                            ));
                            solve_case_with_initial(
                                &step_project,
                                params,
                                &mesh,
                                &features,
                                Some(&prev_sol.result),
                                None,
                                cancel,
                                &mut prog_cb,
                            )
                        }
                        _ => solve_case(&step_project, params, &mesh, &features, cancel, &mut prog_cb),
                    };

                    match solved {
                        Ok((result, stats, convergence)) => {
                            if !stats.converged {
                                let _ = tx.send(SolverMsg::Failed {
                                    message: format!(
                                        "研究步 {} 未收敛（迭代 {} 次，残差 {:.3e}），后续研究步已终止",
                                        step_label, stats.iterations, stats.final_rel_residual
                                    ),
                                });
                                return;
                            }
                            let _ = tx.send(SolverMsg::Log(format!(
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
                                mesh: Arc::clone(&mesh),
                                features: Arc::clone(&features_arc),
                                result,
                                stats,
                                convergence,
                                param_value: None,
                                param_values: Vec::new(),
                                physics: step_project.physics.kind,
                                case_label: step_label.clone(),
                                step_index: Some(step_idx),
                                step_label: Some(step_label.clone()),
                            });
                            let _ = tx.send(SolverMsg::CaseDone {
                                index: emitted_index,
                                solution: Arc::clone(&sol),
                            });
                            emitted_index += 1;
                            step_last_sol = Some(sol);
                        }
                        Err(e) if e == CANCELLED_MSG => {
                            let _ = tx.send(SolverMsg::Cancelled);
                            return;
                        }
                        Err(e) => {
                            let _ = tx.send(SolverMsg::Failed {
                                message: format!("研究步 {} 失败（后续步骤已终止）：{}", step_label, e),
                            });
                            return;
                        }
                    }
                }
            }

            StudyKind::Eigenfrequency => {
                let prestress_owned = match prev_ref {
                    Some((StudyKind::Stationary, _, prev_sol)) => {
                        if let Some(disp) = prev_sol.result.displacement.as_ref() {
                            let _ = tx.send(SolverMsg::Log(format!(
                                "场传递：将前步静力预应力场（{} 节点）组装几何刚度 K_G(σ₀) 注入模态求解",
                                disp.len()
                            )));
                            Some((disp.clone(), prev_sol.result.temperature.clone()))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let prestress_arg = prestress_owned
                    .as_ref()
                    .map(|(d, t)| (d.as_slice(), t.as_deref().map(|v| v.as_slice())));

                match solid::solve_eigenfrequency_cases_with_prestress(
                    &step_project,
                    params,
                    &mesh,
                    &features,
                    prestress_arg,
                    cancel,
                    |m_idx, total, sol| {
                        let tagged = tag_solution(&sol, step_idx, &step_label);
                        let f_hz = tagged.result.eigenfrequency_hz.unwrap_or(0.0);
                        let _ = tx.send(SolverMsg::Log(format!(
                            "[{}] 模态 {}/{}：f = {:.3} Hz（残差 {:.2e}）",
                            step_label,
                            m_idx + 1,
                            total,
                            f_hz,
                            tagged.stats.final_rel_residual
                        )));
                        let _ = tx.send(SolverMsg::CaseDone {
                            index: emitted_index,
                            solution: Arc::clone(&tagged),
                        });
                        emitted_index += 1;
                        step_last_sol = Some(tagged);
                    },
                ) {
                    Ok(_) => {}
                    Err(e) if e == CANCELLED_MSG => {
                        let _ = tx.send(SolverMsg::Cancelled);
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed {
                            message: format!("研究步 {} 失败（后续步骤已终止）：{}", step_label, e),
                        });
                        return;
                    }
                }
            }

            StudyKind::LinearBuckling => {
                let preload_owned = match prev_ref {
                    Some((StudyKind::Stationary, _, prev_sol)) => {
                        prev_sol.result.displacement.as_ref().map(|disp| {
                            let _ = tx.send(SolverMsg::Log(format!(
                                "场传递：将前步静力/热结构预载场（{} 节点）传递至线性屈曲 K_G(σ₀)",
                                disp.len()
                            )));
                            (
                                disp.clone(),
                                prev_sol.result.temperature.clone(),
                                prev_sol.result.secondary_values.clone(),
                            )
                        })
                    }
                    _ => None,
                };
                let preload_arg = preload_owned.as_ref().map(|(d, t, p)| {
                    (d.as_slice(), t.as_deref().map(|v| v.as_slice()), p.clone())
                });

                match buckling::solve_linear_buckling_cases_with_preload(
                    &step_project,
                    params,
                    &mesh,
                    &features,
                    preload_arg,
                    cancel,
                    |m_idx, total, sol| {
                        let tagged = tag_solution(&sol, step_idx, &step_label);
                        let lam = tagged.result.buckling_factor.unwrap_or(0.0);
                        let _ = tx.send(SolverMsg::Log(format!(
                            "[{}] 屈曲模态 {}/{}：λ = {:.4}（残差 {:.2e}）",
                            step_label,
                            m_idx + 1,
                            total,
                            lam,
                            tagged.stats.final_rel_residual
                        )));
                        let _ = tx.send(SolverMsg::CaseDone {
                            index: emitted_index,
                            solution: Arc::clone(&tagged),
                        });
                        emitted_index += 1;
                        step_last_sol = Some(tagged);
                    },
                ) {
                    Ok(_) => {}
                    Err(e) if e == CANCELLED_MSG => {
                        let _ = tx.send(SolverMsg::Cancelled);
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed {
                            message: format!("研究步 {} 失败（后续步骤已终止）：{}", step_label, e),
                        });
                        return;
                    }
                }
            }

            StudyKind::Transient => {
                let init_field = prev_ref.map(|(_, _, s)| {
                    let _ = tx.send(SolverMsg::Log(
                        "场传递：将前步稳态解作为瞬态 t = 0 非均匀初始场".to_owned(),
                    ));
                    &s.result
                });
                match transient::solve_transient_cases_with_initial(
                    &step_project,
                    params,
                    &mesh,
                    &features,
                    init_field,
                    cancel,
                    |t_idx, total, sol| {
                        let tagged = tag_solution(&sol, step_idx, &step_label);
                        let _ = tx.send(SolverMsg::Log(format!(
                            "[{}] 时间步 {}/{}：{}",
                            step_label,
                            t_idx + 1,
                            total,
                            tagged.case_label
                        )));
                        let _ = tx.send(SolverMsg::CaseDone {
                            index: emitted_index,
                            solution: Arc::clone(&tagged),
                        });
                        emitted_index += 1;
                        step_last_sol = Some(tagged);
                    },
                    |case, case_count, iter, residual, rel_residual, t_cur| {
                        let _ = tx.send(SolverMsg::Progress {
                            case,
                            case_count,
                            iter,
                            max_iter,
                            residual,
                            rel_residual,
                            param_value: Some(t_cur),
                        });
                    },
                ) {
                    Ok(_) => {}
                    Err(e) if e == CANCELLED_MSG => {
                        let _ = tx.send(SolverMsg::Cancelled);
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed {
                            message: format!("研究步 {} 失败（后续步骤已终止）：{}", step_label, e),
                        });
                        return;
                    }
                }
            }

            StudyKind::FrequencyDomain => {
                match freq::solve_frequency_domain_cases(
                    &step_project,
                    params,
                    &mesh,
                    &features,
                    cancel,
                    |f_idx, total, sol| {
                        let tagged = tag_solution(&sol, step_idx, &step_label);
                        let _ = tx.send(SolverMsg::Log(format!(
                            "[{}] 频点 {}/{}：{}",
                            step_label,
                            f_idx + 1,
                            total,
                            tagged.case_label
                        )));
                        let _ = tx.send(SolverMsg::CaseDone {
                            index: emitted_index,
                            solution: Arc::clone(&tagged),
                        });
                        emitted_index += 1;
                        step_last_sol = Some(tagged);
                    },
                ) {
                    Ok(_) => {}
                    Err(e) if e == CANCELLED_MSG => {
                        let _ = tx.send(SolverMsg::Cancelled);
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed {
                            message: format!("研究步 {} 失败（后续步骤已终止）：{}", step_label, e),
                        });
                        return;
                    }
                }
            }

            StudyKind::TopologyOptimization => {
                match topology::solve_topology_optimization(
                    &step_project,
                    params,
                    &mesh,
                    &features,
                    cancel,
                    |iter, total, comp, vf, chg| {
                        let _ = tx.send(SolverMsg::Progress {
                            case: step_idx,
                            case_count: total_steps,
                            iter,
                            max_iter: total as u32,
                            residual: comp,
                            rel_residual: chg,
                            param_value: Some(vf),
                        });
                    },
                ) {
                    Ok(cases) => {
                        for sol in cases {
                            let tagged = tag_solution(&sol, step_idx, &step_label);
                            let _ = tx.send(SolverMsg::CaseDone {
                                index: emitted_index,
                                solution: Arc::clone(&tagged),
                            });
                            emitted_index += 1;
                            step_last_sol = Some(tagged);
                        }
                    }
                    Err(e) if e == CANCELLED_MSG => {
                        let _ = tx.send(SolverMsg::Cancelled);
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed {
                            message: format!("研究步 {} 失败（后续步骤已终止）：{}", step_label, e),
                        });
                        return;
                    }
                }
            }

            StudyKind::Parametric => {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!(
                        "研究步 {}（参数扫描）暂不支持作为多研究步串联的子步，请将辅助延拓配置在稳态步骤内",
                        step_label
                    ),
                });
                return;
            }
        }

        if let Some(last_sol) = step_last_sol {
            prev_step = Some((step_cfg.kind, step_project.physics.kind, last_sol));
        }
    }

    let _ = tx.send(SolverMsg::Finished {
        cases: emitted_index,
    });
}
