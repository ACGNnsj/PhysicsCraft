//! Nonlinear load continuation (Auxiliary Sweep) with automatic sub-step halving (#93).
//!
//! Runs an ordered sequence of continuation parameter values with warm-start initial guesses
//! (and elastoplastic history propagation), automatically halving the step ratio down to
//! `min_step_ratio` on solver divergence or non-convergence.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{
    evaluate_project_parameters_with_overrides, parse_sweep_values, validate_sweep_param_evals,
    Project,
};

use super::{
    fmt_num, plasticity, solve_case_with_initial, ConvergencePoint, FieldResult, SolveStats,
    CANCELLED_MSG,
};

/// Result of one converged target step in an auxiliary continuation sweep.
pub(super) struct ContinuationStepOutput {
    pub param_name: String,
    pub param_value: f64,
    pub result: FieldResult,
    pub stats: SolveStats,
    pub convergence: Vec<ConvergencePoint>,
    pub substeps_used: usize,
}

/// Validated auxiliary sweep specification ready for execution.
pub(super) struct ValidatedAuxSweep {
    pub param_name: String,
    pub targets: Vec<f64>,
    pub auto_substep: bool,
    pub min_step_ratio: f64,
    pub keep_intermediate_steps: bool,
}

/// Validate `project.study.aux_sweep` before running continuation.
pub(super) fn validate_auxiliary_sweep(
    project: &Project,
    base_params: &HashMap<String, f64>,
    outer_param_names: &[String],
) -> Result<ValidatedAuxSweep, String> {
    let aux = &project.study.aux_sweep;
    let param_name = aux.parameter.trim().to_owned();
    if param_name.is_empty() {
        return Err("辅助扫描已启用，但未指定延拓参数名".to_owned());
    }
    if !project.parameters.iter().any(|p| p.name.trim() == param_name) {
        return Err(format!(
            "辅助扫描参数 '{}' 未在全局参数表中定义，请先在参数表中添加该参数",
            param_name
        ));
    }
    if outer_param_names.iter().any(|o| o.trim() == param_name) {
        return Err(format!(
            "辅助扫描参数 '{}' 与外层参数扫描参数冲突，请使用不同的参数名",
            param_name
        ));
    }
    let targets = parse_sweep_values(&aux.values, base_params).map_err(|e| {
        format!("辅助扫描值列表解析失败（参数 '{}'）：{}", param_name, e)
    })?;
    if targets.is_empty() {
        return Err(format!("辅助扫描参数 '{}' 的目标值列表不能为空", param_name));
    }
    if let Some(bad) = targets.iter().copied().find(|v| !v.is_finite()) {
        return Err(format!(
            "辅助扫描参数 '{}' 包含非有限数值（{}）",
            param_name, bad
        ));
    }
    let min_step_ratio = aux.min_step_ratio;
    if !min_step_ratio.is_finite() || min_step_ratio <= 0.0 || min_step_ratio > 1.0 {
        return Err(format!(
            "辅助扫描最小步长比例 min_step_ratio 必须在 (0, 1] 范围内，当前为 {}",
            min_step_ratio
        ));
    }
    Ok(ValidatedAuxSweep {
        param_name,
        targets,
        auto_substep: aux.auto_substep,
        min_step_ratio,
        keep_intermediate_steps: aux.keep_intermediate_steps,
    })
}

fn build_step_params(
    project: &Project,
    base_overrides: &[(String, f64)],
    aux_param: &str,
    aux_val: f64,
) -> Result<HashMap<String, f64>, String> {
    let mut overrides = Vec::with_capacity(base_overrides.len() + 1);
    overrides.extend(base_overrides.iter().cloned());
    overrides.push((aux_param.to_owned(), aux_val));
    let label = format!("{} = {}", aux_param, fmt_num(aux_val));
    let (params, evals) = evaluate_project_parameters_with_overrides(project, &overrides);
    validate_sweep_param_evals(project, &params, &evals, &label)?;
    Ok(params)
}

/// Run warm-start continuation across `spec.targets` with automatic sub-step halving on failure.
///
/// Returns one `ContinuationStepOutput` per target value in `spec.targets`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_auxiliary_continuation(
    project: &Project,
    base_overrides: &[(String, f64)],
    spec: &ValidatedAuxSweep,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    on_log: &mut dyn FnMut(String),
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<Vec<ContinuationStepOutput>, String> {
    let mut prev_result: Option<FieldResult> = None;
    let mut prev_value: Option<f64> = None;
    let mut plastic_history: Option<plasticity::PlasticHistory> = None;
    let mut outputs = Vec::with_capacity(spec.targets.len());

    let total_targets = spec.targets.len();
    for (t_idx, &target_val) in spec.targets.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        on_log(format!(
            "辅助延拓步 {}/{}：{} = {}",
            t_idx + 1,
            total_targets,
            spec.param_name,
            fmt_num(target_val)
        ));

        let anchor_val = prev_value.unwrap_or(0.0);
        let span = target_val - anchor_val;
        let can_substep = spec.auto_substep && span.abs() > 1e-15;

        let mut cur_progress = 0.0f64;
        let mut step_ratio = 1.0f64;
        let mut substeps_used = 0usize;
        let mut target_outcome: Option<(FieldResult, SolveStats, Vec<ConvergencePoint>)> = None;

        while cur_progress < 1.0 - 1e-12 {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED_MSG.to_owned());
            }
            let trial_progress = (cur_progress + step_ratio).min(1.0);
            let trial_val = if (trial_progress - 1.0).abs() <= 1e-12 {
                target_val
            } else {
                anchor_val + trial_progress * span
            };

            let trial_params =
                build_step_params(project, base_overrides, &spec.param_name, trial_val)?;
            let mut trial_history = plastic_history.clone();

            let attempt = solve_case_with_initial(
                project,
                &trial_params,
                mesh,
                features,
                prev_result.as_ref(),
                Some(&mut trial_history),
                cancel,
                on_progress,
            );

            match attempt {
                Err(e) if e == CANCELLED_MSG => return Err(e),
                Ok((res, stats, conv)) if stats.converged => {
                    substeps_used += 1;
                    prev_result = Some(res.clone());
                    prev_value = Some(trial_val);
                    plastic_history = trial_history;
                    cur_progress = trial_progress;
                    if (cur_progress - 1.0).abs() <= 1e-12 {
                        target_outcome = Some((res, stats, conv));
                    } else if step_ratio < 1.0 {
                        // Cautiously grow sub-step after a converged recovery step.
                        let remaining = 1.0 - cur_progress;
                        step_ratio = (step_ratio * 1.5).min(remaining).min(1.0);
                    }
                }
                Ok((_, stats, _)) => {
                    let diag = format!(
                        "未收敛（迭代 {} 次，最终相对残差 {:.3e}）",
                        stats.iterations, stats.final_rel_residual
                    );
                    if !can_substep {
                        return Err(format!(
                            "辅助延拓在 {} = {} 处失败：{}",
                            spec.param_name,
                            fmt_num(trial_val),
                            diag
                        ));
                    }
                    step_ratio *= 0.5;
                    if step_ratio < spec.min_step_ratio - 1e-15 {
                        return Err(format!(
                            "辅助延拓在 {} = {}（目标 {}）处失败：步长比例降至 {:.4e}，低于最小步长比例 {:.4e}；最近诊断：{}",
                            spec.param_name,
                            fmt_num(trial_val),
                            fmt_num(target_val),
                            step_ratio,
                            spec.min_step_ratio,
                            diag
                        ));
                    }
                    on_log(format!(
                        "自动子步回退：{} = {} {}，步长比例折半至 {:.4}",
                        spec.param_name,
                        fmt_num(trial_val),
                        diag,
                        step_ratio
                    ));
                }
                Err(err_msg) => {
                    if !can_substep {
                        return Err(format!(
                            "辅助延拓在 {} = {} 处求解报错：{}",
                            spec.param_name,
                            fmt_num(trial_val),
                            err_msg
                        ));
                    }
                    step_ratio *= 0.5;
                    if step_ratio < spec.min_step_ratio - 1e-15 {
                        return Err(format!(
                            "辅助延拓在 {} = {}（目标 {}）处失败：步长比例降至 {:.4e}，低于最小步长比例 {:.4e}；最近错误：{}",
                            spec.param_name,
                            fmt_num(trial_val),
                            fmt_num(target_val),
                            step_ratio,
                            spec.min_step_ratio,
                            err_msg
                        ));
                    }
                    on_log(format!(
                        "自动子步回退：{} = {} 求解报错（{}），步长比例折半至 {:.4}",
                        spec.param_name,
                        fmt_num(trial_val),
                        err_msg,
                        step_ratio
                    ));
                }
            }
        }

        let (result, stats, convergence) = target_outcome.ok_or_else(|| {
            format!(
                "辅助延拓内部状态异常：目标 {} = {} 未产出收敛解",
                spec.param_name,
                fmt_num(target_val)
            )
        })?;
        on_log(format!(
            "辅助延拓步 {}/{} 完成：{} = {}（子步数 {}，迭代 {} 次，残差 {:.3e}）",
            t_idx + 1,
            total_targets,
            spec.param_name,
            fmt_num(target_val),
            substeps_used,
            stats.iterations,
            stats.final_rel_residual
        ));
        outputs.push(ContinuationStepOutput {
            param_name: spec.param_name.clone(),
            param_value: target_val,
            result,
            stats,
            convergence,
            substeps_used,
        });
    }

    Ok(outputs)
}
