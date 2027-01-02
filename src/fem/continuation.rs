//! Nonlinear load continuation (Auxiliary Sweep) with automatic sub-step halving (#93).
//!
//! Runs an ordered sequence of continuation parameter values with warm-start initial guesses
//! (and elastoplastic history propagation), automatically halving the step ratio down to
//! `min_step_ratio` on solver divergence or non-convergence.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::geometry::{resolve_features, ResolvedFeature};
use crate::mesh::MeshData;
use crate::model::{
    evaluate_project_parameters_with_overrides, parse_sweep_values, validate_sweep_param_evals,
    Project,
};

use super::{
    fmt_num, plasticity, solve_case_with_initial, ConvergencePoint, FieldResult, SolveStats,
    CANCELLED_MSG,
};

/// Single source of truth for the minimum allowed `min_step_ratio` across Model, UI, CLI, and solver.
pub(crate) const MIN_AUX_STEP_RATIO: f64 = 1e-6;
/// Hard safety cap on sub-step attempts per target value to prevent pathological loops.
const MAX_AUX_SUBSTEPS_PER_TARGET: usize = 256;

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
    if !min_step_ratio.is_finite() || !(MIN_AUX_STEP_RATIO..=1.0).contains(&min_step_ratio) {
        return Err(format!(
            "辅助扫描最小步长比例 min_step_ratio 必须在 [{:.0e}, 1] 范围内，当前为 {}",
            MIN_AUX_STEP_RATIO, min_step_ratio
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

fn features_geometry_changed(a: &[ResolvedFeature], b: &[ResolvedFeature]) -> bool {
    if a.len() != b.len() {
        return true;
    }
    for (fa, fb) in a.iter().zip(b.iter()) {
        if fa.index != fb.index
            || (fa.center - fb.center).length() > 1e-12
            || (fa.bbox.min - fb.bbox.min).length() > 1e-12
            || (fa.bbox.max - fb.bbox.max).length() > 1e-12
            || format!("{:?}", fa.shape) != format!("{:?}", fb.shape)
        {
            return true;
        }
    }
    false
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
    initial_field: Option<&FieldResult>,
    cancel: &AtomicBool,
    on_log: &mut dyn FnMut(String),
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<Vec<ContinuationStepOutput>, String> {
    // Reject continuation parameters that alter resolved geometry (shared mesh cannot be reused).
    for &target_val in &spec.targets {
        let trial_params = build_step_params(project, base_overrides, &spec.param_name, target_val)?;
        let trial_features = resolve_features(project, &trial_params)?;
        if features_geometry_changed(features, &trial_features) {
            return Err(format!(
                "辅助扫描参数 '{}' 在目标值 {} 处改变了几何尺寸或拓扑；辅助延拓需在共享网格上传递热启动初值，暂不支持几何参数，请改用外层参数扫描（Parametric）",
                spec.param_name,
                fmt_num(target_val)
            ));
        }
    }

    let mut prev_result: Option<FieldResult> = initial_field.cloned();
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

        // Only use 0.0 as implicit starting anchor on the first target for dimensionless load ramps
        // (single target or |target| <= 2.0); for physical-unit sweeps like "300, 400, 500" K,
        // avoid inventing an unphysical 0.0 anchor on target 0.
        let (anchor_val, allow_substep_for_target) = match prev_value {
            Some(v) => (v, spec.auto_substep && (target_val - v).abs() > 1e-15),
            None => {
                let dimensionless_ramp = total_targets == 1 || target_val.abs() <= 2.0;
                if dimensionless_ramp && target_val.abs() > 1e-15 {
                    (0.0, spec.auto_substep)
                } else {
                    (target_val, false)
                }
            }
        };
        let span = target_val - anchor_val;

        let mut cur_progress = 0.0f64;
        let mut step_ratio = 1.0f64;
        let mut substeps_used = 0usize;
        let mut attempts = 0usize;
        let mut target_outcome: Option<(FieldResult, SolveStats, Vec<ConvergencePoint>)> = None;

        while cur_progress < 1.0 - 1e-12 {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED_MSG.to_owned());
            }
            attempts += 1;
            if attempts > MAX_AUX_SUBSTEPS_PER_TARGET {
                return Err(format!(
                    "辅助延拓在 {} = {} 处超过最大子步尝试上限（{} 次），已中止",
                    spec.param_name,
                    fmt_num(target_val),
                    MAX_AUX_SUBSTEPS_PER_TARGET
                ));
            }
            let trial_progress = (cur_progress + step_ratio).min(1.0);
            if trial_progress <= cur_progress + 1e-15 {
                return Err(format!(
                    "辅助延拓在 {} = {} 处步长已无法继续推进（步长比例 {:.4e}）",
                    spec.param_name,
                    fmt_num(target_val),
                    step_ratio
                ));
            }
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
                        let remaining = 1.0 - cur_progress;
                        step_ratio = (step_ratio * 1.5).min(remaining).min(1.0);
                    }
                }
                Ok((_, stats, _)) => {
                    let diag = format!(
                        "未收敛（迭代 {} 次，最终相对残差 {:.3e}）",
                        stats.iterations, stats.final_rel_residual
                    );
                    step_ratio = handle_substep_failure(
                        allow_substep_for_target,
                        step_ratio,
                        spec.min_step_ratio,
                        &spec.param_name,
                        trial_val,
                        target_val,
                        &diag,
                        on_log,
                    )?;
                }
                Err(err_msg) => {
                    step_ratio = handle_substep_failure(
                        allow_substep_for_target,
                        step_ratio,
                        spec.min_step_ratio,
                        &spec.param_name,
                        trial_val,
                        target_val,
                        &err_msg,
                        on_log,
                    )?;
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

#[allow(clippy::too_many_arguments)]
fn handle_substep_failure(
    can_substep: bool,
    step_ratio: f64,
    min_step_ratio: f64,
    param_name: &str,
    trial_val: f64,
    target_val: f64,
    diag: &str,
    on_log: &mut dyn FnMut(String),
) -> Result<f64, String> {
    if !can_substep {
        return Err(format!(
            "辅助延拓在 {} = {} 处失败：{}",
            param_name,
            fmt_num(trial_val),
            diag
        ));
    }
    let next_ratio = step_ratio * 0.5;
    if next_ratio < min_step_ratio {
        return Err(format!(
            "辅助延拓在 {} = {}（目标 {}）处失败：步长比例降至 {:.4e}，低于最小步长比例 {:.4e}；最近诊断：{}",
            param_name,
            fmt_num(trial_val),
            fmt_num(target_val),
            next_ratio,
            min_step_ratio,
            diag
        ));
    }
    on_log(format!(
        "自动子步回退：{} = {} {}，步长比例折半至 {:.4}",
        param_name,
        fmt_num(trial_val),
        diag,
        next_ratio
    ));
    Ok(next_ratio)
}
