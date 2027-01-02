//! Serializable project model: parameters, geometry features, materials,
//! physics interfaces, mesh/study/result settings and the built-in demo.

use crate::expr;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const PROJECT_FORMAT: &str = "multifield-workbench-project";
pub const PROJECT_VERSION: u32 = 1;
pub const PROJECT_SCHEMA_VERSION: u32 = 3;
/// Vacuum permittivity [F/m].
pub const EPS0: f64 = 8.854_187_812_8e-12;

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Parameter {
    pub name: String,
    pub expression: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Clone, Debug, Default)]
pub struct ParamEval {
    pub value: Option<f64>,
    pub error: Option<String>,
}

/// Resolve all parameters, allowing references to parameters defined later and
/// detecting cycles / duplicates / syntax errors.
pub fn evaluate_parameters(params: &[Parameter]) -> (HashMap<String, f64>, Vec<ParamEval>) {
    let n = params.len();
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    let mut duplicate = vec![false; n];
    for (i, p) in params.iter().enumerate() {
        let name = p.name.trim();
        if name.is_empty() {
            continue;
        }
        if name_to_idx.contains_key(name) {
            duplicate[i] = true;
        } else {
            name_to_idx.insert(name.to_owned(), i);
        }
    }

    let mut state = vec![0u8; n]; // 0 = new, 1 = visiting, 2 = done
    let mut out_vals: Vec<Option<f64>> = vec![None; n];
    let mut out_errs: Vec<Option<String>> = vec![None; n];

    for i in 0..n {
        resolve_param(
            i,
            params,
            &name_to_idx,
            &duplicate,
            &mut state,
            &mut out_vals,
            &mut out_errs,
        );
    }

    let mut map = HashMap::new();
    let mut evals = Vec::with_capacity(n);
    for i in 0..n {
        let name = params[i].name.trim();
        if !duplicate[i] && out_vals[i].is_some() {
            map.insert(name.to_owned(), out_vals[i].unwrap());
        }
        evals.push(ParamEval {
            value: out_vals[i],
            error: out_errs[i].clone(),
        });
    }
    (map, evals)
}

/// Evaluate a project's parameters with its user-defined functions installed
/// (COMSOL 全局定义 › 函数), so parameter expressions may call them.
pub fn evaluate_project_parameters(project: &Project) -> (HashMap<String, f64>, Vec<ParamEval>) {
    let funcs: Vec<(String, Vec<String>, String)> = project
        .functions
        .iter()
        .map(|f| (f.name.clone(), f.args.clone(), f.expression.clone()))
        .collect();
    expr::set_user_functions(&funcs);
    let (mut map, evals) = evaluate_parameters(&project.parameters);
    for v in &project.variables {
        let name = v.name.trim();
        if name.is_empty() {
            continue;
        }
        if let Ok(val) = expr::eval(&v.expression, &map) {
            map.insert(name.to_owned(), val);
        }
    }
    (map, evals)
}

/// Evaluate a project's parameters and variables with swept parameter overrides applied
/// before dependency resolution, so dependent parameters and user variables update for
/// every sweep combination.
pub fn evaluate_project_parameters_with_overrides(
    project: &Project,
    overrides: &[(String, f64)],
) -> (HashMap<String, f64>, Vec<ParamEval>) {
    if overrides.is_empty() {
        return evaluate_project_parameters(project);
    }
    let funcs: Vec<(String, Vec<String>, String)> = project
        .functions
        .iter()
        .map(|f| (f.name.clone(), f.args.clone(), f.expression.clone()))
        .collect();
    expr::set_user_functions(&funcs);

    let mut params = project.parameters.clone();
    for (name, val) in overrides {
        let key = name.trim();
        if key.is_empty() {
            continue;
        }
        let expr_str = format!("{val:.17e}");
        if let Some(p) = params.iter_mut().find(|p| p.name.trim() == key) {
            p.expression = expr_str;
        } else {
            params.push(Parameter {
                name: key.to_owned(),
                expression: expr_str,
                description: String::new(),
            });
        }
    }

    let (mut map, evals) = evaluate_parameters(&params);
    for (name, val) in overrides {
        let key = name.trim();
        if !key.is_empty() {
            map.insert(key.to_owned(), *val);
        }
    }
    for v in &project.variables {
        let name = v.name.trim();
        if name.is_empty() {
            continue;
        }
        if let Ok(val) = expr::eval(&v.expression, &map) {
            map.insert(name.to_owned(), val);
        }
    }
    (map, evals)
}

/// Fail-closed check for `evaluate_project_parameters_with_overrides`: returns an actionable
/// error if any parameter expression failed to evaluate (e.g., division by zero or domain error)
/// at a parametric sweep combination.
pub fn validate_sweep_param_evals(
    project: &Project,
    params: &HashMap<String, f64>,
    evals: &[ParamEval],
    case_label: &str,
) -> Result<(), String> {
    for (param, ev) in project.parameters.iter().zip(evals.iter()) {
        if let Some(err) = ev.error.as_deref() {
            return Err(format!(
                "参数扫描算例 ({case_label}) 中依赖参数 '{}' 求值失败: {err}",
                param.name.trim()
            ));
        }
    }
    let var_evals = evaluate_variables(&project.variables, params);
    for (var, ev) in project.variables.iter().zip(var_evals.iter()) {
        if let Some(err) = ev.error.as_deref() {
            return Err(format!(
                "参数扫描算例 ({case_label}) 中变量 '{}' 求值失败: {err}",
                var.name.trim()
            ));
        }
    }
    Ok(())
}

/// Evaluate the user-defined variables against an already resolved parameter
/// map (each variable sees the parameters, the functions and earlier variables).
pub fn evaluate_variables(vars: &[VariableDef], base: &HashMap<String, f64>) -> Vec<ParamEval> {
    let mut work = base.clone();
    let mut out = Vec::with_capacity(vars.len());
    for v in vars {
        if v.name.trim().is_empty() {
            out.push(ParamEval { value: None, error: Some("变量名为空".into()) });
            continue;
        }
        match expr::eval(&v.expression, &work) {
            Ok(val) => {
                work.insert(v.name.trim().to_owned(), val);
                out.push(ParamEval { value: Some(val), error: None });
            }
            Err(e) => out.push(ParamEval { value: None, error: Some(e) }),
        }
    }
    out
}

fn resolve_param(
    idx: usize,
    params: &[Parameter],
    name_to_idx: &HashMap<String, usize>,
    duplicate: &[bool],
    state: &mut [u8],
    out_vals: &mut [Option<f64>],
    out_errs: &mut [Option<String>],
) {
    if state[idx] == 2 {
        return;
    }
    if state[idx] == 1 {
        if out_errs[idx].is_none() {
            out_errs[idx] = Some("检测到循环引用".to_owned());
        }
        state[idx] = 2;
        return;
    }
    state[idx] = 1;
    let p = &params[idx];
    let name = p.name.trim();
    if name.is_empty() {
        out_errs[idx] = Some("参数名不能为空".to_owned());
        state[idx] = 2;
        return;
    }
    if !expr::is_valid_identifier(name) {
        out_errs[idx] = Some("无效参数名（须以字母/下划线开头，不能与函数或 x/y/z 重名）".to_owned());
        state[idx] = 2;
        return;
    }
    if duplicate[idx] {
        out_errs[idx] = Some("参数名重复".to_owned());
        state[idx] = 2;
        return;
    }
    if p.expression.trim().is_empty() {
        out_errs[idx] = Some("表达式为空".to_owned());
        state[idx] = 2;
        return;
    }
    let ast = match expr::parse(&p.expression) {
        Ok(a) => a,
        Err(e) => {
            out_errs[idx] = Some(e);
            state[idx] = 2;
            return;
        }
    };
    let mut cycle = false;
    let result = {
        let mut lookup = |var: &str| -> Option<f64> {
            if let Some(&j) = name_to_idx.get(var) {
                if state[j] == 1 {
                    cycle = true;
                    return None;
                }
                resolve_param(j, params, name_to_idx, duplicate, state, out_vals, out_errs);
                return out_vals[j];
            }
            expr::builtin_constant(var)
        };
        expr::eval_ast(&ast, &mut lookup)
    };
    match result {
        Ok(v) => {
            out_vals[idx] = Some(v);
            out_errs[idx] = None;
        }
        Err(e) => {
            out_vals[idx] = None;
            out_errs[idx] = Some(if cycle { "检测到循环引用".to_owned() } else { e });
        }
    }
    state[idx] = 2;
}

/// Parse a parameter-sweep list. Accepts `a, b, c`, `a b c`, or `range(start, step, stop)`.
pub fn parse_sweep_values(text: &str, vars: &HashMap<String, f64>) -> Result<Vec<f64>, String> {
    let t = text.trim();
    if t.is_empty() {
        return Err("请输入扫描取值，例如：10, 25, 50, 100".to_owned());
    }
    if let Some(inner) = t.strip_prefix("range(").and_then(|s| s.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
        if parts.len() != 3 {
            return Err("range 需要 3 个参数：range(起点, 步长, 终点)".to_owned());
        }
        let start = expr::eval(parts[0], vars).map_err(|e| format!("起点: {e}"))?;
        let step = expr::eval(parts[1], vars).map_err(|e| format!("步长: {e}"))?;
        let stop = expr::eval(parts[2], vars).map_err(|e| format!("终点: {e}"))?;
        if step == 0.0 || !step.is_finite() {
            return Err("range 的步长不能为 0".to_owned());
        }
        let mut out = Vec::new();
        let eps = 1e-9 * (stop.abs().max(start.abs()).max(1.0));
        let mut v = start;
        let mut guard = 0;
        while (step > 0.0 && v <= stop + eps) || (step < 0.0 && v >= stop - eps) {
            out.push(v);
            guard += 1;
            if guard > 64 {
                return Err("扫描取值超过 64 个，请减少数量".to_owned());
            }
            v = start + step * guard as f64;
        }
        if out.is_empty() {
            return Err("range 没有产生任何取值（检查起点/终点方向）".to_owned());
        }
        return Ok(out);
    }
    let tokens: Vec<&str> = if t.contains(',') || t.contains(';') || t.contains('，') {
        t.split(|c| c == ',' || c == ';' || c == '，')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        t.split_whitespace().collect()
    };
    if tokens.is_empty() {
        return Err("没有可用的扫描取值".to_owned());
    }
    if tokens.len() > 64 {
        return Err("扫描取值超过 64 个，请减少数量".to_owned());
    }
    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let v = expr::eval(tok, vars).map_err(|e| format!("取值 '{tok}': {e}"))?;
        out.push(v);
    }
    Ok(out)
}

/// Default safety cap on the total number of combinations in a parametric sweep.
pub const MAX_SWEEP_COMBINATIONS: usize = 256;

/// How multiple sweep parameter lists are combined into study cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SweepCombineMode {
    /// Full Cartesian product of all parameter value lists.
    #[default]
    Cartesian,
    /// Row-wise zip: all parameter value lists must have equal length.
    Specified,
}

impl SweepCombineMode {
    pub fn label(self) -> &'static str {
        match self {
            SweepCombineMode::Cartesian => "全组合 (Cartesian)",
            SweepCombineMode::Specified => "按行配对 (Specified)",
        }
    }
}

/// One parameter row in a multi-parameter sweep definition.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SweepParamSpec {
    pub parameter: String,
    pub values: String,
}

/// Resolve effective sweep parameter specs, falling back to legacy single-parameter
/// fields when `sweep_params` is empty.
pub fn effective_sweep_specs(study: &StudyConfig) -> Vec<SweepParamSpec> {
    if !study.sweep_params.is_empty() {
        study.sweep_params.clone()
    } else {
        vec![SweepParamSpec {
            parameter: study.sweep_parameter.clone(),
            values: study.sweep_values.clone(),
        }]
    }
}

/// Keep legacy `sweep_parameter` / `sweep_values` synced with row 0 of `sweep_params`.
pub fn sync_legacy_sweep_fields(study: &mut StudyConfig) {
    if let Some(first) = study.sweep_params.first() {
        study.sweep_parameter.clone_from(&first.parameter);
        study.sweep_values.clone_from(&first.values);
    }
}

/// Short summary label listing the swept parameter name(s).
pub fn sweep_summary_label(study: &StudyConfig) -> String {
    let specs = effective_sweep_specs(study);
    let names: Vec<&str> = specs
        .iter()
        .map(|s| s.parameter.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if names.is_empty() {
        "未选择".to_owned()
    } else {
        names.join(", ")
    }
}

/// Format a parameter tuple into a compact, unambiguous case label such as `h_conv=10, q_src=500`.
pub fn format_param_tuple_label(tuple: &[(String, f64)]) -> String {
    tuple
        .iter()
        .map(|(k, v)| {
            let v_str = if v.abs() != 0.0 && (v.abs() < 1e-3 || v.abs() >= 1e6) {
                let s = format!("{v:.6e}");
                if let Some((mant, exp)) = s.split_once('e') {
                    format!("{}e{exp}", mant.trim_end_matches('0').trim_end_matches('.'))
                } else {
                    s
                }
            } else {
                let s = format!("{v:.6}");
                s.trim_end_matches('0').trim_end_matches('.').to_owned()
            };
            format!("{k}={v_str}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Expand the configured parametric sweep into concrete `(param_name, value)` tuples.
///
/// Validates duplicate parameter names, missing/unresolvable parameters, equal list
/// lengths in `Specified` mode, and enforces `MAX_SWEEP_COMBINATIONS`.
pub fn expand_sweep_combinations(
    study: &StudyConfig,
    params: &HashMap<String, f64>,
) -> Result<Vec<Vec<(String, f64)>>, String> {
    let specs = effective_sweep_specs(study);
    if specs.is_empty() {
        return Err("请至少添加一个扫描参数".to_owned());
    }
    let mut seen = std::collections::HashSet::new();
    let mut columns: Vec<(String, Vec<f64>)> = Vec::with_capacity(specs.len());
    for spec in &specs {
        let name = spec.parameter.trim();
        if name.is_empty() {
            return Err("请选择要扫描的参数".to_owned());
        }
        if !seen.insert(name.to_owned()) {
            return Err(format!("扫描参数 '{name}' 重复，请移除重复项"));
        }
        if !params.contains_key(name) {
            return Err(format!("扫描参数 '{name}' 不存在或无法求值"));
        }
        let values = parse_sweep_values(&spec.values, params)
            .map_err(|e| format!("参数 '{name}' 取值无效: {e}"))?;
        columns.push((name.to_owned(), values));
    }

    match study.sweep_combine_mode {
        SweepCombineMode::Cartesian => {
            let mut total: usize = 1;
            for (_, vals) in &columns {
                total = total.saturating_mul(vals.len());
                if total > MAX_SWEEP_COMBINATIONS {
                    return Err(format!(
                        "参数扫描组合总数超过安全上限 {MAX_SWEEP_COMBINATIONS} 组，请减少参数数量或取值个数"
                    ));
                }
            }
            let mut combos: Vec<Vec<(String, f64)>> = vec![Vec::with_capacity(columns.len())];
            for (name, vals) in &columns {
                let mut next = Vec::with_capacity(combos.len() * vals.len());
                for prefix in &combos {
                    for &v in vals {
                        let mut row = prefix.clone();
                        row.push((name.clone(), v));
                        next.push(row);
                    }
                }
                combos = next;
            }
            Ok(combos)
        }
        SweepCombineMode::Specified => {
            let (first_name, first_vals) = &columns[0];
            let expected = first_vals.len();
            for (name, vals) in &columns[1..] {
                if vals.len() != expected {
                    return Err(format!(
                        "按行配对模式下各参数取值数量必须一致：'{first_name}' 有 {expected} 个，'{name}' 有 {} 个",
                        vals.len()
                    ));
                }
            }
            if expected > MAX_SWEEP_COMBINATIONS {
                return Err(format!(
                    "参数扫描组合总数 {expected} 超过安全上限 {MAX_SWEEP_COMBINATIONS} 组，请减少取值个数"
                ));
            }
            let mut combos = Vec::with_capacity(expected);
            for row_idx in 0..expected {
                let row = columns
                    .iter()
                    .map(|(name, vals)| (name.clone(), vals[row_idx]))
                    .collect();
                combos.push(row);
            }
            Ok(combos)
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub fn label(self) -> &'static str {
        match self {
            Axis::X => "X",
            Axis::Y => "Y",
            Axis::Z => "Z",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum BooleanOp {
    Union,
    Difference,
    Intersection,
}

impl BooleanOp {
    pub fn label(self) -> &'static str {
        match self {
            BooleanOp::Union => "并集",
            BooleanOp::Difference => "差集",
            BooleanOp::Intersection => "交集",
        }
    }

    pub fn symbol(self) -> &'static str {
        match self {
            BooleanOp::Union => "∪",
            BooleanOp::Difference => "−",
            BooleanOp::Intersection => "∩",
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            BooleanOp::Union => "union",
            BooleanOp::Difference => "difference",
            BooleanOp::Intersection => "intersection",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum GeometryFinalization {
    /// COMSOL "形成联合体": weld touching domains into a conforming mesh sharing nodes on interfaces.
    #[default]
    FormUnion,
    /// COMSOL "形成装配": keep domains independent without welding interface nodes.
    FormAssembly,
}

fn default_finalization_legacy() -> GeometryFinalization {
    // Legacy project files predate FormUnion; keep their un-welded meshes unchanged.
    GeometryFinalization::FormAssembly
}

impl GeometryFinalization {
    pub fn label(self) -> &'static str {
        match self {
            GeometryFinalization::FormUnion => "形成联合体",
            GeometryFinalization::FormAssembly => "形成装配",
        }
    }

    pub fn short_desc(self) -> &'static str {
        match self {
            GeometryFinalization::FormUnion => "共形合并相邻域节点并消除内部重合界面（默认）",
            GeometryFinalization::FormAssembly => "各域保持独立节点与边界，并为接触面自动创建一致对（Identity Pair）",
        }
    }
}

/// COMSOL "一致对" (Identity Pair) created automatically on touching faces under FormAssembly.
/// When enabled, field continuity is enforced across the source and destination boundaries
/// (consistent mortar/penalty coupling in the internal FEM solver, and Elmer `Mortar BC` in SIF export).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct IdentityPair {
    pub id: u32,
    pub name: String,
    pub enabled: bool,
    pub domain_a: usize,
    pub domain_b: usize,
    pub source_boundaries: Vec<u32>,
    pub destination_boundaries: Vec<u32>,
    /// Stable key identifying the contacting domain pair (e.g. "0|1") so user overrides survive rebuilds.
    #[serde(default)]
    pub key: String,
    /// Optional finite thermal contact conductance h_c [W/(m^2*K)]. Empty/0 = ideal continuity penalty.
    #[serde(default)]
    pub thermal_conductance: String,
    /// Optional mechanical normal penalty contact stiffness k_n [N/m^3]. Empty/0 = bonded 3D continuity.
    #[serde(default)]
    pub contact_stiffness: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum GeometryKind {
    Box {
        width: String,
        depth: String,
        height: String,
    },
    Cylinder {
        radius: String,
        height: String,
    },
    Sphere {
        radius: String,
    },
    Imported {
        #[serde(default)]
        source: String,
        triangles: Vec<[[f32; 3]; 3]>,
        /// Symbolic uniform scale expression applied at geometry resolution (default "1").
        #[serde(default = "default_imported_scale")]
        scale: String,
    },
    Cone {
        bottom_radius: String,
        top_radius: String,
        height: String,
    },
    Torus {
        major_radius: String,
        minor_radius: String,
    },
    Extrude2D {
        /// Semicolon-separated 2D vertices `u0,v0; u1,v1; ...` on `plane` (each coordinate may be a parameter expression).
        polygon: String,
        height: String,
        #[serde(default)]
        plane: WorkPlane,
        /// Optional 2D corner fillet radius [m] (empty or "0" = sharp corners).
        #[serde(default)]
        fillet_radius: String,
    },
    Revolve2D {
        /// Semicolon-separated 2D profile vertices `u0,v0; u1,v1; ...` on `plane` with u >= 0.
        polygon: String,
        /// Revolution angle in degrees in `(0, 360]` (default `"360"`).
        #[serde(default = "default_revolve_angle")]
        angle_deg: String,
        /// Work plane carrying the 2D profile; revolves around the plane's V axis (default XZ -> Z axis).
        #[serde(default = "default_revolve_plane")]
        plane: WorkPlane,
        /// Optional 2D corner fillet radius [m] applied to the profile before revolving.
        #[serde(default)]
        fillet_radius: String,
        /// Angular segments for preview (clamped 8..=128, default 32).
        #[serde(default = "default_revolve_segments")]
        segments: usize,
    },
    Fillet {
        source: Box<GeometryFeature>,
        /// 3D edge fillet radius [m] (> 0).
        radius: String,
    },
    Mirror {
        source: Box<GeometryFeature>,
        axis: MirrorAxis,
        /// Coordinate of the mirror plane along `axis` (e.g. "0" for x = 0).
        offset: String,
    },
    Boolean {
        op: BooleanOp,
        a: Box<GeometryFeature>,
        b: Box<GeometryFeature>,
    },
}

fn default_imported_scale() -> String {
    "1".to_owned()
}

fn default_revolve_angle() -> String {
    "360".to_owned()
}

fn default_revolve_plane() -> WorkPlane {
    WorkPlane::XZ
}

fn default_revolve_segments() -> usize {
    32
}

/// 2D sketch work plane with a right-handed local frame `(U, V, W)` where `U x V = W`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum WorkPlane {
    /// U = +X, V = +Y, W = +Z
    #[default]
    XY,
    /// U = +X (radial r for Revolve2D), V = +Z, W = -Y
    XZ,
    /// U = +Y, V = +Z, W = +X
    YZ,
}

impl WorkPlane {
    pub fn label(self) -> &'static str {
        match self {
            WorkPlane::XY => "XY 平面 (法向 Z)",
            WorkPlane::XZ => "XZ 平面 (法向 Y)",
            WorkPlane::YZ => "YZ 平面 (法向 X)",
        }
    }

    pub fn axis_labels(self) -> (&'static str, &'static str) {
        match self {
            WorkPlane::XY => ("X", "Y"),
            WorkPlane::XZ => ("X (r)", "Z"),
            WorkPlane::YZ => ("Y", "Z"),
        }
    }

    /// Right-handed orthonormal basis `(U, V, W)` with `U × V = W`.
    pub fn basis_arrays(self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        match self {
            WorkPlane::XY => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            WorkPlane::XZ => ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]),
            WorkPlane::YZ => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum MirrorAxis {
    #[default]
    X,
    Y,
    Z,
}

impl MirrorAxis {
    pub fn label(self) -> &'static str {
        match self {
            MirrorAxis::X => "YZ 平面 (X 镜像)",
            MirrorAxis::Y => "XZ 平面 (Y 镜像)",
            MirrorAxis::Z => "XY 平面 (Z 镜像)",
        }
    }
}

impl GeometryKind {
    pub fn kind_label(&self) -> &'static str {
        match self {
            GeometryKind::Box { .. } => "长方体",
            GeometryKind::Cylinder { .. } => "圆柱体",
            GeometryKind::Sphere { .. } => "球体",
            GeometryKind::Cone { .. } => "圆台/圆锥",
            GeometryKind::Torus { .. } => "圆环",
            GeometryKind::Extrude2D { .. } => "2D 拉伸",
            GeometryKind::Revolve2D { .. } => "2D 旋转",
            GeometryKind::Fillet { .. } => "3D 倒角/圆角",
            GeometryKind::Mirror { .. } => "镜像体",
            GeometryKind::Imported { .. } => "导入网格",
            GeometryKind::Boolean { op, .. } => op.label(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeometryFeature {
    pub name: String,
    pub kind: GeometryKind,
    /// Center position expressions (x, y, z) in metres.
    pub position: [String; 3],
    /// Index into `Project::materials`.
    pub material: usize,
}

impl GeometryFeature {
    pub fn box_feature(name: &str, w: &str, d: &str, h: &str, material: usize) -> Self {
        Self {
            name: name.to_owned(),
            kind: GeometryKind::Box {
                width: w.to_owned(),
                depth: d.to_owned(),
                height: h.to_owned(),
            },
            position: ["0".to_owned(), "0".to_owned(), format!("({h})/2")],
            material,
        }
    }
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

fn default_youngs_modulus() -> String {
    "7.0e10".to_owned()
}

fn default_poisson_ratio() -> String {
    "0.33".to_owned()
}

fn default_thermal_expansion() -> String {
    "1.2e-5".to_owned()
}

fn default_viscosity() -> String {
    "1.0e-3".to_owned()
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MaterialDef {
    pub name: String,
    /// Thermal conductivity [W/(m*K)].
    pub k: String,
    /// Density [kg/m^3].
    pub rho: String,
    /// Specific heat capacity [J/(kg*K)].
    pub cp: String,
    /// Relative permittivity [-].
    pub eps_r: String,
    /// Electrical conductivity [S/m].
    pub sigma: String,
    /// Young's modulus E [Pa].
    #[serde(default = "default_youngs_modulus")]
    pub youngs_modulus: String,
    /// Poisson's ratio ν [-].
    #[serde(default = "default_poisson_ratio")]
    pub poisson_ratio: String,
    /// Coefficient of thermal expansion α [1/K].
    #[serde(default = "default_thermal_expansion")]
    pub thermal_expansion: String,
    /// Dynamic viscosity μ [Pa·s] for laminar flow / conjugate heat transfer.
    #[serde(default = "default_viscosity")]
    pub mu: String,
    /// Linear temperature coefficient for thermal conductivity α_k [1/K]: k(T) = k0 * (1 + α_k*(T - T_ref)).
    #[serde(default)]
    pub k_temp_coeff: String,
    /// Linear resistivity temperature coefficient α_σ [1/K]: σ(T) = σ0 / (1 + α_σ*(T - T_ref)).
    #[serde(default)]
    pub sigma_temp_coeff: String,
    /// Exponential temperature coefficient for viscosity β_μ [1/K]: μ(T) = μ0 * exp(-β_μ*(T - T_ref)).
    #[serde(default)]
    pub mu_temp_coeff: String,
    /// Reference temperature T_ref [K] for temperature-dependent properties.
    #[serde(default = "default_ref_temp")]
    pub ref_temp: String,
    /// Initial von Mises yield stress σ_y [Pa] for J2 elastoplasticity (empty = purely elastic).
    #[serde(default)]
    pub yield_stress: String,
    /// Linear isotropic hardening modulus H [Pa] for J2 elastoplasticity (empty/0 = ideally plastic).
    #[serde(default)]
    pub hardening_modulus: String,
    #[serde(default)]
    pub note: String,
}

fn default_ref_temp() -> String {
    "293.15".to_owned()
}

fn default_feature_angle_deg() -> f64 {
    35.0
}

impl MaterialDef {
    pub fn new(
        name: &str,
        k: &str,
        rho: &str,
        cp: &str,
        eps_r: &str,
        sigma: &str,
        note: &str,
    ) -> Self {
        Self {
            name: name.to_owned(),
            k: k.to_owned(),
            rho: rho.to_owned(),
            cp: cp.to_owned(),
            eps_r: eps_r.to_owned(),
            sigma: sigma.to_owned(),
            youngs_modulus: default_youngs_modulus(),
            poisson_ratio: default_poisson_ratio(),
            thermal_expansion: default_thermal_expansion(),
            mu: default_viscosity(),
            k_temp_coeff: String::new(),
            sigma_temp_coeff: String::new(),
            mu_temp_coeff: String::new(),
            ref_temp: default_ref_temp(),
            yield_stress: String::new(),
            hardening_modulus: String::new(),
            note: note.to_owned(),
        }
    }

    pub fn with_plasticity(mut self, yield_stress: &str, hardening_modulus: &str) -> Self {
        self.yield_stress = yield_stress.to_owned();
        self.hardening_modulus = hardening_modulus.to_owned();
        self
    }

    pub fn with_temp_coeffs(
        mut self,
        k_alpha: &str,
        sigma_alpha: &str,
        mu_beta: &str,
        ref_temp: &str,
    ) -> Self {
        self.k_temp_coeff = k_alpha.to_owned();
        self.sigma_temp_coeff = sigma_alpha.to_owned();
        self.mu_temp_coeff = mu_beta.to_owned();
        self.ref_temp = ref_temp.to_owned();
        self
    }

    /// Evaluate temperature-dependent thermal conductivity k(T) [W/(m*K)].
    pub fn eval_k(k0: f64, alpha_k: f64, temp: f64, t_ref: f64) -> f64 {
        let factor = (1.0 + alpha_k * (temp - t_ref)).clamp(0.05, 20.0);
        (k0 * factor).max(1e-9)
    }

    /// Evaluate temperature-dependent electrical conductivity σ(T) [S/m].
    pub fn eval_sigma(sigma0: f64, alpha_sigma: f64, temp: f64, t_ref: f64) -> f64 {
        let denom = (1.0 + alpha_sigma * (temp - t_ref)).clamp(0.05, 50.0);
        (sigma0 / denom).max(1e-18)
    }

    /// Evaluate temperature-dependent dynamic viscosity μ(T) [Pa*s].
    pub fn eval_mu(mu0: f64, beta_mu: f64, temp: f64, t_ref: f64) -> f64 {
        let exponent = (-beta_mu * (temp - t_ref)).clamp(-3.0, 3.0);
        (mu0 * exponent.exp()).max(1e-9)
    }

    /// Evaluate temperature-dependent thermal conductivity k(T) and analytical dk/dT.
    pub fn eval_k_and_dk(k0: f64, alpha_k: f64, temp: f64, t_ref: f64) -> (f64, f64) {
        let raw = 1.0 + alpha_k * (temp - t_ref);
        let factor = raw.clamp(0.05, 20.0);
        let k_raw = k0 * factor;
        let k = k_raw.max(1e-9);
        let dk = if raw > 0.05 && raw < 20.0 && k_raw > 1e-9 {
            k0 * alpha_k
        } else {
            0.0
        };
        (k, dk)
    }

    /// Evaluate temperature-dependent electrical conductivity σ(T) and analytical dσ/dT.
    pub fn eval_sigma_and_dsigma(sigma0: f64, alpha_sigma: f64, temp: f64, t_ref: f64) -> (f64, f64) {
        let raw = 1.0 + alpha_sigma * (temp - t_ref);
        let denom = raw.clamp(0.05, 50.0);
        let sig_raw = sigma0 / denom;
        let sig = sig_raw.max(1e-18);
        let dsig = if raw > 0.05 && raw < 50.0 && sig_raw > 1e-18 {
            -sigma0 * alpha_sigma / (denom * denom)
        } else {
            0.0
        };
        (sig, dsig)
    }

    /// Evaluate temperature-dependent dynamic viscosity μ(T) and analytical dμ/dT.
    pub fn eval_mu_and_dmu(mu0: f64, beta_mu: f64, temp: f64, t_ref: f64) -> (f64, f64) {
        let raw = -beta_mu * (temp - t_ref);
        let exponent = raw.clamp(-3.0, 3.0);
        let mu_raw = mu0 * exponent.exp();
        let mu = mu_raw.max(1e-9);
        let dmu = if raw > -3.0 && raw < 3.0 && mu_raw > 1e-9 {
            -beta_mu * mu_raw
        } else {
            0.0
        };
        (mu, dmu)
    }

    pub fn with_elasticity(mut self, youngs_modulus: &str, poisson_ratio: &str) -> Self {
        self.youngs_modulus = youngs_modulus.to_owned();
        self.poisson_ratio = poisson_ratio.to_owned();
        self
    }

    pub fn with_thermal_expansion(mut self, alpha: &str) -> Self {
        self.thermal_expansion = alpha.to_owned();
        self
    }

    pub fn with_viscosity(mut self, mu: &str) -> Self {
        self.mu = mu.to_owned();
        self
    }
}

/// Built-in material library (also copied into new projects).
pub fn builtin_materials() -> Vec<MaterialDef> {
    const SPECS: &[(&str, &str, &str, &str, &str, &str, &str, &str, &str, &str, &str)] = &[
        ("铜", "400", "8960", "385", "1.0", "5.96e7", "1.1e11", "0.34", "1.65e-5", "1.0", "高导热、高导电金属，常用于散热与电极"),
        ("铝", "k_al", "2700", "900", "1.0", "3.77e7", "7.0e10", "0.33", "2.31e-5", "1.0", "轻质散热结构常用材料"),
        ("水", "0.60", "998", "4182", "80.1", "5.5e-6", "2.2e9", "0.49", "2.07e-4", "1.002e-3", "高比热、高相对介电常数液体"),
        ("空气", "0.026", "1.204", "1005", "1.0006", "1e-12", "1.4e5", "0.0", "3.43e-3", "1.81e-5", "自然对流与绝缘环境介质"),
        ("硅", "148", "2330", "712", "11.7", "1e-12", "1.7e11", "0.28", "2.6e-6", "1.0", "半导体芯片衬底材料"),
        ("玻璃", "1.05", "2500", "840", "4.5", "1e-14", "7.0e10", "0.22", "8.5e-6", "1.0", "常见绝缘与封装材料"),
        ("结构钢", "44.5", "7850", "475", "1.0", "4.03e6", "2.0e11", "0.30", "1.2e-5", "1.0", "常用承力结构金属材料"),
    ];
    SPECS
        .iter()
        .map(|&(name, k, rho, cp, eps_r, sigma, e, nu, alpha, mu, desc)| {
            MaterialDef::new(name, k, rho, cp, eps_r, sigma, desc)
                .with_elasticity(e, nu)
                .with_thermal_expansion(alpha)
                .with_viscosity(mu)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Physics
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum PhysicsKind {
    HeatTransfer,
    Electrostatics,
    ElectricCurrents,
    JouleHeating,
    SolidMechanics,
    ThermalStress,
    ElectroThermalStress,
    LaminarFlow,
    ConjugateHeatTransfer,
}

impl PhysicsKind {
    pub fn is_structural(self) -> bool {
        matches!(
            self,
            PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress
        )
    }

    pub fn uses_fluid(self) -> bool {
        matches!(
            self,
            PhysicsKind::LaminarFlow | PhysicsKind::ConjugateHeatTransfer
        )
    }

    pub fn uses_heat(self) -> bool {
        matches!(
            self,
            PhysicsKind::HeatTransfer
                | PhysicsKind::JouleHeating
                | PhysicsKind::ThermalStress
                | PhysicsKind::ElectroThermalStress
                | PhysicsKind::ConjugateHeatTransfer
        )
    }

    pub fn uses_current(self) -> bool {
        matches!(
            self,
            PhysicsKind::ElectricCurrents | PhysicsKind::JouleHeating | PhysicsKind::ElectroThermalStress
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            PhysicsKind::HeatTransfer => "固体传热",
            PhysicsKind::Electrostatics => "静电场",
            PhysicsKind::ElectricCurrents => "静电流场",
            PhysicsKind::JouleHeating => "焦耳热（电热耦合）",
            PhysicsKind::SolidMechanics => "固体力学（线弹性）",
            PhysicsKind::ThermalStress => "热应力（热-力耦合）",
            PhysicsKind::ElectroThermalStress => "焦耳热应力（电-热-力耦合）",
            PhysicsKind::LaminarFlow => "层流（Navier-Stokes）",
            PhysicsKind::ConjugateHeatTransfer => "共轭传热（流-热耦合）",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            PhysicsKind::HeatTransfer => "固体传热",
            PhysicsKind::Electrostatics => "静电场",
            PhysicsKind::ElectricCurrents => "静电流场",
            PhysicsKind::JouleHeating => "焦耳热",
            PhysicsKind::SolidMechanics => "固体力学",
            PhysicsKind::ThermalStress => "热应力",
            PhysicsKind::ElectroThermalStress => "电热力",
            PhysicsKind::LaminarFlow => "层流",
            PhysicsKind::ConjugateHeatTransfer => "共轭传热",
        }
    }

    pub fn field_name(self) -> &'static str {
        match self {
            PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer => "温度",
            PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents => "电势",
            PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress => "位移模长",
            PhysicsKind::LaminarFlow => "速度模长",
        }
    }

    pub fn field_symbol(self) -> &'static str {
        match self {
            PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer => "T",
            PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents => "V",
            PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress => "|u|",
            PhysicsKind::LaminarFlow => "|u|",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer => "K",
            PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents => "V",
            PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress => "m",
            PhysicsKind::LaminarFlow => "m/s",
        }
    }

    pub fn flux_unit(self) -> &'static str {
        match self {
            PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer => "W",
            PhysicsKind::Electrostatics => "C",
            PhysicsKind::ElectricCurrents => "A",
            PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress => "N",
            PhysicsKind::LaminarFlow => "m³/s",
        }
    }

    pub fn source_label(self) -> &'static str {
        match self {
            PhysicsKind::HeatTransfer => "热源 Q [W/m³]",
            PhysicsKind::Electrostatics => "体电荷密度 ρ [C/m³]",
            PhysicsKind::ElectricCurrents => "体电流源 Qj [A/m³]",
            PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer => "附加体热源 Q [W/m³]",
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress
            | PhysicsKind::LaminarFlow => "体积力 f [N/m³] (fx, fy, fz)",
        }
    }

    pub fn property_label(self) -> &'static str {
        match self {
            PhysicsKind::HeatTransfer => "导热系数 k [W/(m·K)]",
            PhysicsKind::Electrostatics => "相对介电常数 εr [-]",
            PhysicsKind::ElectricCurrents => "电导率 σ [S/m]",
            PhysicsKind::JouleHeating => "导热系数 k 与电导率 σ",
            PhysicsKind::SolidMechanics => "杨氏模量 E [Pa] 与泊松比 ν [-]",
            PhysicsKind::ThermalStress => "k、E、ν 与热膨胀系数 α [1/K]",
            PhysicsKind::ElectroThermalStress => "σ、k、E、ν 与热膨胀系数 α [1/K]",
            PhysicsKind::LaminarFlow => "密度 ρ [kg/m³] 与动力粘度 μ [Pa·s]",
            PhysicsKind::ConjugateHeatTransfer => "ρ、μ、导热系数 k 与比热容 Cp",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DomainCondition {
    pub domain: usize,
    pub expression: String,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum HeatBcKind {
    Temperature,
    HeatFlux,
    Convection,
}

impl HeatBcKind {
    pub fn label(self) -> &'static str {
        match self {
            HeatBcKind::Temperature => "固定温度",
            HeatBcKind::HeatFlux => "向内热通量",
            HeatBcKind::Convection => "对流换热",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeatBc {
    pub id: u32,
    pub boundary: u32,
    pub kind: HeatBcKind,
    /// Temperature [K] or inward heat flux [W/m²].
    pub value: String,
    /// Convective heat transfer coefficient [W/(m²·K)].
    pub h: String,
    /// Ambient temperature [K].
    pub t_inf: String,
    /// Name of the Box Selection this boundary condition was created from; the
    /// app re-resolves the boundary ids from the selection's spatial box after
    /// every geometry rebuild, so split / array / mirror cannot shift them.
    #[serde(default)]
    pub selection: Option<String>,
    /// Optional reference to a project-level `NamedSelection` ID.
    #[serde(default)]
    pub named_selection_id: Option<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ElectroBcKind {
    Ground,
    Potential,
    SurfaceCharge,
}

impl ElectroBcKind {
    pub fn label(self) -> &'static str {
        match self {
            ElectroBcKind::Ground => "接地 (V = 0)",
            ElectroBcKind::Potential => "固定电势",
            ElectroBcKind::SurfaceCharge => "表面电荷密度",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ElectroBc {
    pub id: u32,
    pub boundary: u32,
    pub kind: ElectroBcKind,
    /// Potential [V] or surface charge density [C/m²].
    pub value: String,
    #[serde(default)]
    pub selection: Option<String>,
    /// Optional reference to a project-level `NamedSelection` ID.
    #[serde(default)]
    pub named_selection_id: Option<String>,
}

/// A COMSOL-style Box Selection: a world-space axis-aligned box plus the
/// boundary condition it applies. Boundary ids are resolved from the box at
/// build time, so geometry rebuilds (split, array, mirror, scale) cannot make
/// the condition point at the wrong face.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoxSelectionDef {
    pub name: String,
    /// World-space minimum corner, x / y / z expressions.
    pub min: [String; 3],
    /// World-space maximum corner, x / y / z expressions.
    pub max: [String; 3],
    pub kind: HeatBcKind,
    /// Temperature [K] or inward heat flux [W/m²].
    pub value: String,
    /// Convective heat transfer coefficient [W/(m²·K)].
    pub h: String,
    /// Ambient temperature [K].
    pub t_inf: String,
}

/// Selection rule backing a project-level `NamedSelection`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SelectionRule {
    /// Explicit list of persistent entity references with geometric signatures
    /// used for deterministic rebinding across remeshing / parameter tweaks.
    ExplicitEntities {
        entities: Vec<crate::topology::EntityRef>,
    },
    /// World-space axis-aligned bounding box (expressions evaluated against parameters).
    BoundingBox {
        min: [String; 3],
        max: [String; 3],
    },
    /// Native CAD / physical group reference (e.g., STEP/BREP/Gmsh group).
    NativeGroup {
        #[serde(default)]
        tag: Option<i64>,
        name: String,
    },
}

/// Unified project-level Named Selection across Domain / Face / Edge / Vertex.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NamedSelection {
    /// Stable unique identifier (e.g., `"ns_1"`, `"ns_box_sel_bottom"`).
    pub id: String,
    /// User-editable display name.
    pub name: String,
    /// Topological entity dimension targeted by this selection.
    pub dim: crate::topology::EntityDim,
    /// Rule defining which entities belong to this selection.
    pub rule: SelectionRule,
    /// Runtime-resolved entity IDs in the current mesh's `TopologyTable`.
    #[serde(default)]
    pub resolved_ids: Vec<u32>,
    /// Runtime resolution status (`Resolved` / `Partial` / `Unresolved`).
    #[serde(default)]
    pub status: crate::topology::RebindStatus,
    /// Diagnostic explanation when `status` is `Partial` or `Unresolved`.
    #[serde(default)]
    pub status_message: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HeatPhysics {
    pub domain_sources: Vec<DomainCondition>,
    pub boundaries: Vec<HeatBc>,
    /// Enable 2D axisymmetric (r = X >= 0, z = Z) cylindrical coordinate assembly for
    /// standalone HeatTransfer / JouleHeating studies.
    #[serde(default)]
    pub axisymmetric: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ElectroPhysics {
    pub domain_sources: Vec<DomainCondition>,
    pub boundaries: Vec<ElectroBc>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum CurrentBcKind {
    Ground,
    Potential,
    NormalCurrentDensity,
}

impl CurrentBcKind {
    pub fn label(self) -> &'static str {
        match self {
            CurrentBcKind::Ground => "接地 (V = 0)",
            CurrentBcKind::Potential => "固定电势",
            CurrentBcKind::NormalCurrentDensity => "法向电流密度",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CurrentBc {
    pub id: u32,
    pub boundary: u32,
    pub kind: CurrentBcKind,
    /// Potential [V] or inward normal current density [A/m²].
    pub value: String,
    #[serde(default)]
    pub selection: Option<String>,
    /// Optional reference to a project-level `NamedSelection` ID.
    #[serde(default)]
    pub named_selection_id: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CurrentPhysics {
    pub domain_sources: Vec<DomainCondition>,
    pub boundaries: Vec<CurrentBc>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum SolidBcKind {
    FixedConstraint,
    PrescribedDisplacement,
    BoundaryLoad,
    Roller,
}

impl SolidBcKind {
    pub fn label(self) -> &'static str {
        match self {
            SolidBcKind::FixedConstraint => "固定约束 (u = 0)",
            SolidBcKind::PrescribedDisplacement => "指定位移 (u = u0)",
            SolidBcKind::BoundaryLoad => "边界载荷 (t [N/m²])",
            SolidBcKind::Roller => "辊支承 (u·n = 0)",
        }
    }
}

fn default_dof_mask() -> [bool; 3] {
    [true, true, true]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolidBc {
    pub id: u32,
    pub boundary: u32,
    pub kind: SolidBcKind,
    /// Prescribed displacement [m] or surface traction [N/m²] along (x, y, z).
    #[serde(default = "default_point_expr")]
    pub values: [String; 3],
    /// Component mask for `PrescribedDisplacement` (true = constrained).
    #[serde(default = "default_dof_mask")]
    pub mask: [bool; 3],
    #[serde(default)]
    pub selection: Option<String>,
    /// Optional reference to a project-level `NamedSelection` ID.
    #[serde(default)]
    pub named_selection_id: Option<String>,
}

fn default_ref_temperature() -> String {
    "293.15".to_owned()
}

fn default_plane_thickness() -> String {
    "0.01".to_owned()
}

/// Structural mechanics dimension / constitutive assumption.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum SolidFormulation {
    /// Standard 3D solid mechanics.
    #[default]
    Full3D,
    /// 2D Plane Stress in XY plane (σ_zz = τ_xz = τ_yz = 0, u_z = 0).
    PlaneStress,
    /// 2D Plane Strain in XY plane (ε_zz = γ_xz = γ_yz = 0, u_z = 0).
    PlaneStrain,
    /// 2D Axisymmetric in r-z (XZ) plane (r = X >= 0, u_θ = u_y = 0, hoop strain ε_θ = u_r / r).
    Axisymmetric2D,
}

impl SolidFormulation {
    pub fn label(self) -> &'static str {
        match self {
            SolidFormulation::Full3D => "3D 实体",
            SolidFormulation::PlaneStress => "2D 平面应力 (XY)",
            SolidFormulation::PlaneStrain => "2D 平面应变 (XY)",
            SolidFormulation::Axisymmetric2D => "2D 轴对称 (r-z)",
        }
    }

    pub fn is_2d(self) -> bool {
        !matches!(self, SolidFormulation::Full3D)
    }

    pub fn all() -> [SolidFormulation; 4] {
        [
            SolidFormulation::Full3D,
            SolidFormulation::PlaneStress,
            SolidFormulation::PlaneStrain,
            SolidFormulation::Axisymmetric2D,
        ]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SolidPhysics {
    pub domain_sources: Vec<DomainCondition>,
    pub boundaries: Vec<SolidBc>,
    /// Strain-free reference temperature T_ref [K] for thermal expansion.
    #[serde(default = "default_ref_temperature")]
    pub ref_temperature: String,
    /// Structural formulation (3D, 2D Plane Stress, 2D Plane Strain, or 2D Axisymmetric).
    #[serde(default)]
    pub formulation: SolidFormulation,
    /// Out-of-plane reference thickness [m] for 2D Plane Stress / Plane Strain.
    #[serde(default = "default_plane_thickness")]
    pub thickness: String,
}

impl Default for SolidPhysics {
    fn default() -> Self {
        Self {
            domain_sources: Vec::new(),
            boundaries: Vec::new(),
            ref_temperature: default_ref_temperature(),
            formulation: SolidFormulation::Full3D,
            thickness: default_plane_thickness(),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum FluidBcKind {
    Inlet,
    Outlet,
    Wall,
    Symmetry,
}

impl FluidBcKind {
    pub fn label(self) -> &'static str {
        match self {
            FluidBcKind::Inlet => "速度入口 (u = u0)",
            FluidBcKind::Outlet => "压力出口 (p = p0)",
            FluidBcKind::Wall => "无滑移壁面 (u = 0)",
            FluidBcKind::Symmetry => "对称面 (u·n = 0)",
        }
    }
}

fn default_zero_str() -> String {
    "0".to_owned()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FluidBc {
    pub id: u32,
    pub boundary: u32,
    pub kind: FluidBcKind,
    /// Prescribed velocity [m/s] along (x, y, z) for `Inlet`.
    #[serde(default = "default_point_expr")]
    pub velocity: [String; 3],
    /// Prescribed pressure [Pa] for `Outlet`.
    #[serde(default = "default_zero_str")]
    pub pressure: String,
    #[serde(default)]
    pub selection: Option<String>,
    /// Optional reference to a project-level `NamedSelection` ID.
    #[serde(default)]
    pub named_selection_id: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FluidPhysics {
    /// Active fluid domain indices (empty = all domains are fluid; non-empty separates fluid/solid in CHT).
    #[serde(default)]
    pub fluid_domains: Vec<usize>,
    pub domain_sources: Vec<DomainCondition>,
    pub boundaries: Vec<FluidBc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicsConfig {
    pub kind: PhysicsKind,
    pub heat: HeatPhysics,
    pub electro: ElectroPhysics,
    #[serde(default)]
    pub current: CurrentPhysics,
    #[serde(default)]
    pub solid: SolidPhysics,
    #[serde(default)]
    pub fluid: FluidPhysics,
}

impl PhysicsConfig {
    /// Whether the active physics interface is configured in 2D axisymmetric (r-z) mode.
    pub fn is_axisymmetric_active(&self) -> bool {
        if self.kind.is_structural() {
            self.solid.formulation == SolidFormulation::Axisymmetric2D
        } else if matches!(self.kind, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating) {
            self.heat.axisymmetric
        } else {
            false
        }
    }
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            kind: PhysicsKind::HeatTransfer,
            heat: HeatPhysics::default(),
            electro: ElectroPhysics::default(),
            current: CurrentPhysics::default(),
            solid: SolidPhysics::default(),
            fluid: FluidPhysics::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Mesh, study, results, external solver
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum MeshPreset {
    ExtremelyCoarse,
    Coarser,
    Normal,
    Finer,
    ExtremelyFine,
}

impl MeshPreset {
    pub const ALL: [MeshPreset; 5] = [
        MeshPreset::ExtremelyCoarse,
        MeshPreset::Coarser,
        MeshPreset::Normal,
        MeshPreset::Finer,
        MeshPreset::ExtremelyFine,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MeshPreset::ExtremelyCoarse => "极粗",
            MeshPreset::Coarser => "较粗",
            MeshPreset::Normal => "标准",
            MeshPreset::Finer => "较细",
            MeshPreset::ExtremelyFine => "极细",
        }
    }

    /// Target number of element layers across the longest bounding-box side.
    pub fn factor(self) -> f64 {
        match self {
            MeshPreset::ExtremelyCoarse => 8.0,
            MeshPreset::Coarser => 12.0,
            MeshPreset::Normal => 18.0,
            MeshPreset::Finer => 26.0,
            MeshPreset::ExtremelyFine => 34.0,
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            MeshPreset::ExtremelyCoarse => "最少的单元数量，适合快速预览",
            MeshPreset::Coarser => "较粗网格，求解很快",
            MeshPreset::Normal => "平衡精度与速度的默认网格",
            MeshPreset::Finer => "更细网格，云图更平滑",
            MeshPreset::ExtremelyFine => "最细网格，计算量最大",
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum ElementOrder {
    #[default]
    LinearP1,
    QuadraticP2,
}

impl ElementOrder {
    pub const ALL: [ElementOrder; 2] = [ElementOrder::LinearP1, ElementOrder::QuadraticP2];

    pub fn label(self) -> &'static str {
        match self {
            ElementOrder::LinearP1 => "一阶四面体 (P1)",
            ElementOrder::QuadraticP2 => "二阶四面体 (P2)",
        }
    }
}

pub const MAX_LOCAL_SIZE_RULES: usize = 128;
pub const MIN_CURVATURE_ELEMENTS_PER_2PI: u32 = 4;
pub const MAX_CURVATURE_ELEMENTS_PER_2PI: u32 = 256;

/// Target entity binding for a local mesh size control rule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LocalSizeTarget {
    /// Bind by a project `NamedSelection` ID (Face / Edge / Vertex selections).
    NamedSelection { selection_id: String },
    /// Bind directly to a persistent topological entity `(dim, entity_id)` (Face / Edge / Vertex).
    Entity {
        dim: crate::topology::EntityDim,
        entity_id: u32,
    },
}

impl Default for LocalSizeTarget {
    fn default() -> Self {
        Self::Entity {
            dim: crate::topology::EntityDim::Face,
            entity_id: 1,
        }
    }
}

/// Local mesh size control rule anchored to a Face, Edge, Vertex, or `NamedSelection`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalSizeRule {
    pub id: String,
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub target: LocalSizeTarget,
    /// Minimum target element size at the bound entity [m] (must be > 0 and finite).
    pub h_min: f64,
    /// Transition distance over which element size ramps back to background size [m] (must be > 0 and finite).
    pub dist_max: f64,
}

impl Default for LocalSizeRule {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: "局部尺寸控制".to_owned(),
            enabled: true,
            target: LocalSizeTarget::default(),
            h_min: 0.005,
            dist_max: 0.02,
        }
    }
}

/// Curvature-adaptive mesh refinement configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CurvatureRefinement {
    pub enabled: bool,
    /// Target number of mesh elements per 2π radians (360°) of surface curvature.
    #[serde(default = "default_curvature_elements_per_2pi")]
    pub elements_per_2pi: u32,
    /// Minimum allowed element size floor [m] (must be > 0 and finite when enabled).
    #[serde(default = "default_curvature_min_size")]
    pub min_size: f64,
}

fn default_curvature_elements_per_2pi() -> u32 {
    12
}

fn default_curvature_min_size() -> f64 {
    0.002
}

impl Default for CurvatureRefinement {
    fn default() -> Self {
        Self {
            enabled: false,
            elements_per_2pi: default_curvature_elements_per_2pi(),
            min_size: default_curvature_min_size(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MeshSettings {
    pub preset: MeshPreset,
    #[serde(default = "default_true")]
    pub show_wireframe: bool,
    #[serde(default)]
    pub element_order: ElementOrder,
    /// Per-domain local mesh size multipliers `(domain_index, factor)` (`< 1.0` refines).
    #[serde(default)]
    pub domain_size_factors: Vec<(usize, f64)>,
    /// Face / Edge / Vertex / NamedSelection local size control rules.
    #[serde(default)]
    pub local_size_rules: Vec<LocalSizeRule>,
    /// Curvature-adaptive mesh refinement controls.
    #[serde(default)]
    pub curvature_refinement: CurvatureRefinement,
    /// Optional path to an imported external mesh (.msh or .stl). Empty = built-in geometry mesher.
    #[serde(default)]
    pub imported_mesh_path: String,
    /// Feature angle threshold [deg] used to auto-group boundary faces on imported meshes.
    #[serde(default = "default_feature_angle_deg")]
    pub feature_angle_deg: f64,
    /// Enable error-driven adaptive mesh refinement (AMR) passes during solve.
    #[serde(default)]
    pub amr_enabled: bool,
    /// Maximum number of AMR refinement passes (1..=3).
    #[serde(default = "default_amr_max_passes")]
    pub amr_max_passes: u32,
    /// Fraction of highest-error tetrahedra to mark for refinement in each AMR pass (0.05..=0.6).
    #[serde(default = "default_amr_refine_fraction")]
    pub amr_refine_fraction: f64,
}

impl Default for MeshSettings {
    fn default() -> Self {
        Self {
            preset: MeshPreset::Normal,
            show_wireframe: true,
            element_order: ElementOrder::LinearP1,
            domain_size_factors: Vec::new(),
            local_size_rules: Vec::new(),
            curvature_refinement: CurvatureRefinement::default(),
            imported_mesh_path: String::new(),
            feature_angle_deg: default_feature_angle_deg(),
            amr_enabled: false,
            amr_max_passes: default_amr_max_passes(),
            amr_refine_fraction: default_amr_refine_fraction(),
        }
    }
}

fn default_amr_max_passes() -> u32 {
    1
}

fn default_amr_refine_fraction() -> f64 {
    0.25
}

impl MeshSettings {
    /// Effective mesh size multiplier for `domain` (clamped to `[0.25, 2.0]`, default `1.0`).
    pub fn domain_factor(&self, domain: usize) -> f64 {
        self.domain_size_factors
            .iter()
            .find(|(d, _)| *d == domain)
            .map(|(_, f)| if f.is_finite() { f.clamp(0.25, 2.0) } else { 1.0 })
            .unwrap_or(1.0)
    }

    pub fn set_domain_factor(&mut self, domain: usize, factor: f64) {
        let clamped = if factor.is_finite() { factor.clamp(0.25, 2.0) } else { 1.0 };
        if (clamped - 1.0).abs() < 1e-3 {
            self.domain_size_factors.retain(|(d, _)| *d != domain);
        } else if let Some(entry) = self.domain_size_factors.iter_mut().find(|(d, _)| *d == domain) {
            entry.1 = clamped;
        } else {
            self.domain_size_factors.push((domain, clamped));
            self.domain_size_factors.sort_by_key(|(d, _)| *d);
        }
    }

    /// True when at least one local size rule or curvature refinement is enabled.
    pub fn has_active_local_refinement(&self) -> bool {
        self.curvature_refinement.enabled || self.local_size_rules.iter().any(|r| r.enabled)
    }

    /// Allocate a deterministic unique local size rule ID (`lsr_<n>`) strictly above existing suffixes,
    /// wrapping safely to the lowest free slot if an untrusted rule carries `lsr_{usize::MAX}`.
    pub fn next_local_size_rule_id(&self) -> String {
        let used: std::collections::HashSet<&str> =
            self.local_size_rules.iter().map(|r| r.id.as_str()).collect();
        let max_n = used
            .iter()
            .filter_map(|s| s.strip_prefix("lsr_")?.parse::<usize>().ok())
            .max()
            .unwrap_or(0);
        let mut idx = max_n
            .checked_add(1)
            .map(|n| n.max(self.local_size_rules.len().saturating_add(1)))
            .unwrap_or(1);
        loop {
            let candidate = format!("lsr_{idx}");
            if !used.contains(candidate.as_str()) {
                return candidate;
            }
            idx = idx.checked_add(1).unwrap_or(1);
        }
    }

    /// Smallest active local size floor across enabled local size rules and curvature refinement.
    pub fn smallest_active_size_floor(&self) -> Option<f64> {
        let mut min_h = f64::INFINITY;
        for r in &self.local_size_rules {
            if r.enabled && r.h_min.is_finite() && r.h_min > 0.0 {
                min_h = min_h.min(r.h_min);
            }
        }
        if self.curvature_refinement.enabled
            && self.curvature_refinement.min_size.is_finite()
            && self.curvature_refinement.min_size > 0.0
        {
            min_h = min_h.min(self.curvature_refinement.min_size);
        }
        if min_h.is_finite() { Some(min_h) } else { None }
    }

    /// Strict fail-closed validation of local size rules and curvature refinement settings.
    pub fn validate_local_sizing(&self, named_selections: &[NamedSelection]) -> Result<(), String> {
        if self.local_size_rules.len() > MAX_LOCAL_SIZE_RULES {
            return Err(format!(
                "局部尺寸控制规则数量 ({}) 超过上限 ({MAX_LOCAL_SIZE_RULES})",
                self.local_size_rules.len()
            ));
        }
        for (idx, rule) in self.local_size_rules.iter().enumerate() {
            if !rule.enabled {
                continue;
            }
            let label = if rule.name.trim().is_empty() {
                format!("#{}", idx + 1)
            } else {
                format!("「{}」", rule.name.trim())
            };
            if !rule.h_min.is_finite() || rule.h_min <= 0.0 {
                return Err(format!(
                    "局部尺寸规则 {label} 的目标最小尺寸 h_min ({}) 必须为正有限数",
                    rule.h_min
                ));
            }
            if !rule.dist_max.is_finite() || rule.dist_max <= 0.0 {
                return Err(format!(
                    "局部尺寸规则 {label} 的过渡半径 dist_max ({}) 必须为正有限数",
                    rule.dist_max
                ));
            }
            match &rule.target {
                LocalSizeTarget::Entity { dim, entity_id } => {
                    if *dim == crate::topology::EntityDim::Domain {
                        return Err(format!(
                            "局部尺寸规则 {label} 不支持直接绑定 3D 域，请改用「按几何域倍率」或绑定面/边/点"
                        ));
                    }
                    if *entity_id == 0 {
                        return Err(format!(
                            "局部尺寸规则 {label} 的实体 ID 必须 >= 1"
                        ));
                    }
                }
                LocalSizeTarget::NamedSelection { selection_id } => {
                    let sid = selection_id.trim();
                    if sid.is_empty() {
                        return Err(format!(
                            "局部尺寸规则 {label} 未绑定有效的命名选择集"
                        ));
                    }
                    let Some(ns) = named_selections.iter().find(|n| n.id == sid) else {
                        return Err(format!(
                            "局部尺寸规则 {label} 引用的命名选择集 '{sid}' 不存在（可能已被删除）"
                        ));
                    };
                    if ns.dim == crate::topology::EntityDim::Domain {
                        return Err(format!(
                            "局部尺寸规则 {label} 引用的命名选择集「{}」为 3D 域选择，局部尺寸场仅支持面/边/点选择集",
                            ns.name
                        ));
                    }
                }
            }
        }
        if self.curvature_refinement.enabled {
            let n = self.curvature_refinement.elements_per_2pi;
            if n < MIN_CURVATURE_ELEMENTS_PER_2PI || n > MAX_CURVATURE_ELEMENTS_PER_2PI {
                return Err(format!(
                    "曲率自适应加密每 2π 弧度单元数 ({n}) 必须在 {MIN_CURVATURE_ELEMENTS_PER_2PI}..={MAX_CURVATURE_ELEMENTS_PER_2PI} 范围内"
                ));
            }
            let ms = self.curvature_refinement.min_size;
            if !ms.is_finite() || ms <= 0.0 {
                return Err(format!(
                    "曲率自适应加密最小尺寸下限 min_size ({ms}) 必须为正有限数"
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum StudyKind {
    Stationary,
    Parametric,
    Transient,
    Eigenfrequency,
    FrequencyDomain,
    LinearBuckling,
    TopologyOptimization,
}

impl StudyKind {
    pub fn label(self) -> &'static str {
        match self {
            StudyKind::Stationary => "稳态",
            StudyKind::Parametric => "参数扫描",
            StudyKind::Transient => "瞬态",
            StudyKind::Eigenfrequency => "特征频率",
            StudyKind::FrequencyDomain => "频域",
            StudyKind::LinearBuckling => "线性屈曲",
            StudyKind::TopologyOptimization => "拓扑优化",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum LinearSolverKind {
    #[default]
    IterativeCg,
    Gmres,
    DirectLdlt,
    DirectLu,
    Auto,
}

impl LinearSolverKind {
    pub fn label(self) -> &'static str {
        match self {
            LinearSolverKind::IterativeCg => "迭代法 (Jacobi-CG)",
            LinearSolverKind::Gmres => "迭代法 (GMRES + ILUT)",
            LinearSolverKind::DirectLdlt => "稀疏直接求解器 (RCM + LDLᵀ)",
            LinearSolverKind::DirectLu => "非对称稀疏直接求解器 (RCM + LU)",
            LinearSolverKind::Auto => "自动 (DOF ≤ 2500 直接法)",
        }
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            LinearSolverKind::IterativeCg => "cg",
            LinearSolverKind::Gmres => "gmres",
            LinearSolverKind::DirectLdlt => "ldlt",
            LinearSolverKind::DirectLu => "lu",
            LinearSolverKind::Auto => "auto",
        }
    }

    pub fn parse_cli(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cg" | "iterative" | "iterativecg" => Ok(Self::IterativeCg),
            "gmres" | "ilut" | "gmres-ilut" | "gmres_ilut" => Ok(Self::Gmres),
            "ldlt" | "directldlt" | "skyline" => Ok(Self::DirectLdlt),
            "lu" | "directlu" | "direct" | "direct-lu" | "direct_lu" => Ok(Self::DirectLu),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "不支持的线性求解器 `{other}`（可选: cg, gmres, ldlt, lu, auto）"
            )),
        }
    }
}

/// Nonlinear solver strategy for temperature-dependent, flow, coupled, and plastic physics.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum NonlinearSolverKind {
    /// Fixed-relaxation Picard iteration (default for backward compatibility).
    #[default]
    Picard,
    /// Damped Newton-Raphson with Armijo backtracking line search.
    DampedNewton,
}

impl NonlinearSolverKind {
    pub fn label(self) -> &'static str {
        match self {
            NonlinearSolverKind::Picard => "Picard 迭代 (默认)",
            NonlinearSolverKind::DampedNewton => "阻尼牛顿 (Armijo 回溯)",
        }
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            NonlinearSolverKind::Picard => "picard",
            NonlinearSolverKind::DampedNewton => "newton",
        }
    }

    pub fn parse_cli(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "picard" | "fp" | "fixed-point" => Ok(Self::Picard),
            "newton" | "damped-newton" | "damped_newton" | "dampednewton" => {
                Ok(Self::DampedNewton)
            }
            other => Err(format!(
                "不支持的非线性求解器 `{other}`（可选: picard, newton）"
            )),
        }
    }
}

/// Multiphysics coupling strategy for Joule heating (`V + T`) and CHT (`u, v, w, p + T`).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum CouplingStrategy {
    /// Sequential segregated iteration between physics fields (default for backward compatibility).
    #[default]
    Segregated,
    /// Monolithic fully-coupled global residual and tangent Jacobian solve.
    FullyCoupled,
}

impl CouplingStrategy {
    pub fn label(self) -> &'static str {
        match self {
            CouplingStrategy::Segregated => "分离式 (Segregated)",
            CouplingStrategy::FullyCoupled => "全耦合 (Monolithic)",
        }
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            CouplingStrategy::Segregated => "segregated",
            CouplingStrategy::FullyCoupled => "coupled",
        }
    }

    pub fn parse_cli(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "segregated" | "sep" | "sequential" => Ok(Self::Segregated),
            "coupled" | "fully-coupled" | "fully_coupled" | "fullycoupled" | "monolithic" => {
                Ok(Self::FullyCoupled)
            }
            other => Err(format!(
                "不支持的耦合策略 `{other}`（可选: segregated, coupled）"
            )),
        }
    }
}

fn default_nl_initial_damping() -> f64 {
    1.0
}
fn default_nl_min_damping() -> f64 {
    1e-4
}
fn default_nl_armijo_c() -> f64 {
    1e-4
}
fn default_nl_max_iterations() -> u32 {
    25
}
fn default_nl_rel_tol() -> f64 {
    1e-6
}

/// Unified nonlinear solver and multiphysics coupling configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NonlinearSolverConfig {
    pub kind: NonlinearSolverKind,
    pub coupling: CouplingStrategy,
    #[serde(default = "default_nl_initial_damping")]
    pub initial_damping: f64,
    #[serde(default = "default_nl_min_damping")]
    pub min_damping: f64,
    #[serde(default = "default_nl_armijo_c")]
    pub armijo_c: f64,
    #[serde(default = "default_nl_max_iterations")]
    pub max_iterations: u32,
    #[serde(default = "default_nl_rel_tol")]
    pub rel_tol: f64,
}

impl Default for NonlinearSolverConfig {
    fn default() -> Self {
        Self {
            kind: NonlinearSolverKind::Picard,
            coupling: CouplingStrategy::Segregated,
            initial_damping: default_nl_initial_damping(),
            min_damping: default_nl_min_damping(),
            armijo_c: default_nl_armijo_c(),
            max_iterations: default_nl_max_iterations(),
            rel_tol: default_nl_rel_tol(),
        }
    }
}

impl NonlinearSolverConfig {
    /// Clamp all numeric parameters into safe, finite ranges.
    pub fn sanitize(&mut self) {
        self.initial_damping = if self.initial_damping.is_finite() {
            self.initial_damping.clamp(1e-4, 1.0)
        } else {
            default_nl_initial_damping()
        };
        self.min_damping = if self.min_damping.is_finite() {
            self.min_damping.clamp(1e-8, self.initial_damping)
        } else {
            default_nl_min_damping().min(self.initial_damping)
        };
        self.armijo_c = if self.armijo_c.is_finite() {
            self.armijo_c.clamp(1e-6, 0.5)
        } else {
            default_nl_armijo_c()
        };
        self.max_iterations = self.max_iterations.clamp(1, 500);
        self.rel_tol = if self.rel_tol.is_finite() {
            self.rel_tol.clamp(1e-12, 1e-2)
        } else {
            default_nl_rel_tol()
        };
    }
}

/// Linear solver strategy for Elmer external backend (`Linear System Solver`).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum ElmerLinearSolver {
    /// Iterative BiCGStab + ILU0 (default, backward compatible; switches to parallel-safe Diagonal in MPI mode).
    #[default]
    Iterative,
    /// Serial direct sparse LU solver (UMFPACK).
    Umfpack,
    /// Parallel (and serial-compatible) direct sparse solver (MUMPS).
    Mumps,
}

impl ElmerLinearSolver {
    pub fn label(self) -> &'static str {
        match self {
            ElmerLinearSolver::Iterative => "迭代法 (BiCGStab + ILU0)",
            ElmerLinearSolver::Umfpack => "串行直接求解器 (UMFPACK)",
            ElmerLinearSolver::Mumps => "并行直接求解器 (MUMPS)",
        }
    }
}

fn default_elmer_mpi_procs() -> u32 {
    1
}

fn default_topo_vol_frac() -> String {
    "0.4".into()
}

fn default_topo_penalty() -> String {
    "3.0".into()
}

fn default_topo_max_iter() -> u32 {
    20
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum TimeStepperKind {
    #[default]
    Bdf1,
    Bdf2,
    CrankNicolson,
}

impl TimeStepperKind {
    pub fn label(self) -> &'static str {
        match self {
            TimeStepperKind::Bdf1 => "BDF1 (一阶隐式)",
            TimeStepperKind::Bdf2 => "BDF2 (二阶隐式)",
            TimeStepperKind::CrankNicolson => "Crank-Nicolson (二阶梯形)",
        }
    }
}

fn default_time_tol() -> String {
    "1e-3".into()
}

fn default_buckling_modes() -> u32 {
    4
}

fn default_time_step() -> String {
    "1.0".into()
}

fn default_time_steps() -> u32 {
    20
}

fn default_initial_temp() -> String {
    "293.15".into()
}

fn default_eigen_modes() -> u32 {
    6
}

fn default_eigen_shift_hz() -> String {
    "0.0".into()
}

fn default_freq_start_hz() -> String {
    "10.0".into()
}

fn default_freq_end_hz() -> String {
    "200.0".into()
}

fn default_freq_steps() -> u32 {
    20
}

fn default_damping_alpha() -> String {
    "0.0".into()
}

fn default_damping_beta() -> String {
    "1e-4".into()
}

fn default_elmer_segment_output_interval() -> u32 {
    1
}

/// A single time-step segment for Elmer multi-segment variable-step transient simulations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ElmerTransientSegment {
    /// Time step size Δt [s] expression (evaluated against project parameters).
    pub timestep_size: String,
    /// Number of time steps in this segment (`Timestep Intervals(k)`).
    pub timestep_intervals: u32,
    /// Output interval within this segment (`Output Intervals(k)`).
    #[serde(default = "default_elmer_segment_output_interval")]
    pub output_interval: u32,
}

fn default_min_step_ratio() -> f64 {
    0.0625
}

/// Nonlinear load / parameter continuation (Auxiliary Sweep) configuration for stationary/nonlinear studies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AuxiliarySweepConfig {
    /// Enable warm-start load/parameter continuation.
    pub enabled: bool,
    /// Name of the project parameter to ramp/continue (must exist in `project.parameters`).
    pub parameter: String,
    /// Ordered continuation parameter values (comma/semicolon-separated or `range(start, step, end)`).
    pub values: String,
    /// Automatically halve the parameter increment on nonlinear non-convergence.
    #[serde(default = "default_true")]
    pub auto_substep: bool,
    /// Minimum allowed sub-step ratio relative to the target increment (clamped to `[1e-6, 1.0]`).
    #[serde(default = "default_min_step_ratio")]
    pub min_step_ratio: f64,
    /// Keep all converged intermediate continuation steps in the result table (default false = final step only).
    #[serde(default)]
    pub keep_intermediate_steps: bool,
}

/// Hard upper bound on serialized study steps to bound loaded project resources.
pub const MAX_STUDY_STEPS: usize = 32;

impl Default for AuxiliarySweepConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            parameter: String::default(),
            values: String::default(),
            auto_substep: true,
            min_step_ratio: default_min_step_ratio(),
            keep_intermediate_steps: false,
        }
    }
}

impl AuxiliarySweepConfig {
    pub fn is_active(&self) -> bool {
        self.enabled && !self.parameter.trim().is_empty() && !self.values.trim().is_empty()
    }

    pub fn sanitize(&mut self) {
        self.min_step_ratio = if self.min_step_ratio.is_finite() {
            self.min_step_ratio.clamp(1e-6, 1.0)
        } else {
            default_min_step_ratio()
        };
    }
}

/// Single step in an ordered Multi-Step Study chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StudyStepConfig {
    pub id: u32,
    pub name: String,
    pub kind: StudyKind,
    /// Optional physics override for cross-physics sequential chains (e.g., HeatTransfer -> SolidMechanics).
    #[serde(default)]
    pub physics_override: Option<PhysicsKind>,
    /// Whether this step is active in execution.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Whether to inherit the converged field / state from the preceding enabled step.
    #[serde(default = "default_true")]
    pub inherit_prev_step: bool,
    /// Optional step-local nonlinear solver override.
    #[serde(default)]
    pub nonlinear_override: Option<NonlinearSolverConfig>,
    /// Optional step-local auxiliary sweep override.
    #[serde(default)]
    pub aux_sweep_override: Option<AuxiliarySweepConfig>,
    /// Optional step-local transient time step override.
    #[serde(default)]
    pub time_step: Option<String>,
    /// Optional step-local transient step count override.
    #[serde(default)]
    pub time_steps: Option<u32>,
    /// Optional step-local eigenfrequency mode count override.
    #[serde(default)]
    pub eigen_modes: Option<u32>,
    /// Optional step-local linear buckling mode count override.
    #[serde(default)]
    pub buckling_modes: Option<u32>,
}

impl Default for StudyStepConfig {
    fn default() -> Self {
        Self {
            id: 1,
            name: "稳态".into(),
            kind: StudyKind::Stationary,
            physics_override: None,
            enabled: true,
            inherit_prev_step: true,
            nonlinear_override: None,
            aux_sweep_override: None,
            time_step: None,
            time_steps: None,
            eigen_modes: None,
            buckling_modes: None,
        }
    }
}

impl StudyStepConfig {
    pub fn new(id: u32, kind: StudyKind) -> Self {
        Self {
            id,
            name: kind.label().to_owned(),
            kind,
            ..Self::default()
        }
    }

    /// Materialize a step-scoped `Project` clone applying this step's study/physics/solver overrides.
    pub fn apply_to_project(&self, base: &Project) -> Project {
        let mut p = base.clone();
        p.study.kind = self.kind;
        p.study.steps.clear();
        if let Some(pk) = self.physics_override {
            p.physics.kind = pk;
        }
        if let Some(nl) = &self.nonlinear_override {
            p.study.nonlinear.clone_from(nl);
        }
        if let Some(aux) = &self.aux_sweep_override {
            p.study.aux_sweep.clone_from(aux);
        }
        if let Some(dt) = &self.time_step {
            if !dt.trim().is_empty() {
                p.study.time_step.clone_from(dt);
            }
        }
        if let Some(n_steps) = self.time_steps {
            p.study.time_steps = n_steps.max(1);
        }
        if let Some(n_modes) = self.eigen_modes {
            p.study.eigen_modes = n_modes.clamp(1, 20);
        }
        if let Some(n_bmodes) = self.buckling_modes {
            p.study.buckling_modes = n_bmodes.clamp(1, 20);
        }
        p
    }

    pub fn sanitize(&mut self) {
        if let Some(nl) = &mut self.nonlinear_override {
            nl.sanitize();
        }
        if let Some(aux) = &mut self.aux_sweep_override {
            aux.sanitize();
        }
        if let Some(n_steps) = &mut self.time_steps {
            *n_steps = (*n_steps).clamp(1, 50_000);
        }
        if let Some(n_modes) = &mut self.eigen_modes {
            *n_modes = (*n_modes).clamp(1, 50);
        }
        if let Some(n_bmodes) = &mut self.buckling_modes {
            *n_bmodes = (*n_bmodes).clamp(1, 50);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct StudyConfig {
    pub kind: StudyKind,
    pub sweep_parameter: String,
    pub sweep_values: String,
    /// Multi-parameter sweep specifications; when empty, falls back to legacy `sweep_parameter` / `sweep_values`.
    #[serde(default)]
    pub sweep_params: Vec<SweepParamSpec>,
    /// Combination mode for multi-parameter sweeps (`Cartesian` full product or `Specified` row-wise zip).
    #[serde(default)]
    pub sweep_combine_mode: SweepCombineMode,
    pub tolerance: String,
    pub max_iterations: u32,
    #[serde(default = "default_time_step")]
    pub time_step: String,
    #[serde(default = "default_time_steps")]
    pub time_steps: u32,
    #[serde(default = "default_initial_temp")]
    pub initial_temp: String,
    /// Number of eigenmodes to compute in Eigenfrequency study.
    #[serde(default = "default_eigen_modes")]
    pub eigen_modes: u32,
    /// Shift frequency f_0 [Hz] around which eigenmodes are searched (0 = lowest modes).
    #[serde(default = "default_eigen_shift_hz")]
    pub eigen_shift_hz: String,
    /// Frequency sweep start [Hz] for FrequencyDomain study.
    #[serde(default = "default_freq_start_hz")]
    pub freq_start_hz: String,
    /// Frequency sweep end [Hz] for FrequencyDomain study.
    #[serde(default = "default_freq_end_hz")]
    pub freq_end_hz: String,
    /// Number of frequency sweep samples.
    #[serde(default = "default_freq_steps")]
    pub freq_steps: u32,
    /// Use logarithmic frequency spacing in FrequencyDomain study.
    #[serde(default)]
    pub freq_log_scale: bool,
    /// Rayleigh mass-proportional damping α_d [1/s].
    #[serde(default = "default_damping_alpha")]
    pub damping_alpha: String,
    /// Rayleigh stiffness-proportional damping β_d [s].
    #[serde(default = "default_damping_beta")]
    pub damping_beta: String,
    /// Transient time integration scheme (BDF1 / BDF2 / Crank-Nicolson).
    #[serde(default)]
    pub time_stepper: TimeStepperKind,
    /// Enable error-controlled adaptive time stepping in Transient studies.
    #[serde(default)]
    pub adaptive_time_step: bool,
    /// Relative local truncation error tolerance for adaptive time stepping.
    #[serde(default = "default_time_tol")]
    pub time_tol: String,
    /// Number of critical buckling modes to compute in LinearBuckling study.
    #[serde(default = "default_buckling_modes")]
    pub buckling_modes: u32,
    /// Linear solver selection for symmetric positive/indefinite FEM systems.
    #[serde(default)]
    pub linear_solver: LinearSolverKind,
    /// Unified nonlinear solver and multiphysics coupling configuration.
    #[serde(default)]
    pub nonlinear: NonlinearSolverConfig,
    /// Optional nonlinear load / parameter continuation (Auxiliary Sweep) configuration.
    #[serde(default)]
    pub aux_sweep: AuxiliarySweepConfig,
    /// Ordered multi-step study chain; when empty, falls back to legacy single-step `kind`.
    #[serde(default)]
    pub steps: Vec<StudyStepConfig>,
    /// Target material volume fraction (0.05..0.99) for SIMP topology optimization.
    #[serde(default = "default_topo_vol_frac")]
    pub topo_vol_frac: String,
    /// SIMP penalization exponent p (typically 3.0).
    #[serde(default = "default_topo_penalty")]
    pub topo_penalty: String,
    /// Sensitivity filter radius [m] (empty = auto 1.8 * avg edge length).
    #[serde(default)]
    pub topo_filter_radius: String,
    /// Maximum OC iterations for SIMP topology optimization.
    #[serde(default = "default_topo_max_iter")]
    pub topo_max_iter: u32,
    /// Emit `Linear System Abort Not Converged = True/False` for Elmer linear solver blocks.
    #[serde(default = "default_true")]
    pub elmer_abort_not_converged: bool,
    /// Export Elmer ResultOutputSolver VTU files in binary format instead of ASCII.
    #[serde(default)]
    pub elmer_binary_vtu: bool,
    /// Optional user-supplied Elmer solver keywords (`Key = Value` per line) appended to solver sections.
    #[serde(default)]
    pub elmer_additional_keywords: String,
    /// Linear solver strategy for Elmer SIF solver blocks (Iterative BiCGStab+ILU0 vs Direct UMFPACK).
    #[serde(default)]
    pub elmer_linear_solver: ElmerLinearSolver,
    /// Enable Newton-Raphson with line search controls in Elmer nonlinear solver blocks.
    #[serde(default)]
    pub elmer_newton_line_search: bool,
    /// Optional nonlinear convergence tolerance override for Elmer (`Nonlinear System Convergence Tolerance`).
    #[serde(default)]
    pub elmer_nonlinear_tol: Option<f64>,
    /// Optional nonlinear max iterations override for Elmer (`Nonlinear System Max Iterations`).
    #[serde(default)]
    pub elmer_nonlinear_max_iter: Option<usize>,
    /// Optional multi-segment variable time-step schedule for Elmer transient simulations.
    /// Empty (default) preserves the legacy single uniform time-step behavior.
    #[serde(default)]
    pub elmer_transient_segments: Vec<ElmerTransientSegment>,
    /// Number of MPI processes for Elmer parallel runs (1 = serial; >1 enables ElmerGrid + mpirun + ElmerSolver_mpi with graceful serial fallback).
    #[serde(default = "default_elmer_mpi_procs")]
    pub elmer_mpi_procs: u32,
}

impl Default for StudyConfig {
    fn default() -> Self {
        Self {
            kind: StudyKind::Stationary,
            sweep_parameter: "h_conv".into(),
            sweep_values: "10, 25, 50, 100".into(),
            sweep_params: Vec::new(),
            sweep_combine_mode: SweepCombineMode::Cartesian,
            tolerance: "1e-8".into(),
            max_iterations: 4000,
            time_step: default_time_step(),
            time_steps: default_time_steps(),
            initial_temp: default_initial_temp(),
            eigen_modes: default_eigen_modes(),
            eigen_shift_hz: default_eigen_shift_hz(),
            freq_start_hz: default_freq_start_hz(),
            freq_end_hz: default_freq_end_hz(),
            freq_steps: default_freq_steps(),
            freq_log_scale: false,
            damping_alpha: default_damping_alpha(),
            damping_beta: default_damping_beta(),
            time_stepper: TimeStepperKind::Bdf1,
            adaptive_time_step: false,
            time_tol: default_time_tol(),
            buckling_modes: default_buckling_modes(),
            linear_solver: LinearSolverKind::IterativeCg,
            nonlinear: NonlinearSolverConfig::default(),
            aux_sweep: AuxiliarySweepConfig::default(),
            steps: Vec::new(),
            topo_vol_frac: default_topo_vol_frac(),
            topo_penalty: default_topo_penalty(),
            topo_filter_radius: String::new(),
            topo_max_iter: default_topo_max_iter(),
            elmer_abort_not_converged: true,
            elmer_binary_vtu: false,
            elmer_additional_keywords: String::default(),
            elmer_linear_solver: ElmerLinearSolver::Iterative,
            elmer_newton_line_search: false,
            elmer_nonlinear_tol: None,
            elmer_nonlinear_max_iter: None,
            elmer_transient_segments: Vec::new(),
            elmer_mpi_procs: 1,
        }
    }
}


impl StudyConfig {
    /// Return all enabled steps in execution order (empty if legacy single-step mode).
    pub fn enabled_steps(&self) -> Vec<&StudyStepConfig> {
        self.steps.iter().filter(|s| s.enabled).collect()
    }

    /// True when the study is configured with an active ordered multi-step sequence.
    pub fn has_active_multi_steps(&self) -> bool {
        !self.steps.is_empty() && self.steps.iter().any(|s| s.enabled)
    }
}

pub mod library;
mod project;
mod results_cfg;
pub use library::*;
pub use project::*;
pub use results_cfg::*;

#[cfg(test)]
mod tests;
