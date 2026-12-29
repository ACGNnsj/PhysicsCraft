//! Serializable project model: parameters, geometry features, materials,
//! physics interfaces, mesh/study/result settings and the built-in demo.

use crate::expr;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const PROJECT_FORMAT: &str = "multifield-workbench-project";
pub const PROJECT_VERSION: u32 = 1;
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
        /// Semicolon-separated 2D vertices `x0,y0; x1,y1; ...` (each coordinate may be a parameter expression).
        polygon: String,
        height: String,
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeatPhysics {
    pub domain_sources: Vec<DomainCondition>,
    pub boundaries: Vec<HeatBc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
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
}

fn default_ref_temperature() -> String {
    "293.15".to_owned()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolidPhysics {
    pub domain_sources: Vec<DomainCondition>,
    pub boundaries: Vec<SolidBc>,
    /// Strain-free reference temperature T_ref [K] for thermal expansion.
    #[serde(default = "default_ref_temperature")]
    pub ref_temperature: String,
}

impl Default for SolidPhysics {
    fn default() -> Self {
        Self {
            domain_sources: Vec::new(),
            boundaries: Vec::new(),
            ref_temperature: default_ref_temperature(),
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
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FluidPhysics {
    /// Active fluid domain indices (empty = all domains are fluid; non-empty separates fluid/solid in CHT).
    #[serde(default)]
    pub fluid_domains: Vec<usize>,
    pub domain_sources: Vec<DomainCondition>,
    pub boundaries: Vec<FluidBc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshSettings {
    pub preset: MeshPreset,
    #[serde(default = "default_true")]
    pub show_wireframe: bool,
    #[serde(default)]
    pub element_order: ElementOrder,
    /// Per-domain local mesh size multipliers `(domain_index, factor)` (`< 1.0` refines).
    #[serde(default)]
    pub domain_size_factors: Vec<(usize, f64)>,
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
    DirectLdlt,
    Auto,
}

impl LinearSolverKind {
    pub fn label(self) -> &'static str {
        match self {
            LinearSolverKind::IterativeCg => "迭代法 (Jacobi-CG)",
            LinearSolverKind::DirectLdlt => "稀疏直接求解器 (RCM + LDLᵀ)",
            LinearSolverKind::Auto => "自动 (DOF ≤ 2500 直接法)",
        }
    }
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StudyConfig {
    pub kind: StudyKind,
    pub sweep_parameter: String,
    pub sweep_values: String,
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
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DisplayMode {
    Geometry,
    SurfaceContour,
    SliceContour,
}

impl DisplayMode {
    pub fn label(self) -> &'static str {
        match self {
            DisplayMode::Geometry => "几何/网格",
            DisplayMode::SurfaceContour => "3D 表面云图",
            DisplayMode::SliceContour => "剖切面云图",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ColormapKind {
    Viridis,
    Rainbow,
    Jet,
}

impl ColormapKind {
    pub const ALL: [ColormapKind; 3] = [
        ColormapKind::Viridis,
        ColormapKind::Rainbow,
        ColormapKind::Jet,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ColormapKind::Viridis => "Viridis",
            ColormapKind::Rainbow => "Rainbow",
            ColormapKind::Jet => "Jet",
        }
    }

    pub fn gpu_id(self) -> f32 {
        match self {
            ColormapKind::Viridis => 0.0,
            ColormapKind::Rainbow => 1.0,
            ColormapKind::Jet => 2.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ClipAxis {
    X,
    Y,
    Z,
}

impl ClipAxis {
    pub fn label(self) -> &'static str {
        match self {
            ClipAxis::X => "X",
            ClipAxis::Y => "Y",
            ClipAxis::Z => "Z",
        }
    }

    pub fn index(self) -> usize {
        match self {
            ClipAxis::X => 0,
            ClipAxis::Y => 1,
            ClipAxis::Z => 2,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProbeDef {
    pub name: String,
    pub x: String,
    pub y: String,
    pub z: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CutLineDef {
    pub start: [String; 3],
    pub end: [String; 3],
    pub samples: u32,
}

/// Decoupled post-processing dataset definition (COMSOL 结果 › 数据集).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum DatasetKind {
    Solution { case_index: usize },
    CutPlane { source: String, axis: ClipAxis, offset: f32 },
    CutLine3D { source: String, cut_line: CutLineDef },
    CutPoint3D { source: String, probes: Vec<ProbeDef> },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DatasetDef {
    pub id: String,
    pub name: String,
    pub kind: DatasetKind,
}

impl DatasetDef {
    pub fn kind_badge(&self) -> &'static str {
        match self.kind {
            DatasetKind::Solution { .. } => "解",
            DatasetKind::CutPlane { .. } => "截平面",
            DatasetKind::CutLine3D { .. } => "截线",
            DatasetKind::CutPoint3D { .. } => "截点",
        }
    }

    pub fn source_id(&self) -> Option<&str> {
        match &self.kind {
            DatasetKind::Solution { .. } => None,
            DatasetKind::CutPlane { source, .. }
            | DatasetKind::CutLine3D { source, .. }
            | DatasetKind::CutPoint3D { source, .. } => Some(source.as_str()),
        }
    }
}

/// Decoupled plot group bound to a dataset by id (COMSOL 结果 › 绘图组).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum PlotGroupKind {
    Surface3D { colormap: ColormapKind, colorbar: bool },
    Slice3D { colormap: ColormapKind, colorbar: bool },
    LineGraph1D,
    PointEval,
}

impl PlotGroupKind {
    pub fn accepts_dataset(&self, ds: &DatasetKind) -> bool {
        matches!(
            (self, ds),
            (PlotGroupKind::Surface3D { .. }, DatasetKind::Solution { .. })
                | (PlotGroupKind::Slice3D { .. }, DatasetKind::CutPlane { .. })
                | (PlotGroupKind::LineGraph1D, DatasetKind::CutLine3D { .. })
                | (PlotGroupKind::PointEval, DatasetKind::CutPoint3D { .. })
        )
    }

    pub fn is_3d(&self) -> bool {
        matches!(self, PlotGroupKind::Surface3D { .. } | PlotGroupKind::Slice3D { .. })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PlotGroupDef {
    pub id: String,
    pub name: String,
    pub dataset_id: String,
    pub kind: PlotGroupKind,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DerivedValueKind {
    VolumeAverage,
    VolumeIntegral,
    VolumeMax,
    VolumeMin,
    SurfaceAverage,
    SurfaceIntegral,
    SurfaceMax,
    SurfaceMin,
    SurfaceFluxIntegral,
    PointProbe,
}

impl DerivedValueKind {
    pub const ALL: [DerivedValueKind; 10] = [
        DerivedValueKind::VolumeAverage,
        DerivedValueKind::VolumeIntegral,
        DerivedValueKind::VolumeMax,
        DerivedValueKind::VolumeMin,
        DerivedValueKind::SurfaceAverage,
        DerivedValueKind::SurfaceIntegral,
        DerivedValueKind::SurfaceMax,
        DerivedValueKind::SurfaceMin,
        DerivedValueKind::SurfaceFluxIntegral,
        DerivedValueKind::PointProbe,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::VolumeAverage => "域体积平均",
            Self::VolumeIntegral => "域体积分",
            Self::VolumeMax => "域最大值",
            Self::VolumeMin => "域最小值",
            Self::SurfaceAverage => "边界面平均",
            Self::SurfaceIntegral => "边界面积分",
            Self::SurfaceMax => "边界面最大值",
            Self::SurfaceMin => "边界面最小值",
            Self::SurfaceFluxIntegral => "边界法向通量积分",
            Self::PointProbe => "点探针",
        }
    }

    pub fn is_volume(self) -> bool {
        matches!(
            self,
            Self::VolumeAverage | Self::VolumeIntegral | Self::VolumeMax | Self::VolumeMin
        )
    }

    pub fn is_surface(self) -> bool {
        matches!(
            self,
            Self::SurfaceAverage
                | Self::SurfaceIntegral
                | Self::SurfaceMax
                | Self::SurfaceMin
                | Self::SurfaceFluxIntegral
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DerivedValueDef {
    pub id: String,
    pub name: String,
    pub kind: DerivedValueKind,
    /// `None` = all domains; `Some(d)` = 0-based domain index.
    #[serde(default)]
    pub domain: Option<usize>,
    /// `None` = all exterior boundaries; `Some(bid)` = 1-based boundary ID.
    #[serde(default)]
    pub boundary: Option<u32>,
    /// World-space coordinates `(x, y, z)` for [`DerivedValueKind::PointProbe`].
    #[serde(default = "default_point_expr")]
    pub point: [String; 3],
}

fn default_point_expr() -> [String; 3] {
    ["0".to_owned(), "0".to_owned(), "0".to_owned()]
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum PlotQuantity {
    #[default]
    Primary,
    Temperature,
    ElectricPotential,
    GradientMagnitude,
    FluxMagnitude,
    VonMisesStress,
    PlasticStrain,
    TopologyDensity,
    DisplacementX,
    DisplacementY,
    DisplacementZ,
    VelocityMag,
    Pressure,
}

impl PlotQuantity {
    pub fn label(self, physics: PhysicsKind) -> &'static str {
        match (self, physics) {
            (PlotQuantity::Primary, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer) => "温度 T [K]",
            (PlotQuantity::Primary, PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents) => "电势 V [V]",
            (PlotQuantity::Primary, PhysicsKind::LaminarFlow) => "速度模长 |u| [m/s]",
            (PlotQuantity::Primary, p) if p.is_structural() => "位移模长 |u| [m]",
            (PlotQuantity::Temperature, _) => "温度 T [K]",
            (PlotQuantity::ElectricPotential, _) => "电势 V [V]",
            (PlotQuantity::VelocityMag, _) => "速度模长 |u| [m/s]",
            (PlotQuantity::Pressure, _) => "压力 p [Pa]",
            (PlotQuantity::GradientMagnitude, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer) => "温度梯度模长 |∇T| [K/m]",
            (PlotQuantity::GradientMagnitude, PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents) => "电场强度模长 |E| [V/m]",
            (PlotQuantity::GradientMagnitude, p) if p.is_structural() => "位移梯度模长 |∇|u|| [-]",
            (PlotQuantity::FluxMagnitude, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer) => "热通量模长 |q| [W/m²]",
            (PlotQuantity::FluxMagnitude, PhysicsKind::Electrostatics) => "电位移模长 |D| [C/m²]",
            (PlotQuantity::FluxMagnitude, PhysicsKind::ElectricCurrents) => "电流密度模长 |J| [A/m²]",
            (PlotQuantity::FluxMagnitude, p) if p.is_structural() => "位移模长 |u| [m]",
            (PlotQuantity::VonMisesStress, _) => "von Mises 应力 σ_vM [Pa]",
            (PlotQuantity::PlasticStrain, _) => "等效塑性应变 ε_p [-]",
            (PlotQuantity::TopologyDensity, _) => "拓扑密度 ρ [-]",
            (PlotQuantity::DisplacementX, _) => "X 向位移 u_x [m]",
            (PlotQuantity::DisplacementY, _) => "Y 向位移 u_y [m]",
            (PlotQuantity::DisplacementZ, _) => "Z 向位移 u_z [m]",
            _ => "物理场",
        }
    }

    pub fn available_for(physics: PhysicsKind) -> &'static [PlotQuantity] {
        match physics {
            PhysicsKind::JouleHeating => &[
                PlotQuantity::Primary,
                PlotQuantity::ElectricPotential,
                PlotQuantity::GradientMagnitude,
                PlotQuantity::FluxMagnitude,
            ],
            PhysicsKind::SolidMechanics => &[
                PlotQuantity::Primary,
                PlotQuantity::VonMisesStress,
                PlotQuantity::PlasticStrain,
                PlotQuantity::TopologyDensity,
                PlotQuantity::DisplacementX,
                PlotQuantity::DisplacementY,
                PlotQuantity::DisplacementZ,
            ],
            PhysicsKind::ThermalStress => &[
                PlotQuantity::Primary,
                PlotQuantity::VonMisesStress,
                PlotQuantity::PlasticStrain,
                PlotQuantity::TopologyDensity,
                PlotQuantity::Temperature,
                PlotQuantity::DisplacementX,
                PlotQuantity::DisplacementY,
                PlotQuantity::DisplacementZ,
            ],
            PhysicsKind::ElectroThermalStress => &[
                PlotQuantity::Primary,
                PlotQuantity::VonMisesStress,
                PlotQuantity::PlasticStrain,
                PlotQuantity::TopologyDensity,
                PlotQuantity::Temperature,
                PlotQuantity::ElectricPotential,
                PlotQuantity::DisplacementX,
                PlotQuantity::DisplacementY,
                PlotQuantity::DisplacementZ,
            ],
            PhysicsKind::LaminarFlow => &[
                PlotQuantity::Primary,
                PlotQuantity::Pressure,
            ],
            PhysicsKind::ConjugateHeatTransfer => &[
                PlotQuantity::Primary,
                PlotQuantity::VelocityMag,
                PlotQuantity::Pressure,
                PlotQuantity::GradientMagnitude,
                PlotQuantity::FluxMagnitude,
            ],
            _ => &[
                PlotQuantity::Primary,
                PlotQuantity::GradientMagnitude,
                PlotQuantity::FluxMagnitude,
            ],
        }
    }
}

fn default_arrow_scale() -> f32 {
    1.0
}

fn default_arrow_max_count() -> usize {
    900
}

fn default_iso_levels() -> usize {
    6
}

fn default_streamline_count() -> usize {
    24
}

fn default_streamline_steps() -> usize {
    120
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResultsConfig {
    pub mode: DisplayMode,
    pub colormap: ColormapKind,
    pub colorbar: bool,
    pub clip_enabled: bool,
    pub clip_axis: ClipAxis,
    /// Fraction in [-1, 1] of the bounding-box half extent along `clip_axis`.
    pub clip_offset: f32,
    pub clip_show_slice: bool,
    pub probes: Vec<ProbeDef>,
    pub cut_line: CutLineDef,
    #[serde(default)]
    pub active_case: usize,
    #[serde(default)]
    pub datasets: Vec<DatasetDef>,
    #[serde(default)]
    pub plot_groups: Vec<PlotGroupDef>,
    #[serde(default)]
    pub active_plot_group: Option<String>,
    #[serde(default)]
    pub next_ds_seq: usize,
    #[serde(default)]
    pub next_pg_seq: usize,
    #[serde(default)]
    pub derived_values: Vec<DerivedValueDef>,
    #[serde(default)]
    pub next_dv_seq: usize,
    #[serde(default)]
    pub plot_quantity: PlotQuantity,
    #[serde(default)]
    pub vector_overlay: bool,
    #[serde(default = "default_arrow_scale")]
    pub arrow_scale: f32,
    #[serde(default = "default_arrow_max_count")]
    pub arrow_max_count: usize,
    /// Enable 3D deformed mesh display for SolidMechanics results.
    #[serde(default = "default_true")]
    pub deform_enabled: bool,
    /// Deformation scale factor (<= 0.0 means automatic scaling to ~12% of bbox diagonal).
    #[serde(default)]
    pub deform_scale: f32,
    /// Show undeformed wireframe outline alongside deformed mesh.
    #[serde(default = "default_true")]
    pub deform_show_undeformed: bool,
    /// Enable 3D isosurface rendering (Marching Tetrahedra).
    #[serde(default)]
    pub isosurface_enabled: bool,
    /// Number of auto-spaced isosurface levels.
    #[serde(default = "default_iso_levels")]
    pub isosurface_levels: usize,
    /// Enable 3D RK4 streamline overlay.
    #[serde(default)]
    pub streamline_enabled: bool,
    /// Maximum number of 3D streamlines seeded in the volume.
    #[serde(default = "default_streamline_count")]
    pub streamline_count: usize,
    /// Maximum RK4 integration steps per direction.
    #[serde(default = "default_streamline_steps")]
    pub streamline_max_steps: usize,
}

impl ResultsConfig {
    /// Populate default COMSOL-style datasets (`dset1`, `cpl1`, `cln1`, `cpt1`)
    /// and plot groups (`pg1`..`pg4`) when missing (e.g. legacy JSON files).
    pub fn ensure_defaults(&mut self) {
        if self.datasets.is_empty() {
            self.datasets = vec![
                DatasetDef {
                    id: "dset1".into(),
                    name: "研究 1 / 解 1".into(),
                    kind: DatasetKind::Solution { case_index: self.active_case },
                },
                DatasetDef {
                    id: "cpl1".into(),
                    name: "三维截平面 1".into(),
                    kind: DatasetKind::CutPlane {
                        source: "dset1".into(),
                        axis: self.clip_axis,
                        offset: self.clip_offset,
                    },
                },
                DatasetDef {
                    id: "cln1".into(),
                    name: "三维截线 1".into(),
                    kind: DatasetKind::CutLine3D {
                        source: "dset1".into(),
                        cut_line: self.cut_line.clone(),
                    },
                },
                DatasetDef {
                    id: "cpt1".into(),
                    name: "三维截点 1".into(),
                    kind: DatasetKind::CutPoint3D {
                        source: "dset1".into(),
                        probes: self.probes.clone(),
                    },
                },
            ];
        }
        if self.plot_groups.is_empty() {
            self.plot_groups = vec![
                PlotGroupDef {
                    id: "pg1".into(),
                    name: "3D 表面云图".into(),
                    dataset_id: "dset1".into(),
                    kind: PlotGroupKind::Surface3D {
                        colormap: self.colormap,
                        colorbar: self.colorbar,
                    },
                },
                PlotGroupDef {
                    id: "pg2".into(),
                    name: "剖切面云图".into(),
                    dataset_id: "cpl1".into(),
                    kind: PlotGroupKind::Slice3D {
                        colormap: self.colormap,
                        colorbar: self.colorbar,
                    },
                },
                PlotGroupDef {
                    id: "pg3".into(),
                    name: "1D 剖线图".into(),
                    dataset_id: "cln1".into(),
                    kind: PlotGroupKind::LineGraph1D,
                },
                PlotGroupDef {
                    id: "pg4".into(),
                    name: "点探针求值".into(),
                    dataset_id: "cpt1".into(),
                    kind: PlotGroupKind::PointEval,
                },
            ];
        }
        if self.active_plot_group.is_none() {
            self.active_plot_group = Some(match self.mode {
                DisplayMode::SliceContour => "pg2".into(),
                _ => "pg1".into(),
            });
        }
        let max_ds = self
            .datasets
            .iter()
            .filter_map(|d| trailing_number(&d.id))
            .max()
            .unwrap_or(1);
        self.next_ds_seq = self.next_ds_seq.max(max_ds + 1);
        let max_pg = self
            .plot_groups
            .iter()
            .filter_map(|p| trailing_number(&p.id))
            .max()
            .unwrap_or(4);
        self.next_pg_seq = self.next_pg_seq.max(max_pg + 1);
        if self.derived_values.is_empty() && self.next_dv_seq == 0 {
            self.derived_values = vec![
                DerivedValueDef {
                    id: "dv1".into(),
                    name: "全域体积平均".into(),
                    kind: DerivedValueKind::VolumeAverage,
                    domain: None,
                    boundary: None,
                    point: default_point_expr(),
                },
                DerivedValueDef {
                    id: "dv2".into(),
                    name: "全域最大值".into(),
                    kind: DerivedValueKind::VolumeMax,
                    domain: None,
                    boundary: None,
                    point: default_point_expr(),
                },
                DerivedValueDef {
                    id: "dv3".into(),
                    name: "总边界法向通量".into(),
                    kind: DerivedValueKind::SurfaceFluxIntegral,
                    domain: None,
                    boundary: None,
                    point: default_point_expr(),
                },
            ];
        }
        let max_dv = self
            .derived_values
            .iter()
            .filter_map(|d| trailing_number(&d.id))
            .max()
            .unwrap_or(self.derived_values.len());
        self.next_dv_seq = self.next_dv_seq.max(max_dv + 1);
    }

    pub fn add_derived_value(&mut self, kind: DerivedValueKind) -> String {
        let mut n = self.next_dv_seq.max(self.derived_values.len() + 1);
        loop {
            let cand = format!("dv{n}");
            n += 1;
            if !self.derived_values.iter().any(|d| d.id == cand) {
                self.next_dv_seq = n;
                let name = format!("{} {}", kind.label(), n - 1);
                self.derived_values.push(DerivedValueDef {
                    id: cand.clone(),
                    name,
                    kind,
                    domain: None,
                    boundary: None,
                    point: default_point_expr(),
                });
                return cand;
            }
        }
    }

    /// Return names of datasets and plot groups referencing `dataset_id`.
    pub fn dataset_dependents(&self, dataset_id: &str) -> Vec<String> {
        self.datasets
            .iter()
            .filter(|d| d.id != dataset_id && d.source_id() == Some(dataset_id))
            .map(|d| format!("数据集“{}”", d.name))
            .chain(
                self.plot_groups
                    .iter()
                    .filter(|p| p.dataset_id == dataset_id)
                    .map(|p| format!("绘图组“{}”", p.name)),
            )
            .collect()
    }

    /// Walk upstream dataset links (with cycle guard) to resolve the effective solution case index.
    pub fn resolve_dataset_case_index(&self, dataset_id: &str) -> Option<usize> {
        let mut cur = dataset_id;
        let mut seen = std::collections::HashSet::new();
        while seen.insert(cur) {
            let ds = self.datasets.iter().find(|d| d.id == cur)?;
            match &ds.kind {
                DatasetKind::Solution { case_index } => return Some(*case_index),
                _ => cur = ds.source_id()?,
            }
        }
        None
    }

    /// Update only the legacy active case and the canonical `dset1` solution dataset.
    pub fn set_legacy_case(&mut self, case_index: usize) {
        self.active_case = case_index;
        if let Some(ds) = self.datasets.iter_mut().find(|d| d.id == "dset1") {
            if let DatasetKind::Solution { case_index: idx } = &mut ds.kind {
                *idx = case_index;
            }
        }
    }

    /// Update colormap on the legacy field and only on the currently active 3D plot group.
    pub fn set_active_colormap(&mut self, cm: ColormapKind) {
        self.colormap = cm;
        if let Some(pg) = self.active_3d_plot_group_mut() {
            match &mut pg.kind {
                PlotGroupKind::Surface3D { colormap, .. }
                | PlotGroupKind::Slice3D { colormap, .. } => *colormap = cm,
                _ => {}
            }
        }
    }

    /// Update colorbar visibility on the legacy field and only on the currently active 3D plot group.
    pub fn set_active_colorbar(&mut self, show: bool) {
        self.colorbar = show;
        if let Some(pg) = self.active_3d_plot_group_mut() {
            match &mut pg.kind {
                PlotGroupKind::Surface3D { colorbar, .. }
                | PlotGroupKind::Slice3D { colorbar, .. } => *colorbar = show,
                _ => {}
            }
        }
    }

    /// Update clip axis on the legacy field and only on the active slice group's bound cut plane.
    pub fn set_active_clip_axis(&mut self, axis: ClipAxis) {
        self.clip_axis = axis;
        if let Some(ds) = self.active_cut_plane_dataset_mut() {
            if let DatasetKind::CutPlane { axis: a, .. } = &mut ds.kind {
                *a = axis;
            }
        }
    }

    /// Update clip offset on the legacy field and only on the active slice group's bound cut plane.
    pub fn set_active_clip_offset(&mut self, offset: f32) {
        self.clip_offset = offset;
        if let Some(ds) = self.active_cut_plane_dataset_mut() {
            if let DatasetKind::CutPlane { offset: o, .. } = &mut ds.kind {
                *o = offset;
            }
        }
    }

    fn active_3d_plot_group_mut(&mut self) -> Option<&mut PlotGroupDef> {
        let target_id = self.active_plot_group.clone();
        if let Some(id) = target_id {
            if let Some(pos) = self.plot_groups.iter().position(|p| p.id == id && p.kind.is_3d()) {
                return self.plot_groups.get_mut(pos);
            }
        }
        let fallback_id = if self.mode == DisplayMode::SliceContour { "pg2" } else { "pg1" };
        self.plot_groups.iter_mut().find(|p| p.id == fallback_id)
    }

    fn active_cut_plane_dataset_mut(&mut self) -> Option<&mut DatasetDef> {
        let bound_id = self
            .active_plot_group
            .as_deref()
            .and_then(|pg_id| self.plot_groups.iter().find(|p| p.id == pg_id))
            .filter(|p| matches!(p.kind, PlotGroupKind::Slice3D { .. }))
            .map(|p| p.dataset_id.clone());
        if let Some(ds_id) = bound_id {
            if let Some(pos) = self
                .datasets
                .iter()
                .position(|d| d.id == ds_id && matches!(d.kind, DatasetKind::CutPlane { .. }))
            {
                return self.datasets.get_mut(pos);
            }
        }
        self.datasets
            .iter_mut()
            .find(|d| d.id == "cpl1" && matches!(d.kind, DatasetKind::CutPlane { .. }))
    }

    /// Mirror a chosen plot group and its bound dataset into legacy viewport fields.
    pub fn apply_plot_group(&mut self, plot_id: &str) {
        self.ensure_defaults();
        let Some(pg) = self.plot_groups.iter().find(|p| p.id == plot_id).cloned() else {
            return;
        };
        self.active_plot_group = Some(pg.id.clone());
        if let Some(case_idx) = self.resolve_dataset_case_index(&pg.dataset_id) {
            self.active_case = case_idx;
        }
        let ds = self.datasets.iter().find(|d| d.id == pg.dataset_id).cloned();
        match pg.kind {
            PlotGroupKind::Surface3D { colormap, colorbar } => {
                self.mode = DisplayMode::SurfaceContour;
                self.colormap = colormap;
                self.colorbar = colorbar;
            }
            PlotGroupKind::Slice3D { colormap, colorbar } => {
                self.mode = DisplayMode::SliceContour;
                self.colormap = colormap;
                self.colorbar = colorbar;
                self.clip_enabled = true;
                self.clip_show_slice = true;
                if let Some(DatasetDef { kind: DatasetKind::CutPlane { axis, offset, .. }, .. }) = ds {
                    self.clip_axis = axis;
                    self.clip_offset = offset;
                }
            }
            PlotGroupKind::LineGraph1D => {
                if let Some(DatasetDef { kind: DatasetKind::CutLine3D { cut_line, .. }, .. }) = ds {
                    self.cut_line = cut_line;
                }
            }
            PlotGroupKind::PointEval => {
                if let Some(DatasetDef { kind: DatasetKind::CutPoint3D { probes, .. }, .. }) = ds {
                    self.probes = probes;
                }
            }
        }
    }

    pub fn next_dataset_id(&mut self, prefix: &str) -> String {
        let mut n = self.next_ds_seq.max(2);
        loop {
            let cand = format!("{prefix}{n}");
            n += 1;
            if !self.datasets.iter().any(|d| d.id == cand) {
                self.next_ds_seq = n;
                return cand;
            }
        }
    }

    pub fn next_plot_group_id(&mut self) -> String {
        let mut n = self.next_pg_seq.max(5);
        loop {
            let cand = format!("pg{n}");
            n += 1;
            if !self.plot_groups.iter().any(|p| p.id == cand) {
                self.next_pg_seq = n;
                return cand;
            }
        }
    }
}

fn trailing_number(s: &str) -> Option<usize> {
    let digits_start = s.rfind(|c: char| !c.is_ascii_digit()).map(|i| i + 1).unwrap_or(0);
    if digits_start < s.len() {
        s[digits_start..].parse().ok()
    } else {
        None
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExternalConfig {
    pub command: String,
    pub job_path: String,
}

// ---------------------------------------------------------------------------
// Project
// ---------------------------------------------------------------------------

/// A user-defined function (COMSOL 全局定义 › 函数): name(a, b) = expression.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    pub args: Vec<String>,
    pub expression: String,
    #[serde(default)]
    pub description: String,
}

impl FunctionDef {
    pub fn new(name: &str, args: &[&str], expression: &str, description: &str) -> Self {
        Self {
            name: name.into(),
            args: args.iter().map(|a| a.to_string()).collect(),
            expression: expression.into(),
            description: description.into(),
        }
    }
}

/// A named coordinate system (COMSOL 全局定义 › 坐标系): origin and a
/// rotation about the Z axis. Used as the array direction when requested.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoordSystem {
    pub name: String,
    pub x0: String,
    pub y0: String,
    pub z0: String,
    #[serde(default)]
    pub rot_z_deg: String,
    #[serde(default)]
    pub description: String,
}

impl CoordSystem {
    pub fn new(name: &str, x0: &str, y0: &str, z0: &str, rot_z_deg: &str, description: &str) -> Self {
        Self {
            name: name.into(),
            x0: x0.into(),
            y0: y0.into(),
            z0: z0.into(),
            rot_z_deg: rot_z_deg.into(),
            description: description.into(),
        }
    }
}

/// Resolve a Box Selection to the boundary condition it defines. Boundary ids
/// are deliberately *not* stored: they are re-picked from the spatial box by
/// the caller after every geometry rebuild.
impl BoxSelectionDef {
    pub fn to_heat_bc(&self, id: u32) -> HeatBc {
        HeatBc {
            id,
            boundary: 1,
            kind: self.kind.clone(),
            value: self.value.clone(),
            h: self.h.clone(),
            t_inf: self.t_inf.clone(),
            selection: Some(self.name.clone()),
        }
    }

    /// Pick the boundary whose centre is closest to the selection's centre,
    /// scanning the preview scene's boundaries (the same list the UI shows).
    /// Returns the boundary id, or None when nothing matches.
    pub fn resolve_boundary(&self, scene: &crate::geometry::PreviewScene, params: &HashMap<String, f64>) -> Option<u32> {
        let lo = crate::expr::eval(&self.min[0], params).ok()?;
        let hi = crate::expr::eval(&self.max[0], params).ok()?;
        let mut lo = [lo, lo, lo];
        let mut hi = [hi, hi, hi];
        for axis in 0..3 {
            let a = crate::expr::eval(&self.min[axis], params).ok()?;
            let b = crate::expr::eval(&self.max[axis], params).ok()?;
            lo[axis] = a.min(b);
            hi[axis] = a.max(b);
        }
        let target = [
            (lo[0] + hi[0]) * 0.5,
            (lo[1] + hi[1]) * 0.5,
            (lo[2] + hi[2]) * 0.5,
        ];
        let mut best: Option<(f64, u32)> = None;
        for b in &scene.boundaries {
            // Boundary centroid from the preview triangles carrying this id.
            let mut sum = [0.0f64; 3];
            let mut n = 0usize;
            for t in &scene.tris {
                if t.boundary_id == b.id {
                    for v in 0..3 {
                        sum[0] += t.p[v][0] as f64;
                        sum[1] += t.p[v][1] as f64;
                        sum[2] += t.p[v][2] as f64;
                    }
                    n += 3;
                }
            }
            if n == 0 {
                continue;
            }
            let centre = [sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64];
            let d2 = (centre[0] - target[0]).powi(2)
                + (centre[1] - target[1]).powi(2)
                + (centre[2] - target[2]).powi(2);
            if best.map(|(d, _)| d2 < d).unwrap_or(true) {
                best = Some((d2, b.id));
            }
        }
        best.map(|(_, id)| id)
    }
}

/// A user-defined variable (COMSOL 组件 › 定义 › 变量): name = expression,
/// evaluated after the global parameters and functions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VariableDef {
    pub name: String,
    pub expression: String,
    #[serde(default)]
    pub description: String,
}

impl VariableDef {
    pub fn new(name: &str, expression: &str, description: &str) -> Self {
        Self { name: name.into(), expression: expression.into(), description: description.into() }
    }
}

/// User-defined functions (COMSOL 全局定义 › 函数).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Project {
    pub format: String,
    pub version: u32,
    pub name: String,
    pub parameters: Vec<Parameter>,
    #[serde(default)]
    pub functions: Vec<FunctionDef>,
    #[serde(default)]
    pub variables: Vec<VariableDef>,
    #[serde(default)]
    pub coord_systems: Vec<CoordSystem>,
    #[serde(default)]
    pub box_selections: Vec<BoxSelectionDef>,
    pub geometry: Vec<GeometryFeature>,
    #[serde(default = "default_finalization_legacy")]
    pub geometry_finalization: GeometryFinalization,
    #[serde(default)]
    pub identity_pairs: Vec<IdentityPair>,
    /// Distinguishes projects created/edited with Identity Pair support from legacy FormAssembly
    /// JSON files so legacy files keep disconnected domains until the user opts into continuity.
    #[serde(default)]
    pub identity_pairs_initialized: bool,
    pub materials: Vec<MaterialDef>,
    pub physics: PhysicsConfig,
    pub mesh: MeshSettings,
    pub study: StudyConfig,
    pub results: ResultsConfig,
    pub external: ExternalConfig,
}

impl Project {
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("序列化工程失败: {e}"))
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let raw: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("解析工程文件失败: {e}"))?;
        let has_current_section = raw
            .get("physics")
            .and_then(|ph| ph.get("current"))
            .is_some();
        let mut p: Project =
            serde_json::from_value(raw).map_err(|e| format!("解析工程文件失败: {e}"))?;
        if p.format != PROJECT_FORMAT {
            return Err(format!(
                "不是受支持的工程文件格式（format = {}）",
                p.format
            ));
        }
        if p.materials.is_empty() {
            return Err("工程文件缺少材料定义".to_owned());
        }
        p.ensure_domain_conditions(p.geometry.len().max(1));
        if !has_current_section && p.physics.current.boundaries.is_empty() && !p.geometry.is_empty() {
            let mut next_id = p.next_bc_id();
            for eb in &p.physics.electro.boundaries {
                match eb.kind {
                    ElectroBcKind::Ground => {
                        p.physics.current.boundaries.push(CurrentBc {
                            id: next_id,
                            boundary: eb.boundary,
                            kind: CurrentBcKind::Ground,
                            value: "0".into(),
                            selection: eb.selection.clone(),
                        });
                        next_id += 1;
                    }
                    ElectroBcKind::Potential => {
                        p.physics.current.boundaries.push(CurrentBc {
                            id: next_id,
                            boundary: eb.boundary,
                            kind: CurrentBcKind::Potential,
                            value: eb.value.clone(),
                            selection: eb.selection.clone(),
                        });
                        next_id += 1;
                    }
                    ElectroBcKind::SurfaceCharge => {}
                }
            }
            if p.physics.current.boundaries.is_empty() {
                let pot_val = if p.parameters.iter().any(|par| par.name == "V0") {
                    "V0".to_owned()
                } else {
                    "10".to_owned()
                };
                p.physics.current.boundaries.push(CurrentBc {
                    id: next_id,
                    boundary: 1,
                    kind: CurrentBcKind::Ground,
                    value: "0".into(),
                    selection: None,
                });
                p.physics.current.boundaries.push(CurrentBc {
                    id: next_id + 1,
                    boundary: 2,
                    kind: CurrentBcKind::Potential,
                    value: pot_val,
                    selection: None,
                });
            }
        }
        p.results.ensure_defaults();
        Ok(p)
    }

    /// Resolve parameter values into a map.
    /// Built-in engineering template: steel cantilever beam harmonic frequency sweep (FRF).
    pub fn demo_cantilever_frf() -> Self {
        let mut p = Self::demo();
        p.name = "悬臂梁频域谐响应 (FRF)".into();
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::FrequencyDomain;
        p.study.freq_start_hz = "30".into();
        p.study.freq_end_hz = "140".into();
        p.study.freq_steps = 12;
        p.study.freq_log_scale = false;
        p.study.damping_alpha = "2.0".into();
        p.study.damping_beta = "1e-4".into();
        p.mesh.preset = MeshPreset::Coarser;
        p.mesh.element_order = ElementOrder::QuadraticP2;
        p.geometry = vec![GeometryFeature {
            name: "悬臂钢梁".into(),
            kind: GeometryKind::Box {
                width: "1.0".into(),
                depth: "0.1".into(),
                height: "0.1".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 6.min(p.materials.len().saturating_sub(1)),
        }];
        p.physics.solid.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "0, 0, 0".into(),
        }];
        // Box domain 0 boundary IDs: 1(-X), 2(+X), 3(-Y), 4(+Y), 5(-Z), 6(+Z)
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: 1,
                selection: None,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true; 3],
            },
            SolidBc {
                id: 2,
                boundary: 2,
                selection: None,
                kind: SolidBcKind::BoundaryLoad,
                values: ["0".into(), "0".into(), "-1e4".into()],
                mask: [true; 3],
            },
        ];
        p
    }

    /// Built-in engineering template: 3D microchannel laminar Poiseuille flow.
    pub fn demo_poiseuille_channel() -> Self {
        let mut p = Self::demo();
        p.name = "微流道层流 (Poiseuille)".into();
        p.physics.kind = PhysicsKind::LaminarFlow;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = MeshPreset::Normal;
        p.geometry = vec![GeometryFeature {
            name: "流体微通道".into(),
            kind: GeometryKind::Box {
                width: "0.2".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        if let Some(m) = p.materials.get_mut(0) {
            m.name = "流体介质".into();
            m.rho = "1000".into();
            m.mu = "0.05".into();
            m.k = "0.6".into();
            m.cp = "4180".into();
        }
        p.physics.fluid.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "0, 0, 0".into(),
        }];
        p.physics.fluid.fluid_domains.clear();
        p.physics.fluid.boundaries = vec![
            FluidBc { id: 1, boundary: 1, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 2, boundary: 2, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 3, boundary: 3, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 4, boundary: 4, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 5, boundary: 5, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 6, boundary: 6, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
        ];
        p
    }

    /// Built-in engineering template: 2-domain heatsink Conjugate Heat Transfer (solid + fluid).
    pub fn demo_heatsink_cht() -> Self {
        let mut p = Self::demo();
        p.name = "散热基板共轭传热 (CHT)".into();
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = MeshPreset::Normal;
        // Keep builtin Aluminum (index 1) intact for the substrate and append a dedicated coolant material.
        let al_idx = 1.min(p.materials.len().saturating_sub(1));
        let mut coolant = p.materials[0].clone();
        coolant.name = "冷却液 (水)".into();
        coolant.rho = "1000".into();
        coolant.mu = "0.05".into();
        coolant.k = "0.6".into();
        coolant.cp = "4180".into();
        let coolant_idx = p.materials.len();
        p.materials.push(coolant);
        p.geometry = vec![
            GeometryFeature {
                name: "发热铝基板".into(),
                kind: GeometryKind::Box {
                    width: "0.2".into(),
                    depth: "0.04".into(),
                    height: "0.02".into(),
                },
                position: ["0".into(), "0".into(), "-0.02".into()],
                material: al_idx,
            },
            GeometryFeature {
                name: "冷却流道".into(),
                kind: GeometryKind::Box {
                    width: "0.2".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0".into(), "0".into(), "0.01".into()],
                material: coolant_idx,
            },
        ];
        // Domain 1 is fluid, domain 0 is solid heatsink
        p.physics.fluid.fluid_domains = vec![1];
        p.physics.fluid.domain_sources = vec![
            DomainCondition { domain: 0, expression: "0, 0, 0".into() },
            DomainCondition { domain: 1, expression: "0, 0, 0".into() },
        ];
        // Domain 1 boundaries: 7(-X), 8(+X), 9(-Y), 10(+Y), 11(-Z), 12(+Z)
        p.physics.fluid.boundaries = vec![
            FluidBc { id: 1, boundary: 7, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.03".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 2, boundary: 8, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 3, boundary: 9, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 4, boundary: 10, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
            FluidBc { id: 5, boundary: 12, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into() },
        ];
        p.physics.heat.domain_sources = vec![
            DomainCondition { domain: 0, expression: "5e5".into() },
            DomainCondition { domain: 1, expression: "0".into() },
        ];
        p.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: 7, selection: None, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "10".into(), t_inf: "293.15".into() },
        ];
        p
    }

    pub fn param_map(&self) -> HashMap<String, f64> {
        evaluate_parameters(&self.parameters).0
    }

    fn default_parameters() -> Vec<Parameter> {
        vec![
            Parameter { name: "L".into(), expression: "0.10".into(), description: "模型长度 (X 方向) [m]".into() },
            Parameter { name: "W".into(), expression: "0.06".into(), description: "模型宽度 (Y 方向) [m]".into() },
            Parameter { name: "H".into(), expression: "0.02".into(), description: "模型高度 (Z 方向) [m]".into() },
            Parameter { name: "Q0".into(), expression: "8e6".into(), description: "热源功率密度 [W/m³]".into() },
            Parameter { name: "Rq".into(), expression: "0.025".into(), description: "高斯热源特征半径 [m]".into() },
            Parameter { name: "h_conv".into(), expression: "15".into(), description: "表面对流换热系数 [W/(m²·K)]".into() },
            Parameter { name: "T_amb".into(), expression: "293.15".into(), description: "环境温度 [K]".into() },
            Parameter { name: "T_base".into(), expression: "293.15".into(), description: "底面固定温度 [K]".into() },
            Parameter { name: "k_al".into(), expression: "205".into(), description: "铝的导热系数 [W/(m·K)]".into() },
            Parameter { name: "rho0".into(), expression: "1e-6".into(), description: "体电荷密度 [C/m³]".into() },
            Parameter { name: "V0".into(), expression: "10".into(), description: "电极电势 [V]".into() },
        ]
    }

    fn default_functions() -> Vec<FunctionDef> {
        vec![FunctionDef::new("f", &["x"], "x^2*exp(-x^2)", "示例：单变量解析函数 f(x)")]
    }

    fn default_heat(domain_sources: Vec<DomainCondition>, boundaries: Vec<HeatBc>) -> HeatPhysics {
        HeatPhysics { domain_sources, boundaries }
    }

    fn default_electro(
        domain_sources: Vec<DomainCondition>,
        boundaries: Vec<ElectroBc>,
    ) -> ElectroPhysics {
        ElectroPhysics { domain_sources, boundaries }
    }

    fn default_cut_line() -> CutLineDef {
        CutLineDef {
            start: ["-L/2".into(), "0".into(), "H".into()],
            end: ["L/2".into(), "0".into(), "H".into()],
            samples: 80,
        }
    }

    fn default_probe() -> ProbeDef {
        ProbeDef { name: "探针 1 · 顶面中心".into(), x: "0".into(), y: "0".into(), z: "H".into() }
    }

    /// A new, simple, solvable block model.
    pub fn blank() -> Self {
        let materials = builtin_materials();
        let mut p = Self {
            format: PROJECT_FORMAT.into(),
            version: PROJECT_VERSION,
            name: "未命名模型".into(),
            parameters: Self::default_parameters(),
            functions: Self::default_functions(),
            variables: vec![VariableDef::new("T_max", "T_amb + 50", "示例：由参数推导出的温度上限 [K]")],
            coord_systems: vec![CoordSystem::new("csys1", "0", "0", "0", "0", "默认全局坐标系")],
            box_selections: Vec::new(),
            geometry: vec![GeometryFeature::box_feature("金属块", "L", "W", "H", 1)],
            geometry_finalization: GeometryFinalization::FormUnion,
            identity_pairs: Vec::new(),
            identity_pairs_initialized: true,
            materials,
            physics: PhysicsConfig {
                kind: PhysicsKind::HeatTransfer,
                heat: Self::default_heat(
                    vec![DomainCondition { domain: 0, expression: "Q0".into() }],
                    vec![],
                ),
                electro: Self::default_electro(
                    vec![DomainCondition { domain: 0, expression: "0".into() }],
                    vec![],
                ),
                current: CurrentPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0".into() }],
                    boundaries: vec![],
                },
                solid: SolidPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0, 0, 0".into() }],
                    boundaries: vec![],
                    ref_temperature: default_ref_temperature(),
                },
                fluid: FluidPhysics::default(),
            },
            mesh: MeshSettings { preset: MeshPreset::Normal, show_wireframe: true, element_order: ElementOrder::LinearP1, domain_size_factors: Vec::new(), imported_mesh_path: String::new(), feature_angle_deg: default_feature_angle_deg(), amr_enabled: false, amr_max_passes: default_amr_max_passes(), amr_refine_fraction: default_amr_refine_fraction() },
            study: StudyConfig {
                kind: StudyKind::Stationary,
                sweep_parameter: "h_conv".into(),
                sweep_values: "10, 25, 50, 100".into(),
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
                topo_vol_frac: default_topo_vol_frac(),
                topo_penalty: default_topo_penalty(),
                topo_filter_radius: String::new(),
                topo_max_iter: default_topo_max_iter(),
            },
            results: ResultsConfig {
                mode: DisplayMode::SurfaceContour,
                colormap: ColormapKind::Viridis,
                colorbar: true,
                clip_enabled: false,
                clip_axis: ClipAxis::X,
                clip_offset: 0.0,
                clip_show_slice: true,
                probes: vec![Self::default_probe()],
                cut_line: Self::default_cut_line(),
                active_case: 0,
                datasets: Vec::new(),
                plot_groups: Vec::new(),
                active_plot_group: None,
                next_ds_seq: 0,
                next_pg_seq: 0,
                derived_values: Vec::new(),
                next_dv_seq: 0,
                plot_quantity: PlotQuantity::Primary,
                vector_overlay: false,
                arrow_scale: default_arrow_scale(),
                arrow_max_count: default_arrow_max_count(),
                deform_enabled: true,
                deform_scale: 0.0,
                deform_show_undeformed: true,
                isosurface_enabled: false,
                isosurface_levels: default_iso_levels(),
                streamline_enabled: false,
                streamline_count: default_streamline_count(),
                streamline_max_steps: default_streamline_steps(),
            },
            external: ExternalConfig {
                command: String::new(),
                job_path: "physiccraft_job/job.json".into(),
            },
        };
        p.add_domain_defaults(0);
        p.results.ensure_defaults();
        p
    }

    /// Built-in one-click demo: aluminium heat-spreader block with a localised
    /// Gaussian heat source on top of a fixed-temperature base and convective
    /// cooling on the remaining faces.
    pub fn demo() -> Self {
        let materials = builtin_materials();
        let mut p = Self {
            format: PROJECT_FORMAT.into(),
            version: PROJECT_VERSION,
            name: "演示：带局部热源与对流散热的 3D 金属散热块".into(),
            parameters: vec![
                Parameter { name: "L".into(), expression: "0.12".into(), description: "散热块长度 (X) [m]".into() },
                Parameter { name: "W".into(), expression: "0.08".into(), description: "散热块宽度 (Y) [m]".into() },
                Parameter { name: "H".into(), expression: "0.02".into(), description: "散热块高度 (Z) [m]".into() },
                Parameter { name: "Q0".into(), expression: "4.0e7".into(), description: "热源峰值功率密度 [W/m³]".into() },
                Parameter { name: "Rq".into(), expression: "0.016".into(), description: "高斯热源特征半径 [m]".into() },
                Parameter { name: "h_conv".into(), expression: "28".into(), description: "表面对流换热系数 [W/(m²·K)]".into() },
                Parameter { name: "T_amb".into(), expression: "293.15".into(), description: "环境温度 [K]".into() },
                Parameter { name: "T_base".into(), expression: "293.15".into(), description: "底面固定温度 [K]".into() },
                Parameter { name: "k_al".into(), expression: "205".into(), description: "铝的导热系数 [W/(m·K)]".into() },
                Parameter { name: "rho0".into(), expression: "1e-6".into(), description: "体电荷密度 [C/m³]".into() },
                Parameter { name: "V0".into(), expression: "10".into(), description: "电极电势 [V]".into() },
                Parameter { name: "k_T_amb".into(), expression: "k_T(T_amb)".into(), description: "演示：由自定义函数 k_T(T) 求得的导热系数 [W/(m·K)]".into() },
            ],
            functions: vec![
                FunctionDef::new("f", &["x"], "x^2*exp(-x^2)", "示例：单变量解析函数 f(x)"),
                FunctionDef::new("k_T", &["T"], "205 - 0.1*(T - 293.15)", "示例：随温度变化的导热系数 k(T) [W/(m·K)]"),
            ],
            variables: vec![
                VariableDef::new("T_max", "T_amb + 50", "示例：由参数推导出的温度上限 [K]"),
                VariableDef::new("Q_avg", "Q0/2", "示例：高斯热源的平均功率密度 [W/m³]"),
            ],
            coord_systems: vec![
                CoordSystem::new("csys1", "0", "0", "0", "0", "全局坐标系（原点在模型中心）"),
                CoordSystem::new("csys_diag", "0", "0", "0", "45", "示例：绕 Z 轴旋转 45° 的坐标系"),
            ],
            box_selections: vec![
                BoxSelectionDef {
                    name: "sel_bottom".into(),
                    min: ["-L/2", "-W/2", "-H/2"].map(String::from),
                    max: ["L/2", "W/2", "-H/2"].map(String::from),
                    kind: HeatBcKind::Temperature,
                    value: "T_base".into(),
                    h: "0".into(),
                    t_inf: "0".into(),
                },
            ],
            geometry: vec![GeometryFeature::box_feature("散热块 (铝)", "L", "W", "H", 1)],
            geometry_finalization: GeometryFinalization::FormUnion,
            identity_pairs: Vec::new(),
            identity_pairs_initialized: true,
            materials,
            physics: PhysicsConfig {
                kind: PhysicsKind::HeatTransfer,
                heat: Self::default_heat(
                    vec![DomainCondition {
                        domain: 0,
                        expression: "Q0*exp(-(x^2+y^2)/(2*Rq^2))".into(),
                    }],
                    vec![],
                ),
                electro: Self::default_electro(
                    vec![DomainCondition { domain: 0, expression: "0".into() }],
                    vec![],
                ),
                current: CurrentPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0".into() }],
                    boundaries: vec![],
                },
                solid: SolidPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0, 0, 0".into() }],
                    boundaries: vec![],
                    ref_temperature: default_ref_temperature(),
                },
                fluid: FluidPhysics::default(),
            },
            mesh: MeshSettings { preset: MeshPreset::Normal, show_wireframe: true, element_order: ElementOrder::LinearP1, domain_size_factors: Vec::new(), imported_mesh_path: String::new(), feature_angle_deg: default_feature_angle_deg(), amr_enabled: false, amr_max_passes: default_amr_max_passes(), amr_refine_fraction: default_amr_refine_fraction() },
            study: StudyConfig {
                kind: StudyKind::Stationary,
                sweep_parameter: "h_conv".into(),
                sweep_values: "10, 25, 50, 100".into(),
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
                topo_vol_frac: default_topo_vol_frac(),
                topo_penalty: default_topo_penalty(),
                topo_filter_radius: String::new(),
                topo_max_iter: default_topo_max_iter(),
            },
            results: ResultsConfig {
                mode: DisplayMode::SurfaceContour,
                colormap: ColormapKind::Viridis,
                colorbar: true,
                clip_enabled: false,
                clip_axis: ClipAxis::X,
                clip_offset: 0.0,
                clip_show_slice: true,
                probes: vec![Self::default_probe()],
                cut_line: Self::default_cut_line(),
                active_case: 0,
                datasets: Vec::new(),
                plot_groups: Vec::new(),
                active_plot_group: None,
                next_ds_seq: 0,
                next_pg_seq: 0,
                derived_values: Vec::new(),
                next_dv_seq: 0,
                plot_quantity: PlotQuantity::Primary,
                vector_overlay: false,
                arrow_scale: default_arrow_scale(),
                arrow_max_count: default_arrow_max_count(),
                deform_enabled: true,
                deform_scale: 0.0,
                deform_show_undeformed: true,
                isosurface_enabled: false,
                isosurface_levels: default_iso_levels(),
                streamline_enabled: false,
                streamline_count: default_streamline_count(),
                streamline_max_steps: default_streamline_steps(),
            },
            external: ExternalConfig {
                command: String::new(),
                job_path: "physiccraft_job/job.json".into(),
            },
        };
        p.add_domain_defaults(0);
        p.results.ensure_defaults();
        p
    }

    pub fn next_bc_id(&self) -> u32 {
        let mut max_id = 0;
        for b in &self.physics.heat.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.electro.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.current.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.solid.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.fluid.boundaries {
            max_id = max_id.max(b.id);
        }
        max_id + 1
    }

    /// Append sensible default boundary conditions for a domain (boundary ids
    /// `domain*6+1 ..= domain*6+6`, bins -X,+X,-Y,+Y,-Z,+Z).
    pub fn add_domain_defaults(&mut self, domain: usize) {
        let base = (domain as u32) * 6;
        // Heat: bottom fixed temperature, everything else convective cooling.
        for bin in 0..6u32 {
            let boundary = base + bin + 1;
            let bc = if bin == 4 {
                HeatBc {
                    id: 0,
                    boundary,
                    kind: HeatBcKind::Temperature,
                    value: "T_base".into(),
                    h: "h_conv".into(),
                    t_inf: "T_amb".into(),
                    selection: None,
                }
            } else {
                HeatBc {
                    id: 0,
                    boundary,
                    kind: HeatBcKind::Convection,
                    value: "0".into(),
                    h: "h_conv".into(),
                    t_inf: "T_amb".into(),
                    selection: None,
                }
            };
            let id = self.next_bc_id();
            let mut bc = bc;
            bc.id = id;
            self.physics.heat.boundaries.push(bc);
        }
        // Electrostatics: ground on -X, potential on +X, neutral elsewhere.
        for (bin, kind, value) in [(0u32, ElectroBcKind::Ground, "0"), (1, ElectroBcKind::Potential, "V0")] {
            let id = self.next_bc_id();
            self.physics.electro.boundaries.push(ElectroBc {
                id,
                boundary: base + bin + 1,
                kind,
                value: value.into(),
                selection: None,
            });
        }
        // Electric Currents: ground on -X, potential on +X, insulated elsewhere.
        for (bin, kind, value) in [(0u32, CurrentBcKind::Ground, "0"), (1, CurrentBcKind::Potential, "V0")] {
            let id = self.next_bc_id();
            self.physics.current.boundaries.push(CurrentBc {
                id,
                boundary: base + bin + 1,
                kind,
                value: value.into(),
                selection: None,
            });
        }
        // Solid Mechanics: fixed constraint on -X, downward traction on +X (cantilever default).
        let id_fix = self.next_bc_id();
        self.physics.solid.boundaries.push(SolidBc {
            id: id_fix,
            boundary: base + 1,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
        });
        let id_load = self.next_bc_id();
        self.physics.solid.boundaries.push(SolidBc {
            id: id_load,
            boundary: base + 2,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "0".into(), "-1e6".into()],
            mask: [true, true, true],
            selection: None,
        });
        // Laminar Flow: velocity inlet on -X, pressure outlet on +X, no-slip walls elsewhere.
        let id_in = self.next_bc_id();
        self.physics.fluid.boundaries.push(FluidBc {
            id: id_in,
            boundary: base + 1,
            kind: FluidBcKind::Inlet,
            velocity: ["0.05".into(), "0".into(), "0".into()],
            pressure: "0".into(),
            selection: None,
        });
        let id_out = self.next_bc_id();
        self.physics.fluid.boundaries.push(FluidBc {
            id: id_out,
            boundary: base + 2,
            kind: FluidBcKind::Outlet,
            velocity: ["0".into(), "0".into(), "0".into()],
            pressure: "0".into(),
            selection: None,
        });
        self.ensure_domain_conditions(domain + 1);
    }

    pub fn ensure_domain_conditions(&mut self, domains: usize) {
        for d in 0..domains {
            if !self.physics.heat.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.heat.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.electro.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.electro.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.current.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.current.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.solid.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.solid.domain_sources.push(DomainCondition { domain: d, expression: "0, 0, 0".into() });
            }
            if !self.physics.fluid.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.fluid.domain_sources.push(DomainCondition { domain: d, expression: "0, 0, 0".into() });
            }
        }
        self.physics.heat.domain_sources.retain(|c| c.domain < domains);
        self.physics.electro.domain_sources.retain(|c| c.domain < domains);
        self.physics.current.domain_sources.retain(|c| c.domain < domains);
        self.physics.solid.domain_sources.retain(|c| c.domain < domains);
        self.physics.fluid.domain_sources.retain(|c| c.domain < domains);
    }

    /// Remove boundary conditions and domain conditions belonging to a removed
    /// geometry feature, shifting later domains down by one.
    pub fn remove_domain(&mut self, removed: usize) {
        let base = (removed as u32) * 6;
        let lo = base + 1;
        let hi = base + 6;
        self.physics.heat.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.heat.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics.electro.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.electro.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics.current.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.current.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics.solid.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.solid.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics.fluid.boundaries.retain(|b| b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.fluid.boundaries {
            if b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.results.derived_values.retain(|dv| {
            let domain_removed = dv.kind.is_volume() && dv.domain == Some(removed);
            let boundary_removed =
                dv.kind.is_surface() && dv.boundary.is_some_and(|bid| bid >= lo && bid <= hi);
            !domain_removed && !boundary_removed
        });
        for dv in &mut self.results.derived_values {
            if let Some(d) = dv.domain {
                if d == removed {
                    dv.domain = None;
                } else if d > removed {
                    dv.domain = Some(d - 1);
                }
            }
            if let Some(bid) = dv.boundary {
                if bid >= lo && bid <= hi {
                    dv.boundary = None;
                } else if bid > hi {
                    dv.boundary = Some(bid - 6);
                }
            }
        }
        for conds in [
            &mut self.physics.heat.domain_sources,
            &mut self.physics.electro.domain_sources,
            &mut self.physics.current.domain_sources,
            &mut self.physics.solid.domain_sources,
            &mut self.physics.fluid.domain_sources,
        ] {
            conds.retain(|c| c.domain != removed);
            for c in conds.iter_mut() {
                if c.domain > removed {
                    c.domain -= 1;
                }
            }
        }
        self.physics.fluid.fluid_domains.retain(|&d| d != removed);
        for d in &mut self.physics.fluid.fluid_domains {
            if *d > removed {
                *d -= 1;
            }
        }
        self.mesh.domain_size_factors.retain(|(d, _)| *d != removed);
        for (d, _) in &mut self.mesh.domain_size_factors {
            if *d > removed {
                *d -= 1;
            }
        }
        self.identity_pairs.retain(|p| p.domain_a != removed && p.domain_b != removed);
        for p in &mut self.identity_pairs {
            if p.domain_a > removed {
                p.domain_a -= 1;
            }
            if p.domain_b > removed {
                p.domain_b -= 1;
            }
            for b in p.source_boundaries.iter_mut().chain(p.destination_boundaries.iter_mut()) {
                if *b > hi {
                    *b -= 6;
                }
            }
            let (lo_d, hi_d) = if p.domain_a <= p.domain_b {
                (p.domain_a, p.domain_b)
            } else {
                (p.domain_b, p.domain_a)
            };
            p.key = format!("{lo_d}|{hi_d}");
        }
    }

    /// Synchronize `project.identity_pairs` with newly detected assembly contact pairs,
    /// preserving each pair's `enabled` state and custom name when the domain-pair key matches.
    pub fn sync_identity_pairs(&mut self, detected: Vec<IdentityPair>) {
        if self.geometry_finalization != GeometryFinalization::FormAssembly {
            self.identity_pairs.clear();
            return;
        }
        let prev = std::mem::take(&mut self.identity_pairs);
        self.identity_pairs = detected
            .into_iter()
            .map(|mut p| {
                if let Some(old) = prev.iter().find(|o| {
                    (!o.key.is_empty() && o.key == p.key)
                        || (o.domain_a == p.domain_a && o.domain_b == p.domain_b)
                }) {
                    p.enabled = old.enabled;
                    if !old.name.trim().is_empty() {
                        p.name = old.name.clone();
                    }
                    p.thermal_conductance = old.thermal_conductance.clone();
                    p.contact_stiffness = old.contact_stiffness.clone();
                }
                p
            })
            .collect();
    }

    /// Return the active (enabled) identity pairs for solving / Elmer export, applying any
    /// `project.identity_pairs` enabled/disabled overrides onto `mesh_pairs`.
    pub fn active_identity_pairs(&self, mesh_pairs: &[IdentityPair]) -> Vec<IdentityPair> {
        if self.geometry_finalization != GeometryFinalization::FormAssembly {
            return Vec::new();
        }
        let default_en = self.identity_pairs_initialized;
        mesh_pairs
            .iter()
            .filter_map(|mp| {
                let matched = self.identity_pairs.iter().find(|pp| {
                    (!pp.key.is_empty() && pp.key == mp.key)
                        || (pp.domain_a == mp.domain_a && pp.domain_b == mp.domain_b)
                });
                let enabled = matched
                    .map(|pp| pp.enabled)
                    .unwrap_or(default_en && mp.enabled);
                if enabled && !mp.source_boundaries.is_empty() && !mp.destination_boundaries.is_empty() {
                    let mut p = mp.clone();
                    p.enabled = true;
                    if let Some(pp) = matched {
                        p.thermal_conductance = pp.thermal_conductance.clone();
                        p.contact_stiffness = pp.contact_stiffness.clone();
                    }
                    Some(p)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn domain_condition_expr(&self, physics: PhysicsKind, domain: usize) -> &str {
        let list = match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => &self.physics.heat.domain_sources,
            PhysicsKind::Electrostatics => &self.physics.electro.domain_sources,
            PhysicsKind::ElectricCurrents => &self.physics.current.domain_sources,
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => &self.physics.solid.domain_sources,
            PhysicsKind::LaminarFlow => &self.physics.fluid.domain_sources,
        };
        list.iter()
            .find(|c| c.domain == domain)
            .map(|c| c.expression.as_str())
            .unwrap_or(if physics.is_structural() || physics == PhysicsKind::LaminarFlow {
                "0, 0, 0"
            } else {
                "0"
            })
    }

    pub fn set_domain_condition(&mut self, physics: PhysicsKind, domain: usize, expr: String) {
        let list = match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => &mut self.physics.heat.domain_sources,
            PhysicsKind::Electrostatics => &mut self.physics.electro.domain_sources,
            PhysicsKind::ElectricCurrents => &mut self.physics.current.domain_sources,
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => &mut self.physics.solid.domain_sources,
            PhysicsKind::LaminarFlow => &mut self.physics.fluid.domain_sources,
        };
        if let Some(c) = list.iter_mut().find(|c| c.domain == domain) {
            c.expression = expr;
        } else {
            list.push(DomainCondition { domain, expression: expr });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{BoundaryInfo, Bounds, PreviewScene, SurfaceTri};
    use glam::DVec3;

    #[test]
    fn parameter_resolution_handles_dependencies_and_cycles() {
        let params = vec![
            Parameter { name: "a".into(), expression: "b*2".into(), description: String::new() },
            Parameter { name: "b".into(), expression: "3".into(), description: String::new() },
            Parameter { name: "c".into(), expression: "c+1".into(), description: String::new() },
        ];
        let (map, evals) = evaluate_parameters(&params);
        assert_eq!(map.get("a"), Some(&6.0));
        assert_eq!(map.get("b"), Some(&3.0));
        assert!(evals[2].error.is_some());
    }

    #[test]
    fn box_selection_resolves_boundary_by_space() {
        // A preview scene with one box domain and six boundary ids (1..=6).
        let mut scene = PreviewScene::default();
        scene.bbox = Bounds::from_min_max(
            DVec3::new(-0.5, -0.5, -0.5),
            DVec3::new(0.5, 0.5, 0.5),
        );
        let corners = [
            (-0.5, 0.5),
            (0.5, 0.5),
            (-0.5, -0.5),
            (0.5, -0.5),
            (-0.5, 0.5),
            (0.5, 0.5),
        ];
        for (bin, c) in corners.iter().enumerate() {
            let id = bin as u32 + 1;
            scene.boundaries.push(BoundaryInfo {
                id,
                domain: 0,
                bin,
                name: format!("{id}"),
                area: 1.0,
            });
            scene.tris.push(SurfaceTri {
                p: [[c.0 as f32, c.1 as f32, -0.5], [c.0 as f32, c.1 as f32, 0.5], [0.0, 0.0, 0.5]],
                n: [[0.0, 0.0, 0.0]; 3],
                boundary_id: id,
                domain: 0,
                color: [1.0, 1.0, 1.0],
                scalar: [0.0, 0.0, 0.0],
            });
        }
        let mut params = HashMap::new();
        params.insert("L".to_owned(), 1.0);
        let sel = BoxSelectionDef {
            name: "sel".into(),
            min: ["-0.5", "-0.5", "-0.5"].map(String::from),
            max: ["0.5", "0.5", "0.5"].map(String::from),
            kind: HeatBcKind::Temperature,
            value: "T_base".into(),
            h: "0".into(),
            t_inf: "0".into(),
        };
        let id = sel.resolve_boundary(&scene, &params).expect("boundary");
        assert!(id >= 1 && id <= 6);
        let bc = sel.to_heat_bc(7);
        assert_eq!(bc.selection.as_deref(), Some("sel"));
        assert_eq!(bc.kind, HeatBcKind::Temperature);
    }

    #[test]
    fn split_box_expressions_evaluate() {
        let demo = Project::demo();
        let (map, _) = evaluate_project_parameters(&demo);
        let (nx, k) = (2usize, 0usize);
        let w = format!("(L)/({nx})");
        let x = format!("(0)+((L)/({nx}))*({k} + 0.5 - ({nx})/2.0)",);
        assert!((expr::eval(&w, &map).unwrap() - 0.06).abs() < 1e-12);
        assert!((expr::eval(&x, &map).unwrap() + 0.03).abs() < 1e-12);
        let k = 1usize;
        let x1 = format!("(0)+((L)/({nx}))*({k} + 0.5 - ({nx})/2.0)");
        assert!((expr::eval(&x1, &map).unwrap() - 0.03).abs() < 1e-12);
    }

    #[test]
    fn variables_see_parameters_and_functions() {
        let demo = Project::demo();
        let (map, _) = evaluate_project_parameters(&demo);
        assert!((map["T_max"] - 343.15).abs() < 1e-9);
        assert!((map["Q_avg"] - 2.0e7).abs() < 1e-3);
        let vars = vec![
            VariableDef::new("a", "T_amb + 1", ""),
            VariableDef::new("b", "a*2", ""),
            VariableDef::new("c", "k_T(T_amb + 100)", ""),
        ];
        let evals = evaluate_variables(&vars, &map);
        assert!(evals.iter().all(|e| e.error.is_none()), "{evals:?}");
        assert!((evals[1].value.unwrap() - 588.3).abs() < 1e-6);
        assert!((evals[2].value.unwrap() - 195.0).abs() < 1e-6);
    }

    #[test]
    fn user_functions_are_callable() {
        let funcs = vec![
            ("f".to_string(), vec!["x".to_string()], "x^2*exp(-x^2)".to_string()),
            ("add".to_string(), vec!["a".to_string(), "b".to_string()], "a+b".to_string()),
        ];
        expr::set_user_functions(&funcs);
        let vars = HashMap::new();
        let x = expr::eval("f(2)", &vars).unwrap();
        assert!((x - 4.0 * (-4.0f64).exp()).abs() < 1e-12);
        assert!((expr::eval("add(1, 2.5)", &vars).unwrap() - 3.5).abs() < 1e-12);
        assert!(expr::eval("f(1, 2)", &vars).is_err());
        expr::clear_user_functions();
        assert!(expr::eval("f(2)", &vars).is_err());
    }

    #[test]
    fn demo_parameters_evaluate() {
        let demo = Project::demo();
        let (map, evals) = evaluate_project_parameters(&demo);
        assert!(evals.iter().all(|e| e.error.is_none()), "{evals:?}");
        assert!((map["k_T_amb"] - 205.0).abs() < 1e-9);
        assert!((map["L"] - 0.12).abs() < 1e-12);
        assert!((map["h_conv"] - 28.0).abs() < 1e-12);
    }

    #[test]
    fn sweep_parser() {
        let vars = HashMap::new();
        assert_eq!(parse_sweep_values("10, 25, 50", &vars).unwrap(), vec![10.0, 25.0, 50.0]);
        assert_eq!(parse_sweep_values("range(0, 0.5, 1)", &vars).unwrap(), vec![0.0, 0.5, 1.0]);
        assert_eq!(parse_sweep_values("1 2 3", &vars).unwrap(), vec![1.0, 2.0, 3.0]);
        assert!(parse_sweep_values("", &vars).is_err());
    }

    #[test]
    fn project_json_roundtrip() {
        let mut demo = Project::demo();
        demo.results.colormap = ColormapKind::Rainbow;
        demo.results.clip_enabled = true;
        demo.results.clip_axis = ClipAxis::Y;
        demo.results.clip_offset = 0.25;
        demo.study.kind = StudyKind::Parametric;
        let text = demo.to_json().unwrap();
        let dir = std::env::temp_dir().join("comsolui_project_test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("demo_roundtrip.json"), &text).unwrap();
        let back = Project::from_json(&text).unwrap();
        assert_eq!(back.name, demo.name);
        assert_eq!(back.parameters.len(), demo.parameters.len());
        assert_eq!(back.geometry.len(), demo.geometry.len());
        assert_eq!(back.results.colormap, ColormapKind::Rainbow);
        assert!(back.results.clip_enabled);
        assert_eq!(back.results.clip_axis, ClipAxis::Y);
        assert!((back.results.clip_offset - 0.25).abs() < 1e-6);
        assert_eq!(back.study.kind, StudyKind::Parametric);
        assert_eq!(back.physics.heat.boundaries.len(), demo.physics.heat.boundaries.len());
        assert!(Project::from_json("{\"format\":\"wrong\"}").is_err());
    }

    #[test]
    fn domain_removal_shifts_boundaries() {
        let mut p = Project::blank();
        p.geometry.push(GeometryFeature::box_feature("b", "0.05", "0.05", "0.05", 0));
        p.add_domain_defaults(1);
        assert!(p.physics.heat.boundaries.iter().any(|b| b.boundary == 12));
        p.remove_domain(0);
        assert!(p.physics.heat.boundaries.iter().all(|b| b.boundary <= 6));
        assert!(p.physics.heat.domain_sources.iter().all(|c| c.domain == 0));
    }

    #[test]
    fn from_json_migrates_legacy_current_but_preserves_explicit_empty() {
        let mut p = Project::demo();
        // Explicitly cleared current BCs must stay empty after save + reload.
        p.physics.current.boundaries.clear();
        let saved = p.to_json().unwrap();
        let reloaded = Project::from_json(&saved).unwrap();
        assert!(reloaded.physics.current.boundaries.is_empty());

        // Legacy JSON missing physics.current must migrate from electro.boundaries.
        let mut raw: serde_json::Value = serde_json::from_str(&saved).unwrap();
        raw.get_mut("physics")
            .and_then(|ph| ph.as_object_mut())
            .unwrap()
            .remove("current");
        let legacy_text = serde_json::to_string(&raw).unwrap();
        let migrated = Project::from_json(&legacy_text).unwrap();
        assert!(!migrated.physics.current.boundaries.is_empty());
    }
}
