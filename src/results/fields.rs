//! Nodal derived fields, vector arrows, deformed geometry, isosurfaces, and streamlines.

use super::*;

// Derived Nodal Fields & 3D Flux Vector Arrows
// ---------------------------------------------------------------------------

pub(super) fn tet_grad_vol_centroid(
    mesh: &MeshData,
    values: &[f64],
    tet: [u32; 4],
) -> Option<(DVec3, f64, DVec3)> {
    let tp = [
        mesh.node_vec(tet[0]),
        mesh.node_vec(tet[1]),
        mesh.node_vec(tet[2]),
        mesh.node_vec(tet[3]),
    ];
    let j = glam::DMat3::from_cols(tp[1] - tp[0], tp[2] - tp[0], tp[3] - tp[0]);
    let det = j.determinant();
    let vol = det.abs() / 6.0;
    if vol < 1e-26 || !vol.is_finite() {
        return None;
    }
    let inv_t = j.inverse().transpose();
    let g1 = inv_t.x_axis;
    let g2 = inv_t.y_axis;
    let g3 = inv_t.z_axis;
    let g0 = -(g1 + g2 + g3);
    let grad_u = g0 * values[tet[0] as usize]
        + g1 * values[tet[1] as usize]
        + g2 * values[tet[2] as usize]
        + g3 * values[tet[3] as usize];
    let centroid = (tp[0] + tp[1] + tp[2] + tp[3]) * 0.25;
    Some((centroid, vol, grad_u))
}

pub(super) fn tet_diffusivity(
    project: &Project,
    case: &CaseSolution,
    parsed_materials: &[Result<(String, expr::Expr), String>],
    params: &HashMap<String, f64>,
    ti: usize,
    centroid: DVec3,
) -> Result<f64, String> {
    let mesh = case.mesh.as_ref();
    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
    let mat_idx = case
        .features
        .get(dom)
        .map(|f| f.material)
        .or_else(|| mesh.domains.get(dom).map(|d| d.material))
        .unwrap_or(0);
    let mut k = eval_material_diffusivity_at(parsed_materials, case.physics, mat_idx, params, centroid)?;
    if case.physics.uses_heat() {
        if let Some(mat) = project.materials.get(mat_idx) {
            if !mat.k_temp_coeff.trim().is_empty() {
                if let Ok(ak) = expr::eval(&mat.k_temp_coeff, params) {
                    if ak.abs() > 0.0 && case.result.values.len() == mesh.nodes.len() {
                        let t_ref = expr::eval(&mat.ref_temp, params).unwrap_or(293.15);
                        let t = mesh.tets[ti];
                        let te = 0.25 * (case.result.values[t[0] as usize]
                            + case.result.values[t[1] as usize]
                            + case.result.values[t[2] as usize]
                            + case.result.values[t[3] as usize]);
                        k = crate::model::MaterialDef::eval_k(k, ak, te, t_ref);
                    }
                }
            }
        }
    }
    Ok(k)
}

pub(super) fn derived_quantity_meta(physics: PhysicsKind, needs_flux: bool) -> (&'static str, &'static str) {
    if needs_flux {
        match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => ("热通量模 |q|", "W/m²"),
            PhysicsKind::Electrostatics => ("电位移模 |D|", "C/m²"),
            PhysicsKind::ElectricCurrents => ("电流密度模 |J|", "A/m²"),
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => ("位移模长 |u|", "m"),
            PhysicsKind::LaminarFlow => ("粘性剪应力 |μ∇|u||", "Pa"),
        }
    } else {
        match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => ("温度梯度模 |∇T|", "K/m"),
            PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents => ("电场强度模 |E|", "V/m"),
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => ("位移梯度模 |∇|u||", "-"),
            PhysicsKind::LaminarFlow => ("速度梯度模 |∇|u||", "1/s"),
        }
    }
}

pub(super) fn check_external_multi_domain_flux(case: &CaseSolution, msg: &str) -> Result<(), String> {
    let mesh = case.mesh.as_ref();
    if case.stats.external && case.features.len() > 1 && mesh.domains.len() != case.features.len() {
        return Err(msg.to_owned());
    }
    Ok(())
}

pub(super) fn compute_gradient_or_flux_nodal(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    needs_flux: bool,
) -> Result<(Vec<f64>, String, String), String> {
    if needs_flux {
        check_external_multi_domain_flux(
            case,
            "外部求解器返回的替换网格未保留多域材料映射，无法计算多域通量模",
        )?;
    }
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    let parsed_materials = if needs_flux {
        parse_material_diffusivities(project, case.physics)
    } else {
        Vec::new()
    };
    let n = mesh.nodes.len();
    let mut accum = vec![0.0f64; n];
    let mut weight = vec![0.0f64; n];
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let Some((centroid, vol, grad_u)) = tet_grad_vol_centroid(mesh, values, tet) else {
            continue;
        };
        let mag = if needs_flux {
            let coeff = tet_diffusivity(project, case, &parsed_materials, params, ti, centroid)?;
            (coeff * grad_u).length()
        } else {
            grad_u.length()
        };
        if !mag.is_finite() {
            return Err(format!("梯度或通量模在单元 #{ti} 上产生非有限值"));
        }
        for ni in tet {
            let idx = ni as usize;
            accum[idx] += mag * vol;
            weight[idx] += vol;
        }
    }
    let nodal: Vec<f64> = accum
        .into_iter()
        .zip(weight)
        .map(|(a, w)| if w > 0.0 { a / w } else { 0.0 })
        .collect();
    let (label, unit) = derived_quantity_meta(case.physics, needs_flux);
    Ok((nodal, label.to_owned(), unit.to_owned()))
}

/// Compute nodal scalar values, display label, and unit for the requested [`PlotQuantity`].
pub fn compute_plot_nodal_values(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    qty: PlotQuantity,
) -> Result<(Vec<f64>, String, String), String> {
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    if values.len() != mesh.nodes.len() {
        return Err("结果数组长度与网格节点数不匹配".to_owned());
    }
    match qty {
        PlotQuantity::Primary => Ok((
            values.clone(),
            format!("{} {}", case.result.field_name, case.result.field),
            case.result.unit.clone(),
        )),
        PlotQuantity::Temperature => {
            if let Some(temp) = &case.result.temperature {
                if temp.len() == mesh.nodes.len() {
                    return Ok((temp.as_ref().clone(), "温度 T".to_owned(), "K".to_owned()));
                }
            }
            Err("当前工况无温度场（仅热应力/电热力耦合求解包含）".to_owned())
        }
        PlotQuantity::ElectricPotential => {
            if let Some(sec) = &case.result.secondary_values {
                if sec.len() == mesh.nodes.len() {
                    return Ok((sec.as_ref().clone(), "电势 V".to_owned(), "V".to_owned()));
                }
            }
            Err("当前工况无电势副场（仅焦耳热耦合求解包含）".to_owned())
        }
        PlotQuantity::GradientMagnitude => compute_gradient_or_flux_nodal(case, project, params, false),
        PlotQuantity::FluxMagnitude => compute_gradient_or_flux_nodal(case, project, params, true),
        PlotQuantity::VonMisesStress => {
            if let Some(vm) = &case.result.von_mises {
                if vm.len() == mesh.nodes.len() {
                    return Ok((vm.as_ref().clone(), "von Mises 应力 σ_vM".to_owned(), "Pa".to_owned()));
                }
            }
            Err("当前工况无 von Mises 应力场（仅固体力学求解包含）".to_owned())
        }
        PlotQuantity::PlasticStrain => {
            if let Some(ep) = &case.result.plastic_strain {
                if ep.len() == mesh.nodes.len() {
                    return Ok((ep.as_ref().clone(), "等效塑性应变 ε_p".to_owned(), "1".to_owned()));
                }
            }
            Err("当前工况无等效塑性应变场（需在材料中设置屈服应力 σ_y > 0 并使用内置求解器）".to_owned())
        }
        PlotQuantity::TopologyDensity => {
            if let Some(rho) = &case.result.topology_density {
                if rho.len() == mesh.nodes.len() {
                    return Ok((rho.as_ref().clone(), "拓扑密度 ρ".to_owned(), "1".to_owned()));
                }
            }
            Err("当前工况无拓扑密度场（仅「拓扑优化」研究包含）".to_owned())
        }
        PlotQuantity::DisplacementX | PlotQuantity::DisplacementY | PlotQuantity::DisplacementZ => {
            let (axis, lbl) = match qty {
                PlotQuantity::DisplacementX => (0usize, "位移 u_x"),
                PlotQuantity::DisplacementY => (1usize, "位移 u_y"),
                _ => (2usize, "位移 u_z"),
            };
            if let Some(disp) = &case.result.displacement {
                if disp.len() == mesh.nodes.len() {
                    let vals = disp.iter().map(|u| u[axis]).collect();
                    return Ok((vals, lbl.to_owned(), "m".to_owned()));
                }
            }
            Err("当前工况无 3D 位移矢量场（仅固体力学求解包含）".to_owned())
        }
        PlotQuantity::VelocityMag => {
            if let Some(vel) = &case.result.velocity {
                if vel.len() == mesh.nodes.len() {
                    let vals = vel
                        .iter()
                        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                        .collect();
                    return Ok((vals, "流速模 |u|".to_owned(), "m/s".to_owned()));
                }
            }
            Err("当前工况无速度场（仅层流或共轭传热求解包含）".to_owned())
        }
        PlotQuantity::Pressure => {
            if let Some(pres) = &case.result.pressure {
                if pres.len() == mesh.nodes.len() {
                    return Ok((pres.as_ref().clone(), "压力 p".to_owned(), "Pa".to_owned()));
                }
            }
            Err("当前工况无压力场（仅层流或共轭传热求解包含）".to_owned())
        }
        PlotQuantity::CustomExpression => {
            let expr_src = project.results.custom_expr.trim();
            let vals = evaluate_nodal_expression(case, project, params, expr_src)?;
            let unit = project.results.custom_expr_unit.trim().to_owned();
            Ok((vals, expr_src.to_owned(), unit))
        }
    }
}

fn is_case_axisymmetric(project: &Project, physics: PhysicsKind) -> bool {
    if physics.is_structural() {
        project.physics.solid.formulation == crate::model::SolidFormulation::Axisymmetric2D
    } else if matches!(physics, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating) {
        project.physics.heat.axisymmetric
    } else {
        false
    }
}

fn install_project_user_functions(project: &Project) {
    let defs: Vec<(String, Vec<String>, String)> = project
        .functions
        .iter()
        .map(|f| (f.name.clone(), f.args.clone(), f.expression.clone()))
        .collect();
    expr::set_user_functions(&defs);
}

struct PostFieldRefs<'a> {
    case: &'a CaseSolution,
    project: &'a Project,
    params: &'a HashMap<String, f64>,
    physics: PhysicsKind,
    axisymmetric: bool,
    primary: &'a [f64],
    temperature: Option<&'a [f64]>,
    potential: Option<&'a [f64]>,
    pressure: Option<&'a [f64]>,
    displacement: Option<&'a [[f64; 3]]>,
    velocity: Option<&'a [[f64; 3]]>,
    von_mises: Option<&'a [f64]>,
    plastic_strain: Option<&'a [f64]>,
    topology_density: Option<&'a [f64]>,
    grad_mag: Option<Result<Vec<f64>, String>>,
    flux_mag: Option<Result<Vec<f64>, String>>,
    last_err: Option<String>,
    study_time: Option<f64>,
    study_freq: Option<f64>,
}

struct FieldSample {
    pos: [f64; 3],
    axisymmetric: bool,
    physics: PhysicsKind,
    phi: f64,
    temp: Option<f64>,
    pot: Option<f64>,
    pres: Option<f64>,
    disp: Option<[f64; 3]>,
    vel: Option<[f64; 3]>,
    vm: Option<f64>,
    ep: Option<f64>,
    rho: Option<f64>,
    study_time: Option<f64>,
    study_freq: Option<f64>,
}

fn vec3_mag(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn lookup_vector_var(sample: &FieldSample, name: &str) -> Option<f64> {
    match name {
        "ux" => sample.disp.map(|d| d[0]),
        "uy" => sample.disp.map(|d| d[1]),
        "uz" => sample.disp.map(|d| d[2]),
        "vx" => sample.vel.map(|v| v[0]),
        "vy" => sample.vel.map(|v| v[1]),
        "vz" => sample.vel.map(|v| v[2]),
        "u" => {
            if let Some(v) = sample.vel {
                Some(vec3_mag(v))
            } else if let Some(d) = sample.disp {
                Some(vec3_mag(d))
            } else if sample.physics == PhysicsKind::LaminarFlow || sample.physics.is_structural() {
                Some(sample.phi)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn lookup_sample_var(
    sample: &FieldSample,
    name: &str,
    params: &HashMap<String, f64>,
) -> Option<f64> {
    match name {
        "x" => Some(sample.pos[0]),
        "y" => Some(sample.pos[1]),
        "z" => Some(sample.pos[2]),
        "r" => Some(if sample.axisymmetric {
            sample.pos[0]
        } else {
            sample.pos[0].hypot(sample.pos[1])
        }),
        "phi" => Some(sample.phi),
        "T" => sample.temp,
        "V" => sample.pot,
        "p" => sample.pres,
        "vm" => sample.vm,
        "ep" => sample.ep,
        "rho" => sample.rho,
        "t" => sample.study_time.or_else(|| params.get("t").copied()),
        "freq" => sample.study_freq.or_else(|| params.get("freq").copied()),
        "ux" | "uy" | "uz" | "vx" | "vy" | "vz" | "u" => lookup_vector_var(sample, name),
        _ => params.get(name).copied().or_else(|| expr::builtin_constant(name)),
    }
}

fn case_study_time_freq(case: &CaseSolution) -> (Option<f64>, Option<f64>) {
    let freq = case
        .result
        .frequency_hz
        .or(case.result.eigenfrequency_hz)
        .or_else(|| {
            (case.case_label.starts_with("f =") || case.case_label.contains("Hz"))
                .then_some(case.param_value)
                .flatten()
        });
    let is_transient_label = (case.case_label.contains("t =")
        && (case.case_label.ends_with(" s") || case.case_label.contains(" s ")))
        || case.case_label.contains("瞬态");
    let time = if is_transient_label {
        Some(case.param_value.unwrap_or(0.0))
    } else {
        None
    };
    (time, freq)
}

impl<'a> PostFieldRefs<'a> {
    fn build(
        case: &'a CaseSolution,
        project: &'a Project,
        params: &'a HashMap<String, f64>,
    ) -> Result<Self, String> {
        let n = case.mesh.nodes.len();
        if case.result.values.len() != n {
            return Err("结果数组长度与网格节点数不匹配".to_owned());
        }
        let physics = case.physics;
        let axisymmetric = is_case_axisymmetric(project, physics);
        let temperature: Option<&[f64]> = case
            .result
            .temperature
            .as_deref()
            .map(Vec::as_slice)
            .filter(|v| v.len() == n)
            .or_else(|| {
                matches!(
                    physics,
                    PhysicsKind::HeatTransfer
                        | PhysicsKind::JouleHeating
                        | PhysicsKind::ConjugateHeatTransfer
                )
                .then_some(case.result.values.as_slice())
            });
        let potential: Option<&[f64]> = case
            .result
            .secondary_values
            .as_deref()
            .map(Vec::as_slice)
            .filter(|v| v.len() == n)
            .or_else(|| {
                matches!(
                    physics,
                    PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents
                )
                .then_some(case.result.values.as_slice())
            });
        let pressure = case.result.pressure.as_deref().map(Vec::as_slice).filter(|v| v.len() == n);
        let displacement = case.result.displacement.as_deref().map(Vec::as_slice).filter(|v| v.len() == n);
        let velocity = case.result.velocity.as_deref().map(Vec::as_slice).filter(|v| v.len() == n);
        let von_mises = case.result.von_mises.as_deref().map(Vec::as_slice).filter(|v| v.len() == n);
        let plastic_strain = case.result.plastic_strain.as_deref().map(Vec::as_slice).filter(|v| v.len() == n);
        let topology_density = case.result.topology_density.as_deref().map(Vec::as_slice).filter(|v| v.len() == n);
        let (study_time, study_freq) = case_study_time_freq(case);
        Ok(Self {
            case,
            project,
            params,
            physics,
            axisymmetric,
            primary: &case.result.values,
            temperature,
            potential,
            pressure,
            displacement,
            velocity,
            von_mises,
            plastic_strain,
            topology_density,
            grad_mag: None,
            flux_mag: None,
            last_err: None,
            study_time,
            study_freq,
        })
    }

    fn ensure_derived(&mut self, needs_flux: bool) -> Option<&[f64]> {
        let slot = if needs_flux { &mut self.flux_mag } else { &mut self.grad_mag };
        if slot.is_none() {
            let computed = compute_gradient_or_flux_nodal(
                self.case,
                self.project,
                self.params,
                needs_flux,
            )
            .map(|(v, ..)| v);
            *slot = Some(computed);
        }
        match slot.as_ref() {
            Some(Ok(v)) => Some(v.as_slice()),
            Some(Err(e)) => {
                if self.last_err.is_none() {
                    self.last_err = Some(e.clone());
                }
                None
            }
            None => None,
        }
    }

    fn sample_node(&self, pos: [f64; 3], idx: usize) -> FieldSample {
        FieldSample {
            pos,
            axisymmetric: self.axisymmetric,
            physics: self.physics,
            phi: self.primary[idx],
            temp: self.temperature.map(|v| v[idx]),
            pot: self.potential.map(|v| v[idx]),
            pres: self.pressure.map(|v| v[idx]),
            disp: self.displacement.map(|d| d[idx]),
            vel: self.velocity.map(|v| v[idx]),
            vm: self.von_mises.map(|v| v[idx]),
            ep: self.plastic_strain.map(|v| v[idx]),
            rho: self.topology_density.map(|v| v[idx]),
            study_time: self.study_time,
            study_freq: self.study_freq,
        }
    }

    fn lookup_at_node(&mut self, name: &str, sample: &FieldSample, idx: usize) -> Option<f64> {
        match name {
            "grad_mag" => self.ensure_derived(false).map(|v| v[idx]),
            "flux_mag" => self.ensure_derived(true).map(|v| v[idx]),
            _ => lookup_sample_var(sample, name, self.params),
        }
    }
}

fn parse_custom_expr(project: &Project, expr_str: &str) -> Result<expr::Expr, String> {
    let trimmed = expr_str.trim();
    if trimmed.is_empty() {
        return Err("自定义表达式不能为空".to_owned());
    }
    if trimmed.chars().count() > expr::MAX_EXPR_CHARS {
        return Err(format!(
            "自定义表达式长度超过 {} 字符上限",
            expr::MAX_EXPR_CHARS
        ));
    }
    install_project_user_functions(project);
    expr::parse(trimmed).map_err(|e| format!("自定义表达式语法错误: {e}"))
}

/// Evaluate a custom post-processing expression across all (or masked) mesh nodes.
/// Fails closed on empty expression, syntax errors, unavailable field variables,
/// division by zero, or non-finite values.
pub fn evaluate_nodal_expression_subset(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    expr_str: &str,
    node_mask: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    let ast = parse_custom_expr(project, expr_str)?;
    let mut refs = PostFieldRefs::build(case, project, params)?;
    let nodes = &case.mesh.nodes;
    let mut out = vec![0.0f64; nodes.len()];
    for (i, &pos) in nodes.iter().enumerate() {
        if node_mask.is_some_and(|m| !m.get(i).copied().unwrap_or(false)) {
            continue;
        }
        let sample = refs.sample_node(pos, i);
        refs.last_err = None;
        let eval_res = expr::eval_ast(&ast, &mut |name| refs.lookup_at_node(name, &sample, i));
        if let Some(err) = refs.last_err.take() {
            return Err(err);
        }
        let v = eval_res.map_err(|e| format!("表达式求值失败（节点 #{i}）: {e}"))?;
        if !v.is_finite() {
            return Err(format!("表达式在节点 #{i} 产生非有限值"));
        }
        out[i] = v;
    }
    Ok(out)
}

/// Evaluate a custom post-processing expression across all mesh nodes.
pub fn evaluate_nodal_expression(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    expr_str: &str,
) -> Result<Vec<f64>, String> {
    evaluate_nodal_expression_subset(case, project, params, expr_str, None)
}

fn interp_vec3_at(mesh: &MeshData, opt: Option<&[[f64; 3]]>, point: DVec3) -> Option<[f64; 3]> {
    mesh.interpolate_vec3(opt?, point).map(|v| v.to_array())
}

/// Reusable point evaluator for custom post-processing expressions: parses once,
/// interpolates referenced nodal fields at each query point, and evaluates lazily.
pub struct PointExpressionEvaluator<'a> {
    ast: expr::Expr,
    used: HashSet<String>,
    refs: PostFieldRefs<'a>,
}

impl<'a> PointExpressionEvaluator<'a> {
    pub fn new(
        case: &'a CaseSolution,
        project: &'a Project,
        params: &'a HashMap<String, f64>,
        expr_str: &str,
    ) -> Result<Self, String> {
        let ast = parse_custom_expr(project, expr_str)?;
        let mut used = HashSet::new();
        expr::collect_vars(&ast, &mut used);
        let refs = PostFieldRefs::build(case, project, params)?;
        Ok(Self { ast, used, refs })
    }

    fn weighted_scalar(vals: &[f64], nodes: &[u32], weights: &[f64]) -> Option<f64> {
        let mut sum = 0.0;
        for (&ni, &w) in nodes.iter().zip(weights.iter()) {
            sum += w * (*vals.get(ni as usize)?);
        }
        Some(sum)
    }

    fn weighted_vec3(vals: &[[f64; 3]], nodes: &[u32], weights: &[f64]) -> Option<[f64; 3]> {
        let mut out = [0.0f64; 3];
        for (&ni, &w) in nodes.iter().zip(weights.iter()) {
            let v = *vals.get(ni as usize)?;
            out[0] += w * v[0];
            out[1] += w * v[1];
            out[2] += w * v[2];
        }
        Some(out)
    }

    /// Evaluate directly from explicit mesh node indices and weights (e.g. a tet's
    /// barycentric weights or a boundary face's 3 nodes). Guarantees side isolation on
    /// `FormAssembly` touching interfaces and avoids redundant spatial lookups.
    pub fn eval_at_weighted(
        &mut self,
        point: DVec3,
        nodes: &[u32],
        weights: &[f64],
    ) -> Result<f64, String> {
        let Some(phi) = Self::weighted_scalar(self.refs.primary, nodes, weights) else {
            return Err("结果数组长度与网格节点数不匹配".to_owned());
        };
        let interp_if = |key: &str, opt: Option<&[f64]>| -> Option<f64> {
            self.used
                .contains(key)
                .then(|| opt.and_then(|s| Self::weighted_scalar(s, nodes, weights)))
                .flatten()
        };
        let need_disp = self.used.contains("ux")
            || self.used.contains("uy")
            || self.used.contains("uz")
            || self.used.contains("u");
        let need_vel = self.used.contains("vx")
            || self.used.contains("vy")
            || self.used.contains("vz")
            || self.used.contains("u");
        let sample = FieldSample {
            pos: [point.x, point.y, point.z],
            axisymmetric: self.refs.axisymmetric,
            physics: self.refs.physics,
            phi,
            temp: interp_if("T", self.refs.temperature),
            pot: interp_if("V", self.refs.potential),
            pres: interp_if("p", self.refs.pressure),
            disp: if need_disp {
                self.refs
                    .displacement
                    .and_then(|d| Self::weighted_vec3(d, nodes, weights))
            } else {
                None
            },
            vel: if need_vel {
                self.refs
                    .velocity
                    .and_then(|v| Self::weighted_vec3(v, nodes, weights))
            } else {
                None
            },
            vm: interp_if("vm", self.refs.von_mises),
            ep: interp_if("ep", self.refs.plastic_strain),
            rho: interp_if("rho", self.refs.topology_density),
            study_time: self.refs.study_time,
            study_freq: self.refs.study_freq,
        };
        self.refs.last_err = None;
        let eval_res = expr::eval_ast(&self.ast, &mut |name| match name {
            "grad_mag" => self
                .refs
                .ensure_derived(false)
                .and_then(|s| Self::weighted_scalar(s, nodes, weights)),
            "flux_mag" => self
                .refs
                .ensure_derived(true)
                .and_then(|s| Self::weighted_scalar(s, nodes, weights)),
            _ => lookup_sample_var(&sample, name, self.refs.params),
        });
        if let Some(err) = self.refs.last_err.take() {
            return Err(err);
        }
        let val = eval_res.map_err(|e| format!("表达式求值失败: {e}"))?;
        if !val.is_finite() {
            return Err("表达式产生非有限值".to_owned());
        }
        Ok(val)
    }

    pub fn eval_at(&mut self, point: DVec3) -> Result<Option<f64>, String> {
        let mesh = self.refs.case.mesh.as_ref();
        let Some((ti, b)) = mesh.locate(point) else {
            return Ok(None);
        };
        let tet = mesh.tets[ti];
        self.eval_at_weighted(point, &tet, &b).map(Some)
    }

    pub fn eval_at_with_fallback(
        &mut self,
        point: DVec3,
        max_dist: f64,
    ) -> Result<Option<f64>, String> {
        let mesh = self.refs.case.mesh.as_ref();
        let Some((ti, b, proj)) = mesh.locate_nearest_within(point, max_dist) else {
            return Ok(None);
        };
        let tet = mesh.tets[ti];
        self.eval_at_weighted(proj, &tet, &b).map(Some)
    }

    /// Evaluate on a single representative mesh point to fail-closed on unknown or
    /// unavailable field variables even when a scoped derived value has 0 candidates.
    pub fn validate_on_representative_point(&mut self) -> Result<(), String> {
        let mesh = self.refs.case.mesh.as_ref();
        if let Some(&tet) = mesh.tets.first() {
            let c = (mesh.node_vec(tet[0])
                + mesh.node_vec(tet[1])
                + mesh.node_vec(tet[2])
                + mesh.node_vec(tet[3]))
                * 0.25;
            let _ = self.eval_at_weighted(c, &tet, &[0.25; 4])?;
        } else if let Some(&p0) = mesh.nodes.first() {
            let _ = self.eval_at_weighted(DVec3::from_array(p0), &[0], &[1.0])?;
        }
        Ok(())
    }
}

/// Evaluate a custom post-processing expression at a specific 3D world point by
/// interpolating referenced nodal fields at `point`. Returns `Ok(None)` when `point`
/// lies outside the mesh domain, and `Err(...)` on syntax/domain/variable errors.
pub fn evaluate_point_expression(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    expr_str: &str,
    point: DVec3,
) -> Result<Option<f64>, String> {
    let mut evaluator = PointExpressionEvaluator::new(case, project, params, expr_str)?;
    evaluator.eval_at(point)
}

/// Build error-annotated probe evaluations when field evaluation fails.
pub fn make_error_probes(probes: &[ProbeDef], err: &str) -> Vec<ProbeEval> {
    probes
        .iter()
        .enumerate()
        .map(|(i, pr)| ProbeEval {
            name: if pr.name.trim().is_empty() {
                format!("探针 {}", i + 1)
            } else {
                pr.name.trim().to_owned()
            },
            point: None,
            value: None,
            message: Some(err.to_owned()),
        })
        .collect()
}

/// Evaluate point probes using a custom expression (interpolating underlying fields first
/// before evaluating the expression, matching `DerivedValueKind::PointProbe` for nonlinear formulas).
pub fn evaluate_probes_expression(
    probes: &[ProbeDef],
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    expr_str: &str,
) -> Result<Vec<ProbeEval>, String> {
    let mut evaluator = PointExpressionEvaluator::new(case, project, params, expr_str)?;
    let mut out = Vec::with_capacity(probes.len());
    for (i, probe) in probes.iter().enumerate() {
        let name = if probe.name.trim().is_empty() {
            format!("探针 {}", i + 1)
        } else {
            probe.name.trim().to_owned()
        };
        let coords = [&probe.x, &probe.y, &probe.z];
        let mut xyz = [0.0f64; 3];
        let mut err: Option<String> = None;
        for k in 0..3 {
            match expr::eval(coords[k], params) {
                Ok(v) => xyz[k] = v,
                Err(e) => {
                    err = Some(format!("坐标 {}: {e}", ["x", "y", "z"][k]));
                    break;
                }
            }
        }
        if let Some(e) = err {
            out.push(ProbeEval { name, point: None, value: None, message: Some(e) });
            continue;
        }
        let point = DVec3::new(xyz[0], xyz[1], xyz[2]);
        match evaluator.eval_at(point) {
            Ok(Some(v)) => out.push(ProbeEval { name, point: Some(point), value: Some(v), message: None }),
            Ok(None) => out.push(ProbeEval {
                name,
                point: Some(point),
                value: None,
                message: Some("该点位于几何域之外".to_owned()),
            }),
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

/// Evaluate a 1D cut line using a custom expression by interpolating underlying nodal fields
/// at each sample point and evaluating the expression there.
pub fn compute_cut_line_expression(
    def: &CutLineDef,
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    expr_str: &str,
) -> Result<CutLineResult, String> {
    let mut evaluator = PointExpressionEvaluator::new(case, project, params, expr_str)?;
    let mut out = CutLineResult::default();
    let mut s = DVec3::ZERO;
    let mut e = DVec3::ZERO;
    for k in 0..3 {
        match expr::eval(&def.start[k], params) {
            Ok(v) => {
                if k == 0 { s.x = v } else if k == 1 { s.y = v } else { s.z = v }
            }
            Err(err) => {
                out.message = Some(format!("起点 {}: {err}", ["x", "y", "z"][k]));
                return Ok(out);
            }
        }
        match expr::eval(&def.end[k], params) {
            Ok(v) => {
                if k == 0 { e.x = v } else if k == 1 { e.y = v } else { e.z = v }
            }
            Err(err) => {
                out.message = Some(format!("终点 {}: {err}", ["x", "y", "z"][k]));
                return Ok(out);
            }
        }
    }
    out.start = Some(s);
    out.end = Some(e);
    out.length = (e - s).length();
    let samples = def.samples.clamp(2, 1000) as usize;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for i in 0..samples {
        let t = i as f64 / (samples - 1) as f64;
        let p = s + (e - s) * t;
        if let Some(v) = evaluator.eval_at(p)? {
            out.points.push([t * out.length, v]);
            min = min.min(v);
            max = max.max(v);
        }
    }
    if out.points.is_empty() {
        out.message = Some("剖线与几何域无交集，请调整起止点坐标".to_owned());
    } else {
        out.min = Some(min);
        out.max = Some(max);
    }
    Ok(out)
}

pub(super) fn append_arrow_segments(
    segs: &mut Vec<([f32; 3], [f32; 3])>,
    centroid: DVec3,
    flux: DVec3,
    max_mag: f64,
    base_len: f32,
) {
    let mag = flux.length();
    let dir = (flux / mag).as_vec3();
    let len = base_len * ((mag / max_mag) as f32).clamp(0.18, 1.0);
    let start = centroid.as_vec3() - dir * (0.4 * len);
    let tip = start + dir * len;
    let helper = if dir.x.abs() < 0.8 { glam::Vec3::X } else { glam::Vec3::Y };
    let side = dir.cross(helper).normalize_or_zero();
    let head_base = tip - dir * (0.30 * len);
    let head_offset = side * (0.14 * len);
    segs.push((start.to_array(), tip.to_array()));
    segs.push((tip.to_array(), (head_base + head_offset).to_array()));
    segs.push((tip.to_array(), (head_base - head_offset).to_array()));
}

/// Build 3D flux vector arrow line segments (`-c ∇u`) sampled uniformly across tetrahedra.
pub fn build_vector_arrows(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    scale: f32,
    max_arrows: usize,
) -> Result<Vec<([f32; 3], [f32; 3])>, String> {
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    if values.len() != mesh.nodes.len() || mesh.tets.is_empty() {
        return Ok(Vec::new());
    }
    if case.physics.is_structural() {
        if let Some(disp) = &case.result.displacement {
            return Ok(build_displacement_arrows(mesh, disp, scale, max_arrows));
        }
    }
    if case.physics.uses_fluid() {
        if let Some(vel) = &case.result.velocity {
            return Ok(build_displacement_arrows(mesh, vel, scale, max_arrows));
        }
    }
    check_external_multi_domain_flux(
        case,
        "外部求解器返回的替换网格未保留多域材料映射，无法生成多域通量矢量箭头",
    )?;
    let parsed_materials = parse_material_diffusivities(project, case.physics);
    let max_count = max_arrows.clamp(16, 4000);
    let stride = mesh.tets.len().div_ceil(max_count).max(1);

    let mut samples: Vec<(DVec3, DVec3)> = Vec::with_capacity(max_count.min(mesh.tets.len()));
    let mut max_mag = 0.0f64;
    for (ti, &tet) in mesh.tets.iter().enumerate().step_by(stride) {
        if samples.len() >= max_count {
            break;
        }
        let Some((centroid, _vol, grad_u)) = tet_grad_vol_centroid(mesh, values, tet) else {
            continue;
        };
        let coeff = tet_diffusivity(project, case, &parsed_materials, params, ti, centroid)?;
        let flux = -coeff * grad_u;
        let mag = flux.length();
        if !mag.is_finite() || mag <= 1e-30 {
            continue;
        }
        max_mag = max_mag.max(mag);
        samples.push((centroid, flux));
    }

    let diag = mesh.bbox.extents().length() as f32;
    if max_mag <= 1e-30 || samples.is_empty() || !diag.is_finite() || diag <= 0.0 {
        return Ok(Vec::new());
    }
    let base_len = diag * 0.055 * scale.clamp(0.1, 5.0);
    let mut segs = Vec::with_capacity(samples.len() * 3);
    for (centroid, flux) in samples {
        append_arrow_segments(&mut segs, centroid, flux, max_mag, base_len);
    }
    Ok(segs)
}


pub(super) fn build_displacement_arrows(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    scale: f32,
    max_arrows: usize,
) -> Vec<([f32; 3], [f32; 3])> {
    if disp.len() != mesh.nodes.len() {
        return Vec::new();
    }
    let max_count = max_arrows.clamp(16, 4000);
    let stride = mesh.nodes.len().div_ceil(max_count).max(1);
    let mut samples: Vec<(DVec3, DVec3)> = Vec::with_capacity(max_count.min(mesh.nodes.len()));
    let mut max_mag = 0.0f64;
    for (i, &u) in disp.iter().enumerate().step_by(stride) {
        if samples.len() >= max_count {
            break;
        }
        let v = DVec3::new(u[0], u[1], u[2]);
        let mag = v.length();
        if !mag.is_finite() || mag <= 1e-30 {
            continue;
        }
        max_mag = max_mag.max(mag);
        samples.push((mesh.node_vec(i as u32), v));
    }
    let diag = mesh.bbox.extents().length() as f32;
    if max_mag <= 1e-30 || samples.is_empty() || !diag.is_finite() || diag <= 0.0 {
        return Vec::new();
    }
    let base_len = diag * 0.055 * scale.clamp(0.1, 5.0);
    let mut segs = Vec::with_capacity(samples.len() * 3);
    for (pt, v) in samples {
        append_arrow_segments(&mut segs, pt, v, max_mag, base_len);
    }
    segs
}

// ---------------------------------------------------------------------------
// 3D Deformed Shape / Contour Plot
// ---------------------------------------------------------------------------

/// Compute automatic deformation magnification so max displacement is ~12% of bbox diagonal.
pub fn compute_auto_deform_scale(mesh: &MeshData, disp: &[[f64; 3]]) -> f32 {
    let diag = mesh.bbox.extents().length();
    if !diag.is_finite() || diag <= 1e-12 {
        return 1.0;
    }
    let max_u = disp
        .iter()
        .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
        .filter(|v| v.is_finite())
        .fold(0.0f64, f64::max);
    if max_u <= 1e-18 {
        1.0
    } else {
        ((0.12 * diag) / max_u) as f32
    }
}

/// Effective deformation scale (uses auto-scale when `requested <= 0.0`).
pub fn resolve_deform_scale(mesh: &MeshData, disp: &[[f64; 3]], requested: f32) -> f32 {
    if requested > 0.0 && requested.is_finite() {
        requested
    } else {
        compute_auto_deform_scale(mesh, disp)
    }
}

pub(super) fn displaced_node_pos(mesh: &MeshData, disp: &[[f64; 3]], ni: u32, scale: f64) -> DVec3 {
    let p = mesh.node_vec(ni);
    let u = disp[ni as usize];
    DVec3::new(p.x + scale * u[0], p.y + scale * u[1], p.z + scale * u[2])
}

/// Build deformed 3D boundary surface triangles (`p' = p + scale * u`) colored by `scalars`.
pub fn build_deformed_surface_tris(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    scalars: &[f64],
    disp: &[[f64; 3]],
    scale: f32,
) -> Vec<SurfaceTri> {
    if disp.len() != mesh.nodes.len() || scalars.len() != mesh.nodes.len() {
        return mesh.surface_tris(features, Some(scalars));
    }
    let s = scale as f64;
    let mut out = Vec::with_capacity(mesh.boundary_faces.len());
    for face in &mesh.boundary_faces {
        let [ia, ib, ic] = face.tri;
        let pa = displaced_node_pos(mesh, disp, ia, s);
        let pb = displaced_node_pos(mesh, disp, ib, s);
        let pc = displaced_node_pos(mesh, disp, ic, s);
        let cross = (pb - pa).cross(pc - pa);
        let nrm = if cross.length_squared() > 1e-30 {
            cross.normalize()
        } else {
            DVec3::Z
        };
        let nf = [nrm.x as f32, nrm.y as f32, nrm.z as f32];
        let color = features
            .get(face.domain as usize)
            .map(|f| f.color)
            .unwrap_or([0.55, 0.65, 0.78]);
        out.push(SurfaceTri {
            p: [
                [pa.x as f32, pa.y as f32, pa.z as f32],
                [pb.x as f32, pb.y as f32, pb.z as f32],
                [pc.x as f32, pc.y as f32, pc.z as f32],
            ],
            n: [nf; 3],
            boundary_id: face.boundary_id,
            domain: face.domain,
            color,
            scalar: [
                scalars[ia as usize] as f32,
                scalars[ib as usize] as f32,
                scalars[ic as usize] as f32,
            ],
        });
    }
    out
}

/// Build deformed wireframe edge segments (`p' = p + scale * u`).
pub fn build_deformed_wire_segments(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    scale: f32,
) -> Vec<([f32; 3], [f32; 3])> {
    if disp.len() != mesh.nodes.len() {
        return mesh.wire_segments();
    }
    let s = scale as f64;
    let mut out = Vec::with_capacity(mesh.edges.len());
    for e in &mesh.edges {
        let a = displaced_node_pos(mesh, disp, e[0], s);
        let b = displaced_node_pos(mesh, disp, e[1], s);
        out.push((
            [a.x as f32, a.y as f32, a.z as f32],
            [b.x as f32, b.y as f32, b.z as f32],
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// 3D Isosurface Extraction (Marching Tetrahedra)
// ---------------------------------------------------------------------------

/// Compute `count` evenly spaced interior iso-levels between min and max of `values`.

pub fn deformed_bbox(mesh: &MeshData, disp: &[[f64; 3]], scale: f32) -> crate::geometry::Bounds {
    if disp.len() != mesh.nodes.len() || mesh.nodes.is_empty() {
        return mesh.bbox;
    }
    let s = scale as f64;
    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    for (i, n) in mesh.nodes.iter().enumerate() {
        let p = DVec3::new(n[0] + disp[i][0] * s, n[1] + disp[i][1] * s, n[2] + disp[i][2] * s);
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    crate::geometry::Bounds { min: bmin, max: bmax }
}

pub(super) fn build_tet_mesh_slice_tris_plane(
    mesh: &MeshData,
    values: &[f64],
    plane: super::ResolvedClipPlane,
    disp_scale: Option<(&[[f64; 3]], f64)>,
) -> Vec<SurfaceTri> {
    if values.len() != mesh.nodes.len() || mesh.tets.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut tracker: CoplanarFaceTracker<[u32; 3]> = CoplanarFaceTracker::default();
    let node_pos = |ni: u32| -> DVec3 {
        if let Some((disp, s)) = disp_scale {
            displaced_node_pos(mesh, disp, ni, s)
        } else {
            DVec3::from_array(mesh.nodes[ni as usize])
        }
    };
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let pts = [node_pos(tet[0]), node_pos(tet[1]), node_pos(tet[2]), node_pos(tet[3])];
        let vals = [
            values[tet[0] as usize],
            values[tet[1] as usize],
            values[tet[2] as usize],
            values[tet[3] as usize],
        ];
        if !vals.iter().all(|v| v.is_finite()) {
            continue;
        }
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0);
        slice_tet_by_plane_tracked(
            pts,
            vals,
            plane,
            dom,
            &mut out,
            Some((&mut tracker, |a, b, c| {
                let mut k = [tet[a], tet[b], tet[c]];
                k.sort_unstable();
                k
            })),
        );
    }
    tracker.flush(&mut out);
    out
}

pub fn build_deformed_slice_tris_plane(
    mesh: &MeshData,
    values: &[f64],
    plane: super::ResolvedClipPlane,
    disp: &[[f64; 3]],
    scale: f32,
) -> Vec<SurfaceTri> {
    if values.len() != mesh.nodes.len() || disp.len() != mesh.nodes.len() {
        return super::build_slice_tris_plane(mesh, values, plane);
    }
    build_tet_mesh_slice_tris_plane(mesh, values, plane, Some((disp, scale as f64)))
}

pub fn build_deformed_slice_tris(
    mesh: &MeshData,
    values: &[f64],
    axis: ClipAxis,
    offset: f32,
    disp: &[[f64; 3]],
    scale: f32,
) -> Vec<SurfaceTri> {
    if values.len() != mesh.nodes.len() || disp.len() != mesh.nodes.len() {
        return build_slice_tris(mesh, values, axis, offset);
    }
    let bbox = deformed_bbox(mesh, disp, scale);
    let plane = super::ResolvedClipPlane::from_axis_offset(bbox, axis, offset);
    build_deformed_slice_tris_plane(mesh, values, plane, disp, scale)
}

pub fn compute_auto_iso_levels(values: &[f64], count: usize) -> Vec<f64> {
    let n = count.clamp(1, 24);
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() || (vmax - vmin).abs() < 1e-18 {
        return Vec::new();
    }
    (1..=n)
        .map(|k| vmin + (vmax - vmin) * (k as f64) / ((n + 1) as f64))
        .collect()
}

pub(super) fn lerp_iso_edge(pa: DVec3, pb: DVec3, va: f64, vb: f64, iso: f64) -> DVec3 {
    let denom = vb - va;
    let t = if denom.abs() > 1e-30 {
        ((iso - va) / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    pa + (pb - pa) * t
}

pub(super) fn push_oriented_iso_tri(
    out: &mut Vec<SurfaceTri>,
    a: DVec3,
    b: DVec3,
    c: DVec3,
    ref_dir: DVec3,
    iso: f32,
) {
    let cross = (b - a).cross(c - a);
    if cross.length_squared() <= 1e-30 {
        return;
    }
    let mut n = cross.normalize();
    let (p0, p1, p2) = if n.dot(ref_dir) < 0.0 {
        n = -n;
        (a, c, b)
    } else {
        (a, b, c)
    };
    let nf = [n.x as f32, n.y as f32, n.z as f32];
    out.push(SurfaceTri {
        p: [
            [p0.x as f32, p0.y as f32, p0.z as f32],
            [p1.x as f32, p1.y as f32, p1.z as f32],
            [p2.x as f32, p2.y as f32, p2.z as f32],
        ],
        n: [nf; 3],
        boundary_id: 0,
        domain: 0,
        color: [0.78, 0.80, 0.84],
        scalar: [iso; 3],
    });
}

pub(super) fn march_tet_level(
    pts: [DVec3; 4],
    vals: [f64; 4],
    iso: f64,
    out: &mut Vec<SurfaceTri>,
) {
    let mut above = [0usize; 4];
    let mut below = [0usize; 4];
    let mut na = 0usize;
    let mut nb = 0usize;
    for i in 0..4 {
        if vals[i] >= iso {
            above[na] = i;
            na += 1;
        } else {
            below[nb] = i;
            nb += 1;
        }
    }
    if na == 0 || nb == 0 {
        return;
    }
    let iso_f = iso as f32;
    if na == 1 {
        let a = above[0];
        let p0 = lerp_iso_edge(pts[a], pts[below[0]], vals[a], vals[below[0]], iso);
        let p1 = lerp_iso_edge(pts[a], pts[below[1]], vals[a], vals[below[1]], iso);
        let p2 = lerp_iso_edge(pts[a], pts[below[2]], vals[a], vals[below[2]], iso);
        let ref_dir = pts[a] - (pts[below[0]] + pts[below[1]] + pts[below[2]]) / 3.0;
        push_oriented_iso_tri(out, p0, p1, p2, ref_dir, iso_f);
    } else if nb == 1 {
        let b = below[0];
        let p0 = lerp_iso_edge(pts[b], pts[above[0]], vals[b], vals[above[0]], iso);
        let p1 = lerp_iso_edge(pts[b], pts[above[1]], vals[b], vals[above[1]], iso);
        let p2 = lerp_iso_edge(pts[b], pts[above[2]], vals[b], vals[above[2]], iso);
        let ref_dir = (pts[above[0]] + pts[above[1]] + pts[above[2]]) / 3.0 - pts[b];
        push_oriented_iso_tri(out, p0, p1, p2, ref_dir, iso_f);
    } else {
        let a0 = above[0];
        let a1 = above[1];
        let b0 = below[0];
        let b1 = below[1];
        let q00 = lerp_iso_edge(pts[a0], pts[b0], vals[a0], vals[b0], iso);
        let q01 = lerp_iso_edge(pts[a0], pts[b1], vals[a0], vals[b1], iso);
        let q11 = lerp_iso_edge(pts[a1], pts[b1], vals[a1], vals[b1], iso);
        let q10 = lerp_iso_edge(pts[a1], pts[b0], vals[a1], vals[b0], iso);
        let ref_dir = (pts[a0] + pts[a1]) * 0.5 - (pts[b0] + pts[b1]) * 0.5;
        push_oriented_iso_tri(out, q00, q01, q11, ref_dir, iso_f);
        push_oriented_iso_tri(out, q00, q11, q10, ref_dir, iso_f);
    }
}

/// Extract 3D isosurface triangles across all tetrahedra using Marching Tetrahedra.
pub fn build_isosurface_tris(
    mesh: &MeshData,
    values: &[f64],
    levels: &[f64],
    disp_scale: Option<(&[[f64; 3]], f32)>,
) -> Vec<SurfaceTri> {
    if values.len() != mesh.nodes.len() || levels.is_empty() || mesh.tets.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for tet in &mesh.tets {
        let vals = [
            values[tet[0] as usize],
            values[tet[1] as usize],
            values[tet[2] as usize],
            values[tet[3] as usize],
        ];
        let tmin = vals[0].min(vals[1]).min(vals[2]).min(vals[3]);
        let tmax = vals[0].max(vals[1]).max(vals[2]).max(vals[3]);
        let mut has_any = false;
        for &iso in levels {
            if iso > tmin && iso <= tmax {
                has_any = true;
                break;
            }
        }
        if !has_any {
            continue;
        }
        let pts = match disp_scale {
            Some((disp, sc)) if disp.len() == mesh.nodes.len() => {
                let s = sc as f64;
                [
                    displaced_node_pos(mesh, disp, tet[0], s),
                    displaced_node_pos(mesh, disp, tet[1], s),
                    displaced_node_pos(mesh, disp, tet[2], s),
                    displaced_node_pos(mesh, disp, tet[3], s),
                ]
            }
            _ => [
                mesh.node_vec(tet[0]),
                mesh.node_vec(tet[1]),
                mesh.node_vec(tet[2]),
                mesh.node_vec(tet[3]),
            ],
        };
        for &iso in levels {
            if iso > tmin && iso <= tmax {
                march_tet_level(pts, vals, iso, &mut out);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 3D Streamlines (Bidirectional RK4 Integration in Tet Mesh)
// ---------------------------------------------------------------------------

/// Compute a continuous nodal 3D vector field (flux `-c ∇u` for scalar physics,
/// or displacement `u` for SolidMechanics) suitable for smooth RK4 streamline tracing.
pub fn compute_nodal_vector_field(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
) -> Result<Vec<[f64; 3]>, String> {
    let mesh = case.mesh.as_ref();
    if case.physics.is_structural() {
        if let Some(disp) = &case.result.displacement {
            if disp.len() == mesh.nodes.len() {
                return Ok(disp.as_ref().clone());
            }
        }
        return Err("固体力学工况缺少 3D 位移矢量场".to_owned());
    }
    if case.physics.uses_fluid() {
        if let Some(vel) = &case.result.velocity {
            if vel.len() == mesh.nodes.len() {
                return Ok(vel.as_ref().clone());
            }
        }
        return Err("流体工况缺少 3D 速度矢量场".to_owned());
    }
    let values = &case.result.values;
    if values.len() != mesh.nodes.len() {
        return Err("结果数组长度与网格节点数不匹配".to_owned());
    }
    check_external_multi_domain_flux(
        case,
        "外部求解器返回的替换网格未保留多域材料映射，无法计算多域流线矢量场",
    )?;
    let parsed_materials = parse_material_diffusivities(project, case.physics);
    let n = mesh.nodes.len();
    let mut accum = vec![DVec3::ZERO; n];
    let mut weight = vec![0.0f64; n];
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let Some((centroid, vol, grad_u)) = tet_grad_vol_centroid(mesh, values, tet) else {
            continue;
        };
        let coeff = tet_diffusivity(project, case, &parsed_materials, params, ti, centroid)?;
        let flux = -coeff * grad_u;
        if !flux.is_finite() {
            continue;
        }
        for ni in tet {
            let idx = ni as usize;
            accum[idx] += flux * vol;
            weight[idx] += vol;
        }
    }
    Ok(accum
        .into_iter()
        .zip(weight)
        .map(|(v, w)| if w > 0.0 { (v / w).to_array() } else { [0.0; 3] })
        .collect())
}

pub(super) fn sample_unit_dir(mesh: &MeshData, field: &[[f64; 3]], p: DVec3, min_mag: f64) -> Option<(DVec3, f64)> {
    let v = mesh.interpolate_vec3(field, p)?;
    let mag = v.length();
    if !mag.is_finite() || mag <= min_mag {
        return None;
    }
    Some((v / mag, mag))
}

pub(super) fn rk4_step(
    mesh: &MeshData,
    field: &[[f64; 3]],
    p: DVec3,
    dt: f64,
    min_mag: f64,
) -> Option<(DVec3, f64)> {
    let (k1, m1) = sample_unit_dir(mesh, field, p, min_mag)?;
    let (k2, _) = sample_unit_dir(mesh, field, p + k1 * (0.5 * dt), min_mag)?;
    let (k3, _) = sample_unit_dir(mesh, field, p + k2 * (0.5 * dt), min_mag)?;
    let (k4, _) = sample_unit_dir(mesh, field, p + k3 * dt, min_mag)?;
    let next = p + (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (dt / 6.0);
    let (_, m_next) = sample_unit_dir(mesh, field, next, min_mag)?;
    Some((next, 0.5 * (m1 + m_next)))
}

pub(super) fn trace_streamline_half(
    mesh: &MeshData,
    field: &[[f64; 3]],
    seed: DVec3,
    dt: f64,
    max_steps: usize,
    min_mag: f64,
) -> Vec<(DVec3, f64)> {
    let mut pts = Vec::new();
    let mut cur = seed;
    for _ in 0..max_steps {
        let Some((next, mag)) = rk4_step(mesh, field, cur, dt, min_mag)
            .or_else(|| rk4_step(mesh, field, cur, dt * 0.25, min_mag))
        else {
            break;
        };
        if (next - cur).length_squared() <= 1e-24 {
            break;
        }
        pts.push((next, mag));
        cur = next;
    }
    pts
}

pub(super) fn collect_streamline_seeds(
    mesh: &MeshData,
    field: &[[f64; 3]],
    count: usize,
    min_mag: f64,
) -> Vec<(DVec3, f64)> {
    let target = count.clamp(4, 150);
    let dims = (target as f64).cbrt().ceil() as usize;
    let nx = dims.max(2);
    let ny = dims.max(2);
    let nz = dims.max(2);
    let bmin = mesh.bbox.min;
    let ext = mesh.bbox.extents();
    let mut seeds = Vec::with_capacity(target);
    for ix in 0..nx {
        let fx = (ix as f64 + 0.5) / nx as f64;
        for iy in 0..ny {
            let fy = (iy as f64 + 0.5) / ny as f64;
            for iz in 0..nz {
                if seeds.len() >= target {
                    return seeds;
                }
                let fz = (iz as f64 + 0.5) / nz as f64;
                let p = DVec3::new(bmin.x + ext.x * fx, bmin.y + ext.y * fy, bmin.z + ext.z * fz);
                if let Some((_, mag)) = sample_unit_dir(mesh, field, p, min_mag) {
                    seeds.push((p, mag));
                }
            }
        }
    }
    seeds
}

/// Collect 2D `(r, z)` streamline seeds on the axisymmetric slab mid-plane (`y = mid_y`),
/// distributing `count` evenly across the full radial-axial cross-section without duplicating
/// virtual-Y layers or starving outer radial bands.
fn collect_axisymmetric_streamline_seeds(
    mesh: &MeshData,
    field: &[[f64; 3]],
    count: usize,
    min_mag: f64,
) -> Vec<(DVec3, f64)> {
    let target = count.clamp(4, 150);
    let bmin = mesh.bbox.min;
    let ext = mesh.bbox.extents();
    let aspect = if ext.z > 1e-12 && ext.x > 1e-12 {
        (ext.x / ext.z).clamp(0.25, 4.0)
    } else {
        1.0
    };
    let nr = ((target as f64 * aspect).sqrt().ceil() as usize).max(2);
    let nz = (target.div_ceil(nr)).max(2);
    let y_mid = bmin.y + 0.5 * ext.y;
    let total_cells = nr * nz;
    let step = if total_cells > target {
        coprime_subsample_stride(total_cells)
    } else {
        1
    };
    let mut seeds = Vec::with_capacity(target);
    for k in 0..total_cells {
        if seeds.len() >= target {
            break;
        }
        let cell = (k.wrapping_mul(step)) % total_cells;
        let ir = cell % nr;
        let iz = cell / nr;
        let fr = (ir as f64 + 0.5) / nr as f64;
        let fz = (iz as f64 + 0.5) / nz as f64;
        let p = DVec3::new(bmin.x + ext.x * fr, y_mid, bmin.z + ext.z * fz);
        if let Some((_, mag)) = sample_unit_dir(mesh, field, p, min_mag) {
            seeds.push((p, mag));
        }
    }
    seeds
}

/// Trace bidirectional RK4 streamline polylines through a nodal vector field.
/// Returns `(polylines, max_mag, bbox_diag)`.
fn trace_streamline_polylines_from_field(
    mesh: &MeshData,
    field: &[[f64; 3]],
    count: usize,
    max_steps: usize,
    axisymmetric_2d: bool,
) -> (Vec<Vec<(DVec3, f64)>>, f64, f64) {
    let max_mag = field
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .filter(|m| m.is_finite())
        .fold(0.0f64, f64::max);
    let diag = mesh.bbox.extents().length();
    if max_mag <= 1e-30 || !diag.is_finite() || diag <= 1e-12 {
        return (Vec::new(), 0.0, 0.0);
    }
    let min_mag = max_mag * 1e-5;
    let ext = mesh.bbox.extents();
    let min_dim = [ext.x, ext.y, ext.z]
        .into_iter()
        .filter(|&v| v > 1e-12 && v.is_finite())
        .fold(diag, f64::min);
    let step_len = (diag * 0.015).min(min_dim * 0.25).max(diag * 1e-4);
    let half_steps = max_steps.clamp(20, 400);
    let seeds = if axisymmetric_2d {
        collect_axisymmetric_streamline_seeds(mesh, field, count, min_mag)
    } else {
        collect_streamline_seeds(mesh, field, count, min_mag)
    };

    let mut polylines = Vec::with_capacity(seeds.len());
    for (seed, seed_mag) in seeds {
        let mut back = trace_streamline_half(mesh, field, seed, -step_len, half_steps, min_mag);
        back.reverse();
        let fwd = trace_streamline_half(mesh, field, seed, step_len, half_steps, min_mag);
        let mut poly: Vec<(DVec3, f64)> = Vec::with_capacity(back.len() + 1 + fwd.len());
        poly.extend(back);
        poly.push((seed, seed_mag));
        poly.extend(fwd);
        if poly.len() >= 2 {
            polylines.push(poly);
        }
    }
    (polylines, max_mag, diag)
}

/// Build colormap-colored 3D streamline line segments (with directional chevrons)
/// using bidirectional RK4 integration through the continuous nodal vector field.
pub fn build_streamline_segments(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    colormap: ColormapKind,
    count: usize,
    max_steps: usize,
) -> Result<Vec<([f32; 3], [f32; 3], [f32; 4])>, String> {
    let mesh = case.mesh.as_ref();
    if mesh.tets.is_empty() {
        return Ok(Vec::new());
    }
    let field = compute_nodal_vector_field(case, project, params)?;
    let (polylines, max_mag, diag) =
        trace_streamline_polylines_from_field(mesh, &field, count, max_steps, false);
    if polylines.is_empty() {
        return Ok(Vec::new());
    }
    let chevron_len = (diag * 0.018) as f32;

    let mut segs = Vec::new();
    for poly in polylines {
        for i in 0..(poly.len() - 1) {
            let (p0, m0) = poly[i];
            let (p1, m1) = poly[i + 1];
            let t = ((0.5 * (m0 + m1)) / max_mag).clamp(0.0, 1.0) as f32;
            let rgb = colormap_rgb(colormap, t);
            let col = [rgb[0], rgb[1], rgb[2], 0.95];
            let a = [p0.x as f32, p0.y as f32, p0.z as f32];
            let b = [p1.x as f32, p1.y as f32, p1.z as f32];
            segs.push((a, b, col));
            if i > 0 && i % 12 == 0 {
                let dir = (p1 - p0).as_vec3().normalize_or_zero();
                if dir.length_squared() > 0.5 {
                    let helper = if dir.x.abs() < 0.8 { glam::Vec3::X } else { glam::Vec3::Y };
                    let side = dir.cross(helper).normalize_or_zero();
                    let tip = p1.as_vec3();
                    let base = tip - dir * chevron_len;
                    let wing = side * (chevron_len * 0.45);
                    segs.push((tip.to_array(), (base + wing).to_array(), col));
                    segs.push((tip.to_array(), (base - wing).to_array(), col));
                }
            }
        }
    }
    Ok(segs)
}

/// Normalize a user-supplied axisymmetric revolution angle (degrees) into `(angle_rad, closed_full)`.
fn resolve_revolve_angle(angle_deg: f32) -> (f64, bool) {
    let angle_clamped = if angle_deg.is_finite() {
        angle_deg.clamp(15.0, 360.0) as f64
    } else {
        270.0
    };
    let closed_full = angle_clamped >= 359.5;
    let angle_rad = if closed_full {
        std::f64::consts::TAU
    } else {
        angle_clamped.to_radians()
    };
    (angle_rad, closed_full)
}

/// Compute evenly spaced meridian angles `θ ∈ [0, angle_rad]` for placing revolved 3D overlays.
/// For cutaway views (`< 360°`), both cutaway cross-section planes `θ = 0` and `θ = angle_rad`
/// are always included. For full `360°` revolutions, `θ = 2π` is not duplicated.
fn revolve_meridian_angles(angle_deg: f32, full_circle_planes: usize) -> Vec<f64> {
    let (angle_rad, closed_full) = resolve_revolve_angle(angle_deg);
    let max_planes = full_circle_planes.max(2);
    if closed_full {
        (0..max_planes)
            .map(|k| std::f64::consts::TAU * (k as f64) / (max_planes as f64))
            .collect()
    } else {
        let frac = (angle_rad / std::f64::consts::TAU).clamp(0.0, 1.0);
        let n = ((max_planes as f64 * frac).round() as usize).clamp(2, max_planes);
        (0..n)
            .map(|k| angle_rad * (k as f64) / ((n - 1) as f64))
            .collect()
    }
}


/// Revolve a 2D axisymmetric `(r = X >= 0, z = Z)` result mesh around the Z axis
/// into a 3D surface mesh (with optional cutaway cross-section caps for `angle_deg < 360°`)
/// and return `(triangles, world_bounds)`.
pub fn build_axisymmetric_revolved_tris(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    scalars: &[f64],
    displacement: Option<(&[[f64; 3]], f32)>,
    angle_deg: f32,
    segments: usize,
) -> (Vec<SurfaceTri>, Bounds) {
    if scalars.len() != mesh.nodes.len() || mesh.boundary_faces.is_empty() {
        return (mesh.surface_tris(features, Some(scalars)), mesh.bbox);
    }
    let angle_clamped = if angle_deg.is_finite() {
        angle_deg.clamp(15.0, 360.0) as f64
    } else {
        270.0
    };
    let segs = segments.clamp(8, 128);
    let closed_full = angle_clamped >= 359.5;
    let angle_rad = if closed_full {
        std::f64::consts::TAU
    } else {
        angle_clamped.to_radians()
    };

    let disp_valid = displacement.and_then(|(d, s)| {
        if d.len() == mesh.nodes.len() && s.is_finite() {
            Some((d, s as f64))
        } else {
            None
        }
    });

    let node_rz = |idx: u32| -> (f64, f64) { axisym_node_rz(mesh, disp_valid, idx) };

    let sec_tris = collect_axisymmetric_section_tris(mesh, features, &node_rz);
    if sec_tris.is_empty() {
        return (mesh.surface_tris(features, Some(scalars)), mesh.bbox);
    }

    // Map undirected edges on physical (non-±Y) boundary faces to their real boundary_id so
    // clicking a revolved wall selects its true physical boundary instead of the virtual ±Y face.
    let mut edge_phys_bnd: HashMap<(u32, u32), u32> = HashMap::new();
    for face in &mesh.boundary_faces {
        let [ia, ib, ic] = face.tri;
        let pa = mesh.node_vec(ia);
        let pb = mesh.node_vec(ib);
        let pc = mesh.node_vec(ic);
        let cross = (pb - pa).cross(pc - pa);
        let len = cross.length();
        if len <= 1e-24 || (cross.y / len).abs() > 0.9 {
            continue;
        }
        for (e0, e1) in [(ia, ib), (ib, ic), (ic, ia)] {
            edge_phys_bnd.entry((e0.min(e1), e0.max(e1))).or_insert(face.boundary_id);
        }
    }

    // Collect directed edges of the 2D r-z cross-section to find exterior perimeter edges.
    let mut directed_edges: HashSet<(u32, u32)> = HashSet::with_capacity(sec_tris.len() * 3);
    for &(a, b, c, _, _, _) in &sec_tris {
        directed_edges.insert((a, b));
        directed_edges.insert((b, c));
        directed_edges.insert((c, a));
    }

    let mut out = Vec::with_capacity(sec_tris.len() * 2 + segs * 64);
    let mut bounds = Bounds::empty();
    let mut extend_tri = |tri: SurfaceTri| {
        for pt in &tri.p {
            let v = DVec3::new(pt[0] as f64, pt[1] as f64, pt[2] as f64);
            bounds.min = bounds.min.min(v);
            bounds.max = bounds.max.max(v);
        }
        out.push(tri);
    };

    // 1. Cutaway cross-section caps at theta = 0 and theta = angle_rad (when < 360 deg).
    if !closed_full {
        let cos_e = angle_rad.cos();
        let sin_e = angle_rad.sin();
        let n_start = [0.0f32, -1.0, 0.0];
        let n_end = [(-sin_e) as f32, cos_e as f32, 0.0];
        for &(a, b, c, domain, _slice_bid, color) in &sec_tris {
            let (ra, za) = node_rz(a);
            let (rb, zb) = node_rz(b);
            let (rc, zc) = node_rz(c);
            let sa = scalars[a as usize] as f32;
            let sb = scalars[b as usize] as f32;
            let sc = scalars[c as usize] as f32;

            // Start cap (theta = 0, outward normal -Y)
            extend_tri(SurfaceTri {
                p: [
                    [ra as f32, 0.0, za as f32],
                    [rb as f32, 0.0, zb as f32],
                    [rc as f32, 0.0, zc as f32],
                ],
                n: [n_start; 3],
                boundary_id: 0,
                domain,
                color,
                scalar: [sa, sb, sc],
            });
            // End cap (theta = angle_rad, reversed winding -> outward normal (-sin, cos, 0))
            extend_tri(SurfaceTri {
                p: [
                    [(ra * cos_e) as f32, (ra * sin_e) as f32, za as f32],
                    [(rc * cos_e) as f32, (rc * sin_e) as f32, zc as f32],
                    [(rb * cos_e) as f32, (rb * sin_e) as f32, zb as f32],
                ],
                n: [n_end; 3],
                boundary_id: 0,
                domain,
                color,
                scalar: [sa, sc, sb],
            });
        }
    }

    // 2. Revolved outer perimeter surface.
    for &(a, b, c, domain, _slice_bid, color) in &sec_tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if directed_edges.contains(&(v, u)) {
                continue;
            }
            let boundary_id = edge_phys_bnd
                .get(&(u.min(v), u.max(v)))
                .copied()
                .unwrap_or(0);
            let (ru, zu) = node_rz(u);
            let (rv, zv) = node_rz(v);
            if ru <= 1e-12 && rv <= 1e-12 {
                continue;
            }
            let dr = rv - ru;
            let dz = zv - zu;
            let elen = dr.hypot(dz);
            if elen <= 1e-15 {
                continue;
            }
            // CCW triangle has interior on the left of u->v, so outward 2D normal is (dz, -dr)/len.
            let nr = dz / elen;
            let nz = -dr / elen;
            let su = scalars[u as usize] as f32;
            let sv = scalars[v as usize] as f32;

            for k in 0..segs {
                let t0 = angle_rad * (k as f64) / (segs as f64);
                let t1 = angle_rad * ((k + 1) as f64) / (segs as f64);
                let (c0, s0) = (t0.cos(), t0.sin());
                let (c1, s1) = (t1.cos(), t1.sin());

                let pu0 = [(ru * c0) as f32, (ru * s0) as f32, zu as f32];
                let pv0 = [(rv * c0) as f32, (rv * s0) as f32, zv as f32];
                let pu1 = [(ru * c1) as f32, (ru * s1) as f32, zu as f32];
                let pv1 = [(rv * c1) as f32, (rv * s1) as f32, zv as f32];

                let n0 = [(nr * c0) as f32, (nr * s0) as f32, nz as f32];
                let n1 = [(nr * c1) as f32, (nr * s1) as f32, nz as f32];

                if rv > 1e-12 {
                    extend_tri(SurfaceTri {
                        p: [pu0, pv1, pv0],
                        n: [n0, n1, n0],
                        boundary_id,
                        domain,
                        color,
                        scalar: [su, sv, sv],
                    });
                }
                if ru > 1e-12 {
                    extend_tri(SurfaceTri {
                        p: [pu0, pu1, pv1],
                        n: [n0, n1, n1],
                        boundary_id,
                        domain,
                        color,
                        scalar: [su, su, sv],
                    });
                }
            }
        }
    }

    if bounds.is_empty() {
        bounds = mesh.bbox;
    }
    (out, bounds)
}


/// Compute the `(r, z)` coordinate of node `idx` for 2D axisymmetric revolution, clamping finite
/// negative radii to `0.0` while preserving non-finite radii as `NaN` so downstream checks reject
/// corrupt vertices cleanly.
fn axisym_node_rz(
    mesh: &MeshData,
    disp_valid: Option<(&[[f64; 3]], f64)>,
    idx: u32,
) -> (f64, f64) {
    let p = mesh.nodes[idx as usize];
    let (raw_r, z) = if let Some((d, s)) = disp_valid {
        let u = d[idx as usize];
        (p[0] + s * u[0], p[2] + s * u[2])
    } else {
        (p[0], p[2])
    };
    let r = if raw_r.is_finite() {
        raw_r.max(0.0)
    } else {
        f64::NAN
    };
    (r, z)
}

/// Collect the 2D `(r, z)` cross-section triangles on the `+Y` (or `-Y`) face of a thin
/// axisymmetric slab, oriented counter-clockwise in `(r, z)` and skipping any triangle
/// containing non-finite `(r, z)` coordinates.
fn collect_axisymmetric_section_tris<F>(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    node_rz: &F,
) -> Vec<(u32, u32, u32, u32, u32, [f32; 3])>
where
    F: Fn(u32) -> (f64, f64),
{
    let collect_side = |sign_y: f64| -> Vec<(u32, u32, u32, u32, u32, [f32; 3])> {
        let mut tris = Vec::new();
        for face in &mesh.boundary_faces {
            let [ia, ib, ic] = face.tri;
            let pa = mesh.node_vec(ia);
            let pb = mesh.node_vec(ib);
            let pc = mesh.node_vec(ic);
            let cross = (pb - pa).cross(pc - pa);
            let len = cross.length();
            if len <= 1e-24 {
                continue;
            }
            if (cross.y / len) * sign_y > 0.9 {
                let (ra, za) = node_rz(ia);
                let (rb, zb) = node_rz(ib);
                let (rc, zc) = node_rz(ic);
                if !ra.is_finite()
                    || !za.is_finite()
                    || !rb.is_finite()
                    || !zb.is_finite()
                    || !rc.is_finite()
                    || !zc.is_finite()
                {
                    continue;
                }
                let area2 = (rb - ra) * (zc - za) - (zb - za) * (rc - ra);
                let (t0, t1, t2) = if area2 < 0.0 { (ia, ic, ib) } else { (ia, ib, ic) };
                let color = features
                    .get(face.domain as usize)
                    .map(|f| f.color)
                    .unwrap_or([0.55, 0.65, 0.78]);
                tris.push((t0, t1, t2, face.domain, face.boundary_id, color));
            }
        }
        tris
    };
    let mut sec = collect_side(1.0);
    if sec.is_empty() {
        sec = collect_side(-1.0);
    }
    sec
}

/// Slice a single tetrahedron against an axis-aligned clip plane `p[ai] = plane_c`
/// and append oriented contour triangles (`boundary_id = 0`) to `out`.
fn slice_tet_by_axis_plane(
    pts: [DVec3; 4],
    vals: [f64; 4],
    ai: usize,
    plane_c: f64,
    normal: [f32; 3],
    domain: u32,
    out: &mut Vec<SurfaceTri>,
) {
    let n = DVec3::new(normal[0] as f64, normal[1] as f64, normal[2] as f64);
    let mut pt = DVec3::ZERO;
    pt[ai] = plane_c;
    let plane = super::ResolvedClipPlane {
        normal: n,
        d: pt.dot(n),
        point: pt,
    };
    slice_tet_by_plane(pts, vals, plane, domain, out);
}

/// Canonicalize the signed-distance test direction so flipping `plane.normal`
/// produces the exact same half-open coplanar face selection (normal-flip invariant)
/// without double-counting shared internal faces.
fn canonical_plane_sign(n: DVec3) -> f64 {
    if n.x.abs() > 1e-12 {
        if n.x >= 0.0 { 1.0 } else { -1.0 }
    } else if n.y.abs() > 1e-12 {
        if n.y >= 0.0 { 1.0 } else { -1.0 }
    } else if n.z >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[derive(Default)]
struct CoplanarFaceTracker<K> {
    emitted: HashSet<K>,
    pending: Vec<(K, SurfaceTri)>,
}

impl<K: Eq + std::hash::Hash> CoplanarFaceTracker<K> {
    fn flush(mut self, out: &mut Vec<SurfaceTri>) {
        for (key, tri) in self.pending {
            if self.emitted.insert(key) {
                out.push(tri);
            }
        }
    }
}

fn make_oriented_slice_tri(
    a: (DVec3, f32),
    b: (DVec3, f32),
    c: (DVec3, f32),
    n_vec: DVec3,
    domain: u32,
    edge_scale: f64,
) -> Option<SurfaceTri> {
    let cross = (b.0 - a.0).cross(c.0 - a.0);
    let min_cross_sq = (1e-12 * edge_scale * edge_scale).powi(2);
    if !cross.is_finite() || cross.length_squared() <= min_cross_sq {
        return None;
    }
    let normal = [n_vec.x as f32, n_vec.y as f32, n_vec.z as f32];
    let (p0, p1, p2, s0, s1, s2) = if cross.dot(n_vec) >= 0.0 {
        (a.0, b.0, c.0, a.1, b.1, c.1)
    } else {
        (a.0, c.0, b.0, a.1, c.1, b.1)
    };
    Some(SurfaceTri {
        p: [
            [p0.x as f32, p0.y as f32, p0.z as f32],
            [p1.x as f32, p1.y as f32, p1.z as f32],
            [p2.x as f32, p2.y as f32, p2.z as f32],
        ],
        n: [normal; 3],
        boundary_id: 0,
        domain,
        color: [0.75, 0.78, 0.82],
        scalar: [s0, s1, s2],
    })
}

fn slice_tet_by_plane_tracked<K, F>(
    pts: [DVec3; 4],
    vals: [f64; 4],
    plane: super::ResolvedClipPlane,
    domain: u32,
    out: &mut Vec<SurfaceTri>,
    mut tracker: Option<(&mut CoplanarFaceTracker<K>, F)>,
) where
    K: Eq + std::hash::Hash,
    F: FnMut(usize, usize, usize) -> K,
{
    let sign = canonical_plane_sign(plane.normal);
    let cn = plane.normal * sign;
    let cd = plane.d * sign;
    let d = [
        pts[0].dot(cn) - cd,
        pts[1].dot(cn) - cd,
        pts[2].dot(cn) - cd,
        pts[3].dot(cn) - cd,
    ];
    if !d.iter().all(|v| v.is_finite()) || !vals.iter().all(|v| v.is_finite()) {
        return;
    }
    let edge_scale = pts[0]
        .distance(pts[1])
        .max(pts[0].distance(pts[2]))
        .max(pts[0].distance(pts[3]))
        .max(pts[1].distance(pts[2]))
        .max(1e-30);
    let coplanar_eps = 1e-12 * edge_scale;

    let mut on_plane = [0usize; 4];
    let mut n_on = 0usize;
    let mut off_idx = 0usize;
    for (i, &di) in d.iter().enumerate() {
        if di.abs() <= coplanar_eps {
            on_plane[n_on] = i;
            n_on += 1;
        } else {
            off_idx = i;
        }
    }
    if n_on == 3 {
        let (c0, c1, c2) = (on_plane[0], on_plane[1], on_plane[2]);
        let Some(tri) = make_oriented_slice_tri(
            (pts[c0], vals[c0] as f32),
            (pts[c1], vals[c1] as f32),
            (pts[c2], vals[c2] as f32),
            plane.normal,
            domain,
            edge_scale,
        ) else {
            return;
        };
        if let Some((ref mut tr, ref mut key_fn)) = tracker {
            if d[off_idx] < 0.0 {
                if tr.emitted.insert(key_fn(c0, c1, c2)) {
                    out.push(tri);
                }
            } else {
                tr.pending.push((key_fn(c0, c1, c2), tri));
            }
        } else {
            out.push(tri);
        }
        return;
    }

    let dmin = d[0].min(d[1]).min(d[2]).min(d[3]);
    let dmax = d[0].max(d[1]).max(d[2]).max(d[3]);
    if !(dmin < -coplanar_eps && dmax > coplanar_eps) {
        return;
    }
    let (mut above, mut below, mut na, mut nb) = ([0usize; 4], [0usize; 4], 0, 0);
    for (i, &di) in d.iter().enumerate() {
        if di >= 0.0 {
            above[na] = i;
            na += 1;
        } else {
            below[nb] = i;
            nb += 1;
        }
    }
    if na == 0 || nb == 0 {
        return;
    }
    let lerp_pt = |i: usize, j: usize| -> (DVec3, f32) {
        let denom = d[j] - d[i];
        let t = if denom.abs() > 1e-30 {
            (-d[i] / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let p = pts[i] + (pts[j] - pts[i]) * t;
        let s = (vals[i] + (vals[j] - vals[i]) * t) as f32;
        (p, s)
    };
    let mut push_tri = |a: (DVec3, f32), b: (DVec3, f32), c: (DVec3, f32)| {
        if let Some(tri) = make_oriented_slice_tri(a, b, c, plane.normal, domain, edge_scale) {
            out.push(tri);
        }
    };

    if na == 1 {
        let a = above[0];
        push_tri(lerp_pt(a, below[0]), lerp_pt(a, below[1]), lerp_pt(a, below[2]));
    } else if nb == 1 {
        let b = below[0];
        push_tri(lerp_pt(b, above[0]), lerp_pt(b, above[1]), lerp_pt(b, above[2]));
    } else {
        let q00 = lerp_pt(above[0], below[0]);
        let q01 = lerp_pt(above[0], below[1]);
        let q11 = lerp_pt(above[1], below[1]);
        let q10 = lerp_pt(above[1], below[0]);
        push_tri(q00, q01, q11);
        push_tri(q00, q11, q10);
    }
}

/// Intersect a single tetrahedron with an arbitrary [`ResolvedClipPlane`] (`p · normal = d`)
/// and emit 1 or 2 oriented contour triangles into `out`.
pub(super) fn slice_tet_by_plane(
    pts: [DVec3; 4],
    vals: [f64; 4],
    plane: super::ResolvedClipPlane,
    domain: u32,
    out: &mut Vec<SurfaceTri>,
) {
    slice_tet_by_plane_tracked::<(), _>(pts, vals, plane, domain, out, None::<(&mut CoplanarFaceTracker<()>, fn(usize, usize, usize) -> ())>);
}

/// Build filled arbitrary-plane contour triangles across the 3D revolved volume of a 2D
/// axisymmetric `(r, z)` mesh using a conforming 3-tetrahedron prism decomposition.
pub fn build_axisymmetric_revolved_slice_tris_plane(
    mesh: &MeshData,
    scalars: &[f64],
    displacement: Option<(&[[f64; 3]], f32)>,
    angle_deg: f32,
    segments: usize,
    plane: super::ResolvedClipPlane,
) -> Vec<SurfaceTri> {
    if scalars.len() != mesh.nodes.len() || mesh.boundary_faces.is_empty() {
        return Vec::new();
    }
    let angle_clamped = if angle_deg.is_finite() {
        angle_deg.clamp(15.0, 360.0) as f64
    } else {
        270.0
    };
    let segs = segments.clamp(8, 128);
    let closed_full = angle_clamped >= 359.5;
    let angle_rad = if closed_full {
        std::f64::consts::TAU
    } else {
        angle_clamped.to_radians()
    };
    let disp_valid = displacement.and_then(|(d, s)| {
        if d.len() == mesh.nodes.len() && s.is_finite() {
            Some((d, s as f64))
        } else {
            None
        }
    });
    let node_rz = |idx: u32| -> (f64, f64) { axisym_node_rz(mesh, disp_valid, idx) };
    let sec_tris = collect_axisymmetric_section_tris(mesh, &[], &node_rz);
    if sec_tris.is_empty() {
        return Vec::new();
    }

    let mut trig = Vec::with_capacity(segs + 1);
    for k in 0..=segs {
        if closed_full && k == segs {
            trig.push((1.0, 0.0));
        } else {
            let theta = angle_rad * (k as f64) / (segs as f64);
            trig.push((theta.cos(), theta.sin()));
        }
    }

    let mut max_coord = mesh.bbox.extents().max_element().max(1e-30);
    for &(a, b, c, ..) in &sec_tris {
        for idx in [a, b, c] {
            let (r, z) = node_rz(idx);
            if r.is_finite() && z.is_finite() {
                max_coord = max_coord.max(r.abs()).max(z.abs());
            }
        }
    }
    let prism_eps = 1e-12 * max_coord;
    let inv_q = 1e7 / max_coord;
    let qpt = |p: DVec3| -> [i64; 3] {
        [
            (p.x * inv_q).round().clamp(-1e15, 1e15) as i64,
            (p.y * inv_q).round().clamp(-1e15, 1e15) as i64,
            (p.z * inv_q).round().clamp(-1e15, 1e15) as i64,
        ]
    };
    let mut out = Vec::new();
    let mut tracker: CoplanarFaceTracker<[[i64; 3]; 3]> = CoplanarFaceTracker::default();
    for &(a, b, c, domain, _, _) in &sec_tris {
        let mut ids = [a, b, c];
        ids.sort_unstable();
        let (r0, z0) = node_rz(ids[0]);
        let (r1, z1) = node_rz(ids[1]);
        let (r2, z2) = node_rz(ids[2]);
        let s0 = scalars[ids[0] as usize];
        let s1 = scalars[ids[1] as usize];
        let s2 = scalars[ids[2] as usize];
        if !s0.is_finite() || !s1.is_finite() || !s2.is_finite() {
            continue;
        }
        for k in 0..segs {
            let (c0, sn0) = trig[k];
            let (c1, sn1) = trig[k + 1];
            let p0 = DVec3::new(r0 * c0, r0 * sn0, z0);
            let p1 = DVec3::new(r1 * c0, r1 * sn0, z1);
            let p2 = DVec3::new(r2 * c0, r2 * sn0, z2);
            let q0 = DVec3::new(r0 * c1, r0 * sn1, z0);
            let q1 = DVec3::new(r1 * c1, r1 * sn1, z1);
            let q2 = DVec3::new(r2 * c1, r2 * sn1, z2);

            let sd = [
                p0.dot(plane.normal) - plane.d,
                p1.dot(plane.normal) - plane.d,
                p2.dot(plane.normal) - plane.d,
                q0.dot(plane.normal) - plane.d,
                q1.dot(plane.normal) - plane.d,
                q2.dot(plane.normal) - plane.d,
            ];
            if !sd.iter().all(|v| v.is_finite()) {
                continue;
            }
            let smin = sd.iter().copied().fold(f64::INFINITY, f64::min);
            let smax = sd.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if smax < -prism_eps || smin > prism_eps {
                continue;
            }
            for (tpts, tvals) in [
                ([p0, p1, p2, q2], [s0, s1, s2, s2]),
                ([p0, p1, q2, q1], [s0, s1, s2, s1]),
                ([p0, q1, q2, q0], [s0, s1, s2, s0]),
            ] {
                slice_tet_by_plane_tracked(
                    tpts,
                    tvals,
                    plane,
                    domain,
                    &mut out,
                    Some((&mut tracker, |ia, ib, ic| {
                        let mut key = [qpt(tpts[ia]), qpt(tpts[ib]), qpt(tpts[ic])];
                        key.sort_unstable();
                        key
                    })),
                );
            }
        }
    }
    tracker.flush(&mut out);
    out
}

/// Build filled clip-plane contour triangles across the 3D revolved volume of a 2D
/// axisymmetric `(r, z)` mesh using a conforming 3-tetrahedron prism decomposition.
#[allow(clippy::too_many_arguments)]
pub fn build_axisymmetric_revolved_slice_tris(
    mesh: &MeshData,
    scalars: &[f64],
    displacement: Option<(&[[f64; 3]], f32)>,
    angle_deg: f32,
    segments: usize,
    rev_bbox: Bounds,
    axis: ClipAxis,
    offset: f32,
) -> Vec<SurfaceTri> {
    if scalars.len() != mesh.nodes.len()
        || mesh.boundary_faces.is_empty()
        || rev_bbox.is_empty()
        || !offset.is_finite()
    {
        return Vec::new();
    }
    let angle_clamped = if angle_deg.is_finite() {
        angle_deg.clamp(15.0, 360.0) as f64
    } else {
        270.0
    };
    let segs = segments.clamp(8, 128);
    let closed_full = angle_clamped >= 359.5;
    let angle_rad = if closed_full {
        std::f64::consts::TAU
    } else {
        angle_clamped.to_radians()
    };
    let disp_valid = displacement.and_then(|(d, s)| {
        if d.len() == mesh.nodes.len() && s.is_finite() {
            Some((d, s as f64))
        } else {
            None
        }
    });
    let node_rz = |idx: u32| -> (f64, f64) { axisym_node_rz(mesh, disp_valid, idx) };
    let sec_tris = collect_axisymmetric_section_tris(mesh, &[], &node_rz);
    if sec_tris.is_empty() {
        return Vec::new();
    }

    let ai = axis.index();
    let plane_c = super::slice_plane_coord(rev_bbox, axis, offset);
    let mut normal = [0.0f32; 3];
    normal[ai] = 1.0;

    let mut trig = Vec::with_capacity(segs + 1);
    for k in 0..=segs {
        if closed_full && k == segs {
            trig.push((1.0, 0.0));
        } else {
            let theta = angle_rad * (k as f64) / (segs as f64);
            trig.push((theta.cos(), theta.sin()));
        }
    }

    let mut out = Vec::new();
    for &(a, b, c, domain, _, _) in &sec_tris {
        // Canonical node-ID ordering ensures matching diagonals across adjacent prisms.
        let mut ids = [a, b, c];
        ids.sort_unstable();
        let (r0, z0) = node_rz(ids[0]);
        let (r1, z1) = node_rz(ids[1]);
        let (r2, z2) = node_rz(ids[2]);
        if axis == ClipAxis::Z {
            let zmin = z0.min(z1).min(z2);
            let zmax = z0.max(z1).max(z2);
            if zmax < plane_c || zmin > plane_c {
                continue;
            }
        }
        let s0 = scalars[ids[0] as usize];
        let s1 = scalars[ids[1] as usize];
        let s2 = scalars[ids[2] as usize];
        if !s0.is_finite() || !s1.is_finite() || !s2.is_finite() {
            continue;
        }
        for k in 0..segs {
            let (c0, sn0) = trig[k];
            let (c1, sn1) = trig[k + 1];
            let p0 = DVec3::new(r0 * c0, r0 * sn0, z0);
            let p1 = DVec3::new(r1 * c0, r1 * sn0, z1);
            let p2 = DVec3::new(r2 * c0, r2 * sn0, z2);
            let q0 = DVec3::new(r0 * c1, r0 * sn1, z0);
            let q1 = DVec3::new(r1 * c1, r1 * sn1, z1);
            let q2 = DVec3::new(r2 * c1, r2 * sn1, z2);

            let cmin = p0[ai].min(p1[ai]).min(p2[ai]).min(q0[ai]).min(q1[ai]).min(q2[ai]);
            let cmax = p0[ai].max(p1[ai]).max(p2[ai]).max(q0[ai]).max(q1[ai]).max(q2[ai]);
            if cmax < plane_c || cmin > plane_c {
                continue;
            }
            slice_tet_by_axis_plane([p0, p1, p2, q2], [s0, s1, s2, s2], ai, plane_c, normal, domain, &mut out);
            slice_tet_by_axis_plane([p0, p1, q2, q1], [s0, s1, s2, s1], ai, plane_c, normal, domain, &mut out);
            slice_tet_by_axis_plane([p0, q1, q2, q0], [s0, s1, s2, s0], ai, plane_c, normal, domain, &mut out);
        }
    }
    out
}

/// Pick a deterministic stride coprime to `n` near the golden ratio to avoid aliasing with
/// structured grid row/column dimensions when subsampling nodes or tetrahedra.
fn coprime_subsample_stride(n: usize) -> usize {
    if n <= 2 {
        return 1;
    }
    let gcd = |mut a: usize, mut b: usize| -> usize {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    };
    let mut s = (((n as f64) * 0.618_033_988_75).round() as usize).clamp(1, n - 1);
    while gcd(s, n) != 1 {
        s = if s + 1 < n { s + 1 } else { 1 };
    }
    s
}

/// Build 3D revolved vector arrow line segments for a 2D axisymmetric `(r = X >= 0, z = Z)`
/// solution by projecting `(v_r, v_z)` (with virtual out-of-plane `v_y = 0`) onto evenly spaced
/// meridian planes `θ_k ∈ [0, angle_rad]`.
#[allow(clippy::too_many_arguments)]
pub fn build_axisymmetric_revolved_vector_arrows(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    displacement: Option<(&[[f64; 3]], f32)>,
    angle_deg: f32,
    scale: f32,
    max_arrows: usize,
) -> Result<Vec<([f32; 3], [f32; 3])>, String> {
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    if values.len() != mesh.nodes.len() || mesh.tets.is_empty() {
        return Ok(Vec::new());
    }
    let disp_valid = displacement.and_then(|(d, s)| {
        if d.len() == mesh.nodes.len() && s.is_finite() {
            Some((d, s as f64))
        } else {
            None
        }
    });
    let meridians = revolve_meridian_angles(angle_deg, 8);
    let total_budget = max_arrows.clamp(16, 4000);
    let per_plane_budget = (total_budget / meridians.len()).max(1);

    let mut samples: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(per_plane_budget);
    let mut max_mag = 0.0f64;

    let nodal_vec_src: Option<&[[f64; 3]]> = if case.physics.is_structural() {
        case.result.displacement.as_deref().map(Vec::as_slice)
    } else if case.physics.uses_fluid() {
        case.result.velocity.as_deref().map(Vec::as_slice)
    } else {
        None
    };

    if let Some(vec_field) = nodal_vec_src {
        if vec_field.len() != mesh.nodes.len() {
            return Ok(Vec::new());
        }
        let n_nodes = mesh.nodes.len();
        let step = if n_nodes > per_plane_budget {
            coprime_subsample_stride(n_nodes)
        } else {
            1
        };
        for k in 0..n_nodes {
            if samples.len() >= per_plane_budget {
                break;
            }
            let i = (k.wrapping_mul(step)) % n_nodes;
            let u = vec_field[i];
            let (vr, vz) = (u[0], u[2]);
            let mag = vr.hypot(vz);
            if !mag.is_finite() || mag <= 1e-30 {
                continue;
            }
            let p = mesh.nodes[i];
            let (raw_r, z) = if let Some((d, s)) = disp_valid {
                let du = d[i];
                (p[0] + s * du[0], p[2] + s * du[2])
            } else {
                (p[0], p[2])
            };
            if !raw_r.is_finite() || !z.is_finite() {
                continue;
            }
            let r = raw_r.max(0.0);
            max_mag = max_mag.max(mag);
            samples.push(((r, z), (vr, vz)));
        }
    } else {
        check_external_multi_domain_flux(
            case,
            "外部求解器返回的替换网格未保留多域材料映射，无法生成多域通量矢量箭头",
        )?;
        let parsed_materials = parse_material_diffusivities(project, case.physics);
        let n_tets = mesh.tets.len();
        let step = if n_tets > per_plane_budget {
            coprime_subsample_stride(n_tets)
        } else {
            1
        };
        for k in 0..n_tets {
            if samples.len() >= per_plane_budget {
                break;
            }
            let ti = (k.wrapping_mul(step)) % n_tets;
            let tet = mesh.tets[ti];
            let Some((centroid, _vol, grad_u)) = tet_grad_vol_centroid(mesh, values, tet) else {
                continue;
            };
            let coeff = tet_diffusivity(project, case, &parsed_materials, params, ti, centroid)?;
            let flux = -coeff * grad_u;
            let (vr, vz) = (flux.x, flux.z);
            let mag = vr.hypot(vz);
            if !mag.is_finite() || mag <= 1e-30 {
                continue;
            }
            let (raw_r, z) = if let Some((d, s)) = disp_valid {
                let mut ur = 0.0f64;
                let mut uz = 0.0f64;
                for &ni in &tet {
                    let du = d[ni as usize];
                    ur += du[0];
                    uz += du[2];
                }
                (centroid.x + s * 0.25 * ur, centroid.z + s * 0.25 * uz)
            } else {
                (centroid.x, centroid.z)
            };
            if !raw_r.is_finite() || !z.is_finite() {
                continue;
            }
            let r = raw_r.max(0.0);
            max_mag = max_mag.max(mag);
            samples.push(((r, z), (vr, vz)));
        }
    }

    if max_mag <= 1e-30 || samples.is_empty() {
        return Ok(Vec::new());
    }
    let mut r_max = 0.0f64;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for &((r, z), _) in &samples {
        r_max = r_max.max(r);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
    }
    let diag = (2.0 * r_max)
        .hypot((z_max - z_min).max(0.0))
        .max(mesh.bbox.extents().length()) as f32;
    if !diag.is_finite() || diag <= 0.0 {
        return Ok(Vec::new());
    }
    let scale_clamped = if scale.is_finite() {
        scale.clamp(0.1, 5.0)
    } else {
        1.0
    };
    let base_len = diag * 0.055 * scale_clamped;

    let mut segs = Vec::with_capacity(samples.len() * meridians.len() * 3);
    for &theta in &meridians {
        let (c, s) = (theta.cos(), theta.sin());
        let e_theta = glam::Vec3::new((-s) as f32, c as f32, 0.0);
        for &((r, z), (vr, vz)) in &samples {
            let mag = vr.hypot(vz);
            let inv_mag = 1.0 / mag;
            let dr = vr * inv_mag;
            let dz = vz * inv_mag;
            let dir = glam::Vec3::new((dr * c) as f32, (dr * s) as f32, dz as f32);
            let len = base_len * ((mag / max_mag) as f32).clamp(0.18, 1.0);
            let center = glam::Vec3::new((r * c) as f32, (r * s) as f32, z as f32);
            let start = center - dir * (0.4 * len);
            let tip = start + dir * len;
            // e_theta is strictly orthogonal to every meridian vector, so arrowheads lie flush
            // inside the meridian plane (including cutaway cross-section faces).
            let side = dir.cross(e_theta).normalize_or_zero();
            let head_base = tip - dir * (0.30 * len);
            let head_offset = side * (0.14 * len);
            segs.push((start.to_array(), tip.to_array()));
            segs.push((tip.to_array(), (head_base + head_offset).to_array()));
            segs.push((tip.to_array(), (head_base - head_offset).to_array()));
        }
    }
    Ok(segs)
}

/// Build colormap-colored 3D revolved streamline segments (with in-meridian directional chevrons)
/// for a 2D axisymmetric `(r, z)` solution by tracing RK4 streamlines on the 2D `(r, z)`
/// cross-section (zeroing virtual out-of-plane `v_y`), applying optional deformation displacement,
/// and revolving them onto evenly spaced meridian planes.
#[allow(clippy::too_many_arguments)]
pub fn build_axisymmetric_revolved_streamline_segments(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    displacement: Option<(&[[f64; 3]], f32)>,
    colormap: ColormapKind,
    angle_deg: f32,
    count: usize,
    max_steps: usize,
) -> Result<Vec<([f32; 3], [f32; 3], [f32; 4])>, String> {
    let mesh = case.mesh.as_ref();
    if mesh.tets.is_empty() {
        return Ok(Vec::new());
    }
    let mut field = compute_nodal_vector_field(case, project, params)?;
    for v in &mut field {
        v[1] = 0.0;
    }
    let (polylines, max_mag, diag) =
        trace_streamline_polylines_from_field(mesh, &field, count, max_steps, true);
    if polylines.is_empty() {
        return Ok(Vec::new());
    }
    let disp_valid = displacement.and_then(|(d, s)| {
        if d.len() == mesh.nodes.len() && s.is_finite() {
            Some((d, s as f64))
        } else {
            None
        }
    });

    // Map each traced polyline once into deformed (or undeformed) `(r, z, mag)` coordinates.
    let mut mapped_polys: Vec<Vec<(f64, f64, f64)>> = Vec::with_capacity(polylines.len());
    for poly in &polylines {
        let mut mapped = Vec::with_capacity(poly.len());
        for &(p, mag) in poly {
            let (raw_r, z) = if let Some((disp, s)) = disp_valid {
                let u = mesh.interpolate_vec3(disp, p).unwrap_or(DVec3::ZERO);
                (p.x + s * u.x, p.z + s * u.z)
            } else {
                (p.x, p.z)
            };
            if !raw_r.is_finite() || !z.is_finite() || !mag.is_finite() {
                if mapped.len() >= 2 {
                    mapped_polys.push(std::mem::take(&mut mapped));
                } else {
                    mapped.clear();
                }
                continue;
            }
            mapped.push((raw_r.max(0.0), z, mag));
        }
        if mapped.len() >= 2 {
            mapped_polys.push(mapped);
        }
    }
    if mapped_polys.is_empty() {
        return Ok(Vec::new());
    }

    let meridians = revolve_meridian_angles(angle_deg, 6);
    let chevron_len = (diag * 0.018) as f32;

    let mut segs = Vec::new();
    for &theta in &meridians {
        let (c, s) = (theta.cos(), theta.sin());
        let e_theta = glam::Vec3::new((-s) as f32, c as f32, 0.0);
        for poly in &mapped_polys {
            for i in 0..(poly.len() - 1) {
                let (r0, z0, m0) = poly[i];
                let (r1, z1, m1) = poly[i + 1];
                let a = [(r0 * c) as f32, (r0 * s) as f32, z0 as f32];
                let b = [(r1 * c) as f32, (r1 * s) as f32, z1 as f32];
                let t = ((0.5 * (m0 + m1)) / max_mag).clamp(0.0, 1.0) as f32;
                let rgb = colormap_rgb(colormap, t);
                let col = [rgb[0], rgb[1], rgb[2], 0.95];
                segs.push((a, b, col));
                if i > 0 && i % 12 == 0 {
                    let va = glam::Vec3::from_array(a);
                    let vb = glam::Vec3::from_array(b);
                    let dir = (vb - va).normalize_or_zero();
                    if dir.length_squared() > 0.5 {
                        let side = dir.cross(e_theta).normalize_or_zero();
                        let base = vb - dir * chevron_len;
                        let wing = side * (chevron_len * 0.45);
                        segs.push((b, (base + wing).to_array(), col));
                        segs.push((b, (base - wing).to_array(), col));
                    }
                }
            }
        }
    }
    Ok(segs)
}

/// Build 3D revolved isosurface triangles for a 2D axisymmetric `(r, z)` scalar field by running
/// marching triangles on the 2D cross-section and revolving each iso-contour segment around Z.
/// Returns `(isosurface_triangles, revolved_body_bounds)`.
#[allow(clippy::too_many_arguments)]
pub fn build_axisymmetric_revolved_isosurface_tris(
    mesh: &MeshData,
    scalars: &[f64],
    levels: &[f64],
    displacement: Option<(&[[f64; 3]], f32)>,
    angle_deg: f32,
    segments: usize,
) -> (Vec<SurfaceTri>, Bounds) {
    if scalars.len() != mesh.nodes.len() || mesh.boundary_faces.is_empty() {
        return (Vec::new(), mesh.bbox);
    }
    let (angle_rad, closed_full) = resolve_revolve_angle(angle_deg);
    let segs = segments.clamp(8, 128);
    let disp_valid = displacement.and_then(|(d, s)| {
        if d.len() == mesh.nodes.len() && s.is_finite() {
            Some((d, s as f64))
        } else {
            None
        }
    });
    let node_rz = |idx: u32| -> (f64, f64) { axisym_node_rz(mesh, disp_valid, idx) };
    let sec_tris = collect_axisymmetric_section_tris(mesh, &[], &node_rz);
    if sec_tris.is_empty() {
        return (Vec::new(), mesh.bbox);
    }

    let mut trig = Vec::with_capacity(segs + 1);
    for k in 0..=segs {
        if closed_full && k == segs {
            trig.push((1.0, 0.0));
        } else {
            let theta = angle_rad * (k as f64) / (segs as f64);
            trig.push((theta.cos(), theta.sin()));
        }
    }

    // Compute the full revolved body bounding box from the section's actual radial extrema
    // `[r_min, r_max]` so clip planes and camera framing match `build_axisymmetric_revolved_tris`
    // for both hollow and solid cross-sections (including cutaway angles < 90°).
    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0f64;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for &(a, b, c, _, _, _) in &sec_tris {
        for idx in [a, b, c] {
            let (r, z) = node_rz(idx);
            if r.is_finite() && z.is_finite() {
                r_min = r_min.min(r);
                r_max = r_max.max(r);
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
        }
    }
    let mut rev_bbox = Bounds::empty();
    if r_min.is_finite() && r_max.is_finite() && z_min.is_finite() && z_max.is_finite() {
        for &(c, s) in &trig {
            for z in [z_min, z_max] {
                let v_in = DVec3::new(r_min * c, r_min * s, z);
                let v_out = DVec3::new(r_max * c, r_max * s, z);
                rev_bbox.min = rev_bbox.min.min(v_in).min(v_out);
                rev_bbox.max = rev_bbox.max.max(v_in).max(v_out);
            }
        }
    }
    if rev_bbox.is_empty() {
        rev_bbox = mesh.bbox;
    }

    if levels.is_empty() {
        return (Vec::new(), rev_bbox);
    }

    let mut out = Vec::new();
    for &iso in levels {
        if !iso.is_finite() {
            continue;
        }
        let iso_f32 = iso as f32;
        for &(a, b, c, domain, _, _) in &sec_tris {
            let ids = [a, b, c];
            let vals = [
                scalars[a as usize],
                scalars[b as usize],
                scalars[c as usize],
            ];
            if !vals[0].is_finite() || !vals[1].is_finite() || !vals[2].is_finite() {
                continue;
            }
            let mut above = [0usize; 3];
            let mut below = [0usize; 3];
            let mut na = 0usize;
            let mut nb = 0usize;
            for i in 0..3 {
                if vals[i] >= iso {
                    above[na] = i;
                    na += 1;
                } else {
                    below[nb] = i;
                    nb += 1;
                }
            }
            if na == 0 || nb == 0 {
                continue;
            }
            let rz = [node_rz(ids[0]), node_rz(ids[1]), node_rz(ids[2])];
            if rz.iter().any(|(r, z)| !r.is_finite() || !z.is_finite()) {
                continue;
            }
            let lerp_rz = |i: usize, j: usize| -> (f64, f64) {
                let denom = vals[j] - vals[i];
                let t = if denom.abs() > 1e-30 {
                    ((iso - vals[i]) / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                (
                    (rz[i].0 + (rz[j].0 - rz[i].0) * t).max(0.0),
                    rz[i].1 + (rz[j].1 - rz[i].1) * t,
                )
            };
            let (s_idx, o0, o1, s_is_above) = if na == 1 {
                (above[0], below[0], below[1], true)
            } else {
                (below[0], above[0], above[1], false)
            };
            let (mut r0, mut z0) = lerp_rz(s_idx, o0);
            let (mut r1, mut z1) = lerp_rz(s_idx, o1);
            if r0 <= 1e-12 && r1 <= 1e-12 {
                continue;
            }
            let dr = r1 - r0;
            let dz = z1 - z0;
            let elen = dr.hypot(dz);
            if !elen.is_finite() || elen <= 1e-15 {
                continue;
            }
            // Right-hand normal to segment (r0,z0)->(r1,z1) is (dz, -dr)/elen.
            // Orient toward higher scalar values for consistent shading across triangles.
            let mid_r = 0.5 * (r0 + r1);
            let mid_z = 0.5 * (z0 + z1);
            let (ref_r, ref_z) = if s_is_above {
                (rz[s_idx].0 - mid_r, rz[s_idx].1 - mid_z)
            } else {
                (mid_r - rz[s_idx].0, mid_z - rz[s_idx].1)
            };
            let mut nr = dz / elen;
            let mut nz = -dr / elen;
            if nr * ref_r + nz * ref_z < 0.0 {
                nr = -nr;
                nz = -nz;
                std::mem::swap(&mut r0, &mut r1);
                std::mem::swap(&mut z0, &mut z1);
            }

            for k in 0..segs {
                let (c0, sn0) = trig[k];
                let (c1, sn1) = trig[k + 1];
                let pu0 = [(r0 * c0) as f32, (r0 * sn0) as f32, z0 as f32];
                let pv0 = [(r1 * c0) as f32, (r1 * sn0) as f32, z1 as f32];
                let pu1 = [(r0 * c1) as f32, (r0 * sn1) as f32, z0 as f32];
                let pv1 = [(r1 * c1) as f32, (r1 * sn1) as f32, z1 as f32];

                let n0 = [(nr * c0) as f32, (nr * sn0) as f32, nz as f32];
                let n1 = [(nr * c1) as f32, (nr * sn1) as f32, nz as f32];

                if r1 > 1e-12 {
                    out.push(SurfaceTri {
                        p: [pu0, pv1, pv0],
                        n: [n0, n1, n0],
                        boundary_id: 0,
                        domain,
                        color: [0.78, 0.80, 0.84],
                        scalar: [iso_f32; 3],
                    });
                }
                if r0 > 1e-12 {
                    out.push(SurfaceTri {
                        p: [pu0, pu1, pv1],
                        n: [n0, n1, n1],
                        boundary_id: 0,
                        domain,
                        color: [0.78, 0.80, 0.84],
                        scalar: [iso_f32; 3],
                    });
                }
            }
        }
    }
    (out, rev_bbox)
}

// ---------------------------------------------------------------------------
// Conditional Visibility Filtering (#83) & Deformed-to-Undeformed Point Mapping
// ---------------------------------------------------------------------------

/// Summary statistics for 3D triangle conditional visibility filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilterStats {
    pub kept: usize,
    pub total: usize,
}

impl FilterStats {
    pub fn ratio(self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.kept as f64 / self.total as f64
        }
    }
}

struct DeformedPointMapper {
    def_nodes: Vec<[f64; 3]>,
    grid: UniformGrid3D,
    visited: Vec<u32>,
    stamp: u32,
}

impl DeformedPointMapper {
    fn new(mesh: &MeshData, disp: &[[f64; 3]], scale: f32) -> Self {
        let s = scale as f64;
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        let def_nodes: Vec<[f64; 3]> = mesh
            .nodes
            .iter()
            .zip(disp.iter())
            .map(|(p, u)| {
                let q = DVec3::new(p[0] + s * u[0], p[1] + s * u[1], p[2] + s * u[2]);
                min = min.min(q);
                max = max.max(q);
                [q.x, q.y, q.z]
            })
            .collect();
        let bbox = if min.is_finite() && max.is_finite() {
            Bounds { min, max }
        } else {
            mesh.bbox
        };
        let mut grid = UniformGrid3D::new(bbox.min, bbox.max, mesh.tets.len(), 32);
        for (ti, tet) in mesh.tets.iter().enumerate() {
            let q0 = DVec3::from_array(def_nodes[tet[0] as usize]);
            let q1 = DVec3::from_array(def_nodes[tet[1] as usize]);
            let q2 = DVec3::from_array(def_nodes[tet[2] as usize]);
            let q3 = DVec3::from_array(def_nodes[tet[3] as usize]);
            let tmin = q0.min(q1).min(q2).min(q3);
            let tmax = q0.max(q1).max(q2).max(q3);
            if tmin.is_finite() && tmax.is_finite() {
                grid.insert(tmin, tmax, ti);
            }
        }
        Self {
            def_nodes,
            grid,
            visited: vec![0u32; mesh.tets.len()],
            stamp: 0,
        }
    }

    fn to_undeformed(&mut self, mesh: &MeshData, p_def: DVec3) -> Option<DVec3> {
        let mut found = None;
        let diag = (mesh.bbox.max - mesh.bbox.min).length();
        let pad = DVec3::splat(if diag.is_finite() && diag > 0.0 {
            diag * 1e-5
        } else {
            1e-7
        });
        self.grid.query_unique(
            p_def - pad,
            p_def + pad,
            &mut self.visited,
            &mut self.stamp,
            |ti| {
                let tet = mesh.tets[ti];
                let q0 = DVec3::from_array(self.def_nodes[tet[0] as usize]);
                let q1 = DVec3::from_array(self.def_nodes[tet[1] as usize]);
                let q2 = DVec3::from_array(self.def_nodes[tet[2] as usize]);
                let q3 = DVec3::from_array(self.def_nodes[tet[3] as usize]);
                let j = glam::DMat3::from_cols(q1 - q0, q2 - q0, q3 - q0);
                let det = j.determinant();
                if det.abs() < 1e-28 || !det.is_finite() {
                    return false;
                }
                let l = j.inverse() * (p_def - q0);
                let l0 = 1.0 - l.x - l.y - l.z;
                let tol = -1e-5;
                if l0 >= tol && l.x >= tol && l.y >= tol && l.z >= tol {
                    let b = [l0.max(0.0), l.x.max(0.0), l.y.max(0.0), l.z.max(0.0)];
                    let sum = b.iter().sum::<f64>();
                    if sum > 0.0 {
                        let inv = 1.0 / sum;
                        found = Some(
                            mesh.node_vec(tet[0]) * (b[0] * inv)
                                + mesh.node_vec(tet[1]) * (b[1] * inv)
                                + mesh.node_vec(tet[2]) * (b[2] * inv)
                                + mesh.node_vec(tet[3]) * (b[3] * inv),
                        );
                        return true;
                    }
                }
                false
            },
        );
        found
    }
}

/// Map a 3D world point on a deformed mesh back to its undeformed material coordinate.
pub fn map_deformed_point_to_undeformed(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    scale: f32,
    p_def: DVec3,
) -> Option<DVec3> {
    if disp.len() != mesh.nodes.len() || !scale.is_finite() || scale.abs() <= 1e-18 {
        return Some(p_def);
    }
    let mut mapper = DeformedPointMapper::new(mesh, disp, scale);
    mapper.to_undeformed(mesh, p_def)
}

/// Validate a conditional filter expression fail-closed against `case` (syntax,
/// variable availability, and evaluation on tet centroids, boundary faces, and active cut planes).
pub fn validate_filter_expression(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    filter_expr: &str,
) -> Result<(), String> {
    let trimmed = filter_expr.trim();
    if trimmed.is_empty() {
        return Err("已启用条件过滤，但过滤表达式为空".to_owned());
    }
    let mut evaluator = PointExpressionEvaluator::new(case, project, params, trimmed)?;
    let mesh = case.mesh.as_ref();
    // Evaluate on tet centroids (fall back to mesh nodes if no tets) to catch
    // unavailable field variables and runtime errors (e.g., division by zero).
    if !mesh.tets.is_empty() {
        for tet in &mesh.tets {
            let c = (mesh.node_vec(tet[0])
                + mesh.node_vec(tet[1])
                + mesh.node_vec(tet[2])
                + mesh.node_vec(tet[3]))
                * 0.25;
            let _ = evaluator.eval_at_weighted(c, tet, &[0.25; 4])?;
        }
    } else if let Some(&p0) = mesh.nodes.first() {
        let _ = evaluator.eval_at_weighted(DVec3::from_array(p0), &[0], &[1.0])?;
    }
    // Also evaluate on non-degenerate boundary face centroids so singularities on the
    // boundary (e.g., 1/x at x=0) fail closed just like the 3D viewport plot filter.
    for face in &mesh.boundary_faces {
        let p0 = mesh.node_vec(face.tri[0]);
        let p1 = mesh.node_vec(face.tri[1]);
        let p2 = mesh.node_vec(face.tri[2]);
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        if area < 1e-26 || !area.is_finite() {
            continue;
        }
        let c = (p0 + p1 + p2) / 3.0;
        let _ = evaluator.eval_at_weighted(c, &face.tri, &[1.0 / 3.0; 3])?;
    }
    // Validate active cut-plane slice centroids when slice rendering is enabled.
    let res_cfg = &project.results;
    if (res_cfg.clip_enabled && res_cfg.clip_show_slice)
        || res_cfg.mode == crate::model::DisplayMode::SliceContour
    {
        if let Ok(plane) = super::ResolvedClipPlane::resolve(
            mesh.bbox,
            res_cfg.clip_mode,
            res_cfg.clip_axis,
            res_cfg.clip_offset,
            &res_cfg.clip_arbitrary,
            params,
        ) {
            let slice_tris = super::build_slice_tris_plane(mesh, &case.result.values, plane);
            let diag = (mesh.bbox.max - mesh.bbox.min).length();
            let snap_tol = if diag.is_finite() && diag > 0.0 {
                diag * 1e-4
            } else {
                1e-7
            };
            for tri in &slice_tris {
                let p0 = DVec3::new(tri.p[0][0] as f64, tri.p[0][1] as f64, tri.p[0][2] as f64);
                let p1 = DVec3::new(tri.p[1][0] as f64, tri.p[1][1] as f64, tri.p[1][2] as f64);
                let p2 = DVec3::new(tri.p[2][0] as f64, tri.p[2][1] as f64, tri.p[2][2] as f64);
                let c = (p0 + p1 + p2) / 3.0;
                let _ = evaluator.eval_at_with_fallback(c, snap_tol)?;
            }
        }
    }
    Ok(())
}

/// Filter 3D plot triangles by evaluating a conditional expression (`nonzero = visible`)
/// at each triangle's undeformed centroid. Supports undeformed surface/slice/isosurface,
/// deformed views (`disp_pair`), and 2D axisymmetric 3D revolved views (`revolved_axisym`).
/// Fails closed on empty/invalid expressions, unknown variables, or non-finite results.
pub fn filter_tris_by_expression(
    tris: &[SurfaceTri],
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    filter_expr: &str,
    revolved_axisym: bool,
    disp_pair: Option<(&[[f64; 3]], f32)>,
) -> Result<(Vec<SurfaceTri>, FilterStats), String> {
    let trimmed = filter_expr.trim();
    if trimmed.is_empty() {
        return Err("已启用条件过滤，但过滤表达式为空".to_owned());
    }
    let mut evaluator = PointExpressionEvaluator::new(case, project, params, trimmed)?;
    let mesh = case.mesh.as_ref();
    if tris.is_empty() {
        // Still verify variables/evaluation fail-closed on a representative point.
        evaluator.validate_on_representative_point()?;
        return Ok((Vec::new(), FilterStats { kept: 0, total: 0 }));
    }
    let mut deformed_mapper = disp_pair.and_then(|(disp, scale)| {
        (disp.len() == mesh.nodes.len() && scale.is_finite() && scale.abs() > 1e-18)
            .then(|| DeformedPointMapper::new(mesh, disp, scale))
    });
    let diag = (mesh.bbox.max - mesh.bbox.min).length();
    let snap_tol = if diag.is_finite() && diag > 0.0 {
        diag * 1e-4
    } else {
        1e-7
    };
    let y_mid = 0.5 * (mesh.bbox.min.y + mesh.bbox.max.y);
    let mut kept = Vec::with_capacity(tris.len());
    for tri in tris {
        let p0 = DVec3::new(tri.p[0][0] as f64, tri.p[0][1] as f64, tri.p[0][2] as f64);
        let p1 = DVec3::new(tri.p[1][0] as f64, tri.p[1][1] as f64, tri.p[1][2] as f64);
        let p2 = DVec3::new(tri.p[2][0] as f64, tri.p[2][1] as f64, tri.p[2][2] as f64);
        let mut q = if revolved_axisym {
            // Average vertex radii directly to avoid chordal sagitta on revolved segments.
            let r = (p0.x.hypot(p0.y) + p1.x.hypot(p1.y) + p2.x.hypot(p2.y)) / 3.0;
            let z = (p0.z + p1.z + p2.z) / 3.0;
            DVec3::new(r, y_mid, z)
        } else {
            (p0 + p1 + p2) / 3.0
        };
        if let Some(mapper) = deformed_mapper.as_mut() {
            if let Some(u) = mapper.to_undeformed(mesh, q) {
                q = u;
            }
        }
        let val_opt = match evaluator.eval_at_with_fallback(q, snap_tol)? {
            Some(v) => Some(v),
            None if revolved_axisym => {
                // Clamp tiny f32/revolution boundary rounding back onto mesh bbox.
                let qc = DVec3::new(
                    q.x.clamp(mesh.bbox.min.x, mesh.bbox.max.x),
                    y_mid,
                    q.z.clamp(mesh.bbox.min.z, mesh.bbox.max.z),
                );
                evaluator.eval_at_with_fallback(qc, snap_tol)?
            }
            None => None,
        };
        if let Some(v) = val_opt {
            if v != 0.0 {
                kept.push(tri.clone());
            }
        }
    }
    let stats = FilterStats {
        kept: kept.len(),
        total: tris.len(),
    };
    Ok((kept, stats))
}

/// Compute finite `(min, max)` scalar range across all vertices of `tris`.
pub fn tris_scalar_minmax(tris: &[SurfaceTri]) -> Option<(f32, f32)> {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for tri in tris {
        for &s in &tri.scalar {
            if s.is_finite() {
                lo = lo.min(s);
                hi = hi.max(s);
            }
        }
    }
    if lo.is_finite() && hi.is_finite() {
        Some((lo, hi))
    } else {
        None
    }
}
