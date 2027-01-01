//! Elmer SIF section emitters and boundary-condition formatters.

/// Sanitize a user-controlled label before embedding inside an Elmer SIF quoted
/// `Name = "..."` field so untrusted project names cannot break out of quotes or
/// inject newline-delimited SIF directives.
pub(super) fn sanitize_sif_quoted_name(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(120));
    let mut n_chars = 0usize;
    let mut prev_space = false;
    for ch in raw.chars() {
        if n_chars >= 120 {
            break;
        }
        if ch.is_control() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                n_chars += 1;
                prev_space = true;
            }
            continue;
        }
        let mapped = if ch == '"' { '\'' } else { ch };
        if mapped.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                n_chars += 1;
                prev_space = true;
            }
        } else {
            out.push(mapped);
            n_chars += 1;
            prev_space = false;
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.to_owned()
    }
}

use super::*;

/// Build the ElmerSolver input deck using default options (auto physics, steady state).
#[cfg(test)]
pub(super) fn build_sif(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
) -> Result<String, String> {
    build_sif_with_options(project, params, mesh, &ElmerExportOptions::default())
}

/// Build the ElmerSolver input deck with explicit multiphysics and time options.
#[cfg(test)]
pub(super) fn build_sif_with_options(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    options: &ElmerExportOptions,
) -> Result<String, String> {
    let resolved = options.resolve_for_study(project.physics.kind, project.study.kind)?;
    let plan = plan_elmer_mortar(project, mesh, resolved)?;
    build_sif_with_plan(project, params, mesh, &plan, options, resolved)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_linear_solver_block(
    s: &mut String,
    solver_id: u32,
    equation: &str,
    module: &str,
    procedure: &str,
    variable: &str,
    dofs: u8,
    extra_keywords: &str,
    has_mortar: bool,
    abort_not_converged: bool,
    linear_solver: crate::model::ElmerLinearSolver,
    mpi_procs: u32,
    newton_line_search: bool,
    nonlinear_tol: Option<f64>,
    nonlinear_max_iter: Option<usize>,
    additional_lines: &[String],
) {
    let mortar_kw = if has_mortar {
        "  Apply Mortar BCs = Logical True\n"
    } else {
        ""
    };
    let abort_kw = if abort_not_converged { "True" } else { "False" };
    let parallel_iterative = mpi_procs > 1 && linear_solver == crate::model::ElmerLinearSolver::Iterative;
    let linear_kw = match linear_solver {
        crate::model::ElmerLinearSolver::Iterative if parallel_iterative => format!(
            "  Linear System Solver = Iterative\n  Linear System Iterative Method = BiCGStab\n  Linear System Max Iterations = 1000\n  Linear System Convergence Tolerance = 1.0e-10\n  Linear System Preconditioning = Diagonal\n  Optimize Bandwidth = Logical False\n  Linear System Abort Not Converged = {abort_kw}\n"
        ),
        crate::model::ElmerLinearSolver::Iterative => format!(
            "  Linear System Solver = Iterative\n  Linear System Iterative Method = BiCGStab\n  Linear System Max Iterations = 1000\n  Linear System Convergence Tolerance = 1.0e-10\n  Linear System Preconditioning = ILU0\n  Linear System Abort Not Converged = {abort_kw}\n"
        ),
        crate::model::ElmerLinearSolver::Umfpack => format!(
            "  Linear System Solver = Direct\n  Linear System Direct Method = UMFPACK\n  Linear System Abort Not Converged = {abort_kw}\n"
        ),
        crate::model::ElmerLinearSolver::Mumps => format!(
            "  Linear System Solver = Direct\n  Linear System Direct Method = MUMPS\n  Linear System Abort Not Converged = {abort_kw}\n"
        ),
    };
    let mut nonlinear_kw = String::default();
    if let Some(max_iter) = nonlinear_max_iter {
        nonlinear_kw.push_str(&format!(
            "  Nonlinear System Max Iterations = Integer {max_iter}\n"
        ));
    }
    if let Some(tol) = nonlinear_tol {
        nonlinear_kw.push_str(&format!(
            "  Nonlinear System Convergence Tolerance = Real {}\n",
            fmt_sif(tol)
        ));
    }
    if newton_line_search {
        nonlinear_kw.push_str(
            "  Nonlinear System Newton After Iterations = Integer 3\n  Nonlinear System Newton After Tolerance = Real 1.0e-3\n  Nonlinear System Linesearch = Logical True\n  Nonlinear System Linesearch Iterations = Integer 5\n",
        );
    }
    let mut user_kw = String::default();
    for line in additional_lines {
        user_kw.push_str("  ");
        user_kw.push_str(line);
        user_kw.push('\n');
    }
    s.push_str(&format!(
        "Solver {solver_id}\n  Equation = {equation}\n  Procedure = \"{module}\" \"{procedure}\"\n  Variable = {variable}\n  Variable DOFs = {dofs}\n{extra_keywords}  Steady State Convergence Tolerance = 1.0e-6\n{nonlinear_kw}{linear_kw}{mortar_kw}  Exec Solver = Always\n{user_kw}End\n\n"
    ));
}

/// Validate and sum one or more scalar/spatial load expressions into a single
/// Elmer SIF keyword clause. Every non-spatial expression is evaluated and
/// checked for finiteness independently before combining with translated
/// spatial MATC terms.
pub(super) fn format_summed_scalar_sif_clause(
    keyword: &str,
    exprs: &[&str],
    params: &HashMap<String, f64>,
    label: &str,
) -> Result<String, String> {
    let mut scalar_sum = 0.0f64;
    let mut spatial_terms: Vec<String> = Vec::new();
    for raw in exprs {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(format!("{label}表达式为空"));
        }
        let ast = crate::expr::parse(trimmed).map_err(|e| format!("{label}表达式解析失败: {e}"))?;
        if uses_spatial_coords(&ast) {
            let matc = expr_to_matc(&ast, params)
                .map_err(|e| format!("{label} MATC 转换失败: {e}"))?;
            spatial_terms.push(matc);
        } else {
            let val = crate::expr::eval(trimmed, params)
                .map_err(|e| format!("{label}表达式求值失败: {e}"))?;
            if !val.is_finite() {
                return Err(format!("{label}表达式结果非有限数值"));
            }
            scalar_sum += val;
            if !scalar_sum.is_finite() {
                return Err(format!("{label}表达式之和非有限数值"));
            }
        }
    }
    if spatial_terms.is_empty() {
        return Ok(format!("  {keyword} = Real {}\n", fmt_sif(scalar_sum)));
    }
    if scalar_sum != 0.0 {
        spatial_terms.push(fmt_matc_num(scalar_sum));
    }
    let combined = if spatial_terms.len() == 1 {
        spatial_terms.remove(0)
    } else {
        format!("({})", spatial_terms.join(" + "))
    };
    Ok(format!(
        "  {keyword} = Variable Coordinate\n    Real MATC \"{combined}\"\n"
    ))
}

pub(super) fn format_nonneg_scalar_sif_clause(
    keyword: &str,
    expr_str: &str,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    bid: u32,
    label: &str,
) -> Result<String, String> {
    let trimmed = expr_str.trim();
    if trimmed.is_empty() {
        return Err(format!("{label}表达式为空"));
    }
    let ast = crate::expr::parse(trimmed).map_err(|e| format!("{label}表达式解析失败: {e}"))?;
    if uses_spatial_coords(&ast) {
        for f in mesh.boundary_faces.iter().filter(|f| f.boundary_id == bid) {
            let p0 = mesh.nodes[f.tri[0] as usize];
            let p1 = mesh.nodes[f.tri[1] as usize];
            let p2 = mesh.nodes[f.tri[2] as usize];
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            let cz = (p0[2] + p1[2] + p2[2]) / 3.0;
            let val = crate::expr::eval_ast(&ast, &mut |name| match name {
                "x" => Some(cx),
                "y" => Some(cy),
                "z" => Some(cz),
                other => params
                    .get(other)
                    .copied()
                    .or_else(|| crate::expr::builtin_constant(other)),
            })
            .map_err(|e| format!("{label}空间表达式求值失败: {e}"))?;
            if !val.is_finite() || val < 0.0 {
                return Err(format!(
                    "{label}在边界 {bid} 上出现负数或非有限数值（{val}）"
                ));
            }
        }
        let matc = expr_to_matc(&ast, params)
            .map_err(|e| format!("{label} MATC 转换失败: {e}"))?;
        return Ok(format!(
            "  {keyword} = Variable Coordinate\n    Real MATC \"{matc}\"\n"
        ));
    }
    let val = crate::expr::eval(trimmed, params)
        .map_err(|e| format!("{label}表达式求值失败: {e}"))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!("{label}不能为负数或非有限数值（当前为 {val}）"));
    }
    Ok(format!("  {keyword} = Real {}\n", fmt_sif(val)))
}

pub(super) fn format_heat_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    bid: u32,
) -> Result<String, String> {
    let applied: Vec<&crate::model::HeatBc> = project
        .physics
        .heat
        .boundaries
        .iter()
        .filter(|bc| bc.boundary == bid)
        .collect();
    if applied.is_empty() {
        return Ok(
            "  ! Default adiabatic face\n  Heat Flux BC = Logical True\n  Heat Flux = Real 0.0\n"
                .to_owned(),
        );
    }
    let temps: Vec<&crate::model::HeatBc> = applied
        .iter()
        .copied()
        .filter(|bc| matches!(bc.kind, HeatBcKind::Temperature))
        .collect();
    if temps.len() > 1 {
        return Err(format!(
            "边界 {bid} 设置了多个固定温度边界条件，Elmer 无法在同一边界上同时施加多个 Dirichlet 温度"
        ));
    }
    if let Some(bc) = temps.first() {
        if applied.len() > 1 {
            return Err(format!(
                "边界 {bid} 同时设置了固定温度与热通量/对流条件，Elmer 无法在同一边界合并这些条件，请只保留一种"
            ));
        }
        return format_scalar_sif_clause(
            "Temperature",
            &bc.value,
            params,
            None,
            &format!("边界 {bid} 温度"),
        );
    }
    let fluxes: Vec<&crate::model::HeatBc> = applied
        .iter()
        .copied()
        .filter(|bc| matches!(bc.kind, HeatBcKind::HeatFlux))
        .collect();
    let convs: Vec<&crate::model::HeatBc> = applied
        .iter()
        .copied()
        .filter(|bc| matches!(bc.kind, HeatBcKind::Convection))
        .collect();
    if convs.len() > 1 {
        return Err(format!(
            "边界 {bid} 设置了多个对流换热条件，Elmer 单边界仅支持一个对流系数/环境温度组合"
        ));
    }
    let mut out = String::new();
    if !fluxes.is_empty() {
        let parts: Vec<&str> = fluxes.iter().map(|bc| bc.value.as_str()).collect();
        let flux = format_summed_scalar_sif_clause(
            "Heat Flux",
            &parts,
            params,
            &format!("边界 {bid} 热通量"),
        )?;
        out.push_str(&format!("  Heat Flux BC = Logical True\n{flux}"));
    }
    if let Some(bc) = convs.first() {
        let h = format_nonneg_scalar_sif_clause(
            "Heat Transfer Coefficient",
            &bc.h,
            params,
            mesh,
            bid,
            &format!("边界 {bid} 对流系数"),
        )?;
        let ti = format_scalar_sif_clause(
            "External Temperature",
            &bc.t_inf,
            params,
            None,
            &format!("边界 {bid} 环境温度"),
        )?;
        out.push_str(&h);
        out.push_str(&ti);
    }
    Ok(out)
}

pub(super) enum PotentialBcItem<'a> {
    Ground,
    Potential(&'a str),
    Neumann(&'a str),
}

pub(super) fn eval_expr_on_node(
    ast: &crate::expr::Expr,
    params: &HashMap<String, f64>,
    node: [f64; 3],
    label: &str,
) -> Result<f64, String> {
    let mut lookup = |name: &str| -> Option<f64> {
        match name {
            "x" => Some(node[0]),
            "y" => Some(node[1]),
            "z" => Some(node[2]),
            _ => params
                .get(name)
                .copied()
                .or_else(|| crate::expr::builtin_constant(name)),
        }
    };
    let val = crate::expr::eval_ast(ast, &mut lookup)
        .map_err(|e| format!("{label} 表达式求值失败: {e}"))?;
    if !val.is_finite() {
        return Err(format!("{label} 在节点处得到非有限值 ({val})"));
    }
    Ok(val)
}

/// Mirror the internal FEM solver's shared-node Dirichlet conflict and
/// per-component constraint checks before emitting an Elmer SIF deck.
pub(super) fn validate_elmer_export_constraints(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    resolved: ResolvedElmerPhysics,
    mortar_plan: &ElmerMortarPlan,
    remaining_bnds: &std::collections::HashSet<u32>,
    time: &ElmerTimeMode,
) -> Result<(), String> {
    let n = mesh.nodes.len();
    if n == 0 || mesh.tets.is_empty() {
        return Ok(());
    }

    let mut bnd_nodes: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut bnd_faces: HashMap<u32, Vec<usize>> = HashMap::new();
    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        let bid = mortar_plan
            .face_boundary_ids
            .get(fi)
            .copied()
            .unwrap_or(face.boundary_id);
        bnd_nodes.entry(bid).or_default().extend_from_slice(&face.tri);
        bnd_faces.entry(bid).or_default().push(fi);
    }
    for nodes in bnd_nodes.values_mut() {
        nodes.sort_unstable();
        nodes.dedup();
    }

    let coupled_edges = &mortar_plan.coupled_edges;

    if resolved.uses_electro() {
        let mut is_dir = vec![false; n];
        let mut dir_val = vec![0.0f64; n];
        if resolved == ResolvedElmerPhysics::Electrostatics {
            for bc in &project.physics.electro.boundaries {
                if !remaining_bnds.contains(&bc.boundary) {
                    continue;
                }
                let Some(nodes) = bnd_nodes.get(&bc.boundary) else {
                    continue;
                };
                match bc.kind {
                    ElectroBcKind::Ground => {
                        for &node in nodes {
                            crate::fem::assign_dirichlet(
                                &mut is_dir,
                                &mut dir_val,
                                node,
                                0.0,
                                "Elmer 静电场导出",
                            )?;
                        }
                    }
                    ElectroBcKind::Potential => {
                        let ast = crate::expr::parse(bc.value.trim())
                            .map_err(|e| format!("边界 {} 电势表达式解析失败: {e}", bc.boundary))?;
                        let label = format!("边界 {} 电势", bc.boundary);
                        for &node in nodes {
                            let val = eval_expr_on_node(&ast, params, mesh.nodes[node as usize], &label)?;
                            crate::fem::assign_dirichlet(
                                &mut is_dir,
                                &mut dir_val,
                                node,
                                val,
                                "Elmer 静电场导出",
                            )?;
                        }
                    }
                    ElectroBcKind::SurfaceCharge => {}
                }
            }
        } else {
            for bc in &project.physics.current.boundaries {
                if !remaining_bnds.contains(&bc.boundary) {
                    continue;
                }
                let Some(nodes) = bnd_nodes.get(&bc.boundary) else {
                    continue;
                };
                match bc.kind {
                    CurrentBcKind::Ground => {
                        for &node in nodes {
                            crate::fem::assign_dirichlet(
                                &mut is_dir,
                                &mut dir_val,
                                node,
                                0.0,
                                "Elmer 静电流场导出",
                            )?;
                        }
                    }
                    CurrentBcKind::Potential => {
                        let ast = crate::expr::parse(bc.value.trim())
                            .map_err(|e| format!("边界 {} 电势表达式解析失败: {e}", bc.boundary))?;
                        let label = format!("边界 {} 电势", bc.boundary);
                        for &node in nodes {
                            let val = eval_expr_on_node(&ast, params, mesh.nodes[node as usize], &label)?;
                            crate::fem::assign_dirichlet(
                                &mut is_dir,
                                &mut dir_val,
                                node,
                                val,
                                "Elmer 静电流场导出",
                            )?;
                        }
                    }
                    CurrentBcKind::NormalCurrentDensity => {}
                }
            }
        }
        crate::fem::validate_component_constraints(
            n,
            &mesh.tets,
            coupled_edges,
            &is_dir,
            "静电场/静电流场/焦耳热模式下每个连通域至少需要在一个有效边界上设置接地或固定电势条件，否则电势无唯一解",
        )?;
    }

    if resolved.uses_heat() {
        let mut is_dir = vec![false; n];
        let mut dir_val = vec![0.0f64; n];
        let mut constrained = vec![false; n];
        for bc in &project.physics.heat.boundaries {
            if !remaining_bnds.contains(&bc.boundary) {
                continue;
            }
            let Some(nodes) = bnd_nodes.get(&bc.boundary) else {
                continue;
            };
            match bc.kind {
                HeatBcKind::Temperature => {
                    let ast = crate::expr::parse(bc.value.trim())
                        .map_err(|e| format!("边界 {} 温度表达式解析失败: {e}", bc.boundary))?;
                    let label = format!("边界 {} 温度", bc.boundary);
                    for &node in nodes {
                        let val = eval_expr_on_node(&ast, params, mesh.nodes[node as usize], &label)?;
                        crate::fem::assign_dirichlet(
                            &mut is_dir,
                            &mut dir_val,
                            node,
                            val,
                            "Elmer 传热导出",
                        )?;
                        constrained[node as usize] = true;
                    }
                }
                HeatBcKind::Convection => {
                    let ast = crate::expr::parse(bc.h.trim())
                        .map_err(|e| format!("边界 {} 对流系数表达式解析失败: {e}", bc.boundary))?;
                    let label = format!("边界 {} 对流系数", bc.boundary);
                    if let Some(face_indices) = bnd_faces.get(&bc.boundary) {
                        for &fi in face_indices {
                            let face = &mesh.boundary_faces[fi];
                            let p0 = glam::DVec3::from_array(mesh.nodes[face.tri[0] as usize]);
                            let p1 = glam::DVec3::from_array(mesh.nodes[face.tri[1] as usize]);
                            let p2 = glam::DVec3::from_array(mesh.nodes[face.tri[2] as usize]);
                            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
                            if area < 1e-26 || !area.is_finite() {
                                continue;
                            }
                            let centroid = ((p0 + p1 + p2) / 3.0).to_array();
                            let h = eval_expr_on_node(&ast, params, centroid, &label)?;
                            if h > 0.0 {
                                for &node in &face.tri {
                                    constrained[node as usize] = true;
                                }
                            }
                        }
                    }
                }
                HeatBcKind::HeatFlux => {}
            }
        }
        if matches!(time, ElmerTimeMode::SteadyState) {
            crate::fem::validate_component_constraints(
                n,
                &mesh.tets,
                coupled_edges,
                &constrained,
                "稳态传热模式下每个连通域至少需要一个定温或正对流边界条件，否则温度场无唯一解",
            )?;
        }
    }

    if resolved.uses_solid() {
        let use_p2 = project.mesh.element_order == crate::model::ElementOrder::QuadraticP2;
        let face_normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);
        let mut edge_mid: HashMap<(u32, u32), (u32, [f64; 3])> = HashMap::new();
        let mut next_mid_id = n as u32;
        let mut bnd_pts: HashMap<u32, Vec<(u32, [f64; 3])>> = HashMap::new();
        for (&bid, faces) in &bnd_faces {
            let mut pts: Vec<(u32, [f64; 3])> = Vec::new();
            let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
            for &fi in faces {
                let tri = mesh.boundary_faces[fi].tri;
                for &nid in &tri {
                    if seen.insert(nid) {
                        pts.push((nid, mesh.nodes[nid as usize]));
                    }
                }
                if use_p2 {
                    for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                        let key = if a < b { (a, b) } else { (b, a) };
                        let (mid_id, mid_pt) = *edge_mid.entry(key).or_insert_with(|| {
                            let pa = mesh.nodes[a as usize];
                            let pb = mesh.nodes[b as usize];
                            let id = next_mid_id;
                            next_mid_id += 1;
                            (
                                id,
                                [
                                    0.5 * (pa[0] + pb[0]),
                                    0.5 * (pa[1] + pb[1]),
                                    0.5 * (pa[2] + pb[2]),
                                ],
                            )
                        });
                        if seen.insert(mid_id) {
                            pts.push((mid_id, mid_pt));
                        }
                    }
                }
            }
            bnd_pts.insert(bid, pts);
        }

        let mut assigned: HashMap<(u32, usize), f64> = HashMap::new();
        let check_assign = |assigned: &mut HashMap<(u32, usize), f64>,
                            nid: u32,
                            axis: usize,
                            val: f64,
                            label: &str|
         -> Result<(), String> {
            if !val.is_finite() {
                return Err(format!("节点 #{nid} 的位移约束非有限数值（{label}）"));
            }
            if let Some(&prev) = assigned.get(&(nid, axis)) {
                let tol = 1e-9 * (1.0 + prev.abs().max(val.abs()));
                if (prev - val).abs() > tol {
                    let ax = ["X", "Y", "Z"][axis];
                    return Err(format!(
                        "节点 #{nid} 的 {ax} 位移约束冲突（{label}）：已指定 {prev:.4e} 与新值 {val:.4e} 不一致"
                    ));
                }
            } else {
                assigned.insert((nid, axis), val);
            }
            Ok(())
        };

        for bc in &project.physics.solid.boundaries {
            if !remaining_bnds.contains(&bc.boundary) {
                continue;
            }
            let Some(pts) = bnd_pts.get(&bc.boundary) else {
                continue;
            };
            match bc.kind {
                SolidBcKind::FixedConstraint => {
                    let lbl = format!("边界 {} 固定约束", bc.boundary);
                    for &(nid, _) in pts {
                        for axis in 0..3 {
                            check_assign(&mut assigned, nid, axis, 0.0, &lbl)?;
                        }
                    }
                }
                SolidBcKind::PrescribedDisplacement => {
                    let comp_names = ["ux", "uy", "uz"];
                    let mut ex: [Option<crate::expr::Expr>; 3] = [None, None, None];
                    for axis in 0..3 {
                        if bc.mask[axis] {
                            ex[axis] = Some(
                                crate::expr::parse(bc.values[axis].trim()).map_err(|e| {
                                    format!("边界 {} 位移 {}: {e}", bc.boundary, comp_names[axis])
                                })?,
                            );
                        }
                    }
                    let lbl = format!("边界 {} 指定位移", bc.boundary);
                    for &(nid, pt) in pts {
                        for (axis, ast_opt) in ex.iter().enumerate() {
                            if let Some(ast) = ast_opt {
                                let val = eval_expr_on_node(ast, params, pt, &lbl)?;
                                check_assign(&mut assigned, nid, axis, val, &lbl)?;
                            }
                        }
                    }
                }
                SolidBcKind::Roller => {
                    if let Some(axis) =
                        boundary_axis_aligned_normal(mesh, &face_normals, bc.boundary)
                    {
                        let lbl = format!("边界 {} 辊支承", bc.boundary);
                        for &(nid, _) in pts {
                            check_assign(&mut assigned, nid, axis, 0.0, &lbl)?;
                        }
                    }
                }
                SolidBcKind::BoundaryLoad => {}
            }
        }
    }

    Ok(())
}

pub(super) fn format_potential_bc_clauses(
    items: &[PotentialBcItem<'_>],
    params: &HashMap<String, f64>,
    bid: u32,
    default_comment: &str,
    neumann_keyword: &str,
    neumann_label: &str,
) -> Result<(String, bool), String> {
    if items.is_empty() {
        return Ok((default_comment.to_owned(), false));
    }
    let dirichlets: Vec<&PotentialBcItem<'_>> = items
        .iter()
        .filter(|b| matches!(b, PotentialBcItem::Ground | PotentialBcItem::Potential(_)))
        .collect();
    let neumanns: Vec<&str> = items
        .iter()
        .filter_map(|b| match b {
            PotentialBcItem::Neumann(v) => Some(*v),
            _ => None,
        })
        .collect();
    if dirichlets.len() > 1 {
        return Err(format!(
            "边界 {bid} 设置了多个接地/固定电势条件，Elmer 无法在同一边界上同时施加多个电势 Dirichlet 条件"
        ));
    }
    if let Some(bc) = dirichlets.first() {
        if !neumanns.is_empty() {
            return Err(format!(
                "边界 {bid} 同时设置了接地/固定电势与{neumann_label}条件，Elmer 无法在同一边界合并这些条件，请只保留一种"
            ));
        }
        let clause = match bc {
            PotentialBcItem::Ground => "  Potential = Real 0.0\n".to_owned(),
            PotentialBcItem::Potential(val) => format_scalar_sif_clause(
                "Potential",
                val,
                params,
                None,
                &format!("边界 {bid} 电势"),
            )?,
            PotentialBcItem::Neumann(_) => unreachable!(),
        };
        return Ok((clause, true));
    }
    let clause = format_summed_scalar_sif_clause(
        neumann_keyword,
        &neumanns,
        params,
        &format!("边界 {bid} {neumann_label}"),
    )?;
    Ok((clause, false))
}

pub(super) fn format_electro_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    bid: u32,
) -> Result<(String, bool), String> {
    let items: Vec<PotentialBcItem<'_>> = project
        .physics
        .electro
        .boundaries
        .iter()
        .filter(|bc| bc.boundary == bid)
        .map(|bc| match bc.kind {
            ElectroBcKind::Ground => PotentialBcItem::Ground,
            ElectroBcKind::Potential => PotentialBcItem::Potential(bc.value.as_str()),
            ElectroBcKind::SurfaceCharge => PotentialBcItem::Neumann(bc.value.as_str()),
        })
        .collect();
    format_potential_bc_clauses(
        &items,
        params,
        bid,
        "  ! Default zero charge\n",
        "Surface Charge Density",
        "表面电荷密度",
    )
}

pub(super) fn format_current_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    bid: u32,
) -> Result<(String, bool), String> {
    let items: Vec<PotentialBcItem<'_>> = project
        .physics
        .current
        .boundaries
        .iter()
        .filter(|bc| bc.boundary == bid)
        .map(|bc| match bc.kind {
            CurrentBcKind::Ground => PotentialBcItem::Ground,
            CurrentBcKind::Potential => PotentialBcItem::Potential(bc.value.as_str()),
            CurrentBcKind::NormalCurrentDensity => PotentialBcItem::Neumann(bc.value.as_str()),
        })
        .collect();
    format_potential_bc_clauses(
        &items,
        params,
        bid,
        "  ! Default electric insulation\n",
        "Current Density",
        "法向电流密度",
    )
}

pub(super) fn build_sif_initial_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    options: &ElmerExportOptions,
    resolved: ResolvedElmerPhysics,
) -> Result<(String, String), String> {
    let init_temp_clause = if !resolved.uses_heat() {
        String::default()
    } else if options.time.is_transient() {
        let t0 = crate::expr::eval(&project.study.initial_temp, params)
            .map_err(|e| format!("瞬态初始温度 '{}': {e}", project.study.initial_temp))?;
        if !t0.is_finite() {
            return Err(format!("瞬态初始温度必须为有限数值（当前 {t0}）"));
        }
        format!("  Temperature = Real {}\n", fmt_sif(t0))
    } else {
        match project
            .physics
            .heat
            .boundaries
            .iter()
            .find(|b| matches!(b.kind, HeatBcKind::Temperature))
        {
            Some(bc) => format_scalar_sif_clause(
                "Temperature",
                &bc.value,
                params,
                None,
                &format!("初始温度（来自边界 {}）", bc.boundary),
            )?,
            None => format!("  Temperature = Real {}\n", fmt_sif(293.15)),
        }
    };

    let init_pot_clause = if !resolved.uses_electro() {
        String::new()
    } else {
        let ref_bc = if resolved == ResolvedElmerPhysics::Electrostatics {
            project
                .physics
                .electro
                .boundaries
                .iter()
                .find(|b| matches!(b.kind, ElectroBcKind::Potential))
                .map(|b| (b.boundary, b.value.as_str()))
        } else {
            project
                .physics
                .current
                .boundaries
                .iter()
                .find(|b| matches!(b.kind, CurrentBcKind::Potential))
                .map(|b| (b.boundary, b.value.as_str()))
        };
        match ref_bc {
            Some((bid, expr_str)) => {
                let trimmed = expr_str.trim();
                if crate::expr::parse(trimmed).is_ok_and(|ast| uses_spatial_coords(&ast)) {
                    "  Potential = Real 0.0\n".to_owned()
                } else {
                    format_scalar_sif_clause(
                        "Potential",
                        expr_str,
                        params,
                        None,
                        &format!("初始电势（来自边界 {bid}）"),
                    )?
                }
            }
            None => "  Potential = Real 0.0\n".to_owned(),
        }
    };

    Ok((init_temp_clause, init_pot_clause))
}

pub(super) fn emit_sif_simulation_and_constants(
    s: &mut String,
    options: &ElmerExportOptions,
    resolved: ResolvedElmerPhysics,
    harmonic_sweep_len: Option<usize>,
) {
    s.push_str("Header\n  CHECK KEYWORDS Warn\n  Mesh DB \".\" \"mesh\"\nEnd\n\n");
    s.push_str("Simulation\n  Coordinate System = Cartesian\n");
    if let Some(n_freq) = harmonic_sweep_len.filter(|&n| n > 1) {
        s.push_str(&format!(
            "  Simulation Type = Scanning\n  Timestep Intervals(1) = {n_freq}\n  Timestep Sizes(1) = 1.0\n  Output Intervals(1) = 1\n  Steady State Max Iterations = 1\n"
        ));
    } else {
        match &options.time {
            ElmerTimeMode::SteadyState => {
                s.push_str(
                    "  Simulation Type = Steady state\n  Steady State Max Iterations = 30\n  Output Intervals = 1\n",
                );
            }
            ElmerTimeMode::Transient {
                timestep_size,
                timestep_intervals,
                output_interval,
                bdf_order,
            } => {
                let ss_max = if resolved == ResolvedElmerPhysics::JouleHeating { 30 } else { 1 };
                s.push_str(&format!(
                    "  Simulation Type = Transient\n  Timestepping Method = BDF\n  BDF Order = {bdf_order}\n  Timestep Sizes(1) = {}\n  Timestep Intervals(1) = {timestep_intervals}\n  Output Intervals(1) = {output_interval}\n  Steady State Max Iterations = {ss_max}\n",
                    fmt_sif(*timestep_size)
                ));
            }
            ElmerTimeMode::TransientMulti {
                segments,
                bdf_order,
            } => {
                let k = segments.len();
                let sizes = segments
                    .iter()
                    .map(|seg| fmt_sif(seg.timestep_size))
                    .collect::<Vec<_>>()
                    .join(" ");
                let intervals = segments
                    .iter()
                    .map(|seg| seg.timestep_intervals.to_string())
                    .collect::<Vec<_>>()
                    .join(" ");
                let out_intervals = segments
                    .iter()
                    .map(|seg| seg.output_interval.to_string())
                    .collect::<Vec<_>>()
                    .join(" ");
                let ss_max = if resolved == ResolvedElmerPhysics::JouleHeating { 30 } else { 1 };
                s.push_str(&format!(
                    "  Simulation Type = Transient\n  Timestepping Method = BDF\n  BDF Order = {bdf_order}\n  Timestep Sizes({k}) = {sizes}\n  Timestep Intervals({k}) = {intervals}\n  Output Intervals({k}) = {out_intervals}\n  Steady State Max Iterations = {ss_max}\n"
                ));
            }
        }
    }
    s.push_str("End\n\n");
    if resolved.uses_electro() {
        s.push_str(&format!(
            "Constants\n  Permittivity of Vacuum = Real {}\nEnd\n\n",
            fmt_sif(EPS0_ELMER)
        ));
    }
}

pub(super) fn domain_material_id(project: &Project, mesh: &MeshData, domain_idx: usize) -> usize {
    mesh.domains
        .get(domain_idx)
        .map(|x| x.material.min(project.materials.len().saturating_sub(1)))
        .unwrap_or(0)
}

pub(super) fn emit_sif_materials(
    s: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    resolved: ResolvedElmerPhysics,
) -> Result<(Vec<usize>, HashMap<usize, f64>), String> {
    let n_domains = mesh.domains.len().max(1);
    let mut mat_ids: Vec<usize> = Vec::new();
    let mut mat_rho: HashMap<usize, f64> = HashMap::new();
    for d in 0..n_domains {
        let mid = domain_material_id(project, mesh, d);
        if !mat_ids.contains(&mid) {
            mat_ids.push(mid);
        }
    }
    for (i, &mid) in mat_ids.iter().enumerate() {
        let mat = project
            .materials
            .get(mid)
            .ok_or_else(|| format!("缺少材料定义（索引 {mid}）"))?;
        let name = mat.name.as_str();
        let safe_name = sanitize_sif_quoted_name(name, &format!("Material {}", i + 1));
        s.push_str(&format!("Material {}\n  Name = \"{safe_name}\"\n", i + 1));
        let mut t_ref_cached: Option<f64> = None;
        let mut resolve_t_ref = || -> Result<f64, String> {
            if let Some(v) = t_ref_cached {
                return Ok(v);
            }
            let v = if mat.ref_temp.trim().is_empty() {
                293.15
            } else {
                eval_material_prop(name, "参考温度 T_ref", &mat.ref_temp, params)?
            };
            t_ref_cached = Some(v);
            Ok(v)
        };
        if resolved.uses_heat() {
            let k = eval_material_prop(name, "导热系数 k", &mat.k, params)?;
            let rho = eval_material_prop(name, "密度 ρ", &mat.rho, params)?;
            let cp = eval_material_prop(name, "比热容 Cp", &mat.cp, params)?;
            mat_rho.insert(mid, rho);
            let ak = eval_temp_coeff(name, "导热温度系数 α_k", &mat.k_temp_coeff, params)?;
            let mut emitted_k_table = false;
            if ak.abs() > 0.0 {
                // Exact clamped piecewise-linear table matching MaterialDef::eval_k over all T,
                // including any internal floor crossing at k_raw(T) = 1e-9, with flat outer
                // segments so Elmer's linear extrapolation stays constant at clamps.
                let t_ref_nl = resolve_t_ref()?;
                let k_floor = 1e-9_f64;
                let t_a = t_ref_nl + (0.05 - 1.0) / ak;
                let t_b = t_ref_nl + (20.0 - 1.0) / ak;
                if t_a.is_finite() && t_b.is_finite() && (t_b - t_a).is_finite() {
                    let (mut t_lo, mut k_lo, mut t_hi, mut k_hi) = if t_a <= t_b {
                        (t_a, (0.05 * k).max(k_floor), t_b, (20.0 * k).max(k_floor))
                    } else {
                        (t_b, (20.0 * k).max(k_floor), t_a, (0.05 * k).max(k_floor))
                    };
                    if 0.05 * k < k_floor && 20.0 * k > k_floor && k > 0.0 {
                        let t_floor = t_ref_nl + (k_floor / k - 1.0) / ak;
                        if t_floor.is_finite() && t_floor > t_lo && t_floor < t_hi {
                            if ak > 0.0 {
                                t_lo = t_floor;
                                k_lo = k_floor;
                            } else {
                                t_hi = t_floor;
                                k_hi = k_floor;
                            }
                        }
                    }
                    if (k_hi - k_lo).abs() > 0.0 {
                        let pad = (t_hi - t_lo).max(1.0);
                        let t_pad_lo = t_lo - pad;
                        let t_pad_hi = t_hi + pad;
                        if t_pad_lo.is_finite() && t_pad_hi.is_finite() {
                            let format_strict_knots =
                                |vals: [f64; 4], hi_prec: bool| -> Option<[String; 4]> {
                                    let strs: [String; 4] = if hi_prec {
                                        vals.map(|v| format!("{v:.16e}"))
                                    } else {
                                        vals.map(fmt_sif)
                                    };
                                    let parsed: [f64; 4] = [
                                        strs[0].parse().ok()?,
                                        strs[1].parse().ok()?,
                                        strs[2].parse().ok()?,
                                        strs[3].parse().ok()?,
                                    ];
                                    let span = vals[2] - vals[1];
                                    let err = (parsed[1] - vals[1]).abs()
                                        + (parsed[2] - vals[2]).abs();
                                    if parsed[0] < parsed[1]
                                        && parsed[1] < parsed[2]
                                        && parsed[2] < parsed[3]
                                        && span > 0.0
                                        && err <= 1e-4 * span
                                    {
                                        Some(strs)
                                    } else {
                                        None
                                    }
                                };
                            let knots = [t_pad_lo, t_lo, t_hi, t_pad_hi];
                            let [s_pad_lo, s_lo, s_hi, s_pad_hi] =
                                format_strict_knots(knots, false)
                                    .or_else(|| format_strict_knots(knots, true))
                                    .ok_or_else(|| {
                                        format!(
                                            "材料「{name}」的导热温度系数 α_k ({ak:.3e}) 过于陡峭，无法在 Elmer 分段线性表中区分温度节点；请减小 |α_k| 或改用内置求解器"
                                        )
                                    })?;
                            s.push_str(&format!(
                                "  Heat Conductivity = Variable Temperature\n    Real\n      {} {}\n      {} {}\n      {} {}\n      {} {}\n    End\n",
                                s_pad_lo,
                                fmt_sif(k_lo),
                                s_lo,
                                fmt_sif(k_lo),
                                s_hi,
                                fmt_sif(k_hi),
                                s_pad_hi,
                                fmt_sif(k_hi)
                            ));
                            emitted_k_table = true;
                        }
                    }
                }
            }
            if !emitted_k_table {
                let k_scalar = if ak.abs() > 0.0 { k.max(1e-9) } else { k };
                s.push_str(&format!("  Heat Conductivity = Real {}\n", fmt_sif(k_scalar)));
            }
            s.push_str(&format!(
                "  Density = Real {}\n  Heat Capacity = Real {}\n",
                fmt_sif(rho),
                fmt_sif(cp)
            ));
        }
        if resolved == ResolvedElmerPhysics::Electrostatics {
            let eps_r = eval_material_prop(name, "相对介电常数 εr", &mat.eps_r, params)?;
            s.push_str(&format!("  Relative Permittivity = Real {}\n", fmt_sif(eps_r)));
        }
        if resolved.uses_current() {
            let sigma = eval_material_prop(name, "电导率 σ", &mat.sigma, params)?;
            let asig = if resolved.uses_heat() {
                eval_temp_coeff(name, "电阻率温度系数 α_σ", &mat.sigma_temp_coeff, params)?
            } else {
                0.0
            };
            if asig.abs() > 0.0 {
                let t_ref_nl = resolve_t_ref()?;
                let dt = format!("({})*(tx-{})", fmt_sif(asig), fmt_sif(t_ref_nl));
                let raw_sig = format!(
                    "{}/(0.5*(50.05+abs(0.95+{dt})-abs(-49.0+{dt})))",
                    fmt_sif(sigma)
                );
                let matc_sig = if sigma / 50.0 >= 1e-18 {
                    raw_sig
                } else {
                    format!("0.5*(({raw_sig})+1e-18+abs(({raw_sig})-1e-18))")
                };
                s.push_str(&format!(
                    "  Electric Conductivity = Variable Temperature\n    Real MATC \"{matc_sig}\"\n"
                ));
            } else {
                s.push_str(&format!("  Electric Conductivity = Real {}\n", fmt_sif(sigma)));
            }
        }
        if resolved.uses_fluid() {
            let mu = eval_material_prop(name, "动力粘度 μ", &mat.mu, params)?;
            let bmu = if resolved.uses_heat() {
                eval_temp_coeff(name, "粘度温度系数 β_μ", &mat.mu_temp_coeff, params)?
            } else {
                0.0
            };
            if bmu.abs() > 0.0 {
                let t_ref_nl = resolve_t_ref()?;
                let ex = format!("-({})*(tx-{})", fmt_sif(bmu), fmt_sif(t_ref_nl));
                let raw_mu = format!(
                    "{}*exp(0.5*(abs({ex}+3.0)-abs({ex}-3.0)))",
                    fmt_sif(mu)
                );
                let matc_mu = if mu * (-3.0_f64).exp() >= 1e-9 {
                    raw_mu
                } else {
                    format!("0.5*(({raw_mu})+1e-9+abs(({raw_mu})-1e-9))")
                };
                s.push_str(&format!(
                    "  Viscosity = Variable Temperature\n    Real MATC \"{matc_mu}\"\n"
                ));
            } else {
                s.push_str(&format!("  Viscosity = Real {}\n", fmt_sif(mu)));
            }
            if !resolved.uses_heat() {
                let rho = eval_material_prop(name, "密度 ρ", &mat.rho, params)?;
                mat_rho.insert(mid, rho);
                s.push_str(&format!("  Density = Real {}\n", fmt_sif(rho)));
            }
        }
        if resolved.uses_solid() {
            let e_val = eval_material_prop(name, "杨氏模量 E", &mat.youngs_modulus, params)?;
            let nu_ast = crate::expr::parse(&mat.poisson_ratio)
                .map_err(|e| format!("材料 '{name}' 泊松比 ν '{}': {e}", mat.poisson_ratio))?;
            if uses_spatial_coords(&nu_ast) {
                return Err(format!("材料 '{name}' 的泊松比 ν 不支持空间坐标表达式"));
            }
            let nu_val = crate::expr::eval_ast(&nu_ast, &mut |k| params.get(k).copied())
                .map_err(|e| format!("材料 '{name}' 泊松比 ν '{}': {e}", mat.poisson_ratio))?;
            if !(nu_val > -0.99 && nu_val < 0.4999 && nu_val.is_finite()) {
                return Err(format!(
                    "材料 '{name}' 泊松比 ν 必须在 (-0.99, 0.4999) 范围内（当前 {nu_val:.4}）"
                ));
            }
            s.push_str(&format!(
                "  Youngs modulus = Real {}\n  Poisson ratio = Real {}\n",
                fmt_sif(e_val),
                fmt_sif(nu_val),
            ));
            if !resolved.uses_heat() {
                let rho = eval_material_prop(name, "密度 ρ", &mat.rho, params)?;
                mat_rho.insert(mid, rho);
                s.push_str(&format!("  Density = Real {}\n", fmt_sif(rho)));
            } else {
                s.push_str(&format_scalar_sif_clause(
                    "Heat Expansion Coefficient",
                    &mat.thermal_expansion,
                    params,
                    None,
                    &format!("材料「{name}」的热膨胀系数 α"),
                )?);
                s.push_str(&format_scalar_sif_clause(
                    "Reference Temperature",
                    &project.physics.solid.ref_temperature,
                    params,
                    None,
                    "无应力参考温度 T_ref",
                )?);
            }
            if project.study.kind == crate::model::StudyKind::FrequencyDomain {
                let alpha_d = crate::expr::eval(&project.study.damping_alpha, params)
                    .map_err(|e| format!("Rayleigh 阻尼 α '{}': {e}", project.study.damping_alpha))?;
                let beta_d = crate::expr::eval(&project.study.damping_beta, params)
                    .map_err(|e| format!("Rayleigh 阻尼 β '{}': {e}", project.study.damping_beta))?;
                if !alpha_d.is_finite() || alpha_d < 0.0 {
                    return Err(format!("Rayleigh 阻尼 α 必须为非负有限数值（当前 {alpha_d}）"));
                }
                if !beta_d.is_finite() || beta_d < 0.0 {
                    return Err(format!("Rayleigh 阻尼 β 必须为非负有限数值（当前 {beta_d}）"));
                }
                if alpha_d > 0.0 || beta_d > 0.0 {
                    s.push_str(&format!(
                        "  Rayleigh Damping = Logical True\n  Rayleigh Damping Alpha = Real {}\n  Rayleigh Damping Beta = Real {}\n",
                        fmt_sif(alpha_d),
                        fmt_sif(beta_d)
                    ));
                }
            }
        }
        s.push_str("End\n\n");
    }
    Ok((mat_ids, mat_rho))
}

pub(super) fn collect_current_source_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    n_domains: usize,
    resolved: ResolvedElmerPhysics,
) -> Result<Vec<Option<String>>, String> {
    let mut clauses: Vec<Option<String>> = vec![None; n_domains];
    if !resolved.uses_current() {
        return Ok(clauses);
    }
    for (idx, slot) in clauses.iter_mut().enumerate() {
        if let Some(cond) = project.physics.current.domain_sources.iter().find(|c| c.domain == idx) {
            let clause = format_scalar_sif_clause(
                "Current Source",
                &cond.expression,
                params,
                None,
                &format!("域 {} 体电流源", idx + 1),
            )?;
            if clause != "  Current Source = Real 0.0\n" {
                *slot = Some(clause);
            }
        }
    }
    Ok(clauses)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sif_body_forces(
    s: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    resolved: ResolvedElmerPhysics,
    mat_rho: &HashMap<usize, f64>,
    current_source_clauses: &[Option<String>],
) -> Result<(), String> {
    let n_domains = mesh.domains.len().max(1);
    for d in 1..=n_domains {
        let mut bf = String::new();
        let rho = mat_rho.get(&domain_material_id(project, mesh, d - 1)).copied().unwrap_or(1.0);
        if resolved == ResolvedElmerPhysics::Electrostatics {
            match project.physics.electro.domain_sources.iter().find(|c| c.domain == d - 1) {
                Some(cond) => bf.push_str(&format_scalar_sif_clause(
                    "Charge Density",
                    &cond.expression,
                    params,
                    None,
                    &format!("域 {d} 体电荷密度"),
                )?),
                None => bf.push_str("  Charge Density = Real 0.0\n"),
            }
        }
        if resolved.uses_current() {
            if resolved.uses_heat() {
                bf.push_str("  Joule Heat = Logical True\n");
            }
            if let Some(clause) = current_source_clauses.get(d - 1).and_then(|c| c.as_ref()) {
                bf.push_str(clause);
            } else if resolved == ResolvedElmerPhysics::ElectricCurrents {
                bf.push_str("  Current Source = Real 0.0\n");
            }
        }
        if resolved.uses_heat() {
            match project.physics.heat.domain_sources.iter().find(|c| c.domain == d - 1) {
                Some(cond) => {
                    let clause = format_scalar_sif_clause(
                        "Heat Source",
                        &cond.expression,
                        params,
                        Some(rho),
                        &format!("域 {d} 热源"),
                    )?;
                    if !resolved.uses_current() || clause != "  Heat Source = Real 0.0\n" {
                        bf.push_str(&clause);
                    }
                }
                None if !resolved.uses_current() => bf.push_str("  Heat Source = Real 0.0\n"),
                None => {}
            }
        }
        if resolved.uses_fluid() {
            let raw = project.domain_condition_expr(PhysicsKind::LaminarFlow, d - 1);
            let parts = crate::fem::split_vec3_expr(raw, &format!("域 {d} 流体体积力"))?;
            for (axis, part) in parts.iter().enumerate() {
                let kw = format!("Flow BodyForce {}", axis + 1);
                let clause = format_scalar_sif_clause(
                    &kw,
                    part,
                    params,
                    Some(rho),
                    &format!("域 {d} 流体体积力分量 {}", axis + 1),
                )?;
                if clause != format!("  {kw} = Real 0.0\n") {
                    bf.push_str(&clause);
                }
            }
        }
        if resolved.uses_solid() {
            let raw = project.domain_condition_expr(PhysicsKind::SolidMechanics, d - 1);
            let parts = crate::fem::split_vec3_expr(raw, &format!("域 {d} 体积力"))?;
            for (axis, part) in parts.iter().enumerate() {
                let kw = format!("Stress Bodyforce {}", axis + 1);
                let clause = format_scalar_sif_clause(
                    &kw,
                    part,
                    params,
                    None,
                    &format!("域 {d} 体积力分量 {}", axis + 1),
                )?;
                if clause != format!("  {kw} = Real 0.0\n") {
                    bf.push_str(&clause);
                }
            }
        }
        s.push_str(&format!("Body Force {d}\n{bf}End\n\n"));
    }
    Ok(())
}

pub(super) fn emit_sif_solvers(
    s: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    resolved: ResolvedElmerPhysics,
    time: &ElmerTimeMode,
    harmonic_freqs: Option<&[f64]>,
    has_mortar: bool,
    options: &ElmerExportOptions,
) -> Result<(), String> {
    if let Some(tol) = options.nonlinear_tol {
        if !tol.is_finite() || tol <= 0.0 {
            return Err(format!(
                "Elmer 非线性收敛容差必须为大于 0 的有限数值（当前为 {tol}）"
            ));
        }
    }
    if let Some(max_iter) = options.nonlinear_max_iter {
        if max_iter == 0 {
            return Err("Elmer 非线性最大迭代次数必须至少为 1".to_owned());
        }
    }
    let kw_check = validate_additional_elmer_keywords_with_options(
        &options.additional_keywords,
        options.linear_solver,
        options.mpi_procs,
        options.newton_line_search,
    );
    if !kw_check.is_ok() {
        return Err(format!(
            "附加 Elmer 求解器关键字校验失败：\n{}",
            kw_check.errors.join("\n")
        ));
    }
    let abort_not_converged = options.abort_not_converged;
    let binary_vtu = options.binary_vtu;
    let result_solver_id = match resolved {
        ResolvedElmerPhysics::JouleHeating
        | ResolvedElmerPhysics::ThermalStress
        | ResolvedElmerPhysics::ConjugateHeatTransfer => 3,
        ResolvedElmerPhysics::ElectroThermalStress => 4,
        _ => 2,
    };
    let harmonic_complex_extra = if project.study.kind == crate::model::StudyKind::FrequencyDomain
        && resolved.uses_solid()
    {
        "  Eigen Vector Component = String \"complex\"\n"
    } else {
        ""
    };
    let (ascii_out, binary_out) = if binary_vtu {
        ("False", "True")
    } else {
        ("True", "False")
    };
    s.push_str(&format!(
        "Solver {result_solver_id}\n  Exec Solver = After Saving\n  Equation = ResultOutput\n  Procedure = \"ResultOutputSolve\" \"ResultOutputSolver\"\n  Output File Name = case\n  Output Format = Vtu\n  Ascii Output = Logical {ascii_out}\n  Binary Output = Logical {binary_out}\n  Single Precision = Logical False\n{harmonic_complex_extra}End\n\n"
    ));
    let es_extra = "  Calculate Electric Field = Logical True\n  Calculate Electric Flux = Logical True\n  Calculate Electric Energy = Logical True\n";
    let ec_extra = "  Calculate Volume Current = Logical True\n  Calculate Joule Heating = Logical True\n";
    let mut stress_extra = "  Calculate Stresses = Logical True\n".to_owned();
    let is_eigen = project.study.kind == crate::model::StudyKind::Eigenfrequency;
    if is_eigen && resolved.uses_solid() {
        let n_modes = project.study.eigen_modes.clamp(1, 20);
        stress_extra.push_str(&format!(
            "  Eigen Analysis = Logical True\n  Eigen System Values = Integer {n_modes}\n  Eigen System Select = Smallest Magnitude\n"
        ));
        let raw_shift = project.study.eigen_shift_hz.trim();
        let shift_expr = if raw_shift.is_empty() { "0.0" } else { raw_shift };
        let shift_ast = crate::expr::parse(shift_expr)
            .map_err(|e| format!("特征频率移位基准 f0 表达式解析失败: {e}"))?;
        if uses_spatial_coords(&shift_ast) {
            return Err("特征频率移位基准 f0 不支持空间坐标表达式".to_owned());
        }
        let shift_hz = crate::expr::eval(shift_expr, params)
            .map_err(|e| format!("特征频率移位基准 f0 表达式求值失败: {e}"))?;
        if !shift_hz.is_finite() || shift_hz < 0.0 {
            return Err(format!(
                "特征频率移位基准 f0 必须为非负有限数值（当前为 {shift_hz}）"
            ));
        }
        if shift_hz > 0.0 {
            let sigma = (2.0 * std::f64::consts::PI * shift_hz).powi(2);
            stress_extra.push_str(&format!("  Eigen System Shift = Real {}\n", fmt_sif(sigma)));
        }
    } else if project.study.kind == crate::model::StudyKind::FrequencyDomain && resolved.uses_solid() {
        let owned_freqs;
        let freqs = match harmonic_freqs {
            Some(f) => f,
            None => {
                owned_freqs = parse_elmer_frequency_sweep(project, params)?;
                &owned_freqs
            }
        };
        let fmt_freq = |f: f64| -> String {
            let s = format!("{f}");
            if s.contains('.') || s.contains('e') || s.contains('E') {
                s
            } else {
                format!("{s}.0")
            }
        };
        if freqs.len() == 1 {
            stress_extra.push_str(&format!(
                "  Harmonic Analysis = Logical True\n  Frequency = Real {}\n",
                fmt_freq(freqs[0])
            ));
        } else {
            stress_extra.push_str("  Harmonic Analysis = Logical True\n  Frequency = Variable Time\n    Real\n");
            for (idx, &f_hz) in freqs.iter().enumerate() {
                stress_extra.push_str(&format!("      {}.0 {}\n", idx + 1, fmt_freq(f_hz)));
            }
            stress_extra.push_str("    End\n");
        }
    } else if time.is_transient() && resolved.uses_solid() {
        stress_extra.push_str("  Quasi Stationary = Logical True\n");
    }
    let mut flow_extra = "  Stabilize = Logical True\n".to_owned();
    if options.nonlinear_max_iter.is_none() {
        flow_extra.push_str("  Nonlinear System Max Iterations = Integer 25\n");
    }
    if options.nonlinear_tol.is_none() {
        flow_extra.push_str("  Nonlinear System Convergence Tolerance = Real 1.0e-5\n");
    }
    let flow_extra = flow_extra.as_str();
    let se = stress_extra.as_str();
    let specs: Vec<(u32, &str, &str, &str, &str, u8, &str)> = match resolved {
        ResolvedElmerPhysics::HeatTransfer => vec![(1, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, "")],
        ResolvedElmerPhysics::Electrostatics => vec![(1, "Electrostatics", "StatElecSolve", "StatElecSolver", "Potential", 1, es_extra)],
        ResolvedElmerPhysics::ElectricCurrents => vec![(1, "Static Current", "StatCurrentSolve", "StatCurrentSolver", "Potential", 1, ec_extra)],
        ResolvedElmerPhysics::JouleHeating => vec![
            (1, "Static Current", "StatCurrentSolve", "StatCurrentSolver", "Potential", 1, ec_extra),
            (2, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, ""),
        ],
        ResolvedElmerPhysics::SolidMechanics => vec![(1, "Linear elasticity", "StressSolve", "StressSolver", "-dofs 3 Displacement", 3, se)],
        ResolvedElmerPhysics::ThermalStress => vec![
            (1, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, ""),
            (2, "Linear elasticity", "StressSolve", "StressSolver", "-dofs 3 Displacement", 3, se),
        ],
        ResolvedElmerPhysics::ElectroThermalStress => vec![
            (1, "Static Current", "StatCurrentSolve", "StatCurrentSolver", "Potential", 1, ec_extra),
            (2, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, ""),
            (3, "Linear elasticity", "StressSolve", "StressSolver", "-dofs 3 Displacement", 3, se),
        ],
        ResolvedElmerPhysics::LaminarFlow => vec![
            (1, "Navier-Stokes", "FlowSolve", "FlowSolver", "Flow Solution[Velocity:3 Pressure:1]", 4, flow_extra),
        ],
        ResolvedElmerPhysics::ConjugateHeatTransfer => vec![
            (1, "Navier-Stokes", "FlowSolve", "FlowSolver", "Flow Solution[Velocity:3 Pressure:1]", 4, flow_extra),
            (2, "Heat", "HeatSolve", "HeatSolver", "Temperature", 1, ""),
        ],
    };
    for (id, eq, module, proc_name, var, dofs, extra) in specs {
        emit_linear_solver_block(
            s,
            id,
            eq,
            module,
            proc_name,
            var,
            dofs,
            extra,
            has_mortar,
            abort_not_converged,
            options.linear_solver,
            options.mpi_procs,
            options.newton_line_search,
            options.nonlinear_tol,
            options.nonlinear_max_iter,
            &kw_check.valid_lines,
        );
    }
    Ok(())
}

pub(super) fn boundary_axis_aligned_normal(
    mesh: &MeshData,
    face_normals: &[Option<glam::DVec3>],
    boundary_id: u32,
) -> Option<usize> {
    let mut axis_found: Option<usize> = None;
    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        if face.boundary_id != boundary_id {
            continue;
        }
        let nrm = face_normals.get(fi).copied().flatten()?;
        let abs_n = [nrm.x.abs(), nrm.y.abs(), nrm.z.abs()];
        let (ax, _) = abs_n.iter().enumerate().find(|(_, &v)| v > 1.0 - 1e-5)?;
        match axis_found {
            None => axis_found = Some(ax),
            Some(prev) if prev == ax => {}
            Some(_) => return None,
        }
    }
    axis_found
}

pub(super) fn format_solid_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    face_normals: &[Option<glam::DVec3>],
    boundary_id: u32,
) -> Result<(String, bool), String> {
    let mut disp_clauses: [Option<String>; 3] = [None, None, None];
    let mut load_exprs: [Vec<&str>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut oblique_roller = false;
    let mut has_constraint = false;

    for bc in &project.physics.solid.boundaries {
        if bc.boundary != boundary_id {
            continue;
        }
        match bc.kind {
            SolidBcKind::FixedConstraint => {
                has_constraint = true;
                for (axis, slot) in disp_clauses.iter_mut().enumerate() {
                    let c = format!("  Displacement {} = Real 0.0\n", axis + 1);
                    if let Some(prev) = slot.as_ref() {
                        if prev != &c {
                            return Err(format!("边界 {boundary_id} 位移分量 {} 存在冲突约束", axis + 1));
                        }
                    } else {
                        *slot = Some(c);
                    }
                }
            }
            SolidBcKind::PrescribedDisplacement => {
                for axis in 0..3 {
                    if !bc.mask[axis] {
                        continue;
                    }
                    has_constraint = true;
                    let kw = format!("Displacement {}", axis + 1);
                    let c = format_scalar_sif_clause(
                        &kw,
                        &bc.values[axis],
                        params,
                        None,
                        &format!("边界 {boundary_id} 位移分量 {}", axis + 1),
                    )?;
                    if let Some(prev) = disp_clauses[axis].as_ref() {
                        if prev != &c {
                            return Err(format!("边界 {boundary_id} 位移分量 {} 存在冲突约束", axis + 1));
                        }
                    } else {
                        disp_clauses[axis] = Some(c);
                    }
                }
            }
            SolidBcKind::BoundaryLoad => {
                for axis in 0..3 {
                    load_exprs[axis].push(bc.values[axis].as_str());
                }
            }
            SolidBcKind::Roller => {
                has_constraint = true;
                if let Some(axis) = boundary_axis_aligned_normal(mesh, face_normals, boundary_id) {
                    let c = format!("  Displacement {} = Real 0.0\n", axis + 1);
                    if let Some(prev) = disp_clauses[axis].as_ref() {
                        if prev != &c {
                            return Err(format!("边界 {boundary_id} 辊支承与位移分量 {} 约束冲突", axis + 1));
                        }
                    } else {
                        disp_clauses[axis] = Some(c);
                    }
                } else {
                    oblique_roller = true;
                }
            }
        }
    }

    let has_cartesian_disp = disp_clauses.iter().any(|c| c.is_some());
    let mut clauses = String::new();
    if oblique_roller {
        if has_cartesian_disp {
            return Err(format!(
                "边界 {boundary_id} 同时包含非轴对齐辊支承与笛卡尔指定位移/固定约束，Elmer 无法在同一边界混用两种位移基底"
            ));
        }
        clauses.push_str("  Normal-Tangential Displacement = Logical True\n  Displacement 1 = Real 0.0\n");
    } else {
        for c in disp_clauses.into_iter().flatten() {
            clauses.push_str(&c);
        }
    }
    for (axis, exprs) in load_exprs.iter().enumerate() {
        if exprs.is_empty() {
            continue;
        }
        let kw = format!("Force {}", axis + 1);
        let clause = format_summed_scalar_sif_clause(
            &kw,
            exprs,
            params,
            &format!("边界 {boundary_id} 载荷分量 {}", axis + 1),
        )?;
        if clause != format!("  {kw} = Real 0.0\n") {
            clauses.push_str(&clause);
        }
    }
    Ok((clauses, has_constraint))
}

pub(super) fn format_fluid_bc_clauses(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    face_normals: &[Option<glam::DVec3>],
    boundary_id: u32,
) -> Result<String, String> {
    let mut clauses = String::new();
    for bc in &project.physics.fluid.boundaries {
        if bc.boundary != boundary_id {
            continue;
        }
        match bc.kind {
            FluidBcKind::Wall => {
                clauses.push_str("  Noslip wall BC = Logical True\n");
            }
            FluidBcKind::Inlet => {
                for axis in 0..3 {
                    let kw = format!("Velocity {}", axis + 1);
                    clauses.push_str(&format_scalar_sif_clause(
                        &kw,
                        &bc.velocity[axis],
                        params,
                        None,
                        &format!("边界 {boundary_id} 入口速度分量 {}", axis + 1),
                    )?);
                }
            }
            FluidBcKind::Outlet => {
                clauses.push_str(&format_scalar_sif_clause(
                    "Pressure",
                    &bc.pressure,
                    params,
                    None,
                    &format!("边界 {boundary_id} 出口压力"),
                )?);
            }
            FluidBcKind::Symmetry => {
                if let Some(axis) = boundary_axis_aligned_normal(mesh, face_normals, boundary_id) {
                    clauses.push_str(&format!("  Velocity {} = Real 0.0\n", axis + 1));
                } else {
                    clauses.push_str("  Normal-Tangential Velocity = Logical True\n  Velocity 1 = Real 0.0\n");
                }
            }
        }
    }
    if clauses.is_empty() {
        clauses.push_str("  Noslip wall BC = Logical True\n");
    }
    Ok(clauses)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sif_boundaries_and_mortar(
    s: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    mortar_plan: &ElmerMortarPlan,
    options: &ElmerExportOptions,
    resolved: ResolvedElmerPhysics,
) -> Result<(), String> {
    let remaining_bnds: std::collections::HashSet<u32> =
        mortar_plan.face_boundary_ids.iter().copied().collect();
    let mut has_electro_dirichlet = false;
    let mut bc_no = 1u32;
    let face_normals = if resolved.uses_solid() || resolved.uses_fluid() {
        boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces)
    } else {
        Vec::new()
    };
    let mut seen: Vec<u32> = Vec::new();
    for b in &mesh.boundaries {
        if seen.contains(&b.id) || !remaining_bnds.contains(&b.id) {
            continue;
        }
        seen.push(b.id);
        let mut clauses = String::new();
        if resolved == ResolvedElmerPhysics::Electrostatics {
            let (e_clauses, is_dirichlet) = format_electro_bc_clauses(project, params, b.id)?;
            has_electro_dirichlet |= is_dirichlet;
            clauses.push_str(&e_clauses);
        } else if resolved.uses_current() {
            let (c_clauses, is_dirichlet) = format_current_bc_clauses(project, params, b.id)?;
            has_electro_dirichlet |= is_dirichlet;
            clauses.push_str(&c_clauses);
        }
        if resolved.uses_heat() {
            clauses.push_str(&format_heat_bc_clauses(project, params, mesh, b.id)?);
        }
        if resolved.uses_solid() {
            let (s_clauses, _) = format_solid_bc_clauses(project, params, mesh, &face_normals, b.id)?;
            clauses.push_str(&s_clauses);
        }
        if resolved.uses_fluid() {
            clauses.push_str(&format_fluid_bc_clauses(project, params, mesh, &face_normals, b.id)?);
        }
        let safe_bname = sanitize_sif_quoted_name(&b.name, &format!("Boundary {}", b.id));
        s.push_str(&format!(
            "Boundary Condition {bc_no}\n  Name = \"{safe_bname}\"\n  Target Boundaries(1) = {}\n{clauses}End\n\n",
            b.id
        ));
        bc_no += 1;
    }
    if resolved.uses_electro() && !has_electro_dirichlet {
        return Err(
            "静电场/静电流场/焦耳热模式至少需要在一个有效边界上设置接地或固定电势条件，否则电势无唯一解"
                .to_owned(),
        );
    }
    validate_elmer_export_constraints(project, params, mesh, resolved, mortar_plan, &remaining_bnds, &options.time)?;
    for &(pair_id, src_bid, dst_bid) in &mortar_plan.pairs {
        let dest_bc_no = bc_no;
        s.push_str(&format!(
            "Boundary Condition {dest_bc_no}\n  Name = \"ap{pair_id} destination\"\n  Target Boundaries(1) = {dst_bid}\nEnd\n\n"
        ));
        bc_no += 1;
        let src_bc_no = bc_no;
        s.push_str(&format!(
            "Boundary Condition {src_bc_no}\n  Name = \"ap{pair_id} source\"\n  Target Boundaries(1) = {src_bid}\n  Mortar BC = Integer {dest_bc_no}\nEnd\n\n"
        ));
        bc_no += 1;
    }
    Ok(())
}

pub(super) fn build_sif_with_plan(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    mortar_plan: &ElmerMortarPlan,
    options: &ElmerExportOptions,
    resolved: ResolvedElmerPhysics,
) -> Result<String, String> {
    let (init_temp_clause, init_pot_clause) =
        build_sif_initial_clauses(project, params, options, resolved)?;

    let harmonic_freqs = if project.study.kind == crate::model::StudyKind::FrequencyDomain
        && resolved.uses_solid()
    {
        Some(parse_elmer_frequency_sweep(project, params)?)
    } else {
        None
    };

    let mut s = String::with_capacity(4096);
    emit_sif_simulation_and_constants(
        &mut s,
        options,
        resolved,
        harmonic_freqs.as_deref().map(<[f64]>::len),
    );
    let (mat_ids, mat_rho) = emit_sif_materials(&mut s, project, params, mesh, resolved)?;

    let n_domains = mesh.domains.len().max(1);
    let fd = &project.physics.fluid.fluid_domains;
    let domain_is_fluid = |dom_idx: usize| fd.is_empty() || fd.contains(&dom_idx);
    let has_mixed_fluid_solid = resolved.uses_fluid()
        && !fd.is_empty()
        && (0..n_domains).any(|d| !domain_is_fluid(d));
    if resolved == ResolvedElmerPhysics::LaminarFlow && has_mixed_fluid_solid {
        return Err("Elmer 外部层流导出不支持包含非流体域（请清空流体域过滤、改用共轭传热模式或使用内置求解器）。".to_owned());
    }
    let current_source_clauses = collect_current_source_clauses(project, params, n_domains, resolved)?;
    let has_body_force = resolved != ResolvedElmerPhysics::ElectricCurrents
        || current_source_clauses.iter().any(|c| c.is_some());
    for d in 1..=n_domains {
        let name = mesh.domains.get(d - 1).map(|x| x.name.as_str()).unwrap_or("body");
        let bf_line = if has_body_force { format!("  Body Force = {d}\n") } else { String::new() };
        let mid = domain_material_id(project, mesh, d - 1);
        let mat_no = mat_ids.iter().position(|m| *m == mid).unwrap_or(0) + 1;
        let eq_no = if resolved == ResolvedElmerPhysics::ConjugateHeatTransfer && has_mixed_fluid_solid && !domain_is_fluid(d - 1) {
            2
        } else {
            1
        };
        let safe_body_name = sanitize_sif_quoted_name(name, &format!("Body {d}"));
        s.push_str(&format!(
            "Body {d}\n  Name = \"{safe_body_name}\"\n  Target Bodies(1) = {d}\n  Equation = {eq_no}\n{bf_line}  Initial Condition = {d}\n  Material = {mat_no}\nEnd\n\n"
        ));
    }

    let eq_block = match resolved {
        ResolvedElmerPhysics::HeatTransfer => "Equation 1\n  Name = \"Heat Equation\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::Electrostatics => "Equation 1\n  Name = \"Electrostatics\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::ElectricCurrents => "Equation 1\n  Name = \"Static Current\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::JouleHeating => "Equation 1\n  Name = \"Joule Heating\"\n  Active Solvers(2) = 1 2\nEnd\n\n",
        ResolvedElmerPhysics::SolidMechanics => "Equation 1\n  Name = \"Linear Elasticity\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::ThermalStress => "Equation 1\n  Name = \"Thermal Stress\"\n  Active Solvers(2) = 1 2\nEnd\n\n",
        ResolvedElmerPhysics::ElectroThermalStress => "Equation 1\n  Name = \"Electro-Thermal Stress\"\n  Active Solvers(3) = 1 2 3\nEnd\n\n",
        ResolvedElmerPhysics::LaminarFlow => "Equation 1\n  Name = \"Navier-Stokes\"\n  Active Solvers(1) = 1\nEnd\n\n",
        ResolvedElmerPhysics::ConjugateHeatTransfer if has_mixed_fluid_solid => {
            "Equation 1\n  Name = \"Conjugate Heat Transfer (Fluid)\"\n  Active Solvers(2) = 1 2\n  Convection = Computed\nEnd\n\nEquation 2\n  Name = \"Solid Heat Conduction\"\n  Active Solvers(1) = 2\nEnd\n\n"
        }
        ResolvedElmerPhysics::ConjugateHeatTransfer => "Equation 1\n  Name = \"Conjugate Heat Transfer\"\n  Active Solvers(2) = 1 2\n  Convection = Computed\nEnd\n\n",
    };
    s.push_str(eq_block);

    if has_body_force {
        emit_sif_body_forces(&mut s, project, params, mesh, resolved, &mat_rho, &current_source_clauses)?;
    }

    for d in 1..=n_domains {
        s.push_str(&format!("Initial Condition {d}\n"));
        if resolved.uses_electro() {
            s.push_str(&init_pot_clause);
        }
        if resolved.uses_heat() {
            s.push_str(&init_temp_clause);
        }
        s.push_str("End\n\n");
    }

    emit_sif_solvers(
        &mut s,
        project,
        params,
        resolved,
        &options.time,
        harmonic_freqs.as_deref(),
        !mortar_plan.pairs.is_empty(),
        options,
    )?;
    emit_sif_boundaries_and_mortar(&mut s, project, params, mesh, mortar_plan, options, resolved)?;
    Ok(s)
}

