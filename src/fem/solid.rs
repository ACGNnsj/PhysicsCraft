//! 3D Linear Elastic Solid Mechanics, Thermo-Mechanical Coupling, and Eigenfrequency Solver.

use super::*;

// ---------------------------------------------------------------------------
// 3D Linear Elastic Solid Mechanics (P1 Tetrahedra, 3 DOFs/node)
// ---------------------------------------------------------------------------

pub(crate) fn split_vec3_expr<'a>(raw: &'a str, label: &str) -> Result<[&'a str; 3], String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return Ok(["0", "0", "0"]);
    }
    let mut parts = Vec::with_capacity(3);
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(trimmed[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(trimmed[start..].trim());
    if parts.len() != 3 || parts.iter().any(|s| s.is_empty()) {
        return Err(format!(
            "{label} 格式应为逗号分隔的三维分量 \"fx, fy, fz\"（当前为 '{raw}'）"
        ));
    }
    Ok([parts[0], parts[1], parts[2]])
}

pub(super) fn parse_vec3_expr(raw: &str, label: &str) -> Result<[Expr; 3], String> {
    let parts = split_vec3_expr(raw, label)?;
    Ok([
        expr::parse(parts[0]).map_err(|e| format!("{label} X 分量 '{}': {e}", parts[0]))?,
        expr::parse(parts[1]).map_err(|e| format!("{label} Y 分量 '{}': {e}", parts[1]))?,
        expr::parse(parts[2]).map_err(|e| format!("{label} Z 分量 '{}': {e}", parts[2]))?,
    ])
}

pub(crate) fn lame_elasticity_matrix(e: f64, nu: f64) -> Result<[[f64; 6]; 6], String> {
    if !(e > 0.0 && e.is_finite()) {
        return Err(format!("杨氏模量 E 必须为正有限数（当前 {e:.3e} Pa）"));
    }
    if !(nu > -0.99 && nu < 0.4999 && nu.is_finite()) {
        return Err(format!("泊松比 ν 必须在 (-0.99, 0.4999) 范围内（当前 {nu:.4}）"));
    }
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e / (2.0 * (1.0 + nu));
    let c11 = lam + 2.0 * mu;
    let mut d = [[0.0f64; 6]; 6];
    d[0][0] = c11;
    d[1][1] = c11;
    d[2][2] = c11;
    d[0][1] = lam;
    d[0][2] = lam;
    d[1][0] = lam;
    d[1][2] = lam;
    d[2][0] = lam;
    d[2][1] = lam;
    d[3][3] = mu;
    d[4][4] = mu;
    d[5][5] = mu;
    Ok(d)
}

pub(super) fn tet_shape_grads(pts: [DVec3; 4]) -> Option<(f64, [DVec3; 4])> {
    let e1 = pts[1] - pts[0];
    let e2 = pts[2] - pts[0];
    let e3 = pts[3] - pts[0];
    let det = glam::DMat3::from_cols(e1, e2, e3).determinant();
    let vol = det.abs() / 6.0;
    if !(vol > 1e-24 && vol.is_finite()) {
        return None;
    }
    let inv_t = glam::DMat3::from_cols(e1, e2, e3).inverse().transpose();
    let g1 = inv_t.x_axis;
    let g2 = inv_t.y_axis;
    let g3 = inv_t.z_axis;
    let g0 = -(g1 + g2 + g3);
    Some((vol, [g0, g1, g2, g3]))
}

pub(super) fn dominant_axis_index(n: DVec3) -> usize {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if ax >= ay && ax >= az {
        0
    } else if ay >= az {
        1
    } else {
        2
    }
}

pub(super) fn tet_b_matrix(grads: &[DVec3; 4]) -> [[f64; 12]; 6] {
    let mut b = [[0.0f64; 12]; 6];
    for (a, g) in grads.iter().enumerate() {
        let c = 3 * a;
        b[0][c] = g.x;
        b[1][c + 1] = g.y;
        b[2][c + 2] = g.z;
        b[3][c] = g.y;
        b[3][c + 1] = g.x;
        b[4][c + 1] = g.z;
        b[4][c + 2] = g.y;
        b[5][c] = g.z;
        b[5][c + 2] = g.x;
    }
    b
}

pub(super) fn tet_elasticity_ke(grads: &[DVec3; 4], d_mat: &[[f64; 6]; 6], vol: f64) -> [[f64; 12]; 12] {
    let b = tet_b_matrix(grads);
    let mut db = [[0.0f64; 12]; 6];
    for i in 0..6 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..6 {
                s += d_mat[i][k] * b[k][j];
            }
            db[i][j] = s;
        }
    }
    let mut ke = [[0.0f64; 12]; 12];
    for i in 0..12 {
        for j in i..12 {
            let mut s = 0.0;
            for k in 0..6 {
                s += b[k][i] * db[k][j];
            }
            let val = s * vol;
            ke[i][j] = val;
            ke[j][i] = val;
        }
    }
    ke
}

pub(crate) fn parse_solid_materials(project: &Project) -> Result<Vec<(Expr, Expr)>, String> {
    let mut out = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let e_expr = expr::parse(&mat.youngs_modulus)
            .map_err(|e| format!("材料 '{}' 杨氏模量 E '{}': {e}", mat.name, mat.youngs_modulus))?;
        let nu_expr = expr::parse(&mat.poisson_ratio)
            .map_err(|e| format!("材料 '{}' 泊松比 ν '{}': {e}", mat.name, mat.poisson_ratio))?;
        out.push((e_expr, nu_expr));
    }
    if out.is_empty() {
        return Err("至少需要定义一个材料以求解固体力学".to_owned());
    }
    Ok(out)
}

pub(super) fn eval_solid_body_loads(
    project: &Project,
    features: &[ResolvedFeature],
) -> Result<Vec<[Expr; 3]>, String> {
    let mut dom_loads = Vec::with_capacity(features.len());
    for d in 0..features.len() {
        let raw = project.domain_condition_expr(PhysicsKind::SolidMechanics, d);
        dom_loads.push(parse_vec3_expr(raw, &format!("域 #{} 体积力", d + 1))?);
    }
    Ok(dom_loads)
}

pub(super) struct SolidAssembly {
    pub(super) triplets: Vec<(u32, u32, f64)>,
    pub(super) rhs: Vec<f64>,
    pub(super) is_dirichlet: Vec<bool>,
    pub(super) dir_value: Vec<f64>,
    pub(super) oblique_rollers: Vec<(u32, DVec3)>,
    pub(super) coupled_edges: Vec<(u32, u32)>,
}

pub(crate) fn eval_tet_elasticity(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    params: &HashMap<String, f64>,
    ti: usize,
    centroid: DVec3,
) -> Result<(f64, [[f64; 6]; 6]), String> {
    eval_tet_elasticity_with_formulation(
        SolidFormulation::Full3D,
        mesh,
        features,
        mat_exprs,
        params,
        ti,
        centroid,
    )
}

pub(crate) fn eval_tet_elasticity_with_formulation(
    formulation: SolidFormulation,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    params: &HashMap<String, f64>,
    ti: usize,
    centroid: DVec3,
) -> Result<(f64, [[f64; 6]; 6]), String> {
    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
    let mat_idx = features
        .get(dom)
        .map(|f| f.material)
        .unwrap_or(0)
        .min(mat_exprs.len() - 1);
    let e_val = eval_spatial(&mat_exprs[mat_idx].0, params, centroid)
        .map_err(|e| format!("杨氏模量求值失败: {e}"))?;
    let nu_val = eval_spatial(&mat_exprs[mat_idx].1, params, centroid)
        .map_err(|e| format!("泊松比求值失败: {e}"))?;
    let d_mat = solid_2d::elasticity_matrix_for_formulation(formulation, e_val, nu_val)?;
    Ok((e_val, d_mat))
}

pub(crate) fn parse_solid_cte(project: &Project) -> Result<Vec<Expr>, String> {
    let mut out = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let a = expr::parse(&mat.thermal_expansion)
            .map_err(|e| format!("材料 '{}' 热膨胀系数 α '{}': {e}", mat.name, mat.thermal_expansion))?;
        out.push(a);
    }
    if out.is_empty() {
        return Err("至少需要定义一个材料以求解热应力".to_owned());
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_tet_thermal_strain(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    alpha_exprs: &[Expr],
    params: &HashMap<String, f64>,
    ti: usize,
    tet: [u32; 4],
    centroid: DVec3,
    temp: &[f64],
    t_ref: f64,
) -> Result<f64, String> {
    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
    let mat_idx = features
        .get(dom)
        .map(|f| f.material)
        .unwrap_or(0)
        .min(alpha_exprs.len() - 1);
    let alpha = eval_spatial(&alpha_exprs[mat_idx], params, centroid)
        .map_err(|e| format!("热膨胀系数 α 求值失败: {e}"))?;
    if !alpha.is_finite() {
        return Err(format!("热膨胀系数 α 必须为有限数值（当前 {alpha}）"));
    }
    let t_e = 0.25 * (temp[tet[0] as usize] + temp[tet[1] as usize] + temp[tet[2] as usize] + temp[tet[3] as usize]);
    Ok(alpha * (t_e - t_ref))
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_solid_volume(
    formulation: SolidFormulation,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    dom_loads: &[[Expr; 3]],
    thermal: Option<(&[f64], f64, &[Expr])>,
    params: &HashMap<String, f64>,
    cancel: &AtomicBool,
) -> Result<(Vec<(u32, u32, f64)>, Vec<f64>, Vec<f64>), String> {
    let n = mesh.nodes.len();
    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 144);
    let mut rhs = vec![0.0f64; 3 * n];
    let mut dom_e = vec![0.0f64; features.len().max(1)];

    for (ti, tet) in mesh.tets.iter().enumerate() {
        if ti % 2048 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let p0 = mesh.node_vec(tet[0]);
        let p1 = mesh.node_vec(tet[1]);
        let p2 = mesh.node_vec(tet[2]);
        let p3 = mesh.node_vec(tet[3]);
        let j = glam::DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
        let det = j.determinant();
        let vol = det.abs() / 6.0;
        if vol < 1e-24 || !vol.is_finite() {
            continue;
        }
        let inv_t = j.inverse().transpose();
        let g1 = inv_t.x_axis;
        let g2 = inv_t.y_axis;
        let g3 = inv_t.z_axis;
        let g0 = -(g1 + g2 + g3);
        let grads = [g0, g1, g2, g3];

        let centroid = (p0 + p1 + p2 + p3) * 0.25;
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        let (e_val, d_mat) = eval_tet_elasticity_with_formulation(
            formulation,
            mesh,
            features,
            mat_exprs,
            params,
            ti,
            centroid,
        )?;
        if let Some(slot) = dom_e.get_mut(dom) {
            *slot = slot.max(e_val);
        }

        let mut fvec = [0.0f64; 3];
        if let Some(load_exprs) = dom_loads.get(dom) {
            for c in 0..3 {
                fvec[c] = eval_spatial(&load_exprs[c], params, centroid)
                    .map_err(|e| format!("域 #{} 体积力求值失败: {e}", dom + 1))?;
            }
        }
        let eps_th = if let Some((temp, t_ref, alpha_exprs)) = thermal {
            eval_tet_thermal_strain(mesh, features, alpha_exprs, params, ti, *tet, centroid, temp, t_ref)?
        } else {
            0.0
        };

        let dofs: [u32; 12] = [
            tet[0] * 3, tet[0] * 3 + 1, tet[0] * 3 + 2,
            tet[1] * 3, tet[1] * 3 + 1, tet[1] * 3 + 2,
            tet[2] * 3, tet[2] * 3 + 1, tet[2] * 3 + 2,
            tet[3] * 3, tet[3] * 3 + 1, tet[3] * 3 + 2,
        ];

        if formulation == SolidFormulation::Axisymmetric2D {
            let (ke, fe) = solid_2d::tet_axisymmetric_ke_and_loads(
                [p0, p1, p2, p3],
                &grads,
                &d_mat,
                vol,
                fvec,
                eps_th,
            )?;
            for a in 0..12 {
                if fe[a] != 0.0 {
                    rhs[dofs[a] as usize] += fe[a];
                }
                for b in 0..12 {
                    let v = ke[a][b];
                    if v != 0.0 {
                        triplets.push((dofs[a], dofs[b], v));
                    }
                }
            }
        } else {
            let ke = tet_elasticity_ke(&grads, &d_mat, vol);
            for a in 0..12 {
                for b in 0..12 {
                    let v = ke[a][b];
                    if v != 0.0 {
                        triplets.push((dofs[a], dofs[b], v));
                    }
                }
            }
            if dom_loads.get(dom).is_some() {
                for &ni in tet {
                    for (c, &fc) in fvec.iter().enumerate() {
                        rhs[ni as usize * 3 + c] += 0.25 * vol * fc;
                    }
                }
            }
            if eps_th != 0.0 {
                let sigma_th_iso = (d_mat[0][0] + d_mat[0][1] + d_mat[0][2]) * eps_th;
                if sigma_th_iso != 0.0 {
                    for (a, &ni) in tet.iter().enumerate() {
                        let g = grads[a];
                        let base = ni as usize * 3;
                        rhs[base] += vol * sigma_th_iso * g.x;
                        rhs[base + 1] += vol * sigma_th_iso * g.y;
                        if formulation != SolidFormulation::PlaneStress {
                            rhs[base + 2] += vol * sigma_th_iso * g.z;
                        }
                    }
                }
            }
        }
    }
    Ok((triplets, rhs, dom_e))
}

pub(super) enum ParsedSolidBc {
    Fixed,
    Prescribed([Option<Expr>; 3]),
    Load([Expr; 3]),
    Roller,
}

pub(super) fn assign_solid_dirichlet(
    is_dirichlet: &mut [bool],
    dir_value: &mut [f64],
    node: u32,
    axis: usize,
    value: f64,
    label: &str,
) -> Result<(), String> {
    if !value.is_finite() {
        return Err(format!("节点 #{node} 的位移约束非有限数值（{label}）"));
    }
    let dof = node as usize * 3 + axis;
    if is_dirichlet[dof] {
        let prev = dir_value[dof];
        let tol = 1e-9 * (1.0 + prev.abs().max(value.abs()));
        if (prev - value).abs() > tol {
            let ax = ["X", "Y", "Z"][axis];
            return Err(format!(
                "节点 #{node} 的 {ax} 位移约束冲突（{label}）：已指定 {prev:.4e} 与新值 {value:.4e} 不一致"
            ));
        }
        return Ok(());
    }
    is_dirichlet[dof] = true;
    dir_value[dof] = value;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_solid_bcs(
    project: &Project,
    mesh: &MeshData,
    params: &HashMap<String, f64>,
    dom_e: &[f64],
    triplets: &mut Vec<(u32, u32, f64)>,
    rhs: &mut [f64],
    is_dirichlet: &mut [bool],
    dir_value: &mut [f64],
) -> Result<Vec<(u32, DVec3)>, String> {
    let axes = ["X", "Y", "Z"];
    let mut parsed_bcs: HashMap<u32, Vec<ParsedSolidBc>> = HashMap::new();
    for bc in &project.physics.solid.boundaries {
        let parsed = match bc.kind {
            SolidBcKind::FixedConstraint => ParsedSolidBc::Fixed,
            SolidBcKind::Roller => ParsedSolidBc::Roller,
            SolidBcKind::PrescribedDisplacement => {
                let mut arr: [Option<Expr>; 3] = [None, None, None];
                for c in 0..3 {
                    if bc.mask[c] {
                        arr[c] = Some(expr::parse(&bc.values[c]).map_err(|e| {
                            format!("固体力学边界 #{} {} 位移 '{}': {e}", bc.boundary, axes[c], bc.values[c])
                        })?);
                    }
                }
                ParsedSolidBc::Prescribed(arr)
            }
            SolidBcKind::BoundaryLoad => {
                let e0 = expr::parse(&bc.values[0])
                    .map_err(|e| format!("固体力学边界 #{} X 载荷 '{}': {e}", bc.boundary, bc.values[0]))?;
                let e1 = expr::parse(&bc.values[1])
                    .map_err(|e| format!("固体力学边界 #{} Y 载荷 '{}': {e}", bc.boundary, bc.values[1]))?;
                let e2 = expr::parse(&bc.values[2])
                    .map_err(|e| format!("固体力学边界 #{} Z 载荷 '{}': {e}", bc.boundary, bc.values[2]))?;
                ParsedSolidBc::Load([e0, e1, e2])
            }
        };
        parsed_bcs.entry(bc.boundary).or_default().push(parsed);
    }

    let face_normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);
    let mut roller_normals: HashMap<(u32, u32), DVec3> = HashMap::new();

    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        let Some(bcs) = parsed_bcs.get(&face.boundary_id) else {
            continue;
        };
        let p0 = mesh.node_vec(face.tri[0]);
        let p1 = mesh.node_vec(face.tri[1]);
        let p2 = mesh.node_vec(face.tri[2]);
        let cross = (p1 - p0).cross(p2 - p0);
        let n_len = cross.length();
        let area = 0.5 * n_len;
        // In 2D axisymmetric (r-z) slabs, ±Y faces are virtual extrusion planes, not physical boundaries.
        if project.physics.solid.formulation == SolidFormulation::Axisymmetric2D
            && n_len > 1e-26
            && (cross.y.abs() / n_len) > 0.5
        {
            continue;
        }
        let fc = (p0 + p1 + p2) / 3.0;

        for bc in bcs {
            match bc {
                ParsedSolidBc::Fixed => {
                    for &ni in &face.tri {
                        for c in 0..3 {
                            assign_solid_dirichlet(
                                is_dirichlet,
                                dir_value,
                                ni,
                                c,
                                0.0,
                                &format!("边界 #{} 固定约束", face.boundary_id),
                            )?;
                        }
                    }
                }
                ParsedSolidBc::Prescribed(exprs) => {
                    for &ni in &face.tri {
                        let pn = mesh.node_vec(ni);
                        for (c, maybe_e) in exprs.iter().enumerate() {
                            if let Some(e) = maybe_e {
                                let v = eval_spatial(e, params, pn)
                                    .map_err(|err| format!("指定位移求值失败: {err}"))?;
                                assign_solid_dirichlet(
                                    is_dirichlet,
                                    dir_value,
                                    ni,
                                    c,
                                    v,
                                    &format!("边界 #{} 指定位移", face.boundary_id),
                                )?;
                            }
                        }
                    }
                }
                ParsedSolidBc::Load(exprs) => {
                    if area < 1e-24 || !area.is_finite() {
                        continue;
                    }
                    let mut tvec = [0.0f64; 3];
                    for c in 0..3 {
                        tvec[c] = eval_spatial(&exprs[c], params, fc)
                            .map_err(|err| format!("边界载荷求值失败: {err}"))?;
                    }
                    if project.physics.solid.formulation == SolidFormulation::Axisymmetric2D {
                        let r0 = (mesh.nodes[face.tri[0] as usize][0] as f64).max(0.0);
                        let r1 = (mesh.nodes[face.tri[1] as usize][0] as f64).max(0.0);
                        let r2 = (mesh.nodes[face.tri[2] as usize][0] as f64).max(0.0);
                        let r_sum = r0 + r1 + r2;
                        for (k, &ni) in face.tri.iter().enumerate() {
                            let rk = [r0, r1, r2][k];
                            let w = std::f64::consts::TAU * (area / 12.0) * (rk + r_sum);
                            rhs[ni as usize * 3] += w * tvec[0];
                            rhs[ni as usize * 3 + 2] += w * tvec[2];
                        }
                    } else {
                        for &ni in &face.tri {
                            for (c, &tc) in tvec.iter().enumerate() {
                                rhs[ni as usize * 3 + c] += (area / 3.0) * tc;
                            }
                        }
                    }
                }
                ParsedSolidBc::Roller => {
                    if let Some(nrm) = face_normals.get(fi).copied().flatten() {
                        let abs_n = [nrm.x.abs(), nrm.y.abs(), nrm.z.abs()];
                        if let Some((axis, _)) = abs_n.iter().enumerate().find(|(_, &v)| v > 1.0 - 1e-5) {
                            for &ni in &face.tri {
                                assign_solid_dirichlet(
                                    is_dirichlet,
                                    dir_value,
                                    ni,
                                    axis,
                                    0.0,
                                    &format!("边界 #{} 辊支承", face.boundary_id),
                                )?;
                            }
                        } else {
                            for &ni in &face.tri {
                                *roller_normals.entry((face.boundary_id, ni)).or_insert(DVec3::ZERO) +=
                                    nrm * area.max(1e-12);
                            }
                        }
                    }
                }
            }
        }
    }

    let max_e = dom_e.iter().copied().fold(1.0e9_f64, f64::max);
    let diag_len = (mesh.bbox.max - mesh.bbox.min).length().max(1e-6);
    let roller_penalty = 1.0e4 * max_e * diag_len;
    let mut oblique_rollers = Vec::new();
    for ((bid, ni), nsum) in roller_normals {
        if nsum.length_squared() <= 1e-24 {
            continue;
        }
        let nrm = nsum.normalize();
        let abs_n = [nrm.x.abs(), nrm.y.abs(), nrm.z.abs()];
        if let Some((axis, _)) = abs_n.iter().enumerate().find(|(_, &v)| v > 1.0 - 1e-5) {
            assign_solid_dirichlet(
                is_dirichlet,
                dir_value,
                ni,
                axis,
                0.0,
                &format!("边界 #{bid} 辊支承"),
            )?;
        } else {
            oblique_rollers.push((ni, nrm));
            let nv = [nrm.x, nrm.y, nrm.z];
            for a in 0..3 {
                for b in 0..3 {
                    triplets.push((ni * 3 + a as u32, ni * 3 + b as u32, roller_penalty * nv[a] * nv[b]));
                }
            }
        }
    }
    Ok(oblique_rollers)
}

pub(super) fn invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-300 || !det.is_finite() {
        return [
            [if m[0][0].abs() > 1e-30 { 1.0 / m[0][0] } else { 1.0 }, 0.0, 0.0],
            [0.0, if m[1][1].abs() > 1e-30 { 1.0 / m[1][1] } else { 1.0 }, 0.0],
            [0.0, 0.0, if m[2][2].abs() > 1e-30 { 1.0 / m[2][2] } else { 1.0 }],
        ];
    }
    let inv = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

pub(super) fn extract_block3_inv(a: &Csr, num_nodes: usize) -> Vec<[[f64; 3]; 3]> {
    let mut blocks = vec![[[0.0f64; 3]; 3]; num_nodes];
    for (node, blk) in blocks.iter_mut().enumerate() {
        let base = node * 3;
        for r in 0..3 {
            let row = base + r;
            for idx in a.row_ptr[row]..a.row_ptr[row + 1] {
                let col = a.col_idx[idx] as usize;
                if col >= base && col < base + 3 {
                    blk[r][col - base] = a.values[idx];
                }
            }
        }
        *blk = invert_3x3(*blk);
    }
    blocks
}

pub(super) fn apply_block3_precond(blocks: &[[[f64; 3]; 3]], r: &[f64], z: &mut [f64]) {
    for (node, blk) in blocks.iter().enumerate() {
        let base = node * 3;
        let r0 = r[base];
        let r1 = r[base + 1];
        let r2 = r[base + 2];
        z[base] = blk[0][0] * r0 + blk[0][1] * r1 + blk[0][2] * r2;
        z[base + 1] = blk[1][0] * r0 + blk[1][1] * r1 + blk[1][2] * r2;
        z[base + 2] = blk[2][0] * r0 + blk[2][1] * r1 + blk[2][2] * r2;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_cg_block3(
    a: &Csr,
    rhs: &[f64],
    is_dir: &[bool],
    dir_value: &[f64],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(Vec<f64>, Vec<ConvergencePoint>, bool), String> {
    let inv_blocks = extract_block3_inv(a, a.n / 3);
    solve_cg_with_precond(
        a,
        rhs,
        is_dir,
        dir_value,
        tol,
        max_iter,
        cancel,
        progress,
        |r, z| apply_block3_precond(&inv_blocks, r, z),
        true,
    )
}

pub(super) fn compute_solid_von_mises(
    formulation: SolidFormulation,
    mesh: &MeshData,
    disp: &[[f64; 3]],
    mat_exprs: &[(Expr, Expr)],
    thermal: Option<(&[f64], f64, &[Expr])>,
    features: &[ResolvedFeature],
    params: &HashMap<String, f64>,
) -> Result<Vec<f64>, String> {
    let n = mesh.nodes.len();
    let mut accum = vec![0.0f64; n];
    let mut weight = vec![0.0f64; n];

    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let centroid = (mesh.node_vec(tet[0])
            + mesh.node_vec(tet[1])
            + mesh.node_vec(tet[2])
            + mesh.node_vec(tet[3]))
            * 0.25;
        let (_, d_mat) = eval_tet_elasticity_with_formulation(
            formulation,
            mesh,
            features,
            mat_exprs,
            params,
            ti,
            centroid,
        )?;
        let eps_th = if let Some((temp, t_ref, alpha_exprs)) = thermal {
            eval_tet_thermal_strain(mesh, features, alpha_exprs, params, ti, tet, centroid, temp, t_ref)?
        } else {
            0.0
        };
        let Some((vol, stress)) = solid_2d::tet_stress_voigt_for_formulation(
            formulation,
            mesh,
            disp,
            tet,
            &d_mat,
            eps_th,
        ) else {
            continue;
        };
        let d01 = stress[0] - stress[1];
        let d12 = stress[1] - stress[2];
        let d20 = stress[2] - stress[0];
        let vm = (0.5 * (d01 * d01 + d12 * d12 + d20 * d20)
            + 3.0 * (stress[3] * stress[3] + stress[4] * stress[4] + stress[5] * stress[5]))
            .max(0.0)
            .sqrt();
        for ni in tet {
            let idx = ni as usize;
            accum[idx] += vm * vol;
            weight[idx] += vol;
        }
    }
    Ok(accum
        .into_iter()
        .zip(weight)
        .map(|(a, w)| if w > 0.0 { a / w } else { 0.0 })
        .collect())
}

pub(crate) fn tet_stress_voigt(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    tet: [u32; 4],
    d_mat: &[[f64; 6]; 6],
    eps_th_iso: f64,
) -> Option<(f64, [f64; 6])> {
    let p0 = mesh.node_vec(tet[0]);
    let p1 = mesh.node_vec(tet[1]);
    let p2 = mesh.node_vec(tet[2]);
    let p3 = mesh.node_vec(tet[3]);
    let j = glam::DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
    let vol = j.determinant().abs() / 6.0;
    if vol < 1e-24 || !vol.is_finite() {
        return None;
    }
    let inv_t = j.inverse().transpose();
    let g1 = inv_t.x_axis;
    let g2 = inv_t.y_axis;
    let g3 = inv_t.z_axis;
    let grads = [-(g1 + g2 + g3), g1, g2, g3];
    let b = tet_b_matrix(&grads);
    let mut u_loc = [0.0f64; 12];
    for a in 0..4 {
        let u = disp[tet[a] as usize];
        u_loc[3 * a] = u[0];
        u_loc[3 * a + 1] = u[1];
        u_loc[3 * a + 2] = u[2];
    }
    let mut strain = [0.0f64; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for k in 0..12 {
            s += b[i][k] * u_loc[k];
        }
        strain[i] = s;
    }
    strain[0] -= eps_th_iso;
    strain[1] -= eps_th_iso;
    strain[2] -= eps_th_iso;
    let mut stress = [0.0f64; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for k in 0..6 {
            s += d_mat[i][k] * strain[k];
        }
        stress[i] = s;
    }
    Some((vol, stress))
}

pub(super) fn gram6_is_full_rank(mut g: [[f64; 6]; 6]) -> bool {
    let max_diag = (0..6).map(|i| g[i][i].abs()).fold(0.0f64, f64::max);
    if max_diag <= 1e-18 || !max_diag.is_finite() {
        return false;
    }
    let eps = max_diag * 1e-8;
    for col in 0..6 {
        let mut piv = col;
        let mut piv_val = g[col][col].abs();
        for r in (col + 1)..6 {
            let v = g[r][col].abs();
            if v > piv_val {
                piv_val = v;
                piv = r;
            }
        }
        if piv_val <= eps || !piv_val.is_finite() {
            return false;
        }
        if piv != col {
            g.swap(col, piv);
        }
        let diag = g[col][col];
        for r in (col + 1)..6 {
            let f = g[r][col] / diag;
            for c in col..6 {
                g[r][c] -= f * g[col][c];
            }
        }
    }
    true
}

pub(super) fn validate_solid_rigid_body_constraints(
    mesh: &MeshData,
    coupled_edges: &[(u32, u32)],
    is_dirichlet: &[bool],
    oblique_rollers: &[(u32, DVec3)],
) -> Result<(), String> {
    validate_solid_rigid_body_constraints_for_formulation(
        SolidFormulation::Full3D,
        mesh,
        coupled_edges,
        is_dirichlet,
        oblique_rollers,
    )
}

pub(super) fn validate_solid_rigid_body_constraints_for_formulation(
    formulation: SolidFormulation,
    mesh: &MeshData,
    coupled_edges: &[(u32, u32)],
    is_dirichlet: &[bool],
    oblique_rollers: &[(u32, DVec3)],
) -> Result<(), String> {
    let n = mesh.nodes.len();
    if n == 0 {
        return Ok(());
    }
    let mut parent: Vec<usize> = (0..n).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let mut unite = |a: usize, b: usize| {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[ra] = rb;
        }
    };
    for tet in &mesh.tets {
        let r0 = tet[0] as usize;
        for &ni in &tet[1..] {
            unite(r0, ni as usize);
        }
    }
    for &(a, b) in coupled_edges {
        unite(a as usize, b as usize);
    }

    let mut comp_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        comp_nodes.entry(r).or_default().push(i);
    }
    let mut oblique_by_node: HashMap<usize, Vec<DVec3>> = HashMap::new();
    for &(ni, nrm) in oblique_rollers {
        oblique_by_node.entry(ni as usize).or_default().push(nrm);
    }

    let basis = [DVec3::X, DVec3::Y, DVec3::Z];
    for nodes in comp_nodes.values() {
        if formulation == SolidFormulation::Axisymmetric2D {
            let has_z_constraint = nodes.iter().any(|&i| {
                is_dirichlet[3 * i + 2]
                    || oblique_by_node
                        .get(&i)
                        .is_some_and(|nrms| nrms.iter().any(|n| n.z.abs() > 1e-3))
            });
            if !has_z_constraint {
                return Err(
                    "2D 轴对称固体力学约束不足：每个连通域需至少约束轴向 Z 平动（例如在底面/顶面施加辊支承或固定约束）。"
                        .to_owned(),
                );
            }
            continue;
        }
        let inv_cnt = 1.0 / (nodes.len() as f64);
        let centroid = nodes.iter().fold(DVec3::ZERO, |acc, &i| acc + mesh.node_vec(i as u32)) * inv_cnt;
        let scale = nodes
            .iter()
            .map(|&i| (mesh.node_vec(i as u32) - centroid).length())
            .fold(0.0f64, f64::max)
            .max(1e-6);
        let mut gram = [[0.0f64; 6]; 6];
        let mut add_constraint = |p: DVec3, dir: DVec3| {
            let d = (p - centroid) / scale;
            let rot = d.cross(dir);
            let row = [dir.x, dir.y, dir.z, rot.x, rot.y, rot.z];
            for a in 0..6 {
                for b in 0..6 {
                    gram[a][b] += row[a] * row[b];
                }
            }
        };
        for &i in nodes {
            let p = mesh.node_vec(i as u32);
            for (c, &dir) in basis.iter().enumerate() {
                if is_dirichlet[3 * i + c] {
                    add_constraint(p, dir);
                }
            }
            if let Some(nrms) = oblique_by_node.get(&i) {
                for &nrm in nrms {
                    add_constraint(p, nrm);
                }
            }
        }
        if !gram6_is_full_rank(gram) {
            return Err(
                "固体力学约束不足：存在未消除的刚体平动或转动自由度（每个连通域需约束全部 6 个刚体模态，例如设置固定约束或三向正交辊支承）。"
                    .to_owned(),
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_solid_system(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    thermal: Option<(&[f64], f64, &[Expr])>,
    cancel: &AtomicBool,
) -> Result<SolidAssembly, String> {
    let n = mesh.nodes.len();
    let dom_loads = eval_solid_body_loads(project, features)?;
    let formulation = project.physics.solid.formulation;
    let (mut triplets, mut rhs, dom_e) = assemble_solid_volume(
        formulation,
        mesh,
        features,
        mat_exprs,
        &dom_loads,
        thermal,
        params,
        cancel,
    )?;

    let mut is_dirichlet = vec![false; 3 * n];
    let mut dir_value = vec![0.0f64; 3 * n];
    let oblique_rollers = assemble_solid_bcs(
        project,
        mesh,
        params,
        &dom_e,
        &mut triplets,
        &mut rhs,
        &mut is_dirichlet,
        &mut dir_value,
    )?;

    let mut coupled_edges = Vec::new();
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        let explicit_bcs = collect_explicit_bc_boundaries(project, PhysicsKind::SolidMechanics);
        super::assemble_identity_pairs_with_measure(
            mesh,
            &active_pairs,
            &explicit_bcs,
            &dom_e,
            3,
            false,
            formulation == SolidFormulation::Axisymmetric2D,
            params,
            &mut triplets,
            &mut coupled_edges,
        )?;
    }

    solid_2d::apply_2d_out_of_plane_constraints(
        formulation,
        mesh,
        &mut triplets,
        &mut is_dirichlet,
        &mut dir_value,
    )?;

    Ok(SolidAssembly {
        triplets,
        rhs,
        is_dirichlet,
        dir_value,
        oblique_rollers,
        coupled_edges,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_linear_solid_symmetric(
    project: &Project,
    matrix: &Csr,
    rhs: &[f64],
    is_dirichlet: &[bool],
    dir_value: &[f64],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<super::SymSolveResult, String> {
    let mut fallback_diag = None;
    match project.study.linear_solver {
        crate::model::LinearSolverKind::DirectLu => {
            let x = direct::solve_direct_lu(matrix, rhs, is_dirichlet, dir_value, cancel)
                .map_err(|e| e.to_string())?;
            let (res, rel) = super::compute_masked_residual(matrix, &x, rhs, is_dirichlet);
            progress(1, res, rel);
            return Ok(super::SymSolveResult {
                x,
                convergence: vec![ConvergencePoint {
                    iter: 1,
                    residual: res,
                    rel_residual: rel,
                }],
                converged: rel.is_finite() && rel <= tol,
                solver_used: "DirectLU",
                diagnostic: None,
            });
        }
        crate::model::LinearSolverKind::Gmres => {
            let (x, iters, res, true_rel, ok, precond_label) =
                super::solver::solve_gmres_dirichlet_reduced(
                    matrix,
                    rhs,
                    is_dirichlet,
                    dir_value,
                    None,
                    tol,
                    max_iter as usize,
                    cancel,
                )?;
            progress(iters.max(1), res, true_rel);
            let solver_used = super::gmres_precond_solver_label(precond_label);
            let diagnostic = if precond_label != "ILUT" {
                Some(format!("GMRES 预条件已自动降级为 {precond_label}"))
            } else {
                None
            };
            return Ok(super::SymSolveResult {
                x,
                convergence: vec![ConvergencePoint {
                    iter: iters.max(1),
                    residual: res,
                    rel_residual: true_rel,
                }],
                converged: ok,
                solver_used,
                diagnostic,
            });
        }
        crate::model::LinearSolverKind::DirectLdlt => {
            let x = direct::solve_direct_ldlt(matrix, rhs, is_dirichlet, dir_value, cancel)?;
            let (res, rel) = super::compute_masked_residual(matrix, &x, rhs, is_dirichlet);
            progress(1, res, rel);
            return Ok(super::SymSolveResult {
                x,
                convergence: vec![ConvergencePoint {
                    iter: 1,
                    residual: res,
                    rel_residual: rel,
                }],
                converged: rel.is_finite() && rel <= tol,
                solver_used: "DirectLDLT",
                diagnostic: None,
            });
        }
        crate::model::LinearSolverKind::Auto if matrix.n <= 2500 => {
            match direct::solve_direct_ldlt(matrix, rhs, is_dirichlet, dir_value, cancel) {
                Ok(x) => {
                    let (res, rel) = super::compute_masked_residual(matrix, &x, rhs, is_dirichlet);
                    progress(1, res, rel);
                    return Ok(super::SymSolveResult {
                        x,
                        convergence: vec![ConvergencePoint {
                            iter: 1,
                            residual: res,
                            rel_residual: rel,
                        }],
                        converged: rel.is_finite() && rel <= tol,
                        solver_used: "DirectLDLT",
                        diagnostic: None,
                    });
                }
                Err(e) => {
                    if e == CANCELLED_MSG {
                        return Err(e);
                    }
                    fallback_diag = Some(format!("Auto 模式 DirectLDLT 回退至 CG：{e}"));
                }
            }
        }
        crate::model::LinearSolverKind::Auto | crate::model::LinearSolverKind::IterativeCg => {}
    }
    let (x, convergence, converged) = solve_cg_block3(
        matrix,
        rhs,
        is_dirichlet,
        dir_value,
        tol,
        max_iter,
        cancel,
        progress,
    )?;
    Ok(super::SymSolveResult {
        x,
        convergence,
        converged,
        solver_used: "CG",
        diagnostic: fallback_diag,
    })
}

/// Pre-solve steady thermal or electro-thermal field for coupled structural studies
/// (linear buckling and frequency-domain harmonic response).
pub(super) fn solve_coupled_thermal_presolve(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    study_label: &str,
    cancel: &AtomicBool,
) -> Result<(Option<Vec<f64>>, Option<Arc<Vec<f64>>>), String> {
    match project.physics.kind {
        PhysicsKind::ThermalStress => {
            let nl_c = parse_temp_coeffs_for_kind(project, params, PhysicsKind::ThermalStress)?;
            let (tr, t_stats, _) = if has_nonlinear_coeffs(&nl_c, PhysicsKind::ThermalStress) {
                solve_heat_nonlinear_picard(project, params, mesh, features, None, &nl_c, cancel, &mut |_, _, _| {})?
            } else {
                solve_single_steady(
                    project, params, mesh, features, PhysicsKind::HeatTransfer,
                    None, None, cancel, &mut |_, _, _| {},
                )?
            };
            if !t_stats.converged {
                return Err(format!("{study_label}热预求解未收敛，无法继续求解"));
            }
            Ok((Some(tr.values), None))
        }
        PhysicsKind::ElectroThermalStress => {
            let nl_c = parse_temp_coeffs_for_kind(project, params, PhysicsKind::ElectroThermalStress)?;
            let (jr, j_stats, _) = solve_joule_nonlinear_picard(
                project, params, mesh, features, &nl_c, cancel, &mut |_, _, _| {},
            )?;
            if !j_stats.converged {
                return Err(format!("{study_label}电热耦合预求解未收敛，无法继续求解"));
            }
            Ok((Some(jr.values), jr.secondary_values))
        }
        _ => Ok((None, None)),
    }
}

pub(super) fn solve_solid_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    temperature: Option<&[f64]>,
    potential: Option<Arc<Vec<f64>>>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    solve_solid_steady_with_history(
        project,
        params,
        mesh,
        features,
        temperature,
        potential,
        None,
        cancel,
        progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_solid_steady_with_history(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    temperature: Option<&[f64]>,
    potential: Option<Arc<Vec<f64>>>,
    plastic_history: Option<&mut Option<plasticity::PlasticHistory>>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let formulation = project.physics.solid.formulation;
    if plasticity::has_plasticity(project, features, params)? {
        if p2::uses_p2(project) {
            return Err("J2 弹塑性非线性求解当前仅支持一阶 P1 单元，请在网格设置中切换为一阶线性单元".to_owned());
        }
        return plasticity::solve_solid_elastoplastic_with_history(
            project,
            params,
            mesh,
            features,
            temperature,
            potential,
            plastic_history,
            cancel,
            progress,
        );
    }
    if p2::uses_p2(project) {
        return p2::solve_solid_p2_steady(
            project,
            params,
            mesh,
            features,
            temperature,
            potential,
            cancel,
            progress,
        );
    }
    let start = Instant::now();
    let n = mesh.nodes.len();
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let max_iter = project.study.max_iterations.clamp(10, 50_000);
    let mat_exprs = parse_solid_materials(project)?;

    let thermal_owned = if let Some(temp) = temperature {
        if temp.len() != n {
            return Err("耦合温度场节点数与网格不匹配".to_owned());
        }
        let t_ref = expr::eval(&project.physics.solid.ref_temperature, params)
            .map_err(|e| format!("参考温度 T_ref '{}': {e}", project.physics.solid.ref_temperature))?;
        if !t_ref.is_finite() {
            return Err(format!("参考温度 T_ref 必须为有限数值（当前 {t_ref}）"));
        }
        let alpha_exprs = parse_solid_cte(project)?;
        Some((temp, t_ref, alpha_exprs))
    } else {
        None
    };
    let thermal_ref = thermal_owned
        .as_ref()
        .map(|(t, tr, a)| (*t, *tr, a.as_slice()));

    let mut sys = assemble_solid_system(project, params, mesh, features, &mat_exprs, thermal_ref, cancel)?;
    validate_solid_rigid_body_constraints_for_formulation(
        formulation,
        mesh,
        &sys.coupled_edges,
        &sys.is_dirichlet,
        &sys.oblique_rollers,
    )?;

    let dirichlet_dofs = sys.is_dirichlet.iter().filter(|b| **b).count();
    let mut matrix = Csr::from_triplets(3 * n, sys.triplets)?;
    let nnz = matrix.values.len();
    matrix.apply_dirichlet(&sys.is_dirichlet, &sys.dir_value, &mut sys.rhs);

    let solved = solve_linear_solid_symmetric(
        project,
        &matrix,
        &sys.rhs,
        &sys.is_dirichlet,
        &sys.dir_value,
        tol,
        max_iter,
        cancel,
        progress,
    )?;
    let u_flat = solved.x;
    let convergence = solved.convergence;
    let converged = solved.converged;

    let mut disp = Vec::with_capacity(n);
    let mut mag = Vec::with_capacity(n);
    for i in 0..n {
        let u = [u_flat[3 * i], u_flat[3 * i + 1], u_flat[3 * i + 2]];
        mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
        disp.push(u);
    }
    let vm = compute_solid_von_mises(formulation, mesh, &disp, &mat_exprs, thermal_ref, features, params)?;
    let mut result = FieldResult::from_values(mag, project.physics.kind)?;
    result.displacement = Some(Arc::new(disp));
    result.von_mises = Some(Arc::new(vm));
    result.secondary_values = potential;

    let stats = SolveStats {
        iterations: convergence.last().map(|c| c.iter).unwrap_or(0),
        final_rel_residual: convergence.last().map(|c| c.rel_residual).unwrap_or(0.0),
        initial_residual: convergence.first().map(|c| c.residual).unwrap_or(0.0),
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof: 3 * n,
        nnz,
        dirichlet_nodes: dirichlet_dofs,
        converged,
        max_iterations: max_iter,
        external: false,
        linear_solver_used: Some(solved.solver_used.to_owned()),
        solver_diagnostic: solved.diagnostic,
    };
    Ok((result, stats, convergence))
}

pub(super) fn solve_thermo_mechanical_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    solve_thermo_mechanical_steady_with_history(
        project, params, mesh, features, None, cancel, progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_thermo_mechanical_steady_with_history(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    plastic_history: Option<&mut Option<plasticity::PlasticHistory>>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let mut extra_iters = 0usize;
    let mut pre_converged = true;

    let nl_coeffs = parse_temp_coeffs_for_kind(project, params, project.physics.kind)?;
    let (v_arc, t_res, t_stats) = if project.physics.kind == PhysicsKind::ElectroThermalStress
        && project.study.nonlinear.coupling == crate::model::CouplingStrategy::FullyCoupled
    {
        if project.study.nonlinear.kind != crate::model::NonlinearSolverKind::DampedNewton {
            return Err(
                "电热应力全耦合求解 (FullyCoupled) 需要使用阻尼牛顿法 (DampedNewton)；请将非线性求解器切换为阻尼牛顿法，或将耦合策略切换为分离式 (Segregated)"
                    .to_owned(),
            );
        }
        let (tr, ts, _) = super::newton::solve_joule_fully_coupled_newton(
            project, params, mesh, features, &nl_coeffs, cancel, &mut |_, _, _| {},
        )?;
        let v_a = tr.secondary_values.clone();
        (v_a, tr, ts)
    } else if project.physics.kind == PhysicsKind::ElectroThermalStress
        && (has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::ElectroThermalStress)
            || super::newton::joule_expr_has_temp_dependence(project, features))
    {
        let (tr, ts, _) = solve_joule_nonlinear_picard(
            project, params, mesh, features, &nl_coeffs, cancel, &mut |_, _, _| {},
        )?;
        let v_a = tr.secondary_values.clone();
        (v_a, tr, ts)
    } else {
        let (v_arc, q_joule) = if project.physics.kind == PhysicsKind::ElectroThermalStress {
            let (v_res, v_stats, _) = solve_single_steady(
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
            extra_iters += v_stats.iterations;
            pre_converged &= v_stats.converged;
            let q = compute_joule_heating_per_tet(project, params, mesh, features, &v_res.values, None)?;
            (Some(Arc::new(v_res.values)), Some(q))
        } else {
            (None, None)
        };
        let heat_nl = has_nonlinear_coeffs(&nl_coeffs, PhysicsKind::HeatTransfer)
            || super::newton::heat_expr_has_temp_dependence(project, features);
        let (tr, ts, _) = if heat_nl
            && project.study.nonlinear.kind == crate::model::NonlinearSolverKind::DampedNewton
        {
            super::newton::solve_heat_nonlinear_newton(
                project, params, mesh, features, q_joule.as_deref(), &nl_coeffs, cancel, &mut |_, _, _| {},
            )?
        } else if heat_nl {
            solve_heat_nonlinear_picard(
                project, params, mesh, features, q_joule.as_deref(), &nl_coeffs, cancel, &mut |_, _, _| {},
            )?
        } else {
            solve_single_steady(
                project,
                params,
                mesh,
                features,
                PhysicsKind::HeatTransfer,
                q_joule.as_deref(),
                None,
                cancel,
                &mut |_, _, _| {},
            )?
        };
        (v_arc, tr, ts)
    };
    extra_iters += t_stats.iterations;
    pre_converged &= t_stats.converged;

    let (mut u_res, mut u_stats, u_conv) = solve_solid_steady_with_history(
        project,
        params,
        mesh,
        features,
        Some(&t_res.values),
        v_arc,
        plastic_history,
        cancel,
        progress,
    )?;
    u_res.temperature = Some(Arc::new(t_res.values));
    u_stats.iterations += extra_iters;
    u_stats.converged = u_stats.converged && pre_converged;
    u_stats.time_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((u_res, u_stats, u_conv))
}

// ---------------------------------------------------------------------------
// Structural Eigenfrequency / Modal Analysis (Shift-and-Invert Subspace Iteration)
// ---------------------------------------------------------------------------

pub(super) fn assemble_solid_mass_triplets(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
) -> Result<Vec<(u32, u32, f64)>, String> {
    let mut rho_exprs = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let r = expr::parse(&mat.rho)
            .map_err(|e| format!("材料 '{}' 密度 ρ '{}': {e}", mat.name, mat.rho))?;
        rho_exprs.push(r);
    }
    if rho_exprs.is_empty() {
        return Err("至少需要定义一个材料以求解特征频率".to_owned());
    }
    let formulation = project.physics.solid.formulation;
    let dof = 3 * mesh.nodes.len();
    let mut triplets = Vec::with_capacity(mesh.tets.len() * 48 + dof);
    for d in 0..dof {
        triplets.push((d as u32, d as u32, 0.0));
    }
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let p0 = mesh.node_vec(tet[0]);
        let p1 = mesh.node_vec(tet[1]);
        let p2 = mesh.node_vec(tet[2]);
        let p3 = mesh.node_vec(tet[3]);
        if formulation == SolidFormulation::Axisymmetric2D {
            for pt in [p0, p1, p2, p3] {
                if pt.x < -1e-7 {
                    return Err(format!(
                        "2D 轴对称网格节点径向坐标 r = X 必须 >= 0（检测到 X = {:.4e} m）",
                        pt.x
                    ));
                }
            }
        }
        let vol = glam::DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0).determinant().abs() / 6.0;
        if vol < 1e-24 || !vol.is_finite() {
            continue;
        }
        let centroid = (p0 + p1 + p2 + p3) * 0.25;
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        let mat_idx = features
            .get(dom)
            .map(|f| f.material)
            .unwrap_or(0)
            .min(rho_exprs.len() - 1);
        let rho = eval_spatial(&rho_exprs[mat_idx], params, centroid)
            .map_err(|e| format!("密度 ρ 求值失败: {e}"))?;
        if !(rho > 0.0 && rho.is_finite()) {
            return Err(format!("特征频率分析要求密度 ρ > 0（当前 {rho}）"));
        }
        if formulation == SolidFormulation::Axisymmetric2D {
            let r = [p0.x.max(0.0), p1.x.max(0.0), p2.x.max(0.0), p3.x.max(0.0)];
            let r_sum = r[0] + r[1] + r[2] + r[3];
            let base = rho * std::f64::consts::TAU * vol;
            for a in 0..4 {
                for b in 0..4 {
                    let m_ab = if a == b {
                        base / 60.0 * (2.0 * r[a] + r_sum)
                    } else {
                        base / 120.0 * (r[a] + r[b] + r_sum)
                    };
                    triplets.push((tet[a] * 3, tet[b] * 3, m_ab));
                    triplets.push((tet[a] * 3 + 2, tet[b] * 3 + 2, m_ab));
                }
            }
        } else {
            let factor = rho * vol / 20.0;
            let comps: &[u32] = match formulation {
                SolidFormulation::PlaneStress | SolidFormulation::PlaneStrain => &[0, 1],
                SolidFormulation::Full3D | SolidFormulation::Axisymmetric2D => &[0, 1, 2],
            };
            for a in 0..4 {
                for b in 0..4 {
                    let m_ab = if a == b { 2.0 * factor } else { factor };
                    for &c in comps {
                        triplets.push((tet[a] * 3 + c, tet[b] * 3 + c, m_ab));
                    }
                }
            }
        }
    }
    Ok(triplets)
}

/// Symmetric indefinite MINRES solver on free DOFs (for shifted `(K - σM) y = b`).
pub(super) fn solve_minres_free(
    a: &Csr,
    rhs: &[f64],
    is_dir: &[bool],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
) -> Result<Vec<f64>, String> {
    let n = a.n;
    let mut x = vec![0.0f64; n];
    let mut v_prev = vec![0.0f64; n];
    let mut v_curr = vec![0.0f64; n];
    let mut w_prev = vec![0.0f64; n];
    let mut w_curr = vec![0.0f64; n];
    let mut av = vec![0.0f64; n];

    let mut b_norm2 = 0.0;
    for i in 0..n {
        if !is_dir[i] {
            v_curr[i] = rhs[i];
            b_norm2 += rhs[i] * rhs[i];
        }
    }
    let beta1 = b_norm2.sqrt();
    if beta1 < 1e-30 {
        return Ok(x);
    }
    for v in &mut v_curr {
        *v /= beta1;
    }

    let mut beta_prev = 0.0;
    let mut cs_prev = 1.0;
    let mut sn_prev = 0.0;
    let mut cs_curr = 1.0;
    let mut sn_curr = 0.0;
    let mut phi_bar = beta1;

    for iter in 0..max_iter {
        if iter % 64 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        a.matvec(&v_curr, &mut av);
        let mut alpha = 0.0;
        for i in 0..n {
            if is_dir[i] {
                av[i] = 0.0;
            } else {
                alpha += v_curr[i] * av[i];
            }
        }
        let mut beta_next2 = 0.0;
        for i in 0..n {
            if !is_dir[i] {
                av[i] -= alpha * v_curr[i] + beta_prev * v_prev[i];
                beta_next2 += av[i] * av[i];
            }
        }
        let beta_next = beta_next2.sqrt();

        let eps = sn_prev * beta_prev;
        let delta1 = cs_prev * beta_prev;
        let delta2 = cs_curr * delta1 + sn_curr * alpha;
        let gamma1 = -sn_curr * delta1 + cs_curr * alpha;

        let gamma2 = gamma1.hypot(beta_next);
        if gamma2 < 1e-30 {
            break;
        }
        let cs_new = gamma1 / gamma2;
        let sn_new = beta_next / gamma2;

        let tau = cs_new * phi_bar;
        phi_bar = -sn_new * phi_bar;

        let mut w_next = vec![0.0f64; n];
        let inv_g2 = 1.0 / gamma2;
        for i in 0..n {
            if !is_dir[i] {
                let wn = (v_curr[i] - delta2 * w_curr[i] - eps * w_prev[i]) * inv_g2;
                w_next[i] = wn;
                x[i] += tau * wn;
            }
        }

        if phi_bar.abs() <= tol * beta1 || beta_next < 1e-30 {
            break;
        }

        v_prev.copy_from_slice(&v_curr);
        let inv_bn = 1.0 / beta_next;
        for i in 0..n {
            v_curr[i] = if is_dir[i] { 0.0 } else { av[i] * inv_bn };
        }
        w_prev = w_curr;
        w_curr = w_next;
        beta_prev = beta_next;
        cs_prev = cs_curr;
        sn_prev = sn_curr;
        cs_curr = cs_new;
        sn_curr = sn_new;
    }
    Ok(x)
}

pub(super) fn dot_free(a: &[f64], b: &[f64], is_dir: &[bool]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        if !is_dir[i] {
            s += a[i] * b[i];
        }
    }
    s
}

pub(super) fn m_orthonormalize(basis: &mut [Vec<f64>], m: &Csr, is_dir: &[bool]) -> Result<(), String> {
    let n = m.n;
    let mut mv = vec![0.0f64; n];
    for j in 0..basis.len() {
        for _pass in 0..2 {
            m.matvec(&basis[j], &mut mv);
            for i in 0..j {
                let proj = dot_free(&basis[i], &mv, is_dir);
                let bi = basis[i].clone();
                let bj = &mut basis[j];
                for k in 0..n {
                    if !is_dir[k] {
                        bj[k] -= proj * bi[k];
                    }
                }
            }
        }
        m.matvec(&basis[j], &mut mv);
        let norm_m = dot_free(&basis[j], &mv, is_dir);
        if norm_m <= 1e-30 || !norm_m.is_finite() {
            return Err("特征频率子空间正交化退化（可能自由度不足或质量矩阵奇异）".to_owned());
        }
        let inv = 1.0 / norm_m.sqrt();
        for k in 0..n {
            basis[j][k] = if is_dir[k] { 0.0 } else { basis[j][k] * inv };
        }
    }
    Ok(())
}

/// Jacobi symmetric eigensolver for small dense `p x p` matrix `a`.
pub(super) fn jacobi_symmetric_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let p = a.len();
    let mut v = vec![vec![0.0f64; p]; p];
    for i in 0..p {
        v[i][i] = 1.0;
    }
    let max_rot = (20 * p * p).max(120);
    for _rot in 0..max_rot {
        let mut max_off = 0.0f64;
        let mut pi = 0usize;
        let mut qi = 0usize;
        for i in 0..p {
            for j in (i + 1)..p {
                let val = a[i][j].abs();
                if val > max_off {
                    max_off = val;
                    pi = i;
                    qi = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[pi][pi];
        let aqq = a[qi][qi];
        let apq = a[pi][qi];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[pi][pi] = app - t * apq;
        a[qi][qi] = aqq + t * apq;
        a[pi][qi] = 0.0;
        a[qi][pi] = 0.0;
        for r in 0..p {
            if r != pi && r != qi {
                let arp = a[r][pi];
                let arq = a[r][qi];
                a[r][pi] = c * arp - s * arq;
                a[pi][r] = a[r][pi];
                a[r][qi] = s * arp + c * arq;
                a[qi][r] = a[r][qi];
            }
        }
        for r in 0..p {
            let vrp = v[pi][r];
            let vrq = v[qi][r];
            v[pi][r] = c * vrp - s * vrq;
            v[qi][r] = s * vrp + c * vrq;
        }
    }
    let evals = (0..p).map(|i| a[i][i]).collect();
    (evals, v)
}

pub fn solve_eigenfrequency_cases(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    on_mode: impl FnMut(usize, usize, Arc<CaseSolution>),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    solve_eigenfrequency_cases_with_prestress(project, params, mesh, features, None, cancel, on_mode)
}

/// Solve an Eigenfrequency study, optionally adding geometric stiffness `K_G(σ₀)` from a
/// preceding static pre-stress step (`(K₀ + K_G)φ = ω²Mφ`).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_eigenfrequency_cases_with_prestress(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    prestress: Option<(&[[f64; 3]], Option<&[f64]>)>,
    cancel: &AtomicBool,
    mut on_mode: impl FnMut(usize, usize, Arc<CaseSolution>),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    let formulation = project.physics.solid.formulation;
    if !project.physics.kind.is_structural() {
        return Err("特征频率分析仅支持结构力学类物理场（固体力学、热应力、焦耳热应力）。".to_owned());
    }
    if super::plasticity::has_plasticity(project, features, params)? {
        return Err("特征频率分析当前仅支持线弹性材料，请先关闭弹塑性本构".to_owned());
    }
    let start = Instant::now();
    let n = mesh.nodes.len();
    if n == 0 || mesh.tets.is_empty() {
        return Err("网格为空，无法求解特征频率".to_owned());
    }
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let shift_hz = expr::eval(&project.study.eigen_shift_hz, params)
        .map_err(|e| format!("移频 f₀ '{}': {e}", project.study.eigen_shift_hz))?;
    if !(shift_hz >= 0.0 && shift_hz.is_finite()) {
        return Err(format!("移频 f₀ 必须为非负有限数值（当前 {shift_hz}）"));
    }
    let sigma = (2.0 * std::f64::consts::PI * shift_hz).powi(2);
    let max_iter = project.study.max_iterations.clamp(50, 50_000);
    let mat_exprs = parse_solid_materials(project)?;

    let use_p2 = p2::uses_p2(project);
    if use_p2 && prestress.is_some() {
        return Err(
            "预应力特征频率分析（Stationary → Eigenfrequency）当前仅支持一阶 P1 单元，请在网格设置中切换为一阶线性单元"
                .to_owned(),
        );
    }
    let (p2_mesh_opt, sys, mass_triplets) = if use_p2 {
        let (p2_mesh, p2_sys) = p2::assemble_solid_p2_system(
            project, params, mesh, features, &mat_exprs, None, None, cancel,
        )?;
        if sigma == 0.0 {
            p2::validate_p2_rigid_body_constraints(formulation, mesh, &p2_sys)
                .map_err(|e| format!("{e}（也可设置正移频 f₀ > 0 进行自由模态分析）"))?;
        }
        let p2_mass = p2::assemble_solid_p2_mass_triplets(project, params, mesh, features, &p2_mesh, cancel)?;
        (Some(p2_mesh), p2_sys, p2_mass)
    } else {
        let mut p1_sys = assemble_solid_system(project, params, mesh, features, &mat_exprs, None, cancel)?;
        if let Some((disp0, temp_opt)) = prestress.filter(|(u0, _)| u0.len() == n) {
            let thermal_owned = if let Some(temp) = temp_opt.filter(|t| t.len() == n) {
                let t_ref = expr::eval(&project.physics.solid.ref_temperature, params)
                    .map_err(|e| format!("参考温度 T_ref '{}': {e}", project.physics.solid.ref_temperature))?;
                let alpha_exprs = parse_solid_cte(project)?;
                Some((temp, t_ref, alpha_exprs))
            } else {
                None
            };
            let thermal_ref = thermal_owned.as_ref().map(|(t, tr, a)| (*t, *tr, a.as_slice()));
            let (kg_triplets, _) = super::buckling::assemble_geometric_stiffness_triplets(
                formulation,
                mesh,
                disp0,
                &mat_exprs,
                thermal_ref,
                features,
                params,
            )?;
            p1_sys.triplets.extend(kg_triplets);
        }
        if sigma == 0.0 {
            validate_solid_rigid_body_constraints_for_formulation(
                formulation,
                mesh,
                &p1_sys.coupled_edges,
                &p1_sys.is_dirichlet,
                &p1_sys.oblique_rollers,
            )
            .map_err(|e| format!("{e}（也可设置正移频 f₀ > 0 进行自由模态分析）"))?;
        }
        let p1_mass = assemble_solid_mass_triplets(project, params, mesh, features)?;
        (None, p1_sys, p1_mass)
    };

    let red_2d = if let Some(ref p2_mesh) = p2_mesh_opt {
        solid_2d::ExtrusionReduction::build_from_nodes_and_elements(
            formulation,
            &p2_mesh.nodes,
            &p2_mesh.tets10,
            &mesh.tet_domain,
        )?
    } else {
        solid_2d::ExtrusionReduction::build(formulation, mesh)?
    };
    let (n_total_nodes, k_triplets, m_triplets, is_dirichlet) = if let Some(ref red) = red_2d {
        (
            red.n_cols,
            red.remap_triplets(&sys.triplets),
            red.remap_triplets(&mass_triplets),
            red.remap_dirichlet(&sys.is_dirichlet),
        )
    } else {
        (
            p2_mesh_opt.as_ref().map(|m| m.nodes.len()).unwrap_or(n),
            sys.triplets,
            mass_triplets,
            sys.is_dirichlet,
        )
    };
    let dof = 3 * n_total_nodes;
    let free_dofs = is_dirichlet.iter().filter(|&&d| !d).count();
    if free_dofs == 0 {
        return Err("所有位移自由度均已被约束，无法求解特征频率".to_owned());
    }
    let n_modes = (project.study.eigen_modes.clamp(1, 20) as usize).min(free_dofs);
    let sub_dim = if sigma > 0.0 {
        (n_modes + 6).max(n_modes * 2 + 2).min(free_dofs).min(n_modes + 14)
    } else {
        (n_modes + 4).max(n_modes * 2).min(free_dofs).min(n_modes + 10)
    };
    let dir_zero = vec![0.0f64; dof];

    let m_mat = Csr::from_triplets(dof, m_triplets.clone())?;

    let mut k_mat = Csr::from_triplets(dof, k_triplets.clone())?;
    let nnz = k_mat.values.len();
    let mut dummy_rhs = vec![0.0f64; dof];
    k_mat.apply_dirichlet(&is_dirichlet, &dir_zero, &mut dummy_rhs);

    let inv_blocks = if sigma == 0.0 {
        Some(extract_block3_inv(&k_mat, n_total_nodes))
    } else {
        None
    };
    let a_shifted = if sigma > 0.0 {
        let mut sh_triplets = k_triplets;
        sh_triplets.reserve(m_triplets.len());
        for (r, c, v) in m_triplets {
            sh_triplets.push((r, c, -sigma * v));
        }
        let mut sh = Csr::from_triplets(dof, sh_triplets)?;
        sh.apply_dirichlet(&is_dirichlet, &dir_zero, &mut dummy_rhs);
        Some(sh)
    } else {
        None
    };

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut basis: Vec<Vec<f64>> = (0..sub_dim)
        .map(|_| {
            (0..dof)
                .map(|i| {
                    if is_dirichlet[i] {
                        0.0
                    } else {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        ((seed >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
                    }
                })
                .collect()
        })
        .collect();
    m_orthonormalize(&mut basis, &m_mat, &is_dirichlet)?;

    let inner_tol = (tol * 0.1).clamp(1e-11, 1e-7);
    let eig_tol = tol.clamp(1e-6, 1e-3);
    let mut lambdas = vec![0.0f64; sub_dim];
    let mut mode_residuals = vec![1.0f64; n_modes];
    let mut subspace_iters = 0usize;

    let mut mv = vec![0.0f64; dof];
    let mut kv = vec![0.0f64; dof];
    for outer in 1..=45 {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        subspace_iters = outer;
        let mut y_basis = Vec::with_capacity(sub_dim);
        for v in &basis {
            m_mat.matvec(v, &mut mv);
            for i in 0..dof {
                if is_dirichlet[i] {
                    mv[i] = 0.0;
                }
            }
            let mut y = if let Some(blocks) = &inv_blocks {
                let (sol, _, _) = solve_cg_with_precond(
                    &k_mat,
                    &mv,
                    &is_dirichlet,
                    &dir_zero,
                    inner_tol,
                    max_iter,
                    cancel,
                    &mut |_, _, _| {},
                    |r, z| apply_block3_precond(blocks, r, z),
                    true,
                )?;
                sol
            } else {
                solve_minres_free(
                    a_shifted.as_ref().unwrap(),
                    &mv,
                    &is_dirichlet,
                    inner_tol,
                    max_iter,
                    cancel,
                )?
            };
            for i in 0..dof {
                if is_dirichlet[i] {
                    y[i] = 0.0;
                }
            }
            y_basis.push(y);
        }
        m_orthonormalize(&mut y_basis, &m_mat, &is_dirichlet)?;

        let mut h_mat = vec![vec![0.0f64; sub_dim]; sub_dim];
        for j in 0..sub_dim {
            k_mat.matvec(&y_basis[j], &mut kv);
            for i in 0..=j {
                let val = dot_free(&y_basis[i], &kv, &is_dirichlet);
                h_mat[i][j] = val;
                h_mat[j][i] = val;
            }
        }
        let (evals, evecs) = jacobi_symmetric_eigen(h_mat);
        let mut order: Vec<usize> = (0..sub_dim).collect();
        if sigma == 0.0 {
            order.sort_by(|&a, &b| evals[a].total_cmp(&evals[b]));
        } else {
            let two_pi = 2.0 * std::f64::consts::PI;
            order.sort_by(|&a, &b| {
                let fa = evals[a].max(0.0).sqrt() / two_pi;
                let fb = evals[b].max(0.0).sqrt() / two_pi;
                (fa - shift_hz).abs().total_cmp(&(fb - shift_hz).abs())
            });
        }

        let mut next_basis = vec![vec![0.0f64; dof]; sub_dim];
        for (dst, &src_col) in order.iter().enumerate() {
            lambdas[dst] = evals[src_col];
            for r in 0..sub_dim {
                let coeff = evecs[src_col][r];
                if coeff != 0.0 {
                    for k in 0..dof {
                        next_basis[dst][k] += coeff * y_basis[r][k];
                    }
                }
            }
        }
        basis = next_basis;

        let mut residuals_ok = true;
        for m_idx in 0..n_modes {
            let lam = lambdas[m_idx];
            k_mat.matvec(&basis[m_idx], &mut kv);
            m_mat.matvec(&basis[m_idx], &mut mv);
            let mut res2 = 0.0;
            let mut kv2 = 0.0;
            let mut mv2 = 0.0;
            for i in 0..dof {
                if !is_dirichlet[i] {
                    let r = kv[i] - lam * mv[i];
                    res2 += r * r;
                    kv2 += kv[i] * kv[i];
                    mv2 += mv[i] * mv[i];
                }
            }
            let rel_res = res2.sqrt() / (kv2.sqrt() + lam.abs() * mv2.sqrt() + 1e-30);
            mode_residuals[m_idx] = rel_res;
            if rel_res > eig_tol {
                residuals_ok = false;
            }
        }
        if residuals_ok && outer >= 2 {
            break;
        }
    }

    let dirichlet_dofs = dof - free_dofs;
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let shared_features = Arc::new(features.to_vec());
    let mut out = Vec::with_capacity(n_modes);

    for m_idx in 0..n_modes {
        if prestress.is_some() && lambdas[m_idx] < -1e-6 {
            return Err(format!(
                "预应力模态分析第 {} 阶检测到负特征值（λ = {:.3e} < 0），结构在当前压应力下已进入屈曲失稳状态；请减小预载荷或改用线性屈曲分析",
                m_idx + 1,
                lambdas[m_idx]
            ));
        }
        let lam = lambdas[m_idx].max(0.0);
        let freq_hz = lam.sqrt() / (2.0 * std::f64::consts::PI);
        let full_vec;
        let vec_m: &[f64] = if let Some(ref red) = red_2d {
            full_vec = red.prolong(&basis[m_idx]);
            &full_vec
        } else {
            &basis[m_idx]
        };
        let mut max_disp = 0.0f64;
        for i in 0..n {
            let u = [vec_m[3 * i], vec_m[3 * i + 1], vec_m[3 * i + 2]];
            let m = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            if m > max_disp {
                max_disp = m;
            }
        }
        let inv_max = if max_disp > 1e-30 { 1.0 / max_disp } else { 1.0 };
        let mut disp = Vec::with_capacity(n);
        let mut mag = Vec::with_capacity(n);
        for i in 0..n {
            let u = [
                vec_m[3 * i] * inv_max,
                vec_m[3 * i + 1] * inv_max,
                vec_m[3 * i + 2] * inv_max,
            ];
            mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
            disp.push(u);
        }
        let vm = if let Some(ref p2_mesh) = p2_mesh_opt {
            let scaled_u: Vec<f64> = vec_m.iter().map(|&v| v * inv_max).collect();
            p2::compute_solid_p2_von_mises(formulation, mesh, p2_mesh, &scaled_u, &mat_exprs, None, features, params)?
        } else {
            compute_solid_von_mises(project.physics.solid.formulation, mesh, &disp, &mat_exprs, None, features, params)?
        };
        let mut result = FieldResult::from_values(mag, project.physics.kind)?;
        result.displacement = Some(Arc::new(disp));
        result.von_mises = Some(Arc::new(vm));
        result.eigenfrequency_hz = Some(freq_hz);
        result.is_p2 = p2_mesh_opt.is_some();

        let stats = SolveStats {
            iterations: subspace_iters,
            final_rel_residual: mode_residuals[m_idx],
            initial_residual: mode_residuals[m_idx],
            time_ms: total_ms,
            dof,
            nnz,
            dirichlet_nodes: dirichlet_dofs,
            converged: mode_residuals[m_idx] <= eig_tol,
            max_iterations: 45,
            external: false,
            ..Default::default()
        };
        let sol = Arc::new(CaseSolution {
            mesh: mesh.clone(),
            features: shared_features.clone(),
            result,
            stats,
            convergence: Vec::new(),
            param_value: Some(freq_hz),
            param_values: Vec::new(),
            physics: project.physics.kind,
            case_label: format!("模态 {} ({:.2} Hz)", m_idx + 1, freq_hz),
            step_index: None,
            step_label: None,
        });
        on_mode(m_idx, n_modes, sol.clone());
        out.push(sol);
    }
    Ok(out)
}

