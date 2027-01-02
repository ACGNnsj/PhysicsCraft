//! 3D incompressible laminar Navier-Stokes (stabilized P1-P1 PSPG+SUPG Picard)
//! and conjugate heat transfer (SUPG advection-diffusion) solvers.

use super::*;
use crate::model::FluidBcKind;

/// Invert a small dense `4×4` real matrix via Gauss-Jordan with partial pivoting.
fn invert_4x4(mut a: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut inv = [[0.0f64; 4]; 4];
    for i in 0..4 {
        inv[i][i] = 1.0;
    }
    for col in 0..4 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..4 {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                piv = r;
            }
        }
        if best <= 1e-30 {
            return [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
        }
        if piv != col {
            a.swap(col, piv);
            inv.swap(col, piv);
        }
        let diag = a[col][col];
        for j in 0..4 {
            a[col][j] /= diag;
            inv[col][j] /= diag;
        }
        for r in 0..4 {
            if r != col {
                let f = a[r][col];
                for j in 0..4 {
                    a[r][j] -= f * a[col][j];
                    inv[r][j] -= f * inv[col][j];
                }
            }
        }
    }
    inv
}

fn extract_block4_precond(a: &Csr, n_nodes: usize) -> Vec<[[f64; 4]; 4]> {
    let mut blocks = Vec::with_capacity(n_nodes);
    for node in 0..n_nodes {
        let base = 4 * node;
        let mut blk = [[0.0f64; 4]; 4];
        for r in 0..4 {
            let row = base + r;
            for k in a.row_ptr[row]..a.row_ptr[row + 1] {
                let c = a.col_idx[k] as usize;
                if c >= base && c < base + 4 {
                    blk[r][c - base] += a.values[k];
                }
            }
        }
        blocks.push(invert_4x4(blk));
    }
    blocks
}

fn apply_block4_precond(blocks: &[[[f64; 4]; 4]], r: &[f64], z: &mut [f64]) {
    for (node, blk) in blocks.iter().enumerate() {
        let base = 4 * node;
        let r0 = r[base];
        let r1 = r[base + 1];
        let r2 = r[base + 2];
        let r3 = r[base + 3];
        for c in 0..4 {
            z[base + c] = blk[c][0] * r0 + blk[c][1] * r1 + blk[c][2] * r2 + blk[c][3] * r3;
        }
    }
}

/// Right-preconditioned real BiCGSTAB for non-symmetric sparse linear systems `A x = b`.
pub(super) fn solve_bicgstab(
    a: &Csr,
    rhs: &[f64],
    x_init: Option<&[f64]>,
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
    precond: impl Fn(&[f64], &mut [f64]),
) -> Result<(Vec<f64>, usize, f64, bool), String> {
    let n = a.n;
    let mut x = match x_init {
        Some(xi) if xi.len() == n => xi.to_vec(),
        _ => vec![0.0f64; n],
    };
    let b_norm = dot(rhs, rhs).sqrt();
    if b_norm <= 1e-30 {
        return Ok((vec![0.0; n], 0, 0.0, true));
    }
    let mut r = vec![0.0f64; n];
    a.matvec(&x, &mut r);
    for i in 0..n {
        r[i] = rhs[i] - r[i];
    }
    let mut rel = dot(&r, &r).sqrt() / b_norm;
    if rel <= tol {
        return Ok((x, 0, rel, true));
    }
    let mut r_hat = r.clone();
    let mut p = vec![0.0f64; n];
    let mut v = vec![0.0f64; n];
    let mut y = vec![0.0f64; n];
    let mut s = vec![0.0f64; n];
    let mut z = vec![0.0f64; n];
    let mut t = vec![0.0f64; n];

    let mut rho_prev = 1.0;
    let mut alpha = 1.0;
    let mut omega: f64 = 1.0;

    for iter in 1..=(max_iter as usize) {
        if iter % 32 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let mut rho = dot(&r_hat, &r);
        let mut restart = iter == 1;
        if rho.abs() <= 1e-30 * dot(&r, &r) || omega.abs() <= 1e-30 {
            r_hat.copy_from_slice(&r);
            rho = dot(&r_hat, &r);
            if rho <= 1e-300 {
                break;
            }
            restart = true;
        }
        if restart {
            p.copy_from_slice(&r);
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }
        precond(&p, &mut y);
        a.matvec(&y, &mut v);
        let rhat_v = dot(&r_hat, &v);
        if rhat_v.abs() <= 1e-300 {
            break;
        }
        alpha = rho / rhat_v;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        rel = dot(&s, &s).sqrt() / b_norm;
        if rel <= tol {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            return Ok((x, iter, rel, true));
        }
        precond(&s, &mut z);
        a.matvec(&z, &mut t);
        let tt = dot(&t, &t);
        if tt <= 1e-300 {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            break;
        }
        omega = dot(&t, &s) / tt;
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        rel = dot(&r, &r).sqrt() / b_norm;
        if rel <= tol {
            return Ok((x, iter, rel, true));
        }
        if omega.abs() <= 1e-300 {
            break;
        }
        rho_prev = rho;
    }
    Ok((x, max_iter as usize, rel, rel <= tol))
}

#[inline]
fn is_fluid_domain(project: &Project, dom: usize) -> bool {
    project.physics.fluid.fluid_domains.is_empty()
        || project.physics.fluid.fluid_domains.contains(&dom)
}

fn tet_geom_and_mat(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    ti: usize,
    t: &[u32; 4],
    n_mats: usize,
) -> Option<([DVec3; 4], f64, [DVec3; 4], DVec3, usize, usize)> {
    let pts = [
        DVec3::from_array(mesh.nodes[t[0] as usize]),
        DVec3::from_array(mesh.nodes[t[1] as usize]),
        DVec3::from_array(mesh.nodes[t[2] as usize]),
        DVec3::from_array(mesh.nodes[t[3] as usize]),
    ];
    let (vol, gl) = tet_shape_grads(pts)?;
    let centroid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
    let mid = mesh
        .domains
        .get(dom)
        .map(|d| d.material)
        .or_else(|| features.get(dom).map(|f| f.material))
        .unwrap_or(0)
        .min(n_mats.saturating_sub(1));
    Some((pts, vol, gl, centroid, dom, mid))
}

/// Solve 3D incompressible laminar Navier-Stokes using stabilized P1-P1 PSPG+SUPG Picard iteration.
/// Pack a previous flow `FieldResult` into the node-interleaved AoS 4N state vector
/// `[u_0, v_0, w_0, p_0, u_1, v_1, w_1, p_1, ...]` matching `solve_laminar_flow_impl`.
pub(super) fn pack_flow_state(res: &FieldResult, n: usize) -> Option<Vec<f64>> {
    let vel = res.velocity.as_ref()?;
    if vel.len() != n {
        return None;
    }
    let mut state = vec![0.0f64; 4 * n];
    for i in 0..n {
        let base = 4 * i;
        state[base] = vel[i][0];
        state[base + 1] = vel[i][1];
        state[base + 2] = vel[i][2];
    }
    if let Some(pres) = res.pressure.as_ref() {
        if pres.len() == n {
            for i in 0..n {
                state[4 * i + 3] = pres[i];
            }
        }
    }
    Some(state)
}

pub(super) fn solve_laminar_flow_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    solve_laminar_flow_steady_with_init(project, params, mesh, features, None, cancel, on_progress)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_laminar_flow_steady_with_init(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    init_state: Option<&[f64]>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let (res, stats, conv, _) = solve_laminar_flow_impl(
        project, params, mesh, features, init_state, 0.0, None, cancel, on_progress,
    )?;
    Ok((res, stats, conv))
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn solve_laminar_flow_impl(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    prev_state: Option<&[f64]>,
    inv_dt: f64,
    temp_nl: Option<(&HashMap<usize, super::TempCoeffEntry>, &[f64])>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>, Vec<f64>), String> {
    let start = Instant::now();
    let n = mesh.nodes.len();
    let dof = 4 * n;

    // Parse material density rho and dynamic viscosity mu
    let mut mat_props: Vec<(Expr, Expr)> = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let re = expr::parse(&mat.rho)
            .map_err(|e| format!("材料 '{}' 密度 ρ '{}': {e}", mat.name, mat.rho))?;
        let me = expr::parse(&mat.mu)
            .map_err(|e| format!("材料 '{}' 动力粘度 μ '{}': {e}", mat.name, mat.mu))?;
        mat_props.push((re, me));
    }

    let n_domains = mesh.domains.len().max(1);
    let mut bf_exprs: Vec<[Expr; 3]> = Vec::with_capacity(n_domains);
    for d in 0..n_domains {
        let raw = project.domain_condition_expr(PhysicsKind::LaminarFlow, d);
        let parts = split_vec3_expr(raw, &format!("域 {} 流体体积力", d + 1))?;
        bf_exprs.push([
            expr::parse(&parts[0]).map_err(|e| format!("域 {} 体积力 fx: {e}", d + 1))?,
            expr::parse(&parts[1]).map_err(|e| format!("域 {} 体积力 fy: {e}", d + 1))?,
            expr::parse(&parts[2]).map_err(|e| format!("域 {} 体积力 fz: {e}", d + 1))?,
        ]);
    }

    // Build boundary condition masks (priority: Inlet > Symmetry/Wall > default No-Slip Wall; Outlet fixes pressure)
    let mut is_dir = vec![false; dof];
    let mut dir_val = vec![0.0f64; dof];
    let mut bnd_faces: HashMap<u32, Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.boundary_faces.iter().enumerate() {
        bnd_faces.entry(f.boundary_id).or_default().push(fi);
    }
    let face_normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);

    let mut explicit_fluid_bnds: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for bc in &project.physics.fluid.boundaries {
        explicit_fluid_bnds.insert(bc.boundary);
    }

    // 1) Default no-slip wall on unspecified exterior boundaries
    for f in &mesh.boundary_faces {
        if !explicit_fluid_bnds.contains(&f.boundary_id) {
            for &nid in &f.tri {
                let base = 4 * (nid as usize);
                for c in 0..3 {
                    is_dir[base + c] = true;
                    dir_val[base + c] = 0.0;
                }
            }
        }
    }

    // Track active fluid vs solid nodes for CHT solid-fluid separation
    let mut node_in_fluid = vec![false; n];
    let mut node_in_solid = vec![false; n];
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        let is_fl = is_fluid_domain(project, dom);
        for &nid in tet {
            if is_fl {
                node_in_fluid[nid as usize] = true;
            } else {
                node_in_solid[nid as usize] = true;
            }
        }
    }
    for i in 0..n {
        if !node_in_fluid[i] {
            let base = 4 * i;
            for c in 0..4 {
                is_dir[base + c] = true;
                dir_val[base + c] = 0.0;
            }
        } else if node_in_solid[i] {
            let base = 4 * i;
            for c in 0..3 {
                is_dir[base + c] = true;
                dir_val[base + c] = 0.0;
            }
        }
    }

    // 2) Explicit Wall & Symmetry (per-node area-weighted normal; oblique uses penalty u·n = 0)
    let mut oblique_symmetry: Vec<(u32, DVec3)> = Vec::new();
    for bc in &project.physics.fluid.boundaries {
        let Some(faces) = bnd_faces.get(&bc.boundary) else { continue };
        match bc.kind {
            FluidBcKind::Wall => {
                for &fi in faces {
                    for &nid in &mesh.boundary_faces[fi].tri {
                        let base = 4 * (nid as usize);
                        for c in 0..3 {
                            is_dir[base + c] = true;
                            dir_val[base + c] = 0.0;
                        }
                    }
                }
            }
            FluidBcKind::Symmetry => {
                let mut node_nrm: HashMap<u32, DVec3> = HashMap::new();
                for &fi in faces {
                    let Some(nrm) = face_normals[fi] else { continue };
                    let tri = mesh.boundary_faces[fi].tri;
                    let p0 = DVec3::from_array(mesh.nodes[tri[0] as usize]);
                    let p1 = DVec3::from_array(mesh.nodes[tri[1] as usize]);
                    let p2 = DVec3::from_array(mesh.nodes[tri[2] as usize]);
                    let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
                    for &nid in &tri {
                        *node_nrm.entry(nid).or_insert(DVec3::ZERO) += nrm * area.max(1e-30);
                    }
                }
                for (nid, acc) in node_nrm {
                    let len = acc.length();
                    if len <= 1e-30 {
                        continue;
                    }
                    let u_n = acc / len;
                    let axis = dominant_axis_index(u_n);
                    let comp = [u_n.x, u_n.y, u_n.z][axis].abs();
                    if comp >= 0.999 {
                        let idx = 4 * (nid as usize) + axis;
                        is_dir[idx] = true;
                        dir_val[idx] = 0.0;
                    } else {
                        oblique_symmetry.push((nid, u_n));
                    }
                }
            }
            _ => {}
        }
    }

    // 3) Explicit Inlet (overrides wall at inlet perimeter for clean plug flow, or preserves wall?
    // Actually standard FEM: Wall wins on inlet-wall edges if applied after, OR Inlet wins on inlet interior.
    // Let's apply Inlet ONLY on nodes not already pinned by Wall, UNLESS all nodes of the inlet face would be pinned!)
    let mut has_pressure_pin = false;
    for bc in &project.physics.fluid.boundaries {
        let Some(faces) = bnd_faces.get(&bc.boundary) else { continue };
        match bc.kind {
            FluidBcKind::Inlet => {
                let ex = [
                    expr::parse(&bc.velocity[0]).map_err(|e| format!("边界 {} 入口速度 ux: {e}", bc.boundary))?,
                    expr::parse(&bc.velocity[1]).map_err(|e| format!("边界 {} 入口速度 uy: {e}", bc.boundary))?,
                    expr::parse(&bc.velocity[2]).map_err(|e| format!("边界 {} 入口速度 uz: {e}", bc.boundary))?,
                ];
                let mut inlet_nodes: Vec<u32> = faces
                    .iter()
                    .flat_map(|&fi| mesh.boundary_faces[fi].tri)
                    .collect();
                inlet_nodes.sort_unstable();
                inlet_nodes.dedup();
                let any_free = inlet_nodes.iter().any(|&nid| !is_dir[4 * (nid as usize)]);
                for nid in inlet_nodes {
                    let base = 4 * (nid as usize);
                    if any_free && is_dir[base] && is_dir[base + 1] && is_dir[base + 2] {
                        // Keep no-slip wall on wall-inlet corners when interior inlet nodes exist.
                        continue;
                    }
                    let pt = DVec3::from_array(mesh.nodes[nid as usize]);
                    for c in 0..3 {
                        is_dir[base + c] = true;
                        dir_val[base + c] = eval_spatial(&ex[c], params, pt)?;
                    }
                }
            }
            FluidBcKind::Outlet => {
                let ep = expr::parse(&bc.pressure)
                    .map_err(|e| format!("边界 {} 出口压力 p: {e}", bc.boundary))?;
                for &fi in faces {
                    for &nid in &mesh.boundary_faces[fi].tri {
                        let pt = DVec3::from_array(mesh.nodes[nid as usize]);
                        let idx = 4 * (nid as usize) + 3;
                        is_dir[idx] = true;
                        dir_val[idx] = eval_spatial(&ep, params, pt)?;
                        has_pressure_pin = true;
                    }
                }
            }
            _ => {}
        }
    }
    if !has_pressure_pin && n > 0 {
        is_dir[3] = true;
        dir_val[3] = 0.0;
    }

    // Precompute per-tet geometry and material scalars
    struct TetFluid {
        nodes: [u32; 4],
        vol: f64,
        h_e: f64,
        gl: [DVec3; 4],
        rho: f64,
        mu: f64,
        bf: [f64; 3],
    }
    let mut tets_f = Vec::with_capacity(mesh.tets.len());
    let mut max_mu = 0.0f64;
    let mut avg_h = 0.0f64;
    for (ti, t) in mesh.tets.iter().enumerate() {
        let Some((_pts, vol, gl, centroid, dom, mid)) =
            tet_geom_and_mat(mesh, features, ti, t, mat_props.len())
        else {
            continue;
        };
        if !is_fluid_domain(project, dom) {
            continue;
        }
        let rho = eval_spatial(&mat_props[mid].0, params, centroid)?;
        let mut mu = eval_spatial(&mat_props[mid].1, params, centroid)?;
        if let Some((coeffs, t_vals)) = temp_nl {
            if let Some(c) = coeffs.get(&mid) {
                if c.beta_mu.abs() > 0.0 && t_vals.len() == mesh.nodes.len() {
                    let te = 0.25 * (t_vals[t[0] as usize] + t_vals[t[1] as usize]
                        + t_vals[t[2] as usize] + t_vals[t[3] as usize]);
                    mu = crate::model::MaterialDef::eval_mu(mu, c.beta_mu, te, c.t_ref);
                }
            }
        }
        if !(rho > 0.0 && rho.is_finite()) {
            return Err(format!("流体密度 ρ 必须为正数（当前 {rho:.3e}）"));
        }
        if !(mu > 0.0 && mu.is_finite()) {
            return Err(format!("流体动力粘度 μ 必须为正数（当前 {mu:.3e}）"));
        }
        let bf_e = &bf_exprs[dom.min(bf_exprs.len() - 1)];
        let bf = [
            eval_spatial(&bf_e[0], params, centroid)?,
            eval_spatial(&bf_e[1], params, centroid)?,
            eval_spatial(&bf_e[2], params, centroid)?,
        ];
        let h_e = (6.0 * vol / std::f64::consts::PI).cbrt().max(1e-9);
        max_mu = max_mu.max(mu);
        avg_h += h_e;
        tets_f.push(TetFluid { nodes: *t, vol, h_e, gl, rho, mu, bf });
    }
    if tets_f.is_empty() {
        return Err("流体域中不包含有效四面体单元，请检查流体域选择".to_owned());
    }
    let sym_penalty = 1e6 * max_mu.max(1e-6) * (avg_h / tets_f.len() as f64).max(1e-6);

    let tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-6)
        .clamp(1e-10, 1e-2);
    let lin_tol = (tol * 0.2).clamp(1e-9, 1e-5);
    let max_lin_iter = project.study.max_iterations.clamp(200, 20_000);
    let picard_tol = tol.clamp(1e-5, 1e-3);

    let mut state = match prev_state {
        Some(ps) if ps.len() == dof => ps.to_vec(),
        _ => vec![0.0f64; dof],
    };
    for i in 0..dof {
        if is_dir[i] {
            state[i] = dir_val[i];
        }
    }

    let mut conv = Vec::new();
    let mut total_iters = 0usize;
    let mut final_rel = 1.0;
    let mut converged = false;
    let mut last_nnz = 0usize;
    let nl_cfg = &project.study.nonlinear;
    let use_newton = nl_cfg.kind == NonlinearSolverKind::DampedNewton;
    let max_nl = if inv_dt > 0.0 {
        nl_cfg.max_iterations.clamp(1, 500).min(12) as usize
    } else {
        nl_cfg.max_iterations.clamp(1, 500) as usize
    };
    let default_nl_tol = crate::model::NonlinearSolverConfig::default().rel_tol;
    let nl_tol = if use_newton || (nl_cfg.rel_tol - default_nl_tol).abs() > 1e-15 {
        nl_cfg.rel_tol.clamp(1e-12, 1e-2)
    } else {
        picard_tol
    };
    let init_alpha = nl_cfg.initial_damping.clamp(1e-4, 1.0);
    let min_alpha = nl_cfg.min_damping.clamp(1e-8, init_alpha);
    let armijo_c = nl_cfg.armijo_c.clamp(1e-6, 0.5);

    let assemble_flow = |st: &[f64], include_newton_jac: bool| -> Result<(Csr, Vec<f64>, Vec<f64>), String> {
        let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(tets_f.len() * 16 * 8);
        let mut rhs = vec![0.0f64; dof];
        for tf in &tets_f {
            let mut ue = DVec3::ZERO;
            for &nid in &tf.nodes {
                let b = 4 * (nid as usize);
                ue.x += st[b];
                ue.y += st[b + 1];
                ue.z += st[b + 2];
            }
            ue *= 0.25;
            let u_mag = ue.length();
            let nu = tf.mu / tf.rho;
            let t_conv = 2.0 * u_mag / tf.h_e;
            let t_diff = 4.0 * nu / (tf.h_e * tf.h_e);
            let tau = 1.0 / (t_conv * t_conv + t_diff * t_diff).sqrt().max(1e-30);
            let vol = tf.vol;
            let qv = 0.25 * vol;

            let grad_u = if include_newton_jac {
                let mut gu = [[0.0f64; 3]; 3];
                for b in 0..4 {
                    let nb_base = (tf.nodes[b] as usize) * 4;
                    let gb = tf.gl[b];
                    let gba = [gb.x, gb.y, gb.z];
                    for ci in 0..3 {
                        let u_bc = st[nb_base + ci];
                        for cj in 0..3 {
                            gu[ci][cj] += u_bc * gba[cj];
                        }
                    }
                }
                gu
            } else {
                [[0.0f64; 3]; 3]
            };

            for a in 0..4 {
                let na_base = (tf.nodes[a] as usize) * 4;
                let ga = tf.gl[a];
                let u_dot_ga = ue.dot(ga);
                let supg_a = tau * u_dot_ga;
                let pspg_factor = tau / tf.rho;

                // Body force + SUPG/PSPG RHS
                rhs[na_base] += (qv + vol * supg_a) * tf.bf[0];
                rhs[na_base + 1] += (qv + vol * supg_a) * tf.bf[1];
                rhs[na_base + 2] += (qv + vol * supg_a) * tf.bf[2];
                rhs[na_base + 3] +=
                    vol * pspg_factor * (ga.x * tf.bf[0] + ga.y * tf.bf[1] + ga.z * tf.bf[2]);

                // BDF1 lumped velocity mass term (rho / dt) * u^{n+1} = (rho / dt) * u^n
                if inv_dt > 0.0 {
                    let m_node = tf.rho * qv * inv_dt;
                    for c in 0..3 {
                        triplets.push(((na_base + c) as u32, (na_base + c) as u32, m_node));
                        if let Some(ps) = prev_state {
                            rhs[na_base + c] += m_node * ps[na_base + c];
                        }
                    }
                }

                for b in 0..4 {
                    let nb_base = (tf.nodes[b] as usize) * 4;
                    let gb = tf.gl[b];
                    let g_dot = ga.dot(gb);
                    let u_dot_gb = ue.dot(gb);

                    // Momentum: symmetric viscous μ(∇u + ∇uᵀ) + Picard convection + SUPG convection
                    let ga_a = [ga.x, ga.y, ga.z];
                    let gb_a = [gb.x, gb.y, gb.z];
                    let k_conv = vol * tf.rho * (0.25 + supg_a) * u_dot_gb;
                    let k_newt_fac = if include_newton_jac {
                        vol * tf.rho * (0.25 + supg_a) * 0.25
                    } else {
                        0.0
                    };
                    for ci in 0..3 {
                        for cj in 0..3 {
                            let mut val = vol * tf.mu * ga_a[cj] * gb_a[ci];
                            if ci == cj {
                                val += vol * tf.mu * g_dot + k_conv;
                            }
                            if include_newton_jac {
                                // Analytical Newton advection linearization: (δu · ∇) u_k
                                val += k_newt_fac * grad_u[ci][cj];
                            }
                            if val != 0.0 {
                                triplets.push(((na_base + ci) as u32, (nb_base + cj) as u32, val));
                            }
                        }
                    }
                    // Momentum pressure gradient (-int p div(v)) + SUPG pressure
                    let p_col = (nb_base + 3) as u32;
                    triplets.push((na_base as u32, p_col, -qv * ga.x + vol * supg_a * gb.x));
                    triplets.push(((na_base + 1) as u32, p_col, -qv * ga.y + vol * supg_a * gb.y));
                    triplets.push(((na_base + 2) as u32, p_col, -qv * ga.z + vol * supg_a * gb.z));

                    // Continuity (+int q div(u)) + PSPG convection
                    let p_row = (na_base + 3) as u32;
                    let c_conv = vol * tau * u_dot_gb;
                    triplets.push((p_row, nb_base as u32, qv * gb.x + c_conv * ga.x));
                    triplets.push((p_row, (nb_base + 1) as u32, qv * gb.y + c_conv * ga.y));
                    triplets.push((p_row, (nb_base + 2) as u32, qv * gb.z + c_conv * ga.z));

                    // PSPG pressure stabilization
                    let k_pp = vol * pspg_factor * g_dot;
                    triplets.push((p_row, p_col, k_pp));
                }
            }
        }

        for &(nid, u_n) in &oblique_symmetry {
            let base = 4 * (nid as usize);
            let n_arr = [u_n.x, u_n.y, u_n.z];
            for ci in 0..3 {
                for cj in 0..3 {
                    let v = sym_penalty * n_arr[ci] * n_arr[cj];
                    if v != 0.0 {
                        triplets.push(((base + ci) as u32, (base + cj) as u32, v));
                    }
                }
            }
        }
        // Ensure pure-solid nodes (not touched by any fluid tet) have unit diagonals before CSR build
        for i in 0..n {
            if !node_in_fluid[i] {
                for c in 0..4 {
                    let idx = (4 * i + c) as u32;
                    triplets.push((idx, idx, 1.0));
                }
            }
        }
        let a_mat = Csr::from_triplets(dof, triplets)?;
        // Residual R(st) = A_picard(st) * st - rhs (on free DOFs).
        let mut res = vec![0.0f64; dof];
        if include_newton_jac {
            // Recompute residual without the Newton linearization term via a light pass.
            let mut p_trip: Vec<(u32, u32, f64)> = Vec::with_capacity(tets_f.len() * 16 * 8);
            for tf in &tets_f {
                let mut ue = DVec3::ZERO;
                for &nid in &tf.nodes {
                    let b = 4 * (nid as usize);
                    ue.x += st[b];
                    ue.y += st[b + 1];
                    ue.z += st[b + 2];
                }
                ue *= 0.25;
                let u_mag = ue.length();
                let nu = tf.mu / tf.rho;
                let t_conv = 2.0 * u_mag / tf.h_e;
                let t_diff = 4.0 * nu / (tf.h_e * tf.h_e);
                let tau = 1.0 / (t_conv * t_conv + t_diff * t_diff).sqrt().max(1e-30);
                let vol = tf.vol;
                let qv = 0.25 * vol;
                for a in 0..4 {
                    let na_base = (tf.nodes[a] as usize) * 4;
                    let ga = tf.gl[a];
                    let supg_a = tau * ue.dot(ga);
                    let pspg_factor = tau / tf.rho;
                    if inv_dt > 0.0 {
                        let m_node = tf.rho * qv * inv_dt;
                        for c in 0..3 {
                            p_trip.push(((na_base + c) as u32, (na_base + c) as u32, m_node));
                        }
                    }
                    for b in 0..4 {
                        let nb_base = (tf.nodes[b] as usize) * 4;
                        let gb = tf.gl[b];
                        let g_dot = ga.dot(gb);
                        let u_dot_gb = ue.dot(gb);
                        let ga_a = [ga.x, ga.y, ga.z];
                        let gb_a = [gb.x, gb.y, gb.z];
                        let k_conv = vol * tf.rho * (0.25 + supg_a) * u_dot_gb;
                        for ci in 0..3 {
                            for cj in 0..3 {
                                let mut val = vol * tf.mu * ga_a[cj] * gb_a[ci];
                                if ci == cj {
                                    val += vol * tf.mu * g_dot + k_conv;
                                }
                                if val != 0.0 {
                                    p_trip.push(((na_base + ci) as u32, (nb_base + cj) as u32, val));
                                }
                            }
                        }
                        let p_col = (nb_base + 3) as u32;
                        p_trip.push((na_base as u32, p_col, -qv * ga.x + vol * supg_a * gb.x));
                        p_trip.push(((na_base + 1) as u32, p_col, -qv * ga.y + vol * supg_a * gb.y));
                        p_trip.push(((na_base + 2) as u32, p_col, -qv * ga.z + vol * supg_a * gb.z));
                        let p_row = (na_base + 3) as u32;
                        let c_conv = vol * tau * u_dot_gb;
                        p_trip.push((p_row, nb_base as u32, qv * gb.x + c_conv * ga.x));
                        p_trip.push((p_row, (nb_base + 1) as u32, qv * gb.y + c_conv * ga.y));
                        p_trip.push((p_row, (nb_base + 2) as u32, qv * gb.z + c_conv * ga.z));
                        p_trip.push((p_row, p_col, vol * pspg_factor * g_dot));
                    }
                }
            }
            for &(nid, u_n) in &oblique_symmetry {
                let base = 4 * (nid as usize);
                let n_arr = [u_n.x, u_n.y, u_n.z];
                for ci in 0..3 {
                    for cj in 0..3 {
                        let v = sym_penalty * n_arr[ci] * n_arr[cj];
                        if v != 0.0 {
                            p_trip.push(((base + ci) as u32, (base + cj) as u32, v));
                        }
                    }
                }
            }
            for i in 0..n {
                if !node_in_fluid[i] {
                    for c in 0..4 {
                        let idx = (4 * i + c) as u32;
                        p_trip.push((idx, idx, 1.0));
                    }
                }
            }
            let p_mat = Csr::from_triplets(dof, p_trip)?;
            p_mat.matvec(st, &mut res);
        } else {
            a_mat.matvec(st, &mut res);
        }
        for i in 0..dof {
            res[i] = if is_dir[i] { 0.0 } else { res[i] - rhs[i] };
        }
        Ok((a_mat, rhs, res))
    };

    let mut last_solver_used: Option<String> = None;
    let mut solver_diag: Option<String> = None;
    let zero_dir = vec![0.0f64; dof];
    let mut init_res_norm = 0.0f64;

    if use_newton {
        for iter in 1..=max_nl {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED_MSG.to_owned());
            }
            let (j_mat, rhs_vec, res) = assemble_flow(&state, true)?;
            last_nnz = j_mat.values.len();
            let res_norm: f64 = res.iter().map(|v| v * v).sum::<f64>().sqrt();
            if iter == 1 {
                let rhs_norm: f64 = rhs_vec
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !is_dir[*i])
                    .map(|(_, v)| v * v)
                    .sum::<f64>()
                    .sqrt();
                init_res_norm = if inv_dt > 0.0 {
                    res_norm.max(rhs_norm).max(1e-30)
                } else {
                    res_norm.max(1e-30)
                };
            }
            let rel_res = res_norm / init_res_norm;
            final_rel = rel_res;
            conv.push(ConvergencePoint {
                iter,
                residual: res_norm,
                rel_residual: rel_res,
            });
            on_progress(iter, res_norm, rel_res);
            if rel_res <= nl_tol {
                converged = true;
                break;
            }
            let neg_r: Vec<f64> = res.iter().map(|&v| -v).collect();
            let solved = super::solver::solve_linear_nonsymmetric(
                project.study.linear_solver,
                &j_mat,
                &neg_r,
                Some(&is_dir),
                Some(&zero_dir),
                None,
                lin_tol,
                max_lin_iter as usize,
                cancel,
            )?;
            total_iters += solved.iterations;
            last_solver_used = Some(solved.solver_used.to_owned());
            if solver_diag.is_none() {
                solver_diag = solved.diagnostic;
            }
            if !solved.converged && solved.rel_residual > 1e-2 {
                solver_diag = Some(format!(
                    "层流阻尼牛顿第 {iter} 步线性切线求解未收敛（求解器 {}，相对残差 {:.3e}）",
                    solved.solver_used, solved.rel_residual
                ));
                converged = false;
                break;
            }
            let dx = solved.x;
            let mut alpha = init_alpha;
            let mut accepted = false;
            let mut trial = vec![0.0f64; dof];
            while alpha >= min_alpha {
                for i in 0..dof {
                    trial[i] = if is_dir[i] { dir_val[i] } else { state[i] + alpha * dx[i] };
                }
                if let Ok((_, _, r_tr)) = assemble_flow(&trial, false) {
                    let rn_tr: f64 = r_tr.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let rel_tr = rn_tr / init_res_norm;
                    if rn_tr.is_finite()
                        && (rn_tr <= (1.0 - armijo_c * alpha) * res_norm || rel_tr <= nl_tol)
                    {
                        state = trial;
                        final_rel = rel_tr;
                        if rel_tr <= nl_tol {
                            conv.push(ConvergencePoint {
                                iter: iter + 1,
                                residual: rn_tr,
                                rel_residual: rel_tr,
                            });
                            on_progress(iter + 1, rn_tr, rel_tr);
                            converged = true;
                        }
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if converged {
                break;
            }
            if !accepted {
                solver_diag = Some(format!(
                    "层流阻尼牛顿第 {iter} 步 Armijo 回溯阻尼跌破下限 (min_damping={min_alpha:.2e})，相对残差 {final_rel:.3e}"
                ));
                converged = false;
                break;
            }
        }
        if !converged && solver_diag.is_none() {
            solver_diag = Some(format!(
                "层流阻尼牛顿在达到最大迭代数 ({max_nl}) 后仍未收敛，最终相对残差 {final_rel:.3e} > 容差 {nl_tol:.3e}"
            ));
        }
    } else {
        for picard in 1..=max_nl {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED_MSG.to_owned());
            }
            let (a_mat, rhs, _) = assemble_flow(&state, false)?;
            last_nnz = a_mat.values.len();
            let solved = super::solver::solve_linear_nonsymmetric(
                project.study.linear_solver,
                &a_mat,
                &rhs,
                Some(&is_dir),
                Some(&dir_val),
                Some(&state),
                lin_tol,
                max_lin_iter as usize,
                cancel,
            )?;
            let next = solved.x;
            let iters = solved.iterations;
            let lin_rel = solved.rel_residual;
            let lin_ok = solved.converged;
            last_solver_used = Some(solved.solver_used.to_owned());
            if solver_diag.is_none() {
                solver_diag = solved.diagnostic;
            }
            total_iters += iters;
            if !lin_ok && lin_rel > 1e-2 {
                return Err(format!(
                    "层流线性子问题未收敛（Picard {picard}，求解器 {}，相对残差 {lin_rel:.3e}）",
                    solved.solver_used
                ));
            }

            let relax = if picard == 1 { 1.0 } else { 0.75 };
            let mut diff2 = 0.0;
            let mut norm2 = 0.0;
            for i in 0..n {
                for c in 0..3 {
                    let idx = 4 * i + c;
                    let upd = relax * next[idx] + (1.0 - relax) * state[idx];
                    let d = upd - state[idx];
                    diff2 += d * d;
                    norm2 += upd * upd;
                    state[idx] = upd;
                }
                let pidx = 4 * i + 3;
                state[pidx] = relax * next[pidx] + (1.0 - relax) * state[pidx];
            }
            final_rel = diff2.sqrt() / (norm2.sqrt() + 1e-12);
            conv.push(ConvergencePoint {
                iter: picard,
                residual: diff2.sqrt(),
                rel_residual: final_rel,
            });
            on_progress(picard, diff2.sqrt(), final_rel);
            if final_rel <= nl_tol && lin_ok {
                converged = true;
                break;
            }
        }
        if !converged && solver_diag.is_none() {
            solver_diag = Some(format!(
                "层流 Picard 在达到最大迭代数 ({max_nl}) 后仍未收敛，最终相对残差 {final_rel:.3e} > 容差 {nl_tol:.3e}"
            ));
        }
    }

    let mut vel = Vec::with_capacity(n);
    let mut pres = Vec::with_capacity(n);
    let mut mag = Vec::with_capacity(n);
    for i in 0..n {
        let u = [state[4 * i], state[4 * i + 1], state[4 * i + 2]];
        mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
        vel.push(u);
        pres.push(state[4 * i + 3]);
    }
    let mut result = FieldResult::from_values(mag, PhysicsKind::LaminarFlow)?;
    result.velocity = Some(Arc::new(vel));
    result.pressure = Some(Arc::new(pres));
    let dir_count = is_dir.iter().filter(|&&d| d).count();
    let stats = SolveStats {
        iterations: total_iters,
        final_rel_residual: final_rel,
        initial_residual: conv.first().map(|c| c.residual).unwrap_or(1.0),
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof,
        nnz: last_nnz,
        dirichlet_nodes: dir_count,
        converged,
        max_iterations: max_nl as u32,
        external: false,
        linear_solver_used: last_solver_used,
        solver_diagnostic: solver_diag,
    };
    Ok((result, stats, conv, state))
}

/// Solve steady Conjugate Heat Transfer: Segregated (LaminarFlow -> SUPG Energy)
/// or Monolithic FullyCoupled (`[u, v, w, p, T]` global coupled Jacobian).
pub(super) fn solve_conjugate_heat_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    solve_conjugate_heat_steady_with_init(project, params, mesh, features, None, None, cancel, on_progress)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_conjugate_heat_steady_with_init(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    init_flow: Option<&[f64]>,
    init_temp: Option<&[f64]>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    if project.study.nonlinear.coupling == CouplingStrategy::FullyCoupled {
        if project.study.nonlinear.kind == NonlinearSolverKind::Picard {
            return Err(
                "共轭传热全耦合（FullyCoupled）需要阻尼牛顿（DampedNewton）非线性求解器，请切换为 DampedNewton 或改为分离式（Segregated）耦合。"
                    .to_owned(),
            );
        }
        return solve_conjugate_heat_fully_coupled_with_init(
            project, params, mesh, features, init_flow, init_temp, cancel, on_progress,
        );
    }
    let start = Instant::now();
    let nl_coeffs = super::parse_temp_coeffs_for_kind(project, params, PhysicsKind::ConjugateHeatTransfer)?;
    let has_nl = !nl_coeffs.is_empty();
    let (flow_res, mut flow_stats, mut conv) =
        solve_laminar_flow_steady_with_init(project, params, mesh, features, init_flow, cancel, &mut |_, _, _| {})?;
    let vel = flow_res
        .velocity
        .clone()
        .ok_or_else(|| "层流速度场缺失".to_owned())?;
    let pres = flow_res.pressure.clone();
    let (mut result, mut stats) =
        solve_cht_energy_step(project, params, mesh, features, vel, pres, None, 0.0, None, cancel)?;
    let mut total_iters = flow_stats.iterations + stats.iterations;
    let init_res = flow_stats.initial_residual;
    if has_nl {
        let nl_cfg = &project.study.nonlinear;
        let max_outer = nl_cfg.max_iterations.clamp(1, 500) as usize;
        let default_nl_tol = crate::model::NonlinearSolverConfig::default().rel_tol;
        let nl_tol = if (nl_cfg.rel_tol - default_nl_tol).abs() > 1e-15 {
            nl_cfg.rel_tol.clamp(1e-12, 1e-2)
        } else {
            expr::eval(&project.study.tolerance, params)
                .unwrap_or(1e-4)
                .clamp(1e-8, 1e-2)
        };
        let mut t_cur = result.values.clone();
        let mut nl_ok = false;
        for outer in 1..=max_outer {
            let (fr, fs, _, _) = solve_laminar_flow_impl(
                project, params, mesh, features, None, 0.0, Some((&nl_coeffs, &t_cur)), cancel, &mut |_, _, _| {},
            )?;
            let v_next = fr.velocity.clone().ok_or_else(|| "层流速度场缺失".to_owned())?;
            let (tr, ts) = solve_cht_energy_step(
                project, params, mesh, features, v_next, fr.pressure.clone(), None, 0.0, Some((&nl_coeffs, &t_cur)), cancel,
            )?;
            total_iters += fs.iterations + ts.iterations;
            flow_stats = fs;
            stats = ts;
            let mut max_diff = 0.0f64;
            let mut max_mag = 1.0f64;
            for (c_val, &n_val) in t_cur.iter_mut().zip(&tr.values) {
                max_diff = max_diff.max((n_val - *c_val).abs());
                max_mag = max_mag.max(n_val.abs());
                *c_val = 0.3 * *c_val + 0.7 * n_val;
            }
            let rel = max_diff / max_mag;
            conv.push(ConvergencePoint { iter: conv.len() + 1, residual: max_diff, rel_residual: rel });
            on_progress(outer, max_diff, rel);
            result = tr;
            if rel <= nl_tol {
                nl_ok = true;
                break;
            }
        }
        stats.converged = flow_stats.converged && stats.converged && nl_ok;
        if !stats.converged && stats.solver_diagnostic.is_none() {
            stats.solver_diagnostic = Some(format!(
                "CHT 分离式迭代未收敛（outer={max_outer}）"
            ));
        }
    } else {
        on_progress(stats.iterations, stats.final_rel_residual, stats.final_rel_residual);
        conv.push(ConvergencePoint {
            iter: conv.len() + 1,
            residual: stats.final_rel_residual,
            rel_residual: stats.final_rel_residual,
        });
        stats.converged = flow_stats.converged && stats.converged;
    }
    stats.iterations = total_iters;
    stats.initial_residual = init_res;
    stats.time_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((result, stats, conv))
}

/// Monolithic fully-coupled Newton-Raphson solver for Conjugate Heat Transfer:
/// unknowns `[u_0, v_0, w_0, p_0, ..., u_{n-1}, ..., p_{n-1}, T_0, ..., T_{n-1}]` (`5 * n` DOFs).
struct ChtTet {
    nodes: [u32; 4],
    vol: f64,
    gl: [DVec3; 4],
    h_e: f64,
    rho: f64,
    mu0: f64,
    k0: f64,
    cp: f64,
    bf: [f64; 3],
    q_val: f64,
    dom: usize,
    mid: usize,
    is_fluid: bool,
}

struct ChtCoupledSetup {
    n_domains: usize,
    is_dir: Vec<bool>,
    dir_val: Vec<f64>,
    oblique_symmetry: Vec<(u32, DVec3)>,
    f_t_bc: Vec<f64>,
    ht_bc_trip: Vec<(u32, u32, f64)>,
    explicit_heat_bnds: std::collections::HashSet<u32>,
    active_pairs: Vec<crate::model::IdentityPair>,
    tets_c: Vec<ChtTet>,
    node_in_fluid: Vec<bool>,
    sym_penalty: f64,
}

struct ChtFlowBcs {
    oblique_symmetry: Vec<(u32, DVec3)>,
    has_pressure_pin: bool,
}

fn parse_cht_flow_bcs(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    bnd_faces: &HashMap<u32, Vec<usize>>,
    is_dir: &mut [bool],
    dir_val: &mut [f64],
) -> Result<ChtFlowBcs, String> {
    // Flow boundary conditions
    let face_normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);
    let mut explicit_fluid_bnds: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for bc in &project.physics.fluid.boundaries {
        explicit_fluid_bnds.insert(bc.boundary);
    }
    for f in &mesh.boundary_faces {
        if !explicit_fluid_bnds.contains(&f.boundary_id) {
            for &nid in &f.tri {
                let base = 4 * (nid as usize);
                for c in 0..3 {
                    is_dir[base + c] = true;
                    dir_val[base + c] = 0.0;
                }
            }
        }
    }
    // Pass 1: Wall & Symmetry (per-boundary normals) before Inlet so boundary-list order never affects precedence
    let mut oblique_symmetry: Vec<(u32, DVec3)> = Vec::new();
    let mut sym_boundary_normals: Vec<HashMap<u32, DVec3>> = Vec::new();
    for bc in &project.physics.fluid.boundaries {
        let Some(faces) = bnd_faces.get(&bc.boundary) else { continue };
        match bc.kind {
            FluidBcKind::Wall => {
                for &fi in faces {
                    for &nid in &mesh.boundary_faces[fi].tri {
                        let base = 4 * (nid as usize);
                        for c in 0..3 {
                            is_dir[base + c] = true;
                            dir_val[base + c] = 0.0;
                        }
                    }
                }
            }
            FluidBcKind::Symmetry => {
                let mut local_sym: HashMap<u32, DVec3> = HashMap::new();
                for &fi in faces {
                    let Some(nf) = face_normals[fi] else { continue };
                    for &nid in &mesh.boundary_faces[fi].tri {
                        *local_sym.entry(nid).or_insert(DVec3::ZERO) += nf;
                    }
                }
                sym_boundary_normals.push(local_sym);
            }
            _ => {}
        }
    }
    // Pass 2: Inlet & Outlet
    let mut has_pressure_pin = false;
    for bc in &project.physics.fluid.boundaries {
        let Some(faces) = bnd_faces.get(&bc.boundary) else { continue };
        match bc.kind {
            FluidBcKind::Inlet => {
                let ex = [
                    expr::parse(&bc.velocity[0])
                        .map_err(|e| format!("边界 {} 入口速度 ux: {e}", bc.boundary))?,
                    expr::parse(&bc.velocity[1])
                        .map_err(|e| format!("边界 {} 入口速度 uy: {e}", bc.boundary))?,
                    expr::parse(&bc.velocity[2])
                        .map_err(|e| format!("边界 {} 入口速度 uz: {e}", bc.boundary))?,
                ];
                let mut inlet_nodes: Vec<u32> = faces
                    .iter()
                    .flat_map(|&fi| mesh.boundary_faces[fi].tri)
                    .collect();
                inlet_nodes.sort_unstable();
                inlet_nodes.dedup();
                let any_free = inlet_nodes.iter().any(|&nid| !is_dir[4 * (nid as usize)]);
                for nid in inlet_nodes {
                    let base = 4 * (nid as usize);
                    if any_free && is_dir[base] && is_dir[base + 1] && is_dir[base + 2] {
                        continue;
                    }
                    let pt = DVec3::from_array(mesh.nodes[nid as usize]);
                    for c in 0..3 {
                        is_dir[base + c] = true;
                        dir_val[base + c] = eval_spatial(&ex[c], params, pt)?;
                    }
                }
            }
            FluidBcKind::Outlet => {
                let ex = expr::parse(&bc.pressure)
                    .map_err(|e| format!("边界 {} 出口压力 p: {e}", bc.boundary))?;
                for &fi in faces {
                    for &nid in &mesh.boundary_faces[fi].tri {
                        let pt = DVec3::from_array(mesh.nodes[nid as usize]);
                        let pv = eval_spatial(&ex, params, pt)?;
                        is_dir[4 * (nid as usize) + 3] = true;
                        dir_val[4 * (nid as usize) + 3] = pv;
                        has_pressure_pin = true;
                    }
                }
            }
            _ => {}
        }
    }
    for local_sym in &sym_boundary_normals {
        for (&nid, &n_acc) in local_sym {
            let base = 4 * (nid as usize);
            if is_dir[base] && is_dir[base + 1] && is_dir[base + 2] {
                continue;
            }
            let n_len = n_acc.length();
            if n_len <= 1e-12 {
                continue;
            }
            let u_n = n_acc / n_len;
            let ax = u_n.x.abs();
            let ay = u_n.y.abs();
            let az = u_n.z.abs();
            if ax >= 0.9999 {
                is_dir[base] = true;
                dir_val[base] = 0.0;
            } else if ay >= 0.9999 {
                is_dir[base + 1] = true;
                dir_val[base + 1] = 0.0;
            } else if az >= 0.9999 {
                is_dir[base + 2] = true;
                dir_val[base + 2] = 0.0;
            } else {
                oblique_symmetry.push((nid, u_n));
            }
        }
    }

    Ok(ChtFlowBcs { oblique_symmetry, has_pressure_pin })
}

struct ChtHeatBcs {
    ht_bc_trip: Vec<(u32, u32, f64)>,
    f_t_bc: Vec<f64>,
    t_constrained: Vec<bool>,
    explicit_heat_bnds: std::collections::HashSet<u32>,
}

#[allow(clippy::too_many_arguments)]
fn parse_cht_heat_bcs(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    bnd_faces: &HashMap<u32, Vec<usize>>,
    n: usize,
    n_flow: usize,
    is_dir: &mut [bool],
    dir_val: &mut [f64],
) -> Result<ChtHeatBcs, String> {
    // Heat boundary conditions
    let mut ht_bc_trip: Vec<(u32, u32, f64)> = Vec::new();
    let mut f_t_bc = vec![0.0f64; n];
    let mut t_constrained = vec![false; n];
    let mut explicit_heat_bnds: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for bc in &project.physics.heat.boundaries {
        explicit_heat_bnds.insert(bc.boundary);
        let Some(faces) = bnd_faces.get(&bc.boundary) else { continue };
        match bc.kind {
            HeatBcKind::Temperature => {
                let ex = expr::parse(&bc.value)
                    .map_err(|e| format!("边界 {} 温度 '{}': {e}", bc.boundary, bc.value))?;
                for &fi in faces {
                    for &nid in &mesh.boundary_faces[fi].tri {
                        let pt = DVec3::from_array(mesh.nodes[nid as usize]);
                        let tv = eval_spatial(&ex, params, pt)?;
                        assign_dirichlet(
                            &mut is_dir[n_flow..],
                            &mut dir_val[n_flow..],
                            nid,
                            tv,
                            &format!("边界 {} 温度", bc.boundary),
                        )?;
                        t_constrained[nid as usize] = true;
                    }
                }
            }
            HeatBcKind::HeatFlux => {
                let ex = expr::parse(&bc.value)
                    .map_err(|e| format!("边界 {} 热通量 '{}': {e}", bc.boundary, bc.value))?;
                for &fi in faces {
                    let f = &mesh.boundary_faces[fi];
                    let p0 = DVec3::from_array(mesh.nodes[f.tri[0] as usize]);
                    let p1 = DVec3::from_array(mesh.nodes[f.tri[1] as usize]);
                    let p2 = DVec3::from_array(mesh.nodes[f.tri[2] as usize]);
                    let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
                    let qv = eval_spatial(&ex, params, (p0 + p1 + p2) / 3.0)?;
                    for &nid in &f.tri {
                        f_t_bc[nid as usize] += (area / 3.0) * qv;
                    }
                }
            }
            HeatBcKind::Convection => {
                let eh = expr::parse(&bc.h)?;
                let et = expr::parse(&bc.t_inf)?;
                for &fi in faces {
                    let f = &mesh.boundary_faces[fi];
                    let p0 = DVec3::from_array(mesh.nodes[f.tri[0] as usize]);
                    let p1 = DVec3::from_array(mesh.nodes[f.tri[1] as usize]);
                    let p2 = DVec3::from_array(mesh.nodes[f.tri[2] as usize]);
                    let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
                    let c = (p0 + p1 + p2) / 3.0;
                    let hv = eval_spatial(&eh, params, c)?;
                    if !hv.is_finite() || hv < 0.0 {
                        return Err(format!("边界 {} 对流系数 h 必须为非负有限数值（当前 {hv}）", bc.boundary));
                    }
                    let tv = eval_spatial(&et, params, c)?;
                    for a in 0..3 {
                        f_t_bc[f.tri[a] as usize] += (area / 3.0) * hv * tv;
                        if hv > 0.0 {
                            t_constrained[f.tri[a] as usize] = true;
                        }
                        for b in 0..3 {
                            let w = if a == b { area / 6.0 } else { area / 12.0 };
                            ht_bc_trip.push((f.tri[a], f.tri[b], w * hv));
                        }
                    }
                }
            }
        }
    }
    Ok(ChtHeatBcs { ht_bc_trip, f_t_bc, t_constrained, explicit_heat_bnds })
}

fn prepare_cht_coupled_setup(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
) -> Result<ChtCoupledSetup, String> {
    let n = mesh.nodes.len();
    let n_flow = 4 * n;
    let dof = 5 * n;

    // Parse material properties (rho, mu, k, cp)
    let mut mat_props: Vec<(Expr, Expr, Expr, Expr)> = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let re = expr::parse(&mat.rho)
            .map_err(|e| format!("材料 '{}' 密度 ρ '{}': {e}", mat.name, mat.rho))?;
        let me = expr::parse(&mat.mu)
            .map_err(|e| format!("材料 '{}' 动力粘度 μ '{}': {e}", mat.name, mat.mu))?;
        let ke = expr::parse(&mat.k)
            .map_err(|e| format!("材料 '{}' 导热系数 k '{}': {e}", mat.name, mat.k))?;
        let ce = expr::parse(&mat.cp)
            .map_err(|e| format!("材料 '{}' 比热容 Cp '{}': {e}", mat.name, mat.cp))?;
        mat_props.push((re, me, ke, ce));
    }

    let n_domains = mesh.domains.len().max(1);
    let mut bf_exprs: Vec<[Expr; 3]> = Vec::with_capacity(n_domains);
    let mut q_exprs: Vec<Expr> = Vec::with_capacity(n_domains);
    for d in 0..n_domains {
        let raw = project.domain_condition_expr(PhysicsKind::LaminarFlow, d);
        let parts = split_vec3_expr(raw, &format!("域 {} 流体体积力", d + 1))?;
        bf_exprs.push([
            expr::parse(&parts[0]).map_err(|e| format!("域 {} 体积力 fx: {e}", d + 1))?,
            expr::parse(&parts[1]).map_err(|e| format!("域 {} 体积力 fy: {e}", d + 1))?,
            expr::parse(&parts[2]).map_err(|e| format!("域 {} 体积力 fz: {e}", d + 1))?,
        ]);
        let qraw = project.domain_condition_expr(PhysicsKind::HeatTransfer, d);
        q_exprs.push(expr::parse(qraw).map_err(|e| format!("域 {} 热源项: {e}", d + 1))?);
    }

    let mut is_dir = vec![false; dof];
    let mut dir_val = vec![0.0f64; dof];
    let mut bnd_faces: HashMap<u32, Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.boundary_faces.iter().enumerate() {
        bnd_faces.entry(f.boundary_id).or_default().push(fi);
    }
    let ChtFlowBcs { oblique_symmetry, has_pressure_pin } =
        parse_cht_flow_bcs(project, params, mesh, &bnd_faces, &mut is_dir, &mut dir_val)?;
    let ChtHeatBcs { ht_bc_trip, f_t_bc, t_constrained, explicit_heat_bnds } =
        parse_cht_heat_bcs(project, params, mesh, &bnd_faces, n, n_flow, &mut is_dir, &mut dir_val)?;
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);

    // Precompute tet geometry and base material props
    let mut tets_c = Vec::with_capacity(mesh.tets.len());
    let mut node_in_fluid = vec![false; n];
    let mut node_in_solid = vec![false; n];
    let mut mu_max = 0.0f64;
    let mut h_min = f64::INFINITY;
    for (ti, t) in mesh.tets.iter().enumerate() {
        let Some((_pts, vol, gl, centroid, dom, mid)) =
            tet_geom_and_mat(mesh, features, ti, t, mat_props.len())
        else {
            continue;
        };
        let is_fluid = is_fluid_domain(project, dom);
        let rho = eval_spatial(&mat_props[mid].0, params, centroid)?;
        let k0 = eval_spatial(&mat_props[mid].2, params, centroid)?;
        let cp = eval_spatial(&mat_props[mid].3, params, centroid)?;
        let mu0 = if is_fluid {
            eval_spatial(&mat_props[mid].1, params, centroid)?
        } else {
            0.0
        };
        if !(rho > 0.0 && k0 > 0.0 && cp > 0.0) || (is_fluid && !(mu0 > 0.0)) {
            return Err("共轭传热材料参数要求 ρ、k、Cp 为正数，且流体域 μ 必须为正数".to_owned());
        }
        if is_fluid {
            for &nid in t {
                node_in_fluid[nid as usize] = true;
            }
            mu_max = mu_max.max(mu0);
        } else {
            for &nid in t {
                node_in_solid[nid as usize] = true;
            }
        }
        let h_e = (6.0 * vol / std::f64::consts::PI).cbrt().max(1e-9);
        if is_fluid {
            h_min = h_min.min(h_e);
        }
        let bf_e = &bf_exprs[dom.min(bf_exprs.len() - 1)];
        let bf = [
            eval_spatial(&bf_e[0], params, centroid)?,
            eval_spatial(&bf_e[1], params, centroid)?,
            eval_spatial(&bf_e[2], params, centroid)?,
        ];
        let q_val = eval_spatial(&q_exprs[dom.min(q_exprs.len() - 1)], params, centroid)?;
        tets_c.push(ChtTet {
            nodes: *t,
            vol,
            gl,
            h_e,
            rho,
            mu0,
            k0,
            cp,
            bf,
            q_val,
            dom,
            mid,
            is_fluid,
        });
    }
    if tets_c.iter().all(|t| !t.is_fluid) {
        return Err("共轭传热全耦合模式至少需要一个流体域".to_owned());
    }
    for i in 0..n {
        if !node_in_fluid[i] {
            for c in 0..4 {
                is_dir[4 * i + c] = true;
                dir_val[4 * i + c] = 0.0;
            }
        } else if node_in_solid[i] {
            // Shared solid-fluid interface node: enforce no-slip u = v = w = 0
            for c in 0..3 {
                is_dir[4 * i + c] = true;
                dir_val[4 * i + c] = 0.0;
            }
        }
    }
    if !has_pressure_pin {
        if let Some(pin_i) = (0..n).find(|&i| node_in_fluid[i]) {
            is_dir[4 * pin_i + 3] = true;
            dir_val[4 * pin_i + 3] = 0.0;
        }
    }
    // Validate thermal component constraints BEFORE warm start / Newton so unconstrained models fail closed
    let mut thermal_coupled_edges = Vec::new();
    if !active_pairs.is_empty() {
        let unit_k = vec![1.0f64; features.len().max(1)];
        let mut dummy_trip = Vec::new();
        super::assemble_identity_pairs_with_measure(
            mesh,
            &active_pairs,
            &explicit_heat_bnds,
            &unit_k,
            1,
            true,
            false,
            params,
            &mut dummy_trip,
            &mut thermal_coupled_edges,
        )?;
    }
    super::validate_component_constraints(
        n,
        &mesh.tets,
        &thermal_coupled_edges,
        &t_constrained,
        "共轭传热问题缺少热边界约束：每个独立连通域至少需要设置一个固定温度或对流换热边界条件。",
    )?;

    let sym_penalty = 1e6 * mu_max.max(1e-6) * h_min.max(1e-6);
    Ok(ChtCoupledSetup {
        n_domains,
        is_dir,
        dir_val,
        oblique_symmetry,
        f_t_bc,
        ht_bc_trip,
        explicit_heat_bnds,
        active_pairs,
        tets_c,
        node_in_fluid,
        sym_penalty,
    })
}

#[allow(clippy::too_many_arguments)]
fn assemble_cht_coupled_system(
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    setup: &ChtCoupledSetup,
    nl_coeffs: &HashMap<usize, TempCoeffEntry>,
    use_newton_adv: bool,
    x: &[f64],
    need_jac: bool,
) -> Result<(Vec<f64>, Option<Csr>, f64, f64), String> {
    let n = mesh.nodes.len();
    let n_flow = 4 * n;
    let dof = 5 * n;
    let n_domains = setup.n_domains;
    let is_dir = &setup.is_dir;
    let oblique_symmetry = &setup.oblique_symmetry;
    let f_t_bc = &setup.f_t_bc;
    let ht_bc_trip = &setup.ht_bc_trip;
    let explicit_heat_bnds = &setup.explicit_heat_bnds;
    let active_pairs = &setup.active_pairs;
    let tets_c = &setup.tets_c;
    let node_in_fluid = &setup.node_in_fluid;
    let sym_penalty = setup.sym_penalty;

    let mut res = vec![0.0f64; dof];
    let mut ref_f_sq = 0.0f64;
    let mut ref_t_sq = 0.0f64;
    let mut jac_trip = if need_jac {
        Vec::with_capacity(tets_c.len() * 160 + ht_bc_trip.len())
    } else {
        Vec::new()
    };
    let mut dom_k = vec![1.0f64; n_domains];

    for tc in tets_c {
        let te = 0.25
            * (x[n_flow + tc.nodes[0] as usize]
                + x[n_flow + tc.nodes[1] as usize]
                + x[n_flow + tc.nodes[2] as usize]
                + x[n_flow + tc.nodes[3] as usize]);
        let (mut mu, mut dmu_dt) = (tc.mu0, 0.0);
        let (mut k_val, mut dk_dt) = (tc.k0, 0.0);
        if let Some(c) = nl_coeffs.get(&tc.mid) {
            if c.beta_mu.abs() > 0.0 {
                (mu, dmu_dt) = crate::model::MaterialDef::eval_mu_and_dmu(tc.mu0, c.beta_mu, te, c.t_ref);
            }
            if c.alpha_k.abs() > 0.0 {
                (k_val, dk_dt) = crate::model::MaterialDef::eval_k_and_dk(tc.k0, c.alpha_k, te, c.t_ref);
            }
        }
        if tc.dom < dom_k.len() {
            dom_k[tc.dom] = k_val;
        }

        let vol = tc.vol;
        let qv = 0.25 * vol;
        let rho_cp = tc.rho * tc.cp;

        // Compute grad T
        let mut grad_t = DVec3::ZERO;
        for b in 0..4 {
            grad_t += tc.gl[b] * x[n_flow + tc.nodes[b] as usize];
        }

        // Velocity averages & gradients on fluid elements
        let mut ue = DVec3::ZERO;
        let mut grad_u = [[0.0f64; 3]; 3];
        let mut pe = 0.0f64;
        let mut grad_p = DVec3::ZERO;
        if tc.is_fluid {
            for b in 0..4 {
                let nb_base = 4 * (tc.nodes[b] as usize);
                let gb = tc.gl[b];
                let gba = [gb.x, gb.y, gb.z];
                ue.x += x[nb_base];
                ue.y += x[nb_base + 1];
                ue.z += x[nb_base + 2];
                pe += x[nb_base + 3];
                grad_p += gb * x[nb_base + 3];
                for ci in 0..3 {
                    let u_bc = x[nb_base + ci];
                    for cj in 0..3 {
                        grad_u[ci][cj] += u_bc * gba[cj];
                    }
                }
            }
            ue *= 0.25;
            pe *= 0.25;
        }
        let div_u = grad_u[0][0] + grad_u[1][1] + grad_u[2][2];
        let u_mag = ue.length();
        let nu = mu / tc.rho;
        let tau_f = if tc.is_fluid {
            let tc_f = 2.0 * u_mag / tc.h_e;
            let td_f = 4.0 * nu / (tc.h_e * tc.h_e);
            1.0 / (tc_f * tc_f + td_f * td_f).sqrt().max(1e-30)
        } else {
            0.0
        };
        let tau_t = if tc.is_fluid && u_mag > 1e-15 {
            let alpha_t = k_val / rho_cp;
            let tc_t = 2.0 * u_mag / tc.h_e;
            let td_t = 4.0 * alpha_t / (tc.h_e * tc.h_e);
            1.0 / (tc_t * tc_t + td_t * td_t).sqrt().max(1e-30)
        } else {
            0.0
        };

        let u_dot_grad_t = ue.dot(grad_t);
        let gt_arr = [grad_t.x, grad_t.y, grad_t.z];

        for a in 0..4 {
            let na = tc.nodes[a] as usize;
            let na_f = 4 * na;
            let na_t = n_flow + na;
            let ga = tc.gl[a];
            let ga_a = [ga.x, ga.y, ga.z];
            let u_dot_ga = ue.dot(ga);
            let supg_f = tau_f * u_dot_ga;
            let supg_t = tau_t * u_dot_ga;
            let pspg_fac = tau_f / tc.rho;

            // Energy residual
            let f_t = vol * (0.25 + supg_t) * tc.q_val;
            let adv_t = if tc.is_fluid {
                vol * rho_cp * (0.25 + supg_t) * u_dot_grad_t
            } else {
                0.0
            };
            let diff_t = vol * k_val * ga.dot(grad_t);
            res[na_t] += diff_t + adv_t - f_t;
            if !is_dir[na_t] {
                ref_t_sq += diff_t.abs().max(adv_t.abs()).max(f_t.abs()).powi(2);
            }

            // Flow residual (fluid elements only)
            if tc.is_fluid {
                let ue_a = [ue.x, ue.y, ue.z];
                let gp_a = [grad_p.x, grad_p.y, grad_p.z];
                for ci in 0..3 {
                    let mut visc = 0.0;
                    let mut conv = 0.0;
                    for cj in 0..3 {
                        visc += vol * mu * ga_a[cj] * (grad_u[ci][cj] + grad_u[cj][ci]);
                        conv += ue_a[cj] * grad_u[ci][cj];
                    }
                    let conv_term = vol * tc.rho * (0.25 + supg_f) * conv;
                    let p_term = -vol * pe * ga_a[ci] + vol * supg_f * gp_a[ci];
                    let f_bf = (qv + vol * supg_f) * tc.bf[ci];
                    let r_m = visc + conv_term + p_term - f_bf;
                    res[na_f + ci] += r_m;
                    if !is_dir[na_f + ci] {
                        ref_f_sq += visc.abs().max(conv_term.abs()).max(f_bf.abs()).powi(2);
                    }
                }
                let c_conv_vec = [
                    ue_a[0] * grad_u[0][0] + ue_a[1] * grad_u[0][1] + ue_a[2] * grad_u[0][2],
                    ue_a[0] * grad_u[1][0] + ue_a[1] * grad_u[1][1] + ue_a[2] * grad_u[1][2],
                    ue_a[0] * grad_u[2][0] + ue_a[1] * grad_u[2][1] + ue_a[2] * grad_u[2][2],
                ];
                let f_p = vol * pspg_fac * (ga.x * tc.bf[0] + ga.y * tc.bf[1] + ga.z * tc.bf[2]);
                let r_p = qv * div_u
                    + vol * tau_f * (ga.x * c_conv_vec[0] + ga.y * c_conv_vec[1] + ga.z * c_conv_vec[2])
                    + vol * pspg_fac * ga.dot(grad_p)
                    - f_p;
                res[na_f + 3] += r_p;
                if !is_dir[na_f + 3] {
                    ref_f_sq += r_p.abs().max(f_p.abs()).powi(2);
                }
            }

            if need_jac {
                for b in 0..4 {
                    let nb = tc.nodes[b] as usize;
                    let nb_f = 4 * nb;
                    let nb_t = n_flow + nb;
                    let gb = tc.gl[b];
                    let gb_a = [gb.x, gb.y, gb.z];
                    let g_dot = ga.dot(gb);
                    let u_dot_gb = ue.dot(gb);

                    // (T, T) block
                    let adv_tt = if tc.is_fluid {
                        vol * rho_cp * (0.25 + supg_t) * u_dot_gb
                    } else {
                        0.0
                    };
                    let j_tt = vol * k_val * g_dot + 0.25 * vol * dk_dt * ga.dot(grad_t) + adv_tt;
                    if j_tt != 0.0 {
                        jac_trip.push((na_t as u32, nb_t as u32, j_tt));
                    }

                    if tc.is_fluid {
                        // (T, u) convection coupling block: dR_T/du_{b,cj}
                        let c_tu = vol * rho_cp * (0.25 + supg_t) * 0.25;
                        for cj in 0..3 {
                            let j_tu = c_tu * gt_arr[cj];
                            if j_tu != 0.0 {
                                jac_trip.push((na_t as u32, (nb_f + cj) as u32, j_tu));
                            }
                        }

                        // (flow, flow) block
                        let k_conv = vol * tc.rho * (0.25 + supg_f) * u_dot_gb;
                        let k_newt_fac = if use_newton_adv {
                            vol * tc.rho * (0.25 + supg_f) * 0.25
                        } else {
                            0.0
                        };
                        for ci in 0..3 {
                            for cj in 0..3 {
                                let mut val = vol * mu * ga_a[cj] * gb_a[ci];
                                if ci == cj {
                                    val += vol * mu * g_dot + k_conv;
                                }
                                if use_newton_adv {
                                    val += k_newt_fac * grad_u[ci][cj];
                                }
                                if val != 0.0 {
                                    jac_trip.push(((na_f + ci) as u32, (nb_f + cj) as u32, val));
                                }
                            }
                        }
                        let p_col = (nb_f + 3) as u32;
                        jac_trip.push((na_f as u32, p_col, -qv * ga.x + vol * supg_f * gb.x));
                        jac_trip.push(((na_f + 1) as u32, p_col, -qv * ga.y + vol * supg_f * gb.y));
                        jac_trip.push(((na_f + 2) as u32, p_col, -qv * ga.z + vol * supg_f * gb.z));
                        let p_row = (na_f + 3) as u32;
                        let c_conv = vol * tau_f * u_dot_gb;
                        jac_trip.push((p_row, nb_f as u32, qv * gb.x + c_conv * ga.x));
                        jac_trip.push((p_row, (nb_f + 1) as u32, qv * gb.y + c_conv * ga.y));
                        jac_trip.push((p_row, (nb_f + 2) as u32, qv * gb.z + c_conv * ga.z));
                        jac_trip.push((p_row, p_col, vol * pspg_fac * g_dot));

                        // (flow, T) block: analytical dμ/dT viscous derivative
                        if dmu_dt != 0.0 {
                            for ci in 0..3 {
                                let mut dv = 0.0;
                                for cj in 0..3 {
                                    dv += ga_a[cj] * (grad_u[ci][cj] + grad_u[cj][ci]);
                                }
                                let j_ut = 0.25 * vol * dmu_dt * dv;
                                if j_ut != 0.0 {
                                    jac_trip.push(((na_f + ci) as u32, nb_t as u32, j_ut));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Oblique symmetry penalty
    for &(nid, u_n) in oblique_symmetry {
        let base = 4 * (nid as usize);
        let n_arr = [u_n.x, u_n.y, u_n.z];
        for ci in 0..3 {
            for cj in 0..3 {
                let v = sym_penalty * n_arr[ci] * n_arr[cj];
                if v != 0.0 {
                    let mut acc = 0.0;
                    acc += v * x[base + cj];
                    res[base + ci] += acc;
                    if need_jac {
                        jac_trip.push(((base + ci) as u32, (base + cj) as u32, v));
                    }
                }
            }
        }
    }
    // Pure solid nodes keep unit diagonal on flow DOFs
    for i in 0..n {
        if !node_in_fluid[i] {
            for c in 0..4 {
                let idx = (4 * i + c) as u32;
                if need_jac {
                    jac_trip.push((idx, idx, 1.0));
                }
            }
        }
    }

    // Robin convection BCs on temperature block
    for &(r, c, v) in ht_bc_trip {
        res[n_flow + r as usize] += v * x[n_flow + c as usize];
    }
    for i in 0..n {
        res[n_flow + i] -= f_t_bc[i];
        if !is_dir[n_flow + i] {
            ref_t_sq += f_t_bc[i] * f_t_bc[i];
        }
    }
    if need_jac {
        for &(r, c, v) in ht_bc_trip {
            jac_trip.push((r + n_flow as u32, c + n_flow as u32, v));
        }
    }

    // Identity pair continuity on temperature block
    if !active_pairs.is_empty() {
        let mut p_trip = Vec::new();
        let mut ce = Vec::new();
        assemble_identity_pairs(
            mesh,
            &active_pairs,
            explicit_heat_bnds,
            &dom_k,
            1,
            true,
            params,
            &mut p_trip,
            &mut ce,
        )?;
        for &(r, c, v) in &p_trip {
            res[n_flow + r as usize] += v * x[n_flow + c as usize];
        }
        if need_jac {
            for (r, c, v) in p_trip {
                jac_trip.push((r + n_flow as u32, c + n_flow as u32, v));
            }
        }
    }

    for i in 0..dof {
        if is_dir[i] {
            res[i] = 0.0;
        }
    }
    let jac = if need_jac {
        Some(Csr::from_triplets(dof, jac_trip)?)
    } else {
        None
    };
    Ok((res, jac, ref_f_sq.sqrt(), ref_t_sq.sqrt()))
}

#[allow(clippy::too_many_arguments)]
fn solve_conjugate_heat_fully_coupled_with_init(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    init_flow: Option<&[f64]>,
    init_temp: Option<&[f64]>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let n = mesh.nodes.len();
    let n_flow = 4 * n;
    let dof = 5 * n;
    let nl_cfg = &project.study.nonlinear;
    let max_nl = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let nl_tol = nl_cfg.rel_tol.clamp(1e-12, 1e-2);
    let init_alpha = nl_cfg.initial_damping.clamp(1e-4, 1.0);
    let min_alpha = nl_cfg.min_damping.clamp(1e-8, init_alpha);
    let armijo_c = nl_cfg.armijo_c.clamp(1e-6, 0.5);
    let lin_tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-8)
        .clamp(1e-12, 1e-4)
        .min(nl_tol * 0.05);
    let max_lin_iter = project.study.max_iterations.clamp(200, 30_000) as usize;
    let use_newton_adv = nl_cfg.kind == NonlinearSolverKind::DampedNewton;
    let nl_coeffs =
        super::parse_temp_coeffs_for_kind(project, params, PhysicsKind::ConjugateHeatTransfer)?;
    let setup = prepare_cht_coupled_setup(project, params, mesh, features)?;
    let is_dir = &setup.is_dir;
    let dir_val = &setup.dir_val;

    // Warm start from previous continuation state when provided, otherwise segregated flow + energy pass
    let mut state = vec![0.0f64; dof];
    let mut total_iters = 0usize;
    if let (Some(f_init), Some(t_init)) = (
        init_flow.filter(|f| f.len() == n_flow),
        init_temp.filter(|t| t.len() == n),
    ) {
        state[..n_flow].copy_from_slice(f_init);
        state[n_flow..n_flow + n].copy_from_slice(t_init);
    } else {
    match solve_laminar_flow_impl(project, params, mesh, features, None, 0.0, None, cancel, &mut |_, _, _| {}) {
        Ok((f0, fs0, _, f_state)) => {
            total_iters += fs0.iterations;
            for i in 0..n_flow {
                state[i] = f_state[i];
            }
            if let Some(v0) = f0.velocity {
                match solve_cht_energy_step(
                    project, params, mesh, features, v0, f0.pressure, None, 0.0, None, cancel,
                ) {
                    Ok((t0, ts0)) => {
                        total_iters += ts0.iterations;
                        for i in 0..n {
                            state[n_flow + i] = t0.values[i];
                        }
                    }
                    Err(e) if e == CANCELLED_MSG => return Err(e),
                    Err(_) => {}
                }
            }
        }
        Err(e) if e == CANCELLED_MSG => return Err(e),
        Err(_) => {}
    }
    }
    for i in 0..dof {
        if is_dir[i] {
            state[i] = dir_val[i];
        }
    }

    let eval_system = |x: &[f64], need_jac: bool| -> Result<(Vec<f64>, Option<Csr>, f64, f64), String> {
        assemble_cht_coupled_system(params, mesh, &setup, &nl_coeffs, use_newton_adv, x, need_jac)
    };

    let mut conv = Vec::new();
    let mut last_nnz = 0usize;
    let mut last_solver_used: Option<String> = None;
    let mut solver_diag: Option<String> = None;
    let mut converged = false;
    let mut scale_f = 1.0f64;
    let mut scale_t = 1.0f64;
    let mut init_res = 0.0f64;
    let mut final_rel = 1.0f64;
    let zero_dir = vec![0.0f64; dof];

    for iter in 1..=max_nl {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let (res, jac_opt, ref_f, ref_t) = eval_system(&state, true)?;
        let rf_norm: f64 = res[..n_flow].iter().map(|v| v * v).sum::<f64>().sqrt();
        let rt_norm: f64 = res[n_flow..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if iter == 1 {
            scale_f = ref_f.max(rf_norm).max(1e-12);
            scale_t = ref_t.max(rt_norm).max(1e-12);
            init_res = (rf_norm * rf_norm + rt_norm * rt_norm).sqrt().max(1e-30);
        }
        let rel_f = rf_norm / scale_f;
        let rel_t = rt_norm / scale_t;
        let rel_res = (rel_f * rel_f + rel_t * rel_t).sqrt();
        let raw_res = (rf_norm * rf_norm + rt_norm * rt_norm).sqrt();
        final_rel = rel_res;
        conv.push(ConvergencePoint {
            iter,
            residual: raw_res,
            rel_residual: rel_res,
        });
        on_progress(iter, raw_res, rel_res);
        if rel_res <= nl_tol {
            converged = true;
            break;
        }
        let j_mat = jac_opt.expect("coupled CHT tangent Jacobian requested");
        last_nnz = j_mat.values.len();
        let neg_r: Vec<f64> = res.iter().map(|&v| -v).collect();
        let solved = super::solver::solve_linear_nonsymmetric(
            project.study.linear_solver,
            &j_mat,
            &neg_r,
            Some(&is_dir),
            Some(&zero_dir),
            None,
            lin_tol,
            max_lin_iter,
            cancel,
        )?;
        total_iters += solved.iterations;
        last_solver_used = Some(solved.solver_used.to_owned());
        if solver_diag.is_none() {
            solver_diag = solved.diagnostic;
        }
        if !solved.converged && solved.rel_residual > 1e-2 {
            solver_diag = Some(format!(
                "CHT 全耦合牛顿第 {iter} 步线性求解未收敛（求解器 {}，相对残差 {:.3e}）",
                solved.solver_used, solved.rel_residual
            ));
            converged = false;
            break;
        }
        let dx = solved.x;
        let mut alpha = init_alpha;
        let mut accepted = false;
        let mut trial = vec![0.0f64; dof];
        while alpha >= min_alpha {
            for i in 0..dof {
                trial[i] = if is_dir[i] { dir_val[i] } else { state[i] + alpha * dx[i] };
            }
            if let Ok((r_tr, _, _, _)) = eval_system(&trial, false) {
                let rf_tr = r_tr[..n_flow].iter().map(|v| v * v).sum::<f64>().sqrt() / scale_f;
                let rt_tr = r_tr[n_flow..].iter().map(|v| v * v).sum::<f64>().sqrt() / scale_t;
                let rel_tr = (rf_tr * rf_tr + rt_tr * rt_tr).sqrt();
                if rel_tr.is_finite()
                    && (rel_tr <= (1.0 - armijo_c * alpha) * rel_res || rel_tr <= nl_tol)
                {
                    state = trial;
                    final_rel = rel_tr;
                    if rel_tr <= nl_tol {
                        let raw_tr: f64 = r_tr.iter().map(|v| v * v).sum::<f64>().sqrt();
                        conv.push(ConvergencePoint {
                            iter: iter + 1,
                            residual: raw_tr,
                            rel_residual: rel_tr,
                        });
                        on_progress(iter + 1, raw_tr, rel_tr);
                        converged = true;
                    }
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if converged {
            break;
        }
        if !accepted {
            solver_diag = Some(format!(
                "CHT 全耦合牛顿第 {iter} 步 Armijo 回溯阻尼跌破下限 (min_damping={min_alpha:.2e})，相对残差 {final_rel:.3e}"
            ));
            converged = false;
            break;
        }
    }
    if !converged && solver_diag.is_none() {
        solver_diag = Some(format!(
            "CHT 全耦合牛顿在达到最大迭代数 ({max_nl}) 后仍未收敛，最终相对残差 {final_rel:.3e} > 容差 {nl_tol:.3e}"
        ));
    }

    let mut vel = Vec::with_capacity(n);
    let mut pres = Vec::with_capacity(n);
    for i in 0..n {
        vel.push([state[4 * i], state[4 * i + 1], state[4 * i + 2]]);
        pres.push(state[4 * i + 3]);
    }
    let temp = state[n_flow..].to_vec();
    let mut result = FieldResult::from_values(temp.clone(), PhysicsKind::ConjugateHeatTransfer)?;
    result.temperature = Some(Arc::new(temp));
    result.velocity = Some(Arc::new(vel));
    result.pressure = Some(Arc::new(pres));
    let dir_count = is_dir.iter().filter(|&&d| d).count();
    let stats = SolveStats {
        iterations: total_iters.max(conv.len()),
        final_rel_residual: final_rel,
        initial_residual: init_res,
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof,
        nnz: last_nnz,
        dirichlet_nodes: dir_count,
        converged,
        max_iterations: max_nl as u32,
        external: false,
        linear_solver_used: last_solver_used,
        solver_diagnostic: solver_diag,
    };
    Ok((result, stats, conv))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_cht_energy_step(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    vel: Arc<Vec<[f64; 3]>>,
    pres: Option<Arc<Vec<f64>>>,
    prev_temp: Option<&[f64]>,
    inv_dt: f64,
    temp_nl: Option<(&HashMap<usize, super::TempCoeffEntry>, &[f64])>,
    cancel: &AtomicBool,
) -> Result<(FieldResult, SolveStats), String> {
    let start = Instant::now();
    // Assemble advection-diffusion heat equation with SUPG stabilization
    let n = mesh.nodes.len();
    let mut mat_heat: Vec<(Expr, Expr, Expr)> = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        mat_heat.push((
            expr::parse(&mat.k).map_err(|e| format!("材料 '{}' k: {e}", mat.name))?,
            expr::parse(&mat.rho).map_err(|e| format!("材料 '{}' ρ: {e}", mat.name))?,
            expr::parse(&mat.cp).map_err(|e| format!("材料 '{}' Cp: {e}", mat.name))?,
        ));
    }
    let n_domains = mesh.domains.len().max(1);
    let mut q_exprs = Vec::with_capacity(n_domains);
    for d in 0..n_domains {
        let raw = project.domain_condition_expr(PhysicsKind::HeatTransfer, d);
        q_exprs.push(expr::parse(raw).map_err(|e| format!("域 {} 热源: {e}", d + 1))?);
    }

    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 16);
    let mut rhs = vec![0.0f64; n];
    let mut dom_k = vec![1.0f64; n_domains];

    for (ti, t) in mesh.tets.iter().enumerate() {
        let Some((_pts, vol, gl, centroid, dom, mid)) =
            tet_geom_and_mat(mesh, features, ti, t, mat_heat.len())
        else {
            continue;
        };
        let mut k_val = eval_spatial(&mat_heat[mid].0, params, centroid)?;
        if let Some((coeffs, t_vals)) = temp_nl {
            if let Some(c) = coeffs.get(&mid) {
                if c.alpha_k.abs() > 0.0 && t_vals.len() == mesh.nodes.len() {
                    let te = 0.25 * (t_vals[t[0] as usize] + t_vals[t[1] as usize]
                        + t_vals[t[2] as usize] + t_vals[t[3] as usize]);
                    k_val = crate::model::MaterialDef::eval_k(k_val, c.alpha_k, te, c.t_ref);
                }
            }
        }
        let rho = eval_spatial(&mat_heat[mid].1, params, centroid)?;
        let cp = eval_spatial(&mat_heat[mid].2, params, centroid)?;
        if !(k_val > 0.0 && rho > 0.0 && cp > 0.0) {
            return Err("共轭传热材料参数 k、ρ、Cp 必须为正数".to_owned());
        }
        if dom < dom_k.len() {
            dom_k[dom] = k_val;
        }
        let q_val = eval_spatial(&q_exprs[dom.min(q_exprs.len() - 1)], params, centroid)?;

        let is_fl = is_fluid_domain(project, dom);
        let (ue, tau_t) = if is_fl {
            let mut u_avg = DVec3::ZERO;
            for &nid in t {
                let u = vel[nid as usize];
                u_avg += DVec3::new(u[0], u[1], u[2]);
            }
            u_avg *= 0.25;
            let u_mag = u_avg.length();
            let h_e = (6.0 * vol / std::f64::consts::PI).cbrt().max(1e-9);
            let alpha_t = k_val / (rho * cp);
            let t_conv = 2.0 * u_mag / h_e;
            let t_diff = 4.0 * alpha_t / (h_e * h_e);
            let tau = if u_mag > 1e-15 {
                1.0 / (t_conv * t_conv + t_diff * t_diff).sqrt().max(1e-30)
            } else {
                0.0
            };
            (u_avg, tau)
        } else {
            (DVec3::ZERO, 0.0)
        };
        let rho_cp = rho * cp;

        for a in 0..4 {
            let ga = gl[a];
            let supg_a = tau_t * ue.dot(ga);
            rhs[t[a] as usize] += vol * (0.25 + supg_a) * q_val;
            for b in 0..4 {
                let gb = gl[b];
                let adv = if is_fl {
                    rho_cp * (0.25 + supg_a) * ue.dot(gb)
                } else {
                    0.0
                };
                let mut k_ab = vol * (k_val * ga.dot(gb) + adv);
                if inv_dt > 0.0 {
                    // Consistent Galerkin + SUPG mass so row sum = rho*Cp*vol*(0.25 + supg_a)/dt
                    let m_w = if a == b { 0.1 } else { 0.05 };
                    let m_ab = rho_cp * inv_dt * vol * (m_w + 0.25 * supg_a);
                    k_ab += m_ab;
                    if let Some(tp) = prev_temp {
                        rhs[t[a] as usize] += m_ab * tp[t[b] as usize];
                    }
                }
                triplets.push((t[a], t[b], k_ab));
            }
        }
    }

    // Apply Heat boundary conditions (Temperature, HeatFlux, Convection)
    let mut is_dir = vec![false; n];
    let mut dir_val = vec![0.0f64; n];
    let mut constrained = vec![false; n];
    let mut bnd_faces: HashMap<u32, Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.boundary_faces.iter().enumerate() {
        bnd_faces.entry(f.boundary_id).or_default().push(fi);
    }
    let mut explicit_heat_bnds: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for bc in &project.physics.heat.boundaries {
        explicit_heat_bnds.insert(bc.boundary);
        let Some(faces) = bnd_faces.get(&bc.boundary) else { continue };
        match bc.kind {
            HeatBcKind::Temperature => {
                let ex = expr::parse(&bc.value)
                    .map_err(|e| format!("边界 {} 温度 '{}': {e}", bc.boundary, bc.value))?;
                for &fi in faces {
                    for &nid in &mesh.boundary_faces[fi].tri {
                        let pt = DVec3::from_array(mesh.nodes[nid as usize]);
                        let tv = eval_spatial(&ex, params, pt)?;
                        assign_dirichlet(
                            &mut is_dir,
                            &mut dir_val,
                            nid,
                            tv,
                            &format!("边界 {} 温度", bc.boundary),
                        )?;
                        constrained[nid as usize] = true;
                    }
                }
            }
            HeatBcKind::HeatFlux => {
                let ex = expr::parse(&bc.value)
                    .map_err(|e| format!("边界 {} 热通量 '{}': {e}", bc.boundary, bc.value))?;
                for &fi in faces {
                    let f = &mesh.boundary_faces[fi];
                    let p0 = DVec3::from_array(mesh.nodes[f.tri[0] as usize]);
                    let p1 = DVec3::from_array(mesh.nodes[f.tri[1] as usize]);
                    let p2 = DVec3::from_array(mesh.nodes[f.tri[2] as usize]);
                    let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
                    let qv = eval_spatial(&ex, params, (p0 + p1 + p2) / 3.0)?;
                    for &nid in &f.tri {
                        rhs[nid as usize] += (area / 3.0) * qv;
                    }
                }
            }
            HeatBcKind::Convection => {
                let eh = expr::parse(&bc.h)
                    .map_err(|e| format!("边界 {} 对流系数 h: {e}", bc.boundary))?;
                let et = expr::parse(&bc.t_inf)
                    .map_err(|e| format!("边界 {} 环境温度 T∞: {e}", bc.boundary))?;
                for &fi in faces {
                    let f = &mesh.boundary_faces[fi];
                    let p0 = DVec3::from_array(mesh.nodes[f.tri[0] as usize]);
                    let p1 = DVec3::from_array(mesh.nodes[f.tri[1] as usize]);
                    let p2 = DVec3::from_array(mesh.nodes[f.tri[2] as usize]);
                    let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
                    let c = (p0 + p1 + p2) / 3.0;
                    let hv = eval_spatial(&eh, params, c)?;
                    if !hv.is_finite() || hv < 0.0 {
                        return Err(format!("边界 {} 对流系数 h 必须为非负有限数值（当前 {hv}）", bc.boundary));
                    }
                    let tv = eval_spatial(&et, params, c)?;
                    for a in 0..3 {
                        if hv > 0.0 {
                            constrained[f.tri[a] as usize] = true;
                        }
                        rhs[f.tri[a] as usize] += (area / 3.0) * hv * tv;
                        for b in 0..3 {
                            let w = if a == b { area / 6.0 } else { area / 12.0 };
                            triplets.push((f.tri[a], f.tri[b], w * hv));
                        }
                    }
                }
            }
        }
    }

    // Apply enabled identity-pair thermal continuity across FormAssembly interfaces
    let mut coupled_edges: Vec<(u32, u32)> = Vec::new();
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        assemble_identity_pairs(
            mesh,
            &active_pairs,
            &explicit_heat_bnds,
            &dom_k,
            1,
            true,
            params,
            &mut triplets,
            &mut coupled_edges,
        )?;
    }
    if inv_dt <= 0.0 {
        validate_component_constraints(
            n,
            &mesh.tets,
            &coupled_edges,
            &constrained,
            "共轭传热模式存在未施加温度或对流换热约束的孤立区域",
        )?;
    }

    let a_mat = Csr::from_triplets(n, triplets)?;
    let tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-8)
        .clamp(1e-12, 1e-2);
    let max_iter = project.study.max_iterations.clamp(200, 30_000);
    let x_init_owned: Option<Vec<f64>> = prev_temp.map(|tp| {
        let mut g = tp.to_vec();
        for i in 0..n {
            if is_dir[i] {
                g[i] = dir_val[i];
            }
        }
        g
    });
    let solved = super::solver::solve_linear_nonsymmetric(
        project.study.linear_solver,
        &a_mat,
        &rhs,
        Some(&is_dir),
        Some(&dir_val),
        x_init_owned.as_deref(),
        tol,
        max_iter as usize,
        cancel,
    )?;
    let temp = solved.x;
    let h_iters = solved.iterations;
    let h_rel = solved.rel_residual;
    let h_ok = solved.converged;

    let mut result = FieldResult::from_values(temp.clone(), PhysicsKind::ConjugateHeatTransfer)?;
    result.temperature = Some(Arc::new(temp));
    result.velocity = Some(vel);
    result.pressure = pres;
    let dir_count = is_dir.iter().filter(|&&d| d).count();
    let stats = SolveStats {
        iterations: h_iters,
        final_rel_residual: h_rel,
        initial_residual: h_rel,
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof: n,
        nnz: a_mat.values.len(),
        dirichlet_nodes: dir_count,
        converged: h_ok,
        max_iterations: max_iter,
        external: false,
        linear_solver_used: Some(solved.solver_used.to_owned()),
        solver_diagnostic: solved.diagnostic,
    };
    Ok((result, stats))
}

/// Solve transient (BDF1) LaminarFlow or ConjugateHeatTransfer over `steps` time steps.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_fluid_transient_cases(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    dt: f64,
    steps: usize,
    t0: f64,
    cancel: &AtomicBool,
    on_step: impl FnMut(usize, usize, Arc<CaseSolution>),
    progress: impl FnMut(usize, usize, usize, f64, f64, f64),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    solve_fluid_transient_cases_with_initial(
        project, params, mesh, features, dt, steps, t0, None, cancel, on_step, progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_fluid_transient_cases_with_initial(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    dt: f64,
    steps: usize,
    t0: f64,
    init_field: Option<&FieldResult>,
    cancel: &AtomicBool,
    mut on_step: impl FnMut(usize, usize, Arc<CaseSolution>),
    mut progress: impl FnMut(usize, usize, usize, f64, f64, f64),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    if project.study.nonlinear.coupling == CouplingStrategy::FullyCoupled {
        return Err(
            "瞬态研究当前仅支持分离式（Segregated）耦合，暂不支持全耦合（FullyCoupled），请切换耦合策略后重试。"
                .to_owned(),
        );
    }
    let kind = project.physics.kind;
    let n = mesh.nodes.len();
    let inv_dt = 1.0 / dt;
    let shared_features = Arc::new(features.to_vec());
    let total_cases = steps + 1;
    let mut out = Vec::with_capacity(total_cases);

    let nl_coeffs = super::parse_temp_coeffs_for_kind(project, params, kind)?;
    let has_nl_cht = kind == PhysicsKind::ConjugateHeatTransfer && !nl_coeffs.is_empty();
    let mut prev_state = init_field
        .and_then(|f| pack_flow_state(f, n))
        .unwrap_or_else(|| vec![0.0f64; 4 * n]);
    let mut prev_temp = init_field
        .and_then(|f| {
            f.temperature
                .as_deref()
                .filter(|t| t.len() == n)
                .map(|t| t.to_vec())
                .or_else(|| (f.values.len() == n && f.unit == "K").then(|| f.values.clone()))
        })
        .unwrap_or_else(|| vec![t0; n]);
    let init_vel: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            let base = 4 * i;
            [prev_state[base], prev_state[base + 1], prev_state[base + 2]]
        })
        .collect();
    let init_pres: Vec<f64> = (0..n).map(|i| prev_state[4 * i + 3]).collect();
    let init_speed: Vec<f64> = (0..n)
        .map(|i| {
            let base = 4 * i;
            let u = prev_state[base];
            let v = prev_state[base + 1];
            let w = prev_state[base + 2];
            (u * u + v * v + w * w).sqrt()
        })
        .collect();

    let mut res0 = if kind == PhysicsKind::ConjugateHeatTransfer {
        let mut r = FieldResult::from_values(prev_temp.clone(), kind)?;
        r.temperature = Some(Arc::new(prev_temp.clone()));
        r
    } else {
        FieldResult::from_values(init_speed, kind)?
    };
    res0.velocity = Some(Arc::new(init_vel));
    res0.pressure = Some(Arc::new(init_pres));
    let case0 = Arc::new(CaseSolution {
        param_value: Some(0.0),
        param_values: Vec::new(),
        case_label: "t = 0 s".to_owned(),
        step_index: None,
        step_label: None,
        mesh: Arc::clone(mesh),
        features: Arc::clone(&shared_features),
        result: res0,
        stats: SolveStats {
            iterations: 0,
            final_rel_residual: 0.0,
            initial_residual: 0.0,
            time_ms: 0.0,
            dof: if kind == PhysicsKind::ConjugateHeatTransfer { n } else { 4 * n },
            nnz: 0,
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 0,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
        physics: kind,
    });
    on_step(0, total_cases, Arc::clone(&case0));
    out.push(case0);

    for step in 1..=steps {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let time_s = step as f64 * dt;
        let step_nl = if has_nl_cht { Some((&nl_coeffs, prev_temp.as_slice())) } else { None };
        let (flow_res, flow_stats, mut conv, next_state) = solve_laminar_flow_impl(
            project,
            params,
            mesh,
            features,
            Some(&prev_state),
            inv_dt,
            step_nl,
            cancel,
            &mut |it, r, rel| progress(step, total_cases, it, r, rel, time_s),
        )?;
        prev_state = next_state;

        let (result, stats) = if kind == PhysicsKind::ConjugateHeatTransfer {
            let vel = flow_res.velocity.clone().ok_or_else(|| "层流速度场缺失".to_owned())?;
            let pres = flow_res.pressure.clone();
            let (cht_res, mut cht_stats) = solve_cht_energy_step(
                project,
                params,
                mesh,
                features,
                vel,
                pres,
                Some(&prev_temp),
                inv_dt,
                step_nl,
                cancel,
            )?;
            if let Some(t_arc) = cht_res.temperature.as_ref() {
                prev_temp = t_arc.as_ref().clone();
            }
            cht_stats.iterations += flow_stats.iterations;
            cht_stats.time_ms += flow_stats.time_ms;
            cht_stats.converged = flow_stats.converged && cht_stats.converged;
            conv.push(ConvergencePoint {
                iter: conv.len() + 1,
                residual: cht_stats.final_rel_residual,
                rel_residual: cht_stats.final_rel_residual,
            });
            (cht_res, cht_stats)
        } else {
            (flow_res, flow_stats)
        };

        let case = Arc::new(CaseSolution {
            param_value: Some(time_s),
            param_values: Vec::new(),
            case_label: format!("t = {} s", fmt_num(time_s)),
            step_index: None,
            step_label: None,
            mesh: Arc::clone(mesh),
            features: Arc::clone(&shared_features),
            result,
            stats,
            convergence: conv,
            physics: kind,
        });
        on_step(step, total_cases, Arc::clone(&case));
        out.push(case);
    }

    Ok(out)
}
