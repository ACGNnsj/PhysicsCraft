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

/// Apply non-symmetric row-elimination Dirichlet conditions (`row i -> identity`, preserve column couplings cleanly).
fn apply_dirichlet_nonsym(a: &mut Csr, is_dir: &[bool], g: &[f64], rhs: &mut [f64]) {
    for i in 0..a.n {
        if is_dir[i] {
            let start = a.row_ptr[i];
            let end = a.row_ptr[i + 1];
            for k in start..end {
                a.values[k] = if a.col_idx[k] as usize == i { 1.0 } else { 0.0 };
            }
            rhs[i] = g[i];
        }
    }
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
pub(super) fn solve_laminar_flow_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let (res, stats, conv, _) =
        solve_laminar_flow_impl(project, params, mesh, features, None, 0.0, None, cancel, on_progress)?;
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
    let max_picard = if inv_dt > 0.0 { 12 } else { 25 };

    let mut last_solver_used: Option<String> = None;
    let mut solver_diag: Option<String> = None;
    for picard in 1..=max_picard {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(tets_f.len() * 16 * 8);
        let mut rhs = vec![0.0f64; dof];

        for tf in &tets_f {
            let mut ue = DVec3::ZERO;
            for &nid in &tf.nodes {
                let b = 4 * (nid as usize);
                ue.x += state[b];
                ue.y += state[b + 1];
                ue.z += state[b + 2];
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
                let u_dot_ga = ue.dot(ga);
                let supg_a = tau * u_dot_ga;
                let pspg_factor = tau / tf.rho;

                // Body force + SUPG/PSPG RHS
                rhs[na_base] += (qv + vol * supg_a) * tf.bf[0];
                rhs[na_base + 1] += (qv + vol * supg_a) * tf.bf[1];
                rhs[na_base + 2] += (qv + vol * supg_a) * tf.bf[2];
                rhs[na_base + 3] += vol * pspg_factor * (ga.x * tf.bf[0] + ga.y * tf.bf[1] + ga.z * tf.bf[2]);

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
                    for ci in 0..3 {
                        for cj in 0..3 {
                            let mut val = vol * tf.mu * ga_a[cj] * gb_a[ci];
                            if ci == cj {
                                val += vol * tf.mu * g_dot + k_conv;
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
        let mut a_mat = Csr::from_triplets(dof, triplets)?;
        apply_dirichlet_nonsym(&mut a_mat, &is_dir, &dir_val, &mut rhs);
        last_nnz = a_mat.values.len();
        let solved = super::solver::solve_linear_nonsymmetric(
            project.study.linear_solver,
            &a_mat,
            &rhs,
            None,
            None,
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
        if final_rel <= picard_tol && lin_ok {
            converged = true;
            break;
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
        max_iterations: max_picard as u32,
        external: false,
        linear_solver_used: last_solver_used,
        solver_diagnostic: solver_diag,
    };
    Ok((result, stats, conv, state))
}

/// Solve steady Conjugate Heat Transfer: LaminarFlow velocity -> SUPG Advection-Diffusion Heat.
pub(super) fn solve_conjugate_heat_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let nl_coeffs = super::parse_temp_coeffs_for_kind(project, params, PhysicsKind::ConjugateHeatTransfer)?;
    let has_nl = !nl_coeffs.is_empty();
    let (flow_res, mut flow_stats, mut conv) =
        solve_laminar_flow_steady(project, params, mesh, features, cancel, &mut |_, _, _| {})?;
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
        let nl_tol = expr::eval(&project.study.tolerance, params).unwrap_or(1e-5).clamp(1e-6, 1e-2);
        let mut t_cur = result.values.clone();
        let mut nl_ok = false;
        for outer in 1..=8usize {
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

#[allow(clippy::too_many_arguments)]
fn solve_cht_energy_step(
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

    let mut a_mat = Csr::from_triplets(n, triplets)?;
    apply_dirichlet_nonsym(&mut a_mat, &is_dir, &dir_val, &mut rhs);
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
        None,
        None,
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
    mut on_step: impl FnMut(usize, usize, Arc<CaseSolution>),
    mut progress: impl FnMut(usize, usize, usize, f64, f64, f64),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    let kind = project.physics.kind;
    let n = mesh.nodes.len();
    let inv_dt = 1.0 / dt;
    let shared_features = Arc::new(features.to_vec());
    let total_cases = steps + 1;
    let mut out = Vec::with_capacity(total_cases);

    let nl_coeffs = super::parse_temp_coeffs_for_kind(project, params, kind)?;
    let has_nl_cht = kind == PhysicsKind::ConjugateHeatTransfer && !nl_coeffs.is_empty();
    let mut prev_state = vec![0.0f64; 4 * n];
    let mut prev_temp = vec![t0; n];

    let mut res0 = if kind == PhysicsKind::ConjugateHeatTransfer {
        let mut r = FieldResult::from_values(prev_temp.clone(), kind)?;
        r.temperature = Some(Arc::new(prev_temp.clone()));
        r
    } else {
        FieldResult::from_values(vec![0.0; n], kind)?
    };
    res0.velocity = Some(Arc::new(vec![[0.0; 3]; n]));
    res0.pressure = Some(Arc::new(vec![0.0; n]));
    let case0 = Arc::new(CaseSolution {
        param_value: Some(0.0),
        param_values: Vec::new(),
        case_label: "t = 0 s".to_owned(),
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
