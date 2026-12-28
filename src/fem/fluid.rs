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

/// Solve 3D incompressible laminar Navier-Stokes using stabilized P1-P1 PSPG+SUPG Picard iteration.
pub(super) fn solve_laminar_flow_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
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

    // 2) Explicit Wall & Symmetry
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
                let mut sum_n = DVec3::ZERO;
                for &fi in faces {
                    if let Some(nrm) = face_normals[fi] {
                        sum_n += nrm;
                    }
                }
                let axis = dominant_axis_index(sum_n);
                for &fi in faces {
                    for &nid in &mesh.boundary_faces[fi].tri {
                        let idx = 4 * (nid as usize) + axis;
                        is_dir[idx] = true;
                        dir_val[idx] = 0.0;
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
    for (ti, t) in mesh.tets.iter().enumerate() {
        let pts = [
            DVec3::from_array(mesh.nodes[(*t)[0] as usize]),
            DVec3::from_array(mesh.nodes[(*t)[1] as usize]),
            DVec3::from_array(mesh.nodes[(*t)[2] as usize]),
            DVec3::from_array(mesh.nodes[(*t)[3] as usize]),
        ];
        let Some((vol, gl)) = tet_shape_grads(pts) else { continue };
        let centroid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        let mid = mesh
            .domains
            .get(dom)
            .map(|d| d.material)
            .or_else(|| features.get(dom).map(|f| f.material))
            .unwrap_or(0)
            .min(mat_props.len().saturating_sub(1));
        let rho = eval_spatial(&mat_props[mid].0, params, centroid)?;
        let mu = eval_spatial(&mat_props[mid].1, params, centroid)?;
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
        tets_f.push(TetFluid { nodes: (*t), vol, h_e, gl, rho, mu, bf });
    }

    let tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-6)
        .clamp(1e-10, 1e-2);
    let lin_tol = (tol * 0.2).clamp(1e-9, 1e-5);
    let max_lin_iter = project.study.max_iterations.clamp(200, 20_000);
    let picard_tol = tol.clamp(1e-5, 1e-3);

    let mut state = vec![0.0f64; dof];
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

    for picard in 1..=25 {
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

                for b in 0..4 {
                    let nb_base = (tf.nodes[b] as usize) * 4;
                    let gb = tf.gl[b];
                    let g_dot = ga.dot(gb);
                    let u_dot_gb = ue.dot(gb);

                    // Momentum: viscous + Picard convection + SUPG convection
                    let k_uu = vol * (tf.mu * g_dot + tf.rho * (0.25 + supg_a) * u_dot_gb);
                    for c in 0..3 {
                        triplets.push(((na_base + c) as u32, (nb_base + c) as u32, k_uu));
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

        let mut a_mat = Csr::from_triplets(dof, triplets)?;
        apply_dirichlet_nonsym(&mut a_mat, &is_dir, &dir_val, &mut rhs);
        last_nnz = a_mat.values.len();
        let blocks = extract_block4_precond(&a_mat, n);
        let (next, iters, _lin_rel, _lin_ok) = solve_bicgstab(
            &a_mat,
            &rhs,
            Some(&state),
            lin_tol,
            max_lin_iter,
            cancel,
            |r, z| apply_block4_precond(&blocks, r, z),
        )?;
        total_iters += iters;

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
        if final_rel <= picard_tol {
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
        max_iterations: 25,
        external: false,
    };
    Ok((result, stats, conv))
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
    // Step 1: Solve laminar velocity field
    let (flow_res, flow_stats, mut conv) =
        solve_laminar_flow_steady(project, params, mesh, features, cancel, &mut |_, _, _| {})?;
    let vel = flow_res
        .velocity
        .clone()
        .ok_or_else(|| "层流速度场缺失".to_owned())?;
    let pres = flow_res.pressure.clone();

    // Step 2: Assemble advection-diffusion heat equation with SUPG stabilization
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

    for (ti, t) in mesh.tets.iter().enumerate() {
        let pts = [
            DVec3::from_array(mesh.nodes[(*t)[0] as usize]),
            DVec3::from_array(mesh.nodes[(*t)[1] as usize]),
            DVec3::from_array(mesh.nodes[(*t)[2] as usize]),
            DVec3::from_array(mesh.nodes[(*t)[3] as usize]),
        ];
        let Some((vol, gl)) = tet_shape_grads(pts) else { continue };
        let centroid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        let mid = mesh
            .domains
            .get(dom)
            .map(|d| d.material)
            .or_else(|| features.get(dom).map(|f| f.material))
            .unwrap_or(0)
            .min(mat_heat.len().saturating_sub(1));
        let k_val = eval_spatial(&mat_heat[mid].0, params, centroid)?;
        let rho = eval_spatial(&mat_heat[mid].1, params, centroid)?;
        let cp = eval_spatial(&mat_heat[mid].2, params, centroid)?;
        if !(k_val > 0.0 && rho > 0.0 && cp > 0.0) {
            return Err("共轭传热材料参数 k、ρ、Cp 必须为正数".to_owned());
        }
        let q_val = eval_spatial(&q_exprs[dom.min(q_exprs.len() - 1)], params, centroid)?;

        let mut ue = DVec3::ZERO;
        for &nid in &(*t) {
            let u = vel[nid as usize];
            ue += DVec3::new(u[0], u[1], u[2]);
        }
        ue *= 0.25;
        let u_mag = ue.length();
        let h_e = (6.0 * vol / std::f64::consts::PI).cbrt().max(1e-9);
        let alpha_t = k_val / (rho * cp);
        let t_conv = 2.0 * u_mag / h_e;
        let t_diff = 4.0 * alpha_t / (h_e * h_e);
        let tau_t = if u_mag > 1e-15 {
            1.0 / (t_conv * t_conv + t_diff * t_diff).sqrt().max(1e-30)
        } else {
            0.0
        };
        let rho_cp = rho * cp;

        for a in 0..4 {
            let ga = gl[a];
            let supg_a = tau_t * ue.dot(ga);
            rhs[(*t)[a] as usize] += vol * (0.25 + supg_a) * q_val;
            for b in 0..4 {
                let gb = gl[b];
                let val = vol * (k_val * ga.dot(gb) + rho_cp * (0.25 + supg_a) * ue.dot(gb));
                triplets.push(((*t)[a], (*t)[b], val));
            }
        }
    }

    // Apply Heat boundary conditions (Temperature, HeatFlux, Convection)
    let mut is_dir = vec![false; n];
    let mut dir_val = vec![0.0f64; n];
    let mut bnd_faces: HashMap<u32, Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.boundary_faces.iter().enumerate() {
        bnd_faces.entry(f.boundary_id).or_default().push(fi);
    }
    let mut has_constraint = false;
    for bc in &project.physics.heat.boundaries {
        let Some(faces) = bnd_faces.get(&bc.boundary) else { continue };
        match bc.kind {
            HeatBcKind::Temperature => {
                let ex = expr::parse(&bc.value)
                    .map_err(|e| format!("边界 {} 温度 '{}': {e}", bc.boundary, bc.value))?;
                for &fi in faces {
                    for &nid in &mesh.boundary_faces[fi].tri {
                        let pt = DVec3::from_array(mesh.nodes[nid as usize]);
                        is_dir[nid as usize] = true;
                        dir_val[nid as usize] = eval_spatial(&ex, params, pt)?;
                        has_constraint = true;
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
                    let tv = eval_spatial(&et, params, c)?;
                    if hv > 0.0 {
                        has_constraint = true;
                    }
                    for a in 0..3 {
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
    if !has_constraint {
        return Err("共轭传热模式至少需要一个定温或对流换热边界条件".to_owned());
    }

    let mut a_mat = Csr::from_triplets(n, triplets)?;
    apply_dirichlet_nonsym(&mut a_mat, &is_dir, &dir_val, &mut rhs);
    let diag = a_mat.diag_values();
    let tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-8)
        .clamp(1e-12, 1e-2);
    let max_iter = project.study.max_iterations.clamp(200, 30_000);
    let (temp, h_iters, h_rel, h_ok) =
        solve_bicgstab(&a_mat, &rhs, None, tol, max_iter, cancel, |r, z| {
            for i in 0..n {
                z[i] = r[i] / diag[i];
            }
        })?;
    on_progress(h_iters, h_rel, h_rel);
    conv.push(ConvergencePoint {
        iter: conv.len() + 1,
        residual: h_rel,
        rel_residual: h_rel,
    });

    let mut result = FieldResult::from_values(temp.clone(), PhysicsKind::ConjugateHeatTransfer)?;
    result.temperature = Some(Arc::new(temp));
    result.velocity = Some(vel);
    result.pressure = pres;
    let dir_count = is_dir.iter().filter(|&&d| d).count();
    let stats = SolveStats {
        iterations: flow_stats.iterations + h_iters,
        final_rel_residual: h_rel,
        initial_residual: flow_stats.initial_residual,
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof: n,
        nnz: a_mat.values.len(),
        dirichlet_nodes: dir_count,
        converged: flow_stats.converged && h_ok,
        max_iterations: max_iter,
        external: false,
    };
    Ok((result, stats, conv))
}
