//! Linear Buckling eigenvalue analysis: solves pre-stress static equilibrium K₀ u₀ = f,
//! assembles the 3D geometric stiffness matrix K_G(σ₀), and computes the lowest critical
//! buckling load factors λ_cr and buckling mode shapes satisfying (K₀ + λ K_G) φ = 0.

use super::solid_2d::{
    append_axisymmetric_geometric_stiffness, tet_stress_voigt_for_formulation,
};
use super::{
    assemble_solid_system, compute_solid_von_mises, eval_tet_elasticity_with_formulation,
    eval_tet_thermal_strain,
    has_nonlinear_coeffs, jacobi_symmetric_eigen, parse_solid_cte, parse_solid_materials,
    parse_temp_coeffs_for_kind, solve_cg_block3, solve_heat_nonlinear_picard,
    solve_joule_nonlinear_picard, solve_single_steady, tet_shape_grads,
    validate_solid_rigid_body_constraints_for_formulation, CaseSolution, ConvergencePoint, Csr,
    FieldResult, SolveStats, CANCELLED_MSG,
};
use crate::expr;
use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{PhysicsKind, Project, SolidFormulation};
use glam::DVec3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Assemble the 3D geometric (initial stress) stiffness matrix K_G(σ₀) on P1 tetrahedra.
/// Returns `(triplets, max_abs_entry)`.
#[allow(clippy::too_many_arguments)]
fn assemble_geometric_stiffness_triplets(
    formulation: SolidFormulation,
    mesh: &MeshData,
    disp0: &[[f64; 3]],
    mat_exprs: &[(expr::Expr, expr::Expr)],
    thermal: Option<(&[f64], f64, &[expr::Expr])>,
    features: &[ResolvedFeature],
    params: &HashMap<String, f64>,
) -> Result<(Vec<(u32, u32, f64)>, f64), String> {
    let mut triplets = Vec::with_capacity(mesh.tets.len() * 48);
    let mut max_abs = 0.0f64;

    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let pts = [
            mesh.node_vec(tet[0]),
            mesh.node_vec(tet[1]),
            mesh.node_vec(tet[2]),
            mesh.node_vec(tet[3]),
        ];
        let Some((vol, grads)) = tet_shape_grads(pts) else {
            continue;
        };
        let centroid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
        let (_, d_mat) = eval_tet_elasticity_with_formulation(
            formulation, mesh, features, mat_exprs, params, ti, centroid,
        )?;
        let eps_th = if let Some((temp, t_ref, alpha_exprs)) = thermal {
            eval_tet_thermal_strain(mesh, features, alpha_exprs, params, ti, tet, centroid, temp, t_ref)?
        } else {
            0.0
        };
        let Some((_, s)) = tet_stress_voigt_for_formulation(
            formulation, mesh, disp0, tet, &d_mat, eps_th,
        ) else {
            continue;
        };
        if formulation == SolidFormulation::Axisymmetric2D {
            append_axisymmetric_geometric_stiffness(
                pts, &grads, vol, tet, s, &mut triplets, &mut max_abs,
            );
            continue;
        }
        // Voigt stress order: [s_xx, s_yy, s_zz, tau_xy, tau_yz, tau_xz]
        let (sxx, syy, szz, sxy, syz, sxz) = (s[0], s[1], s[2], s[3], s[4], s[5]);
        let is_planar = matches!(
            formulation,
            SolidFormulation::PlaneStress | SolidFormulation::PlaneStrain
        );
        let comps: &[u32] = if is_planar { &[0, 1] } else { &[0, 1, 2] };
        for a in 0..4 {
            let ga = grads[a];
            let s_ga = if is_planar {
                DVec3::new(sxx * ga.x + sxy * ga.y, sxy * ga.x + syy * ga.y, 0.0)
            } else {
                DVec3::new(
                    sxx * ga.x + sxy * ga.y + sxz * ga.z,
                    sxy * ga.x + syy * ga.y + syz * ga.z,
                    sxz * ga.x + syz * ga.y + szz * ga.z,
                )
            };
            for b in 0..4 {
                let g_ab = if is_planar {
                    vol * (grads[b].x * s_ga.x + grads[b].y * s_ga.y)
                } else {
                    vol * grads[b].dot(s_ga)
                };
                if g_ab.abs() > 1e-30 {
                    max_abs = max_abs.max(g_ab.abs());
                    let ra = 3 * tet[a];
                    let cb = 3 * tet[b];
                    for &c in comps {
                        triplets.push((ra + c, cb + c, g_ab));
                    }
                }
            }
        }
    }
    Ok((triplets, max_abs))
}

fn k0_orthonormalize(
    basis: &mut [Vec<f64>],
    k_mat: &Csr,
    is_dirichlet: &[bool],
) -> Result<(), String> {
    let dof = is_dirichlet.len();
    let mut kv = vec![0.0f64; dof];
    let mut seed: u64 = 0x517C_C1B7_2722_0A95;
    for j in 0..basis.len() {
        for (i, &d) in is_dirichlet.iter().enumerate() {
            if d {
                basis[j][i] = 0.0;
            }
        }
        // Two-pass Modified Gram-Schmidt in K0-inner-product.
        for _ in 0..2 {
            k_mat.matvec(&basis[j], &mut kv);
            for i in 0..j {
                let dot: f64 = basis[i].iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
                for k in 0..dof {
                    basis[j][k] -= dot * basis[i][k];
                }
            }
        }
        k_mat.matvec(&basis[j], &mut kv);
        let norm_sq: f64 = basis[j].iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
        if norm_sq <= 1e-30 || !norm_sq.is_finite() {
            // Re-seed linearly dependent vector with random free-DOF perturbation.
            for (i, &d) in is_dirichlet.iter().enumerate() {
                if d {
                    basis[j][i] = 0.0;
                } else {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    basis[j][i] = ((seed >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
                }
            }
            k_mat.matvec(&basis[j], &mut kv);
            for i in 0..j {
                let dot: f64 = basis[i].iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
                for k in 0..dof {
                    basis[j][k] -= dot * basis[i][k];
                }
            }
            k_mat.matvec(&basis[j], &mut kv);
            let norm_sq2: f64 = basis[j].iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
            if norm_sq2 <= 1e-30 || !norm_sq2.is_finite() {
                return Err("线性屈曲子空间正交化失败：刚度矩阵 K₀ 近似奇异".to_owned());
            }
            let inv = 1.0 / norm_sq2.sqrt();
            for v in &mut basis[j] {
                *v *= inv;
            }
        } else {
            let inv = 1.0 / norm_sq.sqrt();
            for v in &mut basis[j] {
                *v *= inv;
            }
        }
    }
    Ok(())
}

fn buckling_eigenpair_residual(
    k0_hom: &Csr,
    neg_kg: &Csr,
    phi: &[f64],
    mu: f64,
    is_dirichlet: &[bool],
    k0_buf: &mut [f64],
    nkg_buf: &mut [f64],
) -> f64 {
    k0_hom.matvec(phi, k0_buf);
    neg_kg.matvec(phi, nkg_buf);
    let mut res2 = 0.0;
    let mut ref2 = 0.0;
    for (i, &is_d) in is_dirichlet.iter().enumerate() {
        if !is_d {
            let r = mu * k0_buf[i] - nkg_buf[i];
            res2 += r * r;
            ref2 += nkg_buf[i] * nkg_buf[i];
        }
    }
    res2.sqrt() / ref2.sqrt().max(1e-30)
}

/// Solve a Linear Buckling eigenvalue study and emit critical buckling modes.
pub fn solve_linear_buckling_cases(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    mut on_mode: impl FnMut(usize, usize, Arc<CaseSolution>),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    if !project.physics.kind.is_structural() {
        return Err("线性屈曲分析仅支持结构力学类物理场（固体力学、热应力、焦耳热应力）。".to_owned());
    }
    if super::plasticity::has_plasticity(project, features, params)? {
        return Err("线性屈曲分析当前仅支持线弹性材料，请先关闭弹塑性本构".to_owned());
    }
    let formulation = project.physics.solid.formulation;
    if super::p2::uses_p2(project) {
        return Err("线性屈曲分析当前仅支持一阶 P1 单元，请在网格设置中切换为一阶线性单元".to_owned());
    }
    let start = Instant::now();
    let n = mesh.nodes.len();
    if n == 0 || mesh.tets.is_empty() {
        return Err("网格为空，无法求解线性屈曲".to_owned());
    }
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let max_iter = project.study.max_iterations.clamp(50, 50_000);
    let mat_exprs = parse_solid_materials(project)?;

    // Optional coupled thermal / electro-thermal pre-stress field (honoring nonlinear temp coeffs & convergence).
    let (temp_opt, pot_opt): (Option<Vec<f64>>, Option<Arc<Vec<f64>>>) = match project.physics.kind {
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
                return Err("线性屈曲热预求解未收敛，无法计算屈曲载荷因子".to_owned());
            }
            (Some(tr.values), None)
        }
        PhysicsKind::ElectroThermalStress => {
            let nl_c = parse_temp_coeffs_for_kind(project, params, PhysicsKind::ElectroThermalStress)?;
            let (jr, j_stats, _) = solve_joule_nonlinear_picard(
                project, params, mesh, features, &nl_c, cancel, &mut |_, _, _| {},
            )?;
            if !j_stats.converged {
                return Err("线性屈曲电热耦合预求解未收敛，无法计算屈曲载荷因子".to_owned());
            }
            (Some(jr.values), jr.secondary_values)
        }
        _ => (None, None),
    };

    let thermal_owned = if let Some(ref temp) = temp_opt {
        let t_ref = expr::eval(&project.physics.solid.ref_temperature, params)
            .map_err(|e| format!("参考温度 T_ref '{}': {e}", project.physics.solid.ref_temperature))?;
        let alpha_exprs = parse_solid_cte(project)?;
        Some((temp.as_slice(), t_ref, alpha_exprs))
    } else {
        None
    };
    let thermal_ref = thermal_owned.as_ref().map(|(t, tr, a)| (*t, *tr, a.as_slice()));

    // Step 1: Linear static pre-stress solve K₀ u₀ = f.
    let sys = assemble_solid_system(project, params, mesh, features, &mat_exprs, thermal_ref, cancel)?;
    validate_solid_rigid_body_constraints_for_formulation(
        formulation,
        mesh,
        &sys.coupled_edges,
        &sys.is_dirichlet,
        &sys.oblique_rollers,
    )?;

    let dof = 3 * n;
    let free_dofs = sys.is_dirichlet.iter().filter(|&&d| !d).count();
    if free_dofs == 0 {
        return Err("所有位移自由度均已被约束，无法求解线性屈曲".to_owned());
    }
    let dirichlet_nodes = dof - free_dofs;
    let mut k_mat = Csr::from_triplets(dof, sys.triplets.clone())?;
    let nnz = k_mat.values.len();
    let mut rhs0 = sys.rhs.clone();
    k_mat.apply_dirichlet(&sys.is_dirichlet, &sys.dir_value, &mut rhs0);

    let (u0_flat, _, pre_converged) = solve_cg_block3(
        &k_mat,
        &rhs0,
        &sys.is_dirichlet,
        &sys.dir_value,
        tol,
        max_iter,
        cancel,
        &mut |_, _, _| {},
    )?;
    if !pre_converged {
        return Err("线性屈曲预应力静力求解未收敛，请检查约束或增大最大迭代次数".to_owned());
    }

    let mut disp0 = Vec::with_capacity(n);
    for i in 0..n {
        disp0.push([u0_flat[3 * i], u0_flat[3 * i + 1], u0_flat[3 * i + 2]]);
    }

    // Step 2: Assemble geometric stiffness K_G(σ₀), apply 2D extrusion reduction if applicable,
    // and zero Dirichlet rows/cols.
    let (kg_triplets, kg_max) =
        assemble_geometric_stiffness_triplets(formulation, mesh, &disp0, &mat_exprs, thermal_ref, features, params)?;
    if kg_max <= 1e-24 {
        return Err("预应力场为零，无法计算屈曲载荷因子（请施加压缩外载或热载荷）".to_owned());
    }
    let red_2d = super::solid_2d::ExtrusionReduction::build(formulation, mesh)?;
    let (eig_dof, eig_is_dir, k0_triplets, kg_triplets_eig) = if let Some(ref red) = red_2d {
        (
            3 * red.n_cols,
            red.remap_dirichlet(&sys.is_dirichlet),
            red.remap_triplets(&sys.triplets),
            red.remap_triplets(&kg_triplets),
        )
    } else {
        (dof, sys.is_dirichlet, sys.triplets, kg_triplets)
    };
    let eig_free_dofs = eig_is_dir.iter().filter(|&&d| !d).count();
    if eig_free_dofs == 0 {
        return Err("所有位移自由度均已被约束，无法求解线性屈曲".to_owned());
    }

    let mut kg_free: Vec<(u32, u32, f64)> = kg_triplets_eig
        .into_iter()
        .filter(|&(r, c, _)| !eig_is_dir[r as usize] && !eig_is_dir[c as usize])
        .map(|(r, c, v)| (r, c, -v)) // Store -K_G so (-K_G) φ = μ K₀ φ, μ = 1/λ
        .collect();
    for i in 0..eig_dof {
        kg_free.push((i as u32, i as u32, 0.0));
    }
    let neg_kg = Csr::from_triplets(eig_dof, kg_free)?;

    // Build homogeneous-Dirichlet K₀ for eigen-subspace solves.
    let dir_zero = vec![0.0f64; eig_dof];
    let mut k0_hom = Csr::from_triplets(eig_dof, k0_triplets)?;
    let mut dummy_rhs = vec![0.0f64; eig_dof];
    k0_hom.apply_dirichlet(&eig_is_dir, &dir_zero, &mut dummy_rhs);

    // Step 3: K₀-orthonormal subspace iteration on K₀⁻¹ (-K_G) φ = μ φ.
    let n_modes = (project.study.buckling_modes.clamp(1, 16) as usize).min(eig_free_dofs);
    let sub_dim = (n_modes + 6).max(n_modes * 2).min(eig_free_dofs).min(n_modes + 12);

    let mut seed: u64 = 0x243F_6A88_85A3_08D3;
    let mut basis: Vec<Vec<f64>> = (0..sub_dim)
        .map(|_| {
            (0..eig_dof)
                .map(|i| {
                    if eig_is_dir[i] {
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
    k0_orthonormalize(&mut basis, &k0_hom, &eig_is_dir)?;

    let inner_tol = (tol * 0.1).clamp(1e-11, 1e-7);
    let eig_tol = tol.clamp(1e-6, 1e-3);
    let mut prev_mu = vec![0.0f64; sub_dim];
    let mut cur_mu = vec![0.0f64; sub_dim];
    let mut convergence = Vec::new();
    let mut converged = false;
    let mut w_buf = vec![0.0f64; eig_dof];
    let max_sub_iters = 45usize;

    for iter in 1..=max_sub_iters {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        // Z_j = K₀⁻¹ (-K_G) V_j
        let mut z_basis = Vec::with_capacity(sub_dim);
        for v in &basis {
            neg_kg.matvec(v, &mut w_buf);
            for (i, &d) in eig_is_dir.iter().enumerate() {
                if d {
                    w_buf[i] = 0.0;
                }
            }
            let (z, _, _) = solve_cg_block3(
                &k0_hom,
                &w_buf,
                &eig_is_dir,
                &dir_zero,
                inner_tol,
                max_iter,
                cancel,
                &mut |_, _, _| {},
            )?;
            z_basis.push(z);
        }
        k0_orthonormalize(&mut z_basis, &k0_hom, &eig_is_dir)?;

        // Rayleigh-Ritz projection: H_ij = Z_i^T (-K_G) Z_j
        let mut h = vec![vec![0.0f64; sub_dim]; sub_dim];
        for i in 0..sub_dim {
            neg_kg.matvec(&z_basis[i], &mut w_buf);
            for j in i..sub_dim {
                let val: f64 = z_basis[j].iter().zip(w_buf.iter()).map(|(a, b)| a * b).sum();
                h[i][j] = val;
                h[j][i] = val;
            }
        }
        let (evals, evecs) = jacobi_symmetric_eigen(h);
        // Prioritize positive μ > 0 (compressive buckling, smallest positive λ = 1/μ) descending first,
        // then negative μ by |μ| descending, so convergence tracks the actual returned modes.
        let mut order: Vec<usize> = (0..sub_dim).collect();
        order.sort_by(|&a, &b| {
            let pa = evals[a] > 1e-14;
            let pb = evals[b] > 1e-14;
            pb.cmp(&pa).then_with(|| evals[b].abs().total_cmp(&evals[a].abs()))
        });

        let mut next_basis = vec![vec![0.0f64; eig_dof]; sub_dim];
        for (dst, &src_col) in order.iter().enumerate() {
            cur_mu[dst] = evals[src_col];
            for row in 0..sub_dim {
                let coeff = evecs[src_col][row];
                if coeff.abs() > 1e-18 {
                    for k in 0..eig_dof {
                        next_basis[dst][k] += coeff * z_basis[row][k];
                    }
                }
            }
        }
        basis = next_basis;

        let mut max_rel = 0.0f64;
        let mut max_eig_res = 0.0f64;
        let mut k0_buf = vec![0.0f64; eig_dof];
        for m in 0..n_modes {
            let denom = cur_mu[m].abs().max(1e-15);
            let rel = (cur_mu[m] - prev_mu[m]).abs() / denom;
            max_rel = max_rel.max(rel);
            if cur_mu[m] > 1e-14 {
                let eig_res = buckling_eigenpair_residual(
                    &k0_hom, &neg_kg, &basis[m], cur_mu[m], &eig_is_dir, &mut k0_buf, &mut w_buf,
                );
                max_eig_res = max_eig_res.max(eig_res);
            }
        }
        convergence.push(ConvergencePoint {
            iter,
            residual: max_eig_res,
            rel_residual: max_rel,
        });
        prev_mu.copy_from_slice(&cur_mu);
        let res_tol = eig_tol.sqrt().clamp(1e-3, 2e-2);
        if iter >= 3 && max_rel <= eig_tol && max_eig_res <= res_tol {
            converged = true;
            break;
        }
    }

    // Collect positive compressive buckling factors λ_k = 1 / μ_k (μ_k > 0).
    let mut modes: Vec<(f64, usize)> = cur_mu
        .iter()
        .enumerate()
        .filter(|(_, &mu)| mu > 1e-14 && mu.is_finite())
        .map(|(idx, &mu)| (1.0 / mu, idx))
        .collect();
    if modes.is_empty() {
        return Err("未检测到正向压缩屈曲模态（当前载荷下结构可能处于纯拉状态或预应力过小）".to_owned());
    }
    modes.sort_by(|(la, _), (lb, _)| {
        let pos_a = *la > 0.0;
        let pos_b = *lb > 0.0;
        pos_b
            .cmp(&pos_a)
            .then_with(|| la.abs().total_cmp(&lb.abs()))
    });
    modes.truncate(n_modes);

    let total_modes = modes.len();
    let shared_features = Arc::new(features.to_vec());
    let shared_temp = temp_opt.map(Arc::new);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut out = Vec::with_capacity(total_modes);

    for (mi, &(lambda, b_idx)) in modes.iter().enumerate() {
        let raw_red = &basis[b_idx];
        let raw_full;
        let raw: &[f64] = if let Some(ref red) = red_2d {
            raw_full = red.prolong(raw_red);
            &raw_full
        } else {
            raw_red
        };
        let mut max_u = 0.0f64;
        for i in 0..n {
            let ux = raw[3 * i];
            let uy = raw[3 * i + 1];
            let uz = raw[3 * i + 2];
            max_u = max_u.max((ux * ux + uy * uy + uz * uz).sqrt());
        }
        let scale = if max_u > 1e-30 { 1.0 / max_u } else { 1.0 };
        let mut disp = Vec::with_capacity(n);
        let mut mag = Vec::with_capacity(n);
        for i in 0..n {
            let u = [raw[3 * i] * scale, raw[3 * i + 1] * scale, raw[3 * i + 2] * scale];
            mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
            disp.push(u);
        }
        let vm = compute_solid_von_mises(project.physics.solid.formulation, mesh, &disp, &mat_exprs, None, features, params)?;
        let mut result = FieldResult::from_values(mag, project.physics.kind)?;
        result.displacement = Some(Arc::new(disp));
        result.von_mises = Some(Arc::new(vm));
        result.temperature = shared_temp.clone();
        result.secondary_values = pot_opt.clone();
        result.buckling_factor = Some(lambda);
        result.field_name = "屈曲模态位移 |φ|".to_owned();
        result.unit = "1".to_owned();

        let mut k0_mode = vec![0.0f64; eig_dof];
        let mut nkg_mode = vec![0.0f64; eig_dof];
        let mode_eig_res = buckling_eigenpair_residual(
            &k0_hom, &neg_kg, raw_red, 1.0 / lambda, &eig_is_dir, &mut k0_mode, &mut nkg_mode,
        );
        let stats = SolveStats {
            iterations: convergence.last().map(|c| c.iter).unwrap_or(0),
            final_rel_residual: mode_eig_res,
            initial_residual: convergence.first().map(|c| c.residual).unwrap_or(0.0),
            time_ms: elapsed_ms,
            dof,
            nnz,
            dirichlet_nodes,
            converged,
            max_iterations: max_sub_iters as u32,
            external: false,
        };
        let label = format!("屈曲模态 {}: λ = {:.4}", mi + 1, lambda);
        let case = Arc::new(CaseSolution {
            mesh: mesh.clone(),
            features: shared_features.clone(),
            result,
            stats,
            convergence: convergence.clone(),
            param_value: Some(lambda),
            physics: project.physics.kind,
            case_label: label,
        });
        on_mode(mi, total_modes, case.clone());
        out.push(case);
    }

    Ok(out)
}
