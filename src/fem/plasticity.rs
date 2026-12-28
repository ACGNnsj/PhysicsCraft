//! J2 von Mises elastoplasticity with linear isotropic hardening, exact radial return mapping,
//! consistent algorithmic elastoplastic tangent C_ep, and incremental Newton-Raphson load stepping.

use super::{
    assemble_identity_pairs, assemble_solid_bcs, collect_explicit_bc_boundaries,
    eval_solid_body_loads, eval_spatial, eval_tet_elasticity, eval_tet_thermal_strain, parse_solid_cte,
    parse_solid_materials, solve_cg_block3, tet_b_matrix, tet_shape_grads,
    validate_solid_rigid_body_constraints, ConvergencePoint, Csr, FieldResult, SolveStats,
    CANCELLED_MSG,
};
use crate::expr;
use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{PhysicsKind, Project};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Per-material J2 plasticity parameters `(sigma_y [Pa], hardening_H [Pa])`.
/// `None` means the material behaves purely elastically.
#[derive(Clone, Copy, Debug)]
pub struct PlasticityParams {
    pub sigma_y: f64,
    pub hardening_h: f64,
}

/// Parse optional J2 plasticity parameters for every material in the project.
pub fn parse_plasticity_params(
    project: &Project,
    params: &HashMap<String, f64>,
) -> Result<Vec<Option<PlasticityParams>>, String> {
    let mut out = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let sy_str = mat.yield_stress.trim();
        if sy_str.is_empty() {
            out.push(None);
            continue;
        }
        let sy = expr::eval(sy_str, params)
            .map_err(|e| format!("材料 '{}' 的屈服应力 σ_y '{}': {e}", mat.name, sy_str))?;
        if !sy.is_finite() || sy < 0.0 {
            return Err(format!(
                "材料 '{}' 的屈服应力 σ_y 必须为非负有限数值（当前 {sy}）",
                mat.name
            ));
        }
        if sy == 0.0 {
            out.push(None);
            continue;
        }
        let h_str = mat.hardening_modulus.trim();
        let h = if h_str.is_empty() {
            0.0
        } else {
            let val = expr::eval(h_str, params).map_err(|e| {
                format!("材料 '{}' 的强化模量 H '{}': {e}", mat.name, h_str)
            })?;
            if !val.is_finite() || val < 0.0 {
                return Err(format!(
                    "材料 '{}' 的强化模量 H 必须为非负有限数值（当前 {val}）",
                    mat.name
                ));
            }
            val
        };
        out.push(Some(PlasticityParams {
            sigma_y: sy,
            hardening_h: h,
        }));
    }
    Ok(out)
}

/// Returns true if any active domain uses a material with positive yield stress σ_y > 0.
pub fn has_plasticity(
    project: &Project,
    features: &[ResolvedFeature],
    params: &HashMap<String, f64>,
) -> Result<bool, String> {
    let parsed = parse_plasticity_params(project, params)?;
    Ok(features
        .iter()
        .any(|f| parsed.get(f.material).and_then(|p| *p).is_some()))
}

#[derive(Clone, Copy, Debug, Default)]
struct TetPlasticState {
    /// Committed plastic strain in Voigt engineering form [e_xx, e_yy, e_zz, g_xy, g_yz, g_xz].
    eps_p: [f64; 6],
    /// Committed accumulated equivalent plastic strain ε̄_p.
    eq_p: f64,
}

struct ReturnOutput {
    stress: [f64; 6],
    c_ep: [[f64; 6]; 6],
    new_state: TetPlasticState,
    vm_stress: f64,
}

/// Exact 3D J2 radial return mapping with linear isotropic hardening.
fn j2_radial_return(
    strain_total: &[f64; 6],
    eps_th_iso: f64,
    prev: TetPlasticState,
    youngs_e: f64,
    nu: f64,
    d_elastic: &[[f64; 6]; 6],
    plast: Option<PlasticityParams>,
) -> ReturnOutput {
    let mut eps_e_tr = [0.0f64; 6];
    for i in 0..6 {
        let th = if i < 3 { eps_th_iso } else { 0.0 };
        eps_e_tr[i] = strain_total[i] - prev.eps_p[i] - th;
    }

    let mut s_tr = [0.0f64; 6];
    for i in 0..6 {
        let mut acc = 0.0;
        for j in 0..6 {
            acc += d_elastic[i][j] * eps_e_tr[j];
        }
        s_tr[i] = acc;
    }

    let p = (s_tr[0] + s_tr[1] + s_tr[2]) / 3.0;
    let dev = [s_tr[0] - p, s_tr[1] - p, s_tr[2] - p, s_tr[3], s_tr[4], s_tr[5]];
    let norm_dev_sq = dev[0] * dev[0]
        + dev[1] * dev[1]
        + dev[2] * dev[2]
        + 2.0 * (dev[3] * dev[3] + dev[4] * dev[4] + dev[5] * dev[5]);
    let q_tr = (1.5 * norm_dev_sq).max(0.0).sqrt();

    let Some(pp) = plast else {
        return ReturnOutput {
            stress: s_tr,
            c_ep: *d_elastic,
            new_state: prev,
            vm_stress: q_tr,
        };
    };

    let yield_cur = pp.sigma_y + pp.hardening_h * prev.eq_p;
    let f_tr = q_tr - yield_cur;
    if f_tr <= 0.0 || q_tr <= 1e-24 {
        return ReturnOutput {
            stress: s_tr,
            c_ep: *d_elastic,
            new_state: prev,
            vm_stress: q_tr,
        };
    }

    let g = youngs_e / (2.0 * (1.0 + nu));
    let k_bulk = youngs_e / (3.0 * (1.0 - 2.0 * nu));
    // Add tiny regularization floor on H when ideally plastic to keep K_T well-conditioned.
    let h_eff = pp.hardening_h.max(1e-6 * youngs_e);
    let dgamma = f_tr / (3.0 * g + h_eff);
    let theta = (1.0 - 3.0 * g * dgamma / q_tr).max(0.0);

    let stress = [
        p + theta * dev[0],
        p + theta * dev[1],
        p + theta * dev[2],
        theta * dev[3],
        theta * dev[4],
        theta * dev[5],
    ];

    // Plastic strain increment: Δε_p = (3/2) Δγ (s_tr / q_tr) in tensor form;
    // Voigt engineering shear Δγ_ij = 2 Δε_ij = 3 Δγ (s_ij / q_tr).
    let fac_norm = 1.5 * dgamma / q_tr;
    let fac_shear = 3.0 * dgamma / q_tr;
    let new_state = TetPlasticState {
        eps_p: [
            prev.eps_p[0] + fac_norm * dev[0],
            prev.eps_p[1] + fac_norm * dev[1],
            prev.eps_p[2] + fac_norm * dev[2],
            prev.eps_p[3] + fac_shear * dev[3],
            prev.eps_p[4] + fac_shear * dev[4],
            prev.eps_p[5] + fac_shear * dev[5],
        ],
        eq_p: prev.eq_p + dgamma,
    };

    // Consistent algorithmic tangent: C_ep = K (1⊗1) + 2G θ P_dev - 2G θ_bar (n̂⊗n̂)
    let norm_dev = norm_dev_sq.sqrt();
    let n_hat = [
        dev[0] / norm_dev,
        dev[1] / norm_dev,
        dev[2] / norm_dev,
        dev[3] / norm_dev,
        dev[4] / norm_dev,
        dev[5] / norm_dev,
    ];
    let theta_bar = 1.0 / (1.0 + h_eff / (3.0 * g)) - (1.0 - theta);
    let two_g_theta = 2.0 * g * theta;
    let two_g_bar = 2.0 * g * theta_bar;

    let mut c_ep = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let vol_term = if i < 3 && j < 3 { k_bulk } else { 0.0 };
            let p_dev = if i < 3 && j < 3 {
                (if i == j { 1.0 } else { 0.0 }) - 1.0 / 3.0
            } else if i == j {
                0.5
            } else {
                0.0
            };
            c_ep[i][j] = vol_term + two_g_theta * p_dev - two_g_bar * n_hat[i] * n_hat[j];
        }
    }

    let vm_stress = (q_tr - 3.0 * g * dgamma).max(0.0);
    ReturnOutput {
        stress,
        c_ep,
        new_state,
        vm_stress,
    }
}

/// Solve a nonlinear J2 elastoplastic structural problem using incremental Newton-Raphson
/// load stepping with automatic substepping fallback.
#[allow(clippy::too_many_arguments)]
pub fn solve_solid_elastoplastic(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    temperature: Option<&[f64]>,
    potential: Option<Arc<Vec<f64>>>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let n = mesh.nodes.len();
    let dof = 3 * n;
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let max_iter = project.study.max_iterations.clamp(10, 50_000);
    let mat_exprs = parse_solid_materials(project)?;
    let plast_params = parse_plasticity_params(project, params)?;

    let thermal_owned = if let Some(temp) = temperature {
        if temp.len() != n {
            return Err("耦合温度场节点数与网格不匹配".to_owned());
        }
        let t_ref = expr::eval(&project.physics.solid.ref_temperature, params)
            .map_err(|e| format!("参考温度 T_ref '{}': {e}", project.physics.solid.ref_temperature))?;
        let alpha_exprs = parse_solid_cte(project)?;
        Some((temp, t_ref, alpha_exprs))
    } else {
        None
    };
    let thermal_ref = thermal_owned.as_ref().map(|(t, tr, a)| (*t, *tr, a.as_slice()));

    // Precompute per-tet geometry, elasticity, body load, and thermal strain once.
    let dom_loads = eval_solid_body_loads(project, features)?;
    let mut dom_e = vec![0.0f64; features.len()];
    let mut f_body = vec![0.0f64; dof];
    struct TetCache {
        tet: [u32; 4],
        vol: f64,
        b: [[f64; 12]; 6],
        e: f64,
        nu: f64,
        d_el: [[f64; 6]; 6],
        eps_th: f64,
        plast: Option<PlasticityParams>,
    }
    let mut tet_cache = Vec::with_capacity(mesh.tets.len());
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
        let dom = mesh.tet_domain[ti] as usize;
        let mat_idx = features.get(dom).map(|f| f.material).unwrap_or(0);
        let (e_val, d_el) = eval_tet_elasticity(mesh, features, &mat_exprs, params, ti, centroid)?;
        if dom < dom_e.len() {
            dom_e[dom] = e_val;
        }
        let nu_val = eval_spatial(&mat_exprs[mat_idx].1, params, centroid)
            .map_err(|e| format!("域 #{} 泊松比 ν 求值失败: {e}", dom + 1))?;
        let eps_th = if let Some((temp, t_ref, alpha_exprs)) = thermal_ref {
            eval_tet_thermal_strain(mesh, features, alpha_exprs, params, ti, tet, centroid, temp, t_ref)?
        } else {
            0.0
        };
        if let Some(load_exprs) = dom_loads.get(dom) {
            let fx = eval_spatial(&load_exprs[0], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 X 分量求值失败: {e}", dom + 1))?;
            let fy = eval_spatial(&load_exprs[1], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 Y 分量求值失败: {e}", dom + 1))?;
            let fz = eval_spatial(&load_exprs[2], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 Z 分量求值失败: {e}", dom + 1))?;
            let w = vol * 0.25;
            for &ni in &tet {
                let b = 3 * ni as usize;
                f_body[b] += fx * w;
                f_body[b + 1] += fy * w;
                f_body[b + 2] += fz * w;
            }
        }
        tet_cache.push(TetCache {
            tet,
            vol,
            b: tet_b_matrix(&grads),
            e: e_val,
            nu: nu_val,
            d_el,
            eps_th,
            plast: plast_params.get(mat_idx).copied().flatten(),
        });
    }

    // Assemble boundary conditions & identity pairs (linear penalty / spring stiffness + traction RHS).
    let mut bc_triplets = Vec::new();
    let mut f_bc = vec![0.0f64; dof];
    let mut is_dirichlet = vec![false; dof];
    let mut dir_value = vec![0.0f64; dof];
    let oblique_rollers = assemble_solid_bcs(
        project,
        mesh,
        params,
        &dom_e,
        &mut bc_triplets,
        &mut f_bc,
        &mut is_dirichlet,
        &mut dir_value,
    )?;
    let mut coupled_edges = Vec::new();
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        let explicit_bcs = collect_explicit_bc_boundaries(project, PhysicsKind::SolidMechanics);
        assemble_identity_pairs(
            mesh,
            &active_pairs,
            &explicit_bcs,
            &dom_e,
            3,
            false,
            params,
            &mut bc_triplets,
            &mut coupled_edges,
        )?;
    }
    validate_solid_rigid_body_constraints(mesh, &coupled_edges, &is_dirichlet, &oblique_rollers)?;

    let k_bc = if bc_triplets.is_empty() {
        None
    } else {
        let mut padded = bc_triplets.clone();
        padded.reserve(dof);
        for i in 0..dof {
            padded.push((i as u32, i as u32, 0.0));
        }
        Some(Csr::from_triplets(dof, padded)?)
    };
    let mut f_ext_full = vec![0.0f64; dof];
    for i in 0..dof {
        f_ext_full[i] = f_body[i] + f_bc[i];
    }

    let dirichlet_dofs = is_dirichlet.iter().filter(|b| **b).count();
    let dir_zero = vec![0.0f64; dof];
    let nl_tol = tol.clamp(1e-7, 1e-4);
    let inner_tol = (nl_tol * 0.1).clamp(1e-10, 1e-6);

    let mut u = vec![0.0f64; dof];
    let mut committed_states = vec![TetPlasticState::default(); tet_cache.len()];
    let mut final_vm_elem = vec![0.0f64; tet_cache.len()];
    let mut convergence = Vec::new();
    let mut total_newton_iters = 0usize;
    let mut last_nnz = 0usize;

    let mut alpha = 0.0f64;
    let mut d_alpha = 0.125f64; // 8 nominal load steps with adaptive bisection
    let mut substep_halvings = 0u32;
    let mut k_bc_u = vec![0.0f64; dof];

    while alpha < 1.0 - 1e-12 {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let next_alpha = (alpha + d_alpha).min(1.0);
        let u_saved = u.clone();
        // Enforce prescribed Dirichlet displacement at current load factor.
        for i in 0..dof {
            if is_dirichlet[i] {
                u[i] = next_alpha * dir_value[i];
            }
        }

        let mut step_converged = false;
        let mut trial_states = committed_states.clone();
        let mut trial_vm = vec![0.0f64; tet_cache.len()];

        for _nr_iter in 0..20 {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED_MSG.to_owned());
            }
            total_newton_iters += 1;

            let mut kt_triplets = Vec::with_capacity(tet_cache.len() * 144 + bc_triplets.len());
            kt_triplets.extend_from_slice(&bc_triplets);
            let mut f_int = vec![0.0f64; dof];

            for (ei, tc) in tet_cache.iter().enumerate() {
                let mut u_loc = [0.0f64; 12];
                for a in 0..4 {
                    let b = 3 * tc.tet[a] as usize;
                    u_loc[3 * a] = u[b];
                    u_loc[3 * a + 1] = u[b + 1];
                    u_loc[3 * a + 2] = u[b + 2];
                }
                let mut strain = [0.0f64; 6];
                for r in 0..6 {
                    let mut s = 0.0;
                    for c in 0..12 {
                        s += tc.b[r][c] * u_loc[c];
                    }
                    strain[r] = s;
                }
                let ret = j2_radial_return(
                    &strain,
                    next_alpha * tc.eps_th,
                    committed_states[ei],
                    tc.e,
                    tc.nu,
                    &tc.d_el,
                    tc.plast,
                );
                trial_states[ei] = ret.new_state;
                trial_vm[ei] = ret.vm_stress;

                // Internal nodal force f_int_e = V B^T σ
                for c in 0..12 {
                    let mut s = 0.0;
                    for r in 0..6 {
                        s += tc.b[r][c] * ret.stress[r];
                    }
                    let node_idx = tc.tet[c / 3] as usize;
                    f_int[3 * node_idx + (c % 3)] += s * tc.vol;
                }

                // Consistent element tangent stiffness K_T_e = V B^T C_ep B
                let mut db = [[0.0f64; 12]; 6];
                for i in 0..6 {
                    for j in 0..12 {
                        let mut s = 0.0;
                        for k in 0..6 {
                            s += ret.c_ep[i][k] * tc.b[k][j];
                        }
                        db[i][j] = s;
                    }
                }
                for i in 0..12 {
                    let ri = 3 * tc.tet[i / 3] + (i % 3) as u32;
                    for j in i..12 {
                        let cj = 3 * tc.tet[j / 3] + (j % 3) as u32;
                        let mut s = 0.0;
                        for k in 0..6 {
                            s += tc.b[k][i] * db[k][j];
                        }
                        let val = s * tc.vol;
                        if val.abs() > 1e-30 {
                            kt_triplets.push((ri, cj, val));
                            if i != j {
                                kt_triplets.push((cj, ri, val));
                            }
                        }
                    }
                }
            }

            // Add linear BC penalty / spring forces K_bc u.
            if let Some(ref kbc) = k_bc {
                kbc.matvec(&u, &mut k_bc_u);
            } else {
                k_bc_u.fill(0.0);
            }
            let mut residual = vec![0.0f64; dof];
            let mut res_norm_sq = 0.0f64;
            let mut ref_norm_sq = 0.0f64;
            for i in 0..dof {
                let fi = f_int[i] + k_bc_u[i];
                if is_dirichlet[i] {
                    residual[i] = 0.0;
                } else {
                    let fe = next_alpha * f_ext_full[i];
                    let r = fe - fi;
                    residual[i] = r;
                    res_norm_sq += r * r;
                    ref_norm_sq += fe.abs().max(fi.abs()).powi(2);
                }
            }
            let res_norm = res_norm_sq.sqrt();
            let ref_norm = ref_norm_sq.sqrt().max(1.0);
            let rel_res = res_norm / ref_norm;
            convergence.push(ConvergencePoint {
                iter: total_newton_iters,
                residual: res_norm,
                rel_residual: rel_res,
            });
            progress(total_newton_iters, res_norm, rel_res);

            if rel_res <= nl_tol {
                step_converged = true;
                break;
            }

            let mut kt = Csr::from_triplets(dof, kt_triplets)?;
            last_nnz = kt.values.len();
            kt.apply_dirichlet(&is_dirichlet, &dir_zero, &mut residual);
            let (du, _, _) = solve_cg_block3(
                &kt,
                &residual,
                &is_dirichlet,
                &dir_zero,
                inner_tol,
                max_iter,
                cancel,
                &mut |_, _, _| {},
            )?;
            for i in 0..dof {
                if !is_dirichlet[i] {
                    u[i] += du[i];
                }
            }
        }

        if step_converged {
            committed_states = trial_states;
            final_vm_elem = trial_vm;
            alpha = next_alpha;
            substep_halvings = 0;
        } else if substep_halvings < 4 {
            // Bisect load step and retry from last committed state.
            u = u_saved;
            d_alpha *= 0.5;
            substep_halvings += 1;
        } else {
            return Err(format!(
                "J2 弹塑性载荷步 α = {:.3} 在多次步长二分后仍未收敛（已拒绝提交未平衡塑性历史），请减小载荷或增大强化模量 H",
                next_alpha
            ));
        }
    }

    // Build nodal displacement, volume-averaged von Mises stress, and equivalent plastic strain.
    let mut disp = Vec::with_capacity(n);
    let mut mag = Vec::with_capacity(n);
    for i in 0..n {
        let ui = [u[3 * i], u[3 * i + 1], u[3 * i + 2]];
        mag.push((ui[0] * ui[0] + ui[1] * ui[1] + ui[2] * ui[2]).sqrt());
        disp.push(ui);
    }

    let mut vm_acc = vec![0.0f64; n];
    let mut ep_acc = vec![0.0f64; n];
    let mut vol_acc = vec![0.0f64; n];
    for (ei, tc) in tet_cache.iter().enumerate() {
        let vm = final_vm_elem[ei];
        let ep = committed_states[ei].eq_p;
        for &ni in &tc.tet {
            let idx = ni as usize;
            vm_acc[idx] += vm * tc.vol;
            ep_acc[idx] += ep * tc.vol;
            vol_acc[idx] += tc.vol;
        }
    }
    let vm_nodal: Vec<f64> = vm_acc
        .into_iter()
        .zip(vol_acc.iter())
        .map(|(a, &w)| if w > 0.0 { a / w } else { 0.0 })
        .collect();
    let ep_nodal: Vec<f64> = ep_acc
        .into_iter()
        .zip(vol_acc.iter())
        .map(|(a, &w)| if w > 0.0 { a / w } else { 0.0 })
        .collect();

    let mut result = FieldResult::from_values(mag, project.physics.kind)?;
    result.displacement = Some(Arc::new(disp));
    result.von_mises = Some(Arc::new(vm_nodal));
    result.plastic_strain = Some(Arc::new(ep_nodal));
    result.secondary_values = potential;

    let stats = SolveStats {
        iterations: total_newton_iters,
        final_rel_residual: convergence.last().map(|c| c.rel_residual).unwrap_or(0.0),
        initial_residual: convergence.first().map(|c| c.residual).unwrap_or(0.0),
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof,
        nnz: last_nnz,
        dirichlet_nodes: dirichlet_dofs,
        converged: true,
        max_iterations: max_iter,
        external: false,
    };
    Ok((result, stats, convergence))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn j2_radial_return_matches_exact_uniaxial_plasticity() {
        // Uniaxial bar with E = 200 GPa, nu = 0 (purely 1D lateral-free test), sigma_y = 250 MPa, H = 20 GPa.
        // At total axial strain eps = 0.005: elastic trial stress = 1000 MPa > 250 MPa.
        // Exact isotropic hardening solution:
        //   eps_p = (E * eps - sigma_y) / (E + H) = 750e6 / 220e9 = 3.4090909e-3
        //   sigma = sigma_y + H * eps_p = 318.181818 MPa
        let e = 200e9;
        let nu = 0.0;
        let sy = 250e6;
        let h = 20e9;
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = e / (2.0 * (1.0 + nu));
        let mut d_el = [[0.0f64; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                d_el[i][j] = lam + if i == j { 2.0 * mu } else { 0.0 };
            }
        }
        d_el[3][3] = mu;
        d_el[4][4] = mu;
        d_el[5][5] = mu;
        let eps = 0.005;
        let strain = [eps, 0.0, 0.0, 0.0, 0.0, 0.0];
        // Note: with nu = 0, radial return on [eps, 0, 0] produces triaxial hydrostatic stress p = E*eps/3,
        // so deviatoric trial is [2/3 E eps, -1/3 E eps, -1/3 E eps], q_tr = E * eps, 3G = 1.5 * E.
        // Exact radial return gives dgamma = (E*eps - sy) / (1.5*E + H).
        let out = j2_radial_return(
            &strain,
            0.0,
            TetPlasticState::default(),
            e,
            nu,
            &d_el,
            Some(PlasticityParams {
                sigma_y: sy,
                hardening_h: h,
            }),
        );
        let g = e / 2.0;
        let expected_dg = (e * eps - sy) / (3.0 * g + h);
        let expected_vm = sy + h * expected_dg;
        assert!(
            (out.new_state.eq_p - expected_dg).abs() < 1e-12,
            "eq_p mismatch: got {} expected {}",
            out.new_state.eq_p,
            expected_dg
        );
        assert!(
            (out.vm_stress - expected_vm).abs() / expected_vm < 1e-12,
            "vm mismatch: got {} expected {}",
            out.vm_stress,
            expected_vm
        );
    }
}
