//! J2 von Mises elastoplasticity with linear isotropic hardening, exact radial return mapping,
//! consistent algorithmic elastoplastic tangent C_ep, and incremental Newton-Raphson load stepping.

use super::solid_2d::{
    apply_2d_out_of_plane_constraints, axisymmetric_b_matrix, TET_GAUSS4_N,
};
use super::{
    assemble_identity_pairs_with_measure, assemble_solid_bcs, collect_explicit_bc_boundaries,
    eval_solid_body_loads, eval_spatial, eval_tet_elasticity_with_formulation,
    eval_tet_thermal_strain, parse_solid_cte, parse_solid_materials, solve_cg_block3, tet_b_matrix,
    tet_shape_grads, validate_solid_rigid_body_constraints_for_formulation, ConvergencePoint, Csr,
    FieldResult, SolveStats, CANCELLED_MSG,
};
use crate::expr;
use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{PhysicsKind, Project, SolidFormulation};
use std::f64::consts::TAU;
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

/// Committed elastoplastic state carried across transient time steps.
#[derive(Clone, Debug)]
pub struct PlasticHistory {
    u: Vec<f64>,
    gp_states: Vec<TetPlasticState>,
    prev_eps_th: Vec<f64>,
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


/// Exact 2D plane-stress J2 return mapping (`σ_zz = τ_yz = τ_xz = 0`) with linear isotropic
/// hardening and exact symmetric consistent algorithmic tangent (Simo & Taylor 1986).
///
/// Out-of-plane shear stabilization (`γ_yz`, `γ_xz`) is kept purely elastic with modulus `G`
/// so thin 3D slab meshes remain z-invariant without polluting the 2D yield surface.
fn j2_plane_stress_return(
    strain_total: &[f64; 6],
    eps_th_iso: f64,
    prev: TetPlasticState,
    youngs_e: f64,
    nu: f64,
    d_elastic: &[[f64; 6]; 6],
    plast: Option<PlasticityParams>,
) -> ReturnOutput {
    let g = youngs_e / (2.0 * (1.0 + nu));
    let c_ps = youngs_e / (1.0 - nu * nu);
    let e_xx = strain_total[0] - prev.eps_p[0] - eps_th_iso;
    let e_yy = strain_total[1] - prev.eps_p[1] - eps_th_iso;
    let g_xy = strain_total[3] - prev.eps_p[3];

    let s_xx_tr = c_ps * (e_xx + nu * e_yy);
    let s_yy_tr = c_ps * (nu * e_xx + e_yy);
    let t_xy_tr = g * g_xy;
    let q_tr = (s_xx_tr * s_xx_tr - s_xx_tr * s_yy_tr + s_yy_tr * s_yy_tr + 3.0 * t_xy_tr * t_xy_tr)
        .max(0.0)
        .sqrt();

    let s_yz_stab = g * strain_total[4];
    let s_xz_stab = g * strain_total[5];

    let Some(pp) = plast else {
        return ReturnOutput {
            stress: [s_xx_tr, s_yy_tr, 0.0, t_xy_tr, s_yz_stab, s_xz_stab],
            c_ep: *d_elastic,
            new_state: prev,
            vm_stress: q_tr,
        };
    };

    let yield_cur = pp.sigma_y + pp.hardening_h * prev.eq_p;
    if q_tr <= yield_cur || q_tr <= 1e-24 {
        return ReturnOutput {
            stress: [s_xx_tr, s_yy_tr, 0.0, t_xy_tr, s_yz_stab, s_xz_stab],
            c_ep: *d_elastic,
            new_state: prev,
            vm_stress: q_tr,
        };
    }

    // Diagonalized plane-stress basis: a = (σ_xx + σ_yy)/2, b = (σ_xx - σ_yy)/2, c = τ_xy.
    // Yield surface: q(η)^2 = a(η)^2 + 3 (b(η)^2 + c(η)^2), η = Δγ / q >= 0.
    let h_eff = pp.hardening_h.max(1e-6 * youngs_e);
    let a0 = 0.5 * (s_xx_tr + s_yy_tr);
    let b0 = 0.5 * (s_xx_tr - s_yy_tr);
    let c0 = t_xy_tr;
    let alpha_a = youngs_e / (2.0 * (1.0 - nu));
    let three_g = 3.0 * g;

    // Bracketed 1D Newton-Raphson for f(η) = (1 - H_eff * η) * q(η) - yield_cur = 0.
    let mut lo = 0.0f64;
    let mut hi = (1.0 / h_eff).min((q_tr / yield_cur - 1.0) / alpha_a.min(three_g) + 1e-12);
    // Ensure f(hi) <= 0
    for _ in 0..32 {
        let da = 1.0 + alpha_a * hi;
        let db = 1.0 + three_g * hi;
        let qh = ((a0 / da).powi(2) + 3.0 * ((b0 / db).powi(2) + (c0 / db).powi(2))).sqrt();
        if (1.0 - h_eff * hi) * qh - yield_cur <= 0.0 {
            break;
        }
        hi = (hi * 2.0).min(1.0 / h_eff);
    }
    let mut eta = (q_tr - yield_cur) / ((three_g + h_eff) * q_tr);
    if eta <= lo || eta >= hi {
        eta = 0.5 * (lo + hi);
    }
    let tol_f = 1e-13 * yield_cur.max(1.0);
    for _ in 0..30 {
        let da = 1.0 + alpha_a * eta;
        let db = 1.0 + three_g * eta;
        let a = a0 / da;
        let b = b0 / db;
        let c = c0 / db;
        let q = (a * a + 3.0 * (b * b + c * c)).max(1e-48).sqrt();
        let f = (1.0 - h_eff * eta) * q - yield_cur;
        if f.abs() <= tol_f {
            break;
        }
        if f > 0.0 {
            lo = eta;
        } else {
            hi = eta;
        }
        let dq = -(alpha_a * a * a / da + 3.0 * three_g * (b * b + c * c) / db) / q;
        let df = (1.0 - h_eff * eta) * dq - h_eff * q;
        let next = if df.abs() > 1e-30 { eta - f / df } else { 0.5 * (lo + hi) };
        eta = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
    }

    let da = 1.0 + alpha_a * eta;
    let db = 1.0 + three_g * eta;
    let a = a0 / da;
    let b = b0 / db;
    let c = c0 / db;
    let q = (a * a + 3.0 * (b * b + c * c)).max(1e-48).sqrt();
    let dgamma = eta * q;

    let s_xx = a + b;
    let s_yy = a - b;
    let t_xy = c;

    // Plastic strain increment: Δε_p = η P_ps s (with Δε_zz_p = -(Δε_xx_p + Δε_yy_p)).
    let deps_xx = eta * 0.5 * (a + 3.0 * b);
    let deps_yy = eta * 0.5 * (a - 3.0 * b);
    let deps_zz = -(deps_xx + deps_yy);
    let dgam_xy = eta * 3.0 * c;
    let new_state = TetPlasticState {
        eps_p: [
            prev.eps_p[0] + deps_xx,
            prev.eps_p[1] + deps_yy,
            prev.eps_p[2] + deps_zz,
            prev.eps_p[3] + dgam_xy,
            prev.eps_p[4],
            prev.eps_p[5],
        ],
        eq_p: prev.eq_p + dgamma,
    };

    // Exact symmetric 3x3 consistent tangent in (xx, yy, xy):
    // Ξ = (D_ps^{-1} + η P_ps)^{-1}, C_ep = Ξ - (Ξ n ⊗ Ξ n) / (n^T Ξ n + H_eff / (1 - H_eff η))
    let lam_a = (youngs_e / (1.0 - nu)) / da;
    let lam_b = (2.0 * g) / db;
    let lam_c = g / db;
    let xi = [
        [0.5 * (lam_a + lam_b), 0.5 * (lam_a - lam_b), 0.0],
        [0.5 * (lam_a - lam_b), 0.5 * (lam_a + lam_b), 0.0],
        [0.0, 0.0, lam_c],
    ];
    let n_vec = [0.5 * (a + 3.0 * b) / q, 0.5 * (a - 3.0 * b) / q, 3.0 * c / q];
    let mut xi_n = [0.0f64; 3];
    for i in 0..3 {
        xi_n[i] = xi[i][0] * n_vec[0] + xi[i][1] * n_vec[1] + xi[i][2] * n_vec[2];
    }
    let n_xi_n = n_vec[0] * xi_n[0] + n_vec[1] * xi_n[1] + n_vec[2] * xi_n[2];
    let one_minus_h_eta = (1.0 - h_eff * eta).max(1e-12);
    let denom = n_xi_n + h_eff / one_minus_h_eta;

    let mut c_ep = [[0.0f64; 6]; 6];
    let map = [0usize, 1, 3];
    for i in 0..3 {
        for j in 0..3 {
            c_ep[map[i]][map[j]] = xi[i][j] - (xi_n[i] * xi_n[j]) / denom;
        }
    }
    c_ep[4][4] = g;
    c_ep[5][5] = g;

    ReturnOutput {
        stress: [s_xx, s_yy, 0.0, t_xy, s_yz_stab, s_xz_stab],
        c_ep,
        new_state,
        vm_stress: q,
    }
}

fn j2_return_for_formulation(
    formulation: SolidFormulation,
    strain_total: &[f64; 6],
    eps_th_iso: f64,
    prev: TetPlasticState,
    youngs_e: f64,
    nu: f64,
    d_elastic: &[[f64; 6]; 6],
    plast: Option<PlasticityParams>,
) -> ReturnOutput {
    match formulation {
        SolidFormulation::PlaneStress => {
            j2_plane_stress_return(strain_total, eps_th_iso, prev, youngs_e, nu, d_elastic, plast)
        }
        SolidFormulation::Axisymmetric2D => {
            // Exclude y-stabilization shears (indices 3, 4) from the J2 yield surface;
            // retain elastic shear stabilization μ on those two components.
            let mu = youngs_e / (2.0 * (1.0 + nu));
            let s_clean = [
                strain_total[0],
                strain_total[1],
                strain_total[2],
                0.0,
                0.0,
                strain_total[5],
            ];
            let mut ret = j2_radial_return(&s_clean, eps_th_iso, prev, youngs_e, nu, d_elastic, plast);
            ret.stress[3] = mu * strain_total[3];
            ret.stress[4] = mu * strain_total[4];
            for k in 0..6 {
                ret.c_ep[3][k] = 0.0;
                ret.c_ep[k][3] = 0.0;
                ret.c_ep[4][k] = 0.0;
                ret.c_ep[k][4] = 0.0;
            }
            ret.c_ep[3][3] = mu;
            ret.c_ep[4][4] = mu;
            ret
        }
        SolidFormulation::Full3D | SolidFormulation::PlaneStrain => {
            j2_radial_return(strain_total, eps_th_iso, prev, youngs_e, nu, d_elastic, plast)
        }
    }
}

fn accumulate_gp_internal_and_tangent(
    b: &[[f64; 12]; 6],
    weight: f64,
    stress: &[f64; 6],
    c_ep: &[[f64; 6]; 6],
    tet: [u32; 4],
    f_int: &mut [f64],
    kt_triplets: &mut Vec<(u32, u32, f64)>,
) {
    for c in 0..12 {
        let mut s = 0.0;
        for r in 0..6 {
            s += b[r][c] * stress[r];
        }
        let node_idx = tet[c / 3] as usize;
        f_int[3 * node_idx + (c % 3)] += s * weight;
    }

    let mut db = [[0.0f64; 12]; 6];
    for i in 0..6 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..6 {
                s += c_ep[i][k] * b[k][j];
            }
            db[i][j] = s;
        }
    }
    for i in 0..12 {
        let ri = 3 * tet[i / 3] + (i % 3) as u32;
        for j in i..12 {
            let cj = 3 * tet[j / 3] + (j % 3) as u32;
            let mut s = 0.0;
            for k in 0..6 {
                s += b[k][i] * db[k][j];
            }
            let val = s * weight;
            if val.abs() > 1e-30 {
                kt_triplets.push((ri, cj, val));
                if i != j {
                    kt_triplets.push((cj, ri, val));
                }
            }
        }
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
    solve_solid_elastoplastic_with_history(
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

struct GaussPoint {
    b: [[f64; 12]; 6],
    weight: f64,
}

struct TetCache {
    tet_idx: usize,
    tet: [u32; 4],
    vol: f64,
    gp_start: usize,
    gp_len: usize,
    e: f64,
    nu: f64,
    d_el: [[f64; 6]; 6],
    eps_th: f64,
    plast: Option<PlasticityParams>,
}

fn build_elastoplastic_field_result(
    mesh: &MeshData,
    physics_kind: crate::model::PhysicsKind,
    u: &[f64],
    tet_cache: &[TetCache],
    gp_list: &[GaussPoint],
    committed_states: &[TetPlasticState],
    elem_stress: (&[f64], &[[f64; 6]]),
) -> Result<FieldResult, String> {
    let n = mesh.nodes.len();
    let (final_vm_elem, final_sig_elem) = elem_stress;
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
        let mut ep_w_sum = 0.0;
        let mut w_sum = 0.0;
        for gp_idx in tc.gp_start..(tc.gp_start + tc.gp_len) {
            let w = gp_list[gp_idx].weight;
            ep_w_sum += committed_states[gp_idx].eq_p * w;
            w_sum += w;
        }
        let ep = if w_sum > 0.0 { ep_w_sum / w_sum } else { 0.0 };
        let w_elem = if w_sum > 0.0 { w_sum } else { tc.vol };
        for &ni in &tc.tet {
            let idx = ni as usize;
            vm_acc[idx] += vm * w_elem;
            ep_acc[idx] += ep * w_elem;
            vol_acc[idx] += w_elem;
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

    let mut result = FieldResult::from_values(mag, physics_kind)?;
    result.displacement = Some(Arc::new(disp));
    let mut elem_stress_voigt = vec![[0.0f64; 6]; mesh.tets.len()];
    for (ei, tc) in tet_cache.iter().enumerate() {
        elem_stress_voigt[tc.tet_idx] = final_sig_elem[ei];
    }
    result.von_mises = Some(Arc::new(vm_nodal));
    result.plastic_strain = Some(Arc::new(ep_nodal));
    result.element_stress_voigt = Some(Arc::new(elem_stress_voigt));
    Ok(result)
}

fn init_plastic_continuation(
    prev_hist: Option<&PlasticHistory>,
    dof: usize,
    n_gp: usize,
    n_tets: usize,
) -> (Vec<f64>, Vec<TetPlasticState>, Option<&[f64]>, bool) {
    match prev_hist {
        Some(prev)
            if prev.u.len() == dof
                && prev.gp_states.len() == n_gp
                && prev.prev_eps_th.len() == n_tets =>
        {
            (
                prev.u.clone(),
                prev.gp_states.clone(),
                Some(prev.prev_eps_th.as_slice()),
                true,
            )
        }
        _ => (
            vec![0.0f64; dof],
            vec![TetPlasticState::default(); n_gp],
            None,
            false,
        ),
    }
}

/// Solve a nonlinear J2 elastoplastic structural step, optionally continuing from and updating
/// a committed `PlasticHistory` (used for path-dependent transient thermo-elastoplasticity).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn eval_plastic_trial_forces(
    formulation: SolidFormulation,
    tet_cache: &[TetCache],
    gp_list: &[GaussPoint],
    committed_states: &[TetPlasticState],
    prev_eps_th_opt: Option<&[f64]>,
    next_alpha: f64,
    u_vec: &[f64],
    f_int_out: &mut [f64],
    mut states_out: Option<(&mut [TetPlasticState], &mut [f64], &mut [[f64; 6]])>,
) {
    f_int_out.fill(0.0);
    for (ei, tc) in tet_cache.iter().enumerate() {
        let mut u_loc = [0.0f64; 12];
        for a in 0..4 {
            let b_idx = 3 * tc.tet[a] as usize;
            u_loc[3 * a] = u_vec[b_idx];
            u_loc[3 * a + 1] = u_vec[b_idx + 1];
            u_loc[3 * a + 2] = u_vec[b_idx + 2];
        }
        let mut vm_w_sum = 0.0;
        let mut sig_w_sum = [0.0f64; 6];
        let mut w_sum = 0.0;
        for gp_idx in tc.gp_start..(tc.gp_start + tc.gp_len) {
            let gp = &gp_list[gp_idx];
            let mut strain = [0.0f64; 6];
            for r in 0..6 {
                let mut s = 0.0;
                for c in 0..12 {
                    s += gp.b[r][c] * u_loc[c];
                }
                strain[r] = s;
            }
            let eps_th_step = if let Some(prev_th) = prev_eps_th_opt {
                prev_th[ei] + next_alpha * (tc.eps_th - prev_th[ei])
            } else {
                next_alpha * tc.eps_th
            };
            let ret = j2_return_for_formulation(
                formulation,
                &strain,
                eps_th_step,
                committed_states[gp_idx],
                tc.e,
                tc.nu,
                &tc.d_el,
                tc.plast,
            );
            if let Some((ref mut st, _, _)) = states_out {
                st[gp_idx] = ret.new_state;
                vm_w_sum += ret.vm_stress * gp.weight;
                for k in 0..6 {
                    sig_w_sum[k] += ret.stress[k] * gp.weight;
                }
                w_sum += gp.weight;
            }
            for a in 0..4 {
                let b_idx = 3 * tc.tet[a] as usize;
                for d in 0..3 {
                    let col = 3 * a + d;
                    let mut fe_a = 0.0;
                    for r in 0..6 {
                        fe_a += gp.b[r][col] * ret.stress[r];
                    }
                    f_int_out[b_idx + d] += gp.weight * fe_a;
                }
            }
        }
        if let Some((_, ref mut vm_out, ref mut sig_out)) = states_out {
            vm_out[ei] = if w_sum > 0.0 { vm_w_sum / w_sum } else { 0.0 };
            if w_sum > 0.0 {
                for k in 0..6 {
                    sig_out[ei][k] = sig_w_sum[k] / w_sum;
                }
            }
        }
    }
}

pub fn solve_solid_elastoplastic_with_history(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    temperature: Option<&[f64]>,
    potential: Option<Arc<Vec<f64>>>,
    history: Option<&mut Option<PlasticHistory>>,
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

    let formulation = project.physics.solid.formulation;
    let is_axi = formulation == SolidFormulation::Axisymmetric2D;

    // Precompute per-tet geometry, Gauss points, elasticity, body load, and thermal strain once.
    let dom_loads = eval_solid_body_loads(project, features)?;
    let mut dom_e = vec![0.0f64; features.len()];
    let mut f_body = vec![0.0f64; dof];
    let mut tet_cache = Vec::with_capacity(mesh.tets.len());
    let mut gp_list = Vec::with_capacity(mesh.tets.len() * if is_axi { 4 } else { 1 });
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let pts = [
            mesh.node_vec(tet[0]),
            mesh.node_vec(tet[1]),
            mesh.node_vec(tet[2]),
            mesh.node_vec(tet[3]),
        ];
        if is_axi {
            for p in &pts {
                if p.x < -1e-7 {
                    return Err(format!(
                        "2D 轴对称网格节点径向坐标 r = X 必须 >= 0（检测到 X = {:.4e} m）",
                        p.x
                    ));
                }
            }
        }
        let Some((vol, grads)) = tet_shape_grads(pts) else {
            continue;
        };
        let centroid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
        let dom = mesh.tet_domain[ti] as usize;
        let mat_idx = features.get(dom).map(|f| f.material).unwrap_or(0);
        let (e_val, d_el) = eval_tet_elasticity_with_formulation(
            formulation,
            mesh,
            features,
            &mat_exprs,
            params,
            ti,
            centroid,
        )?;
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
        let gp_start = gp_list.len();
        if is_axi {
            let w_tet = vol * 0.25;
            for n_vals in &TET_GAUSS4_N {
                let r_q = (n_vals[0] * pts[0].x
                    + n_vals[1] * pts[1].x
                    + n_vals[2] * pts[2].x
                    + n_vals[3] * pts[3].x)
                    .max(1e-12);
                let weight = TAU * r_q * w_tet;
                gp_list.push(GaussPoint {
                    b: axisymmetric_b_matrix(&grads, n_vals, r_q),
                    weight,
                });
            }
        } else {
            gp_list.push(GaussPoint {
                b: tet_b_matrix(&grads),
                weight: vol,
            });
        }
        let gp_len = gp_list.len() - gp_start;

        if let Some(load_exprs) = dom_loads.get(dom) {
            let fx = eval_spatial(&load_exprs[0], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 X 分量求值失败: {e}", dom + 1))?;
            let fy = eval_spatial(&load_exprs[1], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 Y 分量求值失败: {e}", dom + 1))?;
            let fz = eval_spatial(&load_exprs[2], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 Z 分量求值失败: {e}", dom + 1))?;
            if is_axi {
                let w_tet = vol * 0.25;
                for n_vals in &TET_GAUSS4_N {
                    let r_q = (n_vals[0] * pts[0].x
                        + n_vals[1] * pts[1].x
                        + n_vals[2] * pts[2].x
                        + n_vals[3] * pts[3].x)
                        .max(1e-12);
                    let weight = TAU * r_q * w_tet;
                    for a in 0..4 {
                        let b_idx = 3 * tet[a] as usize;
                        f_body[b_idx] += weight * n_vals[a] * fx;
                        f_body[b_idx + 2] += weight * n_vals[a] * fz;
                    }
                }
            } else {
                let w = vol * 0.25;
                for &ni in &tet {
                    let b_idx = 3 * ni as usize;
                    f_body[b_idx] += fx * w;
                    f_body[b_idx + 1] += fy * w;
                    f_body[b_idx + 2] += fz * w;
                }
            }
        }
        tet_cache.push(TetCache {
            tet_idx: ti,
            tet,
            vol,
            gp_start,
            gp_len,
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
        assemble_identity_pairs_with_measure(
            mesh,
            &active_pairs,
            &explicit_bcs,
            &dom_e,
            3,
            false,
            is_axi,
            params,
            &mut bc_triplets,
            &mut coupled_edges,
        )?;
    }
    apply_2d_out_of_plane_constraints(
        formulation,
        mesh,
        &mut bc_triplets,
        &mut is_dirichlet,
        &mut dir_value,
    )?;
    validate_solid_rigid_body_constraints_for_formulation(
        formulation,
        mesh,
        &coupled_edges,
        &is_dirichlet,
        &oblique_rollers,
    )?;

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
    let nl_cfg = &project.study.nonlinear;
    let use_damped_newton = nl_cfg.kind == crate::model::NonlinearSolverKind::DampedNewton;
    let nl_tol = if use_damped_newton {
        nl_cfg.rel_tol.clamp(1e-12, 1e-2)
    } else {
        tol.clamp(1e-7, 1e-4)
    };
    let max_nr_iters = nl_cfg.max_iterations.clamp(1, 500) as usize;
    let init_ls_alpha = nl_cfg.initial_damping.clamp(1e-4, 1.0);
    let min_ls_alpha = nl_cfg.min_damping.clamp(1e-8, init_ls_alpha);
    let armijo_c = nl_cfg.armijo_c.clamp(1e-6, 0.5);
    let inner_tol = (nl_tol * 0.1).clamp(1e-10, 1e-6);

    let (mut u, mut committed_states, prev_eps_th_opt, is_continuation) =
        init_plastic_continuation(history.as_deref().and_then(|s| s.as_ref()), dof, gp_list.len(), tet_cache.len());
    let mut final_vm_elem = vec![0.0f64; tet_cache.len()];
    let mut final_sig_elem = vec![[0.0f64; 6]; tet_cache.len()];
    let mut convergence = Vec::new();
    let mut total_newton_iters = 0usize;
    let mut last_nnz = 0usize;
    let mut solver_diag: Option<String> = None;

    let mut alpha = 0.0f64;
    let mut d_alpha = if is_continuation { 0.25f64 } else { 0.125f64 };
    let mut substep_halvings = 0u32;
    let mut k_bc_u = vec![0.0f64; dof];

    while alpha < 1.0 - 1e-12 {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let next_alpha = (alpha + d_alpha).min(1.0);
        let ext_factor = if is_continuation { 1.0 } else { next_alpha };
        let u_saved = u.clone();
        // Enforce prescribed Dirichlet displacement at current load factor.
        for i in 0..dof {
            if is_dirichlet[i] {
                u[i] = ext_factor * dir_value[i];
            }
        }

        let mut step_converged = false;
        let mut trial_states = committed_states.clone();
        let mut trial_vm = vec![0.0f64; tet_cache.len()];
        let mut trial_sig = vec![[0.0f64; 6]; tet_cache.len()];

        for _nr_iter in 0..max_nr_iters {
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
                    let b_idx = 3 * tc.tet[a] as usize;
                    u_loc[3 * a] = u[b_idx];
                    u_loc[3 * a + 1] = u[b_idx + 1];
                    u_loc[3 * a + 2] = u[b_idx + 2];
                }
                let mut vm_w_sum = 0.0;
                let mut sig_w_sum = [0.0f64; 6];
                let mut w_sum = 0.0;
                for gp_idx in tc.gp_start..(tc.gp_start + tc.gp_len) {
                    let gp = &gp_list[gp_idx];
                    let mut strain = [0.0f64; 6];
                    for r in 0..6 {
                        let mut s = 0.0;
                        for c in 0..12 {
                            s += gp.b[r][c] * u_loc[c];
                        }
                        strain[r] = s;
                    }
                    let eps_th_step = if let Some(prev_th) = prev_eps_th_opt {
                        prev_th[ei] + next_alpha * (tc.eps_th - prev_th[ei])
                    } else {
                        next_alpha * tc.eps_th
                    };
                    let ret = j2_return_for_formulation(
                        formulation,
                        &strain,
                        eps_th_step,
                        committed_states[gp_idx],
                        tc.e,
                        tc.nu,
                        &tc.d_el,
                        tc.plast,
                    );
                    trial_states[gp_idx] = ret.new_state;
                    vm_w_sum += ret.vm_stress * gp.weight;
                    for k in 0..6 {
                        sig_w_sum[k] += ret.stress[k] * gp.weight;
                    }
                    w_sum += gp.weight;
                    accumulate_gp_internal_and_tangent(
                        &gp.b,
                        gp.weight,
                        &ret.stress,
                        &ret.c_ep,
                        tc.tet,
                        &mut f_int,
                        &mut kt_triplets,
                    );
                }
                trial_vm[ei] = if w_sum > 0.0 { vm_w_sum / w_sum } else { 0.0 };
                if w_sum > 0.0 {
                    for k in 0..6 {
                        trial_sig[ei][k] = sig_w_sum[k] / w_sum;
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
                    let fe = ext_factor * f_ext_full[i];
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
            if use_damped_newton {
                let mut ls_alpha = init_ls_alpha;
                let mut accepted = false;
                let mut u_trial = u.clone();
                let mut f_int_tr = vec![0.0f64; dof];
                let mut k_bc_tr = vec![0.0f64; dof];
                while ls_alpha >= min_ls_alpha {
                    for i in 0..dof {
                        if !is_dirichlet[i] {
                            u_trial[i] = u[i] + ls_alpha * du[i];
                        }
                    }
                    eval_plastic_trial_forces(
                        formulation,
                        &tet_cache,
                        &gp_list,
                        &committed_states,
                        prev_eps_th_opt,
                        next_alpha,
                        &u_trial,
                        &mut f_int_tr,
                        None,
                    );
                    if let Some(ref kbc) = k_bc {
                        kbc.matvec(&u_trial, &mut k_bc_tr);
                    } else {
                        k_bc_tr.fill(0.0);
                    }
                    let mut rn2 = 0.0f64;
                    for i in 0..dof {
                        if !is_dirichlet[i] {
                            let r = ext_factor * f_ext_full[i] - (f_int_tr[i] + k_bc_tr[i]);
                            rn2 += r * r;
                        }
                    }
                    let rn_tr = rn2.sqrt();
                    if rn_tr.is_finite()
                        && (rn_tr <= (1.0 - armijo_c * ls_alpha) * res_norm
                            || rn_tr / ref_norm <= nl_tol)
                    {
                        u = u_trial;
                        accepted = true;
                        break;
                    }
                    ls_alpha *= 0.5;
                }
                if !accepted {
                    solver_diag = Some(format!(
                        "弹塑性阻尼牛顿在载荷步 α = {next_alpha:.3} 处 Armijo 回溯阻尼跌破下限 (min_damping={min_ls_alpha:.2e})"
                    ));
                    break;
                }
            } else {
                for i in 0..dof {
                    if !is_dirichlet[i] {
                        u[i] += du[i];
                    }
                }
            }

            if _nr_iter + 1 == max_nr_iters {
                let mut f_int_fin = vec![0.0f64; dof];
                eval_plastic_trial_forces(
                    formulation,
                    &tet_cache,
                    &gp_list,
                    &committed_states,
                    prev_eps_th_opt,
                    next_alpha,
                    &u,
                    &mut f_int_fin,
                    Some((&mut trial_states, &mut trial_vm, &mut trial_sig)),
                );
                if let Some(ref kbc) = k_bc {
                    kbc.matvec(&u, &mut k_bc_u);
                } else {
                    k_bc_u.fill(0.0);
                }
                let mut fin_res_sq = 0.0f64;
                let mut fin_ref_sq = 0.0f64;
                for i in 0..dof {
                    if !is_dirichlet[i] {
                        let fi = f_int_fin[i] + k_bc_u[i];
                        let fe = ext_factor * f_ext_full[i];
                        let r = fe - fi;
                        fin_res_sq += r * r;
                        fin_ref_sq += fe.abs().max(fi.abs()).powi(2);
                    }
                }
                let fin_res = fin_res_sq.sqrt();
                let fin_ref = fin_ref_sq.sqrt().max(1.0);
                let fin_rel = fin_res / fin_ref;
                if fin_res.is_finite() && fin_rel <= nl_tol {
                    convergence.push(ConvergencePoint {
                        iter: total_newton_iters,
                        residual: fin_res,
                        rel_residual: fin_rel,
                    });
                    progress(total_newton_iters, fin_res, fin_rel);
                    step_converged = true;
                }
            }
        }

        if step_converged {
            committed_states = trial_states;
            final_vm_elem = trial_vm;
            final_sig_elem = trial_sig;
            alpha = next_alpha;
            substep_halvings = 0;
            solver_diag = None;
        } else if substep_halvings < 4 {
            // Bisect load step and retry from last committed state.
            u = u_saved;
            d_alpha *= 0.5;
            substep_halvings += 1;
        } else {
            let detail = solver_diag
                .as_deref()
                .map(|d| format!("（原因：{d}）"))
                .unwrap_or_default();
            return Err(format!(
                "J2 弹塑性载荷步 α = {:.3} 在多次步长二分后仍未收敛{detail}（已拒绝提交未平衡塑性历史），请减小载荷或增大强化模量 H",
                next_alpha
            ));
        }
    }

    if let Some(slot) = history {
        *slot = Some(PlasticHistory {
            u: u.clone(),
            gp_states: committed_states.clone(),
            prev_eps_th: tet_cache.iter().map(|tc| tc.eps_th).collect(),
        });
    }

    let mut result = build_elastoplastic_field_result(
        mesh,
        project.physics.kind,
        &u,
        &tet_cache,
        &gp_list,
        &committed_states,
        (&final_vm_elem, &final_sig_elem),
    )?;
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
        solver_diagnostic: solver_diag,
        ..Default::default()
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

    #[test]
    fn j2_plane_stress_return_exact_stress_and_consistent_tangent() {
        let e = 210e9;
        let nu = 0.3;
        let sy = 250e6;
        let h = 15e9;
        let d_el = super::super::solid_2d::plane_stress_elasticity_matrix(e, nu).unwrap();
        let pp = Some(PlasticityParams {
            sigma_y: sy,
            hardening_h: h,
        });
        // General biaxial + shear plastic strain state
        let eps = [0.004, -0.0015, 0.0, 0.003, 0.0, 0.0];
        let out = j2_plane_stress_return(&eps, 0.0, TetPlasticState::default(), e, nu, &d_el, pp);
        assert!(out.new_state.eq_p > 0.0);
        assert_eq!(out.stress[2], 0.0, "Plane stress must enforce sigma_zz == 0");
        let yield_expected = sy + h * out.new_state.eq_p;
        assert!(
            (out.vm_stress - yield_expected).abs() < 1e-6 * yield_expected,
            "Yield condition violated: vm={} vs expected={}",
            out.vm_stress,
            yield_expected
        );

        // Verify exact consistent tangent C_ep against central finite differences
        let delta = 1e-8;
        let active = [0usize, 1, 3];
        for &j in &active {
            let mut ep = eps;
            let mut em = eps;
            ep[j] += delta;
            em[j] -= delta;
            let sp = j2_plane_stress_return(&ep, 0.0, TetPlasticState::default(), e, nu, &d_el, pp).stress;
            let sm = j2_plane_stress_return(&em, 0.0, TetPlasticState::default(), e, nu, &d_el, pp).stress;
            for &i in &active {
                let fd = (sp[i] - sm[i]) / (2.0 * delta);
                let rel = (fd - out.c_ep[i][j]).abs() / e;
                assert!(
                    rel < 1e-6,
                    "Plane-stress C_ep[{i}][{j}] mismatch: analytic={} vs fd={} (rel={rel:.2e})",
                    out.c_ep[i][j],
                    fd
                );
            }
        }
    }
}
