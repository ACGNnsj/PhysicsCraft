//! 3D SIMP (Solid Isotropic Material with Penalization) Density-based
//! Topology Optimization for linear elastic solid mechanics.
//!
//! Minimizes structural compliance `c(ρ) = uᵀ K(ρ) u` subject to a volume
//! fraction constraint `∑ ρ_e V_e / ∑ V_e <= V_f`, using a mesh-independent
//! cone sensitivity filter and Optimality Criteria (OC) updates.

use super::{
    assemble_solid_bcs, direct, eval_solid_body_loads, eval_spatial, eval_tet_elasticity,
    parse_solid_materials, solve_cg, tet_b_matrix, tet_shape_grads, CaseSolution,
    ConvergencePoint, Csr, FieldResult, SolveStats, CANCELLED_MSG,
};
use crate::expr;
use crate::geometry::ResolvedFeature;
use crate::mesh::MeshData;
use crate::model::{PhysicsKind, Project};
use glam::DVec3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

const RHO_MIN: f64 = 1e-3;
const E_MIN_RATIO: f64 = 1e-6;
const OC_MOVE: f64 = 0.2;
const OC_DAMP: f64 = 0.5;
const DIRECT_DOF_LIMIT: usize = 2500;

/// Run 3D SIMP topology optimization on a solid mechanics project.
#[allow(clippy::too_many_arguments)]
pub fn solve_topology_optimization(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    mut on_iter: impl FnMut(usize, usize, f64, f64, f64),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    if project.physics.kind != PhysicsKind::SolidMechanics {
        return Err("拓扑优化目前仅支持「固体力学」物理场".to_owned());
    }
    if super::p2::uses_p2(project) {
        return Err("拓扑优化目前仅支持一阶 P1 四面体网格（请将单元阶次切换为「一阶 P1」）".to_owned());
    }
    let start = Instant::now();
    let n = mesh.nodes.len();
    let dof = 3 * n;
    if n == 0 || mesh.tets.is_empty() {
        return Err("网格为空，无法执行拓扑优化".to_owned());
    }

    let vol_frac = expr::eval(&project.study.topo_vol_frac, params)
        .map_err(|e| format!("目标体积分数 '{}': {e}", project.study.topo_vol_frac))?;
    if !(vol_frac > 0.05 && vol_frac < 0.99) {
        return Err(format!("目标体积分数必须在 (0.05, 0.99) 范围内（当前 {vol_frac}）"));
    }
    let penalty = expr::eval(&project.study.topo_penalty, params)
        .map_err(|e| format!("SIMP 惩罚系数 p '{}': {e}", project.study.topo_penalty))?;
    if !(penalty >= 1.0 && penalty <= 6.0) {
        return Err(format!("SIMP 惩罚系数 p 必须在 [1.0, 6.0] 范围内（当前 {penalty}）"));
    }
    let max_opt_iter = project.study.topo_max_iter.clamp(3, 100) as usize;
    let tol = expr::eval(&project.study.tolerance, params)
        .map_err(|e| format!("收敛容差 '{}': {e}", project.study.tolerance))?;
    if !(tol > 0.0 && tol <= 0.1) {
        return Err("收敛容差必须在 (0, 0.1] 范围内，例如 1e-8".to_owned());
    }
    let max_cg_iter = project.study.max_iterations.clamp(10, 50_000);

    let mat_exprs = parse_solid_materials(project)?;
    let dom_loads = eval_solid_body_loads(project, features)?;

    struct TetData {
        tet: [u32; 4],
        vol: f64,
        centroid: DVec3,
        ke0: [[f64; 12]; 12],
        b: [[f64; 12]; 6],
        d_el: [[f64; 6]; 6],
    }

    let mut tets_data = Vec::with_capacity(mesh.tets.len());
    let mut dom_e = vec![0.0f64; features.len()];
    let mut f_total = vec![0.0f64; dof];
    let mut total_vol = 0.0f64;
    let mut edge_sum = 0.0f64;
    let mut edge_cnt = 0usize;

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
        let (e_val, d_el) = eval_tet_elasticity(mesh, features, &mat_exprs, params, ti, centroid)?;
        if dom < dom_e.len() {
            dom_e[dom] = e_val;
        }
        if let Some(load_exprs) = dom_loads.get(dom) {
            let fx = eval_spatial(&load_exprs[0], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 X 分量求值失败: {e}", dom + 1))?;
            let fy = eval_spatial(&load_exprs[1], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 Y 分量求值失败: {e}", dom + 1))?;
            let fz = eval_spatial(&load_exprs[2], params, centroid)
                .map_err(|e| format!("域 #{} 体积力 Z 分量求值失败: {e}", dom + 1))?;
            let w = vol * 0.25;
            for &ni in &tet {
                let base = 3 * ni as usize;
                f_total[base] += fx * w;
                f_total[base + 1] += fy * w;
                f_total[base + 2] += fz * w;
            }
        }

        let b = tet_b_matrix(&grads);
        // ke0 = V * B^T D B (full-density element stiffness)
        let mut db = [[0.0f64; 12]; 6];
        for i in 0..6 {
            for j in 0..12 {
                let mut acc = 0.0;
                for k in 0..6 {
                    acc += d_el[i][k] * b[k][j];
                }
                db[i][j] = acc;
            }
        }
        let mut ke0 = [[0.0f64; 12]; 12];
        for i in 0..12 {
            for j in i..12 {
                let mut acc = 0.0;
                for k in 0..6 {
                    acc += b[k][i] * db[k][j];
                }
                let val = vol * acc;
                ke0[i][j] = val;
                ke0[j][i] = val;
            }
        }
        // Estimate average edge length for automatic filter radius.
        edge_sum += (pts[1] - pts[0]).length() + (pts[2] - pts[0]).length() + (pts[3] - pts[0]).length();
        edge_cnt += 3;
        total_vol += vol;
        tets_data.push(TetData {
            tet,
            vol,
            centroid,
            ke0,
            b,
            d_el,
        });
    }

    if tets_data.is_empty() || total_vol <= 0.0 {
        return Err("有效四面体单元数为 0，无法执行拓扑优化".to_owned());
    }

    let avg_edge = (edge_sum / edge_cnt.max(1) as f64).max(1e-6);
    let r_min = if project.study.topo_filter_radius.trim().is_empty() {
        1.8 * avg_edge
    } else {
        let r = expr::eval(&project.study.topo_filter_radius, params)
            .map_err(|e| format!("灵敏度滤波半径 '{}': {e}", project.study.topo_filter_radius))?;
        if !(r.is_finite() && r > 0.0) {
            return Err(format!("灵敏度滤波半径必须为正数（当前 {r}）"));
        }
        r
    };

    // Assemble solid boundary conditions (Dirichlet + tractions + penalty rollers/contacts).
    let mut bc_triplets = Vec::new();
    let mut is_dirichlet = vec![false; dof];
    let mut dir_value = vec![0.0f64; dof];
    let oblique_rollers = assemble_solid_bcs(
        project,
        mesh,
        params,
        &dom_e,
        &mut bc_triplets,
        &mut f_total,
        &mut is_dirichlet,
        &mut dir_value,
    )?;
    let _ = oblique_rollers;

    if is_dirichlet
        .iter()
        .zip(dir_value.iter())
        .any(|(&is_d, &val)| is_d && val.abs() > 1e-15)
    {
        return Err(
            "拓扑优化（柔度最小化）当前仅支持零位移边界约束（固定约束/滚支），不支持非零指定位移。"
                .to_owned(),
        );
    }

    let mut coupled_edges = Vec::new();
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        let explicit_bcs = super::collect_explicit_bc_boundaries(project, PhysicsKind::SolidMechanics);
        super::assemble_identity_pairs(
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

    // Precompute spatial hash for O(N_tet) cone sensitivity filter neighbors.
    let cell_size = r_min.max(1e-6);
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (ei, td) in tets_data.iter().enumerate() {
        let key = (
            (td.centroid.x / cell_size).floor() as i32,
            (td.centroid.y / cell_size).floor() as i32,
            (td.centroid.z / cell_size).floor() as i32,
        );
        grid.entry(key).or_default().push(ei);
    }
    const MAX_FILTER_PAIRS: usize = 4_000_000;
    let mut total_filter_pairs = 0usize;
    let mut filter_nbrs: Vec<Vec<(usize, f64)>> = Vec::with_capacity(tets_data.len());
    let mut filter_wsum: Vec<f64> = Vec::with_capacity(tets_data.len());
    for (ei, td) in tets_data.iter().enumerate() {
        let cx = (td.centroid.x / cell_size).floor() as i32;
        let cy = (td.centroid.y / cell_size).floor() as i32;
        let cz = (td.centroid.z / cell_size).floor() as i32;
        let mut nbrs = Vec::new();
        let mut wsum = 0.0f64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &fj in bucket {
                            let dist = (td.centroid - tets_data[fj].centroid).length();
                            if dist < r_min {
                                total_filter_pairs += 1;
                                if total_filter_pairs > MAX_FILTER_PAIRS {
                                    return Err(format!(
                                        "灵敏度滤波半径 r_min ({r_min:.4e} m) 过大，邻域对数量超过内存上限 ({MAX_FILTER_PAIRS})，请减小滤波半径或放粗网格。"
                                    ));
                                }
                                let w = (r_min - dist) * tets_data[fj].vol;
                                nbrs.push((fj, w));
                                wsum += w;
                            }
                        }
                    }
                }
            }
        }
        if nbrs.is_empty() {
            nbrs.push((ei, td.vol));
            wsum = td.vol;
        }
        filter_nbrs.push(nbrs);
        filter_wsum.push(wsum.max(1e-30));
    }

    let n_elem = tets_data.len();
    let mut rho = vec![vol_frac; n_elem];
    let mut u = vec![0.0f64; dof];
    let mut conv_history = Vec::with_capacity(max_opt_iter);
    let mut converged = false;

    for iter in 1..=max_opt_iter {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }

        // 1. Assemble K(ρ)
        let mut triplets = Vec::with_capacity(n_elem * 144 + bc_triplets.len() + dof);
        for d in 0..dof {
            triplets.push((d as u32, d as u32, 0.0));
        }
        triplets.extend_from_slice(&bc_triplets);
        for (ei, td) in tets_data.iter().enumerate() {
            let scale = E_MIN_RATIO + (1.0 - E_MIN_RATIO) * rho[ei].powf(penalty);
            let dofs = [
                3 * td.tet[0] as usize,
                3 * td.tet[0] as usize + 1,
                3 * td.tet[0] as usize + 2,
                3 * td.tet[1] as usize,
                3 * td.tet[1] as usize + 1,
                3 * td.tet[1] as usize + 2,
                3 * td.tet[2] as usize,
                3 * td.tet[2] as usize + 1,
                3 * td.tet[2] as usize + 2,
                3 * td.tet[3] as usize,
                3 * td.tet[3] as usize + 1,
                3 * td.tet[3] as usize + 2,
            ];
            for r in 0..12 {
                let gr = dofs[r] as u32;
                for c in 0..12 {
                    let v = scale * td.ke0[r][c];
                    if v != 0.0 {
                        triplets.push((gr, dofs[c] as u32, v));
                    }
                }
            }
        }
        let mut k_mat = Csr::from_triplets(dof, triplets)?;
        let mut rhs = f_total.clone();
        k_mat.apply_dirichlet(&is_dirichlet, &dir_value, &mut rhs);

        // 2. Solve K(ρ) u = f (prefer direct LDLᵀ for small/medium meshes, fallback to CG)
        let use_direct = matches!(
            project.study.linear_solver,
            crate::model::LinearSolverKind::DirectLdlt
        ) || (matches!(
            project.study.linear_solver,
            crate::model::LinearSolverKind::Auto
        ) && dof <= DIRECT_DOF_LIMIT);

        u = if use_direct {
            match direct::solve_direct_ldlt(&k_mat, &rhs, &is_dirichlet, &dir_value) {
                Ok(sol) => sol,
                Err(_) => {
                    let (sol, _, ok) = solve_cg(
                        &k_mat,
                        &rhs,
                        &is_dirichlet,
                        &dir_value,
                        tol,
                        max_cg_iter,
                        cancel,
                        &mut |_, _, _| {},
                    )?;
                    if !ok {
                        return Err(format!("拓扑优化第 {iter} 步线性求解未收敛"));
                    }
                    sol
                }
            }
        } else {
            let (sol, _, ok) = solve_cg(
                &k_mat,
                &rhs,
                &is_dirichlet,
                &dir_value,
                tol,
                max_cg_iter,
                cancel,
                &mut |_, _, _| {},
            )?;
            if !ok {
                return Err(format!("拓扑优化第 {iter} 步线性求解未收敛"));
            }
            sol
        };

        // 3. Compliance & element sensitivities dc/dρ_e
        let mut compliance = 0.0f64;
        let mut dc = vec![0.0f64; n_elem];
        for (ei, td) in tets_data.iter().enumerate() {
            let mut ue = [0.0f64; 12];
            for k in 0..4 {
                let b = 3 * td.tet[k] as usize;
                ue[3 * k] = u[b];
                ue[3 * k + 1] = u[b + 1];
                ue[3 * k + 2] = u[b + 2];
            }
            let mut ce0 = 0.0f64;
            for r in 0..12 {
                let mut acc = 0.0;
                for c in 0..12 {
                    acc += td.ke0[r][c] * ue[c];
                }
                ce0 += ue[r] * acc;
            }
            let scale = E_MIN_RATIO + (1.0 - E_MIN_RATIO) * rho[ei].powf(penalty);
            compliance += scale * ce0;
            dc[ei] = -penalty * (1.0 - E_MIN_RATIO) * rho[ei].powf(penalty - 1.0) * ce0;
        }

        // 4. Mesh-independent sensitivity filter:
        //    dc_hat_e = (1 / (ρ_e * ∑ H_ef)) * ∑ H_ef * ρ_f * dc_f
        let mut dc_filt = vec![0.0f64; n_elem];
        for ei in 0..n_elem {
            let mut num = 0.0;
            for &(fj, w) in &filter_nbrs[ei] {
                num += w * rho[fj] * dc[fj];
            }
            dc_filt[ei] = num / (rho[ei].max(1e-6) * filter_wsum[ei]);
        }

        // 5. Optimality Criteria (OC) update with sensitivity-scaled bisection on λ
        let target_vol = vol_frac * total_vol;
        let max_sens = dc_filt
            .iter()
            .enumerate()
            .map(|(ei, &d)| (-d / tets_data[ei].vol.max(1e-30)).max(0.0))
            .fold(0.0f64, f64::max);
        let mut l1 = 0.0f64;
        let mut l2 = (max_sens * 1e4).max(1e-30);
        let eval_oc_vol = |lam: f64, out_rho: &mut [f64]| -> f64 {
            let mut v_sum = 0.0;
            for ei in 0..n_elem {
                let denom = (lam * tets_data[ei].vol).max(1e-300);
                let be = ((-dc_filt[ei]) / denom).max(0.0);
                let cand = (rho[ei] * be.powf(OC_DAMP))
                    .clamp((rho[ei] - OC_MOVE).max(RHO_MIN), (rho[ei] + OC_MOVE).min(1.0));
                out_rho[ei] = cand;
                v_sum += cand * tets_data[ei].vol;
            }
            v_sum
        };
        let mut rho_new = vec![0.0f64; n_elem];
        if max_sens > 0.0 {
            for _ in 0..30 {
                if eval_oc_vol(l2, &mut rho_new) <= target_vol {
                    break;
                }
                l2 *= 10.0;
            }
            for _ in 0..80 {
                let lmid = 0.5 * (l1 + l2);
                let v_cur = eval_oc_vol(lmid, &mut rho_new);
                if v_cur > target_vol {
                    l1 = lmid;
                } else {
                    l2 = lmid;
                }
                if (l2 - l1) / (l1 + l2).max(1e-300) < 1e-6 {
                    break;
                }
            }
        } else {
            rho_new.copy_from_slice(&rho);
        }

        let mut max_change = 0.0f64;
        let mut cur_vol = 0.0f64;
        for ei in 0..n_elem {
            max_change = max_change.max((rho_new[ei] - rho[ei]).abs());
            cur_vol += rho_new[ei] * tets_data[ei].vol;
        }
        rho = rho_new;
        let cur_vf = cur_vol / total_vol;

        conv_history.push(ConvergencePoint {
            iter,
            residual: compliance,
            rel_residual: max_change,
        });
        on_iter(iter, max_opt_iter, compliance, cur_vf, max_change);

        if iter >= 5 && max_change < 0.01 {
            converged = true;
            break;
        }
    }

    // Re-solve displacement at the final updated density ρ so displacement, stress,
    // compliance, and topology density all correspond to the exact same state.
    let (last_nnz, final_compliance) = {
        let mut triplets = Vec::with_capacity(n_elem * 144 + bc_triplets.len() + dof);
        for d in 0..dof {
            triplets.push((d as u32, d as u32, 0.0));
        }
        triplets.extend_from_slice(&bc_triplets);
        for (ei, td) in tets_data.iter().enumerate() {
            let scale = E_MIN_RATIO + (1.0 - E_MIN_RATIO) * rho[ei].powf(penalty);
            let dofs = [
                3 * td.tet[0] as usize,
                3 * td.tet[0] as usize + 1,
                3 * td.tet[0] as usize + 2,
                3 * td.tet[1] as usize,
                3 * td.tet[1] as usize + 1,
                3 * td.tet[1] as usize + 2,
                3 * td.tet[2] as usize,
                3 * td.tet[2] as usize + 1,
                3 * td.tet[2] as usize + 2,
                3 * td.tet[3] as usize,
                3 * td.tet[3] as usize + 1,
                3 * td.tet[3] as usize + 2,
            ];
            for r in 0..12 {
                for c in 0..12 {
                    let v = scale * td.ke0[r][c];
                    if v != 0.0 {
                        triplets.push((dofs[r] as u32, dofs[c] as u32, v));
                    }
                }
            }
        }
        let mut a_mat = Csr::from_triplets(dof, triplets)?;
        let mut rhs_iter = f_total.clone();
        a_mat.apply_dirichlet(&is_dirichlet, &dir_value, &mut rhs_iter);
        let use_direct = match project.study.linear_solver {
            crate::model::LinearSolverKind::DirectLdlt => true,
            crate::model::LinearSolverKind::Auto => dof <= 2500,
            crate::model::LinearSolverKind::IterativeCg => false,
        };
        let solved = if use_direct {
            match super::direct::solve_direct_ldlt(&a_mat, &rhs_iter, &is_dirichlet, &dir_value) {
                Ok(sol) => sol,
                Err(_) => {
                    let (sol, _, _) = super::solve_cg_block3(
                        &a_mat,
                        &rhs_iter,
                        &is_dirichlet,
                        &dir_value,
                        tol,
                        max_cg_iter,
                        cancel,
                        &mut |_, _, _| {},
                    )?;
                    sol
                }
            }
        } else {
            let (sol, _, _) = super::solve_cg_block3(
                &a_mat,
                &rhs_iter,
                &is_dirichlet,
                &dir_value,
                tol,
                max_cg_iter,
                cancel,
                &mut |_, _, _| {},
            )?;
            sol
        };
        u = solved;
        let mut c_final = 0.0f64;
        for (ei, td) in tets_data.iter().enumerate() {
            let mut ue = [0.0f64; 12];
            for k in 0..4 {
                let b = 3 * td.tet[k] as usize;
                ue[3 * k] = u[b];
                ue[3 * k + 1] = u[b + 1];
                ue[3 * k + 2] = u[b + 2];
            }
            let mut ce0 = 0.0f64;
            for r in 0..12 {
                let mut acc = 0.0;
                for c in 0..12 {
                    acc += td.ke0[r][c] * ue[c];
                }
                ce0 += ue[r] * acc;
            }
            let scale = E_MIN_RATIO + (1.0 - E_MIN_RATIO) * rho[ei].powf(penalty);
            c_final += scale * ce0;
        }
        (a_mat.values.len(), c_final)
    };

    // Project element density & von Mises stress to nodes via volume-weighted averaging.
    let mut nodal_rho_num = vec![0.0f64; n];
    let mut nodal_vm_num = vec![0.0f64; n];
    let mut nodal_vol = vec![0.0f64; n];
    for (ei, td) in tets_data.iter().enumerate() {
        let scale = E_MIN_RATIO + (1.0 - E_MIN_RATIO) * rho[ei].powf(penalty);
        let mut ue = [0.0f64; 12];
        for k in 0..4 {
            let b = 3 * td.tet[k] as usize;
            ue[3 * k] = u[b];
            ue[3 * k + 1] = u[b + 1];
            ue[3 * k + 2] = u[b + 2];
        }
        let mut eps = [0.0f64; 6];
        for i in 0..6 {
            let mut acc = 0.0;
            for j in 0..12 {
                acc += td.b[i][j] * ue[j];
            }
            eps[i] = acc;
        }
        let mut sig = [0.0f64; 6];
        for i in 0..6 {
            let mut acc = 0.0;
            for j in 0..6 {
                acc += td.d_el[i][j] * eps[j];
            }
            sig[i] = scale * acc;
        }
        let sxx = sig[0];
        let syy = sig[1];
        let szz = sig[2];
        let sxy = sig[3];
        let syz = sig[4];
        let sxz = sig[5];
        let vm = (0.5
            * ((sxx - syy).powi(2)
                + (syy - szz).powi(2)
                + (szz - sxx).powi(2)
                + 6.0 * (sxy * sxy + syz * syz + sxz * sxz)))
            .max(0.0)
            .sqrt();

        for &ni in &td.tet {
            let idx = ni as usize;
            nodal_rho_num[idx] += rho[ei] * td.vol;
            nodal_vm_num[idx] += vm * td.vol;
            nodal_vol[idx] += td.vol;
        }
    }

    let mut nodal_rho = vec![vol_frac; n];
    let mut nodal_vm = vec![0.0f64; n];
    let mut disp = Vec::with_capacity(n);
    let mut disp_mag = Vec::with_capacity(n);
    for i in 0..n {
        if nodal_vol[i] > 0.0 {
            nodal_rho[i] = (nodal_rho_num[i] / nodal_vol[i]).clamp(0.0, 1.0);
            nodal_vm[i] = nodal_vm_num[i] / nodal_vol[i];
        }
        let ux = u[3 * i];
        let uy = u[3 * i + 1];
        let uz = u[3 * i + 2];
        disp.push([ux, uy, uz]);
        disp_mag.push((ux * ux + uy * uy + uz * uz).sqrt());
    }

    let mut result = FieldResult::from_values(disp_mag, PhysicsKind::SolidMechanics)?;
    result.displacement = Some(Arc::new(disp));
    result.von_mises = Some(Arc::new(nodal_vm));
    result.topology_density = Some(Arc::new(nodal_rho));

    let dirichlet_nodes = is_dirichlet.iter().filter(|b| **b).count();
    let stats = SolveStats {
        iterations: conv_history.len(),
        final_rel_residual: conv_history.last().map(|c| c.rel_residual).unwrap_or(0.0),
        initial_residual: conv_history.first().map(|c| c.residual).unwrap_or(final_compliance),
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof,
        nnz: last_nnz,
        dirichlet_nodes,
        converged,
        max_iterations: max_opt_iter as u32,
        external: false,
    };

    let final_vf = tets_data
        .iter()
        .enumerate()
        .map(|(ei, td)| rho[ei] * td.vol)
        .sum::<f64>()
        / total_vol;

    let case = Arc::new(CaseSolution {
        physics: project.physics.kind,
        param_value: Some(final_compliance),
        case_label: format!("拓扑优化 (Vf={:.0}%, c={:.3e} J)", final_vf * 100.0, final_compliance),
        mesh: Arc::clone(mesh),
        features: Arc::new(features.to_vec()),
        result,
        stats,
        convergence: conv_history,
    });
    Ok(vec![case])
}
