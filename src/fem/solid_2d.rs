//! 2D Plane Stress, 2D Plane Strain, and 2D Axisymmetric (r-z) solid mechanics
//! constitutive matrices, axisymmetric Gauss-quadrature element assembly, and
//! analytical verification benchmarks.

use super::solid::{assign_solid_dirichlet, lame_elasticity_matrix, tet_stress_voigt};
use crate::mesh::MeshData;
use crate::model::SolidFormulation;
use glam::DVec3;
use std::f64::consts::TAU;

/// 6x6 Voigt elasticity matrix for 2D Plane Stress in the XY plane (`σ_zz = 0`).
///
/// Out-of-plane shear moduli `D[4][4] = D[5][5] = μ` are retained to keep
/// `∂u_x/∂z = ∂u_y/∂z = 0` across thin 3D slab meshes without distorting
/// any Z-independent 2D plane-stress field.
pub(crate) fn plane_stress_elasticity_matrix(e: f64, nu: f64) -> Result<[[f64; 6]; 6], String> {
    if !(e > 0.0 && e.is_finite()) {
        return Err(format!("杨氏模量 E 必须为正有限数（当前 {e:.3e} Pa）"));
    }
    if !(nu > -0.99 && nu < 0.4999 && nu.is_finite()) {
        return Err(format!("泊松比 ν 必须在 (-0.99, 0.4999) 范围内（当前 {nu:.4}）"));
    }
    let c = e / (1.0 - nu * nu);
    let mu = e / (2.0 * (1.0 + nu));
    let mut d = [[0.0f64; 6]; 6];
    d[0][0] = c;
    d[1][1] = c;
    d[0][1] = c * nu;
    d[1][0] = c * nu;
    d[3][3] = mu;
    // Out-of-plane shear stabilization (zero energy for Z-independent 2D fields).
    d[4][4] = mu;
    d[5][5] = mu;
    Ok(d)
}

pub(crate) fn elasticity_matrix_for_formulation(
    formulation: SolidFormulation,
    e: f64,
    nu: f64,
) -> Result<[[f64; 6]; 6], String> {
    match formulation {
        SolidFormulation::PlaneStress => plane_stress_elasticity_matrix(e, nu),
        SolidFormulation::Full3D
        | SolidFormulation::PlaneStrain
        | SolidFormulation::Axisymmetric2D => lame_elasticity_matrix(e, nu),
    }
}

/// Apply automatic out-of-plane zero-displacement constraints for 2D formulations,
/// checking for conflicts with user-prescribed nonzero displacements.
/// - `PlaneStress` / `PlaneStrain` (XY plane): `u_z = 0` on all nodes.
/// - `Axisymmetric2D` (XZ / r-z plane): `u_y = 0` on all nodes, plus radial symmetry
///   `u_r = 0` on nodes lying on the symmetry axis `|r| <= 1e-7`.
pub(crate) fn apply_2d_out_of_plane_constraints(
    formulation: SolidFormulation,
    mesh: &MeshData,
    triplets: &mut Vec<(u32, u32, f64)>,
    is_dirichlet: &mut [bool],
    dir_value: &mut [f64],
) -> Result<(), String> {
    apply_2d_out_of_plane_constraints_nodes(
        formulation,
        &mesh.nodes,
        triplets,
        is_dirichlet,
        dir_value,
    )
}

pub(crate) fn apply_2d_out_of_plane_constraints_nodes(
    formulation: SolidFormulation,
    nodes: &[[f64; 3]],
    triplets: &mut Vec<(u32, u32, f64)>,
    is_dirichlet: &mut [bool],
    dir_value: &mut [f64],
) -> Result<(), String> {
    let (fixed_comp, label) = match formulation {
        SolidFormulation::Full3D => return Ok(()),
        SolidFormulation::PlaneStress | SolidFormulation::PlaneStrain => (2usize, "2D 平面假定自动面外约束 (u_z = 0)"),
        SolidFormulation::Axisymmetric2D => (1usize, "2D 轴对称假定自动面外约束 (u_y = 0)"),
    };
    for (i, pos) in nodes.iter().enumerate() {
        let dof = 3 * i + fixed_comp;
        assign_solid_dirichlet(is_dirichlet, dir_value, i as u32, fixed_comp, 0.0, label)?;
        // Always ensure a diagonal slot exists in the CSR matrix even if a boundary
        // condition (e.g. FixedSupport) already marked this DOF Dirichlet without
        // emitting a stiffness entry.
        triplets.push((dof as u32, dof as u32, 1.0));
        if formulation == SolidFormulation::Axisymmetric2D && pos[0].abs() <= 1e-7 {
            let r_dof = 3 * i;
            assign_solid_dirichlet(
                is_dirichlet,
                dir_value,
                i as u32,
                0,
                0.0,
                "2D 轴对称对称轴径向约束 (r = 0, u_r = 0)",
            )?;
            triplets.push((r_dof as u32, r_dof as u32, 1.0));
        }
    }
    Ok(())
}

/// 4-point symmetric Gauss quadrature rule on a reference tetrahedron (exact for degree 2).
const TET_GAUSS4_A: f64 = 0.5854101966249685; // (5 + 3*sqrt(5)) / 20
const TET_GAUSS4_B: f64 = 0.1381966011250105; // (5 - sqrt(5)) / 20
pub(crate) const TET_GAUSS4_N: [[f64; 4]; 4] = [
    [TET_GAUSS4_A, TET_GAUSS4_B, TET_GAUSS4_B, TET_GAUSS4_B],
    [TET_GAUSS4_B, TET_GAUSS4_A, TET_GAUSS4_B, TET_GAUSS4_B],
    [TET_GAUSS4_B, TET_GAUSS4_B, TET_GAUSS4_A, TET_GAUSS4_B],
    [TET_GAUSS4_B, TET_GAUSS4_B, TET_GAUSS4_B, TET_GAUSS4_A],
];

/// Assemble 12x12 element stiffness matrix and 12-entry load vector (body + thermal)
/// for a tetrahedron in `Axisymmetric2D` mode (`r = x >= 0`, `z = z`, `u_y = 0`).
///
/// Voigt ordering `(r, θ, z, r-y stab, z-y stab, rz)` matches the 3D Lamé matrix:
/// - `ε_rr = ∂u_r/∂r`
/// - `ε_θθ = u_r / r`
/// - `ε_zz = ∂u_z/∂z`
/// - `γ_rz = ∂u_r/∂z + ∂u_z/∂r`
/// - `γ_ry = ∂u_r/∂y`, `γ_zy = ∂u_z/∂y` (zero-energy stabilization for y-independent fields).
///
/// Integrand is weighted by `2πr dV` (canceling slab thickness `t_y` consistently with
/// axisymmetric boundary tractions).
pub(crate) fn tet_axisymmetric_ke_and_loads(
    pts: [DVec3; 4],
    grads: &[DVec3; 4],
    d_mat: &[[f64; 6]; 6],
    vol: f64,
    body_load: [f64; 3],
    eps_th: f64,
) -> Result<([[f64; 12]; 12], [f64; 12]), String> {
    for p in &pts {
        if p.x < -1e-7 {
            return Err(format!(
                "2D 轴对称网格节点径向坐标 r = X 必须 >= 0（检测到 X = {:.4e} m）",
                p.x
            ));
        }
    }

    let mut ke = [[0.0f64; 12]; 12];
    let mut fe = [0.0f64; 12];
    let sigma_th_iso = (d_mat[0][0] + d_mat[0][1] + d_mat[0][2]) * eps_th;
    let w_tet = vol * 0.25;

    for n_vals in &TET_GAUSS4_N {
        let r_q = (n_vals[0] * pts[0].x
            + n_vals[1] * pts[1].x
            + n_vals[2] * pts[2].x
            + n_vals[3] * pts[3].x)
            .max(1e-12);
        let weight = TAU * r_q * w_tet;

        let b = axisymmetric_b_matrix(grads, n_vals, r_q);
        accumulate_bt_d_b(&b, d_mat, weight, &mut ke);

        // Body load (f_r, 0, f_z) weighted by 2πr
        for a in 0..4 {
            let base = 3 * a;
            fe[base] += weight * n_vals[a] * body_load[0];
            fe[base + 2] += weight * n_vals[a] * body_load[2];
        }

        // Isotropic thermal load: ∫ B^T D ε_th (2πr dV)
        if sigma_th_iso != 0.0 {
            for j in 0..12 {
                let trace_b = b[0][j] + b[1][j] + b[2][j];
                if trace_b != 0.0 {
                    fe[j] += weight * sigma_th_iso * trace_b;
                }
            }
        }
    }

    Ok((ke, fe))
}

pub(crate) fn axisymmetric_b_matrix(grads: &[DVec3; 4], n_vals: &[f64; 4], r_q: f64) -> [[f64; 12]; 6] {
    let mut b = [[0.0f64; 12]; 6];
    for a in 0..4 {
        let g = grads[a];
        let c = 3 * a;
        b[0][c] = g.x; // ε_rr
        b[1][c] = n_vals[a] / r_q; // ε_θθ = u_r / r
        b[2][c + 2] = g.z; // ε_zz
        b[3][c] = g.y; // y-stabilization on u_r
        b[4][c + 2] = g.y; // y-stabilization on u_z
        b[5][c] = g.z; // γ_rz
        b[5][c + 2] = g.x; // γ_rz
    }
    b
}

fn accumulate_bt_d_b(
    b: &[[f64; 12]; 6],
    d_mat: &[[f64; 6]; 6],
    weight: f64,
    ke: &mut [[f64; 12]; 12],
) {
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
    for i in 0..12 {
        for j in i..12 {
            let mut s = 0.0;
            for k in 0..6 {
                s += b[k][i] * db[k][j];
            }
            let val = s * weight;
            ke[i][j] += val;
            if i != j {
                ke[j][i] += val;
            }
        }
    }
}

/// Assemble 2D axisymmetric geometric (initial stress) stiffness contributions for a single P1 tet.
/// Stress `s` uses axisymmetric Voigt order `[σ_rr, σ_θθ, σ_zz, 0, 0, τ_rz]`.
pub(crate) fn append_axisymmetric_geometric_stiffness(
    pts: [DVec3; 4],
    grads: &[DVec3; 4],
    vol: f64,
    tet: [u32; 4],
    s: [f64; 6],
    triplets: &mut Vec<(u32, u32, f64)>,
    max_abs: &mut f64,
) {
    let r_c = ((pts[0].x + pts[1].x + pts[2].x + pts[3].x) * 0.25).max(1e-12);
    let axi_vol = TAU * r_c * vol;
    let (srr, stt, szz, srz) = (s[0], s[1], s[2], s[5]);
    let w_tet = vol * 0.25;

    for a in 0..4 {
        let ga = grads[a];
        let sr = srr * ga.x + srz * ga.z;
        let sz = srz * ga.x + szz * ga.z;
        for b in 0..4 {
            let gb = grads[b];
            let g_rz = axi_vol * (gb.x * sr + gb.z * sz);
            let mut g_hoop = 0.0;
            if stt != 0.0 {
                for n_vals in &TET_GAUSS4_N {
                    let r_q = (n_vals[0] * pts[0].x
                        + n_vals[1] * pts[1].x
                        + n_vals[2] * pts[2].x
                        + n_vals[3] * pts[3].x)
                        .max(1e-12);
                    g_hoop += (TAU * w_tet / r_q) * stt * n_vals[a] * n_vals[b];
                }
            }
            let ra = 3 * tet[a];
            let cb = 3 * tet[b];
            let g_r = g_rz + g_hoop;
            if g_r.abs() > 1e-30 {
                *max_abs = (*max_abs).max(g_r.abs());
                triplets.push((ra, cb, g_r));
            }
            if g_rz.abs() > 1e-30 {
                *max_abs = (*max_abs).max(g_rz.abs());
                triplets.push((ra + 2, cb + 2, g_rz));
            }
        }
    }
}

/// Mapping from 3D mesh nodes to 2D extrusion-invariant column nodes (`col_of_node[i]`).
/// Ties nodes sharing the same in-plane coordinates (and domain membership) across virtual
/// extrusion layers so 2D eigenproblems contain strictly 2D (thickness-invariant) modes.
#[derive(Debug)]
pub(crate) struct ExtrusionReduction {
    pub col_of_node: Vec<usize>,
    pub n_cols: usize,
}

impl ExtrusionReduction {
    pub(crate) fn build(formulation: SolidFormulation, mesh: &MeshData) -> Result<Option<Self>, String> {
        Self::build_from_nodes_and_elements(formulation, &mesh.nodes, &mesh.tets, &mesh.tet_domain)
    }

    pub(crate) fn build_from_nodes_and_elements<const K: usize>(
        formulation: SolidFormulation,
        nodes: &[[f64; 3]],
        elements: &[[u32; K]],
        elem_domain: &[u32],
    ) -> Result<Option<Self>, String> {
        if !formulation.is_2d() || nodes.is_empty() {
            return Ok(None);
        }
        let mut min_p = [f64::INFINITY; 3];
        let mut max_p = [f64::NEG_INFINITY; 3];
        for p in nodes {
            for k in 0..3 {
                let v = p[k];
                min_p[k] = min_p[k].min(v);
                max_p[k] = max_p[k].max(v);
            }
        }
        let diag = ((max_p[0] - min_p[0]).powi(2)
            + (max_p[1] - min_p[1]).powi(2)
            + (max_p[2] - min_p[2]).powi(2))
        .sqrt();
        let eps = (diag * 1e-6).max(1e-11);

        let n = nodes.len();
        let mut node_doms: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (ti, elem) in elements.iter().enumerate() {
            let dom = elem_domain.get(ti).copied().unwrap_or(0);
            for &ni in elem {
                let list = &mut node_doms[ni as usize];
                if !list.contains(&dom) {
                    list.push(dom);
                }
            }
        }
        for list in &mut node_doms {
            list.sort_unstable();
        }

        let mut cols: Vec<(f64, f64, Vec<u32>)> = Vec::with_capacity(n / 2 + 1);
        let mut col_counts: Vec<usize> = Vec::with_capacity(n / 2 + 1);
        let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> =
            std::collections::HashMap::new();
        let mut col_of_node = vec![0usize; n];

        for (i, pos) in nodes.iter().enumerate() {
            let (u, v) = match formulation {
                SolidFormulation::Axisymmetric2D => (pos[0], pos[2]),
                SolidFormulation::PlaneStress | SolidFormulation::PlaneStrain => (pos[0], pos[1]),
                SolidFormulation::Full3D => unreachable!(),
            };
            let qu = (u / eps).floor() as i64;
            let qv = (v / eps).floor() as i64;
            let mut found = None;
            'search: for du in -1i64..=1 {
                for dv in -1i64..=1 {
                    if let Some(bucket) = grid.get(&(qu + du, qv + dv)) {
                        for &ci in bucket {
                            if cols[ci].2 == node_doms[i]
                                && (u - cols[ci].0).hypot(v - cols[ci].1) <= eps
                            {
                                found = Some(ci);
                                break 'search;
                            }
                        }
                    }
                }
            }
            let ci = if let Some(ci) = found {
                col_counts[ci] += 1;
                ci
            } else {
                let ci = cols.len();
                cols.push((u, v, std::mem::take(&mut node_doms[i])));
                col_counts.push(1);
                grid.entry((qu, qv)).or_default().push(ci);
                ci
            };
            col_of_node[i] = ci;
        }

        let unmatched = col_counts.iter().filter(|&&c| c < 2).count();
        if cols.len() >= n || unmatched > 0 {
            return Err(format!(
                "2D 模态/频域/屈曲求解要求网格沿虚拟拉伸方向逐层节点成对对齐（检测到 {unmatched} 个未配对节点，请使用结构化拉伸 2D 网格或切换为 3D 实体模式）"
            ));
        }
        Ok(Some(Self {
            col_of_node,
            n_cols: cols.len(),
        }))
    }

    pub(crate) fn remap_triplets(&self, triplets: &[(u32, u32, f64)]) -> Vec<(u32, u32, f64)> {
        triplets
            .iter()
            .map(|&(r, c, v)| {
                let rr = 3 * self.col_of_node[r as usize / 3] + (r as usize % 3);
                let cc = 3 * self.col_of_node[c as usize / 3] + (c as usize % 3);
                (rr as u32, cc as u32, v)
            })
            .collect()
    }

    pub(crate) fn remap_rhs(&self, rhs: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; 3 * self.n_cols];
        for (d, &val) in rhs.iter().enumerate() {
            out[3 * self.col_of_node[d / 3] + (d % 3)] += val;
        }
        out
    }

    pub(crate) fn remap_dirichlet(&self, is_dirichlet: &[bool]) -> Vec<bool> {
        let mut out = vec![false; 3 * self.n_cols];
        for (d, &is_d) in is_dirichlet.iter().enumerate() {
            if is_d {
                out[3 * self.col_of_node[d / 3] + (d % 3)] = true;
            }
        }
        out
    }

    pub(crate) fn remap_dirichlet_values(
        &self,
        is_dirichlet: &[bool],
        dir_value: &[f64],
    ) -> Result<(Vec<bool>, Vec<f64>), String> {
        let mut out_d = vec![false; 3 * self.n_cols];
        let mut out_v = vec![0.0f64; 3 * self.n_cols];
        for (d, &is_d) in is_dirichlet.iter().enumerate() {
            if !is_d {
                continue;
            }
            let rd = 3 * self.col_of_node[d / 3] + (d % 3);
            let v = dir_value[d];
            if out_d[rd] && (out_v[rd] - v).abs() > 1e-12 * (1.0 + v.abs().max(out_v[rd].abs())) {
                return Err(
                    "2D 模式下沿虚拟拉伸厚度方向存在不一致的指定位移约束，请确保面内边界位移沿厚度均匀".to_owned(),
                );
            }
            out_d[rd] = true;
            out_v[rd] = v;
        }
        Ok((out_d, out_v))
    }

    pub(crate) fn prolong(&self, red: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; 3 * self.col_of_node.len()];
        for (i, &ci) in self.col_of_node.iter().enumerate() {
            out[3 * i] = red[3 * ci];
            out[3 * i + 1] = red[3 * ci + 1];
            out[3 * i + 2] = red[3 * ci + 2];
        }
        out
    }
}

/// Compute element Voigt stress `[σ_0, σ_1, σ_2, τ_01, τ_12, τ_02]` respecting `formulation`.
pub(crate) fn tet_stress_voigt_for_formulation(
    formulation: SolidFormulation,
    mesh: &MeshData,
    disp: &[[f64; 3]],
    tet: [u32; 4],
    d_mat: &[[f64; 6]; 6],
    eps_th_iso: f64,
) -> Option<(f64, [f64; 6])> {
    if formulation != SolidFormulation::Axisymmetric2D {
        let (vol, mut stress) = tet_stress_voigt(mesh, disp, tet, d_mat, eps_th_iso)?;
        if formulation == SolidFormulation::PlaneStress {
            stress[2] = 0.0;
            stress[4] = 0.0;
            stress[5] = 0.0;
        }
        return Some((vol, stress));
    }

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

    let r_c = ((p0.x + p1.x + p2.x + p3.x) * 0.25).max(1e-12);
    let mut eps_rr = 0.0;
    let mut eps_zz = 0.0;
    let mut gamma_rz = 0.0;
    let mut ur_avg = 0.0;
    for a in 0..4 {
        let u = disp[tet[a] as usize];
        let g = grads[a];
        eps_rr += g.x * u[0];
        eps_zz += g.z * u[2];
        gamma_rz += g.z * u[0] + g.x * u[2];
        ur_avg += 0.25 * u[0];
    }
    let eps_tt = ur_avg / r_c;
    // Voigt order: (r, θ, z, 0, 0, rz)
    let strain = [
        eps_rr - eps_th_iso,
        eps_tt - eps_th_iso,
        eps_zz - eps_th_iso,
        0.0,
        0.0,
        gamma_rz,
    ];
    let mut stress = [0.0f64; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for k in 0..6 {
            s += d_mat[i][k] * strain[k];
        }
        stress[i] = s;
    }
    Some((vol * std::f64::consts::TAU * r_c, stress))
}

#[cfg(test)]
mod tests {
    use crate::fem::solve_case;
    use crate::geometry::resolve_features;
    use crate::mesh::generate_mesh;
    use crate::model::{
        GeometryFeature, GeometryKind, MeshPreset, PhysicsKind, Project, SolidBc, SolidBcKind,
        SolidFormulation,
    };
    use std::sync::atomic::AtomicBool;

    fn make_slab_project(
        formulation: SolidFormulation,
        w: &str,
        d: &str,
        h: &str,
        center: [&str; 3],
        bcs: Vec<SolidBc>,
    ) -> Project {
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.physics.solid.formulation = formulation;
        p.physics.solid.domain_sources.clear();
        p.physics.solid.boundaries = bcs;
        p.materials[0].youngs_modulus = "2.0e11".into();
        p.materials[0].poisson_ratio = "0.3".into();
        p.geometry = vec![GeometryFeature {
            name: "2D 截面".into(),
            kind: GeometryKind::Box {
                width: w.into(),
                depth: d.into(),
                height: h.into(),
            },
            position: [center[0].into(), center[1].into(), center[2].into()],
            material: 0,
        }];
        p.mesh.preset = MeshPreset::Coarser;
        p
    }

    #[test]
    fn plane_stress_uniaxial_tension_matches_analytical() {
        let sigma0 = 1.0e7_f64;
        let e = 2.0e11_f64;
        let nu = 0.3_f64;
        let l = 0.10_f64;
        let h_y = 0.04_f64;
        let p = make_slab_project(
            SolidFormulation::PlaneStress,
            "0.10",
            "0.04",
            "0.01",
            ["0.05", "0.02", "0.005"],
            vec![
                // Left face (-X, bid=1): roller u_x = 0
                SolidBc {
                    id: 1,
                    boundary: 1,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [true, false, false],
                    selection: None,
                    named_selection_id: None,
                },
                // Bottom face (-Y, bid=3): roller u_y = 0
                SolidBc {
                    id: 2,
                    boundary: 3,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [false, true, false],
                    selection: None,
                    named_selection_id: None,
                },
                // Right face (+X, bid=2): uniform tensile traction sigma0
                SolidBc {
                    id: 3,
                    boundary: 2,
                    kind: SolidBcKind::BoundaryLoad,
                    values: [format!("{sigma0}"), "0".into(), "0".into()],
                    mask: [true, true, true],
                    selection: None,
                    named_selection_id: None,
                },
            ],
        );
        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let (field, _, _) = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap();
        let disp = field.displacement.as_ref().unwrap();
        let vm = field.von_mises.as_ref().unwrap();

        let max_ux = disp.iter().map(|u| u[0]).fold(0.0_f64, f64::max);
        let min_uy = disp.iter().map(|u| u[1]).fold(0.0_f64, f64::min);
        let max_uz_abs = disp.iter().map(|u| u[2].abs()).fold(0.0_f64, f64::max);

        let exact_ux = (sigma0 / e) * l;
        let exact_uy = -(nu * sigma0 / e) * h_y;
        assert!((max_ux - exact_ux).abs() / exact_ux < 1e-3, "ux={max_ux}, exact={exact_ux}");
        assert!((min_uy - exact_uy).abs() / exact_uy.abs() < 1e-3, "uy={min_uy}, exact={exact_uy}");
        assert!(max_uz_abs < 1e-15, "u_z must be zero in PlaneStress");

        let avg_vm = vm.iter().sum::<f64>() / vm.len() as f64;
        assert!((avg_vm - sigma0).abs() / sigma0 < 1e-3, "vm={avg_vm}, exact={sigma0}");
    }

    #[test]
    fn plane_strain_uniaxial_tension_matches_analytical() {
        let sigma0 = 1.0e7_f64;
        let e = 2.0e11_f64;
        let nu = 0.3_f64;
        let l = 0.10_f64;
        let h_y = 0.04_f64;
        let p = make_slab_project(
            SolidFormulation::PlaneStrain,
            "0.10",
            "0.04",
            "0.01",
            ["0.05", "0.02", "0.005"],
            vec![
                SolidBc {
                    id: 1,
                    boundary: 1,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [true, false, false],
                    selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 2,
                    boundary: 3,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [false, true, false],
                    selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 3,
                    boundary: 2,
                    kind: SolidBcKind::BoundaryLoad,
                    values: [format!("{sigma0}"), "0".into(), "0".into()],
                    mask: [true, true, true],
                    selection: None,
                    named_selection_id: None,
                },
            ],
        );
        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let (field, _, _) = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap();
        let disp = field.displacement.as_ref().unwrap();
        let vm = field.von_mises.as_ref().unwrap();

        let max_ux = disp.iter().map(|u| u[0]).fold(0.0_f64, f64::max);
        let min_uy = disp.iter().map(|u| u[1]).fold(0.0_f64, f64::min);

        let exact_ux = ((1.0 - nu * nu) * sigma0 / e) * l;
        let exact_uy = -(nu * (1.0 + nu) * sigma0 / e) * h_y;
        let exact_vm = sigma0 * (1.0 - nu + nu * nu).sqrt();
        assert!((max_ux - exact_ux).abs() / exact_ux < 1e-3, "ux={max_ux}, exact={exact_ux}");
        assert!((min_uy - exact_uy).abs() / exact_uy.abs() < 1e-3, "uy={min_uy}, exact={exact_uy}");

        let avg_vm = vm.iter().sum::<f64>() / vm.len() as f64;
        assert!((avg_vm - exact_vm).abs() / exact_vm < 1e-3, "vm={avg_vm}, exact={exact_vm}");
    }

    #[test]
    fn axisymmetric_lame_thick_walled_cylinder_matches_analytical() {
        // Thick-walled cylinder: inner radius a = 0.02 m, outer radius b = 0.04 m, height 0.04 m.
        // Internal pressure p_i = 10 MPa on r = a (-X face, bid=1).
        // Axial rollers on bottom (-Z, bid=5) and top (+Z, bid=6) -> plane-strain axial state ε_zz = 0.
        let a = 0.02_f64;
        let b = 0.04_f64;
        let p_i = 1.0e7_f64;
        let e = 2.0e11_f64;
        let nu = 0.3_f64;

        let mut p = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.02",
            "0.004",
            "0.04",
            ["0.03", "0", "0.02"],
            vec![
                // Inner wall r = a (-X, bid=1): radial pressure +p_i along +r (+X)
                SolidBc {
                    id: 1,
                    boundary: 1,
                    kind: SolidBcKind::BoundaryLoad,
                    values: [format!("{p_i}"), "0".into(), "0".into()],
                    mask: [true, true, true],
                    selection: None,
                    named_selection_id: None,
                },
                // Bottom face (-Z, bid=5): axial roller u_z = 0
                SolidBc {
                    id: 2,
                    boundary: 5,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [false, false, true],
                    selection: None,
                    named_selection_id: None,
                },
                // Top face (+Z, bid=6): axial roller u_z = 0
                SolidBc {
                    id: 3,
                    boundary: 6,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [false, false, true],
                    selection: None,
                    named_selection_id: None,
                },
            ],
        );
        p.mesh.preset = MeshPreset::Finer;
        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let (field, _, _) = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap();
        let disp = field.displacement.as_ref().unwrap();

        // Exact Lamé radial displacement for ε_zz = 0:
        // u_r(r) = ((1 + nu) / E) * (p_i * a^2 / (b^2 - a^2)) * ((1 - 2*nu)*r + b^2 / r)
        let coeff = ((1.0 + nu) / e) * (p_i * a * a / (b * b - a * a));
        let exact_ur_a = coeff * ((1.0 - 2.0 * nu) * a + b * b / a);
        let exact_ur_b = coeff * ((1.0 - 2.0 * nu) * b + b * b / b);

        let mut inner_ur = Vec::new();
        let mut outer_ur = Vec::new();
        let mut max_uy_abs = 0.0_f64;
        for (i, pos) in mesh.nodes.iter().enumerate() {
            let r = pos[0] as f64;
            max_uy_abs = max_uy_abs.max(disp[i][1].abs());
            if (r - a).abs() < 1e-4 {
                inner_ur.push(disp[i][0]);
            } else if (r - b).abs() < 1e-4 {
                outer_ur.push(disp[i][0]);
            }
        }
        assert!(max_uy_abs < 1e-15, "u_y must be zero in Axisymmetric2D");
        let avg_ur_a = inner_ur.iter().sum::<f64>() / inner_ur.len() as f64;
        let avg_ur_b = outer_ur.iter().sum::<f64>() / outer_ur.len() as f64;
        assert!(
            (avg_ur_a - exact_ur_a).abs() / exact_ur_a < 0.03,
            "inner u_r={avg_ur_a:.4e}, exact={exact_ur_a:.4e}"
        );
        assert!(
            (avg_ur_b - exact_ur_b).abs() / exact_ur_b < 0.03,
            "outer u_r={avg_ur_b:.4e}, exact={exact_ur_b:.4e}"
        );

        // Verify mid-wall Von Mises stress against analytical Lamé formula (ε_zz = 0):
        // σ_rr(r) = -p_i a^2/(b^2-a^2) * (b^2/r^2 - 1), σ_θθ(r) = p_i a^2/(b^2-a^2) * (b^2/r^2 + 1),
        // σ_zz = ν * (σ_rr + σ_θθ) = 2 ν p_i a^2 / (b^2 - a^2)
        let r_mid = 0.5 * (a + b);
        let k_lame = p_i * a * a / (b * b - a * a);
        let s_rr = -k_lame * (b * b / (r_mid * r_mid) - 1.0);
        let s_tt = k_lame * (b * b / (r_mid * r_mid) + 1.0);
        let s_zz = nu * (s_rr + s_tt);
        let exact_vm_mid = (0.5 * ((s_rr - s_tt).powi(2) + (s_tt - s_zz).powi(2) + (s_zz - s_rr).powi(2))).sqrt();
        let mid_vms: Vec<f64> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, pos)| ((pos[0] as f64) - r_mid).abs() < 2e-3)
            .map(|(i, _)| field.von_mises.as_ref().unwrap()[i])
            .collect();
        assert!(!mid_vms.is_empty(), "expected mid-wall nodes for Lamé Von Mises check");
        let avg_vm_mid = mid_vms.iter().sum::<f64>() / mid_vms.len() as f64;
        assert!(
            (avg_vm_mid - exact_vm_mid).abs() / exact_vm_mid < 0.08,
            "mid-wall von_mises={avg_vm_mid:.4e}, exact={exact_vm_mid:.4e}"
        );
    }

    #[test]
    fn axisymmetric_validation_rejects_negative_radius_and_unconstrained_z() {
        // Negative X domain must fail
        let p_neg = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.04",
            "0.004",
            "0.04",
            ["0", "0", "0.02"],
            vec![SolidBc {
                id: 1,
                boundary: 5,
                kind: SolidBcKind::Roller,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [false, false, true],
                selection: None,
                named_selection_id: None,
            }],
        );
        let params = p_neg.param_map();
        let feats = resolve_features(&p_neg, &params).unwrap();
        let mesh = generate_mesh(&p_neg, &params).unwrap();
        let cancel = AtomicBool::new(false);
        assert!(solve_case(&p_neg, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).is_err());

        // Valid r > 0 but no axial Z constraint must fail
        let p_no_z = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.02",
            "0.004",
            "0.04",
            ["0.03", "0", "0.02"],
            vec![],
        );
        let params2 = p_no_z.param_map();
        let feats2 = resolve_features(&p_no_z, &params2).unwrap();
        let mesh2 = generate_mesh(&p_no_z, &params2).unwrap();
        assert!(solve_case(&p_no_z, &params2, &mesh2, &feats2, &cancel, &mut |_, _, _| {}).is_err());
    }

    #[test]
    fn two_d_formulations_reject_unsupported_studies_and_conflicting_out_of_plane_bc() {
        let mut p = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.02",
            "0.004",
            "0.04",
            ["0.03", "0", "0.02"],
            vec![
                SolidBc {
                    id: 1,
                    boundary: 5,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [false, false, true],
                    selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 2,
                    boundary: 1,
                    kind: SolidBcKind::BoundaryLoad,
                    values: ["1.0e6".into(), "0".into(), "0".into()],
                    mask: [true, false, false],
                    selection: None,
                    named_selection_id: None,
                },
            ],
        );
        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = std::sync::Arc::new(generate_mesh(&p, &params).unwrap());
        let cancel = AtomicBool::new(false);

        // Linear buckling, topology optimization, and J2 plasticity must still reject P2
        // across all 2D formulations with explicit P1/一阶 error messages.
        for form in [
            SolidFormulation::Axisymmetric2D,
            SolidFormulation::PlaneStress,
            SolidFormulation::PlaneStrain,
        ] {
            p.physics.solid.formulation = form;
            p.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
            for err in [
                crate::fem::buckling::solve_linear_buckling_cases(&p, &params, &mesh, &feats, &cancel, |_, _, _| {}).unwrap_err(),
                crate::fem::topology::solve_topology_optimization(&p, &params, &mesh, &feats, &cancel, |_, _, _, _, _| {}).unwrap_err(),
            ] {
                assert!(err.contains("P1") || err.contains("一阶"), "Expected P1 message for {form:?}, got: {err}");
            }
            p.materials[0].yield_stress = "2.5e8".into();
            let p2_plast_err = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap_err();
            assert!(
                p2_plast_err.contains("P1") || p2_plast_err.contains("一阶"),
                "Expected P1 message for 2D P2 plasticity ({form:?}), got: {p2_plast_err}"
            );
            p.materials[0].yield_stress = "0".into();
        }
        p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
        p.mesh.element_order = crate::model::ElementOrder::LinearP1;

        // J2 plasticity must be rejected by linear studies (eigenfrequency, frequency domain, buckling)
        p.materials[0].yield_stress = "2.5e8".into();
        for err in [
            crate::fem::solid::solve_eigenfrequency_cases(&p, &params, &mesh, &feats, &cancel, |_, _, _| {}).unwrap_err(),
            crate::fem::freq::solve_frequency_domain_cases(&p, &params, &mesh, &feats, &cancel, |_, _, _| {}).unwrap_err(),
            crate::fem::buckling::solve_linear_buckling_cases(&p, &params, &mesh, &feats, &cancel, |_, _, _| {}).unwrap_err(),
        ] {
            assert!(err.contains("弹塑性") || err.contains("线弹性"), "Expected plasticity guard, got: {err}");
        }
        p.materials[0].yield_stress = "0".into();

        // CalculiX supports active axisymmetric HeatTransfer (CAX3/CAX6)
        let mut p_axi_heat = Project::demo();
        p_axi_heat.physics.kind = PhysicsKind::HeatTransfer;
        p_axi_heat.physics.heat.axisymmetric = true;
        assert!(crate::calculix::validate_calculix_project(&p_axi_heat).is_ok());

        // Nonzero prescribed out-of-plane displacement (u_y != 0 in Axisymmetric2D) must error
        p.physics.solid.boundaries.push(SolidBc {
            id: 3,
            boundary: 2,
            kind: SolidBcKind::PrescribedDisplacement,
            values: ["0".into(), "1e-4".into(), "0".into()],
            mask: [false, true, false],
            selection: None,
            named_selection_id: None,
        });
        assert!(solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).is_err());

        // CalculiX heat-only export must NOT be blocked by an inactive retained 2D solid formulation
        let mut p_heat = Project::demo();
        p_heat.physics.kind = PhysicsKind::HeatTransfer;
        p_heat.physics.solid.formulation = SolidFormulation::PlaneStress;
        assert!(crate::calculix::validate_calculix_project(&p_heat).is_ok());
    }

    #[test]
    fn axisymmetric_fixed_support_and_transient_coupling_guard() {
        let mut p = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.02",
            "0.004",
            "0.04",
            ["0.03", "0", "0.02"],
            vec![
                // FixedSupport sets all 3 components (including u_y=0) Dirichlet before apply_2d_out_of_plane_constraints
                SolidBc {
                    id: 1,
                    boundary: 5,
                    kind: SolidBcKind::FixedConstraint,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [true, true, true],
                    selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 2,
                    boundary: 1,
                    kind: SolidBcKind::BoundaryLoad,
                    values: ["1.0e6".into(), "0".into(), "0".into()],
                    mask: [true, false, false],
                    selection: None,
                    named_selection_id: None,
                },
            ],
        );
        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = std::sync::Arc::new(generate_mesh(&p, &params).unwrap());
        let cancel = AtomicBool::new(false);

        let (field, stats, _) = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {})
            .expect("Axisymmetric2D with FixedSupport must not fail with missing Y diagonal");
        assert!(stats.converged);
        assert!(field.values.iter().all(|v| v.is_finite()));

        // Transient ThermalStress in Axisymmetric2D now uses cylindrical 2πr heat & mass assembly
        p.physics.kind = PhysicsKind::ThermalStress;
        p.study.kind = crate::model::StudyKind::Transient;
        p.study.time_step = "0.5".into();
        p.study.time_steps = 2;
        p.physics.heat.boundaries = vec![crate::model::HeatBc {
            id: 1,
            boundary: 1,
            selection: None,
            kind: crate::model::HeatBcKind::Temperature,
            value: "350".into(),
            h: "0".into(),
            t_inf: "293.15".into(),
            named_selection_id: None,
        }];
        let tr_cases = crate::fem::transient::solve_transient_cases(
            &p,
            &params,
            &mesh,
            &feats,
            &cancel,
            |_, _, _| {},
            |_, _, _, _, _, _| {},
        )
        .expect("Transient Axisymmetric2D ThermalStress should converge");
        assert_eq!(tr_cases.len(), 3);
        for c in &tr_cases {
            assert!(c.stats.converged, "transient axisymmetric step {} did not converge", c.case_label);
            assert!(c.result.values.iter().all(|v| v.is_finite()));
        }
        let t0_avg: f64 = {
            let t = tr_cases[0].result.temperature.as_deref().unwrap();
            t.iter().sum::<f64>() / t.len() as f64
        };
        let t2_avg: f64 = {
            let t = tr_cases[2].result.temperature.as_deref().unwrap();
            t.iter().sum::<f64>() / t.len() as f64
        };
        assert!(t2_avg > t0_avg + 1.0, "expected temperature rise toward 350 K: t0={t0_avg}, t2={t2_avg}");
    }

    #[test]
    fn plane_stress_thermal_expansion_and_derived_force_match_analytical() {
        use crate::model::{DerivedValueDef, DerivedValueKind, HeatBc, HeatBcKind};
        use crate::results::evaluate_derived_values;

        // 1. PlaneStress uniaxial tension derived surface force must equal σ_0 * W * t (not 1.173x)
        let sigma0 = 1.0e7_f64;
        let w = 0.04_f64;
        let t = 0.005_f64;
        let p = make_slab_project(
            SolidFormulation::PlaneStress,
            "0.10",
            "0.04",
            "0.005",
            ["0.05", "0.02", "0.0025"],
            vec![
                SolidBc {
                    id: 1,
                    boundary: 1,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [true, false, false],
                    selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 2,
                    boundary: 3,
                    kind: SolidBcKind::Roller,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [false, true, false],
                    selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 3,
                    boundary: 2,
                    kind: SolidBcKind::BoundaryLoad,
                    values: ["1.0e7".into(), "0".into(), "0".into()],
                    mask: [true, false, false],
                    selection: None,
                    named_selection_id: None,
                },
            ],
        );
        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = std::sync::Arc::new(generate_mesh(&p, &params).unwrap());
        let cancel = AtomicBool::new(false);
        let (field, stats, conv) = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        let case = crate::fem::CaseSolution {
            case_label: "plane_stress".into(),
            step_index: None,
            step_label: None,
            param_value: None,
            param_values: Vec::new(),
            physics: PhysicsKind::SolidMechanics,
            mesh: std::sync::Arc::clone(&mesh),
            features: std::sync::Arc::new(feats.clone()),
            result: field,
            stats,
            convergence: conv,
        };
        let defs = vec![DerivedValueDef {
            id: "f_load".into(),
            name: "加载端合力".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(2),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        }];
        let evals = evaluate_derived_values(&defs, &p, &params, &case);
        let force = evals[0].value.expect("PlaneStress surface force should evaluate");
        let exact_force = sigma0 * w * t;
        assert!(
            (force - exact_force).abs() / exact_force < 0.005,
            "PlaneStress derived force={force:.3}, exact={exact_force:.3}"
        );

        // 2. PlaneStress uniform thermal expansion ΔT = 100 K -> free expansion u_x = α ΔT L, σ_vm ≈ 0
        let mut p_th = p.clone();
        p_th.physics.kind = PhysicsKind::ThermalStress;
        p_th.physics.solid.ref_temperature = "300".into();
        p_th.materials[0].thermal_expansion = "1.2e-5".into();
        p_th.physics.heat.domain_sources.clear();
        p_th.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::Temperature,
                value: "400".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
                named_selection_id: None,
            },
            HeatBc {
                id: 2,
                boundary: 2,
                kind: HeatBcKind::Temperature,
                value: "400".into(),
                h: "0".into(),
                t_inf: "300".into(),
                selection: None,
                named_selection_id: None,
            },
        ];
        // Free expansion (remove boundary load on +X)
        p_th.physics.solid.boundaries.retain(|b| b.kind != SolidBcKind::BoundaryLoad);
        let (th_field, th_stats, _) =
            solve_case(&p_th, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(th_stats.converged);
        let disp = th_field.displacement.as_ref().unwrap();
        let vm = th_field.von_mises.as_ref().unwrap();
        let expected_ux = 1.2e-5 * 100.0 * 0.10;
        let max_ux = disp.iter().map(|d| d[0]).fold(0.0_f64, f64::max);
        let max_vm = vm.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            (max_ux - expected_ux).abs() / expected_ux < 0.005,
            "PlaneStress thermal u_x={max_ux:.4e}, exact={expected_ux:.4e}"
        );
        assert!(max_vm < 1e2, "Free PlaneStress thermal expansion should be stress-free, got {max_vm:.2e} Pa");
    }

    #[test]
    fn axisymmetric_radial_heat_conduction_and_derived_measures_match_analytical() {
        use crate::model::{DerivedValueDef, DerivedValueKind, HeatBc, HeatBcKind};
        use crate::results::evaluate_derived_values;

        let r_i = 0.02_f64;
        let r_o = 0.06_f64;
        let h = 0.04_f64;
        let t_y = 0.005_f64;
        let k = 50.0_f64;
        let t_i = 400.0_f64;
        let t_o = 300.0_f64;

        let mut p = make_slab_project(
            SolidFormulation::default(),
            &format!("{}", r_o - r_i),
            &format!("{t_y}"),
            &format!("{h}"),
            [&format!("{}", 0.5 * (r_i + r_o)), &format!("{}", 0.5 * t_y), &format!("{}", 0.5 * h)],
            vec![],
        );
        p.physics.kind = PhysicsKind::HeatTransfer;
        p.physics.heat.axisymmetric = true;
        p.physics.heat.domain_sources.clear();
        p.materials[0].k = format!("{k}");
        p.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 1, // x = r_i
                selection: None,
                kind: HeatBcKind::Temperature,
                value: format!("{t_i}"),
                h: "0".into(),
                t_inf: "300".into(),
                named_selection_id: None,
            },
            HeatBc {
                id: 2,
                boundary: 2, // x = r_o
                selection: None,
                kind: HeatBcKind::Temperature,
                value: format!("{t_o}"),
                h: "0".into(),
                t_inf: "300".into(),
                named_selection_id: None,
            },
        ];
        p.mesh.preset = MeshPreset::Finer;
        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = std::sync::Arc::new(generate_mesh(&p, &params).unwrap());
        let cancel = AtomicBool::new(false);
        let (field, stats, _) = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);

        // Analytical radial profile T(r) = T_i + (T_o - T_i) * ln(r / R_i) / ln(R_o / R_i)
        let ln_ratio = (r_o / r_i).ln();
        let mut max_err = 0.0_f64;
        for (i, pos) in mesh.nodes.iter().enumerate() {
            let r = pos[0];
            let t_exact = t_i + (t_o - t_i) * (r / r_i).ln() / ln_ratio;
            max_err = max_err.max((field.values[i] - t_exact).abs());
        }
        assert!(max_err < 0.8, "Axisymmetric T(r) max error = {max_err} K");

        let case = crate::fem::CaseSolution {
            case_label: "axi_heat".into(),
            step_index: None,
            step_label: None,
            param_value: None,
            param_values: Vec::new(),
            physics: p.physics.kind,
            mesh: std::sync::Arc::clone(&mesh),
            features: std::sync::Arc::new(feats),
            result: field,
            stats,
            convergence: vec![],
        };
        let defs = vec![
            DerivedValueDef { id: "v".into(), name: "V".into(), kind: DerivedValueKind::VolumeAverage, domain: None, boundary: None, point: ["0".into(), "0".into(), "0".into()], expression: None, custom_unit: String::default(), filter_enabled: false, filter_expr: String::default() },
            DerivedValueDef { id: "si".into(), name: "Si".into(), kind: DerivedValueKind::SurfaceIntegral, domain: None, boundary: Some(1), point: ["0".into(), "0".into(), "0".into()], expression: None, custom_unit: String::default(), filter_enabled: false, filter_expr: String::default() },
            DerivedValueDef { id: "sa".into(), name: "Sa".into(), kind: DerivedValueKind::SurfaceAverage, domain: None, boundary: None, point: ["0".into(), "0".into(), "0".into()], expression: None, custom_unit: String::default(), filter_enabled: false, filter_expr: String::default() },
            DerivedValueDef { id: "sy".into(), name: "Sy".into(), kind: DerivedValueKind::SurfaceAverage, domain: None, boundary: Some(3), point: ["0".into(), "0".into(), "0".into()], expression: None, custom_unit: String::default(), filter_enabled: false, filter_expr: String::default() },
            DerivedValueDef { id: "q".into(), name: "Q".into(), kind: DerivedValueKind::SurfaceFluxIntegral, domain: None, boundary: Some(2), point: ["0".into(), "0".into(), "0".into()], expression: None, custom_unit: String::default(), filter_enabled: false, filter_expr: String::default() },
        ];
        let evals = evaluate_derived_values(&defs, &p, &params, &case);

        let vol_exact = std::f64::consts::PI * (r_o * r_o - r_i * r_i) * h;
        let vol_meas = evals[0].measure.unwrap();
        assert!((vol_meas - vol_exact).abs() / vol_exact < 1e-4, "vol={vol_meas}, exact={vol_exact}");

        let area_i_exact = std::f64::consts::TAU * r_i * h;
        let area_i_meas = evals[1].measure.unwrap();
        assert!((area_i_meas - area_i_exact).abs() / area_i_exact < 1e-4, "Ai={area_i_meas}, exact={area_i_exact}");
        assert!((evals[1].value.unwrap() - t_i * area_i_exact).abs() / (t_i * area_i_exact) < 1e-4);

        // All-boundary surface area skips dummy ±Y faces: 2π(R_i + R_o)H + 2π(R_o^2 - R_i^2)
        let area_all_exact = std::f64::consts::TAU * (r_i + r_o) * h + 2.0 * std::f64::consts::PI * (r_o * r_o - r_i * r_i);
        let area_all_meas = evals[2].measure.unwrap();
        assert!((area_all_meas - area_all_exact).abs() / area_all_exact < 1e-4, "Aall={area_all_meas}, exact={area_all_exact}");

        // Explicit dummy ±Y boundary returns clear message
        assert!(evals[3].value.is_none());
        assert!(evals[3].message.as_deref().unwrap_or("").contains("±Y"));

        // Analytical radial heat flow Q = 2π k H (T_i - T_o) / ln(R_o / R_i)
        let q_exact = std::f64::consts::TAU * k * h * (t_i - t_o) / ln_ratio;
        let q_fem = evals[4].value.unwrap();
        let rel_q = (q_fem - q_exact).abs() / q_exact;
        assert!(rel_q < 0.03, "Axisymmetric heat flow Q={q_fem}, exact={q_exact}, rel={rel_q}");
    }

    #[test]
    fn axisymmetric_free_thermal_expansion_and_lame_reaction_force_match_analytical() {
        use crate::model::{DerivedValueDef, DerivedValueKind, HeatBc, HeatBcKind};
        use crate::results::evaluate_derived_values;

        // 1. Free uniform thermal expansion in Axisymmetric2D: u_r = αΔT r, u_z = αΔT z, σ_vm ≈ 0
        let r_i = 0.02_f64;
        let r_o = 0.05_f64;
        let h = 0.04_f64;
        let alpha = 1.2e-5_f64;
        let dt = 100.0_f64;
        let t_ref = 293.15_f64;
        let mut p = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            &format!("{}", r_o - r_i),
            "0.004",
            &format!("{h}"),
            [&format!("{}", 0.5 * (r_i + r_o)), "0.002", &format!("{}", 0.5 * h)],
            vec![SolidBc {
                id: 1,
                boundary: 5, // z = 0: u_z = 0
                kind: SolidBcKind::PrescribedDisplacement,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [false, false, true],
                selection: None,
                named_selection_id: None,
            }],
        );
        p.physics.kind = PhysicsKind::ThermalStress;
        p.physics.solid.ref_temperature = format!("{t_ref}");
        p.physics.heat.domain_sources.clear();
        p.materials[0].thermal_expansion = format!("{alpha}");
        p.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: 1,
            selection: None,
            kind: HeatBcKind::Temperature,
            value: format!("{}", t_ref + dt),
            h: "0".into(),
            t_inf: format!("{t_ref}"),
            named_selection_id: None,
        }];
        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = std::sync::Arc::new(generate_mesh(&p, &params).unwrap());
        let cancel = AtomicBool::new(false);
        let (field, stats, _) = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        let disp = field.displacement.as_ref().unwrap();
        let vm = field.von_mises.as_ref().unwrap();
        let eps = alpha * dt;
        let mut max_ur_err = 0.0_f64;
        let mut max_uz_err = 0.0_f64;
        for (i, pos) in mesh.nodes.iter().enumerate() {
            max_ur_err = max_ur_err.max((disp[i][0] - eps * pos[0]).abs());
            max_uz_err = max_uz_err.max((disp[i][2] - eps * pos[2]).abs());
        }
        let max_vm = vm.iter().copied().fold(0.0_f64, f64::max);
        assert!(max_ur_err / (eps * r_o) < 1e-4, "max_ur_err={max_ur_err}");
        assert!(max_uz_err / (eps * h) < 1e-4, "max_uz_err={max_uz_err}");
        assert!(max_vm < 1e3, "Free axisymmetric thermal expansion σ_vm should be ~0, got {max_vm}");

        // 2. Pressurized Lamé cylinder inner-wall derived reaction force = -p_i * 2π R_i H
        let p_i = 1.0e7_f64;
        let mut p_lame = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            &format!("{}", r_o - r_i),
            "0.004",
            &format!("{h}"),
            [&format!("{}", 0.5 * (r_i + r_o)), "0.002", &format!("{}", 0.5 * h)],
            vec![
                SolidBc {
                    id: 1,
                    boundary: 5,
                    kind: SolidBcKind::PrescribedDisplacement,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [false, false, true],
                    selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 2,
                    boundary: 1,
                    kind: SolidBcKind::BoundaryLoad,
                    values: [format!("{p_i}"), "0".into(), "0".into()],
                    mask: [true, false, false],
                    selection: None,
                    named_selection_id: None,
                },
            ],
        );
        p_lame.mesh.preset = MeshPreset::Finer;
        let params_l = p_lame.param_map();
        let feats_l = resolve_features(&p_lame, &params_l).unwrap();
        let mesh_l = std::sync::Arc::new(generate_mesh(&p_lame, &params_l).unwrap());
        let (field_l, stats_l, _) = solve_case(&p_lame, &params_l, &mesh_l, &feats_l, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats_l.converged);
        let case_l = crate::fem::CaseSolution {
            case_label: "axi_lame".into(),
            step_index: None,
            step_label: None,
            param_value: None,
            param_values: Vec::new(),
            physics: p_lame.physics.kind,
            mesh: std::sync::Arc::clone(&mesh_l),
            features: std::sync::Arc::new(feats_l),
            result: field_l,
            stats: stats_l,
            convergence: vec![],
        };
        let defs_l = vec![DerivedValueDef {
            id: "f".into(),
            name: "F_inner".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(1),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        }];
        let evals_l = evaluate_derived_values(&defs_l, &p_lame, &params_l, &case_l);
        let f_exact = -p_i * std::f64::consts::TAU * r_i * h;
        let f_fem = evals_l[0].value.unwrap();
        let rel_f = (f_fem - f_exact).abs() / f_exact.abs();
        // P1 constant ε_rr across the inner element layer has O(h) radial-gradient discretization error (~13% on Finer)
        assert!(rel_f < 0.15, "Axisymmetric Lamé inner reaction force={f_fem}, exact={f_exact}, rel={rel_f}");

        // 3. Uniform axial tension on annular endcap z = H: exact force = σ_z * π(R_o^2 - R_i^2)
        let sigma_z = 1.0e7_f64;
        let p_ax = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            &format!("{}", r_o - r_i),
            "0.004",
            &format!("{h}"),
            [&format!("{}", 0.5 * (r_i + r_o)), "0.002", &format!("{}", 0.5 * h)],
            vec![
                SolidBc {
                    id: 1,
                    boundary: 5,
                    kind: SolidBcKind::PrescribedDisplacement,
                    values: ["0".into(), "0".into(), "0".into()],
                    mask: [false, false, true],
                    selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 2,
                    boundary: 6, // z = H annular cap
                    kind: SolidBcKind::BoundaryLoad,
                    values: ["0".into(), "0".into(), format!("{sigma_z}")],
                    mask: [false, false, true],
                    selection: None,
                    named_selection_id: None,
                },
            ],
        );
        let params_a = p_ax.param_map();
        let feats_a = resolve_features(&p_ax, &params_a).unwrap();
        let mesh_a = std::sync::Arc::new(generate_mesh(&p_ax, &params_a).unwrap());
        let (field_a, stats_a, _) = solve_case(&p_ax, &params_a, &mesh_a, &feats_a, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats_a.converged);
        let case_a = crate::fem::CaseSolution {
            case_label: "axi_axial".into(),
            step_index: None,
            step_label: None,
            param_value: None,
            param_values: Vec::new(),
            physics: p_ax.physics.kind,
            mesh: std::sync::Arc::clone(&mesh_a),
            features: std::sync::Arc::new(feats_a),
            result: field_a,
            stats: stats_a,
            convergence: vec![],
        };
        let defs_a = vec![DerivedValueDef {
            id: "fz".into(),
            name: "F_top".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(6),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        }];
        let evals_a = evaluate_derived_values(&defs_a, &p_ax, &params_a, &case_a);
        let fz_exact = sigma_z * std::f64::consts::PI * (r_o * r_o - r_i * r_i);
        let fz_fem = evals_a[0].value.unwrap();
        assert!((fz_fem - fz_exact).abs() / fz_exact < 1e-3, "Fz={fz_fem}, exact={fz_exact}");
    }

    #[test]
    fn axisymmetric_virtual_y_faces_zero_axis_robin_joule_and_staggered_y_guards() {
        use crate::model::{CurrentBc, CurrentBcKind, DerivedValueDef, DerivedValueKind, HeatBc, HeatBcKind};
        use crate::results::evaluate_derived_values;

        let cancel = AtomicBool::new(false);

        // 1. Virtual ±Y face convection (boundaries 3 & 4) must be ignored in axisymmetric HeatTransfer
        let mut p_base = make_slab_project(
            SolidFormulation::default(),
            "0.04",
            "0.005",
            "0.04",
            ["0.04", "0.0025", "0.02"],
            vec![],
        );
        p_base.physics.kind = PhysicsKind::HeatTransfer;
        p_base.physics.heat.axisymmetric = true;
        p_base.physics.heat.domain_sources.clear();
        p_base.materials[0].k = "50".into();
        p_base.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: 1, selection: None, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "300".into(), named_selection_id: None },
            HeatBc { id: 2, boundary: 2, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "300".into(), named_selection_id: None },
        ];
        let params_b = p_base.param_map();
        let feats_b = resolve_features(&p_base, &params_b).unwrap();
        let mesh_b = std::sync::Arc::new(generate_mesh(&p_base, &params_b).unwrap());
        let (f_clean, s_clean, _) = solve_case(&p_base, &params_b, &mesh_b, &feats_b, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_clean.converged);

        let mut p_yconv = p_base.clone();
        p_yconv.physics.heat.boundaries.push(HeatBc {
            id: 3, boundary: 3, selection: None, kind: HeatBcKind::Convection, value: "0".into(), h: "5000".into(), t_inf: "200".into(),
            named_selection_id: None,
        });
        p_yconv.physics.heat.boundaries.push(HeatBc {
            id: 4, boundary: 4, selection: None, kind: HeatBcKind::Convection, value: "0".into(), h: "5000".into(), t_inf: "200".into(),
            named_selection_id: None,
        });
        let (f_yconv, s_yconv, _) = solve_case(&p_yconv, &params_b, &mesh_b, &feats_b, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_yconv.converged);
        let max_diff = f_clean.values.iter().zip(&f_yconv.values).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-9, "Virtual ±Y convection leaked into axisymmetric solve: max_diff={max_diff}");

        // 2. Convection solely on r = 0 axis (boundary 1 at X = 0) has zero measure and must fail constraint check
        let mut p_axis = make_slab_project(
            SolidFormulation::default(),
            "0.04",
            "0.005",
            "0.04",
            ["0.02", "0.0025", "0.02"],
            vec![],
        );
        p_axis.physics.kind = PhysicsKind::HeatTransfer;
        p_axis.physics.heat.axisymmetric = true;
        p_axis.physics.heat.domain_sources.clear();
        p_axis.physics.heat.boundaries = vec![HeatBc {
            id: 1, boundary: 1, selection: None, kind: HeatBcKind::Convection, value: "0".into(), h: "100".into(), t_inf: "300".into(),
            named_selection_id: None,
        }];
        let params_ax = p_axis.param_map();
        let feats_ax = resolve_features(&p_axis, &params_ax).unwrap();
        let mesh_ax = std::sync::Arc::new(generate_mesh(&p_axis, &params_ax).unwrap());
        assert!(
            solve_case(&p_axis, &params_ax, &mesh_ax, &feats_ax, &cancel, &mut |_, _, _| {}).is_err(),
            "Zero-measure r=0 convection must not satisfy steady thermal constraint check"
        );

        // 3. Axisymmetric JouleHeating radial potential V(r) matches logarithmic analytical solution
        let mut p_joule = p_base.clone();
        p_joule.physics.kind = PhysicsKind::JouleHeating;
        p_joule.materials[0].sigma = "1.0e4".into();
        p_joule.physics.current.domain_sources.clear();
        p_joule.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Potential, value: "10".into(), named_selection_id: None },
            CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        ];
        let (f_j, s_j, _) = solve_case(&p_joule, &params_b, &mesh_b, &feats_b, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(s_j.converged);
        let v_field = f_j.secondary_values.as_deref().expect("JouleHeating must produce electric potential");
        let ln_ratio = (0.06_f64 / 0.02_f64).ln();
        let max_v_err = mesh_b.nodes.iter().enumerate().map(|(i, pos)| {
            let v_exact = 10.0 * (0.06 / pos[0]).ln() / ln_ratio;
            (v_field[i] - v_exact).abs()
        }).fold(0.0_f64, f64::max);
        assert!(max_v_err < 0.15, "Axisymmetric JouleHeating V(r) max error = {max_v_err} V");

        // 4. Multi-domain mesh with mismatched Y extents must be rejected by axisymmetric derived values
        let mut p_multi = p_base.clone();
        p_multi.geometry_finalization = crate::model::GeometryFinalization::FormAssembly;
        p_multi.geometry.push(GeometryFeature {
            name: "偏移域".into(),
            material: 0,
            kind: crate::model::GeometryKind::Box {
                width: "0.04".into(),
                depth: "0.005".into(),
                height: "0.04".into(),
            },
            position: ["0.04".into(), "0.0075".into(), "0.08".into()],
        });
        let params_m = p_multi.param_map();
        let feats_m = resolve_features(&p_multi, &params_m).unwrap();
        let mesh_m = std::sync::Arc::new(generate_mesh(&p_multi, &params_m).unwrap());
        let dummy_field = crate::fem::FieldResult::from_values(vec![300.0; mesh_m.nodes.len()], PhysicsKind::HeatTransfer).unwrap();
        let case_m = crate::fem::CaseSolution {
            case_label: "staggered_y".into(),
            step_index: None,
            step_label: None,
            param_value: None,
            param_values: Vec::new(),
            physics: PhysicsKind::HeatTransfer,
            mesh: std::sync::Arc::clone(&mesh_m),
            features: std::sync::Arc::new(feats_m),
            result: dummy_field,
            stats: s_clean,
            convergence: vec![],
        };
        let eval_m = evaluate_derived_values(
            &[DerivedValueDef {
                id: "v".into(), name: "V".into(), kind: DerivedValueKind::VolumeIntegral, domain: Some(0), boundary: None, point: ["0".into(), "0".into(), "0".into()],
                expression: None,
                custom_unit: String::default(),
                filter_enabled: false,
                filter_expr: String::default(),
            }],
            &p_multi,
            &params_m,
            &case_m,
        );
        assert!(eval_m[0].value.is_none());
        assert!(eval_m[0].message.as_deref().unwrap_or("").contains("拉伸区间不一致"));

        // 5. Virtual ±Y structural load/constraint (boundary 3) must be ignored in Axisymmetric2D
        let mut p_s_clean = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.03",
            "0.004",
            "0.04",
            ["0.035", "0.002", "0.02"],
            vec![
                SolidBc {
                    id: 1, boundary: 5, kind: SolidBcKind::PrescribedDisplacement,
                    values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None,
                    named_selection_id: None,
                },
                SolidBc {
                    id: 2, boundary: 1, kind: SolidBcKind::BoundaryLoad,
                    values: ["1.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None,
                    named_selection_id: None,
                },
            ],
        );
        let params_s = p_s_clean.param_map();
        let feats_s = resolve_features(&p_s_clean, &params_s).unwrap();
        let mesh_s = std::sync::Arc::new(generate_mesh(&p_s_clean, &params_s).unwrap());
        let (fs_clean, ss_clean, _) = solve_case(&p_s_clean, &params_s, &mesh_s, &feats_s, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(ss_clean.converged);

        p_s_clean.physics.solid.boundaries.push(SolidBc {
            id: 3, boundary: 3, kind: SolidBcKind::BoundaryLoad,
            values: ["5.0e8".into(), "0".into(), "5.0e8".into()], mask: [true, false, true], selection: None,
            named_selection_id: None,
        });
        let (fs_y, ss_y, _) = solve_case(&p_s_clean, &params_s, &mesh_s, &feats_s, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(ss_y.converged);
        let max_u_diff = fs_clean.values.iter().zip(&fs_y.values).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(max_u_diff < 1e-12, "Virtual ±Y structural load leaked into Axisymmetric2D solve: max_u_diff={max_u_diff}");
    }

    #[test]
    fn axisymmetric_electro_thermal_stress_three_way_coupling_converges() {
        use crate::model::{CurrentBc, CurrentBcKind, HeatBc, HeatBcKind};

        // Hollow cylinder: r in [0.02, 0.06], y in [0, 0.005], z in [0, 0.04].
        // V(r_in)=10 V, V(r_out)=0 V -> Joule heating Q_J = sigma |grad V|^2 raises T > 300 K
        // -> radial thermal expansion u_r > 0 with u_y = 0 and nonzero von Mises stress.
        let mut p = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.04",
            "0.005",
            "0.04",
            ["0.04", "0.0025", "0.02"],
            vec![SolidBc {
                id: 1,
                boundary: 5,
                kind: SolidBcKind::Roller,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [false, false, true],
                selection: None,
                named_selection_id: None,
            }],
        );
        p.physics.kind = PhysicsKind::ElectroThermalStress;
        p.physics.solid.ref_temperature = "300".into();
        p.materials[0].sigma = "1e4".into();
        p.materials[0].k = "50".into();
        p.materials[0].rho = "7850".into();
        p.materials[0].cp = "500".into();
        p.materials[0].thermal_expansion = "1.2e-5".into();
        p.physics.current.domain_sources.clear();
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Potential, value: "10".into(), named_selection_id: None },
            CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        ];
        p.physics.heat.domain_sources.clear();
        p.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: 2,
                selection: None,
                kind: HeatBcKind::Temperature,
                value: "300".into(),
                h: "10".into(),
                t_inf: "300".into(),
                named_selection_id: None,
            },
        ];

        let params = p.param_map();
        let feats = resolve_features(&p, &params).unwrap();
        let mesh = std::sync::Arc::new(generate_mesh(&p, &params).unwrap());
        let cancel = AtomicBool::new(false);

        // 1. Steady-state 3-way axisymmetric coupling
        let (field, stats, _) = solve_case(&p, &params, &mesh, &feats, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        let pot = field.secondary_values.as_deref().expect("must produce electric potential");
        let temp = field.temperature.as_deref().expect("must produce temperature");
        let disp = field.displacement.as_deref().expect("must produce displacement");
        let vm = field.von_mises.as_deref().expect("must produce von Mises stress");

        let ln_ratio = (0.06_f64 / 0.02_f64).ln();
        let max_v_err = mesh.nodes.iter().enumerate().map(|(i, pos)| {
            let v_exact = 10.0 * (0.06 / pos[0]).ln() / ln_ratio;
            (pot[i] - v_exact).abs()
        }).fold(0.0_f64, f64::max);
        assert!(max_v_err < 0.15, "Axisymmetric ETS potential max error = {max_v_err}");

        let t_max = temp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(t_max > 300.5, "Joule heating must elevate temperature above 300 K, got t_max={t_max}");
        let max_ur = disp.iter().map(|u| u[0]).fold(0.0_f64, f64::max);
        let max_uy = disp.iter().map(|u| u[1].abs()).fold(0.0_f64, f64::max);
        let max_vm = vm.iter().copied().fold(0.0_f64, f64::max);
        assert!(max_ur > 1e-8, "Thermal expansion must produce positive radial displacement, got {max_ur}");
        assert!(max_uy < 1e-15, "Axisymmetric u_y must be zero, got {max_uy}");
        assert!(max_vm > 1e3 && vm.iter().all(|v| v.is_finite()), "Steady ETS von_mises must be positive, got {max_vm}");

        // 2. Transient 3-way axisymmetric coupling
        p.study.kind = crate::model::StudyKind::Transient;
        p.study.time_step = "5".into();
        p.study.time_steps = 2;
        let cases = crate::fem::transient::solve_transient_cases(
            &p, &params, &mesh, &feats, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {},
        ).expect("Axisymmetric transient ElectroThermalStress must succeed");
        assert_eq!(cases.len(), 3);
        for c in &cases {
            assert!(c.stats.converged, "Transient ETS step '{}' did not converge", c.case_label);
        }
        let t_first = cases.first().unwrap().result.temperature.as_deref().unwrap()
            .iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let last = cases.last().unwrap();
        let t_last = last.result.temperature.as_deref().unwrap()
            .iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(t_last > t_first, "Transient Joule heating temperature must rise: first={t_first}, last={t_last}");
        let last_ur = last.result.displacement.as_deref().unwrap().iter().map(|u| u[0]).fold(0.0_f64, f64::max);
        let last_vm = last.result.von_mises.as_deref().unwrap().iter().copied().fold(0.0_f64, f64::max);
        assert!(last_ur > 1e-9, "Transient ETS must produce nonzero radial displacement, got {last_ur}");
        assert!(last_vm > 1e2 && last.result.values.iter().all(|v| v.is_finite()), "Transient ETS stress invalid: {last_vm}");
    }

    #[test]
    fn two_d_eigenfrequency_frequency_domain_buckling_and_topology_work() {
        let cancel = AtomicBool::new(false);

        // 1. PlaneStress & PlaneStrain: Eigenfrequency, Frequency Domain, Buckling, SIMP
        let make_cantilever = |form: SolidFormulation| {
            let mut p = make_slab_project(
                form,
                "0.10",
                "0.02",
                "0.005",
                ["0.05", "0.01", "0.0025"],
                vec![
                    SolidBc {
                        id: 1,
                        boundary: 1,
                        kind: SolidBcKind::FixedConstraint,
                        values: ["0".into(), "0".into(), "0".into()],
                        mask: [true, true, true],
                        selection: None,
                        named_selection_id: None,
                    },
                    SolidBc {
                        id: 2,
                        boundary: 2,
                        kind: SolidBcKind::BoundaryLoad,
                        values: ["-1.0e7".into(), "0".into(), "0".into()],
                        mask: [true, false, false],
                        selection: None,
                        named_selection_id: None,
                    },
                ],
            );
            p.materials[0].rho = "7850".into();
            p.study.eigen_modes = 2;
            p.study.buckling_modes = 2;
            p.study.freq_start_hz = "0.1".into();
            p.study.freq_end_hz = "0.1".into();
            p.study.freq_steps = 1;
            p.study.topo_vol_frac = "0.5".into();
            p.study.topo_max_iter = 80;
            p
        };

        let p_ps = make_cantilever(SolidFormulation::PlaneStress);
        let p_pe = make_cantilever(SolidFormulation::PlaneStrain);
        let params_ps = p_ps.param_map();
        let feats_ps = resolve_features(&p_ps, &params_ps).unwrap();
        let mesh_ps = std::sync::Arc::new(generate_mesh(&p_ps, &params_ps).unwrap());

        // 1a. PlaneStress vs PlaneStrain Eigenfrequency
        let eig_ps = crate::fem::solid::solve_eigenfrequency_cases(
            &p_ps, &params_ps, &mesh_ps, &feats_ps, &cancel, |_, _, _| {},
        ).expect("PlaneStress eigenfrequency must succeed");
        let eig_pe = crate::fem::solid::solve_eigenfrequency_cases(
            &p_pe, &params_ps, &mesh_ps, &feats_ps, &cancel, |_, _, _| {},
        ).expect("PlaneStrain eigenfrequency must succeed");
        assert_eq!(eig_ps.len(), 2);
        assert_eq!(eig_pe.len(), 2);
        assert!(eig_ps[0].stats.converged && eig_pe[0].stats.converged);
        let f1_ps = eig_ps[0].param_value.unwrap_or(0.0);
        let f2_ps = eig_ps[1].param_value.unwrap_or(0.0);
        let f1_pe = eig_pe[0].param_value.unwrap_or(0.0);
        assert!(f1_ps > 10.0 && f2_ps >= f1_ps, "PlaneStress f1={f1_ps}, f2={f2_ps}");
        assert!(f1_pe > f1_ps, "PlaneStrain must be stiffer than PlaneStress: f1_pe={f1_pe}, f1_ps={f1_ps}");
        let max_uz_eig = eig_ps[0].result.displacement.as_deref().unwrap()
            .iter().map(|u| u[2].abs()).fold(0.0_f64, f64::max);
        assert!(max_uz_eig < 1e-12, "PlaneStress eigenmode u_z must be zero, got {max_uz_eig}");

        // 1b. PlaneStress & PlaneStrain Frequency Domain static limit vs Static solve
        for (lbl, proj) in [("PlaneStress", &p_ps), ("PlaneStrain", &p_pe)] {
            let (stat, st_s, _) = solve_case(proj, &params_ps, &mesh_ps, &feats_ps, &cancel, &mut |_, _, _| {}).unwrap();
            assert!(st_s.converged);
            let freq = crate::fem::freq::solve_frequency_domain_cases(
                proj, &params_ps, &mesh_ps, &feats_ps, &cancel, |_, _, _| {},
            ).expect("Planar frequency domain must succeed");
            assert_eq!(freq.len(), 1);
            assert!(freq[0].stats.converged, "{lbl} frequency domain did not converge");
            let stat_max = stat.values.iter().copied().fold(0.0_f64, f64::max);
            let freq_max = freq[0].result.values.iter().copied().fold(0.0_f64, f64::max);
            assert!(
                (freq_max - stat_max).abs() / stat_max.max(1e-30) < 0.02,
                "{lbl} freq static limit mismatch: stat={stat_max}, freq={freq_max}"
            );
        }

        // 1c. PlaneStress & PlaneStrain Linear Buckling (eigenpair residual proves non-transposed mode shape)
        for (lbl, proj) in [("PlaneStress", &p_ps), ("PlaneStrain", &p_pe)] {
            let buck = crate::fem::buckling::solve_linear_buckling_cases(
                proj, &params_ps, &mesh_ps, &feats_ps, &cancel, |_, _, _| {},
            ).expect("Planar linear buckling must succeed");
            assert!(!buck.is_empty());
            assert!(buck[0].stats.converged, "{lbl} buckling did not converge");
            let lam = buck[0].param_value.unwrap_or(0.0);
            assert!(lam.is_finite() && lam > 0.0, "{lbl} buckling factor invalid: {lam}");
            assert!(
                buck[0].stats.final_rel_residual < 2e-2,
                "{lbl} buckling eigenpair residual too large (possible eigenvector mismatch): {}",
                buck[0].stats.final_rel_residual
            );
        }

        // 1d. PlaneStrain thermal free-expansion guard: nonzero compressive σ_zz with zero in-plane stress
        //     must NOT trigger spurious in-plane buckling.
        let mut p_pe_th = make_slab_project(
            SolidFormulation::PlaneStrain,
            "0.10",
            "0.04",
            "0.01",
            ["0.05", "0.02", "0.005"],
            vec![
                SolidBc { id: 1, boundary: 1, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 3, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
            ],
        );
        p_pe_th.physics.kind = PhysicsKind::ThermalStress;
        p_pe_th.physics.solid.ref_temperature = "300".into();
        p_pe_th.materials[0].thermal_expansion = "1.2e-5".into();
        p_pe_th.physics.heat.domain_sources.clear();
        p_pe_th.physics.heat.boundaries = vec![crate::model::HeatBc {
            id: 1, boundary: 1, selection: None, kind: crate::model::HeatBcKind::Temperature,
            value: "400".into(), h: "0".into(), t_inf: "300".into(),
            named_selection_id: None,
        }];
        let params_th = p_pe_th.param_map();
        let feats_th = resolve_features(&p_pe_th, &params_th).unwrap();
        let mesh_th = std::sync::Arc::new(generate_mesh(&p_pe_th, &params_th).unwrap());
        match crate::fem::buckling::solve_linear_buckling_cases(
            &p_pe_th, &params_th, &mesh_th, &feats_th, &cancel, |_, _, _| {},
        ) {
            Ok(modes) => {
                let lam = modes[0].param_value.unwrap_or(0.0);
                assert!(
                    lam > 1e7,
                    "PlaneStrain free thermal expansion must not buckle physically from σ_zz (got λ={lam})"
                );
            }
            Err(err) => {
                assert!(
                    err.contains("预应力场为零") || err.contains("未检测到正向压缩屈曲模态"),
                    "Unexpected error from PlaneStrain thermal buckling guard: {err}"
                );
            }
        }

        // 1e. PlaneStress & PlaneStrain SIMP Topology Optimization (compliance reduction + non-uniform density)
        for (lbl, proj) in [("PlaneStress", &p_ps), ("PlaneStrain", &p_pe)] {
            let mut p_t = proj.clone();
            // Bending tip load drives distinct topology evolution
            p_t.physics.solid.boundaries[1].values = ["0".into(), "-1.0e7".into(), "0".into()];
            p_t.physics.solid.boundaries[1].mask = [false, true, false];
            let mut last_vf = 0.0;
            let topo = crate::fem::topology::solve_topology_optimization(
                &p_t, &params_ps, &mesh_ps, &feats_ps, &cancel, |_, _, _, vf, _| { last_vf = vf; },
            ).expect("Planar topology optimization must succeed");
            assert_eq!(topo.len(), 1);
            assert!(topo[0].stats.converged, "{lbl} SIMP did not converge");
            let c_first = topo[0].convergence.first().unwrap().residual;
            let c_final = topo[0].param_value.expect("SIMP must report final compliance");
            assert!(c_final < c_first, "{lbl} SIMP final compliance must decrease: first={c_first}, final={c_final}");
            assert!((last_vf - 0.5).abs() < 0.02, "{lbl} SIMP final_vf={last_vf} deviates from 0.5");
            let rho = topo[0].result.topology_density.as_deref().expect("must emit topology density");
            let r_min = rho.iter().copied().fold(f64::INFINITY, f64::min);
            let r_max = rho.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(r_max - r_min > 0.05, "{lbl} SIMP density must evolve non-uniformly: [{r_min}, {r_max}]");
            let max_uz = topo[0].result.displacement.as_deref().unwrap()
                .iter().map(|u| u[2].abs()).fold(0.0_f64, f64::max);
            assert!(max_uz < 1e-15, "{lbl} topology u_z must be zero, got {max_uz}");
        }

        // 2. Axisymmetric2D: Eigenfrequency (thickness invariance!), Frequency Domain, Buckling, SIMP
        let make_axi = |ty: &str, y_mid: &str| {
            let mut p = make_slab_project(
                SolidFormulation::Axisymmetric2D,
                "0.015",
                ty,
                "0.06",
                ["0.0375", y_mid, "0.03"],
                vec![
                    SolidBc {
                        id: 1,
                        boundary: 5,
                        kind: SolidBcKind::FixedConstraint,
                        values: ["0".into(), "0".into(), "0".into()],
                        mask: [true, true, true],
                        selection: None,
                        named_selection_id: None,
                    },
                    SolidBc {
                        id: 2,
                        boundary: 6,
                        kind: SolidBcKind::BoundaryLoad,
                        values: ["0".into(), "0".into(), "-1.0e7".into()],
                        mask: [false, false, true],
                        selection: None,
                        named_selection_id: None,
                    },
                ],
            );
            p.materials[0].rho = "7850".into();
            p.study.eigen_modes = 4;
            p.study.buckling_modes = 1;
            p.study.freq_start_hz = "0.1".into();
            p.study.freq_end_hz = "0.1".into();
            p.study.freq_steps = 1;
            p.study.topo_vol_frac = "0.5".into();
            p.study.topo_max_iter = 80;
            p
        };

        let p_axi = make_axi("0.004", "0.002");
        let params_axi = p_axi.param_map();
        let feats_axi = resolve_features(&p_axi, &params_axi).unwrap();
        let mesh_axi = std::sync::Arc::new(generate_mesh(&p_axi, &params_axi).unwrap());

        // 2a. Axisymmetric2D Eigenfrequency: compare thin (t_y=0.004) vs thick (t_y=0.04) slab
        //     to verify virtual-extrusion modes are completely eliminated.
        let eig_thin = crate::fem::solid::solve_eigenfrequency_cases(
            &p_axi, &params_axi, &mesh_axi, &feats_axi, &cancel, |_, _, _| {},
        ).expect("Axisymmetric2D thin eigenfrequency must succeed");
        let p_axi_thick = make_axi("0.04", "0.02");
        let params_thick = p_axi_thick.param_map();
        let feats_thick = resolve_features(&p_axi_thick, &params_thick).unwrap();
        let mesh_thick = std::sync::Arc::new(generate_mesh(&p_axi_thick, &params_thick).unwrap());
        let eig_thick = crate::fem::solid::solve_eigenfrequency_cases(
            &p_axi_thick, &params_thick, &mesh_thick, &feats_thick, &cancel, |_, _, _| {},
        ).expect("Axisymmetric2D thick eigenfrequency must succeed");

        assert_eq!(eig_thin.len(), 4);
        assert_eq!(eig_thick.len(), 4);
        for m in 0..4 {
            assert!(eig_thin[m].stats.converged && eig_thick[m].stats.converged);
            let f_thin = eig_thin[m].param_value.unwrap_or(0.0);
            let f_thick = eig_thick[m].param_value.unwrap_or(0.0);
            assert!(
                (f_thick - f_thin).abs() / f_thin.max(1.0) < 0.02,
                "Mode {} frequency must not depend on virtual Y thickness: thin={f_thin}, thick={f_thick}",
                m + 1
            );
            let max_uy = eig_thick[m].result.displacement.as_deref().unwrap()
                .iter().map(|u| u[1].abs()).fold(0.0_f64, f64::max);
            assert!(max_uy < 1e-12, "Axisymmetric2D eigenmode u_y must be zero, got {max_uy}");
        }

        // 2b. Axisymmetric2D Frequency Domain static limit
        let (stat_axi, st_axi, _) = solve_case(&p_axi, &params_axi, &mesh_axi, &feats_axi, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(st_axi.converged);
        let freq_axi = crate::fem::freq::solve_frequency_domain_cases(
            &p_axi, &params_axi, &mesh_axi, &feats_axi, &cancel, |_, _, _| {},
        ).expect("Axisymmetric2D frequency domain must succeed");
        assert_eq!(freq_axi.len(), 1);
        assert!(freq_axi[0].stats.converged);
        let sa_max = stat_axi.values.iter().copied().fold(0.0_f64, f64::max);
        let fa_max = freq_axi[0].result.values.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            (fa_max - sa_max).abs() / sa_max.max(1e-30) < 0.02,
            "Axisymmetric2D freq static limit mismatch: stat={sa_max}, freq={fa_max}"
        );

        // 2c. Axisymmetric2D Linear Buckling
        let buck_axi = crate::fem::buckling::solve_linear_buckling_cases(
            &p_axi, &params_axi, &mesh_axi, &feats_axi, &cancel, |_, _, _| {},
        ).expect("Axisymmetric2D linear buckling must succeed");
        assert!(!buck_axi.is_empty());
        assert!(buck_axi[0].stats.converged);
        let lam_axi = buck_axi[0].param_value.unwrap_or(0.0);
        assert!(lam_axi.is_finite() && lam_axi > 0.0, "Axisymmetric2D buckling factor invalid: {lam_axi}");
        assert!(
            buck_axi[0].stats.final_rel_residual < 2e-2,
            "Axisymmetric2D buckling eigenpair residual too large: {}",
            buck_axi[0].stats.final_rel_residual
        );

        // 2d. Axisymmetric2D SIMP Topology Optimization (radial load drives compliance reduction)
        let mut p_axi_t = p_axi.clone();
        p_axi_t.physics.solid.boundaries[1].values = ["1.0e7".into(), "0".into(), "0".into()];
        p_axi_t.physics.solid.boundaries[1].mask = [true, false, false];
        let mut axi_last_vf = 0.0;
        let topo_axi = crate::fem::topology::solve_topology_optimization(
            &p_axi_t, &params_axi, &mesh_axi, &feats_axi, &cancel, |_, _, _, vf, _| { axi_last_vf = vf; },
        ).expect("Axisymmetric2D topology optimization must succeed");
        assert_eq!(topo_axi.len(), 1);
        assert!(topo_axi[0].stats.converged, "Axisymmetric2D SIMP did not converge");
        let c_first = topo_axi[0].convergence.first().unwrap().residual;
        let c_final = topo_axi[0].param_value.expect("Axisymmetric2D SIMP must report final compliance");
        assert!(c_final < c_first, "Axisymmetric2D SIMP final compliance must decrease: first={c_first}, final={c_final}");
        assert!((axi_last_vf - 0.5).abs() < 0.02, "Axisymmetric2D SIMP final_vf={axi_last_vf} deviates from 0.5");
        let rho_axi = topo_axi[0].result.topology_density.as_deref().expect("must emit topology density");
        let r_min = rho_axi.iter().copied().fold(f64::INFINITY, f64::min);
        let r_max = rho_axi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(r_max - r_min > 0.05, "Axisymmetric2D SIMP density must evolve non-uniformly: [{r_min}, {r_max}]");
        let max_uy_topo = topo_axi[0].result.displacement.as_deref().unwrap()
            .iter().map(|u| u[1].abs()).fold(0.0_f64, f64::max);
        assert!(max_uy_topo < 1e-15, "Axisymmetric2D topology u_y must be zero, got {max_uy_topo}");
    }

    #[test]
    fn axisymmetric_kg_unit_tet_and_thick_slab_extrusion_invariance() {
        use super::{append_axisymmetric_geometric_stiffness, ExtrusionReduction};
        use glam::DVec3;
        use std::f64::consts::TAU;

        // 1. Direct unit test of append_axisymmetric_geometric_stiffness (2πr weight + hoop σ_θθ term)
        let pts = [
            DVec3::new(0.02, 0.0, 0.0),
            DVec3::new(0.04, 0.0, 0.0),
            DVec3::new(0.02, 0.01, 0.0),
            DVec3::new(0.02, 0.0, 0.03),
        ];
        let (vol, grads) = crate::fem::tet_shape_grads(pts).unwrap();
        let tet = [0u32, 1, 2, 3];
        let s = [1.0e6, 2.5e6, -3.0e6, 0.0, 0.0, 0.5e6]; // [srr, stt, szz, 0, 0, srz]
        let mut trips = Vec::new();
        let mut max_abs = 0.0;
        append_axisymmetric_geometric_stiffness(pts, &grads, vol, tet, s, &mut trips, &mut max_abs);
        assert!(max_abs > 0.0);

        let r_c = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) * 0.25;
        let axi_vol = TAU * r_c * vol;
        let lookup = |r: u32, c: u32| -> f64 {
            trips.iter().filter(|&&(rr, cc, _)| rr == r && cc == c).map(|&(_, _, v)| v).sum()
        };
        // Check (a=0, b=0): u_z entry must equal exact 2π r_c V * (g_r * sr + g_z * sz),
        // and u_r entry must exceed u_z entry by exact positive hoop integral ∫ (2π/r) σ_θθ N_0^2 dV.
        let g0 = grads[0];
        let expected_gz = axi_vol * (g0.x * (s[0] * g0.x + s[5] * g0.z) + g0.z * (s[5] * g0.x + s[2] * g0.z));
        let got_gz = lookup(2, 2);
        let got_gr = lookup(0, 0);
        assert!((got_gz - expected_gz).abs() / expected_gz.abs().max(1.0) < 1e-12, "got_gz={got_gz}, expected={expected_gz}");
        let mut expected_hoop = 0.0;
        for n_vals in &super::TET_GAUSS4_N {
            let r_q = n_vals[0] * pts[0].x + n_vals[1] * pts[1].x + n_vals[2] * pts[2].x + n_vals[3] * pts[3].x;
            expected_hoop += (TAU * (vol * 0.25) / r_q) * s[1] * n_vals[0] * n_vals[0];
        }
        assert!(expected_hoop > 0.0);
        assert!(
            ((got_gr - got_gz) - expected_hoop).abs() / expected_hoop < 1e-12,
            "hoop diff={}, expected={expected_hoop}",
            got_gr - got_gz
        );
        // Out-of-plane u_y DOF (index 1) must have zero geometric stiffness
        assert_eq!(lookup(1, 1), 0.0);

        // 2. Thick-slab PlaneStrain buckling & frequency-domain invariance (t_z = 0.005 vs 0.40 m)
        let cancel = AtomicBool::new(false);
        let make_thick = |tz: &str, z_mid: &str| {
            let mut p = make_slab_project(
                SolidFormulation::PlaneStrain,
                "0.10",
                "0.02",
                tz,
                ["0.05", "0.01", z_mid],
                vec![
                    SolidBc { id: 1, boundary: 1, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
                    SolidBc { id: 2, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["-1.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                ],
            );
            p.materials[0].rho = "7850".into();
            p.study.buckling_modes = 2;
            p.study.freq_start_hz = "100".into();
            p.study.freq_end_hz = "100".into();
            p.study.freq_steps = 1;
            p
        };
        let p_thin = make_thick("0.005", "0.0025");
        let pr1 = p_thin.param_map();
        let f1 = resolve_features(&p_thin, &pr1).unwrap();
        let m1 = generate_mesh(&p_thin, &pr1).unwrap();
        // Scale virtual Z by 80x (t_z = 0.005 -> 0.40 m) with identical XY discretization
        // to isolate pure virtual-thickness invariance from mesh-density changes.
        let mut m2_data = (*m1).clone();
        for node in &mut m2_data.nodes {
            node[2] *= 80.0;
        }
        let m2 = std::sync::Arc::new(m2_data);

        let b_thin = crate::fem::buckling::solve_linear_buckling_cases(&p_thin, &pr1, &m1, &f1, &cancel, |_, _, _| {}).unwrap();
        let b_thick = crate::fem::buckling::solve_linear_buckling_cases(&p_thin, &pr1, &m2, &f1, &cancel, |_, _, _| {}).unwrap();
        assert_eq!(b_thin.len(), 2);
        assert_eq!(b_thick.len(), 2);
        for k in 0..2 {
            let l1 = b_thin[k].param_value.unwrap();
            let l2 = b_thick[k].param_value.unwrap();
            assert!((l2 - l1).abs() / l1.max(1.0) < 0.02, "Mode {} buckling factor leaked thickness: thin={l1}, thick={l2}", k + 1);
        }

        let fr_thin = crate::fem::freq::solve_frequency_domain_cases(&p_thin, &pr1, &m1, &f1, &cancel, |_, _, _| {}).unwrap();
        let fr_thick = crate::fem::freq::solve_frequency_domain_cases(&p_thin, &pr1, &m2, &f1, &cancel, |_, _, _| {}).unwrap();
        let u1 = fr_thin[0].result.values.iter().copied().fold(0.0_f64, f64::max);
        let u2 = fr_thick[0].result.values.iter().copied().fold(0.0_f64, f64::max);
        assert!((u2 - u1).abs() / u1.max(1e-30) < 0.02, "Frequency domain response leaked thickness: thin={u1}, thick={u2}");

        // 3. Unstructured mesh with an unmatched interior node must be rejected by ExtrusionReduction::build
        assert!(ExtrusionReduction::build(SolidFormulation::PlaneStrain, &m1).unwrap().is_some());
        let mut bad_mesh = (*m1).clone();
        let new_idx = bad_mesh.nodes.len() as u32;
        bad_mesh.nodes.push([0.0371, 0.0073, 0.0025]); // unmatched interior node
        bad_mesh.tets.push([0, 1, 2, new_idx]);
        bad_mesh.tet_domain.push(0);
        let err = ExtrusionReduction::build(SolidFormulation::PlaneStrain, &bad_mesh).unwrap_err();
        assert!(err.contains("未配对节点"), "Expected unmatched-node error, got: {err}");
    }

    #[test]
    fn two_d_and_axisymmetric_j2_elastoplasticity_benchmarks() {
        use crate::model::{DerivedValueDef, DerivedValueKind};
        use crate::results::evaluate_derived_values;

        let cancel = AtomicBool::new(false);
        let e = 200.0e9_f64;
        let nu = 0.3_f64;
        let sy = 250.0e6_f64;
        let h = 20.0e9_f64;
        let lx = 0.10_f64;
        let ly = 0.04_f64;
        let sigma_x = 350.0e6_f64;

        // 1. PlaneStress uniaxial tension: exact analytical isotropic hardening solution
        let mut p_ps = make_slab_project(
            SolidFormulation::PlaneStress,
            "0.10",
            "0.04",
            "0.01",
            ["0.05", "0.02", "0.005"],
            vec![
                SolidBc { id: 1, boundary: 1, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 3, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
                SolidBc { id: 3, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["3.5e8".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
            ],
        );
        p_ps.materials[0].yield_stress = "2.5e8".into();
        p_ps.materials[0].hardening_modulus = "2.0e10".into();
        let params = p_ps.param_map();
        let feats = resolve_features(&p_ps, &params).unwrap();
        let mesh = generate_mesh(&p_ps, &params).unwrap();
        let (res_ps, st_ps, _) = solve_case(&p_ps, &params, &mesh, &feats, &cancel, &mut |_, _, _| {})
            .expect("PlaneStress J2 elastoplasticity must succeed");
        assert!(st_ps.converged, "PlaneStress J2 must converge");

        let ep_exact = (sigma_x - sy) / h; // 5.0e-3
        let ux_exact = (sigma_x / e + ep_exact) * lx;
        let uy_exact = (-nu * sigma_x / e - 0.5 * ep_exact) * ly;

        let disp_ps = res_ps.displacement.as_deref().unwrap();
        let vm_ps = res_ps.von_mises.as_deref().unwrap();
        let ep_ps = res_ps.plastic_strain.as_deref().unwrap();

        let mut ux_end = Vec::new();
        let mut uy_top = Vec::new();
        for (i, pt) in mesh.nodes.iter().enumerate() {
            assert!(disp_ps[i][2].abs() < 1e-15, "PlaneStress J2 u_z must be 0");
            if (pt[0] - lx).abs() < 1e-6 { ux_end.push(disp_ps[i][0]); }
            if (pt[1] - ly).abs() < 1e-6 { uy_top.push(disp_ps[i][1]); }
        }
        let ux_mean = ux_end.iter().sum::<f64>() / ux_end.len() as f64;
        let uy_mean = uy_top.iter().sum::<f64>() / uy_top.len() as f64;
        let vm_mean = vm_ps.iter().sum::<f64>() / vm_ps.len() as f64;
        let ep_mean = ep_ps.iter().sum::<f64>() / ep_ps.len() as f64;

        assert!((ux_mean - ux_exact).abs() / ux_exact < 0.015, "PlaneStress J2 ux={ux_mean:.6e}, exact={ux_exact:.6e}");
        assert!((uy_mean - uy_exact).abs() / uy_exact.abs() < 0.015, "PlaneStress J2 uy={uy_mean:.6e}, exact={uy_exact:.6e}");
        assert!((vm_mean - sigma_x).abs() / sigma_x < 0.015, "PlaneStress J2 vm={vm_mean:.3e}, exact={sigma_x:.3e}");
        assert!((ep_mean - ep_exact).abs() / ep_exact < 0.02, "PlaneStress J2 eq_p={ep_mean:.6e}, exact={ep_exact:.6e}");

        // Derived surface flux MUST reject yielded 2D plastic results rather than computing wrong elastic traction
        let flux_def = vec![DerivedValueDef {
            id: "f_react".into(),
            name: "Reaction".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(2),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        }];
        let ps_case = crate::fem::CaseSolution {
            mesh: mesh.clone(),
            features: std::sync::Arc::new(feats.clone()),
            result: res_ps.clone(),
            stats: st_ps.clone(),
            convergence: Vec::new(),
            param_value: None,
            param_values: Vec::new(),
            physics: p_ps.physics.kind,
            case_label: "ps_j2".into(),
            step_index: None,
            step_label: None,
        };
        let flux_ps = evaluate_derived_values(&flux_def, &p_ps, &params, &ps_case);
        let f_j2 = flux_ps[0].value.expect("Internal J2 elastoplastic surface flux must succeed");
        let f_j2_exact = 350e6 * (0.02 * 0.02); // σ_xx * A = 140,000 N (not elastic 513,600 N)
        assert!(
            (f_j2 - f_j2_exact).abs() / f_j2_exact < 1e-3,
            "Yielded 2D J2 surface flux must match plastic force {f_j2_exact:.2} N, got {f_j2:.2} N"
        );
        // External/unbacked yielded plastic result (missing element_stress_voigt) must still be guarded
        let mut ext_j2_case = ps_case.clone();
        ext_j2_case.result.element_stress_voigt = None;
        let flux_ext_j2 = evaluate_derived_values(&flux_def, &p_ps, &params, &ext_j2_case);
        assert!(
            flux_ext_j2[0].value.is_none() && flux_ext_j2[0].message.is_some(),
            "Unbacked external yielded J2 surface flux must return unsupported message, got: {:?}",
            flux_ext_j2[0]
        );

        // 2. PlaneStrain uniaxial tension under same sigma_x: verify quantitative yield surface & triaxiality
        let mut p_pe = p_ps.clone();
        p_pe.physics.solid.formulation = SolidFormulation::PlaneStrain;
        let (res_pe, st_pe, _) = solve_case(&p_pe, &params, &mesh, &feats, &cancel, &mut |_, _, _| {})
            .expect("PlaneStrain J2 elastoplasticity must succeed");
        assert!(st_pe.converged, "PlaneStrain J2 must converge");
        let ep_pe = res_pe.plastic_strain.as_deref().unwrap();
        let vm_pe = res_pe.von_mises.as_deref().unwrap();
        let ep_pe_mean = ep_pe.iter().sum::<f64>() / ep_pe.len() as f64;
        let vm_pe_mean = vm_pe.iter().sum::<f64>() / vm_pe.len() as f64;
        // Quantitative isotropic hardening consistency: σ_vm == σ_y + H * ε̄_p
        let vm_pe_yield = sy + h * ep_pe_mean;
        assert!(
            (vm_pe_mean - vm_pe_yield).abs() / vm_pe_yield < 0.015,
            "PlaneStrain J2 yield surface violated: vm={vm_pe_mean:.3e} vs sy+H*ep={vm_pe_yield:.3e}"
        );
        // Under plane strain (ε_zz=0, σ_yy=0, σ_xx=350 MPa), σ_zz lies between ν*σ_xx (elastic) and 0.5*σ_xx (fully plastic),
        // so q_pe = sqrt(σ_xx^2 - σ_xx σ_zz + σ_zz^2) lies in [0.866*σ_xx, 0.889*σ_xx] -> eq_p in [2.65e-3, 3.06e-3].
        assert!(
            ep_pe_mean > 2.4e-3 && ep_pe_mean < 3.3e-3,
            "PlaneStrain J2 eq_p={ep_pe_mean:.4e} outside analytical triaxiality bounds [2.4e-3, 3.3e-3]"
        );
        let max_uz_pe = res_pe.displacement.as_deref().unwrap().iter().map(|u| u[2].abs()).fold(0.0_f64, f64::max);
        assert!(max_uz_pe < 1e-15, "PlaneStrain J2 u_z must be 0");

        // 3. Axisymmetric2D thick-walled cylinder: exact Lamé yield pressure p_y bracket + post-yield softening
        // For r_i=0.02, r_o=0.04, ν=0.3, u_z=0: at r_i, σ_rr=-p_i, σ_θθ=(5/3)p_i, σ_zz=0.2*p_i,
        // so q(r_i) = 2.313247 * p_i => initial yield pressure p_y = σ_y / 2.313247 ≈ 108.07 MPa.
        let mut p_axi = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.02",
            "0.004",
            "0.04",
            ["0.03", "0.002", "0.02"],
            vec![
                SolidBc { id: 1, boundary: 5, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 6, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 3, boundary: 1, kind: SolidBcKind::BoundaryLoad, values: ["8.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
            ],
        );
        p_axi.materials[0].yield_stress = "2.5e8".into();
        p_axi.materials[0].hardening_modulus = "2.0e10".into();
        let pr_axi = p_axi.param_map();
        let f_axi = resolve_features(&p_axi, &pr_axi).unwrap();
        let m_axi = generate_mesh(&p_axi, &pr_axi).unwrap();

        // 3a. Below yield pressure (p_i = 80 MPa < p_y ≈ 108 MPa): strictly elastic (eq_p == 0)
        //     and derived surface flux must still succeed (not blocked when plastic_strain is all zero).
        let (res_below, st_below, _) = solve_case(&p_axi, &pr_axi, &m_axi, &f_axi, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(st_below.converged);
        let max_ep_below = res_below.plastic_strain.as_deref().unwrap().iter().copied().fold(0.0_f64, f64::max);
        assert!(max_ep_below < 1e-12, "Below Lamé yield pressure p_y, eq_p must be 0, got {max_ep_below:.3e}");
        let below_case = crate::fem::CaseSolution {
            mesh: m_axi.clone(),
            features: std::sync::Arc::new(f_axi.clone()),
            result: res_below,
            stats: st_below,
            convergence: Vec::new(),
            param_value: None,
            param_values: Vec::new(),
            physics: p_axi.physics.kind,
            case_label: "axi_below_py".into(),
            step_index: None,
            step_label: None,
        };
        let axi_flux_def = vec![DerivedValueDef {
            id: "f_axi".into(),
            name: "InnerForce".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(1),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        }];
        let flux_below = evaluate_derived_values(&axi_flux_def, &p_axi, &pr_axi, &below_case);
        assert!(flux_below[0].message.is_none(), "Elastic-only J2 solve must allow surface flux: {:?}", flux_below[0]);
        // Below-yield J2 wall force must be negative (compressive) and match a pure-elastic solve on the same mesh
        let f_inner_got = flux_below[0].value.expect("below-yield inner wall force missing");
        assert!(f_inner_got < -1.0e5, "Below-yield inner wall force must be compressive, got {f_inner_got:.3e}");
        // Exact analytical check on linear radial displacement u_r = a*r + b (b != 0) with below-yield J2:
        // σ_rr(R_i) = (λ+2μ)*a + λ*(a + b/R_i), must recover exact 1/R_i (not centroid 1/r_c).
        let (a_lin, b_lin) = (1.0e-4_f64, 2.0e-6_f64);
        let u_lin: Vec<[f64; 3]> = m_axi.nodes.iter().map(|pt| [a_lin * pt[0] + b_lin, 0.0, 0.0]).collect();
        let mut lin_res = below_case.result.clone();
        lin_res.displacement = Some(std::sync::Arc::new(u_lin));
        let lin_case = crate::fem::CaseSolution { result: lin_res, ..below_case.clone() };
        let flux_lin = evaluate_derived_values(&axi_flux_def, &p_axi, &pr_axi, &lin_case);
        let e_mod: f64 = p_axi.materials[0].youngs_modulus.parse().unwrap();
        let nu: f64 = p_axi.materials[0].poisson_ratio.parse().unwrap();
        let lam = e_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = e_mod / (2.0 * (1.0 + nu));
        let sig_rr_ri = (lam + 2.0 * mu) * a_lin + lam * (a_lin + b_lin / 0.02);
        let f_lin_exact = sig_rr_ri * (std::f64::consts::TAU * 0.02 * 0.04);
        let f_lin_got = flux_lin[0].value.expect("linear u_r boundary force missing");
        let f_lin_rel = ((f_lin_got - f_lin_exact) / f_lin_exact).abs();
        assert!(
            f_lin_rel < 1e-10,
            "Axisymmetric2D P1/below-yield J2 wall force must use local 1/R_i, not centroid 1/r_c: got {f_lin_got:.6e}, exact {f_lin_exact:.6e} (rel={f_lin_rel:.3e})"
        );

        // 3b. Above yield pressure (p_i = 220 MPa > p_y): inner wall yields & softens vs elastic reference
        p_axi.physics.solid.boundaries[2].values = ["2.2e8".into(), "0".into(), "0".into()];
        let mut p_axi_el = p_axi.clone();
        p_axi_el.materials[0].yield_stress = "0".into();
        let (res_axi_el, st_axi_el, _) = solve_case(&p_axi_el, &pr_axi, &m_axi, &f_axi, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(st_axi_el.converged);
        let (res_axi_pl, st_axi_pl, _) = solve_case(&p_axi, &pr_axi, &m_axi, &f_axi, &cancel, &mut |_, _, _| {})
            .expect("Axisymmetric2D J2 elastoplasticity must succeed");
        assert!(st_axi_pl.converged, "Axisymmetric2D J2 must converge");
        let disp_el = res_axi_el.displacement.as_deref().unwrap();
        let disp_pl = res_axi_pl.displacement.as_deref().unwrap();
        let ep_axi = res_axi_pl.plastic_strain.as_deref().unwrap();

        let (mut ur_el_in, mut ur_pl_in, mut ep_in, mut ep_out) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, pt) in m_axi.nodes.iter().enumerate() {
            assert!(disp_pl[i][1].abs() < 1e-15, "Axisymmetric2D J2 u_y must be 0");
            if (pt[0] - 0.02).abs() < 1e-6 {
                ur_el_in.push(disp_el[i][0]);
                ur_pl_in.push(disp_pl[i][0]);
                ep_in.push(ep_axi[i]);
            }
            if (pt[0] - 0.04).abs() < 1e-6 {
                ep_out.push(ep_axi[i]);
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        assert!(mean(&ep_in) > 1e-4, "Inner wall must yield significantly, got eq_p={}", mean(&ep_in));
        assert!(mean(&ep_in) > mean(&ep_out), "Plastic strain must peak at inner wall: in={}, out={}", mean(&ep_in), mean(&ep_out));
        assert!(mean(&ur_pl_in) > mean(&ur_el_in) * 1.05, "Plastic softening must increase inner radial expansion: pl={}, el={}", mean(&ur_pl_in), mean(&ur_el_in));
        // Yielded Axisymmetric2D J2 must be guarded (volume-averaged stress cannot be extrapolated to radial walls)
        let yielded_axi_case = crate::fem::CaseSolution {
            mesh: m_axi.clone(),
            features: std::sync::Arc::new(f_axi.clone()),
            result: res_axi_pl.clone(),
            stats: st_axi_pl.clone(),
            convergence: Vec::new(),
            param_value: None,
            param_values: Vec::new(),
            physics: p_axi.physics.kind,
            case_label: "axi_yielded".into(),
            step_index: None,
            step_label: None,
        };
        let flux_yielded_axi = evaluate_derived_values(&axi_flux_def, &p_axi, &pr_axi, &yielded_axi_case);
        assert!(
            flux_yielded_axi[0].value.is_none()
                && flux_yielded_axi[0].message.as_deref().unwrap_or("").contains("轴对称弹塑性"),
            "Yielded Axisymmetric2D J2 must be guarded: {:?}",
            flux_yielded_axi[0]
        );
    }

    #[test]
    fn two_d_and_axisymmetric_p2_steady_thermal_eigen_and_freq_benchmarks() {
        use crate::model::{DerivedValueDef, DerivedValueKind, HeatBc, HeatBcKind};
        use crate::results::evaluate_derived_values;

        let cancel = AtomicBool::new(false);
        let e = 200.0e9_f64;
        let nu = 0.3_f64;
        let rho = 7850.0_f64;

        // 1. PlaneStress & PlaneStrain P2 cantilever bending, analytical eigenfrequencies, and frequency domain
        let mut p_beam = make_slab_project(
            SolidFormulation::PlaneStress,
            "0.20",
            "0.02",
            "0.005",
            ["0.10", "0.01", "0.0025"],
            vec![
                SolidBc { id: 1, boundary: 1, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["0".into(), "-1.0e6".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
            ],
        );
        p_beam.materials[0].rho = "7850".into();
        p_beam.study.eigen_modes = 2;
        p_beam.study.freq_start_hz = "0.1".into();
        p_beam.study.freq_end_hz = "0.1".into();
        p_beam.study.freq_steps = 1;
        let pr_b = p_beam.param_map();
        let f_b = resolve_features(&p_beam, &pr_b).unwrap();
        let m_b = generate_mesh(&p_beam, &pr_b).unwrap();
        let (res_p1, st_p1, _) = solve_case(&p_beam, &pr_b, &m_b, &f_b, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(st_p1.converged, "PlaneStress P1 reference must converge");
        p_beam.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        let (res_p2, st_p2, _) = solve_case(&p_beam, &pr_b, &m_b, &f_b, &cancel, &mut |_, _, _| {})
            .expect("PlaneStress P2 cantilever must succeed");
        assert!(st_p2.converged);
        let delta_eb = 4.0 * 1.0e6 * 0.20_f64.powi(3) / (e * 0.02_f64.powi(2));
        let tip_uy = |res: &crate::fem::FieldResult| -> f64 {
            let d = res.displacement.as_deref().unwrap();
            let vals: Vec<f64> = m_b.nodes.iter().enumerate()
                .filter(|(_, pt)| (pt[0] - 0.20).abs() < 1e-6)
                .map(|(i, _)| -d[i][1])
                .collect();
            vals.iter().sum::<f64>() / vals.len() as f64
        };
        let err_p1 = (tip_uy(&res_p1) - delta_eb).abs() / delta_eb;
        let err_p2 = (tip_uy(&res_p2) - delta_eb).abs() / delta_eb;
        assert!(err_p2 < 0.05, "PlaneStress P2 tip deflection error too large: err_p2={err_p2:.3}");
        assert!(err_p2 < err_p1, "PlaneStress P2 must beat P1 shear locking: err_p2={err_p2:.3} vs err_p1={err_p1:.3}");
        let max_uz_beam = res_p2.displacement.as_deref().unwrap().iter().map(|u| u[2].abs()).fold(0.0_f64, f64::max);
        assert!(max_uz_beam < 1e-15, "PlaneStress P2 u_z must be 0");

        // Internal 2D P2 steady surface flux must succeed using exact P2 nodal displacements
        let p2_case = crate::fem::CaseSolution {
            mesh: m_b.clone(),
            features: std::sync::Arc::new(f_b.clone()),
            result: res_p2.clone(),
            stats: st_p2.clone(),
            convergence: Vec::new(),
            param_value: None,
            param_values: Vec::new(),
            physics: p_beam.physics.kind,
            case_label: "ps_p2".into(),
            step_index: None,
            step_label: None,
        };
        let flux_p2_def = vec![DerivedValueDef {
            id: "f_p2".into(),
            name: "TipForce".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(2),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        }];
        let flux_p2 = evaluate_derived_values(&flux_p2_def, &p_beam, &pr_b, &p2_case);
        let f_p2_tip = flux_p2[0].value.expect("Internal 2D P2 surface flux must succeed");
        assert!(
            f_p2_tip.is_finite() && f_p2_tip.abs() < 150.0,
            "Pure-shear tip face normal force on coarse P2 cantilever should be small relative to root bending couple, got {f_p2_tip:.3} N"
        );

        // Analytical 1st cantilever bending frequency: f1 = (1.875104^2 / (2*pi*L^2)) * sqrt(E*H^2 / (12*rho))
        let f1_ps_exact = (1.875104_f64.powi(2) / (2.0 * std::f64::consts::PI * 0.20_f64.powi(2)))
            * (e * 0.02_f64.powi(2) / (12.0 * rho)).sqrt();
        let f1_pe_exact = f1_ps_exact / (1.0 - nu * nu).sqrt();
        let eig_ps = crate::fem::solid::solve_eigenfrequency_cases(&p_beam, &pr_b, &m_b, &f_b, &cancel, |_, _, _| {}).unwrap();
        assert!(eig_ps[0].stats.converged);
        let f1_ps = eig_ps[0].param_value.unwrap();
        assert!((f1_ps - f1_ps_exact).abs() / f1_ps_exact < 0.04, "PlaneStress P2 f1={f1_ps:.2} vs exact={f1_ps_exact:.2}");
        let eig_flux = evaluate_derived_values(&flux_p2_def, &p_beam, &pr_b, &eig_ps[0]);
        assert!(
            eig_flux[0].value.is_none() && eig_flux[0].message.as_deref().unwrap_or("").contains("P2"),
            "P2 eigenfrequency without p2_displacement must be guarded: {:?}",
            eig_flux[0]
        );

        let fr_ps = crate::fem::freq::solve_frequency_domain_cases(&p_beam, &pr_b, &m_b, &f_b, &cancel, |_, _, _| {}).unwrap();
        assert!(fr_ps[0].stats.converged);
        let ps_smax = res_p2.values.iter().copied().fold(0.0_f64, f64::max);
        let ps_fmax = fr_ps[0].result.values.iter().copied().fold(0.0_f64, f64::max);
        assert!((ps_fmax - ps_smax).abs() / ps_smax < 0.01, "PlaneStress P2 freq static limit mismatch: {ps_fmax} vs {ps_smax}");

        // PlaneStrain P2 cantilever eigenfrequency & frequency domain
        let mut p_beam_pe = p_beam.clone();
        p_beam_pe.physics.solid.formulation = SolidFormulation::PlaneStrain;
        let (res_bpe, st_bpe, _) = solve_case(&p_beam_pe, &pr_b, &m_b, &f_b, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(st_bpe.converged);
        let eig_pe = crate::fem::solid::solve_eigenfrequency_cases(&p_beam_pe, &pr_b, &m_b, &f_b, &cancel, |_, _, _| {}).unwrap();
        assert!(eig_pe[0].stats.converged);
        let f1_pe = eig_pe[0].param_value.unwrap();
        assert!((f1_pe - f1_pe_exact).abs() / f1_pe_exact < 0.04, "PlaneStrain P2 f1={f1_pe:.2} vs exact={f1_pe_exact:.2}");
        assert!(f1_pe > f1_ps * 1.03, "PlaneStrain P2 bending stiffness must raise f1: pe={f1_pe:.2} vs ps={f1_ps:.2}");
        let fr_pe = crate::fem::freq::solve_frequency_domain_cases(&p_beam_pe, &pr_b, &m_b, &f_b, &cancel, |_, _, _| {}).unwrap();
        assert!(fr_pe[0].stats.converged);
        let pe_smax = res_bpe.values.iter().copied().fold(0.0_f64, f64::max);
        let pe_fmax = fr_pe[0].result.values.iter().copied().fold(0.0_f64, f64::max);
        assert!((pe_fmax - pe_smax).abs() / pe_smax < 0.01, "PlaneStrain P2 freq static limit mismatch: {pe_fmax} vs {pe_smax}");

        // 2. PlaneStrain P2 uniaxial tension + P2 Thermal Stress (PlaneStress, PlaneStrain, Axisymmetric2D)
        let mut p_pe = make_slab_project(
            SolidFormulation::PlaneStrain,
            "0.10",
            "0.04",
            "0.01",
            ["0.05", "0.02", "0.005"],
            vec![
                SolidBc { id: 1, boundary: 1, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 3, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
                SolidBc { id: 3, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["1.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
            ],
        );
        p_pe.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        let pr_pe = p_pe.param_map();
        let f_pe = resolve_features(&p_pe, &pr_pe).unwrap();
        let m_pe = generate_mesh(&p_pe, &pr_pe).unwrap();
        let (res_pe, st_pe, _) = solve_case(&p_pe, &pr_pe, &m_pe, &f_pe, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(st_pe.converged);
        let ux_pe_exact = (1.0 - nu * nu) * 1.0e7 * 0.10 / e;
        let vm_pe_exact = 1.0e7 * (1.0 - nu + nu * nu).sqrt();
        let d_pe = res_pe.displacement.as_deref().unwrap();
        let max_uz_pe = d_pe.iter().map(|u| u[2].abs()).fold(0.0_f64, f64::max);
        assert!(max_uz_pe < 1e-15, "PlaneStrain P2 u_z must be 0, got {max_uz_pe}");
        let ux_pe: Vec<f64> = m_pe.nodes.iter().enumerate()
            .filter(|(_, pt)| (pt[0] - 0.10).abs() < 1e-6)
            .map(|(i, _)| d_pe[i][0])
            .collect();
        let ux_pe_mean = ux_pe.iter().sum::<f64>() / ux_pe.len() as f64;
        let vm_pe = res_pe.von_mises.as_deref().unwrap();
        let vm_pe_mean = vm_pe.iter().sum::<f64>() / vm_pe.len() as f64;
        assert!((ux_pe_mean - ux_pe_exact).abs() / ux_pe_exact < 1e-3, "PlaneStrain P2 ux mismatch: {ux_pe_mean} vs {ux_pe_exact}");
        assert!((vm_pe_mean - vm_pe_exact).abs() / vm_pe_exact < 1e-3, "PlaneStrain P2 vm mismatch: {vm_pe_mean} vs {vm_pe_exact}");

        // 2b. P2 Thermal Stress: PlaneStress (free expansion: u_x = αΔT*L, σ_vm = 0) & PlaneStrain (u_x = (1+ν)αΔT*L, σ_vm = EαΔT)
        let alpha_cte = 1.2e-5_f64;
        let dt = 100.0_f64;
        for form in [SolidFormulation::PlaneStress, SolidFormulation::PlaneStrain] {
            let mut p_th = p_pe.clone();
            p_th.physics.kind = PhysicsKind::ThermalStress;
            p_th.physics.solid.formulation = form;
            p_th.physics.solid.boundaries.pop(); // free expansion
            p_th.physics.solid.ref_temperature = "293.15".into();
            p_th.physics.heat.domain_sources.clear();
            p_th.physics.heat.boundaries = vec![HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::Temperature,
                value: "393.15".into(),
                h: "0".into(),
                t_inf: "293.15".into(),
                selection: None,
                named_selection_id: None,
            }];
            p_th.materials[0].thermal_expansion = "1.2e-5".into();
            let (res_th, st_th, _) = solve_case(&p_th, &pr_pe, &m_pe, &f_pe, &cancel, &mut |_, _, _| {}).unwrap();
            assert!(st_th.converged, "{form:?} P2 thermal stress must converge");
            let d_th = res_th.displacement.as_deref().unwrap();
            let ux_th: Vec<f64> = m_pe.nodes.iter().enumerate()
                .filter(|(_, pt)| (pt[0] - 0.10).abs() < 1e-6)
                .map(|(i, _)| d_th[i][0])
                .collect();
            let ux_th_mean = ux_th.iter().sum::<f64>() / ux_th.len() as f64;
            let vm_th_mean = res_th.von_mises.as_deref().unwrap().iter().sum::<f64>() / m_pe.nodes.len() as f64;
            if form == SolidFormulation::PlaneStress {
                let ux_exp = alpha_cte * dt * 0.10;
                assert!((ux_th_mean - ux_exp).abs() / ux_exp < 1e-3, "PlaneStress P2 thermal ux={ux_th_mean} vs {ux_exp}");
                assert!(vm_th_mean < 1e-3 * e * alpha_cte * dt, "PlaneStress P2 free thermal stress must vanish, got {vm_th_mean}");
            } else {
                let ux_exp = (1.0 + nu) * alpha_cte * dt * 0.10;
                let vm_exp = e * alpha_cte * dt;
                assert!((ux_th_mean - ux_exp).abs() / ux_exp < 1e-3, "PlaneStrain P2 thermal ux={ux_th_mean} vs {ux_exp}");
                assert!((vm_th_mean - vm_exp).abs() / vm_exp < 1e-3, "PlaneStrain P2 thermal vm={vm_th_mean} vs {vm_exp}");
            }
        }

        // 3. Axisymmetric2D P2 Lamé thick-walled cylinder + thermal expansion + frequency domain + thickness invariance
        let mut p_axi = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.02",
            "0.004",
            "0.04",
            ["0.03", "0.002", "0.02"],
            vec![
                SolidBc { id: 1, boundary: 5, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 6, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 3, boundary: 1, kind: SolidBcKind::BoundaryLoad, values: ["1.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
            ],
        );
        p_axi.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        p_axi.materials[0].rho = "7850".into();
        p_axi.study.eigen_modes = 3;
        p_axi.study.freq_start_hz = "0.1".into();
        p_axi.study.freq_end_hz = "0.1".into();
        p_axi.study.freq_steps = 1;
        let pr_a = p_axi.param_map();
        let f_a = resolve_features(&p_axi, &pr_a).unwrap();
        let m_a = generate_mesh(&p_axi, &pr_a).unwrap();
        let (res_a, st_a, _) = solve_case(&p_axi, &pr_a, &m_a, &f_a, &cancel, &mut |_, _, _| {})
            .expect("Axisymmetric2D P2 Lamé must succeed");
        assert!(st_a.converged);
        let (ri, ro, pi) = (0.02_f64, 0.04_f64, 1.0e7_f64);
        let lame_ur = |r: f64| (1.0 + nu) * pi * ri * ri / (e * (ro * ro - ri * ri)) * ((1.0 - 2.0 * nu) * r + ro * ro / r);
        let d_a = res_a.displacement.as_deref().unwrap();
        let (mut ur_in, mut ur_out) = (Vec::new(), Vec::new());
        for (i, pt) in m_a.nodes.iter().enumerate() {
            assert!(d_a[i][1].abs() < 1e-15, "Axisymmetric2D P2 u_y must be 0");
            if (pt[0] - ri).abs() < 1e-6 { ur_in.push(d_a[i][0]); }
            if (pt[0] - ro).abs() < 1e-6 { ur_out.push(d_a[i][0]); }
        }
        let ur_in_mean = ur_in.iter().sum::<f64>() / ur_in.len() as f64;
        let ur_out_mean = ur_out.iter().sum::<f64>() / ur_out.len() as f64;
        assert!((ur_in_mean - lame_ur(ri)).abs() / lame_ur(ri) < 0.005, "Axi P2 Lamé inner u_r mismatch: {ur_in_mean} vs {}", lame_ur(ri));
        assert!((ur_out_mean - lame_ur(ro)).abs() / lame_ur(ro) < 0.005, "Axi P2 Lamé outer u_r mismatch: {ur_out_mean} vs {}", lame_ur(ro));

        // 3b. Axisymmetric2D P2 free thermal expansion: u_r = αΔT*r, u_z = αΔT*z, σ_vm = 0
        let mut p_axi_th = p_axi.clone();
        p_axi_th.physics.kind = PhysicsKind::ThermalStress;
        p_axi_th.physics.heat.axisymmetric = true;
        p_axi_th.physics.solid.boundaries = vec![
            SolidBc { id: 1, boundary: 5, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
        ];
        p_axi_th.physics.solid.ref_temperature = "293.15".into();
        p_axi_th.physics.heat.domain_sources.clear();
        p_axi_th.physics.heat.boundaries = vec![HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::Temperature,
            value: "393.15".into(),
            h: "0".into(),
            t_inf: "293.15".into(),
            selection: None,
            named_selection_id: None,
        }];
        p_axi_th.materials[0].thermal_expansion = "1.2e-5".into();
        let (res_ath, st_ath, _) = solve_case(&p_axi_th, &pr_a, &m_a, &f_a, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(st_ath.converged, "Axisymmetric2D P2 thermal stress must converge");
        let d_ath = res_ath.displacement.as_deref().unwrap();
        let ur_th_out: Vec<f64> = m_a.nodes.iter().enumerate()
            .filter(|(_, pt)| (pt[0] - ro).abs() < 1e-6)
            .map(|(i, _)| d_ath[i][0])
            .collect();
        let ur_th_mean = ur_th_out.iter().sum::<f64>() / ur_th_out.len() as f64;
        let ur_th_exp = alpha_cte * dt * ro;
        assert!((ur_th_mean - ur_th_exp).abs() / ur_th_exp < 1e-3, "Axi P2 thermal u_r={ur_th_mean} vs {ur_th_exp}");
        let vm_ath_max = res_ath.von_mises.as_deref().unwrap().iter().copied().fold(0.0_f64, f64::max);
        assert!(vm_ath_max < 1e-3 * e * alpha_cte * dt, "Axi P2 free thermal stress must vanish, got {vm_ath_max}");

        // 3c. Axisymmetric2D P2 Frequency Domain static limit
        let freq_a = crate::fem::freq::solve_frequency_domain_cases(&p_axi, &pr_a, &m_a, &f_a, &cancel, |_, _, _| {})
            .expect("Axisymmetric2D P2 frequency domain must succeed");
        assert!(freq_a[0].stats.converged);
        let s_max = res_a.values.iter().copied().fold(0.0_f64, f64::max);
        let f_max = freq_a[0].result.values.iter().copied().fold(0.0_f64, f64::max);
        assert!((f_max - s_max).abs() / s_max < 0.01, "Axi P2 freq static limit mismatch: {f_max} vs {s_max}");

        // 3d. Near-axis (r = 0) solid Axisymmetric2D P2 cylinder:
        //     - Uniform radial traction p = 10 MPa at r = R with u_z = 0 => exact u_r(r) = (1+ν)(1-2ν) p r / E,
        //       σ_vm(r) = (1 - 2ν) p everywhere including on the r = 0 axis (tests 15-pt quadrature & L'Hôpital limit).
        //     - Longitudinal 1st eigenfrequency (fixed z=0, free z=L, ν=0.01) vs analytical f1 = 1/(4L)*sqrt(E/ρ)
        //       (breaks K, M scaling blind spot!) + 10x Y-thickness invariance.
        let mut p_solid = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.02",
            "0.004",
            "0.12",
            ["0.01", "0.002", "0.06"],
            vec![
                SolidBc { id: 1, boundary: 5, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 6, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 3, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["1.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
            ],
        );
        p_solid.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        p_solid.materials[0].rho = "7850".into();
        p_solid.study.eigen_modes = 2;
        let pr_s = p_solid.param_map();
        let f_s = resolve_features(&p_solid, &pr_s).unwrap();
        let m_s = generate_mesh(&p_solid, &pr_s).unwrap();
        let (res_sol, st_sol, _) = solve_case(&p_solid, &pr_s, &m_s, &f_s, &cancel, &mut |_, _, _| {})
            .expect("Near-axis r=0 solid Axisymmetric2D P2 must succeed");
        assert!(st_sol.converged);
        let ur_solid_exact = (1.0 + nu) * (1.0 - 2.0 * nu) * 1.0e7 * 0.02 / e;
        let vm_solid_exact = (1.0 - 2.0 * nu) * 1.0e7;
        let d_sol = res_sol.displacement.as_deref().unwrap();
        let vm_sol = res_sol.von_mises.as_deref().unwrap();
        let (mut ur_r_vals, mut vm_axis_vals) = (Vec::new(), Vec::new());
        for (i, pt) in m_s.nodes.iter().enumerate() {
            if (pt[0] - 0.02).abs() < 1e-6 { ur_r_vals.push(d_sol[i][0]); }
            if pt[0].abs() <= 1e-7 {
                assert!(d_sol[i][0].abs() < 1e-15, "r=0 axis must enforce u_r=0");
                vm_axis_vals.push(vm_sol[i]);
            }
        }
        let ur_r_mean = ur_r_vals.iter().sum::<f64>() / ur_r_vals.len() as f64;
        let vm_axis_mean = vm_axis_vals.iter().sum::<f64>() / vm_axis_vals.len() as f64;
        assert!((ur_r_mean - ur_solid_exact).abs() / ur_solid_exact < 0.005, "r=0 solid Axi P2 u_r={ur_r_mean} vs {ur_solid_exact}");
        assert!((vm_axis_mean - vm_solid_exact).abs() / vm_solid_exact < 0.01, "r=0 axis L'Hopital vm={vm_axis_mean} vs {vm_solid_exact}");

        // Analytical 1st longitudinal mode of slender solid cylinder (ν = 0.01): f1 = 1 / (4 L) * sqrt(E / ρ)
        let mut p_rod = p_solid.clone();
        p_rod.materials[0].poisson_ratio = "0.01".into();
        p_rod.physics.solid.boundaries = vec![
            SolidBc { id: 1, boundary: 5, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
        ];
        let f1_rod_exact = (1.0 / (4.0 * 0.12)) * (e / rho).sqrt();
        let eig_rod1 = crate::fem::solid::solve_eigenfrequency_cases(&p_rod, &pr_s, &m_s, &f_s, &cancel, |_, _, _| {}).unwrap();
        assert!(eig_rod1[0].stats.converged);
        let f1_rod = eig_rod1[0].param_value.unwrap();
        assert!((f1_rod - f1_rod_exact).abs() / f1_rod_exact < 0.02, "Axi P2 rod analytical f1={f1_rod:.2} vs exact={f1_rod_exact:.2}");

        // Thickness invariance (scale virtual Y by 10x)
        let mut m_s_thick_data = (*m_s).clone();
        for node in &mut m_s_thick_data.nodes {
            node[1] *= 10.0;
        }
        let m_s_thick = std::sync::Arc::new(m_s_thick_data);
        let eig_rod2 = crate::fem::solid::solve_eigenfrequency_cases(&p_rod, &pr_s, &m_s_thick, &f_s, &cancel, |_, _, _| {}).unwrap();
        assert!(eig_rod2[0].stats.converged);
        let f1_rod_thick = eig_rod2[0].param_value.unwrap();
        assert!((f1_rod_thick - f1_rod).abs() / f1_rod < 0.01, "Axi P2 rod mode leaked Y thickness: thin={f1_rod}, thick={f1_rod_thick}");
    }

    #[test]
    fn p2_positive_quadrature_normal_contact_sliding_and_is_p2_snapshot_guard() {
        use crate::model::{DerivedValueDef, DerivedValueKind, GeometryFinalization, GeometryKind};
        use crate::results::evaluate_derived_values;

        let cancel = AtomicBool::new(false);

        // 1. Localized positive Gaussian traction peaked at face center (in X-Y plane) must produce
        //    positive displacement (regression for negative-weight TRI_Q4 reversing localized positive loads).
        let mut p_loc = make_slab_project(
            SolidFormulation::PlaneStress,
            "0.04",
            "0.04",
            "0.01",
            ["0.02", "0.02", "0.005"],
            vec![
                SolidBc { id: 1, boundary: 1, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["1e7 * exp(-((y - 0.02) / 0.002)^2)".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
            ],
        );
        p_loc.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        let pr_loc = p_loc.param_map();
        let f_loc = resolve_features(&p_loc, &pr_loc).unwrap();
        let m_loc = generate_mesh(&p_loc, &pr_loc).unwrap();
        let (res_loc, st_loc, _) = solve_case(&p_loc, &pr_loc, &m_loc, &f_loc, &cancel, &mut |_, _, _| {}).unwrap();
        assert!(st_loc.converged);
        assert!(res_loc.is_p2, "P2 solve must tag FieldResult.is_p2 = true");
        let d_loc = res_loc.displacement.as_deref().unwrap();
        let mean_ux_right: f64 = m_loc.nodes.iter().enumerate()
            .filter(|(_, pt)| (pt[0] - 0.04).abs() < 1e-6)
            .map(|(i, _)| d_loc[i][0])
            .sum::<f64>();
        assert!(mean_ux_right > 0.0, "Localized positive traction must yield positive displacement, got {mean_ux_right:.3e}");

        // 2. is_p2 snapshot guard: switching project.mesh.element_order to LinearP1 after solving
        //    must STILL block eval_derived_surface_flux on the P2 result.
        let mut p_toggled = p_loc.clone();
        p_toggled.mesh.element_order = crate::model::ElementOrder::LinearP1;
        let loc_case = crate::fem::CaseSolution {
            mesh: m_loc.clone(),
            features: std::sync::Arc::new(f_loc.clone()),
            result: res_loc,
            stats: st_loc,
            convergence: Vec::new(),
            param_value: None,
            param_values: Vec::new(),
            physics: p_loc.physics.kind,
            case_label: "p2_snapshot".into(),
            step_index: None,
            step_label: None,
        };
        let flux_def = vec![DerivedValueDef {
            id: "f_snap".into(),
            name: "Flux".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(2),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        }];
        let eval_p2_orig = evaluate_derived_values(&flux_def, &p_loc, &pr_loc, &loc_case);
        let eval_snap = evaluate_derived_values(&flux_def, &p_toggled, &pr_loc, &loc_case);
        let f_orig = eval_p2_orig[0].value.expect("Internal P2 Gaussian traction surface flux must succeed");
        let f_snap = eval_snap[0].value.expect("Toggled-UI P2 result must still recover via P2 snapshot");
        let f_gauss_exact = 1e7 * 0.01 * (0.002 * std::f64::consts::PI.sqrt()); // ~354.49 N
        assert!(
            (f_orig - f_snap).abs() < 1e-9 && (f_snap - f_gauss_exact).abs() / f_gauss_exact < 0.03,
            "P2 snapshot recovery mismatch: orig={f_orig:.3} N, toggled={f_snap:.3} N, exact={f_gauss_exact:.3} N"
        );
        // Unbacked P2 result (e.g. CalculiX C3D10 or modal P2 without p2_displacement) must still be guarded
        let mut unbacked_p2 = loc_case.clone();
        unbacked_p2.result.p2_displacement = None;
        let eval_unbacked = evaluate_derived_values(&flux_def, &p_toggled, &pr_loc, &unbacked_p2);
        assert!(
            eval_unbacked[0].value.is_none() && eval_unbacked[0].message.is_some(),
            "Unbacked P2 result must remain guarded even if UI element_order is toggled to P1: {:?}",
            eval_unbacked[0]
        );

        // 3. P2 identity pair with normal-only contact_stiffness preserves tangential (Y) sliding freedom
        //    in PlaneStress (in-plane axes X-Y, out-of-plane Z).
        //    Two touching blocks x in [-0.025, 0.025] and [0.025, 0.075] in FormAssembly with X-normal contact kn:
        //    Left block fixed on x=-0.025; right block prescribed uy = 1e-4 on x=0.075 (ux free).
        //    With normal-only contact (n = +/-X), right block slides freely in Y (right interface uy ~ 1e-4)
        //    while left block interface uy stays near 0 (no tangential locking from P2 edge midpoints).
        let mut p_asm = Project::demo();
        p_asm.mesh.preset = MeshPreset::Coarser;
        p_asm.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        p_asm.physics.kind = PhysicsKind::SolidMechanics;
        p_asm.physics.solid.formulation = SolidFormulation::PlaneStress;
        p_asm.geometry_finalization = GeometryFinalization::FormAssembly;
        p_asm.geometry.truncate(1);
        p_asm.geometry[0].kind = GeometryKind::Box {
            width: "0.05".into(),
            depth: "0.04".into(),
            height: "0.01".into(),
        };
        p_asm.geometry[0].position = ["0".into(), "0".into(), "0".into()];
        let mut b2 = p_asm.geometry[0].clone();
        b2.name = "Right".into();
        b2.position = ["0.05".into(), "0".into(), "0".into()];
        p_asm.geometry.push(b2);
        let pr_asm = p_asm.param_map();
        let f_asm = resolve_features(&p_asm, &pr_asm).unwrap();
        let m_asm = generate_mesh(&p_asm, &pr_asm).unwrap();
        assert!(!m_asm.identity_pairs.is_empty(), "FormAssembly must detect interface identity pair");
        p_asm.sync_identity_pairs(m_asm.identity_pairs.clone());
        p_asm.identity_pairs_initialized = true;
        for pair in &mut p_asm.identity_pairs {
            pair.enabled = true;
            pair.contact_stiffness = "1e13".into();
        }
        let find_bnd = |dom: u32, x_target: f64| -> u32 {
            m_asm.boundary_faces.iter()
                .find(|bf| {
                    bf.domain == dom
                        && bf.tri.iter().all(|&ni| (m_asm.nodes[ni as usize][0] - x_target).abs() < 1e-6)
                })
                .map(|bf| bf.boundary_id)
                .unwrap()
        };
        let b_left_x0 = find_bnd(0, -0.025);
        let b_right_x1 = find_bnd(1, 0.075);
        p_asm.physics.solid.boundaries = vec![
            SolidBc { id: 1, boundary: b_left_x0, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
            SolidBc { id: 2, boundary: b_right_x1, kind: SolidBcKind::PrescribedDisplacement, values: ["0".into(), "1e-4".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
        ];
        let (res_asm, st_asm, _) = solve_case(&p_asm, &pr_asm, &m_asm, &f_asm, &cancel, &mut |_, _, _| {})
            .expect("P2 normal-only contact sliding must succeed");
        assert!(st_asm.converged);
        let d_asm = res_asm.displacement.as_deref().unwrap();
        // Check left-block interface nodes (dom 0, x = 0.025): must remain near uy = 0 (no tangential locking!)
        let mut left_iface_uy = Vec::new();
        let mut right_iface_uy = Vec::new();
        for bf in &m_asm.boundary_faces {
            if bf.tri.iter().all(|&ni| (m_asm.nodes[ni as usize][0] - 0.025).abs() < 1e-6) {
                for &ni in &bf.tri {
                    let uy = d_asm[ni as usize][1];
                    if bf.domain == 0 { left_iface_uy.push(uy.abs()); } else { right_iface_uy.push(uy); }
                }
            }
        }
        assert!(!left_iface_uy.is_empty() && !right_iface_uy.is_empty());
        let max_left_uy = left_iface_uy.iter().copied().fold(0.0_f64, f64::max);
        let mean_right_uy = right_iface_uy.iter().sum::<f64>() / right_iface_uy.len() as f64;
        assert!(
            max_left_uy < 1e-7 && (mean_right_uy - 1e-4).abs() < 1e-6,
            "Normal-only P2 contact must allow tangential Y sliding: left_uy_max={max_left_uy:.3e}, right_uy_mean={mean_right_uy:.3e}"
        );

        // 3b. Quantitative normal contact stiffness check (PlaneStress):
        //     Uniform normal compression tx = -1e6 Pa on x = 0.075 with kn = 1e11 N/m^3 must produce
        //     exact interface normal jump delta_x = tx / kn = -1.0e-5 m (not -0.5e-5 m from double-counting).
        for pair in &mut p_asm.identity_pairs {
            pair.contact_stiffness = "1e11".into();
        }
        p_asm.physics.solid.boundaries = vec![
            SolidBc { id: 1, boundary: b_left_x0, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
            SolidBc { id: 2, boundary: b_right_x1, kind: SolidBcKind::PrescribedDisplacement, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
            SolidBc { id: 3, boundary: b_right_x1, kind: SolidBcKind::BoundaryLoad, values: ["-1e6".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
        ];
        let (res_norm, st_norm, _) = solve_case(&p_asm, &pr_asm, &m_asm, &f_asm, &cancel, &mut |_, _, _| {})
            .expect("P2 PlaneStress normal contact compression must succeed");
        assert!(st_norm.converged);
        let d_norm = res_norm.displacement.as_deref().unwrap();
        let (mut l_ux, mut r_ux) = (Vec::new(), Vec::new());
        for bf in &m_asm.boundary_faces {
            if bf.tri.iter().all(|&ni| (m_asm.nodes[ni as usize][0] - 0.025).abs() < 1e-6) {
                for &ni in &bf.tri {
                    let ux = d_norm[ni as usize][0];
                    if bf.domain == 0 { l_ux.push(ux); } else { r_ux.push(ux); }
                }
            }
        }
        let jump_x = (r_ux.iter().sum::<f64>() / r_ux.len() as f64)
            - (l_ux.iter().sum::<f64>() / l_ux.len() as f64);
        let exact_jump = -1e6 / 1e11; // -1.0e-5 m
        assert!(
            ((jump_x - exact_jump) / exact_jump).abs() < 0.01,
            "PlaneStress P2 normal contact jump must match tx/kn={exact_jump:.3e} m, got {jump_x:.3e} m"
        );

        // 4. Quantitative normal contact stiffness check (Axisymmetric2D):
        //    Two stacked annular cylinders r in [0.01, 0.05], z in [0, 0.05] and [0.05, 0.10]
        //    with kn = 1e11 N/m^3 and uniform axial compression tz = -1e6 Pa at z = 0.10.
        //    By 2*pi*r weighted equilibrium, axial jump across z = 0.05 must equal tz / kn = -1.0e-5 m.
        let mut p_axi = Project::demo();
        p_axi.mesh.preset = MeshPreset::Coarser;
        p_axi.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        p_axi.physics.kind = PhysicsKind::SolidMechanics;
        p_axi.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
        p_axi.geometry_finalization = GeometryFinalization::FormAssembly;
        p_axi.geometry.truncate(1);
        p_axi.geometry[0].kind = GeometryKind::Box {
            width: "0.04".into(),
            depth: "0.01".into(),
            height: "0.05".into(),
        };
        p_axi.geometry[0].position = ["0.03".into(), "0".into(), "0.025".into()];
        let mut top = p_axi.geometry[0].clone();
        top.name = "Top".into();
        top.position = ["0.03".into(), "0".into(), "0.075".into()];
        p_axi.geometry.push(top);
        let pr_axi = p_axi.param_map();
        let f_axi = resolve_features(&p_axi, &pr_axi).unwrap();
        let m_axi = generate_mesh(&p_axi, &pr_axi).unwrap();
        assert!(!m_axi.identity_pairs.is_empty(), "Axi FormAssembly must detect z=0.05 identity pair");
        p_axi.sync_identity_pairs(m_axi.identity_pairs.clone());
        p_axi.identity_pairs_initialized = true;
        for pair in &mut p_axi.identity_pairs {
            pair.enabled = true;
            pair.contact_stiffness = "1e11".into();
        }
        let find_z_bnd = |dom: u32, z_target: f64| -> u32 {
            m_axi.boundary_faces.iter()
                .find(|bf| {
                    bf.domain == dom
                        && bf.tri.iter().all(|&ni| (m_axi.nodes[ni as usize][2] - z_target).abs() < 1e-6)
                })
                .map(|bf| bf.boundary_id)
                .unwrap()
        };
        let b_bot = find_z_bnd(0, 0.0);
        let b_top = find_z_bnd(1, 0.10);
        p_axi.physics.solid.boundaries = vec![
            SolidBc { id: 1, boundary: b_bot, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
            SolidBc { id: 2, boundary: b_top, kind: SolidBcKind::BoundaryLoad, values: ["0".into(), "0".into(), "-1e6".into()], mask: [false, false, true], selection: None, named_selection_id: None },
        ];
        let (res_axi, st_axi, _) = solve_case(&p_axi, &pr_axi, &m_axi, &f_axi, &cancel, &mut |_, _, _| {})
            .expect("P2 Axisymmetric2D normal contact compression must succeed");
        assert!(st_axi.converged);
        let d_axi = res_axi.displacement.as_deref().unwrap();
        let (mut lo_uz, mut hi_uz) = (Vec::new(), Vec::new());
        for bf in &m_axi.boundary_faces {
            if bf.tri.iter().all(|&ni| (m_axi.nodes[ni as usize][2] - 0.05).abs() < 1e-6) {
                for &ni in &bf.tri {
                    let uz = d_axi[ni as usize][2];
                    if bf.domain == 0 { lo_uz.push(uz); } else { hi_uz.push(uz); }
                }
            }
        }
        assert!(!lo_uz.is_empty() && !hi_uz.is_empty());
        let jump_z = (hi_uz.iter().sum::<f64>() / hi_uz.len() as f64)
            - (lo_uz.iter().sum::<f64>() / lo_uz.len() as f64);
        assert!(
            ((jump_z - exact_jump) / exact_jump).abs() < 0.01,
            "Axisymmetric2D P2 normal contact jump must match tz/kn={exact_jump:.3e} m, got {jump_z:.3e} m"
        );
        // Verify Axisymmetric2D P2 surface flux integral on top annulus (r in [0.01, 0.05], tz = -1e6 Pa)
        let axi_case = crate::fem::CaseSolution {
            mesh: m_axi.clone(),
            features: std::sync::Arc::new(f_axi.clone()),
            result: res_axi,
            stats: st_axi,
            convergence: Vec::new(),
            param_value: None,
            param_values: Vec::new(),
            physics: p_axi.physics.kind,
            case_label: "axi_p2_flux".into(),
            step_index: None,
            step_label: None,
        };
        let axi_flux_def = vec![DerivedValueDef {
            id: "f_axi_p2".into(),
            name: "AxiTopForce".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(b_top),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        }];
        let eval_axi_flux = evaluate_derived_values(&axi_flux_def, &p_axi, &pr_axi, &axi_case);
        let f_axi_val = eval_axi_flux[0].value.expect("Axisymmetric2D P2 surface flux must succeed");
        let f_axi_exact = -1e6 * std::f64::consts::PI * (0.05_f64.powi(2) - 0.01_f64.powi(2));
        assert!(
            (f_axi_val - f_axi_exact).abs() / f_axi_exact.abs() < 0.02,
            "Axisymmetric2D P2 axial force must match {f_axi_exact:.2} N, got {f_axi_val:.2} N"
        );

        // 5. Nonmatching-mesh P2 continuity pair under transverse bending (quadratic/cubic displacement):
        //    Domain 1 uses domain_size_factors = [(1, 0.5)] so interface triangles are nonmatching.
        //    Single-pass P2 tri6 overlap continuity must keep tip bending deflection within 5% of
        //    conforming FormUnion without artificial P1-interpolation locking.
        let mut p_nm = Project::demo();
        p_nm.mesh.preset = MeshPreset::Coarser;
        p_nm.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
        p_nm.mesh.domain_size_factors = vec![(1, 0.5)];
        p_nm.physics.kind = PhysicsKind::SolidMechanics;
        p_nm.physics.solid.formulation = SolidFormulation::PlaneStress;
        p_nm.geometry_finalization = GeometryFinalization::FormAssembly;
        p_nm.geometry.truncate(1);
        p_nm.geometry[0].kind = GeometryKind::Box {
            width: "0.05".into(),
            depth: "0.02".into(),
            height: "0.01".into(),
        };
        let nm_mat = p_nm.geometry[0].material;
        p_nm.materials[nm_mat].youngs_modulus = "200e9".into();
        p_nm.materials[nm_mat].poisson_ratio = "0.3".into();
        p_nm.geometry[0].position = ["0".into(), "0".into(), "0".into()];
        let mut nm2 = p_nm.geometry[0].clone();
        nm2.name = "RightNM".into();
        nm2.position = ["0.05".into(), "0".into(), "0".into()];
        p_nm.geometry.push(nm2);
        let pr_nm = p_nm.param_map();
        let f_nm = resolve_features(&p_nm, &pr_nm).unwrap();
        let m_nm = generate_mesh(&p_nm, &pr_nm).unwrap();
        assert!(!m_nm.identity_pairs.is_empty());
        p_nm.sync_identity_pairs(m_nm.identity_pairs.clone());
        p_nm.identity_pairs_initialized = true;
        for pair in &mut p_nm.identity_pairs {
            pair.enabled = true;
            pair.contact_stiffness.clear();
        }
        let find_x_nm = |dom: u32, x_t: f64| -> u32 {
            m_nm.boundary_faces.iter()
                .find(|bf| bf.domain == dom && bf.tri.iter().all(|&ni| (m_nm.nodes[ni as usize][0] - x_t).abs() < 1e-6))
                .map(|bf| bf.boundary_id)
                .unwrap()
        };
        p_nm.physics.solid.boundaries = vec![
            SolidBc { id: 1, boundary: find_x_nm(0, -0.025), kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
            SolidBc { id: 2, boundary: find_x_nm(1, 0.075), kind: SolidBcKind::BoundaryLoad, values: ["0".into(), "-1e6".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
        ];
        let (res_nm, st_nm, _) = solve_case(&p_nm, &pr_nm, &m_nm, &f_nm, &cancel, &mut |_, _, _| {})
            .expect("Nonmatching P2 continuity bending solve must succeed");
        assert!(st_nm.converged);
        let d_nm = res_nm.displacement.as_deref().unwrap();
        let tip_uy_nm: f64 = {
            let vals: Vec<f64> = m_nm.nodes.iter().enumerate()
                .filter(|(_, pt)| (pt[0] - 0.075).abs() < 1e-6)
                .map(|(i, _)| d_nm[i][1])
                .collect();
            vals.iter().sum::<f64>() / vals.len() as f64
        };
        // Euler-Bernoulli + Timoshenko cantilever reference: L=0.10, h=0.02, E=200e9, nu=0.3, tau=-1e6 => F=tau*h*t
        // delta_EB = F*L^3 / (3*E*I) = (tau*h)*L^3 / (3*E*(h^3/12)) = 4*tau*L^3 / (E*h^2) = -5.0e-5 m
        let eb_ref = -4.0 * 1e6 * 0.10_f64.powi(3) / (200e9 * 0.02_f64.powi(2));
        assert!(
            ((tip_uy_nm - eb_ref) / eb_ref).abs() < 0.08,
            "Nonmatching P2 continuity bending tip uy={tip_uy_nm:.3e} m should match cantilever ref {eb_ref:.3e} m"
        );
    }

    #[test]
    fn axisymmetric_p2_clipped_face_constant_ur_integrates_exact_hoop_contribution() {
        // Exact counterexample: annular end face (n = +z) on r in [a, 2a] with uniform u_r = c, u_z = 0,
        // partially covered by a coplanar contact polygon on [a, 1.5a].
        // Exact integral over exposed sub-region: ∫ (λ c / r) * (2π r / t_y) dA = λ c * (2π / t_y) * A_exposed.
        // Linear corner interpolation of σ_zz(r) = λ c / r gives +8.33% error; TRI_Q6 on clipped sub-tris is exact.
        use crate::fem::p2::{p2_tet_face_axi_normal_traction_integral, P2Mesh};
        use crate::mesh::MeshData;
        use glam::DVec3;

        let a = 0.02_f64;
        let ty = 0.005_f64;
        let h = 0.01_f64;
        let c = 1.0e-4_f64;
        let e = 200.0e9_f64;
        let nu = 0.3_f64;
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = e / (2.0 * (1.0 + nu));
        let dmat = [
            [lam + 2.0 * mu, lam, lam, 0.0, 0.0, 0.0],
            [lam, lam + 2.0 * mu, lam, 0.0, 0.0, 0.0],
            [lam, lam, lam + 2.0 * mu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, mu],
        ];
        // Single tet whose top face (0,1,2) lies on z = h with radii [a, 2a, 2a]
        let nodes = vec![
            [a, 0.0, h],
            [2.0 * a, 0.0, h],
            [2.0 * a, ty, h],
            [a, 0.0, 0.0],
        ];
        let tets = vec![[0u32, 1, 2, 3]];
        let bbox = crate::geometry::Bounds {
            min: DVec3::new(a, 0.0, 0.0),
            max: DVec3::new(2.0 * a, ty, h),
        };
        let mesh = MeshData {
            nodes: nodes.clone(),
            tets: tets.clone(),
            tet_domain: vec![0],
            boundary_faces: Vec::new(),
            boundaries: Vec::new(),
            domains: Vec::new(),
            bbox,
            edges: Vec::new(),
            locator: crate::mesh::TetLocator::build(&nodes, &tets, bbox),
            generation_ms: 0.0,
            preset: crate::model::MeshPreset::Normal,
            identity_pairs: Vec::new(),
            contact_tol: 1e-6,
            topology: crate::topology::TopologyTable::default(),
        };
        let p2 = P2Mesh::from_mesh(&mesh);
        let u_p2: Vec<[f64; 3]> = vec![[c, 0.0, 0.0]; p2.nodes.len()];
        let inv_ty_tau = std::f64::consts::TAU / ty;

        // Exposed clipped sub-triangle: r in [1.5a, 2a] (half the triangle edge along r -> 3/4 of area? Wait:
        // barycentric corners on the outer half [0.5, 0.5, 0], [1,0,0]? Specifically:
        // m01 = 0.5*v0 + 0.5*v1 (r=1.5a), m02 = 0.5*v0 + 0.5*v2 (r=1.5a), v1 (r=2a), v2 (r=2a)
        // split quad (m01, v1, v2, m02) into 2 sub-triangles with total raw area = 0.75 * A_full.
        let a_full = 0.5 * a * ty;
        let sub_tris = [
            ([0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.5 * a_full),
            ([0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.5, 0.0, 0.5], 0.25 * a_full),
        ];
        let (_eff_area, face_int) = p2_tet_face_axi_normal_traction_integral(
            &mesh,
            &p2,
            &u_p2,
            0,
            [0, 1, 2],
            &sub_tris,
            inv_ty_tau,
            &dmat,
            0.0,
            DVec3::Z,
        )
        .expect("Clipped axisymmetric P2 integral must succeed");

        let exact_int = lam * c * (0.75 * a_full) * inv_ty_tau;
        let rel_err = (face_int - exact_int).abs() / exact_int.abs();
        assert!(
            rel_err < 1e-10,
            "Clipped axisymmetric P2 hoop integral must be exact: got {face_int:.6}, exact {exact_int:.6} (rel_err={rel_err:.2e})"
        );
    }

    #[test]
    fn two_d_and_axisymmetric_transient_thermo_elastoplasticity_benchmarks() {
        use crate::fem::plasticity::{solve_solid_elastoplastic_with_history, PlasticHistory};
        use crate::fem::transient::solve_transient_cases;
        use crate::model::{HeatBc, HeatBcKind, TimeStepperKind};

        let cancel = AtomicBool::new(false);
        let max_finite = |vals: &[f64]| -> f64 {
            assert!(!vals.is_empty(), "field slice must not be empty");
            vals.iter().fold(0.0_f64, |acc, &v| {
                assert!(v.is_finite(), "non-finite value detected in field: {v}");
                acc.max(v)
            })
        };
        let max_finite_comp = |disp: &[[f64; 3]], axis: usize| -> f64 {
            assert!(!disp.is_empty(), "displacement slice must not be empty");
            disp.iter().fold(0.0_f64, |acc, u| {
                let v = u[axis].abs();
                assert!(v.is_finite(), "non-finite displacement component: {}", u[axis]);
                acc.max(v)
            })
        };
        let e = 200.0e9_f64;
        let alpha = 1.2e-5_f64;
        let sy = 250.0e6_f64;
        let h = 20.0e9_f64;
        let t0 = 300.0_f64;
        let t_hot = 500.0_f64; // ΔT = 200 K -> E*α*ΔT = 480 MPa > σ_y (250 MPa), elastic unload Δσ = +480 MPa stays < 2*σ_y+H*εp
        let dt_hot = t_hot - t0;

        // 1. PlaneStress transient thermo-elastoplasticity: constrained heating + history-dependent cooling unload
        let mut p_ps = make_slab_project(
            SolidFormulation::PlaneStress,
            "0.04",
            "0.02",
            "0.01",
            ["0.02", "0.01", "0.005"],
            vec![
                SolidBc { id: 1, boundary: 1, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 2, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                SolidBc { id: 3, boundary: 3, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
            ],
        );
        p_ps.physics.kind = PhysicsKind::ThermalStress;
        p_ps.physics.solid.ref_temperature = "300".into();
        p_ps.materials[0].thermal_expansion = "1.2e-5".into();
        p_ps.materials[0].yield_stress = "2.5e8".into();
        p_ps.materials[0].hardening_modulus = "2.0e10".into();
        p_ps.materials[0].k = "400".into();
        p_ps.materials[0].rho = "7850".into();
        p_ps.materials[0].cp = "450".into();
        // Uniform volumetric heating Q = rho * cp * ΔT / t_end -> spatially uniform T(t) from 300 K to 500 K over 12 s
        let q_uniform = 7850.0 * 450.0 * dt_hot / 12.0;
        p_ps.physics.heat.boundaries.clear();
        p_ps.physics.heat.domain_sources = vec![crate::model::DomainCondition {
            domain: 0,
            expression: format!("{q_uniform:.6}"),
        }];
        p_ps.study.initial_temp = "300".into();
        p_ps.study.time_step = "2.0".into();
        p_ps.study.time_steps = 6;
        p_ps.study.time_stepper = TimeStepperKind::Bdf2;

        let params_ps = p_ps.param_map();
        let feats_ps = resolve_features(&p_ps, &params_ps).unwrap();
        let mesh_ps = std::sync::Arc::new(generate_mesh(&p_ps, &params_ps).unwrap());
        let cases_ps = solve_transient_cases(
            &p_ps, &params_ps, &mesh_ps, &feats_ps, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {},
        )
        .expect("PlaneStress transient thermo-elastoplasticity must converge");
        assert_eq!(cases_ps.len(), 7);

        // t = 0: strictly elastic (eq_p == 0, vm == 0)
        let ep0 = cases_ps[0].result.plastic_strain.as_deref().unwrap();
        let max_ep0 = max_finite(ep0);
        assert!(max_ep0 < 1e-12, "PlaneStress t=0 must be strictly elastic, got {max_ep0:.3e}");

        // Monotonic non-decreasing peak plastic strain across transient heating steps + u_z == 0
        let mut prev_max_ep = 0.0_f64;
        for (step_idx, c) in cases_ps.iter().enumerate() {
            assert!(c.stats.converged, "PlaneStress transient J2 step {step_idx} did not converge");
            let disp = c.result.displacement.as_deref().unwrap();
            let max_uz = max_finite_comp(disp, 2);
            assert!(max_uz < 1e-15, "PlaneStress transient J2 step {step_idx} u_z must be 0, got {max_uz:.3e}");
            let cur_max_ep = max_finite(c.result.plastic_strain.as_deref().unwrap());
            assert!(
                cur_max_ep + 1e-12 >= prev_max_ep,
                "PlaneStress transient eq_p regressed at step {step_idx}: prev={prev_max_ep:.4e}, cur={cur_max_ep:.4e}"
            );
            prev_max_ep = cur_max_ep;
        }

        // Final step matches analytical 1D constrained PlaneStress thermo-elastoplastic solution
        let ep_exact = (e * alpha * dt_hot - sy) / (e + h);
        let vm_exact = sy + h * ep_exact;
        let last_ps = cases_ps.last().unwrap();
        let ep_last = last_ps.result.plastic_strain.as_deref().unwrap();
        let vm_last = last_ps.result.von_mises.as_deref().unwrap();
        let ep_mean = ep_last.iter().sum::<f64>() / ep_last.len() as f64;
        let vm_mean = vm_last.iter().sum::<f64>() / vm_last.len() as f64;
        assert!(
            (ep_mean - ep_exact).abs() / ep_exact < 0.02,
            "PlaneStress transient J2 final eq_p={ep_mean:.5e}, exact={ep_exact:.5e}"
        );
        assert!(
            (vm_mean - vm_exact).abs() / vm_exact < 0.02,
            "PlaneStress transient J2 final vm={vm_mean:.3e}, exact={vm_exact:.3e}"
        );

        // Path-dependent cooling unload via PlasticHistory: eq_p stays locked and residual tensile stress = E * eq_p
        let mut hist_ps: Option<PlasticHistory> = None;
        let t_hot_field = vec![t_hot; mesh_ps.nodes.len()];
        let t_cool_field = vec![t0; mesh_ps.nodes.len()];
        let (res_load, st_load, _) = solve_solid_elastoplastic_with_history(
            &p_ps, &params_ps, &mesh_ps, &feats_ps, Some(&t_hot_field), None, Some(&mut hist_ps), &cancel, &mut |_, _, _| {},
        ).expect("PlaneStress history load step must succeed");
        assert!(st_load.converged && hist_ps.is_some());
        let (res_unload, st_unload, _) = solve_solid_elastoplastic_with_history(
            &p_ps, &params_ps, &mesh_ps, &feats_ps, Some(&t_cool_field), None, Some(&mut hist_ps), &cancel, &mut |_, _, _| {},
        ).expect("PlaneStress history unload step must succeed");
        assert!(st_unload.converged);
        let ep_load_mean = res_load.plastic_strain.as_deref().unwrap().iter().sum::<f64>() / mesh_ps.nodes.len() as f64;
        let ep_unload_mean = res_unload.plastic_strain.as_deref().unwrap().iter().sum::<f64>() / mesh_ps.nodes.len() as f64;
        let vm_unload_mean = res_unload.von_mises.as_deref().unwrap().iter().sum::<f64>() / mesh_ps.nodes.len() as f64;
        let vm_res_exact = e * ep_exact;
        assert!(
            (ep_unload_mean - ep_load_mean).abs() / ep_load_mean < 1e-6,
            "PlaneStress elastic unload must preserve eq_p: load={ep_load_mean:.5e}, unload={ep_unload_mean:.5e}"
        );
        assert!(
            (vm_unload_mean - vm_res_exact).abs() / vm_res_exact < 0.02,
            "PlaneStress residual von Mises after cooling={vm_unload_mean:.3e}, exact={vm_res_exact:.3e}"
        );
        let voigt_unload = res_unload
            .element_stress_voigt
            .as_deref()
            .expect("PlaneStress unload must expose signed element_stress_voigt");
        assert!(!voigt_unload.is_empty(), "element_stress_voigt must not be empty");
        let sxx_unload_mean = voigt_unload
            .iter()
            .map(|st| {
                assert!(st[0].is_finite(), "non-finite σ_xx in element_stress_voigt: {}", st[0]);
                st[0]
            })
            .sum::<f64>()
            / voigt_unload.len() as f64;
        assert!(
            (sxx_unload_mean - vm_res_exact).abs() / vm_res_exact < 0.02,
            "PlaneStress residual tensile σ_xx after cooling={sxx_unload_mean:.3e}, exact=+{vm_res_exact:.3e}"
        );

        // 2. PlaneStrain transient thermo-elastoplasticity: triaxial yield-surface & u_z == 0
        let mut p_pe = p_ps.clone();
        p_pe.physics.solid.formulation = SolidFormulation::PlaneStrain;
        let cases_pe = solve_transient_cases(
            &p_pe, &params_ps, &mesh_ps, &feats_ps, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {},
        )
        .expect("PlaneStrain transient thermo-elastoplasticity must converge");
        assert_eq!(cases_pe.len(), 7);
        let last_pe = cases_pe.last().unwrap();
        assert!(last_pe.stats.converged);
        let max_uz_pe = max_finite_comp(last_pe.result.displacement.as_deref().unwrap(), 2);
        assert!(max_uz_pe < 1e-15, "PlaneStrain transient J2 u_z must be 0, got {max_uz_pe:.3e}");
        let ep_pe_last = last_pe.result.plastic_strain.as_deref().unwrap();
        let vm_pe_last = last_pe.result.von_mises.as_deref().unwrap();
        let ep_pe_mean = ep_pe_last.iter().sum::<f64>() / ep_pe_last.len() as f64;
        let vm_pe_mean = vm_pe_last.iter().sum::<f64>() / vm_pe_last.len() as f64;
        assert!(ep_pe_mean > 5e-4, "PlaneStrain transient J2 must yield significantly, got {ep_pe_mean:.4e}");
        let vm_pe_yield = sy + h * ep_pe_mean;
        assert!(
            (vm_pe_mean - vm_pe_yield).abs() / vm_pe_yield < 0.02,
            "PlaneStrain transient J2 yield surface mismatch: vm={vm_pe_mean:.3e}, sy+H*ep={vm_pe_yield:.3e}"
        );

        // 3. Axisymmetric2D transient radial heat conduction + J2 thermo-elastoplasticity + cooling residual stress
        let mut p_axi = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.02",
            "0.004",
            "0.04",
            ["0.03", "0.002", "0.02"],
            vec![
                SolidBc { id: 1, boundary: 5, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 6, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
            ],
        );
        p_axi.physics.kind = PhysicsKind::ThermalStress;
        p_axi.physics.solid.ref_temperature = "300".into();
        p_axi.materials[0].thermal_expansion = "1.2e-5".into();
        p_axi.materials[0].yield_stress = "2.5e8".into();
        p_axi.materials[0].hardening_modulus = "2.0e10".into();
        p_axi.materials[0].k = "80".into();
        p_axi.materials[0].rho = "7850".into();
        p_axi.materials[0].cp = "450".into();
        p_axi.physics.heat.domain_sources.clear();
        p_axi.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: 1, selection: None, kind: HeatBcKind::Temperature, value: "650".into(), h: "0".into(), t_inf: "300".into(), named_selection_id: None },
            HeatBc { id: 2, boundary: 2, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "300".into(), named_selection_id: None },
        ];
        p_axi.study.initial_temp = "300".into();
        p_axi.study.time_step = "2.0".into();
        p_axi.study.time_steps = 6;
        p_axi.study.time_stepper = TimeStepperKind::Bdf2;

        let pr_axi = p_axi.param_map();
        let f_axi = resolve_features(&p_axi, &pr_axi).unwrap();
        let m_axi = std::sync::Arc::new(generate_mesh(&p_axi, &pr_axi).unwrap());
        let cases_axi = solve_transient_cases(
            &p_axi, &pr_axi, &m_axi, &f_axi, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {},
        )
        .expect("Axisymmetric2D transient thermo-elastoplasticity must converge");
        assert_eq!(cases_axi.len(), 7);

        let ep_axi0 = max_finite(cases_axi[0].result.plastic_strain.as_deref().unwrap());
        assert!(ep_axi0 < 1e-12, "Axisymmetric2D t=0 must be strictly elastic, got {ep_axi0:.3e}");

        let mut prev_axi_ep = 0.0_f64;
        for (step_idx, c) in cases_axi.iter().enumerate() {
            assert!(c.stats.converged, "Axisymmetric2D transient J2 step {step_idx} did not converge");
            let max_uy = max_finite_comp(c.result.displacement.as_deref().unwrap(), 1);
            assert!(max_uy < 1e-15, "Axisymmetric2D transient J2 step {step_idx} u_y must be 0, got {max_uy:.3e}");
            let cur_ep = max_finite(c.result.plastic_strain.as_deref().unwrap());
            assert!(
                cur_ep + 1e-12 >= prev_axi_ep,
                "Axisymmetric2D transient eq_p regressed at step {step_idx}: prev={prev_axi_ep:.4e}, cur={cur_ep:.4e}"
            );
            prev_axi_ep = cur_ep;
        }

        let last_axi = cases_axi.last().unwrap();
        let ep_axi_last = last_axi.result.plastic_strain.as_deref().unwrap();
        let (mut ep_in, mut ep_out) = (Vec::new(), Vec::new());
        for (i, pt) in m_axi.nodes.iter().enumerate() {
            if (pt[0] - 0.02).abs() < 1e-6 { ep_in.push(ep_axi_last[i]); }
            if (pt[0] - 0.04).abs() < 1e-6 { ep_out.push(ep_axi_last[i]); }
        }
        assert!(!ep_in.is_empty() && !ep_out.is_empty(), "inner/outer wall nodes must not be empty");
        let mean_in = ep_in.iter().sum::<f64>() / ep_in.len() as f64;
        let mean_out = ep_out.iter().sum::<f64>() / ep_out.len() as f64;
        assert!(mean_in > 5e-4, "Axisymmetric2D inner wall must yield under radial thermal shock, got {mean_in:.4e}");
        assert!(mean_in > mean_out * 2.0, "Axisymmetric2D plastic strain must concentrate at hot inner wall: in={mean_in:.4e}, out={mean_out:.4e}");

        // Axisymmetric2D path-dependent cooling unload: retains plastic strain and develops residual stress (elastic control -> 0)
        let last_temp = last_axi.result.temperature.as_deref().unwrap();
        let mut hist_axi: Option<PlasticHistory> = None;
        let (res_axi_hot, st_hot, _) = solve_solid_elastoplastic_with_history(
            &p_axi, &pr_axi, &m_axi, &f_axi, Some(last_temp), None, Some(&mut hist_axi), &cancel, &mut |_, _, _| {},
        ).expect("Axisymmetric2D history hot step must succeed");
        assert!(st_hot.converged && hist_axi.is_some());
        let cool_axi_temp = vec![t0; m_axi.nodes.len()];
        let (res_axi_cool, st_cool, _) = solve_solid_elastoplastic_with_history(
            &p_axi, &pr_axi, &m_axi, &f_axi, Some(&cool_axi_temp), None, Some(&mut hist_axi), &cancel, &mut |_, _, _| {},
        ).expect("Axisymmetric2D history cool unload step must succeed");
        assert!(st_cool.converged);
        let max_ep_hot = max_finite(res_axi_hot.plastic_strain.as_deref().unwrap());
        let max_ep_cool = max_finite(res_axi_cool.plastic_strain.as_deref().unwrap());
        let max_vm_cool = max_finite(res_axi_cool.von_mises.as_deref().unwrap());
        assert!(
            max_ep_cool + 1e-12 >= max_ep_hot,
            "Axisymmetric2D cooling unload must not lose plastic strain: hot={max_ep_hot:.4e}, cool={max_ep_cool:.4e}"
        );
        assert!(
            max_vm_cool > 2.0e7,
            "Axisymmetric2D cooling unload must leave significant residual stress (>20 MPa), got {max_vm_cool:.3e} Pa"
        );
        // Elastic control at uniform T = T_ref must be stress-free
        let mut p_axi_el = p_axi.clone();
        p_axi_el.materials[0].yield_stress = "0".into();
        let (res_axi_el_cool, st_el_cool, _) = crate::fem::solid::solve_solid_steady_with_history(
            &p_axi_el, &pr_axi, &m_axi, &f_axi, Some(&cool_axi_temp), None, None, &cancel, &mut |_, _, _| {},
        ).unwrap();
        assert!(st_el_cool.converged);
        let max_vm_el_cool = max_finite(res_axi_el_cool.von_mises.as_deref().unwrap());
        assert!(max_vm_el_cool < 1e-2, "Elastic control at T_ref must be stress-free, got {max_vm_el_cool:.3e} Pa");
    }

    #[test]
    fn two_d_and_axisymmetric_four_studies_quantitative_benchmarks() {
        use std::f64::consts::{PI, TAU};

        let cancel = AtomicBool::new(false);
        let e = 200.0e9_f64;
        let nu = 0.3_f64;
        let rho = 7850.0_f64;

        // 1. Eigenfrequency quantitative analytical benchmarks
        // 1a. PlaneStress vs PlaneStrain 1D axial bar (u_x=0 at x=0, u_y=0 at y=0 to isolate axial wave mode)
        //     f1_ps = (1 / 4L) * sqrt(E / rho),  f1_pe = f1_ps / sqrt(1 - nu^2)
        let l_bar = 0.20_f64;
        let make_axial_bar = |form: SolidFormulation| {
            let mut p = make_slab_project(
                form,
                "0.20",
                "0.02",
                "0.005",
                ["0.10", "0.01", "0.0025"],
                vec![
                    SolidBc { id: 1, boundary: 1, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                    SolidBc { id: 2, boundary: 3, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
                    SolidBc { id: 3, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["1.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                ],
            );
            p.materials[0].rho = "7850".into();
            p.study.eigen_modes = 1;
            p
        };
        let p_bar_ps = make_axial_bar(SolidFormulation::PlaneStress);
        let p_bar_pe = make_axial_bar(SolidFormulation::PlaneStrain);
        let pr_bar = p_bar_ps.param_map();
        let f_bar = resolve_features(&p_bar_ps, &pr_bar).unwrap();
        let m_bar = std::sync::Arc::new(generate_mesh(&p_bar_ps, &pr_bar).unwrap());

        let eig_bar_ps = crate::fem::solid::solve_eigenfrequency_cases(&p_bar_ps, &pr_bar, &m_bar, &f_bar, &cancel, |_, _, _| {}).unwrap();
        let eig_bar_pe = crate::fem::solid::solve_eigenfrequency_cases(&p_bar_pe, &pr_bar, &m_bar, &f_bar, &cancel, |_, _, _| {}).unwrap();
        let f1_ps = eig_bar_ps[0].param_value.unwrap();
        let f1_pe = eig_bar_pe[0].param_value.unwrap();
        let f1_ps_exact = (e / rho).sqrt() / (4.0 * l_bar);
        let f1_pe_exact = (e / (rho * (1.0 - nu * nu))).sqrt() / (4.0 * l_bar);
        assert!(
            (f1_ps - f1_ps_exact).abs() / f1_ps_exact < 0.03,
            "PlaneStress axial f1={f1_ps:.2} Hz, exact={f1_ps_exact:.2} Hz"
        );
        assert!(
            (f1_pe - f1_pe_exact).abs() / f1_pe_exact < 0.03,
            "PlaneStrain axial f1={f1_pe:.2} Hz, exact={f1_pe_exact:.2} Hz"
        );

        // 1b. Axisymmetric2D thin-walled ring radial breathing mode:
        //     r in [0.098, 0.102] (R=0.10, t=0.004), u_z=0 on z-faces -> f_r = (1 / 2πR) * sqrt(E / (rho*(1-nu^2)))
        let r_ring = 0.10_f64;
        let t_ring = 0.004_f64;
        let mut p_ring = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.004",
            "0.004",
            "0.01",
            ["0.10", "0.002", "0.005"],
            vec![
                SolidBc { id: 1, boundary: 5, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 6, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
                SolidBc { id: 3, boundary: 1, kind: SolidBcKind::BoundaryLoad, values: ["1.0e6".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
            ],
        );
        p_ring.materials[0].rho = "7850".into();
        p_ring.study.eigen_modes = 1;
        let pr_ring = p_ring.param_map();
        let f_ring = resolve_features(&p_ring, &pr_ring).unwrap();
        let m_ring = std::sync::Arc::new(generate_mesh(&p_ring, &pr_ring).unwrap());
        let eig_ring = crate::fem::solid::solve_eigenfrequency_cases(&p_ring, &pr_ring, &m_ring, &f_ring, &cancel, |_, _, _| {}).unwrap();
        let f_ring_got = eig_ring[0].param_value.unwrap();
        let e_star = e / (1.0 - nu * nu);
        let f_ring_exact = (e_star / rho).sqrt() / (TAU * r_ring);
        assert!(
            (f_ring_got - f_ring_exact).abs() / f_ring_exact < 0.03,
            "Axisymmetric2D ring breathing mode f={f_ring_got:.2} Hz, exact={f_ring_exact:.2} Hz"
        );

        // 2. Frequency Domain quantitative dynamic amplification & complex phase benchmarks
        // 2a. PlaneStress 1D axial bar at f = 0.65 * f1_ps: exact continuum tip displacement u(L) = (σ0 / (E*k)) * tan(k*L)
        let f_drv_bar = 0.65 * f1_ps_exact;
        let mut p_bar_fd = p_bar_ps.clone();
        p_bar_fd.study.freq_start_hz = format!("{f_drv_bar:.6}");
        p_bar_fd.study.freq_end_hz = format!("{f_drv_bar:.6}");
        p_bar_fd.study.freq_steps = 1;
        p_bar_fd.study.damping_alpha = "0".into();
        p_bar_fd.study.damping_beta = "0".into();
        let fd_bar = crate::fem::freq::solve_frequency_domain_cases(&p_bar_fd, &pr_bar, &m_bar, &f_bar, &cancel, |_, _, _| {}).unwrap();
        assert!(fd_bar[0].stats.converged);
        let disp_bar = fd_bar[0].result.displacement.as_deref().unwrap();
        let tip_ux: Vec<f64> = m_bar.nodes.iter().enumerate()
            .filter(|(_, pt)| (pt[0] - l_bar).abs() < 1e-6)
            .map(|(i, _)| disp_bar[i][0])
            .collect();
        assert!(!tip_ux.is_empty(), "tip nodes must not be empty");
        let tip_ux_mean = tip_ux.iter().sum::<f64>() / tip_ux.len() as f64;
        let k_wave = (TAU * f_drv_bar) * (rho / e).sqrt();
        let u_bar_exact = (1.0e7 / (e * k_wave)) * (k_wave * l_bar).tan();
        let u_bar_static = (1.0e7 / e) * l_bar;
        assert!(u_bar_exact > u_bar_static * 1.5, "Sanity: driving at 0.65*f1 must give >1.5x dynamic amplification");
        assert!(
            (tip_ux_mean - u_bar_exact).abs() / u_bar_exact < 0.04,
            "PlaneStress dynamic freq tip ux={tip_ux_mean:.5e}, exact={u_bar_exact:.5e} (static={u_bar_static:.5e})"
        );

        // 2b. Axisymmetric2D thin-walled ring with Rayleigh damping at f = 0.85 * f_ring:
        //     exact complex SDOF response u_r(ω) = (p0 / t) / (E*/R^2 - ρ ω^2 + i ω (α ρ + β E*/R^2))
        let f_drv_ring = 0.85 * f_ring_exact;
        let omega = TAU * f_drv_ring;
        let alpha_d = 2000.0_f64;
        let beta_d = 1.0e-6_f64;
        let mut p_ring_fd = p_ring.clone();
        p_ring_fd.study.freq_start_hz = format!("{f_drv_ring:.6}");
        p_ring_fd.study.freq_end_hz = format!("{f_drv_ring:.6}");
        p_ring_fd.study.freq_steps = 1;
        p_ring_fd.study.damping_alpha = format!("{alpha_d}");
        p_ring_fd.study.damping_beta = format!("{beta_d}");
        let fd_ring = crate::fem::freq::solve_frequency_domain_cases(&p_ring_fd, &pr_ring, &m_ring, &f_ring, &cancel, |_, _, _| {}).unwrap();
        assert!(fd_ring[0].stats.converged);
        let ur_re_vec = fd_ring[0].result.displacement.as_deref().unwrap();
        let ur_im_vec = fd_ring[0].result.displacement_imag.as_deref().expect("Rayleigh damped harmonic must emit displacement_imag");
        assert_eq!(ur_re_vec.len(), m_ring.nodes.len());
        assert_eq!(ur_im_vec.len(), m_ring.nodes.len());
        let ur_re_mean = ur_re_vec.iter().map(|u| u[0]).sum::<f64>() / ur_re_vec.len() as f64;
        let ur_im_mean = ur_im_vec.iter().map(|u| u[0]).sum::<f64>() / ur_im_vec.len() as f64;
        let ur_mag_got = ur_re_mean.hypot(ur_im_mean);

        // Inner radius r_i = R - t/2 = 0.098 carries p0 = 1e6 Pa -> equivalent per-unit-volume radial force = (p0 * r_i) / (R * t)
        let r_i = r_ring - 0.5 * t_ring;
        let f_eff = 1.0e6 * r_i / (r_ring * t_ring);
        let k_eff = e_star / (r_ring * r_ring);
        let denom_re = k_eff - rho * omega * omega;
        let denom_im = omega * (alpha_d * rho + beta_d * k_eff);
        let denom_sq = denom_re * denom_re + denom_im * denom_im;
        let ur_re_exact = f_eff * denom_re / denom_sq;
        let ur_im_exact = -f_eff * denom_im / denom_sq;
        let ur_mag_exact = ur_re_exact.hypot(ur_im_exact);
        assert!(
            (ur_mag_got - ur_mag_exact).abs() / ur_mag_exact < 0.06,
            "Axisymmetric2D damped harmonic |u_r|={ur_mag_got:.5e}, exact={ur_mag_exact:.5e}"
        );
        assert!(
            ur_im_mean.is_finite()
                && ur_im_mean.signum() == ur_im_exact.signum()
                && (ur_im_mean - ur_im_exact).abs() / ur_im_exact.abs() < 0.06,
            "Axisymmetric2D damped harmonic Im(u_r)={ur_im_mean:.5e}, exact={ur_im_exact:.5e}"
        );

        // 3. Linear Buckling quantitative Euler benchmark (PlaneStress vs PlaneStrain ratio = 1 / (1 - nu^2))
        let l_col = 0.16_f64;
        let h_col = 0.032_f64;
        let p0_col = 1.0e7_f64;
        let make_col = |form: SolidFormulation| {
            let mut p = make_slab_project(
                form,
                "0.16",
                "0.032",
                "0.004",
                ["0.08", "0.016", "0.002"],
                vec![
                    SolidBc { id: 1, boundary: 1, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
                    SolidBc { id: 2, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["-1.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
                ],
            );
            p.mesh.preset = MeshPreset::Finer;
            p.study.buckling_modes = 1;
            p
        };
        let p_col_ps = make_col(SolidFormulation::PlaneStress);
        let p_col_pe = make_col(SolidFormulation::PlaneStrain);
        let pr_col = p_col_ps.param_map();
        let f_col = resolve_features(&p_col_ps, &pr_col).unwrap();
        let m_col = std::sync::Arc::new(generate_mesh(&p_col_ps, &pr_col).unwrap());

        let buck_ps = crate::fem::buckling::solve_linear_buckling_cases(&p_col_ps, &pr_col, &m_col, &f_col, &cancel, |_, _, _| {}).unwrap();
        let buck_pe = crate::fem::buckling::solve_linear_buckling_cases(&p_col_pe, &pr_col, &m_col, &f_col, &cancel, |_, _, _| {}).unwrap();
        let lam_ps = buck_ps[0].param_value.unwrap();
        let lam_pe = buck_pe[0].param_value.unwrap();
        // Cantilever Euler critical stress: σ_cr = π² E H² / (48 L²)
        let lam_ps_euler = (PI * PI * e * h_col * h_col) / (48.0 * l_col * l_col * p0_col);
        let expected_ratio = 1.0 / (1.0 - nu * nu);
        let got_ratio = lam_pe / lam_ps;
        // P1 tets are slightly stiff in bending; verify reasonable quantitative agreement with Euler & exact PS/PE ratio
        assert!(
            lam_ps > lam_ps_euler * 0.95 && lam_ps < lam_ps_euler * 1.18,
            "PlaneStress Euler buckling λ={lam_ps:.3} vs analytical {lam_ps_euler:.3}"
        );
        assert!(
            (got_ratio - expected_ratio).abs() / expected_ratio < 0.02,
            "PlaneStrain/PlaneStress buckling ratio={got_ratio:.4}, exact 1/(1-nu^2)={expected_ratio:.4}"
        );

        // 3b. Axisymmetric2D Linear Buckling: exact 1/p0 load-factor scaling & zero out-of-plane mode component
        let make_axi_col = |load_z: &str| {
            let mut p = make_slab_project(
                SolidFormulation::Axisymmetric2D,
                "0.012",
                "0.004",
                "0.08",
                ["0.04", "0.002", "0.04"],
                vec![
                    SolidBc { id: 1, boundary: 5, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
                    SolidBc { id: 2, boundary: 6, kind: SolidBcKind::BoundaryLoad, values: ["0".into(), "0".into(), load_z.into()], mask: [false, false, true], selection: None, named_selection_id: None },
                ],
            );
            p.study.buckling_modes = 1;
            p
        };
        let p_ab1 = make_axi_col("-1.0e7");
        let p_ab2 = make_axi_col("-2.0e7");
        let pr_ab = p_ab1.param_map();
        let f_ab = resolve_features(&p_ab1, &pr_ab).unwrap();
        let m_ab = std::sync::Arc::new(generate_mesh(&p_ab1, &pr_ab).unwrap());
        let b_ab1 = crate::fem::buckling::solve_linear_buckling_cases(&p_ab1, &pr_ab, &m_ab, &f_ab, &cancel, |_, _, _| {}).unwrap();
        let b_ab2 = crate::fem::buckling::solve_linear_buckling_cases(&p_ab2, &pr_ab, &m_ab, &f_ab, &cancel, |_, _, _| {}).unwrap();
        let lam_ab1 = b_ab1[0].param_value.unwrap();
        let lam_ab2 = b_ab2[0].param_value.unwrap();
        assert!(lam_ab1.is_finite() && lam_ab1 > 0.0 && b_ab1[0].stats.final_rel_residual < 2e-2);
        assert!(lam_ab2.is_finite() && lam_ab2 > 0.0 && b_ab2[0].stats.final_rel_residual < 2e-2);
        assert!(
            ((lam_ab1 / lam_ab2) - 2.0).abs() < 1e-3,
            "Axisymmetric2D buckling factor must scale strictly as 1/p0: λ(p0)={lam_ab1:.4}, λ(2p0)={lam_ab2:.4}"
        );
        let axi_buck_disp = b_ab1[0].result.displacement.as_deref().unwrap();
        assert_eq!(axi_buck_disp.len(), m_ab.nodes.len());
        for u in axi_buck_disp {
            assert!(u[0].is_finite() && u[1].is_finite() && u[2].is_finite());
            assert!(u[1].abs() < 1e-12, "Axisymmetric2D buckling mode u_y must be zero, got {}", u[1]);
        }

        // 4. SIMP Topology Optimization quantitative monotonicity & Axisymmetric2D 2πr volume conservation
        let make_topo = |form: SolidFormulation, vf: &str| {
            let mut p = make_slab_project(
                form,
                "0.08",
                "0.03",
                "0.005",
                ["0.04", "0.015", "0.0025"],
                vec![
                    SolidBc { id: 1, boundary: 1, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
                    SolidBc { id: 2, boundary: 2, kind: SolidBcKind::BoundaryLoad, values: ["0".into(), "-1.0e7".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
                ],
            );
            p.study.topo_vol_frac = vf.into();
            p.study.topo_max_iter = 60;
            p
        };
        let p_t_lo = make_topo(SolidFormulation::PlaneStress, "0.35");
        let p_t_hi = make_topo(SolidFormulation::PlaneStress, "0.65");
        let p_t_pe = make_topo(SolidFormulation::PlaneStrain, "0.65");
        let pr_t = p_t_lo.param_map();
        let f_t = resolve_features(&p_t_lo, &pr_t).unwrap();
        let m_t = std::sync::Arc::new(generate_mesh(&p_t_lo, &pr_t).unwrap());

        let c_ps_lo = crate::fem::topology::solve_topology_optimization(&p_t_lo, &pr_t, &m_t, &f_t, &cancel, |_, _, _, _, _| {}).unwrap()[0].param_value.unwrap();
        let c_ps_hi = crate::fem::topology::solve_topology_optimization(&p_t_hi, &pr_t, &m_t, &f_t, &cancel, |_, _, _, _, _| {}).unwrap()[0].param_value.unwrap();
        let c_pe_hi = crate::fem::topology::solve_topology_optimization(&p_t_pe, &pr_t, &m_t, &f_t, &cancel, |_, _, _, _, _| {}).unwrap()[0].param_value.unwrap();
        assert!(
            c_ps_hi < c_ps_lo * 0.75,
            "Higher volume fraction must yield significantly lower compliance: C(0.65)={c_ps_hi:.4e} vs C(0.35)={c_ps_lo:.4e}"
        );
        assert!(
            c_pe_hi < c_ps_hi,
            "PlaneStrain SIMP compliance must be stiffer (lower) than PlaneStress: PE={c_pe_hi:.4e} vs PS={c_ps_hi:.4e}"
        );

        // Axisymmetric2D SIMP: verify 2πr-weighted cylindrical volume fraction matches target (not unweighted Euclidean volume)
        let mut p_axi_t = make_slab_project(
            SolidFormulation::Axisymmetric2D,
            "0.04",
            "0.004",
            "0.06",
            ["0.025", "0.002", "0.03"], // r in [0.005, 0.045]: 9x radial ratio separates 2πr vs Euclidean weights
            vec![
                SolidBc { id: 1, boundary: 5, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
                SolidBc { id: 2, boundary: 6, kind: SolidBcKind::BoundaryLoad, values: ["1.0e7".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
            ],
        );
        p_axi_t.study.topo_vol_frac = "0.5".into();
        p_axi_t.study.topo_max_iter = 60;
        let pr_at = p_axi_t.param_map();
        let f_at = resolve_features(&p_axi_t, &pr_at).unwrap();
        let m_at = std::sync::Arc::new(generate_mesh(&p_axi_t, &pr_at).unwrap());
        let topo_at = crate::fem::topology::solve_topology_optimization(&p_axi_t, &pr_at, &m_at, &f_at, &cancel, |_, _, _, _, _| {}).unwrap();
        let rho_node = topo_at[0].result.topology_density.as_deref().unwrap();
        assert_eq!(rho_node.len(), m_at.nodes.len());
        let (mut num_cyl, mut den_cyl) = (0.0_f64, 0.0_f64);
        for &tet in &m_at.tets {
            let pts = [
                m_at.node_vec(tet[0]),
                m_at.node_vec(tet[1]),
                m_at.node_vec(tet[2]),
                m_at.node_vec(tet[3]),
            ];
            let Some((vol, _)) = crate::fem::tet_shape_grads(pts) else { continue };
            let r_c = 0.25 * (pts[0].x + pts[1].x + pts[2].x + pts[3].x);
            let rho_avg = 0.25 * (
                rho_node[tet[0] as usize]
                + rho_node[tet[1] as usize]
                + rho_node[tet[2] as usize]
                + rho_node[tet[3] as usize]
            );
            let w_cyl = TAU * r_c * vol;
            num_cyl += rho_avg * w_cyl;
            den_cyl += w_cyl;
        }
        let vf_cyl = num_cyl / den_cyl;
        assert!(
            (vf_cyl - 0.5).abs() < 0.02,
            "Axisymmetric2D SIMP must conserve 2πr-weighted cylindrical volume fraction (0.5), got {vf_cyl:.4}"
        );
    }
}
