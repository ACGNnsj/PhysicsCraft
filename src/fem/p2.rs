//! Quadratic 10-node tetrahedral (P2 / tet10) mesh upgrade and structural assembly
//! for shear-locking-free bending, thermal stress, eigenfrequency, and frequency-domain solves.

use super::*;
use crate::model::{ElementOrder, SolidFormulation};
use std::f64::consts::TAU;

/// Canonical 6 edges of a linear tetrahedron `[v0, v1, v2, v3]`.
pub(super) const TET_EDGES: [(usize, usize); 6] = [
    (0, 1),
    (1, 2),
    (2, 0),
    (0, 3),
    (1, 3),
    (2, 3),
];

/// Upgraded 10-node quadratic tetrahedral mesh built on demand from a P1 `MeshData`.
pub(crate) struct P2Mesh {
    pub nodes: Vec<[f64; 3]>,
    pub tets10: Vec<[u32; 10]>,
    pub n_vertices: usize,
    pub edge_mid: HashMap<(u32, u32), u32>,
}

impl P2Mesh {
    pub fn from_mesh(mesh: &MeshData) -> Self {
        let n_vertices = mesh.nodes.len();
        let mut nodes = mesh.nodes.clone();
        let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::with_capacity(mesh.tets.len() * 2);
        let mut tets10 = Vec::with_capacity(mesh.tets.len());

        let mut get_mid = |a: u32, b: u32, nodes: &mut Vec<[f64; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = edge_mid.get(&key) {
                return idx;
            }
            let pa = nodes[a as usize];
            let pb = nodes[b as usize];
            let idx = nodes.len() as u32;
            nodes.push([
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ]);
            edge_mid.insert(key, idx);
            idx
        };

        for t in &mesh.tets {
            let mut t10 = [0u32; 10];
            t10[..4].copy_from_slice(t);
            for (ei, &(ia, ib)) in TET_EDGES.iter().enumerate() {
                t10[4 + ei] = get_mid((*t)[ia], (*t)[ib], &mut nodes);
            }
            tets10.push(t10);
        }

        Self { nodes, tets10, n_vertices, edge_mid }
    }

    /// Return the 6 nodes `[v0, v1, v2, e01, e12, e20]` of a boundary triangle.
    pub fn tri6(&self, tri: [u32; 3]) -> [u32; 6] {
        let mid = |a: u32, b: u32| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            self.edge_mid.get(&key).copied().unwrap_or(a)
        };
        [
            tri[0],
            tri[1],
            tri[2],
            mid(tri[0], tri[1]),
            mid(tri[1], tri[2]),
            mid(tri[2], tri[0]),
        ]
    }
}

/// Evaluate P2 tet10 shape function values at barycentric coordinates `l`.
#[inline]
pub(super) fn p2_tet_values(l: [f64; 4]) -> [f64; 10] {
    [
        l[0] * (2.0 * l[0] - 1.0),
        l[1] * (2.0 * l[1] - 1.0),
        l[2] * (2.0 * l[2] - 1.0),
        l[3] * (2.0 * l[3] - 1.0),
        4.0 * l[0] * l[1],
        4.0 * l[1] * l[2],
        4.0 * l[2] * l[0],
        4.0 * l[0] * l[3],
        4.0 * l[1] * l[3],
        4.0 * l[2] * l[3],
    ]
}

/// Evaluate P2 tet10 shape function physical gradients at barycentric coordinates `l`,
/// given the constant P1 barycentric gradients `gl`.
#[inline]
pub(super) fn p2_tet_grads(l: [f64; 4], gl: [DVec3; 4]) -> [DVec3; 10] {
    let mut g = [DVec3::ZERO; 10];
    for i in 0..4 {
        g[i] = gl[i] * (4.0 * l[i] - 1.0);
    }
    for (ei, &(i, j)) in TET_EDGES.iter().enumerate() {
        g[4 + ei] = (gl[i] * l[j] + gl[j] * l[i]) * 4.0;
    }
    g
}

/// 4-point symmetric Gauss quadrature on a reference tetrahedron (exact for degree <= 2).
const TET_GAUSS4_A: f64 = 0.5854101966249685;
const TET_GAUSS4_B: f64 = 0.1381966011250105;
const TET_GAUSS4_PTS: [([f64; 4], f64); 4] = [
    ([TET_GAUSS4_A, TET_GAUSS4_B, TET_GAUSS4_B, TET_GAUSS4_B], 0.25),
    ([TET_GAUSS4_B, TET_GAUSS4_A, TET_GAUSS4_B, TET_GAUSS4_B], 0.25),
    ([TET_GAUSS4_B, TET_GAUSS4_B, TET_GAUSS4_A, TET_GAUSS4_B], 0.25),
    ([TET_GAUSS4_B, TET_GAUSS4_B, TET_GAUSS4_B, TET_GAUSS4_A], 0.25),
];

/// 15-point symmetric positive-weight tetrahedral quadrature rule (Keast 1986 / Stroud T3:5-1),
/// exact for all polynomials of degree <= 5 with strictly interior nodes (`L_i >= 0.0406`).
/// Used in `Axisymmetric2D` P2 assembly where the `2πr` measure raises stiffness and body-load
/// integrands to degree 3 and hoop terms contain `N_a / r`.
fn tet_gauss15_deg5() -> [([f64; 4], f64); 15] {
    let s15 = 15.0_f64.sqrt();
    let w0 = 16.0 / 135.0;
    let b1 = (7.0 + s15) / 34.0;
    let a1 = 1.0 - 3.0 * b1;
    let w1 = (2665.0 - 14.0 * s15) / 37800.0;
    let b2 = (7.0 - s15) / 34.0;
    let a2 = 1.0 - 3.0 * b2;
    let w2 = (2665.0 + 14.0 * s15) / 37800.0;
    let c3 = (10.0 - 2.0 * s15) / 40.0;
    let d3 = 0.5 - c3;
    let w3 = 20.0 / 378.0;
    [
        ([0.25, 0.25, 0.25, 0.25], w0),
        ([a1, b1, b1, b1], w1),
        ([b1, a1, b1, b1], w1),
        ([b1, b1, a1, b1], w1),
        ([b1, b1, b1, a1], w1),
        ([a2, b2, b2, b2], w2),
        ([b2, a2, b2, b2], w2),
        ([b2, b2, a2, b2], w2),
        ([b2, b2, b2, a2], w2),
        ([c3, c3, d3, d3], w3),
        ([c3, d3, c3, d3], w3),
        ([c3, d3, d3, c3], w3),
        ([d3, c3, c3, d3], w3),
        ([d3, c3, d3, c3], w3),
        ([d3, d3, c3, c3], w3),
    ]
}

/// Exact closed-form integral of `L0^p0 * L1^p1 * L2^p2 * L3^p3` over unit-volume tetrahedron:
/// `6 * p0! p1! p2! p3! / (p0+p1+p2+p3+3)!`.
fn tet_monomial_int(p: [usize; 4]) -> f64 {
    fn fact(n: usize) -> f64 {
        (1..=n).fold(1.0, |acc, k| acc * k as f64)
    }
    let sum = p[0] + p[1] + p[2] + p[3];
    6.0 * fact(p[0]) * fact(p[1]) * fact(p[2]) * fact(p[3]) / fact(sum + 3)
}

/// Exact 10x10 reference mass matrix `M_ref[a][b] = (1/vol) * int_T N_a N_b dV` for P2 tet10.
pub(super) fn p2_tet_ref_mass_matrix() -> [[f64; 10]; 10] {
    // Represent each basis function as a short sum of `(coeff, [p0, p1, p2, p3])` terms.
    let mut terms: [Vec<(f64, [usize; 4])>; 10] = std::array::from_fn(|_| Vec::new());
    for i in 0..4 {
        let mut p2 = [0; 4];
        p2[i] = 2;
        let mut p1 = [0; 4];
        p1[i] = 1;
        terms[i].push((2.0, p2));
        terms[i].push((-1.0, p1));
    }
    for (ei, &(i, j)) in TET_EDGES.iter().enumerate() {
        let mut p = [0; 4];
        p[i] += 1;
        p[j] += 1;
        terms[4 + ei].push((4.0, p));
    }
    let mut m = [[0.0f64; 10]; 10];
    for a in 0..10 {
        for b in a..10 {
            let mut s = 0.0;
            for &(ca, pa) in &terms[a] {
                for &(cb, pb) in &terms[b] {
                    let p = [pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2], pa[3] + pb[3]];
                    s += ca * cb * tet_monomial_int(p);
                }
            }
            m[a][b] = s;
            m[b][a] = s;
        }
    }
    m
}

/// Exact `4 x 10 x 10` barycentric-weighted reference mass matrices for axisymmetric P2 tets:
/// `M_L[k][a][b] = (1/vol) * int_T L_k * N_a * N_b dV`, so
/// `int_T 2*pi*r * N_a * N_b dV = 2*pi*vol * sum_{k=0..4} r_k * M_L[k][a][b]`.
fn p2_tet_ref_mass_weighted_by_l() -> [[[f64; 10]; 10]; 4] {
    let mut terms: [Vec<(f64, [usize; 4])>; 10] = std::array::from_fn(|_| Vec::new());
    for i in 0..4 {
        let mut p2 = [0; 4];
        p2[i] = 2;
        let mut p1 = [0; 4];
        p1[i] = 1;
        terms[i].push((2.0, p2));
        terms[i].push((-1.0, p1));
    }
    for (ei, &(i, j)) in TET_EDGES.iter().enumerate() {
        let mut p = [0; 4];
        p[i] += 1;
        p[j] += 1;
        terms[4 + ei].push((4.0, p));
    }
    let mut ml = [[[0.0f64; 10]; 10]; 4];
    for k in 0..4 {
        for a in 0..10 {
            for b in a..10 {
                let mut s = 0.0;
                for &(ca, pa) in &terms[a] {
                    for &(cb, pb) in &terms[b] {
                        let mut p = [pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2], pa[3] + pb[3]];
                        p[k] += 1;
                        s += ca * cb * tet_monomial_int(p);
                    }
                }
                ml[k][a][b] = s;
                ml[k][b][a] = s;
            }
        }
    }
    ml
}

#[inline]
fn p2_node_b_matrix(is_axi: bool, g: DVec3, na: f64, r_q: f64) -> [[f64; 3]; 6] {
    if is_axi {
        [
            [g.x, 0.0, 0.0],
            [na / r_q, 0.0, 0.0],
            [0.0, 0.0, g.z],
            [g.y, 0.0, 0.0],
            [0.0, 0.0, g.y],
            [g.z, 0.0, g.x],
        ]
    } else {
        [
            [g.x, 0.0, 0.0],
            [0.0, g.y, 0.0],
            [0.0, 0.0, g.z],
            [g.y, g.x, 0.0],
            [0.0, g.z, g.y],
            [g.z, 0.0, g.x],
        ]
    }
}

fn p2_tet_geom_and_mat(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    ti: usize,
    vnodes: [u32; 4],
    n_mats: usize,
) -> Option<([DVec3; 4], f64, [DVec3; 4], DVec3, usize, usize)> {
    let pts = [
        DVec3::from_array(mesh.nodes[vnodes[0] as usize]),
        DVec3::from_array(mesh.nodes[vnodes[1] as usize]),
        DVec3::from_array(mesh.nodes[vnodes[2] as usize]),
        DVec3::from_array(mesh.nodes[vnodes[3] as usize]),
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

/// Validate rigid-body constraints on the P2 assembly's vertex DOFs + coupled interfaces.
pub(super) fn validate_p2_rigid_body_constraints(
    formulation: SolidFormulation,
    mesh: &MeshData,
    sys: &SolidAssembly,
) -> Result<(), String> {
    let n_v = mesh.nodes.len();
    let v_oblique: Vec<(u32, DVec3)> = sys
        .oblique_rollers
        .iter()
        .copied()
        .filter(|&(nid, _)| (nid as usize) < n_v)
        .collect();
    validate_solid_rigid_body_constraints_for_formulation(
        formulation,
        mesh,
        &sys.coupled_edges,
        &sys.is_dirichlet[..3 * n_v],
        &v_oblique,
    )
}

/// Assemble P2 quadratic tetrahedral structural system `(triplets, rhs, is_dir, dir_val, p2_mesh)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_solid_p2_system(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    mat_exprs: &[(Expr, Expr)],
    temperature: Option<&[f64]>,
    thermal_ctx: Option<&(&[Expr], f64)>,
    cancel: &AtomicBool,
) -> Result<(P2Mesh, SolidAssembly), String> {
    let formulation = project.physics.solid.formulation;
    let is_axi = formulation == SolidFormulation::Axisymmetric2D;
    let p2 = P2Mesh::from_mesh(mesh);
    let n_p2 = p2.nodes.len();
    let dof = 3 * n_p2;

    let n_domains = mesh.domains.len().max(1);
    let mut body_force_exprs: Vec<[Expr; 3]> = Vec::with_capacity(n_domains);
    for d in 0..n_domains {
        let raw = project.domain_condition_expr(PhysicsKind::SolidMechanics, d);
        let parts = split_vec3_expr(raw, &format!("域 {} 体积力", d + 1))?;
        let ex = expr::parse(&parts[0]).map_err(|e| format!("域 {} 体积力 fx: {e}", d + 1))?;
        let ey = expr::parse(&parts[1]).map_err(|e| format!("域 {} 体积力 fy: {e}", d + 1))?;
        let ez = expr::parse(&parts[2]).map_err(|e| format!("域 {} 体积力 fz: {e}", d + 1))?;
        body_force_exprs.push([ex, ey, ez]);
    }

    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 10 * 10 * 9);
    let mut rhs = vec![0.0f64; dof];
    let mut dom_e = vec![1.0e11f64; n_domains];
    let axi_quad = if is_axi { Some(tet_gauss15_deg5()) } else { None };
    let mut avg_h = 0.0f64;
    let mut tet_cnt = 0usize;

    for (ti, t) in mesh.tets.iter().enumerate() {
        if ti % 1024 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let vnodes = *t;
        let Some((pts, vol, gl, centroid, dom, mid)) =
            p2_tet_geom_and_mat(mesh, features, ti, vnodes, mat_exprs.len())
        else {
            continue;
        };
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
        avg_h += (6.0 * vol / std::f64::consts::PI).cbrt().max(1e-9);
        tet_cnt += 1;
        let (e_expr, nu_expr) = &mat_exprs[mid];
        let e_val = eval_spatial(e_expr, params, centroid)?;
        let nu_val = eval_spatial(nu_expr, params, centroid)?;
        if !(e_val > 0.0 && e_val.is_finite()) {
            return Err(format!("杨氏模量 E 必须为正数（当前 {e_val:.3e}）"));
        }
        if !(nu_val > -0.99 && nu_val < 0.4999 && nu_val.is_finite()) {
            return Err(format!("泊松比 ν 必须在 (-0.99, 0.4999) 范围内（当前 {nu_val:.4}）"));
        }
        if dom < dom_e.len() {
            dom_e[dom] = e_val;
        }
        let dmat = solid_2d::elasticity_matrix_for_formulation(formulation, e_val, nu_val)?;
        let d_th = dmat[0][0] + dmat[0][1] + dmat[0][2];
        let d_th_z = dmat[2][0] + dmat[2][1] + dmat[2][2];
        let eps_th = match (temperature, thermal_ctx) {
            (Some(temp), Some((cte_exprs, t_ref))) => {
                eval_tet_thermal_strain(mesh, features, cte_exprs, params, ti, vnodes, centroid, temp, *t_ref)?
            }
            _ => 0.0,
        };
        let bf = &body_force_exprs[dom.min(body_force_exprs.len() - 1)];
        let f_vec = [
            eval_spatial(&bf[0], params, centroid)?,
            eval_spatial(&bf[1], params, centroid)?,
            eval_spatial(&bf[2], params, centroid)?,
        ];
        let t10 = p2.tets10[ti];
        let quad_pts: &[([f64; 4], f64)] = match &axi_quad {
            Some(q) => q.as_slice(),
            None => &TET_GAUSS4_PTS,
        };

        // 4-point degree-2 Gauss quadrature for Cartesian; 15-point degree-5 positive-weight
        // quadrature for Axisymmetric2D (exact for 2πr-weighted stiffness/body loads & accurate near r = 0).
        let mut ke = [[0.0f64; 30]; 30];
        let mut fe = [0.0f64; 30];
        for &(l, qw) in quad_pts {
            let r_q = if is_axi {
                (l[0] * pts[0].x + l[1] * pts[1].x + l[2] * pts[2].x + l[3] * pts[3].x).max(1e-12)
            } else {
                1.0
            };
            let w = if is_axi { TAU * r_q * vol * qw } else { vol * qw };
            let nvals = p2_tet_values(l);
            let grads = p2_tet_grads(l, gl);
            for a in 0..10 {
                let ga = grads[a];
                let na = nvals[a];
                let ba = p2_node_b_matrix(is_axi, ga, na, r_q);
                // Thermal & body force
                if is_axi {
                    fe[3 * a] += w * (na * f_vec[0] + d_th * eps_th * (ga.x + na / r_q));
                    fe[3 * a + 2] += w * (na * f_vec[2] + d_th * eps_th * ga.z);
                } else {
                    fe[3 * a] += w * (na * f_vec[0] + d_th * eps_th * ga.x);
                    fe[3 * a + 1] += w * (na * f_vec[1] + d_th * eps_th * ga.y);
                    fe[3 * a + 2] += w * (na * f_vec[2] + d_th_z * eps_th * ga.z);
                }

                // Compute B_a^T * D (3 x 6)
                let mut btd = [[0.0f64; 6]; 3];
                for c in 0..3 {
                    for r in 0..6 {
                        let mut s = 0.0;
                        for k in 0..6 {
                            s += ba[k][c] * dmat[k][r];
                        }
                        btd[c][r] = s;
                    }
                }
                for b in a..10 {
                    let bb = p2_node_b_matrix(is_axi, grads[b], nvals[b], r_q);
                    for ca in 0..3 {
                        for cb in 0..3 {
                            let mut s = 0.0;
                            for k in 0..6 {
                                s += btd[ca][k] * bb[k][cb];
                            }
                            let val = w * s;
                            ke[3 * a + ca][3 * b + cb] += val;
                            if a != b {
                                ke[3 * b + cb][3 * a + ca] += val;
                            }
                        }
                    }
                }
            }
        }
        for a in 0..10 {
            let ga_base = (t10[a] as usize) * 3;
            rhs[ga_base] += fe[3 * a];
            rhs[ga_base + 1] += fe[3 * a + 1];
            rhs[ga_base + 2] += fe[3 * a + 2];
            for b in 0..10 {
                let gb_base = (t10[b] as usize) * 3;
                for ca in 0..3 {
                    for cb in 0..3 {
                        let v = ke[3 * a + ca][3 * b + cb];
                        if v.abs() > 1e-30 {
                            triplets.push(((ga_base + ca) as u32, (gb_base + cb) as u32, v));
                        }
                    }
                }
            }
        }
    }

    // Apply solid boundary conditions on 6-node quadratic boundary triangles.
    let mut is_dirichlet = vec![false; dof];
    let mut dir_value = vec![0.0f64; dof];
    let mut bnd_faces: HashMap<u32, Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.boundary_faces.iter().enumerate() {
        bnd_faces.entry(f.boundary_id).or_default().push(fi);
    }
    let face_normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);

    // 6-point degree-4 symmetric Dunavant triangle quadrature (all positive weights, exact for degree <= 4).
    // Integrates axisymmetric 2*pi*r * N_6 exactly while guaranteeing nonnegative tractions never reverse sign.
    const A1: f64 = 0.816_847_572_980_458_5;
    const B1: f64 = 0.091_576_213_509_770_75;
    const W1: f64 = 0.109_951_743_655_321_87;
    const A2: f64 = 0.108_103_018_168_070_23;
    const B2: f64 = 0.445_948_490_915_964_9;
    const W2: f64 = 0.223_381_589_678_011_46;
    const TRI_Q6: [([f64; 3], f64); 6] = [
        ([A1, B1, B1], W1),
        ([B1, A1, B1], W1),
        ([B1, B1, A1], W1),
        ([A2, B2, B2], W2),
        ([B2, A2, B2], W2),
        ([B2, B2, A2], W2),
    ];
    // 7-point degree-5 symmetric positive-weight Dunavant triangle quadrature (exact for degree <= 5).
    // Used for axisymmetric P2 interface integrals where r * N_a * N_b has polynomial degree 5.
    const Q7_A1: f64 = 0.101_286_507_323_456_33;
    const Q7_B1: f64 = 0.797_426_985_353_087_20;
    const Q7_W1: f64 = 0.125_939_180_544_827_17;
    const Q7_A2: f64 = 0.470_142_064_105_115_05;
    const Q7_B2: f64 = 0.059_715_871_789_769_81;
    const Q7_W2: f64 = 0.132_394_152_788_506_16;
    const TRI_Q7: [([f64; 3], f64); 7] = [
        ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 0.225),
        ([Q7_B1, Q7_A1, Q7_A1], Q7_W1),
        ([Q7_A1, Q7_B1, Q7_A1], Q7_W1),
        ([Q7_A1, Q7_A1, Q7_B1], Q7_W1),
        ([Q7_B2, Q7_A2, Q7_A2], Q7_W2),
        ([Q7_A2, Q7_B2, Q7_A2], Q7_W2),
        ([Q7_A2, Q7_A2, Q7_B2], Q7_W2),
    ];
    let is_virtual_axi_face = |fi: usize| -> bool {
        is_axi && face_normals[fi].map(|n| n.y.abs() > 0.5).unwrap_or(false)
    };

    let max_e = dom_e.iter().copied().fold(1.0e9f64, f64::max);
    let h_ref = if tet_cnt > 0 { avg_h / tet_cnt as f64 } else { 0.05 };
    let roller_penalty = 1e6 * max_e * h_ref.max(1e-6);
    let mut oblique_rollers: Vec<(u32, DVec3)> = Vec::new();

    for bc in &project.physics.solid.boundaries {
        let Some(faces) = bnd_faces.get(&bc.boundary) else { continue };
        match bc.kind {
            SolidBcKind::FixedConstraint => {
                let lbl = format!("边界 {} 固定约束", bc.boundary);
                for &fi in faces {
                    if is_virtual_axi_face(fi) {
                        continue;
                    }
                    let t6 = p2.tri6(mesh.boundary_faces[fi].tri);
                    for &nid in &t6 {
                        for c in 0..3 {
                            assign_solid_dirichlet(&mut is_dirichlet, &mut dir_value, nid, c, 0.0, &lbl)?;
                        }
                    }
                }
            }
            SolidBcKind::PrescribedDisplacement => {
                let comp_names = ["ux", "uy", "uz"];
                let mut ex: [Option<Expr>; 3] = [None, None, None];
                for c in 0..3 {
                    if bc.mask[c] {
                        ex[c] = Some(
                            expr::parse(&bc.values[c])
                                .map_err(|e| format!("边界 {} 位移 {}: {e}", bc.boundary, comp_names[c]))?,
                        );
                    }
                }
                let lbl = format!("边界 {} 指定位移", bc.boundary);
                for &fi in faces {
                    if is_virtual_axi_face(fi) {
                        continue;
                    }
                    let t6 = p2.tri6(mesh.boundary_faces[fi].tri);
                    for &nid in &t6 {
                        let pt = DVec3::from_array(p2.nodes[nid as usize]);
                        for c in 0..3 {
                            if let Some(ref ec) = ex[c] {
                                let val = eval_spatial(ec, params, pt)?;
                                assign_solid_dirichlet(&mut is_dirichlet, &mut dir_value, nid, c, val, &lbl)?;
                            }
                        }
                    }
                }
            }
            SolidBcKind::Roller => {
                let lbl = format!("边界 {} 辊支承", bc.boundary);
                let mut node_nrm: HashMap<u32, DVec3> = HashMap::new();
                for &fi in faces {
                    if is_virtual_axi_face(fi) {
                        continue;
                    }
                    let Some(nrm) = face_normals[fi] else { continue };
                    let tri = mesh.boundary_faces[fi].tri;
                    let p0 = DVec3::from_array(mesh.nodes[tri[0] as usize]);
                    let p1 = DVec3::from_array(mesh.nodes[tri[1] as usize]);
                    let p2v = DVec3::from_array(mesh.nodes[tri[2] as usize]);
                    let area = 0.5 * (p1 - p0).cross(p2v - p0).length();
                    let t6 = p2.tri6(tri);
                    for &nid in &t6 {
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
                        assign_solid_dirichlet(&mut is_dirichlet, &mut dir_value, nid, axis, 0.0, &lbl)?;
                    } else {
                        let base = 3 * (nid as usize);
                        let n_arr = [u_n.x, u_n.y, u_n.z];
                        let pen = if is_axi {
                            roller_penalty * TAU * p2.nodes[nid as usize][0].max(h_ref * 0.1)
                        } else {
                            roller_penalty
                        };
                        for ci in 0..3 {
                            if is_axi && ci == 1 {
                                continue;
                            }
                            for cj in 0..3 {
                                if is_axi && cj == 1 {
                                    continue;
                                }
                                let v = pen * n_arr[ci] * n_arr[cj];
                                if v != 0.0 {
                                    triplets.push(((base + ci) as u32, (base + cj) as u32, v));
                                }
                            }
                        }
                        oblique_rollers.push((nid, u_n));
                    }
                }
            }
            SolidBcKind::BoundaryLoad => {
                let ex = [
                    expr::parse(&bc.values[0]).map_err(|e| format!("边界 {} 载荷 tx: {e}", bc.boundary))?,
                    expr::parse(&bc.values[1]).map_err(|e| format!("边界 {} 载荷 ty: {e}", bc.boundary))?,
                    expr::parse(&bc.values[2]).map_err(|e| format!("边界 {} 载荷 tz: {e}", bc.boundary))?,
                ];
                for &fi in faces {
                    if is_virtual_axi_face(fi) {
                        continue;
                    }
                    let f = &mesh.boundary_faces[fi];
                    let p0 = DVec3::from_array(mesh.nodes[f.tri[0] as usize]);
                    let p1 = DVec3::from_array(mesh.nodes[f.tri[1] as usize]);
                    let p2v = DVec3::from_array(mesh.nodes[f.tri[2] as usize]);
                    let area = 0.5 * (p1 - p0).cross(p2v - p0).length();
                    if area < 1e-26 || !area.is_finite() {
                        continue;
                    }
                    let t6 = p2.tri6(f.tri);
                    for &(l, qw) in &TRI_Q6 {
                        let pt = p0 * l[0] + p1 * l[1] + p2v * l[2];
                        let tval = [
                            eval_spatial(&ex[0], params, pt)?,
                            eval_spatial(&ex[1], params, pt)?,
                            eval_spatial(&ex[2], params, pt)?,
                        ];
                        let n6 = [
                            l[0] * (2.0 * l[0] - 1.0),
                            l[1] * (2.0 * l[1] - 1.0),
                            l[2] * (2.0 * l[2] - 1.0),
                            4.0 * l[0] * l[1],
                            4.0 * l[1] * l[2],
                            4.0 * l[2] * l[0],
                        ];
                        let w = if is_axi {
                            TAU * pt.x.max(0.0) * area * qw
                        } else {
                            area * qw
                        };
                        for (k, &nid) in t6.iter().enumerate() {
                            let base = 3 * (nid as usize);
                            rhs[base] += w * n6[k] * tval[0];
                            if !is_axi {
                                rhs[base + 1] += w * n6[k] * tval[1];
                            }
                            rhs[base + 2] += w * n6[k] * tval[2];
                        }
                    }
                }
            }
        }
    }

    // Couple enabled FormAssembly identity pairs using P2 6-node face shape functions over exact
    // coplanar overlap sub-triangles (single-pass integration for both continuity and finite
    // normal-only contact_stiffness, avoiding P1 interpolation error on nonmatching meshes and
    // avoiding double-counting). Axisymmetric interfaces use degree-5 positive-weight TRI_Q7
    // to integrate r * N_a * N_b exactly.
    let mut coupled_edges = Vec::new();
    let active_pairs = project.active_identity_pairs(&mesh.identity_pairs);
    if !active_pairs.is_empty() {
        let explicit_bcs = collect_explicit_bc_boundaries(project, PhysicsKind::SolidMechanics);
        struct P2TriRec {
            nodes6: [u32; 6],
            pts: [DVec3; 3],
            outward: DVec3,
            mn: DVec3,
            mx: DVec3,
        }
        let tri6_shape = |l: [f64; 3]| -> [f64; 6] {
            [
                l[0] * (2.0 * l[0] - 1.0),
                l[1] * (2.0 * l[1] - 1.0),
                l[2] * (2.0 * l[2] - 1.0),
                4.0 * l[0] * l[1],
                4.0 * l[1] * l[2],
                4.0 * l[2] * l[0],
            ]
        };
        let build_p2_tris = |dom: usize, bnds: &[u32]| -> Vec<P2TriRec> {
            let mut out = Vec::new();
            for (fi, (f, opt_n)) in mesh.boundary_faces.iter().zip(&face_normals).enumerate() {
                if is_virtual_axi_face(fi) {
                    continue;
                }
                let Some(outward) = *opt_n else { continue };
                if f.domain as usize != dom
                    || !bnds.contains(&f.boundary_id)
                    || explicit_bcs.contains(&f.boundary_id)
                {
                    continue;
                }
                let p0 = DVec3::from_array(mesh.nodes[f.tri[0] as usize]);
                let p1 = DVec3::from_array(mesh.nodes[f.tri[1] as usize]);
                let p2v = DVec3::from_array(mesh.nodes[f.tri[2] as usize]);
                out.push(P2TriRec {
                    nodes6: p2.tri6(f.tri),
                    pts: [p0, p1, p2v],
                    outward,
                    mn: p0.min(p1).min(p2v),
                    mx: p0.max(p1).max(p2v),
                });
            }
            out
        };

        let tol = mesh.contact_tol;
        let pad = DVec3::splat(tol);
        let q_rule: &[([f64; 3], f64)] = if is_axi { &TRI_Q7 } else { &TRI_Q6 };

        for pair in &active_pairs {
            let src_tris = build_p2_tris(pair.domain_a, &pair.source_boundaries);
            let dst_tris = build_p2_tris(pair.domain_b, &pair.destination_boundaries);
            if src_tris.is_empty() || dst_tris.is_empty() {
                continue;
            }
            let mut h_sum = 0.0;
            let mut h_cnt = 0usize;
            let mut c_min = DVec3::splat(f64::INFINITY);
            let mut c_max = DVec3::splat(f64::NEG_INFINITY);
            for t in src_tris.iter().chain(dst_tris.iter()) {
                h_sum += (t.pts[1] - t.pts[0]).length()
                    + (t.pts[2] - t.pts[1]).length()
                    + (t.pts[0] - t.pts[2]).length();
                h_cnt += 3;
                c_min = c_min.min(t.mn);
                c_max = c_max.max(t.mx);
            }
            let h_avg = (h_sum / h_cnt.max(1) as f64).max(1e-9);
            let ka = dom_e.get(pair.domain_a).copied().unwrap_or(1.0);
            let kb = dom_e.get(pair.domain_b).copied().unwrap_or(1.0);
            let k_pair = (0.5 * (ka + kb)).max(1e-30);
            let normal_only_kn = if !pair.contact_stiffness.trim().is_empty() {
                let kn = expr::eval(&pair.contact_stiffness, params)
                    .map_err(|e| format!("一致对 '{}' 的法向接触刚度 kn '{}': {e}", pair.name, pair.contact_stiffness))?;
                if !(kn.is_finite() && kn > 0.0) {
                    return Err(format!("一致对 '{}' 的法向接触刚度 kn 必须为正数（当前 {kn}）", pair.name));
                }
                Some(kn)
            } else {
                None
            };
            let eff_gamma = normal_only_kn.unwrap_or(2.0e3 * k_pair / h_avg);

            let mut grid = UniformGrid3D::new(c_min - pad, c_max + pad, dst_tris.len(), 24);
            for (ti, t) in dst_tris.iter().enumerate() {
                grid.insert(t.mn - pad, t.mx + pad, ti);
            }
            let mut visited = vec![0u32; dst_tris.len()];
            let mut stamp = 0u32;

            for st in &src_tris {
                grid.query_unique(st.mn - pad, st.mx + pad, &mut visited, &mut stamp, |ti| {
                    let dt = &dst_tris[ti];
                    if st.outward.dot(dt.outward) > -0.7 {
                        return false;
                    }
                    let Some(poly) = coplanar_triangle_overlap(st.pts, dt.pts, tol) else {
                        return false;
                    };
                    coupled_edges.push((st.nodes6[0], dt.nodes6[0]));
                    let idx12 = [
                        st.nodes6[0], st.nodes6[1], st.nodes6[2],
                        st.nodes6[3], st.nodes6[4], st.nodes6[5],
                        dt.nodes6[0], dt.nodes6[1], dt.nodes6[2],
                        dt.nodes6[3], dt.nodes6[4], dt.nodes6[5],
                    ];
                    let n_vec = [st.outward.x, st.outward.y, st.outward.z];
                    for k in 1..(poly.len() - 1) {
                        let v0 = poly[0];
                        let v1 = poly[k];
                        let v2 = poly[k + 1];
                        let sub_area = (v1 - v0).cross(v2 - v0).length() * 0.5;
                        if sub_area <= 0.0 {
                            continue;
                        }
                        for &(q, w_q) in q_rule {
                            let qp = v0 * q[0] + v1 * q[1] + v2 * q[2];
                            let Some(bs) = triangle_barycentric(qp, st.pts[0], st.pts[1], st.pts[2]) else {
                                continue;
                            };
                            let Some(bd) = triangle_barycentric(qp, dt.pts[0], dt.pts[1], dt.pts[2]) else {
                                continue;
                            };
                            let ns = tri6_shape(bs);
                            let nd = tri6_shape(bd);
                            let q_scale = if is_axi {
                                sub_area * w_q * eff_gamma * TAU * qp.x.max(0.0)
                            } else {
                                sub_area * w_q * eff_gamma
                            };
                            let c12 = [
                                ns[0], ns[1], ns[2], ns[3], ns[4], ns[5],
                                -nd[0], -nd[1], -nd[2], -nd[3], -nd[4], -nd[5],
                            ];
                            for a in 0..12 {
                                let ca = c12[a];
                                if ca == 0.0 {
                                    continue;
                                }
                                for b in 0..12 {
                                    let cb = c12[b];
                                    if cb == 0.0 {
                                        continue;
                                    }
                                    if normal_only_kn.is_some() {
                                        for d1 in 0..3u32 {
                                            if is_axi && d1 == 1 {
                                                continue;
                                            }
                                            for d2 in 0..3u32 {
                                                if is_axi && d2 == 1 {
                                                    continue;
                                                }
                                                let nn = n_vec[d1 as usize] * n_vec[d2 as usize];
                                                if nn.abs() > 1e-18 {
                                                    triplets.push((
                                                        idx12[a] * 3 + d1,
                                                        idx12[b] * 3 + d2,
                                                        q_scale * ca * cb * nn,
                                                    ));
                                                }
                                            }
                                        }
                                    } else {
                                        for d in 0..3u32 {
                                            if is_axi && d == 1 {
                                                continue;
                                            }
                                            triplets.push((
                                                idx12[a] * 3 + d,
                                                idx12[b] * 3 + d,
                                                q_scale * ca * cb,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    false
                });
            }
        }
    }
    solid_2d::apply_2d_out_of_plane_constraints_nodes(
        formulation,
        &p2.nodes,
        &mut triplets,
        &mut is_dirichlet,
        &mut dir_value,
    )?;

    Ok((
        p2,
        SolidAssembly {
            triplets,
            rhs,
            is_dirichlet,
            dir_value,
            coupled_edges,
            oblique_rollers,
        },
    ))
}

/// Assemble exact consistent P2 tet10 mass matrix triplets (size `3 * p2.nodes.len()`).
pub(super) fn assemble_solid_p2_mass_triplets(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    p2: &P2Mesh,
    cancel: &AtomicBool,
) -> Result<Vec<(u32, u32, f64)>, String> {
    let formulation = project.physics.solid.formulation;
    let is_axi = formulation == SolidFormulation::Axisymmetric2D;
    let active_comps: &[usize] = match formulation {
        SolidFormulation::Full3D => &[0, 1, 2],
        SolidFormulation::PlaneStress | SolidFormulation::PlaneStrain => &[0, 1],
        SolidFormulation::Axisymmetric2D => &[0, 2],
    };
    let mut rho_exprs = Vec::with_capacity(project.materials.len());
    for mat in &project.materials {
        let re = expr::parse(&mat.rho)
            .map_err(|e| format!("材料 '{}' 密度 ρ '{}': {e}", mat.name, mat.rho))?;
        rho_exprs.push(re);
    }
    let m_ref = p2_tet_ref_mass_matrix();
    let m_l = if is_axi { Some(p2_tet_ref_mass_weighted_by_l()) } else { None };
    let dof = 3 * p2.nodes.len();
    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 10 * 10 * active_comps.len() + dof);
    // Seed zero diagonals for every DOF so CSR always contains full diagonal slots
    // even when out-of-plane DOFs are omitted in 2D formulations.
    for d in 0..dof {
        triplets.push((d as u32, d as u32, 0.0));
    }
    for (ti, t) in mesh.tets.iter().enumerate() {
        if ti % 1024 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let Some((pts, vol, _, centroid, _dom, mid)) =
            p2_tet_geom_and_mat(mesh, features, ti, *t, rho_exprs.len())
        else {
            continue;
        };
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
        let rho = eval_spatial(&rho_exprs[mid], params, centroid)?;
        if !(rho > 0.0 && rho.is_finite()) {
            return Err(format!("材料密度 ρ 必须为正数（当前 {rho:.3e}）"));
        }
        let scale = if is_axi { TAU * rho * vol } else { rho * vol };
        let t10 = p2.tets10[ti];
        let r_verts = [pts[0].x.max(0.0), pts[1].x.max(0.0), pts[2].x.max(0.0), pts[3].x.max(0.0)];
        for a in 0..10 {
            let ga = (t10[a] as usize) * 3;
            for b in 0..10 {
                let m_ab = if let Some(ref ml) = m_l {
                    r_verts[0] * ml[0][a][b]
                        + r_verts[1] * ml[1][a][b]
                        + r_verts[2] * ml[2][a][b]
                        + r_verts[3] * ml[3][a][b]
                } else {
                    m_ref[a][b]
                };
                let val = scale * m_ab;
                if val.abs() > 1e-30 {
                    let gb = (t10[b] as usize) * 3;
                    for &c in active_comps {
                        triplets.push(((ga + c) as u32, (gb + c) as u32, val));
                    }
                }
            }
        }
    }
    Ok(triplets)
}

#[inline]
fn tet_vertex_pts(mesh: &MeshData, ti: usize) -> ([u32; 4], [DVec3; 4]) {
    let vnodes = mesh.tets[ti];
    let pts = [
        DVec3::from_array(mesh.nodes[vnodes[0] as usize]),
        DVec3::from_array(mesh.nodes[vnodes[1] as usize]),
        DVec3::from_array(mesh.nodes[vnodes[2] as usize]),
        DVec3::from_array(mesh.nodes[vnodes[3] as usize]),
    ];
    (vnodes, pts)
}

/// Evaluate P2 tet10 Voigt stress `[σ_xx, σ_yy, σ_zz, σ_xy, σ_yz, σ_xz]` at barycentric coordinates `l`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn p2_tet_stress_voigt_at_bary(
    formulation: SolidFormulation,
    pts: [DVec3; 4],
    gl: [DVec3; 4],
    t10: [u32; 10],
    u_p2: &[[f64; 3]],
    dmat: &[[f64; 6]; 6],
    eps_th: f64,
    l: [f64; 4],
) -> [f64; 6] {
    let grads = p2_tet_grads(l, gl);
    let mut exx = 0.0;
    let mut eyy = 0.0;
    let mut ezz = 0.0;
    let mut gxy = 0.0;
    let mut gyz = 0.0;
    let mut gzx = 0.0;
    for a in 0..10 {
        let u = u_p2[t10[a] as usize];
        let g = grads[a];
        exx += g.x * u[0];
        eyy += g.y * u[1];
        ezz += g.z * u[2];
        gxy += g.y * u[0] + g.x * u[1];
        gyz += g.z * u[1] + g.y * u[2];
        gzx += g.z * u[0] + g.x * u[2];
    }
    let eps = match formulation {
        SolidFormulation::Axisymmetric2D => {
            let rq = pts[0].x * l[0] + pts[1].x * l[1] + pts[2].x * l[2] + pts[3].x * l[3];
            let ett = if rq > 1e-7 {
                let n10 = p2_tet_values(l);
                let mut ur = 0.0;
                for a in 0..10 {
                    ur += n10[a] * u_p2[t10[a] as usize][0];
                }
                ur / rq
            } else {
                exx
            };
            [exx - eps_th, ett - eps_th, ezz - eps_th, 0.0, 0.0, gzx]
        }
        SolidFormulation::PlaneStress => [exx - eps_th, eyy - eps_th, 0.0, gxy, 0.0, 0.0],
        SolidFormulation::Full3D | SolidFormulation::PlaneStrain => {
            [exx - eps_th, eyy - eps_th, ezz - eps_th, gxy, gyz, gzx]
        }
    };
    let mut sig = [0.0f64; 6];
    for r in 0..6 {
        for c in 0..6 {
            sig[r] += dmat[r][c] * eps[c];
        }
    }
    sig
}

#[inline]
pub(crate) fn voigt_normal_traction(s: [f64; 6], outward: DVec3) -> f64 {
    let (nx, ny, nz) = (outward.x, outward.y, outward.z);
    let tx = s[0] * nx + s[3] * ny + s[5] * nz;
    let ty = s[3] * nx + s[1] * ny + s[4] * nz;
    let tz = s[5] * nx + s[4] * ny + s[2] * nz;
    tx * nx + ty * ny + tz * nz
}

/// Evaluate P2 normal traction `(σ · n) · n` at the 3 corner vertices of boundary face `face_tri`
/// belonging to parent tetrahedron `ti`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn p2_tet_face_normal_traction_corners(
    formulation: SolidFormulation,
    mesh: &MeshData,
    p2: &P2Mesh,
    u_p2: &[[f64; 3]],
    ti: usize,
    face_tri: [u32; 3],
    dmat: &[[f64; 6]; 6],
    eps_th: f64,
    outward: DVec3,
) -> Option<[f64; 3]> {
    let (vnodes, pts) = tet_vertex_pts(mesh, ti);
    let (_, gl) = tet_shape_grads(pts)?;
    let t10 = p2.tets10[ti];
    let mut out = [0.0f64; 3];
    for (k, &fnid) in face_tri.iter().enumerate() {
        let local_v = vnodes.iter().position(|&v| v == fnid)?;
        let mut l = [0.0f64; 4];
        l[local_v] = 1.0;
        let sig = p2_tet_stress_voigt_at_bary(formulation, pts, gl, t10, u_p2, dmat, eps_th, l);
        out[k] = voigt_normal_traction(sig, outward);
    }
    Some(out)
}

fn integrate_axi_sub_tris(
    r_face: [f64; 3],
    sub_tris: &[([f64; 3], [f64; 3], [f64; 3], f64)],
    inv_ty_tau: f64,
    eval_tn: impl Fn([f64; 3], f64) -> f64,
) -> Option<(f64, f64)> {
    const A1: f64 = 0.816_847_572_980_458_5;
    const B1: f64 = 0.091_576_213_509_770_75;
    const W1: f64 = 0.109_951_743_655_321_87;
    const A2: f64 = 0.108_103_018_168_070_23;
    const B2: f64 = 0.445_948_490_915_964_9;
    const W2: f64 = 0.223_381_589_678_011_46;
    const TRI_Q6: [([f64; 3], f64); 6] = [
        ([A1, B1, B1], W1),
        ([B1, A1, B1], W1),
        ([B1, B1, A1], W1),
        ([A2, B2, B2], W2),
        ([B2, A2, B2], W2),
        ([B2, B2, A2], W2),
    ];
    let mut area_sum = 0.0;
    let mut flux_sum = 0.0;
    for &(ba, bb, bc, sub_area) in sub_tris {
        if sub_area < 1e-26 || !sub_area.is_finite() {
            continue;
        }
        for &(q, qw) in &TRI_Q6 {
            let wf = [
                ba[0] * q[0] + bb[0] * q[1] + bc[0] * q[2],
                ba[1] * q[0] + bb[1] * q[1] + bc[1] * q[2],
                ba[2] * q[0] + bb[2] * q[1] + bc[2] * q[2],
            ];
            let rq = (r_face[0] * wf[0] + r_face[1] * wf[1] + r_face[2] * wf[2]).max(0.0);
            let tn = eval_tn(wf, rq);
            let da = rq * sub_area * qw * inv_ty_tau;
            area_sum += da;
            flux_sum += tn * da;
        }
    }
    if area_sum <= 1e-26 {
        None
    } else {
        Some((area_sum, flux_sum))
    }
}

/// Integrate axisymmetric P2 normal traction `∫ (σ · n)·n * (2πr / t_y) dA` over one or more
/// exposed sub-triangles (expressed in barycentric coordinates of `face_tri`) using 6-point
/// degree-4 positive-weight interior Dunavant quadrature (`TRI_Q6`). Returns `(eff_area, face_int)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn p2_tet_face_axi_normal_traction_integral(
    mesh: &MeshData,
    p2: &P2Mesh,
    u_p2: &[[f64; 3]],
    ti: usize,
    face_tri: [u32; 3],
    sub_tris: &[([f64; 3], [f64; 3], [f64; 3], f64)],
    inv_ty_tau: f64,
    dmat: &[[f64; 6]; 6],
    eps_th: f64,
    outward: DVec3,
) -> Option<(f64, f64)> {
    let (vnodes, pts) = tet_vertex_pts(mesh, ti);
    let (_, gl) = tet_shape_grads(pts)?;
    let t10 = p2.tets10[ti];
    let c0 = vnodes.iter().position(|&v| v == face_tri[0])?;
    let c1 = vnodes.iter().position(|&v| v == face_tri[1])?;
    let c2 = vnodes.iter().position(|&v| v == face_tri[2])?;
    let r_face = [pts[c0].x, pts[c1].x, pts[c2].x];
    integrate_axi_sub_tris(r_face, sub_tris, inv_ty_tau, |wf, _| {
        let mut l = [0.0f64; 4];
        l[c0] = wf[0];
        l[c1] = wf[1];
        l[c2] = wf[2];
        let sig = p2_tet_stress_voigt_at_bary(
            SolidFormulation::Axisymmetric2D,
            pts,
            gl,
            t10,
            u_p2,
            dmat,
            eps_th,
            l,
        );
        voigt_normal_traction(sig, outward)
    })
}

/// Integrate axisymmetric P1 elastic (including below-yield J2) normal traction
/// `∫ (σ · n)·n * (2πr / t_y) dA` over exposed sub-triangles using exact boundary hoop strain
/// `ε_θθ(q) = u_r(q) / r_q` rather than tet-centroid averaging.
#[allow(clippy::too_many_arguments)]
pub(crate) fn p1_tet_face_axi_normal_traction_integral(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    ti: usize,
    face_tri: [u32; 3],
    sub_tris: &[([f64; 3], [f64; 3], [f64; 3], f64)],
    inv_ty_tau: f64,
    dmat: &[[f64; 6]; 6],
    eps_th: f64,
    outward: DVec3,
) -> Option<(f64, f64)> {
    let (vnodes, pts) = tet_vertex_pts(mesh, ti);
    let (_, gl) = tet_shape_grads(pts)?;
    let c0 = vnodes.iter().position(|&v| v == face_tri[0])?;
    let c1 = vnodes.iter().position(|&v| v == face_tri[1])?;
    let c2 = vnodes.iter().position(|&v| v == face_tri[2])?;
    let mut eps_rr = 0.0;
    let mut eps_zz = 0.0;
    let mut gamma_rz = 0.0;
    for a in 0..4 {
        let u = disp[vnodes[a] as usize];
        eps_rr += gl[a].x * u[0];
        eps_zz += gl[a].z * u[2];
        gamma_rz += gl[a].z * u[0] + gl[a].x * u[2];
    }
    let r_face = [pts[c0].x, pts[c1].x, pts[c2].x];
    let ur_face = [
        disp[vnodes[c0] as usize][0],
        disp[vnodes[c1] as usize][0],
        disp[vnodes[c2] as usize][0],
    ];
    integrate_axi_sub_tris(r_face, sub_tris, inv_ty_tau, |wf, rq| {
        let ur_q = ur_face[0] * wf[0] + ur_face[1] * wf[1] + ur_face[2] * wf[2];
        let eps_tt = if rq > 1e-12 { ur_q / rq } else { eps_rr };
        let strain = [eps_rr - eps_th, eps_tt - eps_th, eps_zz - eps_th, 0.0, 0.0, gamma_rz];
        let mut sig = [0.0f64; 6];
        for i in 0..6 {
            for k in 0..6 {
                sig[i] += dmat[i][k] * strain[k];
            }
        }
        voigt_normal_traction(sig, outward)
    })
}

/// Compute volume-averaged vertex von Mises stress [Pa] from a P2 displacement vector `u_p2` (len `3 * p2.nodes.len()`).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_solid_p2_von_mises(
    formulation: SolidFormulation,
    mesh: &MeshData,
    p2: &P2Mesh,
    u_p2: &[f64],
    mat_exprs: &[(Expr, Expr)],
    thermal: Option<(&[f64], &[Expr], f64)>,
    features: &[ResolvedFeature],
    params: &HashMap<String, f64>,
) -> Result<Vec<f64>, String> {
    let n = mesh.nodes.len();
    let mut vm_acc = vec![0.0f64; n];
    let mut vol_acc = vec![0.0f64; n];
    const VERTEX_BARY: [[f64; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for (ti, t) in mesh.tets.iter().enumerate() {
        let vnodes = *t;
        let Some((pts, vol, gl, centroid, _dom, mid)) =
            p2_tet_geom_and_mat(mesh, features, ti, vnodes, mat_exprs.len())
        else {
            continue;
        };
        let e_val = eval_spatial(&mat_exprs[mid].0, params, centroid)?;
        let nu_val = eval_spatial(&mat_exprs[mid].1, params, centroid)?;
        let dmat = solid_2d::elasticity_matrix_for_formulation(formulation, e_val, nu_val)?;
        let eps_th = match thermal {
            Some((temp, cte_exprs, t_ref)) => {
                eval_tet_thermal_strain(mesh, features, cte_exprs, params, ti, vnodes, centroid, temp, t_ref)?
            }
            None => 0.0,
        };
        let t10 = p2.tets10[ti];
        for (vi, &l) in VERTEX_BARY.iter().enumerate() {
            let grads = p2_tet_grads(l, gl);
            let mut exx = 0.0;
            let mut eyy = 0.0;
            let mut ezz = 0.0;
            let mut gxy = 0.0;
            let mut gyz = 0.0;
            let mut gzx = 0.0;
            for a in 0..10 {
                let base = 3 * (t10[a] as usize);
                let ux = u_p2[base];
                let uy = u_p2[base + 1];
                let uz = u_p2[base + 2];
                let g = grads[a];
                exx += g.x * ux;
                eyy += g.y * uy;
                ezz += g.z * uz;
                gxy += g.y * ux + g.x * uy;
                gyz += g.z * uy + g.y * uz;
                gzx += g.z * ux + g.x * uz;
            }
            let eps = match formulation {
                SolidFormulation::Axisymmetric2D => {
                    let rv = pts[vi].x;
                    let ur_v = u_p2[3 * (vnodes[vi] as usize)];
                    let ett = if rv > 1e-7 { ur_v / rv } else { exx };
                    [exx - eps_th, ett - eps_th, ezz - eps_th, 0.0, 0.0, gzx]
                }
                SolidFormulation::PlaneStress => [exx - eps_th, eyy - eps_th, 0.0, gxy, 0.0, 0.0],
                SolidFormulation::Full3D | SolidFormulation::PlaneStrain => {
                    [exx - eps_th, eyy - eps_th, ezz - eps_th, gxy, gyz, gzx]
                }
            };
            let mut sig = [0.0f64; 6];
            for r in 0..6 {
                for c in 0..6 {
                    sig[r] += dmat[r][c] * eps[c];
                }
            }
            let sxx = sig[0];
            let syy = sig[1];
            let szz = sig[2];
            let sxy = sig[3];
            let syz = sig[4];
            let szx = sig[5];
            let vm = (0.5
                * ((sxx - syy).powi(2) + (syy - szz).powi(2) + (szz - sxx).powi(2))
                + 3.0 * (sxy * sxy + syz * syz + szx * szx))
                .max(0.0)
                .sqrt();
            let w_elem = if formulation == SolidFormulation::Axisymmetric2D {
                TAU * centroid.x.max(1e-12) * vol
            } else {
                vol
            };
            let nid = vnodes[vi] as usize;
            vm_acc[nid] += w_elem * vm;
            vol_acc[nid] += w_elem;
        }
    }
    for i in 0..n {
        if vol_acc[i] > 1e-30 {
            vm_acc[i] /= vol_acc[i];
        }
    }
    Ok(vm_acc)
}

/// Solve steady P2 structural mechanics (supports optional coupled thermal strain).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_solid_p2_steady(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    temperature: Option<&[f64]>,
    potential: Option<Arc<Vec<f64>>>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(usize, f64, f64),
) -> Result<(FieldResult, SolveStats, Vec<ConvergencePoint>), String> {
    let start = Instant::now();
    let mat_exprs = parse_solid_materials(project)?;
    let cte_data = if temperature.is_some() {
        let ctes = parse_solid_cte(project)?;
        let t_ref = expr::eval(&project.physics.solid.ref_temperature, params)
            .map_err(|e| format!("参考温度 T_ref '{}': {e}", project.physics.solid.ref_temperature))?;
        Some((ctes, t_ref))
    } else {
        None
    };
    let thermal_ctx = cte_data.as_ref().map(|(c, r)| (c.as_slice(), *r));
    let (p2, mut sys) = assemble_solid_p2_system(
        project,
        params,
        mesh,
        features,
        &mat_exprs,
        temperature,
        thermal_ctx.as_ref(),
        cancel,
    )?;
    let formulation = project.physics.solid.formulation;
    validate_p2_rigid_body_constraints(formulation, mesh, &sys)?;
    let dof = 3 * p2.nodes.len();
    let mut k_mat = Csr::from_triplets(dof, sys.triplets)?;
    k_mat.apply_dirichlet(&sys.is_dirichlet, &sys.dir_value, &mut sys.rhs);
    let tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-8)
        .clamp(1e-12, 1e-2);
    let max_iter = project.study.max_iterations.clamp(50, 50_000);
    let (u_p2, conv, converged) = super::solve_linear_solid_symmetric(
        project,
        &k_mat,
        &sys.rhs,
        &sys.is_dirichlet,
        &sys.dir_value,
        tol,
        max_iter,
        cancel,
        on_progress,
    )?;
    let n = mesh.nodes.len();
    let mut disp = Vec::with_capacity(n);
    let mut mag = Vec::with_capacity(n);
    for i in 0..n {
        let u = [u_p2[3 * i], u_p2[3 * i + 1], u_p2[3 * i + 2]];
        mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
        disp.push(u);
    }
    let thermal_vm = match (temperature, &cte_data) {
        (Some(t), Some((c, r))) => Some((t, c.as_slice(), *r)),
        _ => None,
    };
    let vm = compute_solid_p2_von_mises(formulation, mesh, &p2, &u_p2, &mat_exprs, thermal_vm, features, params)?;
    let mut result = FieldResult::from_values(mag, project.physics.kind)?;
    let p2_disp: Vec<[f64; 3]> = (0..p2.nodes.len())
        .map(|i| [u_p2[3 * i], u_p2[3 * i + 1], u_p2[3 * i + 2]])
        .collect();
    result.displacement = Some(Arc::new(disp));
    result.p2_displacement = Some(Arc::new(p2_disp));
    result.von_mises = Some(Arc::new(vm));
    result.secondary_values = potential;
    result.is_p2 = true;
    let dir_count = sys.is_dirichlet.iter().filter(|&&d| d).count();
    let stats = SolveStats {
        iterations: conv.last().map(|c| c.iter).unwrap_or(0),
        final_rel_residual: conv.last().map(|c| c.rel_residual).unwrap_or(0.0),
        initial_residual: conv.first().map(|c| c.residual).unwrap_or(0.0),
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
        dof,
        nnz: k_mat.values.len(),
        dirichlet_nodes: dir_count,
        converged,
        max_iterations: max_iter,
        external: false,
    };
    Ok((result, stats, conv))
}

#[inline]
pub(super) fn uses_p2(project: &Project) -> bool {
    project.mesh.element_order == ElementOrder::QuadraticP2
}
