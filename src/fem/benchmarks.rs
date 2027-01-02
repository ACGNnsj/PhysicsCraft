//! Quantitative analytical & classical numerical verification benchmarks.
//!
//! Covers:
//! 1. 1D steady heat conduction with uniform source + Robin convection (exact analytical + mesh convergence + energy balance)
//! 2. 1D transient heat conduction Fourier series cooling (exact analytical + BDF2/CN vs BDF1 accuracy)
//! 3. 3D P2 cantilever beam vs Timoshenko analytical deflection + linear load/modulus scaling
//! 4. 3D Euler column linear buckling vs analytical P_cr = pi^2 E I / (4 L^2) + E-scaling
//! 5. 3D J2 elastoplastic uniaxial bar (free Poisson contraction) vs exact analytical elastic + plastic regimes
//! 6. 3D Poiseuille laminar duct flow (mass conservation, peak velocity ratio, creeping-flow viscosity scaling)
//! 7. 3D SIMP topology optimization (compliance reduction + volume-weighted fraction conservation)
//! 8. Geometric unit-scaling invariance (m vs mm-scaled heat & elasticity problems)

use super::*;
use crate::model::{
    ElementOrder, FluidBc, FluidBcKind, GeometryFeature, GeometryKind, HeatBc, HeatBcKind,
    LinearSolverKind, MeshPreset, PhysicsKind, Project, SolidBc, SolidBcKind, StudyKind,
    TimeStepperKind,
};

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

pub(crate) fn box_project(w: &str, d: &str, h: &str, kind: PhysicsKind, preset: MeshPreset) -> Project {
    let mut p = Project::blank();
    p.physics.kind = kind;
    p.mesh.preset = preset;
    p.geometry = vec![GeometryFeature {
        name: "BenchmarkBox".into(),
        kind: GeometryKind::Box {
            width: w.into(),
            depth: d.into(),
            height: h.into(),
        },
        position: ["0".into(), "0".into(), "0".into()],
        material: 0,
    }];
    p
}

pub(crate) fn bnd_by_tag(mesh: &MeshData, tag: &str) -> u32 {
    mesh.boundaries
        .iter()
        .find(|b| b.name.contains(tag))
        .unwrap_or_else(|| panic!("boundary with tag {tag} not found"))
        .id
}

#[test]
fn benchmark_heat_1d_source_robin_analytical_and_mesh_convergence() {
    // Slab x in [-L/2, L/2] mapped to xi = x + L/2 in [0, L]
    // T(0) = T0, uniform heat source Q, Robin convection h*(T - T_inf) at xi = L, insulated sides.
    let (l, w, h_z) = (0.20f64, 0.04f64, 0.04f64);
    let (k, q_vol, h_conv, t0, t_inf) = (50.0f64, 2.0e5f64, 250.0f64, 300.0f64, 290.0f64);
    let c1 = (q_vol * l / k + (h_conv / k) * (t_inf - t0 + q_vol * l * l / (2.0 * k)))
        / (1.0 + h_conv * l / k);
    let t_exact = |x: f64| -> f64 {
        let xi = x + 0.5 * l;
        t0 - (q_vol / (2.0 * k)) * xi * xi + c1 * xi
    };

    let mut l2_errors = Vec::new();
    for preset in [MeshPreset::ExtremelyCoarse, MeshPreset::Coarser, MeshPreset::Normal] {
        let mut p = box_project("0.20", "0.04", "0.04", PhysicsKind::HeatTransfer, preset);
        p.materials[0].k = format!("{k}");
        p.physics.heat.domain_sources[0].expression = format!("{q_vol}");
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: bx0,
                kind: HeatBcKind::Temperature,
                value: format!("{t0}"),
                h: "0".into(),
                t_inf: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            HeatBc {
                id: 2,
                boundary: bx1,
                kind: HeatBcKind::Convection,
                value: "0".into(),
                h: format!("{h_conv}"),
                t_inf: format!("{t_inf}"),
                selection: None,
                named_selection_id: None,
            },
        ];

        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &no_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "heat solve did not converge for {preset:?}");

        let (mut sq_err, mut sq_ref) = (0.0f64, 0.0f64);
        for (i, pt) in mesh.nodes.iter().enumerate() {
            let te = t_exact(pt[0]);
            let dt = res.values[i] - te;
            sq_err += dt * dt;
            sq_ref += (te - t0).powi(2);
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        l2_errors.push(rel_l2);

        if preset == MeshPreset::Normal {
            // Verify global energy balance: Q*V = q_base + q_conv
            // Exact analytical outgoing fluxes at xi=0 and xi=L:
            let area = w * h_z;
            let q_gen = q_vol * l * area;
            // Average T on +X face -> convective outflow h * A * (T_avg - T_inf)
            let mut sum_t_conv = 0.0;
            let mut area_conv = 0.0;
            for tri in &mesh.boundary_faces {
                if tri.boundary_id == bx1 {
                    let a = DVec3::from_array(mesh.nodes[tri.tri[0] as usize]);
                    let b = DVec3::from_array(mesh.nodes[tri.tri[1] as usize]);
                    let c = DVec3::from_array(mesh.nodes[tri.tri[2] as usize]);
                    let tri_area = 0.5 * (b - a).cross(c - a).length();
                    let t_avg = (res.values[tri.tri[0] as usize]
                        + res.values[tri.tri[1] as usize]
                        + res.values[tri.tri[2] as usize])
                        / 3.0;
                    sum_t_conv += tri_area * t_avg;
                    area_conv += tri_area;
                }
            }
            let q_conv_num = h_conv * (sum_t_conv - area_conv * t_inf);
            let q_conv_exact = h_conv * area * (t_exact(0.5 * l) - t_inf);
            let conv_rel_err = ((q_conv_num - q_conv_exact) / q_conv_exact.abs()).abs();
            assert!(
                conv_rel_err < 0.015,
                "convective outflow mismatch: num={q_conv_num:.4} W vs exact={q_conv_exact:.4} W (Q_gen={q_gen:.4} W)"
            );

            // Independently integrate conductive heat outflow across the fixed-T (-X) face:
            // q_base = integral_{-X} (-k * grad(T) . n_out) dA, with n_out = (-1, 0, 0).
            let mut face_to_tet: HashMap<[u32; 3], usize> = HashMap::new();
            for (ti, tet) in mesh.tets.iter().enumerate() {
                let faces = [
                    [tet[0], tet[1], tet[2]],
                    [tet[0], tet[1], tet[3]],
                    [tet[0], tet[2], tet[3]],
                    [tet[1], tet[2], tet[3]],
                ];
                for mut f in faces {
                    f.sort_unstable();
                    face_to_tet.insert(f, ti);
                }
            }
            let n_base = DVec3::new(-1.0, 0.0, 0.0);
            let mut q_base_num = 0.0;
            for tri in &mesh.boundary_faces {
                if tri.boundary_id == bx0 {
                    let mut key = tri.tri;
                    key.sort_unstable();
                    let ti = *face_to_tet.get(&key).expect("boundary face must belong to a tet");
                    let tet = mesh.tets[ti];
                    let pts = [
                        DVec3::from_array(mesh.nodes[tet[0] as usize]),
                        DVec3::from_array(mesh.nodes[tet[1] as usize]),
                        DVec3::from_array(mesh.nodes[tet[2] as usize]),
                        DVec3::from_array(mesh.nodes[tet[3] as usize]),
                    ];
                    let (_, grads) = tet_shape_grads(pts).expect("non-degenerate tet");
                    let grad_t = grads[0] * res.values[tet[0] as usize]
                        + grads[1] * res.values[tet[1] as usize]
                        + grads[2] * res.values[tet[2] as usize]
                        + grads[3] * res.values[tet[3] as usize];
                    let a = DVec3::from_array(mesh.nodes[tri.tri[0] as usize]);
                    let b = DVec3::from_array(mesh.nodes[tri.tri[1] as usize]);
                    let c = DVec3::from_array(mesh.nodes[tri.tri[2] as usize]);
                    let tri_area = 0.5 * (b - a).cross(c - a).length();
                    q_base_num += (-k * grad_t.dot(n_base)) * tri_area;
                }
            }
            let balance_err = ((q_base_num + q_conv_num) - q_gen).abs() / q_gen;
            assert!(
                balance_err < 0.03,
                "global energy balance mismatch: q_base={q_base_num:.4} + q_conv={q_conv_num:.4} vs Q_gen={q_gen:.4} W (err={:.2}%)",
                balance_err * 100.0
            );
        }
    }

    assert!(
        l2_errors[2] < 0.005,
        "Normal mesh L2 relative error should be < 0.5%, got {:.4}%",
        l2_errors[2] * 100.0
    );
    assert!(
        l2_errors[2] < l2_errors[1] && l2_errors[1] < l2_errors[0],
        "expected monotonic mesh convergence: {l2_errors:?}"
    );
}

#[test]
fn benchmark_heat_1d_transient_analytical_fourier_series() {
    // 1D slab x in [-L/2, L/2] (xi = x + L/2 in [0, L]), uniform initial T_i = 400 K,
    // both ends fixed at T_w = 300 K for t > 0.
    // Exact solution: T(xi, t) = T_w + 4*(T_i - T_w)/pi * sum_{n=0..} sin((2n+1)pi xi/L)/(2n+1) * exp(-alpha*((2n+1)pi/L)^2 t)
    let (l, k, rho, cp) = (0.10f64, 50.0f64, 5000.0f64, 500.0f64);
    let alpha = k / (rho * cp); // 2e-5 m^2/s -> tau = L^2/(pi^2 alpha) ~ 50.66 s
    let (t_i, t_w, t_end) = (400.0f64, 300.0f64, 40.0f64);

    let t_exact = |x: f64, t: f64| -> f64 {
        let xi = x + 0.5 * l;
        let mut s = 0.0;
        for n in 0..40 {
            let m = (2 * n + 1) as f64;
            let lam = m * std::f64::consts::PI / l;
            s += (lam * xi).sin() / m * (-alpha * lam * lam * t).exp();
        }
        t_w + 4.0 * (t_i - t_w) / std::f64::consts::PI * s
    };

    let mut base = box_project("0.10", "0.02", "0.02", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    base.study.kind = StudyKind::Transient;
    base.physics.heat.domain_sources.clear();
    base.study.initial_temp = format!("{t_i}");
    base.study.time_step = "2.0".into();
    base.study.time_steps = 20; // t_end = 40 s
    base.materials[0].k = format!("{k}");
    base.materials[0].rho = format!("{rho}");
    base.materials[0].cp = format!("{cp}");
    let params = evaluate_project_parameters(&base).0;
    let features = resolve_features(&base, &params).unwrap();
    let mesh = generate_mesh(&base, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    base.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: bx0,
            kind: HeatBcKind::Temperature,
            value: format!("{t_w}"),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            boundary: bx1,
            kind: HeatBcKind::Temperature,
            value: format!("{t_w}"),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        },
    ];

    let eval_rel_l2 = |stepper: TimeStepperKind| -> f64 {
        let mut p = base.clone();
        p.study.time_stepper = stepper;
        let cases = solve_transient_cases(
            &p,
            &params,
            &mesh,
            &features,
            &no_cancel(),
            |_, _, _| {},
            |_, _, _, _, _, _| {},
        )
        .unwrap();
        let last = cases.last().unwrap();
        assert!(last.stats.converged, "transient heat solve did not converge for {stepper:?}");
        assert!((last.param_value.unwrap() - t_end).abs() < 1e-6);
        let (mut sq_e, mut sq_r) = (0.0, 0.0);
        for (i, pt) in mesh.nodes.iter().enumerate() {
            let te = t_exact(pt[0], t_end);
            let d = last.result.values[i] - te;
            sq_e += d * d;
            sq_r += (te - t_w).powi(2);
        }
        (sq_e / sq_r.max(1e-12)).sqrt()
    };

    let err_bdf1 = eval_rel_l2(TimeStepperKind::Bdf1);
    let err_bdf2 = eval_rel_l2(TimeStepperKind::Bdf2);
    let err_cn = eval_rel_l2(TimeStepperKind::CrankNicolson);

    assert!(
        err_bdf2 < 0.03 && err_cn < 0.03,
        "2nd-order transient schemes should match Fourier analytical solution within 3%: BDF2={err_bdf2:.4}, CN={err_cn:.4}"
    );
    assert!(
        err_bdf2 < err_bdf1 && err_cn < err_bdf1,
        "BDF2 ({err_bdf2:.4}) and CN ({err_cn:.4}) should beat BDF1 ({err_bdf1:.4}) against analytical solution"
    );
}

#[test]
fn benchmark_solid_p2_cantilever_timoshenko_and_linear_scaling() {
    let (l, b, h) = (1.0f64, 0.10f64, 0.10f64);
    let (e_val, nu) = (200e9f64, 0.30f64);
    let traction = -1.0e5f64; // Pa -> F = -1000 N
    let f_mag = traction.abs() * b * h;
    let i_y = b * h.powi(3) / 12.0;
    let g_mod = e_val / (2.0 * (1.0 + nu));
    let kappa = 5.0 / 6.0;
    let delta_timo = f_mag * l.powi(3) / (3.0 * e_val * i_y) + f_mag * l / (kappa * g_mod * b * h);

    let run_tip = |e_str: &str, tz_str: &str| -> f64 {
        let mut p = box_project("1.0", "0.10", "0.10", PhysicsKind::SolidMechanics, MeshPreset::Coarser);
        p.mesh.element_order = ElementOrder::QuadraticP2;
        p.materials[0].youngs_modulus = e_str.into();
        p.materials[0].poisson_ratio = format!("{nu}");
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: bx0,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: bx1,
                kind: SolidBcKind::BoundaryLoad,
                values: ["0".into(), "0".into(), tz_str.into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &no_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        let disp = res.displacement.as_ref().unwrap();
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for (i, pt) in mesh.nodes.iter().enumerate() {
            if (pt[0] - 0.5 * l).abs() < 1e-5 {
                sum += -disp[i][2];
                cnt += 1;
            }
        }
        sum / cnt.max(1) as f64
    };

    let d1 = run_tip("200e9", "-1e5");
    let d_2f = run_tip("200e9", "-2e5");
    let d_2e = run_tip("400e9", "-1e5");

    let rel_err = ((d1 - delta_timo) / delta_timo).abs();
    assert!(
        rel_err < 0.06,
        "P2 cantilever tip deflection {d1:.5e} vs Timoshenko analytical {delta_timo:.5e} (err={:.2}%)",
        rel_err * 100.0
    );
    assert!(
        ((d_2f / d1) - 2.0).abs() < 1e-4,
        "linear load scaling violated: d(2F)/d(F) = {}",
        d_2f / d1
    );
    assert!(
        ((d_2e / d1) - 0.5).abs() < 1e-4,
        "inverse modulus scaling violated: d(2E)/d(E) = {}",
        d_2e / d1
    );
}

#[test]
fn benchmark_euler_buckling_analytical_and_modulus_scaling() {
    // Cantilever column L = 0.40 m, b = h = 0.05 m, compressive traction p0 = 1e6 Pa (P_applied = 2500 N).
    // Analytical Euler critical load: P_cr = pi^2 E I / (4 L^2).
    let (l, b, h) = (0.40f64, 0.05f64, 0.05f64);
    let (e_val, p_trac) = (200e9f64, 1.0e6f64);
    let i_min = b * h.powi(3) / 12.0;
    let p_euler = std::f64::consts::PI.powi(2) * e_val * i_min / (4.0 * l * l);
    let p_applied = p_trac * b * h;
    let lam_euler = p_euler / p_applied;

    let run_lam = |e_str: &str, preset: MeshPreset| -> f64 {
        let mut p = box_project("0.40", "0.05", "0.05", PhysicsKind::SolidMechanics, preset);
        p.study.kind = StudyKind::LinearBuckling;
        p.study.buckling_modes = 2;
        p.mesh.element_order = ElementOrder::LinearP1;
        p.materials[0].youngs_modulus = e_str.into();
        p.materials[0].poisson_ratio = "0.3".into();
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: bx0,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: bx1,
                kind: SolidBcKind::BoundaryLoad,
                values: [format!("-{p_trac}"), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let modes = buckling::solve_linear_buckling_cases(
            &p,
            &params,
            &mesh,
            &features,
            &no_cancel(),
            |_, _, _| {},
        )
        .unwrap();
        modes[0].result.buckling_factor.unwrap()
    };

    let lam_coarse = run_lam("200e9", MeshPreset::Coarser);
    let lam_finer = run_lam("200e9", MeshPreset::Normal);
    let lam_2e = run_lam("400e9", MeshPreset::Coarser);

    // Conforming P1 FEM approaches Euler load from above as mesh refines:
    // enforce strict refinement reduction AND an explicit upper bound against lam_euler.
    assert!(
        lam_finer < lam_coarse,
        "buckling factor must strictly decrease under mesh refinement: coarse={lam_coarse:.2}, finer={lam_finer:.2} (euler={lam_euler:.2})"
    );
    assert!(
        lam_finer >= lam_euler * 0.95 && lam_finer <= lam_euler * 1.80,
        "buckling factor {lam_finer:.2} out of bounded range relative to Euler analytical {lam_euler:.2} (ratio={:.3})",
        lam_finer / lam_euler
    );
    assert!(
        ((lam_2e / lam_coarse) - 2.0).abs() < 1e-3,
        "Euler buckling load must scale linearly with E: lam(2E)/lam(E) = {}",
        lam_2e / lam_coarse
    );
}

#[test]
fn benchmark_j2_elastoplastic_uniaxial_exact_analytical() {
    // True 1D uniaxial stress state (free Poisson contraction via symmetry rollers on -X, -Y, -Z):
    // Elastic (sigma < sigma_y): eps_p = 0, u_x(L) = sigma * L / E
    // Plastic (sigma > sigma_y): eps_p = (sigma - sigma_y) / H, u_x(L) = L * (sigma/E + eps_p)
    let (l, e_val, nu, sy, h_mod) = (0.10f64, 200e9f64, 0.30f64, 250e6f64, 10e9f64);

    let run_bar = |sigma: f64| -> (f64, f64, f64) {
        let mut p = box_project("0.10", "0.02", "0.02", PhysicsKind::SolidMechanics, MeshPreset::Coarser);
        p.mesh.element_order = ElementOrder::LinearP1;
        p.materials[0].youngs_modulus = format!("{e_val}");
        p.materials[0].poisson_ratio = format!("{nu}");
        p.materials[0].yield_stress = format!("{sy}");
        p.materials[0].hardening_modulus = format!("{h_mod}");
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        let by0 = bnd_by_tag(&mesh, "-Y");
        let bz0 = bnd_by_tag(&mesh, "-Z");
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: bx0,
                kind: SolidBcKind::Roller,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, false, false],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: by0,
                kind: SolidBcKind::Roller,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [false, true, false],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 3,
                boundary: bz0,
                kind: SolidBcKind::Roller,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [false, false, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 4,
                boundary: bx1,
                kind: SolidBcKind::BoundaryLoad,
                values: [format!("{sigma}"), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &no_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "J2 solve failed at sigma={sigma}");
        let disp = res.displacement.as_ref().unwrap();
        let (mut ux_sum, mut cnt) = (0.0, 0usize);
        for (i, pt) in mesh.nodes.iter().enumerate() {
            if (pt[0] - 0.5 * l).abs() < 1e-6 {
                ux_sum += disp[i][0];
                cnt += 1;
            }
        }
        let ux_end = ux_sum / cnt.max(1) as f64;
        let ep_avg = res
            .plastic_strain
            .as_ref()
            .map(|v| v.iter().sum::<f64>() / v.len().max(1) as f64)
            .unwrap_or(0.0);
        let vm_avg = res
            .von_mises
            .as_ref()
            .map(|v| v.iter().sum::<f64>() / v.len().max(1) as f64)
            .unwrap_or(0.0);
        (ux_end, ep_avg, vm_avg)
    };

    // 1. Elastic regime (150 MPa < 250 MPa): zero plastic strain, exact Hooke's law
    let (ux_el, ep_el, vm_el) = run_bar(150e6);
    let ux_el_exact = 150e6 * l / e_val;
    assert!(ep_el < 1e-10, "elastic regime must have zero plastic strain, got {ep_el}");
    assert!(
        ((ux_el - ux_el_exact) / ux_el_exact).abs() < 1e-3,
        "elastic u_x={ux_el:.6e} vs exact={ux_el_exact:.6e}"
    );
    assert!(
        ((vm_el - 150e6) / 150e6).abs() < 1e-3,
        "elastic von Mises={vm_el:.3e} vs 150e6"
    );

    // 2. Plastic hardening regime (350 MPa > 250 MPa): exact analytical J2 isotropic hardening
    let sigma_pl = 350e6;
    let ep_exact = (sigma_pl - sy) / h_mod; // 0.01
    let ux_pl_exact = l * (sigma_pl / e_val + ep_exact);
    let (ux_pl, ep_pl, vm_pl) = run_bar(sigma_pl);
    assert!(
        ((ep_pl - ep_exact) / ep_exact).abs() < 0.02,
        "plastic strain {ep_pl:.6} vs exact {ep_exact:.6}"
    );
    assert!(
        ((ux_pl - ux_pl_exact) / ux_pl_exact).abs() < 0.02,
        "elastoplastic u_x={ux_pl:.6e} vs exact={ux_pl_exact:.6e}"
    );
    assert!(
        ((vm_pl - sigma_pl) / sigma_pl).abs() < 0.02,
        "elastoplastic von Mises={vm_pl:.3e} vs exact={sigma_pl:.3e}"
    );
}

#[test]
fn benchmark_poiseuille_duct_mass_conservation_and_viscosity_scaling() {
    // Creeping/low-Re laminar flow in a square duct: Re = rho * U * H / mu << 1
    // Pressure drop must be positive, scale linearly with mu, and centerline u_max > 1.5 * U_in.
    let (l, w, h) = (0.20f64, 0.04f64, 0.04f64);
    let u_in = 0.01f64;

    let run_duct = |mu_val: f64, preset: MeshPreset| -> (f64, f64, f64) {
        let mut p = box_project("0.20", "0.04", "0.04", PhysicsKind::LaminarFlow, preset);
        p.materials[0].rho = "1.0".into();
        p.materials[0].mu = format!("{mu_val}");
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.fluid.boundaries = vec![
            FluidBc {
                id: 1,
                boundary: bx0,
                kind: FluidBcKind::Inlet,
                velocity: [format!("{u_in}"), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 2,
                boundary: bx1,
                kind: FluidBcKind::Outlet,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 3,
                boundary: bnd_by_tag(&mesh, "-Y"),
                kind: FluidBcKind::Wall,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 4,
                boundary: bnd_by_tag(&mesh, "+Y"),
                kind: FluidBcKind::Wall,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 5,
                boundary: bnd_by_tag(&mesh, "-Z"),
                kind: FluidBcKind::Wall,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            FluidBc {
                id: 6,
                boundary: bnd_by_tag(&mesh, "+Z"),
                kind: FluidBcKind::Wall,
                velocity: ["0".into(), "0".into(), "0".into()],
                pressure: "0".into(),
                selection: None,
                named_selection_id: None,
            },
        ];
        // All other walls default to no-slip in laminar flow
        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &no_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "laminar duct did not converge for mu={mu_val}");
        let vel = res.velocity.as_ref().unwrap();
        let pres = res.pressure.as_ref().unwrap();

        let (mut p_in_sum, mut p_in_cnt, mut p_out_sum, mut p_out_cnt) = (0.0, 0usize, 0.0, 0usize);
        let mut u_max = 0.0f64;
        for (i, pt) in mesh.nodes.iter().enumerate() {
            if (pt[0] + 0.5 * l).abs() < 1e-5 {
                p_in_sum += pres[i];
                p_in_cnt += 1;
            } else if (pt[0] - 0.5 * l).abs() < 1e-5 {
                p_out_sum += pres[i];
                p_out_cnt += 1;
            }
            if pt[0].abs() < 0.25 * l {
                u_max = u_max.max(vel[i][0]);
            }
        }
        let dp = p_in_sum / p_in_cnt.max(1) as f64 - p_out_sum / p_out_cnt.max(1) as f64;

        // Compute discrete inlet and outlet volumetric flow rates (wall no-slip applies on inlet perimeter)
        let mut q_in = 0.0;
        let mut q_out = 0.0;
        for tri in &mesh.boundary_faces {
            if tri.boundary_id == bx0 || tri.boundary_id == bx1 {
                let a = DVec3::from_array(mesh.nodes[tri.tri[0] as usize]);
                let b = DVec3::from_array(mesh.nodes[tri.tri[1] as usize]);
                let c = DVec3::from_array(mesh.nodes[tri.tri[2] as usize]);
                let area = 0.5 * (b - a).cross(c - a).length();
                let ux = (vel[tri.tri[0] as usize][0]
                    + vel[tri.tri[1] as usize][0]
                    + vel[tri.tri[2] as usize][0])
                    / 3.0;
                if tri.boundary_id == bx0 {
                    q_in += area * ux;
                } else {
                    q_out += area * ux;
                }
            }
        }
        let u_mean_discrete = q_in / (w * h);
        let mass_err = ((q_out - q_in) / q_in.max(1e-18)).abs();
        (dp, u_max / u_mean_discrete.max(1e-18), mass_err)
    };

    let (dp1, peak_ratio, mass_err_normal) = run_duct(0.05, MeshPreset::Normal);
    let (dp2, _, _) = run_duct(0.10, MeshPreset::Normal);
    let (_, peak_ratio_finer, mass_err_finer) = run_duct(0.05, MeshPreset::Finer);

    assert!(dp1 > 0.0, "pressure drop must be positive, got {dp1}");
    assert!(
        peak_ratio > 1.5 && peak_ratio_finer > 1.6,
        "developed square duct peak velocity ratio u_max/U_mean should exceed 1.5: normal={peak_ratio:.3}, finer={peak_ratio_finer:.3}"
    );
    // P1-P1 PSPG stabilization introduces O(h^2) continuity leakage that must decrease under refinement
    assert!(
        mass_err_finer < mass_err_normal && mass_err_finer < 0.18,
        "PSPG mass conservation should improve under refinement: normal={:.2}%, finer={:.2}%",
        mass_err_normal * 100.0,
        mass_err_finer * 100.0
    );
    // In creeping flow (Re ~ 0.008), doubling mu must double pressure drop
    assert!(
        ((dp2 / dp1) - 2.0).abs() < 0.05,
        "creeping flow pressure drop should scale linearly with viscosity: dp(2mu)/dp(mu) = {:.4}",
        dp2 / dp1
    );
}

#[test]
fn benchmark_simp_topology_compliance_reduction_and_volume_balance() {
    let mut p = box_project("0.40", "0.08", "0.16", PhysicsKind::SolidMechanics, MeshPreset::Coarser);
    p.study.kind = StudyKind::TopologyOptimization;
    p.study.linear_solver = LinearSolverKind::DirectLdlt;
    p.study.topo_vol_frac = "0.5".into();
    p.study.topo_penalty = "3.0".into();
    p.study.topo_max_iter = 10;
    let params = evaluate_project_parameters(&p).0;
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    p.physics.solid.boundaries = vec![
        SolidBc {
            id: 1,
            boundary: bx0,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
        SolidBc {
            id: 2,
            boundary: bx1,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "0".into(), "-1e5".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
    ];

    let (tx, rx) = std::sync::mpsc::channel();
    run_study(p, tx, Arc::new(AtomicBool::new(false)));
    let mut cases = Vec::new();
    for msg in rx {
        match msg {
            SolverMsg::CaseDone { solution, .. } => cases.push(solution),
            SolverMsg::Failed { message } => panic!("SIMP failed: {message}"),
            _ => {}
        }
    }
    assert!(!cases.is_empty(), "SIMP should emit a final CaseSolution");
    let sol = &cases[0];
    assert!(sol.convergence.len() >= 3, "expected multiple SIMP iterations");
    let c_first = sol.convergence.first().unwrap().residual;
    let c_final = sol.param_value.expect("SIMP CaseSolution.param_value should store final compliance");
    assert!(
        c_final < c_first,
        "returned SIMP design compliance must improve over initial uniform density: first={c_first:.4e}, final={c_final:.4e}"
    );
    for w in sol.convergence.windows(2) {
        assert!(
            w[1].residual <= w[0].residual * 1.02,
            "SIMP compliance increased excessively between iterations {} ({:.4e}) and {} ({:.4e})",
            w[0].iter, w[0].residual, w[1].iter, w[1].residual
        );
    }
    let dens = sol.result.topology_density.as_ref().unwrap();
    assert!(dens.iter().all(|&d| d.is_finite() && d >= 0.0 && d <= 1.0 + 1e-9));
    // Compute tetrahedron volume-weighted mean density across the mesh
    let (mut vol_dens, mut total_vol) = (0.0, 0.0);
    for tet in &sol.mesh.tets {
        let p0 = DVec3::from_array(sol.mesh.nodes[tet[0] as usize]);
        let p1 = DVec3::from_array(sol.mesh.nodes[tet[1] as usize]);
        let p2 = DVec3::from_array(sol.mesh.nodes[tet[2] as usize]);
        let p3 = DVec3::from_array(sol.mesh.nodes[tet[3] as usize]);
        let v = ((p1 - p0).cross(p2 - p0).dot(p3 - p0)).abs() / 6.0;
        let rho_e = 0.25
            * (dens[tet[0] as usize]
                + dens[tet[1] as usize]
                + dens[tet[2] as usize]
                + dens[tet[3] as usize]);
        vol_dens += v * rho_e;
        total_vol += v;
    }
    let mean_d_vol = vol_dens / total_vol.max(1e-18);
    assert!(
        (mean_d_vol - 0.5).abs() < 0.05,
        "volume-weighted SIMP density {mean_d_vol:.4} drifted from target volume fraction 0.5"
    );
}

#[test]
fn benchmark_geometric_unit_scaling_m_vs_mm_invariance() {
    // Scaling geometry by s = 1000 (m -> mm numerical coords) with:
    // - Heat: Q_mm = Q_m / s^2 preserves identical T(x/s) field
    // - Solid: same E and traction preserves identical strain u(x/s) / s
    let s = 1000.0f64;

    // 1. Heat scaling invariance (node-by-node field L2 comparison)
    let solve_heat = |scale: f64| -> (Vec<[f64; 3]>, Vec<f64>) {
        let l = 0.10 * scale;
        let w = 0.03 * scale;
        let mut p = box_project(
            &format!("{l}"),
            &format!("{w}"),
            &format!("{w}"),
            PhysicsKind::HeatTransfer,
            MeshPreset::Coarser,
        );
        p.materials[0].k = "100.0".into();
        p.physics.heat.domain_sources[0].expression = format!("{}", 1.0e6 / (scale * scale));
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.heat.boundaries = vec![
            HeatBc {
                id: 1,
                boundary: bx0,
                kind: HeatBcKind::Temperature,
                value: "300".into(),
                h: "0".into(),
                t_inf: "0".into(),
                selection: None,
                named_selection_id: None,
            },
            HeatBc {
                id: 2,
                boundary: bx1,
                kind: HeatBcKind::Temperature,
                value: "350".into(),
                h: "0".into(),
                t_inf: "0".into(),
                selection: None,
                named_selection_id: None,
            },
        ];
        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &no_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        (mesh.nodes.clone(), res.values)
    };
    let (h_nodes_m, t_m) = solve_heat(1.0);
    let (h_nodes_mm, t_mm) = solve_heat(s);
    assert_eq!(h_nodes_m.len(), h_nodes_mm.len(), "scaled heat meshes must have identical node count");
    let (mut t_sq_err, mut t_sq_ref) = (0.0, 0.0);
    for i in 0..h_nodes_m.len() {
        let pm = DVec3::from_array(h_nodes_m[i]);
        let pmm = DVec3::from_array(h_nodes_mm[i]) / s;
        assert!((pm - pmm).length() < 1e-9, "heat node {i} normalized coords mismatch");
        let dt = t_mm[i] - t_m[i];
        t_sq_err += dt * dt;
        t_sq_ref += t_m[i] * t_m[i];
    }
    let t_rel_l2 = (t_sq_err / t_sq_ref.max(1e-12)).sqrt();
    assert!(
        t_rel_l2 < 1e-5,
        "heat unit-scaling nodal L2 mismatch: {t_rel_l2:.3e}"
    );

    // 2. Solid elasticity scaling invariance (node-by-node normalized displacement vector L2 comparison)
    let solve_solid = |scale: f64| -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let l = 0.20 * scale;
        let w = 0.04 * scale;
        let mut p = box_project(
            &format!("{l}"),
            &format!("{w}"),
            &format!("{w}"),
            PhysicsKind::SolidMechanics,
            MeshPreset::Coarser,
        );
        p.materials[0].youngs_modulus = "200e9".into();
        p.materials[0].poisson_ratio = "0.3".into();
        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bx0 = bnd_by_tag(&mesh, "-X");
        let bx1 = bnd_by_tag(&mesh, "+X");
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: bx0,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: bx1,
                kind: SolidBcKind::BoundaryLoad,
                values: ["1e7".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &no_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged);
        (mesh.nodes.clone(), res.displacement.expect("solid displacement field").to_vec())
    };
    let (s_nodes_m, u_m) = solve_solid(1.0);
    let (s_nodes_mm, u_mm) = solve_solid(s);
    assert_eq!(s_nodes_m.len(), s_nodes_mm.len(), "scaled solid meshes must have identical node count");
    let (mut u_sq_err, mut u_sq_ref) = (0.0, 0.0);
    for i in 0..s_nodes_m.len() {
        let pm = DVec3::from_array(s_nodes_m[i]);
        let pmm = DVec3::from_array(s_nodes_mm[i]) / s;
        assert!((pm - pmm).length() < 1e-9, "solid node {i} normalized coords mismatch");
        let um = DVec3::from_array(u_m[i]);
        let umm = DVec3::from_array(u_mm[i]) / s;
        u_sq_err += (umm - um).length_squared();
        u_sq_ref += um.length_squared();
    }
    let u_rel_l2 = (u_sq_err / u_sq_ref.max(1e-24)).sqrt();
    assert!(
        u_rel_l2 < 1e-5,
        "solid unit-scaling nodal displacement vector L2 mismatch: {u_rel_l2:.3e}"
    );
}

#[test]
fn benchmark_local_and_curvature_refinement_radial_cylinder_convergence() {
    use crate::model::{CurvatureRefinement, LocalSizeRule, LocalSizeTarget};
    use crate::topology::EntityDim;

    // Solid cylinder r in [0, R], uniform heat source Q, T(R) = T0, insulated caps:
    // Exact analytical solution: T(r) = T0 + Q / (4*k) * (R^2 - r^2).
    // Steepest temperature gradient |dT/dr| = Q*r/(2*k) occurs at the curved outer wall r = R.
    let (r_outer, height) = (0.05_f64, 0.06_f64);
    let (k, q_vol, t0) = (20.0_f64, 4.0e5_f64, 300.0_f64);
    let t_exact = |x: f64, y: f64| -> f64 {
        let r2 = (x * x + y * y).min(r_outer * r_outer);
        t0 + (q_vol / (4.0 * k)) * (r_outer * r_outer - r2)
    };

    let solve_cyl = |preset: MeshPreset,
                     curv: CurvatureRefinement,
                     rules: Vec<LocalSizeRule>|
     -> (usize, f64, crate::mesh_quality::MeshQualityReport) {
        let mut p = Project::blank();
        p.physics.kind = PhysicsKind::HeatTransfer;
        p.mesh.preset = preset;
        p.mesh.curvature_refinement = curv;
        p.mesh.local_size_rules = rules;
        p.geometry = vec![GeometryFeature {
            name: "Cyl".into(),
            kind: GeometryKind::Cylinder {
                radius: format!("{r_outer}"),
                height: format!("{height}"),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p.materials[0].k = format!("{k}");
        p.physics.heat.domain_sources[0].expression = format!("{q_vol}");

        let params = evaluate_project_parameters(&p).0;
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let q_rep = crate::mesh_quality::evaluate_mesh(&mesh);

        // All 4 lateral cylinder quadrants (bins 0..4) carry fixed outer temperature T(R) = T0.
        p.physics.heat.boundaries = mesh
            .boundaries
            .iter()
            .filter(|b| b.bin < 4)
            .enumerate()
            .map(|(i, b)| HeatBc {
                id: (i + 1) as u32,
                boundary: b.id,
                kind: HeatBcKind::Temperature,
                value: format!("{t0}"),
                h: "0".into(),
                t_inf: "0".into(),
                selection: None,
                named_selection_id: None,
            })
            .collect();

        let (res, stats, _) =
            solve_case(&p, &params, &mesh, &features, &no_cancel(), &mut |_, _, _| {}).unwrap();
        assert!(stats.converged, "cylindrical heat solve did not converge");

        let (mut sq_err, mut sq_ref) = (0.0_f64, 0.0_f64);
        for (i, pt) in mesh.nodes.iter().enumerate() {
            let te = t_exact(pt[0], pt[1]);
            let dt = res.values[i] - te;
            sq_err += dt * dt;
            sq_ref += (te - t0).powi(2);
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        (mesh.nodes.len(), rel_l2, q_rep)
    };

    // 1. Uniform coarse baseline
    let (dof_coarse, err_coarse, rep_coarse) =
        solve_cyl(MeshPreset::ExtremelyCoarse, CurvatureRefinement::default(), Vec::new());

    // Dynamically pick a lateral cylindrical wall face (centroid near z=0, r>0) instead of hardcoding IDs.
    let probe_mesh = {
        let mut p = Project::blank();
        p.mesh.preset = MeshPreset::ExtremelyCoarse;
        p.geometry = vec![GeometryFeature {
            name: "Cyl".into(),
            kind: GeometryKind::Cylinder {
                radius: format!("{r_outer}"),
                height: format!("{height}"),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        crate::mesh::generate_mesh(&p, &HashMap::new()).unwrap()
    };
    let wall_face_id = probe_mesh
        .topology
        .faces
        .iter()
        .find(|f| {
            let r_xy = (f.signature.centroid[0].powi(2) + f.signature.centroid[1].powi(2)).sqrt();
            r_xy > r_outer * 0.4 && f.signature.centroid[2].abs() < height * 0.25
        })
        .expect("expected lateral wall face on cylinder")
        .id;

    // 2. Local + curvature refined from the same coarse base
    let (dof_local, err_local, rep_local) = solve_cyl(
        MeshPreset::ExtremelyCoarse,
        CurvatureRefinement {
            enabled: true,
            elements_per_2pi: 24,
            min_size: 0.008,
        },
        vec![LocalSizeRule {
            id: "lsr_wall".into(),
            name: "OuterWall".into(),
            enabled: true,
            target: LocalSizeTarget::Entity {
                dim: EntityDim::Face,
                entity_id: wall_face_id,
            },
            h_min: 0.012,
            dist_max: 0.02,
        }],
    );

    // 3. Global uniform fine reference
    let (dof_fine, err_fine, rep_fine) =
        solve_cyl(MeshPreset::Finer, CurvatureRefinement::default(), Vec::new());

    assert_eq!(rep_coarse.inverted_count, 0);
    assert_eq!(rep_local.inverted_count, 0);
    assert_eq!(rep_fine.inverted_count, 0);
    assert!(
        rep_local.scaled_jacobian.min > 0.15,
        "locally refined min Scaled Jacobian {:.3} fell below healthy threshold 0.15",
        rep_local.scaled_jacobian.min
    );
    assert!(
        err_local < err_coarse * 0.85,
        "local+curvature refined rel L2 error ({err_local:.4e}, {dof_local} DOFs) should be < 0.85x coarse ({err_coarse:.4e}, {dof_coarse} DOFs)"
    );
    assert!(
        err_fine < err_coarse,
        "uniform fine error ({err_fine:.4e}) should improve over coarse ({err_coarse:.4e})"
    );
    assert!(
        dof_local < dof_fine,
        "local+curvature refined DOF ({dof_local}) should stay below global uniform fine ({dof_fine})"
    );
}
