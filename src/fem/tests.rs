use super::*;
use crate::model::{MeshPreset, PhysicsKind};

fn quiet_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

#[test]
fn demo_heat_solve_converges() {
    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    let params = project.param_map();
    let features = resolve_features(&project, &params).unwrap();
    let mesh = generate_mesh(&project, &params).unwrap();
    let cancel = quiet_cancel();
    let mut points = Vec::new();
    let (res, stats, conv) = solve_case(&project, &params, &mesh, &features, &cancel, &mut |it, r, rel| {
        points.push((it, r, rel));
    })
    .unwrap();
    assert!(stats.converged, "CG did not converge: {stats:?}");
    assert!(stats.iterations > 5);
    assert!(conv.len() >= 2);
    assert!(conv.last().unwrap().rel_residual < 1e-7);
    assert!(res.max > 293.15 + 5.0, "max={} min={} avg={}", res.max, res.min, res.avg);
    assert!(res.min >= 293.15 - 1e-6, "min={}", res.min);
    assert!(res.max < 2000.0, "max too hot: {}", res.max);
    println!(
        "demo heat: min={:.3} max={:.3} avg={:.3} iters={} rel={:.2e} time={:.1}ms",
        res.min, res.max, res.avg, stats.iterations, stats.final_rel_residual, stats.time_ms
    );
}

#[test]
fn parametric_sweep_runs_all_cases() {
    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    project.study.kind = crate::model::StudyKind::Parametric;
    project.study.sweep_parameter = "h_conv".into();
    project.study.sweep_values = "10, 25, 50, 100".into();
    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    run_study(project, tx, cancel);
    let mut cases = 0usize;
    let mut finished = false;
    let mut maxes = Vec::new();
    while let Ok(msg) = rx.try_recv() {
        match msg {
            SolverMsg::CaseDone { index, solution } => {
                assert_eq!(index, cases);
                cases += 1;
                maxes.push(solution.result.max);
            }
            SolverMsg::Finished { cases: n } => {
                assert_eq!(n, 4);
                finished = true;
            }
            SolverMsg::Failed { message } => panic!("sweep failed: {message}"),
            _ => {}
        }
    }
    assert_eq!(cases, 4);
    assert!(finished);
    // Stronger cooling (higher h) must lower the peak temperature.
    assert!(maxes[0] > maxes[1], "maxima should decrease with h: {maxes:?}");
    assert!(maxes[1] > maxes[2], "maxima should decrease with h: {maxes:?}");
    assert!(maxes[2] > maxes[3], "maxima should decrease with h: {maxes:?}");
}

#[test]
fn multiparam_sweep_cartesian_solves_all_cases_and_exports_csv() {
    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    project.study.kind = crate::model::StudyKind::Parametric;
    project.study.sweep_combine_mode = crate::model::SweepCombineMode::Cartesian;
    project.study.sweep_params = vec![
        crate::model::SweepParamSpec {
            parameter: "h_conv".into(),
            values: "10, 50".into(),
        },
        crate::model::SweepParamSpec {
            parameter: "T_amb".into(),
            values: "290, 310".into(),
        },
    ];
    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    run_study(project.clone(), tx, cancel);
    let mut solved = Vec::new();
    let mut finished = false;
    while let Ok(msg) = rx.try_recv() {
        match msg {
            SolverMsg::CaseDone { index, solution } => {
                assert_eq!(index, solved.len());
                solved.push(solution);
            }
            SolverMsg::Finished { cases: n } => {
                assert_eq!(n, 4);
                finished = true;
            }
            SolverMsg::Failed { message } => panic!("multi-param sweep failed: {message}"),
            _ => {}
        }
    }
    assert!(finished);
    assert_eq!(solved.len(), 4);
    assert_eq!(solved[0].case_label, "h_conv=10, T_amb=290");
    assert_eq!(solved[3].case_label, "h_conv=50, T_amb=310");
    assert_eq!(solved[0].param_values.len(), 2);
    // Higher T_amb must raise peak temperature at fixed h_conv.
    assert!(solved[1].result.max > solved[0].result.max);
    // Higher h_conv must lower peak temperature at fixed T_amb.
    assert!(solved[2].result.max < solved[0].result.max);

    // Derived values CSV export must contain both swept parameter columns.
    let base_params = crate::model::evaluate_project_parameters(&project).0;
    let defs = vec![crate::model::DerivedValueDef {
        id: "dv_max".into(),
        name: "T_max".into(),
        kind: crate::model::DerivedValueKind::VolumeMax,
        domain: None,
        boundary: None,
        point: [String::new(), String::new(), String::new()],
        expression: None,
        custom_unit: String::new(),
        filter_enabled: false,
        filter_expr: String::new(),
    }];
    let rows = crate::results::evaluate_derived_values_sweep(
        &defs,
        &project,
        &base_params,
        &solved,
        None,
    );
    let mut buf = Vec::new();
    crate::results::write_derived_values_csv(&mut buf, &rows).unwrap();
    let csv_text = String::from_utf8(buf).unwrap();
    let header = csv_text.lines().next().unwrap();
    assert!(header.starts_with("case,h_conv,T_amb,"), "unexpected header: {header}");
    assert_eq!(csv_text.lines().count(), 5);
}

#[test]
fn electrostatics_solve() {
    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    project.physics.kind = PhysicsKind::Electrostatics;
    let params = project.param_map();
    let features = resolve_features(&project, &params).unwrap();
    let mesh = generate_mesh(&project, &params).unwrap();
    let cancel = quiet_cancel();
    let (res, stats, _) = solve_case(&project, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    assert!(stats.converged);
    assert!((res.min - 0.0).abs() < 1e-5, "min={}", res.min);
    assert!((res.max - 10.0).abs() < 1e-3, "max={}", res.max);
    println!("electro: min={:.4} max={:.4} iters={}", res.min, res.max, stats.iterations);
}

#[test]
fn form_assembly_identity_pair_continuity_and_disabled_control() {
    use crate::model::{
        GeometryFeature, GeometryFinalization, GeometryKind, HeatBc, HeatBcKind, MeshPreset,
    };
    let mut p = Project::demo();
    p.geometry_finalization = GeometryFinalization::FormAssembly;
    // Two touching blocks in series along X: [-0.05, 0.05] and [0.05, 0.15] (total length 0.20 m),
    // with different depths on the second block's mesh or matching cross-section [0.04 x 0.04].
    // Using widths 0.08 and 0.12 gives distinct X subdivisions while touching at x = 0.08.
    p.geometry = vec![
        GeometryFeature {
            name: "左块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.08".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.04".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "右块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.12".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.14".into(), "0.0".into(), "0.0".into()],
        },
    ];
    p.physics.heat.domain_sources.clear();
    // Domain 0 -X face is boundary 1 (x = 0.0), Domain 1 +X face is boundary 8 (x = 0.20).
    p.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            selection: None,
            boundary: 1,
            kind: HeatBcKind::Temperature,
            value: "300".into(),
            h: "0".into(),
            t_inf: "300".into(),
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            selection: None,
            boundary: 8,
            kind: HeatBcKind::Temperature,
            value: "400".into(),
            h: "0".into(),
            t_inf: "300".into(),
            named_selection_id: None,
        },
    ];
    p.mesh.preset = MeshPreset::Coarser;
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    assert_eq!(mesh.identity_pairs.len(), 1);
    p.sync_identity_pairs(mesh.identity_pairs.clone());

    // 1. Enabled identity pair: temperature must be continuous linear profile T(x) = 300 + 500 * x.
    let (res_on, stats_on, _) = solve_case(
        &p,
        &params,
        mesh.as_ref(),
        &features,
        &AtomicBool::new(false),
        &mut |_, _, _| {},
    )
    .unwrap();
    assert!(stats_on.converged, "identity-pair solve did not converge");
    let mut max_err = 0.0f64;
    for (i, &pt) in mesh.nodes.iter().enumerate() {
        let exact = 300.0 + 100.0 * (pt[0] / 0.20);
        max_err = max_err.max((res_on.values[i] - exact).abs());
    }
    assert!(
        max_err < 0.5,
        "expected continuous linear T(x) across enabled identity pair, max error = {max_err:.4} K"
    );

    // 2. Disabled identity pair control: both blocks must remain thermally disconnected (300 K vs 400 K).
    p.identity_pairs[0].enabled = false;
    let (res_off, stats_off, _) = solve_case(
        &p,
        &params,
        mesh.as_ref(),
        &features,
        &AtomicBool::new(false),
        &mut |_, _, _| {},
    )
    .unwrap();
    assert!(stats_off.converged, "disabled-pair solve did not converge");
    for &ni in &mesh.domains[0].nodes {
        assert!(
            (res_off.values[ni as usize] - 300.0).abs() < 1e-3,
            "left block should stay at 300 K when pair is disabled, got {}",
            res_off.values[ni as usize]
        );
    }
    for &ni in &mesh.domains[1].nodes {
        assert!(
            (res_off.values[ni as usize] - 400.0).abs() < 1e-3,
            "right block should stay at 400 K when pair is disabled, got {}",
            res_off.values[ni as usize]
        );
    }
}

#[test]
fn form_assembly_electrostatics_identity_pair_continuity() {
    use crate::model::{
        ElectroBc, ElectroBcKind, GeometryFeature, GeometryFinalization, GeometryKind, MeshPreset,
    };
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::Electrostatics;
    p.geometry_finalization = GeometryFinalization::FormAssembly;
    p.materials[0].eps_r = "1".into();
    p.geometry = vec![
        GeometryFeature {
            name: "左介质".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.025".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "右介质".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.075".into(), "0.0".into(), "0.0".into()],
        },
    ];
    p.physics.electro.domain_sources.clear();
    p.physics.electro.boundaries = vec![
        ElectroBc {
            id: 1,
            boundary: 1,
            selection: None,
            kind: ElectroBcKind::Ground,
            value: "0".into(),
            named_selection_id: None,
        },
        ElectroBc {
            id: 2,
            boundary: 8,
            selection: None,
            kind: ElectroBcKind::Potential,
            value: "10".into(),
            named_selection_id: None,
        },
    ];
    p.mesh.preset = MeshPreset::Coarser;
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    assert_eq!(mesh.identity_pairs.len(), 1);
    p.sync_identity_pairs(mesh.identity_pairs.clone());

    let (res, stats, _) = solve_case(
        &p,
        &params,
        mesh.as_ref(),
        &features,
        &AtomicBool::new(false),
        &mut |_, _, _| {},
    )
    .unwrap();
    assert!(stats.converged, "electrostatic identity-pair solve must converge");
    let mut max_err = 0.0f64;
    for (i, &pt) in mesh.nodes.iter().enumerate() {
        let exact = 10.0 * (pt[0] / 0.10);
        max_err = max_err.max((res.values[i] - exact).abs());
    }
    assert!(
        max_err < 0.05,
        "expected continuous linear electrostatic potential V(x) = 100*x, max error = {max_err:.5} V"
    );
}

#[test]
fn electric_currents_solve_dirichlet_and_neumann() {
    use crate::model::{CurrentBc, CurrentBcKind, GeometryFeature, GeometryKind};
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::ElectricCurrents;
    p.mesh.preset = MeshPreset::Coarser;
    // Single copper block [0, 0.1] x [-0.02, 0.02] x [-0.02, 0.02], sigma = 5.96e7 S/m.
    p.geometry = vec![GeometryFeature {
        name: "铜导体".into(),
        material: 0,
        kind: GeometryKind::Box {
            width: "0.1".into(),
            depth: "0.04".into(),
            height: "0.04".into(),
        },
        position: ["0.05".into(), "0.0".into(), "0.0".into()],
    }];
    p.physics.current.domain_sources.clear();
    // 1. Dirichlet V(0) = 0, V(0.1) = 10 V -> linear V(x) = 100 * x.
    p.physics.current.boundaries = vec![
        CurrentBc {
            id: 1,
            boundary: 1,
            selection: None,
            kind: CurrentBcKind::Ground,
            value: "0".into(),
            named_selection_id: None,
        },
        CurrentBc {
            id: 2,
            boundary: 2,
            selection: None,
            kind: CurrentBcKind::Potential,
            value: "10".into(),
            named_selection_id: None,
        },
    ];
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged, "electric currents Dirichlet solve failed: {stats:?}");
    for (i, &pt) in mesh.nodes.iter().enumerate() {
        let exact = 100.0 * pt[0];
        assert!((res.values[i] - exact).abs() < 1e-3, "x={} got {} exact {}", pt[0], res.values[i], exact);
    }

    // 2. Neumann inward current density J_n = 5.96e7 A/m^2 at x = 0.1 -> dV/dx = J_n / sigma = 1 V/m, V(0.1) = 0.1 V.
    p.physics.current.boundaries[1] = CurrentBc {
        id: 2,
        boundary: 2,
        selection: None,
        kind: CurrentBcKind::NormalCurrentDensity,
        value: "5.96e7".into(),
        named_selection_id: None,
    };
    let (res2, stats2, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats2.converged, "electric currents Neumann solve failed: {stats2:?}");
    for (i, &pt) in mesh.nodes.iter().enumerate() {
        let exact = pt[0];
        assert!((res2.values[i] - exact).abs() < 1e-3, "Neumann x={} got {} exact {}", pt[0], res2.values[i], exact);
    }
}

#[test]
fn form_assembly_electric_currents_identity_pair_continuity() {
    use crate::model::{
        CurrentBc, CurrentBcKind, GeometryFeature, GeometryFinalization, GeometryKind,
    };
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::ElectricCurrents;
    p.geometry_finalization = GeometryFinalization::FormAssembly;
    p.geometry = vec![
        GeometryFeature {
            name: "左导体".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.025".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "右导体".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.075".into(), "0.0".into(), "0.0".into()],
        },
    ];
    p.physics.current.domain_sources.clear();
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        CurrentBc { id: 2, boundary: 8, selection: None, kind: CurrentBcKind::Potential, value: "12".into(), named_selection_id: None },
    ];
    p.mesh.preset = MeshPreset::Coarser;
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    assert_eq!(mesh.identity_pairs.len(), 1);
    p.sync_identity_pairs(mesh.identity_pairs.clone());

    let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged, "electric currents identity-pair solve must converge");
    let mut max_err = 0.0f64;
    for (i, &pt) in mesh.nodes.iter().enumerate() {
        let exact = 12.0 * (pt[0] / 0.10);
        max_err = max_err.max((res.values[i] - exact).abs());
    }
    assert!(max_err < 0.05, "expected continuous linear V(x) = 120*x, max error = {max_err:.5} V");
}

#[test]
fn electric_currents_low_sigma_convergence_and_constraint_validation() {
    use crate::model::{CurrentBc, CurrentBcKind, GeometryFeature, GeometryKind};
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::ElectricCurrents;
    p.mesh.preset = MeshPreset::Coarser;
    // Air-like very low conductivity sigma = 1e-12 S/m must still converge to exact V(x) = 100*x.
    p.materials[0].sigma = "1e-12".into();
    p.geometry = vec![GeometryFeature {
        name: "低电导块".into(),
        material: 0,
        kind: GeometryKind::Box {
            width: "0.1".into(),
            depth: "0.025".into(),
            height: "0.025".into(),
        },
        position: ["0.05".into(), "0.0".into(), "0.0".into()],
    }];
    p.physics.current.domain_sources.clear();
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Potential, value: "10".into(), named_selection_id: None },
    ];
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged, "low-sigma solve must converge: {stats:?}");
    let max_err = mesh
        .nodes
        .iter()
        .enumerate()
        .map(|(i, pt)| (res.values[i] - 100.0 * pt[0]).abs())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-3, "low-sigma max_err = {max_err}");

    // Conflicting Dirichlet values on adjacent touching faces (bid 1 = 0 V, bid 3 = 5 V) must be rejected.
    p.physics.current.boundaries.push(CurrentBc {
        id: 3,
        boundary: 3,
        selection: None,
        kind: CurrentBcKind::Potential,
        value: "5".into(),
        named_selection_id: None,
    });
    assert!(solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).is_err());

    // Two disconnected blocks where only block 0 has a Ground BC must be rejected.
    p.geometry.push(GeometryFeature {
        name: "浮空块".into(),
        material: 0,
        kind: GeometryKind::Box {
            width: "0.05".into(),
            depth: "0.025".into(),
            height: "0.025".into(),
        },
        position: ["0.25".into(), "0.0".into(), "0.0".into()],
    });
    p.physics.current.boundaries.pop();
    let features2 = resolve_features(&p, &params).unwrap();
    let mesh2 = generate_mesh(&p, &params).unwrap();
    assert!(solve_case(&p, &params, &mesh2, &features2, &quiet_cancel(), &mut |_, _, _| {}).is_err());
}

#[test]
fn joule_heating_coupled_solve_matches_analytical() {
    use crate::model::{CurrentBc, CurrentBcKind, GeometryFeature, GeometryKind, HeatBc, HeatBcKind};

    // 1D copper bar: L = 0.1 m, V(0)=0, V(L)=0.5 V, T(0)=T(L)=300 K, k=400, sigma=5.96e7.
    // Exact peak temperature at x = L/2: T_max = T0 + sigma * V0^2 / (8 * k).
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::JouleHeating;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "铜棒".into(),
        material: 0,
        kind: GeometryKind::Box {
            width: "0.1".into(),
            depth: "0.02".into(),
            height: "0.02".into(),
        },
        position: ["0.05".into(), "0.0".into(), "0.0".into()],
    }];
    p.physics.heat.domain_sources.clear();
    p.physics.current.domain_sources.clear();
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Potential, value: "0.5".into(), named_selection_id: None },
    ];
    p.physics.heat.boundaries = vec![
        HeatBc { id: 3, boundary: 1, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), named_selection_id: None },
        HeatBc { id: 4, boundary: 2, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), named_selection_id: None },
    ];
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged);
    assert!(res.secondary_values.is_some());
    let expected_tmax = 300.0 + 5.96e7 * 0.25 / (8.0 * 400.0);
    let rel_err = (res.max - expected_tmax).abs() / (expected_tmax - 300.0);
    assert!(
        rel_err < 0.03,
        "Joule peak T = {:.4} K, expected {:.4} K (rel err {:.4})",
        res.max,
        expected_tmax,
        rel_err
    );
}

#[test]
fn transient_heat_adiabatic_matches_analytical() {
    use crate::model::{DomainCondition, GeometryFeature, GeometryKind, StudyKind};

    // Adiabatic copper cube with uniform heat source Q = 1e6 W/m^3: T(t) = T0 + (Q / (rho*cp)) * t.
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.study.kind = StudyKind::Transient;
    p.study.time_step = "2.0".into();
    p.study.time_steps = 5;
    p.study.initial_temp = "300.0".into();
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "绝热铜块".into(),
        material: 0,
        kind: GeometryKind::Box {
            width: "0.04".into(),
            depth: "0.04".into(),
            height: "0.04".into(),
        },
        position: ["0.0".into(), "0.0".into(), "0.0".into()],
    }];
    p.physics.heat.boundaries.clear();
    p.physics.heat.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "1e6".into(),
    }];
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let cases = solve_transient_cases(
        &p,
        &params,
        &mesh,
        &features,
        &quiet_cancel(),
        |_, _, _| {},
        |_, _, _, _, _, _| {},
    )
    .unwrap();
    assert_eq!(cases.len(), 6);
    let rate = 1e6 / (8960.0 * 385.0);
    for (step, c) in cases.iter().enumerate() {
        let t = step as f64 * 2.0;
        let expected = 300.0 + rate * t;
        assert!(
            (c.result.avg - expected).abs() < 1e-4,
            "step {step} (t={t}): avg = {}, expected = {expected}",
            c.result.avg
        );
    }
}

fn make_box_project(
    name: &str,
    w: &str,
    d: &str,
    h: &str,
    kind: PhysicsKind,
    preset: MeshPreset,
) -> Project {
    use crate::model::{ElementOrder, GeometryFeature, GeometryKind, StudyKind};
    let mut p = Project::demo();
    p.physics.kind = kind;
    p.study.kind = StudyKind::Stationary;
    p.mesh.preset = preset;
    p.mesh.element_order = ElementOrder::LinearP1;
    p.geometry = vec![GeometryFeature {
        name: name.into(),
        kind: GeometryKind::Box { width: w.into(), depth: d.into(), height: h.into() },
        position: ["0".into(), "0".into(), "0".into()],
        material: 0,
    }];
    p.materials[0].youngs_modulus = "2e11".into();
    p.materials[0].poisson_ratio = "0.0".into();
    p.materials[0].rho = "7850".into();
    p.materials[0].thermal_expansion = "1e-5".into();
    p.physics.solid.domain_sources.clear();
    p.physics.fluid.domain_sources.clear();
    p
}

fn solid_steel_box_project(w: &str, d: &str, h: &str, pos: [&str; 3]) -> Project {
    use crate::model::{GeometryFeature, GeometryKind};
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "钢块".into(),
        material: 6,
        kind: GeometryKind::Box { width: w.into(), depth: d.into(), height: h.into() },
        position: [pos[0].into(), pos[1].into(), pos[2].into()],
    }];
    p.physics.solid.domain_sources.clear();
    p
}

fn mk_solid_bc(id: u32, boundary: u32, kind: crate::model::SolidBcKind, values: [&str; 3]) -> crate::model::SolidBc {
    crate::model::SolidBc {
        id,
        boundary,
        selection: None,
        kind,
        values: [values[0].into(), values[1].into(), values[2].into()],
        mask: [true; 3],
        named_selection_id: None,
    }
}

#[test]
fn solid_mechanics_uniaxial_tension_matches_analytical() {
    use crate::model::SolidBcKind;
    let mut p = solid_steel_box_project("0.1", "0.04", "0.04", ["0.05", "0.02", "0.02"]);
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bid = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, bid("-X"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(2, bid("-Y"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(3, bid("-Z"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(4, bid("+X"), SolidBcKind::BoundaryLoad, ["1e8", "0", "0"]),
    ];

    let (res, stats, _) =
        solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged, "solid uniaxial CG did not converge: {stats:?}");
    let disp = res.displacement.as_ref().unwrap();
    let vm = res.von_mises.as_ref().unwrap();

    let eps_x = 1.0e8_f64 / 2.0e11_f64;
    let eps_lat = -0.30_f64 * eps_x;
    let max_u_err = mesh
        .nodes
        .iter()
        .enumerate()
        .map(|(i, pt)| {
            (disp[i][0] - eps_x * pt[0])
                .abs()
                .max((disp[i][1] - eps_lat * pt[1]).abs())
                .max((disp[i][2] - eps_lat * pt[2]).abs())
        })
        .fold(0.0_f64, f64::max);
    assert!(max_u_err / (eps_x * 0.1) < 1e-3, "max_u_err={max_u_err:.3e}");
    let max_vm_err = vm.iter().map(|&s| (s - 1.0e8).abs() / 1.0e8).fold(0.0_f64, f64::max);
    assert!(max_vm_err < 1e-3, "max_vm_err={max_vm_err:.3e}");
}

#[test]
fn solid_mechanics_cantilever_constraints_and_form_assembly() {
    use crate::model::{GeometryFeature, GeometryFinalization, GeometryKind, SolidBcKind};

    let mut p = solid_steel_box_project("0.12", "0.02", "0.02", ["0.06", "0.0", "0.0"]);
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bid = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;

    // 1. Single roller with zero load must be rejected (unconstrained rigid-body modes).
    p.physics.solid.boundaries = vec![mk_solid_bc(1, bid("-X"), SolidBcKind::Roller, ["0", "0", "0"])];
    assert!(solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).is_err());

    // 2. Conflicting FixedConstraint on -X and nonzero PrescribedDisplacement on adjacent +Y must be rejected.
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, bid("-X"), SolidBcKind::FixedConstraint, ["1+", "bad", "ignored"]),
        mk_solid_bc(2, bid("+Y"), SolidBcKind::PrescribedDisplacement, ["0", "0", "0.001"]),
    ];
    assert!(solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).is_err());

    // 3. Valid cantilever with invalid text in disabled/hidden fields must still solve.
    let mut presc_disabled = mk_solid_bc(3, bid("+Y"), SolidBcKind::PrescribedDisplacement, ["1+", "2*", "3/"]);
    presc_disabled.mask = [false, false, false];
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, bid("-X"), SolidBcKind::FixedConstraint, ["1+", "bad", "ignored"]),
        mk_solid_bc(2, bid("+X"), SolidBcKind::BoundaryLoad, ["0", "0", "-1e6"]),
        presc_disabled,
    ];
    let (res, stats, _) =
        solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged);
    let disp = res.displacement.as_ref().unwrap();
    assert!(disp.iter().map(|u| u[2]).fold(f64::INFINITY, f64::min) < -1e-6);
    assert!(res.von_mises.as_ref().unwrap().iter().copied().fold(0.0_f64, f64::max) > 1e6);

    // 4. FormAssembly two touching blocks with enabled Identity Pair under axial tension.
    let mut pa = solid_steel_box_project("0.05", "0.04", "0.04", ["0.025", "0.02", "0.02"]);
    pa.geometry_finalization = GeometryFinalization::FormAssembly;
    pa.geometry.push(GeometryFeature {
        name: "右块".into(),
        material: 6,
        kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
        position: ["0.075".into(), "0.02".into(), "0.02".into()],
    });
    let params_a = pa.param_map();
    let features_a = resolve_features(&pa, &params_a).unwrap();
    let mesh_a = generate_mesh(&pa, &params_a).unwrap();
    pa.sync_identity_pairs(mesh_a.identity_pairs.clone());
    let lx = mesh_a.boundaries.iter().find(|b| b.domain == 0 && b.name.contains("-X")).unwrap().id;
    let rx = mesh_a.boundaries.iter().find(|b| b.domain == 1 && b.name.contains("+X")).unwrap().id;
    pa.physics.solid.boundaries = vec![
        mk_solid_bc(1, lx, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_solid_bc(2, rx, SolidBcKind::BoundaryLoad, ["5e7", "0", "0"]),
    ];
    let (res_a, stats_a, _) =
        solve_case(&pa, &params_a, &mesh_a, &features_a, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats_a.converged);
    let disp_a = res_a.displacement.as_ref().unwrap();
    let avg_ux = |d: usize| {
        let ns = &mesh_a.domains[d].nodes;
        ns.iter().map(|&n| disp_a[n as usize][0]).sum::<f64>() / ns.len() as f64
    };
    assert!(avg_ux(0) > 1e-6 && avg_ux(1) > avg_ux(0) * 1.5);
}

#[test]
fn thermal_stress_free_expansion_and_constrained_bar_match_analytical() {
    use crate::model::{DerivedValueDef, DerivedValueKind, HeatBc, HeatBcKind, SolidBcKind};

    // Steel bar [0, 0.1] x [0, 0.04] x [0, 0.04], E = 2e11 Pa, nu = 0.30, alpha = 1.2e-5 /K
    let mut p = solid_steel_box_project("0.1", "0.04", "0.04", ["0.05", "0.02", "0.02"]);
    p.physics.kind = PhysicsKind::ThermalStress;
    p.physics.solid.ref_temperature = "293.15".into();
    p.physics.heat.domain_sources.clear();

    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    let (bx0, bx1, by0, bz0) = (find_b("-X"), find_b("+X"), find_b("-Y"), find_b("-Z"));

    // Uniform temperature T = 393.15 K (ΔT = +100 K)
    p.physics.heat.boundaries = vec![HeatBc {
        id: 1,
        boundary: bx0,
        kind: HeatBcKind::Temperature,
        value: "393.15".into(),
        h: "10".into(),
        t_inf: "293.15".into(),
        selection: None,
        named_selection_id: None,
    }];

    // Part A: Free thermal expansion (rollers on -X, -Y, -Z -> zero stress)
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, bx0, SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(2, by0, SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(3, bz0, SolidBcKind::Roller, ["0", "0", "0"]),
    ];
    let (res_free, stats_free, _) =
        solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats_free.converged);
    let disp_free = res_free.displacement.as_ref().unwrap();
    let vm_free = res_free.von_mises.as_ref().unwrap();
    let temp = res_free.temperature.as_ref().unwrap();
    assert!(temp.iter().all(|&t| (t - 393.15).abs() < 1e-4));

    let alpha_dt = 1.2e-5 * 100.0;
    let mut max_u_err = 0.0f64;
    for (i, pos) in mesh.nodes.iter().enumerate() {
        let ex = alpha_dt * pos[0] as f64;
        let ey = alpha_dt * pos[1] as f64;
        let ez = alpha_dt * pos[2] as f64;
        let err = ((disp_free[i][0] - ex).powi(2)
            + (disp_free[i][1] - ey).powi(2)
            + (disp_free[i][2] - ez).powi(2))
        .sqrt();
        max_u_err = max_u_err.max(err);
    }
    assert!(max_u_err < 1e-9, "free thermal expansion displacement error too large: {max_u_err:.3e}");
    let max_vm_free = vm_free.iter().copied().fold(0.0f64, f64::max);
    assert!(max_vm_free < 100.0, "free thermal expansion should be stress-free (<5e-7 rel), got {max_vm_free:.3e} Pa");

    // Part B: Axially constrained bar (rollers on -X, +X, -Y, -Z) -> σ_xx = -E*α*ΔT
    p.physics.solid.boundaries.push(mk_solid_bc(4, bx1, SolidBcKind::Roller, ["0", "0", "0"]));
    let (res_c, stats_c, _) =
        solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats_c.converged);
    let vm_c = res_c.von_mises.as_ref().unwrap();
    let expected_stress = 2.0e11 * alpha_dt; // 2.4e8 Pa
    let avg_vm = vm_c.iter().sum::<f64>() / vm_c.len() as f64;
    assert!(
        ((avg_vm - expected_stress) / expected_stress).abs() < 1e-4,
        "constrained thermal stress mismatch: avg_vm={avg_vm:.3e} expected={expected_stress:.3e}"
    );

    // Verify derived surface normal force integral on +X equals -E*α*ΔT*A (compressive)
    let case = CaseSolution {
        mesh: mesh.clone(),
        features: Arc::new(features.clone()),
        result: res_c,
        stats: stats_c,
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::ThermalStress,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    };
    let dv = DerivedValueDef {
        id: "dv1".into(),
        name: "端面法向力".into(),
        kind: DerivedValueKind::SurfaceFluxIntegral,
        domain: None,
        boundary: Some(bx1),
        point: ["0".into(), "0".into(), "0".into()],
        expression: None,
        custom_unit: String::default(),
        filter_enabled: false,
        filter_expr: String::default(),
    };
    let evals = crate::results::evaluate_derived_values(&[dv], &p, &params, &case);
    let f_n = evals[0].value.expect("surface force should evaluate");
    let expected_fn = -expected_stress * (0.04 * 0.04);
    assert!(
        ((f_n - expected_fn) / expected_fn.abs()).abs() < 1e-3,
        "thermal reaction force mismatch: f_n={f_n:.3e} expected={expected_fn:.3e}"
    );
}

#[test]
fn electro_thermal_stress_three_way_coupling_works() {
    use crate::model::{CurrentBc, CurrentBcKind, HeatBc, HeatBcKind, PlotQuantity, SolidBcKind};

    let mut p = solid_steel_box_project("0.1", "0.02", "0.02", ["0.05", "0.01", "0.01"]);
    p.physics.kind = PhysicsKind::ElectroThermalStress;
    p.physics.solid.ref_temperature = "293.15".into();
    p.physics.heat.domain_sources.clear();
    p.physics.current.domain_sources.clear();

    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    let (bx0, bx1) = (find_b("-X"), find_b("+X"));

    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: bx0, kind: CurrentBcKind::Ground, value: "0".into(), selection: None, named_selection_id: None },
        CurrentBc { id: 2, boundary: bx1, kind: CurrentBcKind::Potential, value: "0.2".into(), selection: None, named_selection_id: None },
    ];
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "10".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "10".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
    ];
    p.physics.solid.boundaries = vec![mk_solid_bc(1, bx0, SolidBcKind::FixedConstraint, ["0", "0", "0"])];

    let (res, stats, _) =
        solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged);
    let v = res.secondary_values.as_ref().expect("potential field present");
    let t = res.temperature.as_ref().expect("temperature field present");
    let disp = res.displacement.as_ref().expect("displacement field present");
    let max_t = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(max_t > 293.15 + 1.0, "Joule heating should raise temperature: max_t={max_t}");
    let max_v = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!((max_v - 0.2).abs() < 1e-4);
    let max_ux = disp.iter().map(|u| u[0]).fold(0.0f64, f64::max);
    assert!(max_ux > 1e-7, "bar should expand along +X due to Joule heating: max_ux={max_ux:.3e}");

    // Check PlotQuantity::Temperature & ElectricPotential lookup
    let case = CaseSolution {
        mesh: mesh.clone(),
        features: Arc::new(features),
        result: res,
        stats,
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::ElectroThermalStress,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    };
    let (t_vals, _, t_unit) =
        crate::results::compute_plot_nodal_values(&case, &p, &params, PlotQuantity::Temperature).unwrap();
    assert_eq!(t_unit, "K");
    assert_eq!(t_vals.len(), mesh.nodes.len());
    let (v_vals, _, v_unit) =
        crate::results::compute_plot_nodal_values(&case, &p, &params, PlotQuantity::ElectricPotential).unwrap();
    assert_eq!(v_unit, "V");
    assert_eq!(v_vals.len(), mesh.nodes.len());
}

#[test]
fn eigenfrequency_cantilever_beam_matches_euler_bernoulli() {
    use crate::model::{SolidBcKind, StudyKind};

    // 1D axial vibration of a steel rod [0, 0.5] x [0, 0.08] x [0, 0.08]:
    // Fixed at -X, laterally guided (rollers on ±Y, ±Z) so longitudinal wave speed is
    // c_p = sqrt(E*(1-nu) / (rho*(1+nu)*(1-2*nu))) and f_n = (2n-1) * c_p / (4L).
    let mut p = solid_steel_box_project("0.5", "0.08", "0.08", ["0.25", "0.04", "0.04"]);
    p.mesh.preset = MeshPreset::Coarser;
    p.study.kind = StudyKind::Eigenfrequency;
    p.study.eigen_modes = 3;
    p.study.eigen_shift_hz = "0.0".into();

    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, find_b("-X"), SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_solid_bc(2, find_b("-Y"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(3, find_b("+Y"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(4, find_b("-Z"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(5, find_b("+Z"), SolidBcKind::Roller, ["0", "0", "0"]),
    ];

    let modes = solve_eigenfrequency_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
    assert_eq!(modes.len(), 3);
    let freqs: Vec<f64> = modes.iter().map(|m| m.result.eigenfrequency_hz.unwrap()).collect();
    assert!(freqs[0] > 100.0 && freqs[0] < freqs[1] && freqs[1] < freqs[2], "freqs={freqs:?}");
    for m in &modes {
        assert!(
            m.stats.final_rel_residual < 1e-2,
            "mode {} residual too high: {:.3e}",
            m.case_label,
            m.stats.final_rel_residual
        );
        assert!(m.result.displacement.is_some());
        assert!(m.result.von_mises.is_some());
    }

    // Analytical 1st & 2nd longitudinal eigenfrequencies (1:3 ratio, zero shear locking)
    let (e, nu, rho, l) = (2.0e11f64, 0.30f64, 7850.0f64, 0.5f64);
    let c_p = (e * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))).sqrt();
    let f1_exact = c_p / (4.0 * l);
    assert!(
        ((freqs[0] - f1_exact) / f1_exact).abs() < 0.03,
        "1st axial mode f1={:.2} Hz vs exact {:.2} Hz",
        freqs[0],
        f1_exact
    );
    let ratio = freqs[1] / freqs[0];
    assert!(
        (ratio - 3.0).abs() < 0.15,
        "2nd/1st axial frequency ratio={ratio:.3} expected ~3.0 (freqs={freqs:?})"
    );

    // Verify shifted eigenfrequency search (MINRES path with f0 > 0)
    p.study.eigen_modes = 1;
    p.study.eigen_shift_hz = format!("{:.2}", freqs[0] * 0.9);
    let shifted = solve_eigenfrequency_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
    assert_eq!(shifted.len(), 1);
    let f_sh = shifted[0].result.eigenfrequency_hz.unwrap();
    assert!(
        ((f_sh - freqs[0]) / freqs[0]).abs() < 0.05,
        "shifted mode f_sh={f_sh:.2} Hz should match f1={:.2} Hz",
        freqs[0]
    );
}

#[test]
fn p2_cantilever_bending_and_eigenfrequency_beat_p1_shear_locking() {
    use crate::model::{ElementOrder, MeshPreset, SolidBcKind, StudyKind};

    let mut p = make_box_project("Beam", "1.0", "0.1", "0.1", PhysicsKind::SolidMechanics, MeshPreset::Coarser);

    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    let bx0 = find_b("-X");
    let bx1 = find_b("+X");
    // Tip traction t_z = -1e5 N/m^2 over A = 0.01 m^2 => F = -1000 N
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, bx0, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_solid_bc(2, bx1, SolidBcKind::BoundaryLoad, ["0", "0", "-1e5"]),
    ];

    // Analytical Euler-Bernoulli cantilever deflection: delta = F L^3 / (3 E I)
    let (e, l, w, h, f_total) = (2e11f64, 1.0f64, 0.1f64, 0.1f64, 1e5 * 0.01);
    let i_y = w * h.powi(3) / 12.0;
    let delta_eb = f_total * l.powi(3) / (3.0 * e * i_y);

    // P1 solve
    p.mesh.element_order = ElementOrder::LinearP1;
    let (res_p1, _, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    let disp_p1 = res_p1.displacement.as_ref().unwrap();
    let tip_p1 = mesh.nodes.iter().enumerate()
        .filter(|(_, pt)| (pt[0] - 0.5 * l).abs() < 1e-4)
        .map(|(i, _)| -disp_p1[i][2])
        .fold(0.0f64, f64::max);

    // P2 solve
    p.mesh.element_order = ElementOrder::QuadraticP2;
    let (res_p2, stats_p2, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats_p2.converged, "P2 CG did not converge: rel={:.3e}", stats_p2.final_rel_residual);
    let disp_p2 = res_p2.displacement.as_ref().unwrap();
    let tip_p2 = mesh.nodes.iter().enumerate()
        .filter(|(_, pt)| (pt[0] - 0.5 * l).abs() < 1e-4)
        .map(|(i, _)| -disp_p2[i][2])
        .fold(0.0f64, f64::max);

    let err_p1 = ((tip_p1 - delta_eb) / delta_eb).abs();
    let err_p2 = ((tip_p2 - delta_eb) / delta_eb).abs();
    assert!(
        err_p2 < 0.12 && err_p2 < err_p1 * 0.4,
        "P2 should dramatically beat P1 shear locking: tip_p1={tip_p1:.4e} (err={err_p1:.2}), tip_p2={tip_p2:.4e} (err={err_p2:.2}), exact={delta_eb:.4e}"
    );

    // P2 fundamental bending eigenfrequency vs Euler-Bernoulli: f1 = 1.8751^2 / (2 pi L^2) * sqrt(E I / (rho A))
    p.study.kind = StudyKind::Eigenfrequency;
    p.study.eigen_modes = 2;
    p.study.eigen_shift_hz = "0".into();
    let modes_p2 = solve_eigenfrequency_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
    let f1_p2 = modes_p2[0].result.eigenfrequency_hz.unwrap();
    let f1_eb = (1.8751f64.powi(2) / (2.0 * std::f64::consts::PI * l * l))
        * (e * i_y / (7850.0 * w * h)).sqrt();
    assert!(
        ((f1_p2 - f1_eb) / f1_eb).abs() < 0.10,
        "P2 1st bending eigenfrequency f1_p2={f1_p2:.2} Hz vs Euler-Bernoulli {f1_eb:.2} Hz"
    );
}

#[test]
fn frequency_domain_static_limit_and_damped_resonance() {
    use crate::model::{MeshPreset, SolidBcKind, StudyKind};

    let mut p = make_box_project("Rod", "0.5", "0.08", "0.08", PhysicsKind::SolidMechanics, MeshPreset::Coarser);

    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, find_b("-X"), SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_solid_bc(2, find_b("+X"), SolidBcKind::BoundaryLoad, ["1e6", "0", "0"]),
        mk_solid_bc(3, find_b("-Y"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(4, find_b("+Y"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(5, find_b("-Z"), SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(6, find_b("+Z"), SolidBcKind::Roller, ["0", "0", "0"]),
    ];

    // Static reference
    p.study.kind = StudyKind::Stationary;
    let (res_st, _, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    let u_static = res_st.max;

    // First axial eigenfrequency
    p.study.kind = StudyKind::Eigenfrequency;
    p.study.eigen_modes = 1;
    p.study.eigen_shift_hz = "0".into();
    let modes = solve_eigenfrequency_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
    let f1 = modes[0].result.eigenfrequency_hz.unwrap();
    let omega1 = 2.0 * std::f64::consts::PI * f1;

    // Frequency-domain sweep: low (0.05 f1) and resonance (f1) with zeta = 0.05
    p.study.kind = StudyKind::FrequencyDomain;
    p.study.freq_start_hz = format!("{:.2}", f1 * 0.05);
    p.study.freq_end_hz = format!("{:.2}", f1);
    p.study.freq_steps = 2;
    p.study.freq_log_scale = false;
    p.study.damping_alpha = "0".into();
    p.study.damping_beta = format!("{:.6e}", 2.0 * 0.05 / omega1);

    let cases = freq::solve_frequency_domain_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}).unwrap();
    assert_eq!(cases.len(), 2);

    let amp_low = cases[0].result.max;
    let amp_res = cases[1].result.max;
    assert!(
        ((amp_low - u_static) / u_static).abs() < 0.05,
        "low-freq amplitude {amp_low:.4e} should match static {u_static:.4e}"
    );
    assert!(
        amp_res > u_static * 4.0,
        "resonance amplitude {amp_res:.4e} should strongly amplify static {u_static:.4e}"
    );
    let imag_res = cases[1].result.displacement_imag.as_ref().expect("displacement_imag populated");
    let max_imag = imag_res.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).fold(0.0f64, f64::max);
    assert!(max_imag > u_static * 2.0, "resonance should show strong quadrature phase lag, max_imag={max_imag:.4e}");
    assert!(cases[1].result.frequency_hz.is_some());
}

#[test]
fn laminar_flow_channel_poiseuille_and_conjugate_heat_transfer() {
    use crate::model::{FluidBc, FluidBcKind, HeatBc, HeatBcKind, MeshPreset};

    let mut p = make_box_project("Channel", "0.2", "0.04", "0.04", PhysicsKind::LaminarFlow, MeshPreset::Normal);
    // Laminar fluid (Re = rho * U * D / mu = 1000 * 0.02 * 0.04 / 0.1 = 8)
    p.materials[0].rho = "1000".into();
    p.materials[0].mu = "0.1".into();
    p.materials[0].k = "0.6".into();
    p.materials[0].cp = "4180".into();

    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    let bx0 = find_b("-X");
    let bx1 = find_b("+X");
    p.physics.fluid.boundaries = vec![
        FluidBc { id: 1, boundary: bx0, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
        FluidBc { id: 2, boundary: bx1, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
        FluidBc { id: 3, boundary: find_b("-Y"), selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
        FluidBc { id: 4, boundary: find_b("+Y"), selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
        FluidBc { id: 5, boundary: find_b("-Z"), selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
        FluidBc { id: 6, boundary: find_b("+Z"), selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
    ];

    let (res_f, stats_f, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats_f.converged, "laminar flow did not converge: rel={:.3e}", stats_f.final_rel_residual);
    let vel = res_f.velocity.as_ref().expect("velocity populated");
    let pres = res_f.pressure.as_ref().expect("pressure populated");
    assert_eq!(vel.len(), mesh.nodes.len());
    assert_eq!(pres.len(), mesh.nodes.len());

    // Average pressure at inlet (x=0) must exceed outlet (x=L) => positive pressure drop
    let mut p_in_sum = 0.0;
    let mut p_in_cnt = 0usize;
    let mut p_out_sum = 0.0;
    let mut p_out_cnt = 0usize;
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if (pt[0] + 0.1).abs() < 1e-4 {
            p_in_sum += pres[i];
            p_in_cnt += 1;
        } else if (pt[0] - 0.1).abs() < 1e-4 {
            p_out_sum += pres[i];
            p_out_cnt += 1;
        }
    }
    let dp = p_in_sum / p_in_cnt.max(1) as f64 - p_out_sum / p_out_cnt.max(1) as f64;
    assert!(dp > 0.0, "channel flow must have positive pressure drop dp={dp:.4e}");

    // Conjugate Heat Transfer: hot inlet (350 K) + cold outlet (300 K) => advection pushes mid-channel T > 325 K
    p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
    p.physics.heat.domain_sources.clear();
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, selection: None, kind: HeatBcKind::Temperature, value: "350".into(), h: "10".into(), t_inf: "293.15".into(), named_selection_id: None },
        HeatBc { id: 2, boundary: bx1, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "10".into(), t_inf: "293.15".into(), named_selection_id: None },
    ];
    let (res_cht, stats_cht, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats_cht.converged, "CHT did not converge: iters={} rel={:.3e}", stats_cht.iterations, stats_cht.final_rel_residual);
    assert!(res_cht.velocity.is_some() && res_cht.pressure.is_some());
    // Mid-channel (x ~ 0.1) temperature should be advected well above pure-conduction linear 325 K
    let mut mid_t_sum = 0.0;
    let mut mid_cnt = 0usize;
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if pt[0].abs() < 0.025 && pt[1].abs() < 0.015 && pt[2].abs() < 0.015 {
            mid_t_sum += res_cht.values[i];
            mid_cnt += 1;
        }
    }
    assert!(mid_cnt > 0);
    let mid_t = mid_t_sum / mid_cnt as f64;
    assert!(mid_t > 330.0 && mid_t <= 355.0, "CHT advection should elevate mid-channel T above 325 K, got {mid_t:.2} K");
}

#[test]
fn parallel_csr_matvec_matches_serial() {
    let n = 4500usize;
    let mut triplets = Vec::with_capacity(n * 3);
    for i in 0..n {
        triplets.push((i as u32, i as u32, 4.0 + (i % 7) as f64));
        if i > 0 {
            triplets.push((i as u32, (i - 1) as u32, -1.0));
        }
        if i + 1 < n {
            triplets.push((i as u32, (i + 1) as u32, -0.5));
        }
    }
    let csr = Csr::from_triplets(n, triplets).unwrap();
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
    let mut y_par = vec![0.0; n];
    csr.matvec_with_threads(&x, &mut y_par, 4);
    for i in 0..n {
        let mut expected = (4.0 + (i % 7) as f64) * x[i];
        if i > 0 {
            expected -= x[i - 1];
        }
        if i + 1 < n {
            expected -= 0.5 * x[i + 1];
        }
        assert!((y_par[i] - expected).abs() < 1e-12, "row {i}: got {}, expected {expected}", y_par[i]);
    }
}

#[test]
fn ilu0_preconditioner_accelerates_nonsymmetric_bicgstab() {
    let n = 80usize;
    let mut triplets = Vec::new();
    let mut rhs = vec![1.0f64; n];
    for i in 0..n {
        triplets.push((i as u32, i as u32, 4.0));
        if i + 1 < n {
            triplets.push((i as u32, (i + 1) as u32, -1.6));
        }
        if i > 0 {
            triplets.push((i as u32, (i - 1) as u32, -0.4));
        }
    }
    rhs[0] = 0.0;
    let a = Csr::from_triplets(n, triplets).unwrap();
    let diag = a.diag_values();
    let ilu = solver::Ilu0Precond::factorize(&a).expect("ILU(0) should succeed");
    let (x_jac, it_jac, _, ok_jac) =
        fluid::solve_bicgstab(&a, &rhs, None, 1e-10, 500, &quiet_cancel(), |r, z| {
            for i in 0..n {
                z[i] = r[i] / diag[i];
            }
        })
        .unwrap();
    let (x_ilu, it_ilu, _, ok_ilu) =
        fluid::solve_bicgstab(&a, &rhs, None, 1e-10, 500, &quiet_cancel(), |r, z| {
            ilu.apply(r, z);
        })
        .unwrap();
    assert!(ok_jac && ok_ilu);
    assert!(it_ilu <= it_jac, "ILU(0) ({it_ilu}) should converge no slower than Jacobi ({it_jac})");
    for i in 0..n {
        assert!((x_jac[i] - x_ilu[i]).abs() < 1e-7);
    }
}

#[test]
fn transient_laminar_flow_and_cht_advance_in_time() {
    use crate::model::StudyKind;

    let mut p = Project::demo_poiseuille_channel();
    p.mesh.preset = MeshPreset::Coarser;
    p.study.kind = StudyKind::Transient;
    p.study.time_step = "0.05".into();
    p.study.time_steps = 3;
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let cases = solve_transient_cases(&p, &params, &mesh, &features, &quiet_cancel(), |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
    assert_eq!(cases.len(), 4);
    assert_eq!(cases[0].result.max, 0.0);
    assert!(cases[3].result.max > 0.015, "flow should accelerate from rest, got {}", cases[3].result.max);
    assert!(cases[3].stats.converged);

    let mut pc = Project::demo_heatsink_cht();
    pc.study.kind = StudyKind::Transient;
    pc.study.time_step = "0.5".into();
    pc.study.time_steps = 2;
    pc.study.initial_temp = "293.15".into();
    let params_c = pc.param_map();
    let feats_c = resolve_features(&pc, &params_c).unwrap();
    let mesh_c = generate_mesh(&pc, &params_c).unwrap();
    let cht_cases = solve_transient_cases(&pc, &params_c, &mesh_c, &feats_c, &quiet_cancel(), |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
    assert_eq!(cht_cases.len(), 3);
    assert!(cht_cases[2].result.max > 293.15, "heated solid block should warm up in transient CHT");
    assert!(cht_cases[2].stats.converged);
}

#[test]
fn local_mesh_refinement_templates_and_html_report_export() {
    let mut p = Project::demo_heatsink_cht();
    let params = p.param_map();
    let m_coarse = generate_mesh(&p, &params).unwrap();
    p.mesh.set_domain_factor(1, 0.5);
    let m_fine = generate_mesh(&p, &params).unwrap();
    assert!(
        m_fine.tets.len() > m_coarse.tets.len(),
        "local 0.5x factor should refine mesh: {} vs {}",
        m_fine.tets.len(),
        m_coarse.tets.len()
    );
    p.remove_domain(0);
    assert_eq!(p.physics.fluid.fluid_domains, vec![0]);
    assert!((p.mesh.domain_factor(0) - 0.5).abs() < 1e-9);

    let pf = Project::demo_poiseuille_channel();
    let prm = pf.param_map();
    let feats = resolve_features(&pf, &prm).unwrap();
    let mesh = generate_mesh(&pf, &prm).unwrap();
    let (res, stats, conv) = solve_case(&pf, &prm, &mesh, &feats, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged);
    let case = CaseSolution {
        param_value: None,
        param_values: Vec::new(),
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
        mesh: Arc::clone(&mesh),
        features: Arc::new(feats),
        result: res,
        stats,
        convergence: conv,
        physics: pf.physics.kind,
    };
    let tmp = std::env::temp_dir().join("physiccraft_pr13_test");
    let _ = std::fs::create_dir_all(&tmp);
    let vtk_path = tmp.join("out.vtk");
    let html_path = tmp.join("report.html");
    crate::results::export_vtk(&vtk_path, &mesh, &case.result).unwrap();
    crate::results::export_html_report(&html_path, &pf, &case).unwrap();
    let vtk_txt = std::fs::read_to_string(&vtk_path).unwrap();
    let html_txt = std::fs::read_to_string(&html_path).unwrap();
    assert!(vtk_txt.contains("VECTORS velocity double"));
    assert!(vtk_txt.contains("SCALARS pressure double 1"));
    assert!(html_txt.contains("PhysicsCraft 仿真报告"));
    assert!(html_txt.contains("场量统计"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn nonlinear_temp_dependent_k_matches_analytical_midpoint() {
    let mut p = Project::demo();
    p.mesh.preset = MeshPreset::Coarser;
    p.physics.heat.domain_sources.clear();
    let mk_t = |id, boundary, val: &str| crate::model::HeatBc {
        id,
        selection: None,
        boundary,
        kind: HeatBcKind::Temperature,
        value: val.to_owned(),
        h: "0".to_owned(),
        t_inf: "293.15".to_owned(),
        named_selection_id: None,
    };
    p.physics.heat.boundaries = vec![mk_t(1, 2, "300"), mk_t(2, 1, "400")];
    // k(T) = 100 * (1 + 0.01 * (T - 300)): doubles from x=0 to x=L.
    // Analytical midpoint T_mid = 300 + (-1 + sqrt(2.5)) / 0.01 ≈ 358.1139 K (linear = 350 K).
    p.materials[1].k = "100".to_owned();
    p.materials[1].k_temp_coeff = "0.01".to_owned();
    p.materials[1].ref_temp = "300".to_owned();

    let params = p.param_map();
    let features = crate::geometry::resolve_features(&p, &params).unwrap();
    let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();
    let mut progress_hits = 0usize;
    let (res, stats, conv) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {
        progress_hits += 1;
    })
    .unwrap();
    assert!(stats.converged, "nonlinear Picard heat solve should converge");
    assert!(progress_hits >= 2 && !conv.is_empty());

    let mid = glam::DVec3::new(
        0.5 * (mesh.bbox.min.x + mesh.bbox.max.x),
        0.5 * (mesh.bbox.min.y + mesh.bbox.max.y),
        0.5 * (mesh.bbox.min.z + mesh.bbox.max.z),
    );
    let t_mid = mesh.interpolate(&res.values, mid).unwrap();
    let exact = 300.0 + (-1.0 + 2.5_f64.sqrt()) / 0.01;
    assert!(
        (t_mid - exact).abs() < 1.5,
        "nonlinear midpoint T={t_mid:.2} K should match analytical {exact:.2} K (linear=350)"
    );
}

#[test]
fn assembly_thermal_contact_resistance_and_normal_penalty_contact() {
    let mut p = Project::demo();
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry_finalization = crate::model::GeometryFinalization::FormAssembly;
    p.geometry[0].kind = crate::model::GeometryKind::Box {
        width: "0.1".to_owned(),
        depth: "0.05".to_owned(),
        height: "0.05".to_owned(),
    };
    p.geometry[0].position = ["0".to_owned(), "0".to_owned(), "0".to_owned()];
    let mut b2 = p.geometry[0].clone();
    b2.name = "右块".to_owned();
    b2.position = ["0.1".to_owned(), "0".to_owned(), "0".to_owned()];
    p.geometry.push(b2);
    p.materials[1].k = "100".to_owned();
    p.physics.heat.domain_sources.clear();

    let params = p.param_map();
    let features = crate::geometry::resolve_features(&p, &params).unwrap();
    let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();
    assert_eq!(mesh.identity_pairs.len(), 1);
    p.sync_identity_pairs(mesh.identity_pairs.clone());
    p.identity_pairs_initialized = true;
    p.identity_pairs[0].enabled = true;
    // Slab R = L/k = 0.001 each; h_c = 500 => R_c = 0.002 => total R = 0.004.
    // Interface jump = 100 * (0.002/0.004) = 50 K; across x=0.095..0.105 add 2.5 K => 52.5 K.
    p.identity_pairs[0].thermal_conductance = "500".to_owned();
    let mk_t = |id, boundary, val: &str| crate::model::HeatBc {
        id,
        selection: None,
        boundary,
        kind: HeatBcKind::Temperature,
        value: val.to_owned(),
        h: "0".to_owned(),
        t_inf: "293.15".to_owned(),
        named_selection_id: None,
    };
    p.physics.heat.boundaries = vec![mk_t(1, 1, "400"), mk_t(2, 8, "300")];

    let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(stats.converged);
    let t_left = mesh.interpolate(&res.values, glam::DVec3::new(0.045, 0.0, 0.025)).unwrap();
    let t_right = mesh.interpolate(&res.values, glam::DVec3::new(0.055, 0.0, 0.025)).unwrap();
    let jump = t_left - t_right;
    assert!(
        (jump - 52.5).abs() < 4.0,
        "thermal contact jump should match analytical ~52.5 K across x=0.095..0.105 (got {jump:.2} K)"
    );

    // Normal-only mechanical penalty contact in SolidMechanics.
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.identity_pairs[0].contact_stiffness = "1e13".to_owned();
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, 1, crate::model::SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_solid_bc(2, 8, crate::model::SolidBcKind::BoundaryLoad, ["-1e6", "0", "0"]),
        mk_solid_bc(3, 9, crate::model::SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(4, 11, crate::model::SolidBcKind::Roller, ["0", "0", "0"]),
    ];
    let (sres, sstats, _) = solve_case(&p, &params, &mesh, &features, &quiet_cancel(), &mut |_, _, _| {}).unwrap();
    assert!(sstats.converged, "normal penalty contact solid solve should converge");
    let disp = sres.displacement.as_ref().unwrap();
    let u_right = mesh.interpolate_vec3(disp, glam::DVec3::new(0.10, 0.0, 0.025)).unwrap();
    assert!(u_right.x < 0.0, "axial compression should transmit across normal contact interface");
}

#[test]
fn linear_buckling_cantilever_column_yields_positive_critical_factor() {
    let mut p = Project::demo_cantilever_frf();
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = crate::model::StudyKind::LinearBuckling;
    p.study.buckling_modes = 2;
    p.mesh.preset = crate::model::MeshPreset::Coarser;
    p.mesh.element_order = crate::model::ElementOrder::LinearP1;
    p.geometry = vec![crate::model::GeometryFeature {
        name: "压杆".into(),
        kind: crate::model::GeometryKind::Box {
            width: "0.4".into(),
            depth: "0.04".into(),
            height: "0.04".into(),
        },
        position: ["0.2".into(), "0".into(), "0".into()],
        material: 0,
    }];
    p.materials[0].youngs_modulus = "200e9".into();
    p.materials[0].poisson_ratio = "0.3".into();
    p.physics.solid.boundaries = vec![
        crate::model::SolidBc {
            id: 1,
            boundary: 1,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
        crate::model::SolidBc {
            id: 2,
            boundary: 2,
            kind: SolidBcKind::BoundaryLoad,
            values: ["-1e6".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
    ];
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let cancel = AtomicBool::new(false);
    let modes = buckling::solve_linear_buckling_cases(
        &p,
        &params,
        &mesh,
        &features,
        &cancel,
        |_, _, _| {},
    )
    .unwrap();
    assert!(!modes.is_empty(), "should compute at least 1 buckling mode");
    let lam1 = modes[0].result.buckling_factor.unwrap();
    assert!(
        lam1 > 0.0 && lam1.is_finite(),
        "compressive column must yield positive critical buckling factor, got {lam1}"
    );
    assert!(
        lam1 > 100.0 && lam1 < 3000.0,
        "critical buckling factor λ₁ = {lam1} out of expected Euler range"
    );
}

#[test]
fn elastoplastic_3d_bar_yields_and_produces_plastic_strain() {
    let mut p = Project::demo_cantilever_frf();
    p.mesh.element_order = crate::model::ElementOrder::LinearP1;
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = crate::model::StudyKind::Stationary;
    p.mesh.preset = crate::model::MeshPreset::Coarser;
    p.geometry = vec![crate::model::GeometryFeature {
        name: "拉杆".into(),
        kind: crate::model::GeometryKind::Box {
            width: "0.1".into(),
            depth: "0.02".into(),
            height: "0.02".into(),
        },
        position: ["0.05".into(), "0".into(), "0".into()],
        material: 0,
    }];
    p.materials[0].youngs_modulus = "200e9".into();
    p.materials[0].poisson_ratio = "0.3".into();
    p.materials[0].yield_stress = "250e6".into();
    p.materials[0].hardening_modulus = "10e9".into();
    p.physics.solid.boundaries = vec![
        crate::model::SolidBc {
            id: 1,
            boundary: 1,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
        crate::model::SolidBc {
            id: 2,
            boundary: 2,
            kind: SolidBcKind::BoundaryLoad,
            values: ["300e6".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
    ];
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let cancel = AtomicBool::new(false);
    let (res, stats, _) = solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    assert!(stats.converged, "J2 elastoplastic Newton-Raphson should converge");
    let ep = res.plastic_strain.as_ref().expect("plastic_strain field should be populated");
    let max_ep = ep.iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_ep > 1e-3,
        "bar loaded at 300 MPa > 250 MPa yield should develop significant plastic strain, got {max_ep}"
    );
    let vm = res.von_mises.as_ref().unwrap();
    let max_vm = vm.iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_vm > 250e6 && max_vm < 400e6,
        "hardened von Mises stress should exceed 250 MPa yield, got {max_vm}"
    );
}

#[test]
fn transient_bdf2_crank_nicolson_and_adaptive_stepping() {
    let mut p = Project::demo_heatsink_cht();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.study.kind = crate::model::StudyKind::Transient;
    p.study.time_step = "2.0".into();
    p.study.time_steps = 5;
    p.study.initial_temp = "400.0".into();
    p.mesh.preset = crate::model::MeshPreset::Coarser;
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let cancel = AtomicBool::new(false);

    let mut p_ref = p.clone();
    p_ref.study.time_step = "0.1".into();
    p_ref.study.time_steps = 100;
    let ref_cases = solve_transient_cases(&p_ref, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
    let t_ref = ref_cases.last().unwrap().result.avg;

    let mut p_bdf1 = p.clone();
    p_bdf1.study.time_stepper = crate::model::TimeStepperKind::Bdf1;
    let c_bdf1 = solve_transient_cases(&p_bdf1, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
    let err_bdf1 = (c_bdf1.last().unwrap().result.avg - t_ref).abs();

    let mut p_bdf2 = p.clone();
    p_bdf2.study.time_stepper = crate::model::TimeStepperKind::Bdf2;
    let c_bdf2 = solve_transient_cases(&p_bdf2, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
    let err_bdf2 = (c_bdf2.last().unwrap().result.avg - t_ref).abs();

    let mut p_cn = p.clone();
    p_cn.study.time_stepper = crate::model::TimeStepperKind::CrankNicolson;
    let c_cn = solve_transient_cases(&p_cn, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
    let err_cn = (c_cn.last().unwrap().result.avg - t_ref).abs();

    assert!(
        err_bdf2 < err_bdf1,
        "BDF2 error ({err_bdf2}) should be smaller than BDF1 error ({err_bdf1})"
    );
    assert!(
        err_cn < err_bdf1,
        "Crank-Nicolson error ({err_cn}) should be smaller than BDF1 error ({err_bdf1})"
    );

    let mut p_adapt = p_bdf2.clone();
    p_adapt.study.adaptive_time_step = true;
    p_adapt.study.time_tol = "1e-3".into();
    let c_adapt = solve_transient_cases(&p_adapt, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
    let last_t = c_adapt.last().unwrap().param_value.unwrap_or(0.0);
    assert!((last_t - 10.0).abs() < 1e-6, "adaptive solver should reach t_end = 10 s, got {last_t}");
    let err_adapt = (c_adapt.last().unwrap().result.avg - t_ref).abs();
    assert!(err_adapt < err_bdf1, "adaptive BDF2 error ({err_adapt}) should beat coarse BDF1 ({err_bdf1})");
}

#[test]
fn transient_over_400_steps_does_not_panic() {
    let mut p = Project::demo_heatsink_cht();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.study.kind = crate::model::StudyKind::Transient;
    p.study.time_step = "0.01".into();
    p.study.time_steps = 405;
    p.study.adaptive_time_step = false;
    p.study.initial_temp = "300.0".into();
    p.mesh.preset = crate::model::MeshPreset::Coarser;
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let cancel = AtomicBool::new(false);
    let cases = solve_transient_cases(&p, &params, &mesh, &features, &cancel, |_, _, _| {}, |_, _, _, _, _, _| {}).unwrap();
    assert_eq!(cases.len(), 406);
}

#[test]
fn direct_ldlt_solver_matches_cg_on_3d_heat_and_solid() {
    use crate::model::{LinearSolverKind, MeshPreset};
    let run_one = |solver: LinearSolverKind| -> Arc<CaseSolution> {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.study.linear_solver = solver;
        let (tx, rx) = std::sync::mpsc::channel();
        run_study(p, tx, Arc::new(AtomicBool::new(false)));
        let mut out = None;
        for msg in rx {
            if let SolverMsg::CaseDone { solution, .. } = msg {
                out = Some(solution);
            } else if let SolverMsg::Failed { message } = msg {
                panic!("solve failed: {message}");
            }
        }
        out.expect("case should finish")
    };

    let c_cg = run_one(LinearSolverKind::IterativeCg);
    let c_dir = run_one(LinearSolverKind::DirectLdlt);
    assert_eq!(c_dir.stats.iterations, 1, "Direct LDLT must execute direct factorization (1 step)");

    let v_cg = &c_cg.result.values;
    let v_dir = &c_dir.result.values;
    assert_eq!(v_cg.len(), v_dir.len());
    let max_diff = v_cg
        .iter()
        .zip(v_dir.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-3, "Direct LDLT should match CG on 3D heat: max_diff={max_diff}");

    let run_solid = |solver: LinearSolverKind| -> Arc<CaseSolution> {
        use crate::model::{SolidBc, SolidBcKind};
        let mut ps = Project::blank();
        ps.mesh.preset = MeshPreset::Coarser;
        ps.physics.kind = PhysicsKind::SolidMechanics;
        ps.study.linear_solver = solver;
        ps.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: crate::geometry::boundary_id(0, 0),
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: crate::geometry::boundary_id(0, 1),
                kind: SolidBcKind::BoundaryLoad,
                values: ["0".into(), "0".into(), "-1e5".into()],
                mask: [true, true, true],
                selection: None,
                named_selection_id: None,
            },
        ];
        let (tx, rx) = std::sync::mpsc::channel();
        run_study(ps, tx, Arc::new(AtomicBool::new(false)));
        let mut out = None;
        for msg in rx {
            if let SolverMsg::CaseDone { solution, .. } = msg {
                out = Some(solution);
            } else if let SolverMsg::Failed { message } = msg {
                panic!("solid solve failed: {message}");
            }
        }
        out.expect("solid case should finish")
    };
    let s_cg = run_solid(LinearSolverKind::IterativeCg);
    let s_dir = run_solid(LinearSolverKind::DirectLdlt);
    assert_eq!(s_dir.stats.iterations, 1, "Solid Direct LDLT must execute 1 direct factorization step");
    let smax = s_cg
        .result
        .values
        .iter()
        .zip(s_dir.result.values.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(smax < 1e-6, "Solid Direct LDLT should match CG: smax={smax}");
}

#[test]
fn simp_topology_optimization_runs_and_satisfies_volume_fraction() {
    use crate::model::{LinearSolverKind, MeshPreset, SolidBc, SolidBcKind, StudyKind};
    let mut p = Project::blank();
    p.mesh.preset = MeshPreset::Coarser;
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::TopologyOptimization;
    p.study.linear_solver = LinearSolverKind::DirectLdlt;
    p.study.topo_vol_frac = "0.5".into();
    p.study.topo_penalty = "3.0".into();
    p.study.topo_max_iter = 6;
    p.physics.solid.boundaries = vec![
        SolidBc {
            id: 1,
            boundary: crate::geometry::boundary_id(0, 0),
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
        SolidBc {
            id: 2,
            boundary: crate::geometry::boundary_id(0, 1),
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "0".into(), "-1e5".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
    ];

    let params = evaluate_project_parameters(&p).0;
    let mesh = generate_mesh(&p, &params).unwrap();

    // Elmer SIF export must reject TopologyOptimization
    let tmp_dir = std::env::temp_dir().join(format!("pc_topo_sif_{}", std::process::id()));
    assert!(crate::sif::write_elmer_case(&p, &params, &mesh, &tmp_dir).is_err());
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let (tx, rx) = std::sync::mpsc::channel();
    run_study(p, tx, Arc::new(AtomicBool::new(false)));
    let mut cases = Vec::new();
    for msg in rx {
        if let SolverMsg::CaseDone { solution, .. } = msg {
            cases.push(solution);
        } else if let SolverMsg::Failed { message } = msg {
            panic!("topology optimization failed: {message}");
        }
    }
    assert_eq!(cases.len(), 1);
    let c = &cases[0];
    let dens = c.result.topology_density.as_ref().expect("topology_density should exist");
    assert_eq!(dens.len(), c.mesh.nodes.len());
    assert!(dens.iter().all(|&d| d.is_finite() && d >= 0.0 && d <= 1.0001));
    let mean_d = dens.iter().sum::<f64>() / dens.len() as f64;
    assert!(mean_d > 0.25 && mean_d < 0.75, "unexpected mean nodal density {mean_d}");
    assert!(c.convergence.len() >= 2);
}

#[test]
fn transient_thermo_elastoplastic_heating_cooling_preserves_residual_stress() {
    use crate::model::{
        HeatBc, HeatBcKind, PhysicsKind, SolidBcKind, StudyKind, TimeStepperKind,
    };

    // Uniaxial constrained bar (E = 200 GPa, nu = 0, alpha = 1e-5/K, sigma_y = 100 MPa, H = 10 GPa).
    // Yield starts at dT_y = sigma_y / (E * alpha) = 50 K.
    // Start at T0 = T_ref + 100 K (yields strongly in compression at t = 0), then cool boundaries to T_ref.
    let mut p = solid_steel_box_project("0.1", "0.02", "0.02", ["0.025", "0.02", "0.02"]);
    p.physics.kind = PhysicsKind::ThermalStress;
    p.study.kind = StudyKind::Transient;
    p.study.time_stepper = TimeStepperKind::Bdf1;
    p.study.adaptive_time_step = false;
    p.study.initial_temp = "393.15".into();
    p.study.time_step = "0.5".into();
    p.study.time_steps = 8;
    p.study.tolerance = "1e-6".into();

    let mat_idx = p.geometry[0].material;
    let mat = &mut p.materials[mat_idx];
    mat.k = "400".into();
    mat.rho = "1000".into();
    mat.cp = "200".into();
    mat.youngs_modulus = "200e9".into();
    mat.poisson_ratio = "0.0".into();
    mat.thermal_expansion = "1e-5".into();
    mat.yield_stress = "100e6".into();
    mat.hardening_modulus = "10e9".into();
    p.physics.solid.ref_temperature = "293.15".into();
    p.physics.heat.domain_sources.clear();

    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    let (bx0, bx1) = (find_b("-X"), find_b("+X"));

    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "0".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "0".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
    ];
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, bx0, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_solid_bc(2, bx1, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
    ];

    let (tx, rx) = std::sync::mpsc::channel();
    run_study(p, tx, Arc::new(AtomicBool::new(false)));
    let mut cases = Vec::new();
    for msg in rx {
        if let SolverMsg::CaseDone { solution, .. } = msg {
            cases.push(solution);
        } else if let SolverMsg::Failed { message } = msg {
            panic!("transient thermo-elastoplasticity failed: {message}");
        }
    }
    assert_eq!(cases.len(), 9);

    let c0 = &cases[0];
    let ep0 = c0.result.plastic_strain.as_ref().expect("t=0 plastic_strain");
    let max_ep0 = ep0.iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_ep0 > 3e-4 && max_ep0 < 1.2e-3,
        "expected compressive yielding at t=0 (~4.76e-4), got max_ep0={max_ep0:.3e}"
    );

    let cf = cases.last().unwrap();
    let tf = cf.result.temperature.as_ref().expect("final temperature");
    let max_dt_final = tf.iter().map(|&t| (t - 293.15).abs()).fold(0.0f64, f64::max);
    assert!(
        max_dt_final < 5.0,
        "expected bar to cool near T_ref, got max |T - T_ref| = {max_dt_final:.2} K"
    );

    let epf = cf.result.plastic_strain.as_ref().expect("final plastic_strain");
    let max_epf = epf.iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_epf >= 0.95 * max_ep0,
        "permanent plastic strain must persist after cooling: max_epf={max_epf:.3e} vs max_ep0={max_ep0:.3e}"
    );

    let vmf = cf.result.von_mises.as_ref().expect("final von_mises");
    let avg_vmf = vmf.iter().sum::<f64>() / vmf.len() as f64;
    // Residual tensile stress ~ E * eps_p ~ 95 MPa (would be ~0 without plastic history!)
    assert!(
        avg_vmf > 60e6,
        "expected strong residual tensile stress after cooling (~95 MPa), got avg_vmf={:.2} MPa",
        avg_vmf / 1e6
    );
}

#[test]
fn frequency_domain_coupled_thermal_and_electro_thermal_stress_matches_static_limit() {
    use crate::model::{
        CurrentBc, CurrentBcKind, HeatBc, HeatBcKind, PhysicsKind, SolidBcKind, StudyKind,
    };

    // Free thermal expansion bar: at quasi-static f = 1e-3 Hz, displacement must match alpha * dT * L
    // and von Mises stress must stay near zero (proving thermal strain subtraction in vm_re).
    let mut p = solid_steel_box_project("0.1", "0.02", "0.02", ["0.025", "0.02", "0.02"]);
    p.physics.kind = PhysicsKind::ThermalStress;
    p.study.kind = StudyKind::FrequencyDomain;
    p.study.freq_start_hz = "1e-3".into();
    p.study.freq_end_hz = "500".into();
    p.study.freq_steps = 2;
    p.study.damping_alpha = "0".into();
    p.study.damping_beta = "0".into();
    let mat_idx = p.geometry[0].material;
    p.materials[mat_idx].youngs_modulus = "100e9".into();
    p.materials[mat_idx].poisson_ratio = "0.3".into();
    p.materials[mat_idx].thermal_expansion = "1e-5".into();
    p.materials[mat_idx].rho = "7850".into();
    p.physics.solid.ref_temperature = "293.15".into();
    p.physics.heat.domain_sources.clear();

    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    let (bx0, bx1, by0, bz0) = (find_b("-X"), find_b("+X"), find_b("-Y"), find_b("-Z"));

    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "393.15".into(), h: "0".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Temperature, value: "393.15".into(), h: "0".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
    ];
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, bx0, SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(2, by0, SolidBcKind::Roller, ["0", "0", "0"]),
        mk_solid_bc(3, bz0, SolidBcKind::Roller, ["0", "0", "0"]),
    ];

    let (tx, rx) = std::sync::mpsc::channel();
    run_study(p.clone(), tx, Arc::new(AtomicBool::new(false)));
    let mut cases = Vec::new();
    for msg in rx {
        if let SolverMsg::CaseDone { solution, .. } = msg {
            cases.push(solution);
        } else if let SolverMsg::Failed { message } = msg {
            panic!("frequency-domain ThermalStress failed: {message}");
        }
    }
    assert_eq!(cases.len(), 2);
    let c_low = &cases[0];
    assert!(c_low.result.temperature.is_some());
    let disp = c_low.result.displacement.as_ref().unwrap();
    let max_ux = disp.iter().map(|d| d[0]).fold(0.0f64, f64::max);
    let exact_ux = 1e-5 * 100.0 * 0.1; // 1e-4 m
    assert!(
        (max_ux - exact_ux).abs() / exact_ux < 1e-3,
        "quasi-static harmonic thermal expansion ux={max_ux:.6e} vs exact {exact_ux:.6e}"
    );
    let max_vm = c_low.result.von_mises.as_ref().unwrap().iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_vm < 1e5,
        "free thermal expansion at quasi-static harmonic limit should be stress-free, got max_vm={max_vm:.2e} Pa"
    );

    // P2 quadratic elements must also assemble thermal expansion loads accurately at the static limit.
    let mut p_p2 = p.clone();
    p_p2.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
    p_p2.study.freq_steps = 1;
    let (tx_p2, rx_p2) = std::sync::mpsc::channel();
    run_study(p_p2, tx_p2, Arc::new(AtomicBool::new(false)));
    let mut cases_p2 = Vec::new();
    for msg in rx_p2 {
        if let SolverMsg::CaseDone { solution, .. } = msg {
            cases_p2.push(solution);
        } else if let SolverMsg::Failed { message } = msg {
            panic!("P2 frequency-domain ThermalStress failed: {message}");
        }
    }
    assert_eq!(cases_p2.len(), 1);
    let c_p2 = &cases_p2[0];
    assert!(c_p2.result.is_p2);
    let disp_p2 = c_p2.result.displacement.as_ref().unwrap();
    let max_ux_p2 = disp_p2.iter().map(|d| d[0]).fold(0.0f64, f64::max);
    assert!(
        (max_ux_p2 - exact_ux).abs() / exact_ux < 1e-3,
        "P2 quasi-static harmonic thermal expansion ux={max_ux_p2:.6e} vs exact {exact_ux:.6e}"
    );
    let max_vm_p2 = c_p2.result.von_mises.as_ref().unwrap().iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_vm_p2 < 1e5,
        "P2 free thermal expansion at quasi-static harmonic limit should be stress-free, got max_vm_p2={max_vm_p2:.2e} Pa"
    );

    // ElectroThermalStress under FrequencyDomain must also populate both potential and temperature.
    p.physics.kind = PhysicsKind::ElectroThermalStress;
    p.physics.current.domain_sources.clear();
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: bx0, kind: CurrentBcKind::Ground, value: "0".into(), selection: None, named_selection_id: None },
        CurrentBc { id: 2, boundary: bx1, kind: CurrentBcKind::Potential, value: "0.05".into(), selection: None, named_selection_id: None },
    ];
    let (tx2, rx2) = std::sync::mpsc::channel();
    run_study(p, tx2, Arc::new(AtomicBool::new(false)));
    let mut ets_cases = Vec::new();
    for msg in rx2 {
        if let SolverMsg::CaseDone { solution, .. } = msg {
            ets_cases.push(solution);
        } else if let SolverMsg::Failed { message } = msg {
            panic!("frequency-domain ElectroThermalStress failed: {message}");
        }
    }
    assert_eq!(ets_cases.len(), 2);
    assert!(ets_cases[0].result.temperature.is_some());
    assert!(ets_cases[0].result.secondary_values.is_some());
}

#[test]
fn derived_surface_flux_simp_topology_satisfies_global_force_equilibrium() {
    use crate::model::{DerivedValueDef, DerivedValueKind, PhysicsKind, SolidBcKind, StudyKind};
    use crate::results::evaluate_derived_values;

    let mut p = solid_steel_box_project("0.08", "0.02", "0.02", ["0.02", "0.02", "0.02"]);
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::TopologyOptimization;
    p.study.topo_vol_frac = "0.6".into();
    p.study.topo_penalty = "3.0".into();
    p.study.topo_filter_radius = "0.025".into();
    p.study.topo_max_iter = 4;
    let mat_idx = p.geometry[0].material;
    p.materials[mat_idx].youngs_modulus = "100e9".into();
    p.materials[mat_idx].poisson_ratio = "0.3".into();

    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let find_b = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    let (bx0, bx1) = (find_b("-X"), find_b("+X"));

    let traction = 1e6; // Pa
    let area = 0.02 * 0.02;
    let f_applied = traction * area; // 400 N
    p.physics.solid.boundaries = vec![
        mk_solid_bc(1, bx0, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_solid_bc(2, bx1, SolidBcKind::BoundaryLoad, ["1e6", "0", "0"]),
    ];

    let (tx, rx) = std::sync::mpsc::channel();
    run_study(p.clone(), tx, Arc::new(AtomicBool::new(false)));
    let mut cases = Vec::new();
    for msg in rx {
        if let SolverMsg::CaseDone { solution, .. } = msg {
            cases.push(solution);
        } else if let SolverMsg::Failed { message } = msg {
            panic!("SIMP topology failed: {message}");
        }
    }
    assert_eq!(cases.len(), 1);
    let sol = &cases[0];
    assert!(sol.result.topology_elem_scale.is_some());

    let defs = vec![
        DerivedValueDef {
            id: "1".into(),
            name: "loaded_end".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            boundary: Some(bx1),
            domain: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
        DerivedValueDef {
            id: "2".into(),
            name: "fixed_end".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            boundary: Some(bx0),
            domain: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
    ];
    let evals = evaluate_derived_values(&defs, &p, &params, sol);
    assert!(evals[0].message.is_none(), "loaded_end note: {:?}", evals[0].message);
    assert!(evals[1].message.is_none(), "fixed_end note: {:?}", evals[1].message);
    let f_load = evals[0].value.unwrap();
    let f_fix = evals[1].value.unwrap();
    assert!(
        (f_load - f_applied).abs() / f_applied < 0.15,
        "SIMP loaded-end normal force {f_load:.2} N should track applied {f_applied:.2} N"
    );
    assert!(
        (f_fix - f_applied).abs() / f_applied < 0.15,
        "SIMP fixed-end reaction normal force {f_fix:.2} N should balance applied {f_applied:.2} N"
    );

    // Stripping topology_elem_scale must cleanly fail instead of silently using full density.
    let mut stripped_res = sol.result.clone();
    stripped_res.topology_elem_scale = None;
    let stripped_case = CaseSolution {
        result: stripped_res,
        ..(**sol).clone()
    };
    let stripped_evals = evaluate_derived_values(&defs[..1], &p, &params, &stripped_case);
    assert!(stripped_evals[0].message.is_some());
}

#[test]
fn topology_optimization_rejects_unresolved_named_selection_bc() {
    let mut p = Project::demo_cantilever_frf();
    p.mesh.preset = MeshPreset::ExtremelyCoarse;
    p.study.kind = crate::model::StudyKind::TopologyOptimization;
    p.study.topo_max_iter = 3;
    p.named_selections.push(crate::model::NamedSelection {
        id: "ns_topo_missing".into(),
        name: "MissingTopoFace".into(),
        dim: crate::topology::EntityDim::Face,
        rule: crate::model::SelectionRule::BoundingBox {
            min: ["100".into(), "100".into(), "100".into()],
            max: ["101".into(), "101".into(), "101".into()],
        },
        resolved_ids: Vec::new(),
        status: crate::topology::RebindStatus::Unresolved,
        status_message: None,
    });
    assert!(!p.physics.solid.boundaries.is_empty());
    p.physics.solid.boundaries[0].named_selection_id = Some("ns_topo_missing".into());

    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    run_study_with_mesh(p, None, tx, cancel);

    let mut failed_msg = None;
    while let Ok(msg) = rx.try_recv() {
        if let SolverMsg::Failed { message } = msg {
            failed_msg = Some(message);
        }
    }
    let msg = failed_msg.expect("TopologyOptimization must fail closed on unresolved NamedSelection BC");
    assert!(msg.contains("未解析"), "expected unresolved error, got: {msg}");
}

#[test]
fn multiparam_sweep_fails_closed_on_dependent_param_eval_error() {
    let mut project = Project::demo();
    project.parameters.push(crate::model::Parameter {
        name: "inv_k".to_owned(),
        expression: "1 / k_mat".to_owned(),
        description: "dependent param that divides by zero when k_mat=0".to_owned(),
    });
    project.study.kind = crate::model::StudyKind::Parametric;
    project.study.sweep_params = vec![crate::model::SweepParamSpec {
        parameter: "k_mat".to_owned(),
        values: "10, 0".to_owned(),
    }];
    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    run_study_with_mesh(project, None, tx, cancel);

    let mut failed_msg = None;
    while let Ok(msg) = rx.try_recv() {
        if let SolverMsg::Failed { message } = msg {
            failed_msg = Some(message);
        }
    }
    let msg = failed_msg
        .expect("parametric sweep must fail closed on dependent parameter div-by-zero");
    assert!(
        msg.contains("inv_k"),
        "error should name failing dependent parameter, got: {msg}"
    );
}

