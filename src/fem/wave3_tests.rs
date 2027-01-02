//! Quantitative regression tests for Phase 2.2 Wave 3:
//! - #93: Nonlinear load continuation (Auxiliary Sweep) + automatic sub-step halving
//! - #94: Multi-step study chaining, per-step datasets, and external backend pre-flight

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::channel;
use std::sync::Arc;

use crate::cli::{execute_solve, parse_cli_args, CliCommand, SolveArgs, SolverBackend};
use crate::external::{validate_external_backend_preflight, ExternalBackend};
use crate::fem::{run_study_with_mesh, CaseSolution, SolverMsg};
use crate::model::{
    AuxiliarySweepConfig, CouplingStrategy, DatasetKind, ElementOrder, HeatBc, HeatBcKind, MeshPreset,
    NonlinearSolverKind, Parameter, PhysicsKind, Project, SolidBc, SolidBcKind, StudyKind,
    StudyStepConfig, SweepParamSpec,
};

fn run_sync(project: Project) -> Result<(Vec<Arc<CaseSolution>>, Vec<String>), String> {
    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    run_study_with_mesh(project, None, tx, cancel);
    let mut cases = Vec::new();
    let mut logs = Vec::new();
    while let Ok(msg) = rx.recv() {
        match msg {
            SolverMsg::Log(l) => logs.push(l),
            SolverMsg::CaseDone { solution, .. } => cases.push(solution),
            SolverMsg::Failed { message } => return Err(message),
            SolverMsg::Cancelled => return Err("cancelled".to_owned()),
            SolverMsg::Finished { .. } => break,
            SolverMsg::Progress { .. } => {}
        }
    }
    Ok((cases, logs))
}

fn make_heat_bc(id: u32, boundary: u32, kind: HeatBcKind, value: &str) -> HeatBc {
    HeatBc {
        id,
        boundary,
        kind,
        value: value.into(),
        h: "25".into(),
        t_inf: "293.15".into(),
        selection: None,
        named_selection_id: None,
    }
}

fn make_solid_bc(id: u32, boundary: u32, kind: SolidBcKind, values: [&str; 3]) -> SolidBc {
    SolidBc {
        id,
        boundary,
        kind,
        values: [values[0].into(), values[1].into(), values[2].into()],
        mask: [true, true, true],
        selection: None,
        named_selection_id: None,
    }
}

fn make_nonlinear_heat_project() -> Project {
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.mesh.preset = MeshPreset::Coarser;
    p.parameters.push(Parameter {
        name: "load_scale".into(),
        expression: "1.0".into(),
        description: "continuation load scale".into(),
    });
    for m in &mut p.materials {
        m.k = "20 * (1 + 0.015 * max(T - 293.15, 0))".into();
    }
    p.physics.heat.domain_sources.clear();
    p.physics.heat.boundaries = vec![
        make_heat_bc(1, 1, HeatBcKind::Temperature, "300"),
        make_heat_bc(2, 2, HeatBcKind::HeatFlux, "load_scale * 2.5e5"),
    ];
    p.study.kind = StudyKind::Stationary;
    p.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
    p.study.nonlinear.max_iterations = 25;
    p.study.nonlinear.rel_tol = 1e-6;
    p
}

#[test]
fn aux_sweep_nonlinear_heat_continuation_matches_direct_and_respects_keep_intermediate() {
    let base = make_nonlinear_heat_project();
    let (ref_cases, _) = run_sync(base.clone()).expect("reference solve should succeed");
    let ref_max = ref_cases[0].result.max;

    // Default keep_intermediate_steps = false -> emits only final converged step
    let mut p_final = base.clone();
    p_final.study.aux_sweep = AuxiliarySweepConfig {
        enabled: true,
        parameter: "load_scale".into(),
        values: "0.25, 0.5, 1.0".into(),
        auto_substep: true,
        min_step_ratio: 1e-3,
        keep_intermediate_steps: false,
    };
    let (cases_final, logs_final) = run_sync(p_final).expect("aux sweep final-only should converge");
    assert_eq!(cases_final.len(), 1);
    assert!(cases_final[0].stats.converged);
    assert!(
        (cases_final[0].result.max - ref_max).abs() / ref_max.abs().max(1.0) < 1e-4,
        "continuation max {} should match reference {}",
        cases_final[0].result.max,
        ref_max
    );
    assert!(logs_final.iter().any(|l| l.contains("辅助延拓步 3/3")));

    // keep_intermediate_steps = true -> emits all 3 converged steps monotonically
    let mut p_all = base;
    p_all.study.aux_sweep = AuxiliarySweepConfig {
        enabled: true,
        parameter: "load_scale".into(),
        values: "0.25, 0.5, 1.0".into(),
        auto_substep: true,
        min_step_ratio: 1e-3,
        keep_intermediate_steps: true,
    };
    let (cases_all, _) = run_sync(p_all).expect("aux sweep keep-intermediate should converge");
    assert_eq!(cases_all.len(), 3);
    assert!(cases_all[0].result.max < cases_all[1].result.max);
    assert!(cases_all[1].result.max < cases_all[2].result.max);
    assert!((cases_all[2].result.max - ref_max).abs() / ref_max.abs().max(1.0) < 1e-4);
}

#[test]
fn aux_sweep_auto_substep_recovers_and_fails_closed_below_min_ratio() {
    let mut p = make_nonlinear_heat_project();
    p.physics.heat.boundaries = vec![
        make_heat_bc(1, 1, HeatBcKind::Temperature, "293.15"),
        make_heat_bc(2, 2, HeatBcKind::HeatFlux, "load_scale * 1.2e6"),
    ];
    p.study.nonlinear.max_iterations = 3;
    p.study.nonlinear.rel_tol = 1e-8;
    p.study.aux_sweep = AuxiliarySweepConfig {
        enabled: true,
        parameter: "load_scale".into(),
        values: "1.0".into(),
        auto_substep: true,
        min_step_ratio: 1e-4,
        keep_intermediate_steps: false,
    };

    // Without auto_substep -> strict fail-closed on non-convergence
    let mut p_no_sub = p.clone();
    p_no_sub.study.aux_sweep.auto_substep = false;
    let err_no_sub = run_sync(p_no_sub).expect_err("without auto-substep should fail closed");
    assert!(
        err_no_sub.contains("未收敛") || err_no_sub.contains("失败"),
        "unexpected error: {err_no_sub}"
    );

    // With min_step_ratio = 0.6 -> cannot halve once, must fail closed naming min_step_ratio
    let mut p_too_high = p.clone();
    p_too_high.study.aux_sweep.min_step_ratio = 0.6;
    let err_min = run_sync(p_too_high).expect_err("below min_step_ratio should fail closed");
    assert!(
        err_min.contains("最小步长比例"),
        "error should mention min_step_ratio: {err_min}"
    );

    // With auto_substep = true and min_step_ratio = 1e-4 -> sub-step halving recovers and converges!
    let (cases, logs) = run_sync(p).expect("auto-substep halving should recover convergence");
    assert_eq!(cases.len(), 1);
    assert!(cases[0].stats.converged);
    assert!(
        logs.iter().any(|l| l.contains("自动子步回退")),
        "logs should record automatic substep halving: {logs:?}"
    );
}

#[test]
fn aux_sweep_outer_parametric_composition_and_collision_rejection() {
    let mut p = make_nonlinear_heat_project();
    p.parameters.push(Parameter {
        name: "T_cold".into(),
        expression: "300".into(),
        description: "outer sweep cold temp".into(),
    });
    p.physics.heat.boundaries = vec![
        make_heat_bc(1, 1, HeatBcKind::Temperature, "T_cold"),
        make_heat_bc(2, 2, HeatBcKind::HeatFlux, "load_scale * 1.0e5"),
    ];
    p.study.kind = StudyKind::Parametric;
    p.study.sweep_params = vec![SweepParamSpec {
        parameter: "T_cold".into(),
        values: "300, 320".into(),
    }];
    p.study.aux_sweep = AuxiliarySweepConfig {
        enabled: true,
        parameter: "load_scale".into(),
        values: "0.3, 0.7, 1.0".into(),
        auto_substep: true,
        min_step_ratio: 1e-3,
        keep_intermediate_steps: false,
    };

    // 2 outer x final-only = 2 cases
    let (cases_final, _) = run_sync(p.clone()).expect("outer x aux (final-only) should succeed");
    assert_eq!(cases_final.len(), 2);
    assert!(cases_final[1].result.max > cases_final[0].result.max);

    // 2 outer x 3 inner = 6 cases when keep_intermediate_steps = true
    let mut p_keep = p.clone();
    p_keep.study.aux_sweep.keep_intermediate_steps = true;
    let (cases_keep, _) = run_sync(p_keep).expect("outer x aux (keep intermediate) should succeed");
    assert_eq!(cases_keep.len(), 6);

    // Parameter collision between outer sweep and aux sweep must fail closed
    let mut p_collide = p;
    p_collide.study.aux_sweep.parameter = "T_cold".into();
    let err = run_sync(p_collide).expect_err("colliding parameter should fail closed");
    assert!(err.contains("冲突"), "unexpected collision error: {err}");
}

#[test]
fn multistep_stationary_to_eigenfrequency_prestress_stiffens_and_softens() {
    let mut base = Project::demo_cantilever_frf();
    base.mesh.preset = MeshPreset::Coarser;
    base.mesh.element_order = ElementOrder::LinearP1;
    base.study.eigen_modes = 2;

    // 1. Unstressed baseline modal analysis
    let mut p_base = base.clone();
    p_base.study.kind = StudyKind::Eigenfrequency;
    let (base_modes, _) = run_sync(p_base).expect("unstressed modal should succeed");
    let f0 = base_modes[0].result.eigenfrequency_hz.expect("f0");
    assert!(f0 > 0.0);

    // 2. Tensile axial prestress -> Stationary -> Eigenfrequency (f_tension > f0)
    let mut p_ten = base.clone();
    p_ten.physics.solid.boundaries = vec![
        make_solid_bc(1, 1, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        make_solid_bc(2, 2, SolidBcKind::BoundaryLoad, ["5e8", "0", "0"]),
    ];
    p_ten.study.steps = vec![
        StudyStepConfig {
            id: 1,
            name: "拉伸预应力".into(),
            kind: StudyKind::Stationary,
            ..Default::default()
        },
        StudyStepConfig {
            id: 2,
            name: "预应力模态".into(),
            kind: StudyKind::Eigenfrequency,
            eigen_modes: Some(2),
            ..Default::default()
        },
    ];
    let (ten_cases, _) = run_sync(p_ten.clone()).expect("tensile prestress modal should succeed");
    assert_eq!(ten_cases.len(), 3); // 1 static + 2 eigenmodes
    assert_eq!(ten_cases[0].step_index, Some(0));
    assert_eq!(ten_cases[1].step_index, Some(1));
    assert_eq!(ten_cases[2].step_index, Some(1));
    let f_ten = ten_cases[1].result.eigenfrequency_hz.expect("f_ten");
    assert!(
        f_ten > f0 * 1.001,
        "tensile prestress should stiffen beam: f_ten={f_ten} vs f0={f0}"
    );

    // 3. Compressive axial prestress -> Stationary -> Eigenfrequency (f_comp < f0)
    let mut p_comp = p_ten.clone();
    p_comp.physics.solid.boundaries = vec![
        make_solid_bc(1, 1, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        make_solid_bc(2, 2, SolidBcKind::BoundaryLoad, ["-5e8", "0", "0"]),
    ];
    let (comp_cases, _) = run_sync(p_comp).expect("compressive prestress modal should succeed");
    let f_comp = comp_cases[1].result.eigenfrequency_hz.expect("f_comp");
    assert!(
        f_comp < f0 * 0.999,
        "compressive prestress should soften beam: f_comp={f_comp} vs f0={f0}"
    );

    // 4. Verify per-step dataset registration (dset_step1, dset_step2, and dset1 bound to final step)
    p_ten.sync_step_datasets(&[
        (0, "拉伸预应力".to_owned(), 0),
        (1, "预应力模态".to_owned(), 2),
    ]);
    let d1 = p_ten.results.datasets.iter().find(|d| d.id == "dset1").expect("dset1");
    let ds1 = p_ten.results.datasets.iter().find(|d| d.id == "dset_step1").expect("dset_step1");
    let ds2 = p_ten.results.datasets.iter().find(|d| d.id == "dset_step2").expect("dset_step2");
    assert_eq!(d1.kind, DatasetKind::Solution { case_index: 2 });
    assert_eq!(ds1.kind, DatasetKind::Solution { case_index: 0 });
    assert_eq!(ds2.kind, DatasetKind::Solution { case_index: 2 });
}

#[test]
fn multistep_stationary_to_transient_transfers_nonuniform_initial_field() {
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.mesh.preset = MeshPreset::Coarser;
    p.physics.heat.boundaries = vec![
        make_heat_bc(1, 1, HeatBcKind::Temperature, "400"),
        make_heat_bc(2, 2, HeatBcKind::Temperature, "300"),
    ];
    p.study.initial_temp = "293.15".into();
    p.study.steps = vec![
        StudyStepConfig {
            id: 1,
            name: "稳态初场".into(),
            kind: StudyKind::Stationary,
            ..Default::default()
        },
        StudyStepConfig {
            id: 2,
            name: "瞬态演化".into(),
            kind: StudyKind::Transient,
            time_step: Some("1.0".into()),
            time_steps: Some(2),
            ..Default::default()
        },
    ];
    let (cases, _) = run_sync(p).expect("Stationary -> Transient should succeed");
    assert_eq!(cases.len(), 4);
    let steady = &cases[0];
    let t0_case = &cases[1];
    assert_eq!(t0_case.step_index, Some(1));
    assert!(
        (t0_case.result.max - steady.result.max).abs() < 1e-6
            && (t0_case.result.min - steady.result.min).abs() < 1e-6
            && (t0_case.result.max - t0_case.result.min) > 90.0,
        "t=0 field [{}, {}] should inherit non-uniform steady field [{}, {}]",
        t0_case.result.min,
        t0_case.result.max,
        steady.result.min,
        steady.result.max
    );
}

#[test]
fn multistep_stationary_to_linear_buckling_and_cross_physics_heat_to_solid() {
    // 1. Stationary -> LinearBuckling
    let mut p_buck = Project::demo_cantilever_frf();
    p_buck.mesh.preset = MeshPreset::Coarser;
    p_buck.mesh.element_order = ElementOrder::LinearP1;
    p_buck.physics.solid.boundaries = vec![
        make_solid_bc(1, 1, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        make_solid_bc(2, 2, SolidBcKind::BoundaryLoad, ["-1e7", "0", "0"]),
    ];
    p_buck.study.steps = vec![
        StudyStepConfig {
            id: 1,
            name: "静力预载".into(),
            kind: StudyKind::Stationary,
            ..Default::default()
        },
        StudyStepConfig {
            id: 2,
            name: "线性屈曲".into(),
            kind: StudyKind::LinearBuckling,
            buckling_modes: Some(1),
            ..Default::default()
        },
    ];
    let (buck_cases, _) = run_sync(p_buck).expect("Stationary -> LinearBuckling should succeed");
    assert_eq!(buck_cases.len(), 2);
    let lam = buck_cases[1].result.buckling_factor.expect("buckling factor");
    assert!(lam > 0.0 && lam.is_finite(), "expected positive buckling factor, got {lam}");

    // 2. Stationary (HeatTransfer) -> Stationary (SolidMechanics) cross-physics transfer
    let mut p_hs = Project::demo();
    p_hs.mesh.preset = MeshPreset::Coarser;
    p_hs.physics.kind = PhysicsKind::HeatTransfer;
    p_hs.physics.heat.boundaries = vec![
        make_heat_bc(1, 1, HeatBcKind::Temperature, "393.15"),
        make_heat_bc(2, 2, HeatBcKind::Temperature, "343.15"),
    ];
    p_hs.physics.solid.boundaries =
        vec![make_solid_bc(1, 1, SolidBcKind::FixedConstraint, ["0", "0", "0"])];
    p_hs.study.steps = vec![
        StudyStepConfig {
            id: 1,
            name: "稳态传热".into(),
            kind: StudyKind::Stationary,
            physics_override: Some(PhysicsKind::HeatTransfer),
            ..Default::default()
        },
        StudyStepConfig {
            id: 2,
            name: "热膨胀结构".into(),
            kind: StudyKind::Stationary,
            physics_override: Some(PhysicsKind::SolidMechanics),
            ..Default::default()
        },
    ];
    let (hs_cases, _) = run_sync(p_hs).expect("Heat -> Solid cross-physics should succeed");
    assert_eq!(hs_cases.len(), 2);
    assert_eq!(hs_cases[0].physics, PhysicsKind::HeatTransfer);
    assert_eq!(hs_cases[1].physics, PhysicsKind::SolidMechanics);
    assert!(
        hs_cases[1].result.max > 1e-7,
        "thermal expansion displacement should be non-zero, got {}",
        hs_cases[1].result.max
    );

    // 3. Fail-closed abort: if Step 1 fails, Step 2 must never execute
    let mut p_fail = Project::demo();
    p_fail.mesh.preset = MeshPreset::Coarser;
    p_fail.physics.kind = PhysicsKind::SolidMechanics;
    p_fail.physics.solid.boundaries.clear();
    p_fail.study.steps = vec![
        StudyStepConfig {
            id: 1,
            name: "无约束静力".into(),
            kind: StudyKind::Stationary,
            ..Default::default()
        },
        StudyStepConfig {
            id: 2,
            name: "后续模态".into(),
            kind: StudyKind::Eigenfrequency,
            ..Default::default()
        },
    ];
    let err = run_sync(p_fail).expect_err("step 1 failure must abort step 2 fail-closed");
    assert!(err.contains("无约束静力") || err.contains("终止"), "unexpected err: {err}");
}

#[test]
fn external_backend_preflight_blocks_builtin_only_and_cli_reports_steps() {
    let base = Project::demo();
    for backend in [
        ExternalBackend::Elmer,
        ExternalBackend::CalculiX,
        ExternalBackend::OpenFoam,
    ] {
        assert!(validate_external_backend_preflight(backend, &base).is_ok());

        let mut p_ms = base.clone();
        p_ms.study.steps.push(StudyStepConfig::default());
        let err_ms = validate_external_backend_preflight(backend, &p_ms).unwrap_err();
        assert!(err_ms.contains("内置求解器") && err_ms.contains("多研究步"));

        let mut p_aux = base.clone();
        p_aux.study.aux_sweep.enabled = true;
        let err_aux = validate_external_backend_preflight(backend, &p_aux).unwrap_err();
        assert!(err_aux.contains("内置求解器") && err_aux.contains("辅助扫描"));

        let mut p_fc = base.clone();
        p_fc.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
        let err_fc = validate_external_backend_preflight(backend, &p_fc).unwrap_err();
        assert!(err_fc.contains("内置求解器") && err_fc.contains("FullyCoupled"));
    }

    let cmd = parse_cli_args([
        "solve",
        "--library",
        "heat_sink",
        "--aux-sweep-param",
        "load_scale",
        "--aux-sweep-values",
        "0.2, 0.5, 1.0",
        "--aux-sweep-keep-intermediate",
        "--aux-sweep-min-ratio",
        "0.01",
    ])
    .expect("parse aux sweep CLI flags");
    match cmd {
        CliCommand::Solve(args) => {
            assert_eq!(args.aux_sweep_param.as_deref(), Some("load_scale"));
            assert_eq!(args.aux_sweep_values.as_deref(), Some("0.2, 0.5, 1.0"));
            assert!(args.aux_sweep_keep_intermediate);
            assert_eq!(args.aux_sweep_min_ratio.as_deref(), Some("0.01"));
        }
        other => panic!("expected Solve, got {other:?}"),
    }

    let tmp = std::env::temp_dir().join(format!(
        "physiccraft_wave3_cli_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp);
    let proj_path = tmp.join("multistep.json");
    let mut p = Project::demo();
    p.mesh.preset = MeshPreset::Coarser;
    p.study.steps = vec![
        StudyStepConfig {
            id: 1,
            name: "稳态".into(),
            kind: StudyKind::Stationary,
            ..Default::default()
        },
        StudyStepConfig {
            id: 2,
            name: "瞬态".into(),
            kind: StudyKind::Transient,
            time_step: Some("1.0".into()),
            time_steps: Some(1),
            ..Default::default()
        },
    ];
    std::fs::write(&proj_path, p.to_json().unwrap()).unwrap();

    let summary = execute_solve(&SolveArgs {
        project_file: Some(proj_path.clone()),
        backend: SolverBackend::Internal,
        ..Default::default()
    })
    .expect("CLI multi-step internal solve should succeed");
    assert_eq!(summary.steps.len(), 2);
    assert_eq!(summary.steps[0].dataset_id, "dset_step1");
    assert_eq!(summary.steps[1].dataset_id, "dset_step2");
    assert!(summary.all_converged);

    let ext_err = execute_solve(&SolveArgs {
        project_file: Some(proj_path),
        backend: SolverBackend::Elmer,
        ..Default::default()
    })
    .expect_err("CLI Elmer backend must reject multi-step before spawning");
    assert!(ext_err.contains("内置求解器") && ext_err.contains("多研究步"));

    let _ = std::fs::remove_dir_all(&tmp);
}
