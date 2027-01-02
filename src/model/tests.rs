use super::*;
use crate::geometry::{BoundaryInfo, Bounds, PreviewScene, SurfaceTri};
use glam::DVec3;

#[test]
fn parameter_resolution_handles_dependencies_and_cycles() {
    let params = vec![
        Parameter { name: "a".into(), expression: "b*2".into(), description: String::new() },
        Parameter { name: "b".into(), expression: "3".into(), description: String::new() },
        Parameter { name: "c".into(), expression: "c+1".into(), description: String::new() },
    ];
    let (map, evals) = evaluate_parameters(&params);
    assert_eq!(map.get("a"), Some(&6.0));
    assert_eq!(map.get("b"), Some(&3.0));
    assert!(evals[2].error.is_some());
}

#[test]
fn box_selection_resolves_boundary_by_space() {
    // A preview scene with one box domain and six boundary ids (1..=6).
    let mut scene = PreviewScene::default();
    scene.bbox = Bounds::from_min_max(
        DVec3::new(-0.5, -0.5, -0.5),
        DVec3::new(0.5, 0.5, 0.5),
    );
    let corners = [
        (-0.5, 0.5),
        (0.5, 0.5),
        (-0.5, -0.5),
        (0.5, -0.5),
        (-0.5, 0.5),
        (0.5, 0.5),
    ];
    for (bin, c) in corners.iter().enumerate() {
        let id = bin as u32 + 1;
        scene.boundaries.push(BoundaryInfo {
            id,
            domain: 0,
            bin,
            name: format!("{id}"),
            area: 1.0,
            native_tag: None,
            native_name: None,
        });
        scene.tris.push(SurfaceTri {
            p: [[c.0 as f32, c.1 as f32, -0.5], [c.0 as f32, c.1 as f32, 0.5], [0.0, 0.0, 0.5]],
            n: [[0.0, 0.0, 0.0]; 3],
            boundary_id: id,
            domain: 0,
            color: [1.0, 1.0, 1.0],
            scalar: [0.0, 0.0, 0.0],
        });
    }
    let mut params = HashMap::new();
    params.insert("L".to_owned(), 1.0);
    let sel = BoxSelectionDef {
        name: "sel".into(),
        min: ["-0.5", "-0.5", "-0.5"].map(String::from),
        max: ["0.5", "0.5", "0.5"].map(String::from),
        kind: HeatBcKind::Temperature,
        value: "T_base".into(),
        h: "0".into(),
        t_inf: "0".into(),
    };
    let id = sel.resolve_boundary(&scene, &params).expect("boundary");
    assert!(id >= 1 && id <= 6);
    let bc = sel.to_heat_bc(7);
    assert_eq!(bc.selection.as_deref(), Some("sel"));
    assert_eq!(bc.kind, HeatBcKind::Temperature);
}

#[test]
fn split_box_expressions_evaluate() {
    let demo = Project::demo();
    let (map, _) = evaluate_project_parameters(&demo);
    let (nx, k) = (2usize, 0usize);
    let w = format!("(L)/({nx})");
    let x = format!("(0)+((L)/({nx}))*({k} + 0.5 - ({nx})/2.0)",);
    assert!((expr::eval(&w, &map).unwrap() - 0.06).abs() < 1e-12);
    assert!((expr::eval(&x, &map).unwrap() + 0.03).abs() < 1e-12);
    let k = 1usize;
    let x1 = format!("(0)+((L)/({nx}))*({k} + 0.5 - ({nx})/2.0)");
    assert!((expr::eval(&x1, &map).unwrap() - 0.03).abs() < 1e-12);
}

#[test]
fn variables_see_parameters_and_functions() {
    let demo = Project::demo();
    let (map, _) = evaluate_project_parameters(&demo);
    assert!((map["T_max"] - 343.15).abs() < 1e-9);
    assert!((map["Q_avg"] - 2.0e7).abs() < 1e-3);
    let vars = vec![
        VariableDef::new("a", "T_amb + 1", ""),
        VariableDef::new("b", "a*2", ""),
        VariableDef::new("c", "k_T(T_amb + 100)", ""),
    ];
    let evals = evaluate_variables(&vars, &map);
    assert!(evals.iter().all(|e| e.error.is_none()), "{evals:?}");
    assert!((evals[1].value.unwrap() - 588.3).abs() < 1e-6);
    assert!((evals[2].value.unwrap() - 195.0).abs() < 1e-6);
}

#[test]
fn user_functions_are_callable() {
    let funcs = vec![
        ("f".to_string(), vec!["x".to_string()], "x^2*exp(-x^2)".to_string()),
        ("add".to_string(), vec!["a".to_string(), "b".to_string()], "a+b".to_string()),
    ];
    expr::set_user_functions(&funcs);
    let vars = HashMap::new();
    let x = expr::eval("f(2)", &vars).unwrap();
    assert!((x - 4.0 * (-4.0f64).exp()).abs() < 1e-12);
    assert!((expr::eval("add(1, 2.5)", &vars).unwrap() - 3.5).abs() < 1e-12);
    assert!(expr::eval("f(1, 2)", &vars).is_err());
    expr::clear_user_functions();
    assert!(expr::eval("f(2)", &vars).is_err());
}

#[test]
fn demo_parameters_evaluate() {
    let demo = Project::demo();
    let (map, evals) = evaluate_project_parameters(&demo);
    assert!(evals.iter().all(|e| e.error.is_none()), "{evals:?}");
    assert!((map["k_T_amb"] - 205.0).abs() < 1e-9);
    assert!((map["L"] - 0.12).abs() < 1e-12);
    assert!((map["h_conv"] - 28.0).abs() < 1e-12);
}

#[test]
fn sweep_parser() {
    let vars = HashMap::new();
    assert_eq!(parse_sweep_values("10, 25, 50", &vars).unwrap(), vec![10.0, 25.0, 50.0]);
    assert_eq!(parse_sweep_values("range(0, 0.5, 1)", &vars).unwrap(), vec![0.0, 0.5, 1.0]);
    assert_eq!(parse_sweep_values("1 2 3", &vars).unwrap(), vec![1.0, 2.0, 3.0]);
    assert!(parse_sweep_values("", &vars).is_err());
}

#[test]
fn multiparam_sweep_cartesian_and_specified_expansion() {
    let mut vars = HashMap::new();
    vars.insert("h_conv".into(), 20.0);
    vars.insert("q_src".into(), 100.0);

    let mut study = StudyConfig::default();
    study.kind = StudyKind::Parametric;
    study.sweep_combine_mode = SweepCombineMode::Cartesian;
    study.sweep_params = vec![
        SweepParamSpec {
            parameter: "h_conv".into(),
            values: "10, 20".into(),
        },
        SweepParamSpec {
            parameter: "q_src".into(),
            values: "100, 200, 300".into(),
        },
    ];
    let combos = expand_sweep_combinations(&study, &vars).unwrap();
    assert_eq!(combos.len(), 6);
    assert_eq!(combos[0], vec![("h_conv".into(), 10.0), ("q_src".into(), 100.0)]);
    assert_eq!(combos[5], vec![("h_conv".into(), 20.0), ("q_src".into(), 300.0)]);
    assert_eq!(format_param_tuple_label(&combos[0]), "h_conv=10, q_src=100");
    assert_eq!(sweep_summary_label(&study), "h_conv, q_src");

    // Specified (row-wise zip) mode
    study.sweep_combine_mode = SweepCombineMode::Specified;
    study.sweep_params[1].values = "100, 500".into();
    let zipped = expand_sweep_combinations(&study, &vars).unwrap();
    assert_eq!(zipped.len(), 2);
    assert_eq!(zipped[0], vec![("h_conv".into(), 10.0), ("q_src".into(), 100.0)]);
    assert_eq!(zipped[1], vec![("h_conv".into(), 20.0), ("q_src".into(), 500.0)]);
}

#[test]
fn multiparam_sweep_rejects_mismatched_lengths_duplicates_and_over_cap() {
    let mut vars = HashMap::new();
    vars.insert("h_conv".into(), 20.0);
    vars.insert("q_src".into(), 100.0);
    vars.insert("T_amb".into(), 293.15);

    // 1. Mismatched lengths in Specified mode -> fail closed
    let mut study = StudyConfig::default();
    study.kind = StudyKind::Parametric;
    study.sweep_combine_mode = SweepCombineMode::Specified;
    study.sweep_params = vec![
        SweepParamSpec {
            parameter: "h_conv".into(),
            values: "10, 20, 30".into(),
        },
        SweepParamSpec {
            parameter: "q_src".into(),
            values: "100, 200".into(),
        },
    ];
    let err = expand_sweep_combinations(&study, &vars).unwrap_err();
    assert!(err.contains("一致"), "unexpected mismatch error: {err}");

    // 2. Duplicate parameter -> fail closed
    study.sweep_combine_mode = SweepCombineMode::Cartesian;
    study.sweep_params[1].parameter = "h_conv".into();
    let err = expand_sweep_combinations(&study, &vars).unwrap_err();
    assert!(err.contains("重复"), "unexpected duplicate error: {err}");

    // 3. Exceeding MAX_SWEEP_COMBINATIONS (17 * 16 = 272 > 256) -> fail closed
    study.sweep_params = vec![
        SweepParamSpec {
            parameter: "h_conv".into(),
            values: "range(1, 1, 17)".into(),
        },
        SweepParamSpec {
            parameter: "q_src".into(),
            values: "range(1, 1, 16)".into(),
        },
    ];
    let err = expand_sweep_combinations(&study, &vars).unwrap_err();
    assert!(err.contains("256"), "unexpected cap error: {err}");
}

#[test]
fn multiparam_sweep_legacy_json_migration() {
    let mut legacy = Project::demo();
    legacy.study.kind = StudyKind::Parametric;
    legacy.study.sweep_parameter = "h_conv".into();
    legacy.study.sweep_values = "15, 30".into();
    let mut val: serde_json::Value = serde_json::from_str(&legacy.to_json().unwrap()).unwrap();
    let study_obj = val["study"].as_object_mut().unwrap();
    study_obj.remove("sweep_params");
    study_obj.remove("sweep_combine_mode");
    let loaded = Project::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
    assert!(loaded.study.sweep_params.is_empty());
    assert_eq!(loaded.study.sweep_combine_mode, SweepCombineMode::Cartesian);
    let vars = evaluate_project_parameters(&loaded).0;
    let combos = expand_sweep_combinations(&loaded.study, &vars).unwrap();
    assert_eq!(combos.len(), 2);
    assert_eq!(combos[0], vec![("h_conv".into(), 15.0)]);
    assert_eq!(combos[1], vec![("h_conv".into(), 30.0)]);
}

#[test]
fn project_json_roundtrip() {
    let mut demo = Project::demo();
    demo.results.colormap = ColormapKind::Rainbow;
    demo.results.clip_enabled = true;
    demo.results.clip_axis = ClipAxis::Y;
    demo.results.clip_offset = 0.25;
    demo.study.kind = StudyKind::Parametric;
    let text = demo.to_json().unwrap();
    let dir = std::env::temp_dir().join("comsolui_project_test");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("demo_roundtrip.json"), &text).unwrap();
    let back = Project::from_json(&text).unwrap();
    assert_eq!(back.name, demo.name);
    assert_eq!(back.parameters.len(), demo.parameters.len());
    assert_eq!(back.geometry.len(), demo.geometry.len());
    assert_eq!(back.results.colormap, ColormapKind::Rainbow);
    assert!(back.results.clip_enabled);
    assert_eq!(back.results.clip_axis, ClipAxis::Y);
    assert!((back.results.clip_offset - 0.25).abs() < 1e-6);
    assert_eq!(back.study.kind, StudyKind::Parametric);
    assert_eq!(back.physics.heat.boundaries.len(), demo.physics.heat.boundaries.len());
    assert!(Project::from_json("{\"format\":\"wrong\"}").is_err());
}

#[test]
fn domain_removal_shifts_boundaries() {
    let mut p = Project::blank();
    p.geometry.push(GeometryFeature::box_feature("b", "0.05", "0.05", "0.05", 0));
    p.add_domain_defaults(1);
    assert!(p.physics.heat.boundaries.iter().any(|b| b.boundary == 12));
    p.remove_domain(0);
    assert!(p.physics.heat.boundaries.iter().all(|b| b.boundary <= 6));
    assert!(p.physics.heat.domain_sources.iter().all(|c| c.domain == 0));
}

#[test]
fn from_json_migrates_legacy_current_but_preserves_explicit_empty() {
    let mut p = Project::demo();
    // Explicitly cleared current BCs must stay empty after save + reload.
    p.physics.current.boundaries.clear();
    let saved = p.to_json().unwrap();
    let reloaded = Project::from_json(&saved).unwrap();
    assert!(reloaded.physics.current.boundaries.is_empty());

    // Legacy JSON missing physics.current must migrate from electro.boundaries.
    let mut raw: serde_json::Value = serde_json::from_str(&saved).unwrap();
    raw.get_mut("physics")
        .and_then(|ph| ph.as_object_mut())
        .unwrap()
        .remove("current");
    let legacy_text = serde_json::to_string(&raw).unwrap();
    let migrated = Project::from_json(&legacy_text).unwrap();
    assert!(!migrated.physics.current.boundaries.is_empty());
}

#[test]
fn from_json_defaults_missing_elmer_additional_keywords_and_roundtrips() {
    let mut p = Project::demo();
    p.study.elmer_additional_keywords = "Linear System Direct Method = UMFPACK\n! comment".into();
    let saved = p.to_json().unwrap();
    let reloaded = Project::from_json(&saved).unwrap();
    assert_eq!(
        reloaded.study.elmer_additional_keywords,
        "Linear System Direct Method = UMFPACK\n! comment"
    );

    // Legacy JSON without study.elmer_additional_keywords must deserialize to empty string.
    let mut raw: serde_json::Value = serde_json::from_str(&saved).unwrap();
    raw.get_mut("study")
        .and_then(|st| st.as_object_mut())
        .unwrap()
        .remove("elmer_additional_keywords");
    let legacy_text = serde_json::to_string(&raw).unwrap();
    let migrated = Project::from_json(&legacy_text).unwrap();
    assert_eq!(migrated.study.elmer_additional_keywords, "");
}

#[test]
fn from_json_defaults_and_sanitizes_elmer_solver_controls() {
    let mut p = Project::demo();
    p.study.elmer_linear_solver = ElmerLinearSolver::Umfpack;
    p.study.elmer_newton_line_search = true;
    p.study.elmer_nonlinear_tol = Some(1e-7);
    p.study.elmer_nonlinear_max_iter = Some(40);
    let saved = p.to_json().unwrap();
    let reloaded = Project::from_json(&saved).unwrap();
    assert_eq!(reloaded.study.elmer_linear_solver, ElmerLinearSolver::Umfpack);
    assert!(reloaded.study.elmer_newton_line_search);
    assert_eq!(reloaded.study.elmer_nonlinear_tol, Some(1e-7));
    assert_eq!(reloaded.study.elmer_nonlinear_max_iter, Some(40));

    // Legacy JSON lacking the new fields must default to prior Iterative behavior.
    let mut raw: serde_json::Value = serde_json::from_str(&saved).unwrap();
    {
        let study_obj = raw.get_mut("study").and_then(|st| st.as_object_mut()).unwrap();
        study_obj.remove("elmer_linear_solver");
        study_obj.remove("elmer_newton_line_search");
        study_obj.remove("elmer_nonlinear_tol");
        study_obj.remove("elmer_nonlinear_max_iter");
    }
    let migrated = Project::from_json(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(migrated.study.elmer_linear_solver, ElmerLinearSolver::Iterative);
    assert!(!migrated.study.elmer_newton_line_search);
    assert_eq!(migrated.study.elmer_nonlinear_tol, None);
    assert_eq!(migrated.study.elmer_nonlinear_max_iter, None);

    // Extreme / invalid values must be sanitized on load.
    {
        let study_obj = raw.get_mut("study").and_then(|st| st.as_object_mut()).unwrap();
        study_obj.insert("elmer_nonlinear_tol".into(), serde_json::json!(-1e-4));
        study_obj.insert("elmer_nonlinear_max_iter".into(), serde_json::json!(0));
    }
    let sanitized = Project::from_json(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(sanitized.study.elmer_nonlinear_tol, None);
    assert_eq!(sanitized.study.elmer_nonlinear_max_iter, Some(1));

    {
        let study_obj = raw.get_mut("study").and_then(|st| st.as_object_mut()).unwrap();
        study_obj.insert("elmer_nonlinear_tol".into(), serde_json::json!(1e-20));
        study_obj.insert("elmer_nonlinear_max_iter".into(), serde_json::json!(999_999));
    }
    let clamped = Project::from_json(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(clamped.study.elmer_nonlinear_tol, Some(1e-15));
    assert_eq!(clamped.study.elmer_nonlinear_max_iter, Some(10_000));
}

#[test]
fn from_json_defaults_missing_elmer_transient_segments_and_roundtrips() {
    let mut p = Project::demo();
    p.study.elmer_transient_segments = vec![
        ElmerTransientSegment {
            timestep_size: "0.05".into(),
            timestep_intervals: 4,
            output_interval: 1,
        },
        ElmerTransientSegment {
            timestep_size: "0.2".into(),
            timestep_intervals: 5,
            output_interval: 2,
        },
    ];
    let saved = p.to_json().unwrap();
    let reloaded = Project::from_json(&saved).unwrap();
    assert_eq!(reloaded.study.elmer_transient_segments, p.study.elmer_transient_segments);

    // Legacy JSON without study.elmer_transient_segments must deserialize to empty Vec.
    let mut raw: serde_json::Value = serde_json::from_str(&saved).unwrap();
    raw.get_mut("study")
        .and_then(|st| st.as_object_mut())
        .unwrap()
        .remove("elmer_transient_segments");
    let legacy_text = serde_json::to_string(&raw).unwrap();
    let migrated = Project::from_json(&legacy_text).unwrap();
    assert!(migrated.study.elmer_transient_segments.is_empty());
}

#[test]
fn from_json_defaults_missing_elmer_mpi_procs_and_roundtrips_mumps() {
    let mut p = Project::demo();
    p.study.elmer_linear_solver = ElmerLinearSolver::Mumps;
    p.study.elmer_mpi_procs = 4;
    let saved = p.to_json().unwrap();
    let reloaded = Project::from_json(&saved).unwrap();
    assert_eq!(reloaded.study.elmer_linear_solver, ElmerLinearSolver::Mumps);
    assert_eq!(reloaded.study.elmer_mpi_procs, 4);

    // Legacy JSON without study.elmer_mpi_procs must default to 1 (serial).
    let mut raw: serde_json::Value = serde_json::from_str(&saved).unwrap();
    raw.get_mut("study")
        .and_then(|st| st.as_object_mut())
        .unwrap()
        .remove("elmer_mpi_procs");
    let migrated = Project::from_json(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(migrated.study.elmer_mpi_procs, 1);

    // Out-of-bounds elmer_mpi_procs must clamp to [1, 64] via sanitize_loaded().
    raw.get_mut("study")
        .and_then(|st| st.as_object_mut())
        .unwrap()
        .insert("elmer_mpi_procs".into(), serde_json::json!(0));
    let low = Project::from_json(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(low.study.elmer_mpi_procs, 1);

    raw.get_mut("study")
        .and_then(|st| st.as_object_mut())
        .unwrap()
        .insert("elmer_mpi_procs".into(), serde_json::json!(512));
    let high = Project::from_json(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(high.study.elmer_mpi_procs, 64);
}

#[test]
fn linear_solver_kind_roundtrip_and_backward_compat() {
    for kind in [
        LinearSolverKind::IterativeCg,
        LinearSolverKind::Gmres,
        LinearSolverKind::DirectLdlt,
        LinearSolverKind::DirectLu,
        LinearSolverKind::Auto,
    ] {
        let mut p = Project::demo_poiseuille_channel();
        p.study.linear_solver = kind;
        let json = p.to_json().unwrap();
        let back = Project::from_json(&json).unwrap();
        assert_eq!(back.study.linear_solver, kind);
        assert_eq!(LinearSolverKind::parse_cli(kind.cli_name()).unwrap(), kind);
    }

    // Legacy project JSON omitting linear_solver defaults to IterativeCg.
    let mut raw: serde_json::Value =
        serde_json::from_str(&Project::demo_poiseuille_channel().to_json().unwrap()).unwrap();
    raw.get_mut("study")
        .and_then(|st| st.as_object_mut())
        .unwrap()
        .remove("linear_solver");
    let loaded = Project::from_json(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(loaded.study.linear_solver, LinearSolverKind::IterativeCg);
}

#[test]
fn evaluate_project_parameters_with_overrides_updates_dependents_and_variables() {
    let mut p = Project::demo();
    p.parameters.push(Parameter {
        name: "h_test".into(),
        expression: "10".into(),
        description: String::new(),
    });
    p.parameters.push(Parameter {
        name: "h_eff".into(),
        expression: "2 * h_test".into(),
        description: String::new(),
    });
    p.variables.push(VariableDef {
        name: "q_eff".into(),
        expression: "h_eff + 5".into(),
        description: String::new(),
    });

    let overrides = vec![("h_test".to_owned(), 25.0)];
    let (map, _) = evaluate_project_parameters_with_overrides(&p, &overrides);
    assert_eq!(map.get("h_test").copied(), Some(25.0));
    assert_eq!(map.get("h_eff").copied(), Some(50.0));
    assert_eq!(map.get("q_eff").copied(), Some(55.0));
}

#[test]
fn format_param_tuple_label_distinguishes_closely_spaced_large_values() {
    let a = format_param_tuple_label(&[("E".to_owned(), 100_000.0)]);
    let b = format_param_tuple_label(&[("E".to_owned(), 100_010.0)]);
    assert_ne!(a, b, "labels collided: {a} vs {b}");
    assert!(a.contains("100000"), "unexpected label {a}");
    assert!(b.contains("100010"), "unexpected label {b}");
}

#[test]
fn nonlinear_solver_config_roundtrip_legacy_compat_and_sanitize() {
    // CLI name round-trip
    for kind in [NonlinearSolverKind::Picard, NonlinearSolverKind::DampedNewton] {
        assert_eq!(NonlinearSolverKind::parse_cli(kind.cli_name()).unwrap(), kind);
    }
    assert!(NonlinearSolverKind::parse_cli("invalid").is_err());

    for c in [CouplingStrategy::Segregated, CouplingStrategy::FullyCoupled] {
        assert_eq!(CouplingStrategy::parse_cli(c.cli_name()).unwrap(), c);
    }
    assert!(CouplingStrategy::parse_cli("invalid").is_err());

    // Legacy JSON without `nonlinear` defaults to Picard + Segregated
    let mut p = Project::blank();
    p.study.nonlinear.kind = NonlinearSolverKind::DampedNewton;
    p.study.nonlinear.coupling = CouplingStrategy::FullyCoupled;
    p.study.nonlinear.initial_damping = 0.8;
    p.study.nonlinear.min_damping = 1e-5;
    p.study.nonlinear.max_iterations = 40;
    p.study.nonlinear.rel_tol = 1e-8;
    let json = p.to_json().unwrap();
    let loaded = Project::from_json(&json).unwrap();
    assert_eq!(loaded.study.nonlinear, p.study.nonlinear);

    let mut raw: serde_json::Value = serde_json::from_str(&json).unwrap();
    raw.get_mut("study").unwrap().as_object_mut().unwrap().remove("nonlinear");
    let legacy = Project::from_json(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(legacy.study.nonlinear.kind, NonlinearSolverKind::Picard);
    assert_eq!(legacy.study.nonlinear.coupling, CouplingStrategy::Segregated);
    assert_eq!(legacy.study.nonlinear.max_iterations, 25);

    // Out-of-range sanitization
    let mut dirty = NonlinearSolverConfig {
        kind: NonlinearSolverKind::DampedNewton,
        coupling: CouplingStrategy::FullyCoupled,
        initial_damping: 5.0,
        min_damping: 10.0,
        armijo_c: -0.2,
        max_iterations: 0,
        rel_tol: -1.0,
    };
    dirty.sanitize();
    assert_eq!(dirty.initial_damping, 1.0);
    assert_eq!(dirty.min_damping, 1.0);
    assert_eq!(dirty.armijo_c, 1e-6);
    assert_eq!(dirty.max_iterations, 1);
    assert_eq!(dirty.rel_tol, 1e-12);

    // Non-finite sanitization
    let mut nan_cfg = NonlinearSolverConfig {
        kind: NonlinearSolverKind::Picard,
        coupling: CouplingStrategy::Segregated,
        initial_damping: f64::NAN,
        min_damping: f64::INFINITY,
        armijo_c: f64::NAN,
        max_iterations: 9999,
        rel_tol: f64::NAN,
    };
    nan_cfg.sanitize();
    assert_eq!(nan_cfg.initial_damping, 1.0);
    assert_eq!(nan_cfg.min_damping, 1e-4);
    assert_eq!(nan_cfg.armijo_c, 1e-4);
    assert_eq!(nan_cfg.max_iterations, 500);
    assert_eq!(nan_cfg.rel_tol, 1e-6);
}
